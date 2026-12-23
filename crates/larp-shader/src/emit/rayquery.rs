//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; t min <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{
    self, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES, DynamicSsa, Kind, Meaning,
    RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT,
    SITE_SAMPLES, SPARES, SsaU32, Synthetic, Tmin, USER_RTAS,
};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Rmw, Term, V, Why, pred};
use crate::native::RootType;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `larp-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// `LARP_RQ_HONOR_OPAQUE` (default ON; `=0` burn-in kill-switch):
/// strips `RAY_FLAG_FORCE_NON_OPAQUE` (`0x2`) on `b58eb3ca6ee46427` sites `1..6, 8`
/// (`mask == 0x58`) so DXR 1.1 hardware honors BLAS `GEOMETRY_FLAG_OPAQUE`
/// (`LARP_RT_LEAF_OPAQUE`). Alpha-cutout foliage remains non-opaque in the BLAS
/// and still enters the candidate loop. Verified Wave 10C: `-72.2%` candidates,
/// `-31.7%` (`-1.21 ms/dispatch`) on `b58eb3ca`, `visual-guard ab -Hudless` clean,
/// `A-B-A-B` `PresentMon 1440p`: `1% Low +2.05`, `p99 -4.13 ms` (non-overlapping).
fn rq_honor_opaque_b58e() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RQ_HONOR_OPAQUE")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Iteration cap on opaque `RayQuery::Proceed` loops (`S4`, ReVIctory):
/// `LARP_RQ_PROCEED_CAP` (default `512`; `0` = uncapped).
fn rq_proceed_cap() -> u32 {
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_RQ_PROCEED_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(512)
    })
}

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    clamp_tmin: bool,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        if sites::host_no_rt() {
            return self.synthetic_missed(inst, b, i, s, site);
        }
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write_placed(inst, Reg::V(s.spare + k), zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                if super::super::by_hash::checkerboard_needs_depth_border() {
                    self.init_checkerboard_depth_border();
                }
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, q.hit, q.t)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// Clean synthetic miss path for `sites::host_no_rt()` (`NM-0c`, clean-room after
    /// `cicicitroen/pascal-gtx10` & `CheatoOfficial/pascalvodka`, GPL-3.0-or-later):
    /// emits zero `RayQuery` instructions, binds no TLAS, and leaves `SFI0_RAYTRACING_1_1` clear.
    fn synthetic_missed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let zero = self.s.m.i32(0);
        let mut regs = Vec::new();
        let mut vals = Vec::new();
        let guard = match s.kind {
            Kind::Init | Kind::Trace | Kind::Commit => return Ok(()),
            Kind::Proceed => {
                self.write_placed(inst, s.proceed(), zero, None);
                return Ok(());
            }
            Kind::Query | Kind::Committed => {
                let guard = self.guard(b, i)?;
                for &(reg, meaning) in site.outputs {
                    let v = match meaning {
                        Meaning::Hit | Meaning::Instance | Meaning::Zero => zero,
                        Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ => {
                            let entry = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                            self.i32_of(entry)?
                        }
                        Meaning::T => return Err("an output a missed query cannot give"),
                    };
                    regs.push(Reg::V(reg));
                    vals.push(v);
                }
                if s.kind == Kind::Committed {
                    for reg in s.committed_fields() {
                        regs.push(reg);
                        vals.push(zero);
                    }
                }
                guard
            }
            Kind::Candidate => {
                let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
                let guard = self.guard(b, i)?;
                for &(reg, _) in body.candidates {
                    regs.push(Reg::V(reg));
                    vals.push(zero);
                }
                for reg in s.candidate_fields() {
                    regs.push(reg);
                    vals.push(zero);
                }
                guard
            }
        };
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Initializes `CS_TraceShadowRays_Checkerboard`'s depth-rejected tile-edge border words
    /// (LDS bytes 2036..2051 = dwords 509..512) to f16 +inf (`0x7c00_7c00`) once in the entry
    /// block when the console ray-traversal loop is replaced by an inline ray query.
    fn init_checkerboard_depth_border(&mut self) {
        use super::super::by_hash::{CHECKERBOARD_DEPTH_BORDER_INF, CHECKERBOARD_DEPTH_BORDER_WORD};
        if self.checkerboard_border_done
            || self.s.lds_dwords < CHECKERBOARD_DEPTH_BORDER_WORD + 4
        {
            return;
        }
        self.checkerboard_border_done = true;
        let e = self.s.entry;
        let lds = self.s.lds();
        let inf = self.s.m.i32(CHECKERBOARD_DEPTH_BORDER_INF);
        for k in 0..4u32 {
            let idx = self.s.m.i32(CHECKERBOARD_DEPTH_BORDER_WORD + k);
            let ptr = self.s.m.element(e, lds, idx);
            let _ = self.s.m.atomic(e, Rmw::Xchg, ptr, inf);
        }
        self.group_sync(e);
    }

    /// The value of output `reg` with this meaning after the query: `hit` and the committed
    /// t (when the site gives it), the register's value at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, hit: V, t: Option<V>) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = inst.read(Reg::V(reg)).ok_or("an unread committed-t output")?;
                let entry = self.i32_of(entry)?;
                let t = t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// Returns a single shared entry-block `AllocateRayQuery` handle (allocated
    /// lazily with `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`), reused across sequential
    /// opaque ray-query sites so drivers allocate one traversal stack instead
    /// of one per site (`27-cnf-kittygasm` `ece40cb`).
    fn shared_ray_query(&mut self) -> V {
        if let Some(rq) = self.shared_rq {
            return rq;
        }
        let i32t = self.s.t.i32;
        let base_flags = self.s.m.i32(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(
            self.s.entry,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            178,
            &[base_flags],
        );
        self.shared_rq = Some(rq);
        rq
    }

    /// Reads dynamic `SsaU32::Reg` operands for `flags` and `mask` in `self.cur` (before
    /// branching into `trace`, which `self.cur` strictly dominates).
    fn read_dyn_flags_and_mask(
        &mut self,
        inst: &Inst,
        dyn_ssa: Option<DynamicSsa>,
    ) -> Result<(Option<V>, Option<(V, bool)>), Why> {
        let Some(ssa) = dyn_ssa else {
            return Ok((None, None));
        };
        let dyn_flags = match ssa.flags {
            SsaU32::Reg(r) => {
                let v = inst.read(r).ok_or("an unread ray flags register")?;
                Some(self.i32_of(v)?)
            }
            SsaU32::Const(_) => None,
        };
        let dyn_mask = match ssa.mask {
            SsaU32::Reg(r) => {
                let v = inst.read(r).ok_or("an unread ray mask register")?;
                Some((self.i32_of(v)?, ssa.mask_shifted_24))
            }
            SsaU32::Const(_) => None,
        };
        Ok((dyn_flags, dyn_mask))
    }

    /// Emits `TraceRayInline` ray flags in `blk`: `static_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`,
    /// ORed with bitwise IEEE-754 cull-multiplier flags when `dyn_flags` is present (zero `fcmp`).
    fn emit_ray_flags(&mut self, blk: usize, static_flags: u32, dyn_flags: Option<V>) -> V {
        emit_dynamic_ray_flags(&mut self.s, blk, static_flags, dyn_flags)
    }

    /// Emits `TraceRayInline` 8-bit instance inclusion mask in `blk`.
    fn emit_ray_mask(&mut self, blk: usize, static_mask: u32, dyn_mask: Option<(V, bool)>) -> V {
        emit_dynamic_ray_mask(&mut self.s, blk, static_mask, dyn_mask)
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, tmax, origin, direction, tmin, clamp_tmin, ray: _ } = self.site_ray(inst, s, site)?;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let dyn_ssa = sites::dynamic_ssa(s.site);
        let flags_static = dyn_ssa.map_or(site.flags, |d| d.flags_static);
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let (dyn_flags, dyn_mask) = self.read_dyn_flags_and_mask(inst, dyn_ssa)?;
        let c = self.cur;
        let (valid, tmin, tmax) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let raw_flags = if rq_honor_opaque_b58e()
            && super::super::by_hash::current_hash() == 0xb58e_b3ca_6ee4_6427
            && site.mask == 0x58
        {
            flags_static & !0x2
        } else {
            flags_static
        };
        let alloc_flags = self.s.m.i32(raw_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = if self.ray_queries.is_empty() {
            self.shared_ray_query()
        } else {
            self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags])
        };
        let flags = self.emit_ray_flags(trace, raw_flags, dyn_flags);
        let mask = self.emit_ray_mask(trace, site.mask, dyn_mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(walk));
        // Every candidate is an opaque triangle: nothing to decide between the steps.
        // Cap Proceed iterations via LARP_RQ_PROCEED_CAP (S4, default 512) to prevent GPU TDRs.
        let cap = rq_proceed_cap();
        if flags_static & 1 != 0 {
            // Static `RAY_FLAG_FORCE_OPAQUE` + `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`:
            // DXR 1.1 guarantees `Proceed()` finishes traversal on the very first call
            // with zero non-opaque candidates, eliminating the 512-iter PHI loop & abort block.
            let _ = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
            self.s.m.terminate(walk, Term::Br(done));
        } else if cap > 0 {
            let (cont, abort_blk) = (self.s.m.new_block(), self.s.m.new_block());
            let zero_i = self.s.m.i32(0);
            let one_i = self.s.m.i32(1);
            let cap_v = self.s.m.i32(cap);
            let iter = self.s.m.phi(walk, i32t);
            let more = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
            self.s.m.terminate(walk, Term::CondBr(more, cont, done));
            let next = self.s.m.bin(cont, Bin::Add, iter, one_i);
            let under = self.s.m.cmp(cont, pred::IULT, next, cap_v);
            self.s.m.terminate(cont, Term::CondBr(under, walk, abort_blk));
            self.s.m.set_phi(iter, vec![(zero_i, trace), (next, cont)]);
            self.s.op(abort_blk, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
            self.s.m.terminate(abort_blk, Term::Br(done));
        } else {
            let more = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
            self.s.m.terminate(walk, Term::CondBr(more, walk, done));
        }
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        let (phi, phi_t) = if site.needs_t() {
            // V7-A3: execute CommittedRayT (op 200) strictly inside the hit-guarded block
            // across all vendors (including NVIDIA) so no GPU invokes it on a miss.
            let read_hit = self.s.m.new_block();
            self.s.m.terminate(done, Term::CondBr(hit, read_hit, join));
            let t = self.s.op(read_hit, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            self.s.m.terminate(read_hit, Term::Br(join));
            let tru = self.s.m.bool(true);
            let phi = self.s.m.phi(join, i1);
            self.s.m.set_phi(phi, vec![(tru, read_hit), (fls, done), (fls, c)]);
            let phi_t = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi_t, vec![(t, read_hit), (no_t, done), (no_t, c)]);
            (phi, Some(phi_t))
        } else {
            self.s.m.terminate(done, Term::Br(join));
            let phi = self.s.m.phi(join, i1);
            self.s.m.set_phi(phi, vec![(hit, done), (fls, c)]);
            (phi, None)
        };
        self.cur = join;
        let mut values = vec![(phi, fls)];
        if let Some(phi_t) = phi_t {
            values.push((phi_t, no_t));
        }
        let out = self.end_guarded(gate, &values);
        Ok(Traced { hit: out[0], t: phi_t.map(|_| out[1]) })
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
        // user-data dword tells the host which view that is.
        let (slot, dword) = self.rtas_view(site.view)?;
        self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
        let handle = self.s.rtas_handle(SLOT_RTAS + k as u8);
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        let clamp_tmin = !matches!(site.tmin, Tmin::Const(f) if !f.is_nan() && f >= 0.0 && !f.is_sign_negative());
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            clamp_tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
        })
    }

    /// Whether the ray is valid (every input ordered, `max(tmin, 0.0) <= tmax`), along with
    /// non-negative `tmin` so `0.0 <= TMin <= TMax` holds unconditionally at bit level even
    /// under subnormal FTZ (`larpcity/larp#4550`), and `tmax` with `+Inf` (`0x7F80_0000`)
    /// clamped to `f32::MAX` (`0x7F7F_FFFF`) (`WL-D1`).
    fn ray_valid(&mut self, tmin: V, clamp_tmin: bool, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, clamp_tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, tmax, origin, direction, tmin, clamp_tmin, mut ray } = self.site_ray(inst, s, site)?;
        let dyn_ssa = sites::dynamic_ssa(s.site);
        let flags_static = dyn_ssa.map_or(site.flags, |d| d.flags_static);
        let (dyn_flags, dyn_mask) = self.read_dyn_flags_and_mask(inst, dyn_ssa)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let raw_flags = if rq_honor_opaque_b58e()
            && super::super::by_hash::current_hash() == 0xb58e_b3ca_6ee4_6427
            && site.mask == 0x58
        {
            flags_static & !0x2
        } else {
            flags_static
        };
        let alloc_flags = self.s.m.i32(raw_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[alloc_flags]);
        let (valid, tmin, tmax) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        ray[6] = self.as_int(tmin);
        ray[7] = self.as_int(tmax);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let flags = self.emit_ray_flags(trace, raw_flags, dyn_flags);
        let mask = self.emit_ray_mask(trace, site.mask, dyn_mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        if sites::counted() && !sites::is_dynamic(s.site) {
            self.body_count(trace, s, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let mut into = vec![(fls, c), (more, step)];
        if sites::counted() && !sites::is_dynamic(s.site) {
            let count = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, count, join));
            self.body_count(count, s, 1);
            self.s.m.terminate(count, Term::Br(join));
            into.push((more, count));
        } else {
            self.s.m.terminate(step, Term::Br(join));
        }
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> Vec<V> {
        emit_query_fields(&mut self.s, c, rq, committed)
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        emit_query_barycentrics(&mut self.s, c, rq, committed)
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let needs_t = body.candidates.iter().any(|o| o.1 == Meaning::T);
        let needs_front = body.candidates.iter().any(|o| o.1 == Meaning::HitKind);
        let t = needs_t.then(|| self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]));
        let front = needs_front.then(|| self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]));
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t.ok_or("candidate t not read")?),
                Meaning::HitKind => self.hit_kind(c, front.ok_or("candidate front not read")?),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        let cand_fields: Vec<Reg> = s.candidate_fields().into_iter().collect();
        if !cand_fields.is_empty() {
            for (reg, v) in cand_fields.into_iter().zip(self.query_fields(c, rq, false)) {
                regs.push(reg);
                values.push((v, zero));
            }
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() && !sites::is_dynamic(s.site) {
            self.body_count(commit, s, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    /// Reads committed ray-query state only for traced lanes (`run`), and branches on
    /// `COMMITTED_TRIANGLE_HIT` before reading ALL committed getters including `CommittedRayT`
    /// (`entry -> test -> read -> join`) across all vendors including NVIDIA (`V7-A3`).
    /// On a miss, only `CommittedStatus` (184) executes; `CommittedRayT` (200),
    /// `CommittedTriangleFrontFace` (192), barycentrics (194), and instance/geometry/primitive
    /// getters (207-210, 215) execute strictly inside the hit-guarded block (`04-jaxe` `6a57cb3`).
    fn committed_record(
        &mut self,
        entry: usize,
        run: V,
        rq: V,
        needs_t: bool,
        needs_front: bool,
        needs_geometry: bool,
        needs_bary: bool,
        needs_fields: bool,
    ) -> (usize, Vec<V>) {
        emit_committed_record(
            &mut self.s,
            entry,
            run,
            rq,
            needs_t,
            needs_front,
            needs_geometry,
            needs_bary,
            needs_fields,
        )
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let i32t = self.s.t.i32;
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let counted = sites::counted() && !sites::is_dynamic(s.site);
        let needs_t = counted || site.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry);
        let needs_front = counted || site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let commit_fields: Vec<Reg> = s.committed_fields().into_iter().collect();
        let needs_fields = counted || !commit_fields.is_empty();
        let (j, out) = self.committed_record(c, run, rq, needs_t, needs_front, counted, needs_bary, needs_fields);
        self.cur = j;
        let (fls, zero, one) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.i32(1));
        let mut cursor = 0usize;
        let hit = out[cursor];
        cursor += 1;
        let t = needs_t.then(|| {
            let v = self.as_int(out[cursor]);
            cursor += 1;
            v
        });
        let front = needs_front.then(|| {
            let v = out[cursor];
            cursor += 1;
            v
        });
        let geometry = if counted {
            let v = out[cursor];
            cursor += 1;
            v
        } else {
            zero
        };
        let bary_count = 2 * usize::from(needs_bary);
        let bary: Vec<V> = out[cursor..cursor + bary_count].iter().map(|&v| self.as_int(v)).collect();
        cursor += bary_count;
        let fields: Vec<V> = out[cursor..].to_vec();
        let kind = front.map(|f| self.hit_kind(j, f));
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t.ok_or("committed t not read")?, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind.ok_or("committed hit kind not read")?, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(commit_fields);
        vals.extend(fields.iter().copied());
        if counted {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if s.site < SAMPLE_SITES {
                let front_i = self.s.m.cast(after, Cast::ZExt, front.unwrap_or(fls), i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t.unwrap_or(zero), index, id, geometry, primitive, front_i, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

/// Reads committed ray-query state only for traced lanes (`run`), and branches on
/// `COMMITTED_TRIANGLE_HIT` before reading ALL committed getters including `CommittedRayT`
/// (`entry -> test -> read -> join`) across all vendors including NVIDIA (`V7-A3`).
fn emit_committed_record(
    s: &mut crate::emit::shader::Shader,
    entry: usize,
    run: V,
    rq: V,
    needs_t: bool,
    needs_front: bool,
    needs_geometry: bool,
    needs_bary: bool,
    needs_fields: bool,
) -> (usize, Vec<V>) {
    let test = s.m.new_block();
    let join = s.m.new_block();
    s.m.terminate(entry, Term::CondBr(run, test, join));
    let (i1, i32t, f32t) = (s.t.i1, s.t.i32, s.t.f32);
    let status = s.op(test, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
    // COMMITTED_TRIANGLE_HIT = 1
    let one = s.m.i32(1);
    let hit = s.m.cmp(test, pred::EQ, status, one);
    let (fls, tru, zero, no_t) = (
        s.m.bool(false),
        s.m.bool(true),
        s.m.i32(0),
        s.m.f32(0),
    );
    let needs_hit_getters = needs_t || needs_front || needs_geometry || needs_bary || needs_fields;
    let (read, values): (Option<usize>, Vec<(V, V, V)>) = if needs_hit_getters {
        let read = s.m.new_block();
        s.m.terminate(test, Term::CondBr(hit, read, join));
        let mut values = vec![(tru, fls, fls)];
        if needs_t {
            // V7-A3: CommittedRayT (op 200) strictly inside the hit-guarded block.
            let t = s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            values.push((t, no_t, no_t));
        }
        if needs_front {
            let front = s.op(read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
            values.push((front, fls, fls));
        }
        if needs_geometry {
            let geometry = s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
            values.push((geometry, zero, zero));
        }
        if needs_bary {
            values.extend(emit_query_barycentrics(s, read, rq, true).map(|v| (v, no_t, no_t)));
        }
        if needs_fields {
            values.extend(emit_query_fields(s, read, rq, true).into_iter().map(|v| (v, zero, zero)));
        }
        s.m.terminate(read, Term::Br(join));
        (Some(read), values)
    } else {
        s.m.terminate(test, Term::Br(join));
        (None, vec![(hit, hit, fls)])
    };
    let mut out = Vec::with_capacity(values.len());
    for (on_hit, on_miss, untraced) in values {
        let phi = s.m.phi(join, s.m.type_of(on_hit));
        let incoming = match read {
            Some(read) => vec![(on_hit, read), (on_miss, test), (untraced, entry)],
            None => vec![(on_miss, test), (untraced, entry)],
        };
        s.m.set_phi(phi, incoming);
        out.push(phi);
    }
    (join, out)
}

fn emit_query_fields(s: &mut crate::emit::shader::Shader, c: usize, rq: V, committed: bool) -> Vec<V> {
    let i32t = s.t.i32;
    let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
    let mut out = Vec::with_capacity(ops.len());
    for (slot, &(candidate, commit)) in ops.iter().enumerate() {
        let op = if committed { commit } else { candidate };
        let mut v = s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
        if slot == 3 {
            let eight = s.m.i32(8);
            v = s.m.bin(c, Bin::Shl, v, eight);
        }
        out.push(v);
    }
    out
}

fn emit_query_barycentrics(s: &mut crate::emit::shader::Shader, c: usize, rq: V, committed: bool) -> [V; 2] {
    let f32t = s.t.f32;
    let op = if committed { 194 } else { 193 };
    let (i, j) = (s.m.i8(0), s.m.i8(1));
    let bi = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
    let bj = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
    [bi, bj]
}

/// Clamps `+Inf` (`0x7F80_0000`) `TMax` to `f32::MAX` (`0x7F7F_FFFF`) with a bitwise
/// IEEE-754 check (never SM6 `isfinite()`, never `fcmp`), preserving NaN, `-0.0`, `-Inf`,
/// and all finite values (`WL-D1`, `66-native-runtime-amd` `8752678a` `NR2`, GPL-3.0-or-later).
fn clamp_tmax_inf(s: &mut crate::emit::shader::Shader, c: usize, tmax: V) -> (V, V) {
    let i32t = s.t.i32;
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let fmax = s.m.i32(f32::MAX.to_bits());
    let raw_bits = s.m.cast(c, Cast::Bitcast, tmax, i32t);
    let is_pos_inf = s.m.cmp(c, pred::EQ, raw_bits, inf);
    let clamped_bits = s.m.select(c, is_pos_inf, fmax, raw_bits);
    let clamped_tmax = s.m.cast(c, Cast::Bitcast, clamped_bits, s.t.f32);
    (clamped_bits, clamped_tmax)
}

/// Checks that the ray is ordered (no NaN) and its non-negative lower bound fits inside TMax,
/// clamping `+Inf` `TMax` to `f32::MAX` (`WL-D1`) BEFORE ordering checks so `tmin == +Inf,
/// tmax == +Inf` is cleanly rejected instead of passing `TMin > TMax` to `TraceRayInline`.
/// Compares the endpoint bits so the guard agrees with the range passed to TraceRayInline
/// even when floating-point comparisons flush subnormals (`larpcity/larp#4550`), and uses
/// bit-exact integer NaN detection (`umax(bitcast(v) & 0x7FFF_FFFF) <= 0x7F80_0000`) instead
/// of `fcmp ord` so `Module::strict_fp_insts()` does not poison the entire ray-gen backward
/// cone across translated RayQuery shaders (`W8D-2` / `41-allan 5b3fdee`).
fn emit_ray_valid(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    tmin: V,
    clamp_tmin: bool,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
) -> (V, V, V) {
    let i32t = s.t.i32;
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let abs_mask = s.m.i32(0x7FFF_FFFF);
    let (max_bits, clamped_tmax) = clamp_tmax_inf(s, c, tmax);
    let neg_zero = s.m.i32((-0.0_f32).to_bits());
    let max_is_neg_zero = s.m.cmp(c, pred::EQ, max_bits, neg_zero);
    let (mut valid, clamped_tmin, mut max_abs): (V, V, Option<V>) =
        if !clamp_tmin && s.m.float_k(tmin).is_some_and(|v| v.to_bits() == 0) {
            // Most sites start at literal +0. Allowed TMax encodings are +0..=+inf, plus -0
            // (both positive and negative NaN encodings are > +inf and != -0, so rejected here).
            let non_negative = s.m.cmp(c, pred::IULE, max_bits, inf);
            (s.m.bin(c, Bin::Or, non_negative, max_is_neg_zero), tmin, None)
        } else {
            let zero = s.m.i32(0);
            let min_bits = s.m.cast(c, Cast::Bitcast, tmin, i32t);
            let (bits, clamped) = if clamp_tmin {
                let non_negative = s.m.cmp(c, pred::IULE, min_bits, inf);
                let bits = s.m.select(c, non_negative, min_bits, zero);
                (bits, s.m.cast(c, Cast::Bitcast, bits, s.t.f32))
            } else {
                (min_bits, tmin)
            };
            // A signed comparison rejects negative TMax, except that -0 is the same endpoint as +0.
            let max_key = s.m.select(c, max_is_neg_zero, zero, max_bits);
            let in_order = s.m.cmp(c, pred::SLE, bits, max_key);
            // Bit-exact non-NaN check on original `tmin` & `tmax` folded into `max_abs`.
            let min_mag = s.m.bin(c, Bin::And, min_bits, abs_mask);
            let max_mag = s.m.bin(c, Bin::And, max_bits, abs_mask);
            let endpoints_mag = s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[min_mag, max_mag]);
            (in_order, clamped, Some(endpoints_mag))
        };
    for &v in origin.iter().chain(&direction) {
        let bits = s.m.cast(c, Cast::Bitcast, v, i32t);
        let mag = s.m.bin(c, Bin::And, bits, abs_mask);
        max_abs = Some(match max_abs {
            None => mag,
            Some(acc) => s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[acc, mag]),
        });
    }
    if let Some(acc) = max_abs {
        let ordered = s.m.cmp(c, pred::IULE, acc, inf);
        valid = s.m.bin(c, Bin::And, valid, ordered);
    }
    (valid, clamped_tmin, clamped_tmax)
}

/// Encodes `TraceRayInline` ray flags with `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`).
/// When `dyn_flags` holds a runtime IEEE-754 float cull multiplier (`bvh_lift::discover_flags_ssa`),
/// converts `> 0.0` to `CULL_BACK_FACING_TRIANGLES` (`0x10`) and `< 0.0` to
/// `CULL_FRONT_FACING_TRIANGLES` (`0x20`) bitwise so `strict_fp_insts()` stays unpoisoned.
fn emit_dynamic_ray_flags(
    s: &mut crate::emit::shader::Shader,
    blk: usize,
    static_flags: u32,
    dyn_flags: Option<V>,
) -> V {
    let base = s.m.i32(static_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let Some(bits) = dyn_flags else {
        return base;
    };
    let one = s.m.i32(1);
    let neg_one = s.m.i32(0x8000_0001);
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let zero = s.m.i32(0);
    let cull_back_k = s.m.i32(CULL_BACK_FACING_TRIANGLES);
    let cull_front_k = s.m.i32(CULL_FRONT_FACING_TRIANGLES);
    let pos_key = s.m.bin(blk, Bin::Sub, bits, one);
    let is_pos = s.m.cmp(blk, pred::IULT, pos_key, inf);
    let neg_key = s.m.bin(blk, Bin::Sub, bits, neg_one);
    let is_neg = s.m.cmp(blk, pred::IULT, neg_key, inf);
    let cull_back = s.m.select(blk, is_pos, cull_back_k, zero);
    let cull_front = s.m.select(blk, is_neg, cull_front_k, zero);
    let cull = s.m.bin(blk, Bin::Or, cull_back, cull_front);
    s.m.bin(blk, Bin::Or, base, cull)
}

/// Encodes `TraceRayInline`'s 8-bit instance inclusion mask, shifting right by 24 when a
/// runtime SSA mask register was matched directly against raw instance header `+48` bits `24..31`.
fn emit_dynamic_ray_mask(
    s: &mut crate::emit::shader::Shader,
    blk: usize,
    static_mask: u32,
    dyn_mask: Option<(V, bool)>,
) -> V {
    match dyn_mask {
        Some((raw, true)) => {
            let s24 = s.m.i32(24);
            s.m.bin(blk, Bin::LShr, raw, s24)
        }
        Some((raw, false)) => {
            let mff = s.m.i32(0xFF);
            s.m.bin(blk, Bin::And, raw, mff)
        }
        None => s.m.i32(static_mask),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    #[test]
    fn dynamic_ray_flags_and_mask_emit_bitwise_without_fcmp() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let dyn_k = s.m.i32(1.0_f32.to_bits());
        let dyn_m = s.m.i32(0x4000_0000);
        let _f = emit_dynamic_ray_flags(&mut s, entry, 0x5, Some(dyn_k));
        let _m_hi = emit_dynamic_ray_mask(&mut s, entry, 0, Some((dyn_m, true)));
        let _m_lo = emit_dynamic_ray_mask(&mut s, entry, 0, Some((dyn_m, false)));
        s.m.terminate(entry, Term::Ret);
        let ir = s.m.print_ir();
        assert!(!ir.contains("fcmp"), "dynamic ray flags must not emit fcmp:\n{ir}");
        assert!(ir.contains("2139095040"), "expected +Inf (0x7F80_0000) bound:\n{ir}");
        assert!(ir.contains("-2147483647"), "expected 0x8000_0001 negative key:\n{ir}");
        assert!(ir.contains("LShr"), "expected LShr for shifted_24 mask:\n{ir}");
        assert!(ir.contains("Int(517)"), "expected static_flags(0x5) | 0x200 = 517:\n{ir}");
        assert!(ir.contains("Int(16)"), "expected CULL_BACK_FACING_TRIANGLES (0x10):\n{ir}");
        assert!(ir.contains("Int(32)"), "expected CULL_FRONT_FACING_TRIANGLES (0x20):\n{ir}");
    }

    /// Verifies `WL-D1`: `emit_ray_valid` clamps `+Inf` (`0x7F80_0000`) `TMax` to `f32::MAX`
    /// (`0x7F7F_FFFF`) with a bitwise IEEE-754 check (zero `fcmp`, zero `isfinite`) before
    /// `TraceRayInline`.
    #[test]
    fn emit_ray_valid_clamps_pos_inf_tmax_bitwise_without_isfinite() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let tmin = s.m.f32(0);
        let tmax_inf = s.m.f32(f32::INFINITY.to_bits());
        let origin = [s.m.f32(0); 3];
        let dir = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0_f32.to_bits())];
        let (_valid, _tmin_out, tmax_out) = emit_ray_valid(&mut s, entry, tmin, false, tmax_inf, origin, dir);
        let _ = tmax_out;
        let ir = s.m.print_ir();
        assert!(
            ir.contains("2139095040") || ir.contains("7f800000"),
            "expected bitwise +Inf (0x7F80_0000) check in IR:\n{ir}"
        );
        assert!(
            ir.contains("2139095039") || ir.contains("7f7fffff"),
            "expected f32::MAX (0x7F7F_FFFF) clamp target in IR:\n{ir}"
        );
        assert!(!ir.contains("fcmp"), "emit_ray_valid must not emit fcmp:\n{ir}");
        assert!(!ir.contains("isfinite"), "must never emit SM6 isfinite:\n{ir}");
    }

    /// Verifies `V7-A3`: real `emit_committed_record` places `CommittedRayT` (op 200) AND all
    /// other committed getters strictly inside the hit-guarded basic block across ALL vendors
    /// (including NVIDIA), never in the `CommittedStatus` (op 184) block. Also checks the
    /// `needs_t`-only path (`needs_front = needs_geometry = needs_bary = needs_fields = false`).
    #[test]
    fn committed_record_guards_committed_ray_t_and_all_getters_all_vendors() {
        for is_nvidia in [false, true] {
            for all_getters in [false, true] {
                let prev_nv = super::super::host_nvidia();
                super::super::set_host_nvidia(is_nvidia);
                let mut s = Shader::new(false);
                let entry = s.entry;
                let rq_flags = s.m.i32(0);
                let rq = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[rq_flags]);
                let run = s.m.bool(true);
                let (join, out) = emit_committed_record(
                    &mut s,
                    entry,
                    run,
                    rq,
                    true,
                    all_getters,
                    all_getters,
                    all_getters,
                    all_getters,
                );
                assert_eq!(out.len(), if all_getters { 11 } else { 2 });
                s.m.terminate(join, Term::Ret);
                let ir = s.m.print_ir();
                super::super::set_host_nvidia(prev_nv);

                // Parse constant value IDs printed by `Module::print_ir()` (`cN = tM Int(opcode)`).
                let const_id = |opcode: u32| -> Option<String> {
                    let needle = format!("Int({opcode})");
                    ir.lines().find_map(|line| {
                        let (lhs, rhs) = line.split_once(" = ")?;
                        if lhs.starts_with('c') && rhs.ends_with(&needle) {
                            Some(format!("Const({})", &lhs[1..]))
                        } else {
                            None
                        }
                    })
                };
                let blocks: Vec<&str> = ir.split("\nb").collect();
                let c184 = const_id(184).expect("const 184 (CommittedStatus)");
                let c200 = const_id(200).expect("const 200 (CommittedRayT)");
                let status_bb = blocks
                    .iter()
                    .find(|b| b.contains(&format!("[{c184},")) || b.contains(&format!("[{c184}]")))
                    .expect("op 184 block");
                assert!(
                    !status_bb.contains(&format!("[{c200},")) && !status_bb.contains(&format!("[{c200}]")),
                    "CommittedRayT (200) must NOT share block with CommittedStatus (184) (nvidia={is_nvidia}, all={all_getters}):\n{ir}"
                );
                assert!(
                    status_bb.contains("CondBr("),
                    "CommittedStatus (184) block must branch on hit before CommittedRayT:\n{ir}"
                );
                let t_bb = blocks
                    .iter()
                    .find(|b| b.contains(&format!("[{c200},")) || b.contains(&format!("[{c200}]")))
                    .expect("op 200 block");
                if all_getters {
                    for op in [192u32, 194, 207, 208, 209, 210, 215] {
                        let cop = const_id(op).unwrap_or_else(|| panic!("const {op} missing:\n{ir}"));
                        assert!(
                            t_bb.contains(&format!("[{cop},")) || t_bb.contains(&format!("[{cop}]")),
                            "missing committed getter op {op} ({cop}) in hit-guarded block:\n{ir}"
                        );
                    }
                }
            }
        }
    }
}
