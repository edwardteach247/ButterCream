//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Float algebra and
//! contraction require fast math. The other transformations are exact.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which). Adjacent raw dword reads can share one masked load
//!   when their byte addresses are provably consecutive.
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. Draw-invariant table reads and heap handles can also
//!   come from a common dominator outside the loop. A program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`INT_RANGE`]: redundant unsigned address clamps and masks are removed
//!   using integer bounds, and chains of integer casts collapse to one cast.
//! - [`IDIOMS`]: native bitfield and floating-point idioms, including
//!   keeping float bits in their original type through register joins.
//! - [`GUARDS`]: an ALU result used only on one side of a select does not
//!   need to preserve its inputs for lanes on the other side.
//! - [`WIDE`]: contiguous raw SRV loads within a write-free region coalesce
//!   into wide vector loads (up to 4 dwords), and 176-byte interval scan loops
//!   rewrite into Wave32 cooperative ballot scans.
//! - [`DOM_LOADS`]: raw SRV loads are reused across dominated blocks while
//!   every path between them preserves memory.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.
// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

mod bounded_loops;
mod cbv_remat;
pub(crate) mod foliage_mesh;
mod fpclass;
mod gfx_flow;
mod guarded_facts;
mod half_lanes;
mod lanes;
mod mesh_fold_v2;
pub(super) mod pressure;
pub(crate) mod scene;
mod signs;
mod trial;
mod widen;

pub(crate) use widen::widen_32_groups;
pub use scene::scene_opt_enabled;

/// [`crate::emit::widened_group`].
pub(crate) fn widened_group() -> Option<[u32; 3]> {
    widen::WIDENED.with(std::cell::Cell::get)
}

/// [`crate::emit::lane_reads_deduped`].
pub(crate) fn lane_reads_deduped() -> u32 {
    lanes::DEDUPED.with(std::cell::Cell::get)
}

/// Clears per-shader wave-4/W2E notes for a new shader.
pub(crate) fn reset_wave4_notes() {
    widen::WIDENED.with(|w| w.set(None));
    lanes::DEDUPED.with(|n| n.set(0));
}

/// Opt-in (`LARP_PS_UNIFORM_SKIP=1`, default OFF): gate pixel-shader select cones on
/// predicates strictly uniform including helper lanes, without `waveAnyTrue` (`20-tequila`
/// `960efe5`, W11D-9a).
pub(crate) fn ps_uniform_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_PS_UNIFORM_SKIP"))
}

/// Opt-in (`LARP_DEDUP_DISCARDS=1`, default OFF): drop `discard(false)` and duplicate
/// `dx.op.discard` calls with the exact same SSA predicate within one pixel-shader block
/// (`01-vodka` `b487da3`, W11D-9b).
fn dedup_discards_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_DEDUP_DISCARDS"))
}

/// Resolves effective pressure-budgeted loop hoisting with strict precedence:
/// explicit `sm_120` cliff cap > per-hash `ShaderTuneVec::pressure_hoist` > global switch (unless `GuaranteedReads`).
#[inline]
pub(super) fn resolve_pressure_hoist(
    cliff: bool,
    tune_ph: Option<bool>,
    global_ph: bool,
    tune_force_licm: bool,
) -> bool {
    cliff
        || match tune_ph {
            Some(v) => v,
            None => global_ph && !tune_force_licm,
        }
}

pub(super) const MEGA_LOOP_INSTS: usize = 1500;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, PACKED_HALF_STEPS,
    Term, Ty, TypeDef, V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, PS_USER_DATA_REG, ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_MEMORY, SLOT_SHIFTS,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES, SLOT_TABLES_PS, USER_DATA_SPACE,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// Reuse and coalesce reads within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Reuse immutable reads and place draw-invariant descriptor computations.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Unsigned address bounds and integer cast chains.
pub const INT_RANGE: u32 = 128;
/// Native bitfield, float classification, register join, lane and quad idioms.
pub const IDIOMS: u32 = 1024;
/// Eliminate redundant per-lane register selects by tracing guarded uses.
pub const GUARDS: u32 = 2048;
/// Coalesce contiguous raw SRV loads within a block/memory region and
/// rewrite cooperative interval scans.
pub const WIDE: u32 = 4096;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory.
pub const DOM_LOADS: u32 = 8192;
/// Monotone backward demand propagation of dominating branch/select/conjunction
/// facts (`larpcity/larp` #5974, opt-in; allocated on free bit `0x8_0000` so it
/// does not collide with `FAST_FP = 512` or `OPT_*` bits).
pub const GUARDED_FACTS: u32 = 0x8_0000;
/// Sound interval-based `v_mul_legacy_f32` zero-guard elimination (`27-cnf-kittygasm`).
pub const FINITE_MUL: u32 = 0x10_0000;
/// D2-1 (Atlas / C64 / `larpception` `b8164b8`): barrier necessity & refinement (CS & MS).
pub const BARRIER: u32 = 0x20_0000;
/// D2-2 (Atlas): proof-based LDS index range analysis & clamp elimination.
pub const LDSRANGE: u32 = 0x40_0000;
/// D2-3 (Atlas): wave64 split-wave uniform specialization & exchange elimination.
pub const WAVESPLIT: u32 = 0x80_0000;
/// D2-4 (Atlas / C65B): occupancy-capped descriptor hoisting & SRV load merging.
pub const DESCHOIST: u32 = 0x100_0000;
/// D2-5 (Atlas): effect-aware memory-barrier coalescing.
pub const MEMFENCE: u32 = 0x200_0000;
/// All D2 exact lifting passes (gated by `LARP_SHADER_D2`, default ON; `=0` disables).
pub const D2: u32 = BARRIER | LDSRANGE | WAVESPLIT | DESCHOIST | MEMFENCE;
/// Elide empty jump-only blocks (`Module::forward`, `17-revive` / `Edynu`), compute by default.
pub const JUMPS: u32 = 0x400_0000;
/// Opt-in: run [`JUMPS`] in programs of every stage, not only compute.
pub const JUMPS_ALL: u32 = 0x800_0000;
/// Duplicate side-entered loop tail joins into predecessors with 1/8 size-budget rollback
/// (`Module::tails`, `17-revive` / `Edynu`).
pub const TAILS: u32 = 0x1000_0000;
/// Loop-invariant code motion decoupled from [`REUSE`] with a cross-round per-loop hoist cap
/// (`17-revive` `b38a8d5`, GPL-3.0; bit `0x2000_0000` to avoid colliding with `IDIOMS = 1024`).
pub const LICM: u32 = 0x2000_0000;
/// Whole-module IEEE-754 float-class + finite-interval + zero-sign liveness stripping provably
/// unneeded `legacy_mul`, `max_min`, `fract`, `is_nan`, and `legacy1` guards bit-exact
/// (`funkyraptorzz/funk-larp` `81dbdb2` / `07b81e2`, GPL-3.0).
pub const FPCLASS: u32 = 0x4000_0000;
/// Inline `RayQuery` (`allocateRayQuery`) SSA liveness + dominator-order greedy handle coloring
/// (`funkyraptorzz/funk-larp` `6a8110c`, GPL-3.0).
pub const RAYQ: u32 = 0x8000_0000;
/// The passes over the module (default-enabled set).
pub const MODULE: u32 = DEAD
    | FOLD
    | REUSE
    | FACTS
    | LOADS
    | FIXED
    | INT_RANGE
    | IDIOMS
    | GUARDS
    | WIDE
    | DOM_LOADS
    | FINITE_MUL
    | JUMPS
    | TAILS
    | LICM
    | FPCLASS
    | RAYQ;
/// Every default-enabled pass.
pub const ALL: u32 = MODULE | FIRST;

/// True if `bits` encodes an IEEE-754 binary32 signaling NaN (`17-revive` `c443420`).
#[inline]
fn is_snan_f32(bits: u32) -> bool {
    bits & 0x7fc0_0000 == 0x7f80_0000 && bits & 0x003f_ffff != 0
}

/// True if `bits` encodes an IEEE-754 binary16 signaling NaN (`V3-5.4`).
#[inline]
pub(super) fn is_snan_f16(bits: u16) -> bool {
    bits & 0x7e00 == 0x7c00 && bits & 0x01ff != 0
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification;
/// `02-larpcity` `0a7a86bd`, W11D-7f).
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Evaluates an LLVM/DXIL float comparison predicate `p` on `x` and `y`,
/// optionally flushing IEEE subnormals to signed zero (`17-revive` `c443420`).
#[inline]
fn float_cmp_holds(p: u8, x: u32, y: u32, flush: bool) -> bool {
    let decode = |b: u32| {
        let f = f32::from_bits(b);
        if flush && f.is_subnormal() {
            if b & 0x8000_0000 != 0 { -0.0 } else { 0.0 }
        } else {
            f
        }
    };
    let (x, y) = (decode(x), decode(y));
    if x.is_nan() || y.is_nan() {
        p & 8 != 0
    } else {
        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
    }
}

/// Result of analyzing a `select(c, +0.0, x * y)` (`v_mul_legacy_f32`) guard.
enum LegacyGuard {
    Keep,
    Product,
    Only(V),
}

/// Summary returned by [`Module::optimise_with`] so `Shader::finish` can pick
/// the exact `IDxcOptimizer` pass list (Wave E.1: never run `-early-cse` after
/// `sink_and_rematerialize()`!).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OptSummary {
    pub used_sink_remat: bool,
    pub est_vgprs: usize,
    #[allow(dead_code)]
    pub peak_predicates: usize,
    pub has_rt_proceed: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct PressureProfile {
    est_vgprs: usize,
    loop_backedge_vgprs: usize,
    peak_predicates: usize,
    has_rt_proceed: bool,
}

/// Structural metadata supplied by `Shader::finish` to D2 & profile module passes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OptContext {
    pub is_compute: bool,
    pub is_mesh: bool,
    #[allow(dead_code)]
    pub pixel_stage: bool,
    pub threads: Option<[u32; 3]>,
    pub wave_size: Option<u32>,
    pub host_wave: u32,
    pub title_lds_dwords: u32,
    pub total_lds_dwords: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CseScope {
    AllCrossBlock,
    NoFixedCrossBlock,
    LocalPressureOps,
    AllBlockLocal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LicmMode {
    Full,
    CappedHeader12,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DescMode {
    Full,
    LoopOnly,
    CappedLoop4_2,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SinkRematMode {
    None,
    CrossBlockAndRemat,
    CrossBlockRematAndIntraBlock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OptConfig {
    cse: CseScope,
    dom_loads: bool,
    hoist_heap_handles: bool,
    licm: LicmMode,
    descriptors: DescMode,
    sink_remat: SinkRematMode,
    wide_shifted_loads: bool,
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// Native 16-bit shader types (`half` or `i16`).
    pub native_16bit: bool,
    /// A `dx.op.discard`.
    pub discard: bool,
    /// A write through an unordered view: a store, an atomic, a counter
    /// update or sampler feedback.
    pub uav_writes: bool,
    /// A read of the input coverage (`dx.op.coverage`, `innerCoverage`).
    pub coverage_in: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    MemRead(usize, u32, Vec<V>),
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Read-only view of a [`Module`]'s tables needed for zero-allocation value-numbering
/// hashing and equality in [`InstSet`], matching [`Module::key_of`].
struct KeyCtx<'a> {
    insts: &'a [Inst],
    types: &'a [TypeDef],
    funcs: &'a [Func],
    consts: &'a [(Ty, Const)],
    fast_fp: bool,
}

impl KeyCtx<'_> {
    #[inline]
    fn bin_commutes(&self, op: Bin, ty: Ty) -> bool {
        matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
            && (matches!(self.types[ty.0 as usize], TypeDef::Int(_))
                || (self.fast_fp
                    && matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Half)))
    }

    #[inline]
    fn call_commutes(&self, f: u32, args: &[V]) -> bool {
        if args.len() < 3 {
            return false;
        }
        let opcode = match args[0] {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        };
        let name = self.funcs[f as usize].name.as_str();
        matches!(
            (name, args.len(), opcode),
            ("dx.op.binary.i32", 3, Some(37..=40)) | ("dx.op.tertiary.i32", 4, Some(48 | 49))
        ) || (self.fast_fp
            && matches!(
                (name, args.len(), opcode),
                ("dx.op.binary.f32", 3, Some(35 | 36)) | ("dx.op.tertiary.f32", 4, Some(46))
            ))
    }
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(ctx: &KeyCtx<'_>, i: u32) -> Option<u64> {
    let inst = &ctx.insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            let commutes = ctx.bin_commutes(*op, inst.ty);
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            if ctx.call_commutes(*f, args) && args[2] < args[1] {
                args[0].hash(&mut h);
                args[2].hash(&mut h);
                args[1].hash(&mut h);
                for a in &args[3..] {
                    a.hash(&mut h);
                }
            } else {
                for a in args {
                    a.hash(&mut h);
                }
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(ctx: &KeyCtx<'_>, a_idx: u32, b_idx: u32) -> bool {
    let ia = &ctx.insts[a_idx as usize];
    let ib = &ctx.insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = ctx.bin_commutes(*op1, ia.ty);
            let c2 = ctx.bin_commutes(*op2, ib.ty);
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => {
            if f1 != f2 || args1.len() != args2.len() {
                return false;
            }
            if ctx.call_commutes(*f1, args1) {
                let (a1, b1) = if args1[2] < args1[1] {
                    (args1[2], args1[1])
                } else {
                    (args1[1], args1[2])
                };
                let (a2, b2) = if args2[2] < args2[1] {
                    (args2[2], args2[1])
                } else {
                    (args2[1], args2[2])
                };
                args1[0] == args2[0] && a1 == a2 && b1 == b2 && args1[3..] == args2[3..]
            } else {
                args1 == args2
            }
        }
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, ctx: &KeyCtx<'_>, i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(ctx, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(ctx, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Annotate,
    Atomic64,
    Discard,
    UavWrite,
    Coverage,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) rpo: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
    pub(super) depth: Vec<usize>,
}

impl Tree {
    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a >= self.idom.len() || b >= self.idom.len() || self.idom[b] == usize::MAX {
            return false;
        }
        while self.depth[b] > self.depth[a] {
            b = self.idom[b];
        }
        a == b
    }
    pub(super) fn common(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    /// The block dominating a natural loop from outside, for each member
    /// of that loop. If loops nest, use the outermost one.
    pub(super) fn loop_preheaders(&self) -> Vec<Option<usize>> {
        let mut headers = vec![None::<usize>; self.preds.len()];
        let mut seen = vec![usize::MAX; self.preds.len()];
        for &header in &self.order[1..] {
            let mut stack = Vec::new();
            for &tail in &self.preds[header] {
                if self.common(header, tail) == header {
                    stack.push(tail);
                }
            }
            if stack.is_empty() {
                continue;
            }
            stack.push(header);
            while let Some(b) = stack.pop() {
                if seen[b] == header {
                    continue;
                }
                seen[b] = header;
                if headers[b].is_none_or(|old| self.depth[header] < self.depth[old]) {
                    headers[b] = Some(header);
                }
                if b != header {
                    stack.extend(&self.preds[b]);
                }
            }
        }
        headers
            .into_iter()
            .map(|h| h.map(|h| self.idom[h]))
            .collect()
    }
}

struct RawRead {
    inst: u32,
    func: u32,
    handle: V,
    align: V,
    terms: Vec<V>,
    offset: u32,
    width: u32,
}

/// A value number for a draw-invariant expression.
struct DescriptorValue {
    inst: u32,
    common: usize,
    move_to: Option<usize>,
    across_blocks: bool,
}

/// Whether block `a` dominates block `b` (both reached; see [`Tree::idom`]).
pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    loop {
        if b == a {
            return true;
        }
        if b == 0 {
            return false;
        }
        let d = idom[b];
        if d == b || d == usize::MAX {
            return false;
        }
        b = d;
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence (`larpcity/larp` #5929):
/// symmetric predicates order operands `a <= b`, and greater-than predicates
/// flip to less-than by swapping `(a, b)`. Preserves IEEE-754 NaN semantics for
/// every float predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
pub(super) fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        pred::SLT => pred::SGE,
        _ => {
            debug_assert!(false, "unexpected icmp predicate {p}");
            pred::SGE
        }
    }
}

type FxHashSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FxHasher>>;

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
    or_pairs: FxHashSet<(V, V)>,
    or_pairs_undo: Vec<(V, V)>,
    /// Provably tight unsigned upper bounds learned from dominating branches (`G6`, VIctory-xmem).
    upper: FxHashMap<V, u32>,
    upper_undo: Vec<(V, Option<u32>)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
            or_pairs: FxHashSet::default(),
            or_pairs_undo: Vec::new(),
            upper: FxHashMap::default(),
            upper_undo: Vec::new(),
        }
    }

    fn pair_key(a: V, b: V) -> (V, V) {
        if a <= b { (a, b) } else { (b, a) }
    }

    fn record_or_pair(&mut self, a: V, b: V) {
        if a == b {
            return;
        }
        let key = Self::pair_key(a, b);
        if self.or_pairs.insert(key) {
            self.or_pairs_undo.push(key);
        }
    }

    fn has_or_pair(&self, a: V, b: V) -> bool {
        self.or_pairs.contains(&Self::pair_key(a, b))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Demand {
    #[default]
    Unused,
    When(V, bool),
    Always,
}

impl Demand {
    fn record(self, demands: &mut [Self], operand: V) {
        if let V::Inst(i) = operand {
            let previous = &mut demands[i as usize];
            if *previous == Self::Unused {
                *previous = self;
            } else if *previous != self && self != Self::Unused {
                *previous = Self::Always;
            }
        }
    }
}

pub(super) fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
pub(super) fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// Parses an opt-in environment switch: strictly OFF by default unless set to
/// `1`, `on`, `true`, or `yes` (case-insensitive, trimmed).
pub(crate) fn env_switch_opt_in(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// Opt-in (`LARP_OPT_LDG128_EXT=1`, default OFF): promote `rawBufferLoad`/`rawBufferStore`
/// alignment `4|8 -> 8|16` for heap raw views (and `SLOT_MEMORY` `.v2` loads to `8`) when
/// `low_zero_bits` proves offset alignment (`48-amer` `77c3047` / Antrean 3 #2, W11D-8).
fn opt_ldg128_ext() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_OPT_LDG128_EXT"))
}

/// Opt-in (`LARP_OPT_LDG128_ROOT_SRV=1`, default OFF): additionally allow 16 B root-SRV
/// alignment promotion under `LARP_OPT_LDG128_EXT`. Kept separate and off by default because
/// D3D12 only guarantees 4 B base alignment for root SRVs (unlike 16 B for heap raw views).
fn opt_ldg128_root_srv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_switch_opt_in("LARP_OPT_LDG128_ROOT_SRV"))
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change its own lane index.
        Some(Attr::ReadOnly)
            if name == "waveGetLaneIndex"
                || name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

const RAW_RUN_LIMIT: u64 = 0x7FFF_FFB0;

impl Module {
    /// Whether an `f32` value `x` being narrowed via `fptrunc` to `half` still needs the
    /// 10-instruction NaN-payload preservation sequence (`02-larpcity` `0a7a86bd`, W11D-7f).
    ///
    /// Returns `false` (skipping both the 10-op sequence and the `fcmp uno` that would
    /// otherwise poison [`Self::strict_fp_insts`]) whenever `x` is provably finite (`bounded`),
    /// `nan_guard`-sanitized, or produced by float arithmetic / filtering / `dot*` / cycle-safe
    /// loop accumulators (which never carry an arbitrary loaded NaN payload). Returns `true`
    /// for raw memory/cbuffer/input loads so bit-packed RAGE NaN payloads remain exact.
    pub(crate) fn f32_needs_f16_nan_payload_guard(&self, x: V) -> bool {
        let mut visiting = Vec::new();
        let mut steps = PACKED_HALF_STEPS;
        !self.f32_no_nan_payload_within(x, &mut visiting, &mut steps)
    }

    fn f32_no_nan_payload_within(&self, x: V, visiting: &mut Vec<u32>, steps: &mut u32) -> bool {
        let Some(left) = steps.checked_sub(1) else {
            return false;
        };
        *steps = left;
        let V::Inst(i) = x else {
            return self.float_k(x).is_some_and(|k| !k.is_nan());
        };
        if visiting.contains(&i) {
            return true;
        }
        // Provably finite floats can never be NaN, so `fcmp uno f, f` is statically false.
        if self.bounded(x, 8).is_some() {
            return true;
        }
        let is_sign_mask = |v: V| matches!(self.int_k(v), Some((_, 0x7FFF_FFFF | 0x8000_0000)));
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, y) => self.f32_no_nan_payload_within(*y, visiting, steps),
            Op::Cast(op, _) => {
                matches!(op, Cast::FpExt | Cast::FpTrunc | Cast::SiToFp | Cast::UiToFp)
            }
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => {
                if is_sign_mask(*b) {
                    self.f32_no_nan_payload_within(*a, visiting, steps)
                } else if is_sign_mask(*a) {
                    self.f32_no_nan_payload_within(*b, visiting, steps)
                } else {
                    false
                }
            }
            Op::Bin(Bin::Sub, a, b)
                if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                    && self.float_k(*a).is_some_and(|k| k.to_bits() == 0x8000_0000) =>
            {
                self.f32_no_nan_payload_within(*b, visiting, steps)
            }
            Op::Bin(..) => {
                matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
            }
            Op::Select(cond, a, b) => {
                // `Select(UNO(y, y), safe, y)` or `Select(ORD(y, y), y, safe)` (`nan_guard`):
                // when `y` is NaN, the safe arm is chosen, so `y` cannot pass a NaN payload out.
                if let V::Inst(ci) = *cond {
                    match self.insts[ci as usize].op {
                        Op::Cmp(pred::UNO, y, z) if y == z && *b == y => {
                            return self.f32_no_nan_payload_within(*a, visiting, steps);
                        }
                        Op::Cmp(pred::ORD, y, z) if y == z && *a == y => {
                            return self.f32_no_nan_payload_within(*b, visiting, steps);
                        }
                        _ => {}
                    }
                }
                self.f32_no_nan_payload_within(*a, visiting, steps)
                    && self.f32_no_nan_payload_within(*b, visiting, steps)
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() {
                    return false;
                }
                visiting.push(i);
                let has_non_cycle = incoming
                    .iter()
                    .any(|&(y, _)| !matches!(y, V::Inst(yi) if visiting.contains(&yi)));
                let ok = has_non_cycle
                    && incoming
                        .iter()
                        .all(|&(y, _)| self.f32_no_nan_payload_within(y, visiting, steps));
                visiting.pop();
                ok
            }
            Op::Extract(y, _) => self.f32_no_nan_payload_within(*y, visiting, steps),
            Op::Call(f, args) => self.funcs[*f as usize]
                .name
                .strip_prefix("dx.op.")
                .is_some_and(|name| {
                    if name.starts_with("unary.f32")
                        && args.first().and_then(|&op| self.int_value(op)) == Some(6)
                    {
                        return args
                            .get(1)
                            .is_some_and(|&y| self.f32_no_nan_payload_within(y, visiting, steps));
                    }
                    [
                        "unary.f32",
                        "binary.f32",
                        "tertiary.f32",
                        "legacyF16ToF32",
                        "sample",
                        "dot2",
                        "dot3",
                        "dot4",
                    ]
                    .iter()
                    .any(|op| name.starts_with(op))
                }),
            _ => false,
        }
    }

    /// Re-wraps or folds native `half` `Add`/`Sub`/`Mul` and `tertiary.f16` FMad
    /// instructions when folding/constant-propagation turns an operand into `±0.0h`
    /// after lowering (`02-larpcity` `0a7a86bd`, W11D-7f).
    ///
    /// Skips exact IEEE identities (`x + -0.0h`, `x - +0.0h`) and LLVM canonical `fneg`
    /// (`-0.0h - x`, emitted for every negated half source in `half_hsrc`/`packed_hsrc`),
    /// lowers `FMad(a, b, -0.0h)` to 1-op `half` `Mul`, and respects `NSZ` (`0x08`) outside
    /// [`Self::strict_fp_insts`] on signed-zero-only guards while always preserving `0 * Inf = NaN`.
    fn guard_folded_half_zeros(&mut self) -> bool {
        if !self.types.iter().any(|t| matches!(t, TypeDef::Half)) {
            return false;
        }
        enum HalfZeroCand {
            Bin {
                op: Bin,
                zero_bits: u16,
                other: V,
                expect_neg_other: u16,
            },
            Fma {
                a: V,
                b: V,
                c: V,
            },
        }
        let const_half = |m: &Self, v: V| -> Option<u16> {
            let V::Const(c) = v else { return None };
            match m.consts[c as usize].1 {
                Const::Half(bits) => Some(bits),
                _ => None,
            }
        };
        let half_zero_op = |m: &Self, id: u32| -> Option<HalfZeroCand> {
            let inst = &m.insts[id as usize];
            if !matches!(m.types[inst.ty.0 as usize], TypeDef::Half) {
                return None;
            }
            match &inst.op {
                Op::Bin(op @ (Bin::Add | Bin::Sub | Bin::Mul), a, b) => {
                    let (op, a, b) = (*op, *a, *b);
                    let ka = const_half(m, a).filter(|k| (k & 0x7FFF) == 0);
                    let kb = const_half(m, b).filter(|k| (k & 0x7FFF) == 0);
                    match (op, ka, kb) {
                        (Bin::Mul, Some(k), _) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k,
                            other: b,
                            expect_neg_other: 0,
                        }),
                        (Bin::Mul, None, Some(k)) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k,
                            other: a,
                            expect_neg_other: 0,
                        }),
                        (Bin::Add, Some(k), _) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k,
                            other: b,
                            expect_neg_other: 0x8000,
                        }),
                        (Bin::Add, None, Some(k)) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k,
                            other: a,
                            expect_neg_other: 0x8000,
                        }),
                        (Bin::Sub, Some(k), _) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k,
                            other: b,
                            expect_neg_other: 0x0000,
                        }),
                        (Bin::Sub, None, Some(k)) => Some(HalfZeroCand::Bin {
                            op,
                            zero_bits: k ^ 0x8000,
                            other: a,
                            expect_neg_other: 0x8000,
                        }),
                        _ => None,
                    }
                }
                Op::Call(f, args)
                    if m.funcs[*f as usize].name == "dx.op.tertiary.f16"
                        && args.len() == 4
                        && m.int_value(args[0]) == Some(46) =>
                {
                    let (a, b, c) = (args[1], args[2], args[3]);
                    let has_zero = [a, b, c]
                        .into_iter()
                        .any(|v| const_half(m, v).is_some_and(|k| (k & 0x7FFF) == 0));
                    has_zero.then_some(HalfZeroCand::Fma { a, b, c })
                }
                _ => None,
            }
        };

        let mut candidates: FxHashMap<u32, HalfZeroCand> = FxHashMap::default();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Some(info) = half_zero_op(self, id) {
                    candidates.insert(id, info);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let strip_bitcast = |m: &Self, mut v: V| -> V {
            while let V::Inst(i) = v {
                if let Op::Cast(Cast::Bitcast, inner) = m.insts[i as usize].op {
                    v = inner;
                } else {
                    break;
                }
            }
            v
        };
        let is_half_zero_select = |m: &Self, user_id: u32, raw_id: u32, other: V| -> bool {
            let Op::Select(cond, _, f) = m.insts[user_id as usize].op else {
                return false;
            };
            if f != V::Inst(raw_id) {
                return false;
            }
            let V::Inst(ci) = cond else {
                return false;
            };
            let Op::Cmp(pred::EQ, x, y) = m.insts[ci as usize].op else {
                return false;
            };
            let tested = if m.int_k(y) == Some((16, 0)) {
                x
            } else if m.int_k(x) == Some((16, 0)) {
                y
            } else {
                return false;
            };
            let target = strip_bitcast(m, other);
            if strip_bitcast(m, tested) == target {
                return true;
            }
            if let V::Inst(ai) = tested
                && let Op::Bin(Bin::And, a0, a1) = m.insts[ai as usize].op
            {
                let unwrapped = if m.int_k(a1) == Some((16, 0x7FFF)) {
                    Some(a0)
                } else if m.int_k(a0) == Some((16, 0x7FFF)) {
                    Some(a1)
                } else {
                    None
                };
                if let Some(u) = unwrapped {
                    return strip_bitcast(m, u) == target;
                }
            }
            false
        };

        let mut unguarded_use: FxHashMap<u32, bool> = FxHashMap::default();
        let mut guard_selects: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &user_id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[user_id as usize].op, |v| {
                    if let V::Inst(target) = v
                        && let Some(cand) = candidates.get(&target)
                    {
                        match *cand {
                            HalfZeroCand::Bin { other, .. } => {
                                if is_half_zero_select(self, user_id, target, other) {
                                    guard_selects.insert(user_id);
                                } else {
                                    unguarded_use.insert(target, true);
                                }
                            }
                            HalfZeroCand::Fma { .. } => {
                                unguarded_use.insert(target, true);
                            }
                        }
                    }
                });
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term
                && let V::Inst(target) = c
                && candidates.contains_key(&target)
            {
                unguarded_use.insert(target, true);
            }
        }

        let nsz = self.fast_math_flags & 0x08 != 0;
        let strict_fp = nsz.then(|| self.strict_fp_insts());
        let allow_nsz = |id: u32| {
            nsz && !strict_fp
                .as_ref()
                .is_some_and(|s| s.get(id as usize).copied().unwrap_or(true))
        };

        let mut repl: FxHashMap<u32, V> = FxHashMap::default();
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            for id in body {
                self.blocks[b].body.push(id);
                let Some(cand) = candidates.get(&id) else {
                    continue;
                };
                if !unguarded_use.get(&id).copied().unwrap_or(false) {
                    continue;
                }
                let replacement = match *cand {
                    HalfZeroCand::Bin {
                        op,
                        zero_bits,
                        other,
                        expect_neg_other,
                    } => {
                        if op == Bin::Mul {
                            if let Some(ob) = const_half(self, other) {
                                self.f16(Self::fold_half_mul_zero(zero_bits, ob))
                            } else {
                                self.emit_half_mul_guard(b, zero_bits, other)
                            }
                        } else if let Some(ob) = const_half(self, other) {
                            if (ob & 0x7FFF) == 0 {
                                let bits = if zero_bits == 0x8000 && ob == expect_neg_other {
                                    0x8000
                                } else {
                                    0x0000
                                };
                                self.f16(bits)
                            } else {
                                continue;
                            }
                        } else if zero_bits == 0x8000 || allow_nsz(id) {
                            // `zero_bits == 0x8000` covers exact IEEE identities (`x + -0.0h`,
                            // `-0.0h + x`, `x - +0.0h`) and LLVM canonical `fneg` (`-0.0h - x`):
                            // even if folded by a driver, signed zero is preserved bit-for-bit.
                            // For `zero_bits == 0x0000`, `NSZ` outside `strict_fp_insts` makes
                            // signed zero insignificant.
                            continue;
                        } else {
                            let g = self.emit_half_zero_sum_guard(
                                b,
                                zero_bits,
                                other,
                                expect_neg_other,
                                V::Inst(id),
                            );
                            if let V::Inst(gid) = g {
                                guard_selects.insert(gid);
                            }
                            g
                        }
                    }
                    HalfZeroCand::Fma { a, b: fb_in, c } => {
                        let za = const_half(self, a).filter(|k| (k & 0x7FFF) == 0);
                        let zb = const_half(self, fb_in).filter(|k| (k & 0x7FFF) == 0);
                        let zc = const_half(self, c).filter(|k| (k & 0x7FFF) == 0);
                        if let (Some(ka), Some(kb), Some(kc)) = (
                            const_half(self, a),
                            const_half(self, fb_in),
                            const_half(self, c),
                        ) {
                            let r = f16_to_f32(ka).mul_add(f16_to_f32(kb), f16_to_f32(kc));
                            let bits = if r.is_nan() {
                                0x7E00
                            } else {
                                crate::emit::lower::half_bits(r.to_bits(), false) as u16
                            };
                            self.f16(bits)
                        } else if let Some((zero_bits, other)) =
                            za.map(|k| (k, fb_in)).or_else(|| zb.map(|k| (k, a)))
                        {
                            let prod = if let Some(ob) = const_half(self, other) {
                                self.f16(Self::fold_half_mul_zero(zero_bits, ob))
                            } else {
                                self.emit_half_mul_guard(b, zero_bits, other)
                            };
                            if let Some(cz) = zc
                                && cz == 0x0000
                                && !allow_nsz(id)
                            {
                                let raw = self.bin(b, Bin::Add, prod, c);
                                let g = self.emit_half_zero_sum_guard(b, cz, prod, 0x8000, raw);
                                if let V::Inst(gid) = g {
                                    guard_selects.insert(gid);
                                }
                                g
                            } else {
                                self.bin(b, Bin::Add, prod, c)
                            }
                        } else {
                            let cz = zc.expect("Fma candidate has a zero operand");
                            if cz == 0x8000 || allow_nsz(id) {
                                // `fma(a, b, -0.0h)` is bit-for-bit identical to `half Mul(a, b)`
                                // in IEEE-754 RNE (and `fma(a, b, +0.0h)` differs only on signed
                                // zero, which `NSZ` outside `strict_fp_insts` allows).
                                self.bin(b, Bin::Mul, a, fb_in)
                            } else {
                                let f32t = self.float();
                                let f16t = self.half();
                                let widen = |m: &mut Self, v: V| -> V {
                                    if let Some(k) = const_half(m, v)
                                        && (k & 0x7FFF) <= 0x7C00
                                    {
                                        m.f32(f16_to_f32(k).to_bits())
                                    } else {
                                        m.cast(b, Cast::FpExt, v, f32t)
                                    }
                                };
                                let (fa, fb) = (widen(self, a), widen(self, fb_in));
                                let prod32 = self.bin(b, Bin::Mul, fa, fb);
                                let h = self.cast(b, Cast::FpTrunc, prod32, f16t);
                                let i32t = self.int(32);
                                let bits = self.cast(b, Cast::Bitcast, prod32, i32t);
                                let neg0 = self.i32(0x8000_0000);
                                let is_neg0 = self.cmp(b, pred::EQ, bits, neg0);
                                let pos0 = self.f16(0x0000);
                                self.select(b, is_neg0, pos0, h)
                            }
                        }
                    }
                };
                repl.insert(id, replacement);
            }
        }
        if repl.is_empty() {
            return false;
        }
        let remap = |v: V| -> V {
            let mut cur = v;
            while let V::Inst(i) = cur {
                match repl.get(&i) {
                    Some(&next) => cur = next,
                    None => break,
                }
            }
            cur
        };
        for (idx, inst) in self.insts.iter_mut().enumerate() {
            if guard_selects.contains(&(idx as u32)) {
                continue;
            }
            map_operands(&mut inst.op, remap);
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, _, _)) = &mut blk.term {
                *c = remap(*c);
            }
        }
        true
    }

    /// Reads a `half` packed into a dword from where it was computed, preserving guarded NaN
    /// payloads (`02-larpcity` `0a7a86bd`, W11D-7f).
    ///
    /// Passes `keep_nan_payload = true` for both `Cast::Trunc` and `legacyF16ToF32` because
    /// `OPT_F16_WIDEN` lowers `legacyF16ToF32` to `trunc -> bitcast -> fpext` and raw 16-bit
    /// stores/integer ops also emit `trunc i32 -> i16` (`half_hsrc`/`packed_hsrc` already strip
    /// `narrowed_with_nan` for float arithmetic at lowering time). When `block_local` is true
    /// (`AllBlockLocal` profiles such as `AggressiveSinkRematWide`), restricts unpacking to the
    /// same block so 1 packed `i32` VGPR is never split into 2 live `half` VGPRs across blocks.
    fn unpack_halves(&mut self, block_local: bool) -> bool {
        if !self.types.iter().any(|t| matches!(t, TypeDef::Half)) {
            return false;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = b;
            }
        }
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let users: Vec<(u32, V, Cast)> = self.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match self.insts[id as usize].op {
                    Op::Cast(Cast::Trunc, x)
                        if self.int_bits(self.insts[id as usize].ty) == Some(16)
                            && self.int_bits(self.type_of(x)) == Some(32) =>
                    {
                        Some((id, x, Cast::Bitcast))
                    }
                    Op::Call(f, ref args)
                        if self.funcs[f as usize].name == "dx.op.legacyF16ToF32" =>
                    {
                        Some((id, args[1], Cast::FpExt))
                    }
                    _ => None,
                })
                .filter(|&(_, x, _)| matches!(x, V::Inst(_)))
                .collect();
            for (id, x, read) in users {
                let end = self.blocks[b].body.len();
                let half = self.packed_half_within(
                    b,
                    x,
                    false,
                    true,
                    None,
                    Some(&def_block),
                    block_local,
                    &mut { PACKED_HALF_STEPS },
                );
                let added = self.blocks[b].body.split_off(end);
                let Some(h @ V::Inst(_)) = half else {
                    continue;
                };
                if def_block.len() < self.insts.len() {
                    def_block.resize(self.insts.len(), usize::MAX);
                }
                for &aid in &added {
                    def_block[aid as usize] = b;
                }
                let body = &mut self.blocks[b].body;
                if let Some(at) = body.iter().position(|&i| i == id) {
                    body.splice(at..at, added);
                    self.insts[id as usize].op = Op::Cast(read, h);
                    changed = true;
                }
            }
        }
        changed
    }

    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg(test)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_with(passes, &OptContext::default());
    }

    /// Runs clean-up passes plus any requested D2 lifting passes ([`D2`], enabled
    /// by default via `LARP_SHADER_D2`) and per-shader `OptProfile` pressure tuning.
    pub(crate) fn optimise_with(&mut self, passes: u32, ctx: &OptContext) -> OptSummary {
        let mut p = super::pass::Pipeline::start(super::pass::Instrument::from_env(), self);
        self.allow_byte_loop = self.exact_mesh_counts
            && !self.lane_pairs
            && crate::emit::w4_byte_loop_for_current();
        self.cliff_cap = if crate::emit::w4_cliff() && !ctx.is_mesh && !self.lane_pairs {
            crate::emit::by_hash::tune_table::current_tune()
                .and_then(|tv| tv.sm120_latency_gprs)
                .and_then(|regs| pressure::cliff_cap(regs, ctx))
        } else {
            None
        };
        let profile = crate::emit::by_hash::current_opt_profile();
        let pressure = if passes & DEAD != 0 && !self.blocks.is_empty() {
            // V3-5.2 (triaged in Wave 5E): run `drop_dead_insts()` + local `FOLD`-only
            // (NO `REUSE`, NO cross-block CSE!) before measuring VGPR pressure so
            // `OptProfile::Aggressive` (`AllBlockLocal`) and `Balanced` (`LocalPressureOps`)
            // never have their pressure-relief CSE scope defeated by a pre-measure pass.
            p.run(self, "pre_drop_dead_insts", Self::drop_dead_insts);
            let pre_passes = passes & FOLD;
            if pre_passes != 0 {
                let pre_cfg = OptConfig {
                    cse: CseScope::AllBlockLocal,
                    dom_loads: false,
                    hoist_heap_handles: false,
                    licm: LicmMode::None,
                    descriptors: DescMode::None,
                    sink_remat: SinkRematMode::None,
                    wide_shifted_loads: false,
                };
                let mut pre_tree = None;
                if p.run(self, "pre_merge", |m| m.merge(pre_passes, pre_cfg, &mut pre_tree)) {
                    p.run(self, "pre_drop_dead_insts", Self::drop_dead_insts);
                }
            }
            self.compute_pressure_profile()
        } else {
            PressureProfile::default()
        };
        let cfg = self.opt_config_for(passes, profile, ctx, &pressure);
        let mut used_sink_remat = false;
        if passes & RAYQ != 0 {
            p.run(self, "coalesce_ray_queries", Self::coalesce_ray_queries);
        }
        if passes & ((MODULE & !DEAD & !WIDE & !JUMPS & !TAILS & !RAYQ) | GUARDED_FACTS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            // Keep the dominator tree across rounds until a pass changes the CFG.
            let mut tree = None;
            let mut hoisted_per_loop: FxHashMap<usize, usize> = FxHashMap::default();
            for _ in 0..6 {
                let mut changed = false;
                let mut cfg_changed = false;
                if passes & FOLD != 0 {
                    changed |= p.run(self, "factor_select_i1", Self::factor_select_i1);
                }
                changed |= p.run(self, "merge", |m| m.merge(passes, cfg, &mut tree));
                if passes & INT_RANGE != 0 {
                    changed |= p.run(self, "wrap_guards_to_max", Self::wrap_guards_to_max);
                }
                if passes & FPCLASS != 0 {
                    changed |= p.run(self, "fold_fp_classes", Self::fold_fp_classes);
                }
                // AMD-only jump threading for repeated tests behind "not found" joins
                // (`JAXE` `735b23a` / `17-revive`; `LARP_REPEATED_TESTS`, default `host_amd()`).
                if passes & FACTS != 0 && crate::emit::repeated_tests_enabled() {
                    let threaded = p.run(self, "thread", Self::thread);
                    cfg_changed |= threaded;
                    changed |= threaded;
                }
                if passes & GUARDED_FACTS != 0 {
                    changed |= p.run(self, "simplify_guarded_uses", Self::simplify_guarded_uses);
                }
                if passes & FOLD != 0 {
                    changed |= p.run(self, "simplify_select_trees", Self::simplify_select_trees);
                    changed |= p.run(self, "narrow_guarded_selects", Self::narrow_guarded_selects);
                    changed |= p.run(self, "branch_on_plain_conditions", Self::branch_on_plain_conditions);
                    if passes & IDIOMS != 0 {
                        changed |= p.run(self, "retype_float_joins", Self::retype_float_joins);
                    }
                    if passes & crate::emit::FAST_FP == 0 {
                        changed |= p.run(self, "guard_folded_half_zeros", Self::guard_folded_half_zeros);
                    }
                    changed |= p.run(self, "unpack_halves", |m| {
                        m.unpack_halves(cfg.cse == CseScope::AllBlockLocal)
                    });
                    let pruned = p.run(self, "prune", Self::prune);
                    cfg_changed |= pruned;
                    changed |= pruned;
                    let simplified = p.run(self, "simplify_cfg", |m| m.simplify_cfg(None));
                    cfg_changed |= simplified;
                    changed |= simplified;
                }
                if passes & (FIXED | FOLD | DEAD) == (FIXED | FOLD | DEAD) {
                    let folded = p.run(self, "fold_simple_diamonds", Self::fold_simple_diamonds);
                    cfg_changed |= folded;
                    changed |= folded;
                }
                if passes & WIDE != 0 {
                    if cfg.wide_shifted_loads {
                        changed |= p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or);
                    }
                    changed |= p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
                }
                if passes & LICM != 0 && cfg.licm != LicmMode::None {
                    let old_blocks = self.blocks.len();
                    let hoisted = p.run(self, "licm", |m| m.hoist_loop_invariant(cfg.licm, &mut hoisted_per_loop));
                    if self.blocks.len() != old_blocks {
                        cfg_changed = true;
                    }
                    changed |= hoisted;
                }
                if passes & REUSE != 0 && cfg.hoist_heap_handles {
                    changed |= p.run(self, "hoist_heap_handles", Self::hoist_heap_handles);
                }
                if passes & FOLD != 0 {
                    changed |= p.run(self, "fold_uniform_wave_reads", Self::fold_uniform_wave_reads);
                    let collapsed = p.run(self, "collapse_invariant_wave_waterfalls", Self::collapse_invariant_wave_waterfalls);
                    cfg_changed |= collapsed;
                    changed |= collapsed;
                }
                if passes & (FOLD | WIDE) == (FOLD | WIDE) {
                    let rewritten = p.run(self, "rewrite_interval_scan_loops", Self::rewrite_interval_scan_loops);
                    cfg_changed |= rewritten;
                    changed |= rewritten;
                }
                if cfg_changed {
                    tree = None;
                }
                if !changed {
                    break;
                }
            }
        } else if passes & WIDE != 0 {
            if cfg.wide_shifted_loads {
                p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or);
            }
            p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
        }
        if passes & (GUARDS | DEAD) == (GUARDS | DEAD) && !self.blocks.is_empty() {
            p.run(self, "drop_dead", Self::drop_dead);
            if p.run(self, "remove_guarded_selects", Self::remove_guarded_selects) {
                p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
            }
        }
        if passes & FIXED != 0 && cfg.descriptors != DescMode::None && !self.blocks.is_empty() {
            if passes & REUSE != 0
                && p.run(self, "reuse_descriptors", super::reuse::descriptors)
            {
                p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
            }
            p.run(self, "place_descriptors", |m| m.place_descriptors(cfg.descriptors));
            if passes & WIDE != 0 {
                p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
            }
        }
        if passes & (FIXED | FOLD | DEAD) == (FIXED | FOLD | DEAD) && !self.blocks.is_empty() {
            let _ = p.run(self, "fold_simple_diamonds", Self::fold_simple_diamonds);
        }
        // Provably bounded natural-loop guard elimination (`57-larp-more-better` / `Native-Runtime-AMD`, W9D+-2).
        if passes & (FOLD | DEAD) == (FOLD | DEAD)
            && crate::emit::bounded_loops_enabled()
            && !self.blocks.is_empty()
            && p.run(self, "strip_bounded_loop_guards", Self::strip_bounded_loop_guards)
        {
            for _ in 0..4 {
                let mut changed = p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
                if passes & FOLD != 0 {
                    changed |= p.run(self, "prune", Self::prune);
                    if passes & DEAD != 0 {
                        p.run(self, "drop_dead_insts", Self::drop_dead_insts);
                    }
                    changed |= p.run(self, "simplify_cfg", |m| m.simplify_cfg(None));
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & (IDIOMS | DEAD) == (IDIOMS | DEAD) {
            let mut post = p.run(self, "retype_float_joins", Self::retype_float_joins);
            if crate::emit::native_f16_ext_on() {
                post |= p.run(self, "retype_half_joins", Self::retype_half_joins);
            }
            if crate::emit::f16_ssa_enabled() {
                post |= p.run(self, "split_f16x2_joins", Self::split_f16x2_joins);
            }
            if post && passes & (FOLD | REUSE) != 0 {
                p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
            }
            if !self.whole_quad.is_empty() {
                p.run(self, "fold_quad_derivatives", Self::fold_quad_derivatives);
            }
        }
        if self.fast_fp
            && self.allow_fmad_contract
            && passes & (FOLD | DEAD) == (FOLD | DEAD)
        {
            p.run(self, "contract_non_strict_fmad", Self::contract_non_strict_fmad);
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) {
            p.run(self, "merge_linear_blocks", Self::merge_linear_blocks);
        }
        if passes & WIDE != 0 {
            if p.run(self, "reassociate_aligned_add_or", Self::reassociate_aligned_add_or) {
                p.run(self, "coalesce_raw_loads", Self::coalesce_raw_loads);
            }
        }
        if passes & LOADS != 0 {
            p.run(self, "coalesce_raw_reads", Self::coalesce_raw_reads);
        }
        if passes & GUARDS != 0 && passes & (REUSE | FIXED) != 0 {
            // Retyping and widening can expose matches after the first walk.
            p.run(self, "merge", |m| m.merge(passes & (REUSE | FIXED), cfg, &mut None));
        }
        if passes & REUSE != 0 && !self.blocks.is_empty() {
            if lanes::dedup_quad_lanes() {
                p.run(self, "dedup_lane_reads", |m| m.dedup_lane_reads() > 0);
            }
            if lanes::dedup_wave_reads() {
                p.run(
                    self,
                    "dedup_quad_and_wave_reads",
                    Self::dedup_quad_and_wave_reads,
                );
            }
        }
        if passes & (IDIOMS | DEAD) == (IDIOMS | DEAD) && crate::emit::f16native::expand() {
            p.run(self, "trim_packed_half_inputs", Self::trim_packed_half_inputs);
        }
        if passes & (LOADS | DEAD) == (LOADS | DEAD) {
            p.run(self, "narrow_raw_loads", Self::narrow_raw_loads);
        }
        if crate::emit::e3_uniform_viewid_enabled()
            && passes & FOLD != 0
            && !self.blocks.is_empty()
            && p.run(self, "pass_read_lane_elim", Self::pass_read_lane_elim)
        {
            p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
        }
        // `FINITE_MUL` (`27-cnf-kittygasm`) + `Mangrove` `spec.rs` sound proofs.
        let mut proof_changed = false;
        if passes & FINITE_MUL != 0 {
            proof_changed |= p.run(self, "simplify_legacy_mul", Self::simplify_legacy_mul);
        }
        if passes & FOLD != 0 && !self.blocks.is_empty() {
            if crate::emit::maxmin_prove_enabled() {
                proof_changed |= p.run(self, "prove_maxmin_fixes", |m| m.prove_maxmin_fixes().proven > 0);
            }
            if crate::emit::clamp_prove_enabled() {
                proof_changed |= p.run(self, "prove_clamps", |m| m.prove_clamps().proven > 0);
            }
        }
        if proof_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            p.run(self, "merge", |m| m.merge(passes, cfg, &mut None));
        }
        // D2 title-neutral exact lifting passes (Atlas Package / `larpception` `b8164b8`).
        if passes & D2 != 0 && !self.blocks.is_empty() {
            let mut d2_changed = false;
            if passes & WAVESPLIT != 0 {
                d2_changed |= p.run(self, "pass_wavesplit", |m| m.pass_wavesplit(ctx));
            }
            if passes & LDSRANGE != 0 {
                d2_changed |= p.run(self, "pass_ldsrange", |m| m.pass_ldsrange(ctx));
            }
            if passes & DESCHOIST != 0 {
                // Honor `OptProfile` (`NoHoist`/`Aggressive`): skip D2 loop handle hoisting
                // when pressure relief disabled descriptor/LICM hoisting, while keeping SRV merge.
                if cfg.descriptors != DescMode::None && cfg.licm != LicmMode::None {
                    let pv2 = crate::emit::w32_pressure_v2_enabled();
                    d2_changed |= p.run(self, "pass_deschoist", |m| m.pass_deschoist(ctx, pv2));
                } else {
                    d2_changed |= p.run(self, "deschoist_merge_srv_loads", |m| m.deschoist_merge_srv_loads(ctx));
                }
            }
            if passes & BARRIER != 0 {
                d2_changed |= p.run(self, "pass_barrier", |m| m.pass_barrier(ctx));
            }
            if passes & MEMFENCE != 0 {
                d2_changed |= p.run(self, "pass_memfence", |m| m.pass_memfence(ctx));
            }
            if d2_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                let mut tree = None;
                for _ in 0..4 {
                    let mut changed = p.run(self, "merge", |m| m.merge(passes, cfg, &mut tree));
                    let mut cfg_changed = false;
                    if passes & FOLD != 0 {
                        let pruned = p.run(self, "prune", Self::prune);
                        cfg_changed |= pruned;
                        changed |= pruned;
                    }
                    if cfg_changed {
                        tree = None;
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }
        if passes & JUMPS != 0 && !self.blocks.is_empty() {
            p.run(self, "forward", Self::forward);
        }
        if passes & DEAD != 0 {
            if ctx.pixel_stage && dedup_discards_enabled() {
                p.run(self, "dedup_discards", Self::dedup_discards);
            }
            if crate::emit::shader_signs_enabled() {
                p.run(self, "drop_zero_signs", Self::drop_zero_signs);
            }
            p.run(self, "drop_dead", Self::drop_dead);
            p.run(self, "dedup_barriers", Self::dedup_barriers);
            let cliff = self.cliff_cap.is_some();
            if !self.blocks.is_empty()
                && (crate::emit::demand_sink_exit_loads_on()
                    || (cliff && !crate::emit::demand_sink_explicitly_off()))
            {
                p.run(self, "demand_sink_exit_loads", |m| {
                    m.demand_sink_exit_loads(passes)
                });
            }
            if !self.blocks.is_empty() && crate::emit::sink_lca_enabled() && !cliff {
                p.run(self, "sink_to_lca", Self::sink_to_lca);
            }
            if !self.blocks.is_empty() && crate::emit::w32_cbv_remat_enabled() && !cliff {
                p.run(self, "pass_w32_cbv_remat", Self::pass_w32_cbv_remat);
            }
            if passes & JUMPS != 0 && !self.blocks.is_empty() {
                p.run(self, "forward", Self::forward);
            }
            if passes & REUSE != 0
                && cfg.sink_remat != SinkRematMode::None
                && !self.blocks.is_empty()
            {
                used_sink_remat = p.run(self, "sink_and_rematerialize", |m| m.sink_and_rematerialize(cfg.sink_remat));
                if used_sink_remat {
                    p.run(self, "drop_dead", Self::drop_dead);
                }
            }
            // Opt-in `Mangrove` live-range, latency, group & view-bases passes.
            if !self.blocks.is_empty() {
                let mut late_changed = false;
                let best = crate::emit::by_hash::recompile_best_current();
                if best & crate::emit::by_hash::BEST_MEETINGS != 0 {
                    late_changed |= p.run(self, "drop_meetings", |m| m.drop_meetings(false) > 0);
                }
                if best & crate::emit::by_hash::BEST_LOOP_READ != 0 {
                    late_changed |= p.run(self, "loop_reads", |m| m.loop_reads(false, false) > 0);
                }
                let sink_f = crate::emit::sink_forms();
                if sink_f != 0 {
                    late_changed |= p.run(self, "sink", |m| {
                        let s = m.sink(sink_f, false);
                        s.sunk + s.moved > 0
                    });
                }
                if crate::emit::load_spec_enabled()
                    || (best & crate::emit::by_hash::BEST_LOAD_SPEC != 0)
                {
                    late_changed |= p.run(self, "load_spec", |m| m.load_spec(false).moved > 0);
                }
                let pref_f = crate::emit::loop_prefetch_form();
                if pref_f != 0 {
                    for _ in 0..(if pref_f >= 3 { 1 } else { 3 }) {
                        if !p.run(self, "loop_prefetch", |m| m.loop_prefetch(false, u32::from(pref_f)).moved > 0) {
                            break;
                        }
                        late_changed = true;
                    }
                }
                let remat_f = crate::emit::remat_forms();
                if remat_f != 0 {
                    late_changed |= p.run(self, "remat", |m| m.remat(remat_f, false).made > 0);
                }
                let (run_bases, join_bases) = crate::emit::by_hash::view_bases_current();
                if run_bases {
                    late_changed |= p.run(self, "view_bases", |m| {
                        let f = m.view_bases(join_bases, false);
                        f.based > 0 || f.joined > 0
                    });
                }
                if late_changed {
                    p.run(self, "drop_dead", Self::drop_dead);
                }
            }
        } else if passes & (FOLD | INT_RANGE | FIXED | LOADS | IDIOMS | WIDE | DOM_LOADS | D2) != 0 {
            // Folding can remove the last call to an intrinsic. Its unused
            // declaration is invalid even when instruction DCE is disabled.
            p.run(self, "drop_unused_functions", Self::drop_unused_functions);
        }
        // Last: side-entered loop tail duplication (`17-revive` / `Edynu`, 1/8 budget rollback).
        if passes & TAILS != 0 && !self.blocks.is_empty() {
            p.run(self, "tails", Self::tails);
        }
        self.cliff_cap = None;
        self.allow_byte_loop = false;
        p.finish();
        OptSummary {
            used_sink_remat,
            est_vgprs: pressure.est_vgprs,
            peak_predicates: pressure.peak_predicates,
            has_rt_proceed: pressure.has_rt_proceed,
        }
    }

    /// Runs ONLY the requested `DEAD`, `FOLD`, and/or `LOADS` cleanup passes
    /// after post-optimise structural rewrites (`merge_mesh_guards`, `fold_mesh_wave32`,
    /// `early_mesh_counts`).
    pub(crate) fn optimise_cleanup(&mut self, passes: u32) {
        let cleanup = passes & (DEAD | FOLD | LOADS);
        if cleanup == 0 {
            return;
        }
        let merge_mask = cleanup & (FOLD | LOADS);
        if merge_mask != 0 {
            let cfg = OptConfig {
                cse: CseScope::AllBlockLocal,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            };
            for _ in 0..4 {
                let mut changed = self.merge(merge_mask, cfg, &mut None);
                if cleanup & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if cleanup & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Computes natural loop depth for every block in `self.blocks`.
    fn loop_depths(&self, tree: &Tree) -> Vec<u32> {
        let nb = self.blocks.len();
        let mut depth = vec![0u32; nb];
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        let mut in_loop = vec![false; nb];
        let mut work = Vec::new();
        for (h, tails) in headers {
            in_loop.fill(false);
            in_loop[h] = true;
            work.clear();
            for t in tails {
                if !in_loop[t] {
                    in_loop[t] = true;
                    work.push(t);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if p < nb && !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            for b in 0..nb {
                if in_loop[b] {
                    depth[b] += 1;
                }
            }
        }
        depth
    }

    fn is_bound_handle(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let Some(func) = self.funcs.get(*f as usize) else {
            return false;
        };
        match func.name.as_str() {
            "dx.op.createHandleFromBinding" => true,
            "dx.op.annotateHandle" => args
                .get(1)
                .is_some_and(|&h| self.call_args(h, "dx.op.createHandleFromBinding").is_some()),
            _ => false,
        }
    }

    fn is_counted_scalar(&self, id: u32) -> bool {
        let ty = self.insts[id as usize].ty;
        match &self.types[ty.0 as usize] {
            TypeDef::Void => false,
            TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => !self.is_bound_handle(id),
            TypeDef::Struct(..) => false,
            _ => true,
        }
    }

    fn is_sinkable_pure(&self, effects: &[Effect], id: u32) -> bool {
        if self.class(effects, id) != Effect::Pure {
            return false;
        }
        match &self.insts[id as usize].op {
            Op::Phi(..) | Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                false
            }
            Op::Extract(V::Inst(src), _) => {
                self.is_host_table_read(*src)
                    || matches!(
                        &self.insts[*src as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy.")
                    )
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.loadInput.") {
                    return false;
                }
                if name.starts_with("dx.op.unary.")
                    && args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|code| matches!(code, 83..=86))
                {
                    return false;
                }
                true
            }
            _ => true,
        }
    }

    fn is_remat_zero_or_one_cycle(&self, effects: &[Effect], id: u32) -> bool {
        if !self.is_sinkable_pure(effects, id) {
            return false;
        }
        let inst = &self.insts[id as usize];
        match &inst.op {
            Op::Gep(..) => true,
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::FpToUi
                | Cast::FpToSi
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => self.int_bits(inst.ty) != Some(1),
            Op::Bin(Bin::Sub, a, _)
                if (matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && self.f32_value(*a) == Some(0.0))
                    || (matches!(self.types[inst.ty.0 as usize], TypeDef::Half)
                        && matches!(
                            a,
                            V::Const(c)
                                if matches!(self.consts[*c as usize].1, Const::Half(bits) if bits & 0x7FFF == 0)
                        )) =>
            {
                true
            }
            Op::Bin(
                Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                a,
                b,
            ) if self.int_bits(inst.ty).is_some_and(|bits| bits > 1) => {
                self.int_k(*a).is_some() || self.int_k(*b).is_some()
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                name == "dx.op.binary.i32"
                    && args.len() == 3
                    && args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|op| matches!(op, 37..=40))
                    && (self.int_k(args[1]).is_some() || self.int_k(args[2]).is_some())
            }
            _ => false,
        }
    }

    fn is_remat_cheap(&self, effects: &[Effect], id: u32) -> bool {
        if self.is_remat_zero_or_one_cycle(effects, id) {
            return true;
        }
        if !self.is_sinkable_pure(effects, id) {
            return false;
        }
        let inst = &self.insts[id as usize];
        match &inst.op {
            Op::Cast(Cast::FpTrunc | Cast::FpExt, _) => true,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, ..)
                if matches!(
                    self.types[inst.ty.0 as usize],
                    TypeDef::Float | TypeDef::Half
                ) =>
            {
                true
            }
            Op::Bin(
                Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                ..,
            ) if self.int_bits(inst.ty).is_some_and(|bits| bits > 1) => true,
            Op::Select(..) if self.int_bits(inst.ty) != Some(1) => true,
            _ => false,
        }
    }

    fn compute_liveness_info(
        &self,
        tree: &Tree,
    ) -> (Vec<u32>, usize, Vec<u64>, Vec<u64>, Vec<usize>, usize) {
        let nb = self.blocks.len();
        let ni = self.insts.len();
        let mut def_blk = vec![usize::MAX; ni];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                if self.is_counted_scalar(id) {
                    def_blk[id as usize] = b;
                }
            }
        }
        let mut cross_idx = vec![u32::MAX; ni];
        let mut n_cross = 0u32;
        let mut mark_cross = |id: u32| {
            if def_blk[id as usize] != usize::MAX && cross_idx[id as usize] == u32::MAX {
                cross_idx[id as usize] = n_cross;
                n_cross += 1;
            }
        };
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                mark_cross(p);
                if let Op::Phi(incoming) = &self.insts[p as usize].op {
                    for &(v, _) in incoming {
                        if let V::Inst(u) = v {
                            mark_cross(u);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && def_blk[u as usize] != b
                    {
                        mark_cross(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term
                && def_blk[u as usize] != b
            {
                mark_cross(u);
            }
        }
        let words = (n_cross as usize).div_ceil(64);
        let mut blk_use = vec![0u64; nb * words];
        let mut blk_def = vec![0u64; nb * words];
        let mut blk_phi_def = vec![0u64; nb * words];
        let mut phi_edges: FxHashMap<(usize, usize), Vec<u32>> = FxHashMap::default();
        if words > 0 {
            for &b in &tree.order {
                let base = b * words;
                for &p in &self.blocks[b].phis {
                    let ci = cross_idx[p as usize];
                    if ci != u32::MAX {
                        blk_phi_def[base + (ci as usize) / 64] |= 1u64 << (ci & 63);
                    }
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, from) in incoming {
                            if let V::Inst(u) = v {
                                let uci = cross_idx[u as usize];
                                if uci != u32::MAX {
                                    phi_edges.entry((from, b)).or_default().push(uci);
                                }
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            let uci = cross_idx[u as usize];
                            if uci != u32::MAX {
                                let w = (uci as usize) / 64;
                                let bit = 1u64 << (uci & 63);
                                if (blk_def[base + w] | blk_phi_def[base + w]) & bit == 0 {
                                    blk_use[base + w] |= bit;
                                }
                            }
                        }
                    });
                    let ci = cross_idx[id as usize];
                    if ci != u32::MAX {
                        blk_def[base + (ci as usize) / 64] |= 1u64 << (ci & 63);
                    }
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                    let uci = cross_idx[u as usize];
                    if uci != u32::MAX {
                        let w = (uci as usize) / 64;
                        let bit = 1u64 << (uci & 63);
                        if (blk_def[base + w] | blk_phi_def[base + w]) & bit == 0 {
                            blk_use[base + w] |= bit;
                        }
                    }
                }
            }
        }
        let mut live_in = vec![0u64; nb * words];
        let mut live_out = vec![0u64; nb * words];
        if words > 0 {
            let mut new_out = vec![0u64; words];
            for _ in 0..16 {
                let mut changed = false;
                for &b in tree.order.iter().rev() {
                    new_out.fill(0);
                    let mut succ_buf = [0usize; 2];
                    let n_succ = match self.blocks[b].term {
                        Some(Term::Br(t)) => {
                            succ_buf[0] = t;
                            1
                        }
                        Some(Term::CondBr(_, t, f)) => {
                            succ_buf[0] = t;
                            succ_buf[1] = f;
                            if t == f { 1 } else { 2 }
                        }
                        _ => 0,
                    };
                    for &s in &succ_buf[..n_succ] {
                        let sb = s * words;
                        for w in 0..words {
                            new_out[w] |= live_in[sb + w] & !blk_phi_def[sb + w];
                        }
                        if let Some(edge_vals) = phi_edges.get(&(b, s)) {
                            for &uci in edge_vals {
                                new_out[(uci as usize) / 64] |= 1u64 << (uci & 63);
                            }
                        }
                    }
                    let bb = b * words;
                    for w in 0..words {
                        let o = new_out[w];
                        let i_val = blk_use[bb + w] | (o & !blk_def[bb + w]) | blk_phi_def[bb + w];
                        if o != live_out[bb + w] || i_val != live_in[bb + w] {
                            live_out[bb + w] = o;
                            live_in[bb + w] = i_val;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let effects = self.effects();
        let mut peak = 0usize;
        let mut peak_in_blk = vec![0usize; nb];
        let mut live_cross = vec![0u64; words];
        let mut live_local: HashSet<u32> = HashSet::new();
        for &b in &tree.order {
            let mut cross_cnt = 0usize;
            if words > 0 {
                let bb = b * words;
                for w in 0..words {
                    live_cross[w] = live_out[bb + w];
                    cross_cnt += live_cross[w].count_ones() as usize;
                }
            }
            live_local.clear();
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term
                && def_blk[u as usize] != usize::MAX
            {
                let ci = cross_idx[u as usize];
                if ci != u32::MAX {
                    let w = (ci as usize) / 64;
                    let bit = 1u64 << (ci & 63);
                    if live_cross[w] & bit == 0 {
                        live_cross[w] |= bit;
                        cross_cnt += 1;
                    }
                } else {
                    live_local.insert(u);
                }
            }
            let mut b_peak = cross_cnt + live_local.len();
            for &id in self.blocks[b].body.iter().rev() {
                let mut was_live = false;
                if def_blk[id as usize] != usize::MAX {
                    let ci = cross_idx[id as usize];
                    if ci != u32::MAX {
                        let w = (ci as usize) / 64;
                        let bit = 1u64 << (ci & 63);
                        if live_cross[w] & bit != 0 {
                            live_cross[w] &= !bit;
                            cross_cnt -= 1;
                            was_live = true;
                        }
                    } else if live_local.remove(&id) {
                        was_live = true;
                    }
                }
                if !was_live && !self.has_effect(&effects, id) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && def_blk[u as usize] != usize::MAX
                    {
                        let ci = cross_idx[u as usize];
                        if ci != u32::MAX {
                            let w = (ci as usize) / 64;
                            let bit = 1u64 << (ci & 63);
                            if live_cross[w] & bit == 0 {
                                live_cross[w] |= bit;
                                cross_cnt += 1;
                            }
                        } else {
                            live_local.insert(u);
                        }
                    }
                });
                b_peak = b_peak.max(cross_cnt + live_local.len());
            }
            peak_in_blk[b] = b_peak;
            peak = peak.max(b_peak);
        }
        (cross_idx, words, live_in, live_out, peak_in_blk, peak)
    }

    fn sink_and_rematerialize(&mut self, mode: SinkRematMode) -> bool {
        if mode == SinkRematMode::None || self.blocks.is_empty() {
            return false;
        }
        const SINK_THRESHOLD: usize = 48;
        const REMAT_THRESHOLD: usize = 64;
        let tree = self.dominator_tree();
        let (_, _, _, _, _, initial_peak) = self.compute_liveness_info(&tree);
        if initial_peak < SINK_THRESHOLD {
            return false;
        }
        let loop_depth = self.loop_depths(&tree);
        let effects = self.effects();
        let mut changed = false;

        for _ in 0..4 {
            let (cross_idx, words, live_in, _, peak_in_blk, _) = self.compute_liveness_info(&tree);
            let nb = self.blocks.len();
            let ni = self.insts.len();
            let mut lca = vec![usize::MAX; ni];
            let mut add_use = |v: V, ub: usize| {
                if let V::Inst(u) = v {
                    let cur = lca[u as usize];
                    lca[u as usize] = if cur == usize::MAX {
                        ub
                    } else {
                        tree.common(cur, ub)
                    };
                }
            };
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, from) in incoming {
                            add_use(v, from);
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| add_use(v, b));
                }
                if let Some(Term::CondBr(v, _, _)) = self.blocks[b].term {
                    add_use(v, b);
                }
            }
            let mut sunk_to = vec![usize::MAX; ni];
            let mut prefix: Vec<Vec<u32>> = vec![Vec::new(); nb];
            let mut any_sunk = false;
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    let dst = lca[id as usize];
                    if dst == usize::MAX
                        || dst == b
                        || !Self::dominates(&tree.idom, b, dst)
                        || !self.is_sinkable_pure(&effects, id)
                    {
                        continue;
                    }
                    let into_deeper_loop = loop_depth[dst] > loop_depth[b];
                    if into_deeper_loop
                        && !(peak_in_blk[dst] >= REMAT_THRESHOLD
                            && self.is_remat_zero_or_one_cycle(&effects, id))
                    {
                        continue;
                    }
                    let mut new_live = 0usize;
                    let mut seen = [u32::MAX; 4];
                    let mut n_seen = 0usize;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v
                            && self.is_counted_scalar(u)
                            && !seen[..n_seen].contains(&u)
                        {
                            if n_seen < seen.len() {
                                seen[n_seen] = u;
                                n_seen += 1;
                            }
                            let already_live = if words > 0 {
                                let uci = cross_idx[u as usize];
                                uci != u32::MAX
                                    && (live_in[dst * words + (uci as usize) / 64]
                                        & (1u64 << (uci & 63)))
                                        != 0
                            } else {
                                false
                            };
                            if !already_live {
                                new_live += 1;
                            }
                        }
                    });
                    let max_new = if !self.is_counted_scalar(id) || into_deeper_loop {
                        0
                    } else {
                        1
                    };
                    if new_live <= max_new {
                        sunk_to[id as usize] = dst;
                        prefix[dst].push(id);
                        any_sunk = true;
                    }
                }
            }
            if !any_sunk {
                break;
            }
            changed = true;
            for &b in &tree.order {
                let mut new_body = std::mem::take(&mut prefix[b]);
                for id in self.blocks[b].body.drain(..) {
                    if sunk_to[id as usize] == usize::MAX {
                        new_body.push(id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }

        for _ in 0..2 {
            let (cross_idx, words, live_in, _, peak_in_blk, cur_peak) =
                self.compute_liveness_info(&tree);
            if cur_peak < REMAT_THRESHOLD || words == 0 {
                break;
            }
            let ni = self.insts.len();
            let nb = self.blocks.len();
            let mut used_in_phi = vec![false; ni];
            let mut use_blocks: Vec<Vec<usize>> = vec![Vec::new(); ni];
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(incoming) = &self.insts[p as usize].op {
                        for &(v, _) in incoming {
                            if let V::Inst(u) = v {
                                used_in_phi[u as usize] = true;
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            let blks = &mut use_blocks[u as usize];
                            if blks.last() != Some(&b) {
                                blks.push(b);
                            }
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                    let blks = &mut use_blocks[u as usize];
                    if blks.last() != Some(&b) {
                        blks.push(b);
                    }
                }
            }
            let mut remat_prefix: Vec<Vec<u32>> = vec![Vec::new(); nb];
            let mut per_blk_repl: FxHashMap<(usize, u32), V> = FxHashMap::default();
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if used_in_phi[id as usize] || !self.is_remat_cheap(&effects, id) {
                        continue;
                    }
                    let uci = cross_idx[id as usize];
                    if uci == u32::MAX {
                        continue;
                    }
                    let is_tiny = self.is_remat_zero_or_one_cycle(&effects, id);
                    let max_clones = if is_tiny { 48 } else { 12 };
                    let other_ubs: Vec<usize> = use_blocks[id as usize]
                        .iter()
                        .copied()
                        .filter(|&ub| ub != b)
                        .collect();
                    if other_ubs.is_empty() || other_ubs.len() > max_clones {
                        continue;
                    }
                    let uw = (uci as usize) / 64;
                    let ubit = 1u64 << (uci & 63);
                    let hits_high = tree.order.iter().any(|&x| {
                        peak_in_blk[x] >= REMAT_THRESHOLD && (live_in[x * words + uw] & ubit) != 0
                    });
                    if !hits_high {
                        continue;
                    }
                    let ok = other_ubs.iter().all(|&ub| {
                        if loop_depth[ub] > loop_depth[b]
                            && !(is_tiny && peak_in_blk[ub] >= REMAT_THRESHOLD)
                        {
                            return false;
                        }
                        let mut ops_live = true;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(op) = v
                                && self.is_counted_scalar(op)
                            {
                                let oci = cross_idx[op as usize];
                                if oci == u32::MAX
                                    || (live_in[ub * words + (oci as usize) / 64]
                                        & (1u64 << (oci & 63)))
                                        == 0
                                {
                                    ops_live = false;
                                }
                            }
                        });
                        ops_live
                    });
                    if !ok {
                        continue;
                    }
                    let template = self.insts[id as usize].clone();
                    let is_strict = self.strict_insts.contains(&id);
                    for ub in other_ubs {
                        let clone_id = self.insts.len() as u32;
                        self.insts.push(template.clone());
                        if is_strict {
                            self.strict_insts.push(clone_id);
                        }
                        remat_prefix[ub].push(clone_id);
                        per_blk_repl.insert((ub, id), V::Inst(clone_id));
                    }
                }
            }
            if per_blk_repl.is_empty() {
                break;
            }
            changed = true;
            for &b in &tree.order {
                let mut pref = std::mem::take(&mut remat_prefix[b]);
                if !pref.is_empty() {
                    for &cid in &pref {
                        map_operands(&mut self.insts[cid as usize].op, |v| {
                            if let V::Inst(u) = v
                                && let Some(&r) = per_blk_repl.get(&(b, u))
                            {
                                r
                            } else {
                                v
                            }
                        });
                    }
                    for &id in &self.blocks[b].body {
                        map_operands(&mut self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = v
                                && let Some(&r) = per_blk_repl.get(&(b, u))
                            {
                                r
                            } else {
                                v
                            }
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(u), t, f)) = self.blocks[b].term
                        && let Some(&r) = per_blk_repl.get(&(b, u))
                    {
                        self.blocks[b].term = Some(Term::CondBr(r, t, f));
                    }
                    pref.extend(self.blocks[b].body.drain(..));
                    self.blocks[b].body = pref;
                }
            }
        }

        if mode != SinkRematMode::CrossBlockRematAndIntraBlock {
            return changed;
        }
        let (cross_idx, words, _, live_out, _, _) = self.compute_liveness_info(&tree);
        let effects = self.effects();
        for &b in &tree.order {
            if self.blocks[b].body.len() < 12 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let term_use = match self.blocks[b].term {
                Some(Term::CondBr(V::Inst(u), _, _)) => Some(u),
                _ => None,
            };
            let mut idx = body.len();
            while idx > 0 {
                idx -= 1;
                let id = body[idx];
                if !self.is_sinkable_pure(&effects, id) {
                    continue;
                }
                let mut first_use = None;
                for (pos, &other) in body.iter().enumerate().skip(idx + 1) {
                    let mut uses_id = false;
                    for_each_operand(&self.insts[other as usize].op, |v| {
                        if v == V::Inst(id) {
                            uses_id = true;
                        }
                    });
                    if uses_id {
                        first_use = Some(pos);
                        break;
                    }
                }
                let target = match first_use {
                    Some(pos) => pos,
                    None => {
                        let used_after = term_use == Some(id)
                            || (words > 0
                                && cross_idx[id as usize] != u32::MAX
                                && (live_out[b * words + (cross_idx[id as usize] as usize) / 64]
                                    & (1u64 << (cross_idx[id as usize] & 63)))
                                    != 0);
                        if used_after {
                            body.len()
                        } else {
                            continue;
                        }
                    }
                };
                if target <= idx + 1 {
                    continue;
                }
                let mut killed = 0usize;
                let mut seen = [u32::MAX; 4];
                let mut n_seen = 0usize;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && self.is_counted_scalar(u)
                        && !seen[..n_seen].contains(&u)
                    {
                        if n_seen < seen.len() {
                            seen[n_seen] = u;
                            n_seen += 1;
                        }
                        let live_later = term_use == Some(u)
                            || (words > 0
                                && (u as usize) < cross_idx.len()
                                && cross_idx[u as usize] != u32::MAX
                                && (live_out[b * words + (cross_idx[u as usize] as usize) / 64]
                                    & (1u64 << (cross_idx[u as usize] & 63)))
                                    != 0)
                            || body[idx + 1..].iter().any(|&other| {
                                let mut found = false;
                                for_each_operand(&self.insts[other as usize].op, |ov| {
                                    if ov == V::Inst(u) {
                                        found = true;
                                    }
                                });
                                found
                            });
                        if !live_later {
                            killed += 1;
                        }
                    }
                });
                let max_killed = if self.is_counted_scalar(id) { 1 } else { 0 };
                if killed <= max_killed {
                    let moved = body.remove(idx);
                    body.insert(target - 1, moved);
                    changed = true;
                }
            }
            self.blocks[b].body = body;
        }
        changed
    }

    /// Wave E.1 occupancy-aware pressure estimator: separates 1-bit `i1` predicates
    /// (NVIDIA hardware cliff at 7 predicate registers `P0..P6`) from 32/64-bit VGPRs
    /// (`i64`/`f64` count as 2 VGPRs) and detects inline `RayQuery::Proceed` loops.
    fn compute_pressure_profile(&self) -> PressureProfile {
        if self.blocks.is_empty() {
            return PressureProfile::default();
        }
        let has_rt_proceed = self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.rayQuery_Proceed" || f.name.starts_with("dx.op.rayQuery_"));
        let tree = self.dominator_tree();
        let (cross_idx, words, live_in, live_out, _peak_in_blk, peak_raw) =
            self.compute_liveness_info(&tree);
        if peak_raw == 0 {
            return PressureProfile {
                est_vgprs: 0,
                loop_backedge_vgprs: 0,
                peak_predicates: 0,
                has_rt_proceed,
            };
        }
        let ni = self.insts.len();
        // Classify each counted scalar into `(vgpr_weight, is_predicate)`.
        let mut vgpr_w = vec![0u8; ni];
        let mut is_pred = vec![false; ni];
        for id in 0..ni {
            if !self.is_counted_scalar(id as u32) {
                continue;
            }
            match &self.types[self.insts[id].ty.0 as usize] {
                TypeDef::Int(1) => is_pred[id] = true,
                TypeDef::Int(w) if *w > 32 => vgpr_w[id] = 2,
                TypeDef::Double => vgpr_w[id] = 2,
                _ => vgpr_w[id] = 1,
            }
        }
        // Build reverse map from `cross_idx -> inst id` so we can weight cross-block live sets.
        let n_cross = words * 64;
        let mut cross_to_inst = vec![u32::MAX; n_cross];
        for (id, &ci) in cross_idx.iter().enumerate() {
            if ci != u32::MAX {
                cross_to_inst[ci as usize] = id as u32;
            }
        }
        let effects = self.effects();
        let mut max_vgprs = 0usize;
        let mut max_preds = 0usize;
        let mut live_cross = vec![0u64; words];
        let mut live_local: HashSet<u32> = HashSet::new();
        for &b in &tree.order {
            let mut cur_v = 0usize;
            let mut cur_p = 0usize;
            if words > 0 {
                let bb = b * words;
                for w in 0..words {
                    let mut bits = live_out[bb + w];
                    live_cross[w] = bits;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let ci = w * 64 + tz;
                        let id = cross_to_inst[ci] as usize;
                        if id < ni {
                            cur_v += usize::from(vgpr_w[id]);
                            cur_p += usize::from(is_pred[id]);
                        }
                    }
                }
            }
            live_local.clear();
            let add_val = |u: u32,
                               live_cross: &mut [u64],
                               live_local: &mut HashSet<u32>,
                               cur_v: &mut usize,
                               cur_p: &mut usize| {
                let ui = u as usize;
                if vgpr_w[ui] == 0 && !is_pred[ui] {
                    return;
                }
                let ci = cross_idx[ui];
                let newly_live = if ci != u32::MAX {
                    let w = (ci as usize) / 64;
                    let bit = 1u64 << (ci & 63);
                    if live_cross[w] & bit == 0 {
                        live_cross[w] |= bit;
                        true
                    } else {
                        false
                    }
                } else {
                    live_local.insert(u)
                };
                if newly_live {
                    *cur_v += usize::from(vgpr_w[ui]);
                    *cur_p += usize::from(is_pred[ui]);
                }
            };
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term {
                add_val(u, &mut live_cross, &mut live_local, &mut cur_v, &mut cur_p);
            }
            max_vgprs = max_vgprs.max(cur_v);
            max_preds = max_preds.max(cur_p);
            for &id in self.blocks[b].body.iter().rev() {
                let ii = id as usize;
                let mut was_live = false;
                if vgpr_w[ii] != 0 || is_pred[ii] {
                    let ci = cross_idx[ii];
                    if ci != u32::MAX {
                        let w = (ci as usize) / 64;
                        let bit = 1u64 << (ci & 63);
                        if live_cross[w] & bit != 0 {
                            live_cross[w] &= !bit;
                            cur_v = cur_v.saturating_sub(usize::from(vgpr_w[ii]));
                            cur_p = cur_p.saturating_sub(usize::from(is_pred[ii]));
                            was_live = true;
                        }
                    } else if live_local.remove(&id) {
                        cur_v = cur_v.saturating_sub(usize::from(vgpr_w[ii]));
                        cur_p = cur_p.saturating_sub(usize::from(is_pred[ii]));
                        was_live = true;
                    }
                }
                if !was_live && !self.has_effect(&effects, id) {
                    continue;
                }
                for_each_operand(&self.insts[ii].op, |v| {
                    if let V::Inst(u) = v {
                        add_val(u, &mut live_cross, &mut live_local, &mut cur_v, &mut cur_p);
                    }
                });
                max_vgprs = max_vgprs.max(cur_v);
                max_preds = max_preds.max(cur_p);
            }
        }
        // V3-5.2: measure peak VGPRs live across any natural loop back-edge
        // (`live_in` at every block dominated by itself through a back-edge predecessor).
        let mut max_loop_backedge_vgprs = 0usize;
        if words > 0 {
            for &b in &tree.order {
                let is_loop_header = tree.preds[b]
                    .iter()
                    .any(|&p| Self::dominates(&tree.idom, b, p));
                if !is_loop_header {
                    continue;
                }
                let mut hdr_v = 0usize;
                let bb = b * words;
                for w in 0..words {
                    let mut bits = live_in[bb + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let ci = w * 64 + tz;
                        let id = cross_to_inst[ci] as usize;
                        if id < ni {
                            hdr_v += usize::from(vgpr_w[id]);
                        }
                    }
                }
                max_loop_backedge_vgprs = max_loop_backedge_vgprs.max(hdr_v);
            }
        }
        PressureProfile {
            est_vgprs: max_vgprs,
            loop_backedge_vgprs: max_loop_backedge_vgprs,
            peak_predicates: max_preds,
            has_rt_proceed,
        }
    }

    #[allow(dead_code)]
    fn peak_live_scalars(&self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let tree = self.dominator_tree();
        self.compute_liveness_info(&tree).5
    }

    fn count_invariant_heap_handles(&self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let tree = self.dominator_tree();
        let mut keys: HashMap<Key, usize> = HashMap::new();
        let mut values: Vec<u32> = Vec::new();
        let mut numbers = vec![None::<usize>; self.insts.len()];
        let mut heap_handles = 0usize;
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Some((_, unused)) = self.descriptor_op(i) else {
                    continue;
                };
                let mut canonical = self.insts[i as usize].clone();
                let mut invariant = true;
                map_operands(&mut canonical.op, |v| match v {
                    V::Const(_) if !self.undef_value(v) || Some(v) == unused => v,
                    V::Inst(j) if numbers[j as usize].is_some() => {
                        V::Inst(values[numbers[j as usize].unwrap()])
                    }
                    _ => {
                        invariant = false;
                        v
                    }
                });
                if !invariant {
                    continue;
                }
                let Some(key) = self.key_of(&canonical) else {
                    continue;
                };
                let n = *keys.entry(key).or_insert_with(|| {
                    let n = values.len();
                    values.push(i);
                    if let Op::Call(f, _) = self.insts[i as usize].op
                        && self.funcs[f as usize].name == "dx.op.createHandleFromHeap"
                    {
                        heap_handles += 1;
                    }
                    n
                });
                numbers[i as usize] = Some(n);
            }
        }
        heap_handles
    }

    fn is_host_table_or_extract(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(..) => self.is_host_table_read(i),
            Op::Extract(V::Inst(src), _) => self.is_host_table_read(*src),
            _ => false,
        }
    }

    fn is_const_cbuf_load(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize]
            .name
            .starts_with("dx.op.cbufferLoadLegacy.")
            && args.get(2).is_some_and(|&idx| self.int_k(idx).is_some())
    }

    fn is_pressure_local_op(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.createHandleFromHeap" {
                    return true;
                }
                if name == "dx.op.annotateHandle" {
                    return args
                        .get(1)
                        .is_some_and(|&h| self.call_args(h, "dx.op.createHandleFromHeap").is_some());
                }
                self.is_host_table_read(i) || self.is_const_cbuf_load(i)
            }
            Op::Extract(V::Inst(src), _) => {
                self.is_host_table_read(*src) || self.is_const_cbuf_load(*src)
            }
            Op::Bin(
                Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                a,
                b,
            ) => self.int_k(*a).is_some() || self.int_k(*b).is_some(),
            _ => false,
        }
    }

    fn opt_config_for(
        &self,
        passes: u32,
        profile: crate::emit::by_hash::OptProfile,
        ctx: &OptContext,
        pressure: &PressureProfile,
    ) -> OptConfig {
        use crate::emit::by_hash::OptProfile;
        if profile != OptProfile::Auto {
            return self.opt_config_of(profile);
        }
        // V3-5.2 NVIDIA SM Occupancy Cost Model for `OptProfile::Auto` (Wave 5E CardTimes-calibrated):
        // - Keeps `WideLoads` (full LICM + `dom_loads` + descriptor hoisting) for shaders under
        //   the real spilling cliff (`< 84` VGPRs), avoiding the `+21%..+88%` loop-recomputation
        //   penalty measured on 49..80 VGPR light-gather shaders (`c7feccae`, `f8f50ab8`, `84eafa50`,
        //   `bc6ca78d`, `6697dff1`, `8a7b6807`) when `NoHoist` disabled LICM too aggressively.
        // - Triggers `Aggressive` + intra-block remat only on extreme loop-backedge pressure (`> 80`
        //   backedge VGPRs) and `Balanced` + `CrossBlockAndRemat` on `>= 84` VGPRs / high-LDS /
        //   `>= 64` VGPRs with `>= 10` invariant handles.
        const EXTREME_LOOP_BACKEDGE_VGPRS: usize = 80;
        const VERY_HIGH_PRESSURE_VGPRS: usize = 84;
        const HIGH_PRESSURE_VGPRS: usize = 64;
        const HIGH_PRESSURE_INV_HANDLES: usize = 10;
        const HIGH_LDS_BYTES: u32 = 24 * 1024;
        const HIGH_LDS_VGPR_CLIFF: usize = 72;
        if passes & DEAD != 0 && !self.blocks.is_empty() {
            let vgprs = pressure.est_vgprs;
            let inv = self.count_invariant_heap_handles();
            let lds_bytes = ctx.total_lds_dwords.saturating_mul(4);
            if pressure.loop_backedge_vgprs > EXTREME_LOOP_BACKEDGE_VGPRS {
                return OptConfig {
                    sink_remat: SinkRematMode::CrossBlockRematAndIntraBlock,
                    wide_shifted_loads: true,
                    ..self.opt_config_of(OptProfile::Aggressive)
                };
            }
            let high_pressure = vgprs >= VERY_HIGH_PRESSURE_VGPRS
                || (vgprs >= HIGH_PRESSURE_VGPRS && inv >= HIGH_PRESSURE_INV_HANDLES)
                || (lds_bytes >= HIGH_LDS_BYTES && vgprs >= HIGH_LDS_VGPR_CLIFF);
            if high_pressure {
                return OptConfig {
                    sink_remat: SinkRematMode::CrossBlockAndRemat,
                    wide_shifted_loads: true,
                    ..self.opt_config_of(OptProfile::Balanced)
                };
            }
            return self.opt_config_of(OptProfile::WideLoads);
        }
        self.opt_config_of(OptProfile::Standard)
    }

    fn opt_config_of(&self, resolved: crate::emit::by_hash::OptProfile) -> OptConfig {
        use crate::emit::by_hash::OptProfile;
        match resolved {
            OptProfile::Auto | OptProfile::Standard => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: true,
                licm: LicmMode::Full,
                descriptors: DescMode::Full,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::WideLoads => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: true,
                licm: LicmMode::Full,
                descriptors: DescMode::Full,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: true,
            },
            OptProfile::Balanced => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::Aggressive => OptConfig {
                cse: CseScope::AllBlockLocal,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::NoFixed => OptConfig {
                cse: CseScope::NoFixedCrossBlock,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::Full,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::NoHoist => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::RematOnly => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: true,
                licm: LicmMode::Full,
                descriptors: DescMode::Full,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: false,
            },
            OptProfile::BalancedRemat => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: false,
            },
            OptProfile::BalancedSinkRemat => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::CrossBlockRematAndIntraBlock,
                wide_shifted_loads: false,
            },
            OptProfile::AggressiveRemat => OptConfig {
                cse: CseScope::AllBlockLocal,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: false,
            },
            OptProfile::AggressiveSinkRemat => OptConfig {
                cse: CseScope::AllBlockLocal,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::CrossBlockRematAndIntraBlock,
                wide_shifted_loads: false,
            },
            OptProfile::NoHoistRemat => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: false,
            },
            OptProfile::NoFixedRemat => OptConfig {
                cse: CseScope::NoFixedCrossBlock,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::Full,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: false,
            },
            OptProfile::BalancedWide => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: true,
            },
            OptProfile::BalancedRematWide => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::CrossBlockAndRemat,
                wide_shifted_loads: true,
            },
            OptProfile::BalancedSinkRematWide => OptConfig {
                cse: CseScope::LocalPressureOps,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::CappedHeader12,
                descriptors: DescMode::CappedLoop4_2,
                sink_remat: SinkRematMode::CrossBlockRematAndIntraBlock,
                wide_shifted_loads: true,
            },
            OptProfile::NoHoistWide => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: true,
            },
            OptProfile::AggressiveSinkRematWide => OptConfig {
                cse: CseScope::AllBlockLocal,
                dom_loads: false,
                hoist_heap_handles: false,
                licm: LicmMode::None,
                descriptors: DescMode::None,
                sink_remat: SinkRematMode::CrossBlockRematAndIntraBlock,
                wide_shifted_loads: true,
            },
            OptProfile::LoopOnlyDesc => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: false,
                licm: LicmMode::Full,
                descriptors: DescMode::LoopOnly,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: false,
            },
            OptProfile::LoopOnlyDescWide => OptConfig {
                cse: CseScope::AllCrossBlock,
                dom_loads: true,
                hoist_heap_handles: false,
                licm: LicmMode::Full,
                descriptors: DescMode::LoopOnly,
                sink_remat: SinkRematMode::None,
                wide_shifted_loads: true,
            },
        }
    }

    /// Reassociates `add(A, or/add(B, k)) -> or(add(A, B), k)` when `A` and `B`
    /// have `>= m` trailing zero bits (`k < 2^m`), exposing contiguous offsets (`Whiskey`).
    fn reassociate_aligned_add_or(&mut self) -> bool {
        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            if self.blocks[b].body.is_empty() {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len());
            let mut existing_adds: FxHashMap<(V, V), V> = FxHashMap::default();
            for id in old_body {
                if let Op::Bin(Bin::Add, a, rhs) = self.insts[id as usize].op
                    && self.int_bits(self.insts[id as usize].ty) == Some(32)
                {
                    let mut matched = None;
                    for (other, cand) in [(a, rhs), (rhs, a)] {
                        if self.int_k(other).is_some() {
                            continue;
                        }
                        if let Some(&Op::Bin(Bin::Or | Bin::Add, x, y)) = self.op_of(cand) {
                            let inner = self
                                .int_k(y)
                                .filter(|&(w, k)| w == 32 && k != 0)
                                .map(|(_, k)| (x, y, k))
                                .or_else(|| {
                                    self.int_k(x)
                                        .filter(|&(w, k)| w == 32 && k != 0)
                                        .map(|(_, k)| (y, x, k))
                                });
                            if let Some((base, kv, k)) = inner
                                && self.int_k(base).is_none()
                            {
                                let m = u64::BITS - k.leading_zeros();
                                if m < 32
                                    && self.low_bits_zero(other, m, 6)
                                    && self.low_bits_zero(base, m, 6)
                                {
                                    matched = Some((other, base, kv));
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((other, base, kv)) = matched {
                        let key = if other <= base {
                            (other, base)
                        } else {
                            (base, other)
                        };
                        let sum_v = if let Some(&existing) = existing_adds.get(&key) {
                            existing
                        } else {
                            let ty = self.insts[id as usize].ty;
                            let sum_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty,
                                op: Op::Bin(Bin::Add, key.0, key.1),
                            });
                            new_body.push(sum_id);
                            let v = V::Inst(sum_id);
                            existing_adds.insert(key, v);
                            v
                        };
                        self.insts[id as usize].op = Op::Bin(Bin::Or, sum_v, kv);
                        any_changed = true;
                        new_body.push(id);
                        continue;
                    }
                    let key = if a <= rhs { (a, rhs) } else { (rhs, a) };
                    existing_adds.entry(key).or_insert(V::Inst(id));
                }
                new_body.push(id);
            }
            self.blocks[b].body = new_body;
        }
        any_changed
    }

    pub(super) fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx),
                                    Effect::Reads | Effect::Lanes | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// Operations whose output depends only on the operands of this lane.
    /// Memory, handles and operations that observe other lanes end the walk.
    fn propagates_demand(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) => true,
            Op::Call(f, args) => {
                let Some(name) = self.funcs[*f as usize].name.strip_prefix("dx.op.") else {
                    return false;
                };
                match name.split('.').next().unwrap() {
                    "unary" => args
                        .first()
                        .and_then(|&v| self.int_value(v))
                        .is_some_and(|code| matches!(code, 6..=29)),
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16" => true,
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Trace use conditions back from register selects, including through
    /// shared ALU expressions if every use needs the same lanes.
    fn remove_guarded_selects(&mut self) -> bool {
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut demands = vec![Demand::Unused; self.insts.len()];
        let mut repl = vec![None; self.insts.len()];
        // A phi is an edge use and can refer to an instruction on a back
        // edge. Seed it before the walk and keep it outside select domains.
        for &b in &tree.order {
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                Demand::Always.record(&mut demands, c);
            }
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    Demand::Always.record(&mut demands, v);
                });
            }
        }
        let mut changed = false;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.iter().rev() {
                let op = &self.insts[i as usize].op;
                let demand = demands[i as usize];
                if demand == Demand::Unused && !self.has_effect(&effects, i) {
                    continue;
                }
                if let Op::Select(c, t, f) = *op {
                    if let Demand::When(guard, holds) = demand
                        && guard == c
                    {
                        let chosen = if holds { t } else { f };
                        demand.record(&mut demands, chosen);
                        repl[i as usize] = Some(chosen);
                        changed = true;
                    } else {
                        Demand::Always.record(&mut demands, c);
                        Demand::When(c, true).record(&mut demands, t);
                        Demand::When(c, false).record(&mut demands, f);
                    }
                } else {
                    let operands = if self.propagates_demand(op) {
                        demand
                    } else {
                        Demand::Always
                    };
                    for_each_operand(op, |v| operands.record(&mut demands, v));
                }
            }
        }
        if changed {
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
            }
            self.rewrite_values(&repl);
        }
        changed
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        let mut depth = vec![0; n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
            depth[b] = depth[idom[b]] + 1;
        }
        Tree {
            order,
            rpo: number,
            children,
            preds,
            idom,
            depth,
        }
    }

    fn bool_not(&self, v: V) -> Option<V> {
        let V::Inst(xi) = v else { return None };
        let Op::Bin(Bin::Xor, x, y) = self.insts[xi as usize].op else {
            return None;
        };
        if self.int_k(y) == Some((1, 1)) {
            Some(x)
        } else if self.int_k(x) == Some((1, 1)) {
            Some(y)
        } else {
            None
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, depth - 1);
                self.learn(repl, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                if holds {
                    facts.record_or_pair(a, b);
                } else {
                    self.learn(repl, a, false, facts, depth - 1);
                    self.learn(repl, b, false, facts, depth - 1);
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if holds {
                    if kt == Some(0) {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, true, facts, depth - 1);
                    } else if kf == Some(0) {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, true, facts, depth - 1);
                    } else if kt == Some(1) {
                        facts.record_or_pair(c, f);
                    } else if t == f {
                        self.learn(repl, t, true, facts, depth - 1);
                    } else if f == c {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, true, facts, depth - 1);
                    }
                } else if kt == Some(1) {
                    self.learn(repl, c, false, facts, depth - 1);
                    self.learn(repl, f, false, facts, depth - 1);
                } else if kf == Some(1) {
                    self.learn(repl, c, true, facts, depth - 1);
                    self.learn(repl, t, false, facts, depth - 1);
                } else if kt == Some(0)
                    && let Some(nf) = self.bool_not(f)
                {
                    facts.record_or_pair(c, resolve(repl, nf));
                } else if t == f {
                    self.learn(repl, t, false, facts, depth - 1);
                } else if t == c {
                    self.learn(repl, c, false, facts, depth - 1);
                    self.learn(repl, f, false, facts, depth - 1);
                }
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry, plus
            // any constant unsigned upper bound implied by the active branch side (`G6`).
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(val);
                        facts.compares_undo.push(key);
                    }
                }
                let eff = if holds { p } else { opposite(p) };
                let bound = match (eff, self.int_k(a), self.int_k(b)) {
                    (pred::IULT, None, Some((32, k))) if k > 0 => Some((a, (k - 1) as u32)),
                    (pred::IULE, None, Some((32, k))) => Some((a, k as u32)),
                    (pred::IUGT, Some((32, k)), None) if k > 0 => Some((b, (k - 1) as u32)),
                    (pred::IUGE, Some((32, k)), None) => Some((b, k as u32)),
                    (pred::EQ, None, Some((32, k))) => Some((a, k as u32)),
                    (pred::EQ, Some((32, k)), None) => Some((b, k as u32)),
                    _ => None,
                };
                if let Some((var, hi)) = bound {
                    let prev = facts.upper.get(&var).copied();
                    if prev.is_none_or(|old| hi < old) {
                        facts.upper.insert(var, hi);
                        facts.upper_undo.push((var, prev));
                    }
                }
            }
            _ => {}
        }
    }

    /// [`FACTS`]: AMD-only jump threading for a test made again behind a
    /// "not found" join (`JAXE` `735b23a`, e.g. `dd24ff46af3ae6ee`).
    fn thread(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let tree = self.dominator_tree();
        let mut number = vec![usize::MAX; self.blocks.len()];
        for (k, &b) in tree.order.iter().enumerate() {
            number[b] = k;
        }
        let dom = |a: usize, mut x: usize| loop {
            if x == a {
                return true;
            }
            if x == 0 || number[x] == usize::MAX {
                return false;
            }
            x = tree.idom[x];
        };
        let terms: Vec<Option<Term>> = self.blocks.iter().map(|blk| blk.term).collect();
        let said = |x: usize, touched: &[bool]| {
            let mut held = Vec::new();
            let mut y = x;
            while number[y] != usize::MAX {
                if touched[y] {
                    return None;
                }
                if let [p] = tree.preds[y][..]
                    && let Some(Term::CondBr(c, t, f)) = terms[p]
                    && t != f
                {
                    if touched[p] {
                        return None;
                    }
                    held.push((c, y == t));
                }
                if y == 0 {
                    break;
                }
                y = tree.idom[y];
            }
            Some(held)
        };
        let mut branches: FxHashMap<V, Vec<usize>> = FxHashMap::default();
        let mut readers: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in &blk.phis {
                if let Op::Phi(incoming) = &self.insts[i as usize].op {
                    for &(v, from) in incoming {
                        if let V::Inst(x) = v {
                            readers.entry(x).or_default().push(from);
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        readers.entry(x).or_default().push(b);
                    }
                });
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && t != f
            {
                branches.entry(c).or_default().push(b);
                if let V::Inst(x) = c {
                    readers.entry(x).or_default().push(b);
                }
            }
        }
        let mut touched = vec![false; self.blocks.len()];
        let mut changed = false;
        for &b in &tree.order {
            let Some(Term::CondBr(V::Inst(ci), t, f)) = self.blocks[b].term else {
                continue;
            };
            if t == f || t == b || f == b || touched[b] || touched[t] || touched[f] {
                continue;
            }
            let phis = &self.blocks[b].phis;
            let (join, cmp) = match (&self.blocks[b].body[..], &self.insts[ci as usize].op) {
                ([], _) if phis.contains(&ci) => (ci, None),
                ([only], &Op::Cmp(p, x, y))
                    if *only == ci && (pred::EQ..=pred::SLE).contains(&p) =>
                {
                    match (x, y) {
                        (V::Inst(j), k) if phis.contains(&j) && self.int_k(k).is_some() => {
                            (j, Some((p, k, false)))
                        }
                        (k, V::Inst(j)) if phis.contains(&j) && self.int_k(k).is_some() => {
                            (j, Some((p, k, true)))
                        }
                        _ => continue,
                    }
                }
                _ => continue,
            };
            let Op::Phi(incoming) = &self.insts[join as usize].op else {
                continue;
            };
            let mut moved: Vec<usize> = Vec::new();
            let mut sides = None;
            for &(v, from) in incoming {
                let Some((bits, x)) = self.int_k(v) else {
                    continue;
                };
                let holds = match cmp {
                    None => x != 0,
                    Some((p, k, swapped)) => {
                        let (_, y) = self.int_k(k).expect("a constant");
                        let (l, r) = if swapped { (y, x) } else { (x, y) };
                        let (sl, sr) = (signed(bits, l), signed(bits, r));
                        match p {
                            pred::EQ => l == r,
                            pred::NE => l != r,
                            pred::IUGT => l > r,
                            pred::IUGE => l >= r,
                            pred::IULT => l < r,
                            pred::IULE => l <= r,
                            pred::SGT => sl > sr,
                            pred::SGE => sl >= sr,
                            pred::SLT => sl < sr,
                            _ => sl <= sr,
                        }
                    }
                };
                let these = if holds { (t, f) } else { (f, t) };
                if from == b || touched[from] || *sides.get_or_insert(these) != these {
                    moved.clear();
                    break;
                }
                if !moved.contains(&from) {
                    moved.push(from);
                }
            }
            let Some((side, other)) = sides else { continue };
            let left: Vec<usize> = tree.preds[b]
                .iter()
                .copied()
                .filter(|p| !moved.contains(p))
                .collect();
            if moved.is_empty()
                || left.is_empty()
                || !self.blocks[side].phis.is_empty()
                || tree.preds[other][..] != [b]
            {
                continue;
            }
            let own = phis.iter().copied().chain(std::iter::once(ci));
            if !own.into_iter().all(|i| {
                readers
                    .get(&i)
                    .is_none_or(|rs| rs.iter().all(|&r| r == b || dom(other, r)))
            }) {
                continue;
            }
            let mut above = left[0];
            for &p in &left[1..] {
                let (mut x, mut y) = (above, p);
                while x != y {
                    while number[x] > number[y] {
                        x = tree.idom[x];
                    }
                    while number[y] > number[x] {
                        y = tree.idom[y];
                    }
                }
                above = x;
            }
            let Some(moved_said) = moved
                .iter()
                .map(|&from| said(from, &touched))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let again = said(above, &touched).is_some_and(|held| {
                held.into_iter().any(|(c, holds)| {
                    moved_said.iter().all(|s| s.contains(&(c, !holds)))
                        && branches
                            .get(&c)
                            .is_some_and(|bs| bs.iter().any(|&x| dom(other, x)))
                })
            });
            if !again {
                continue;
            }
            for &from in &moved {
                let to = |s: usize| if s == b { side } else { s };
                self.blocks[from].term = match self.blocks[from].term {
                    Some(Term::Br(s)) => Some(Term::Br(to(s))),
                    Some(Term::CondBr(_, s1, s2)) if to(s1) == to(s2) => Some(Term::Br(to(s1))),
                    Some(Term::CondBr(c, s1, s2)) => Some(Term::CondBr(c, to(s1), to(s2))),
                    term => term,
                };
                touched[from] = true;
            }
            for k in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[k];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| !moved.contains(&from));
                }
            }
            touched[b] = true;
            touched[side] = true;
            touched[other] = true;
            changed = true;
        }
        changed
    }

    /// Whether a `dx.op.<name>` pure call is safe to propagate guarded demand through
    /// (depends only on this lane's operands, never touches neighbor quad lanes or traps).
    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        let const_opcode = || match args.first() {
            Some(&V::Const(c)) => match self.consts.get(c as usize) {
                Some((_, Const::Int(op))) => Some(*op),
                _ => None,
            },
            _ => None,
        };
        match base {
            "unary" => matches!(const_opcode(), Some(6..=30)),
            "binary" => matches!(const_opcode(), Some(35..=40)),
            "unaryBits"
            | "tertiary"
            | "quaternary"
            | "isSpecialFloat"
            | "legacyF16ToF32"
            | "legacyF32ToF16"
            | "bitcastI16toF16"
            | "bitcastF16toI16"
            | "makeDouble"
            | "splitDouble"
            | "dot2AddHalf"
            | "dot2"
            | "dot3"
            | "dot4" => true,
            _ => false,
        }
    }

    /// Simplifies boolean/select expressions implied by dominated [`Facts`].
    fn fold_with_facts(&self, facts: &Facts, i: u32, yes: V) -> Option<V> {
        if facts.or_pairs.is_empty() {
            return None;
        }
        match self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if facts.has_or_pair(a, b) => Some(yes),
            Op::Select(c, t, f) => {
                let V::Inst(fi) = f else { return None };
                match self.insts[fi as usize].op {
                    Op::Bin(Bin::And, p, q)
                        if (p == t && facts.has_or_pair(c, q))
                            || (q == t && facts.has_or_pair(c, p)) =>
                    {
                        Some(t)
                    }
                    Op::Select(c2, t2, _) if t2 == t && facts.has_or_pair(c, c2) => Some(t),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        self.bounded_in(v, depth, false)
    }

    /// [`Module::bounded`]; `joins`: through joins (a register's join is of
    /// integers, read as a float by a cast). Also enforces exact integer width
    /// bounds on `UiToFp`/`SiToFp` (`S5`, ReVIctory `bounded_in`).
    fn bounded_in(&self, v: V, depth: u32, joins: bool) -> Option<f32> {
        let mut budget = 64u32;
        let mut memo: Vec<(u32, Option<f32>)> = Vec::new();
        self.bounded_memo(v, depth, joins, &mut budget, &mut memo)
    }

    fn bounded_memo(
        &self,
        v: V,
        depth: u32,
        joins: bool,
        budget: &mut u32,
        memo: &mut Vec<(u32, Option<f32>)>,
    ) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        if let Some(&(_, cached)) = memo.iter().find(|&&(id, _)| id == i) {
            return cached;
        }
        let depth = depth.checked_sub(1)?;
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        // Insert sentinel `None` before recursing so Phi cycles terminate in 1 step.
        let slot = memo.len();
        memo.push((i, None));
        let res = (|| -> Option<f32> {
            if joins && !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
                return match &self.insts[i as usize].op {
                    Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => {
                        let mut most = f32::NEG_INFINITY;
                        for &(x, _) in incoming {
                            most = most.max(self.bounded_memo(x, depth, joins, budget, memo)?);
                        }
                        Some(most)
                    }
                    Op::Cast(Cast::Bitcast, x)
                        if matches!(self.types[self.type_of(*x).0 as usize], TypeDef::Float) =>
                    {
                        self.bounded_memo(*x, depth, joins, budget, memo)
                    }
                    Op::Select(_, a, b) => Some(
                        self.bounded_memo(*a, depth, joins, budget, memo)?
                            .max(self.bounded_memo(*b, depth, joins, budget, memo)?),
                    ),
                    _ => None,
                };
            }
            if joins {
                match &self.insts[i as usize].op {
                    Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => {
                        let mut most = f32::NEG_INFINITY;
                        for &(x, _) in incoming {
                            most = most.max(self.bounded_memo(x, depth, joins, budget, memo)?);
                        }
                        return Some(most);
                    }
                    Op::Cast(Cast::Bitcast, x) => {
                        if let Some(b) = self.bounded_memo(*x, depth, joins, budget, memo) {
                            return Some(b);
                        }
                    }
                    _ => {}
                }
            }
            if !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
                return None;
            }
            // (A power that overflows, or might with rounding, is no bound.)
            let held = |b: f32| (b < 126.0).then_some(b);
            match &self.insts[i as usize].op {
                Op::Cast(Cast::UiToFp, x) => {
                    let bits = self.int_bits(self.type_of(*x))?;
                    if bits <= 32 {
                        let ub = self.u32_upper_bound(*x, 4);
                        let exp = if ub == 0 {
                            0.0
                        } else {
                            (32 - ub.leading_zeros()) as f32
                        };
                        held(exp.min(bits as f32))
                    } else {
                        held(bits as f32)
                    }
                }
                Op::Cast(Cast::SiToFp, x) => {
                    let bits = self.int_bits(self.type_of(*x))?;
                    held(bits.saturating_sub(1) as f32)
                }
                Op::Cast(Cast::Bitcast, x) => {
                    self.bounded_bits(*x, self.type_of(v), depth, joins, budget, memo)
                }
                Op::Bin(Bin::Mul, a, b) => held(
                    self.bounded_memo(*a, depth, joins, budget, memo)?
                        + self.bounded_memo(*b, depth, joins, budget, memo)?,
                ),
                Op::Bin(Bin::Add | Bin::Sub, a, b) => held(
                    self.bounded_memo(*a, depth, joins, budget, memo)?
                        .max(self.bounded_memo(*b, depth, joins, budget, memo)?)
                        + 1.0,
                ),
                Op::Select(_, a, b) => Some(
                    self.bounded_memo(*a, depth, joins, budget, memo)?
                        .max(self.bounded_memo(*b, depth, joins, budget, memo)?),
                ),
                Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => {
                    let mut max = f32::NEG_INFINITY;
                    for &(x, _) in incoming {
                        max = max.max(self.bounded_memo(x, depth, joins, budget, memo)?);
                    }
                    Some(max)
                }
                Op::Call(_, args) => {
                    let (_, code) = self.int_k(*args.first()?)?;
                    match (code, &args[1..]) {
                        // Saturated, a fraction, a cosine or sine (of a number).
                        (7, [_]) => Some(0.0),
                        (6, [x]) => self.bounded_memo(*x, depth, joins, budget, memo),
                        // `Exp` (`2^x`) with `|x| <= 2^6 = 64` stays finite (`<= 2^64 < 2^126`).
                        (21, [x]) => self
                            .bounded_memo(*x, depth, joins, budget, memo)
                            .filter(|&b| b <= 6.0)
                            .map(|b| 2.0f32.powf(b)),
                        (22 | 12 | 13, [x]) => {
                            self.bounded_memo(*x, depth, joins, budget, memo).map(|_| 0.0)
                        }
                        // Sqrt of a provably non-negative bounded value (`fabs` or `max(_, >= 0)`).
                        (24, [x]) => {
                            let nonneg = match *x {
                                V::Inst(j) => match &self.insts[j as usize].op {
                                    Op::Call(_, inner) => match inner.first().and_then(|a| self.int_k(*a)) {
                                        Some((_, 6)) => true,
                                        Some((_, 35)) => inner[1..]
                                            .iter()
                                            .any(|&o| self.float_k(o).is_some_and(|k| k >= 0.0)),
                                        _ => false,
                                    },
                                    _ => false,
                                },
                                _ => self.float_k(*x).is_some_and(|k| k >= 0.0),
                            };
                            nonneg
                                .then(|| {
                                    self.bounded_memo(*x, depth, joins, budget, memo)
                                        .map(|b| (b * 0.5).ceil().max(0.0))
                                })
                                .flatten()
                        }
                        (26..=29, [x]) => {
                            held(self.bounded_memo(*x, depth, joins, budget, memo)? + 1.0)
                        }
                        // Of two numbers; or one of them the other way round: the
                        // minimum (36) of a constant and a maximum of another.
                        (35 | 36, [a, b]) => match (
                            self.bounded_memo(*a, depth, joins, budget, memo),
                            self.bounded_memo(*b, depth, joins, budget, memo),
                        ) {
                            (Some(x), Some(y)) => Some(x.max(y)),
                            _ => {
                                let other = if code == 35 { 36 } else { 35 };
                                let (inner, k) =
                                    if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                                let k = self
                                    .float_k(k)
                                    .and_then(|_| self.bounded_memo(k, depth, joins, budget, memo))?;
                                let V::Inst(j) = inner else { return None };
                                let Op::Call(_, inner) = &self.insts[j as usize].op else {
                                    return None;
                                };
                                let (_, code) = self.int_k(*inner.first()?)?;
                                let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                                (code == other).then_some(())?;
                                Some(k.max(self.bounded_memo(*low, depth, joins, budget, memo)?))
                            }
                        },
                        (46, [a, b, c]) => held(
                            (self.bounded_memo(*a, depth, joins, budget, memo)?
                                + self.bounded_memo(*b, depth, joins, budget, memo)?)
                            .max(self.bounded_memo(*c, depth, joins, budget, memo)?)
                                + 1.0,
                        ),
                        _ => None,
                    }
                }
                _ => None,
            }
        })();
        memo[slot].1 = res;
        res
    }

    fn match_mbcnt_clamped_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        match &self.insts[idx as usize].op {
            Op::Select(cond, t, f) => {
                let V::Inst(ci) = *cond else { return None };
                let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
                    return None;
                };
                if self.int_k(k) != Some((32, 32)) {
                    return None;
                }
                match p {
                    pred::IUGE if self.int_k(*t) == Some((32, 32)) && *f == x => Some(x),
                    pred::IULT if self.int_k(*f) == Some((32, 32)) && *t == x => Some(x),
                    _ => None,
                }
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                let [op_v, a, b] = args.as_slice() else {
                    return None;
                };
                if self.int_k(*op_v) != Some((32, 40)) {
                    return None;
                }
                if self.int_k(*b) == Some((32, 32)) {
                    Some(*a)
                } else if self.int_k(*a) == Some((32, 32)) {
                    Some(*b)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn match_mbcnt_excess_32(&self, v: V) -> Option<V> {
        let V::Inst(idx) = v else {
            return None;
        };
        let Op::Select(cond, t, f) = self.insts[idx as usize].op else {
            return None;
        };
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, x, k) = self.insts[ci as usize].op else {
            return None;
        };
        if self.int_k(k) != Some((32, 32)) {
            return None;
        }
        let is_sub_32 = |sub_v: V| -> bool {
            let V::Inst(si) = sub_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Sub, a, b) if a == x && self.int_k(b) == Some((32, 32))
            )
        };
        match p {
            pred::IULT if self.int_k(t) == Some((32, 0)) && is_sub_32(f) => Some(x),
            pred::IUGE if self.int_k(f) == Some((32, 0)) && is_sub_32(t) => Some(x),
            _ => None,
        }
    }

    fn u32_upper_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(idx) = v else {
            return u32::MAX;
        };
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.u32_upper_bound(*a, depth - 1)
                    .min(self.u32_upper_bound(*b, depth - 1))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((32, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.u32_upper_bound(*a, depth - 1) >> sh
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Add, a, b) => self
                .u32_upper_bound(*a, depth - 1)
                .saturating_add(self.u32_upper_bound(*b, depth - 1)),
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let src_max = ((1u64 << from_bits) - 1) as u32;
                    self.u32_upper_bound(*x, depth - 1).min(src_max)
                } else {
                    u32::MAX
                }
            }
            Op::Select(_cond, t, f) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let ub = self.u32_upper_bound(x, depth - 1);
                    if ub < u32::MAX {
                        return ub.saturating_sub(32);
                    }
                }
                self.u32_upper_bound(*t, depth - 1)
                    .max(self.u32_upper_bound(*f, depth - 1))
            }
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" => {
                if let [op_v, a, b] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 40))
                {
                    self.u32_upper_bound(*a, depth - 1)
                        .min(self.u32_upper_bound(*b, depth - 1))
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveGetLaneIndex" => {
                let mw = crate::emit::lower::host_max_wave();
                if mw > 0 && mw <= 64 {
                    mw - 1
                } else {
                    u32::MAX
                }
            }
            Op::Extract(V::Inst(load), 0) if self.is_view_shift_load(*load) => {
                SHIFT_STRUCTURE.max(12)
            }
            Op::Cast(Cast::Bitcast, V::Inst(e))
                if matches!(self.insts[*e as usize].op, Op::Extract(V::Inst(load), 0) if self.is_view_shift_load(load)) =>
            {
                SHIFT_STRUCTURE.max(12)
            }
            _ => u32::MAX,
        }
    }

    /// True if `load` is a `rawBufferLoad` from `SLOT_SHIFTS` (`t253`, space 1):
    /// the host only writes `0, 4, 8, 12` or `SHIFT_STRUCTURE` (`0x80`) there
    /// (`funkyraptorzz/funk-larp` `9d316bd`, GPL-3.0).
    fn is_view_shift_load(&self, load: u32) -> bool {
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return false;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(&V::Inst(ann)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(bound)) = aargs.get(1) else {
            return false;
        };
        let Op::Call(bf, bargs) = &self.insts[bound as usize].op else {
            return false;
        };
        if self.funcs[*bf as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let [_, V::Const(bind), index, nonuniform] = bargs.as_slice() else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let reg = |k: usize| self.int_k(V::Const(fields[k])).map(|(_, v)| v);
        fields.len() == 4
            && self.int_k(*nonuniform) == Some((1, 0))
            && reg(0) == Some(u64::from(SLOT_SHIFTS))
            && reg(1) == Some(u64::from(SLOT_SHIFTS))
            && self.int_k(*index).map(|(_, v)| v) == Some(u64::from(SLOT_SHIFTS))
            && reg(2) == Some(u64::from(ROOT_CBV_SPACE))
            && reg(3) == Some(0)
    }

    /// Replaces remaining 2-op unsigned wrap guards `select(x+y <u y, x, x+y)` with a single
    /// bit-exact `dx.op.binary.i32 UMax(x+y, x)` (`funkyraptorzz/funk-larp` `9d316bd`, GPL-3.0).
    fn wrap_guards_to_max(&mut self) -> bool {
        let Some(umax) = self.funcs.iter().position(|f| {
            f.name == "dx.op.binary.i32"
                && f.attr == Some(Attr::ReadNone)
                && matches!(
                    &self.types[f.ty.0 as usize],
                    TypeDef::Func(ret, params) if self.int_bits(*ret) == Some(32) && params.len() == 3
                )
        }) else {
            return false;
        };
        let mut found = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                let Op::Select(V::Inst(c), t, f) = inst.op else {
                    continue;
                };
                if self.int_bits(inst.ty) != Some(32) {
                    continue;
                }
                let Op::Cmp(p, l, r) = self.insts[c as usize].op else {
                    continue;
                };
                let (sum, term, on_wrap) = match p {
                    pred::IULT => (l, r, true),
                    pred::IUGT => (r, l, true),
                    pred::IUGE => (l, r, false),
                    pred::IULE => (r, l, false),
                    _ => continue,
                };
                let V::Inst(s) = sum else { continue };
                let Op::Bin(Bin::Add, x, y) = self.insts[s as usize].op else {
                    continue;
                };
                let (wrapped, kept) = if on_wrap { (t, f) } else { (f, t) };
                if (term == x || term == y) && kept == sum && (wrapped == x || wrapped == y) {
                    found.push((i, sum, wrapped));
                }
            }
        }
        if found.is_empty() {
            return false;
        }
        let op = self.i32(39);
        for (i, sum, wrapped) in found {
            self.insts[i as usize].op = Op::Call(umax as u32, vec![op, sum, wrapped]);
        }
        true
    }

    /// [`RAYQ`]: inline ray queries (`dx.op.allocateRayQuery`) of the same constant flags whose
    /// lives never meet share one allocation (`funkyraptorzz/funk-larp` `6a8110c`, GPL-3.0).
    fn coalesce_ray_queries(&mut self) -> bool {
        let Some(alloc) = self.funcs.iter().position(|f| f.name == "dx.op.allocateRayQuery") else {
            return false;
        };
        if self.blocks.is_empty() {
            return false;
        }
        let query_op: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rayQuery_"))
            .collect();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut at: FxHashMap<u32, (usize, usize, u64)> = FxHashMap::default();
        let mut order = Vec::new();
        for &b in &tree.order {
            for (p, &i) in self.blocks[b].body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && *f as usize == alloc
                {
                    let Some((_, flags)) = args.get(1).and_then(|&v| self.int_k(v)) else {
                        return false;
                    };
                    at.insert(i, (b, p, flags));
                    order.push(i);
                }
            }
        }
        if order.len() < 2 {
            return false;
        }
        let mut uses: FxHashMap<u32, Vec<(usize, usize)>> = FxHashMap::default();
        for b in 0..n {
            let blk = &self.blocks[b];
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && at.contains_key(&c)
            {
                return false;
            }
            for &i in &blk.phis {
                let mut escapes = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    escapes |= matches!(v, V::Inst(x) if at.contains_key(&x));
                });
                if escapes {
                    return false;
                }
            }
            for (p, &i) in blk.body.iter().enumerate() {
                let op = &self.insts[i as usize].op;
                let query = matches!(op, Op::Call(f, _) if query_op[*f as usize]);
                let mut k = 0;
                let mut escapes = false;
                for_each_operand(op, |v| {
                    if let V::Inst(x) = v
                        && at.contains_key(&x)
                    {
                        if query && k == 1 {
                            uses.entry(x).or_default().push((b, p));
                        } else {
                            escapes = true;
                        }
                    }
                    k += 1;
                });
                if escapes {
                    return false;
                }
            }
        }
        struct Life {
            live_in: Vec<bool>,
            live_out: Vec<bool>,
            last: FxHashMap<usize, usize>,
        }
        let life_of = |q: u32| -> Life {
            let (db, dp, _) = at[&q];
            let mut l = Life {
                live_in: vec![false; n],
                live_out: vec![false; n],
                last: FxHashMap::default(),
            };
            let mut work = Vec::new();
            for &(ub, up) in uses.get(&q).map(Vec::as_slice).unwrap_or(&[]) {
                let last = l.last.entry(ub).or_insert(up);
                *last = (*last).max(up);
                if ub == db && up > dp {
                    continue;
                }
                if !l.live_in[ub] {
                    l.live_in[ub] = true;
                    work.push(ub);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    l.live_out[p] = true;
                    if p != db && !l.live_in[p] {
                        l.live_in[p] = true;
                        work.push(p);
                    }
                }
            }
            l
        };
        let lives: FxHashMap<u32, Life> = order.iter().map(|&q| (q, life_of(q))).collect();
        let live_at = |q: u32, b: usize, p: usize| -> bool {
            let (db, dp, _) = at[&q];
            let l = &lives[&q];
            let born = if b == db { p >= dp } else { l.live_in[b] };
            born && (l.live_out[b] || l.last.get(&b).is_some_and(|&u| u > p))
        };
        let meet = |a: u32, b: u32| -> bool {
            let (ab, ap, _) = at[&a];
            let (bb, bp, _) = at[&b];
            live_at(b, ab, ap) || live_at(a, bb, bp)
        };
        let mut colours: Vec<(u64, Vec<u32>)> = Vec::new();
        for &q in order.iter().filter(|q| uses.contains_key(q)) {
            let flags = at[&q].2;
            match colours
                .iter_mut()
                .find(|(f, members)| *f == flags && members.iter().all(|&m| !meet(m, q)))
            {
                Some((_, members)) => members.push(q),
                None => colours.push((flags, vec![q])),
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut gone: Vec<u32> = Vec::new();
        for (_, members) in &colours {
            let [first, rest @ ..] = &members[..] else {
                continue;
            };
            if rest.is_empty() {
                continue;
            }
            gone.push(*first);
            for &q in rest {
                repl[q as usize] = Some(V::Inst(*first));
                gone.push(q);
            }
        }
        if gone.is_empty() {
            return false;
        }
        let firsts: Vec<u32> = gone
            .iter()
            .copied()
            .filter(|q| repl[*q as usize].is_none())
            .collect();
        for blk in &mut self.blocks {
            blk.body.retain(|i| !gone.contains(i));
        }
        self.blocks[0].body.splice(0..0, firsts);
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Computes a sound, tight `dx.viewIdState` dependency matrix for VS/PS stages:
    /// traces SSA dataflow, memory (`Store`/`Load`/atomics), `discard`, and conditional branch
    /// control dependence from `loadInput` scalars (`0..ni`) to `storeOutput` scalars (`0..no`).
    /// Returns `None` if `ni > 128` or any unsupported shape requires the conservative all-ones mask.
    pub(crate) fn view_id_deps(
        &self,
        inputs: &[crate::emit::container::SigElement],
        outputs: &[crate::emit::container::SigElement],
        ni: u32,
        no: u32,
    ) -> Option<Vec<u32>> {
        if ni == 0 || no == 0 || ni > 128 || self.blocks.is_empty() {
            return None;
        }
        let all_in: u128 = if ni == 128 { u128::MAX } else { (1u128 << ni) - 1 };
        let mut deps = vec![0u128; self.insts.len()];
        let mut mem_deps = 0u128;
        let mut ctrl_deps = 0u128;
        let mut discard_deps = 0u128;

        // Classify DXIL call functions once.
        let mut is_load_input = vec![false; self.funcs.len()];
        let mut is_eval_input = vec![false; self.funcs.len()];
        let mut is_store_output = vec![false; self.funcs.len()];
        let mut is_discard = vec![false; self.funcs.len()];
        for (fi, f) in self.funcs.iter().enumerate() {
            let n = f.name.strip_prefix("dx.op.").unwrap_or("");
            if n.starts_with("loadInput.") {
                is_load_input[fi] = true;
            } else if n.starts_with("evalSnapped.")
                || n.starts_with("evalSampleIndex.")
                || n.starts_with("evalCentroid.")
                || n.starts_with("attributeAtVertex.")
            {
                is_eval_input[fi] = true;
            } else if n.starts_with("storeOutput.") {
                is_store_output[fi] = true;
            } else if n == "discard" {
                is_discard[fi] = true;
            }
        }

        // Fixed-point forward taint over SSA + memory + control conditions.
        for _ in 0..8 {
            let mut changed = false;
            for (bi, blk) in self.blocks.iter().enumerate() {
                let blk_ctrl = if bi == 0 { 0 } else { ctrl_deps };
                for &id in blk.phis.iter().chain(&blk.body) {
                    let inst = &self.insts[id as usize];
                    let mut mask = deps[id as usize];
                    match &inst.op {
                        Op::Call(f, args) if is_load_input[*f as usize] => {
                            let sig = args.get(1).and_then(|&v| self.int_k(v)).map(|(_, k)| k as usize);
                            let row_off = args.get(2).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                            let col = args.get(3).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                            if let (Some(si), Some(ro), Some(c)) = (sig, row_off, col)
                                && let Some(el) = inputs.get(si)
                                && let Some(base_row) = el.row
                            {
                                let scalar = (base_row + ro) * 4 + u32::from(el.col) + c;
                                if scalar < ni {
                                    mask |= 1u128 << scalar;
                                } else {
                                    mask |= all_in;
                                }
                            } else {
                                mask |= all_in;
                            }
                        }
                        Op::Call(f, args) if is_eval_input[*f as usize] => {
                            if let Some((_, si)) = args.get(1).and_then(|&v| self.int_k(v))
                                && let Some(el) = inputs.get(si as usize)
                                && let Some(base_row) = el.row
                            {
                                for c in 0..u32::from(el.cols) {
                                    let scalar = base_row * 4 + u32::from(el.col) + c;
                                    if scalar < ni {
                                        mask |= 1u128 << scalar;
                                    }
                                }
                            } else {
                                mask |= all_in;
                            }
                            for &a in args.iter().skip(2) {
                                if let V::Inst(x) = a {
                                    mask |= deps[x as usize];
                                }
                            }
                        }
                        Op::Call(f, args) if is_discard[*f as usize] => {
                            let mut d = blk_ctrl;
                            if let Some(&V::Inst(x)) = args.get(1) {
                                d |= deps[x as usize];
                            }
                            if (discard_deps | d) != discard_deps {
                                discard_deps |= d;
                                changed = true;
                            }
                        }
                        Op::Load(ptr) => {
                            mask |= mem_deps;
                            if let V::Inst(x) = *ptr {
                                mask |= deps[x as usize];
                            }
                        }
                        Op::Store(val, ptr) | Op::AtomicRmw(_, ptr, val) => {
                            let mut m = blk_ctrl;
                            if let V::Inst(x) = *val {
                                m |= deps[x as usize];
                            }
                            if let V::Inst(x) = *ptr {
                                m |= deps[x as usize];
                            }
                            if (mem_deps | m) != mem_deps {
                                mem_deps |= m;
                                changed = true;
                            }
                            mask |= mem_deps;
                        }
                        Op::CmpXchg(ptr, cmp, val) => {
                            let mut m = blk_ctrl;
                            for v in [*ptr, *cmp, *val] {
                                if let V::Inst(x) = v {
                                    m |= deps[x as usize];
                                }
                            }
                            if (mem_deps | m) != mem_deps {
                                mem_deps |= m;
                                changed = true;
                            }
                            mask |= mem_deps;
                        }
                        Op::Phi(inc) => {
                            mask |= ctrl_deps;
                            for &(v, _) in inc {
                                if let V::Inst(x) = v {
                                    mask |= deps[x as usize];
                                }
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(x) = v {
                                    mask |= deps[x as usize];
                                }
                            });
                        }
                    }
                    if mask != deps[id as usize] {
                        deps[id as usize] = mask;
                        changed = true;
                    }
                }
                if let Some(Term::CondBr(V::Inst(cond), ..)) = blk.term {
                    let c = deps[cond as usize];
                    if (ctrl_deps | c) != ctrl_deps {
                        ctrl_deps |= c;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Map each output scalar (0..no) -> bitmask of input scalars (0..ni) it depends on.
        let mut out_deps = vec![0u128; no as usize];
        let mut saw_store = false;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let blk_ctrl = discard_deps | if bi == 0 { 0 } else { ctrl_deps };
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !is_store_output[*f as usize] {
                    continue;
                }
                saw_store = true;
                let mut val_dep = blk_ctrl;
                if let Some(&V::Inst(x)) = args.get(4) {
                    val_dep |= deps[x as usize];
                }
                let sig = args.get(1).and_then(|&v| self.int_k(v)).map(|(_, k)| k as usize);
                let row_off = args.get(2).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                let col = args.get(3).and_then(|&v| self.int_k(v)).map(|(_, k)| k as u32);
                if let (Some(si), Some(ro), Some(c)) = (sig, row_off, col)
                    && let Some(el) = outputs.get(si)
                {
                    if let Some(base_row) = el.row {
                        let out_scalar = (base_row + ro) * 4 + u32::from(el.col) + c;
                        if (out_scalar as usize) < out_deps.len() {
                            out_deps[out_scalar as usize] |= val_dep;
                        }
                    }
                } else {
                    // Dynamic output index: conservatively mark all outputs dependent on `val_dep`.
                    for od in &mut out_deps {
                        *od |= val_dep;
                    }
                }
            }
        }
        if !saw_store {
            return None;
        }
        let words_per_in = no.div_ceil(32) as usize;
        let mut out = vec![0u32; (ni as usize) * words_per_in];
        for (o, &mask) in out_deps.iter().enumerate() {
            let word = o / 32;
            let bit = 1u32 << (o % 32);
            let mut m = mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                if i < ni as usize {
                    out[i * words_per_in + word] |= bit;
                }
            }
        }
        Some(out)
    }

    /// True if float `v` is provably finite, non-zero, and non-subnormal (`f32::is_normal`),
    /// peeling selects, sign/abs modifiers, `v_cndmask` bitcasts, and Frisvad/Duff ONB
    /// same-sign offsets `x + select(x >= 0, k_pos, k_neg)` (`G6` VIctory-xmem + `G5` ReVIctory).
    pub(crate) fn finite_nonzero(&self, v: V, depth: u32) -> bool {
        let mut budget = 64u32;
        self.finite_nonzero_budget(v, depth, &mut budget)
    }

    fn finite_nonzero_budget(&self, v: V, depth: u32, budget: &mut u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_normal();
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match &self.insts[i as usize].op {
            Op::Select(_, a, b) => {
                self.finite_nonzero_budget(*a, depth, budget)
                    && self.finite_nonzero_budget(*b, depth, budget)
            }
            Op::Bin(Bin::Sub, z, x) if self.float_k(*z) == Some(0.0) => {
                self.finite_nonzero_budget(*x, depth, budget)
            }
            Op::Bin(Bin::Add, a, b)
                if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) =>
            {
                self.nonzero_same_sign_offset(*a, *b) || self.nonzero_same_sign_offset(*b, *a)
            }
            Op::Cast(Cast::Bitcast, x) if self.int_bits(self.type_of(*x)) == Some(32) => {
                self.finite_nonzero_bits(*x, depth, budget)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return false;
                };
                code == 6 && args.len() == 2 && self.finite_nonzero_budget(args[1], depth, budget)
            }
            _ => false,
        }
    }

    /// Recognizes Frisvad/Duff ONB `x + select(x >= 0, k_pos, k_neg)` where `x` is
    /// bounded finite and `k_pos > 0`, `k_neg < 0` (guaranteeing strictly normal nonzero).
    fn nonzero_same_sign_offset(&self, var: V, sel: V) -> bool {
        if self.bounded(var, 8).is_none() {
            return false;
        }
        let V::Inst(si) = sel else { return false };
        let Op::Select(cond, tv, fv) = self.insts[si as usize].op else {
            return false;
        };
        let (Some(kt), Some(kf)) = (self.float_k(tv), self.float_k(fv)) else {
            return false;
        };
        if !kt.is_normal() || !kf.is_normal() {
            return false;
        }
        let V::Inst(ci) = cond else { return false };
        let Op::Cmp(p, lhs, rhs) = self.insts[ci as usize].op else {
            return false;
        };
        if p > pred::TRUE || (p & 8) != 0 {
            return false;
        }
        let (cmp_var, p_norm) = if self.float_k(rhs) == Some(0.0) {
            (lhs, p)
        } else if self.float_k(lhs) == Some(0.0) {
            let sw = (p & 9) | ((p & 2) << 1) | ((p & 4) >> 1);
            (rhs, sw)
        } else {
            return false;
        };
        if cmp_var != var {
            return false;
        }
        let gt = (p_norm & 2) != 0;
        let lt = (p_norm & 4) != 0;
        if gt && !lt {
            kt > 0.0 && kf < 0.0
        } else if lt && !gt {
            kt < 0.0 && kf > 0.0
        } else {
            false
        }
    }

    fn finite_nonzero_bits(&self, v: V, depth: u32, budget: &mut u32) -> bool {
        if let Some((_, k)) = self.int_k(v) {
            return f32::from_bits(k as u32).is_normal();
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if matches!(self.types[self.type_of(y).0 as usize], TypeDef::Float) =>
            {
                self.finite_nonzero_budget(y, depth, budget)
            }
            Op::Select(_, a, b) => {
                self.finite_nonzero_bits(a, depth, budget)
                    && self.finite_nonzero_bits(b, depth, budget)
            }
            Op::Bin(Bin::And, a, b) => match (self.int_k(a), self.int_k(b)) {
                (Some((_, 0x7FFF_FFFF)), _) => self.finite_nonzero_bits(b, depth, budget),
                (_, Some((_, 0x7FFF_FFFF))) => self.finite_nonzero_bits(a, depth, budget),
                _ => false,
            },
            Op::Bin(Bin::Xor, a, b) => match (self.int_k(a), self.int_k(b)) {
                (Some((_, 0x8000_0000)), _) => self.finite_nonzero_bits(b, depth, budget),
                (_, Some((_, 0x8000_0000))) => self.finite_nonzero_bits(a, depth, budget),
                _ => false,
            },
            _ => false,
        }
    }

    /// Decomposes a 32-bit integer value as `coeff * base` (mod 2^32) for simple
    /// linear multiples (`x`, `x << k`, `x * k`, `0 - x`) (`G6`, VIctory-xmem).
    fn affine_mul(&self, v: V) -> (V, i64) {
        if let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Bin(Bin::Shl, x, sh)
                    if self.int_k(sh).is_some_and(|(b, s)| b == 32 && s < 31) =>
                {
                    let s = self.int_k(sh).unwrap().1;
                    return (x, 1i64 << s);
                }
                Op::Bin(Bin::Mul, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        return (a, i64::from(k as u32 as i32));
                    }
                    if let Some((32, k)) = self.int_k(a) {
                        return (b, i64::from(k as u32 as i32));
                    }
                }
                Op::Bin(Bin::Sub, z, x) if self.int_k(z) == Some((32, 0)) => {
                    return (x, -1);
                }
                _ => {}
            }
        }
        (v, 1)
    }

    /// Sound inclusive unsigned 32-bit range `[lo, hi]` for `v`, using
    /// `self.threads`, dominating branch upper bounds in `facts`, and acyclic
    /// SSA arithmetic/PHI propagation (`G6`, VIctory-xmem). Strictly refuses to
    /// propagate per-lane `facts.upper` through cross-lane `WaveReadLaneFirst`.
    /// Memoized per DAG node with a 64-visit budget to prevent exponential
    /// blowup on deep shared SSA integer DAGs.
    fn u32_range(&self, v: V, facts: &Facts, depth: u32, visiting: &mut Vec<u32>) -> (u32, u32) {
        let mut budget = 64u32;
        let mut memo: Vec<(u32, (u32, u32))> = Vec::new();
        self.u32_range_memo(v, facts, depth, &mut budget, visiting, &mut memo)
    }

    fn u32_range_memo(
        &self,
        v: V,
        facts: &Facts,
        depth: u32,
        budget: &mut u32,
        visiting: &mut Vec<u32>,
        memo: &mut Vec<(u32, (u32, u32))>,
    ) -> (u32, u32) {
        let clamp_fact = |r: (u32, u32)| -> (u32, u32) {
            if let Some(&hi) = facts.upper.get(&v) {
                (r.0.min(hi), r.1.min(hi))
            } else {
                r
            }
        };
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32;
            return (k, k);
        }
        let V::Inst(i) = v else {
            return clamp_fact((0, u32::MAX));
        };
        if let Some(&(_, cached)) = memo.iter().find(|&&(id, _)| id == i) {
            return cached;
        }
        if depth == 0 || *budget == 0 || visiting.contains(&i) {
            return clamp_fact((0, u32::MAX));
        }
        *budget -= 1;
        visiting.push(i);
        let d = depth - 1;
        let raw = match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (a, b) = (*a, *b);
                match op {
                    Bin::And => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if rb.0 == rb.1
                            && (rb.0 == u32::MAX
                                || ((rb.0.wrapping_add(1)).is_power_of_two() && ra.1 <= rb.0))
                        {
                            ra
                        } else if ra.0 == ra.1
                            && (ra.0 == u32::MAX
                                || ((ra.0.wrapping_add(1)).is_power_of_two() && rb.1 <= ra.0))
                        {
                            rb
                        } else {
                            (0, ra.1.min(rb.1))
                        }
                    }
                    Bin::Or => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        let bits = 32 - (ra.1 | rb.1).leading_zeros();
                        let mask_hi = if bits >= 32 {
                            u32::MAX
                        } else {
                            ((1u64 << bits) - 1) as u32
                        };
                        (ra.0.max(rb.0), mask_hi.min(ra.1.saturating_add(rb.1)))
                    }
                    Bin::LShr => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if rb.1 < 32 {
                            (ra.0 >> rb.1, ra.1 >> rb.0)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    Bin::Shl => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if rb.1 < 32 && (u64::from(ra.1) << rb.1) <= u64::from(u32::MAX) {
                            (ra.0 << rb.0, ra.1 << rb.1)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    Bin::Add => {
                        let (ba, ca) = self.affine_mul(a);
                        let (bb, cb) = self.affine_mul(b);
                        let c = ca + cb;
                        if ba == bb && c >= 0 {
                            let rx = self.u32_range_memo(ba, facts, d, budget, visiting, memo);
                            if (u64::from(rx.1)).saturating_mul(c as u64) <= u64::from(u32::MAX) {
                                (rx.0 * c as u32, rx.1 * c as u32)
                            } else {
                                (0, u32::MAX)
                            }
                        } else {
                            let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                            let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                            if u64::from(ra.1) + u64::from(rb.1) <= u64::from(u32::MAX) {
                                (ra.0 + rb.0, ra.1 + rb.1)
                            } else {
                                (0, u32::MAX)
                            }
                        }
                    }
                    Bin::Sub => {
                        let (ba, ca) = self.affine_mul(a);
                        let (bb, cb) = self.affine_mul(b);
                        let c = ca - cb;
                        if ba == bb && c >= 0 {
                            let rx = self.u32_range_memo(ba, facts, d, budget, visiting, memo);
                            if (u64::from(rx.1)).saturating_mul(c as u64) <= u64::from(u32::MAX) {
                                (rx.0 * c as u32, rx.1 * c as u32)
                            } else {
                                (0, u32::MAX)
                            }
                        } else {
                            let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                            let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                            if ra.0 >= rb.1 {
                                (ra.0 - rb.1, ra.1 - rb.0)
                            } else {
                                (0, u32::MAX)
                            }
                        }
                    }
                    Bin::Mul => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if u64::from(ra.1) * u64::from(rb.1) <= u64::from(u32::MAX) {
                            (ra.0 * rb.0, ra.1 * rb.1)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    Bin::UDiv => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if rb.0 >= 1 {
                            (ra.0 / rb.1, ra.1 / rb.0)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    Bin::URem => {
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        if rb.1 >= 1 {
                            (0, ra.1.min(rb.1 - 1))
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    _ => (0, u32::MAX),
                }
            }
            Op::Select(_, a, b) => {
                if let Some(x) = self.match_mbcnt_excess_32(v) {
                    let rx = self.u32_range_memo(x, facts, d, budget, visiting, memo);
                    if rx.1 < u32::MAX {
                        (rx.0.saturating_sub(32), rx.1.saturating_sub(32))
                    } else {
                        let (a, b) = (*a, *b);
                        let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                        let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                        (ra.0.min(rb.0), ra.1.max(rb.1))
                    }
                } else {
                    let (a, b) = (*a, *b);
                    let ra = self.u32_range_memo(a, facts, d, budget, visiting, memo);
                    let rb = self.u32_range_memo(b, facts, d, budget, visiting, memo);
                    (ra.0.min(rb.0), ra.1.max(rb.1))
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => (0, ((1u64 << bits) - 1) as u32),
                _ => (0, u32::MAX),
            },
            Op::Phi(inc) => {
                if inc.is_empty() {
                    (0, u32::MAX)
                } else {
                    let mut lo = u32::MAX;
                    let mut hi = 0u32;
                    let mut ok = true;
                    // Do not propagate current-iteration dominating-branch `facts`
                    // (or fact-conditioned `memo` entries) across `Op::Phi` incoming
                    // edges: loop back-edges carry previous-iteration values where
                    // current-iteration branch bounds need not hold (`59-vine-xmem`
                    // `3a4d8da0`, `Peter`, GPL-3.0-or-later, W12D-4). `clamp_fact(raw)`
                    // below still applies any `facts.upper` known directly on the Phi.
                    let empty = Facts::new(0);
                    let mut fresh_memo = Vec::new();
                    for &(val, _) in inc {
                        if let V::Inst(j) = val
                            && visiting.contains(&j)
                        {
                            ok = false;
                            break;
                        }
                        if matches!(
                            val,
                            V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                        ) {
                            ok = false;
                            break;
                        }
                        let r = self.u32_range_memo(
                            val,
                            &empty,
                            d,
                            budget,
                            visiting,
                            &mut fresh_memo,
                        );
                        lo = lo.min(r.0);
                        hi = hi.max(r.1);
                    }
                    if ok { (lo, hi) } else { (0, u32::MAX) }
                }
            }
            Op::Call(_, args) => match args.first().and_then(|a| self.int_k(*a)) {
                Some((32, 95)) if args.len() == 2 => match (self.threads, self.int_k(args[1])) {
                    (Some(t), Some((_, dim))) if dim < 3 && t[dim as usize] > 0 => {
                        (0, t[dim as usize] - 1)
                    }
                    _ => (0, u32::MAX),
                },
                Some((32, 96)) if args.len() == 1 => match self.threads {
                    Some([x, y, z]) => {
                        let total = x.saturating_mul(y).saturating_mul(z);
                        if total > 0 {
                            (0, total - 1)
                        } else {
                            (0, u32::MAX)
                        }
                    }
                    None => (0, u32::MAX),
                },
                Some((32, 111)) if args.len() == 1 => {
                    let mw = crate::emit::lower::host_max_wave();
                    if mw > 0 && mw <= 64 {
                        (0, mw - 1)
                    } else {
                        (0, 63)
                    }
                }
                // Cross-lane read: global SSA bounds hold for every lane, but per-lane
                // dominating branch facts in `facts.upper` need not hold on lane 0!
                Some((32, 118)) if args.len() == 2 => {
                    let empty = Facts::new(0);
                    let mut fresh_memo = Vec::new();
                    self.u32_range_memo(args[1], &empty, d, budget, visiting, &mut fresh_memo)
                }
                Some((32, 40)) if args.len() == 3 => {
                    let ra = self.u32_range_memo(args[1], facts, d, budget, visiting, memo);
                    let rb = self.u32_range_memo(args[2], facts, d, budget, visiting, memo);
                    (ra.0.min(rb.0), ra.1.min(rb.1))
                }
                Some((32, 39)) if args.len() == 3 => {
                    let ra = self.u32_range_memo(args[1], facts, d, budget, visiting, memo);
                    let rb = self.u32_range_memo(args[2], facts, d, budget, visiting, memo);
                    (ra.0.max(rb.0), ra.1.max(rb.1))
                }
                _ => (0, u32::MAX),
            },
            _ => (0, u32::MAX),
        };
        visiting.pop();
        let res = clamp_fact(raw);
        if *budget > 0 {
            memo.push((i, res));
        }
        res
    }

    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(id) = v else { return None };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb))
                } else if let Some((a_bits, ka)) = self.int_k(a)
                    && a_bits == bits
                {
                    Some((b, ka))
                } else {
                    None
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                if let Some((b_bits, kb)) = self.int_k(b)
                    && b_bits == bits
                {
                    Some((a, kb.wrapping_neg()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    fn is_wave_uniform_handle_index(&self, v: V) -> bool {
        if self.int_k(v).is_some() {
            return true;
        }
        let V::Inst(i) = v else {
            return false;
        };
        let Op::Call(f, _) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    fn fold_bitcast(&mut self, v: V, to: Ty) -> Option<V> {
        let from = self.type_of(v);
        if from == to {
            return Some(v);
        }
        if let Some(&Op::Cast(Cast::Bitcast, x)) = self.op_of(v)
            && self.type_of(x) == to
        {
            return Some(x);
        }
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Int(bits)
                if self.types[to.0 as usize] == TypeDef::Float
                    && self.int_bits(from) == Some(32)
                    && !is_snan_f32(bits as u32) =>
            {
                Some(self.f32(bits as u32))
            }
            Const::Int(bits)
                if self.types[to.0 as usize] == TypeDef::Half
                    && self.int_bits(from) == Some(16)
                    && !is_snan_f16(bits as u16) =>
            {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => {
                Some(self.int_const(to, i64::from(bits as i16)))
            }
            _ => None,
        }
    }

    fn negated_float(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, zero, x) = self.op_of(v)? else {
            return None;
        };
        (self.f32_value(zero) == Some(0.0)).then_some(x)
    }

    /// [`FOLD`]: rewrites `CondBr(xor c, true, t, f)` -> `CondBr(c, f, t)`
    /// (`17-revive` `15e0e1b` / `iceboerg00/larp-amd`, GPL-3.0).
    fn branch_on_plain_conditions(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if let Some(Term::CondBr(mut c, mut t, mut f)) = self.blocks[b].term
                && t != f
            {
                let mut flipped = false;
                while let Some(inner) = self.bool_not(c) {
                    c = inner;
                    std::mem::swap(&mut t, &mut f);
                    flipped = true;
                }
                if flipped {
                    self.blocks[b].term = Some(Term::CondBr(c, t, f));
                    changed = true;
                }
            }
        }
        changed
    }

    /// Returns the non-constant operand if `(a, b)` tests a float against `±0.0`.
    fn zero_tested(&self, a: V, b: V) -> Option<V> {
        if self.f32_value(b) == Some(0.0) {
            Some(a)
        } else if self.f32_value(a) == Some(0.0) {
            Some(b)
        } else {
            None
        }
    }

    /// Conservative D3D-ULP simplification of `select(c, +0.0, x * y)` (`v_mul_legacy_f32`
    /// zero-guard, `17-revive` `6583831`, GPL-3.0). Preserves exact IEEE sign-of-zero
    /// and `0 * Inf/NaN` semantics (strictly excludes unsound `host_fast` transforms).
    fn legacy_mul_guard(&self, c: V, x: V, y: V) -> LegacyGuard {
        let test_of = |cond: V| -> Option<V> {
            let &Op::Cmp(pred::OEQ, a, b) = self.op_of(cond)? else {
                return None;
            };
            self.zero_tested(a, b)
        };
        let both_nonneg_finite = || {
            self.is_provably_finite_f32(x)
                && self.is_strict_nonneg_f32(x)
                && self.is_provably_finite_f32(y)
                && self.is_strict_nonneg_f32(y)
        };
        if let Some(tested) = test_of(c)
            && (tested == x || tested == y)
        {
            if self.is_provably_nonzero_finite_f32(tested) || both_nonneg_finite() {
                return LegacyGuard::Product;
            }
            return LegacyGuard::Keep;
        }
        if let Some(&Op::Bin(Bin::Or, l, r)) = self.op_of(c)
            && let (Some(tl), Some(tr)) = (test_of(l), test_of(r))
            && ((tl == x && tr == y) || (tl == y && tr == x))
        {
            let l_nz = self.is_provably_nonzero_finite_f32(tl);
            let r_nz = self.is_provably_nonzero_finite_f32(tr);
            if (l_nz && r_nz) || both_nonneg_finite() {
                return LegacyGuard::Product;
            }
            if l_nz {
                return LegacyGuard::Only(r);
            }
            if r_nz {
                return LegacyGuard::Only(l);
            }
        }
        LegacyGuard::Keep
    }

    fn binary_i32_operands(&self, op: &Op, opcode: i64) -> Option<(V, V)> {
        let Op::Call(f, args) = op else { return None };
        let [code, a, b] = args[..] else {
            return None;
        };
        (self.int_value(code) == Some(opcode) && self.funcs[*f as usize].name == "dx.op.binary.i32")
            .then_some((a, b))
    }

    /// The unsigned input and limit of a DXIL UMin with at least one constant operand.
    fn umin_limit(&self, op: &Op) -> Option<(V, u64)> {
        let (a, b) = self.binary_i32_operands(op, 40)?;
        self.int_k(b)
            .map(|(_, limit)| (a, limit))
            .or_else(|| self.int_k(a).map(|(_, limit)| (b, limit)))
    }

    fn and_mask(&self, v: V, k: u32) -> Option<V> {
        let &Op::Bin(Bin::And, a, b) = self.op_of(v)? else {
            return None;
        };
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(a, b)| (self.int_k(b) == Some((32, k.into()))).then_some(a))
    }

    fn unary_arg(&self, v: V, name: &str, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, name)? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    fn rounded_half_source(&self, v: V) -> Option<V> {
        self.unary_arg(v, "dx.op.legacyF32ToF16", 130)
    }

    /// The widening conversion consumes only the low half of its operand.
    fn widened_half_source(&self, bits: V) -> Option<V> {
        let bits = self.and_mask(bits, 0xffff).unwrap_or(bits);
        if let Some(&Op::Bin(Bin::LShr, packed, shift)) = self.op_of(bits)
            && self.int_value(shift) == Some(16)
        {
            let high = |v| match self.op_of(v) {
                Some(&Op::Bin(Bin::Shl, x, n)) if self.int_value(n) == Some(16) => {
                    self.rounded_half_source(x)
                }
                _ => None,
            };
            return match self.op_of(packed) {
                Some(&Op::Bin(Bin::Or, a, b)) => [(a, b), (b, a)].into_iter().find_map(|(a, b)| {
                    (self.unsigned_max(b, 32, 6) <= 0xffff)
                        .then(|| high(a))
                        .flatten()
                }),
                _ => high(packed),
            };
        }
        if let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(bits) {
            return [(a, b), (b, a)].into_iter().find_map(|(a, b)| {
                self.rounded_half_source(a)
                    .filter(|_| self.low_bits_zero(b, 16, 6))
            });
        }
        self.rounded_half_source(bits)
    }

    fn low_ones_width(&self, v: V) -> Option<V> {
        let &Op::Bin(Bin::Sub, shifted, one) = self.op_of(v)? else {
            return None;
        };
        let &Op::Bin(Bin::Shl, base, n) = self.op_of(shifted)? else {
            return None;
        };
        (self.int_k(one) == Some((32, 1)) && base == one).then_some(n)
    }

    /// The comparison of an unsigned value against 32, with the true side
    /// taken at 32 and above.
    fn at_least_32(&self, test: V) -> Option<V> {
        match *self.op_of(test)? {
            Op::Cmp(pred::IUGE, x, n) | Op::Cmp(pred::IULE, n, x)
                if self.int_k(n) == Some((32, 32)) =>
            {
                Some(x)
            }
            Op::Cmp(pred::IUGT, x, n) | Op::Cmp(pred::IULT, n, x)
                if self.int_k(n) == Some((32, 31)) =>
            {
                Some(x)
            }
            _ => None,
        }
    }

    fn countbits_clamp(&self, bits: V) -> Option<V> {
        let &Op::Select(test, full, partial) = self.op_of(bits)? else {
            return None;
        };
        let x = self.at_least_32(test)?;
        let n = self.low_ones_width(partial)?;
        if self.int_k(full) != Some((32, u32::MAX.into())) {
            return None;
        }
        if self.and_mask(n, 31) == Some(x) || (n == x && self.unsigned_max(x, 32, 6) <= 31) {
            return Some(x);
        }
        // Reuse may have narrowed (x & 63) & 31 to x & 31.
        let base = self.and_mask(x, 63)?;
        (self.and_mask(n, 31) == Some(base)).then_some(x)
    }

    fn lane_count_pair(&self, a: V, b: V) -> Option<V> {
        for (low, high) in [(a, b), (b, a)] {
            let candidate = |low, high| {
                let y = self.match_mbcnt_clamped_32(high)?;
                let &Op::Select(test, zero, sub) = self.op_of(y)? else {
                    return None;
                };
                let &Op::Bin(Bin::Sub, x, n) = self.op_of(sub)? else {
                    return None;
                };
                let clamped = self.match_mbcnt_clamped_32(low) == Some(x);
                if !clamped && !(low == x && self.unsigned_max(x, 32, 6) <= 32) {
                    return None;
                }
                let low_half = match *self.op_of(test)? {
                    Op::Cmp(pred::IULT, v, k) | Op::Cmp(pred::IUGT, k, v) => {
                        v == x && self.int_k(k) == Some((32, 32))
                    }
                    Op::Cmp(pred::IULE, v, k) | Op::Cmp(pred::IUGE, k, v) => {
                        v == x && self.int_k(k) == Some((32, 31))
                    }
                    _ => false,
                };
                (low_half && self.int_k(n) == Some((32, 32)) && self.int_k(zero) == Some((32, 0)))
                    .then_some(x)
            };
            if let Some(x) = candidate(low, high) {
                return Some(x);
            }
        }
        None
    }

    fn replace_with_umin(&mut self, i: u32, x: V, limit: u32, changed: &mut bool) -> Option<V> {
        if self.unsigned_max(x, 32, 8) <= u64::from(limit) {
            return Some(x);
        }
        let ty = self.int(32);
        let ty = self.func_ty(ty, vec![ty; 3]);
        let V::Func(f) = self.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        let code = self.i32(40);
        let k = self.i32(limit);
        self.insts[i as usize].op = Op::Call(f, vec![code, x, k]);
        *changed = true;
        None
    }

    /// Recognise the two-instruction forms of a narrow bitfield extract.
    /// Keep the operation in the same block and preserve its i32 result.
    fn bitfield_extract(&mut self, i: u32) -> Option<(u32, u32, V, V)> {
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        let shift = |v| match self.int_k(v) {
            Some((32, n @ 0..=31)) => Some(n as u32),
            _ => None,
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let (x, bits) = self
                    .int_k(b)
                    .map(|bits| (a, bits))
                    .or_else(|| self.int_k(a).map(|bits| (b, bits)))?;
                let (32, bits) = bits else { return None };
                let width = bits.trailing_ones();
                if !(1..=31).contains(&width) || mask(width) != bits {
                    return None;
                }
                let &Op::Bin(Bin::LShr, value, offset) = self.op_of(x)? else {
                    return None;
                };
                // Unlike a plain shift, Ubfe takes its offset modulo 32.
                (self.unsigned_max(offset, 32, 6) <= 31).then_some((52, width, offset, value))
            }
            Op::Bin(right @ (Bin::LShr | Bin::AShr), x, r) => {
                let &Op::Bin(Bin::Shl, value, l) = self.op_of(x)? else {
                    return None;
                };
                let (l, r) = (shift(l)?, shift(r)?);
                if l == 0 || r < l {
                    return None;
                }
                let opcode = if right == Bin::AShr { 51 } else { 52 };
                Some((opcode, 32 - r, self.i32(r - l), value))
            }
            _ => None,
        }
    }

    fn fold_idiom(&mut self, i: u32, uniform: &[bool], changed: &mut bool) -> Option<V> {
        if let Some((opcode, width, offset, value)) = self.bitfield_extract(i) {
            let ty = self.int(32);
            let sig = self.func_ty(ty, vec![ty; 4]);
            let V::Func(f) = self.function("dx.op.tertiary.i32", sig, Some(Attr::ReadNone), false)
            else {
                unreachable!()
            };
            let code = self.i32(opcode);
            let width = self.i32(width);
            self.insts[i as usize].op = Op::Call(f, vec![code, width, offset, value]);
            *changed = true;
            return None;
        }
        if let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op
            && let Some(x) = self.lane_count_pair(a, b)
        {
            return self.replace_with_umin(i, x, 64, changed);
        }
        let v = V::Inst(i);
        if self.fast_fp
            && let Some(bits) = self.unary_arg(v, "dx.op.legacyF16ToF32", 131)
        {
            return self.widened_half_source(bits);
        }
        if let Some(bits) = self.unary_arg(v, "dx.op.unaryBits.i32", 31) {
            if let Some((32, bits)) = self.int_k(bits) {
                return Some(self.i32(bits.count_ones()));
            }
            if let Some(x) = self.countbits_clamp(bits) {
                return self.replace_with_umin(i, x, 32, changed);
            }
            let n = self.low_ones_width(bits)?;
            return (self.unsigned_max(n, 32, 6) <= 31).then_some(n);
        }
        if self.keep_first_lane {
            return None;
        }
        let x = self
            .unary_arg(v, "dx.op.waveReadLaneFirst.i32", 118)
            .or_else(|| {
                let &[opcode, x, _] = self.call_args(v, "dx.op.waveReadLaneAt.i32")? else {
                    return None;
                };
                (self.int_value(opcode) == Some(117)).then_some(x)
            })?;
        // Every legal source lane has the same value. The DXIL result is
        // undefined on inactive sources and helpers. In particular, replacing
        // both reads of a uniform value in the ballot + helper fallback lets the
        // selects collapse and leaves any independent ballot users intact.
        self.uniform_value(x, uniform).then_some(x)
    }

    fn quad_float_read(&self, v: V, reads: &HashSet<V>) -> Option<(V, u64)> {
        let &Op::Cast(Cast::Bitcast, read) = self.op_of(v)? else {
            return None;
        };
        if !reads.contains(&read) {
            return None;
        }
        let &[code, x, lane] = self.call_args(read, "dx.op.quadReadLaneAt.i32")? else {
            return None;
        };
        let (32, lane) = self.int_k(lane)? else {
            return None;
        };
        (self.int_value(code) == Some(122)).then_some((x, lane))
    }

    fn quad_difference(&self, i: u32, reads: &HashSet<V>) -> Option<(V, u32, u32)> {
        let inst = &self.insts[i as usize];
        let Op::Bin(Bin::Sub, a, b) = inst.op else {
            return None;
        };
        if self.types[inst.ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let (x, a) = self.quad_float_read(a, reads)?;
        let (y, b) = self.quad_float_read(b, reads)?;
        if x != y {
            return None;
        }
        let opcode = match (a, b) {
            (1, 0) | (3, 2) => 85,
            (2, 0) | (3, 1) => 86,
            _ => return None,
        };
        Some((x, opcode, b as u32))
    }

    fn fold_quad_derivatives(&mut self) {
        for block in 0..self.blocks.len() {
            if !self.whole_quad.contains(&block) {
                continue;
            }
            let mut reads = HashSet::new();
            let mut floats = HashMap::new();
            for i in std::mem::take(&mut self.blocks[block].body) {
                if let Some((x, opcode, lane)) = self.quad_difference(i, &reads) {
                    let (float, i32t) = (self.float(), self.int(32));
                    let input = *floats.entry(x).or_insert_with(|| {
                        if let Some(&Op::Cast(Cast::Bitcast, f)) = self.op_of(x)
                            && self.type_of(f) == float
                        {
                            f
                        } else {
                            self.cast(block, Cast::Bitcast, x, float)
                        }
                    });
                    // DXIL coarse derivatives may choose either row or column.
                    // Compute the fine difference, then take it from the named pair.
                    let ty = self.func_ty(float, vec![i32t, float]);
                    let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
                    let code = self.i32(opcode);
                    let fine = self.call(block, f, vec![code, input]);
                    let ty = self.func_ty(float, vec![i32t, float, i32t]);
                    let V::Func(f) =
                        self.function("dx.op.quadReadLaneAt.f32", ty, Some(Attr::NoUnwind), false)
                    else {
                        unreachable!()
                    };
                    let code = self.i32(122);
                    let lane = self.i32(lane);
                    self.insts[i as usize].op = Op::Call(f, vec![code, fine, lane]);
                } else if let Op::Call(f, _) = self.insts[i as usize].op {
                    match self.funcs[f as usize].name.as_str() {
                        "dx.op.quadReadLaneAt.i32" => {
                            reads.insert(V::Inst(i));
                        }
                        "dx.op.discard" => reads.clear(),
                        _ => {}
                    }
                }
                self.blocks[block].body.push(i);
            }
        }
    }

    /// VGPRs carry float / half / packed-half2 bits through chains of selects and phis,
    /// including back edges. Retype a connected set of joins together when all of its
    /// inputs are floating-point bits and its only external uses cast back to float/half
    /// (`V3-5.4` extends this to `i16 <-> half` and packed `half2` in `i32` joins).
    fn retype_float_joins(&mut self) -> bool {
        let (float, i32t) = (self.float(), self.int(32));
        let mut changed = self.retype_scalar_fp_joins(float, i32t, false);
        // Guard on `TypeDef::Half` ALREADY existing in `self.types` so we never
        // introduce `half` into a shader without `SFI0_NATIVE_16BIT`.
        if let Some(half_idx) = self.types.iter().position(|t| *t == TypeDef::Half) {
            let half = super::Ty(half_idx as u32);
            if let Some(i16_idx) = self.types.iter().position(|t| *t == TypeDef::Int(16)) {
                let i16t = super::Ty(i16_idx as u32);
                changed |= self.retype_scalar_fp_joins(half, i16t, true);
                changed |= self.retype_packed_half_joins(half, i16t, i32t);
            }
        }
        changed
    }

    fn retype_scalar_fp_joins(&mut self, fp_ty: Ty, int_ty: Ty, is_half: bool) -> bool {
        let instructions = || {
            self.blocks
                .iter()
                .flat_map(|b| b.phis.iter().chain(&b.body).copied())
        };
        let joins: Vec<_> = instructions()
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == int_ty && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return false;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if let V::Const(c) = v {
                    // Reject sNaN integer constants (`17-revive` `c443420` + `V3-5.4`):
                    // `fold_bitcast` refuses sNaN so retyping must block the join component.
                    let snan = match self.consts[c as usize].1 {
                        Const::Int(bits) if is_half => is_snan_f16(bits as u16),
                        Const::Int(bits) => is_snan_f32(bits as u32),
                        _ => false,
                    };
                    if snan {
                        blocked[n] = true;
                    }
                } else if !matches!(self.op_of(v), Some(&Op::Cast(Cast::Bitcast, f))
                    if self.type_of(f) == fp_ty)
                {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut casts = Vec::new();
        let mut block_use = |v| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for i in instructions() {
            let inst = &self.insts[i as usize];
            if let Op::Cast(Cast::Bitcast, v) = inst.op
                && inst.ty == fp_ty
                && let Some(n) = join_index(v)
            {
                casts.push((i, n));
            } else if index[i as usize].is_none() {
                for_each_operand(&inst.op, &mut block_use);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_use(v);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut repl = vec![None; self.insts.len()];
        for (cast, n) in casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    for m in component {
                        convert[m] = true;
                    }
                }
            }
            if convert[n] {
                repl[cast as usize] = Some(V::Inst(joins[n]));
            }
        }
        let mut converted = false;
        for (n, &i) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            converted = true;
            let mut op = self.insts[i as usize].op.clone();
            let mut input = |v: V| {
                if join_index(v).is_some() {
                    v
                } else if self.undef_value(v) {
                    self.undef(fp_ty)
                } else {
                    self.fold_bitcast(v, fp_ty).expect("proved fp bits")
                }
            };
            match &mut op {
                Op::Phi(incoming) => incoming.iter_mut().for_each(|(v, _)| *v = input(*v)),
                Op::Select(_, a, b) => {
                    *a = input(*a);
                    *b = input(*b);
                }
                _ => unreachable!(),
            }
            self.insts[i as usize] = super::Inst { ty: fp_ty, op };
        }
        if converted {
            self.rewrite_values(&repl);
        }
        converted
    }

    /// `V3-5.4` Part B: retypes packed `half2` (or single `half` zero-extended to `i32`)
    /// `Phi` and `Select` components carried in `i32` VGPRs into native `half` (or twin
    /// `(lo, hi)` `half`) `Phi`/`Select` instructions so `v_pk_*_f16` loops emit native
    /// `HFMA2`/`HADD2` without `PRMT`/`BFI`/`SHF` pack-unpack round trips.
    fn retype_packed_half_joins(&mut self, half: Ty, i16t: Ty, i32t: Ty) -> bool {
        let mut joins: Vec<(usize, bool, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.phis {
                if self.insts[i as usize].ty == i32t && matches!(self.insts[i as usize].op, Op::Phi(_)) {
                    joins.push((b, true, i));
                }
            }
            for &i in &blk.body {
                if self.insts[i as usize].ty == i32t
                    && matches!(self.insts[i as usize].op, Op::Select(..))
                {
                    joins.push((b, false, i));
                }
            }
        }
        if joins.is_empty() {
            return false;
        }
        let n_insts = self.insts.len();
        let mut index = vec![None; n_insts];
        for (n, &(_, _, i)) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        // Unwrap `zext(bitcast(h: half -> i16) -> i32)` -> `Some(h)`.
        let unwrap_zext_half = |v: V| -> Option<V> {
            let Op::Cast(Cast::ZExt, zsrc) = *self.op_of(v)? else {
                return None;
            };
            if self.type_of(zsrc) != i16t {
                return None;
            }
            let Op::Cast(Cast::Bitcast, h) = *self.op_of(zsrc)? else {
                return None;
            };
            (self.type_of(h) == half).then_some(h)
        };
        // Unwrap `shl(zext(bitcast(h: half -> i16) -> i32), 16)` -> `Some(h)`.
        let unwrap_hi_half = |v: V| -> Option<V> {
            let Op::Bin(Bin::Shl, x, sh) = *self.op_of(v)? else {
                return None;
            };
            if self.int_k(sh) != Some((32, 16)) {
                return None;
            }
            unwrap_zext_half(x)
        };
        #[derive(Clone, Copy)]
        enum HalfVal {
            Join(usize),
            Half(V),
            Const(u16),
            Undef,
        }
        // Parse an `i32` input as `(lo: HalfVal, hi: HalfVal)`.
        let parse_packed = |v: V| -> Option<(HalfVal, HalfVal)> {
            if let Some(m) = join_index(v) {
                return Some((HalfVal::Join(m), HalfVal::Join(m)));
            }
            if self.undef_value(v) {
                return Some((HalfVal::Undef, HalfVal::Undef));
            }
            if let V::Const(c) = v
                && let Const::Int(bits) = self.consts[c as usize].1
            {
                let lo = bits as u16;
                let hi = ((bits as u32) >> 16) as u16;
                if is_snan_f16(lo) || is_snan_f16(hi) {
                    return None;
                }
                return Some((HalfVal::Const(lo), HalfVal::Const(hi)));
            }
            if let Some(h) = unwrap_zext_half(v) {
                return Some((HalfVal::Half(h), HalfVal::Const(0)));
            }
            if let Some(h) = unwrap_hi_half(v) {
                return Some((HalfVal::Const(0), HalfVal::Half(h)));
            }
            if let Some(&Op::Bin(Bin::Or, a, b)) = self.op_of(v) {
                let parse_side = |x: V| -> Option<(Option<HalfVal>, Option<HalfVal>)> {
                    if let Some(h) = unwrap_zext_half(x) {
                        return Some((Some(HalfVal::Half(h)), None));
                    }
                    if let Some(h) = unwrap_hi_half(x) {
                        return Some((None, Some(HalfVal::Half(h))));
                    }
                    if let V::Const(c) = x
                        && let Const::Int(bits) = self.consts[c as usize].1
                    {
                        let u = bits as u32;
                        let lo = u as u16;
                        let hi = (u >> 16) as u16;
                        if hi == 0 && !is_snan_f16(lo) {
                            return Some((Some(HalfVal::Const(lo)), None));
                        }
                        if lo == 0 && !is_snan_f16(hi) {
                            return Some((None, Some(HalfVal::Const(hi))));
                        }
                    }
                    None
                };
                if let (Some(sa), Some(sb)) = (parse_side(a), parse_side(b)) {
                    match (sa, sb) {
                        ((Some(lo), None), (None, Some(hi)))
                        | ((None, Some(hi)), (Some(lo), None)) => return Some((lo, hi)),
                        _ => {}
                    }
                }
            }
            None
        };

        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &(_, _, i)) in joins.iter().enumerate() {
            let mut check_in = |v: V| match parse_packed(v) {
                Some((HalfVal::Join(m), _)) => {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                }
                Some(_) => {}
                None => blocked[n] = true,
            };
            match &self.insts[i as usize].op {
                Op::Phi(inc) => inc.iter().for_each(|&(v, _)| check_in(v)),
                &Op::Select(_, a, b) => {
                    check_in(a);
                    check_in(b);
                }
                _ => unreachable!(),
            }
        }

        // Count external uses of every instruction so we can verify intermediate
        // `and(j, 0xFFFF)`, `lshr(j, 16)`, and `trunc(x -> i16)` have NO other consumers.
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                use_count[u as usize] = use_count[u as usize].saturating_add(1);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(u)) = *md {
                use_count[u as usize] = use_count[u as usize].saturating_add(1);
            }
        }

        // Map intermediate `and/lshr/trunc` nodes fed solely by a join to `(join_idx, is_hi)`.
        let mut lane_pipe: Vec<Option<(usize, bool)>> = vec![None; n_insts];
        let mut hi_needed = vec![false; joins.len()];
        let mut half_casts: Vec<(u32, usize, bool)> = Vec::new();

        // Pass 1: recognize `and(j, 0xFFFF)` (lo) and `lshr(j, 16)` (hi).
        let mut mask_or_shift: Vec<Option<(usize, bool)>> = vec![None; n_insts];
        for blk in &self.blocks {
            for &i in &blk.body {
                match self.insts[i as usize].op {
                    Op::Bin(Bin::And, a, b) => {
                        if let Some(n) = join_index(a)
                            && self.int_k(b) == Some((32, 0xFFFF))
                        {
                            mask_or_shift[i as usize] = Some((n, false));
                        } else if let Some(n) = join_index(b)
                            && self.int_k(a) == Some((32, 0xFFFF))
                        {
                            mask_or_shift[i as usize] = Some((n, false));
                        }
                    }
                    Op::Bin(Bin::LShr, a, sh) => {
                        if let Some(n) = join_index(a)
                            && self.int_k(sh) == Some((32, 16))
                        {
                            mask_or_shift[i as usize] = Some((n, true));
                        }
                    }
                    _ => {}
                }
            }
        }
        // Pass 2: recognize `trunc(j | mask_or_shift -> i16)`.
        let mut mask_or_shift_consumed = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Cast(Cast::Trunc, src) = self.insts[i as usize].op
                    && self.insts[i as usize].ty == i16t
                {
                    if let Some(n) = join_index(src) {
                        lane_pipe[i as usize] = Some((n, false));
                    } else if let V::Inst(ms) = src
                        && let Some((n, is_hi)) = mask_or_shift[ms as usize]
                    {
                        lane_pipe[i as usize] = Some((n, is_hi));
                        mask_or_shift_consumed[ms as usize] += 1;
                    }
                }
            }
        }
        // Any `and/lshr` with an unexplained consumer blocks its join.
        for (ms, opt) in mask_or_shift.iter().enumerate() {
            if let Some((n, _)) = *opt
                && mask_or_shift_consumed[ms] != use_count[ms]
            {
                blocked[n] = true;
            }
        }
        // Pass 3: recognize `bitcast(trunc -> half)`.
        let mut trunc_consumed = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Cast(Cast::Bitcast, V::Inst(tr)) = self.insts[i as usize].op
                    && self.insts[i as usize].ty == half
                    && let Some((n, is_hi)) = lane_pipe[tr as usize]
                {
                    trunc_consumed[tr as usize] += 1;
                    if is_hi {
                        hi_needed[n] = true;
                    }
                    half_casts.push((i, n, is_hi));
                }
            }
        }
        for (tr, opt) in lane_pipe.iter().enumerate() {
            if let Some((n, _)) = *opt
                && trunc_consumed[tr] != use_count[tr]
            {
                blocked[n] = true;
            }
        }
        // Pass 4: verify every direct use of every join `j` is ONLY another join,
        // a recognized `mask_or_shift`, or a recognized `trunc`.
        let mut block_direct = |v: V| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if index[i as usize].is_some()
                    || mask_or_shift[i as usize].is_some()
                    || lane_pipe[i as usize].is_some()
                {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, &mut block_direct);
            }
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                block_direct(c);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_direct(v);
            }
        }
        if half_casts.is_empty() {
            return false;
        }

        // Partition into connected components; convert unblocked components.
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut comp_hi = vec![false; joins.len()];
        for &(_, n, _) in &half_casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    let needs_hi = component.iter().any(|&m| hi_needed[m]);
                    for m in component {
                        convert[m] = true;
                        comp_hi[m] = needs_hi;
                    }
                }
            }
        }
        if !convert.iter().any(|&c| c) {
            return false;
        }

        // Pre-parse every converted join's `(lo, hi)` inputs while `&self` is immutable,
        // then drop `parse_packed` before mutating `self.insts` / `self.consts`.
        enum ParsedJoin {
            Phi(Vec<((HalfVal, HalfVal), usize)>),
            Select(V, (HalfVal, HalfVal), (HalfVal, HalfVal)),
        }
        let mut parsed_joins: Vec<Option<ParsedJoin>> = Vec::with_capacity(joins.len());
        for (n, &(_, _, orig_id)) in joins.iter().enumerate() {
            if !convert[n] {
                parsed_joins.push(None);
                continue;
            }
            let pj = match &self.insts[orig_id as usize].op {
                Op::Phi(inc) => ParsedJoin::Phi(
                    inc.iter()
                        .map(|&(v, from)| (parse_packed(v).expect("proved packed half input"), from))
                        .collect(),
                ),
                &Op::Select(cond, a, b) => ParsedJoin::Select(
                    cond,
                    parse_packed(a).expect("proved packed half input"),
                    parse_packed(b).expect("proved packed half input"),
                ),
                _ => unreachable!(),
            };
            parsed_joins.push(Some(pj));
        }

        // Pre-allocate new `half` join IDs (lo, and optionally hi) so cyclic Phis can reference them.
        let mut lo_ids = vec![u32::MAX; joins.len()];
        let mut hi_ids = vec![u32::MAX; joins.len()];
        let zero_h = self.f16(0);
        let placeholder_op = Op::Select(self.bool(false), zero_h, zero_h);
        for (n, &(b, is_phi, orig_id)) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            let lo_id = self.insts.len() as u32;
            self.insts.push(super::Inst { ty: half, op: placeholder_op.clone() });
            lo_ids[n] = lo_id;
            let hi_id = if comp_hi[n] {
                let id = self.insts.len() as u32;
                self.insts.push(super::Inst { ty: half, op: placeholder_op.clone() });
                hi_ids[n] = id;
                Some(id)
            } else {
                None
            };
            if is_phi {
                self.blocks[b].phis.push(lo_id);
                if let Some(hid) = hi_id {
                    self.blocks[b].phis.push(hid);
                }
            } else if let Some(pos) = self.blocks[b].body.iter().position(|&x| x == orig_id) {
                self.blocks[b].body.insert(pos, lo_id);
                if let Some(hid) = hi_id {
                    self.blocks[b].body.insert(pos + 1, hid);
                }
            }
        }

        // Populate every new `half` Phi/Select from the parsed inputs of its original `i32` join.
        for (n, pj) in parsed_joins.into_iter().enumerate() {
            let Some(pj) = pj else {
                continue;
            };
            let mut resolve_lane = |hv: HalfVal, is_hi: bool| -> V {
                match hv {
                    HalfVal::Join(m) => V::Inst(if is_hi { hi_ids[m] } else { lo_ids[m] }),
                    HalfVal::Half(h) => h,
                    HalfVal::Const(bits) => self.f16(bits),
                    HalfVal::Undef => self.undef(half),
                }
            };
            match pj {
                ParsedJoin::Phi(inc) => {
                    let mut lo_inc = Vec::with_capacity(inc.len());
                    let mut hi_inc = Vec::with_capacity(if comp_hi[n] { inc.len() } else { 0 });
                    for ((lv, hv), from) in inc {
                        lo_inc.push((resolve_lane(lv, false), from));
                        if comp_hi[n] {
                            hi_inc.push((resolve_lane(hv, true), from));
                        }
                    }
                    self.insts[lo_ids[n] as usize].op = Op::Phi(lo_inc);
                    if comp_hi[n] {
                        self.insts[hi_ids[n] as usize].op = Op::Phi(hi_inc);
                    }
                }
                ParsedJoin::Select(cond, (la, ha), (lb, hb)) => {
                    let (la_v, lb_v) = (resolve_lane(la, false), resolve_lane(lb, false));
                    let hi_pair = comp_hi[n].then(|| (resolve_lane(ha, true), resolve_lane(hb, true)));
                    self.insts[lo_ids[n] as usize].op = Op::Select(cond, la_v, lb_v);
                    if let Some((ha_v, hb_v)) = hi_pair {
                        self.insts[hi_ids[n] as usize].op = Op::Select(cond, ha_v, hb_v);
                    }
                }
            }
        }

        let mut repl = vec![None; self.insts.len()];
        for (cast_id, n, is_hi) in half_casts {
            if convert[n] {
                let target = if is_hi { hi_ids[n] } else { lo_ids[n] };
                repl[cast_id as usize] = Some(V::Inst(target));
            }
        }
        self.rewrite_values(&repl);
        true
    }

    /// A conservative bound for integer address expressions. Stop at unknown
    /// producers and at arithmetic that could wrap at the operand's width.
    fn unsigned_max(&self, v: V, bits: u32, depth: u32) -> u64 {
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let full = mask(bits);
        let V::Inst(i) = v else { return full };
        if depth == 0 {
            return full;
        }
        let bound = |x| self.unsigned_max(x, bits, depth - 1);
        let constant = |x| self.int_k(x).map(|(_, k)| k);
        let op = &self.insts[i as usize].op;
        match *op {
            Op::Bin(Bin::And, a, b) => {
                let a = bound(a);
                if a == 0 { 0 } else { a.min(bound(b)) }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                // The numeric maximum is not itself a mask of possible bits.
                let possible = |x| {
                    constant(x).unwrap_or_else(|| {
                        u64::MAX.checked_shr(bound(x).leading_zeros()).unwrap_or(0)
                    })
                };
                let a = possible(a);
                if a == full { full } else { a | possible(b) }
            }
            Op::Bin(Bin::Add, a, b) => bound(a).saturating_add(bound(b)).min(full),
            Op::Bin(Bin::Mul, a, b) => bound(a).saturating_mul(bound(b)).min(full),
            Op::Bin(Bin::LShr | Bin::Shl, a, b) => {
                let Some(n) = constant(b).filter(|&n| n < u64::from(bits)) else {
                    return full;
                };
                let max = bound(a);
                if matches!(op, Op::Bin(Bin::LShr, ..)) {
                    max >> n
                } else if max <= full >> n {
                    max << n
                } else {
                    full & (full << n)
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let from = self.int_bits(self.type_of(x)).expect("integer extension");
                self.unsigned_max(x, from, depth - 1)
            }
            Op::Select(c, a, b) => {
                let a_max = if bits == 32 && self.is_heap_view_offset(c, a) {
                    CONSTANTS_REACH
                } else {
                    bound(a)
                };
                if a_max == full {
                    full
                } else {
                    a_max.max(bound(b))
                }
            }
            Op::Phi(ref incoming) if !incoming.is_empty() => {
                // A cycle reaches the depth limit and contributes the full
                // range, unless a mask or clamp on the back edge bounds it.
                let mut max = 0;
                for &(x, _) in incoming {
                    max = max.max(bound(x));
                    if max == full {
                        break;
                    }
                }
                max
            }
            Op::Extract(..) | Op::Cast(Cast::Bitcast, _)
                if self.int_bits(self.type_of(v)) == Some(32)
                    && self.host_table_dword(v) == Some(SLOT_SHIFTS) =>
            {
                12
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.legacyF32ToF16"
                    && args.first().and_then(|&op| self.int_value(op)) == Some(130)
                {
                    0xFFFF
                } else if name == "dx.op.tertiary.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(52)
                    && let Some((_, w)) = self.int_k(args[1])
                {
                    let w = (w as u32) & 31;
                    (1u64 << w) - 1
                } else if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_value(opcode) == Some(49)
                {
                    bound(a)
                        .saturating_mul(bound(b))
                        .saturating_add(bound(c))
                        .min(full)
                } else if let Some((a, b)) = self.binary_i32_operands(op, 40) {
                    bound(a).min(bound(b))
                } else if let Some((a, b)) = self.binary_i32_operands(op, 39) {
                    bound(a).max(bound(b))
                } else {
                    full
                }
            }
            _ => full,
        }
    }

    fn add_cannot_wrap(&self, a: V, b: V, bits: u32, depth: u32) -> bool {
        self.unsigned_max(a, bits, depth)
            .checked_add(self.unsigned_max(b, bits, depth))
            .is_some_and(|max| max <= mask(bits))
    }

    fn low_bits_zero(&self, v: V, count: u32, depth: u32) -> bool {
        if count == 0 {
            return true;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k.trailing_zeros() >= count;
        }
        if depth == 0 {
            return false;
        }
        let aligned = |x| self.low_bits_zero(x, count, depth - 1);
        match self.op_of(v) {
            Some(&Op::Bin(Bin::Shl, x, s)) => self.int_k(s).is_some_and(|(bits, s)| {
                s < u64::from(bits)
                    && self.low_bits_zero(x, count.saturating_sub(s as u32), depth - 1)
            }),
            Some(&Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b))
            | Some(&Op::Select(_, a, b)) => aligned(a) && aligned(b),
            Some(&Op::Bin(Bin::And, a, b)) => aligned(a) || aligned(b),
            _ => false,
        }
    }

    /// The sum in UMax(sum, term) is already at least term if it cannot wrap.
    fn nonwrapping_max_sum(&self, op: &Op) -> Option<V> {
        let (a, b) = self.binary_i32_operands(op, 39)?;
        for (sum, term) in [(a, b), (b, a)] {
            if let Some(&Op::Bin(Bin::Add, x, y)) = self.op_of(sum)
                && (term == x || term == y)
                && self.add_cannot_wrap(x, y, 32, 8)
            {
                return Some(sum);
            }
        }
        None
    }

    /// Folds integer address operations and composes casts without changing width or signedness.
    fn simplify_integer(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let inst = &self.insts[i as usize];
        match inst.op {
            Op::Cmp(pred::IULT, sum, base) => {
                let &Op::Bin(Bin::Add, a, b) = self.op_of(sum)? else {
                    return None;
                };
                let bits = self.int_bits(self.type_of(sum))?;
                if (base == a || base == b) && self.add_cannot_wrap(a, b, bits, 8) {
                    return Some(self.bool(false));
                }
                None
            }
            Op::Call(..) => {
                if let Some(sum) = self.nonwrapping_max_sum(&inst.op) {
                    return Some(sum);
                }
                let (x, limit) = self.umin_limit(&inst.op)?;
                if self.unsigned_max(x, 32, 6) <= limit {
                    return Some(x);
                }
                if self.int_k(x).is_some() {
                    return Some(self.k(inst.ty, 32, limit));
                }
                // If the outer clamp is tighter, apply it directly to the input.
                if let V::Inst(inner) = x
                    && let Some((input, _)) = self.umin_limit(&self.insts[inner as usize].op)
                    && let Op::Call(_, args) = &mut self.insts[i as usize].op
                {
                    for arg in &mut args[1..] {
                        if *arg == x {
                            *arg = input;
                        }
                    }
                    *changed = true;
                }
                None
            }
            Op::Bin(Bin::And, a, b) => {
                let (x, bits, k) = self
                    .int_k(b)
                    .map(|(w, k)| (a, w, k))
                    .or_else(|| self.int_k(a).map(|(w, k)| (b, w, k)))?;
                let max = self.unsigned_max(x, bits, 6);
                let possible = u64::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
                let cleared = possible & !k;
                let count = u64::BITS - cleared.leading_zeros();
                self.low_bits_zero(x, count, 4).then_some(x)
            }
            Op::Cast(outer @ (Cast::Trunc | Cast::ZExt | Cast::SExt), V::Inst(inner)) => {
                let Op::Cast(extension @ (Cast::ZExt | Cast::SExt), x) =
                    self.insts[inner as usize].op
                else {
                    return None;
                };
                let cast = match outer {
                    Cast::Trunc => {
                        let to = self.int_bits(inst.ty)?;
                        let from = self.int_bits(self.type_of(x))?;
                        match to.cmp(&from) {
                            std::cmp::Ordering::Less => Cast::Trunc,
                            std::cmp::Ordering::Equal => return Some(x),
                            std::cmp::Ordering::Greater => extension,
                        }
                    }
                    Cast::SExt => extension,
                    Cast::ZExt if extension == Cast::ZExt => Cast::ZExt,
                    _ => return None,
                };
                self.insts[i as usize].op = Op::Cast(cast, x);
                *changed = true;
                None
            }
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, facts: &Facts, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                if self.fast_fp && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let fa = self.f32_value(a).filter(|x| x.is_finite());
                    let fb = self.f32_value(b).filter(|x| x.is_finite());
                    if let (Some(x), Some(y)) = (fa, fb) {
                        let r = match op {
                            Bin::Add => Some(x + y),
                            Bin::Sub => Some(x - y),
                            Bin::Mul => Some(x * y),
                            Bin::SDiv if y != 0.0 => Some(x / y),
                            _ => None,
                        };
                        if let Some(r) = r.filter(|r| r.is_finite()) {
                            return Some(self.f32(r.to_bits()));
                        }
                    }
                    match (op, fa, fb) {
                        (Bin::Add, _, Some(y)) if y == 0.0 => return Some(a),
                        (Bin::Add, Some(x), _) if x == 0.0 => return Some(b),
                        (Bin::Sub, Some(x), _) if x == 0.0 => return self.negated_float(b),
                        (Bin::Sub, _, Some(y)) if y == 0.0 => return Some(a),
                        (Bin::Sub, _, _) if a == b => return Some(self.f32(0)),
                        (Bin::Mul, _, Some(y)) if y == 1.0 => return Some(a),
                        (Bin::Mul, Some(x), _) if x == 1.0 => return Some(b),
                        (Bin::Mul, _, Some(y)) if y == 0.0 => return Some(self.f32(0)),
                        (Bin::Mul, Some(x), _) if x == 0.0 => return Some(self.f32(0)),
                        (Bin::Mul, None, Some(y)) => {
                            if let Some(na) = self.negated_float(a) {
                                let neg_y = self.f32((-y).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, na, neg_y);
                                *changed = true;
                                return None;
                            }
                            return None;
                        }
                        (Bin::Mul, Some(x), None) => {
                            if let Some(nb) = self.negated_float(b) {
                                let neg_x = self.f32((-x).to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, neg_x, nb);
                                *changed = true;
                                return None;
                            }
                            return None;
                        }
                        (Bin::SDiv, _, Some(y)) if y == 1.0 => return Some(a),
                        (Bin::SDiv, None, Some(y)) if y.is_normal() => {
                            let inv = 1.0f32 / y;
                            if inv.is_normal() {
                                let inv_v = self.f32(inv.to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, a, inv_v);
                                *changed = true;
                            }
                            return None;
                        }
                        _ => return None,
                    }
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                        let (inner, kv) = if kb.is_some() { (a, b) } else { (b, a) };
                        let m32 = m as u32;
                        if let V::Inst(li) = inner
                            && let Op::Bin(Bin::LShr, sv, lshr_kv) = self.insts[li as usize].op
                            && let Some((32, k_sh)) = self.int_k(lshr_kv)
                            && k_sh > 0
                            && k_sh < 32
                            && let V::Inst(si) = sv
                            && let Op::Bin(Bin::Shl, x, shl_kv) = self.insts[si as usize].op
                            && self.int_k(shl_kv) == Some((32, k_sh))
                            && (m32 >> (32 - k_sh)) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, kv);
                            *changed = true;
                            return None;
                        }
                        if m32 < u32::MAX && (m32 + 1).is_power_of_two() {
                            let k_bits = (m32 + 1).trailing_zeros();
                            // `and(Ubfe(w, off, x), (1 << k) - 1)` -> `Ubfe(k, off, x)` when `k < w`,
                            // or `inner` when `k >= w`.
                            if let Some(&[op_v, w_v, off_v, val_v]) =
                                self.call_args(inner, "dx.op.tertiary.i32")
                                && self.int_value(op_v) == Some(52)
                                && let Some(w) = self.int_value(w_v)
                                && (1..32).contains(&w)
                            {
                                let w32 = w as u32;
                                if k_bits >= w32 {
                                    return Some(inner);
                                }
                                if let V::Inst(ui) = inner
                                    && let Op::Call(uf, _) = self.insts[ui as usize].op
                                {
                                    let kw = self.i32(k_bits);
                                    self.insts[i as usize].op =
                                        Op::Call(uf, vec![op_v, kw, off_v, val_v]);
                                    *changed = true;
                                    return None;
                                }
                            }
                            if self.u32_range(inner, facts, 16, &mut Vec::new()).1 <= m32 {
                                return Some(inner);
                            }
                            if let V::Inst(ai) = inner
                                && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                            {
                                let p_bits = (m32 + 1).trailing_zeros();
                                let rem = if self.low_zero_bits(x) >= p_bits {
                                    Some(y)
                                } else if self.low_zero_bits(y) >= p_bits {
                                    Some(x)
                                } else {
                                    None
                                };
                                if let Some(other) = rem {
                                    if self.u32_upper_bound(other, 4) <= m32 {
                                        return Some(other);
                                    }
                                    self.insts[i as usize].op = Op::Bin(Bin::And, other, kv);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                    }
                    (Bin::Mul, _, Some(kb))
                        if kb > 1 && kb.is_power_of_two() && kb.trailing_zeros() < bits =>
                    {
                        let shift = self.k(ty, bits, u64::from(kb.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, a, shift);
                        *changed = true;
                        return None;
                    }
                    (Bin::Mul, Some(ka), _)
                        if ka > 1 && ka.is_power_of_two() && ka.trailing_zeros() < bits =>
                    {
                        let shift = self.k(ty, bits, u64::from(ka.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, shift);
                        *changed = true;
                        return None;
                    }
                    (Bin::UDiv, _, Some(kb))
                        if bits == 32 && kb > 1 && (kb as u32).is_power_of_two() =>
                    {
                        let shift = self.k(ty, 32, u64::from((kb as u32).trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, shift);
                        *changed = true;
                        return None;
                    }
                    (Bin::URem, _, Some(kb))
                        if bits == 32 && kb != 0 && (kb as u32).is_power_of_two() =>
                    {
                        let m = self.k(ty, 32, kb - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        return None;
                    }
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::And | Bin::Or, _, _) => {
                        if bits == 1
                            && (self.bool_not(a) == Some(b) || self.bool_not(b) == Some(a))
                        {
                            return Some(self.bool(op == Bin::Or));
                        }
                        // Idempotent absorption: `a & (a & b) -> a & b`, `a | (a | b) -> a | b`.
                        if let Some(&Op::Bin(op2, x, y)) = self.op_of(a)
                            && op2 == op
                            && (x == b || y == b)
                        {
                            return Some(a);
                        }
                        if let Some(&Op::Bin(op2, x, y)) = self.op_of(b)
                            && op2 == op
                            && (x == a || y == a)
                        {
                            return Some(b);
                        }
                    }
                    (Bin::Sub | Bin::Xor, _, _) if a == b && !self.is_undef_val(a) => {
                        return Some(self.k(ty, bits, 0));
                    }
                    (Bin::Add, None, None) => {
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(a), self.match_mbcnt_excess_32(b))
                            && x1 == x2
                        {
                            return Some(x1);
                        }
                        if let (Some(x1), Some(x2)) =
                            (self.match_mbcnt_clamped_32(b), self.match_mbcnt_excess_32(a))
                            && x1 == x2
                        {
                            return Some(x1);
                        }
                        let countbits_zero_select = |v: V| -> Option<(u32, V, V, bool, V)> {
                            let V::Inst(ci) = v else { return None };
                            let Op::Call(f, args) = &self.insts[ci as usize].op else {
                                return None;
                            };
                            if self.funcs[*f as usize].name != "dx.op.unaryBits.i32" {
                                return None;
                            }
                            let [op_v, sel_v] = args.as_slice() else {
                                return None;
                            };
                            if self.int_k(*op_v) != Some((32, 31)) {
                                return None;
                            }
                            let V::Inst(si) = *sel_v else { return None };
                            let Op::Select(c, t, f_arm) = self.insts[si as usize].op else {
                                return None;
                            };
                            if self.int_k(t) == Some((32, 0)) {
                                Some((*f, *op_v, c, false, f_arm))
                            } else if self.int_k(f_arm) == Some((32, 0)) {
                                Some((*f, *op_v, c, true, t))
                            } else {
                                None
                            }
                        };
                        if let (
                            Some((f, op_v, ca, xa_on_true, xa)),
                            Some((_, _, cb, xb_on_true, xb)),
                        ) = (countbits_zero_select(a), countbits_zero_select(b))
                            && ca == cb
                            && xa == xb
                            && xa_on_true != xb_on_true
                        {
                            self.insts[i as usize].op = Op::Call(f, vec![op_v, xa]);
                            *changed = true;
                            return None;
                        }
                    }
                    _ => {}
                }
                if op == Bin::LShr
                    && let Some(kb) = kb.filter(|&n| n < u64::from(bits))
                    && let Some(&Op::Bin(Bin::Shl, x, left)) = self.op_of(a)
                    && let Some((w, ka)) = self.int_k(left)
                    && w == bits
                {
                    if bits == 32
                        && ka > 0
                        && ka <= kb
                        && self.u32_upper_bound(x, 4) <= (u32::MAX >> (ka as u32))
                    {
                        if ka == kb {
                            return Some(x);
                        }
                        let diff = self.k(ty, 32, kb - ka);
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, x, diff);
                        *changed = true;
                        return None;
                    }
                    if ka == kb {
                        let low = self.k(ty, bits, all >> kb);
                        self.insts[i as usize].op = Op::Bin(Bin::And, x, low);
                        *changed = true;
                        return None;
                    }
                }
                // Bit-exact wrapping 2's-complement associative & shift/mask folds
                // (`37-legend 858f0cb`, GPL-3.0-or-later).
                if op == Bin::Add {
                    // `(x - y) + y -> x` and `y + (x - y) -> x` (mod 2^bits).
                    if let V::Inst(j) = a
                        && j != i
                        && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                        && y == b
                        && !self.is_undef_val(b)
                    {
                        return Some(x);
                    }
                    if let V::Inst(j) = b
                        && j != i
                        && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                        && y == a
                        && !self.is_undef_val(a)
                    {
                        return Some(x);
                    }
                    if let Some((inner_v, k2)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    } {
                        if let Some((x, k_inner)) = self.split_add_sub_k(bits, inner_v)
                            && x != V::Inst(i)
                        {
                            let net = k_inner.wrapping_add(k2) & all;
                            if net == 0 {
                                return Some(x);
                            }
                            let kv = self.k(ty, bits, net);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                            *changed = true;
                            return None;
                        }
                        if let V::Inst(j) = inner_v
                            && j != i
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && let (Some((_, k_inner)), None) = (self.int_k(x), self.int_k(y))
                            && y != V::Inst(i)
                        {
                            // `(c1 - y) + c2 -> (c1 + c2) - y` (mod 2^bits).
                            let combined = k_inner.wrapping_add(k2) & all;
                            let kc = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::Sub, kc, y);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if op == Bin::Sub {
                    // `(x + y) - y -> x` and `(y + x) - y -> x` (mod 2^bits).
                    if let V::Inst(j) = a
                        && j != i
                        && let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op
                        && !self.is_undef_val(b)
                    {
                        if y == b {
                            return Some(x);
                        }
                        if x == b {
                            return Some(y);
                        }
                    }
                    if let Some(k2) = kb {
                        if let Some((x, k_inner)) = self.split_add_sub_k(bits, a)
                            && x != V::Inst(i)
                        {
                            let net = k_inner.wrapping_sub(k2) & all;
                            if net == 0 {
                                return Some(x);
                            }
                            let kv = self.k(ty, bits, net);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                            *changed = true;
                            return None;
                        }
                        if let V::Inst(j) = a
                            && j != i
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && let (Some((_, k_inner)), None) = (self.int_k(x), self.int_k(y))
                            && y != V::Inst(i)
                        {
                            // `(c1 - y) - c2 -> (c1 - c2) - y`.
                            let combined = k_inner.wrapping_sub(k2) & all;
                            let kc = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::Sub, kc, y);
                            *changed = true;
                            return None;
                        }
                    } else if let (Some(k_outer), None) = (ka, kb)
                        && let V::Inst(j) = b
                        && j != i
                    {
                        match self.insts[j as usize].op {
                            Op::Bin(Bin::Add, x, y) => {
                                let inner = match (self.int_k(x), self.int_k(y)) {
                                    (None, Some((_, k_inner))) => Some((x, k_inner)),
                                    (Some((_, k_inner)), None) => Some((y, k_inner)),
                                    _ => None,
                                };
                                if let Some((base, k_inner)) = inner
                                    && base != V::Inst(i)
                                {
                                    // `c1 - (base + c2) -> (c1 - c2) - base`.
                                    let combined = k_outer.wrapping_sub(k_inner) & all;
                                    let kc = self.k(ty, bits, combined);
                                    self.insts[i as usize].op = Op::Bin(Bin::Sub, kc, base);
                                    *changed = true;
                                    return None;
                                }
                            }
                            Op::Bin(Bin::Sub, x, y) => {
                                if let (Some((_, k_inner)), None) = (self.int_k(x), self.int_k(y))
                                    && y != V::Inst(i)
                                {
                                    // `c1 - (c2 - y) -> y + (c1 - c2)`.
                                    let combined = k_outer.wrapping_sub(k_inner) & all;
                                    if combined == 0 {
                                        return Some(y);
                                    }
                                    let kc = self.k(ty, bits, combined);
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, y, kc);
                                    *changed = true;
                                    return None;
                                }
                                if let (None, Some((_, k_inner))) = (self.int_k(x), self.int_k(y))
                                    && x != V::Inst(i)
                                {
                                    // `c1 - (x - c2) -> (c1 + c2) - x`.
                                    let combined = k_outer.wrapping_add(k_inner) & all;
                                    let kc = self.k(ty, bits, combined);
                                    self.insts[i as usize].op = Op::Bin(Bin::Sub, kc, x);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if op == Bin::Mul {
                    if let Some((other, k_outer)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    } && let V::Inst(j) = other
                        && j != i
                        && let Op::Bin(Bin::Mul, x, y) = self.insts[j as usize].op
                    {
                        let inner = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, k_inner))) => Some((x, k_inner)),
                            (Some((_, k_inner)), None) => Some((y, k_inner)),
                            _ => None,
                        };
                        if let Some((base, k_inner)) = inner
                            && base != V::Inst(i)
                        {
                            let combined = k_outer.wrapping_mul(k_inner) & all;
                            if combined == 0 && !self.is_undef_val(base) {
                                return Some(self.k(ty, bits, 0));
                            }
                            if combined == 1 {
                                return Some(base);
                            }
                            let kc = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::Mul, base, kc);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if op == Bin::And {
                    if let Some((other, m_outer)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    } && let V::Inst(j) = other
                        && j != i
                    {
                        match self.insts[j as usize].op {
                            Op::Bin(Bin::Shl, x, s) => {
                                if let Some((_, sh)) = self.int_k(s)
                                    && sh < u64::from(bits)
                                {
                                    let live = (all << sh) & all;
                                    if (m_outer & live) == 0 && !self.is_undef_val(x) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    if (m_outer & live) == live {
                                        return Some(other);
                                    }
                                }
                            }
                            Op::Bin(Bin::LShr, x, s) => {
                                if let Some((_, sh)) = self.int_k(s)
                                    && sh < u64::from(bits)
                                {
                                    let live = all >> sh;
                                    if (m_outer & live) == 0 && !self.is_undef_val(x) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    if (m_outer & live) == live {
                                        return Some(other);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if op == Bin::Shl
                    && let Some(s2) = kb
                    && s2 > 0
                    && s2 < u64::from(bits)
                    && let V::Inst(j) = a
                    && j != i
                {
                    match self.insts[j as usize].op {
                        Op::Bin(Bin::Shl, x, s1v) if x != V::Inst(i) => {
                            if let Some((_, s1)) = self.int_k(s1v)
                                && s1 < u64::from(bits)
                            {
                                let total = s1 + s2;
                                if total >= u64::from(bits) {
                                    if !self.is_undef_val(x) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                } else {
                                    let ks = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, ks);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        Op::Bin(Bin::LShr | Bin::AShr, x, s1v) if x != V::Inst(i) => {
                            if let Some((_, s1)) = self.int_k(s1v)
                                && s1 == s2
                            {
                                let keep_mask = (all << s2) & all;
                                let km = self.k(ty, bits, keep_mask);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, km);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                if op == Bin::LShr
                    && let Some(s2) = kb
                    && s2 > 0
                    && s2 < u64::from(bits)
                    && let V::Inst(j) = a
                    && j != i
                {
                    match self.insts[j as usize].op {
                        Op::Bin(Bin::LShr, x, s1v) if x != V::Inst(i) => {
                            if let Some((_, s1)) = self.int_k(s1v)
                                && s1 < u64::from(bits)
                            {
                                let total = s1 + s2;
                                if total >= u64::from(bits) {
                                    if !self.is_undef_val(x) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                } else {
                                    let ks = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, ks);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        Op::Bin(Bin::And, x, y) => {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, m))) => Some((x, m)),
                                (Some((_, m)), None) => Some((y, m)),
                                _ => None,
                            };
                            if let Some((base, m)) = inner
                                && ((m & all) >> s2) == 0
                                && !self.is_undef_val(base)
                            {
                                return Some(self.k(ty, bits, 0));
                            }
                        }
                        _ => {}
                    }
                }
                if op == Bin::AShr
                    && let Some(s2) = kb
                    && s2 > 0
                    && s2 < u64::from(bits)
                    && let V::Inst(j) = a
                    && j != i
                    && let Op::Bin(Bin::AShr, x, s1v) = self.insts[j as usize].op
                    && x != V::Inst(i)
                    && let Some((_, s1)) = self.int_k(s1v)
                    && s1 < u64::from(bits)
                {
                    let total = (s1 + s2).min(u64::from(bits - 1));
                    if total == s1 {
                        return Some(a);
                    }
                    let ks = self.k(ty, bits, total);
                    self.insts[i as usize].op = Op::Bin(Bin::AShr, x, ks);
                    *changed = true;
                    return None;
                }
                // Reassociate constant pairs: `(x op k1) op k2 -> x op (k1 op k2)`.
                if matches!(op, Bin::And | Bin::Or | Bin::Xor) {
                    let (inner_v, k2) = match (ka, kb) {
                        (None, Some(k)) => (a, k),
                        (Some(k), None) => (b, k),
                        _ => return None,
                    };
                    if let V::Inst(j) = inner_v
                        && let Op::Bin(op2, x, y) = self.insts[j as usize].op
                        && op2 == op
                    {
                        let pair = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, k1))) => Some((x, k1)),
                            (Some((_, k1)), None) => Some((y, k1)),
                            _ => None,
                        };
                        if let Some((base, k1)) = pair {
                            let combined = match op {
                                Bin::And => k1 & k2,
                                Bin::Or => k1 | k2,
                                Bin::Xor => k1 ^ k2,
                                _ => unreachable!(),
                            };
                            if matches!(op, Bin::Or | Bin::Xor) && combined == 0 {
                                return Some(base);
                            }
                            if op == Bin::And && combined == all {
                                return Some(base);
                            }
                            if op == Bin::And && combined == 0 {
                                return Some(self.k(ty, bits, 0));
                            }
                            let kc = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(op, base, kc);
                            *changed = true;
                        }
                    }
                }
                if bits == 32 {
                    // Elide redundant `(x << s) >> s` extensions when `x` already fits (`G6`).
                    if matches!(op, Bin::LShr | Bin::AShr)
                        && let Some(s) = kb.filter(|&s| s > 0 && s < 32)
                        && let V::Inst(j) = a
                        && let Op::Bin(Bin::Shl, x, sh2) = self.insts[j as usize].op
                        && self.int_k(sh2) == Some((32, s))
                    {
                        let s = s as u32;
                        let (_, hi) = self.u32_range(x, facts, 16, &mut Vec::new());
                        let fit = if op == Bin::LShr {
                            u32::MAX >> s
                        } else {
                            (u32::MAX >> s) >> 1
                        };
                        if hi <= fit {
                            return Some(x);
                        }
                    }
                    // Modular affine cancellation (`(x << 2) + (x * -2) -> x << 1`, `G6`).
                    if matches!(op, Bin::Add | Bin::Sub) {
                        let (ba, ca) = self.affine_mul(a);
                        let (bb, cb) = self.affine_mul(b);
                        if ba == bb && (ca != 1 || cb != 1 || op == Bin::Sub) {
                            let c = (if op == Bin::Add { ca + cb } else { ca - cb }) as i32 as u32;
                            if c == 0 {
                                return Some(self.k(ty, 32, 0));
                            }
                            if c == 1 {
                                return Some(ba);
                            }
                            if c.is_power_of_two() {
                                let sh = self.k(ty, 32, u64::from(c.trailing_zeros()));
                                self.insts[i as usize].op = Op::Bin(Bin::Shl, ba, sh);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero). Only fold when both
                // IEEE subnormal preservation and FTZ agree (`17-revive` `c443420`).
                if let (V::Const(x), V::Const(y)) = (a, b) {
                    match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                        (Const::Float(xb), Const::Float(yb)) => {
                            let holds = float_cmp_holds(p, *xb, *yb, false);
                            if holds != float_cmp_holds(p, *xb, *yb, true) {
                                return None;
                            }
                            return Some(self.bool(holds));
                        }
                        (Const::Half(xb), Const::Half(yb)) => {
                            let (xf, yf) = (f16_to_f32(*xb), f16_to_f32(*yb));
                            let holds = if xf.is_nan() || yf.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && xf == yf)
                                    || (p & 2 != 0 && xf > yf)
                                    || (p & 4 != 0 && xf < yf)
                            };
                            return Some(self.bool(holds));
                        }
                        _ => {}
                    }
                }
                // Provably finite floats can never be NaN, so `UNO`/`ORD` folds statically
                // (eliminating late-exposed dead NaN guards before `strict_fp_insts`).
                if matches!(p, pred::UNO | pred::ORD)
                    && self.bounded(a, 8).is_some()
                    && (a == b || self.bounded(b, 8).is_some())
                {
                    return Some(self.bool(p == pred::ORD));
                }
                // Strict D3D-ULP value-range fold (`17-revive` `6583831`): a value
                // provably finite and bounded away from zero can never equal `±0.0`.
                if let Some(x) = self.zero_tested(a, b)
                    && self.is_provably_nonzero_finite_f32(x)
                {
                    if p == pred::OEQ {
                        return Some(self.bool(false));
                    }
                    if p == pred::UNE {
                        return Some(self.bool(true));
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if self.int_bits(self.type_of(a)) == Some(32)
                    && matches!(p, pred::IULT | pred::IULE | pred::IUGT | pred::IUGE)
                {
                    let ra = self.u32_range(a, facts, 16, &mut Vec::new());
                    let rb = self.u32_range(b, facts, 16, &mut Vec::new());
                    let proven = match p {
                        pred::IULT if ra.1 < rb.0 => Some(true),
                        pred::IULT if ra.0 >= rb.1 => Some(false),
                        pred::IULE if ra.1 <= rb.0 => Some(true),
                        pred::IULE if ra.0 > rb.1 => Some(false),
                        pred::IUGT if ra.0 > rb.1 => Some(true),
                        pred::IUGT if ra.1 <= rb.0 => Some(false),
                        pred::IUGE if ra.0 >= rb.1 => Some(true),
                        pred::IUGE if ra.1 < rb.0 => Some(false),
                        _ => None,
                    };
                    if let Some(holds) = proven {
                        return Some(self.bool(holds));
                    }
                }
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.u32_upper_bound(a, 4);
                    if ub < kb as u32 {
                        return match p {
                            pred::IULT | pred::IULE | pred::NE => Some(self.bool(true)),
                            pred::IUGE | pred::IUGT | pred::EQ => Some(self.bool(false)),
                            _ => None,
                        };
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if matches!(p, pred::EQ | pred::NE) {
                    for (cand, other) in [(a, b), (b, a)] {
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                            && let [op_v, x] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 31))
                        {
                            self.insts[i as usize].op = Op::Cmp(p, *x, other);
                            *changed = true;
                            return None;
                        }
                        if self.int_k(other) == Some((32, 0))
                            && let V::Inst(ci) = cand
                            && let Op::Call(f, args) = &self.insts[ci as usize].op
                            && self.funcs[*f as usize].name == "dx.op.binary.i32"
                            && let [op_v, x, k_v] = args.as_slice()
                            && self.int_k(*op_v) == Some((32, 40))
                            && (self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                                || self.int_k(*x).is_some_and(|(kb, kv)| kb == 32 && kv != 0))
                        {
                            let val = if self.int_k(*k_v).is_some_and(|(kb, kv)| kb == 32 && kv != 0)
                            {
                                *x
                            } else {
                                *k_v
                            };
                            self.insts[i as usize].op = Op::Cmp(p, val, other);
                            *changed = true;
                            return None;
                        }
                        if let Some((bits_k, k)) = self.int_k(other)
                            && let V::Inst(si) = cand
                            && let Op::Select(c, t, f) = self.insts[si as usize].op
                            && let (Some((bits_t, kt)), Some((bits_f, kf))) =
                                (self.int_k(t), self.int_k(f))
                            && bits_t == bits_k
                            && bits_f == bits_k
                            && self.int_bits(self.type_of(c)) == Some(1)
                        {
                            if k == kt && k != kf {
                                if p == pred::EQ {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k == kf && k != kt {
                                if p == pred::NE {
                                    return Some(c);
                                }
                                let bt = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, bt);
                                *changed = true;
                                return None;
                            }
                            if k != kt && k != kf {
                                return Some(self.bool(p == pred::NE));
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                let mut inner = false;
                // `select (xor c, true), t, f` -> `select c, f, t`.
                while let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                {
                    let next = match (self.int_k(x), self.int_k(y)) {
                        (None, Some((1, 1))) => Some(x),
                        (Some((1, 1)), None) => Some(y),
                        _ => None,
                    };
                    let Some(orig_c) = next else { break };
                    c = orig_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(32)
                    && let V::Inst(ci) = c
                    && let Op::Cmp(p, lhs, rhs) = self.insts[ci as usize].op
                {
                    let clamp = if let Some((32, k)) = self.int_k(rhs) {
                        let ok = match p {
                            pred::IUGE | pred::IUGT => t == rhs && f == lhs,
                            pred::IULT | pred::IULE => t == lhs && f == rhs,
                            _ => false,
                        };
                        ok.then_some((lhs, k))
                    } else if let Some((32, k)) = self.int_k(lhs) {
                        let ok = match p {
                            pred::IULE | pred::IULT => t == lhs && f == rhs,
                            pred::IUGT | pred::IUGE => t == rhs && f == lhs,
                            _ => false,
                        };
                        ok.then_some((rhs, k))
                    } else {
                        None
                    };
                    if let Some((x, k)) = clamp
                        && u64::from(self.u32_upper_bound(x, 4)) <= k
                    {
                        return Some(x);
                    }
                }
                // Strict D3D-ULP `v_mul_legacy_f32` guard simplification (`17-revive` `6583831`):
                // `select(c, +0.0, x * y)` drops dead zero-tests without touching sign-of-zero
                // or `0 * Inf/NaN` semantics.
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && matches!(t, V::Const(k) if matches!(self.consts[k as usize].1, Const::Float(0)))
                    && let Some(&Op::Bin(Bin::Mul, x, y)) = self.op_of(f)
                {
                    match self.legacy_mul_guard(c, x, y) {
                        LegacyGuard::Keep => {}
                        LegacyGuard::Product => return Some(f),
                        LegacyGuard::Only(z) => {
                            (c, inner) = (z, true);
                        }
                    }
                }
                if self.int_bits(ty) == Some(1) && self.int_bits(self.type_of(c)) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    match (kt, kf) {
                        (Some(1), Some(0)) => return Some(c),
                        (Some(0), Some(1)) => {
                            let one = self.bool(true);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                            *changed = true;
                            return None;
                        }
                        (_, Some(0)) => {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        (Some(1), _) => {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if let Some(v) = self.fold_bitcast(x, ty) {
                            return Some(v);
                        }
                        // Retype the select only when both casts cancel or
                        // fold to constants, so this introduces no new casts.
                        if let Some(&Op::Select(c, a, b)) = self.op_of(x)
                            && let Some(a) = self.fold_bitcast(a, ty)
                            && let Some(b) = self.fold_bitcast(b, ty)
                        {
                            self.insts[i as usize].op = Op::Select(c, a, b);
                            *changed = true;
                        }
                        None
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    Cast::FpTrunc if self.types[ty.0 as usize] == TypeDef::Half => {
                        let f = self.float_k(x)?;
                        let bits = crate::emit::lower::half_bits(f.to_bits(), false) as u16;
                        (!is_snan_f16(bits)).then(|| self.f16(bits))
                    }
                    _ => None,
                }
            }
            Op::Extract(V::Inst(agg), idx) => {
                if let Op::Call(f, _) = &self.insts[agg as usize].op
                    && self.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                {
                    let mw = crate::emit::lower::host_max_wave();
                    if (mw > 0 && mw <= 32 && idx >= 1) || (mw > 0 && mw <= 64 && idx >= 2) {
                        return Some(self.k(ty, 32, 0));
                    }
                }
                None
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.unaryBits.i32"
                    && let [op_v, x] = args.as_slice()
                    && let Some((32, op_code @ (31 | 32))) = self.int_k(*op_v)
                {
                    if let Some((32, kx)) = self.int_k(*x) {
                        let res = match op_code {
                            31 => u64::from((kx as u32).count_ones()),
                            32 => {
                                let k32 = kx as u32;
                                if k32 == 0 {
                                    u64::from(u32::MAX)
                                } else {
                                    u64::from(k32.trailing_zeros())
                                }
                            }
                            _ => unreachable!(),
                        };
                        return Some(self.k(ty, 32, res));
                    }
                    if op_code == 31 {
                        let extract_low_mask_shift = |val: V| -> Option<V> {
                            let V::Inst(sub_i) = val else { return None };
                            let Op::Bin(Bin::Sub, shl_v, one_v) = self.insts[sub_i as usize].op
                            else {
                                return None;
                            };
                            if self.int_k(one_v) != Some((32, 1)) {
                                return None;
                            }
                            let V::Inst(shl_i) = shl_v else { return None };
                            let Op::Bin(Bin::Shl, one2_v, sh_v) = self.insts[shl_i as usize].op
                            else {
                                return None;
                            };
                            (self.int_k(one2_v) == Some((32, 1))).then_some(sh_v)
                        };
                        if let Some(sh_v) = extract_low_mask_shift(*x) {
                            if let V::Inst(sh_i) = sh_v
                                && let Op::Bin(Bin::And, _, m31) = self.insts[sh_i as usize].op
                                && self.int_k(m31) == Some((32, 31))
                            {
                                return Some(sh_v);
                            }
                            if self.u32_upper_bound(sh_v, 4) < 32 {
                                return Some(sh_v);
                            }
                        }
                        if let V::Inst(sel_i) = *x
                            && let Op::Select(cond, t, f_arm) = self.insts[sel_i as usize].op
                            && let V::Inst(cmp_i) = cond
                            && let Op::Cmp(p, below, k32) = self.insts[cmp_i as usize].op
                            && self.int_k(k32) == Some((32, 32))
                        {
                            let matches_low_mask = |val: V| -> bool {
                                let Some(sh_v) = extract_low_mask_shift(val) else {
                                    return false;
                                };
                                if sh_v == below {
                                    return true;
                                }
                                let V::Inst(and_i) = sh_v else { return false };
                                matches!(
                                    self.insts[and_i as usize].op,
                                    Op::Bin(Bin::And, b2, m31) if b2 == below && self.int_k(m31) == Some((32, 31))
                                )
                            };
                            let rewrite_select = if p == pred::IUGE
                                && self.int_k(t) == Some((32, 0xffff_ffff))
                                && matches_low_mask(f_arm)
                            {
                                Some(Op::Select(cond, k32, below))
                            } else if p == pred::IULT
                                && self.int_k(f_arm) == Some((32, 0xffff_ffff))
                                && matches_low_mask(t)
                            {
                                Some(Op::Select(cond, below, k32))
                            } else {
                                None
                            };
                            if let Some(op) = rewrite_select {
                                self.insts[i as usize].op = op;
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                if name == "dx.op.unary.i32"
                    && let [op_v, x] = args.as_slice()
                    && self.int_k(*op_v) == Some((32, 30))
                    && let Some((32, kx)) = self.int_k(*x)
                {
                    return Some(self.k(ty, 32, u64::from((kx as u32).reverse_bits())));
                }
                if name == "dx.op.createHandleFromHeap"
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && self.is_wave_uniform_handle_index(idx)
                {
                    let f_false = self.bool(false);
                    if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                        mut_args[3] = f_false;
                        *changed = true;
                    }
                    return None;
                }
                if name == "dx.op.binary.i32"
                    && let &[opcode, a, b] = args.as_slice()
                    && self.int_bits(ty) == Some(32)
                {
                    let opcode = self.int_value(opcode)?;
                    if !matches!(opcode, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    for (val, k) in [(a, b), (b, a)] {
                        if let Some((_, kv)) = self.int_k(k) {
                            match (opcode, kv as u32) {
                                (39, 0) | (40, u32::MAX) => return Some(val),
                                (39, u32::MAX) | (40, 0) => return Some(k),
                                (37, 0x8000_0000) | (38, 0x7FFF_FFFF) => return Some(val),
                                (37, 0x7FFF_FFFF) | (38, 0x8000_0000) => return Some(k),
                                _ => {}
                            }
                        }
                    }
                    if opcode == 40 {
                        let ra = self.u32_range(a, facts, 16, &mut Vec::new());
                        let rb = self.u32_range(b, facts, 16, &mut Vec::new());
                        if ra.1 <= rb.0 {
                            return Some(a);
                        }
                        if rb.1 <= ra.0 {
                            return Some(b);
                        }
                    } else if opcode == 39 {
                        let ra = self.u32_range(a, facts, 16, &mut Vec::new());
                        let rb = self.u32_range(b, facts, 16, &mut Vec::new());
                        if ra.1 <= rb.0 {
                            return Some(b);
                        }
                        if rb.1 <= ra.0 {
                            return Some(a);
                        }
                    }
                    // Collapse nested same-op min/max with constants (`37-legend 9ed968a`):
                    // `op(op(x, c1), c2)` -> `op(x, c2)` if `c2` is tighter, else `op(x, c1)`.
                    let inner_const = |m: &Self, v: V| -> Option<(V, u32)> {
                        let V::Inst(j) = v else { return None };
                        let Op::Call(jf, jargs) = &m.insts[j as usize].op else {
                            return None;
                        };
                        if jargs.len() != 3 || m.funcs[*jf as usize].name != "dx.op.binary.i32" {
                            return None;
                        }
                        if m.int_value(jargs[0]) != Some(opcode) {
                            return None;
                        }
                        if let Some((_, c)) = m.int_k(jargs[2]) {
                            Some((jargs[1], c as u32))
                        } else if let Some((_, c)) = m.int_k(jargs[1]) {
                            Some((jargs[2], c as u32))
                        } else {
                            None
                        }
                    };
                    let outer_tighter = |k_out: u32, k_in: u32| -> bool {
                        match opcode {
                            37 => (k_out as i32) > (k_in as i32),
                            38 => (k_out as i32) < (k_in as i32),
                            39 => k_out > k_in,
                            _ => k_out < k_in,
                        }
                    };
                    if let Some((_, k)) = self.int_k(b)
                        && let Some((x, kc)) = inner_const(self, a)
                    {
                        if outer_tighter(k as u32, kc) {
                            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                args[1] = x;
                            }
                            *changed = true;
                            return None;
                        }
                        return Some(a);
                    }
                    if let Some((_, k)) = self.int_k(a)
                        && let Some((x, kc)) = inner_const(self, b)
                    {
                        if outer_tighter(k as u32, kc) {
                            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                args[2] = x;
                            }
                            *changed = true;
                            return None;
                        }
                        return Some(b);
                    }
                    let ((_, x), (_, y)) = (self.int_k(a)?, self.int_k(b)?);
                    let keep_a = match opcode {
                        37 => (x as i32) >= (y as i32),
                        38 => (x as i32) <= (y as i32),
                        39 => x >= y,
                        _ => x <= y,
                    };
                    return Some(if keep_a { a } else { b });
                }
                if name == "dx.op.tertiary.i32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_bits(ty) == Some(32)
                {
                    let opcode = self.int_value(opcode)?;
                    if matches!(opcode, 48 | 49) {
                        let (ka, kb, kc) =
                            (self.int_value(a), self.int_value(b), self.int_value(c));
                        self.insts[i as usize].op = match (ka, kb, kc) {
                            (Some(x), Some(y), Some(z)) => {
                                return Some(self.i32(
                                    (x as u32).wrapping_mul(y as u32).wrapping_add(z as u32),
                                ));
                            }
                            (Some(0), _, _) | (_, Some(0), _) => return Some(c),
                            (Some(1), _, _) => Op::Bin(Bin::Add, b, c),
                            (_, Some(1), _) => Op::Bin(Bin::Add, a, c),
                            (_, _, Some(0)) => Op::Bin(Bin::Mul, a, b),
                            _ => return None,
                        };
                        *changed = true;
                        return None;
                    }
                    // Ibfe(51) / Ubfe(52): full bit-exact folding (`37-legend 9ed968a`)
                    // plus `Ubfe(w, off, x << off) -> x & mask`.
                    if matches!(opcode, 51 | 52) {
                        if let Some((_, wv)) = self.int_k(a) {
                            let w5 = (wv as u32) & 31;
                            if w5 == 0 {
                                return Some(self.i32(0));
                            }
                            if let Some((_, ov)) = self.int_k(b) {
                                let off5 = (ov as u32) & 31;
                                if let Some((_, vv)) = self.int_k(c) {
                                    let v32 = vv as u32;
                                    let res = if w5 + off5 < 32 {
                                        let shl = v32 << (32 - w5 - off5);
                                        if opcode == 51 {
                                            ((shl as i32) >> (32 - w5)) as u32
                                        } else {
                                            shl >> (32 - w5)
                                        }
                                    } else if opcode == 51 {
                                        ((v32 as i32) >> off5) as u32
                                    } else {
                                        v32 >> off5
                                    };
                                    return Some(self.i32(res));
                                }
                                if off5 + w5 >= 32 {
                                    let shift_op = if opcode == 51 { Bin::AShr } else { Bin::LShr };
                                    let off_k = self.i32(off5);
                                    self.insts[i as usize].op = Op::Bin(shift_op, c, off_k);
                                    *changed = true;
                                    return None;
                                }
                                if opcode == 52 && off5 == 0 {
                                    let mask_k = self.i32((1u32 << w5) - 1);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, c, mask_k);
                                    *changed = true;
                                    return None;
                                }
                                if opcode == 52
                                    && off5 > 0
                                    && let V::Inst(ci) = c
                                    && let Op::Bin(Bin::Shl, x, sk) = self.insts[ci as usize].op
                                    && self.int_k(sk) == Some((32, u64::from(off5)))
                                {
                                    let eff_w = w5.min(32 - off5);
                                    let m = self.i32((1u32 << eff_w) - 1);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        if self.int_k(c) == Some((32, 0))
                            && !self.is_undef_val(a)
                            && !self.is_undef_val(b)
                        {
                            return Some(c);
                        }
                    }
                }
                if name == "dx.op.binary.f32"
                    && let [op_v, a, b] = args.as_slice()
                    && let Some((32, op_code @ (35 | 36))) = self.int_k(*op_v)
                {
                    let (a, b) = (*a, *b);
                    if let (Some(ka), Some(kb)) = (self.float_k(a), self.float_k(b))
                        && ka.is_finite()
                        && kb.is_finite()
                        && (self.fast_fp
                            || !(ka == 0.0 && kb == 0.0 && ka.to_bits() != kb.to_bits()))
                    {
                        let res = if op_code == 35 { ka.max(kb) } else { ka.min(kb) };
                        return Some(self.f32(res.to_bits()));
                    }
                    if a == b && (self.fast_fp || self.bounded(a, 4).is_some()) {
                        return Some(a);
                    }
                    if self.fast_fp {
                        for (v, k) in [(a, b), (b, a)] {
                            if let Some(k) = self.f32_value(k)
                                && (if op_code == 35 { k <= 0.0 } else { k >= 1.0 })
                                && self.is_unit_interval(v, 3)
                            {
                                return Some(v);
                            }
                        }
                        let other_code = if op_code == 35 { 36 } else { 35 };
                        let bin_f32 = |v: V, want: u64| -> Option<(V, V)> {
                            let V::Inst(vi) = v else { return None };
                            let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                                return None;
                            };
                            if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                                && let [vop, va, vb] = vargs.as_slice()
                                && self.int_k(*vop) == Some((32, want))
                            {
                                Some((*va, *vb))
                            } else {
                                None
                            }
                        };
                        // `FMin(FMax(x, k1), k2)` / `FMax(FMin(x, k1), k2)`:
                        // - If `k1 == 0.0, k2 == 1.0` (or `1.0, 0.0`): fold to `Saturate(x)`!
                        // - If `FMin(FMax(x, k1), k2)` with `k2 <= k1`: always `k2`!
                        // - If `FMax(FMin(x, k1), k2)` with `k2 >= k1`: always `k2`!
                        for (inner_v, outer_k_v) in [(a, b), (b, a)] {
                            if let Some(k2) = self.float_k(outer_k_v)
                                && k2.is_finite()
                                && let Some((ia, ib)) = bin_f32(inner_v, other_code)
                            {
                                for (x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                    if let Some(k1) = self.float_k(inner_k_v)
                                        && k1.is_finite()
                                    {
                                        if (op_code == 36 && k1 == 0.0 && k2 == 1.0)
                                            || (op_code == 35 && k1 == 1.0 && k2 == 0.0)
                                        {
                                            let f32t = self.float();
                                            let i32t = self.int(32);
                                            let sig = self.func_ty(f32t, vec![i32t, f32t]);
                                            let V::Func(uf) = self.function(
                                                "dx.op.unary.f32",
                                                sig,
                                                Some(Attr::ReadNone),
                                                false,
                                            ) else {
                                                unreachable!()
                                            };
                                            let k7 = self.i32(7);
                                            self.insts[i as usize].op = Op::Call(uf, vec![k7, x]);
                                            *changed = true;
                                            return None;
                                        }
                                        if (op_code == 36 && k2 <= k1)
                                            || (op_code == 35 && k2 >= k1)
                                        {
                                            return Some(self.f32(k2.to_bits()));
                                        }
                                    }
                                }
                            }
                        }
                        // GCN `v_med3_f32(x, lo, hi)` with constant bounds `lo <= hi`:
                        // `FMax(FMin(x, lo), FMin(FMax(x, lo), hi))` -> `FMin(FMax(x, lo), hi)`
                        // and dual `FMin(FMax(x, hi), FMax(FMin(x, hi), lo))` -> `FMax(FMin(x, hi), lo)`.
                        for (clamp_side, inner_side) in [(b, a), (a, b)] {
                            if let Some((ca, cb)) = bin_f32(clamp_side, other_code)
                                && let Some((pa, pb)) = bin_f32(inner_side, other_code)
                            {
                                for (mx_v, k2_v) in [(ca, cb), (cb, ca)] {
                                    if let Some(k2) = self.float_k(k2_v)
                                        && k2.is_finite()
                                        && let Some((ma, mb)) = bin_f32(mx_v, op_code)
                                    {
                                        for (x1, k1_v) in [(ma, mb), (mb, ma)] {
                                            if let Some(k1) = self.float_k(k1_v)
                                                && k1.is_finite()
                                                && ((op_code == 35 && k1 <= k2)
                                                    || (op_code == 36 && k1 >= k2))
                                            {
                                                let matches_p = (pa == x1
                                                    && self.float_k(pb) == Some(k1))
                                                    || (pb == x1 && self.float_k(pa) == Some(k1));
                                                if matches_p {
                                                    return Some(clamp_side);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Also catch the post-saturate form of `v_med3_f32(x, 0.0, 1.0)`:
                        // `FMax(FMin(x, k), Saturate(x))` with `k <= 0.0` -> `Saturate(x)`
                        // `FMin(FMax(x, k), Saturate(x))` with `k >= 1.0` -> `Saturate(x)`
                        for (sat_side, inner_side) in [(b, a), (a, b)] {
                            if let V::Inst(si) = sat_side
                                && let Op::Call(sf, sargs) = &self.insts[si as usize].op
                                && self.funcs[*sf as usize].name == "dx.op.unary.f32"
                                && let [sop, sx] = sargs.as_slice()
                                && self.int_k(*sop) == Some((32, 7))
                                && let Some((pa, pb)) = bin_f32(inner_side, other_code)
                            {
                                let matches_bound = [(pa, pb), (pb, pa)].into_iter().any(|(px, pk)| {
                                    px == *sx
                                        && self.float_k(pk).is_some_and(|k| {
                                            k.is_finite() && ((op_code == 35 && k <= 0.0) || (op_code == 36 && k >= 1.0))
                                        })
                                });
                                if matches_bound {
                                    return Some(sat_side);
                                }
                            }
                        }
                    }
                    let same_op = |v: V| -> Option<(V, V)> {
                        let V::Inst(vi) = v else { return None };
                        let Op::Call(vf, vargs) = &self.insts[vi as usize].op else {
                            return None;
                        };
                        if self.funcs[*vf as usize].name == "dx.op.binary.f32"
                            && let [vop, va, vb] = vargs.as_slice()
                            && self.int_k(*vop) == Some((32, op_code))
                        {
                            Some((*va, *vb))
                        } else {
                            None
                        }
                    };
                    if let Some((ia, ib)) = same_op(a)
                        && (ia == b || ib == b)
                    {
                        return Some(a);
                    }
                    if let Some((ia, ib)) = same_op(b)
                        && (ia == a || ib == a)
                    {
                        return Some(b);
                    }
                    for (nested, outer_k_v) in [(a, b), (b, a)] {
                        if let Some(k2) = self.float_k(outer_k_v)
                            && k2.is_finite()
                            && let Some((ia, ib)) = same_op(nested)
                        {
                            for (inner_x, inner_k_v) in [(ia, ib), (ib, ia)] {
                                if let Some(k1) = self.float_k(inner_k_v)
                                    && k1.is_finite()
                                    && (self.fast_fp
                                        || !(k1 == 0.0
                                            && k2 == 0.0
                                            && k1.to_bits() != k2.to_bits()))
                                {
                                    let merged_k =
                                        if op_code == 35 { k1.max(k2) } else { k1.min(k2) };
                                    let kv = self.f32(merged_k.to_bits());
                                    if let Op::Call(_, ref mut mut_args) =
                                        self.insts[i as usize].op
                                    {
                                        mut_args[1] = inner_x;
                                        mut_args[2] = kv;
                                        *changed = true;
                                    }
                                    return None;
                                }
                            }
                        }
                    }
                    return None;
                }
                if name == "dx.op.tertiary.f32"
                    && let &[opcode, a, b, c] = args.as_slice()
                    && self.int_k(opcode) == Some((32, 46))
                {
                    if self.fast_fp {
                        let fa = self.f32_value(a).filter(|x| x.is_finite());
                        let fb = self.f32_value(b).filter(|x| x.is_finite());
                        let fc = self.f32_value(c).filter(|x| x.is_finite());
                        if let (Some(x), Some(y), Some(z)) = (fa, fb, fc) {
                            let r = x * y + z;
                            if r.is_finite() {
                                return Some(self.f32(r.to_bits()));
                            }
                        }
                        if fa == Some(0.0) || fb == Some(0.0) {
                            return Some(c);
                        }
                        if fa == Some(1.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Add, b, c);
                            *changed = true;
                            return None;
                        }
                        if fb == Some(1.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Add, a, c);
                            *changed = true;
                            return None;
                        }
                        if fc == Some(0.0) {
                            self.insts[i as usize].op = Op::Bin(Bin::Mul, a, b);
                            *changed = true;
                            return None;
                        }
                        // Fold sign negations into constants or cancel double negation:
                        // `FMad(-a, -b, c) -> FMad(a, b, c)`
                        // `FMad(-a, k, c) -> FMad(a, -k, c)`
                        if let (Some(na), Some(nb)) = (self.negated_float(a), self.negated_float(b))
                        {
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = na;
                                mut_args[2] = nb;
                                *changed = true;
                            }
                            return None;
                        }
                        if let (Some(na), Some(kb)) = (self.negated_float(a), fb) {
                            let neg_k = self.f32((-kb).to_bits());
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = na;
                                mut_args[2] = neg_k;
                                *changed = true;
                            }
                            return None;
                        }
                        if let (Some(ka), Some(nb)) = (fa, self.negated_float(b)) {
                            let neg_k = self.f32((-ka).to_bits());
                            if let Op::Call(_, ref mut mut_args) = self.insts[i as usize].op {
                                mut_args[1] = neg_k;
                                mut_args[2] = nb;
                                *changed = true;
                            }
                            return None;
                        }
                    } else if let (Some(ka), Some(kb), Some(kc)) =
                        (self.float_k(a), self.float_k(b), self.float_k(c))
                        && ka.is_finite()
                        && kb.is_finite()
                        && kc.is_finite()
                    {
                        let res = ka.mul_add(kb, kc);
                        if res != 0.0
                            || ((ka.is_sign_negative() ^ kb.is_sign_negative())
                                == kc.is_sign_negative())
                        {
                            return Some(self.f32(res.to_bits()));
                        }
                    }
                    return None;
                }
                if self.fast_fp
                    && name == "dx.op.unary.f32"
                    && let &[opcode, a] = args.as_slice()
                {
                    let op = self.int_value(opcode);
                    if op == Some(7) {
                        if let Some(x) = self.f32_value(a).filter(|v| v.is_finite()) {
                            return Some(self.f32(x.clamp(0.0, 1.0).to_bits()));
                        }
                        if self.unary_float_arg(a, 7).is_some() {
                            return Some(a);
                        }
                        if let Some(&[inner_op, x, y]) = self.call_args(a, "dx.op.binary.f32")
                            && self.int_value(inner_op) == Some(35)
                        {
                            for (v, lower) in [(x, y), (y, x)] {
                                if self.f32_value(lower).is_some_and(|k| k <= 0.0) {
                                    self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                                    *changed = true;
                                    break;
                                }
                            }
                        }
                    } else if op == Some(6) {
                        if let Some(x) = self.f32_value(a).filter(|v| v.is_finite()) {
                            return Some(self.f32(x.abs().to_bits()));
                        }
                        if self.unary_float_arg(a, 6).is_some() {
                            return Some(a);
                        }
                        if let Some(v) = self.negated_float(a) {
                            self.insts[i as usize].op = Op::Call(f, vec![opcode, v]);
                            *changed = true;
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn unary_float_arg(&self, v: V, opcode: i64) -> Option<V> {
        let &[code, x] = self.call_args(v, "dx.op.unary.f32")? else {
            return None;
        };
        (self.int_value(code) == Some(opcode)).then_some(x)
    }

    /// True if `v` is provably in `[0.0, 1.0]` (saturate, unit constant, select/phi of unit values).
    fn is_unit_interval(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.f32_value(v) {
            return (0.0..=1.0).contains(&k);
        }
        if self.unary_float_arg(v, 7).is_some() {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match self.op_of(v) {
            Some(&Op::Select(_, a, b)) => {
                self.is_unit_interval(a, depth - 1) && self.is_unit_interval(b, depth - 1)
            }
            Some(Op::Phi(inc)) if !inc.is_empty() && inc.len() <= 4 => {
                inc.iter().all(|&(x, _)| self.is_unit_interval(x, depth - 1))
            }
            _ => false,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.is_host_table_read(i) {
                    Effect::Pure
                } else {
                    effects
                        .get(*f as usize)
                        .copied()
                        .unwrap_or_else(|| effect(&self.funcs[*f as usize]))
                }
            }
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    pub(super) fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    /// Whether the program holds a store to a texture or an atomic (`G4`, OceanDrive).
    fn stores_to_textures(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("textureStore") || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    /// True if `handle` is an annotated SRV (neither UAV nor ROV bit set; `G4`, OceanDrive).
    fn is_annotated_srv(&self, handle: V) -> bool {
        let Some([_, _, V::Const(props)]) = self.call_args(handle, "dx.op.annotateHandle") else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*props as usize].1 else {
            return false;
        };
        fields
            .first()
            .and_then(|&w| self.int_k(V::Const(w)))
            .is_some_and(|(_, kind)| kind & 0x3000 == 0)
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs {
            buf_load,
            annotate,
            binding,
        }
    }

    fn call_args(&self, v: V, name: &str) -> Option<&[V]> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        (self.funcs[*f as usize].name == name).then_some(&args[..])
    }

    /// First register, last register, space and class of an annotated
    /// bound handle. A singleton with its literal index cannot alias a
    /// different binding.
    fn singleton_binding(&self, handle: V) -> Option<(u64, u64, u64)> {
        let [_, bound, _] = self.call_args(handle, "dx.op.annotateHandle")? else {
            return None;
        };
        let [_, V::Const(bind), index, nonuniform] =
            self.call_args(*bound, "dx.op.createHandleFromBinding")?
        else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return None;
        };
        let reg = |i: usize| self.int_k(V::Const(fields[i])).map(|(_, k)| k);
        if fields.len() != 4
            || self.int_k(*nonuniform) != Some((1, 0))
            || reg(0)? != reg(1)?
            || self.int_k(*index)?.1 != reg(0)?
        {
            return None;
        }
        Some((reg(0)?, reg(2)?, reg(3)?))
    }

    fn host_table_slot(&self, handle: V) -> Option<u8> {
        let (reg, space, class) = self.singleton_binding(handle)?;
        let reg = u8::try_from(reg).ok()?;
        (matches!(
            reg,
            SLOT_TABLES | SLOT_TABLES_PS | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES
        )
            && space == u64::from(ROOT_CBV_SPACE)
            && class == 0)
            .then_some(reg)
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    pub(super) fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V], V)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        let src = *a.get(1)?;
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Host-populated read-only root SRV tables (`SLOT_TABLES`, `SLOT_SHIFTS`,
    /// `SLOT_MEMORY`, `SLOT_STRIDES`) in [`ROOT_CBV_SPACE`] are never
    /// written or aliased by shaders, so reads from them are pure.
    fn is_host_table_read(&self, i: u32) -> bool {
        let Some((_, _, V::Inst(create))) = self.raw_srv_load(i) else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[create as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(V::Const(bind)) = args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = fields.as_slice() else {
            return false;
        };
        let Some((32, slot)) = self.int_k(V::Const(*lower)) else {
            return false;
        };
        let Ok(slot_u8) = u8::try_from(slot) else {
            return false;
        };
        self.int_k(V::Const(*upper)) == Some((32, slot))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
            && matches!(
                slot_u8,
                SLOT_TABLES | SLOT_TABLES_PS | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES
            )
    }

    // A block inherits its predecessors' last memory definition only when
    // they all agree. An unvisited back edge starts a new region at the
    // header. A write anywhere on a branch (including a barrier or atomic)
    // therefore cuts reuse through the join. Block and instruction IDs use
    // disjoint ranges.
    pub(super) fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i) == Effect::Writes)
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let (f, args, _) = self.raw_srv_load(i)?;
        // Handle, offset, mask and alignment must all match the dominating load.
        Some(Key::BufferRead(region, f, args.to_vec()))
    }

    /// Explicit-coordinate SRV texture/buffer reads (`15-larpception` `Key::MemRead`)
    /// eligible for write-free dominated-block CSE.
    fn is_explicit_resource_read(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let short = name.strip_prefix("dx.op.").unwrap_or(name);
        (short.starts_with("rawBufferLoad.")
            || short.starts_with("bufferLoad.")
            || short.starts_with("textureLoad.")
            || short.starts_with("sampleLevel.")
            || short.starts_with("sampleGrad.")
            || short.starts_with("sampleCmpLevelZero.")
            || short.starts_with("textureGather."))
            && args.get(1).is_some_and(|&h| self.is_annotated_srv(h))
    }

    fn op_of(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    /// The two host tables store dwords, which lowering may read as float
    /// bits. Check the component was enabled and is not the load status.
    fn host_table_dword(&self, mut v: V) -> Option<u8> {
        if let Some(&Op::Cast(Cast::Bitcast, bits)) = self.op_of(v) {
            v = bits;
        }
        let &Op::Extract(load, lane @ 0..=3) = self.op_of(v)? else {
            return None;
        };
        let [_, handle, _, unused, mask, _] = self
            .call_args(load, "dx.op.rawBufferLoad.f32")
            .or_else(|| self.call_args(load, "dx.op.rawBufferLoad.i32"))?
        else {
            return None;
        };
        if !self.undef_value(*unused) || self.int_k(*mask)?.1 & (1 << lane) == 0 {
            return None;
        }
        self.host_table_slot(*handle)
    }

    /// `lower::in_heap` multiplies a tagged table entry by 16 to use its
    /// low 28 bits as a byte offset. The host only sets the tag for bytes
    /// inside its heap view, which is capped at CONSTANTS_REACH.
    fn is_heap_view_offset(&self, condition: V, offset: V) -> bool {
        let word = match self.op_of(condition) {
            Some(&Op::Cmp(pred::SLT, word, zero)) if self.int_k(zero) == Some((32, 0)) => word,
            Some(&Op::Cmp(pred::NE, tag, zero)) if self.int_k(zero) == Some((32, 0)) => {
                let Some(&Op::Bin(Bin::LShr, word, top)) = self.op_of(tag) else {
                    return false;
                };
                if self.int_k(top) != Some((32, 31)) {
                    return false;
                }
                word
            }
            _ => return false,
        };
        let Some(&Op::Bin(Bin::Shl, entry, four)) = self.op_of(offset) else {
            return false;
        };
        word == entry && self.int_k(four) == Some((32, 4)) && self.is_table_entry(word, 4)
    }

    fn is_table_entry(&self, v: V, depth: u32) -> bool {
        if matches!(
            self.host_table_dword(v),
            Some(SLOT_TABLES | SLOT_TABLES_PS)
        )
            || self
                .int_k(v)
                .is_some_and(|(bits, value)| bits == 32 && value >> 31 == 0)
        {
            return true;
        }
        if depth == 0 {
            return false;
        }
        match self.op_of(v) {
            Some(&Op::Select(_, a, b)) => {
                self.is_table_entry(a, depth - 1) && self.is_table_entry(b, depth - 1)
            }
            Some(Op::Phi(incoming)) => {
                !incoming.is_empty()
                    && incoming
                        .iter()
                        .all(|&(x, _)| self.is_table_entry(x, depth - 1))
            }
            _ => false,
        }
    }

    fn userdata_row(&self, v: V) -> bool {
        matches!(self.call_args(v, "dx.op.cbufferLoadLegacy.i32"), Some([_, h, row])
            if matches!(
                self.singleton_binding(*h),
                Some((reg, space, 2))
                    if (reg == 0 || reg == u64::from(PS_USER_DATA_REG))
                        && space == u64::from(USER_DATA_SPACE)
            )
                && self.int_k(*row).is_some())
    }

    /// A literal slot of a table whose start the host supplied in b0.
    /// The host populates these slots for the draw, including slots used
    /// only on one side of a branch. Arbitrary computed indices can rely
    /// on an in-bounds check in the original control flow.
    fn fixed_table_offset(&self, mut at: V) -> bool {
        if let Some((input, limit)) = self.op_of(at).and_then(|op| self.umin_limit(op))
            && self.unsigned_max(input, 32, 6) <= limit
        {
            at = input;
        }
        // Lowering commonly emits `((userdata >> 5) << 2) + 4 * entry` (addition after shift)
        // as well as `((userdata + 32 * entry) >> 5) << 2`.
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(at) {
            at = if let Some((32, k)) = self.int_k(a)
                && k % 4 == 0
                && k < 0x10_0000
            {
                b
            } else if let Some((32, k)) = self.int_k(b)
                && k % 4 == 0
                && k < 0x10_0000
            {
                a
            } else {
                return false;
            };
        }
        let Some(&Op::Bin(Bin::Shl, index, two)) = self.op_of(at) else {
            return false;
        };
        let Some(&Op::Bin(Bin::LShr, mut byte, five)) = self.op_of(index) else {
            return false;
        };
        if self.int_k(two) != Some((32, 2)) || self.int_k(five) != Some((32, 5)) {
            return false;
        }
        if let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(byte) {
            byte = if self.int_k(a).is_some() {
                b
            } else if self.int_k(b).is_some() {
                a
            } else {
                return false;
            };
        }
        matches!(self.op_of(byte), Some(&Op::Extract(row, _)) if self.userdata_row(row))
    }

    fn undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load.get(*f as usize).copied().unwrap_or(false) {
            return false;
        }
        if every {
            return true;
        }
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let binding = || -> Option<bool> {
            let [_, bound, _] = call(*args.get(1)?, ff.annotate)? else {
                return None;
            };
            let [_, V::Const(bind), index, nonuniform] = call(*bound, ff.binding)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[*bind as usize].1 else {
                return None;
            };
            let reg = |k: usize| self.int_k(V::Const(fields[k])).map(|(_, v)| v);
            if fields.len() != 4
                || self.int_k(*nonuniform) != Some((1, 0))
                || reg(0)? != reg(1)?
                || self.int_k(*index)?.1 != reg(0)?
            {
                return None;
            }
            let r = u8::try_from(reg(0)?).ok()?;
            Some(
                matches!(
                    r,
                    SLOT_TABLES | SLOT_TABLES_PS | SLOT_SHIFTS | SLOT_MEMORY | SLOT_STRIDES
                )
                    && reg(2)? == u64::from(ROOT_CBV_SPACE)
                    && reg(3)? == 0,
            )
        };
        binding().unwrap_or(false)
    }

    fn uniform_value(&self, v: V, uniform: &[bool]) -> bool {
        match v {
            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
            V::Inst(i) => uniform[i as usize],
            _ => false,
        }
    }

    /// Track values that agree even when lanes arrive by different paths.
    /// A join of distinct values, an input, or a lane-dependent call is unknown.
    fn uniform_inst(&self, i: u32, uniform: &[bool], read_only: bool, ff: &FixedFuncs) -> bool {
        let same = |v| self.uniform_value(v, uniform);
        match &self.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
            Op::Cast(_, a) | Op::Extract(a, _) => same(*a),
            Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or("");
                match name.split_once('.').map_or(name, |(class, _)| class) {
                    "unary" => {
                        // Derivatives depend on neighbouring lanes even with readnone.
                        args.first()
                            .and_then(|&code| self.int_value(code))
                            .is_some_and(|code| matches!(code, 6..=7 | 12..=29))
                            && args.iter().copied().all(same)
                    }
                    "binary"
                    | "tertiary"
                    | "unaryBits"
                    | "isSpecialFloat"
                    | "legacyF16ToF32"
                    | "legacyF32ToF16"
                    | "groupId"
                    | "createHandleFromBinding"
                    | "createHandleFromHeap"
                    | "annotateHandle"
                    | "cbufferLoadLegacy" => args.iter().copied().all(same),
                    "rawBufferLoad" | "bufferLoad" if self.fixed_read(i, read_only, ff) => {
                        // Raw loads have an unused element offset, represented by undef.
                        args.iter().enumerate().all(|(n, &v)| same(v)
                            || (n == 3 && name.starts_with("rawBufferLoad.")
                                && matches!(v, V::Const(c) if self.consts[c as usize].1 == Const::Undef)))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn key_of(&self, inst: &super::Inst) -> Option<Key> {
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones commute when fast_fp is enabled.
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && (self.int_bits(inst.ty).is_some()
                        || (self.fast_fp && matches!(self.types[inst.ty.0 as usize], TypeDef::Float)));
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut key_args = args.clone();
                let name = self.funcs[*f as usize].name.as_str();
                let opcode = key_args.first().and_then(|&v| self.int_value(v));
                let commutes = matches!(
                    (name, key_args.len(), opcode),
                    ("dx.op.binary.i32", 3, Some(37..=40))
                        | ("dx.op.tertiary.i32", 4, Some(48 | 49))
                ) || (self.fast_fp
                    && matches!(
                        (name, key_args.len(), opcode),
                        ("dx.op.binary.f32", 3, Some(35 | 36))
                            | ("dx.op.tertiary.f32", 4, Some(46))
                    ));
                if commutes && key_args[2] < key_args[1] {
                    key_args.swap(1, 2);
                }
                Key::Call(*f, key_args)
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether this instruction can be used in a speculative, draw-invariant
    /// computation once its operands are proved invariant. The result marks
    /// instructions worth moving on their own and the unused raw coordinate.
    fn descriptor_op(&self, i: u32) -> Option<(bool, Option<V>)> {
        let inst = &self.insts[i as usize];
        let helper = Some((false, None));
        let target = Some((true, None));
        match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, ..)
                if self.int_bits(inst.ty).is_some() =>
            {
                helper
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount)
                if self
                    .int_k(*amount)
                    .is_some_and(|(bits, k)| k < u64::from(bits)) =>
            {
                helper
            }
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..) => helper,
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                (
                    "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32",
                    [_, h, at, unused, load_mask, _],
                ) if self.undef_value(*unused) && at != unused => {
                    let slot = self.host_table_slot(*h)?;
                    let safe = if matches!(slot, SLOT_TABLES | SLOT_TABLES_PS) {
                        matches!(self.int_k(*load_mask), Some((8, 1 | 3 | 7 | 15)))
                            && self.fixed_table_offset(*at)
                    } else {
                        // The full stride/shift SRV is allocated once. The
                        // translator clamps the heap index to that range.
                        let lanes = self.int_k(*load_mask)?.1.count_ones();
                        lanes > 0
                            && self.unsigned_max(*at, 32, 8)
                                <= 4 * u64::from(SLOT_STRIDES_COUNT - lanes)
                    };
                    safe.then_some((true, Some(*unused)))
                }
                ("dx.op.cbufferLoadLegacy.i32", _) if self.userdata_row(V::Inst(i)) => helper,
                ("dx.op.createHandleFromBinding", [_, _, index, uniform])
                    if self.int_k(*index).is_some() && self.int_k(*uniform) == Some((1, 0)) =>
                {
                    helper
                }
                ("dx.op.binary.i32", [opcode, _, _])
                    if matches!(self.int_k(*opcode), Some((32, 37..=40))) =>
                {
                    helper
                }
                ("dx.op.createHandleFromHeap", [_, _, _, uniform])
                    if self.int_k(*uniform) == Some((1, 0)) =>
                {
                    target
                }
                ("dx.op.annotateHandle", [_, handle, _]) => Some((
                    self.call_args(*handle, "dx.op.createHandleFromHeap")
                        .is_some(),
                    None,
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Value-number host table and uniform heap-handle expressions across
    /// the whole function. Only constants and previously proved operands
    /// participate, so a loop phi, a lane read or a program buffer read
    /// stops motion through every expression depending on it.
    fn place_descriptors(&mut self, mode: DescMode) {
        if mode == DescMode::None {
            return;
        }
        let loop_only = mode != DescMode::Full;
        let high_pressure = mode == DescMode::CappedLoop4_2;
        let tree = self.dominator_tree();
        let preheader = tree.loop_preheaders();
        let outside_loops = |mut b: usize| {
            while let Some(p) = preheader[b] {
                b = p;
            }
            b
        };
        let index_kinds = self.heap_index_kinds();
        let mut keys = HashMap::new();
        let mut values = Vec::<DescriptorValue>::new();
        let mut in_loop_uses = Vec::<u32>::new();
        let mut numbers = vec![None::<usize>; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                // Keep non-uniform (`2`) and mixed uniform+non-uniform (`3`) heap indices
                // separate from uniform load indices (`#1723` / `amdxc64 +0x861b9f`, `funk-larp` `f13bc22`).
                if index_kinds.get(i as usize).copied().unwrap_or(0) & 2 != 0 {
                    continue;
                }
                let Some((target, unused)) = self.descriptor_op(i) else {
                    continue;
                };
                let mut canonical = self.insts[i as usize].clone();
                let mut invariant = true;
                map_operands(&mut canonical.op, |v| match v {
                    V::Const(_) if !self.undef_value(v) || Some(v) == unused => v,
                    V::Inst(j) if numbers[j as usize].is_some() => {
                        V::Inst(values[numbers[j as usize].unwrap()].inst)
                    }
                    _ => {
                        invariant = false;
                        v
                    }
                });
                if !invariant {
                    continue;
                }
                let key = self.key_of(&canonical).expect("descriptor expression key");
                let n = *keys.entry(key).or_insert_with(|| {
                    let n = values.len();
                    values.push(DescriptorValue {
                        inst: i,
                        common: b,
                        move_to: None,
                        across_blocks: false,
                    });
                    in_loop_uses.push(0);
                    n
                });
                numbers[i as usize] = Some(n);
                let value = &mut values[n];
                value.across_blocks |= b != value.common;
                value.common = tree.common(b, value.common);
                if preheader[b].is_some() {
                    in_loop_uses[n] += 1;
                }
                if target && ((!loop_only && value.across_blocks) || preheader[b].is_some()) {
                    value.move_to = Some(value.common);
                }
            }
        }
        if high_pressure {
            const MAX_TOTAL_LOOP_HANDLES: usize = 4;
            const MAX_TOTAL_LOOP_SHIFTS: usize = 2;
            let mut heap_all: Vec<(u32, usize)> = Vec::new();
            let mut shift_all: Vec<(u32, usize)> = Vec::new();
            for (n, value) in values.iter_mut().enumerate() {
                if value.move_to.is_none() {
                    continue;
                }
                if let Op::Call(f, ref args) = self.insts[value.inst as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.createHandleFromHeap" {
                        heap_all.push((in_loop_uses[n], n));
                    } else if matches!(name, "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32")
                        && let Some(slot) = args.get(1).and_then(|&h| self.host_table_slot(h))
                    {
                        if slot == SLOT_TABLES || slot == SLOT_TABLES_PS {
                            value.move_to = None;
                        } else {
                            shift_all.push((in_loop_uses[n], n));
                        }
                    }
                }
            }
            heap_all.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, n) in heap_all.iter().skip(MAX_TOTAL_LOOP_HANDLES) {
                values[n].move_to = None;
            }
            shift_all.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, n) in shift_all.iter().skip(MAX_TOTAL_LOOP_SHIFTS) {
                values[n].move_to = None;
            }
            for n in 0..values.len() {
                if values[n].move_to.is_none() {
                    continue;
                }
                if let Op::Call(f, ref args) = self.insts[values[n].inst as usize].op
                    && self.funcs[f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && let Some(hn) = numbers[h as usize]
                    && values[hn].move_to.is_none()
                {
                    values[n].move_to = None;
                }
            }
        }

        // Visit users before their operands. Each operand must dominate
        // both its original occurrences and the new place of its user.
        for n in (0..values.len()).rev() {
            let value = &values[n];
            if value.move_to.is_none() {
                continue;
            }
            let i = value.inst;
            let at = outside_loops(value.common);
            values[n].move_to = Some(at);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(i) = v {
                    let operand = &mut values[numbers[i as usize].expect("invariant operand")];
                    operand.common = tree.common(operand.common, at);
                    operand.move_to = Some(operand.common);
                }
            });
        }
        if values.iter().all(|v| v.move_to.is_none()) {
            return;
        }

        // Emit moved expressions in dependency order before the old body.
        // Phis stay at block entry. Every operand can now use its canonical
        // instruction, including uses from sibling blocks and on phi edges.
        let mut prefix = vec![Vec::new(); self.blocks.len()];
        let mut repl = vec![None; self.insts.len()];
        for value in &values {
            if let Some(b) = value.move_to {
                prefix[b].push(value.inst);
            }
        }
        for &b in &tree.order {
            let mut body = std::mem::take(&mut prefix[b]);
            for i in self.blocks[b].body.drain(..) {
                if let Some(n) = numbers[i as usize]
                    && values[n].move_to.is_some()
                {
                    if values[n].inst != i {
                        repl[i as usize] = Some(V::Inst(values[n].inst));
                    }
                } else {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        self.rewrite_values(&repl);
    }

    /// Split an address into shared dynamic terms and a literal displacement.
    /// Only flatten an addition after proving it cannot wrap, and an OR
    /// after proving its literal sets only bits that are zero in the base.
    fn split_byte_address(&self, at: V, depth: u32, terms: &mut Vec<V>, offset: &mut u32) {
        if let Some((32, k)) = self.int_k(at) {
            *offset += k as u32;
            return;
        }
        if depth != 0
            && let Some(op) = self.op_of(at)
        {
            let next = depth - 1;
            if let Some((x, limit)) = self.umin_limit(op)
                && self.unsigned_max(x, 32, 8) <= limit
            {
                return self.split_byte_address(x, next, terms, offset);
            }
            if let Some(sum) = self.nonwrapping_max_sum(op) {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Select(c, _, sum) = *op
                && let Some(&Op::Cmp(pred::IULT, checked_sum, base)) = self.op_of(c)
                && sum == checked_sum
                && let Some(&Op::Bin(Bin::Add, a, b)) = self.op_of(sum)
                && (base == a || base == b)
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                return self.split_byte_address(sum, next, terms, offset);
            }
            if let Op::Bin(Bin::Add, a, b) = *op
                && self.add_cannot_wrap(a, b, 32, 8)
            {
                self.split_byte_address(a, next, terms, offset);
                return self.split_byte_address(b, next, terms, offset);
            }
            if let Op::Bin(Bin::Or, a, b) = *op {
                for (base, literal) in [(a, b), (b, a)] {
                    if let Some((32, k)) = self.int_k(literal)
                        && self.low_bits_zero(base, u64::BITS - k.leading_zeros(), 6)
                    {
                        *offset += k as u32;
                        return self.split_byte_address(base, next, terms, offset);
                    }
                }
            }
        }
        terms.push(at);
    }

    fn raw_read_args(&self, v: V) -> Option<(u32, &[V], u32)> {
        let Op::Call(f, args) = self.op_of(v)? else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        // Raw, byte-addressed loads. Structured accesses have different
        // bounds, including the stride of the individual record.
        if !self.undef_value(element)
            || self.undef_value(at)
            || !self
                .int_k(align)
                .is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            Some((8, 15)) => 4,
            _ => return None,
        };
        Some((*f, args, width))
    }

    fn raw_read(&self, i: u32) -> Option<RawRead> {
        let (func, args, width) = self.raw_read_args(V::Inst(i))?;
        if width == 4 {
            return None;
        }
        let [_, handle, at, _, _, align] = args[..] else {
            unreachable!()
        };
        let mut terms = Vec::new();
        let mut offset = 0;
        self.split_byte_address(at, 6, &mut terms, &mut offset);
        terms.sort_unstable();
        if terms.is_empty() && offset % 4 != 0 {
            return None;
        }
        Some(RawRead {
            inst: i,
            func,
            handle,
            align,
            terms,
            offset,
            width,
        })
    }

    /// Keep the original value extracts in place with new lane numbers.
    /// Status belongs to the whole vector access, so any status or other
    /// aggregate use prevents merging that call.
    fn coalesce_raw_reads(&mut self) {
        let effects = self.effects();
        let mut unmergeable = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                if let Op::Extract(v, lane @ 0..=3) = *op
                    && self
                        .raw_read_args(v)
                        .is_some_and(|(_, _, width)| lane < width)
                {
                    continue;
                }
                for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        unmergeable[i as usize] = true;
                    }
                });
            }
        }
        let mut lanes = vec![None; self.insts.len()];
        let mut pending = Vec::<RawRead>::with_capacity(4);
        let mut width = 0;
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Some(read) = self.raw_read(i) {
                    if pending.first().is_some_and(|first| {
                        first.func != read.func
                            || first.handle != read.handle
                            || first.align != read.align
                            || first.terms != read.terms
                            || first.offset.checked_add(4 * width) != Some(read.offset)
                            || read.width + width > 4
                    }) || unmergeable[i as usize]
                    {
                        self.widen_raw_reads(&mut pending, &mut lanes);
                        width = 0;
                    }
                    if !unmergeable[i as usize] {
                        width += read.width;
                        pending.push(read);
                        if width == 4 {
                            self.widen_raw_reads(&mut pending, &mut lanes);
                            width = 0;
                        }
                    }
                } else if self.class(&effects, i) == Effect::Writes {
                    // Even an SRV may alias a writable view. Stop at writes
                    // and barriers without needing an alias analysis.
                    self.widen_raw_reads(&mut pending, &mut lanes);
                    width = 0;
                }
            }
            self.widen_raw_reads(&mut pending, &mut lanes);
            width = 0;
        }
        if lanes.iter().all(Option::is_none) {
            return;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| lanes[i as usize].is_none());
            for &i in &blk.body {
                if let Op::Extract(V::Inst(r), lane) = &mut self.insts[i as usize].op
                    && let Some((first, component)) = lanes[*r as usize]
                {
                    *r = first;
                    *lane += component;
                }
            }
        }
    }

    fn widen_raw_reads(&mut self, pending: &mut Vec<RawRead>, lanes: &mut [Option<(u32, u32)>]) {
        if let [first, later @ ..] = pending.as_slice()
            && !later.is_empty()
        {
            let mut width = first.width;
            for read in later {
                lanes[read.inst as usize] = Some((first.inst, width));
                width += read.width;
            }
            let mask = self.i8((1 << width) - 1);
            let Op::Call(_, args) = &mut self.insts[first.inst as usize].op else {
                unreachable!()
            };
            args[4] = mask;
        }
        pending.clear();
    }

    /// Per instruction: how the handles `createHandleFromHeap` makes with it as their index
    /// take it (`1` = uniform, `2` = non-uniform, `3` = both, `0` = none).
    ///
    /// Keeps a `getDimensions` non-uniform handle's index separate from a uniform load handle's
    /// index in [`Self::merge`] so AMD's `amdxc64` does not crash (`+0x861b9f`, read `0x8`,
    /// LarpCity `#1723`).
    fn heap_index_kinds(&self) -> Vec<u8> {
        const UNIFORM_INDEX: u8 = 1;
        const NON_UNIFORM_INDEX: u8 = 2;
        let mut kinds = vec![0u8; self.insts.len()];
        for blk in &self.blocks {
            for &id in &blk.body {
                let Some(inst) = self.insts.get(id as usize) else { continue };
                let Op::Call(f, args) = &inst.op else { continue };
                let Some(func) = self.funcs.get(*f as usize) else { continue };
                if !func.name.starts_with("dx.op.createHandleFromHeap") {
                    continue;
                }
                let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) else {
                    continue;
                };
                if let Some(slot) = kinds.get_mut(index as usize) {
                    *slot |= match self.int_k(flag) {
                        Some((_, 0)) => UNIFORM_INDEX,
                        _ => NON_UNIFORM_INDEX,
                    };
                }
            }
        }
        kinds
    }

    /// One walk over the dominator tree (`tree`, made here when the caller has none).
    /// Returns whether anything changed.
    fn merge(&mut self, passes: u32, cfg: OptConfig, tree: &mut Option<Tree>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut index_kinds = self.heap_index_kinds();
        let kinds_apart = |kinds: &[u8], i: u32, first: V| {
            let V::Inst(f) = first else { return false };
            let (Some(&a), Some(&b)) = (kinds.get(i as usize), kinds.get(f as usize)) else {
                return false;
            };
            a != 0 && b != 0 && a | b != a && a | b != b
        };
        let effects = self.effects();
        let tree = &*tree.get_or_insert_with(|| self.dominator_tree());
        let immutable_reads = passes & (FIXED | IDIOMS) != 0 && !self.stores_to_buffers();
        let fixed_funcs = (passes & (FIXED | IDIOMS) != 0).then(|| self.fixed_funcs());
        let fixed = (passes & FIXED != 0).then_some(immutable_reads);
        let regions = (cfg.dom_loads && passes & DOM_LOADS != 0)
            .then(|| self.memory_regions(&tree, &effects));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut uniform = (passes & IDIOMS != 0).then(|| vec![false; self.insts.len()]);
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            // Keep one-value join folding within matching heap-index kinds
                            // (`56-mothercore` `e8e74ad`, prevents `amdxc64` crash).
                            if kinds_apart(&index_kinds, p, v) {
                                continue;
                            }
                            let pk = index_kinds[p as usize];
                            if let V::Inst(i) = v
                                && let Some(dst) = index_kinds.get_mut(i as usize)
                            {
                                *dst |= pk;
                            }
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        let mut known_dom_loads: FxHashMap<Key, V> = FxHashMap::default();
        let mut dom_loads_undo: Vec<Key> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut local_known = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        // (the keys of `joins` taken back for the next block's: it is only looked up in)
        let mut key: Vec<(usize, V)> = Vec::new();
        let mut spare_keys: Vec<Vec<(usize, V)>> = Vec::new();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, dom_mark, bits_mark, cmp_mark, or_mark, upper_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for k in dom_loads_undo.drain(dom_mark..) {
                        known_dom_loads.remove(&k);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    for pair in facts.or_pairs_undo.drain(or_mark..) {
                        facts.or_pairs.remove(&pair);
                    }
                    for (var, prev) in facts.upper_undo.drain(upper_mark..).rev() {
                        match prev {
                            Some(old) => {
                                facts.upper.insert(var, old);
                            }
                            None => {
                                facts.upper.remove(&var);
                            }
                        }
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let dom_mark = dom_loads_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let or_mark = facts.or_pairs_undo.len();
            let upper_mark = facts.upper_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, 32);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            local_known.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                spare_keys.extend(joins.drain().map(|(k, _)| k));
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    key.clear();
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) if !kinds_apart(&index_kinds, p, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        Some(_) => {}
                        None => {
                            let next = spare_keys.pop().unwrap_or_default();
                            joins.insert(std::mem::replace(&mut key, next), V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &facts, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FACTS != 0
                    && let Some(v) = self.fold_with_facts(&facts, i, yes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & INT_RANGE != 0
                    && let Some(v) = self.simplify_integer(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if let Some(uniform) = &mut uniform {
                    if let Some(v) = self.fold_idiom(i, uniform, &mut changed) {
                        repl[i as usize] = Some(v);
                        changed = true;
                        continue;
                    }
                    let ff = fixed_funcs.as_ref().expect("fixed_funcs built for IDIOMS");
                    uniform[i as usize] = self.uniform_inst(i, uniform, immutable_reads, ff);
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => {
                        (passes & REUSE != 0) || (fixed.is_some() && self.is_host_table_read(i))
                    }
                    Effect::Reads => fixed.is_some_and(|every| {
                        let ff = fixed_funcs.as_ref().expect("fixed_funcs built for FIXED");
                        self.fixed_read(i, every, ff)
                    }),
                    _ => false,
                };
                if unchanging {
                    let ctx = KeyCtx {
                        insts: &self.insts,
                        types: &self.types,
                        funcs: &self.funcs,
                        consts: &self.consts,
                        fast_fp: self.fast_fp,
                    };
                    let keep_local = match cfg.cse {
                        CseScope::AllCrossBlock => false,
                        CseScope::NoFixedCrossBlock => {
                            class == Effect::Reads || self.is_host_table_or_extract(i)
                        }
                        CseScope::LocalPressureOps => {
                            class == Effect::Reads || self.is_pressure_local_op(i)
                        }
                        CseScope::AllBlockLocal => true,
                    };
                    if keep_local {
                        if let Lookup::Hit(first) = local_known.get_or_insert(&ctx, i)
                            && !kinds_apart(&index_kinds, i, first)
                        {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                    } else {
                        match known.get_or_insert(&ctx, i) {
                            Lookup::Hit(first) if !kinds_apart(&index_kinds, i, first) => {
                                if let V::Inst(f) = first {
                                    index_kinds[f as usize] |= index_kinds[i as usize];
                                }
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            Lookup::Hit(_) => {}
                            Lookup::Inserted(hash) => known_undo.push((hash, i)),
                            Lookup::Unkeyable => {}
                        }
                    }
                } else if regions.is_some()
                    && class == Effect::Reads
                    && let Some(key) = self.raw_srv_key(i, region).or_else(|| {
                        if self.is_explicit_resource_read(i)
                            && let Op::Call(f, args) = &self.insts[i as usize].op
                        {
                            Some(Key::MemRead(region, *f, args.clone()))
                        } else {
                            None
                        }
                    })
                {
                    if let Some(&first) = known_dom_loads.get(&key) {
                        if !kinds_apart(&index_kinds, i, first) {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                    } else {
                        known_dom_loads.insert(key.clone(), V::Inst(i));
                        dom_loads_undo.push(key);
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                    let ctx = KeyCtx {
                        insts: &self.insts,
                        types: &self.types,
                        funcs: &self.funcs,
                        consts: &self.consts,
                        fast_fp: self.fast_fp,
                    };
                    if let Lookup::Hit(first) = read.get_or_insert(&ctx, i)
                        && !kinds_apart(&index_kinds, i, first)
                    {
                        if let V::Inst(f) = first {
                            index_kinds[f as usize] |= index_kinds[i as usize];
                        }
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(
                known_mark,
                dom_mark,
                bits_mark,
                cmp_mark,
                or_mark,
                upper_mark,
            ));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        self.rewrite_values(&repl);
        true
    }

    /// Idempotent `dx.op.discard` dedup within a single pixel-shader block (`01-vodka` `b487da3`, W11D-9b).
    fn dedup_discards(&mut self) -> bool {
        let Some(discard) = self.funcs.iter().position(|f| f.name == "dx.op.discard") else {
            return false;
        };
        let mut changed = false;
        let mut seen = Vec::new();
        for b in 0..self.blocks.len() {
            seen.clear();
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let before = body.len();
            body.retain(|&id| {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    return true;
                };
                if *f as usize != discard || args.len() != 2 {
                    return true;
                }
                let cond = args[1];
                if self.int_k(cond) == Some((1, 0)) || seen.contains(&cond) {
                    return false;
                }
                if matches!(cond, V::Inst(_)) {
                    seen.push(cond);
                }
                true
            });
            changed |= body.len() != before;
            self.blocks[b].body = body;
        }
        changed
    }

    fn low_half_input(&self, word: V) -> V {
        let word = self.and_mask(word, 0xffff).unwrap_or(word);
        if let Some(&Op::Bin(Bin::Or, left, right)) = self.op_of(word) {
            for (low, high) in [(left, right), (right, left)] {
                if self.low_bits_zero(high, 16, 4) {
                    return self.and_mask(low, 0xffff).unwrap_or(low);
                }
            }
        }
        word
    }

    /// Strips dead high-half packing feeding `dx.op.legacyF16ToF32` when `LARP_F16_EXPAND=1`
    /// (`20-tequila` `960efe5`, W11D-9a).
    fn trim_packed_half_inputs(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let len = self.blocks[b].body.len();
            for k in 0..len {
                let id = self.blocks[b].body[k];
                if let Some(bits) = self.unary_arg(V::Inst(id), "dx.op.legacyF16ToF32", 131) {
                    let low = self.low_half_input(bits);
                    if low != bits
                        && let Op::Call(_, args) = &mut self.insts[id as usize].op
                    {
                        args[1] = low;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    pub(super) fn rewrite_values(&mut self, repl: &[Option<V>]) {
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// A block reached solely by an unconditional branch can continue in
    /// its predecessor. Calls stay in order and every outgoing phi still
    /// gets the same value on the renamed edge.
    fn merge_linear_blocks(&mut self) {
        if self.blocks.len() < 2 {
            return;
        }
        let reached = self.reached();
        let mut incoming_edges = vec![0; self.blocks.len()];
        for block in &self.blocks {
            for &to in successors(block.term).iter() {
                incoming_edges[to] += 1;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                if to == 0 || to == b || incoming_edges[to] != 1 {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for i in next.phis {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        unreachable!()
                    };
                    let &[(value, from)] = incoming.as_slice() else {
                        unreachable!("one incoming edge")
                    };
                    debug_assert_eq!(from, b);
                    repl[i as usize] = Some(value);
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                for &succ in successors(next.term).iter() {
                    for &i in &self.blocks[succ].phis {
                        let Op::Phi(incoming) = &mut self.insts[i as usize].op else {
                            unreachable!()
                        };
                        for (_, from) in incoming {
                            if *from == to {
                                *from = b;
                            }
                        }
                    }
                }
            }
        }
        if repl.iter().any(Option::is_some) {
            self.rewrite_values(&repl);
        }
    }

    /// Whether instruction `i` must stay whatever reads it.
    pub(super) fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    pub(super) fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad` calls in
    /// the same block and memory region (up to 4 dwords, `mask = 1/3/7`) into a
    /// single wide load placed at the earliest load in the run.
    pub(super) fn coalesce_raw_loads(&mut self) -> bool {
        let mut repl_extract: FxHashMap<(u32, u32), (V, u32)> = FxHashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            terms: Vec<V>,
            shift: Option<V>,
            clamped_2gb: bool,
            off: u32,
            width: u32,
            addr: V,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<(usize, V, Vec<V>, Option<V>, bool, u32), Vec<Candidate>> =
                BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id) == Effect::Writes {
                    region_id += 1;
                    continue;
                }
                let Some((f, args, _)) = self.raw_srv_load(id) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                let align_ok = if opt_ldg128_ext() {
                    matches!(self.int_k(*align_v), Some((32, 4 | 8)))
                } else {
                    self.int_k(*align_v) == Some((32, 4))
                };
                if !align_ok {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((terms, shift, off, clamped_2gb)) = self.raw_load_terms_offset(*index)
                else {
                    continue;
                };
                if !terms.is_empty() && off >= 0x1000_0000 {
                    continue;
                }
                by_key
                    .entry((region_id, *handle, terms.clone(), shift, clamped_2gb, f))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        terms,
                        shift,
                        clamped_2gb,
                        off,
                        width,
                        addr: *index,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for (_, mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let mut run = vec![cands[i].clone()];
                    let mut cur_end = run_start.saturating_add(4 * cands[i].width);
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && cands[j].off >= cur_end
                            && cands[j].off <= cur_end + 4
                            && new_end - run_start <= 16
                        {
                            cur_end = new_end;
                            run.push(cands[j].clone());
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    let can_merge = if run.len() < 2 {
                        false
                    } else if run[0].clamped_2gb {
                        // Only a peeled 2 GiB clamp (`UMin(addr, 0x7FFF_FFC0)`) can saturate and
                        // diverge between scalar and vector loads (matching `d2.rs` `if first.clamped`).
                        // Unclamped shifted loads (`LARP_BUFFER_BOUND_CLAMP=0` on native Windows) peel
                        // only `UMax(off, off + shift)`, where `shift < 2 GiB` ensures any `u32` wrap
                        // is >2 GiB OOB on both scalar and vector D3D12 `ByteAddressBuffer` loads.
                        let span = 4 * (total_dwords - 1);
                        let shift_max = match run[0].shift {
                            None => Some(0u64),
                            Some(s) if self.is_slot_shifts_val(s) => Some(12),
                            Some(s) => self.u32_max_bound(s, 8).map(u64::from),
                        };
                        let terms_max = run[0].terms.iter().try_fold(0u64, |acc, &t| {
                            acc.checked_add(u64::from(self.u32_max_bound(t, 8)?))
                        });
                        match (terms_max, shift_max) {
                            (Some(tm), Some(sm)) => {
                                run_start.is_multiple_of(4)
                                    && tm.saturating_add(u64::from(run_start))
                                        .saturating_add(u64::from(span))
                                        .saturating_add(sm)
                                        <= RAW_RUN_LIMIT
                            }
                            _ => false,
                        }
                    } else {
                        true
                    };
                    i = if can_merge { j } else { i + 1 };
                    if !can_merge {
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = &run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    if !min_cand
                        .terms
                        .iter()
                        .all(|&t| is_before(t, b, first_pos))
                        || min_cand
                            .shift
                            .is_some_and(|sh| !is_before(sh, b, first_pos))
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if !min_cand.terms.is_empty() || min_cand.shift.is_some() {
                        let mut acc = if !min_cand.terms.is_empty() {
                            let mut a = min_cand.terms[0];
                            for &t in &min_cand.terms[1..] {
                                let add_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Add, a, t),
                                });
                                insertions.push((first_pos, add_id));
                                a = V::Inst(add_id);
                            }
                            if min_cand.off != 0 {
                                let off_c = self.i32(min_cand.off);
                                let add_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Add, a, off_c),
                                });
                                insertions.push((first_pos, add_id));
                                a = V::Inst(add_id);
                            }
                            a
                        } else {
                            self.i32(min_cand.off)
                        };
                        if let Some(shift_v) = min_cand.shift {
                            let biased_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, acc, shift_v),
                            });
                            insertions.push((first_pos, biased_id));
                            let biased = V::Inst(biased_id);
                            let sig = self.func_ty(i32_ty, vec![i32_ty; 3]);
                            let V::Func(bin_f) = self.function(
                                "dx.op.binary.i32",
                                sig,
                                Some(Attr::ReadNone),
                                false,
                            ) else {
                                unreachable!()
                            };
                            let k39 = self.i32(39);
                            let umax_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Call(bin_f, vec![k39, acc, biased]),
                            });
                            insertions.push((first_pos, umax_id));
                            acc = V::Inst(umax_id);
                        }
                        if min_cand.clamped_2gb {
                            let sig = self.func_ty(i32_ty, vec![i32_ty; 3]);
                            let V::Func(bin_f) = self.function(
                                "dx.op.binary.i32",
                                sig,
                                Some(Attr::ReadNone),
                                false,
                            ) else {
                                unreachable!()
                            };
                            let k40 = self.i32(40);
                            let k_limit = self.i32(0x7fff_ffc0);
                            let umin_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Call(bin_f, vec![k40, acc, k_limit]),
                            });
                            insertions.push((first_pos, umin_id));
                            acc = V::Inst(umin_id);
                        }
                        acc
                    } else {
                        continue;
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        if opt_ldg128_ext() {
            any_changed |= self.promote_raw_buffer_alignments();
        }
        any_changed
    }

    /// Promotes `rawBufferLoad`/`rawBufferStore` alignment `4|8 -> 8|16` when
    /// `low_zero_bits(addr)` proves offset alignment (`48-amer` `77c3047`, W11D-8).
    /// Root SRVs are excluded unless `LARP_OPT_LDG128_ROOT_SRV=1` is also set.
    fn promote_raw_buffer_alignments(&mut self) -> bool {
        let mut raw_load_fn = vec![false; self.funcs.len()];
        let mut raw_store_fn = vec![false; self.funcs.len()];
        let mut annotate_fn = None;
        let mut heap_handle_fn = None;
        let mut binding_handle_fn = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            match f.name.as_str() {
                s if s.starts_with("dx.op.rawBufferLoad.") => raw_load_fn[idx] = true,
                s if s.starts_with("dx.op.rawBufferStore.") => raw_store_fn[idx] = true,
                "dx.op.annotateHandle" => annotate_fn = Some(idx as u32),
                "dx.op.createHandleFromHeap" => heap_handle_fn = Some(idx as u32),
                "dx.op.createHandleFromBinding" => binding_handle_fn = Some(idx as u32),
                _ => {}
            }
        }
        let Some(annotate_f) = annotate_fn else {
            return false;
        };
        let allow_root_srv = opt_ldg128_root_srv();
        let classify_raw_handle = |m: &Self, h: V| -> (bool, bool, bool) {
            let V::Inst(hi) = h else {
                return (false, false, false);
            };
            let Op::Call(af, a) = &m.insts[hi as usize].op else {
                return (false, false, false);
            };
            if *af != annotate_f {
                return (false, false, false);
            }
            let Some(&V::Const(props)) = a.get(2) else {
                return (false, false, false);
            };
            let Const::Aggregate(words) = &m.consts[props as usize].1 else {
                return (false, false, false);
            };
            let Some(kind_w) = words.first().and_then(|&w| m.int_k(V::Const(w))) else {
                return (false, false, false);
            };
            // DXIL ResourceKind::RawBuffer == 11 (low byte).
            if (kind_w.1 & 0xFF) != 11 {
                return (false, false, false);
            }
            let Some(&V::Inst(src)) = a.get(1) else {
                return (false, false, false);
            };
            let Op::Call(sf, sargs) = &m.insts[src as usize].op else {
                return (false, false, false);
            };
            if heap_handle_fn == Some(*sf) {
                return (true, false, false);
            }
            if binding_handle_fn == Some(*sf)
                && let Some(V::Const(bind)) = sargs.get(1)
                && let Const::Aggregate(fields) = &m.consts[*bind as usize].1
                && let [lower, upper, space, rkind] = fields.as_slice()
                && let Some((32, slot)) = m.int_k(V::Const(*lower))
                && m.int_k(V::Const(*upper)) == Some((32, slot))
                && m.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
                && m.int_k(V::Const(*rkind)) == Some((8, 0))
            {
                if u8::try_from(slot) == Ok(SLOT_MEMORY) {
                    return (false, false, true);
                }
                if allow_root_srv {
                    return (false, true, false);
                }
            }
            (false, false, false)
        };

        let mut promote: Vec<(u32, usize, u32)> = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if raw_load_fn[*f as usize]
                    && let [_, handle, addr, elem_off, mask_v, align_v] = args.as_slice()
                    && matches!(
                        elem_off,
                        V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                    )
                    && let Some((32, cur_align @ (4 | 8))) = self.int_k(*align_v)
                    && let Some((8, mask_bits @ (3 | 15))) = self.int_k(*mask_v)
                {
                    let (is_heap_raw, is_root_srv, is_mem_table) =
                        classify_raw_handle(self, *handle);
                    if !is_heap_raw && !is_root_srv && !is_mem_table {
                        continue;
                    }
                    let lzb = self.low_zero_bits(*addr);
                    let target = if (is_heap_raw || is_root_srv) && mask_bits == 15 && lzb >= 4 {
                        16
                    } else if mask_bits == 3 && lzb >= 3 {
                        8
                    } else {
                        0
                    };
                    if target > cur_align as u32 {
                        promote.push((id, 5, target));
                    }
                } else if raw_store_fn[*f as usize]
                    && let [_, handle, addr, elem_off, _, _, _, _, mask_v, align_v] =
                        args.as_slice()
                    && matches!(
                        elem_off,
                        V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                    )
                    && let Some((32, cur_align @ (4 | 8))) = self.int_k(*align_v)
                    && let Some((8, mask_bits @ (3 | 15))) = self.int_k(*mask_v)
                {
                    let (is_heap_raw, _, _) = classify_raw_handle(self, *handle);
                    if !is_heap_raw {
                        continue;
                    }
                    let lzb = self.low_zero_bits(*addr);
                    let target = if mask_bits == 15 && lzb >= 4 {
                        16
                    } else if mask_bits == 3 && lzb >= 3 {
                        8
                    } else {
                        0
                    };
                    if target > cur_align as u32 {
                        promote.push((id, 9, target));
                    }
                }
            }
        }
        if promote.is_empty() {
            return false;
        }
        let k8 = self.i32(8);
        let k16 = self.i32(16);
        for (id, arg_idx, target) in promote {
            if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                args[arg_idx] = if target == 16 { k16 } else { k8 };
            }
        }
        true
    }

    /// Peels `shifted()` wrapping guards (`UMax(off, off + shift)` or
    /// `Select(IULT(off + shift, shift), off, off + shift)`) around raw SRV load
    /// addresses so `coalesce_raw_loads` widens shifted raw SRV loads (`G4`, OceanDrive + BC).
    fn peel_shifted_srv_addr(&self, v: V) -> (V, Option<V>) {
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.binary.i32"
                        && args.len() == 3
                        && self.int_k(args[0]) == Some((32, 39)) =>
                {
                    let (x, y) = (args[1], args[2]);
                    for (off_v, biased_v) in [(x, y), (y, x)] {
                        if let V::Inst(b_id) = biased_v
                            && let Op::Bin(Bin::Add, add_a, add_b) = self.insts[b_id as usize].op
                        {
                            if add_a == off_v {
                                return (off_v, Some(add_b));
                            }
                            if add_b == off_v {
                                return (off_v, Some(add_a));
                            }
                        }
                    }
                }
                Op::Select(V::Inst(cond_id), off_v, biased_v) => {
                    let (off_v, biased_v) = (*off_v, *biased_v);
                    if let Op::Cmp(pred::IULT, cmp_lhs, cmp_rhs) =
                        self.insts[*cond_id as usize].op
                        && cmp_lhs == biased_v
                        && let V::Inst(b_id) = biased_v
                        && let Op::Bin(Bin::Add, add_a, add_b) = self.insts[b_id as usize].op
                        && ((add_a == off_v && add_b == cmp_rhs)
                            || (add_b == off_v && add_a == cmp_rhs))
                    {
                        return (off_v, Some(cmp_rhs));
                    }
                }
                _ => {}
            }
        }
        (v, None)
    }

    fn raw_load_terms_offset(&self, v: V) -> Option<(Vec<V>, Option<V>, u32, bool)> {
        let peel = |inner: V, shift: Option<V>, clamped_2gb: bool| {
            let mut terms = Vec::new();
            let mut offset = 0u32;
            self.split_byte_address(inner, 6, &mut terms, &mut offset);
            if terms.len() == 1 && terms[0] == inner && offset == 0 {
                let (base, off) = self.raw_addr_base_offset(inner)?;
                let t = base.into_iter().collect();
                return Some((t, shift, off, clamped_2gb));
            }
            terms.sort_unstable();
            Some((terms, shift, offset, clamped_2gb))
        };
        // Peel the top-level 2 GiB Blackwell raw-buffer OOB clamp (`0x7fff_ffc0`,
        // 64 KiB past `CONSTANTS_REACH = 0x7fff_0000`) plus any shifted-SRV guard.
        if let Some(op) = self.op_of(v)
            && let Some((inner, limit)) = self.umin_limit(op)
            && limit >= 0x7fff_ffc0
        {
            let (inner, shift) = self.peel_shifted_srv_addr(inner);
            return peel(inner, shift, true);
        }
        let (inner, shift) = self.peel_shifted_srv_addr(v);
        peel(inner, shift, false)
    }

    pub(super) fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32));
        }
        if let V::Inst(id) = v {
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(*b) {
                        return Some((Some(*a), k as u32));
                    }
                    if let Some((32, k)) = self.int_k(*a) {
                        return Some((Some(*b), k as u32));
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (base, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        return Some((Some(v), 0));
                    };
                    if k == 0 || self.low_zero_bits(base) >= (32 - k.leading_zeros()) {
                        return Some((Some(base), k));
                    }
                }
                _ => {}
            }
        }
        Some((Some(v), 0))
    }

    /// Collapses nested `select` chains and factors common outer `select`/`and`/`or`
    /// operations out of `select` arms so duplicated per-lane guard trees shrink
    /// exponentially and expose CSE opportunities in `merge()`.
    fn simplify_select_trees(&mut self) -> bool {
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut round_changed = false;
            let num_blocks = self.blocks.len();
            for b in 0..num_blocks {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, c, c2),
                            });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. Factor identical outer select/and/or out of both arms when at least
                        //    one arm is single-use (net instruction count <= 0 and exposes CSE):
                        //    `select(c, op(k, a), op(k, b))` -> `op(k, select(c, a, b))`
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (
                                self.insts[ti as usize].op.clone(),
                                self.insts[fi as usize].op.clone(),
                            ) {
                                (Op::Select(d1, a1, b1), Op::Select(d2, a2, b2)) if d1 == d2 => {
                                    if a1 == a2 {
                                        Some((Op::Select(c, b1, b2), true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((Op::Select(c, a1, a2), false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((inner_op, shared_true, d1, k)) = factored {
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst { ty, op: inner_op });
                                uses.push(1);
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op = if shared_true {
                                    Op::Select(d1, k, V::Inst(s_id))
                                } else {
                                    Op::Select(d1, V::Inst(s_id), k)
                                };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (Op::Bin(bop1, a1, b1), Op::Bin(bop2, a2, b2)) = (
                                    self.insts[ti as usize].op.clone(),
                                    self.insts[fi as usize].op.clone(),
                                )
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(c, o1, o2),
                                    });
                                    uses.push(1);
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op = Op::Bin(bop1, k, V::Inst(s_id));
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Contracts single-use, same-block `fmul` + `fadd` (and `fmul` + `fsub` with
    /// a finite constant) into `dx.op.tertiary.f32(FMad)` ONLY for instructions
    /// outside [`Module::strict_fp_insts`], preserving 100% bit-exact `SV_Position`
    /// and `SV_Depth` invariance.
    fn contract_non_strict_fmad(&mut self) {
        let strict_fp = self.strict_fp_insts();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let mut fmad_decl: Option<(u32, V)> = None;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                if strict_fp[i as usize]
                    || !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                {
                    continue;
                }
                let fmad_operands = match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b_op) => {
                        let single_mul = |v: V| -> Option<(V, V)> {
                            let V::Inst(mi) = v else { return None };
                            if uses[mi as usize] != 1
                                || def_block[mi as usize] != b
                                || strict_fp[mi as usize]
                            {
                                return None;
                            }
                            match self.insts[mi as usize].op {
                                Op::Bin(Bin::Mul, x, y) => Some((x, y)),
                                _ => None,
                            }
                        };
                        if let Some((x, y)) = single_mul(a) {
                            Some((x, y, b_op))
                        } else if let Some((x, y)) = single_mul(b_op) {
                            Some((x, y, a))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Sub, a, b_op) => {
                        let single_mul = |v: V| -> Option<(V, V)> {
                            let V::Inst(mi) = v else { return None };
                            if uses[mi as usize] != 1
                                || def_block[mi as usize] != b
                                || strict_fp[mi as usize]
                            {
                                return None;
                            }
                            match self.insts[mi as usize].op {
                                Op::Bin(Bin::Mul, x, y) => Some((x, y)),
                                _ => None,
                            }
                        };
                        if let Some((x, y)) = single_mul(a)
                            && let Some(kb) = self.f32_value(b_op).filter(|v| v.is_finite())
                        {
                            Some((x, y, self.f32((-kb).to_bits())))
                        } else if let Some((x, y)) = single_mul(b_op) {
                            if let Some(kx) = self.f32_value(x).filter(|v| v.is_finite()) {
                                Some((self.f32((-kx).to_bits()), y, a))
                            } else if let Some(ky) = self.f32_value(y).filter(|v| v.is_finite()) {
                                Some((x, self.f32((-ky).to_bits()), a))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((x, y, z)) = fmad_operands {
                    let (fmad_fn, k46) = *fmad_decl.get_or_insert_with(|| {
                        let f32t = self.float();
                        let i32t = self.int(32);
                        let sig = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                        let V::Func(f) =
                            self.function("dx.op.tertiary.f32", sig, Some(Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        (f, self.i32(46))
                    });
                    self.insts[i as usize].op = Op::Call(fmad_fn, vec![k46, x, y, z]);
                }
            }
        }
    }

    /// Trims unused trailing components from wide
    /// `dx.op.rawBufferLoad.{f32,i32}` calls (`mask` in `{3, 7, 15}`), reducing
    /// VGPR return-tuple pressure and L1 memory bandwidth.
    ///
    /// Unused leading components stay: a load is never moved forward to its
    /// first used component. `LuminanceMinMaxDownsampleInitCS`
    /// (`5e436c09d90ed218`) reads its luminance floor as the third float of a
    /// three-float load at +64 of its constants; read as one float at +72 the
    /// floor came back wrong on RTX 50 cards (drivers 610.x), and the
    /// auto-exposure ran away to white in 21:9 cutscenes, where the black
    /// bars leave the floor as the only lower bound (vodka PR #142 by @nuntax).
    fn narrow_raw_loads(&mut self) {
        let reached = self.reached();
        // Bitmask of extracted lanes 0..=3; `0xFF` means a non-extract or status (lane 4) use.
        let mut used_lanes = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used_lanes[src as usize] != 0xFF {
                            used_lanes[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used_lanes[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_lanes[src as usize] = 0xFF;
            }
        }
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let lanes = used_lanes[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let Some((_, _, orig_w)) = self.raw_read_args(V::Inst(id)) else {
                    continue;
                };
                let max_lane = 31 - u32::from(lanes).leading_zeros();
                if max_lane + 1 < orig_w {
                    let new_mask = self.i8(((1u32 << (max_lane + 1)) - 1) as u8);
                    if let Op::Call(_, ref mut mut_args) = self.insts[id as usize].op {
                        mut_args[4] = new_mask;
                    }
                }
            }
        }
    }

    fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
        dominates(idom, a, b)
    }

    /// Folds small two-arm diamonds whose body contains only pure scalar/select/handle
    /// ops into branchless `select`s, eliminating CFG overhead and unlocking CSE/LICM
    /// (`G4`, OceanDrive).
    fn fold_simple_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; self.blocks.len()];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl = vec![None; self.insts.len()];
            let mut changed = false;

            for entry in 0..self.blocks.len() {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let is_arm = |b: usize, m: usize, incoming: &[usize], touched: &[bool]| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };

                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                if m == 0
                    || m == entry
                    || touched[m]
                    || !is_arm(t, m, &incoming_edges, &touched)
                    || !is_arm(f, m, &incoming_edges, &touched)
                {
                    continue;
                }

                let pure_inst = |i: u32| match &self.insts[i as usize].op {
                    Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Gep(..) => {
                        true
                    }
                    Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
                    Op::Call(func_id, args) => {
                        let func = &self.funcs[*func_id as usize];
                        if func.attr != Some(Attr::ReadNone) {
                            return false;
                        }
                        let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                        if short.starts_with("deriv") {
                            return false;
                        }
                        func.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    }
                    _ => false,
                };
                let tb = &self.blocks[t].body;
                let fb = &self.blocks[f].body;
                if tb.len() + fb.len() > 6
                    || !tb.iter().all(|&i| pure_inst(i))
                    || !fb.iter().all(|&i| pure_inst(i))
                {
                    continue;
                }

                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming
                        .iter()
                        .rfind(|&&(_, from)| from == t)
                        .map(|&(v, _)| v);
                    let vf = incoming
                        .iter()
                        .rfind(|&&(_, from)| from == f)
                        .map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(
                        self.types[ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double
                    );
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }

                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;

                let mut remaining_phis = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf {
                        vt
                    } else {
                        self.select(entry, cond, vt, vf)
                    };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!()
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining_phis.push(p);
                    }
                }
                self.blocks[m].phis = remaining_phis;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }

            if !changed {
                break;
            }
            any_changed = true;
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                self.rewrite_values(&repl);
            }
        }
        any_changed
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// Upper bound and guaranteed trailing zero bits of a byte offset
    /// before the ordinary folding pass (`03-gimzzy 99e4ec61`, GPL-3.0).
    fn smem_range(&self, v: V, depth: u32) -> (u32, u32) {
        const UNKNOWN: (u32, u32) = (u32::MAX, 0);
        let literal = |v| match self.int_k(v) {
            Some((32, n)) => Some(n as u32),
            _ => None,
        };
        if let Some(n) = literal(v) {
            return (n, n.trailing_zeros());
        }
        let V::Inst(i) = v else { return UNKNOWN };
        let inst = &self.insts[i as usize];
        if depth == 0 || self.int_bits(inst.ty) != Some(32) {
            return UNKNOWN;
        }
        let sub = |x| self.smem_range(x, depth - 1);
        match inst.op {
            Op::Bin(op @ (Bin::Add | Bin::Mul | Bin::And), a, b) => {
                let (x, tx) = sub(a);
                let (y, ty) = sub(b);
                match op {
                    Bin::Add => (x.saturating_add(y), tx.min(ty)),
                    Bin::Mul => (x.saturating_mul(y), (tx + ty).min(32)),
                    _ => (x.min(y), tx.max(ty)),
                }
            }
            Op::Bin(op @ (Bin::LShr | Bin::Shl), a, b) => {
                let amount = literal(b).or_else(|| {
                    let V::Inst(i) = b else { return None };
                    let Op::Bin(Bin::And, x, y) = self.insts[i as usize].op else {
                        return None;
                    };
                    Some(literal(x)? & literal(y)?)
                });
                let Some(k @ 0..=31) = amount else {
                    return UNKNOWN;
                };
                let (x, tx) = sub(a);
                if op == Bin::LShr {
                    (x >> k, tx.saturating_sub(k))
                } else {
                    (x.saturating_mul(1u32 << k), (tx + k).min(32))
                }
            }
            Op::Select(_, a, b) => {
                let (x, tx) = sub(a);
                let (y, ty) = sub(b);
                (x.max(y), tx.min(ty))
            }
            _ => UNKNOWN,
        }
    }

    /// Dword-aligned and below 1 GiB (`03-gimzzy 99e4ec61`): even +60 bytes
    /// (x16) and `CONSTANTS_REACH` fit in `u32` without wrapping.
    pub(crate) fn small_smem_offset(&self, addr: V) -> bool {
        let (max, zeros) = self.smem_range(addr, 6);
        max < (1 << 30) && zeros >= 2
    }

    fn load_base_global(&self, mut p: V) -> Option<u32> {
        for _ in 0..8 {
            match p {
                V::Global(g) => return Some(g),
                V::Inst(id) => match self.insts[id as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    /// Marks every non-constant global that any reachable `Store`, `AtomicRmw`,
    /// or `CmpXchg` in the module can write (`37-legend a10eac1`, GPL-3.0).
    fn written_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut written = vec![false; self.globals.len()];
        if self.globals.is_empty() {
            return written;
        }
        for &b in order {
            for &id in &self.blocks[b].body {
                let ptr = match self.insts[id as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => Some(p),
                    _ => None,
                };
                if let Some(p) = ptr {
                    if let Some(g) = self.load_base_global(p) {
                        written[g as usize] = true;
                    } else {
                        for (gi, glob) in self.globals.iter().enumerate() {
                            if glob.init.is_none() {
                                written[gi] = true;
                            }
                        }
                        return written;
                    }
                }
            }
        }
        written
    }

    /// Transitive liveness over reachable blocks (`37-legend a10eac1`) so LICM
    /// never synthesizes a preheader or spends live-in budget on dead chains.
    fn licm_live_insts(&self, effects: &[Effect], order: &[usize]) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for &b in order {
            let blk = &self.blocks[b];
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                mark(&mut live, &mut work, v);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v);
            });
        }
        live
    }

    fn is_free_for_vgpr_budget(&self, idx: u32) -> bool {
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::Bitcast, _) => true,
            Op::Call(f, _) => matches!(
                self.funcs[*f as usize].name.as_str(),
                "dx.op.createHandleFromBinding"
                    | "dx.op.createHandle"
                    | "dx.op.annotateHandle"
                    | "dx.op.createHandleFromHeap"
            ),
            _ => false,
        }
    }

    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs; `G4` OceanDrive + `37-legend a10eac1` const-global loads).
    fn is_hoistable_pure(
        &self,
        effects: &[Effect],
        idx: u32,
        in_header: bool,
        stores_buf: bool,
        stores_tex: bool,
        written_globals: &[bool],
    ) -> bool {
        let class = self.class(effects, idx);
        if class == Effect::Reads {
            if !in_header {
                return false;
            }
            if let Op::Load(p) = self.insts[idx as usize].op {
                return self.load_base_global(p).is_some_and(|g| {
                    self.globals[g as usize].init.is_some() || !written_globals[g as usize]
                });
            }
            if !stores_buf && self.raw_srv_load(idx).is_some() {
                return true;
            }
            if let Op::Call(f, args) = &self.insts[idx as usize].op {
                let short = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or(&self.funcs[*f as usize].name);
                if ((short.starts_with("bufferLoad.") && !stores_buf)
                    || (short.starts_with("textureLoad.") && !stores_tex))
                    && args.get(1).is_some_and(|&h| self.is_annotated_srv(h))
                {
                    return true;
                }
            }
            return false;
        }
        if class != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Load(p) => {
                in_header
                    && self.load_base_global(*p).is_some_and(|g| {
                        self.globals[g as usize].init.is_some() || !written_globals[g as usize]
                    })
            }
            Op::Bin(op, ..) => in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    return !non_uniform;
                }
                if self.is_host_table_read(idx) {
                    return in_header
                        || self.raw_srv_load(idx).is_some_and(|(_, _, src)| {
                            matches!(
                                self.host_table_slot(src),
                                Some(SLOT_SHIFTS | SLOT_STRIDES)
                            )
                        });
                }
                if short.starts_with("cbufferLoadLegacy.") {
                    return in_header || self.userdata_row(V::Inst(idx));
                }
                true
            }
            _ => true,
        }
    }

    /// [`LICM`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable-table/const-global loads, invariant address arithmetic)
    /// out of reducible natural loops into an existing or synthesized entry-edge
    /// preheader, bounded by `MAX_LOOP_LIVE_INS = 24` and per-loop caps
    /// (`17-revive b38a8d5` + `02-larpcity #5978` + `37-legend a10eac1`, GPL-3.0).
    fn hoist_loop_invariant(
        &mut self,
        mode: LicmMode,
        hoisted_per_loop: &mut FxHashMap<usize, usize>,
    ) -> bool {
        const MAX_HOIST_PER_LOOP: usize = 96;
        const MAX_LOOP_LIVE_INS: usize = 24;
        const MAX_HIGH_PRESSURE_HOIST: usize = 12;
        if mode == LicmMode::None
            || self.blocks.len() < 2
            || matches!(
                crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.licm_mode),
                Some(crate::emit::by_hash::tune_table::LicmMode::Off)
            )
        {
            return false;
        }
        let high_pressure = mode == LicmMode::CappedHeader12;
        let effects = self.effects();
        let stores_buf = self.stores_to_buffers();
        let stores_tex = self.stores_to_textures();
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        let mut any_changed = false;
        let mut op_counts: Vec<(u32, u32)> = Vec::new();
        let mut tree: Option<Tree> = None;
        let mut headers: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut written_globals: Vec<bool> = Vec::new();
        let mut live: Vec<bool> = Vec::new();
        let mut def_block: Vec<usize> = Vec::new();

        for _ in 0..8 {
            if tree.is_none() {
                let n = self.blocks.len();
                if n < 2 {
                    break;
                }
                let t = self.dominator_tree();
                headers.clear();
                for &h in &t.order {
                    for &p in &t.preds[h] {
                        if Self::dominates(&t.idom, h, p) {
                            headers.entry(h).or_default().push(p);
                        }
                    }
                }
                if headers.is_empty() {
                    break;
                }
                written_globals = self.written_globals(&t.order);
                live = self.licm_live_insts(&effects, &t.order);
                def_block.clear();
                def_block.resize(self.insts.len(), usize::MAX);
                for &b in &t.order {
                    let blk = &self.blocks[b];
                    for &p in &blk.phis {
                        def_block[p as usize] = b;
                    }
                    for &id in &blk.body {
                        def_block[id as usize] = b;
                    }
                }
                tree = Some(t);
            }
            let cur_tree = tree.as_ref().expect("dominator tree populated");
            let n = cur_tree.idom.len();
            let mut round_changed = false;
            let mut round_synthesized = false;
            let mut cfg_touched = vec![false; n];
            let order_rev: Vec<usize> = cur_tree.order.iter().rev().copied().collect();

            for h in order_rev {
                if h == 0 || cfg_touched[h] {
                    continue;
                }
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                if cur_tree.idom[h] == h || cur_tree.idom[h] >= n {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &t in tails {
                    if t < n && !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                let mut reducible = true;
                while let Some(b) = work.pop() {
                    for &p in &cur_tree.preds[b] {
                        if p >= n || !Self::dominates(&cur_tree.idom, h, p) {
                            reducible = false;
                            break;
                        }
                        if !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                    if !reducible {
                        break;
                    }
                }
                if !reducible {
                    continue;
                }
                let mut outside_preds: Vec<usize> = cur_tree.preds[h]
                    .iter()
                    .copied()
                    .filter(|&p| p < n && !in_loop[p])
                    .collect();
                outside_preds.sort_unstable();
                outside_preds.dedup();
                if outside_preds.is_empty() {
                    continue;
                }
                let existing_preheader = if outside_preds.len() == 1 {
                    let p = outside_preds[0];
                    (p == cur_tree.idom[h]
                        && matches!(self.blocks[p].term, Some(Term::Br(t)) if t == h))
                    .then_some(p)
                } else {
                    None
                };
                let target_preheader = existing_preheader.unwrap_or(self.blocks.len());
                let loop_blocks: Vec<usize> = cur_tree
                    .order
                    .iter()
                    .copied()
                    .filter(|&b| b < n && in_loop[b])
                    .collect();

                let cap = if high_pressure {
                    MAX_HIGH_PRESSURE_HOIST
                } else {
                    MAX_HOIST_PER_LOOP
                };
                let already = *hoisted_per_loop.get(&h).unwrap_or(&0);
                if already >= cap {
                    continue;
                }

                // Track live-in SSA values crossing into `in_loop` for the VGPR budget.
                let mut ext_use_count: FxHashMap<u32, u32> = FxHashMap::default();
                let mut in_loop_uses: FxHashMap<u32, u32> = FxHashMap::default();
                for &b in &loop_blocks {
                    let blk = &self.blocks[b];
                    let mut count_v = |v: V| {
                        if let V::Inst(d) = v {
                            let db = def_block[d as usize];
                            if db < n && in_loop[db] {
                                *in_loop_uses.entry(d).or_default() += 1;
                            } else if db != usize::MAX {
                                *ext_use_count.entry(d).or_default() += 1;
                            }
                        }
                    };
                    for &id in blk.phis.iter().chain(&blk.body) {
                        if live[id as usize] {
                            for_each_operand(&self.insts[id as usize].op, &mut count_v);
                        }
                    }
                    if let Some(Term::CondBr(c, ..)) = blk.term {
                        count_v(c);
                    }
                }
                let cliff = self.cliff_cap.is_some();
                let live_in_cap = if let Some(cap) = self.cliff_cap {
                    cap
                } else {
                    let loop_inst_count: usize =
                        loop_blocks.iter().map(|&lb| self.blocks[lb].body.len()).sum();
                    let tune_ph = crate::emit::by_hash::tune_table::current_tune()
                        .and_then(|tv| tv.pressure_hoist);
                    let tune_force_licm = matches!(
                        crate::emit::by_hash::tune_table::current_tune()
                            .and_then(|tv| tv.licm_mode),
                        Some(crate::emit::by_hash::tune_table::LicmMode::GuaranteedReads)
                    );
                    let ph = resolve_pressure_hoist(
                        false,
                        tune_ph,
                        crate::emit::w32_pressure_hoist_enabled(),
                        tune_force_licm,
                    );
                    let v2 = crate::emit::w32_pressure_v2_enabled() && ph;
                    let restrained = ph && !(v2 && loop_inst_count < MEGA_LOOP_INSTS);
                    if restrained && loop_inst_count >= 500 {
                        24
                    } else {
                        MAX_LOOP_LIVE_INS
                    }
                };
                let mut live_ins_count: usize = if cliff {
                    ext_use_count
                        .keys()
                        .filter(|&&d| !self.is_free_for_vgpr_budget(d))
                        .map(|&d| self.cliff_width(d))
                        .sum()
                } else {
                    ext_use_count
                        .keys()
                        .filter(|&&d| !self.is_free_for_vgpr_budget(d))
                        .count()
                };

                let mut hoisted = Vec::new();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    let mut past_discard = false;
                    for id in body {
                        if in_header
                            && matches!(
                                self.insts[id as usize].op,
                                Op::Call(f, _) if Some(f) == discard_fn
                            )
                        {
                            past_discard = true;
                        }
                        let eff_in_header = in_header && !past_discard;
                        let allow = if !live[id as usize] || already + hoisted.len() >= cap {
                            false
                        } else if high_pressure {
                            if !eff_in_header || self.class(&effects, id) != Effect::Pure {
                                false
                            } else {
                                match &self.insts[id as usize].op {
                                    Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, ..) => true,
                                    Op::Call(f, _) => {
                                        let name = self.funcs[*f as usize].name.as_str();
                                        name.starts_with("dx.op.unary.")
                                            || (name.starts_with("dx.op.cbufferLoadLegacy.")
                                                && !self.is_const_cbuf_load(id))
                                    }
                                    _ => false,
                                }
                            }
                        } else {
                            self.is_hoistable_pure(
                                &effects,
                                id,
                                eff_in_header,
                                stores_buf,
                                stores_tex,
                                &written_globals,
                            )
                        };
                        if !allow {
                            keep.push(id);
                            continue;
                        }
                        let mut outside = true;
                        op_counts.clear();
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(d) = v {
                                let db = def_block[d as usize];
                                let is_outside =
                                    db == target_preheader || (db < n && !in_loop[db]);
                                if !is_outside {
                                    outside = false;
                                } else if let Some(entry) =
                                    op_counts.iter_mut().find(|(k, _)| *k == d)
                                {
                                    entry.1 += 1;
                                } else {
                                    op_counts.push((d, 1));
                                }
                            }
                        });
                        if !outside {
                            keep.push(id);
                            continue;
                        }
                        let free_id = self.is_free_for_vgpr_budget(id);
                        let rem_in_loop = in_loop_uses.get(&id).copied().unwrap_or(0);
                        let w_id = if cliff { self.cliff_width(id) } else { 1 };
                        let added = if !free_id && rem_in_loop > 0 { w_id } else { 0 };
                        let freed: usize = op_counts
                            .iter()
                            .filter(|&&(d, occ)| {
                                !self.is_free_for_vgpr_budget(d)
                                    && ext_use_count.get(&d).copied().unwrap_or(0) == occ
                            })
                            .map(|&(d, _)| if cliff { self.cliff_width(d) } else { 1 })
                            .sum();
                        if !high_pressure
                            && added > freed
                            && live_ins_count + added - freed > live_in_cap
                        {
                            keep.push(id);
                            continue;
                        }
                        for &(d, occ) in &op_counts {
                            if let Some(cnt) = ext_use_count.get_mut(&d) {
                                *cnt = cnt.saturating_sub(occ);
                                if *cnt == 0 {
                                    ext_use_count.remove(&d);
                                    if !self.is_free_for_vgpr_budget(d) {
                                        let wd = if cliff { self.cliff_width(d) } else { 1 };
                                        live_ins_count = live_ins_count.saturating_sub(wd);
                                    }
                                }
                            }
                        }
                        if rem_in_loop > 0 {
                            ext_use_count.insert(id, rem_in_loop);
                            if !free_id {
                                live_ins_count += 1;
                            }
                        }
                        def_block[id as usize] = target_preheader;
                        hoisted.push(id);
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    round_changed = true;
                    any_changed = true;
                    *hoisted_per_loop.entry(h).or_insert(0) += hoisted.len();
                    if let Some(preheader) = existing_preheader {
                        self.blocks[preheader].body.extend(hoisted);
                    } else {
                        let preheader = self.new_block();
                        debug_assert_eq!(preheader, target_preheader);
                        self.blocks[preheader].body = hoisted;
                        self.terminate(preheader, Term::Br(h));
                        for p in self.blocks[h].phis.clone() {
                            let ty = self.insts[p as usize].ty;
                            let Op::Phi(incoming) = self.insts[p as usize].op.clone() else {
                                continue;
                            };
                            let (enter, mut kept): (Vec<_>, Vec<_>) = incoming
                                .into_iter()
                                .partition(|x| outside_preds.contains(&x.1));
                            let Some(&(first, _)) = enter.first() else {
                                continue;
                            };
                            let v = if enter.iter().all(|x| x.0 == first) {
                                first
                            } else {
                                let q = self.phi(preheader, ty);
                                self.set_phi(q, enter);
                                def_block.push(preheader);
                                live.push(live[p as usize]);
                                q
                            };
                            kept.push((v, preheader));
                            self.set_phi(V::Inst(p), kept);
                        }
                        for &p in &outside_preds {
                            self.blocks[p].term = match self.blocks[p].term {
                                Some(Term::Br(t)) if t == h => Some(Term::Br(preheader)),
                                Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(
                                    c,
                                    if t == h { preheader } else { t },
                                    if f == h { preheader } else { f },
                                )),
                                other => other,
                            };
                        }
                        round_synthesized = true;
                        let mut mark_ancestors = |mut cur: usize| {
                            while cur < n && !cfg_touched[cur] {
                                cfg_touched[cur] = true;
                                let parent = cur_tree.idom[cur];
                                if parent == cur || parent >= n {
                                    break;
                                }
                                cur = parent;
                            }
                        };
                        mark_ancestors(h);
                        for &p in &outside_preds {
                            mark_ancestors(p);
                        }
                    }
                }
            }
            if round_synthesized {
                tree = None;
            } else if !round_changed {
                break;
            }
        }
        any_changed
    }

    fn narrow_guarded_selects(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let is_safe_passthrough = |id: u32, insts: &[Inst], funcs: &[Func]| -> bool {
            let eff = match &insts[id as usize].op {
                Op::Call(f, _) => effect(&funcs[*f as usize]),
                _ => Effect::Pure,
            };
            if eff != Effect::Pure {
                return false;
            }
            match &insts[id as usize].op {
                Op::Bin(b, ..) => !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem),
                Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
                Op::Call(f, _) => {
                    let name = funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    !short.starts_with("deriv")
                }
                _ => false,
            }
        };
        let mut is_host_table = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if self.is_host_table_read(id) {
                    is_host_table[id as usize] = true;
                }
            }
        }
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>,
                              uses: &mut [u32],
                              insts: &[Inst],
                              funcs: &[Func]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => {
                        effect(&funcs[*f as usize]) == Effect::Pure || is_host_table[d as usize]
                    }
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };
        // S2 (OceanDrive dead-Select fix): seed dead uses before reverse walk so
        // dead Select instructions cannot corrupt live shared operands (8f84b284/7967b3e8).
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if uses[id as usize] == 0 {
                    dead_q.push(id);
                }
            }
        }
        drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);

        #[derive(Clone, Copy)]
        enum GuardUse {
            Unseen,
            Same { block: usize, cond: V, want: bool, hits: u32 },
            Blocked,
        }
        let mut state = vec![GuardUse::Unseen; self.insts.len()];
        let note_guard = |state: &mut [GuardUse], block: usize, v: V, cond: V, want: bool| {
            let V::Inst(u) = v else { return };
            match &mut state[u as usize] {
                s @ GuardUse::Unseen => {
                    *s = GuardUse::Same { block, cond, want, hits: 1 };
                }
                GuardUse::Same { block: sb, cond: sc, want: sw, hits }
                    if *sb == block && *sc == cond && *sw == want =>
                {
                    *hits += 1;
                }
                s => *s = GuardUse::Blocked,
            }
        };
        let unwrap_select = |insts: &[Inst], mut v: V, cond: V, want: bool| -> V {
            while let V::Inst(s2) = v
                && let Op::Select(c2, t2, f2) = insts[s2 as usize].op
                && c2 == cond
            {
                let next = if want { t2 } else { f2 };
                if next == v {
                    break;
                }
                v = next;
            }
            v
        };

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let id = self.blocks[b].body[idx];
                if uses[id as usize] == 0 {
                    continue;
                }
                let outer_guard = match state[id as usize] {
                    GuardUse::Same { block: sb, cond, want, hits }
                        if sb == b && hits == uses[id as usize] =>
                    {
                        Some((cond, want))
                    }
                    _ => None,
                };

                if let Op::Select(cond, t, f) = self.insts[id as usize].op {
                    let mut new_t = unwrap_select(&self.insts, t, cond, true);
                    let mut new_f = unwrap_select(&self.insts, f, cond, false);
                    let mut new_cond = cond;
                    if let Some((outer_c, outer_w)) = outer_guard
                        && outer_c != cond
                    {
                        new_cond = unwrap_select(&self.insts, new_cond, outer_c, outer_w);
                        new_t = unwrap_select(&self.insts, new_t, outer_c, outer_w);
                        new_f = unwrap_select(&self.insts, new_f, outer_c, outer_w);
                    }
                    if new_cond != cond || new_t != t || new_f != f {
                        for (old_v, next_v) in [(cond, new_cond), (t, new_t), (f, new_f)] {
                            if old_v != next_v {
                                if let V::Inst(oi) = old_v
                                    && uses[oi as usize] > 0
                                {
                                    uses[oi as usize] -= 1;
                                    if uses[oi as usize] == 0 {
                                        dead_q.push(oi);
                                    }
                                }
                                if let V::Inst(ni) = next_v {
                                    uses[ni as usize] += 1;
                                }
                            }
                        }
                        drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                        self.insts[id as usize].op = Op::Select(new_cond, new_t, new_f);
                        changed = true;
                    }
                    if new_t != new_f {
                        note_guard(&mut state, b, new_t, new_cond, true);
                        note_guard(&mut state, b, new_f, new_cond, false);
                    }
                    if let V::Inst(ci) = new_cond {
                        state[ci as usize] = GuardUse::Blocked;
                    }
                    continue;
                }

                if let Some((cond, want)) = outer_guard
                    && is_safe_passthrough(id, &self.insts, &self.funcs)
                {
                    let mut op = self.insts[id as usize].op.clone();
                    let mut local_changed = false;
                    map_operands(&mut op, |v| {
                        let chosen = unwrap_select(&self.insts, v, cond, want);
                        if chosen != v {
                            if let V::Inst(oi) = v
                                && uses[oi as usize] > 0
                            {
                                uses[oi as usize] -= 1;
                                if uses[oi as usize] == 0 {
                                    dead_q.push(oi);
                                }
                            }
                            if let V::Inst(cn) = chosen {
                                uses[cn as usize] += 1;
                            }
                            drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                            local_changed = true;
                            chosen
                        } else {
                            v
                        }
                    });
                    if local_changed {
                        self.insts[id as usize].op = op;
                        changed = true;
                    }
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        note_guard(&mut state, b, v, cond, want);
                    });
                }
            }
        }
        changed
    }

    pub(super) fn emit_dx_op(
        &mut self,
        block: usize,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = self.int(32);
        let mut params = Vec::with_capacity(args.len() + 1);
        params.push(i32t);
        for &a in args {
            params.push(self.type_of(a));
        }
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let fn_v = self.function(&format!("dx.op.{suffix}"), fty, Some(attr), false);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(self.i32(opcode));
        call_args.extend_from_slice(args);
        self.call(block, fn_v, call_args)
    }

    /// Computes which SSA values are guaranteed wave-uniform across all active lanes.
    fn wave_uniform_set(&self) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => is_u(*v),
                Op::Gep(_, p, idx) => is_u(*p) && idx.iter().all(|&x| is_u(x)),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u(c) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id).is_some()
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        for id in 0..self.insts.len() as u32 {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Gep(..)
                    | Op::Load(..)
                    | Op::Call(..)
            ) {
                uni[id as usize] = true;
            }
        }
        loop {
            let mut changed = false;
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, &uni) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is provably wave-uniform,
    /// and clears `nonUniformIndex` on `dx.op.createHandleFromHeap` when its index is
    /// provably wave-uniform.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        let uni = self.wave_uniform_set();
        // Keep `nonUniformIndex = true` on handles that feed `dx.op.getDimensions`
        // (directly or via `annotateHandle`) on non-NVIDIA hosts to prevent AMD
        // `amdxc64.dll+0x861b9f` crashes. NVIDIA safely shares uniform handles.
        let mut keep_nu = vec![false; self.insts.len()];
        if !super::super::lower::host_nvidia() {
            for blk in &self.blocks {
                for &id in &blk.body {
                    let Some(inst) = self.insts.get(id as usize) else { continue };
                    if let Op::Call(f, args) = &inst.op
                        && self.funcs.get(*f as usize).is_some_and(|func| func.name == "dx.op.getDimensions")
                        && let Some(&V::Inst(mut h)) = args.get(1)
                    {
                        if let Some(slot) = keep_nu.get_mut(h as usize) {
                            *slot = true;
                        }
                        if let Some(h_inst) = self.insts.get(h as usize)
                            && let Op::Call(af, aargs) = &h_inst.op
                            && self.funcs.get(*af as usize).is_some_and(|func| func.name == "dx.op.annotateHandle")
                            && let Some(&V::Inst(inner)) = aargs.get(1)
                        {
                            h = inner;
                            if let Some(slot) = keep_nu.get_mut(h as usize) {
                                *slot = true;
                            }
                        }
                    }
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut all_equal_ids: Vec<usize> = Vec::new();
        let mut any_repl = false;
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(u) => uni[u as usize],
        };
        for (id, inst) in self.insts.iter().enumerate() {
            if let Op::Call(f, args) = &inst.op {
                let name = self.funcs[*f as usize].name.as_str();
                if ((!self.keep_first_lane
                    && name.starts_with("dx.op.waveReadLaneFirst.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 118))))
                    || (name.starts_with("dx.op.waveReadLaneAt.")
                        && args
                            .first()
                            .is_some_and(|&op| self.int_k(op) == Some((32, 117))))
                    || (name == "dx.op.waveAnyTrue"
                        && args
                            .first()
                            .is_some_and(|&op| self.int_k(op) == Some((32, 113))))
                    || (name == "dx.op.waveAllTrue"
                        && args
                            .first()
                            .is_some_and(|&op| self.int_k(op) == Some((32, 114)))))
                    && let Some(&arg) = args.get(1)
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if name.starts_with("dx.op.waveActiveAllEqual.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 115)))
                    && let Some(&arg) = args.get(1)
                    && is_u(arg)
                {
                    all_equal_ids.push(id);
                } else if name.starts_with("dx.op.waveActiveOp.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 119)))
                    && let Some(&arg) = args.get(1)
                    && args
                        .get(2)
                        .is_some_and(|&kind| matches!(self.int_k(kind), Some((8, 2 | 3))))
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if name.starts_with("dx.op.waveActiveBit.")
                    && args
                        .first()
                        .is_some_and(|&op| self.int_k(op) == Some((32, 120)))
                    && let Some(&arg) = args.get(1)
                    && args
                        .get(2)
                        .is_some_and(|&kind| matches!(self.int_k(kind), Some((8, 0 | 1))))
                    && is_u(arg)
                {
                    repl[id] = Some(arg);
                    any_repl = true;
                } else if !self.keep_non_uniform
                    && name == "dx.op.createHandleFromHeap"
                    && !keep_nu[id]
                    && let Some(&idx) = args.get(1)
                    && let Some(&nu) = args.get(3)
                    && self.int_k(nu) == Some((1, 1))
                    && is_u(idx)
                {
                    clear_nu.push(id);
                }
            }
        }
        if !all_equal_ids.is_empty() {
            let kt = self.bool(true);
            for id in all_equal_ids {
                repl[id] = Some(kt);
            }
            any_repl = true;
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize]
            .name
            .starts_with("dx.op.waveReadLaneFirst.")
            && args
                .first()
                .is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Checks that `rlf_v`, after replacing `dx.op.waveReadLaneFirst(118, arg)`
    /// calls inside `hdr` with `arg`, is structurally equal to loop-invariant `inv_v`.
    fn strip_rlf_eq(&self, in_hdr: &[bool], rlf_v: V, inv_v: V, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(arg) = self.wave_rlf_arg(rlf_v) {
            return self.strip_rlf_eq(in_hdr, arg, inv_v, depth + 1);
        }
        if let V::Inst(ri) = rlf_v
            && let Op::Select(_, t, f) = &self.insts[ri as usize].op
            && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t))
        {
            let inner = if self.wave_rlf_arg(*t) == Some(*f) {
                *f
            } else {
                *t
            };
            return self.strip_rlf_eq(in_hdr, inner, inv_v, depth + 1);
        }
        if let (Some(ka), Some(kb)) = (self.int_k(rlf_v), self.int_k(inv_v)) {
            return ka == kb;
        }
        if let V::Inst(ri) = rlf_v
            && !in_hdr[ri as usize]
        {
            return rlf_v == inv_v;
        }
        let (V::Inst(ri), V::Inst(ii)) = (rlf_v, inv_v) else {
            return rlf_v == inv_v;
        };
        if in_hdr[ii as usize] {
            return false;
        }
        match (&self.insts[ri as usize].op, &self.insts[ii as usize].op) {
            (Op::Cast(ca, xa), Op::Cast(cb, xb)) => {
                ca == cb && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Extract(xa, ia), Op::Extract(xb, ib)) => {
                ia == ib && self.strip_rlf_eq(in_hdr, *xa, *xb, depth + 1)
            }
            (Op::Bin(oa, la, ra), Op::Bin(ob, lb, rb)) if oa == ob => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(oa, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Cmp(pa, la, ra), Op::Cmp(pb, lb, rb)) if pa == pb => {
                let direct = self.strip_rlf_eq(in_hdr, *la, *lb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *rb, depth + 1);
                if direct {
                    return true;
                }
                matches!(
                    *pa,
                    pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE
                ) && self.strip_rlf_eq(in_hdr, *la, *rb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ra, *lb, depth + 1)
            }
            (Op::Select(ca, ta, fa), Op::Select(cb, tb, fb)) => {
                self.strip_rlf_eq(in_hdr, *ca, *cb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *ta, *tb, depth + 1)
                    && self.strip_rlf_eq(in_hdr, *fa, *fb, depth + 1)
            }
            _ => false,
        }
    }

    fn flatten_bool_and(&self, v: V, out: &mut Vec<V>, depth: u8) {
        if depth < 16
            && let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            self.flatten_bool_and(a, out, depth + 1);
            self.flatten_bool_and(b, out, depth + 1);
            return;
        }
        out.push(v);
    }

    fn collect_negated_conjuncts(&self, v: V, out: &mut Vec<V>, depth: u8) -> bool {
        if depth > 16 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                    true
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                    true
                } else {
                    false
                }
            }
            Op::Select(cond, t, f) if self.int_k(f) == Some((1, 1)) => {
                self.flatten_bool_and(cond, out, 0);
                self.collect_negated_conjuncts(t, out, depth + 1)
            }
            Op::Select(cond, t, f) if self.int_k(t) == Some((1, 1)) => {
                let V::Inst(cid) = cond else { return false };
                let Op::Bin(Bin::Xor, a, b) = self.insts[cid as usize].op else {
                    return false;
                };
                if self.int_k(b) == Some((1, 1)) {
                    self.flatten_bool_and(a, out, 0);
                } else if self.int_k(a) == Some((1, 1)) {
                    self.flatten_bool_and(b, out, 0);
                } else {
                    return false;
                }
                self.collect_negated_conjuncts(f, out, depth + 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.collect_negated_conjuncts(a, out, depth + 1)
                    && self.collect_negated_conjuncts(b, out, depth + 1)
            }
            _ => false,
        }
    }

    /// [`FOLD`]: collapses single-block `dx.op.waveReadLaneFirst` waterfall
    /// self-loops whose match payload is loop-invariant (pure ALU / reads) and
    /// whose match condition compares `waveReadLaneFirst`-scalarized tuple words
    /// against the lane's own pre-loop tuple over `>= 64` iterations.
    fn collapse_invariant_wave_waterfalls(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 3 {
            return false;
        }
        let effects = self.effects();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;

        for hdr in 1..n_blocks {
            if preds[hdr].len() != 2 {
                continue;
            }
            let pre = if preds[hdr][0] == hdr && preds[hdr][1] != hdr {
                preds[hdr][1]
            } else if preds[hdr][1] == hdr && preds[hdr][0] != hdr {
                preds[hdr][0]
            } else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == hdr) {
                continue;
            }
            let Some(Term::CondBr(cond_v, t_blk, f_blk)) = self.blocks[hdr].term else {
                continue;
            };
            let (cont_on_true, exit_b) = if t_blk == hdr && f_blk != hdr {
                (true, f_blk)
            } else if f_blk == hdr && t_blk != hdr {
                (false, t_blk)
            } else {
                continue;
            };
            if self.blocks[hdr].phis.is_empty() {
                continue;
            }

            // Ensure no writes or unsupported wave/quad ops inside `hdr`.
            let effects_ok = self.blocks[hdr].body.iter().all(|&id| {
                match self.class(&effects, id) {
                    Effect::Pure | Effect::Reads => true,
                    Effect::Lanes => self.wave_rlf_arg(V::Inst(id)).is_some(),
                    Effect::Writes => false,
                }
            });
            if !effects_ok {
                continue;
            }

            let mut in_hdr = vec![false; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                in_hdr[id as usize] = true;
            }

            let two_arm = |phi_id: u32| -> Option<(V, V)> {
                let Op::Phi(inc) = &self.insts[phi_id as usize].op else {
                    return None;
                };
                if inc.len() != 2 {
                    return None;
                }
                if inc[0].1 == pre && inc[1].1 == hdr {
                    Some((inc[0].0, inc[1].0))
                } else if inc[1].1 == pre && inc[0].1 == hdr {
                    Some((inc[1].0, inc[0].0))
                } else {
                    None
                }
            };

            let mut counter: Option<(u32, u32, u32)> = None;
            let mut acc_phis: Vec<(u32, u32)> = Vec::new();
            let mut match_cond: Option<V> = None;
            let mut phis_ok = true;
            for &phi_id in &self.blocks[hdr].phis {
                let Some((pre_v, back_v)) = two_arm(phi_id) else {
                    phis_ok = false;
                    break;
                };
                if let Some((w, 0)) = self.int_k(pre_v)
                    && let V::Inst(next_id) = back_v
                    && in_hdr[next_id as usize]
                    && let Op::Bin(Bin::Add, a, b) = self.insts[next_id as usize].op
                    && ((a == V::Inst(phi_id) && self.int_k(b) == Some((w, 1)))
                        || (b == V::Inst(phi_id) && self.int_k(a) == Some((w, 1))))
                {
                    if counter.is_some() {
                        phis_ok = false;
                        break;
                    }
                    counter = Some((phi_id, w, next_id));
                    continue;
                }
                let V::Inst(upd_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                let Op::Select(sel_c, _, sel_f) = self.insts[upd_id as usize].op else {
                    phis_ok = false;
                    break;
                };
                if !in_hdr[upd_id as usize] || sel_f != V::Inst(phi_id) {
                    phis_ok = false;
                    break;
                }
                match match_cond {
                    None => match_cond = Some(sel_c),
                    Some(prev_c) if prev_c == sel_c => {}
                    Some(_) => {
                        phis_ok = false;
                        break;
                    }
                }
                acc_phis.push((phi_id, upd_id));
            }
            if !phis_ok {
                continue;
            }
            let Some((i_phi, cnt_w, i_next)) = counter else {
                continue;
            };
            if acc_phis.is_empty() != match_cond.is_none() {
                continue;
            }

            let V::Inst(cond_id) = cond_v else {
                continue;
            };
            let is_bound = |v: V| -> bool {
                let V::Inst(id) = v else { return false };
                let Op::Cmp(p, x, y) = self.insts[id as usize].op else {
                    return false;
                };
                let next_v = V::Inst(i_next);
                if cont_on_true {
                    match (p, x == next_v, y == next_v) {
                        (pred::IULT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IUGT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                } else {
                    match (p, x == next_v, y == next_v) {
                        (pred::IUGE, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IUGT, true, false) => {
                            self.int_k(y).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        (pred::IULE, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 64)
                        }
                        (pred::IULT, false, true) => {
                            self.int_k(x).is_some_and(|(w, k)| w == cnt_w && k >= 63)
                        }
                        _ => false,
                    }
                }
            };
            let mut conjs = Vec::new();
            let mut branch_ok = false;
            match self.insts[cond_id as usize].op {
                Op::Bin(Bin::And, ca, cb) if cont_on_true => {
                    let no_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let (Some(no_match), Some(mc)) = (no_match, match_cond) {
                        self.flatten_bool_and(mc, &mut conjs, 0);
                        let mut neg_conjs = Vec::new();
                        if self.collect_negated_conjuncts(no_match, &mut neg_conjs, 0)
                            && conjs.len() == neg_conjs.len()
                            && conjs.iter().all(|c| neg_conjs.contains(c))
                            && neg_conjs.iter().all(|c| conjs.contains(c))
                        {
                            branch_ok = true;
                        }
                    }
                }
                Op::Bin(Bin::Or, ca, cb) if !cont_on_true => {
                    let pos_match = if is_bound(cb) {
                        Some(ca)
                    } else if is_bound(ca) {
                        Some(cb)
                    } else {
                        None
                    };
                    if let Some(pm) = pos_match {
                        self.flatten_bool_and(pm, &mut conjs, 0);
                        if let Some(mc) = match_cond {
                            let mut mc_conjs = Vec::new();
                            self.flatten_bool_and(mc, &mut mc_conjs, 0);
                            branch_ok = conjs.len() == mc_conjs.len()
                                && conjs.iter().all(|c| mc_conjs.contains(c))
                                && mc_conjs.iter().all(|c| conjs.contains(c));
                        } else {
                            branch_ok = !conjs.is_empty();
                        }
                    }
                }
                _ => {}
            }
            if !branch_ok {
                continue;
            }

            let conjuncts_ok = conjs.iter().all(|&c| {
                let V::Inst(cid) = c else { return false };
                let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[cid as usize].op else {
                    return false;
                };
                let inv_lhs = !matches!(lhs, V::Inst(i) if in_hdr[i as usize]);
                let inv_rhs = !matches!(rhs, V::Inst(i) if in_hdr[i as usize]);
                (inv_rhs && self.strip_rlf_eq(&in_hdr, lhs, rhs, 0))
                    || (inv_lhs && self.strip_rlf_eq(&in_hdr, rhs, lhs, 0))
            });
            if !conjuncts_ok {
                continue;
            }

            if uses[i_phi as usize] != 1
                || acc_phis.iter().any(|&(acc, _)| uses[acc as usize] != 1)
            {
                continue;
            }

            let mut is_upd = vec![false; self.insts.len()];
            let mut roots = Vec::new();
            for &(_, upd_id) in &acc_phis {
                is_upd[upd_id as usize] = true;
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                roots.push(val_m);
            }
            let mut ext_uses = vec![0u32; self.insts.len()];
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                ext_uses[id as usize] = uses[id as usize];
            }
            for &id in self.blocks[hdr].phis.iter().chain(&self.blocks[hdr].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && in_hdr[u as usize]
                    {
                        ext_uses[u as usize] -= 1;
                    }
                });
            }
            if let Term::CondBr(V::Inst(c), _, _) = self.blocks[hdr].term.unwrap()
                && in_hdr[c as usize]
            {
                ext_uses[c as usize] -= 1;
            }
            if ext_uses[i_phi as usize] != 0
                || ext_uses[i_next as usize] != 0
                || acc_phis
                    .iter()
                    .any(|&(acc, _)| ext_uses[acc as usize] != 0)
            {
                continue;
            }
            for &id in &self.blocks[hdr].body {
                if !is_upd[id as usize] && ext_uses[id as usize] > 0 {
                    roots.push(V::Inst(id));
                }
            }

            let mut hoist_mark = vec![false; self.insts.len()];
            let mut stack = roots;
            let mut payload_ok = true;
            while let Some(v) = stack.pop() {
                let V::Inst(id) = v else { continue };
                if !in_hdr[id as usize] || hoist_mark[id as usize] {
                    continue;
                }
                if matches!(self.insts[id as usize].op, Op::Phi(..))
                    || is_upd[id as usize]
                    || matches!(self.class(&effects, id), Effect::Lanes | Effect::Writes)
                {
                    payload_ok = false;
                    break;
                }
                hoist_mark[id as usize] = true;
                for_each_operand(&self.insts[id as usize].op, |op| stack.push(op));
            }
            if !payload_ok {
                continue;
            }

            let hoisted: Vec<u32> = self.blocks[hdr]
                .body
                .iter()
                .copied()
                .filter(|&id| hoist_mark[id as usize])
                .collect();
            self.blocks[pre].body.extend(hoisted);
            for &(_, upd_id) in &acc_phis {
                let Op::Select(_, val_m, _) = self.insts[upd_id as usize].op else {
                    unreachable!();
                };
                repl[upd_id as usize] = Some(val_m);
            }

            self.blocks[pre].term = Some(Term::Br(exit_b));
            for &phi_id in &self.blocks[exit_b].phis {
                if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                    for (_, b) in inc.iter_mut() {
                        if *b == hdr {
                            *b = pre;
                        }
                    }
                }
            }
            self.blocks[hdr].phis.clear();
            self.blocks[hdr].body.clear();
            self.blocks[hdr].term = Some(Term::Ret);
            preds[hdr].clear();
            preds[exit_b].retain(|&p| p != hdr);
            preds[exit_b].push(pre);
            any = true;
        }

        if !any {
            return false;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| resolve(&repl, v));
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Rewrites linear 176-byte interval scan loops (`[start, start + len)`
    /// covering `tid`) into a 32-lane wave-cooperative scan.
    fn rewrite_interval_scan_loops(&mut self) -> bool {
        if self.blocks.len() < 5
            || !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad."))
        {
            return false;
        }
        let uni = self.wave_uniform_set();
        let is_u = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => uni[i as usize],
        };
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                uses[c as usize] += 1;
            }
        }

        let match_add_one = |insts: &[Inst], v: V| -> Option<u32> {
            let V::Inst(id) = v else { return None };
            let Op::Bin(Bin::Add, a, b) = insts[id as usize].op else {
                return None;
            };
            if self.int_k(b) == Some((32, 1))
                && let V::Inst(p) = a
            {
                Some(p)
            } else if self.int_k(a) == Some((32, 1))
                && let V::Inst(p) = b
            {
                Some(p)
            } else {
                None
            }
        };

        let match_exit_cmp = |insts: &[Inst], v: V| -> Option<(u32, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IUGE => Some((match_add_one(insts, a)?, b)),
                pred::IULE => Some((match_add_one(insts, b)?, a)),
                _ => None,
            }
        };

        let match_bound_cmp = |insts: &[Inst], v: V| -> Option<(bool, V, V)> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred, a, b) = insts[id as usize].op else {
                return None;
            };
            match pred {
                pred::IULE => Some((true, a, b)),
                pred::IUGE => Some((true, b, a)),
                pred::IUGT => Some((false, a, b)),
                pred::IULT => Some((false, b, a)),
                _ => None,
            }
        };

        struct Match {
            pre_blk: usize,
            hdr: usize,
            latch_blk: usize,
            found_blk: usize,
            miss_blk: usize,
            join_blk: usize,
            res_phi: u32,
            handle: V,
            base: V,
            count: V,
            cap: Option<u32>,
            tid: V,
        }

        let mut matches = Vec::new();
        for hdr in 0..n {
            if tree.preds.get(hdr).is_none_or(|p| p.len() != 2) {
                continue;
            }
            let Some(Term::CondBr(V::Inst(hit_id), found_blk, latch_blk)) = self.blocks[hdr].term
            else {
                continue;
            };
            if found_blk >= n
                || latch_blk >= n
                || found_blk == hdr
                || latch_blk == hdr
                || found_blk == latch_blk
                || tree.preds[latch_blk] != [hdr]
                || tree.preds[found_blk] != [hdr]
            {
                continue;
            }
            let Some(Term::CondBr(V::Inst(exit_id), miss_blk, back)) =
                self.blocks[latch_blk].term
            else {
                continue;
            };
            if back != hdr || miss_blk >= n || tree.preds[miss_blk] != [latch_blk] {
                continue;
            }
            if !self.blocks[found_blk].body.is_empty() || !self.blocks[miss_blk].body.is_empty() {
                continue;
            }
            let (Some(Term::Br(j1)), Some(Term::Br(j2))) =
                (self.blocks[found_blk].term, self.blocks[miss_blk].term)
            else {
                continue;
            };
            if j1 != j2
                || j1 >= n
                || (tree.preds[j1] != [found_blk, miss_blk]
                    && tree.preds[j1] != [miss_blk, found_blk])
            {
                continue;
            }
            let join_blk = j1;
            if self.blocks[join_blk].phis.len() != 1 {
                continue;
            }
            let res_phi = self.blocks[join_blk].phis[0];
            let Op::Phi(ref join_inc) = self.insts[res_phi as usize].op else {
                continue;
            };
            let mut found_v = None;
            let mut miss_is_neg1 = false;
            for &(v, b) in join_inc {
                if b == found_blk {
                    found_v = Some(v);
                } else if b == miss_blk {
                    miss_is_neg1 = self.int_k(v) == Some((32, 0xffff_ffff));
                }
            }
            let Some(V::Inst(match_id)) = found_v else {
                continue;
            };
            if !miss_is_neg1 {
                continue;
            }
            let pre_blk = if tree.preds[hdr][0] == latch_blk {
                tree.preds[hdr][1]
            } else {
                tree.preds[hdr][0]
            };
            if !matches!(self.blocks[pre_blk].term, Some(Term::Br(b)) if b == hdr) {
                continue;
            }

            let Op::Bin(Bin::Add, ma, mb) = self.insts[match_id as usize].op else {
                continue;
            };
            let is_zero_inc_phi = |p: u32| -> bool {
                if !self.blocks[hdr].phis.contains(&p) {
                    return false;
                }
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    return false;
                };
                let mut z = false;
                let mut s = false;
                for &(v, b) in inc {
                    if b == pre_blk && self.int_k(v) == Some((32, 0)) {
                        z = true;
                    } else if b == latch_blk && match_add_one(&self.insts, v) == Some(p) {
                        s = true;
                    }
                }
                z && s
            };
            let (idx_phi, base) = if let V::Inst(pa) = ma
                && is_zero_inc_phi(pa)
            {
                (pa, mb)
            } else if let V::Inst(pb) = mb
                && is_zero_inc_phi(pb)
            {
                (pb, ma)
            } else {
                continue;
            };

            let mut exit_terms = Vec::new();
            match &self.insts[exit_id as usize].op {
                Op::Bin(Bin::Or, ea, eb) => {
                    if let Some(t) = match_exit_cmp(&self.insts, *ea) {
                        exit_terms.push(t);
                    }
                    if let Some(t) = match_exit_cmp(&self.insts, *eb) {
                        exit_terms.push(t);
                    }
                }
                _ => {
                    if let Some(t) = match_exit_cmp(&self.insts, V::Inst(exit_id)) {
                        exit_terms.push(t);
                    }
                }
            }
            let Some(&(_, count)) = exit_terms
                .iter()
                .find(|&&(p, lim)| p == idx_phi && self.int_k(lim).is_none())
            else {
                continue;
            };
            let cap = if exit_terms.len() == 2 {
                let other = exit_terms
                    .iter()
                    .find(|&&(p, lim)| is_zero_inc_phi(p) && self.int_k(lim).is_some());
                let Some(&(_, lim)) = other else { continue };
                let Some((32, cap_v)) = self.int_k(lim) else {
                    continue;
                };
                Some(cap_v as u32)
            } else if exit_terms.len() == 1 {
                None
            } else {
                continue;
            };

            let Op::Bin(Bin::And, hc1, hc2) = self.insts[hit_id as usize].op else {
                continue;
            };
            let Some((b1_le, v1, tid1)) = match_bound_cmp(&self.insts, hc1) else {
                continue;
            };
            let Some((b2_le, v2, tid2)) = match_bound_cmp(&self.insts, hc2) else {
                continue;
            };
            if tid1 != tid2 || b1_le == b2_le {
                continue;
            }
            let tid = tid1;
            let (start_v, end_v) = if b1_le { (v1, v2) } else { (v2, v1) };
            let (V::Inst(start_cast), V::Inst(end_add)) = (start_v, end_v) else {
                continue;
            };
            let Op::Bin(Bin::Add, ea, eb) = self.insts[end_add as usize].op else {
                continue;
            };
            let len_v = if ea == start_v {
                eb
            } else if eb == start_v {
                ea
            } else {
                continue;
            };
            let V::Inst(len_cast) = len_v else { continue };
            let (Op::Cast(Cast::Bitcast, f_start), Op::Cast(Cast::Bitcast, f_len)) = (
                self.insts[start_cast as usize].op.clone(),
                self.insts[len_cast as usize].op.clone(),
            ) else {
                continue;
            };
            let (V::Inst(ex0), V::Inst(ex1)) = (f_start, f_len) else {
                continue;
            };
            let (Op::Extract(raw0, 0), Op::Extract(raw1, 1)) = (
                self.insts[ex0 as usize].op.clone(),
                self.insts[ex1 as usize].op.clone(),
            ) else {
                continue;
            };
            if raw0 != raw1 {
                continue;
            }
            let V::Inst(raw_id) = raw0 else { continue };
            let Op::Call(raw_f, ref raw_args) = self.insts[raw_id as usize].op else {
                continue;
            };
            if !self.funcs[raw_f as usize]
                .name
                .starts_with("dx.op.rawBufferLoad.")
                || raw_args.len() < 6
                || self.int_k(raw_args[4]) != Some((8, 3))
            {
                continue;
            }
            let handle = raw_args[1];
            let byte_off = raw_args[2];
            let V::Inst(off_add) = byte_off else {
                continue;
            };
            let Op::Bin(Bin::Add, oa, ob) = self.insts[off_add as usize].op else {
                continue;
            };
            let mul_v = if self.int_k(ob) == Some((32, 64)) {
                oa
            } else if self.int_k(oa) == Some((32, 64)) {
                ob
            } else {
                continue;
            };
            let V::Inst(mul_id) = mul_v else { continue };
            let Op::Bin(Bin::Mul, ma2, mb2) = self.insts[mul_id as usize].op else {
                continue;
            };
            let mul_ok = (ma2 == V::Inst(match_id) && self.int_k(mb2) == Some((32, 176)))
                || (mb2 == V::Inst(match_id) && self.int_k(ma2) == Some((32, 176)));
            if !mul_ok {
                continue;
            }

            if !is_u(handle) || !is_u(base) || !is_u(count) {
                continue;
            }
            let pre_uniform = {
                let mut ok = pre_blk == 0 || tree.idom[pre_blk] != usize::MAX;
                if ok && pre_blk != 0 {
                    let mut visited = vec![false; n];
                    let mut region = Vec::new();
                    let mut stack = vec![pre_blk];
                    visited[pre_blk] = true;
                    region.push(pre_blk);
                    while let Some(x) = stack.pop() {
                        if x == 0 {
                            continue;
                        }
                        for &p in &tree.preds[x] {
                            if !visited[p] {
                                visited[p] = true;
                                region.push(p);
                                stack.push(p);
                            }
                        }
                    }
                    if !visited[0] {
                        ok = false;
                    } else {
                        let mut can_escape = vec![false; n];
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pre_blk || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s] || (s != pre_blk && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            if x == pre_blk {
                                continue;
                            }
                            if let Some(Term::CondBr(c, t, f)) = self.blocks[x].term
                                && !is_u(c)
                                && (!visited[t] || !visited[f] || can_escape[t] || can_escape[f])
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                ok
            };
            if !pre_uniform {
                continue;
            }
            let in_loop = |v: V| -> bool {
                let V::Inst(i) = v else { return false };
                self.blocks[hdr].phis.contains(&i)
                    || self.blocks[hdr].body.contains(&i)
                    || self.blocks[latch_blk].body.contains(&i)
            };
            if in_loop(handle) || in_loop(base) || in_loop(count) || in_loop(tid) {
                continue;
            }
            let mut internal_uses = vec![0u32; self.insts.len()];
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            internal_uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    internal_uses[c as usize] += 1;
                }
            }
            let mut leaks = false;
            for b in [hdr, latch_blk] {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let allowed_extra = u32::from(id == match_id);
                    if uses[id as usize] > internal_uses[id as usize] + allowed_extra {
                        leaks = true;
                        break;
                    }
                }
                if leaks {
                    break;
                }
            }
            if leaks {
                continue;
            }
            matches.push(Match {
                pre_blk,
                hdr,
                latch_blk,
                found_blk,
                miss_blk,
                join_blk,
                res_phi,
                handle,
                base,
                count,
                cap,
                tid,
            });
        }

        if matches.is_empty() {
            return false;
        }

        let i32t = self.int(32);
        let i1t = self.int(1);
        let i8t = self.int(8);
        let fouri32 = self.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let f32t = self.float();
        let ret_load_ty = self.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );

        for m in matches {
            let k0 = self.i32(0);
            let k1 = self.i32(1);
            let k32 = self.i32(32);
            let k64 = self.i32(64);
            let k176 = self.i32(176);
            let kneg1 = self.i32((-1i32) as u32);
            let u32_undef = self.undef(i32t);
            let mask3 = self.i8(3);
            let align4 = self.i32(4);

            let eff_limit = if let Some(cap_v) = m.cap {
                let kcap = self.i32(cap_v);
                self.emit_dx_op(m.pre_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[m.count, kcap])
            } else {
                m.count
            };
            let has_items = self.cmp(m.pre_blk, pred::NE, eff_limit, k0);
            let lane = self.emit_dx_op(m.pre_blk, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let op_min = self.k(i8t, 8, 2);
            let op_max = self.k(i8t, 8, 3);
            let op_unsigned = self.k(i8t, 8, 1);
            let lo_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_min, op_unsigned],
            );
            let hi_tid = self.emit_dx_op(
                m.pre_blk,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                i32t,
                119,
                &[m.tid, op_max, op_unsigned],
            );

            let coop_hdr = self.new_block();
            let coop_inner = self.new_block();
            let coop_inner_latch = self.new_block();
            let coop_next = self.new_block();
            let coop_exit = self.new_block();

            self.terminate(m.pre_blk, Term::CondBr(has_items, coop_hdr, m.join_blk));

            let iter_k = self.phi(coop_hdr, i32t);
            let cur_match = self.phi(coop_hdr, i32t);
            let my_i = self.bin(coop_hdr, Bin::Add, iter_k, lane);
            let in_range = self.cmp(coop_hdr, pred::IULT, my_i, eff_limit);
            let safe_i = self.select(coop_hdr, in_range, my_i, k0);
            let safe_idx = self.bin(coop_hdr, Bin::Add, safe_i, m.base);
            let scaled = self.bin(coop_hdr, Bin::Mul, safe_idx, k176);
            let addr = self.bin(coop_hdr, Bin::Add, scaled, k64);
            let raw = self.emit_dx_op(
                coop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                ret_load_ty,
                139,
                &[m.handle, addr, u32_undef, mask3, align4],
            );
            let f_s = self.extract(coop_hdr, raw, 0);
            let start = self.cast(coop_hdr, Cast::Bitcast, f_s, i32t);
            let f_l = self.extract(coop_hdr, raw, 1);
            let len = self.cast(coop_hdr, Cast::Bitcast, f_l, i32t);
            let end = self.bin(coop_hdr, Bin::Add, start, len);
            let hit_lo = self.cmp(coop_hdr, pred::IULE, start, hi_tid);
            let hit_hi = self.cmp(coop_hdr, pred::IUGT, end, lo_tid);
            let hit_nonempty = self.cmp(coop_hdr, pred::NE, len, k0);
            let hit_both = self.bin(coop_hdr, Bin::And, hit_lo, hit_hi);
            let hit_ne_both = self.bin(coop_hdr, Bin::And, hit_nonempty, hit_both);
            let hit_wave = self.bin(coop_hdr, Bin::And, in_range, hit_ne_both);
            let ballot = self.emit_dx_op(
                coop_hdr,
                "waveActiveBallot",
                Attr::NoUnwind,
                fouri32,
                116,
                &[hit_wave],
            );
            let init_mask = self.extract(coop_hdr, ballot, 0);
            let any_hit = self.cmp(coop_hdr, pred::NE, init_mask, k0);
            self.terminate(coop_hdr, Term::CondBr(any_hit, coop_inner, coop_next));

            let cur_mask = self.phi(coop_inner, i32t);
            let in_match = self.phi(coop_inner, i32t);
            let b = self.emit_dx_op(coop_inner, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[cur_mask]);
            let s = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[start, b],
            );
            let e = self.emit_dx_op(
                coop_inner,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[end, b],
            );
            let unmatched = self.cmp(coop_inner, pred::EQ, in_match, kneg1);
            let ge_s = self.cmp(coop_inner, pred::IULE, s, m.tid);
            let lt_e = self.cmp(coop_inner, pred::IUGT, e, m.tid);
            let in_span = self.bin(coop_inner, Bin::And, ge_s, lt_e);
            let hit_me = self.bin(coop_inner, Bin::And, unmatched, in_span);
            let base_k = self.bin(coop_inner, Bin::Add, iter_k, m.base);
            let cand_idx = self.bin(coop_inner, Bin::Add, base_k, b);
            let upd_match = self.select(coop_inner, hit_me, cand_idx, in_match);
            let bit = self.bin(coop_inner, Bin::Shl, k1, b);
            let rem_mask = self.bin(coop_inner, Bin::Xor, cur_mask, bit);
            self.terminate(coop_inner, Term::Br(coop_inner_latch));

            let have_bits = self.cmp(coop_inner_latch, pred::NE, rem_mask, k0);
            let still_need = self.cmp(coop_inner_latch, pred::EQ, upd_match, kneg1);
            let any_need = self.emit_dx_op(
                coop_inner_latch,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[still_need],
            );
            let keep_inner = self.bin(coop_inner_latch, Bin::And, have_bits, any_need);
            self.terminate(coop_inner_latch, Term::CondBr(keep_inner, coop_inner, coop_next));

            let next_match_outer = self.phi(coop_next, i32t);
            let next_k = self.bin(coop_next, Bin::Add, iter_k, k32);
            let more_items = self.cmp(coop_next, pred::IULT, next_k, eff_limit);
            let outer_need = self.cmp(coop_next, pred::EQ, next_match_outer, kneg1);
            let outer_any_need = self.emit_dx_op(
                coop_next,
                "waveAnyTrue",
                Attr::NoUnwind,
                i1t,
                113,
                &[outer_need],
            );
            let keep_outer = self.bin(coop_next, Bin::And, more_items, outer_any_need);
            self.terminate(coop_next, Term::CondBr(keep_outer, coop_hdr, coop_exit));

            self.terminate(coop_exit, Term::Br(m.join_blk));

            self.set_phi(iter_k, vec![(k0, m.pre_blk), (next_k, coop_next)]);
            self.set_phi(
                cur_match,
                vec![(kneg1, m.pre_blk), (next_match_outer, coop_next)],
            );
            self.set_phi(
                cur_mask,
                vec![(init_mask, coop_hdr), (rem_mask, coop_inner_latch)],
            );
            self.set_phi(
                in_match,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                next_match_outer,
                vec![(cur_match, coop_hdr), (upd_match, coop_inner_latch)],
            );
            self.set_phi(
                V::Inst(m.res_phi),
                vec![(next_match_outer, coop_exit), (kneg1, m.pre_blk)],
            );
            for old in [m.hdr, m.latch_blk, m.found_blk, m.miss_blk] {
                self.blocks[old].term = Some(Term::Ret);
                self.blocks[old].phis.clear();
                self.blocks[old].body.clear();
            }
        }
        true
    }

    /// [`REUSE`]: hoists duplicate pure `createHandleFromHeap` / `annotateHandle`
    /// chains across sibling branches to their lowest common dominator when all
    /// operands already dominate that block, then lets `merge()` deduplicate them.
    fn hoist_heap_handles(&mut self) -> bool {
        let effects = self.effects();
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(&effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) | Op::Extract(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    self.is_host_table_read(id)
                        || (f.attr == Some(Attr::ReadNone)
                            && (f.name != "dx.op.createHandleFromHeap"
                                || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mut total_heap_handles = 0usize;
        for blk in &self.blocks {
            for &id in &blk.body {
                let is_uniform_heap = matches!(
                    &self.insts[id as usize].op,
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                );
                if is_uniform_heap {
                    total_heap_handles += 1;
                }
                if !needed[id as usize] && (is_uniform_heap || self.is_host_table_read(id)) {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        // On AMD RDNA pixel shaders with >10 heap handles, cap handle hoisting so
        // dozens of descriptors do not pin in Block 0 and overflow 106 SGPRs (`G5`, ReVIctory).
        let cap_handle_hoist = self.cap_heap_handle_hoist && total_heap_handles > 10;
        let is_handle_call = |inst: &Inst, funcs: &[Func]| -> bool {
            matches!(
                &inst.op,
                Op::Call(f, _)
                    if matches!(
                        funcs[*f as usize].name.as_str(),
                        "dx.op.createHandleFromHeap" | "dx.op.annotateHandle"
                    )
            )
        };
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..24 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: FxHashMap<Key, usize> = FxHashMap::default();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = self.key_of(&self.insts[id as usize]) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut handles_in_blk = vec![0usize; n];
            if cap_handle_hoist {
                for &b in &tree.order {
                    handles_in_blk[b] = self.blocks[b]
                        .body
                        .iter()
                        .filter(|&&id| {
                            matches!(
                                &self.insts[id as usize].op,
                                Op::Call(f, _)
                                    if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                            )
                        })
                        .count();
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs.iter().skip(1).fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                if cap_handle_hoist && is_handle_call(&self.insts[rep as usize], &self.funcs) {
                    let max_delta = occs
                        .iter()
                        .map(|&(b, _)| depth[b].saturating_sub(depth[lca]))
                        .max()
                        .unwrap_or(0);
                    if lca == 0 || max_delta > 2 || handles_in_blk[lca] >= 6 {
                        continue;
                    }
                }
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                if cap_handle_hoist
                    && matches!(
                        &self.insts[rep as usize].op,
                        Op::Call(f, _)
                            if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    )
                {
                    handles_in_blk[lca] += 1;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name == "annotateHandle" {
                UsageCall::Annotate
            } else if name == "discard" {
                UsageCall::Discard
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("rawBufferStore")
                || name.starts_with("rawBufferVectorStore")
                || name.starts_with("bufferStore")
                || name.starts_with("textureStore")
                || name.starts_with("atomic")
                || name.starts_with("writeSamplerFeedback")
                || name == "bufferUpdateCounter"
            {
                UsageCall::UavWrite
            } else if name.starts_with("coverage") || name.starts_with("innerCoverage") {
                UsageCall::Coverage
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.native_16bit |= low16(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Annotate => {
                        u.rovs |= annotation(V::Inst(i))
                            .is_some_and(|(kind, _)| kind & 0x2000 != 0);
                    }
                    UsageCall::Atomic64 => {
                        u.atomic64 = true;
                        u.uav_writes = true;
                    }
                    UsageCall::Discard => u.discard = true,
                    UsageCall::UavWrite => u.uav_writes = true,
                    UsageCall::Coverage => u.coverage_in = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    pub(super) fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again; only remap calls still live in blocks so a later
        // drop pass never indexes past the shortened `used` vector.
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = &mut self.insts[i as usize].op {
                    *f = new[*f as usize];
                }
            }
        }
            for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    /// Like [`Module::bounded_memo`], for an `i32` register value holding `float_ty`
    /// bits (through `bitcast`, `select`, or `i32` bit-pattern constants; `VIctory-SandBar` `082561de`).
    fn bounded_bits(
        &self,
        v: V,
        float_ty: Ty,
        depth: u32,
        joins: bool,
        budget: &mut u32,
        memo: &mut Vec<(u32, Option<f32>)>,
    ) -> Option<f32> {
        if let Some((32, bits)) = self.int_k(v) {
            let k = f32::from_bits(bits as u32);
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(j) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(*y) == float_ty => {
                self.bounded_memo(*y, depth, joins, budget, memo)
            }
            Op::Select(_, a, b) => Some(
                self.bounded_bits(*a, float_ty, depth, joins, budget, memo)?
                    .max(self.bounded_bits(*b, float_ty, depth, joins, budget, memo)?),
            ),
            _ => None,
        }
    }

    /// Whether `a` and `b` denote values with identical magnitude (and therefore
    /// identical zero / Inf / NaN status), unwrapping bitcasts, float negation
    /// (`fsub -0.0, x`), and `FAbs` emitted before CSE runs (`VIctory-SandBar` `1fbfc399`).
    pub(crate) fn same_magnitude_source(&self, a: V, b: V) -> bool {
        fn peel(m: &Module, mut v: V) -> V {
            for _ in 0..8 {
                let V::Inst(i) = v else { break };
                match &m.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => v = *inner,
                    Op::Bin(Bin::Sub, lhs, rhs)
                        if m.float_k(*lhs).is_some_and(|k| k.to_bits() == 0x8000_0000) =>
                    {
                        v = *rhs;
                    }
                    Op::Call(func, args)
                        if m.funcs[*func as usize].name == "dx.op.unary.f32"
                            && args.len() == 2
                            && m.int_k(args[0]).is_some_and(|(_, code)| code == 6) =>
                    {
                        v = args[1];
                    }
                    _ => break,
                }
            }
            v
        }
        peel(self, a) == peel(self, b)
    }

    fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }

    fn float_const_k(&self, v: V) -> Option<f32> {
        self.float_bits_k(v).map(f32::from_bits)
    }

    /// [`FINITE_MUL`] (`27-cnf-kittygasm`): eliminates or narrows `v_mul_legacy_f32`
    /// zero-guards (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float
    /// interval analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is
    /// either impossible or unobservable at every use (accounting for host FTZ).
    fn simplify_legacy_mul(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    let no_neg_zero =
                        bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero,
                    }
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                !self.no_nan || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero
                    && (!self.no_nan
                        || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
        }

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut bounds = vec![FBound::UNKNOWN; n_insts];
        let mut computed = vec![false; n_insts];

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let corners = [
                f64::from(a.lo) * f64::from(b.lo),
                f64::from(a.lo) * f64::from(b.hi),
                f64::from(a.hi) * f64::from(b.lo),
                f64::from(a.hi) * f64::from(b.hi),
            ];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (!a.can_be_neg() && !b.can_be_neg())
                    || (a.hi < 0.0 && b.hi < 0.0);
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
            let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let t_ok = match t {
                V::Inst(ti) => matches!(m.insts[ti as usize].op, Op::Cast(Cast::Bitcast, _)),
                _ => matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)),
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op else {
                return None;
            };
            let inner = if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                m1
            } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                m2
            } else {
                return None;
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                let V::Inst(bi) = iv else { return false };
                matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                (matches_arg(inner, fargs[1]) && m.float_bits_k(fargs[2]) == Some(0))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let ty = self.insts[p as usize].ty;
                if is_float_ty(self, ty)
                    && let Op::Phi(ref inc) = self.insts[p as usize].op
                    && !inc.is_empty()
                {
                    let mut acc: Option<FBound> = None;
                    let mut all_ready = true;
                    for &(v, _) in inc {
                        if let V::Inst(vi) = v
                            && !computed[vi as usize]
                        {
                            all_ready = false;
                            break;
                        }
                        let vb = get_bound(self, &bounds, v);
                        acc = Some(match acc {
                            Some(cur) => cur.join(vb),
                            None => vb,
                        });
                    }
                    if all_ready && let Some(ab) = acc {
                        bounds[p as usize] = ab;
                    }
                }
                computed[p as usize] = true;
            }
            for &i in &self.blocks[b].body {
                let ty = self.insts[i as usize].ty;
                if is_float_ty(self, ty) {
                    let bnd = match &self.insts[i as usize].op {
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if bits <= 64 => {
                                let hi = if bits == 64 {
                                    u64::MAX as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if (1..=64).contains(&bits) => {
                                let (lo, hi) = if bits == 64 {
                                    (i64::MIN as f32, i64::MAX as f32)
                                } else {
                                    (-(1i64 << (bits - 1)) as f32, ((1i64 << (bits - 1)) - 1) as f32)
                                };
                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            add_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            let neg_b = FBound {
                                lo: -bb.hi,
                                hi: -bb.lo,
                                no_nan: bb.no_nan,
                                no_neg_zero: bb.is_nonzero(),
                            };
                            if self.float_bits_k(*a) == Some(0x8000_0000) {
                                neg_b
                            } else {
                                add_bound(ba, neg_b)
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            mul_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::SDiv, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            if ba.is_finite() && bb.is_finite() && bb.is_nonzero() {
                                let corners = [
                                    f64::from(ba.lo) / f64::from(bb.lo),
                                    f64::from(ba.lo) / f64::from(bb.hi),
                                    f64::from(ba.hi) / f64::from(bb.lo),
                                    f64::from(ba.hi) / f64::from(bb.hi),
                                ];
                                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
                                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
                                if lo.is_finite() && hi.is_finite() {
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || hi <= -f32::MIN_POSITIVE
                                        || (!ba.can_be_neg() && bb.lo > 0.0);
                                    FBound { lo, hi, no_nan: true, no_neg_zero }
                                } else {
                                    FBound::UNKNOWN
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Select(cond, t, f) => {
                            if let Some((is_max, a, b)) = is_max_min_zero_fixup(self, *cond, *t, *f) {
                                let mut rb = get_bound(self, &bounds, *f);
                                let ba = get_bound(self, &bounds, a);
                                let bb = get_bound(self, &bounds, b);
                                rb.no_neg_zero = if is_max {
                                    rb.lo >= f32::MIN_POSITIVE
                                        || (ba.no_neg_zero && bb.no_neg_zero)
                                        || (ba.no_neg_zero && ba.lo >= 0.0)
                                        || (bb.no_neg_zero && bb.lo >= 0.0)
                                } else {
                                    rb.hi <= -f32::MIN_POSITIVE || (ba.no_neg_zero && bb.no_neg_zero)
                                };
                                rb
                            } else {
                                get_bound(self, &bounds, *t).join(get_bound(self, &bounds, *f))
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, op) {
                                ("dx.op.unary.f32", Some(7)) => {
                                    FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                }
                                ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if !a.no_nan {
                                        FBound {
                                            lo: f32::NEG_INFINITY,
                                            hi: f32::INFINITY,
                                            no_nan: false,
                                            no_neg_zero: true,
                                        }
                                    } else if a.lo >= 0.0 {
                                        FBound { no_neg_zero: true, ..a }
                                    } else if a.hi <= 0.0 {
                                        FBound { lo: -a.hi, hi: -a.lo, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound {
                                            lo: 0.0,
                                            hi: (-a.lo).max(a.hi),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    }
                                }
                                ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: -1.0, hi: 1.0, no_nan: true, no_neg_zero: false }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.hi <= 126.0 {
                                        let (lo, hi) = (a.lo.exp2(), a.hi.exp2());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (a.lo.log2(), a.hi.log2());
                                        FBound {
                                            lo,
                                            hi,
                                            no_nan: true,
                                            no_neg_zero: lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= 0.0 {
                                        FBound {
                                            lo: a.lo.sqrt(),
                                            hi: a.hi.sqrt(),
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (1.0 / a.hi.sqrt(), 1.0 / a.lo.sqrt());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() {
                                        let (lo, hi) = (a.lo.floor(), a.hi.ceil());
                                        if lo.is_finite() && hi.is_finite() {
                                            let no_neg_zero = lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE
                                                || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                            FBound { lo, hi, no_nan: true, no_neg_zero }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let lo = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.lo.max(b.lo),
                                        (true, false) => a.lo,
                                        (false, true) => b.lo,
                                        (false, false) => f32::NEG_INFINITY,
                                    };
                                    let hi = a.hi.max(b.hi);
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let hi = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.hi.min(b.hi),
                                        (true, false) => a.hi,
                                        (false, true) => b.hi,
                                        (false, false) => f32::INFINITY,
                                    };
                                    let lo = a.lo.min(b.lo);
                                    let no_neg_zero = hi <= -f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let c = get_bound(self, &bounds, args[3]);
                                    add_bound(mul_bound(a, b), c)
                                }
                                _ => FBound::UNKNOWN,
                            }
                        }
                        _ => FBound::UNKNOWN,
                    };
                    bounds[i as usize] = bnd;
                }
                computed[i as usize] = true;
            }
        }

        let mut has_use = vec![false; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        all_nan_zero_sink[s as usize] = false;
                        all_neg_zero_insensitive[s as usize] = false;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                let op = &self.insts[j as usize].op;
                let check_use = |target: u32| -> (bool, bool) {
                    match op {
                        Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                        Op::Bin(Bin::Add, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let other = if *x == V::Inst(target) {
                                Some(*y)
                            } else if *y == V::Inst(target) {
                                Some(*x)
                            } else {
                                None
                            };
                            let nz = other.is_some_and(|o| {
                                o != V::Inst(target) && get_bound(self, &bounds, o).no_neg_zero
                            });
                            (false, nz)
                        }
                        Op::Bin(Bin::Sub, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let nz = if *x == V::Inst(target) && *y != V::Inst(target) {
                                get_bound(self, &bounds, *y).is_nonzero()
                            } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                get_bound(self, &bounds, *x).no_neg_zero
                            } else {
                                false
                            };
                            (false, nz)
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, code) {
                                ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                                    let m = args[1] == V::Inst(target);
                                    (m, m)
                                }
                                ("dx.op.unary.f32", Some(6 | 12 | 21)) if args.len() == 2 => {
                                    (false, args[1] == V::Inst(target))
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let other = if args[1] == V::Inst(target) {
                                        Some(args[2])
                                    } else if args[2] == V::Inst(target) {
                                        Some(args[1])
                                    } else {
                                        None
                                    };
                                    let pos = other.is_some_and(|o| {
                                        self.float_const_k(o)
                                            .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                                    });
                                    (pos, pos)
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let nz = args[3] == V::Inst(target)
                                        && args[1] != V::Inst(target)
                                        && args[2] != V::Inst(target)
                                        && mul_bound(
                                            get_bound(self, &bounds, args[1]),
                                            get_bound(self, &bounds, args[2]),
                                        )
                                        .no_neg_zero;
                                    (false, nz)
                                }
                                _ => (false, false),
                            }
                        }
                        _ => (false, false),
                    }
                };
                for_each_operand(op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        let (nan_sink, nz_insens) = check_use(s);
                        if !nan_sink {
                            all_nan_zero_sink[s as usize] = false;
                        }
                        if !nz_insens {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
            }
        }

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_const_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if !is_float_ty(self, self.insts[i as usize].ty)
                    || self.float_bits_k(t_v) != Some(0)
                {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };

                enum GuardKind {
                    Both(V, V),
                    SingleA,
                    SingleB,
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
                {
                    if x1 == a && x2 == b_op {
                        Some(GuardKind::Both(c1, c2))
                    } else if x1 == b_op && x2 == a {
                        Some(GuardKind::Both(c2, c1))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let Some(guard) = guard else { continue };

                let ba = get_bound(self, &bounds, a);
                let bb = get_bound(self, &bounds, b_op);

                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero = !nz_ok
                    && ((ba.can_be_pos_zero() && bb.can_be_neg())
                        || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero = !nz_ok
                    && ((bb.can_be_pos_zero() && ba.can_be_neg())
                        || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let a_zero_danger = !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                let fully_safe = sink_safe
                    || (!a_zero_danger && !b_zero_danger)
                    || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                    || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                if fully_safe {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                } else if let GuardKind::Both(cmp_a, cmp_b) = guard {
                    if !a_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }

    /// `LARP_SHADER_SPECIALIZE` (`Whiskey`): whether `handle` is the shader's user-data CBV
    /// (`b0` or PS `b1`, `USER_DATA_SPACE`).
    fn is_user_data_handle(&self, handle: V) -> bool {
        let bound = match self.call_args(handle, "dx.op.annotateHandle") {
            Some(&[_, bound, _]) => bound,
            _ => handle,
        };
        let Some(&[_, V::Const(bind), index, _]) =
            self.call_args(bound, "dx.op.createHandleFromBinding")
        else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |i: usize| {
            fields
                .get(i)
                .and_then(|&c| self.int_k(V::Const(c)))
                .map(|(_, k)| k)
        };
        let reg = field(0);
        fields.len() == 4
            && reg == field(1)
            && reg.is_some_and(|r| r == 0 || r == u64::from(PS_USER_DATA_REG))
            && field(2) == Some(u64::from(USER_DATA_SPACE))
            && field(3) == Some(2)
            && self.int_k(index).map(|(_, k)| k) == reg
    }

    fn user_dword_of(&self, v: V) -> Option<u32> {
        let &Op::Extract(read, lane) = self.op_of(v)? else {
            return None;
        };
        if lane > 3 {
            return None;
        }
        let &[_, handle, row] = self.call_args(read, "dx.op.cbufferLoadLegacy.i32")? else {
            return None;
        };
        if !self.is_user_data_handle(handle) {
            return None;
        }
        let plain = |row: V| match self.int_k(row) {
            Some((32, k)) if k < 1 << 20 => Some(k as u32),
            _ => None,
        };
        let row = match plain(row) {
            Some(k) => k,
            None => {
                let &Op::Bin(Bin::Add, a, b) = self.op_of(row)? else {
                    return None;
                };
                let (k, zero) = match (plain(a), plain(b)) {
                    (Some(k), None) => (k, b),
                    (None, Some(k)) => (k, a),
                    _ => return None,
                };
                let &Op::Extract(zread, zlane) = self.op_of(zero)? else {
                    return None;
                };
                let &[_, zhandle, zrow] = self.call_args(zread, "dx.op.cbufferLoadLegacy.i32")?
                else {
                    return None;
                };
                if zlane > 3 || !self.is_user_data_handle(zhandle) || plain(zrow).is_none() {
                    return None;
                }
                k
            }
        };
        Some(row * 4 + lane)
    }

    /// `LARP_SHADER_SPECIALIZE`, [`crate::emit::translate_assuming`]: replaces every read of
    /// an assumed user-data dword `(index, value)` with constant `value`.
    pub(crate) fn assume_user_dwords(&mut self, assumed: &[(u32, u32)]) -> u32 {
        if assumed.is_empty() {
            return 0;
        }
        let mut found: Vec<(u32, u32)> = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Some(index) = self.user_dword_of(V::Inst(i))
                    && let Some(&(_, value)) = assumed.iter().find(|a| a.0 == index)
                {
                    found.push((i, value));
                }
            }
        }
        if found.is_empty() {
            return 0;
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &(i, value) in &found {
            repl[i as usize] = Some(self.i32(value));
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&i| repl[i as usize].is_none());
        }
        self.rewrite_values(&repl);
        found.len() as u32
    }

    fn flag_of(&self, v: V, depth: u32) -> Option<u32> {
        if let Some(index) = self.user_dword_of(v) {
            return Some(index);
        }
        if depth == 0 {
            return None;
        }
        let is_k = |v: V| self.int_k(v).is_some();
        match self.op_of(v)? {
            &Op::Cmp(_, a, b) | &Op::Bin(_, a, b) => match (is_k(a), is_k(b)) {
                (false, true) => self.flag_of(a, depth - 1),
                (true, false) => self.flag_of(b, depth - 1),
                _ => None,
            },
            &Op::Cast(Cast::Trunc | Cast::ZExt | Cast::SExt, a) => self.flag_of(a, depth - 1),
            &Op::Select(c, t, f) if is_k(t) && is_k(f) => self.flag_of(c, depth - 1),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if !matches!(
                    name,
                    "dx.op.tertiary.i32" | "dx.op.binary.i32" | "dx.op.unaryBits.i32"
                ) {
                    return None;
                }
                let mut varying = args.iter().skip(1).filter(|&&a| !is_k(a));
                let one = *varying.next()?;
                varying
                    .next()
                    .is_none()
                    .then(|| self.flag_of(one, depth - 1))?
            }
            _ => None,
        }
    }

    /// `LARP_SHADER_SPECIALIZE`: user-data dwords that decide branches by themselves,
    /// sorted heaviest guarded cone first.
    pub(crate) fn flag_gates(&self) -> Vec<crate::emit::FlagGate> {
        if self.blocks.len() < 2 {
            return Vec::new();
        }
        let tree = self.dominator_tree();
        let mut under: Vec<u32> = self
            .blocks
            .iter()
            .map(|b| (b.phis.len() + b.body.len()) as u32)
            .collect();
        for &b in tree.order.iter().rev() {
            let d = tree.idom[b];
            if b != 0 && d != usize::MAX && d != b {
                under[d] += under[b];
            }
        }
        let mut gates: Vec<crate::emit::FlagGate> = Vec::new();
        let mut counted: Vec<[Vec<usize>; 2]> = Vec::new();
        for &b in &tree.order {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            let Some(index) = self.flag_of(c, 8) else {
                continue;
            };
            let at = match gates.iter().position(|g| g.index == index) {
                Some(at) => at,
                None => {
                    gates.push(crate::emit::FlagGate {
                        index,
                        branches: 0,
                        guarded: [0; 2],
                    });
                    counted.push([Vec::new(), Vec::new()]);
                    gates.len() - 1
                }
            };
            gates[at].branches += 1;
            if t == f {
                continue;
            }
            for (side, first) in [t, f].into_iter().enumerate() {
                let alone = tree.idom[first] == b && tree.preds[first].iter().all(|&q| q == b);
                let inside = counted[at][side]
                    .iter()
                    .any(|&r| Self::dominates(&tree.idom, r, first));
                if alone && !inside {
                    gates[at].guarded[side] += under[first];
                    counted[at][side].push(first);
                }
            }
        }
        gates.sort_by_key(|g| (std::cmp::Reverse(g.guarded[0] + g.guarded[1]), g.index));
        gates
    }

    fn is_undef_val(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (`15-larpception`),
    /// unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef_val(c)
                    || self.int_k(c).is_some()
                    || self.is_undef_val(t)
                    || self.is_undef_val(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef_val(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef_val(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// CFG simplification (`02-larpcity #3758` / `Mangrove`): folds degenerate
    /// `CondBr(_, t, t)`, coalesces single-predecessor unconditional fallthroughs,
    /// and threads empty phi-free trampolines while preserving critical-edge splitters.
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first
                            && phi_marks[id as usize] == phi_gen
                        {
                            ok = false;
                            break;
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
            for md in &mut self.mds {
                if let MdDef::Value(_, v) = md {
                    *v = resolve(&repl, *v);
                }
            }
        }

        any_changed
    }

    /// [`JUMPS`]: elides empty jump-only blocks (`17-revive` / `Edynu/larp-amd-rdna`).
    pub(super) fn forward(&mut self) -> bool {
        let n = self.blocks.len();
        let reached = self.reached();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let mut changed = false;
        for e in 1..n {
            let Some(Term::Br(t)) = self.blocks[e].term else {
                continue;
            };
            let empty = self.blocks[e].phis.is_empty() && self.blocks[e].body.is_empty();
            if !reached[e] || !empty || t == e || preds[e].is_empty() {
                continue;
            }
            let from = preds[e].clone();
            let twice = from.iter().enumerate().any(|(k, p)| from[..k].contains(p));
            if twice || from.iter().any(|p| preds[t].contains(p)) {
                continue;
            }
            for &p in &from {
                self.blocks[p].term = match self.blocks[p].term {
                    Some(Term::Br(_)) => Some(Term::Br(t)),
                    Some(Term::CondBr(c, a, b)) => Some(Term::CondBr(
                        c,
                        if a == e { t } else { a },
                        if b == e { t } else { b },
                    )),
                    other => other,
                };
            }
            for k in 0..self.blocks[t].phis.len() {
                let p = self.blocks[t].phis[k];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op
                    && let Some(at) = incoming.iter().position(|&(_, b)| b == e)
                {
                    let (v, _) = incoming.remove(at);
                    incoming.extend(from.iter().map(|&q| (v, q)));
                }
            }
            preds[t].retain(|&q| q != e);
            preds[t].extend(&from);
            preds[e].clear();
            changed = true;
        }
        changed
    }

    fn tail_shared(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let func = &self.funcs[*f as usize];
        let Some(name) = func.name.strip_prefix("dx.op.") else {
            return true;
        };
        func.attr == Some(Attr::NoDuplicate)
            || ["wave", "quad", "deriv", "barrier", "calculateLOD"]
                .iter()
                .any(|p| name.starts_with(p))
            || args.first().and_then(|&a| self.int_value(a)).is_none_or(|k| {
                matches!(
                    k,
                    60 | 61
                        | 64
                        | 80
                        | 81
                        | 83..=86
                        | 110..=123
                        | 165..=168
                        | 173..=175
                        | 222
                        | 244..=246
                        | 255
                )
            })
    }

    /// [`TAILS`]: copies side-entered join tails inside loops into each predecessor,
    /// rolling back all copies if finishing would exceed the 1/8 growth budget (`17-revive`).
    pub(super) fn tails(&mut self) -> usize {
        const TAILS_GROWTH: usize = 8;
        const TAILS_ROUNDS: usize = 1024;
        let mut budget = None;
        let mut before: Option<(Vec<super::Inst>, Vec<super::Block>, usize)> = None;
        let mut copied = 0;
        loop {
            let (lines, candidates) = self.tail_candidates();
            if candidates.is_empty() {
                return copied;
            }
            let budget = *budget.get_or_insert(lines + lines / TAILS_GROWTH);
            let next = candidates
                .into_iter()
                .find(|c| lines + c.lines * (c.preds.len() - 1) <= budget)
                .filter(|_| copied < TAILS_ROUNDS);
            let Some(s) = next else {
                if let Some((insts, blocks, consts)) = before {
                    self.insts = insts;
                    self.blocks = blocks;
                    for c in self.consts.drain(consts..) {
                        self.const_ids.remove(&c);
                    }
                }
                return 0;
            };
            if before.is_none() {
                before = Some((self.insts.clone(), self.blocks.clone(), self.consts.len()));
            }
            self.copy_into_predecessors(&s);
            copied += 1;
        }
    }

    fn tail_candidates(&self) -> (usize, Vec<Tail>) {
        const NONE: usize = usize::MAX;
        let n = self.blocks.len();
        if n == 0 {
            return (0, Vec::new());
        }
        let (rpo, preds, idom) = self.analyze();
        let succs = |b: usize| successors(self.blocks[b].term);
        let size = |b: usize| self.blocks[b].phis.len() + self.blocks[b].body.len() + 1;
        let lines = rpo.iter().map(|&b| size(b)).sum();
        let mut num = vec![NONE; n];
        for (k, &b) in rpo.iter().enumerate() {
            num[b] = k;
        }
        let mut kids = vec![Vec::new(); n];
        for &b in &rpo[1..] {
            kids[idom[b]].push(b);
        }
        let (mut enter, mut leave) = (vec![0usize; n], vec![0usize; n]);
        let mut clock = 1;
        let mut stack = vec![(0usize, 0usize)];
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            if let Some(&c) = kids[b].get(k) {
                top.1 += 1;
                enter[c] = clock;
                clock += 1;
                stack.push((c, 0));
            } else {
                leave[b] = clock;
                clock += 1;
                stack.pop();
            }
        }
        let dominates = |a: usize, b: usize| enter[a] <= enter[b] && leave[b] <= leave[a];
        let mut header = vec![false; n];
        let mut latch = vec![false; n];
        let mut latches = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                if dominates(s, b) {
                    header[s] = true;
                    latch[b] = true;
                    latches[s].push(b);
                } else if num[s] <= num[b] {
                    return (lines, Vec::new());
                }
            }
        }
        if !header.contains(&true) {
            return (lines, Vec::new());
        }
        let mut inner = vec![NONE; n];
        let mut outer = vec![NONE; n];
        let mut seen = vec![NONE; n];
        for &h in rpo.iter().filter(|&&h| header[h]) {
            outer[h] = inner[h];
            seen[h] = h;
            inner[h] = h;
            let mut stack = latches[h].clone();
            while let Some(x) = stack.pop() {
                if seen[x] != h {
                    seen[x] = h;
                    inner[x] = h;
                    stack.extend(&preds[x]);
                }
            }
        }
        let within = |x: usize, l: usize| {
            let mut c = inner[x];
            while c != NONE {
                if c == l {
                    return true;
                }
                c = outer[c];
            }
            false
        };
        let exit = n;
        let ends: Vec<usize> = rpo.iter().copied().filter(|&b| succs(b).is_empty()).collect();
        let mut back = Vec::new();
        let mut reached = vec![false; n + 1];
        reached[exit] = true;
        let mut stack = vec![(exit, 0usize)];
        while let Some(top) = stack.last_mut() {
            let (x, k) = *top;
            top.1 += 1;
            let next = if x == exit { ends.get(k) } else { preds[x].get(k) };
            match next {
                Some(&p) if !reached[p] => {
                    reached[p] = true;
                    stack.push((p, 0));
                }
                Some(_) => {}
                None => {
                    back.push(x);
                    stack.pop();
                }
            }
        }
        back.reverse();
        let mut rnum = vec![NONE; n + 1];
        for (k, &x) in back.iter().enumerate() {
            rnum[x] = k;
        }
        let mut ipdom = vec![NONE; n + 1];
        ipdom[exit] = exit;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &back[1..] {
                let s = succs(b);
                let to_exit = [exit];
                let outs: &[usize] = if s.is_empty() { &to_exit } else { &s };
                let mut new = NONE;
                for &p in outs {
                    if ipdom[p] == NONE {
                        continue;
                    }
                    new = if new == NONE {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while rnum[x] > rnum[y] {
                                x = ipdom[x];
                            }
                            while rnum[y] > rnum[x] {
                                y = ipdom[y];
                            }
                        }
                        x
                    };
                }
                if new != ipdom[b] {
                    ipdom[b] = new;
                    changed = true;
                }
            }
        }
        let folded_latch = |s: usize, e: usize| {
            let k = &self.blocks[e];
            latch[e] && k.phis.is_empty() && k.body.is_empty() && preds[e] == [s]
        };
        let placed = |s: usize| {
            let l = inner[s];
            s != 0
                && l != NONE
                && !header[s]
                && !latch[s]
                && succs(s).iter().all(|&t| within(t, l) && !folded_latch(s, t))
                && preds[s].iter().all(|&p| inner[p] == l)
        };
        let mut region = vec![NONE; n];
        let mut checked = vec![false; n];
        let mut found = Vec::new();
        let mut members = Vec::new();
        let mut stack = Vec::new();
        for &b in &rpo {
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            let pd = ipdom[b];
            if t == f || inner[b] == NONE || pd == NONE || pd == exit || inner[pd] != inner[b] {
                continue;
            }
            members.clear();
            stack.clear();
            stack.extend([t, f].into_iter().filter(|&s| !dominates(s, b)));
            while let Some(x) = stack.pop() {
                if x == pd || x == b || region[x] == b {
                    continue;
                }
                region[x] = b;
                members.push(x);
                stack.extend(succs(x).iter().copied().filter(|&s| !dominates(s, x)));
            }
            for &x in &members {
                if !checked[x] && preds[x].iter().any(|&p| p != b && region[p] != b) {
                    checked[x] = true;
                    if placed(x) {
                        found.push(x);
                    }
                }
            }
        }
        if found.is_empty() {
            return (lines, Vec::new());
        }
        let mut def = vec![NONE; self.insts.len()];
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def[i as usize] = b;
            }
        }
        let defined = |v: V| match v {
            V::Inst(i) => Some(def[i as usize]).filter(|&d| d != NONE),
            _ => None,
        };
        let number = |v: V| self.tail_joinable(self.type_of(v));
        let mut escapes = vec![false; n];
        let mut read_below = vec![false; n];
        for &u in &rpo {
            let blk = &self.blocks[u];
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &self.insts[p as usize].op {
                    for &(v, from) in incoming {
                        if let Some(d) = defined(v)
                            && (from != d || d == u)
                        {
                            read_below[d] = true;
                            escapes[d] |= d == u || !number(v);
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let Some(d) = defined(v)
                        && d != u
                    {
                        read_below[d] = true;
                        escapes[d] |= !number(v);
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let Some(d) = defined(c)
                && d != u
            {
                read_below[d] = true;
                escapes[d] |= !number(c);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = md
                && let Some(d) = defined(*v)
            {
                escapes[d] = true;
            }
        }
        found.retain(|&s| {
            let blk = &self.blocks[s];
            !escapes[s]
                && blk.phis.iter().all(|&p| {
                    matches!(
                        &self.insts[p as usize].op,
                        Op::Phi(incoming) if preds[s].iter().all(|q| incoming.iter().any(|x| x.1 == *q))
                    )
                })
                && !blk.body.iter().any(|&i| self.tail_shared(i))
        });
        let mut out: Vec<Tail> = found
            .into_iter()
            .map(|s| {
                let mut from = Vec::new();
                for &p in &preds[s] {
                    if !from.contains(&p) {
                        from.push(p);
                    }
                }
                Tail {
                    block: s,
                    lines: size(s),
                    preds: from,
                    read_below: read_below[s],
                }
            })
            .collect();
        out.sort_by_key(|c| (c.lines, num[c.block]));
        (lines, out)
    }

    fn copy_into_predecessors(&mut self, s: &Tail) {
        let b = s.block;
        let phis = std::mem::take(&mut self.blocks[b].phis);
        let body = std::mem::take(&mut self.blocks[b].body);
        let term = self.blocks[b].term;
        let mut copies: Vec<(usize, FxHashMap<u32, V>)> = Vec::with_capacity(s.preds.len());
        for &q in &s.preds {
            let mut map: FxHashMap<u32, V> = FxHashMap::default();
            for &p in &phis {
                if let Op::Phi(incoming) = &self.insts[p as usize].op
                    && let Some(&(v, _)) = incoming.iter().find(|x| x.1 == q)
                {
                    map.insert(p, v);
                }
            }
            let target = match self.blocks[q].term {
                Some(Term::Br(t)) if t == b => q,
                Some(Term::CondBr(c, t, f)) => {
                    let nb = self.new_block();
                    let to = |x: usize| if x == b { nb } else { x };
                    self.blocks[q].term = Some(Term::CondBr(c, to(t), to(f)));
                    nb
                }
                _ => unreachable!("a predecessor that does not branch to its successor"),
            };
            let mapped = |map: &FxHashMap<u32, V>, v: V| match v {
                V::Inst(i) => map.get(&i).copied().unwrap_or(v),
                _ => v,
            };
            for &i in &body {
                let mut op = self.insts[i as usize].op.clone();
                map_operands(&mut op, |v| mapped(&map, v));
                let ty = self.insts[i as usize].ty;
                let new = self.insts.len() as u32;
                self.insts.push(super::Inst { ty, op });
                self.blocks[target].body.push(new);
                map.insert(i, V::Inst(new));
            }
            self.blocks[target].term = match term {
                Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(mapped(&map, c), t, f)),
                other => other,
            };
            copies.push((target, map));
        }
        let mut targets: Vec<usize> = successors(term).to_vec();
        targets.dedup();
        for t in targets {
            for k in 0..self.blocks[t].phis.len() {
                let p = self.blocks[t].phis[k] as usize;
                let Op::Phi(incoming) = &self.insts[p].op else {
                    continue;
                };
                let mut joined = Vec::with_capacity(incoming.len() + copies.len());
                for &(v, from) in incoming {
                    if from != b {
                        joined.push((v, from));
                        continue;
                    }
                    for (target, map) in &copies {
                        let v = match v {
                            V::Inst(i) => map.get(&i).copied().unwrap_or(v),
                            _ => v,
                        };
                        joined.push((v, *target));
                    }
                }
                self.insts[p].op = Op::Phi(joined);
            }
        }
        if s.read_below {
            let olds: Vec<u32> = phis.iter().chain(&body).copied().collect();
            self.join_copies(&olds, &copies);
        }
    }

    fn tail_joinable(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Half
        )
    }

    fn join_copies(&mut self, olds: &[u32], copies: &[(usize, FxHashMap<u32, V>)]) {
        enum At {
            Join(u32, usize),
            Body(u32),
            Branch,
        }
        let index: FxHashMap<u32, usize> = olds.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let old = |v: V| match v {
            V::Inst(i) => index.get(&i).copied(),
            _ => None,
        };
        let (rpo, preds, _) = self.analyze();
        let mut reads: Vec<Vec<(usize, At)>> = (0..olds.len()).map(|_| Vec::new()).collect();
        for &u in &rpo {
            let blk = &self.blocks[u];
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &self.insts[p as usize].op {
                    for (k, &(v, _)) in incoming.iter().enumerate() {
                        if let Some(o) = old(v) {
                            reads[o].push((u, At::Join(p, k)));
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let Some(o) = old(v) {
                        reads[o].push((u, At::Body(i)));
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let Some(o) = old(c)
            {
                reads[o].push((u, At::Branch));
            }
        }
        let copy_at: FxHashMap<usize, usize> =
            copies.iter().enumerate().map(|(k, c)| (c.0, k)).collect();
        let n = self.blocks.len();
        for (o, uses) in reads.into_iter().enumerate() {
            if uses.is_empty() {
                continue;
            }
            let v = olds[o];
            let ty = self.insts[v as usize].ty;
            let undef = self.undef(ty);
            let mut join: Vec<Option<u32>> = vec![None; n];
            let mut asked = vec![false; n];
            let mut work = Vec::new();
            for (u, at) in &uses {
                let from = match at {
                    At::Join(p, k) => match &self.insts[*p as usize].op {
                        Op::Phi(incoming) => incoming[*k].1,
                        _ => continue,
                    },
                    _ => {
                        work.push(*u);
                        continue;
                    }
                };
                if !copy_at.contains_key(&from) {
                    work.push(from);
                }
            }
            let mut joins = Vec::new();
            while let Some(x) = work.pop() {
                if std::mem::replace(&mut asked[x], true) {
                    continue;
                }
                let mut from = preds[x].clone();
                from.sort_unstable();
                from.dedup();
                if from.len() > 1 {
                    let V::Inst(j) = self.phi(x, ty) else {
                        unreachable!()
                    };
                    join[x] = Some(j);
                    joins.push(x);
                }
                work.extend(from.into_iter().filter(|p| !copy_at.contains_key(p)));
            }
            let copied = |k: usize| copies[k].1.get(&v).copied().unwrap_or(undef);
            let start = |mut x: usize| loop {
                if let Some(j) = join[x] {
                    return V::Inst(j);
                }
                let Some(&p) = preds[x].first() else {
                    return undef;
                };
                if let Some(&k) = copy_at.get(&p) {
                    return copied(k);
                }
                x = p;
            };
            let end = |p: usize| match copy_at.get(&p) {
                Some(&k) => copied(k),
                None => start(p),
            };
            for &x in &joins {
                let incoming = preds[x].iter().map(|&p| (end(p), p)).collect();
                self.insts[join[x].unwrap() as usize].op = Op::Phi(incoming);
            }
            let mut same: FxHashMap<u32, V> = FxHashMap::default();
            let through = |same: &FxHashMap<u32, V>, mut w: V| {
                while let V::Inst(i) = w
                    && let Some(&r) = same.get(&i)
                {
                    w = r;
                }
                w
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &x in &joins {
                    let j = join[x].unwrap();
                    let Op::Phi(incoming) = &self.insts[j as usize].op else {
                        continue;
                    };
                    if same.contains_key(&j) {
                        continue;
                    }
                    let (mut one, mut many) = (None, false);
                    for &(w, _) in incoming {
                        let w = through(&same, w);
                        if w == V::Inst(j) || one == Some(w) {
                            continue;
                        }
                        if one.is_some() {
                            many = true;
                            break;
                        }
                        one = Some(w);
                    }
                    if !many {
                        same.insert(j, one.unwrap_or(undef));
                        changed = true;
                    }
                }
            }
            for &x in &joins {
                let j = join[x].unwrap();
                if same.contains_key(&j) {
                    self.blocks[x].phis.retain(|&p| p != j);
                } else if let Op::Phi(incoming) = &mut self.insts[j as usize].op {
                    incoming.iter_mut().for_each(|e| e.0 = through(&same, e.0));
                }
            }
            for (u, at) in uses {
                match at {
                    At::Join(p, k) => {
                        let from = match &self.insts[p as usize].op {
                            Op::Phi(incoming) => incoming[k].1,
                            _ => continue,
                        };
                        let w = through(&same, end(from));
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            incoming[k].0 = w;
                        }
                    }
                    At::Body(i) => {
                        let w = through(&same, start(u));
                        map_operands(&mut self.insts[i as usize].op, |x| {
                            if x == V::Inst(v) { w } else { x }
                        });
                    }
                    At::Branch => {
                        if let Some(Term::CondBr(c, t, f)) = self.blocks[u].term
                            && c == V::Inst(v)
                        {
                            let w = through(&same, start(u));
                            self.blocks[u].term = Some(Term::CondBr(w, t, f));
                        }
                    }
                }
            }
        }
    }

    /// Whether a shifted/clamped raw-buffer load run starting at `base + run_start` with
    /// byte span `span` and shift upper bound `shift_max` stays strictly below `RAW_RUN_LIMIT`
    /// without saturating a peeled 2 GiB clamp (`57-larp-more-better` `af6892c`, W11D+-3).
    pub(crate) fn raw_run_in_range(
        &self,
        base: Option<V>,
        run_start: u32,
        span: u32,
        shift_max: u64,
    ) -> bool {
        let base_max = match base {
            None => Some(0),
            Some(bv) => self.u32_max_bound(bv, 8).map(u64::from),
        };
        base_max.is_some_and(|max| {
            max.saturating_add(u64::from(run_start))
                .saturating_add(u64::from(span))
                .saturating_add(shift_max)
                <= RAW_RUN_LIMIT
        })
    }

    /// Whether `v` is a raw load from the host `SLOT_SHIFTS` table or decoded from `t252`
    /// bits `29..30` via `(entry >> 27) & 12` (values are always `0|4|8|12`).
    pub(super) fn is_slot_shifts_val(&self, mut v: V) -> bool {
        if let V::Inst(id) = v
            && let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op
        {
            let other = if self.int_k(b) == Some((32, 12)) {
                Some(a)
            } else if self.int_k(a) == Some((32, 12)) {
                Some(b)
            } else {
                None
            };
            if let Some(V::Inst(sh)) = other
                && let Op::Bin(Bin::LShr, _, sh_amt) = self.insts[sh as usize].op
                && self.int_k(sh_amt) == Some((32, 27))
            {
                return true;
            }
        }
        if let V::Inst(id) = v
            && let Op::Cast(Cast::Bitcast, inner) = self.insts[id as usize].op
        {
            v = inner;
        }
        let V::Inst(ex_id) = v else { return false };
        let Op::Extract(V::Inst(load_id), 0) = self.insts[ex_id as usize].op else {
            return false;
        };
        let Op::Call(f, args) = &self.insts[load_id as usize].op else {
            return false;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
            return false;
        }
        let Some(&V::Inst(h_id)) = args.get(1) else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[h_id as usize].op else {
            return false;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(c_id)) = aargs.get(1) else {
            return false;
        };
        let Op::Call(cf, cargs) = &self.insts[c_id as usize].op else {
            return false;
        };
        if self.funcs[*cf as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind_c)) = cargs.get(1) else {
            return false;
        };
        let Const::Aggregate(parts) = &self.consts[bind_c as usize].1 else {
            return false;
        };
        let [lower, upper, space, kind] = parts.as_slice() else {
            return false;
        };
        self.int_k(V::Const(*lower)) == Some((32, u64::from(SLOT_SHIFTS)))
            && self.int_k(V::Const(*upper)) == Some((32, u64::from(SLOT_SHIFTS)))
            && self.int_k(V::Const(*space)) == Some((32, u64::from(ROOT_CBV_SPACE)))
            && self.int_k(V::Const(*kind)) == Some((8, 0))
    }

    /// A sound unsigned `u32` upper bound on integer `v` (up to `depth` ops deep),
    /// returning `None` if unbounded (`57-larp-more-better`, W9D+-5).
    pub(crate) fn u32_max_bound(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits == 0 || bits > 32 {
            return None;
        }
        let ty_max = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let xb = self.int_bits(self.type_of(*x))?;
                if xb == 0 || xb > 32 {
                    return None;
                }
                let x_max = if xb == 32 { u32::MAX } else { (1u32 << xb) - 1 };
                Some(self.u32_max_bound(*x, next).unwrap_or(x_max).min(ty_max))
            }
            Op::Cast(Cast::Trunc, x) => {
                Some(self.u32_max_bound(*x, next).map_or(ty_max, |b| b.min(ty_max)))
            }
            Op::Bin(Bin::And, a, b) => {
                match (self.u32_max_bound(*a, next), self.u32_max_bound(*b, next)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                let union = ba | bb;
                let bound = if union == 0 {
                    0
                } else {
                    u32::MAX >> union.leading_zeros()
                };
                Some(bound.min(ty_max))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b) {
                    if sh >= u64::from(bits) {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba >> sh)
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::URem, a, b) => {
                let rem_max = if let Some((_, k)) = self.int_k(*b) {
                    (k > 0).then(|| (k as u32) - 1)
                } else {
                    self.u32_max_bound(*b, next).and_then(|bb| bb.checked_sub(1))
                };
                match (self.u32_max_bound(*a, next), rem_max) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((_, d)) = self.int_k(*b) {
                    if d == 0 {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba / (d as u32))
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_add(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_mul(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (_, sh) = self.int_k(*b)?;
                if sh >= u64::from(bits) {
                    return None;
                }
                let ba = self.u32_max_bound(*a, next)?;
                let shifted = u64::from(ba) << sh;
                (shifted <= u64::from(ty_max)).then_some(shifted as u32)
            }
            Op::Select(_, t, f) => Some(
                self.u32_max_bound(*t, next)?
                    .max(self.u32_max_bound(*f, next)?),
            ),
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return None;
                }
                let mut m = 0u32;
                for &(val, _) in inc {
                    m = m.max(self.u32_max_bound(val, next)?);
                }
                Some(m)
            }
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("threadIdInGroup") {
                    return Some(
                        if args
                            .get(1)
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, k)| k == 2)
                        {
                            63
                        } else {
                            1023
                        },
                    );
                }
                if fname.starts_with("flattenedThreadIdInGroup") {
                    return Some(1023);
                }
                if fname == "waveGetLaneIndex" {
                    return Some(127);
                }
                if fname.starts_with("binary.") && args.len() == 3 {
                    match self.int_k(args[0]) {
                        Some((_, 40)) => {
                            return match (
                                self.u32_max_bound(args[1], next),
                                self.u32_max_bound(args[2], next),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                                (None, None) => None,
                            };
                        }
                        Some((_, 39)) => {
                            return Some(
                                self.u32_max_bound(args[1], next)?
                                    .max(self.u32_max_bound(args[2], next)?),
                            );
                        }
                        _ => {}
                    }
                }
                if fname.starts_with("tertiary.")
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 52)
                {
                    let width_bound = self.u32_max_bound(args[1], next).map(|wb| {
                        if wb >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << wb) - 1
                        }
                    });
                    let val_bound = self.u32_max_bound(args[3], next).map(|vb| {
                        if let Some((_, ok)) = self.int_k(args[2])
                            && ok < 32
                        {
                            vb >> ok
                        } else {
                            vb
                        }
                    });
                    return match (width_bound, val_bound) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Number of guaranteed trailing zero bits on integer `v` (up to `depth` ops deep;
    /// `57-larp-more-better`, W9D+-5).
    pub(crate) fn even_low_bits(&self, v: V, depth: u8) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if k == 0 {
                bits.min(32)
            } else {
                k.trailing_zeros().min(bits).min(32)
            };
        }
        let V::Inst(i) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.even_low_bits(*a, next).min(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::And, a, b) => {
                self.even_low_bits(*a, next).max(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::Mul, a, b) => {
                (self.even_low_bits(*a, next) + self.even_low_bits(*b, next)).min(32)
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    (self.even_low_bits(*a, next) + sh as u32).min(32)
                } else {
                    self.even_low_bits(*a, next)
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.even_low_bits(*a, next).saturating_sub(sh as u32)
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.even_low_bits(*t, next).min(self.even_low_bits(*f, next))
            }
            Op::Phi(inc) => inc
                .iter()
                .map(|&(val, _)| self.even_low_bits(val, next))
                .min()
                .unwrap_or(0),
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.even_low_bits(*x, next),
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("binary.")
                    && args.len() == 3
                    && self
                        .int_k(args[0])
                        .is_some_and(|(_, op)| (37..=40).contains(&op))
                {
                    self.even_low_bits(args[1], next)
                        .min(self.even_low_bits(args[2], next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    fn is_handle_call_inst(&self, id: u32) -> bool {
        matches!(
            &self.insts[id as usize].op,
            Op::Call(f, _)
                if matches!(
                    self.funcs[*f as usize].name.as_str(),
                    "dx.op.createHandle"
                        | "dx.op.createHandleFromBinding"
                        | "dx.op.createHandleFromHeap"
                        | "dx.op.annotateHandle"
                )
        )
    }

    fn fixed_texture_read(&self, i: u32, no_tex_stores: bool) -> bool {
        if !no_tex_stores {
            return false;
        }
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let short = name.strip_prefix("dx.op.").unwrap_or(name);
        (short.starts_with("textureLoad.")
            || short.starts_with("sampleLevel.")
            || short.starts_with("sampleGrad.")
            || short.starts_with("sampleCmpLevelZero.")
            || short.starts_with("textureGather."))
            && args.get(1).is_some_and(|&h| self.is_ro_handle(h))
    }

    /// Epoch-3 Lever #7: Pure load-only exit-path `DEMAND-SINK` (`57-larp-more-better`, W9D+-5).
    pub(crate) fn demand_sink_exit_loads(&mut self, passes: u32) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.len() < 2 {
            return false;
        }
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let effects = self.effects();
        let pd = pressure::post_dominators(self, &tree);

        let post_dominates = |a: usize, mut b: usize| -> bool {
            let mut steps = 0usize;
            while b < n_blocks && steps <= n_blocks {
                if b == a {
                    return true;
                }
                let next = pd[b];
                if next == b {
                    break;
                }
                b = next;
                steps += 1;
            }
            false
        };

        let mut depth = vec![0u32; n_blocks];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                depth[b] = depth[tree.idom[b]] + 1;
            }
        }
        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut stack = Vec::new();
        let mut visited = vec![false; n_blocks];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                block_loops[s].push(s);
                if b != s {
                    visited[b] = true;
                    block_loops[b].push(s);
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &p in &tree.preds[cur] {
                            if !visited[p] {
                                visited[p] = true;
                                block_loops[p].push(s);
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        for l in &mut block_loops {
            l.sort_unstable();
            l.dedup();
        }

        let is_write_inst = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                _ => false,
            }
        };
        let mut block_has_write = vec![false; n_blocks];
        for &b in &tree.order {
            block_has_write[b] = self.blocks[b]
                .body
                .iter()
                .any(|&id| is_write_inst(self, id));
        }

        let ff = self.fixed_funcs();
        let fixed_every = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let fixed_tex = (passes & FIXED != 0).then(|| !self.stores_to_textures());
        let is_demand_sinkable_load = |m: &Self, id: u32| -> bool {
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return false;
            };
            if effects[*f as usize] != Effect::Reads {
                return false;
            }
            let name = m.funcs[*f as usize].name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            let ok_op = short.starts_with("rawBufferLoad")
                || short.starts_with("bufferLoad")
                || short.starts_with("textureLoad")
                || (short.starts_with("sampleLevel")
                    && args.first().and_then(|&a| m.int_value(a)) == Some(62));
            if !ok_op {
                return false;
            }
            args.get(1).is_some_and(|&h| m.is_ro_handle(h))
                || fixed_every.is_some_and(|every| m.fixed_read(id, every, &ff))
                || fixed_tex.is_some_and(|no_tex| m.fixed_texture_read(id, no_tex))
        };

        let mut use_sites: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n_insts];
        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(op_id) = v
                            && (op_id as usize) < n_insts
                        {
                            use_sites[op_id as usize].push((u32::MAX, pred_b));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && (op_id as usize) < n_insts
                    {
                        use_sites[op_id as usize].push((id, b));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c_id), _, _)) = self.blocks[b].term
                && (c_id as usize) < n_insts
            {
                use_sites[c_id as usize].push((u32::MAX, b));
            }
        }

        let path_has_write = |b: usize, lca: usize| -> bool {
            let mut seen = vec![false; n_blocks];
            let mut work: Vec<usize> = tree.preds[lca].clone();
            while let Some(cur) = work.pop() {
                if cur == b || seen[cur] {
                    continue;
                }
                seen[cur] = true;
                if block_has_write[cur] {
                    return true;
                }
                work.extend_from_slice(&tree.preds[cur]);
            }
            false
        };

        let mut moved = vec![false; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut any_moved = false;

        for &b in tree.order.iter().rev() {
            let body_len = self.blocks[b].body.len();
            let mut write_after = vec![false; body_len];
            let mut seen_w = false;
            for pos in (0..body_len).rev() {
                write_after[pos] = seen_w;
                if is_write_inst(self, self.blocks[b].body[pos]) {
                    seen_w = true;
                }
            }
            for pos in (0..body_len).rev() {
                let id = self.blocks[b].body[pos];
                if moved[id as usize] || write_after[pos] || !is_demand_sinkable_load(self, id) {
                    continue;
                }
                let direct_sites = &use_sites[id as usize];
                if direct_sites.is_empty() {
                    continue;
                }
                let mut extracts_in_b: Vec<u32> = Vec::new();
                let mut consumer_blocks: Vec<usize> = Vec::new();
                let mut abort = false;
                for &(uid, ub) in direct_sites {
                    if ub == b {
                        if uid != u32::MAX
                            && matches!(self.insts[uid as usize].op, Op::Extract(V::Inst(src), _) if src == id)
                        {
                            if !extracts_in_b.contains(&uid) {
                                extracts_in_b.push(uid);
                            }
                            for &(_, eub) in &use_sites[uid as usize] {
                                if eub == b {
                                    abort = true;
                                    break;
                                }
                                consumer_blocks.push(eub);
                            }
                        } else {
                            abort = true;
                        }
                    } else {
                        consumer_blocks.push(ub);
                    }
                    if abort {
                        break;
                    }
                }
                if abort || consumer_blocks.is_empty() {
                    continue;
                }
                let mut lca = consumer_blocks[0];
                let mut valid = lca < n_blocks && (lca == 0 || tree.idom[lca] != usize::MAX);
                for &ub in &consumer_blocks[1..] {
                    if ub >= n_blocks || (ub != 0 && tree.idom[ub] == usize::MAX) {
                        valid = false;
                        break;
                    }
                    lca = dom_lca(lca, ub);
                }
                if !valid || lca == b || !Self::dominates(&tree.idom, b, lca) {
                    continue;
                }
                if !block_loops[lca]
                    .iter()
                    .all(|h| block_loops[b].binary_search(h).is_ok())
                {
                    continue;
                }
                let lca_can_repeat_without_b = {
                    let mut seen = vec![false; n_blocks];
                    let mut stack: Vec<usize> = successors(self.blocks[lca].term).to_vec();
                    let mut repeats = false;
                    while let Some(cur) = stack.pop() {
                        if cur == lca {
                            repeats = true;
                            break;
                        }
                        if cur == b || cur >= n_blocks || seen[cur] {
                            continue;
                        }
                        seen[cur] = true;
                        stack.extend(successors(self.blocks[cur].term).iter().copied());
                    }
                    repeats
                };
                if lca_can_repeat_without_b {
                    continue;
                }
                if post_dominates(lca, b) {
                    continue;
                }
                if path_has_write(b, lca) {
                    continue;
                }
                extracts_in_b.sort_by_key(|eid| {
                    self.blocks[b]
                        .body
                        .iter()
                        .position(|x| x == eid)
                        .unwrap_or(usize::MAX)
                });
                moved[id as usize] = true;
                for &eid in &extracts_in_b {
                    moved[eid as usize] = true;
                }
                let mut group = Vec::with_capacity(1 + extracts_in_b.len());
                group.push(id);
                group.extend(extracts_in_b);
                for x in group.into_iter().rev() {
                    prepend[lca].push(x);
                }
                any_moved = true;
            }
        }

        if !any_moved {
            return false;
        }
        for b in 0..n_blocks {
            if !self.blocks[b].body.is_empty() {
                self.blocks[b].body.retain(|&id| !moved[id as usize]);
            }
        }
        for (b, mut items) in prepend.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            items.reverse();
            let old = std::mem::take(&mut self.blocks[b].body);
            items.extend(old);
            self.blocks[b].body = items;
        }
        debug_assert!(
            self.well_formed().is_ok(),
            "demand_sink_exit_loads produced malformed SSA"
        );
        true
    }

    fn is_lca_sinkable_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        if matches!(self.types[inst.ty.0 as usize], TypeDef::Void) || self.is_handle_call_inst(id) {
            return false;
        }
        if matches!(
            crate::emit::by_hash::tune_table::current_tune().and_then(|tv| tv.sink_lca),
            Some(crate::emit::by_hash::tune_table::SinkLcaMode::CbvOnly)
        ) {
            return match &inst.op {
                Op::Extract(V::Inst(sid), _) => matches!(
                    self.insts.get(*sid as usize).map(|i| &i.op),
                    Some(Op::Call(f, args))
                        if self
                            .funcs
                            .get(*f as usize)
                            .is_some_and(|func| func.name.starts_with("dx.op.cbufferLoadLegacy."))
                            && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
                ),
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    name.starts_with("dx.op.cbufferLoadLegacy.")
                        && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
                }
                _ => false,
            };
        }
        match &inst.op {
            Op::Bin(
                Bin::Add
                | Bin::Sub
                | Bin::Shl
                | Bin::LShr
                | Bin::AShr
                | Bin::And
                | Bin::Or
                | Bin::Xor,
                a,
                b,
            ) => {
                self.int_bits(inst.ty).is_some()
                    || !matches!(a, V::Inst(_))
                    || !matches!(b, V::Inst(_))
            }
            Op::Bin(Bin::Mul, a, b) => !matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_)),
            Op::Bin(Bin::SDiv, a, b) => {
                self.int_bits(inst.ty).is_none()
                    && (!matches!(a, V::Inst(_)) || !matches!(b, V::Inst(_)))
            }
            Op::Cast(_, _) => true,
            Op::Cmp(_, a, b) => {
                self.int_bits(self.type_of(*a)).is_some()
                    || !matches!(a, V::Inst(_))
                    || !matches!(b, V::Inst(_))
            }
            Op::Select(_, t, f) => {
                self.int_bits(inst.ty).is_some()
                    || (!matches!(t, V::Inst(_)) && !matches!(f, V::Inst(_)))
            }
            Op::Extract(V::Inst(sid), _) => matches!(
                self.insts.get(*sid as usize).map(|i| &i.op),
                Some(Op::Call(f, args))
                    if self
                        .funcs
                        .get(*f as usize)
                        .is_some_and(|func| func.name.starts_with("dx.op.cbufferLoadLegacy."))
                        && args.get(2).is_some_and(|&row| self.int_k(row).is_some())
            ),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short == "createHandle" {
                    return false;
                }
                if short.starts_with("cbufferLoadLegacy.") {
                    return args.get(2).is_some_and(|&row| self.int_k(row).is_some());
                }
                if short == "binary.i32" {
                    return args.len() == 3
                        && self
                            .int_k(args[0])
                            .is_some_and(|(_, op)| matches!(op, 37..=40));
                }
                if short.starts_with("unaryBits.")
                    || short.starts_with("isSpecialFloat.")
                    || matches!(short, "legacyF16ToF32" | "legacyF32ToF16")
                {
                    return true;
                }
                if short.starts_with("unary.") {
                    // Exclude quad derivatives (DerivCoarseX/Y=83..84, DerivFineX/Y=85..86).
                    return !args
                        .first()
                        .and_then(|&a| self.int_k(a))
                        .is_some_and(|(_, op)| matches!(op, 83..=86));
                }
                false
            }
            _ => false,
        }
    }

    /// Expanded 2-pass dominator-tree LCA sinking of pure `<=1` VGPR-operand ops
    /// and constant-row CBV loads (`LARP_SHADER_SINK_LCA`; `57-larp-more-better`, W9D+-5).
    fn sink_to_lca(&mut self) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        if tree.order.len() < 2 {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut depth = vec![0u32; n_blocks];
        for &b in &tree.order {
            if b != 0 && tree.idom[b] != usize::MAX {
                depth[b] = depth[tree.idom[b]] + 1;
            }
        }
        let mut block_loops: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut stack = Vec::new();
        let mut visited = vec![false; n_blocks];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if !Self::dominates(&tree.idom, s, b) {
                    continue;
                }
                visited.fill(false);
                visited[s] = true;
                block_loops[s].push(s);
                if b != s {
                    visited[b] = true;
                    block_loops[b].push(s);
                    stack.push(b);
                    while let Some(cur) = stack.pop() {
                        for &p in &tree.preds[cur] {
                            if !visited[p] {
                                visited[p] = true;
                                block_loops[p].push(s);
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        for l in &mut block_loops {
            l.sort_unstable();
            l.dedup();
        }
        let moved = self.sink_to_lca_pass(&tree, &depth, &block_loops);
        if moved {
            self.sink_to_lca_pass(&tree, &depth, &block_loops);
        }
        moved
    }

    fn sink_to_lca_pass(&mut self, tree: &Tree, depth: &[u32], block_loops: &[Vec<usize>]) -> bool {
        let dom_lca = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let n_insts = self.insts.len();
        let n_blocks = self.blocks.len();
        let mut use_sites: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n_insts];

        for &b in &tree.order {
            for &id in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[id as usize].op {
                    for &(v, pred_b) in inc {
                        if let V::Inst(op_id) = v
                            && (op_id as usize) < n_insts
                        {
                            use_sites[op_id as usize].push((u32::MAX, pred_b));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && (op_id as usize) < n_insts
                    {
                        use_sites[op_id as usize].push((id, b));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c_id), _, _)) = self.blocks[b].term
                && (c_id as usize) < n_insts
            {
                use_sites[c_id as usize].push((u32::MAX, b));
            }
        }

        let mut moved = vec![false; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut any_moved = false;

        for &b in tree.order.iter().rev() {
            for &id in self.blocks[b].body.iter().rev() {
                if !self.is_lca_sinkable_op(id) {
                    continue;
                }
                let sites = &use_sites[id as usize];
                if sites.is_empty() {
                    continue;
                }
                let mut lca = sites[0].1;
                let mut valid = lca < n_blocks && (lca == 0 || tree.idom[lca] != usize::MAX);
                for &(_, ub) in &sites[1..] {
                    if ub >= n_blocks || (ub != 0 && tree.idom[ub] == usize::MAX) {
                        valid = false;
                        break;
                    }
                    lca = dom_lca(lca, ub);
                }
                if !valid || lca == b || !Self::dominates(&tree.idom, b, lca) {
                    continue;
                }
                if !block_loops[lca]
                    .iter()
                    .all(|h| block_loops[b].binary_search(h).is_ok())
                {
                    continue;
                }
                moved[id as usize] = true;
                prepend[lca].push(id);
                any_moved = true;

                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(op_id) = v
                        && (op_id as usize) < n_insts
                    {
                        for (user, ub) in &mut use_sites[op_id as usize] {
                            if *user == id {
                                *ub = lca;
                            }
                        }
                    }
                });
            }
        }

        if !any_moved {
            return false;
        }
        for &b in &tree.order {
            if self.blocks[b].body.iter().any(|&id| moved[id as usize]) {
                self.blocks[b].body.retain(|&id| !moved[id as usize]);
            }
            if !prepend[b].is_empty() {
                prepend[b].reverse();
                let mut new_body = Vec::with_capacity(prepend[b].len() + self.blocks[b].body.len());
                new_body.extend_from_slice(&prepend[b]);
                new_body.extend_from_slice(&self.blocks[b].body);
                self.blocks[b].body = new_body;
            }
        }
        true
    }
}

struct Tail {
    block: usize,
    lines: usize,
    preds: Vec<usize>,
    read_below: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn instruction(m: &Module, v: V) -> &Op {
        let V::Inst(i) = v else {
            panic!("expected an instruction")
        };
        &m.insts[i as usize].op
    }

    fn calls(m: &Module, b: usize, name: &str) -> Vec<V> {
        m.blocks[b]
            .body
            .iter()
            .copied()
            .map(V::Inst)
            .filter(|&v| m.call_args(v, name).is_some())
            .collect()
    }

    #[test]
    fn guarded_selects_fold_through_shared_arithmetic_in_either_arm() {
        for holds in [true, false] {
            let mut m = Module::default();
            let (entry, left, right) = (m.new_block(), m.new_block(), m.new_block());
            let i32t = m.int(32);
            let ptr = m.global("varying", i32t, 3);
            let x = m.load(entry, ptr);
            let zero = m.i32(0);
            let one = m.i32(1);
            let two = m.i32(2);
            let guard = m.cmp(entry, pred::NE, x, zero);
            let choose_path = m.cmp(entry, pred::IUGT, x, two);
            let inner = m.select(entry, guard, x, one);
            let sum = m.bin(entry, Bin::Add, inner, two);
            m.terminate(entry, Term::CondBr(choose_path, left, right));
            let mut results = Vec::new();
            for (b, op) in [(left, Bin::Mul), (right, Bin::Sub)] {
                let v = m.bin(b, op, sum, x);
                let (yes, no) = if holds { (v, x) } else { (x, v) };
                let result = m.select(b, guard, yes, no);
                m.store(b, ptr, result);
                m.terminate(b, Term::Ret);
                results.push(result);
            }
            let values = [0, 1, 2, 3, 0x8000_0000, u32::MAX];
            let evaluate = |m: &Module| {
                values.map(|x| {
                    results
                        .iter()
                        .map(|&v| eval_integer(m, v, x))
                        .collect::<Vec<_>>()
                })
            };
            let expected = evaluate(&m);
            m.optimise(GUARDS | DEAD);

            let chosen = if holds { x } else { one };
            assert!(matches!(instruction(&m, sum), Op::Bin(Bin::Add, v, _) if *v == chosen));
            assert!(matches!(inner, V::Inst(i) if !m.blocks[entry].body.contains(&i)));
            assert_eq!(evaluate(&m), expected);
        }
    }

    #[test]
    fn guarded_selects_preserve_different_demands_effects_and_loop_edges() {
        for consumer in 0..6 {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let ptr = s.m.global("varying", s.t.i32, 3);
            let x = s.m.load(entry, ptr);
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let guard = s.m.cmp(entry, pred::NE, x, zero);
            let other_guard = s.m.cmp(entry, pred::SGT, x, one);
            let inner = s.m.select(entry, guard, x, one);
            let sum = s.m.bin(entry, Bin::Add, inner, one);
            let result = s.m.select(entry, guard, sum, x);
            s.m.store(entry, ptr, result);
            let end = match consumer {
                0 => {
                    let result = s.m.select(entry, guard, x, sum);
                    s.m.store(entry, ptr, result);
                    entry
                }
                1 => {
                    let result = s.m.select(entry, other_guard, sum, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                2 => {
                    s.m.store(entry, ptr, sum);
                    entry
                }
                3 => {
                    let lane = s.op(
                        entry,
                        "waveReadLaneAt.i32",
                        Attr::NoUnwind,
                        s.t.i32,
                        117,
                        &[sum, zero],
                    );
                    let result = s.m.select(entry, guard, lane, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                4 => {
                    let float = s.m.cast(entry, Cast::Bitcast, sum, s.t.f32);
                    let deriv = s.op(entry, "unary.f32", Attr::ReadNone, s.t.f32, 83, &[float]);
                    let bits = s.m.cast(entry, Cast::Bitcast, deriv, s.t.i32);
                    let result = s.m.select(entry, guard, bits, x);
                    s.m.store(entry, ptr, result);
                    entry
                }
                _ => {
                    let (header, exit) = (s.m.new_block(), s.m.new_block());
                    s.m.terminate(entry, Term::Br(header));
                    let p = s.m.phi(header, s.t.i32);
                    let next = s.m.select(header, guard, sum, p);
                    s.m.set_phi(p, vec![(sum, entry), (next, header)]);
                    s.m.terminate(header, Term::CondBr(other_guard, header, exit));
                    s.m.store(exit, ptr, p);
                    exit
                }
            };
            s.m.terminate(end, Term::Ret);
            s.m.optimise(GUARDS | DEAD);
            assert!(matches!(instruction(&s.m, sum), Op::Bin(Bin::Add, v, _) if *v == inner));
            assert!(matches!(inner, V::Inst(i) if s.m.blocks[entry].body.contains(&i)));
        }
    }

    // Evaluate the small integer graphs emitted by the classification and
    // lane-count tests. A load represents the varying input value.
    fn eval_integer(m: &Module, v: V, input: u32) -> u32 {
        if let Some((_, k)) = m.int_k(v) {
            return k as u32;
        }
        let eval = |v| eval_integer(m, v, input);
        match instruction(m, v) {
            Op::Load(_) => input,
            &Op::Cast(Cast::Bitcast, x) => eval(x),
            &Op::Bin(op, a, b) => {
                let (a, b) = (eval(a), eval(b));
                match op {
                    Bin::Add => a.wrapping_add(b),
                    Bin::Sub => a.wrapping_sub(b),
                    Bin::Mul => a.wrapping_mul(b),
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    Bin::Xor => a ^ b,
                    Bin::LShr => a >> b,
                    Bin::AShr => ((a as i32) >> b) as u32,
                    Bin::Shl => a << b,
                    _ => panic!("unexpected binary operation {op:?}"),
                }
            }
            &Op::Cmp(p, a, b) => {
                let (a, b) = (eval(a), eval(b));
                u32::from(match p {
                    pred::EQ => a == b,
                    pred::NE => a != b,
                    pred::IUGE => a >= b,
                    pred::IULT => a < b,
                    _ => panic!("unexpected comparison {p}"),
                })
            }
            &Op::Select(c, a, b) => eval(if eval(c) != 0 { a } else { b }),
            Op::Call(_, args) => match eval(args[0]) {
                code @ 8..=11 => {
                    let f = f32::from_bits(eval(args[1]));
                    u32::from(match code {
                        8 => f.is_nan(),
                        9 => f.is_infinite(),
                        10 => f.is_finite(),
                        11 => f.is_normal(),
                        _ => unreachable!(),
                    })
                }
                31 => eval(args[1]).count_ones(),
                40 => eval(args[1]).min(eval(args[2])),
                op @ (51 | 52) => {
                    let offset = eval(args[2]) & 31;
                    let width = (eval(args[1]) & 31).min(32 - offset);
                    if width == 0 {
                        0
                    } else {
                        let mask = (1u32 << width) - 1;
                        let field = (eval(args[3]) >> offset) & mask;
                        if op == 51 && field >> (width - 1) != 0 {
                            field | !mask
                        } else {
                            field
                        }
                    }
                }
                code => panic!("unexpected DXIL opcode {code}"),
            },
            op => panic!("unexpected instruction {op:?}"),
        }
    }

    #[test]
    fn every_f32_class_mask_matches_the_gcn_bits() {
        use crate::emit::lower::emit_float_class;

        let cases: [&[u32]; 10] = [
            &[0x7f80_0001, 0xffbf_ffff],
            &[0x7fc0_0000, 0xffff_ffff],
            &[0xff80_0000],
            &[0x8080_0000, 0xff7f_ffff],
            &[0x8000_0001, 0x807f_ffff],
            &[0x8000_0000],
            &[0],
            &[1, 0x007f_ffff],
            &[0x0080_0000, 0x7f7f_ffff],
            &[0x7f80_0000],
        ];
        for native in [false, true] {
            let mut s = Shader::new(false);
            let block = s.entry;
            let ptr = s.m.global("bits", s.t.i32, 3);
            let x = s.m.load(block, ptr);
            for mask in 0..=0x3ff {
                let mask_value = s.m.i32(mask | 0xffff_fc00);
                let result = emit_float_class(&mut s, block, x, mask_value, false, native);
                for (class, bits) in cases.iter().enumerate() {
                    for &bits in *bits {
                        assert_eq!(
                            eval_integer(&s.m, result, bits),
                            mask >> class & 1,
                            "mask={mask:#05x}, bits={bits:#010x}, native={native}"
                        );
                    }
                }
            }
            let special = calls(&s.m, block, "dx.op.isSpecialFloat.f32");
            assert_eq!(special.is_empty(), !native);
        }
    }

    #[test]
    fn f16_round_trip_folds_only_the_widening_use_and_only_with_fast_fp() {
        for fast in [false, true] {
            let mut s = Shader::new(false);
            s.m.set_fast_fp(fast);
            let b = s.entry;
            let float = s.m.global("f", s.t.f32, 3);
            let bits = s.m.global("i", s.t.i32, 3);
            let x = s.m.load(b, float);
            let old = s.m.load(b, bits);
            let half = s.op(b, "legacyF32ToF16", Attr::ReadNone, s.t.i32, 130, &[x]);
            let lo = s.m.i32(0xffff);
            let hi = s.m.i32(0xffff_0000);
            let shift = s.m.i32(16);
            let old_hi = s.m.bin(b, Bin::And, old, hi);
            let packed_lo = s.m.bin(b, Bin::Or, old_hi, half);
            let mask_lo = s.m.bin(b, Bin::And, packed_lo, lo);
            let old_lo = s.m.bin(b, Bin::And, lo, old);
            let new_hi = s.m.bin(b, Bin::Shl, half, shift);
            let packed_hi = s.m.bin(b, Bin::Or, new_hi, old_lo);
            let high = s.m.bin(b, Bin::LShr, packed_hi, shift);
            let unsafe_mix = s.m.bin(b, Bin::Or, old, half);
            let wrong_shift = s.m.i32(15);
            let wrong_high = s.m.bin(b, Bin::LShr, packed_hi, wrong_shift);
            for h in [half, packed_lo, mask_lo, high, unsafe_mix, wrong_high] {
                let widened = s.op(b, "legacyF16ToF32", Attr::ReadNone, s.t.f32, 131, &[h]);
                s.m.store(b, float, widened);
            }
            s.m.store(b, bits, packed_hi);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD | INT_RANGE | IDIOMS);
            let kept = calls(&s.m, b, "dx.op.legacyF16ToF32");
            assert_eq!(kept.len(), if fast { 2 } else { 6 });
            let stored: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            assert_eq!(
                stored.iter().filter(|&&v| v == x).count(),
                if fast { 4 } else { 0 }
            );
            assert_eq!(stored.last(), Some(&packed_hi));
            assert_eq!(calls(&s.m, b, "dx.op.legacyF32ToF16"), [half]);
        }
    }

    fn count_low_ones(s: &mut Shader, b: usize, x: V, saturate: bool) -> V {
        let n31 = s.m.i32(31);
        let shift = s.m.bin(b, Bin::And, x, n31);
        let one = s.m.i32(1);
        let shifted = s.m.bin(b, Bin::Shl, one, shift);
        let mut bits = s.m.bin(b, Bin::Sub, shifted, one);
        if saturate {
            let n32 = s.m.i32(32);
            let full = s.m.i32(u32::MAX);
            let test = s.m.cmp(b, pred::IUGE, x, n32);
            bits = s.m.select(b, test, full, bits);
        }
        s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[bits])
    }

    #[test]
    fn countbits_lane_masks_fold_at_every_boundary() {
        for bound in [31, 63, 64, u32::MAX] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("x", s.t.i32, 3);
            let input = s.m.load(b, ptr);
            let x = if bound == u32::MAX {
                input
            } else {
                let max = s.m.i32(bound);
                s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[input, max])
            };
            let zero = s.m.i32(0);
            let n32 = s.m.i32(32);
            let sub = s.m.bin(b, Bin::Sub, x, n32);
            let test = s.m.cmp(b, pred::IULT, x, n32);
            let y = s.m.select(b, test, zero, sub);
            let low = count_low_ones(&mut s, b, x, true);
            let high = count_low_ones(&mut s, b, y, true);
            let unsaturated = count_low_ones(&mut s, b, input, false);
            let sum = s.m.bin(b, Bin::Add, high, low);
            s.m.store(b, ptr, low);
            s.m.store(b, ptr, unsaturated);
            s.m.store(b, ptr, sum);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD | INT_RANGE | IDIOMS);
            let stored: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            assert!(calls(&s.m, b, "dx.op.unaryBits.i32").is_empty());
            if bound <= 64 {
                assert_eq!(stored[2], x);
            } else {
                assert_eq!(s.m.umin_limit(instruction(&s.m, stored[2])), Some((x, 64)));
            }
            for n in [0, 1, 30, 31, 32, 33, 62, 63, 64, 65, u32::MAX] {
                assert_eq!(eval_integer(&s.m, stored[0], n), n.min(bound).min(32));
                assert_eq!(eval_integer(&s.m, stored[1], n), n & 31);
                assert_eq!(eval_integer(&s.m, stored[2], n), n.min(bound).min(64));
            }
        }
    }

    #[test]
    fn uniform_lane_reads_drop_with_their_ballot_and_helper_fallback() {
        let mut s = Shader::new(true);
        let b = s.entry;
        let i32t = s.t.i32;
        let i1t = s.t.i1;
        let zero = s.m.i32(0);
        let yes = s.m.bool(true);
        let ptr = s.m.global("out", i32t, 3);
        let handle = s.user_data_handle();
        let cb_ty = s.m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cb = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cb_ty,
            59,
            &[handle, zero],
        );
        let x = s.m.extract(b, cb, 1);
        let handle = s.root_srv_handle(0);
        let loaded = raw(&mut s, b, handle, x, false);
        let loaded = s.m.extract(b, loaded, 0);
        let varied = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = s.op(b, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
        let lo = s.m.extract(b, ballot, 0);
        let hi = s.m.extract(b, ballot, 1);
        let flo = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let n32 = s.m.i32(32);
        let fhi = s.m.bin(b, Bin::Add, fhi, n32);
        let in_lo = s.m.cmp(b, pred::NE, lo, zero);
        let in_hi = s.m.cmp(b, pred::NE, hi, zero);
        let any = s.m.bin(b, Bin::Or, in_lo, in_hi);
        let lane = s.m.select(b, in_lo, flo, fhi);
        let lane = s.m.select(b, any, lane, varied);
        let helper = s.op(b, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
        for input in [loaded, varied] {
            let first = s.op(
                b,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                i32t,
                118,
                &[input],
            );
            let at = s.op(
                b,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                117,
                &[input, lane],
            );
            let picked = s.m.select(b, any, at, first);
            let guarded = s.m.select(b, helper, input, picked);
            s.m.store(b, ptr, guarded);
        }
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD | IDIOMS);
        for (name, opcode) in [
            ("dx.op.waveReadLaneFirst.i32", 118),
            ("dx.op.waveReadLaneAt.i32", 117),
        ] {
            let kept = calls(&s.m, b, name);
            assert_eq!(kept.len(), 1);
            let args = s.m.call_args(kept[0], name).unwrap();
            assert_eq!((s.m.int_value(args[0]), args[1]), (Some(opcode), varied));
        }
        assert_eq!(calls(&s.m, b, "dx.op.waveActiveBallot"), [ballot]);
        assert!(
            s.m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == loaded) })
        );
    }

    #[test]
    fn group_id_broadcast_folds_but_a_potentially_mutable_buffer_does_not() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let i32t = s.t.i32;
        let ptr = s.m.global("out", i32t, 3);
        let zero = s.m.i32(0);
        let group = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
        let n128 = s.m.i32(128);
        let x = s.m.bin(b, Bin::Mul, group, n128);
        let broadcast = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        s.m.store(b, ptr, broadcast);
        let handle = s.root_uav_handle(0);
        let loaded = raw(&mut s, b, handle, x, false);
        let loaded = s.m.extract(b, loaded, 0);
        let broadcast = s.op(
            b,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[loaded],
        );
        s.m.store(b, ptr, broadcast);
        let one = s.m.i8(1);
        let four = s.m.i32(4);
        let undef = s.m.undef(i32t);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[handle, x, undef, zero, undef, undef, undef, one, four],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(FOLD | DEAD | IDIOMS);
        assert_eq!(calls(&s.m, b, "dx.op.waveReadLaneFirst.i32"), [broadcast]);
        assert!(
            s.m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(s.m.insts[i as usize].op, Op::Store(_, v) if v == x) })
        );
    }

    #[test]
    fn quad_differences_keep_the_exact_pair_and_require_a_whole_pixel_quad() {
        for (pixel, whole, split) in [
            (true, true, false),
            (false, false, false),
            (true, false, false),
            (true, true, true),
        ] {
            let mut s = Shader::new(pixel);
            let b = s.entry;
            let p = s.m.global("out", s.t.f32, 3);
            let f = s.m.load(b, p);
            let x = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
            let lanes = std::array::from_fn::<_, 4, _>(|lane| {
                let lane = s.m.i32(lane as u32);
                let r = s.op(
                    b,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    s.t.i32,
                    122,
                    &[x, lane],
                );
                s.m.cast(b, Cast::Bitcast, r, s.t.f32)
            });
            let body = if split {
                let next = s.m.new_block();
                s.m.terminate(b, Term::Br(next));
                next
            } else {
                b
            };
            if whole {
                s.m.mark_whole_quad(b);
                s.m.mark_whole_quad(body);
            }
            let pairs = [(1, 0, 85), (2, 0, 86), (3, 2, 85), (3, 1, 86), (0, 1, 0)];
            for (a, z, _) in pairs {
                let difference = s.m.bin(body, Bin::Sub, lanes[a], lanes[z]);
                s.m.store(body, p, difference);
            }
            s.m.terminate(body, Term::Ret);
            s.m.optimise(FOLD | DEAD | IDIOMS);
            let broadcast = calls(&s.m, body, "dx.op.quadReadLaneAt.f32");
            if !whole || split {
                assert!(broadcast.is_empty());
                continue;
            }
            assert_eq!(broadcast.len(), 4);
            for (&broadcast, (_, lane, der)) in broadcast.iter().zip(pairs) {
                let &[opcode, fine, pair_lane] =
                    s.m.call_args(broadcast, "dx.op.quadReadLaneAt.f32")
                        .unwrap()
                else {
                    panic!("expected quad read");
                };
                assert_eq!(s.m.int_value(opcode), Some(122));
                assert_eq!(s.m.int_value(pair_lane), Some(lane as i64));
                let &[opcode, input] = s.m.call_args(fine, "dx.op.unary.f32").unwrap() else {
                    panic!("expected derivative");
                };
                assert_eq!(s.m.int_value(opcode), Some(der));
                assert_eq!(input, f);
            }
        }
    }

    #[test]
    fn float_phi_removes_round_trip_bitcasts_and_preserves_integer_consumers() {
        for integer_use in [false, true] {
            let mut m = Module::default();
            let (float, i32t) = (m.float(), m.int(32));
            let entry = m.new_block();
            let above = m.new_block();
            let below = m.new_block();
            let join = m.new_block();
            let floats = m.global("floats", float, 3);
            let ints = m.global("ints", i32t, 3);
            let selector = m.load(entry, ints);
            let zero = m.i32(0);
            let selector = m.cmp(entry, pred::NE, selector, zero);
            m.terminate(entry, Term::CondBr(selector, above, below));
            let f = m.load(above, floats);
            let cast = m.cast(above, Cast::Bitcast, f, i32t);
            let qnan = m.i32(0xffc0_0001);
            m.terminate(above, Term::Br(join));
            m.terminate(below, Term::Br(join));
            let p = m.phi(join, i32t);
            m.set_phi(p, vec![(cast, above), (qnan, below)]);
            let widened = m.cast(join, Cast::Bitcast, p, float);
            m.store(join, floats, widened);
            if integer_use {
                m.store(join, ints, p);
            }
            m.terminate(join, Term::Ret);
            m.optimise(DEAD | IDIOMS);
            let Op::Phi(incoming) = instruction(&m, p) else {
                unreachable!()
            };
            if integer_use {
                assert_eq!(m.type_of(p), i32t);
                assert_eq!(incoming, &[(cast, above), (qnan, below)]);
                assert!(m.blocks[above].body.iter().any(|&i| V::Inst(i) == cast));
                assert!(m.blocks[join].body.iter().any(|&i| V::Inst(i) == widened));
            } else {
                assert_eq!(m.type_of(p), float);
                assert_eq!(incoming[0], (f, above));
                assert_eq!(
                    m.f32_value(incoming[1].0).map(f32::to_bits),
                    Some(0xffc0_0001)
                );
                assert!(!m.blocks[above].body.iter().any(|&i| V::Inst(i) == cast));
                assert!(
                    matches!(m.insts[m.blocks[join].body[0] as usize].op, Op::Store(_, v) if v == p)
                );
            }
        }
    }

    #[test]
    fn float_join_cycles_preserve_exact_bits_and_propagate_integer_uses() {
        for integer_use in [false, true] {
            let mut m = Module::default();
            let (f32t, i32t) = (m.float(), m.int(32));
            let (entry, header, latch, exit) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let floats = m.global("floats", f32t, 3);
            let ints = m.global("ints", i32t, 3);
            let undef = m.undef(i32t);
            let neg_zero = m.i32(0x8000_0000);
            let zero = m.i32(0);
            let f = m.load(entry, floats);
            let bits = m.cast(entry, Cast::Bitcast, f, i32t);
            m.terminate(entry, Term::Br(header));
            let p = m.phi(header, i32t);
            let v = m.load(header, ints);
            let c = m.cmp(header, pred::NE, v, zero);
            m.terminate(header, Term::CondBr(c, latch, exit));
            let s = m.select(latch, c, p, neg_zero);
            let next = m.select(latch, c, s, undef);
            m.set_phi(p, vec![(bits, entry), (next, latch)]);
            if integer_use {
                m.store(latch, ints, s);
            }
            m.terminate(latch, Term::Br(header));
            let narrowed = m.cast(exit, Cast::Bitcast, p, f32t);
            m.store(exit, floats, narrowed);
            let store = V::Inst(*m.blocks[exit].body.last().unwrap());
            m.terminate(exit, Term::Ret);

            m.optimise(DEAD | IDIOMS);

            let expected = if integer_use { i32t } else { f32t };
            for joined in [p, s, next] {
                assert_eq!(m.type_of(joined), expected);
            }
            let Op::Phi(incoming) = instruction(&m, p) else {
                unreachable!()
            };
            let Op::Select(_, _, sign) = *instruction(&m, s) else {
                unreachable!()
            };
            let Op::Select(_, _, missing) = *instruction(&m, next) else {
                unreachable!()
            };
            assert_eq!(incoming[1], (next, latch));
            assert!(m.undef_value(missing));
            assert_eq!(m.type_of(missing), expected);
            if integer_use {
                assert_eq!(incoming[0], (bits, entry));
                assert_eq!(sign, neg_zero);
                assert!(matches!(instruction(&m, store), Op::Store(_, v) if *v == narrowed));
            } else {
                assert_eq!(incoming[0], (f, entry));
                assert_eq!(m.f32_value(sign).unwrap().to_bits(), 0x8000_0000);
                assert!(matches!(instruction(&m, store), Op::Store(_, v) if *v == p));
            }
        }
    }

    #[test]
    fn linear_block_merging_preserves_store_order_and_loop_phi_edges() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, preheader, header, latch, exit) = (
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
        );
        let ptr = m.global("memory", i32t, 3);
        let one = m.i32(1);
        let three = m.i32(3);
        let input = m.load(entry, ptr);
        m.store(entry, ptr, one);
        let first = V::Inst(*m.blocks[entry].body.last().unwrap());
        m.terminate(entry, Term::Br(preheader));
        let seed = m.phi(preheader, i32t);
        m.set_phi(seed, vec![(input, entry)]);
        m.store(preheader, ptr, seed);
        let second = V::Inst(*m.blocks[preheader].body.last().unwrap());
        m.terminate(preheader, Term::Br(header));
        let p = m.phi(header, i32t);
        let c = m.cmp(header, pred::NE, p, three);
        m.terminate(header, Term::CondBr(c, latch, exit));
        let next = m.bin(latch, Bin::Add, p, one);
        m.set_phi(p, vec![(seed, preheader), (next, latch)]);
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);

        m.merge_linear_blocks();

        assert_eq!(m.reached(), [true, false, true, true, true]);
        assert_eq!(
            m.blocks[entry]
                .body
                .iter()
                .copied()
                .map(V::Inst)
                .collect::<Vec<_>>(),
            [input, first, second]
        );
        assert!(matches!(instruction(&m, second), Op::Store(_, v) if *v == input));
        assert!(
            matches!(instruction(&m, p), Op::Phi(incoming) if incoming == &[(input, entry), (next, latch)])
        );
        assert!(matches!(m.blocks[entry].term, Some(Term::Br(to)) if to == header));
        assert!(
            matches!(m.blocks[header].term, Some(Term::CondBr(_, a, b)) if (a, b) == (latch, exit))
        );
    }

    #[test]
    fn bitfield_extract_folds_signed_unsigned_and_bounded_dynamic_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let i32t = m.int(32);
        let ptr = m.global("input", i32t, 3);
        let v = m.load(b, ptr);
        let mask31 = m.i32(31);
        let offset = m.bin(b, Bin::And, v, mask31);
        let shifted = m.bin(b, Bin::LShr, v, offset);
        let noncontiguous = m.i32(0x1d);
        let mut cases = vec![(m.bin(b, Bin::And, shifted, noncontiguous), false)];
        for width in 1..=31 {
            let mask = m.i32((1u32 << width) - 1);
            cases.push((m.bin(b, Bin::And, mask, shifted), true));
        }
        let unbounded = m.bin(b, Bin::LShr, v, v);
        let rejected = m.bin(b, Bin::And, unbounded, mask31);
        for l in 1..=31 {
            let sh = m.i32(l);
            let left = m.bin(b, Bin::Shl, v, sh);
            for r in [l - 1, l, 31] {
                let sh = m.i32(r);
                for op in [Bin::AShr, Bin::LShr] {
                    cases.push((m.bin(b, op, left, sh), r >= l));
                }
            }
        }
        m.terminate(b, Term::Ret);
        let inputs = [
            0,
            1,
            0xfedc_ba98,
            0x8000_0000,
            0x7fff_ffff,
            0xffff_ffff,
            0x8000_0001,
        ];
        let expected: Vec<_> = cases
            .iter()
            .map(|&(v, _)| inputs.map(|x| eval_integer(&m, v, x)))
            .collect();

        m.optimise(IDIOMS);

        for ((v, folded), expected) in cases.into_iter().zip(expected) {
            assert_eq!(m.call_args(v, "dx.op.tertiary.i32").is_some(), folded);
            assert_eq!(inputs.map(|x| eval_integer(&m, v, x)), expected);
        }
        assert!(matches!(instruction(&m, rejected), Op::Bin(Bin::And, ..)));
    }

    fn raw(s: &mut Shader, b: usize, handle: V, address: V, float: bool) -> V {
        let unused = s.m.undef(s.t.i32);
        let one = s.m.i8(1);
        let four = s.m.i32(4);
        let (name, ret) = if float {
            ("rawBufferLoad.f32", s.t.res_ret)
        } else {
            (
                "rawBufferLoad.i32",
                s.m.ty(TypeDef::Struct(
                    Some("dx.types.ResRet.i32".into()),
                    vec![s.t.i32; 5],
                )),
            )
        };
        s.op(
            b,
            name,
            Attr::ReadOnly,
            ret,
            139,
            &[handle, address, unused, one, four],
        )
    }

    #[test]
    fn hoists_shared_table_reads_and_uniform_heap_handles_out_of_a_loop() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let preheader = s.m.new_block();
        let header = s.m.new_block();
        let left = s.m.new_block();
        let right = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let two = s.m.i32(2);
        let five = s.m.i32(5);
        let offset = s.m.i32(64);
        let last = s.m.i32(SLOT_STRIDES_COUNT - 1);
        let udata = s.user_data_handle();
        let table = s.root_srv_handle(SLOT_TABLES);
        let shifts = s.root_srv_handle(SLOT_SHIFTS);
        let i = s.m.phi(header, s.t.i32);
        let condition = s.m.cmp(header, pred::IULT, i, two);
        let next = s.m.bin(latch, Bin::Add, i, one);
        s.m.set_phi(i, vec![(zero, preheader), (next, latch)]);
        s.m.terminate(entry, Term::Br(preheader));
        s.m.terminate(preheader, Term::Br(header));
        s.m.terminate(header, Term::CondBr(condition, left, right));
        s.m.terminate(left, Term::Br(latch));
        s.m.terminate(right, Term::Br(latch));
        let repeat = s.m.cmp(latch, pred::IULT, next, five);
        s.m.terminate(latch, Term::CondBr(repeat, header, exit));
        s.m.terminate(exit, Term::Ret);

        let mut reads = Vec::new();
        for b in [left, right] {
            let row = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[udata, zero],
            );
            let base = s.m.extract(b, row, 1);
            let at = s.m.bin(b, Bin::Add, base, offset);
            let slot = s.m.bin(b, Bin::LShr, at, five);
            let address = s.m.bin(b, Bin::Shl, slot, two);
            let slot = raw(&mut s, b, table, address, true);
            let word = s.m.extract(b, slot, 0);
            let index = s.m.cast(b, Cast::Bitcast, word, s.t.i32);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[index, last]);
            let shift_address = s.m.bin(b, Bin::Shl, clamped, two);
            let shift = raw(&mut s, b, shifts, shift_address, true);
            let shift = s.m.extract(b, shift, 0);
            let shift = s.m.cast(b, Cast::Bitcast, shift, s.t.i32);
            let handle = s.heap_handle(b, index, false, false, (11, 0));
            reads.push(raw(&mut s, b, handle, shift, true));
            let varying = s.m.bin(b, Bin::Add, address, i);
            raw(&mut s, b, table, varying, true);
            s.heap_handle(b, i, false, false, (11, 0));
            // Use a dedicated non-uniform index (`index_kind == 2`) so `index` stays
            // uniform-only (`1`); mixed `index_kind == 3` is tested separately (`W6B-4`).
            let nu_index = s.m.bin(b, Bin::Add, index, one);
            s.heap_handle(b, nu_index, false, true, (11, 0));
        }

        s.m.optimise(FIXED);

        let m = &s.m;
        assert_eq!(calls(m, preheader, "dx.op.cbufferLoadLegacy.i32").len(), 1);
        assert_eq!(calls(m, preheader, "dx.op.rawBufferLoad.f32").len(), 2);
        let heaps = calls(m, preheader, "dx.op.createHandleFromHeap");
        assert_eq!(heaps.len(), 1);
        let annotations = calls(m, preheader, "dx.op.annotateHandle");
        let annotations: Vec<_> = annotations
            .into_iter()
            .filter(|&a| m.call_args(a, "dx.op.annotateHandle").unwrap()[1] == heaps[0])
            .collect();
        assert_eq!(annotations.len(), 1);
        let first_read = m.call_args(reads[0], "dx.op.rawBufferLoad.f32").unwrap();
        let second_read = m.call_args(reads[1], "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(first_read[1], annotations[0]);
        assert_eq!(second_read[1], annotations[0]);
        let shift_load = |args: &[V]| {
            let address = m
                .umin_limit(instruction(m, args[2]))
                .map_or(args[2], |(addr, _)| addr);
            let Op::Cast(Cast::Bitcast, shift) = *instruction(m, address) else {
                panic!("expected a bitcast from the shift table");
            };
            let Op::Extract(load, 0) = *instruction(m, shift) else {
                panic!("expected the shift table's first component");
            };
            load
        };
        assert_eq!(shift_load(first_read), shift_load(second_read));
        for b in [left, right] {
            assert_eq!(calls(m, b, "dx.op.rawBufferLoad.f32").len(), 2);
            assert_eq!(calls(m, b, "dx.op.createHandleFromHeap").len(), 2);
        }
    }

    #[test]
    fn coalesces_two_three_and_four_raw_dwords_with_original_extracts() {
        for float in [false, true] {
            for width in 2..=4 {
                let mut s = Shader::new(false);
                let b = s.entry;
                let handle = s.root_srv_handle(3);
                let ptr = s.m.global("offset", s.t.i32, 3);
                let at = s.m.load(b, ptr);
                let bound = s.m.i32(0xfffc);
                let base = s.m.bin(b, Bin::And, at, bound);
                let mut reads = Vec::new();
                let mut extracts = Vec::new();
                for n in 0..width {
                    let delta = s.m.i32(4 * n);
                    let at = if n == 0 {
                        base
                    } else {
                        s.m.bin(b, Bin::Add, base, delta)
                    };
                    let read = raw(&mut s, b, handle, at, float);
                    reads.push(read);
                    extracts.push(s.m.extract(b, read, 0));
                }
                s.m.terminate(b, Term::Ret);

                s.m.optimise(LOADS);

                let name = if float {
                    "dx.op.rawBufferLoad.f32"
                } else {
                    "dx.op.rawBufferLoad.i32"
                };
                assert_eq!(calls(&s.m, b, name), [reads[0]]);
                let mask = s.m.call_args(reads[0], name).unwrap()[4];
                assert_eq!(s.m.int_k(mask), Some((8, (1 << width) - 1)));
                for (n, v) in extracts.into_iter().enumerate() {
                    assert!(matches!(instruction(&s.m, v), Op::Extract(r, lane)
                        if *r == reads[0] && *lane == n as u32));
                }
            }
        }
    }

    #[test]
    fn raw_widening_accepts_or_offsets_only_when_they_cannot_overlap() {
        for aligned in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let handle = s.root_srv_handle(3);
            let ptr = s.m.global("offset", s.t.i32, 3);
            let at = s.m.load(b, ptr);
            let bound = s.m.i32(if aligned { 0xfff0 } else { 0xfff8 });
            let base = s.m.bin(b, Bin::And, at, bound);
            let four = s.m.i32(4);
            let eight = s.m.i32(8);
            let twelve = s.m.i32(12);
            let b4 = s.m.bin(b, Bin::Add, base, four);
            let b8 = s.m.bin(b, Bin::Or, eight, base);
            let b12 = s.m.bin(b, Bin::Or, base, twelve);
            let first = raw(&mut s, b, handle, base, false);
            let second = raw(&mut s, b, handle, b4, false);
            let third = raw(&mut s, b, handle, b8, false);
            let fourth = raw(&mut s, b, handle, b12, false);
            let value = s.m.extract(b, fourth, 0);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            let name = "dx.op.rawBufferLoad.i32";
            let (remaining, mask, read, lane) = if aligned {
                (vec![first], 15, first, 3)
            } else {
                (vec![first, third, fourth], 3, fourth, 0)
            };
            assert!(!remaining.contains(&second));
            assert_eq!(calls(&s.m, b, name), remaining);
            assert_eq!(
                s.m.int_k(s.m.call_args(first, name).unwrap()[4]),
                Some((8, mask))
            );
            assert!(
                matches!(instruction(&s.m, value), Op::Extract(r, n) if (*r, *n) == (read, lane))
            );
        }
    }

    #[test]
    fn raw_widening_can_continue_through_a_linear_edge_until_a_barrier() {
        for barrier in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let next = s.m.new_block();
            let handle = s.root_srv_handle(3);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let first = raw(&mut s, b, handle, zero, false);
            s.m.terminate(b, Term::Br(next));
            if barrier {
                s.op(next, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
            }
            let second = raw(&mut s, next, handle, four, false);
            let a = s.m.extract(next, first, 0);
            let z = s.m.extract(next, second, 0);
            let sum = s.m.bin(next, Bin::Add, a, z);
            let ptr = s.m.global("output", s.t.i32, 3);
            s.m.store(next, ptr, sum);
            s.m.terminate(next, Term::Ret);

            s.m.optimise(FOLD | DEAD | LOADS);

            assert!(!s.m.reached()[next]);
            let expected = if barrier { vec![first, second] } else { vec![first] };
            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.i32"), expected);
            let component = if barrier { (second, 0) } else { (first, 1) };
            assert!(matches!(instruction(&s.m, z), Op::Extract(r, n) if (*r, *n) == component));
        }
    }

    #[test]
    fn joins_adjacent_masked_reads_and_offsets_each_extract() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let handle = s.root_srv_handle(3);
        let zero = s.m.i32(0);
        let eight = s.m.i32(8);
        let mask2 = s.m.i8(3);
        let reads = [
            raw(&mut s, b, handle, zero, false),
            raw(&mut s, b, handle, eight, false),
        ];
        let mut extracts = Vec::new();
        for read in reads {
            let V::Inst(i) = read else { unreachable!() };
            let Op::Call(_, args) = &mut s.m.insts[i as usize].op else {
                unreachable!()
            };
            args[4] = mask2;
            extracts.push(s.m.extract(b, read, 0));
            extracts.push(s.m.extract(b, read, 1));
        }
        s.m.terminate(b, Term::Ret);

        s.m.optimise(LOADS);

        let name = "dx.op.rawBufferLoad.i32";
        assert_eq!(calls(&s.m, b, name), [reads[0]]);
        assert_eq!(
            s.m.int_k(s.m.call_args(reads[0], name).unwrap()[4]),
            Some((8, 15))
        );
        for (lane, v) in extracts.into_iter().enumerate() {
            assert!(matches!(instruction(&s.m, v), Op::Extract(r, n)
                if *r == reads[0] && *n == lane as u32));
        }
    }

    #[test]
    fn late_reuse_requires_a_dominating_immutable_load() {
        for (dominating, immutable, enabled) in [
            (true, true, true),
            (true, true, false),
            (true, false, true),
            (false, true, true),
        ] {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let left = s.m.new_block();
            let right = s.m.new_block();
            let first_block = if dominating { entry } else { left };
            let handle = s.root_srv_handle(if immutable { SLOT_TABLES } else { 3 });
            let ptr = s.m.global("varying", s.t.i32, 3);
            let i = s.m.load(entry, ptr);
            let bound = s.m.i32(252);
            let at = s.m.bin(entry, Bin::And, i, bound);
            let four = s.m.i32(4);
            let next = s.m.bin(entry, Bin::Add, at, four);
            let zero = s.m.i32(0);
            let cond = s.m.cmp(entry, pred::NE, i, zero);
            let first = raw(&mut s, first_block, handle, at, false);
            let mask2 = s.m.i8(3);
            let V::Inst(first_id) = first else { unreachable!() };
            let Op::Call(_, args) = &mut s.m.insts[first_id as usize].op else {
                unreachable!()
            };
            args[4] = mask2;
            let value = s.m.extract(first_block, first, 0);
            // The table stays immutable even with a store through an
            // arbitrary UAV. An ordinary raw resource may alias it.
            let uav = s.root_uav_handle(3);
            let mask1 = s.m.i8(1);
            let undef = s.m.undef(s.t.i32);
            s.op(
                first_block,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[uav, at, undef, value, undef, undef, undef, mask1, four],
            );
            s.m.terminate(entry, Term::CondBr(cond, left, right));
            s.m.terminate(left, Term::Ret);
            let a = raw(&mut s, right, handle, at, false);
            let b = raw(&mut s, right, handle, next, false);
            let x = s.m.extract(right, a, 0);
            let y = s.m.extract(right, b, 0);
            s.m.store(right, ptr, x);
            s.m.store(right, ptr, y);
            s.m.terminate(right, Term::Ret);

            let extra = if enabled { GUARDS } else { 0 };
            s.m.optimise(DEAD | FIXED | LOADS | REUSE | extra);

            let name = "dx.op.rawBufferLoad.i32";
            assert_eq!(calls(&s.m, first_block, name), [first]);
            if dominating && immutable && enabled {
                assert!(calls(&s.m, right, name).is_empty());
                assert!(matches!(instruction(&s.m, y), Op::Extract(r, 1) if *r == first));
            } else {
                assert_eq!(calls(&s.m, right, name), [a]);
                assert!(matches!(instruction(&s.m, y), Op::Extract(r, 1) if *r == a));
            }
        }
    }

    #[test]
    fn raw_coalescing_respects_stores_atomics_barriers_and_status() {
        for hazard in 0..5 {
            let mut s = Shader::new(false);
            let b = s.entry;
            let index = s.m.i32(0);
            let four = s.m.i32(4);
            let handle = s.heap_handle(b, index, false, false, (11 | 0x1000, 0));
            let first = raw(&mut s, b, handle, index, true);
            s.m.extract(b, first, 0);
            let ptr = s.m.global("may_alias", s.t.i32, 3);
            match hazard {
                0 => s.m.store(b, ptr, four),
                1 => {
                    s.m.atomic(b, super::super::Rmw::Add, ptr, four);
                }
                2 => {
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
                }
                3 => {
                    s.m.extract(b, first, 4);
                }
                _ => {
                    s.m.extract(b, first, 1);
                }
            }
            let second = raw(&mut s, b, handle, four, true);
            s.m.extract(b, second, 0);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.f32"), [first, second]);
        }
    }

    #[test]
    fn raw_coalescing_does_not_assume_wrapping_or_saturating_adds_are_affine() {
        let bounds: &[u32] = if crate::emit::buffer_bound_clamp() {
            &[u32::MAX - 3, 0x7fff_fffc]
        } else {
            &[u32::MAX - 3]
        };
        for &bound in bounds {
            let mut s = Shader::new(false);
            let b = s.entry;
            let handle = s.root_srv_handle(3);
            let ptr = s.m.global("offset", s.t.i32, 3);
            let at = s.m.load(b, ptr);
            let bound = s.m.i32(bound);
            let base = s.m.bin(b, Bin::And, at, bound);
            let four = s.m.i32(4);
            let address = s.m.bin(b, Bin::Add, base, four);
            let a = raw(&mut s, b, handle, base, true);
            let c = raw(&mut s, b, handle, address, true);
            s.m.terminate(b, Term::Ret);

            s.m.optimise(LOADS);

            assert_eq!(calls(&s.m, b, "dx.op.rawBufferLoad.f32"), [a, c]);
        }
    }

    #[test]
    fn coalesces_guarded_offsets_from_tagged_heap_entries_and_view_shifts() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let table = s.root_srv_handle(SLOT_TABLES);
        let shifts = s.root_srv_handle(SLOT_SHIFTS);
        let zero = s.m.i32(0);
        let two = s.m.i32(2);
        let four = s.m.i32(4);
        let top = s.m.i32(31);
        let last = s.m.i32(SLOT_STRIDES_COUNT - 1);
        let read = raw(&mut s, b, table, zero, true);
        let word = s.m.extract(b, read, 0);
        let word = s.m.cast(b, Cast::Bitcast, word, s.t.i32);
        let tag = s.m.bin(b, Bin::LShr, word, top);
        let in_heap = s.m.cmp(b, pred::NE, tag, zero);
        let heap_offset = s.m.bin(b, Bin::Shl, word, four);
        let index = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[word, last]);
        let address = s.m.bin(b, Bin::Shl, index, two);
        let shift = raw(&mut s, b, shifts, address, true);
        let bias = s.m.extract(b, shift, 0);
        let bias = s.m.cast(b, Cast::Bitcast, bias, s.t.i32);
        let base = s.m.select(b, in_heap, heap_offset, bias);
        let handle = s.heap_handle(b, word, false, false, (11, 0));
        let ptr = s.m.global("offset", s.t.i32, 3);
        let dynamic = s.m.load(b, ptr);
        let mask = s.m.i32(0x7ffc);
        let dynamic = s.m.bin(b, Bin::And, dynamic, mask);
        let mut loads = Vec::new();
        for k in [4, 8, 12, 16] {
            let delta = s.m.i32(k);
            let off = s.m.bin(b, Bin::Add, dynamic, delta);
            let sum = if k == 8 {
                s.m.bin(b, Bin::Add, off, base)
            } else {
                s.m.bin(b, Bin::Add, base, off)
            };
            let wrapped = s.m.cmp(b, pred::IULT, sum, base);
            let guarded = s.m.select(b, wrapped, off, sum);
            let load = raw(&mut s, b, handle, guarded, true);
            loads.push(load);
            s.m.extract(b, load, 0);
        }
        s.m.terminate(b, Term::Ret);

        s.m.optimise(LOADS);

        let name = "dx.op.rawBufferLoad.f32";
        assert_eq!(calls(&s.m, b, name), [read, shift, loads[0]]);
        assert_eq!(
            s.m.int_k(s.m.call_args(loads[0], name).unwrap()[4]),
            Some((8, 15))
        );
    }

    #[test]
    fn proves_overflow_guards_with_bounded_phi_and_variable_arithmetic() {
        let mut m = Module::default();
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("offsets", ty, 3);
        let x = m.load(entry, ptr);
        let y = m.load(entry, ptr);
        let limit = m.i32(15);
        let zero = m.i32(0);
        let flag = m.i32(32);
        let cond = m.cmp(entry, pred::NE, x, zero);
        m.terminate(entry, Term::CondBr(cond, left, right));
        let small = m.bin(left, Bin::And, x, limit);
        let bounded_or = m.bin(left, Bin::Or, small, flag);
        let other = m.bin(right, Bin::And, y, limit);
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        let phi = m.phi(join, ty);
        m.set_phi(phi, vec![(bounded_or, left), (other, right)]);
        let ambiguous = m.phi(join, ty);
        m.set_phi(ambiguous, vec![(bounded_or, left), (y, right)]);
        let bound = m.bin(join, Bin::And, y, limit);
        let product = m.bin(join, Bin::Mul, phi, bound);
        let safe = m.bin(join, Bin::Add, product, phi);
        let unsafe_sum = m.bin(join, Bin::Add, ambiguous, bound);
        let high = m.i32(u32::MAX - 15);
        let at_limit = m.bin(join, Bin::Add, high, bound);
        let false_value = m.bool(false);
        for (sum, base, expected) in [
            (safe, phi, Some(false_value)),
            (safe, product, Some(false_value)),
            (safe, bound, None),
            (unsafe_sum, bound, None),
            (at_limit, bound, Some(false_value)),
        ] {
            let V::Inst(compare) = m.cmp(join, pred::IULT, sum, base) else {
                unreachable!()
            };
            assert_eq!(m.simplify_integer(compare, &mut false), expected);
        }
    }

    #[test]
    fn preserves_overflow_fallback_only_when_it_can_change_the_address() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("offset", s.t.i32, 3);
        let x = s.m.load(b, ptr);
        let mask = s.m.i32(255);
        let clipped = s.m.bin(b, Bin::And, x, mask);
        let bias = s.m.i32(12);
        let checked = s.m.bin(b, Bin::Add, clipped, bias);
        let unchecked = s.m.bin(b, Bin::Add, x, bias);
        let safe = s.op(
            b,
            "binary.i32",
            Attr::ReadNone,
            s.t.i32,
            39,
            &[clipped, checked],
        );
        let unsafe_addr = s.op(
            b,
            "binary.i32",
            Attr::ReadNone,
            s.t.i32,
            39,
            &[x, unchecked],
        );
        s.m.store(b, ptr, safe);
        s.m.store(b, ptr, unsafe_addr);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(INT_RANGE | DEAD);

        let stores: Vec<_> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match s.m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stores, [checked, unsafe_addr]);
    }

    #[test]
    fn removes_alignment_masks_only_from_aligned_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("address", ty, 3);
        let x = m.load(b, ptr);
        let four = m.i32(4);
        let twelve = m.i32(12);
        let mask = m.i32(!3);
        let base = m.bin(b, Bin::Shl, x, four);
        let aligned = m.bin(b, Bin::Add, base, twelve);
        let unknown = m.bin(b, Bin::Add, x, twelve);
        let a = m.bin(b, Bin::And, aligned, mask);
        let u = m.bin(b, Bin::And, unknown, mask);
        m.store(b, ptr, a);
        m.store(b, ptr, u);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE | DEAD);

        assert_eq!(m.blocks[b].body.len(), 7);
        assert!(
            m.blocks[b]
                .body
                .iter()
                .any(|&i| { matches!(m.insts[i as usize].op, Op::Store(_, v) if v == aligned) })
        );
        assert!(matches!(instruction(&m, u), Op::Bin(Bin::And, v, _) if *v == unknown));
    }

    #[test]
    fn removes_descriptor_clamps_and_masks_that_cannot_change_the_address() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let f_ty = m.func_ty(t, vec![t; 3]);
        let umin = m.function("dx.op.binary.i32", f_ty, Some(Attr::ReadNone), false);
        let ptr = m.global("address", t, 3);
        let x = m.load(b, ptr);
        let opcode = m.i32(40);
        let tight = m.i32(606_782);
        let loose = m.i32(999_999);
        let five = m.i32(5);
        let two = m.i32(2);
        let max_byte = m.i32(2_147_483_584);
        let index = m.bin(b, Bin::LShr, x, five);
        let byte = m.bin(b, Bin::Shl, index, two);
        let redundant_byte_clamp = m.call(b, umin, vec![opcode, byte, max_byte]);
        let loose_clamp = m.call(b, umin, vec![opcode, index, loose]);
        let tight_clamp = m.call(b, umin, vec![opcode, tight, loose_clamp]);
        let redundant_slot_clamp = m.call(b, umin, vec![opcode, tight_clamp, loose]);
        let bounded = m.bin(b, Bin::Shl, redundant_slot_clamp, two);
        let all_possible_bits = m.i32(0x3f_ffff);
        let redundant_mask = m.bin(b, Bin::And, bounded, all_possible_bits);
        m.store(b, ptr, redundant_byte_clamp);
        m.store(b, ptr, redundant_mask);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE | DEAD);

        assert!(
            matches!(instruction(&m, tight_clamp), Op::Call(_, args) if args == &[opcode, tight, index])
        );
        assert!(matches!(instruction(&m, bounded), Op::Bin(Bin::Shl, v, _) if *v == tight_clamp));
        let stores: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stores, [byte, bounded]);
        assert_eq!(m.blocks[b].body.len(), 7);
    }

    #[test]
    fn keeps_bounds_that_can_change_a_value_and_handles_wrapping_arithmetic() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let f_ty = m.func_ty(t, vec![t; 3]);
        let binary = m.function("dx.op.binary.i32", f_ty, Some(Attr::ReadNone), false);
        let ptr = m.global("address", t, 3);
        let x = m.load(b, ptr);
        let umin = m.i32(40);
        let umax = m.i32(39);
        let limit = m.i32(255);
        let mask_with_hole = m.i32(253);
        let upper = m.i32(1 << 31);
        let two = m.i32(2);
        let addend = m.i32(u32::MAX - 127);
        let clipped = m.bin(b, Bin::And, x, limit);
        let wrapping = m.bin(b, Bin::Add, clipped, addend);
        let clamp = m.call(b, binary, vec![umin, wrapping, limit]);
        let product = m.bin(b, Bin::Mul, clipped, upper);
        let product_clamp = m.call(b, binary, vec![umin, product, limit]);
        let unbounded = m.call(b, binary, vec![umax, clipped, upper]);
        let max_clamp = m.call(b, binary, vec![umin, unbounded, limit]);
        let mask = m.bin(b, Bin::And, clipped, mask_with_hole);
        let nonwrapping = m.bin(b, Bin::Mul, clipped, two);
        let exact_limit = m.i32(510);
        let redundant = m.call(b, binary, vec![umin, nonwrapping, exact_limit]);
        let constant_min = m.call(b, binary, vec![umin, exact_limit, limit]);

        for v in [clamp, product_clamp, max_clamp, mask] {
            let V::Inst(i) = v else { unreachable!() };
            let mut changed = false;
            assert_eq!(m.simplify_integer(i, &mut changed), None);
            assert!(!changed);
        }
        for (v, expected) in [(redundant, nonwrapping), (constant_min, limit)] {
            let V::Inst(i) = v else { unreachable!() };
            let mut changed = false;
            assert_eq!(m.simplify_integer(i, &mut changed), Some(expected));
            assert!(!changed);
        }
    }

    #[test]
    fn drops_unused_intrinsic_declaration_with_integer_folding_alone() {
        let mut m = Module::default();
        let b = m.new_block();
        let t = m.int(32);
        let ty = m.func_ty(t, vec![t; 3]);
        let umin = m.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false);
        let opcode = m.i32(40);
        let zero = m.i32(0);
        let one = m.i32(1);
        m.call(b, umin, vec![opcode, one, zero]);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE);

        assert!(m.blocks[b].body.is_empty());
        assert!(m.funcs.is_empty());
    }

    #[test]
    fn composes_integer_casts_without_changing_sign_bits() {
        let mut m = Module::default();
        let b = m.new_block();
        let t8 = m.int(8);
        let t16 = m.int(16);
        let t32 = m.int(32);
        let t64 = m.int(64);
        let ptr = m.global("word", t16, 3);
        let x = m.load(b, ptr);
        let zext = m.cast(b, Cast::ZExt, x, t32);
        let sext = m.cast(b, Cast::SExt, x, t32);
        let tests = [
            (m.cast(b, Cast::SExt, zext, t64), Cast::ZExt, x),
            (m.cast(b, Cast::ZExt, zext, t64), Cast::ZExt, x),
            (m.cast(b, Cast::SExt, sext, t64), Cast::SExt, x),
            (m.cast(b, Cast::ZExt, sext, t64), Cast::ZExt, sext),
            (m.cast(b, Cast::Trunc, sext, t8), Cast::Trunc, x),
        ];
        let wide = m.cast(b, Cast::SExt, x, t64);
        let narrower = m.cast(b, Cast::Trunc, wide, t32);
        let original = m.cast(b, Cast::Trunc, wide, t16);
        m.store(b, ptr, original);
        m.terminate(b, Term::Ret);

        m.optimise(INT_RANGE);

        for (result, cast, operand) in tests.into_iter().chain([(narrower, Cast::SExt, x)]) {
            assert!(
                matches!(instruction(&m, result), Op::Cast(c, v) if *c == cast && *v == operand)
            );
        }
        let last = *m.blocks[b].body.last().unwrap();
        assert!(matches!(m.insts[last as usize].op, Op::Store(_, v) if v == x));
    }

    #[test]
    fn fast_fp_folds_identities_fmad_and_legacy_f16_mask() {
        let mut m = Module::default();
        m.set_fast_fp(true);
        let b = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let ptr_f = m.global("x", f32t, 3);
        let x = m.load(b, ptr_f);
        let zero = m.f32(0.0f32.to_bits());
        let one = m.f32(1.0f32.to_bits());
        let two = m.f32(2.0f32.to_bits());
        let four = m.f32(4.0f32.to_bits());

        // Identities & constant folding
        let add0 = m.bin(b, Bin::Add, x, zero);
        let mul1 = m.bin(b, Bin::Mul, add0, one);
        let div4 = m.bin(b, Bin::SDiv, mul1, four);
        let kfold = m.bin(b, Bin::Mul, two, four);
        // FMad(x, 1.0, kfold) -> Add(x, 8.0)
        let fmad_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fmad_fn = m.function("dx.op.tertiary.f32", fmad_ty, Some(Attr::ReadNone), false);
        let op46 = m.i32(46);
        let fmad_id = m.call(b, fmad_fn, vec![op46, div4, one, kfold]);
        // legacyF32ToF16(f) & 0xFFFF -> legacyF32ToF16(f)
        let f16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let f16_fn = m.function("dx.op.legacyF32ToF16", f16_ty, Some(Attr::ReadNone), false);
        let op130 = m.i32(130);
        let h = m.call(b, f16_fn, vec![op130, fmad_id]);
        let mask16 = m.i32(0xFFFF);
        let masked = m.bin(b, Bin::And, h, mask16);
        let ptr_i = m.global("out", i32t, 3);
        m.store(b, ptr_f, div4);
        m.store(b, ptr_i, masked);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | INT_RANGE);

        // div4 became Mul(x, 0.25), fmad_id became Add(div4, 8.0), masked became h
        assert!(matches!(
            instruction(&m, div4),
            Op::Bin(Bin::Mul, a, c) if *a == x && m.f32_value(*c) == Some(0.25)
        ));
        assert!(matches!(
            instruction(&m, fmad_id),
            Op::Bin(Bin::Add, a, c) if *a == div4 && m.f32_value(*c) == Some(8.0)
        ));
        let last = *m.blocks[b].body.last().unwrap();
        assert!(matches!(m.insts[last as usize].op, Op::Store(_, v) if v == h));
        assert!(m.funcs.iter().all(|f| f.name != "dx.op.tertiary.f32"));
    }

    #[test]
    fn retypes_selects_without_fast_math_or_changing_constant_bits() {
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let fptr = m.global("floats", f32t, 3);
        let iptr = m.global("ints", i32t, 3);
        let x = m.load(b, fptr);
        let y = m.load(b, fptr);
        let z = m.load(b, iptr);
        let zero = m.i32(0);
        let cond = m.cmp(b, pred::NE, z, zero);
        let xi = m.cast(b, Cast::Bitcast, x, i32t);
        let yi = m.cast(b, Cast::Bitcast, y, i32t);
        let zf = m.cast(b, Cast::Bitcast, z, f32t);
        let both_bits = m.select(b, cond, xi, yi);
        let both = m.cast(b, Cast::Bitcast, both_bits, f32t);
        let signed_zero = m.i32(0x8000_0000);
        let mixed_bits = m.select(b, cond, signed_zero, yi);
        let mixed = m.cast(b, Cast::Bitcast, mixed_bits, f32t);
        let payload = m.f32(0x7fc0_1234);
        let floats = m.select(b, cond, zf, payload);
        let reversed = m.cast(b, Cast::Bitcast, floats, i32t);
        m.store(b, fptr, both);
        m.store(b, fptr, mixed);
        m.store(b, iptr, reversed);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);

        assert!(
            matches!(instruction(&m, both), Op::Select(c, a, b) if (*c, *a, *b) == (cond, x, y))
        );
        assert!(matches!(instruction(&m, mixed), Op::Select(c, a, b)
            if *c == cond && *b == y && m.f32_value(*a).unwrap().to_bits() == 0x8000_0000));
        assert!(matches!(instruction(&m, reversed), Op::Select(c, a, b)
            if *c == cond && *a == z && m.int_k(*b) == Some((32, 0x7fc0_1234))));
        assert!(
            m.blocks[b]
                .body
                .iter()
                .all(|&i| !matches!(m.insts[i as usize].op, Op::Cast(..)))
        );
    }

    #[test]
    fn fast_float_peep_holes_keep_strict_operations_and_nontrivial_clamps() {
        for fast in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            s.m.set_fast_fp(fast);
            let ty = s.t.f32;
            let ptr = s.m.global("values", ty, 3);
            let x = s.m.load(b, ptr);
            let zero = s.m.f32(0);
            let negative_zero = s.m.f32(0x8000_0000);
            let negative = s.m.f32((-2f32).to_bits());
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1f32.to_bits());
            let two = s.m.f32(2f32.to_bits());
            let neg = s.m.bin(b, Bin::Sub, negative_zero, x);
            let twice = s.m.bin(b, Bin::Sub, zero, neg);
            let abs = s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[neg]);
            let abs2 = s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[abs]);
            let lower = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[zero, x]);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[lower]);
            let max_zero = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[sat, zero]);
            let max_negative = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[negative, sat]);
            let min_one = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[sat, one]);
            let min_two = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[two, sat]);
            let min_half = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[sat, half]);
            let original = [
                twice,
                abs2,
                max_zero,
                max_negative,
                min_one,
                min_two,
                min_half,
            ];
            for v in original {
                s.m.store(b, ptr, v);
            }
            s.m.terminate(b, Term::Ret);

            s.m.optimise(FOLD | DEAD);

            let stores: Vec<_> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(v),
                    _ => None,
                })
                .collect();
            if fast {
                assert_eq!(stores, [x, abs, sat, sat, sat, sat, min_half]);
                assert_eq!(s.m.unary_float_arg(abs, 6), Some(x));
                assert_eq!(s.m.unary_float_arg(sat, 7), Some(x));
            } else {
                assert_eq!(stores, original);
                assert_eq!(s.m.unary_float_arg(abs, 6), Some(neg));
                assert_eq!(s.m.unary_float_arg(sat, 7), Some(lower));
            }
        }
    }

    #[test]
    fn fast_fp_preserves_unfused_mul_add_for_depth_invariance() {
        for fast in [false, true] {
            let mut m = Module::default();
            let b = m.new_block();
            let next = m.new_block();
            m.set_fast_fp(fast);
            let ty = m.float();
            let ptr = m.global("args", ty, 3);
            let [x, y, z] = std::array::from_fn(|_| m.load(b, ptr));
            let single = m.bin(b, Bin::Mul, x, y);
            let shared = m.bin(b, Bin::Mul, y, z);
            let across = m.bin(b, Bin::Mul, z, x);
            let sum = m.bin(b, Bin::Add, z, single);
            let shared_sum = m.bin(b, Bin::Add, x, shared);
            m.store(b, ptr, sum);
            m.store(b, ptr, shared_sum);
            m.store(b, ptr, shared);
            m.terminate(b, Term::Br(next));
            let across_sum = m.bin(next, Bin::Add, across, y);
            m.store(next, ptr, across_sum);
            m.terminate(next, Term::Ret);

            m.optimise(FOLD | DEAD);

            // Never contract `fmul` + `fadd` into `FMad`, even under `fast_fp`, so
            // single-use depth pre-pass products match multi-use G-buffer products bit-for-bit.
            for v in [sum, shared_sum, across_sum] {
                assert!(matches!(instruction(&m, v), Op::Bin(Bin::Add, ..)));
            }
            assert!(m.funcs.iter().all(|f| f.name != "dx.op.tertiary.f32"));
        }
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        enum RefKey {
            Bin(u8, V, V),
            Cast(u8, Ty, V),
            Cmp(u8, V, V),
            Select(V, V, V),
            Extract(V, u32),
            Call(u32, Vec<V>),
            Gep(Ty, V, Vec<V>),
            Load(V),
        }

        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));
        let funcs = vec![
            Func { name: "dx.op.unary.i32".into(), ty: i32t, attr: None, body: false },
            Func { name: "dx.op.other.i32".into(), ty: i32t, attr: None, body: false },
            Func { name: "dx.op.helper.i32".into(), ty: i32t, attr: None, body: false },
        ];
        let consts = vec![(i32t, Const::Int(0)); 6];

        let ref_key = |insts: &[Inst], i: u32| -> Option<RefKey> {
            let inst = &insts[i as usize];
            Some(match &inst.op {
                Op::Bin(op, a, b) => {
                    let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                        && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                    let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                    RefKey::Bin(*op as u8, a, b)
                }
                Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
                Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
                Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
                Op::Extract(a, n) => RefKey::Extract(*a, *n),
                Op::Call(f, args) => RefKey::Call(*f, args.clone()),
                Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
                Op::Load(p) => RefKey::Load(*p),
                _ => return None,
            })
        };

        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let ctx = KeyCtx {
            insts: &insts,
            types: &types,
            funcs: &funcs,
            consts: &consts,
            fast_fp: false,
        };
        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, idx);
                match (set.get_or_insert(&ctx, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    #[test]
    #[ignore]
    fn validate_audit_shaders() {
        let dir =
            std::env::var("LARP_AUDIT_DIR").unwrap_or_else(|_| r"F:\Temp\shader-audit".into());
        let out_dir = std::env::var("LARP_AUDIT_OUT").ok();
        if let Ok(wave) = std::env::var("LARP_AUDIT_MAX_WAVE") {
            crate::emit::set_host_max_wave(wave.parse().expect("valid adapter wave size"));
        }
        let val_path = crate::emit::validator::Validator::default_path();
        let mut validator =
            crate::emit::validator::Validator::load(val_path.as_deref()).expect("load dxil.dll");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read audit dir") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("cdxil") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let mut host = crate::emit::translate(&bytes)
                .unwrap_or_else(|e| panic!("translate {:?}: {e}", path));
            validator
                .validate(&mut host.dxil)
                .unwrap_or_else(|e| panic!("validate {:?}: {e}", path));
            if let Some(ref out) = out_dir {
                std::fs::create_dir_all(out).unwrap();
                let stem = path.file_stem().unwrap().to_string_lossy();
                std::fs::write(format!("{out}/{stem}.dxil"), &host.dxil).unwrap();
            }
            println!(
                "OK {:?} ({} bytes DXIL)",
                path.file_name().unwrap(),
                host.dxil.len()
            );
            count += 1;
        }
        assert!(count > 0, "no .cdxil files found in {dir}");
        println!("Validated {count} real GTA 6 shaders with dxil.dll!");
    }

    #[test]
    fn coalesce_raw_loads_merges_unclamped_shifted_and_refuses_unbounded_clamped() {
        let run_case = |clamped_2gb: bool| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let table = s.root_srv_handle(SLOT_TABLES);
            let shifts = s.root_srv_handle(SLOT_SHIFTS);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let top = s.m.i32(31);
            let word_ld = raw(&mut s, b, table, zero, true);
            let word_f = s.m.extract(b, word_ld, 0);
            let word = s.m.cast(b, Cast::Bitcast, word_f, s.t.i32);
            let word_hi = s.m.bin(b, Bin::LShr, word, top);
            let in_heap = s.m.cmp(b, pred::NE, word_hi, zero);
            let heap_off = s.m.bin(b, Bin::Shl, word, four);
            let sh_ld = raw(&mut s, b, shifts, zero, true);
            let sh_f = s.m.extract(b, sh_ld, 0);
            let sh_val = s.m.cast(b, Cast::Bitcast, sh_f, s.t.i32);
            let shift = s.m.select(b, in_heap, heap_off, sh_val);
            let handle = s.heap_handle(b, word, false, false, (11, 0));
            // Unbounded dynamic base (as in `CS_Gather_Classified_2` light index * stride).
            let ptr = s.m.global("dyn_idx", s.t.i32, 3);
            let dyn_base = s.m.load(b, ptr);
            let limit = s.m.i32(0x7fff_ffc0);
            let out = s.m.global("out_f", s.t.f32, 3);
            let mut vals = Vec::new();
            for k in [0u32, 4, 8, 12] {
                let off = if k == 0 {
                    dyn_base
                } else {
                    let dk = s.m.i32(k);
                    s.m.bin(b, Bin::Add, dyn_base, dk)
                };
                let biased = s.m.bin(b, Bin::Add, off, shift);
                let mut addr = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[off, biased]);
                if clamped_2gb {
                    addr = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[addr, limit]);
                }
                let ld = raw(&mut s, b, handle, addr, true);
                vals.push(s.m.extract(b, ld, 0));
            }
            for ex in vals {
                s.m.store(b, out, ex);
            }
            s.m.terminate(b, Term::Ret);
            s.m.coalesce_raw_loads();
            calls(&s.m, b, "dx.op.rawBufferLoad.f32").len()
        };
        // 2 setup loads (`table`, `shifts`) + 1 coalesced `Load4` = 3 when unclamped (Windows).
        assert_eq!(
            run_case(false),
            3,
            "unclamped shifted dynamic raw SRV loads must coalesce into one Load4"
        );
        // 2 setup loads + 4 unmerged scalar loads = 6 when 2 GiB clamp is peeled and unbounded.
        assert_eq!(
            run_case(true),
            6,
            "clamped unbounded shifted raw SRV loads must stay unmerged to prevent saturation"
        );
    }
}

#[cfg(test)]
mod pr3145_tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.pure.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit { mut m, b, .. } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let void = m.void();
        let sink_ty = m.func_ty(void, vec![f32t, f32t]);
        let writes = m.function("dx.op.bufferStore.f32", sink_ty, Some(Attr::NoUnwind), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE | LICM);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        // `then -> deep -> meet` collapses into `then` after `never` is pruned and
        // `simplify_cfg` coalesces single-predecessor chains, while the empty
        // `other` trampoline threads `b` straight into `join`.
        assert!(matches!(m.blocks[b].term, Some(Term::CondBr(_, t, f)) if t == then && f == join));
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == join));
        assert_eq!(stores(&m, then), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, then), (y, b)]);
        let _ = other;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            self::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                other,
                join,
                x,
                y,
                c,
            } = diamond();
            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(
                join,
                load,
                vec![op, h, if different_offset { y } else { x }],
            );
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [vec![first, if same { first } else { second }]]
            );
        }
    }

    #[test]
    fn host_table_raw_srv_reads_are_reused_across_writes_and_back_edges() {
        for (slot, space, kind, expected_pure) in [
            (u32::from(SLOT_STRIDES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0i8, true),
            (u32::from(SLOT_MEMORY), ROOT_CBV_SPACE, 0i8, true),
            // SLOT_FAULTS shares slot 253 with SLOT_SHIFTS, but is a UAV (kind 2), not an SRV.
            (u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 2i8, false),
            (u32::from(SLOT_STRIDES), 0, 0i8, false),
            (10, ROOT_CBV_SPACE, 0i8, false),
        ] {
            let Diamond {
                k: Kit {
                    mut m, b, writes, ..
                },
                then,
                join,
                x,
                y,
                c,
                ..
            } = diamond();
            let i8t = m.int(8);
            let i1t = m.int(1);
            let i32t = m.int(32);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let create = m.function(
                "dx.op.createHandleFromBinding",
                create_ty,
                Some(Attr::ReadNone),
                false,
            );
            let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

            let slot_c = m.i32(slot);
            let space_c = m.i32(space);
            let srv_kind = m.i8(kind as u8);
            let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
            let zero = m.i32(0);
            let eleven = m.i32(11);
            let props = m.aggregate(props_ty, &[eleven, zero]);
            let op_create = m.i32(217);
            let op_ann = m.i32(216);
            let op_load = m.i32(139);
            let non_unif = m.bool(false);

            let raw_h = m.call(b, create, vec![op_create, bind, slot_c, non_unif]);
            let h = m.call(b, annotate, vec![op_ann, raw_h, props]);
            let first = m.call(b, load, vec![op_load, h, x]);
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            m.call(then, writes, vec![y, x]);
            let second = m.call(join, load, vec![op_load, h, x]);
            m.call(join, writes, vec![first, second]);
            m.optimise(REUSE | LICM);
            assert_eq!(
                stores(&m, join),
                [vec![first, if expected_pure { first } else { second }]]
            );
        }
    }

    #[test]
    fn contiguous_scalar_raw_srv_loads_coalesce_unless_separated_by_write() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            ..
        } = diamond();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);

        let zero = m.i32(0);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[zero, zero, zero, srv_kind]);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let align4 = m.i32(4);
        let non_unif = m.bool(false);
        let raw_h = m.call(b, create, vec![op_create, bind, zero, non_unif]);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);

        // Out-of-order base offsets (x + 12, x + 0, x + 8, x + 4) coalesce to one mask=15 load.
        let o12 = m.i32(12);
        let o8 = m.i32(8);
        let o4 = m.i32(4);
        let a12 = m.bin(b, Bin::Add, x, o12);
        let l12 = m.call(b, load, vec![op_load, h, a12, undef, mask1, align4]);
        let l0 = m.call(b, load, vec![op_load, h, x, undef, mask1, align4]);
        let a8 = m.bin(b, Bin::Add, x, o8);
        let l8 = m.call(b, load, vec![op_load, h, a8, undef, mask1, align4]);
        let a4 = m.bin(b, Bin::Add, x, o4);
        let l4 = m.call(b, load, vec![op_load, h, a4, undef, mask1, align4]);
        let e12 = m.extract(b, l12, 0);
        let e0 = m.extract(b, l0, 0);
        let e8 = m.extract(b, l8, 0);
        let e4 = m.extract(b, l4, 0);
        let v12 = m.cast(b, Cast::Bitcast, e12, i32t);
        let v0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let v8 = m.cast(b, Cast::Bitcast, e8, i32t);
        let v4 = m.cast(b, Cast::Bitcast, e4, i32t);
        m.call(b, writes, vec![v0, v4]);
        m.call(b, writes, vec![v8, v12]);

        // Constant offsets separated by a write stay two separate loads.
        let c0 = m.i32(64);
        let c4 = m.i32(68);
        let lc0 = m.call(b, load, vec![op_load, h, c0, undef, mask1, align4]);
        m.call(b, writes, vec![x, y]);
        let lc4 = m.call(b, load, vec![op_load, h, c4, undef, mask1, align4]);
        let ec0 = m.extract(b, lc0, 0);
        let ec4 = m.extract(b, lc4, 0);
        let vc0 = m.cast(b, Cast::Bitcast, ec0, i32t);
        let vc4 = m.cast(b, Cast::Bitcast, ec4, i32t);
        m.call(b, writes, vec![vc0, vc4]);

        // Loads separated by a 1-dword gap (y + 16, y + 24) merge into mask=7 (lanes 0 and 2).
        let o16 = m.i32(16);
        let o24 = m.i32(24);
        let g16 = m.bin(b, Bin::Add, y, o16);
        let g24 = m.bin(b, Bin::Add, y, o24);
        let lg16 = m.call(b, load, vec![op_load, h, g16, undef, mask1, align4]);
        let lg24 = m.call(b, load, vec![op_load, h, g24, undef, mask1, align4]);
        let eg16 = m.extract(b, lg16, 0);
        let eg24 = m.extract(b, lg24, 0);
        let vg16 = m.cast(b, Cast::Bitcast, eg16, i32t);
        let vg24 = m.cast(b, Cast::Bitcast, eg24, i32t);
        m.call(b, writes, vec![vg16, vg24]);

        m.optimise(WIDE | DEAD | FOLD | REUSE);

        let raw_loads: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    Some((args[2], m.int_k(args[4]).unwrap().1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw_loads, vec![(x, 15), (c0, 1), (c4, 1), (g16, 7)]);
        let lanes: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Extract(V::Inst(_), lane) => Some(lane),
                _ => None,
            })
            .collect();
        assert_eq!(lanes, vec![3, 0, 2, 1, 0, 0, 0, 2]);
    }

    #[test]
    fn binary_umin_and_const_heap_handle_fold() {
        let Kit { mut m, b, writes, .. } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let op_bin = m.i32(40); // UMin
        let c75 = m.i32(75);
        let c2047 = m.i32(2047);
        let clamped = m.call(b, bin_fn, vec![op_bin, c75, c2047]);
        let op_heap = m.i32(218);
        let f_false = m.bool(false);
        let f_true = m.bool(true);
        let h = m.call(b, heap_fn, vec![op_heap, clamped, f_false, f_true]);
        m.call(b, writes, vec![h, clamped]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);

        let heap_args = m.blocks[b]
            .body
            .iter()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                    Some(args.clone())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(heap_args[1]), Some((32, 75)));
        assert_eq!(m.int_k(heap_args[3]), Some((1, 0)));
    }

    #[test]
    fn loop_invariant_handles_and_host_table_reads_hoist_to_preheader() {
        let Kit { mut m, b: pre, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function(
            "dx.op.createHandleFromBinding",
            create_ty,
            Some(Attr::ReadNone),
            false,
        );
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let create_heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let slot_c = m.i32(u32::from(SLOT_MEMORY));
        let space_c = m.i32(ROOT_CBV_SPACE);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[slot_c, slot_c, space_c, srv_kind]);
        let zero = m.i32(0);
        let one = m.i32(1);
        let limit = m.i32(4);
        let eleven = m.i32(11);
        let props = m.aggregate(props_ty, &[eleven, zero]);
        let op_create = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let f_false = m.bool(false);
        let f_true = m.bool(true);

        let hdr = m.new_block();
        let exit = m.new_block();
        let gid_ty = m.func_ty(i32t, vec![i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let idx = m.call(pre, gid_fn, vec![zero]);
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let raw_tbl = m.call(hdr, create, vec![op_create, bind, slot_c, f_false]);
        let tbl = m.call(hdr, annotate, vec![op_ann, raw_tbl, props]);
        let inv_read = m.call(hdr, load, vec![op_load, tbl, idx]);
        let var_read = m.call(hdr, load, vec![op_load, tbl, iv]);
        let raw_heap = m.call(hdr, create_heap, vec![op_heap, inv_read, f_false, f_false]);
        let h_heap = m.call(hdr, annotate, vec![op_ann, raw_heap, props]);
        m.call(hdr, writes, vec![h_heap, var_read]);
        // Non-uniform heap handle with variant index must stay in the loop.
        let raw_nu = m.call(hdr, create_heap, vec![op_heap, idx, f_false, f_true]);
        m.call(hdr, writes, vec![raw_nu, var_read]);
        let next_iv = m.bin(hdr, Bin::Add, iv, one);
        m.set_phi(iv, vec![(zero, pre), (next_iv, hdr)]);
        let cond = m.cmp(hdr, pred::IULT, next_iv, limit);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(REUSE | LICM);

        let pre_calls: Vec<&str> = m.blocks[pre]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) => Some(m.funcs[*f as usize].name.as_str()),
                _ => None,
            })
            .collect();
        assert!(pre_calls.contains(&"dx.op.createHandleFromBinding"));
        assert!(pre_calls.contains(&"dx.op.rawBufferLoad.i32"));
        assert!(pre_calls.contains(&"dx.op.createHandleFromHeap"));
        assert_eq!(
            pre_calls.iter().filter(|&&n| n == "dx.op.annotateHandle").count(),
            2
        );
        // Only the variant table read and non-uniform handle call remain in hdr.
        let hdr_loads = m.blocks[hdr]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(hdr_loads, 1);
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.unaryBits.i32" if a[0] == 31 => {
                                u64::from((a[1] as u32).count_ones())
                            }
                            "dx.op.tertiary.i32" if matches!(a[0], 51 | 52) => {
                                let width = (a[1] as u32) & 31;
                                let offset = (a[2] as u32) & 31;
                                let val = a[3] as u32;
                                let res = if width == 0 {
                                    0
                                } else if width + offset < 32 {
                                    let shl = val << (32 - width - offset);
                                    if a[0] == 51 {
                                        ((shl as i32) >> (32 - width)) as u32
                                    } else {
                                        shl >> (32 - width)
                                    }
                                } else if a[0] == 51 {
                                    ((val as i32) >> offset) as u32
                                } else {
                                    val >> offset
                                };
                                u64::from(res)
                            }
                            "dx.op.pure.i32" => a[0].min(a[1]),
                            "dx.op.binary.i32" if a.len() == 3 && a[0] == 40 => a[1].min(a[2]),
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let void = k.m.void();
        let fty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(fty);
        let barrier = k
            .m
            .function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op80 = k.m.i32(80);
        let m9 = k.m.i32(9);
        let m1 = k.m.i32(1);
        let zero = k.m.i32(0);
        k.m.call(k.b, barrier, vec![op80, m1]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, k.writes, vec![zero, zero]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        let barriers: Vec<u32> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&idx| k.m.barrier_mode(idx))
            .collect();
        assert_eq!(barriers, vec![9, 9]);
        k.m.write();
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FIXED,
                DOM_LOADS,
                WIDE,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn countbits_mask_lt_pair_folds_to_console_lane() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let unary_bits = m.function("dx.op.unaryBits.i32", fty, Some(Attr::ReadNone), false);
        let k63 = m.i32(63);
        let k32 = m.i32(32);
        let k31 = m.i32(31);
        let k1 = m.i32(1);
        let k0 = m.i32(0);
        let km1 = m.i32(u32::MAX);
        let k_cb = m.i32(31);

        let tid = m.call(entry, load_input, vec![k0, k0]);
        let cl = m.bin(entry, Bin::And, tid, k63);
        // Low half mask < cl
        let sh_lo = m.bin(entry, Bin::And, cl, k31);
        let s1_lo = m.bin(entry, Bin::Shl, k1, sh_lo);
        let sub_lo = m.bin(entry, Bin::Sub, s1_lo, k1);
        let uge_lo = m.cmp(entry, pred::IUGE, cl, k32);
        let sel_lo = m.select(entry, uge_lo, km1, sub_lo);
        let cnt_lo = m.call(entry, unary_bits, vec![k_cb, sel_lo]);
        // High half mask < cl
        let ult_cl = m.cmp(entry, pred::IULT, cl, k32);
        let cl_m32 = m.bin(entry, Bin::Sub, cl, k32);
        let below_hi = m.select(entry, ult_cl, k0, cl_m32);
        let sh_hi = m.bin(entry, Bin::And, below_hi, k31);
        let s1_hi = m.bin(entry, Bin::Shl, k1, sh_hi);
        let sub_hi = m.bin(entry, Bin::Sub, s1_hi, k1);
        let uge_hi = m.cmp(entry, pred::IUGE, below_hi, k32);
        let sel_hi = m.select(entry, uge_hi, km1, sub_hi);
        let cnt_hi = m.call(entry, unary_bits, vec![k_cb, sel_hi]);
        let total = m.bin(entry, Bin::Add, cnt_hi, cnt_lo);
        m.call(entry, writes, vec![total, k0]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [0u32, 1, 17, 31, 32, 45, 63, 64, 127]
            .into_iter()
            .map(|x| run(&m, &[x])[0].1[0])
            .collect();
        m.optimise(ALL);
        let kept: Vec<_> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.unaryBits.i32" => Some(id),
                _ => None,
            })
            .collect();
        assert!(kept.is_empty(), "expected Countbits pair to fold away: {kept:?}");
        for (x, want) in [0u32, 1, 17, 31, 32, 45, 63, 64, 127].into_iter().zip(expected) {
            assert_eq!(want, (x & 63) as u64);
            assert_eq!(run(&m, &[x])[0].1[0], want);
        }
    }

    #[test]
    fn shared_sibling_heap_handles_hoist_to_lca() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                pure: _,
                reads: _,
                writes,
            },
            x: base,
            y: _,
            c: _,
            then: left,
            other: right,
            join: _,
        } = diamond();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let bin3_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin3 = m.function("dx.op.binary.i32", bin3_ty, Some(Attr::ReadNone), false);
        let (k11, k0, k448, k5, k40, k999999, k218, k216) = (
            m.i32(11),
            m.i32(0),
            m.i32(448),
            m.i32(5),
            m.i32(40),
            m.i32(999999),
            m.i32(218),
            m.i32(216),
        );
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k11, k0]);

        for b in [left, right] {
            let sum = m.bin(b, Bin::Add, base, k448);
            let idx = m.bin(b, Bin::LShr, sum, k5);
            let clamped = m.call(b, bin3, vec![k40, idx, k999999]);
            let h = m.call(b, heap, vec![k218, clamped, f_false, f_false]);
            let ah = m.call(b, ann, vec![k216, h, props]);
            let bk = m.i32(b as u32);
            m.call(b, writes, vec![ah, bk]);
        }

        m.optimise(ALL);
        let count_in = |blk: usize, op_name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => m.funcs[*f as usize].name == op_name,
                    _ => false,
                })
                .count()
        };
        assert_eq!(count_in(entry, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(count_in(entry, "dx.op.annotateHandle"), 1);
        assert_eq!(count_in(left, "dx.op.createHandleFromHeap"), 0);
        assert_eq!(count_in(right, "dx.op.createHandleFromHeap"), 0);
    }

    #[test]
    fn bitcast_select_and_guarded_select_chains_collapse() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads,
            writes,
        } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let half_f = m.f32(0.5f32.to_bits());
        let scale_f = m.f32(2.0f32.to_bits());

        let raw_a = m.call(entry, reads, vec![zero_i, zero_i]);
        let raw_b = m.call(entry, reads, vec![one_i, one_i]);
        let cond = m.cmp(entry, pred::NE, raw_a, zero_i);
        let a_f = m.cast(entry, Cast::Bitcast, raw_a, f32t);
        let sel1_i = m.select(entry, cond, raw_a, zero_i);
        let sel1_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let sum_f = m.bin(entry, Bin::Add, sel1_f, half_f);
        let sum_i = m.cast(entry, Cast::Bitcast, sum_f, i32t);
        let sel2_i = m.select(entry, cond, sum_i, raw_b);
        let sel2_f = m.cast(entry, Cast::Bitcast, sel2_i, f32t);
        let prod_f = m.bin(entry, Bin::Mul, scale_f, sel2_f);
        let prod_i = m.cast(entry, Cast::Bitcast, prod_f, i32t);
        let final_i = m.select(entry, cond, prod_i, zero_i);
        let _ = a_f;
        m.call(entry, writes, vec![final_i, zero_i]);
        m.terminate(entry, Term::Ret);

        let expected: Vec<_> = [(0u32, 7u32), (1065353216, 99)]
            .into_iter()
            .map(|(a, b)| run(&m, &[a, b])[0].1[0])
            .collect();
        m.optimise(ALL);
        let selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "expected intermediate guarded selects to collapse");
        for ((a, b), want) in [(0u32, 7u32), (1065353216, 99)].into_iter().zip(expected) {
            assert_eq!(run(&m, &[a, b])[0].1[0], want);
        }
    }

    #[test]
    fn uniform_wave_read_lane_first_folds() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let scaled = m.bin(entry, Bin::Shl, gid, k5);
        let rd = m.emit_dx_op(
            entry,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[scaled],
        );
        let (_, _, writes, _) = {
            let _ = main;
            let write_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(write_ty);
            let wf = m.function("test.write", write_ty, Some(Attr::NoUnwind), false);
            ((), (), wf, ())
        };
        m.call(entry, writes, vec![rd, k0]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        assert!(
            !m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "uniform waveReadLaneFirst should fold away"
        );
    }

    #[test]
    fn wave32_cooperative_interval_scan_rewrites_176b_lookup() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let k4096 = m.i32(4096);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let base = k4;
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();

        m.terminate(entry, Term::Br(pre));
        m.terminate(pre, Term::Br(hdr));

        let k_phi = m.phi(hdr, i32t);
        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, base);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        let next_k = m.bin(latch, Bin::Add, k_phi, k1);
        let dl = m.cmp(latch, pred::IUGE, next_k, k4096);
        let exit = m.bin(latch, Bin::Or, dc, dl);
        m.terminate(latch, Term::CondBr(exit, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(k_phi, vec![(k0, pre), (next_k, latch)]);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);
        assert!(
            m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "expected cooperative interval scan rewrite to introduce waveActiveBallot"
        );
    }

    #[test]
    fn invariant_wave_waterfall_loop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let f32t = m.float();
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k32 = m.k(i64t, 64, 32);
        let k256 = m.i32(256);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let coord = m.emit_dx_op(entry, "loadInput.f32", Attr::ReadNone, f32t, 4, &[k0, k0]);
        let d0 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k0]);
        let d1 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k1, k1]);
        let d2 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k1]);
        let d3 = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let srv = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let smp = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            h_ty,
            218,
            &[k1, btrue, bfalse],
        );
        let z0 = m.cast(entry, Cast::ZExt, d0, i64t);
        let z1 = m.cast(entry, Cast::ZExt, d1, i64t);
        let s1 = m.bin(entry, Bin::Shl, z1, k32);
        let p0 = m.bin(entry, Bin::Or, z0, s1);
        let z2 = m.cast(entry, Cast::ZExt, d2, i64t);
        let z3 = m.cast(entry, Cast::ZExt, d3, i64t);
        let s3 = m.bin(entry, Bin::Shl, z3, k32);
        let p1 = m.bin(entry, Bin::Or, z2, s3);

        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let acc0 = m.phi(hdr, i32t);
        let acc1 = m.phi(hdr, i32t);
        let r0 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d0]);
        let r1 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d1]);
        let r2 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d2]);
        let r3 = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d3]);
        let rz0 = m.cast(hdr, Cast::ZExt, r0, i64t);
        let rz1 = m.cast(hdr, Cast::ZExt, r1, i64t);
        let rs1 = m.bin(hdr, Bin::Shl, rz1, k32);
        let rp0 = m.bin(hdr, Bin::Or, rz0, rs1);
        let eq0 = m.cmp(hdr, pred::EQ, rp0, p0);
        let rz2 = m.cast(hdr, Cast::ZExt, r2, i64t);
        let rz3 = m.cast(hdr, Cast::ZExt, r3, i64t);
        let rs3 = m.bin(hdr, Bin::Shl, rz3, k32);
        let rp1 = m.bin(hdr, Bin::Or, rz2, rs3);
        let eq1 = m.cmp(hdr, pred::EQ, rp1, p1);
        let mcond = m.bin(hdr, Bin::And, eq0, eq1);
        let samp = m.emit_dx_op(
            hdr,
            "sampleLevel.f32",
            Attr::ReadOnly,
            res_ty,
            62,
            &[srv, smp, coord, coord, coord, coord, k0, k0, k0, coord],
        );
        let ex0 = m.extract(hdr, samp, 0);
        let ex1 = m.extract(hdr, samp, 1);
        let b0 = m.cast(hdr, Cast::Bitcast, ex0, i32t);
        let b1 = m.cast(hdr, Cast::Bitcast, ex1, i32t);
        let upd0 = m.select(hdr, mcond, b0, acc0);
        let upd1 = m.select(hdr, mcond, b1, acc1);
        let neg1 = m.bin(hdr, Bin::Xor, eq1, btrue);
        let nomatch = m.select(hdr, eq0, neg1, btrue);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IULT, i_next, k256);
        let cont = m.bin(hdr, Bin::And, nomatch, bound);
        m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);
        m.set_phi(acc0, vec![(k0, entry), (upd0, hdr)]);
        m.set_phi(acc1, vec![(k1, entry), (upd1, hdr)]);

        let sum = m.bin(exit, Bin::Add, upd0, upd1);
        let _w = m.call(exit, writes, vec![sum, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "waterfall loop header should be bypassed");
        let has_rlf = (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter().copied())
            .any(|id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(!has_rlf, "collapsed waterfall should leave no waveReadLaneFirst");
    }

    #[test]
    fn empty_wave_waterfall_spinloop_collapses() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4096 = m.i32(4096);
        let idx = m.emit_dx_op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &[k0, k0]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let eq = m.cmp(hdr, pred::EQ, rlf, idx);
        let i_next = m.bin(hdr, Bin::Add, i_phi, k1);
        let bound = m.cmp(hdr, pred::IUGE, i_next, k4096);
        let exit_cond = m.bin(hdr, Bin::Or, eq, bound);
        m.terminate(hdr, Term::CondBr(exit_cond, exit, hdr));
        m.set_phi(i_phi, vec![(k0, entry), (i_next, hdr)]);

        let _w = m.call(exit, writes, vec![idx, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let reached = m.reached();
        assert!(!reached[hdr], "empty waterfall spinloop should collapse");
    }

    #[test]
    fn folds_add_sub_shift_mask_bfrev_float_ops_and_uniform_heap_nu() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k16 = m.i32(16);
        let k255 = m.i32(255);
        let k65535 = m.i32(65535);
        let k17336 = m.i32(17336);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(
            entry,
            "threadId.i32",
            Attr::ReadNone,
            i32t,
            93,
            &[k0],
        );
        // (tid + 17336) - 17336 -> tid
        let add_k = m.bin(entry, Bin::Add, tid, k17336);
        let cancel_k = m.bin(entry, Bin::Sub, add_k, k17336);
        // zext(tid < 10) + (tid & 255) <= 256 -> ((x << 16) >> 16) -> x
        let cmp = m.cmp(entry, pred::IULT, cancel_k, k8);
        let z = m.cast(entry, Cast::ZExt, cmp, i32t);
        let lo = m.bin(entry, Bin::And, cancel_k, k255);
        let sum_bounded = m.bin(entry, Bin::Add, z, lo);
        let shl16 = m.bin(entry, Bin::Shl, sum_bounded, k16);
        let lshr16 = m.bin(entry, Bin::LShr, shl16, k16);
        // ((tid << 16) >> 16) & 65535 -> tid & 65535
        let shl_u = m.bin(entry, Bin::Shl, tid, k16);
        let lshr_u = m.bin(entry, Bin::LShr, shl_u, k16);
        let masked = m.bin(entry, Bin::And, lshr_u, k65535);
        // Bfrev(1) -> 0x80000000
        let bfrev = m.emit_dx_op(entry, "unary.i32", Attr::ReadNone, i32t, 30, &[k1]);

        // FMax / FMin / FMad
        let f1 = m.f32(1.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());
        let f3 = m.f32(3.0f32.to_bits());
        let fmax_const = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f1, f2]);
        let fmad_const =
            m.emit_dx_op(entry, "tertiary.f32", Attr::ReadNone, f32t, 46, &[f2, f3, fmax_const]);
        let f_in = m.cast(entry, Cast::SiToFp, tid, f32t);
        let fmax1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[f_in, f1]);
        let fmax2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 35, &[fmax1, f2]);
        let fmin1 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmax2, fmad_const]);
        let fmin2 = m.emit_dx_op(entry, "binary.f32", Attr::ReadNone, f32t, 36, &[fmin1, fmad_const]);
        let f_bits = m.cast(entry, Cast::Bitcast, fmin2, i32t);

        // Uniform heap handle with nonUniformIndex = true -> cleared to false
        let cbuf_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[k0, bfalse, bfalse],
        );
        let cb_load = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[cbuf_h, k0],
        );
        let cb_w = m.extract(entry, cb_load, 0);
        let cb_idx = m.bin(entry, Bin::Add, cb_w, k4);
        let nu_h = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadNone,
            h_ty,
            218,
            &[cb_idx, bfalse, btrue],
        );
        let ann = m.emit_dx_op(
            entry,
            "annotateHandle",
            Attr::ReadNone,
            h_ty,
            216,
            &[nu_h, k0],
        );
        let mask1 = m.i8(1);
        let buf = m.emit_dx_op(
            entry,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            r_ty,
            139,
            &[ann, lshr16, k0, mask1, k4],
        );
        let bw = m.extract(entry, buf, 0);

        let a1 = m.bin(entry, Bin::Add, bw, masked);
        let a2 = m.bin(entry, Bin::Add, a1, bfrev);
        let a3 = m.bin(entry, Bin::Add, a2, f_bits);
        let _w = m.call(entry, writes, vec![a3, k0]);
        m.terminate(entry, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);

        let mut heap_calls = 0usize;
        let mut heap_nu_true = 0usize;
        let mut shl_count = 0usize;
        let mut lshr_count = 0usize;
        let mut bfrev_count = 0usize;
        let mut fmax_count = 0usize;
        let mut fmin_count = 0usize;
        let mut fmad_count = 0usize;
        let mut has_80000000 = false;
        let mut has_17336 = false;
        for &id in &m.blocks[entry].body {
            match &m.insts[id as usize].op {
                Op::Bin(Bin::Shl, _, _) => shl_count += 1,
                Op::Bin(Bin::LShr, _, _) => lshr_count += 1,
                Op::Bin(Bin::Add, _, k) | Op::Bin(Bin::Sub, _, k) => {
                    if m.int_k(*k) == Some((32, 0x8000_0000)) {
                        has_80000000 = true;
                    }
                    if m.int_k(*k) == Some((32, 17336)) {
                        has_17336 = true;
                    }
                }
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.createHandleFromHeap" => {
                        heap_calls += 1;
                        if args.get(3).is_some_and(|&nu| m.int_k(nu) == Some((1, 1))) {
                            heap_nu_true += 1;
                        }
                    }
                    "dx.op.unary.i32" => bfrev_count += 1,
                    "dx.op.binary.f32" => {
                        if m.int_k(args[0]) == Some((32, 35)) {
                            fmax_count += 1;
                        } else if m.int_k(args[0]) == Some((32, 36)) {
                            fmin_count += 1;
                        }
                    }
                    "dx.op.tertiary.f32" => fmad_count += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        assert!(!has_17336, "17336 add/sub pair should cancel");
        assert_eq!(shl_count, 0, "both shl(16) should fold away");
        assert_eq!(lshr_count, 0, "both lshr(16) should fold away");
        assert_eq!(bfrev_count, 0, "Bfrev(1) should constant fold");
        assert!(has_80000000, "folded Bfrev(1) constant 0x80000000 should be used");
        assert_eq!(fmax_count, 1, "nested FMax should collapse to one");
        assert_eq!(fmin_count, 1, "redundant FMin should collapse to one");
        assert_eq!(fmad_count, 0, "constant FMad should fold");
        assert!(heap_calls >= 1);
        assert_eq!(heap_nu_true, 0, "wave-uniform heap handle should clear nonUniformIndex");
    }

    #[test]
    fn folds_urem_pow2_add_low_mask_umin_cmp0_and_bool_selects() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let kneg1 = m.k(i32t, 32, u64::from(u32::MAX));
        let kneg32 = m.k(i32t, 32, u64::from((-32i32) as u32));
        let k32 = m.i32(32);
        let k4096 = m.i32(4096);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        // ((tid & -32) + (lane & 31)) % 32 -> (lane & 31)
        let aligned = m.bin(entry, Bin::And, tid, kneg32);
        let k31 = m.k(i32t, 32, 31);
        let lane_bound = m.bin(entry, Bin::And, lane, k31);
        let sum = m.bin(entry, Bin::Add, aligned, lane_bound);
        let urem = m.bin(entry, Bin::URem, sum, k32);

        // cmp ne (UMin(tid, 4096)), 0 inside known != 0 branch -> folds
        let not_zero = m.cmp(entry, pred::EQ, tid, k0);
        let nz_blk = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(not_zero, join, nz_blk));

        let umin_z = m.emit_dx_op(nz_blk, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k4096]);
        let cmp_umin = m.cmp(nz_blk, pred::NE, umin_z, k0);
        // select(c, -1, 0) == -1 -> c, plus select(c, false, true), select(c, true, x), select(c, x, false)
        let extra_c = m.cmp(nz_blk, pred::IULT, tid, k32);
        let neg_or_zero = m.select(nz_blk, cmp_umin, kneg1, k0);
        let is_neg = m.cmp(nz_blk, pred::EQ, neg_or_zero, kneg1);
        let inv = m.select(nz_blk, is_neg, bfalse, btrue);
        let or_x = m.select(nz_blk, inv, btrue, extra_c);
        let and_x = m.select(nz_blk, or_x, extra_c, bfalse);
        let sel_z = m.cast(nz_blk, Cast::ZExt, and_x, i32t);
        m.terminate(nz_blk, Term::Br(join));

        let phi_b = m.phi(join, i1t);
        m.set_phi(phi_b, vec![(btrue, entry), (and_x, nz_blk)]);
        let phi_res = m.phi(join, i32t);
        m.set_phi(phi_res, vec![(k0, entry), (sel_z, nz_blk)]);
        let out = m.bin(join, Bin::Add, urem, phi_res);
        let _w = m.call(join, writes, vec![out, k0]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        let reached = m.reached();
        for (bi, blk) in m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                assert!(
                    !matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)),
                    "URem pow2 should lower to And"
                );
                if matches!(m.insts[id as usize].op, Op::Select(..)) {
                    panic!("i1 selects and cmp_umin select should all simplify away");
                }
            }
        }
    }

    #[test]
    fn folds_pow2_udiv_xor_select_unary_bits_and_wave32_ballot() {
        let before = crate::emit::lower::TEST_HOST_WAVE32.replace(Some(true));
        let result = std::panic::catch_unwind(|| {
            let Kit {
                mut m,
                b: entry,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let k8 = m.i32(8);
            let k32 = m.i32(32);
            let k_dead = m.k(i32t, 32, 0x0000_00F0);
            let btrue = m.bool(true);
            let bfalse = m.bool(false);

            let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
            let tid2 = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);
            let lane = m.emit_dx_op(entry, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
            let lane_uge_32 = m.cmp(entry, pred::IUGE, lane, k32);
            let div8 = m.bin(entry, Bin::UDiv, tid, k8);

            let ballot = m.emit_dx_op(entry, "waveActiveBallot", Attr::NoUnwind, four, 116, &[btrue]);
            let hi = m.extract(entry, ballot, 1);
            let lo = m.extract(entry, ballot, 0);
            let c = m.cmp(entry, pred::IULT, tid, k32);
            let s0 = m.select(entry, c, k0, lo);
            let s1 = m.select(entry, c, lo, k0);
            let cb0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s0]);
            let cb1 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[s1]);
            let sum_cb = m.bin(entry, Bin::Add, cb0, cb1);
            let any_set = m.cmp(entry, pred::NE, sum_cb, k0);

            let c_neg = m.bin(entry, Bin::Xor, c, btrue);
            let c2 = m.cmp(entry, pred::IULT, tid2, k32);
            let sel_not = m.select(entry, c_neg, bfalse, c2);
            let sel_not_neg = m.bin(entry, Bin::Xor, sel_not, btrue);
            let taut = m.bin(entry, Bin::Or, sel_not, sel_not_neg);

            let fbl0 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k0]);
            let fbl4 = m.emit_dx_op(entry, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[k_dead]);

            let sel_not_i = m.cast(entry, Cast::ZExt, sel_not, i32t);
            let any_set_i = m.cast(entry, Cast::ZExt, any_set, i32t);
            let lane_guard_i = m.select(entry, lane_uge_32, k32, k8);
            let taut_i = m.select(entry, taut, k1, hi);

            let _w0 = m.call(entry, writes, vec![div8, hi]);
            let _w1 = m.call(entry, writes, vec![any_set_i, sel_not_i]);
            let _w2 = m.call(entry, writes, vec![lane_guard_i, taut_i]);
            let _w3 = m.call(entry, writes, vec![fbl0, fbl4]);
            m.terminate(entry, Term::Ret);

            m.optimise(ALL);

            let mut saw_lshr = false;
            let body = &m.blocks[entry].body;
            for &id in body {
                let op = &m.insts[id as usize].op;
                if let Op::Bin(Bin::LShr, _, sh) = op
                    && m.int_k(*sh) == Some((32, 3))
                {
                    saw_lshr = true;
                }
                assert!(!matches!(op, Op::Bin(Bin::UDiv, _, _)), "pow2 UDiv should lower to LShr");
                assert!(!matches!(op, Op::Extract(_, 1)), "Wave32 ballot extract 1 should fold to 0");
                if let Op::Call(f, args) = op
                    && m.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                {
                    panic!("all unaryBits (countbits + const FirstbitLo) should fold or be eliminated, found {:?}", args);
                }
                assert!(!matches!(op, Op::Select(..)), "inverted/constant i1 select and lane_uge_32 select should fold");
            }
            assert!(saw_lshr, "div8 should become lshr by 3");
        });
        crate::emit::lower::TEST_HOST_WAVE32.set(before);
        result.unwrap();
    }

    #[test]
    fn wave_uniform_tracks_srv_loads_and_uniform_phis_and_rejects_divergent_phis() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let r_ty = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8t = m.int(8);
        let k8_0 = m.i8(0);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k11 = m.i32(11);
        let u_undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let k4 = m.i32(4);
        let k32 = m.i32(32);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let bind = m.aggregate(bind_ty, &[k0, k0, k0, k8_0]);

        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let srv_b = m.emit_dx_op(entry, "createHandleFromBinding", Attr::ReadNone, h_ty, 217, &[bind, k0, bfalse]);
        let srv_h = m.emit_dx_op(entry, "annotateHandle", Attr::ReadNone, h_ty, 216, &[srv_b, props]);

        // Uniform diamond: uniform groupId branch + uniform SRV rawBufferLoad -> Phi -> uniform heap index.
        let uni_c = m.cmp(entry, pred::NE, gid, k0);
        let u_left = m.new_block();
        let u_right = m.new_block();
        let u_join = m.new_block();
        m.terminate(entry, Term::CondBr(uni_c, u_left, u_right));

        let off_l = m.bin(u_left, Bin::Shl, gid, k4);
        let load_l = m.emit_dx_op(u_left, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, off_l, u_undef, mask1, k4]);
        let val_l = m.extract(u_left, load_l, 0);
        m.terminate(u_left, Term::Br(u_join));

        let load_r = m.emit_dx_op(u_right, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[srv_h, k32, u_undef, mask1, k4]);
        let val_r = m.extract(u_right, load_r, 0);
        m.terminate(u_right, Term::Br(u_join));

        let phi_u = m.phi(u_join, i32t);
        m.set_phi(phi_u, vec![(val_l, u_left), (val_r, u_right)]);
        let nu_cleared = m.emit_dx_op(u_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_u, bfalse, btrue]);
        let ann_u = m.emit_dx_op(u_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_cleared, props]);
        let use_u = m.emit_dx_op(u_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_u, k0, u_undef, mask1, k4]);
        let use_u0 = m.extract(u_join, use_u, 0);

        // Divergent diamond: divergent threadId branch joining constant inputs -> Phi must stay non-uniform.
        let div_c = m.cmp(u_join, pred::NE, tid, k0);
        let d_left = m.new_block();
        let d_right = m.new_block();
        let d_join = m.new_block();
        m.terminate(u_join, Term::CondBr(div_c, d_left, d_right));
        m.terminate(d_left, Term::Br(d_join));
        m.terminate(d_right, Term::Br(d_join));

        let phi_d = m.phi(d_join, i32t);
        m.set_phi(phi_d, vec![(k0, d_left), (k1, d_right)]);
        let nu_kept = m.emit_dx_op(d_join, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[phi_d, bfalse, btrue]);
        let ann_d = m.emit_dx_op(d_join, "annotateHandle", Attr::ReadNone, h_ty, 216, &[nu_kept, props]);
        let use_d = m.emit_dx_op(d_join, "rawBufferLoad.i32", Attr::ReadOnly, r_ty, 139, &[ann_d, k0, u_undef, mask1, k4]);
        let use_d0 = m.extract(d_join, use_d, 0);
        let _w = m.call(d_join, writes, vec![use_u0, use_d0]);
        m.terminate(d_join, Term::Ret);

        m.optimise(ALL);

        let heap_nu_flag_of = |handle: V| -> Option<bool> {
            let V::Inst(id) = handle else { return None };
            if let Op::Call(f, args) = &m.insts[id as usize].op
                && m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                && let Some(&nu) = args.get(3)
                && let Some((1, v)) = m.int_k(nu)
            {
                return Some(v != 0);
            }
            None
        };
        assert_eq!(
            heap_nu_flag_of(nu_cleared),
            Some(false),
            "uniform SRV + uniform Phi should clear nonUniformIndex"
        );
        assert_eq!(
            heap_nu_flag_of(nu_kept),
            Some(true),
            "divergent diamond Phi/select must keep nonUniformIndex=true"
        );
    }

    #[test]
    fn wave_uniform_and_rlf_fold_collapse_helper_lane_select() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k8 = m.i32(8);

        let lp = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(lp));

        let idx = m.phi(lp, i32t);
        let rlf = m.emit_dx_op(lp, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(lp, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let sel = m.select(lp, helper, idx, rlf);
        let next = m.bin(lp, Bin::Add, sel, k1);
        m.set_phi(idx, vec![(k0, entry), (next, lp)]);
        let done = m.cmp(lp, pred::IULT, next, k8);
        m.terminate(lp, Term::CondBr(done, lp, exit));

        let _w = m.call(exit, writes, vec![next, k0]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, lp, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform helper-lane RLF select should fold away, found {name}"
                    );
                    assert_ne!(name, "dx.op.isHelperLane.i1", "isHelperLane guard should fold away");
                }
            }
        }
    }

    #[test]
    fn select_facts_and_or_pairs_collapse_exec_chains() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let kt = m.bool(true);
        let kf = m.bool(false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        let guard = m.call(entry, reads, vec![k0, k1]);
        let a = m.cmp(entry, pred::NE, guard, k0);
        let b = m.cmp(entry, pred::NE, guard, k1);
        let not_b = m.bin(entry, Bin::Xor, b, kt);
        // !a || !b == false on false branch => both `a` and `b` hold.
        let exit_cond = m.select(entry, a, not_b, kt);
        let body = m.new_block();
        let early = m.new_block();
        m.terminate(entry, Term::CondBr(exit_cond, early, body));
        m.terminate(early, Term::Ret);

        let g2 = m.call(body, reads, vec![k1, k0]);
        let p = m.cmp(body, pred::EQ, g2, k0);
        let q = m.cmp(body, pred::EQ, g2, k1);
        let not_q = m.bin(body, Bin::Xor, q, kt);
        // !p && !q == false on false branch => `p || q` holds.
        let pair_cond = m.select(body, p, kf, not_q);
        let inner = m.new_block();
        m.terminate(body, Term::CondBr(pair_cond, early, inner));

        let x = m.call(inner, reads, vec![k2, k0]);
        let flag = m.cmp(inner, pred::EQ, x, k2);
        let and_inner = m.bin(inner, Bin::And, q, flag);
        let sel_or = m.select(inner, p, flag, and_inner);
        let exec_and = m.bin(inner, Bin::And, b, sel_or);
        let exec_final = m.bin(inner, Bin::And, a, exec_and);
        let out = m.select(inner, exec_final, x, k0);
        let _w = m.call(inner, writes, vec![out, k0]);
        m.terminate(inner, Term::Ret);

        m.optimise(ALL);

        let writes_arg = m.blocks[inner]
            .body
            .iter()
            .rev()
            .find_map(|&id| match &m.insts[id as usize].op {
                Op::Call(_, args) => Some(args[0]),
                _ => None,
            })
            .unwrap();
        let V::Inst(si) = writes_arg else { panic!("expected select") };
        assert!(
            matches!(m.insts[si as usize].op, Op::Select(c, t, f) if c == flag && t == x && f == k0),
            "expected select and or-pair chain to collapse directly to `flag`"
        );
    }

    #[test]
    fn reconvergent_divergent_branch_in_loop_preserves_uniform_counter_phi() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);

        let start = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k0]);
        let limit = m.emit_dx_op(entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k1]);
        let hdr = m.new_block();
        let body = m.new_block();
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let rlf = m.emit_dx_op(hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = m.emit_dx_op(hdr, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let uni_idx = m.select(hdr, helper, idx, rlf);
        let next = m.bin(hdr, Bin::Add, uni_idx, k1);
        let more = m.cmp(hdr, pred::IULT, uni_idx, limit);
        m.terminate(hdr, Term::CondBr(more, body, exit));

        // Divergent if/else diamond inside loop that reconverges cleanly at `latch`.
        let lane_val = m.call(body, reads, vec![uni_idx, k0]);
        let div_cond = m.cmp(body, pred::EQ, lane_val, k0);
        m.terminate(body, Term::CondBr(div_cond, arm_t, arm_f));
        let _wt = m.call(arm_t, writes, vec![uni_idx, k0]);
        m.terminate(arm_t, Term::Br(latch));
        let _wf = m.call(arm_f, writes, vec![uni_idx, k1]);
        m.terminate(arm_f, Term::Br(latch));
        m.terminate(latch, Term::Br(hdr));

        m.set_phi(idx, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, hdr, body, arm_t, arm_f, latch, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform loop counter Phi with reconvergent inner branch should fold {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn divergent_cbuffer_load_keeps_wave_read_lane_first() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let k0 = m.i32(0);
        let bfalse = m.bool(false);

        let tid = m.emit_dx_op(entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let h = m.emit_dx_op(entry, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[k0, bfalse, bfalse]);
        let cb = m.emit_dx_op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ty, 59, &[h, tid]);
        let w0 = m.extract(entry, cb, 0);
        let rlf = m.emit_dx_op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[w0]);
        let _w = m.call(entry, writes, vec![rlf, k0]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let has_rlf = m.blocks[entry]
            .body
            .iter()
            .any(|&id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(has_rlf, "divergent cbufferLoadLegacy row must not fold waveReadLaneFirst");
    }

    #[test]
    fn fixed_reuses_reads_across_blocks_only_without_buffer_stores() {
        for has_store in [false, true] {
            let Diamond {
                k: Kit { mut m, b, reads, writes, .. },
                x,
                y,
                other,
                join,
                ..
            } = diamond();
            let i32t = m.int(32);
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let store_out = m.function("dx.op.storeOutput.i32", fty, Some(Attr::NoUnwind), false);
            let first = m.call(b, reads, vec![x, y]);
            if has_store {
                m.call(other, writes, vec![x, y]);
            }
            let second = m.call(join, reads, vec![x, y]);
            m.call(join, store_out, vec![first, second]);
            m.optimise(FIXED);
            let out_args = m.blocks[join]
                .body
                .iter()
                .find_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if m.funcs[*g as usize].name == "dx.op.storeOutput.i32" => {
                        Some(args.clone())
                    }
                    _ => None,
                })
                .unwrap();
            assert_eq!(out_args, vec![first, if has_store { second } else { first }]);
        }
    }

    #[test]
    fn divergent_guarded_interval_scan_is_not_rewritten() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k5 = m.i32(5);
        let k64 = m.i32(64);
        let k176 = m.i32(176);
        let kneg1 = m.i32((-1i32) as u32);
        let bfalse = m.bool(false);
        let undef32 = m.undef(i32t);
        let k3_i8 = m.k(i8t, 8, 3);
        let res_ty = m.named_struct(
            "dx.types.ResRet.f32",
            vec![f32t, f32t, f32t, f32t, i32t],
        );
        let handle = m.emit_dx_op(
            entry,
            "createHandleFromHeap",
            Attr::ReadOnly,
            i32t,
            218,
            &[k0, k0, bfalse, bfalse],
        );
        let gid = m.emit_dx_op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let lid = m.emit_dx_op(entry, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[k0]);
        let gbase = m.bin(entry, Bin::Shl, gid, k5);
        let tid = m.bin(entry, Bin::Add, gbase, lid);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cbuf = m.emit_dx_op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ty,
            59,
            &[handle, k0],
        );
        let count = m.extract(entry, cbuf, 0);
        let div_guard = m.cmp(entry, pred::NE, lid, k0);
        let pre = m.new_block();
        let hdr = m.new_block();
        let latch = m.new_block();
        let found = m.new_block();
        let miss = m.new_block();
        let join = m.new_block();
        let outer_exit = m.new_block();

        m.terminate(entry, Term::CondBr(div_guard, pre, outer_exit));
        m.terminate(pre, Term::Br(hdr));

        let i_phi = m.phi(hdr, i32t);
        let idx = m.bin(hdr, Bin::Add, i_phi, k4);
        let off_mul = m.bin(hdr, Bin::Mul, idx, k176);
        let byte_off = m.bin(hdr, Bin::Add, off_mul, k64);
        let raw = m.emit_dx_op(
            hdr,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ty,
            139,
            &[handle, byte_off, undef32, k3_i8, k4],
        );
        let fs = m.extract(hdr, raw, 0);
        let start = m.cast(hdr, Cast::Bitcast, fs, i32t);
        let fl = m.extract(hdr, raw, 1);
        let len = m.cast(hdr, Cast::Bitcast, fl, i32t);
        let end = m.bin(hdr, Bin::Add, start, len);
        let c1 = m.cmp(hdr, pred::IULE, start, tid);
        let c2 = m.cmp(hdr, pred::IUGT, end, tid);
        let hit = m.bin(hdr, Bin::And, c1, c2);
        m.terminate(hdr, Term::CondBr(hit, found, latch));

        let next_i = m.bin(latch, Bin::Add, i_phi, k1);
        let dc = m.cmp(latch, pred::IUGE, next_i, count);
        m.terminate(latch, Term::CondBr(dc, miss, hdr));

        m.terminate(found, Term::Br(join));
        m.terminate(miss, Term::Br(join));
        let res = m.phi(join, i32t);
        m.set_phi(i_phi, vec![(k0, pre), (next_i, latch)]);
        m.set_phi(res, vec![(idx, found), (kneg1, miss)]);
        m.call(join, writes, vec![res, k0]);
        m.terminate(join, Term::Br(outer_exit));
        m.terminate(outer_exit, Term::Ret);

        m.optimise(ALL);
        assert!(
            !m.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot"),
            "divergent-guarded interval scan must not be rewritten to waveActiveBallot"
        );
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches(true);
            m2.single_latches(true);
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches(true);
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches(true);
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders Г— 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn folds_binary_i32_identities_pow2_mul_and_ubfe_of_shl() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let undef = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let m15 = s.m.i8(15);
        let k0 = s.m.i32(0);
        let k4 = s.m.i32(4);
        let k24 = s.m.i32(24);
        let k128 = s.m.i32(128);
        let kmask = s.m.i32(0xFFFC);
        let kmax = s.m.i32(u32::MAX);
        let kimin = s.m.i32(0x8000_0000);
        let kimax = s.m.i32(0x7FFF_FFFF);

        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        // Load a dynamic base x bounded below MAX_BYTE so Shader::op's MAX_BYTE clamp folds too.
        let r_in = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, k0, undef, m1, k4]);
        let raw_x = s.m.extract(b, r_in, 0);
        let x = s.m.bin(b, Bin::And, raw_x, kmask);
        let umax0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[k0, x]);
        let umin_max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[umax0, kmax]);
        let imax_min = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 37, &[umin_max, kimin]);
        let imin_max = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 38, &[imax_min, kimax]);
        // Two adjacent loads at imin_max (= x) and x + 4 should coalesce via WIDE!
        let l0 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, imin_max, undef, m1, k4]);
        let x4 = s.m.bin(b, Bin::Add, x, k4);
        let l1 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[h_srv, x4, undef, m1, k4]);
        let v0 = s.m.extract(b, l0, 0);
        let v1 = s.m.extract(b, l1, 0);

        // mul(v0, 128) -> shl(v0, 7)
        let prod = s.m.bin(b, Bin::Mul, v0, k128);

        // Ubfe(4, 24, v1 << 24) -> v1 & 15
        let sh = s.m.bin(b, Bin::Shl, v1, k24);
        let ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[k4, k24, sh]);

        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, k0, undef, prod, ubfe, v0, v1, m15, k4]);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        let body = &s.m.blocks[b].body;
        let has_binary_i32 = body.iter().any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.i32"));
        let has_mul = body.iter().any(|&id| matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Mul, _, _)));
        let has_ubfe = body.iter().any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.tertiary.i32"));
        let raw_loads = body.iter().filter(|&&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32")).count();

        assert!(!has_binary_i32, "all binary.i32 identity clamps should fold away");
        assert!(!has_mul, "power-of-two mul should strength-reduce to shl");
        assert!(!has_ubfe, "Ubfe(4, 24, x << 24) should fold to x & 15");
        assert_eq!(raw_loads, 2, "initial load + coalesced 2-dword load at x");
    }

    #[test]
    fn selective_fast_fp_preserves_sv_position_and_contracts_shading() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let i32t = s.t.i32;
        let i8t = s.m.int(8);
        let ptr = s.m.global("in", f32t, 3);
        let [a, x, c] = std::array::from_fn(|_| s.m.load(b, ptr));

        // SV_Position (sigId 0) computation: must stay strictly unfused and strict IEEE!
        let pos_mul = s.m.bin(b, Bin::Mul, a, x);
        let pos_add = s.m.bin(b, Bin::Add, pos_mul, c);

        // TEXCOORD0 (sigId 1) shading computation: safe to contract to FMad and mark `fast`!
        let tex_mul = s.m.bin(b, Bin::Mul, x, c);
        let tex_add = s.m.bin(b, Bin::Add, tex_mul, a);

        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let c0 = s.m.int_const(i8t, 0);
        let void = s.t.void;
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[k0, k0, c0, pos_add]);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[k1, k0, c0, tex_add]);
        s.m.terminate(b, Term::Ret);

        s.m.set_fast_fp(true);
        s.m.set_strict_outputs(vec![0]);
        s.m.set_allow_fmad_contract(true);
        s.m.optimise(FOLD | DEAD);

        // SV_Position backward slice must remain strict and unfused.
        let strict = s.m.strict_fp_insts();
        let V::Inst(pm) = pos_mul else { unreachable!() };
        let V::Inst(pa) = pos_add else { unreachable!() };
        let V::Inst(ta) = tex_add else { unreachable!() };
        assert!(strict[pm as usize], "SV_Position fmul must be strict");
        assert!(strict[pa as usize], "SV_Position fadd must be strict");
        assert!(matches!(s.m.insts[pa as usize].op, Op::Bin(Bin::Add, ..)));

        // Non-position TEXCOORD0 must contract to FMad and not be marked strict.
        assert!(!strict[ta as usize], "TEXCOORD0 must not be strict");
        assert!(matches!(
            &s.m.insts[ta as usize].op,
            Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                && s.m.int_value(args[0]) == Some(46)
        ));
        let _ = i32t;
    }

    #[test]
    fn post_shift_fixed_table_offset_hoists_duplicate_t252_loads() {
        let mut s = crate::emit::shader::Shader::new(false);
        let entry = s.entry;
        let left = s.m.new_block();
        let right = s.m.new_block();
        let join = s.m.new_block();

        let i32t = s.t.i32;
        let ud_h = s.user_data_handle();
        let k0 = s.m.i32(0);
        let k2 = s.m.i32(2);
        let k4 = s.m.i32(4);
        let k5 = s.m.i32(5);
        let k20 = s.m.i32(20);
        let m1 = s.m.i8(1);
        let undef = s.m.undef(i32t);
        let cbuf = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, k0]);
        let tbl_base = s.m.extract(entry, cbuf, 0);
        let cond = s.m.cmp(entry, pred::NE, tbl_base, k0);
        let t252 = s.root_srv_handle(SLOT_TABLES);
        s.m.terminate(entry, Term::CondBr(cond, left, right));

        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let emit_t252_load = |s: &mut crate::emit::shader::Shader, blk: usize| -> V {
            let shr = s.m.bin(blk, Bin::LShr, tbl_base, k5);
            let shl = s.m.bin(blk, Bin::Shl, shr, k2);
            let off = s.m.bin(blk, Bin::Add, shl, k20);
            let ld = s.op(blk, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[t252, off, undef, m1, k4]);
            s.m.extract(blk, ld, 0)
        };
        let v_left = emit_t252_load(&mut s, left);
        s.m.terminate(left, Term::Br(join));
        let v_right = emit_t252_load(&mut s, right);
        s.m.terminate(right, Term::Br(join));

        let phi = s.m.phi(join, i32t);
        s.m.set_phi(phi, vec![(v_left, left), (v_right, right)]);
        let ptr = s.m.global("out", i32t, 3);
        s.m.store(join, ptr, phi);
        s.m.terminate(join, Term::Ret);

        s.m.optimise(ALL);

        let total_t252: usize = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(total_t252, 1, "duplicate post-shift t252 loads must hoist and deduplicate to 1");
    }

    #[test]
    fn select_trees_collapse_and_factor_common_guards() {
        let mut m = Module::default();
        let b = m.new_block();
        let i1t = m.int(1);
        let ptr = m.global("in", i1t, 3);
        let [c1, c2, c3, d, x, y] = std::array::from_fn(|_| m.load(b, ptr));
        let fls = m.bool(false);

        // Two branches with duplicated 2-step `select(c2, select(c1, false, v), v)` guards
        let a1 = m.select(b, c1, fls, x);
        let a2 = m.select(b, c2, a1, x);
        let a3 = m.select(b, c3, a2, x);
        let b1 = m.select(b, c1, fls, y);
        let b2 = m.select(b, c2, b1, y);
        let b3 = m.select(b, c3, b2, y);
        let out = m.select(b, d, a3, b3);
        m.store(b, ptr, out);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE);

        let select_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        // Original had 7 selects; collapsing + factoring leaves only 2 selects:
        // `select(c3 & c2 & c1, false, select(d, x, y))`!
        assert_eq!(select_count, 2, "7 nested duplicated selects should collapse to 2");
    }

    #[test]
    fn raw_load_mask_narrows_trailing_lanes_and_keeps_leading_ones() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(3);
        let undef = s.m.undef(s.t.i32);
        let k4 = s.m.i32(4);
        let k32 = s.m.i32(32);
        let k64 = s.m.i32(64);
        let m15 = s.m.i8(15);

        // Load 1: mask=15 at 32, only lane 0 extracted -> narrows to mask=1 at 32.
        let l0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k32, undef, m15, k4]);
        let e0 = s.m.extract(b, l0, 0);

        // Load 2: mask=15 at 64, only lane 2 extracted -> mask=7, still at 64 and still lane 2:
        // the load is not moved forward to 72 (vodka PR #142 by @nuntax).
        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k64, undef, m15, k4]);
        let e1 = s.m.extract(b, l1, 2);

        let ptr = s.m.global("out", s.t.f32, 3);
        s.m.store(b, ptr, e0);
        s.m.store(b, ptr, e1);
        s.m.terminate(b, Term::Ret);

        s.m.optimise(DEAD | FOLD | LOADS);

        let args0 = s.m.call_args(l0, "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(s.m.int_k(args0[4]), Some((8, 1)));
        let args1 = s.m.call_args(l1, "dx.op.rawBufferLoad.f32").unwrap();
        assert_eq!(s.m.int_k(args1[2]), Some((32, 64)));
        assert_eq!(s.m.int_k(args1[4]), Some((8, 7)));
        assert!(matches!(s.m.op_of(e1), Some(Op::Extract(src, 2)) if *src == l1));
    }

    #[test]
    fn folds_and_of_ubfe_and_med3_constant_clamp() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr_i = s.m.global("in_i", s.t.i32, 3);
        let ptr_f = s.m.global("in_f", s.t.f32, 3);
        let iv = s.m.load(b, ptr_i);
        let fv = s.m.load(b, ptr_f);

        // and(Ubfe(16, 8, iv), 255) -> Ubfe(8, 8, iv)
        let k16 = s.m.i32(16);
        let k8 = s.m.i32(8);
        let k255 = s.m.i32(255);
        let ubfe = s.op(b, "tertiary.i32", Attr::ReadNone, s.t.i32, 52, &[k16, k8, iv]);
        let masked = s.m.bin(b, Bin::And, ubfe, k255);

        // med3(fv, 0.0, 1.0) = FMax(FMin(fv, 0.0), FMin(FMax(fv, 0.0), 1.0)) -> Saturate(fv)
        let f0 = s.m.f32(0.0f32.to_bits());
        let f1 = s.m.f32(1.0f32.to_bits());
        let mn0 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[fv, f0]);
        let mx0 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[fv, f0]);
        let mn1 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[mx0, f1]);
        let med = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[mn0, mn1]);

        s.m.store(b, ptr_i, masked);
        s.m.store(b, ptr_f, med);
        s.m.terminate(b, Term::Ret);

        s.m.set_fast_fp(true);
        s.m.optimise(DEAD | FOLD | REUSE);

        assert!(matches!(
            s.m.call_args(masked, "dx.op.tertiary.i32"),
            Some([op, w, off, val]) if s.m.int_value(*op) == Some(52)
                && s.m.int_value(*w) == Some(8)
                && s.m.int_value(*off) == Some(8)
                && *val == iv
        ));
        let has_binary_f32 = s.m.blocks[b]
            .body
            .iter()
            .any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.binary.f32"));
        let has_sat = s.m.blocks[b]
            .body
            .iter()
            .any(|&id| matches!(&s.m.insts[id as usize].op, Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.unary.f32" && s.m.int_value(args[0]) == Some(7)));
        assert!(!has_binary_f32, "med3(x, 0.0, 1.0) should collapse all FMin/FMax calls");
        assert!(has_sat, "med3(x, 0.0, 1.0) should fold to Saturate(x)");
    }

    #[test]
    fn narrow_guarded_selects_skips_dead_selects() {
        let Kit {
            mut m,
            b: entry,
            pure,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let k7 = m.i32(7);
        let k1000 = m.i32(1000);

        let flag = m.call(entry, load_input, vec![k0, k0]);
        let new_val = m.call(entry, load_input, vec![k0, k1]);
        let old_val = m.call(entry, load_input, vec![k0, k2]);
        let cond = m.cmp(entry, pred::NE, flag, k0);

        let s_inner = m.select(entry, cond, new_val, old_val);
        let u = m.bin(entry, Bin::Add, s_inner, k1);
        let call_res = m.call(entry, pure, vec![u, k1000]);
        let s_mid = m.select(entry, cond, call_res, u);
        let wrap_mid = m.bin(entry, Bin::Xor, s_mid, k7);
        let s_outer = m.select(entry, cond, wrap_mid, old_val);
        m.call(entry, writes, vec![s_outer, k0]);
        m.terminate(entry, Term::Ret);

        let cases = [[1u32, 50, 200], [0u32, 50, 200]];
        let expected: Vec<_> = cases.iter().map(|inputs| run(&m, inputs)[0].1[0]).collect();

        m.optimise(ALL);
        for (inputs, want) in cases.iter().zip(expected) {
            assert_eq!(run(&m, inputs)[0].1[0], want);
        }
    }

    #[test]
    fn narrow_guarded_selects_handles_pure_calls_and_multi_use_dags() {
        let Kit {
            mut m,
            b: entry,
            pure,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let k5 = m.i32(5);

        let flag = m.call(entry, load_input, vec![k0, k0]);
        let new_val = m.call(entry, load_input, vec![k0, k1]);
        let old_val = m.call(entry, load_input, vec![k0, k2]);
        let cond = m.cmp(entry, pred::NE, flag, k0);

        let s_in = m.select(entry, cond, new_val, old_val);
        let shared = m.call(entry, pure, vec![s_in, k5]);
        let sq = m.bin(entry, Bin::Mul, shared, shared);
        let side_a = m.bin(entry, Bin::Add, sq, k1);
        let side_b = m.bin(entry, Bin::Xor, shared, k3);
        let s_a = m.select(entry, cond, side_a, old_val);
        let s_b = m.select(entry, cond, side_b, old_val);
        m.call(entry, writes, vec![s_a, k0]);
        m.call(entry, writes, vec![s_b, k1]);
        m.terminate(entry, Term::Ret);

        let cases = [[1u32, 7, 100], [0u32, 7, 100]];
        let expected: Vec<_> = cases.iter().map(|inputs| run(&m, inputs)).collect();

        m.optimise(ALL);
        for (inputs, want) in cases.iter().zip(expected) {
            assert_eq!(run(&m, inputs), want);
        }
        let select_count = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(select_count, 2, "inner select s_in should be eliminated");
    }

    #[test]
    fn fold_simple_diamonds_collapses_small_pure_branch_preserving_results() {
        let Kit {
            mut m,
            b: entry,
            pure: _,
            reads: _,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k10, k20) = (m.i32(0), m.i32(1), m.i32(2), m.i32(10), m.i32(20));

        let flag = m.call(entry, load_input, vec![k0, k0]);
        let x = m.call(entry, load_input, vec![k0, k1]);
        let cond = m.cmp(entry, pred::NE, flag, k0);
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let merge = m.new_block();
        m.terminate(entry, Term::CondBr(cond, arm_t, arm_f));

        let vt = m.bin(arm_t, Bin::Add, x, k10);
        m.terminate(arm_t, Term::Br(merge));
        let vf = m.bin(arm_f, Bin::Mul, x, k20);
        m.terminate(arm_f, Term::Br(merge));

        let phi = m.phi(merge, i32t);
        m.set_phi(phi, vec![(vt, arm_t), (vf, arm_f)]);
        m.call(merge, writes, vec![phi, k2]);
        m.terminate(merge, Term::Ret);

        let cases = [[1u32, 7], [0u32, 7]];
        let expected: Vec<_> = cases.iter().map(|inputs| run(&m, inputs)[0].1[0]).collect();

        m.optimise(ALL);
        for (inputs, want) in cases.iter().zip(expected) {
            assert_eq!(run(&m, inputs)[0].1[0], want);
        }
        assert!(
            matches!(m.blocks[entry].term, Some(Term::Ret)),
            "folded diamond should merge into a single straight-line block"
        );
    }

    #[test]
    fn finite_nonzero_proves_frisvad_onb_and_u32_range_respects_wave_barrier() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr_f = s.m.global("in_f", s.t.f32, 3);
        let raw_nz = s.m.load(b, ptr_f);
        let sat_nz = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[raw_nz]);
        let f0 = s.m.f32(0.0f32.to_bits());
        let fp1 = s.m.f32(1.0f32.to_bits());
        let fm1 = s.m.f32((-1.0f32).to_bits());
        let ge0 = s.m.cmp(b, pred::OGE, sat_nz, f0);
        let sign = s.m.select(b, ge0, fp1, fm1);
        let frisvad = s.m.bin(b, Bin::Add, sat_nz, sign);
        assert!(
            s.m.finite_nonzero(frisvad, 8),
            "Frisvad ONB n.z + (n.z >= 0 ? 1 : -1) must be proven finite & nonzero"
        );

        // `u32_range` must NOT propagate per-lane dominating branch `facts.upper`
        // through `dx.op.waveReadLaneFirst` (opcode 118).
        let k0 = s.m.i32(0);
        let tid = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, s.t.i32, 95, &[k0]);
        s.m.set_threads(Some([64, 1, 1]));
        let rlf = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[tid]);
        let mut facts = Facts::new(s.m.insts.len());
        facts.upper.insert(tid, 3);
        assert_eq!(s.m.u32_range(tid, &facts, 16, &mut Vec::new()), (0, 3));
        assert_eq!(
            s.m.u32_range(rlf, &facts, 16, &mut Vec::new()),
            (0, 63),
            "waveReadLaneFirst must ignore per-lane branch upper bound and keep thread-group bound"
        );
    }

    #[test]
    fn wave7d_denormal_fcmp_snan_bitcast_and_branch_polarity() {
        // 1. Subnormal fcmp: FTZ=false (0x1 != 0.0) disagrees with FTZ=true (0.0 == 0.0) -> must NOT fold!
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let sub = s.m.f32(1); // smallest positive subnormal
        let zero = s.m.f32(0);
        let cmp_sub = s.m.cmp(b, pred::OEQ, sub, zero);
        // Normal constant comparison agrees under both FTZ modes -> folds to false.
        let one = s.m.f32(1.0f32.to_bits());
        let cmp_norm = s.m.cmp(b, pred::OEQ, one, zero);
        // 2. sNaN bitcast i32->f32 must NOT fold (`0x7f80_0001`).
        let snan_i = s.m.i32(0x7f80_0001);
        let snan_f = s.m.cast(b, Cast::Bitcast, snan_i, s.t.f32);
        // 3. `branch_on_plain_conditions`: CondBr(xor c, true, t, f) -> CondBr(c, f, t).
        let t_blk = s.m.new_block();
        let f_blk = s.m.new_block();
        let b_true = s.m.bool(true);
        let inv = s.m.bin(b, Bin::Xor, cmp_sub, b_true);
        let ptr_f = s.m.global("out_f", s.t.f32, 3);
        let ptr_i = s.m.global("out_i", s.t.i32, 3);
        s.m.store(b, ptr_f, snan_f);
        let k_norm = s.m.cast(b, Cast::ZExt, cmp_norm, s.t.i32);
        s.m.store(b, ptr_i, k_norm);
        s.m.terminate(b, Term::CondBr(inv, t_blk, f_blk));
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        s.m.store(t_blk, ptr_i, k1);
        s.m.terminate(t_blk, Term::Ret);
        s.m.store(f_blk, ptr_i, k2);
        s.m.terminate(f_blk, Term::Ret);

        s.m.optimise(DEAD | FOLD);

        assert!(
            matches!(s.m.blocks[b].term, Some(Term::CondBr(c, t, f)) if c == cmp_sub && t == f_blk && f == t_blk),
            "CondBr(xor cmp_sub, true, t, f) must keep un-folded subnormal cmp_sub and swap targets"
        );
        assert!(
            matches!(s.m.op_of(snan_f), Some(Op::Cast(Cast::Bitcast, _))),
            "sNaN bitcast i32->f32 must remain un-folded"
        );
        // Normal compare folded to false -> store zero.
        assert!(
            s.m.blocks[b].body.iter().any(|&id| matches!(
                s.m.insts[id as usize].op,
                Op::Store(p, v) if p == ptr_i && s.m.int_k(v) == Some((32, 0))
            )),
            "normal float compare 1.0 == 0.0 must fold to 0"
        );
    }

    #[test]
    fn wave7d_strict_ulp_value_range_folds_and_amd_guards() {
        let mut s = crate::emit::shader::Shader::new(true);
        let b = s.entry;
        let ptr_f = s.m.global("in_f", s.t.f32, 3);
        let x = s.m.load(b, ptr_f);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
        let eps = s.m.f32(1.0e-5f32.to_bits());
        let pos = s.m.bin(b, Bin::Add, sat, eps); // in [1e-5, 1 + 1e-5] -> provably nonzero finite!
        let f0 = s.m.f32(0.0f32.to_bits());
        let eq0 = s.m.cmp(b, pred::OEQ, pos, f0);
        let prod = s.m.bin(b, Bin::Mul, pos, sat);
        // select((pos == 0) || (sat == 0), +0.0, pos * sat): both finite & nonneg -> folds to prod!
        let eq0_sat = s.m.cmp(b, pred::OEQ, sat, f0);
        let any_z = s.m.bin(b, Bin::Or, eq0, eq0_sat);
        let guard = s.m.select(b, any_z, f0, prod);
        // Meanwhile `-1.0 * sat` keeps sign-of-zero guard if sat could be +0.0!
        let neg1 = s.m.f32((-1.0f32).to_bits());
        let neg_prod = s.m.bin(b, Bin::Mul, neg1, sat);
        let neg_guard = s.m.select(b, eq0_sat, f0, neg_prod);

        // AMD guards preserve waveReadLaneFirst and NonUniform when enabled.
        let k5 = s.m.i32(5);
        let first = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[k5]);
        let i8_ty = s.m.int(8);
        let i8_ptr = s.m.ptr(i8_ty);
        let h_ty = s.m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let b_false = s.m.bool(false);
        let b_true = s.m.bool(true);
        let handle = s.op(b, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[first, b_false, b_true]);
        let ptr_i = s.m.global("out_i", s.t.i32, 3);
        s.m.store(b, ptr_f, guard);
        s.m.store(b, ptr_f, neg_guard);
        s.m.store(b, ptr_i, first);
        let _ = handle;
        s.m.terminate(b, Term::Ret);

        s.m.set_keep_first_lane(true);
        s.m.set_keep_non_uniform(true);
        s.m.optimise(ALL);

        // `pos` is provably nonzero finite so `eq0` folds to false and `guard` folds to `prod`!
        assert!(s.m.is_provably_nonzero_finite_f32(pos));
        assert!(
            s.m.blocks[b].body.iter().any(|&id| matches!(
                s.m.insts[id as usize].op,
                Op::Store(p, v) if p == ptr_f && v == prod
            )),
            "nonneg finite legacy mul guard must fold directly to product"
        );
        // `-1.0 * sat` must NOT drop the zero guard (preserves +0.0 vs -0.0 sign bit).
        assert!(
            s.m.blocks[b].body.iter().any(|&id| matches!(
                s.m.insts[id as usize].op,
                Op::Store(p, v) if p == ptr_f && v == neg_guard
            )),
            "negative * nonneg legacy mul must keep zero guard for exact sign of zero"
        );
        // `waveReadLaneFirst` must be kept when `keep_first_lane` is true.
        assert!(
            s.m.blocks[b].body.iter().any(|&id| matches!(
                &s.m.insts[id as usize].op,
                Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
            )),
            "keep_first_lane must prevent stripping waveReadLaneFirst"
        );
    }

    #[test]
    fn smem_range_and_track_b_integer_folds_and_multientry_licm() {
        assert!(crate::SWITCHES.contains(&"LARP_SMEM_RANGE"));
        assert!(crate::SWITCHES.contains(&"LARP_FMF_ARCP"));

        // 1. smem_range proof (`03-gimzzy 99e4ec61`)
        {
            let mut m = Module::default();
            let b = m.new_block();
            let t = m.int(32);
            let src = m.global("input", t, 3);
            let x = m.load(b, src);
            let (sixteen, mask, stride, off) = (m.i32(16), m.i32(31), m.i32(1580), m.i32(956));
            let k = m.bin(b, Bin::And, sixteen, mask);
            let index = m.bin(b, Bin::LShr, x, k);
            let row = m.bin(b, Bin::Mul, index, stride);
            let at = m.bin(b, Bin::Add, off, row);
            assert!(m.small_smem_offset(at));
            assert_eq!(m.smem_range(at, 6), (65535 * 1580 + 956, 2));
            let odd = m.i32(2);
            let misaligned = m.bin(b, Bin::Add, row, odd);
            assert!(!m.small_smem_offset(misaligned));
            let big = m.i32(1 << 30);
            assert!(!m.small_smem_offset(big));
        }

        // 2. Wrapping integer associative/shift/mask & Ibfe/IMin/IMax folds (`37-legend 9ed968a/858f0cb`)
        {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_ty);
            let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
            let ter_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
            m.ptr(ter_ty);
            let ter_fn = m.function("dx.op.tertiary.i32", ter_ty, Some(Attr::ReadNone), false);
            let b = m.new_block();
            let g_in = m.global("in", i32t, 3);
            let g_out = m.global("out", i32t, 3);
            let x = m.load(b, g_in);
            let y = m.load(b, g_in);
            let (k3, k_inv3, k2, k5, k10, k28, k8) = (
                m.i32(3),
                m.i32(0xAAAA_AAAB),
                m.i32(2),
                m.i32(5),
                m.i32(10),
                m.i32(28),
                m.i32(8),
            );
            let (op38, op51) = (m.i32(38), m.i32(51));
            // (x * 3) * inv(3) -> x
            let m1 = m.bin(b, Bin::Mul, x, k3);
            let m2 = m.bin(b, Bin::Mul, m1, k_inv3);
            // (x + y) - y -> x
            let a1 = m.bin(b, Bin::Add, x, y);
            let a2 = m.bin(b, Bin::Sub, a1, y);
            // (x >>u 2) << 2 -> x & !3
            let s1 = m.bin(b, Bin::LShr, x, k2);
            let s2 = m.bin(b, Bin::Shl, s1, k2);
            // IMin(IMin(x, 10), 5) -> IMin(x, 5)
            let im1 = m.call(b, bin_fn, vec![op38, x, k10]);
            let im2 = m.call(b, bin_fn, vec![op38, im1, k5]);
            // Ibfe(8, 28, x) -> AShr(x, 28)
            let bfe = m.call(b, ter_fn, vec![op51, k8, k28, x]);
            let mut sum = m.bin(b, Bin::Xor, m2, a2);
            sum = m.bin(b, Bin::Xor, sum, s2);
            sum = m.bin(b, Bin::Xor, sum, im2);
            sum = m.bin(b, Bin::Xor, sum, bfe);
            m.store(b, g_out, sum);
            m.terminate(b, Term::Ret);
            m.optimise(ALL);
            // `m2 == a2 == x`, so `m2 ^ a2` collapses to `0`, leaving no `Mul` or `tertiary.i32`!
            let has_mul = m.blocks[b]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::Mul, ..)));
            let has_ter = m.blocks[b]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if V::Func(f) == ter_fn));
            let has_ashr = m.blocks[b]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::AShr, _, k) if m.int_value(k) == Some(28)));
            assert!(!has_mul, "modular inverse multiply must cancel");
            assert!(!has_ter, "Ibfe(8, 28, x) must fold to AShr(x, 28)");
            assert!(has_ashr, "Ibfe(8, 28, x) must emit AShr(x, 28)");
        }

        // 3. Multi-entry LICM preheader synthesis + constant-global Op::Load hoisting (`37-legend a10eac1`)
        {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let arr4 = m.array(4, i32t);
            let (z0, z1, z2, z4, z8) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(8));
            let lut_init = m.aggregate(arr4, &[z1, z2, z4, z8]);
            let lut = m.constant_global("lut", lut_init);
            let g_in = m.global("in", i32t, 3);
            let g_out = m.global("out", i32t, 3);
            let entry = m.new_block();
            let arm_a = m.new_block();
            let arm_b = m.new_block();
            let header = m.new_block();
            let exit = m.new_block();
            let n = m.load(entry, g_in);
            let z3 = m.i32(3);
            let lut_idx = m.bin(entry, Bin::And, n, z3);
            let cond = m.cmp(entry, pred::NE, n, z0);
            m.terminate(entry, Term::CondBr(cond, arm_a, arm_b));
            m.store(arm_a, g_out, z1);
            m.terminate(arm_a, Term::Br(header));
            m.store(arm_b, g_out, z2);
            m.terminate(arm_b, Term::Br(header));
            let phi_i = m.phi(header, i32t);
            let phi_acc = m.phi(header, i32t);
            let lut_ptr = m.element(header, lut, lut_idx);
            let lut_val = m.load(header, lut_ptr);
            let next_acc = m.bin(header, Bin::Add, phi_acc, lut_val);
            let next_i = m.bin(header, Bin::Add, phi_i, z1);
            let keep = m.cmp(header, pred::IULT, next_i, n);
            m.terminate(header, Term::CondBr(keep, header, exit));
            m.set_phi(phi_i, vec![(z0, arm_a), (z1, arm_b), (next_i, header)]);
            m.set_phi(phi_acc, vec![(z0, arm_a), (z4, arm_b), (next_acc, header)]);
            m.store(exit, g_out, next_acc);
            m.terminate(exit, Term::Ret);
            let blocks_before = m.blocks.len();
            m.optimise(ALL);
            assert!(
                m.blocks.len() > blocks_before,
                "multi-entry loop must synthesize an entry-edge preheader"
            );
            let still_in_header = m.blocks[header]
                .body
                .iter()
                .any(|&id| matches!(m.insts[id as usize].op, Op::Load(_)));
            assert!(
                !still_in_header,
                "constant-global Op::Load must hoist out of multi-entry loop header"
            );
        }
    }

    #[test]
    fn v3_5_4_retypes_packed_half2_loop_phi_and_select_into_native_half() {
        let mut m = Module::default();
        let voidt = m.void();
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let main_ty = m.func_ty(voidt, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let g_in = m.global("in", f16t, 3);
        let g_n = m.global("n", i32t, 3);
        let g_out = m.global("out", f16t, 3);
        let entry = m.new_block();
        let hdr = m.new_block();
        let exit = m.new_block();

        let h_init = m.load(entry, g_in);
        let n = m.load(entry, g_n);
        let z0 = m.i32(0);
        let z1 = m.i32(1);
        let k16 = m.i32(16);
        // Pack `(h_init, 1.0h)` into one `i32` VGPR entering the loop.
        let h_init_i16 = m.cast(entry, Cast::Bitcast, h_init, i16t);
        let h_init_i32 = m.cast(entry, Cast::ZExt, h_init_i16, i32t);
        let h_one = m.f16(0x3C00);
        let h_one_i16 = m.cast(entry, Cast::Bitcast, h_one, i16t);
        let h_one_i32 = m.cast(entry, Cast::ZExt, h_one_i16, i32t);
        let h_one_hi = m.bin(entry, Bin::Shl, h_one_i32, k16);
        let init_packed = m.bin(entry, Bin::Or, h_init_i32, h_one_hi);
        m.terminate(entry, Term::Br(hdr));

        let phi_i = m.phi(hdr, i32t);
        let phi_pk = m.phi(hdr, i32t);
        // Unpack lo & hi halves, do native half adds, repack into `i32` for back-edge.
        let lo_i16 = m.cast(hdr, Cast::Trunc, phi_pk, i16t);
        let lo_h = m.cast(hdr, Cast::Bitcast, lo_i16, f16t);
        let hi_shr = m.bin(hdr, Bin::LShr, phi_pk, k16);
        let hi_i16 = m.cast(hdr, Cast::Trunc, hi_shr, i16t);
        let hi_h = m.cast(hdr, Cast::Bitcast, hi_i16, f16t);
        let sum_lo = m.bin(hdr, Bin::Add, lo_h, hi_h);
        let sum_hi = m.bin(hdr, Bin::Add, hi_h, h_init);
        let sum_lo_i16 = m.cast(hdr, Cast::Bitcast, sum_lo, i16t);
        let p_lo = m.cast(hdr, Cast::ZExt, sum_lo_i16, i32t);
        let sum_hi_i16 = m.cast(hdr, Cast::Bitcast, sum_hi, i16t);
        let p_hi_z = m.cast(hdr, Cast::ZExt, sum_hi_i16, i32t);
        let p_hi = m.bin(hdr, Bin::Shl, p_hi_z, k16);
        let next_pk = m.bin(hdr, Bin::Or, p_lo, p_hi);
        let next_i = m.bin(hdr, Bin::Add, phi_i, z1);
        let keep = m.cmp(hdr, pred::IULT, next_i, n);
        m.terminate(hdr, Term::CondBr(keep, hdr, exit));
        m.set_phi(phi_i, vec![(z0, entry), (next_i, hdr)]);
        m.set_phi(phi_pk, vec![(init_packed, entry), (next_pk, hdr)]);

        let final_h = m.bin(exit, Bin::Add, sum_lo, sum_hi);
        m.store(exit, g_out, final_h);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        let half_phis = m.blocks[hdr]
            .phis
            .iter()
            .filter(|&&id| m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Half)
            .count();
        assert_eq!(
            half_phis, 2,
            "packed half2 i32 loop phi must split into twin native half phis"
        );
        let pack_or_unpack_left = m.blocks[hdr].body.iter().any(|&id| {
            matches!(
                m.insts[id as usize].op,
                Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::Trunc, _)
                    | Op::Bin(Bin::Shl | Bin::LShr | Bin::Or, _, _)
            )
        });
        assert!(
            !pack_or_unpack_left,
            "native half2 loop must eliminate all i32 pack/unpack bitcasts and shifts"
        );
    }

    #[test]
    fn place_descriptors_skips_nonuniform_and_mixed_heap_indices() {
        let make = |left_uniform: bool, left_nonuniform: bool, right_uniform: bool, right_nonuniform: bool| {
            let Diamond {
                k: Kit {
                    mut m,
                    b: entry,
                    writes,
                    ..
                },
                then: left,
                other: right,
                ..
            } = diamond();
            let i1t = m.int(1);
            let i32t = m.int(32);
            let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let (k218, k10, k22, k1) = (m.i32(218), m.i32(10), m.i32(22), m.i32(1));
            let f_false = m.bool(false);
            let f_true = m.bool(true);
            let mut idxs = Vec::new();
            for (b, want_u, want_nu) in [(left, left_uniform, left_nonuniform), (right, right_uniform, right_nonuniform)] {
                // `base` is not directly passed to `createHandleFromHeap` (index_kind == 0).
                let base = m.bin(b, Bin::Add, k10, k22);
                let idx = m.bin(b, Bin::Add, base, k1);
                idxs.push((base, idx));
                let bk = m.i32(b as u32);
                if want_u {
                    let hu = m.call(b, heap, vec![k218, idx, f_false, f_false]);
                    m.call(b, writes, vec![hu, bk]);
                }
                if want_nu {
                    let hnu = m.call(b, heap, vec![k218, idx, f_false, f_true]);
                    m.call(b, writes, vec![hnu, bk]);
                }
            }
            (m, entry, left, right, idxs)
        };
        let count_handles = |m: &Module, blk: usize| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"))
                .count()
        };
        let has_inst = |m: &Module, blk: usize, v: V| match v {
            V::Inst(id) => m.blocks[blk].body.contains(&id),
            _ => false,
        };

        // `0` (intermediate `base`) and `1` (uniform-only `idx`) remain eligible and hoist to `entry`.
        let (mut m, entry, left, right, idxs) = make(true, false, true, false);
        let kinds = m.heap_index_kinds();
        let V::Inst(base_l) = idxs[0].0 else { panic!() };
        let V::Inst(idx_l) = idxs[0].1 else { panic!() };
        let V::Inst(idx_r) = idxs[1].1 else { panic!() };
        assert_eq!(kinds[base_l as usize], 0);
        assert_eq!(kinds[idx_l as usize], 1);
        assert_eq!(kinds[idx_r as usize], 1);
        m.place_descriptors(DescMode::Full);
        assert!(
            has_inst(&m, entry, idxs[0].0) || has_inst(&m, entry, idxs[1].0),
            "kind-0 helper must remain hoistable (entry={:?} left={:?} right={:?} idxs={:?})",
            m.blocks[entry].body,
            m.blocks[left].body,
            m.blocks[right].body,
            idxs,
        );
        assert!(
            has_inst(&m, entry, idxs[0].1) || has_inst(&m, entry, idxs[1].1),
            "kind-1 uniform index must remain hoistable",
        );
        assert_eq!(count_handles(&m, entry), 1);
        assert_eq!(count_handles(&m, left), 0);
        assert_eq!(count_handles(&m, right), 0);

        // `2` (non-uniform-only `idx`) is skipped and neither hoisted nor merged.
        let (mut m, entry, left, right, idxs) = make(false, true, false, true);
        let kinds = m.heap_index_kinds();
        let V::Inst(idx_l) = idxs[0].1 else { panic!() };
        assert_eq!(kinds[idx_l as usize], 2);
        m.place_descriptors(DescMode::Full);
        assert!(!has_inst(&m, entry, idxs[0].1) && !has_inst(&m, entry, idxs[1].1));
        assert!(has_inst(&m, left, idxs[0].1));
        assert!(has_inst(&m, right, idxs[1].1));
        assert_eq!(count_handles(&m, entry), 0);

        // `3` (mixed uniform+non-uniform `idx`) paired with `1` (uniform) must NOT merge/hoist.
        let (mut m, entry, left, right, idxs) = make(true, true, true, false);
        let kinds = m.heap_index_kinds();
        let V::Inst(idx_l) = idxs[0].1 else { panic!() };
        let V::Inst(idx_r) = idxs[1].1 else { panic!() };
        assert_eq!(kinds[idx_l as usize], 3);
        assert_eq!(kinds[idx_r as usize], 1);
        m.place_descriptors(DescMode::Full);
        assert!(
            !has_inst(&m, entry, idxs[0].1) && !has_inst(&m, entry, idxs[1].1),
            "kind-3 mixed index must not hoist"
        );
        assert!(has_inst(&m, left, idxs[0].1), "kind-3 mixed index must stay in left");
        assert!(has_inst(&m, right, idxs[1].1), "kind-1 index must not merge with kind-3");
        assert_eq!(count_handles(&m, entry), 0);
        assert_eq!(count_handles(&m, left), 2);
        assert_eq!(count_handles(&m, right), 1);

        // `3` paired with `3` must also stay separate and unhoisted.
        let (mut m, entry, left, right, idxs) = make(true, true, true, true);
        m.place_descriptors(DescMode::Full);
        assert!(!has_inst(&m, entry, idxs[0].1) && !has_inst(&m, entry, idxs[1].1));
        assert!(has_inst(&m, left, idxs[0].1));
        assert!(has_inst(&m, right, idxs[1].1));
        assert_eq!(count_handles(&m, entry), 0);
        assert_eq!(count_handles(&m, left), 2);
        assert_eq!(count_handles(&m, right), 2);
    }

    #[test]
    fn guard_folded_half_zeros_skips_fneg_identities_and_simplifies_fma_neg_zero() {
        let build = |fast_math_flags: u64, strict_c: bool| -> (Module, usize, usize, usize, usize, usize) {
            let mut m = Module::default();
            m.fast_math_flags = fast_math_flags;
            let b = m.new_block();
            let f16t = m.half();
            let i32t = m.int(32);
            let ptr = m.global("h", f16t, 3);
            let out = m.global("out", f16t, 3);
            let x = m.load(b, ptr);
            let y = m.load(b, ptr);
            let neg0 = m.f16(0x8000);
            let pos0 = m.f16(0x0000);
            // 1) Canonical fneg `Sub(-0.0h, x)`, exact identities `Add(x, -0.0h)` and `Sub(x, +0.0h)`.
            let fneg_x = m.bin(b, Bin::Sub, neg0, x);
            let add_neg0 = m.bin(b, Bin::Add, x, neg0);
            let sub_pos0 = m.bin(b, Bin::Sub, x, pos0);
            // 2) Signed-zero-sensitive `Add(x, +0.0h)` and `Sub(+0.0h, x)`.
            let add_pos0 = m.bin(b, Bin::Add, x, pos0);
            let sub_from_pos0 = m.bin(b, Bin::Sub, pos0, x);
            // 3) `FMad(x, y, -0.0h)` and `FMad(x, y, +0.0h)`.
            let fma_ty = m.func_ty(f16t, vec![i32t, f16t, f16t, f16t]);
            let fma_f = m.function("dx.op.tertiary.f16", fma_ty, Some(Attr::ReadNone), false);
            let k46 = m.i32(46);
            let fma_neg0 = m.call(b, fma_f, vec![k46, x, y, neg0]);
            let fma_pos0 = m.call(b, fma_f, vec![k46, x, y, pos0]);
            // 4) `Mul(+0.0h, x)` must ALWAYS stay guarded for `0 * Inf = NaN`.
            let mul_zero = m.bin(b, Bin::Mul, pos0, x);
            if strict_c {
                m.keep_strict(add_pos0);
                m.keep_strict(sub_from_pos0);
                m.keep_strict(fma_pos0);
            }
            for v in [fneg_x, add_neg0, sub_pos0, add_pos0, sub_from_pos0, fma_neg0, fma_pos0, mul_zero] {
                m.store(b, out, v);
            }
            m.terminate(b, Term::Ret);
            let before = m.blocks[b].body.len();
            m.guard_folded_half_zeros();
            let selects = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            let fpexts = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::FpExt, _)))
                .count();
            let half_muls = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Bin(Bin::Mul, a, bb) if a == x && bb == y)
                })
                .count();
            let after = m.blocks[b].body.len();
            (m, before, after, selects, fpexts, half_muls)
        };

        // Strict signed-zero mode (`fast_math_flags == 0`):
        // - `fneg_x`, `add_neg0`, `sub_pos0` add 0 selects.
        // - `add_pos0` & `sub_from_pos0` add 1 select each (2 total).
        // - `fma_neg0` lowers directly to 1-op `Bin::Mul(x, y)` (0 fpext).
        // - `fma_pos0` keeps f32 widen + 1 select (2 fpexts, 1 select).
        // - `mul_zero` emits 2 selects (`emit_half_mul_guard`).
        let (_, _, _, selects_strict, fpexts_strict, muls_strict) = build(0, false);
        assert_eq!(selects_strict, 5, "strict: 2 zero-sum + 1 fma(+0) + 2 mul-zero selects");
        assert_eq!(fpexts_strict, 2, "strict: only fma(+0) widens to f32, not fma(-0)");
        assert_eq!(muls_strict, 1, "strict: fma(-0) lowers directly to 1-op half Mul");

        // NSZ (`0x08`) on non-strict instructions:
        // - Only `mul_zero` remains guarded (2 selects); both `fma(-0)` and `fma(+0)` lower to 1-op half Mul.
        let (_, _, _, selects_nsz, fpexts_nsz, muls_nsz) = build(0x18, false);
        assert_eq!(selects_nsz, 2, "NSZ: only 0*Inf=NaN mul guard keeps selects");
        assert_eq!(fpexts_nsz, 0, "NSZ: neither fma(-0) nor fma(+0) widens to f32");
        assert_eq!(muls_nsz, 2, "NSZ: both fma(-0) and fma(+0) lower to 1-op half Mul");

        // NSZ with `strict_fp_insts()` explicitly marking signed-zero ops preserves all strict guards.
        let (_, _, _, selects_pin, fpexts_pin, _) = build(0x18, true);
        assert_eq!(selects_pin, selects_strict, "strict_fp_insts overrides NSZ");
        assert_eq!(fpexts_pin, fpexts_strict, "strict_fp_insts preserves fma(+0) widen");
    }

    #[test]
    fn f32_needs_f16_nan_payload_guard_skips_computed_loop_phi_dot_and_bounded() {
        let mut m = Module::default();
        let entry = m.new_block();
        let lp = m.new_block();
        let exit = m.new_block();
        let f32t = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let ptr = m.global("in_f", f32t, 3);
        let cond_ptr = m.global("c", i1t, 3);
        let loaded = m.load(entry, ptr);
        let cond = m.load(entry, cond_ptr);
        // 1) Raw loaded f32 -> MUST keep NaN payload guard.
        assert!(m.f32_needs_f16_nan_payload_guard(loaded));
        // 2) Negated/abs loaded f32 -> MUST still keep NaN payload guard.
        let neg0 = m.f32(0x8000_0000);
        let neg_loaded = m.bin(entry, Bin::Sub, neg0, loaded);
        assert!(m.f32_needs_f16_nan_payload_guard(neg_loaded));
        // 3) `dx.op.dot3` -> float arithmetic, no guard needed.
        let dot_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        let dot_f = m.function("dx.op.dot3.f32", dot_ty, Some(Attr::ReadNone), false);
        let k55 = m.i32(55);
        let dotted = m.call(entry, dot_f, vec![k55, loaded, loaded, loaded, loaded, loaded, loaded]);
        assert!(!m.f32_needs_f16_nan_payload_guard(dotted));
        // 4) Commutative sign mask on computed float -> no guard needed.
        let dot_i = m.cast(entry, Cast::Bitcast, dotted, i32t);
        let sign_bit = m.i32(0x8000_0000);
        let flipped = m.bin(entry, Bin::Xor, sign_bit, dot_i);
        let flipped_f = m.cast(entry, Cast::Bitcast, flipped, f32t);
        assert!(!m.f32_needs_f16_nan_payload_guard(flipped_f));
        // 5) `nan_guard` (`Select(UNO(loaded, loaded), 0.0, loaded)`) -> cannot be NaN, no guard needed.
        let zero = m.f32(0.0f32.to_bits());
        let is_nan = m.cmp(entry, pred::UNO, loaded, loaded);
        let guarded = m.select(entry, is_nan, zero, loaded);
        assert!(!m.f32_needs_f16_nan_payload_guard(guarded));
        // 6) `saturate(loaded)` -> bounded finite, no guard needed (and `UNO` folds to `false`).
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let un_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let k7 = m.i32(7);
        let sat = m.call(entry, un_f, vec![k7, loaded]);
        assert!(!m.f32_needs_f16_nan_payload_guard(sat));
        let sat_uno = m.cmp(entry, pred::UNO, sat, sat);
        let sat_ord = m.cmp(entry, pred::ORD, sat, sat);
        let out_b = m.global("out_b", i1t, 3);
        m.store(entry, out_b, sat_uno);
        m.store(entry, out_b, sat_ord);
        m.terminate(entry, Term::Br(lp));
        // 7) Cycle-safe loop phi selecting between itself and computed `dotted`:
        // `is_computed` fails on cycles, while `f32_needs_f16_nan_payload_guard` proves it safe.
        let phi_acc = m.phi(lp, f32t);
        let next_acc = m.select(lp, cond, phi_acc, dotted);
        m.set_phi(phi_acc, vec![(zero, entry), (next_acc, lp)]);
        m.terminate(lp, Term::CondBr(cond, lp, exit));
        m.terminate(exit, Term::Ret);
        assert!(!m.is_computed(phi_acc), "baseline is_computed hits step limit on loop phi");
        assert!(!m.f32_needs_f16_nan_payload_guard(phi_acc), "cycle-safe check proves loop phi safe");

        // Verify `UNO`/`ORD` on bounded `sat` fold to `false`/`true`.
        m.optimise(FOLD | DEAD);
        let stores: Vec<V> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            })
            .collect();
        assert_eq!(stores.len(), 2);
        assert_eq!(m.int_k(stores[0]), Some((1, 0)), "UNO on bounded saturate folds to false");
        assert_eq!(m.int_k(stores[1]), Some((1, 1)), "ORD on bounded saturate folds to true");
    }

    #[test]
    fn unpack_halves_respects_block_local_no_cross_select_clone_and_trunc_nan_payload() {
        let build = || -> (Module, usize, usize, u32, u32, u32, u32) {
            let mut m = Module::default();
            let b0 = m.new_block();
            let b1 = m.new_block();
            let f16t = m.half();
            let f32t = m.float();
            let i16t = m.int(16);
            let i32t = m.int(32);
            let i1t = m.int(1);
            let ph = m.global("in_h", f16t, 3);
            let pf = m.global("in_f", f32t, 3);
            let pc = m.global("in_c", i1t, 3);
            let out16 = m.global("out16", i16t, 3);

            // Packed half2 in b0: `pk = zext(bitcast(h_lo)) | (zext(bitcast(h_hi)) << 16)`.
            let h_lo = m.load(b0, ph);
            let h_hi = m.load(b0, ph);
            let k16 = m.i32(16);
            let lo_b = m.cast(b0, Cast::Bitcast, h_lo, i16t);
            let lo_z = m.cast(b0, Cast::ZExt, lo_b, i32t);
            let hi_b = m.cast(b0, Cast::Bitcast, h_hi, i16t);
            let hi_z = m.cast(b0, Cast::ZExt, hi_b, i32t);
            let hi_sh = m.bin(b0, Bin::Shl, hi_z, k16);
            let pk_b0 = m.bin(b0, Bin::Or, lo_z, hi_sh);

            // Cross-block Select in b0: `sel_b0 = select(c, lo_z, hi_z)`.
            let cond = m.load(b0, pc);
            let sel_b0 = m.select(b0, cond, lo_z, hi_z);

            // NaN-payload-guarded `f16_bits` in b0 (`narrowed_with_nan` pattern).
            let f_in = m.load(b0, pf);
            let h_trunc = m.cast(b0, Cast::FpTrunc, f_in, f16t);
            let h_b16 = m.cast(b0, Cast::Bitcast, h_trunc, i16t);
            let h_word = m.cast(b0, Cast::ZExt, h_b16, i32t);
            let x = m.cast(b0, Cast::Bitcast, f_in, i32t);
            let (k13, payload, quiet, sign) =
                (m.i32(13), m.i32(0x3FF), m.i32(0x7E00), m.i32(0x8000));
            let t = m.bin(b0, Bin::LShr, x, k13);
            let t = m.bin(b0, Bin::And, t, payload);
            let t = m.bin(b0, Bin::Or, t, quiet);
            let s = m.bin(b0, Bin::LShr, x, k16);
            let s = m.bin(b0, Bin::And, s, sign);
            let nan_bits = m.bin(b0, Bin::Or, t, s);
            let is_nan = m.cmp(b0, pred::UNO, f_in, f_in);
            let guarded_word = m.select(b0, is_nan, nan_bits, h_word);

            m.terminate(b0, Term::Br(b1));

            // b1 consumers:
            // 1) same-block packed half2 unpack (must ALWAYS unwrap, even in block_local mode)
            let h_local = m.load(b1, ph);
            let loc_b = m.cast(b1, Cast::Bitcast, h_local, i16t);
            let loc_z = m.cast(b1, Cast::ZExt, loc_b, i32t);
            let loc_hi = m.bin(b1, Bin::Shl, loc_z, k16);
            let pk_b1 = m.bin(b1, Bin::Or, loc_z, loc_hi);
            let shr_b1 = m.bin(b1, Bin::LShr, pk_b1, k16);
            let V::Inst(tr_local) = m.cast(b1, Cast::Trunc, shr_b1, i16t) else {
                unreachable!()
            };
            // 2) cross-block packed half2 unpack (skipped in block_local mode, unwrapped otherwise)
            let shr_b0 = m.bin(b1, Bin::LShr, pk_b0, k16);
            let V::Inst(tr_cross_pk) = m.cast(b1, Cast::Trunc, shr_b0, i16t) else {
                unreachable!()
            };
            // 3) cross-block Select unpack (NEVER cloned into b1 in either mode)
            let V::Inst(tr_cross_sel) = m.cast(b1, Cast::Trunc, sel_b0, i16t) else {
                unreachable!()
            };
            // 4) Trunc of NaN-payload-guarded word (must NEVER drop NaN payload guard)
            let V::Inst(tr_nan) = m.cast(b1, Cast::Trunc, guarded_word, i16t) else {
                unreachable!()
            };

            for id in [tr_local, tr_cross_pk, tr_cross_sel, tr_nan] {
                m.store(b1, out16, V::Inst(id));
            }
            m.terminate(b1, Term::Ret);
            (m, b0, b1, tr_local, tr_cross_pk, tr_cross_sel, tr_nan)
        };

        // Block-local mode (`AllBlockLocal` / `AggressiveSinkRematWide`):
        let (mut m_loc, _, b1, tr_local, tr_cross_pk, tr_cross_sel, tr_nan) = build();
        assert!(m_loc.unpack_halves(true));
        assert!(
            matches!(m_loc.insts[tr_local as usize].op, Op::Cast(Cast::Bitcast, _)),
            "same-block packed half must unwrap in block_local mode"
        );
        assert!(
            matches!(m_loc.insts[tr_cross_pk as usize].op, Op::Cast(Cast::Trunc, _)),
            "cross-block packed half must stay packed in block_local mode"
        );
        assert!(
            matches!(m_loc.insts[tr_cross_sel as usize].op, Op::Cast(Cast::Trunc, _)),
            "cross-block Select must never be cloned into b1"
        );
        assert!(
            matches!(m_loc.insts[tr_nan as usize].op, Op::Cast(Cast::Trunc, _)),
            "Trunc of NaN-payload-guarded f16_bits must keep NaN guard"
        );
        let selects_in_b1 = m_loc.blocks[b1]
            .body
            .iter()
            .filter(|&&id| matches!(m_loc.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects_in_b1, 0, "no Select cloned into b1");

        // Non-block-local mode (`Standard` / `Balanced`):
        let (mut m_full, _, b1, tr_local, tr_cross_pk, tr_cross_sel, tr_nan) = build();
        assert!(m_full.unpack_halves(false));
        assert!(matches!(m_full.insts[tr_local as usize].op, Op::Cast(Cast::Bitcast, _)));
        assert!(
            matches!(m_full.insts[tr_cross_pk as usize].op, Op::Cast(Cast::Bitcast, _)),
            "cross-block non-Select packed half still unwraps on Standard profile"
        );
        assert!(
            matches!(m_full.insts[tr_cross_sel as usize].op, Op::Cast(Cast::Trunc, _)),
            "cross-block Select must still never be cloned across blocks"
        );
        assert!(
            matches!(m_full.insts[tr_nan as usize].op, Op::Cast(Cast::Trunc, _)),
            "Trunc of NaN-payload-guarded f16_bits must keep NaN guard on all profiles"
        );
        let selects_in_b1 = m_full.blocks[b1]
            .body
            .iter()
            .filter(|&&id| matches!(m_full.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects_in_b1, 0, "no Select cloned into b1 on Standard profile either");
    }

    #[test]
    fn sink_and_remat_handles_half_fneg_fptrunc_fpext_and_preserves_strict_insts() {
        let mut m = Module::default();
        let b0 = m.new_block();
        let b1 = m.new_block();
        let f32t = m.float();
        let f16t = m.half();
        let pf = m.global("in_f", f32t, 3);
        let ph = m.global("in_h", f16t, 3);
        let out_f = m.global("out_f", f32t, 3);
        let out_h = m.global("out_h", f16t, 3);

        // Push live-in pressure in b1 over `REMAT_THRESHOLD` (64).
        let mut pad = Vec::new();
        for _ in 0..66 {
            pad.push(m.load(b0, pf));
        }
        let base_f = pad[0];
        let base_h = m.load(b0, ph);
        let neg0h = m.f16(0x8000);
        let V::Inst(h_neg) = m.bin(b0, Bin::Sub, neg0h, base_h) else {
            unreachable!()
        };
        let V::Inst(h_trunc) = m.cast(b0, Cast::FpTrunc, base_f, f16t) else {
            unreachable!()
        };
        let V::Inst(f_ext) = m.cast(b0, Cast::FpExt, base_h, f32t) else {
            unreachable!()
        };
        let V::Inst(h_add) = m.bin(b0, Bin::Add, base_h, base_h) else {
            unreachable!()
        };
        m.keep_strict(V::Inst(h_add));
        // Keep a local use in b0 so originals stay in b0 and b1 must rematerialize clones.
        m.store(b0, out_h, V::Inst(h_neg));
        m.store(b0, out_h, V::Inst(h_trunc));
        m.store(b0, out_f, V::Inst(f_ext));
        m.store(b0, out_h, V::Inst(h_add));
        m.terminate(b0, Term::Br(b1));

        // Keep `base_f`, `base_h`, and all 66 pad values live in b1.
        for v in &pad {
            m.store(b1, out_f, *v);
        }
        m.store(b1, out_h, base_h);
        m.store(b1, out_h, V::Inst(h_neg));
        m.store(b1, out_h, V::Inst(h_trunc));
        m.store(b1, out_f, V::Inst(f_ext));
        m.store(b1, out_h, V::Inst(h_add));
        m.terminate(b1, Term::Ret);

        let effects = m.effects();
        assert!(m.is_remat_zero_or_one_cycle(&effects, h_neg), "half fneg is 0-cycle remat");
        assert!(m.is_remat_cheap(&effects, h_trunc), "FpTrunc is cheap remat");
        assert!(!m.is_remat_zero_or_one_cycle(&effects, h_trunc), "FpTrunc stays out of deeper loops");
        assert!(m.is_remat_cheap(&effects, f_ext), "FpExt is cheap remat");
        assert!(m.is_remat_cheap(&effects, h_add), "half Add is cheap remat");

        assert!(m.sink_and_rematerialize(SinkRematMode::CrossBlockRematAndIntraBlock));
        let has_in_b1 = |pred_fn: fn(&Op) -> bool| -> Option<u32> {
            m.blocks[b1]
                .body
                .iter()
                .copied()
                .find(|&id| pred_fn(&m.insts[id as usize].op))
        };
        assert!(has_in_b1(|op| matches!(op, Op::Cast(Cast::FpTrunc, _))).is_some());
        assert!(has_in_b1(|op| matches!(op, Op::Cast(Cast::FpExt, _))).is_some());
        let cloned_add = has_in_b1(|op| matches!(op, Op::Bin(Bin::Add, _, _)))
            .expect("half Add rematerialized into b1");
        assert!(
            m.strict_insts.contains(&cloned_add),
            "rematerialized clone must preserve strict_insts membership"
        );
    }

    #[test]
    fn packed_half_local_skips_parallel_phi_and_keeps_narrowed_with_nan() {
        let mut m = Module::default();
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let merge = m.new_block();
        let f16t = m.half();
        let f32t = m.float();
        let i16t = m.int(16);
        let i32t = m.int(32);
        let i1t = m.int(1);
        let ph = m.global("h", f16t, 3);
        let pf = m.global("f", f32t, 3);
        let pc = m.global("c", i1t, 3);

        let cond = m.load(entry, pc);
        let f_in = m.load(entry, pf);
        // `narrowed_with_nan` in `entry`, consumed later in `merge`.
        let h_trunc = m.cast(entry, Cast::FpTrunc, f_in, f16t);
        let h_b16 = m.cast(entry, Cast::Bitcast, h_trunc, i16t);
        let h_word = m.cast(entry, Cast::ZExt, h_b16, i32t);
        let x = m.cast(entry, Cast::Bitcast, f_in, i32t);
        let (k13, k16, payload, quiet, sign) =
            (m.i32(13), m.i32(16), m.i32(0x3FF), m.i32(0x7E00), m.i32(0x8000));
        let t = m.bin(entry, Bin::LShr, x, k13);
        let t = m.bin(entry, Bin::And, t, payload);
        let t = m.bin(entry, Bin::Or, t, quiet);
        let s = m.bin(entry, Bin::LShr, x, k16);
        let s = m.bin(entry, Bin::And, s, sign);
        let nan_bits = m.bin(entry, Bin::Or, t, s);
        let is_nan = m.cmp(entry, pred::UNO, f_in, f_in);
        let guarded = m.select(entry, is_nan, nan_bits, h_word);
        m.terminate(entry, Term::CondBr(cond, left, right));

        let hl = m.load(left, ph);
        let bl = m.cast(left, Cast::Bitcast, hl, i16t);
        let wl = m.cast(left, Cast::ZExt, bl, i32t);
        m.terminate(left, Term::Br(merge));

        let hr = m.load(right, ph);
        let br = m.cast(right, Cast::Bitcast, hr, i16t);
        let wr = m.cast(right, Cast::ZExt, br, i32t);
        m.terminate(right, Term::Br(merge));

        let phi_i32 = m.phi(merge, i32t);
        m.set_phi(phi_i32, vec![(wl, left), (wr, right)]);
        let low_mask = m.i32(0xFFFF);
        let masked_phi = m.bin(merge, Bin::And, phi_i32, low_mask);
        let masked_nan = m.bin(merge, Bin::And, guarded, low_mask);
        m.terminate(merge, Term::Ret);

        // `packed_half_local` refuses parallel `half` phi creation while keeping `narrowed_with_nan`.
        assert_eq!(m.packed_half_local(merge, masked_phi, false, false), None);
        assert_eq!(m.blocks[merge].phis.len(), 1, "no parallel half phi created");
        assert_eq!(
            m.packed_half_local(merge, masked_nan, false, false),
            Some(h_trunc),
            "narrowed_with_nan still unwraps to fptrunc half in local mode"
        );

        // Non-local `packed_half` still creates the parallel `half` phi when requested.
        let mut phis = FxHashMap::default();
        assert!(m.packed_half(merge, masked_phi, false, false, &mut phis).is_some());
        assert_eq!(
            m.blocks[merge].phis.len(),
            2,
            "non-local packed_half creates parallel half phi"
        );
    }

    #[test]
    fn u32_range_does_not_leak_branch_facts_across_loop_phi() {
        // Loop-carried PHI counterexample (W12D-4, `59-vine-xmem` `3a4d8da0`):
        //   %prev = phi i32 [ 0, entry ], [ %cur, latch ]
        //   %cur  = phi i32 [ 100, entry ], [ 2, latch ]
        //   if (%cur < 5) { // true on iter 1, where %cur == 2 and %prev == 100
        //       %cmp = icmp ule %prev, 4     // must NOT fold to `true`
        //       %clamped = UMin(%prev, 4)    // must NOT be elided to `%prev`
        //       %sum = add %cur, %prev       // must NOT leak memoized `%cur <= 4` into `%prev`
        //   }
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let dx_bin = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i1t, i32t, i1t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let header = m.new_block();
        let then_blk = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();

        let c0 = m.i32(0);
        let c2 = m.i32(2);
        let c4 = m.i32(4);
        let c5 = m.i32(5);
        let c8 = m.i32(8);
        let c100 = m.i32(100);
        let op_umin = m.i32(40);

        m.terminate(entry, Term::Br(header));

        let prev = m.phi(header, i32t);
        let cur = m.phi(header, i32t);
        let cur_lt_5 = m.cmp(header, pred::IULT, cur, c5);
        m.terminate(header, Term::CondBr(cur_lt_5, then_blk, latch));

        // Inside `then_blk`, `facts.upper[cur] = 4`, while `prev == 100` on iter 1.
        let prev_le_4 = m.cmp(then_blk, pred::IULE, prev, c4);
        let clamped = m.call(then_blk, dx_bin, vec![op_umin, prev, c4]);
        // Evaluate `cur` BEFORE `prev` in the same `u32_range` query (`add cur, prev`)
        // to prove fact-conditioned `memo` entries for `cur` do not leak across `Op::Phi`!
        let sum = m.bin(then_blk, Bin::Add, cur, prev);
        let sum_le_8 = m.cmp(then_blk, pred::IULE, sum, c8);
        m.call(then_blk, sink, vec![prev_le_4, clamped, sum_le_8]);
        m.terminate(then_blk, Term::Br(exit));

        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);

        m.set_phi(prev, vec![(c0, entry), (cur, latch)]);
        m.set_phi(cur, vec![(c100, entry), (c2, latch)]);

        // Direct range-query check with `facts.upper[cur] = 4`:
        let mut facts = Facts::new(m.insts.len());
        facts.upper.insert(cur, 4);
        let mut visiting = Vec::new();
        assert_eq!(m.u32_range(cur, &facts, 8, &mut visiting), (2, 4));
        assert_eq!(m.u32_range(prev, &facts, 8, &mut visiting), (0, 100));
        assert_eq!(m.u32_range(sum, &facts, 8, &mut visiting), (2, 104));

        m.optimise(ALL);
        m.verify().expect("valid SSA after W12D-4");

        let mut found_sink = false;
        let mut found_umin = false;
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &m.insts[id as usize].op {
                    if m.funcs[*f as usize].name == "dx.op.sink" {
                        found_sink = true;
                        assert_ne!(
                            m.int_k(args[0]),
                            Some((1, 1)),
                            "`icmp ule %prev, 4` must not fold to true under `cur < 5`"
                        );
                        assert_ne!(
                            args[1], prev,
                            "`UMin(%prev, 4)` must not be elided to `%prev` under `cur < 5`"
                        );
                        assert_ne!(
                            m.int_k(args[2]),
                            Some((1, 1)),
                            "`icmp ule (cur + prev), 8` must not fold to true via leaked memo"
                        );
                    }
                    if m.funcs[*f as usize].name == "dx.op.binary.i32"
                        && args.first().and_then(|&a| m.int_k(a)) == Some((32, 40))
                    {
                        found_umin = true;
                    }
                }
            }
        }
        assert!(found_sink, "sink call must survive optimization");
        assert!(found_umin, "UMin(%prev, 4) call must survive optimization");
    }
}
