//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.
// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) mod bary_compact;
pub(crate) mod bases;
mod d2;
mod dag_collapse;
mod gates;
mod group;
mod groups;
pub(crate) mod heap_views;
mod joins;
mod latency;
mod legacy;
mod loops;
mod mesh_fold;
pub(crate) mod mesh_once;
pub(crate) mod one_row;
pub mod opt;
pub(crate) mod pack;
mod pairs;
pub(crate) mod pass;
mod remat;
mod reuse;
mod sink;
mod spec;
mod uniform_analysis;
mod uniformity;
mod verify;
mod weave;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum TypeDef {
    Void,
    Int(u32),
    Half,
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Vector(u32, Ty),
    Func(Ty, Vec<Ty>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LdsState {
    Absent,
    Valid { global: V, dwords: u32 },
    Unsupported,
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
    /// Internal and written: a per-invocation variable (`init` is undef).
    private: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Const {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    FpTrunc = 7,
    FpExt = 8,
    Bitcast = 11,
}

/// The instructions [`Module::packed_half`] looks at before it gives up. A register written
/// half by half takes about ten for each write.
pub(super) const PACKED_HALF_STEPS: u32 = 64;

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FloatSign {
    /// Never `-0.0` nor a negative denormal (which flushes to `-0.0`).
    pub no_minus_zero: bool,
    /// Always a finite number `>= +0.0` that is not `-0.0` nor a denormal.
    pub finite_plus: bool,
    /// Never `±0.0` nor a denormal (infinities and NaNs included): never compares equal to 0
    /// under FTZ or IEEE, and magnitude bits are never all 0.
    pub away: bool,
    /// Never a NaN, and at least `f32::MIN_POSITIVE` (`+inf` included): implies `away` and `no_nan`.
    pub pos: bool,
    /// Never a NaN, whatever the inputs.
    pub no_nan: bool,
}

impl FloatSign {
    fn checked(self) -> Self {
        debug_assert!(
            !self.pos || (self.away && self.no_nan),
            "pos without away and no_nan: {self:?}"
        );
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    ExtractElement(V, V),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
pub(super) struct Inst {
    pub(super) ty: Ty,
    pub(super) op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Block {
    pub(super) phis: Vec<u32>,
    pub(super) body: Vec<u32>,
    pub(super) term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

pub(super) struct Func {
    pub(super) name: String,
    pub(super) ty: Ty,
    pub(super) attr: Option<Attr>,
    pub(super) body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    store_handles: FxHashMap<V, super::StoreProvenance>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    fast_fp: bool,
    /// Stage-scoped LLVM 3.7 FastMathFlags bitmask emitted on non-strict float
    /// `fadd`/`fsub`/`fmul`/`fdiv` binary ops (`LARP_HOST_FLOAT` bits 4 & 7,
    /// `53-vercetti`: `Cs: 0x1F`, `Ps: 0x19`/`0x18`, `Ms/Vs: 0x18`/`0`).
    pub(crate) fast_math_flags: u64,
    /// Opt-in LLVM 3.7 `arcp` (`1 << 4`) flag on non-strict floating-point `fdiv`
    /// (`LARP_FMF_ARCP=1`, `04-jaxe 9d68a0d7`), allowing 1-inst `MUFU.RCP` while
    /// keeping NaN/Inf/signed-zero semantics and `strict_fp_insts()` exact.
    allow_arcp: bool,
    /// Output signature IDs whose arithmetic must stay strictly IEEE-exact
    /// (`SV_Position`, `SV_Depth*`, `SV_ClipDistance`, `SV_CullDistance`) so
    /// depth prepass and G-buffer passes match bit-for-bit (`DepthFunc = EQUAL`).
    strict_outputs: Vec<u32>,
    /// Individual instruction indices forced IEEE-strict (no `fast` flags, no FMad contraction),
    /// e.g. split `v_fma*_f32` (`LARP_FMA_SPLIT`) under `FAST_FP`.
    strict_insts: Vec<u32>,
    /// Allows contracting single-use same-block non-strict `fmul + fadd` into
    /// `dx.op.tertiary.f32(FMad)` during optimisation (enabled by `Shader::finish`).
    allow_fmad_contract: bool,
    /// Pixel blocks where the lowerer proved the quad executes together.
    whole_quad: HashSet<usize>,
    /// Compute thread-group dimensions (`[x, y, z]`) for `u32_range` bounds (`G6`).
    threads: Option<[u32; 3]>,
    /// Cap pixel-shader heap-handle hoisting when >10 handles exist (`G5`, ReVIctory RDNA SGPR cap).
    cap_heap_handle_hoist: bool,
    /// Preserve `waveReadLaneFirst` in `fold_uniform_wave_reads` (`17-revive` `15e0e1b` / `iceboerg00/larp-amd`).
    pub(crate) keep_first_lane: bool,
    /// Preserve `NonUniform` on `createHandleFromHeap` (`17-revive` `15e0e1b` / `iceboerg00/larp-amd`).
    pub(crate) keep_non_uniform: bool,
    /// Cached cycle-aware uniformity analysis solutions (`uniform_analysis.rs`).
    uniform_solutions: uniform_analysis::UniformityCache,
    /// Select instructions inserted solely to preserve the sign of zero on
    /// `v_max_f32`/`v_min_f32` (`55-larp-lite bf51c70f`, `opt::signs`).
    zero_signs: BTreeSet<u32>,
    /// Synthetic `LOOP_LIMIT` compare instruction ids eligible for
    /// `Module::strip_bounded_loop_guards` (`57-larp-more-better` W9D+-2).
    loop_limit_guards: Vec<u32>,
    /// `Select` instruction ids emitted by `Lower::legacy_mul` eligible for
    /// strictly sound post-FACTS elimination in `Module::simplify_legacy_mul_guards`
    /// (`57-larp-more-better` `v0.8.1`, GPL-3.0-or-later).
    legacy_mul_guards: Vec<u32>,
    /// `Bin::Add` instruction ids emitted by `v_mad_legacy_f32` / `v_mac_legacy_f32`
    /// eligible for strictly sound post-guard `FMad` fusion in `Module::fuse_fmad_candidates`
    /// (`57-larp-more-better` `v0.8.1`, GPL-3.0-or-later).
    fmad_candidates: Vec<u32>,
    /// Set only for an all-lane, exact count mesh plan with real count operands.
    pub(crate) exact_mesh_counts: bool,
    /// Allows bounded byte-loop elimination in exact mesh shaders (`LARP_W4_BYTE_LOOP`).
    allow_byte_loop: bool,
    /// Optional live-in dword budget for Blackwell register-cliff capping (`W9D+-5`).
    cliff_cap: Option<usize>,
    /// Whether this module is a pixel shader.
    pixel: bool,
    /// Declared DXIL wave size (`WaveSize(n)`), if fixed by the shader.
    wave_size: Option<u32>,
    /// Whether `Rule::LanePairs` pairing was applied to this module.
    pub(crate) lane_pairs: bool,
    /// Multi-lane mesh interleaving ran (`weave.rs`, `42-yotikz` `1f1711e`, GPL-3.0-or-later):
    /// allows `opt` to collapse `select(c, x, undef)` left where an inactive copy is absent.
    pub(super) woven: bool,
}

impl Module {
    #[inline]
    pub(super) fn ty_id(ty: Ty) -> u32 {
        ty.0
    }

    #[inline]
    pub(super) fn insts(&self) -> &[Inst] {
        &self.insts
    }

    #[inline]
    pub(super) fn insts_mut(&mut self) -> &mut [Inst] {
        &mut self.insts
    }

    #[inline]
    pub(super) fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    #[inline]
    pub(super) fn blocks_mut(&mut self) -> &mut [Block] {
        &mut self.blocks
    }

    #[inline]
    pub(super) fn funcs(&self) -> &[Func] {
        &self.funcs
    }

    #[inline]
    pub(super) fn consts(&self) -> &[(Ty, Const)] {
        &self.consts
    }

    #[inline]
    pub(super) fn types(&self) -> &[TypeDef] {
        &self.types
    }

    #[inline]
    pub(super) fn is_strict_inst(&self, id: u32) -> bool {
        self.strict_insts.contains(&id)
    }

    #[inline]
    pub(super) fn float_bits(&self, v: V) -> Option<u32> {
        match v {
            V::Const(ci) => match self.consts.get(ci as usize)?.1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn push_detached(&mut self, ty: Ty, op: Op) -> u32 {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        id
    }

    /// Appends a detached IEEE-strict binary op (excluded from fast-math flags and
    /// `fadd %x, -0.0` / identity folding).
    pub(super) fn push_strict_bin(&mut self, ty: Ty, op: Bin, a: V, b: V) -> u32 {
        let id = self.push_detached(ty, Op::Bin(op, a, b));
        self.strict_insts.push(id);
        id
    }

    pub(super) fn remap_inst_operands(&mut self, id: u32, mut f: impl FnMut(V) -> V) {
        if let Some(inst) = self.insts.get_mut(id as usize) {
            map_operands(&mut inst.op, |v| *v = f(*v));
        }
    }

    pub(super) fn note_store_handle(&mut self, handle: V, stores: super::StoreProvenance) {
        let entry = self
            .store_handles
            .entry(handle)
            .or_insert_with(super::StoreProvenance::no_stores);
        if *entry != stores {
            entry.merge(&stores);
        }
    }

    /// Visit the assembled module, including host-injected and optimizer-generated writes.
    /// A rewritten handle with no trace falls back to its annotated domain (`57-larp-more-better`, W9D+-5).
    pub(super) fn store_provenance(&self) -> super::StoreProvenance {
        use super::{StoreKind, StoreProvenance as Stores};
        let mut out = Stores::no_stores();
        for &i in self.blocks.iter().flat_map(|block| &block.body) {
            let (handle, kind, atomic) = match &self.insts[i as usize].op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let base = name.strip_prefix("dx.op.").unwrap_or(name);
                    let class = base.split('.').next().unwrap_or(base);
                    let handle = args.get(1).copied();
                    let (kind, atomic) = match class {
                        "annotateHandle"
                        | "createHandle"
                        | "createHandleFromBinding"
                        | "createHandleFromHeap"
                        | "createHandleForLib" => {
                            out.accesses_resources = true;
                            continue;
                        }
                        "rawBufferStore"
                        | "rawBufferVectorStore"
                        | "bufferStore"
                        | "bufferUpdateCounter" => {
                            (Some(StoreKind::Buffer), class == "bufferUpdateCounter")
                        }
                        "textureStore" | "textureStoreSample" => (Some(StoreKind::Image), false),
                        "atomicBinOp" | "atomicCompareExchange" => (None, true),
                        class if super::store_provenance::known_no_store(class) => continue,
                        _ => {
                            out.merge(&Stores::unknown());
                            continue;
                        }
                    };
                    (handle, kind, atomic)
                }
                Op::Store(ptr, _) | Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _)
                    if !self.is_lds_ptr(*ptr) =>
                {
                    out.merge(&Stores::unknown());
                    continue;
                }
                _ => continue,
            };
            out.accesses_resources = true;
            if atomic {
                out.store_flags |= Stores::HAS_ATOMICS;
            }
            if let Some(stores) = handle.and_then(|h| self.store_handles.get(&h)) {
                out.merge(stores);
                continue;
            }
            let kind = kind.or_else(|| {
                let (props, _) = self.handle_annotation(handle?)?;
                match props & 0xff {
                    1..=9 | 17..=19 => Some(StoreKind::Image),
                    10..=12 => Some(StoreKind::Buffer),
                    _ => None,
                }
            });
            if let Some(kind) = kind {
                out.note_dynamic(kind);
                // An untracked buffer handle could be a root or an address-based write.
                if kind == StoreKind::Buffer {
                    out.store_flags |= Stores::STORES_ROOT_UAV | Stores::STORES_RAW_MEMORY_ADDR;
                }
            } else {
                out.merge(&Stores::unknown());
            }
        }
        out.written_table_uavs.sort_unstable();
        out.written_table_uavs.dedup();
        out
    }

    pub(crate) fn note_zero_sign(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.zero_signs.insert(i);
        }
    }

    pub(crate) fn mark_loop_limit_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.loop_limit_guards.push(i);
        }
    }

    pub(crate) fn mark_legacy_mul_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.legacy_mul_guards.push(i);
        }
    }

    pub(crate) fn mark_fmad_candidate(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.fmad_candidates.push(i);
        }
    }

    pub(crate) fn forget_hints(&mut self, rewritten: impl Fn(u32) -> bool) {
        self.legacy_mul_guards.retain(|&id| !rewritten(id));
        self.fmad_candidates.retain(|&id| !rewritten(id));
        self.loop_limit_guards.retain(|&id| !rewritten(id));
    }

    pub(crate) fn set_pixel(&mut self, pixel: bool) {
        self.pixel = pixel;
    }

    pub(crate) fn set_wave_size(&mut self, wave_size: Option<u32>) {
        self.wave_size = wave_size;
    }

    pub fn f32_constant_bits(&self, v: V) -> Option<u32> {
        if !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            return None;
        }
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(bits),
                _ => None,
            },
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x)
                    if matches!(self.types[self.type_of(x).0 as usize], TypeDef::Int(32)) =>
                {
                    self.int_value(x).map(|bits| bits as u32)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn vector(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Vector(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    pub(super) fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i16(&mut self, v: u16) -> V {
        let t = self.int(16);
        self.int_const(t, i64::from(v as i16))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// Function name lookup (empty string for erased/out-of-range IDs).
    pub(super) fn func_name(&self, f: u32) -> &str {
        self.funcs.get(f as usize).map_or("", |fd| fd.name.as_str())
    }

    /// Removes body instructions matching `pred` from `block`.
    pub(crate) fn remove_body_insts(&mut self, block: usize, pred: impl Fn(u32) -> bool) {
        self.blocks[block].body.retain(|&id| !pred(id));
    }

    /// Replaces every use of `old` across all instructions, phis, and terminators.
    pub(crate) fn replace_uses(&mut self, old: V, new: V) {
        if old == new {
            return;
        }
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                if *v == old {
                    *v = new;
                }
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(cond, _, _)) = &mut blk.term
                && *cond == old
            {
                *cond = new;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn group_shared_bytes(&self) -> u32 {
        self.globals
            .iter()
            .filter(|g| g.space == 3)
            .map(|g| {
                let TypeDef::Array(n, elem) = self.types[g.ty.0 as usize] else {
                    unreachable!("group shared memory is emitted as a dword array");
                };
                assert_eq!(self.types[elem.0 as usize], TypeDef::Int(32));
                n * 4
            })
            .sum()
    }

    /// Validates that the module contains at most one uninitialized `[N x i32]`
    /// addrspace(3) `@lds` global (`57-larp-more-better` `v0.8.1`, `GPL-3.0-or-later`).
    pub(crate) fn resolve_lds_state(&self) -> LdsState {
        let mut found: Option<(u32, u32)> = None;
        for (idx, g) in self.globals.iter().enumerate() {
            if g.space != 3 {
                continue;
            }
            if found.is_some() || g.init.is_some() || g.name != "lds" {
                return LdsState::Unsupported;
            }
            let TypeDef::Array(len, elem_ty) = self.types[g.ty.0 as usize] else {
                return LdsState::Unsupported;
            };
            if len == 0 || self.types[elem_ty.0 as usize] != TypeDef::Int(32) {
                return LdsState::Unsupported;
            }
            if self.types[g.ptr.0 as usize] != TypeDef::Ptr(g.ty, 3) {
                return LdsState::Unsupported;
            }
            found = Some((idx as u32, len));
        }
        match found {
            None => LdsState::Absent,
            Some((idx, dwords)) => LdsState::Valid {
                global: V::Global(idx),
                dwords,
            },
        }
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an f32 constant; `None` for anything else.
    /// Half-precision IEEE-754 bit pattern of `v` when known at translation time
    /// (`02-larpcity` `0a7a86bd`, W11D-7f).
    #[allow(dead_code)]
    pub(crate) fn half_k(&self, v: V) -> Option<u16> {
        self.half_k_rec(v, 8)
    }

    fn half_k_rec(&self, v: V, depth: u8) -> Option<u16> {
        match v {
            V::Const(c) => match &self.consts[c as usize].1 {
                Const::Half(bits) => Some(*bits),
                _ => None,
            },
            V::Inst(i) if depth > 0 => {
                let next = depth - 1;
                match &self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => {
                        if matches!(self.types[self.type_of(*inner).0 as usize], TypeDef::Int(16)) {
                            self.i16_k(*inner, next)
                        } else {
                            self.half_k_rec(*inner, next)
                        }
                    }
                    Op::Bin(Bin::Sub, a, b) if self.half_k_rec(*a, next) == Some(0x8000) => {
                        self.half_k_rec(*b, next).map(|x| x ^ 0x8000)
                    }
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.unary.f16"
                            && args.len() == 2
                            && self.int_value(args[0]) == Some(6) =>
                    {
                        self.half_k_rec(args[1], next).map(|x| x & 0x7FFF)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn i16_k(&self, v: V, depth: u8) -> Option<u16> {
        if let Some((16, k)) = self.int_k(v) {
            return Some(k as u16);
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(i) = v else {
            return None;
        };
        let next = depth - 1;
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                if matches!(self.types[self.type_of(*inner).0 as usize], TypeDef::Half) {
                    self.half_k_rec(*inner, next)
                } else {
                    self.i16_k(*inner, next)
                }
            }
            Op::Cast(Cast::Trunc, inner) => match *inner {
                V::Inst(s) => match self.insts[s as usize].op {
                    Op::Bin(Bin::LShr, a, b) => {
                        let (bits, x) = self.int_k(a)?;
                        let (_, sh) = self.int_k(b)?;
                        (bits > 0 && bits <= 64 && sh < u64::from(bits))
                            .then(|| (x >> sh) as u16)
                    }
                    _ => self.int_k(*inner).map(|(_, x)| x as u16),
                },
                _ => self.int_k(*inner).map(|(_, x)| x as u16),
            },
            Op::Bin(Bin::And, a, b) => Some(self.i16_k(*a, next)? & self.i16_k(*b, next)?),
            Op::Bin(Bin::Or, a, b) => Some(self.i16_k(*a, next)? | self.i16_k(*b, next)?),
            Op::Bin(Bin::Xor, a, b) => Some(self.i16_k(*a, next)? ^ self.i16_k(*b, next)?),
            _ => None,
        }
    }

    /// Exact IEEE-754 binary16 product bits when one factor is `±0.0h` (`zero_bits`)
    /// and the other factor has known bits `other_bits`.
    pub(crate) fn fold_half_mul_zero(zero_bits: u16, other_bits: u16) -> u16 {
        let mag = other_bits & 0x7FFF;
        if mag < 0x7C00 {
            (zero_bits ^ other_bits) & 0x8000
        } else if mag == 0x7C00 {
            0x7E00
        } else {
            other_bits | 0x0200
        }
    }

    /// Exact IEEE-754 binary32 product bits when one factor is `±0.0f` (`zero_bits`)
    /// and the other factor has known bits `other_bits`.
    pub(crate) fn fold_f32_mul_zero(zero_bits: u32, other_bits: u32) -> u32 {
        let mag = other_bits & 0x7FFF_FFFF;
        if mag < 0x7F80_0000 {
            (zero_bits ^ other_bits) & 0x8000_0000
        } else if mag == 0x7F80_0000 {
            0x7FC0_0000
        } else {
            other_bits | 0x0040_0000
        }
    }

    /// Emits the signed-zero select guard around `raw = a + b` (or `a - b`) when
    /// one operand is `±0.0h` (`zero_bits`) and `other` is the other operand.
    pub(crate) fn emit_half_zero_sum_guard(
        &mut self,
        b: usize,
        zero_bits: u16,
        other: V,
        expect_neg_other: u16,
        raw: V,
    ) -> V {
        let i16t = self.int(16);
        let other_i = self.cast(b, Cast::Bitcast, other, i16t);
        let abs_mask = self.i16(0x7FFF);
        let abs_other = self.bin(b, Bin::And, other_i, abs_mask);
        let i16_zero = self.i16(0);
        let other_is_zero = self.cmp(b, pred::EQ, abs_other, i16_zero);
        let signed_zero = if zero_bits == 0x8000 {
            let neg_other = self.i16(expect_neg_other);
            let is_neg = self.cmp(b, pred::EQ, other_i, neg_other);
            let pos_h = self.f16(0x0000);
            let neg_h = self.f16(0x8000);
            self.select(b, is_neg, neg_h, pos_h)
        } else {
            self.f16(0x0000)
        };
        self.select(b, other_is_zero, signed_zero, raw)
    }

    /// Emits IEEE-754 `0 * other` handling (`±0.0h` for finite, `qNaN` for `Inf`/`NaN`),
    /// avoiding driver literal-zero folding.
    pub(crate) fn emit_half_mul_guard(&mut self, b: usize, zero_bits: u16, other: V) -> V {
        let i16t = self.int(16);
        let f16t = self.half();
        let other_i = self.cast(b, Cast::Bitcast, other, i16t);
        let abs_mask = self.i16(0x7FFF);
        let abs_other = self.bin(b, Bin::And, other_i, abs_mask);
        let inf_bits = self.i16(0x7C00);
        let finite = self.cmp(b, pred::IULT, abs_other, inf_bits);
        let sign_mask = self.i16(0x8000);
        let other_sign = self.bin(b, Bin::And, other_i, sign_mask);
        let zero_sign = self.i16(zero_bits & 0x8000);
        let out_zero = self.bin(b, Bin::Xor, other_sign, zero_sign);
        let is_nan = self.cmp(b, pred::IULT, inf_bits, abs_other);
        let quiet_bit = self.i16(0x0200);
        let quiet_nan = self.bin(b, Bin::Or, other_i, quiet_bit);
        let qnan = self.i16(0x7E00);
        let nonfinite = self.select(b, is_nan, quiet_nan, qnan);
        let res_i = self.select(b, finite, out_zero, nonfinite);
        self.cast(b, Cast::Bitcast, res_i, f16t)
    }

    fn is_widened_i16(&self, v: V) -> bool {
        matches!(v, V::Inst(i) if matches!(self.insts[i as usize].op, Op::Cast(Cast::ZExt, x)
            if self.int_bits(self.type_of(x)) == Some(16)))
    }

    /// Whether the f32 `x` (or its bits) comes from float arithmetic or filtering, with only
    /// sign changes, selects and joins since. Recurses through neg (`-0.0 - x`) and abs
    /// (`unary.f32` op 6) so loaded NaN payloads are not assumed computed.
    #[cfg(test)]
    pub(crate) fn is_computed(&self, x: V) -> bool {
        self.is_computed_within(x, &mut { PACKED_HALF_STEPS })
    }

    #[cfg(test)]
    fn is_computed_within(&self, x: V, steps: &mut u32) -> bool {
        let Some(left) = steps.checked_sub(1) else {
            return false;
        };
        *steps = left;
        let V::Inst(i) = x else {
            return self.float_k(x).is_some_and(|k| !k.is_nan());
        };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, y) => self.is_computed_within(*y, steps),
            Op::Cast(op, _) => {
                matches!(op, Cast::FpExt | Cast::FpTrunc | Cast::SiToFp | Cast::UiToFp)
            }
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => {
                matches!(self.int_k(*b), Some((_, 0x7FFF_FFFF | 0x8000_0000)))
                    && self.is_computed_within(*a, steps)
            }
            Op::Bin(Bin::Sub, a, b)
                if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                    && self.float_k(*a).is_some_and(|k| k.to_bits() == 0x8000_0000) =>
            {
                self.is_computed_within(*b, steps)
            }
            Op::Bin(..) => {
                matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
            }
            Op::Select(_, a, b) => {
                self.is_computed_within(*a, steps) && self.is_computed_within(*b, steps)
            }
            Op::Phi(incoming) => {
                !incoming.is_empty()
                    && incoming.iter().all(|&(y, _)| self.is_computed_within(y, steps))
            }
            Op::Extract(y, _) | Op::ExtractElement(y, _) => self.is_computed_within(*y, steps),
            Op::Call(f, args) => self.funcs[*f as usize]
                .name
                .strip_prefix("dx.op.")
                .is_some_and(|name| {
                    if name.starts_with("unary.f32")
                        && args.first().and_then(|&op| self.int_value(op)) == Some(6)
                    {
                        return args.get(1).is_some_and(|&y| self.is_computed_within(y, steps));
                    }
                    ["unary.f32", "binary.f32", "tertiary.f32", "legacyF16ToF32", "sample"]
                        .iter()
                        .any(|op| name.starts_with(op))
                }),
            _ => false,
        }
    }

    fn inst_in_block(&self, id: u32, block: usize, def_block: Option<&[usize]>) -> bool {
        if let Some(db) = def_block {
            db.get(id as usize).copied() == Some(block)
        } else {
            self.blocks[block].body.binary_search(&id).is_ok()
        }
    }

    /// The `half` whose bits the dword `x` holds in its low or `high` half, found through the
    /// masks, shifts, selects and joins that packed it there. `phis` is keyed by
    /// `(dword_phi, high, keep_nan_payload)` so callers that preserve NaN payloads do not share
    /// an unwrapped `half` phi with arithmetic callers (`02-larpcity` `0a7a86bd`, W11D-7f).
    pub(super) fn packed_half(
        &mut self,
        at: usize,
        x: V,
        high: bool,
        keep_nan_payload: bool,
        phis: &mut FxHashMap<(V, bool, bool), V>,
    ) -> Option<V> {
        self.packed_half_within(
            at,
            x,
            high,
            keep_nan_payload,
            Some(phis),
            None,
            false,
            &mut { PACKED_HALF_STEPS },
        )
    }

    /// Block-local variant of [`Self::packed_half`] for pressure-constrained `AllBlockLocal`
    /// profiles (`Aggressive*` / `AggressiveSinkRematWide`): unwraps same-block packing and
    /// `narrowed_with_nan` without creating parallel `half` phis beside live `i32` phis or
    /// stretching packed halves / `i1` select predicates across blocks.
    pub(crate) fn packed_half_local(
        &mut self,
        at: usize,
        x: V,
        high: bool,
        keep_nan_payload: bool,
    ) -> Option<V> {
        self.packed_half_within(
            at,
            x,
            high,
            keep_nan_payload,
            None,
            None,
            true,
            &mut { PACKED_HALF_STEPS },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn packed_half_within(
        &mut self,
        at: usize,
        x: V,
        high: bool,
        keep_nan_payload: bool,
        mut phis: Option<&mut FxHashMap<(V, bool, bool), V>>,
        def_block: Option<&[usize]>,
        block_local: bool,
        steps: &mut u32,
    ) -> Option<V> {
        *steps = steps.checked_sub(1)?;
        let shift = if high { 16 } else { 0 };
        if let Some((_, k)) = self.int_k(x) {
            let bits = (k >> shift) as u16;
            return (!opt::is_snan_f16(bits)).then(|| self.f16(bits));
        }
        let V::Inst(i) = x else { return None };
        // `narrowed_with_nan` replaces one guarded `i32` with its single `fptrunc` `half`
        // without cloning a `Select` or extending an `i1` predicate; always allow it even
        // when `block_local` is set.
        if let Op::Select(c, a, b) = self.insts[i as usize].op
            && !high
            && !keep_nan_payload
            && let Some(h) = self.narrowed_with_nan(c, a, b)
        {
            return Some(h);
        }
        if block_local && !self.inst_in_block(i, at, def_block) {
            return None;
        }
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(f)) => match self.insts[f as usize].op {
                Op::Cast(Cast::Bitcast, y) if self.int_bits(self.type_of(y)) == Some(32) => self
                    .packed_half_within(
                        at,
                        y,
                        high,
                        keep_nan_payload,
                        phis.as_deref_mut(),
                        def_block,
                        block_local,
                        steps,
                    ),
                _ => None,
            },
            Op::Cast(Cast::ZExt, _) if high && self.is_widened_i16(x) => Some(self.f16(0)),
            Op::Cast(Cast::ZExt, bits) if self.is_widened_i16(x) => {
                let half = self.half();
                if let V::Inst(b) = bits
                    && let Op::Cast(Cast::Bitcast, h) = self.insts[b as usize].op
                    && self.type_of(h) == half
                {
                    return Some(h);
                }
                Some(self.cast(at, Cast::Bitcast, bits, half))
            }
            Op::Bin(Bin::And, a, b) => {
                let (y, mask) = match (self.int_k(a), self.int_k(b)) {
                    (_, Some((_, k))) => (a, k),
                    (Some((_, k)), _) => (b, k),
                    _ => return None,
                };
                match (mask >> shift) as u16 {
                    0xFFFF => self.packed_half_within(
                        at,
                        y,
                        high,
                        keep_nan_payload,
                        phis.as_deref_mut(),
                        def_block,
                        block_local,
                        steps,
                    ),
                    0 => Some(self.f16(0)),
                    _ => None,
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                let y = if self.half_is_zero(a, high, steps) {
                    b
                } else if self.half_is_zero(b, high, steps) {
                    a
                } else {
                    return None;
                };
                self.packed_half_within(
                    at,
                    y,
                    high,
                    keep_nan_payload,
                    phis.as_deref_mut(),
                    def_block,
                    block_local,
                    steps,
                )
            }
            Op::Bin(op @ (Bin::Shl | Bin::LShr), y, by) if self.int_k(by) == Some((32, 16)) => {
                if (op == Bin::Shl) == high {
                    self.packed_half_within(
                        at,
                        y,
                        !high,
                        keep_nan_payload,
                        phis.as_deref_mut(),
                        def_block,
                        block_local,
                        steps,
                    )
                } else {
                    Some(self.f16(0))
                }
            }
            Op::Select(c, a, b) => {
                // Never clone a cross-block `Select` into consumer block `at`: that stretches
                // the `i1` predicate and both half arms across intermediate blocks (leaving
                // pure-half cross-block joins to `retype_packed_half_joins`/`retype_half_joins`
                // in-place at their defining block).
                if !self.inst_in_block(i, at, def_block) {
                    return None;
                }
                let saved_len = self.blocks[at].body.len();
                let Some(a) = self.packed_half_within(
                    at,
                    a,
                    high,
                    keep_nan_payload,
                    phis.as_deref_mut(),
                    def_block,
                    block_local,
                    steps,
                ) else {
                    self.blocks[at].body.truncate(saved_len);
                    return None;
                };
                let Some(b) = self.packed_half_within(
                    at,
                    b,
                    high,
                    keep_nan_payload,
                    phis.as_deref_mut(),
                    def_block,
                    block_local,
                    steps,
                ) else {
                    self.blocks[at].body.truncate(saved_len);
                    return None;
                };
                Some(if a == b { a } else { self.select(at, c, a, b) })
            }
            Op::Phi(ref incoming) => {
                if let Some(&h) = phis.as_deref()?.get(&(x, high, keep_nan_payload)) {
                    return Some(h);
                }
                if incoming.is_empty() {
                    return None;
                }
                let mut halves = Vec::with_capacity(incoming.len());
                for (y, from) in incoming.clone() {
                    halves.push((
                        self.packed_half_within(
                            from,
                            y,
                            high,
                            keep_nan_payload,
                            phis.as_deref_mut(),
                            def_block,
                            block_local,
                            steps,
                        )?,
                        from,
                    ));
                }
                let block = self.blocks.iter().position(|b| b.phis.contains(&i))?;
                let half = self.half();
                let h = self.phi(block, half);
                self.set_phi(h, halves);
                phis?.insert((x, high, keep_nan_payload), h);
                Some(h)
            }
            _ => None,
        }
    }

    fn narrowed_with_nan(&self, c: V, nan: V, narrowed: V) -> Option<V> {
        let op = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let (Op::Cmp(pred::UNO, f, same), Op::Cast(Cast::ZExt, bits)) = (op(c)?, op(narrowed)?)
        else {
            return None;
        };
        let Op::Cast(Cast::Bitcast, h) = op(*bits)? else {
            return None;
        };
        let Op::Cast(Cast::FpTrunc, from) = op(*h)? else {
            return None;
        };
        let Op::Bin(Bin::Or, quiet, _) = op(nan)? else {
            return None;
        };
        let Op::Bin(Bin::Or, _, k) = op(*quiet)? else {
            return None;
        };
        (f == same && from == f && self.int_k(*k) == Some((32, 0x7E00))).then_some(*h)
    }

    fn half_is_zero(&self, x: V, high: bool, steps: &mut u32) -> bool {
        let Some(left) = steps.checked_sub(1) else {
            return false;
        };
        *steps = left;
        if let Some((_, k)) = self.int_k(x) {
            return (k >> if high { 16 } else { 0 }) as u16 == 0;
        }
        let V::Inst(i) = x else { return false };
        match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, _) => high && self.is_widened_i16(x),
            Op::Bin(Bin::And, a, b) => {
                self.half_is_zero(a, high, steps) || self.half_is_zero(b, high, steps)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.half_is_zero(a, high, steps) && self.half_is_zero(b, high, steps)
            }
            Op::Bin(op @ (Bin::Shl | Bin::LShr), y, by) if self.int_k(by) == Some((32, 16)) => {
                (op == Bin::Shl) != high || self.half_is_zero(y, !high, steps)
            }
            Op::Select(_, a, b) => {
                self.half_is_zero(a, high, steps) && self.half_is_zero(b, high, steps)
            }
            _ => false,
        }
    }

    pub fn f32_value(&self, v: V) -> Option<f32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(f32::from_bits(bits)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an f32 constant (unwrapping `bitcast` from `i32`); `None` for anything else.
    pub fn float_k(&self, mut v: V) -> Option<f32> {
        loop {
            match v {
                V::Const(i) => {
                    return match self.consts[i as usize].1 {
                        Const::Float(bits) => Some(f32::from_bits(bits)),
                        Const::Int(bits)
                            if matches!(self.types[self.consts[i as usize].0.0 as usize], TypeDef::Int(32)) =>
                        {
                            Some(f32::from_bits(bits as u32))
                        }
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => v = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    /// An upper bound on the unsigned value of the `i32` value `v` (`26-mandy` `W9D+-3`):
    /// constants, `and`, `lshr`/`shl`, non-wrapping `add`/`mul`/`or`, `select`, `UMin`/`UMax`.
    pub fn u32_bound(&self, v: V) -> u32 {
        self.bound_at(v, 8)
    }

    fn bound_at(&self, v: V, depth: u32) -> u32 {
        const ANY: u32 = u32::MAX;
        if let Some(x) = self.int_value(v) {
            return x as u32;
        }
        let V::Inst(i) = v else { return ANY };
        if depth == 0 {
            return ANY;
        }
        let b = |x: V| self.bound_at(x, depth - 1);
        let shift = |s: V| self.int_value(s).filter(|s| (0..32).contains(s));
        let fit = |x: u64| u32::try_from(x).unwrap_or(ANY);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::And, x, y) => b(*x).min(b(*y)),
            Op::Bin(Bin::LShr, x, s) => shift(*s).map_or(ANY, |s| b(*x) >> s),
            Op::Bin(Bin::Shl, x, s) => shift(*s).map_or(ANY, |s| fit(u64::from(b(*x)) << s)),
            Op::Bin(Bin::Add, x, y) => fit(u64::from(b(*x)) + u64::from(b(*y))),
            Op::Bin(Bin::Mul, x, y) => fit(u64::from(b(*x)) * u64::from(b(*y))),
            Op::Bin(Bin::Or, x, y) => {
                let m = b(*x) | b(*y);
                if m == 0 { 0 } else { ANY >> m.leading_zeros() }
            }
            Op::Select(_, t, f) => b(*t).max(b(*f)),
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_value(args[0]) == Some(40) =>
            {
                b(args[1]).min(b(args[2]))
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_value(args[0]) == Some(39) =>
            {
                b(args[1]).max(b(args[2]))
            }
            _ => ANY,
        }
    }

    fn bits_of(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, inner) => v = inner,
                _ => break,
            }
        }
        v
    }

    /// Exact sign/class facts proved by the instructions constructing f32 `v`
    /// (`26-mandy 2dc01e7dc` by `underlight3d`, GPL-3.0-or-later, `W9D+-3`).
    pub(crate) fn float_sign(&self, v: V) -> FloatSign {
        self.float_sign_at(v, 4)
    }

    fn float_sign_at(&self, v: V, depth: u32) -> FloatSign {
        self.float_sign_built(v, depth).checked()
    }

    fn float_sign_built(&self, v: V, depth: u32) -> FloatSign {
        const NONE: FloatSign = FloatSign {
            no_minus_zero: false,
            finite_plus: false,
            away: false,
            pos: false,
            no_nan: false,
        };
        if let Some(k) = self.float_k(v) {
            let bits = k.to_bits();
            let negative = bits >> 31 != 0;
            let zero_or_denormal = bits & 0x7F80_0000 == 0;
            return FloatSign {
                no_minus_zero: !(negative && zero_or_denormal),
                finite_plus: bits == 0 || (!negative && k.is_normal()),
                away: !zero_or_denormal,
                pos: k >= f32::MIN_POSITIVE,
                no_nan: !k.is_nan(),
            };
        }
        let V::Inst(i) = self.bits_of(v) else { return NONE };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => FloatSign {
                no_minus_zero: true,
                finite_plus: true,
                no_nan: true,
                ..NONE
            },
            Op::Cast(Cast::SiToFp, _) => FloatSign {
                no_minus_zero: true,
                no_nan: true,
                ..NONE
            },
            Op::Bin(Bin::Mul, a, b)
                if matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                    && self.bits_of(*a) == self.bits_of(*b) =>
            {
                FloatSign {
                    no_minus_zero: true,
                    ..NONE
                }
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6) =>
            {
                FloatSign {
                    no_minus_zero: true,
                    ..NONE
                }
            }
            Op::Select(_, t, f) if depth > 0 => {
                let (t, f) = (
                    self.float_sign_at(*t, depth - 1),
                    self.float_sign_at(*f, depth - 1),
                );
                FloatSign {
                    no_minus_zero: t.no_minus_zero && f.no_minus_zero,
                    finite_plus: t.finite_plus && f.finite_plus,
                    away: t.away && f.away,
                    pos: t.pos && f.pos,
                    no_nan: t.no_nan && f.no_nan,
                }
            }
            Op::Bin(Bin::Add, a, b)
                if depth > 0
                    && matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) =>
            {
                let (a, b) = (
                    self.float_sign_at(*a, depth - 1),
                    self.float_sign_at(*b, depth - 1),
                );
                let pos = (a.pos && (b.pos || b.finite_plus)) || (b.pos && a.finite_plus);
                FloatSign {
                    away: pos,
                    pos,
                    no_nan: pos,
                    ..NONE
                }
            }
            Op::Call(f, args)
                if depth > 0
                    && self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && args.len() == 3
                    && matches!(self.int_value(args[0]), Some(35 | 36)) =>
            {
                let max = self.int_value(args[0]) == Some(35);
                let (a, b) = (
                    self.float_sign_at(args[1], depth - 1),
                    self.float_sign_at(args[2], depth - 1),
                );
                if !(a.no_nan && b.no_nan) {
                    return NONE;
                }
                let pos = if max { a.pos || b.pos } else { a.pos && b.pos };
                FloatSign {
                    away: pos || (a.away && b.away),
                    pos,
                    no_nan: true,
                    ..NONE
                }
            }
            _ => NONE,
        }
    }

    /// Enables LLVM/DXIL `fast` math flags on non-position/non-depth f32 binary
    /// instructions and fast-math algebraic folding in [`Module::optimise`].
    pub fn set_fast_fp(&mut self, on: bool) {
        self.fast_fp = on;
    }

    /// Enables opt-in LLVM 3.7 `arcp` (`1 << 4`) on non-strict float `fdiv`
    /// (`LARP_FMF_ARCP=1`, `04-jaxe 9d68a0d7`), strictly excluding [`Self::strict_fp_insts`].
    pub fn set_allow_arcp(&mut self, on: bool) {
        self.allow_arcp = on;
    }

    /// Marks output signature IDs whose backward dataflow cone must stay
    /// strictly IEEE-exact (no LLVM `fast` flags and no `FMad` contraction).
    pub fn set_strict_outputs(&mut self, ids: Vec<u32>) {
        self.strict_outputs = ids;
    }

    /// Enables safe non-strict `fmul + fadd -> FMad` contraction in
    /// [`Module::optimise`] (always skipping [`Self::strict_fp_insts`]).
    pub fn set_allow_fmad_contract(&mut self, on: bool) {
        self.allow_fmad_contract = on;
    }

    /// Sets compute thread-group dimensions for sound `u32_range` bounds (`G6`).
    pub fn set_threads(&mut self, threads: Option<[u32; 3]>) {
        self.threads = threads;
    }

    /// Enables RDNA SGPR-budget cap on pixel-shader heap-handle hoisting (`G5`).
    pub fn set_cap_heap_handle_hoist(&mut self, on: bool) {
        self.cap_heap_handle_hoist = on;
    }

    /// Preserves `dx.op.waveReadLaneFirst.*` on AMD pixel shaders when `LARP_HEAP_FIRST_LANE` is on.
    pub fn set_keep_first_lane(&mut self, on: bool) {
        self.keep_first_lane = on;
    }

    /// Preserves `NonUniform=1` on `dx.op.createHandleFromHeap` when AMD heap forms are active.
    pub fn set_keep_non_uniform(&mut self, on: bool) {
        self.keep_non_uniform = on;
    }

    // ---- Strict D3D-ULP f32 value-range analysis (`17-revive` `6583831`, GPL-3.0) ----
    // Conservative sound bounds under D3D12 shader-model ULP tolerances.
    // Strictly excludes unsound `host_fast` assumptions (no sign-of-zero erasure
    // on `-1 * +0`, no denormal nonneg claims, no out-of-domain trig bounds).

    fn dx_call(&self, v: V) -> Option<(&str, i64, &[V])> {
        let V::Inst(idx) = v else { return None };
        let Op::Call(f, ref args) = self.insts[idx as usize].op else {
            return None;
        };
        let opcode = self.int_value(*args.first()?)?;
        Some((self.funcs[f as usize].name.as_str(), opcode, args.as_slice()))
    }

    fn strict_float_k(&self, v: V) -> Option<f32> {
        let f = self.f32_value(v)?;
        f.is_finite().then_some(f)
    }

    /// Provable upper bound on `|v|` (always finite, `<= 1e35` when `Some`).
    pub(crate) fn max_abs_f32(&self, v: V) -> Option<f32> {
        self.f32_abs(v, 6)
    }

    /// Provable finite lower bound `lo` such that `v >= lo` and `v` is finite (not NaN/Inf).
    fn f32_lo(&self, v: V, depth: u32) -> Option<f32> {
        const ROUND_DOWN: f32 = 0.9999;
        const ROUND_UP: f32 = 1.0001;
        const MAX_ARITH: f32 = 1.0e35;
        const TRIG_DOMAIN: f32 = 100.0 * std::f32::consts::PI;
        const TRIG_BOUND: f32 = 1.001;
        if let Some(f) = self.strict_float_k(v) {
            // Avoid claiming denormals are strictly > 0 under FTZ.
            return Some(if f.is_subnormal() { 0.0 } else { f });
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else { return None };
        let inst = &self.insts[idx as usize];
        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
            return None;
        }
        match &inst.op {
            Op::Bin(Bin::Add, a, b) => {
                let (ma, mb) = (self.f32_abs(*a, depth - 1)?, self.f32_abs(*b, depth - 1)?);
                if (ma + mb) * ROUND_UP > MAX_ARITH {
                    return None;
                }
                let (la, lb) = (self.f32_lo(*a, depth - 1)?, self.f32_lo(*b, depth - 1)?);
                let sum = la + lb;
                Some(if sum > 0.0 { sum * ROUND_DOWN } else { sum * ROUND_UP })
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (ma, mb) = (self.f32_abs(*a, depth - 1)?, self.f32_abs(*b, depth - 1)?);
                if (ma + mb) * ROUND_UP > MAX_ARITH {
                    return None;
                }
                let la = self.f32_lo(*a, depth - 1)?;
                let diff = la - mb;
                Some(if diff > 0.0 { diff * ROUND_DOWN } else { diff * ROUND_UP })
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (ma, mb) = (self.f32_abs(*a, depth - 1)?, self.f32_abs(*b, depth - 1)?);
                if (ma * mb) * ROUND_UP > MAX_ARITH {
                    return None;
                }
                if a == b {
                    return Some(0.0);
                }
                if let (Some(la), Some(lb)) = (self.f32_lo(*a, depth - 1), self.f32_lo(*b, depth - 1))
                    && la >= 0.0
                    && lb >= 0.0
                {
                    let prod = la * lb * ROUND_DOWN;
                    return Some(if prod.is_subnormal() { 0.0 } else { prod });
                }
                Some(-(ma * mb * ROUND_UP))
            }
            Op::Select(_, t, f) => {
                let (lt, lf) = (self.f32_lo(*t, depth - 1)?, self.f32_lo(*f, depth - 1)?);
                Some(lt.min(lf))
            }
            Op::Call(..) => {
                let (name, opcode, args) = self.dx_call(v)?;
                match (name, opcode) {
                    // saturate(x) -> [0, 1] (NaN flushes to 0 in D3D12)
                    ("dx.op.unary.f32" | "dx.op.saturate.f32", 7) => Some(0.0),
                    // FAbs(x) >= 0 when x is finite
                    ("dx.op.unary.f32", 6) => {
                        let _ = self.f32_abs(*args.get(1)?, depth - 1)?;
                        Some(0.0)
                    }
                    // Exp2(x): bounded when |x| <= 90
                    ("dx.op.unary.f32", 21) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        (m <= 90.0).then(|| (-m).exp2() * ROUND_DOWN)
                    }
                    // Sqrt(x) >= 0 when x is finite and >= 0
                    ("dx.op.unary.f32", 24) => {
                        let _ = self.f32_abs(*args.get(1)?, depth - 1)?;
                        let lo = self.f32_lo(*args.get(1)?, depth - 1)?;
                        (lo >= 0.0).then(|| lo.sqrt() * ROUND_DOWN)
                    }
                    // Rsqrt(x) when x in [1e-30, max_abs]
                    ("dx.op.unary.f32", 25) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        let lo = self.f32_lo(*args.get(1)?, depth - 1)?;
                        (lo >= 1.0e-30 && m > 0.0).then(|| (1.0 / m.sqrt()) * ROUND_DOWN)
                    }
                    // Cos/Sin only inside strict D3D trig domain [-100*pi, 100*pi]
                    ("dx.op.unary.f32", 12 | 13) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        (m <= TRIG_DOMAIN).then_some(-TRIG_BOUND)
                    }
                    // FMax(a, b)
                    ("dx.op.binary.f32", 35) => {
                        let (a, b) = (*args.get(1)?, *args.get(2)?);
                        // Ensure neither operand can be NaN/Inf.
                        let _ = self.f32_abs(a, depth - 1)?;
                        let _ = self.f32_abs(b, depth - 1)?;
                        match (self.f32_lo(a, depth - 1), self.f32_lo(b, depth - 1)) {
                            (Some(la), Some(lb)) => Some(la.max(lb)),
                            (Some(l), None) | (None, Some(l)) => Some(l),
                            (None, None) => None,
                        }
                    }
                    // FMin(a, b)
                    ("dx.op.binary.f32", 36) => {
                        let (a, b) = (*args.get(1)?, *args.get(2)?);
                        let la = self.f32_lo(a, depth - 1)?;
                        let lb = self.f32_lo(b, depth - 1)?;
                        Some(la.min(lb))
                    }
                    // FMad(a, b, c)
                    ("dx.op.tertiary.f32", 46) => {
                        let (&a, &b, &c) = (args.get(1)?, args.get(2)?, args.get(3)?);
                        let (ma, mb, mc) = (
                            self.f32_abs(a, depth - 1)?,
                            self.f32_abs(b, depth - 1)?,
                            self.f32_abs(c, depth - 1)?,
                        );
                        if (ma * mb + mc) * ROUND_UP > MAX_ARITH {
                            return None;
                        }
                        let lc = self.f32_lo(c, depth - 1)?;
                        if a == b {
                            return Some(if lc > 0.0 { lc * ROUND_DOWN } else { lc * ROUND_UP });
                        }
                        if let (Some(la), Some(lb)) = (self.f32_lo(a, depth - 1), self.f32_lo(b, depth - 1))
                            && la >= 0.0
                            && lb >= 0.0
                        {
                            let s = la * lb + lc;
                            return Some(if s > 0.0 { s * ROUND_DOWN } else { s * ROUND_UP });
                        }
                        Some(-(ma * mb) * ROUND_UP + lc)
                    }
                    // Self-dot product: dot(v, v) >= 0 when all components finite
                    ("dx.op.dot2.f32", 54) | ("dx.op.dot3.f32", 55) | ("dx.op.dot4.f32", 56) => {
                        let n = (opcode - 52) as usize;
                        if args.len() < 1 + 2 * n {
                            return None;
                        }
                        let _ = self.f32_abs(v, depth)?;
                        let is_self = (0..n).all(|k| args[1 + k] == args[1 + n + k]);
                        is_self.then_some(0.0)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn f32_abs(&self, v: V, depth: u32) -> Option<f32> {
        const ROUND_UP: f32 = 1.0001;
        const MAX_ARITH: f32 = 1.0e35;
        const TRIG_DOMAIN: f32 = 100.0 * std::f32::consts::PI;
        const TRIG_BOUND: f32 = 1.001;
        const DIV_MAX_DIVISOR: f32 = 8.507_059e37;
        if let Some(f) = self.strict_float_k(v) {
            let a = f.abs();
            return (a <= MAX_ARITH).then_some(a);
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(idx) = v else { return None };
        let inst = &self.insts[idx as usize];
        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
            return None;
        }
        match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                let sum = (self.f32_abs(*a, depth - 1)? + self.f32_abs(*b, depth - 1)?) * ROUND_UP;
                (sum.is_finite() && sum <= MAX_ARITH).then_some(sum)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let prod = (self.f32_abs(*a, depth - 1)? * self.f32_abs(*b, depth - 1)?) * ROUND_UP;
                (prod.is_finite() && prod <= MAX_ARITH).then_some(prod)
            }
            Op::Bin(Bin::SDiv, a, b) => {
                let ma = self.f32_abs(*a, depth - 1)?;
                let mb = self.f32_abs(*b, depth - 1)?;
                let lb = self.f32_lo(*b, depth - 1)?;
                if lb >= 1.0e-15 && mb <= DIV_MAX_DIVISOR {
                    let q = (ma / lb) * ROUND_UP;
                    (q.is_finite() && q <= MAX_ARITH).then_some(q)
                } else {
                    None
                }
            }
            Op::Select(_, t, f) => Some(self.f32_abs(*t, depth - 1)?.max(self.f32_abs(*f, depth - 1)?)),
            Op::Call(..) => {
                let (name, opcode, args) = self.dx_call(v)?;
                match (name, opcode) {
                    ("dx.op.unary.f32" | "dx.op.saturate.f32", 7) => Some(1.0),
                    ("dx.op.unary.f32", 6) => self.f32_abs(*args.get(1)?, depth - 1),
                    ("dx.op.unary.f32", 12 | 13) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        (m <= TRIG_DOMAIN).then_some(TRIG_BOUND)
                    }
                    ("dx.op.unary.f32", 21) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        (m <= 90.0).then(|| m.exp2() * ROUND_UP)
                    }
                    ("dx.op.unary.f32", 24) => {
                        let m = self.f32_abs(*args.get(1)?, depth - 1)?;
                        let lo = self.f32_lo(*args.get(1)?, depth - 1)?;
                        (lo >= 0.0).then(|| m.sqrt() * ROUND_UP)
                    }
                    ("dx.op.unary.f32", 25) => {
                        let _ = self.f32_abs(*args.get(1)?, depth - 1)?;
                        let lo = self.f32_lo(*args.get(1)?, depth - 1)?;
                        (lo >= 1.0e-30).then(|| (1.0 / lo.sqrt()) * ROUND_UP)
                    }
                    ("dx.op.binary.f32", 35 | 36) => {
                        let ma = self.f32_abs(*args.get(1)?, depth - 1)?;
                        let mb = self.f32_abs(*args.get(2)?, depth - 1)?;
                        Some(ma.max(mb))
                    }
                    ("dx.op.tertiary.f32", 46) => {
                        let (ma, mb, mc) = (
                            self.f32_abs(*args.get(1)?, depth - 1)?,
                            self.f32_abs(*args.get(2)?, depth - 1)?,
                            self.f32_abs(*args.get(3)?, depth - 1)?,
                        );
                        let res = (ma * mb + mc) * ROUND_UP;
                        (res.is_finite() && res <= MAX_ARITH).then_some(res)
                    }
                    ("dx.op.dot2.f32", 54) | ("dx.op.dot3.f32", 55) | ("dx.op.dot4.f32", 56) => {
                        let n = (opcode - 52) as usize;
                        if args.len() < 1 + 2 * n {
                            return None;
                        }
                        let mut acc = 0.0f32;
                        for k in 0..n {
                            let ma = self.f32_abs(args[1 + k], depth - 1)?;
                            let mb = self.f32_abs(args[1 + n + k], depth - 1)?;
                            acc += ma * mb;
                        }
                        let res = acc * ROUND_UP;
                        (res.is_finite() && res <= MAX_ARITH).then_some(res)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// True if `v` is provably finite (never NaN or ±Inf) under strict D3D12 ULP bounds.
    pub(crate) fn is_provably_finite_f32(&self, v: V) -> bool {
        self.strict_float_k(v).is_some() || self.max_abs_f32(v).is_some()
    }

    /// True if `v` is provably finite AND non-negative (strictly `+0.0` or positive,
    /// never `-0.0`, negative, NaN, or Inf) under D3D12 ULP bounds.
    pub(crate) fn is_strict_nonneg_f32(&self, v: V) -> bool {
        if let Some(f) = self.strict_float_k(v) {
            return !f.is_sign_negative();
        }
        // Only treat `lo >= 0.0` as non-negative when `v` is not a negation/sub that
        // could produce `-0.0` (`lo > 0.0` guarantees strictly positive; `saturate`/
        // `fabs`/`sqrt`/`rsqrt`/`exp2`/`self-dot` produce non-negative IEEE sign bit).
        if self.f32_lo(v, 6).is_some_and(|lo| lo >= 1.0e-30) {
            return true;
        }
        let V::Inst(idx) = v else { return false };
        match &self.insts[idx as usize].op {
            Op::Select(_, t, f) => self.is_strict_nonneg_f32(*t) && self.is_strict_nonneg_f32(*f),
            Op::Call(..) => match self.dx_call(v) {
                Some(("dx.op.unary.f32" | "dx.op.saturate.f32", 7, _)) => true,
                Some(("dx.op.unary.f32", 6, args)) => {
                    args.get(1).is_some_and(|&a| self.is_provably_finite_f32(a))
                }
                Some(("dx.op.unary.f32", 24, args)) => {
                    args.get(1).is_some_and(|&a| self.is_strict_nonneg_f32(a))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// True if `v` is provably finite and bounded away from `±0.0` (`|v| >= 1e-30`)
    /// under strict D3D12 ULP and FTZ semantics (`17-revive` `6583831`, GPL-3.0).
    pub(crate) fn is_provably_nonzero_finite_f32(&self, v: V) -> bool {
        const NONZERO_LO: f32 = 1.0e-30;
        self.nonzero_f32(v, 6, NONZERO_LO)
    }

    fn nonzero_f32(&self, v: V, depth: u32, lo_min: f32) -> bool {
        if let Some(f) = self.strict_float_k(v) {
            return f.abs() >= lo_min;
        }
        if self.f32_lo(v, depth).is_some_and(|lo| lo >= lo_min) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else { return false };
        let inst = &self.insts[idx as usize];
        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
            return false;
        }
        match &inst.op {
            // Negation (`0.0 - x`) preserves non-zero finiteness.
            Op::Bin(Bin::Sub, z, x) if self.f32_value(*z) == Some(0.0) => {
                self.nonzero_f32(*x, depth - 1, lo_min)
            }
            Op::Select(_, t, f) => {
                self.nonzero_f32(*t, depth - 1, lo_min) && self.nonzero_f32(*f, depth - 1, lo_min)
            }
            Op::Call(..) => match self.dx_call(v) {
                Some(("dx.op.unary.f32", 6, args)) => {
                    args.get(1).is_some_and(|&a| self.nonzero_f32(a, depth - 1, lo_min))
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn is_saturate_f32(&self, v: V) -> bool {
        matches!(self.dx_call(v), Some(("dx.op.unary.f32" | "dx.op.saturate.f32", 7, _)))
    }

    /// If `v` is `dx.op.binary.f32(35, a, b)` (`FMax`) with at least one finite constant
    /// operand, returns `(k, other)`.
    fn fmax_bound_const(&self, v: V) -> Option<(f32, V)> {
        let ("dx.op.binary.f32", 35, args) = self.dx_call(v)? else {
            return None;
        };
        let (&a, &b) = (args.get(1)?, args.get(2)?);
        match (self.strict_float_k(a), self.strict_float_k(b)) {
            (Some(ka), Some(kb)) => Some(if ka >= kb { (ka, b) } else { (kb, a) }),
            (Some(ka), None) => Some((ka, b)),
            (None, Some(kb)) => Some((kb, a)),
            (None, None) => None,
        }
    }

    /// If `v` is `dx.op.binary.f32(36, a, b)` (`FMin`) with at least one finite constant
    /// operand, returns the tightest constant upper bound.
    fn fmin_upper_bound(&self, v: V) -> Option<f32> {
        let ("dx.op.binary.f32", 36, args) = self.dx_call(v)? else {
            return None;
        };
        let (&a, &b) = (args.get(1)?, args.get(2)?);
        match (self.strict_float_k(a), self.strict_float_k(b)) {
            (Some(ka), Some(kb)) => Some(ka.min(kb)),
            (Some(ka), None) => Some(ka),
            (None, Some(kb)) => Some(kb),
            (None, None) => None,
        }
    }

    /// True if `v` is a finite non-negative clamp (`saturate(x)` or `FMin(FMax(x, >=0), <=finite)`).
    fn is_nonneg_finite_clamp(&self, v: V) -> bool {
        if self.is_saturate_f32(v) {
            return true;
        }
        let Some(("dx.op.binary.f32", 36, args)) = self.dx_call(v) else {
            return false;
        };
        let (Some(&a), Some(&b)) = (args.get(1), args.get(2)) else {
            return false;
        };
        let check = |k_v: V, inner: V| {
            self.strict_float_k(k_v).is_some()
                && self.fmax_bound_const(inner).is_some_and(|(lo, _)| lo >= 0.0)
        };
        check(a, b) || check(b, a)
    }

    /// Whether `v` may hold a non-finite float (`±Inf` or `NaN`) from a direct
    /// non-finite-producing op (`fdiv`/`v_rcp_f32`, `log2`, `rsqrt`, `exp2`, or
    /// a non-finite constant), traced up to `depth` hops through `Sqrt`, float
    /// `Add`/`Sub`/`Mul`/`FMad`, `i32` bit-ops (`And`/`Or`/`Xor`), selects, phis,
    /// bitcasts, and `fabs`, while stopping cleanly at clamped/bounded ops
    /// (`FMax(x, >0)` before `rcp`/`rsqrt`/`sqrt`, `FMin(x, <=80)` before `exp2`,
    /// saturated clamps, and `And` masks clearing any exponent bit).
    pub(crate) fn may_be_non_finite(&self, v: V, depth: u32) -> bool {
        match v {
            V::Const(_) => self.f32_value(v).is_some_and(|x| !x.is_finite()),
            V::Inst(idx) => {
                let inst = &self.insts[idx as usize];
                match &inst.op {
                    Op::Bin(Bin::SDiv, a, b) => {
                        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
                            return false;
                        }
                        if let Some((k, _)) = self.fmax_bound_const(*b)
                            && k.is_normal()
                            && k > 0.0
                            && (self.strict_float_k(*a).is_some_and(|num| (num / k).is_finite())
                                || (k >= 1.0e-15
                                    && depth > 0
                                    && !self.may_be_non_finite(*a, depth - 1)))
                        {
                            return false;
                        }
                        true
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.saturate.f32" {
                            return false;
                        }
                        if name == "dx.op.unary.f32" {
                            match args.first().and_then(|&op| self.int_value(op)) {
                                // 7 = Saturate -> [0, 1] (NaN/Inf clamped finite).
                                Some(7) => false,
                                // 21 = Exp2: finite when input is saturated or clamped <= 80.0.
                                Some(21) => {
                                    let Some(&a) = args.get(1) else {
                                        return true;
                                    };
                                    !(self.is_saturate_f32(a)
                                        || self.strict_float_k(a).is_some_and(|k| k <= 80.0)
                                        || self.fmin_upper_bound(a).is_some_and(|hi| hi <= 80.0)
                                        || self.max_abs_f32(a).is_some_and(|m| m <= 80.0))
                                }
                                // 23 = Log2: finite only when strictly positive AND finite.
                                Some(23) => {
                                    let Some(&a) = args.get(1) else {
                                        return true;
                                    };
                                    if let Some((k, other)) = self.fmax_bound_const(a)
                                        && k.is_normal()
                                        && k > 0.0
                                        && depth > 0
                                        && !self.may_be_non_finite(other, depth - 1)
                                    {
                                        return false;
                                    }
                                    !(self.f32_lo(a, 4).is_some_and(|lo| lo >= 1.0e-30)
                                        && self.f32_abs(a, 4).is_some())
                                }
                                // 25 = Rsqrt: finite when input is clamped > 0.0 (normal).
                                Some(25) => {
                                    let Some(&a) = args.get(1) else {
                                        return true;
                                    };
                                    !(self
                                        .fmax_bound_const(a)
                                        .is_some_and(|(k, _)| k.is_normal() && k > 0.0)
                                        || self.f32_lo(a, 4).is_some_and(|lo| lo >= 1.0e-30))
                                }
                                // 24 = Sqrt: stops at saturate/nonneg-finite clamp, else propagates.
                                Some(24) => {
                                    let Some(&a) = args.get(1) else {
                                        return false;
                                    };
                                    if self.is_nonneg_finite_clamp(a) {
                                        return false;
                                    }
                                    if let Some((k, other)) = self.fmax_bound_const(a)
                                        && k >= 0.0
                                    {
                                        return depth > 0 && self.may_be_non_finite(other, depth - 1);
                                    }
                                    depth > 0 && self.may_be_non_finite(a, depth - 1)
                                }
                                // 6 = FAbs
                                Some(6) if depth > 0 => {
                                    args.get(1).is_some_and(|&a| self.may_be_non_finite(a, depth - 1))
                                }
                                _ => false,
                            }
                        } else if name == "dx.op.tertiary.f32"
                            && depth > 0
                            && args.first().and_then(|&op| self.int_value(op)) == Some(46)
                        {
                            // 46 = FMad(a, b, c)
                            args.get(1..4)
                                .is_some_and(|ops| ops.iter().any(|&a| self.may_be_non_finite(a, depth - 1)))
                        } else {
                            false
                        }
                    }
                    // Float Add/Sub/Mul propagate non-finiteness through both constant and
                    // dynamic operands (`#4715` zero-mul counter tracks constant-scale multiplies).
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b)
                        if depth > 0
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float) =>
                    {
                        let prop = self.may_be_non_finite(*a, depth - 1)
                            || self.may_be_non_finite(*b, depth - 1);
                        if matches!(inst.op, Op::Bin(Bin::Mul, _, _))
                            && prop
                            && (matches!(a, V::Const(_)) || matches!(b, V::Const(_)))
                        {
                            opt::record_f32_zero_mul_propagated(1);
                        }
                        prop
                    }
                    // 32-bit integer bit-ops propagate bitcasted float non-finiteness unless
                    // an `And` mask clears at least one IEEE-754 exponent bit (`0x7F80_0000`).
                    Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b)
                        if depth > 0
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Int(32)) =>
                    {
                        if matches!(inst.op, Op::Bin(Bin::And, _, _))
                            && (self
                                .int_value(*a)
                                .is_some_and(|k| ((k as u32) & 0x7F80_0000) != 0x7F80_0000)
                                || self
                                    .int_value(*b)
                                    .is_some_and(|k| ((k as u32) & 0x7F80_0000) != 0x7F80_0000))
                        {
                            return false;
                        }
                        self.may_be_non_finite(*a, depth - 1)
                            || self.may_be_non_finite(*b, depth - 1)
                    }
                    Op::Select(_, t, f) if depth > 0 => {
                        self.may_be_non_finite(*t, depth - 1)
                            || self.may_be_non_finite(*f, depth - 1)
                    }
                    Op::Phi(arms) if depth > 0 => {
                        arms.iter().any(|&(a, _)| self.may_be_non_finite(a, depth - 1))
                    }
                    Op::Cast(Cast::Bitcast, x) if depth > 0 => {
                        self.may_be_non_finite(*x, depth - 1)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Instructions whose f32 binary ops must stay strictly IEEE-exact (no
    /// LLVM `fast` flags and no `FMad` contraction):
    /// - The full backward dataflow cone of every `storeOutput` /
    ///   `storeVertexOutput` targeting `self.strict_outputs` (`SV_Position`,
    ///   `SV_Depth*`, `SV_ClipDistance`, `SV_CullDistance`), including through
    ///   LDS loads/stores.
    /// - The full backward dataflow cone of `dx.op.isSpecialFloat.*` and
    ///   `fcmp ord` / `uno` so `nnan`/`ninf` never eliminates NaN/Inf checks
    ///   in iterative simulations (`ShallowWaterSim`, `PS_InteractionFoam`).
    /// - Float `fdiv` (`v_rcp_f32`) and float binary ops directly consuming a
    ///   potentially non-finite operand (`fdiv`, `log2`, `rsqrt`, `exp2`) so
    ///   expected `±Inf` values (e.g. `log2(0.0) * 0.25 -> exp2(-Inf) = 0.0`
    ///   in `PS_FoamIntensity`, or `1.0 / 0.0` in `ShallowWaterSim`) are never
    ///   poisoned by LLVM `ninf`/`nnan`.
    pub(super) fn keep_strict(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.strict_insts.push(i);
        }
    }

    /// Returns every `(output_sig_id, col)` written by any `dx.op.storeOutput.*`
    /// call currently present in the module.
    pub(crate) fn stored_output_cols(&self) -> BTreeSet<(u32, u8)> {
        let mut out = BTreeSet::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.")
                    && let (Some(&sig_v), Some(&col_v)) = (args.get(1), args.get(3))
                    && let (Some(sig_id), Some(col)) = (self.int_value(sig_v), self.int_value(col_v))
                    && let (Ok(sig_id), Ok(col)) = (u32::try_from(sig_id), u8::try_from(col))
                {
                    out.insert((sig_id, col));
                }
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn block_stored_output_cols(&self, blk: usize) -> BTreeSet<(u32, u8)> {
        let mut out = BTreeSet::new();
        for &i in &self.blocks[blk].body {
            if let Op::Call(f, args) = &self.insts[i as usize].op
                && self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.")
                && let (Some(&sig_v), Some(&col_v)) = (args.get(1), args.get(3))
                && let (Some(sig_id), Some(col)) = (self.int_value(sig_v), self.int_value(col_v))
                && let (Ok(sig_id), Ok(col)) = (u32::try_from(sig_id), u8::try_from(col))
            {
                out.insert((sig_id, col));
            }
        }
        out
    }

    /// Returns the backward dataflow cone of `self.strict_outputs` (`SV_Position`,
    /// `SV_ClipDistance`, `SV_CullDistance`, `SV_Depth*`) and explicit `self.strict_insts`
    /// (`keep_strict`) that require `!dx.precise` metadata so drivers (`nvgpucomp64` /
    /// `amdxc64`) cannot contract `FFMA` or reassociate position/depth math differently
    /// between Z-prepass (`PositionOnly`) and color-pass shaders (`c8de6dc0`).
    pub(super) fn precise_fp_insts(&self) -> Vec<bool> {
        if self.strict_outputs.is_empty() && self.strict_insts.is_empty() {
            return Vec::new();
        }
        let mut precise = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, precise: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !precise[idx as usize]
            {
                precise[idx as usize] = true;
                work.push(idx);
            }
        };
        for &i in &self.strict_insts {
            if let Some(slot) = precise.get_mut(i as usize)
                && !*slot
            {
                *slot = true;
                work.push(i);
            }
        }
        let mut has_stores = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Store(..) => has_stores = true,
                    Op::Call(f, args) if !self.strict_outputs.is_empty() => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if (name.starts_with("dx.op.storeOutput.")
                            || name.starts_with("dx.op.storeVertexOutput."))
                            && let Some(&sig_v) = args.get(1)
                            && let Some(sig_id) = self.int_value(sig_v)
                            && u32::try_from(sig_id)
                                .ok()
                                .is_some_and(|id| self.strict_outputs.contains(&id))
                            && let Some(&val) = args.get(4)
                        {
                            mark(val, &mut precise, &mut work);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut seeded_lds = false;
        while let Some(i) = work.pop() {
            if matches!(self.insts[i as usize].op, Op::Load(..)) && has_stores && !seeded_lds {
                seeded_lds = true;
                for blk in &self.blocks {
                    for &s in &blk.body {
                        if let Op::Store(_, val) = self.insts[s as usize].op {
                            mark(val, &mut precise, &mut work);
                        }
                    }
                }
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, &mut precise, &mut work);
            });
        }
        precise
    }

    pub(super) fn strict_fp_insts(&self) -> Vec<bool> {
        let mut strict = vec![false; self.insts.len()];
        for &i in &self.strict_insts {
            if let Some(slot) = strict.get_mut(i as usize) {
                *slot = true;
            }
        }
        // `W37-SH16`: protect surviving `legacy_mul` `0 * Inf/NaN = +0.0` guards (the `Select`
        // and its direct `Bin::Mul` / zero-test `Cmp` operands) without pushing onto `work`
        // so unrelated producer ALU stays eligible for fast-math flags.
        for &id in &self.legacy_mul_guards {
            let Some(inst) = self.insts.get(id as usize) else {
                continue;
            };
            let Op::Select(cond, _zero_v, mul_v) = inst.op else {
                continue;
            };
            strict[id as usize] = true;
            if let V::Inst(mi) = mul_v
                && self
                    .insts
                    .get(mi as usize)
                    .is_some_and(|m| matches!(m.op, Op::Bin(Bin::Mul, _, _)))
            {
                strict[mi as usize] = true;
            }
            if let V::Inst(ci) = cond
                && let Some(cinst) = self.insts.get(ci as usize)
            {
                match cinst.op {
                    Op::Cmp(..) => strict[ci as usize] = true,
                    Op::Bin(Bin::Or, c0, c1) => {
                        strict[ci as usize] = true;
                        for cv in [c0, c1] {
                            if let V::Inst(cmp_i) = cv
                                && self
                                    .insts
                                    .get(cmp_i as usize)
                                    .is_some_and(|c| matches!(c.op, Op::Cmp(..)))
                            {
                                strict[cmp_i as usize] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, strict: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !strict[idx as usize]
            {
                strict[idx as usize] = true;
                work.push(idx);
            }
        };
        let mut has_stores = false;
        for blk in &self.blocks {
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                match &inst.op {
                    Op::Store(..) => has_stores = true,
                    Op::Bin(Bin::SDiv, _, _)
                        if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) =>
                    {
                        strict[i as usize] = true;
                    }
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b)
                        if matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                            && (self.may_be_non_finite(*a, 2)
                                || self.may_be_non_finite(*b, 2)) =>
                    {
                        strict[i as usize] = true;
                    }
                    Op::Cmp(p, a, b) if matches!(*p, pred::ORD | pred::UNO) => {
                        mark(*a, &mut strict, &mut work);
                        mark(*b, &mut strict, &mut work);
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if !self.strict_outputs.is_empty()
                            && (name.starts_with("dx.op.storeOutput.")
                                || name.starts_with("dx.op.storeVertexOutput."))
                            && let Some(&sig_v) = args.get(1)
                            && let Some(sig_id) = self.int_value(sig_v)
                            && u32::try_from(sig_id)
                                .ok()
                                .is_some_and(|id| self.strict_outputs.contains(&id))
                            && let Some(&val) = args.get(4)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name.starts_with("dx.op.isSpecialFloat.")
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut seeded_lds = false;
        while let Some(i) = work.pop() {
            if matches!(self.insts[i as usize].op, Op::Load(..)) && has_stores && !seeded_lds {
                seeded_lds = true;
                for blk in &self.blocks {
                    for &s in &blk.body {
                        if let Op::Store(_, val) = self.insts[s as usize].op {
                            mark(val, &mut strict, &mut work);
                        }
                    }
                }
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, &mut strict, &mut work);
            });
        }
        strict
    }

    pub fn mark_whole_quad(&mut self, block: usize) {
        self.whole_quad.insert(block);
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
            private: false,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// A per-invocation variable (an internal, written global), first undefined.
    pub fn private_global(&mut self, name: &str, ty: Ty) -> V {
        let undef = self.undef(ty);
        let V::Const(u) = undef else { unreachable!() };
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(u);
            self.globals[n as usize].private = true;
        }
        g
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// Statically proves that integer value `v` is always even (bit 0 == 0),
    /// conservatively returning `false` on unknown/complex ops. Used to emit
    /// native SM 6.2 `rawBufferStore.i16` on guaranteed 2-byte-aligned offsets.
    pub(crate) fn is_known_even(&self, v: V, depth: u32) -> bool {
        match v {
            V::Const(c) => matches!(self.consts.get(c as usize), Some((_, Const::Int(k))) if (*k & 1) == 0),
            V::Inst(i) if depth > 0 => match &self.insts[i as usize].op {
                Op::Bin(Bin::Shl, _, shift) => matches!(
                    shift,
                    V::Const(c) if matches!(self.consts.get(*c as usize), Some((_, Const::Int(s))) if *s >= 1 && *s < 32)
                ),
                Op::Bin(Bin::Mul | Bin::And, a, b) => {
                    self.is_known_even(*a, depth - 1) || self.is_known_even(*b, depth - 1)
                }
                Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                    self.is_known_even(*a, depth - 1) && self.is_known_even(*b, depth - 1)
                }
                Op::Select(_, t, f) => {
                    self.is_known_even(*t, depth - 1) && self.is_known_even(*f, depth - 1)
                }
                Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.binary.i32"
                        && args.len() == 3
                        && matches!(
                            args[0],
                            V::Const(c) if matches!(self.consts.get(c as usize), Some((_, Const::Int(39 | 40))))
                        ) =>
                {
                    self.is_known_even(args[1], depth - 1) && self.is_known_even(args[2], depth - 1)
                }
                _ => false,
            },
            _ => false,
        }
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    /// Blocks made so far.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Instructions made so far (`LARP_F16_NATIVE`'s operation counts).
    pub fn inst_count(&self) -> usize {
        self.insts.len()
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        // Only scalar i32 identities (`09-darner` `698373f4`). Do not change signed
        // zero, NaNs, division, out-of-range shifts or floating point precision.
        // Keep explicit additions, including row zero + USER_ZERO on NVIDIA.
        if matches!(self.types[ty.0 as usize], TypeDef::Int(32)) {
            let (x, y) = (self.int_value(a), self.int_value(b));
            match (op, x, y) {
                (Bin::Or | Bin::Xor | Bin::Sub | Bin::Shl | Bin::LShr | Bin::AShr, _, Some(0))
                | (Bin::Mul, _, Some(1))
                | (Bin::And, _, Some(-1)) => return a,
                (Bin::Or | Bin::Xor, Some(0), _)
                | (Bin::Mul, Some(1), _)
                | (Bin::And, Some(-1), _) => return b,
                (Bin::And | Bin::Or, _, _) if a == b => return a,
                _ => {}
            }
        }
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        if t == f {
            return t;
        }
        if let Some(value) = self.int_value(c) {
            return if value & 1 != 0 { t } else { f };
        }
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        // Extracting the same component of an immutable SSA result twice
        // in one block is redundant. Keep reuse local to limit live ranges.
        if matches!(agg, V::Inst(_)) {
            for &id in self.blocks[block].body.iter().rev().take(8) {
                if let Op::Extract(v, lane) = &self.insts[id as usize].op
                    && *v == agg
                    && *lane == index
                {
                    return V::Inst(id);
                }
            }
        }
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn extract_element(&mut self, block: usize, vec: V, idx: V) -> V {
        if matches!(vec, V::Inst(_)) {
            for &id in self.blocks[block].body.iter().rev().take(8) {
                if let Op::ExtractElement(v, i) = &self.insts[id as usize].op
                    && *v == vec
                    && *i == idx
                {
                    return V::Inst(id);
                }
            }
        }
        let ty = match &self.types[self.type_of(vec).0 as usize] {
            TypeDef::Vector(_, t) => *t,
            t => panic!("extractelement from {t:?}"),
        };
        self.push(block, ty, Op::ExtractElement(vec, idx))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Moves `block`'s instructions from `pos` onward and its terminator into a
    /// fresh tail block, rewriting successor phis that referenced `block`.
    #[allow(dead_code)]
    fn split_tail(&mut self, block: usize, pos: usize) -> usize {
        let tail = self.new_block();
        self.blocks[tail].body = self.blocks[block].body.split_off(pos);
        self.blocks[tail].term = self.blocks[block].term.take();
        for &s in successors(self.blocks[tail].term).iter() {
            for &id in &self.blocks[s].phis {
                if let Op::Phi(inc) = &mut self.insts[id as usize].op {
                    for (_, p) in inc {
                        if *p == block {
                            *p = tail;
                        }
                    }
                }
            }
        }
        tail
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    pub fn last_inst_id(&self, b: usize) -> u32 {
        *self.blocks[b].body.last().expect("block has an instruction")
    }

    /// Resizes an array global (such as `@lds`) to `new_len` elements and updates every
    /// `getelementptr` referencing it to the new array type (`05-larp-dilih` `#355`).
    pub fn resize_global_array(&mut self, global: V, new_len: u32) {
        let V::Global(gi) = global else {
            panic!("resize_global_array of a non-global");
        };
        let old_ty = self.globals[gi as usize].ty;
        let space = self.globals[gi as usize].space;
        let TypeDef::Array(old_len, elem) = self.types[old_ty.0 as usize] else {
            panic!("resize_global_array of a non-array global");
        };
        if old_len == new_len {
            return;
        }
        let new_ty = self.array(new_len, elem);
        let new_ptr = self.ptr_in(new_ty, space);
        self.globals[gi as usize].ty = new_ty;
        self.globals[gi as usize].ptr = new_ptr;
        for inst in &mut self.insts {
            if let Op::Gep(ty, base, _) = &mut inst.op
                && *base == global
            {
                *ty = new_ty;
            }
        }
    }

    /// Drops redundant trailing barriers of dedicated per-site exchange slots (`05-larp-dilih`
    /// `#355`, `LARP_EXCHANGE_OPT`): when every CFG path from after the trailing barrier back to
    /// the site's first LDS store already crosses at least one permanent group barrier (such as a
    /// shader `s_barrier` or another exchange's leading barrier), the trailing barrier is unneeded.
    pub fn prune_trailing_barriers(&mut self, candidates: &[(usize, u32, u32)]) {
        if candidates.is_empty() {
            return;
        }
        let Some(&barrier_fn) = self.func_ids.get("dx.op.barrier") else {
            return;
        };
        let cand_set: HashSet<u32> = candidates.iter().map(|&(_, _, trail)| trail).collect();
        let waits = |id: u32| -> bool {
            matches!(&self.insts[id as usize].op, Op::Call(f, args) if *f == barrier_fn
                && args.get(1).and_then(|&m| self.int_value(m)).is_some_and(|mode| mode & 1 != 0))
        };
        let is_perm_barrier = |id: u32| -> bool { !cand_set.contains(&id) && waits(id) };
        let block_has_perm: Vec<bool> = self
            .blocks
            .iter()
            .map(|blk| blk.body.iter().any(|&id| is_perm_barrier(id)))
            .collect();
        let mut drop = HashSet::new();
        let mut visited = vec![false; self.blocks.len()];
        let mut stack = Vec::new();
        for &(start_b, store_id, trail_id) in candidates {
            if !waits(trail_id) || !matches!(self.insts[store_id as usize].op, Op::Store(..)) {
                continue;
            }
            let body = &self.blocks[start_b].body;
            let Some(trail_pos) = body.iter().position(|&id| id == trail_id) else {
                continue;
            };
            let Some(store_pos) = body.iter().position(|&id| id == store_id) else {
                continue;
            };
            if body[trail_pos + 1..].iter().any(|&id| is_perm_barrier(id)) {
                drop.insert(trail_id);
                continue;
            }
            let perm_before_store = body[..store_pos].iter().any(|&id| is_perm_barrier(id));
            visited.fill(false);
            stack.clear();
            for &succ in &*successors(self.blocks[start_b].term) {
                if !visited[succ] {
                    visited[succ] = true;
                    stack.push(succ);
                }
            }
            let mut hazard = false;
            while let Some(u) = stack.pop() {
                if u == start_b {
                    if !perm_before_store {
                        hazard = true;
                        break;
                    }
                    continue;
                }
                if block_has_perm[u] {
                    continue;
                }
                for &succ in &*successors(self.blocks[u].term) {
                    if !visited[succ] {
                        visited[succ] = true;
                        stack.push(succ);
                    }
                }
            }
            if !hazard {
                drop.insert(trail_id);
            }
        }
        if !drop.is_empty() {
            for blk in &mut self.blocks {
                blk.body.retain(|id| !drop.contains(id));
            }
        }
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn set_md_value(&mut self, id: Md, v: V) {
        let ty = self.type_of(v);
        self.mds[id.0 as usize] = MdDef::Value(ty, v);
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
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
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// The blocks block `b` branches to.
    fn successors(&self, b: usize) -> Succs {
        successors(self.blocks[b].term)
    }

    /// `LARP_JOIN_EDGES` (on by default on Windows, `super::join_edges`; ported from
    /// `JAXE` / `cool_fox` `1e316adbe`): a block with no phi and no instruction that
    /// only jumps on is left out so a loop whose exits all lead to one join has one
    /// exit block, lowering VGPR pressure on classified light gathers. Exact: no
    /// instruction moves.
    pub fn skip_empty_edges(&mut self) {
        let n = self.blocks.len();
        let reached = {
            let mut seen = vec![false; n];
            let mut stack = Vec::new();
            if n > 0 {
                seen[0] = true;
                stack.push(0usize);
            }
            while let Some(b) = stack.pop() {
                for &s in self.successors(b).iter() {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            seen
        };
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in self.successors(b).iter() {
                preds[s].push(b);
            }
        }
        for t in 1..n {
            if !reached[t] || !self.blocks[t].phis.is_empty() || !self.blocks[t].body.is_empty() {
                continue;
            }
            let Some(Term::Br(target)) = self.blocks[t].term else {
                continue;
            };
            let [p] = preds[t][..] else { continue };
            if target == t || p == t || self.successors(p).contains(&target) {
                continue;
            }
            let to = |x: usize| if x == t { target } else { x };
            self.blocks[p].term = match self.blocks[p].term {
                Some(Term::Br(x)) => Some(Term::Br(to(x))),
                Some(Term::CondBr(c, x, y)) => Some(Term::CondBr(c, to(x), to(y))),
                other => other,
            };
            for &id in &self.blocks[target].phis {
                if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                    for (_, from) in incoming.iter_mut() {
                        if *from == t {
                            *from = p;
                        }
                    }
                }
            }
            // (no way in: not written)
            preds[t].clear();
            if let Some(k) = preds[target].iter().position(|&q| q == t) {
                preds[target][k] = p;
            }
            self.blocks[t].term = Some(Term::Ret);
        }
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    /// Whether `v` (an `f32` value) is provably non-negative with positive sign bit
    /// (never `-0.0` or negative; `11-larp-rtx` `da1ab2b0`).
    pub fn is_provably_nonneg_f32(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_nan() && k.is_sign_positive();
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(idx) = v else {
            return false;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Select(_, x, y) => {
                self.is_provably_nonneg_f32(*x, next) && self.is_provably_nonneg_f32(*y, next)
            }
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(6) // FAbs clears sign bit
            }
            _ => false,
        }
    }

    pub fn single_latches(&mut self, unify: bool) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if unify {
            if split {
                let analysis = self.analyze();
                self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
            } else {
                self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
            }
        }
    }

    /// On native Windows AMD D3D12, a pixel shader with no whole-quad ops
    /// never runs helper lanes (`17-revive` `99dafbf` / `Edynu/larp-amd-rdna` `171fe5e0`).
    /// Folds `dx.op.isHelperLane` (221) to `false` (`and false, false`) so FOLD/DEAD
    /// eliminate helper-lane waterfalls and re-scalarize loads behind them.
    pub fn helpers_never_run(&mut self) -> usize {
        const QUADS: [i64; 14] = [60, 61, 64, 81, 83, 84, 85, 86, 122, 123, 174, 175, 222, 255];
        const IS_HELPER_LANE: i64 = 221;
        let mut calls = Vec::new();
        for (i, inst) in self.insts.iter().enumerate() {
            let Op::Call(f, args) = &inst.op else { continue };
            if !self.funcs[*f as usize].name.starts_with("dx.op.") {
                continue;
            }
            match args.first().and_then(|&a| self.int_value(a)) {
                Some(IS_HELPER_LANE) => calls.push(i),
                Some(k) if QUADS.contains(&k) => return 0,
                _ => {}
            }
        }
        let no = self.bool(false);
        for &i in &calls {
            self.insts[i].op = Op::Bin(Bin::And, no, no);
        }
        calls.len()
    }

    /// Signature IDs index metadata, not registers (`37-legend fc9bb4c`, `W8D-5`).
    /// Remaps input/output signature IDs when specialising an oversized mesh/pixel
    /// pair; a load of an omitted pixel input is a hard link failure.
    pub(super) fn remap_interface(
        &mut self,
        ids: &[Option<u32>],
        pixel: bool,
    ) -> Result<(), &'static str> {
        self.remap_interface_kind(ids, pixel, false)
    }

    /// Remaps `PSG1` per-primitive output signature IDs (`dx.op.storePrimitiveOutput.*`)
    /// when pruning unread mesh-shader primitive attributes (`W12D-2`).
    pub(super) fn remap_primitive_interface(
        &mut self,
        ids: &[Option<u32>],
    ) -> Result<(), &'static str> {
        self.remap_interface_kind(ids, false, true)
    }

    fn remap_interface_kind(
        &mut self,
        ids: &[Option<u32>],
        pixel: bool,
        primitive: bool,
    ) -> Result<(), &'static str> {
        let mut changes = Vec::new();
        for b in &self.blocks {
            for &id in &b.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else { continue };
                let op = self.funcs[*f as usize].name.as_str();
                let relevant = if primitive {
                    op.starts_with("dx.op.storePrimitiveOutput.")
                } else if pixel {
                    op.starts_with("dx.op.loadInput.")
                        || op.starts_with("dx.op.attributeAtVertex.")
                        || op.starts_with("dx.op.evalCentroid.")
                        || op.starts_with("dx.op.evalSampleIndex.")
                        || op.starts_with("dx.op.evalSnapped.")
                } else {
                    op.starts_with("dx.op.storeVertexOutput.")
                };
                if !relevant {
                    continue;
                }
                let old = args
                    .get(1)
                    .and_then(|&v| self.int_value(v))
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("nonconstant signature ID")?;
                let new = *ids.get(old).ok_or("signature ID out of range")?;
                if pixel && new.is_none() {
                    return Err("untracked pixel input read");
                }
                if new != Some(old as u32) {
                    changes.push((id, new));
                }
            }
        }
        let mut removed = Vec::new();
        for (id, new) in changes {
            if let Some(new) = new {
                let value = self.i32(new);
                if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                    args[1] = value;
                }
            } else {
                if removed.is_empty() {
                    removed.resize(self.insts.len(), false);
                }
                removed[id as usize] = true;
            }
        }
        if !removed.is_empty() {
            for b in &mut self.blocks {
                b.body.retain(|&id| !removed[id as usize]);
            }
            self.drop_unused_functions();
        }
        Ok(())
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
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
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    /// Propagates dominating branch edges into `dx.op.waveActiveBallot(116, nand)`:
    /// - False edges of `And(x, y)`, `Or(u, w)` (recursively), `Select(_, tv, true)` (and
    ///   symmetric `Select(_, true, fv)`), and `Xor(v, true)`. Never learns from the false
    ///   edge of `Select(p, false, a && b)` (unsound when `p == true`).
    /// - True edges of canonical NANDs (`Select(x, !y, true)`, `Select(!x, true, !y)`,
    ///   `Or(!x, !y)`, `Xor(And(x, y), true)`), `And(p, q)` (recursively), and `Xor(v, true)`.
    /// - Propagates across single predecessors and loop headers where `p = idom[b]` is the
    ///   sole non-backedge predecessor (every other `q in preds[b]` is dominated by `b`).
    /// Simplifies dominated canonical NAND ballot conditions to `true`.
    /// Bit-exact for every wave size and avoids AMD `amdxc64.dll+0x672188` (`read=0x0`)
    /// on `002e93a6` / `dbdbf362` `first_lane` reductions after a dominating NAND guard.
    pub(super) fn fold_dom_false_nand_ballots(&mut self) -> u32 {
        let has_ballot = self.funcs.iter().any(|f| f.name == "dx.op.waveActiveBallot");
        if !has_ballot || self.blocks.is_empty() {
            return 0;
        }
        let Some(&i1_id) = self.type_ids.get(&TypeDef::Int(1)) else {
            return 0;
        };
        let i1t = Ty(i1_id);
        let Some(&true_cid) = self.const_ids.get(&(i1t, Const::Int(-1))) else {
            return 0;
        };
        let yes = V::Const(true_cid);
        let no = self
            .const_ids
            .get(&(i1t, Const::Int(0)))
            .copied()
            .map(V::Const);
        let dom = self.dominator_tree();
        let (rpo, preds, idom) = (dom.order, dom.preds, dom.idom);
        let dominates = |a: usize, mut cur: usize| -> bool {
            loop {
                if cur == a {
                    return true;
                }
                let next = idom[cur];
                if next == usize::MAX || next == cur {
                    return false;
                }
                cur = next;
            }
        };
        const MAX_DEPTH: u32 = 8;
        const MAX_VISITS: u32 = 64;
        fn is_not_of(insts: &[Inst], v: V, yes: V, no: Option<V>) -> Option<V> {
            let V::Inst(id) = v else { return None };
            match insts.get(id as usize)?.op {
                Op::Bin(Bin::Xor, a, b) if b == yes => Some(a),
                Op::Bin(Bin::Xor, a, b) if a == yes => Some(b),
                Op::Select(a, tv, fv) if no == Some(tv) && fv == yes => Some(a),
                _ => None,
            }
        }
        fn match_nand(insts: &[Inst], v: V, yes: V, no: Option<V>) -> Option<(V, V)> {
            let V::Inst(id) = v else { return None };
            match insts.get(id as usize)?.op {
                Op::Select(a, tv, fv) if fv == yes => is_not_of(insts, tv, yes, no).map(|b| (a, b)),
                Op::Select(na, tv, fv) if tv == yes => {
                    match (is_not_of(insts, na, yes, no), is_not_of(insts, fv, yes, no)) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    }
                }
                Op::Bin(Bin::Or, u, w) => {
                    match (is_not_of(insts, u, yes, no), is_not_of(insts, w, yes, no)) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    }
                }
                Op::Bin(Bin::Xor, lhs, rhs) if lhs == yes || rhs == yes => {
                    let inner = if lhs == yes { rhs } else { lhs };
                    let V::Inst(and_id) = inner else { return None };
                    match insts.get(and_id as usize)?.op {
                        Op::Bin(Bin::And, a, b) => Some((a, b)),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        fn push_unique(out: &mut Vec<(V, V)>, a: V, b: V) {
            if !out
                .iter()
                .any(|&(x, y)| (x == a && y == b) || (x == b && y == a))
            {
                out.push((a, b));
            }
        }
        fn extract_from_edge(
            insts: &[Inst],
            v: V,
            holds: bool,
            yes: V,
            no: Option<V>,
            depth: u32,
            budget: &mut u32,
            out: &mut Vec<(V, V)>,
        ) {
            if depth == 0 || *budget == 0 {
                return;
            }
            *budget -= 1;
            let V::Inst(id) = v else { return };
            let Some(inst) = insts.get(id as usize) else {
                return;
            };
            if !holds {
                // `v == false`
                match inst.op {
                    Op::Bin(Bin::And, x, y) => push_unique(out, x, y),
                    Op::Bin(Bin::Or, u, w) => {
                        // `!(u || w)` <=> `!u && !w`.
                        extract_from_edge(insts, u, false, yes, no, depth - 1, budget, out);
                        extract_from_edge(insts, w, false, yes, no, depth - 1, budget, out);
                    }
                    Op::Select(p, tv, fv) if fv == yes => {
                        // `(p ? tv : true) == false` => `p == true && tv == false`.
                        // Never learn from `Select(p, false, a && b)` (unsound when `p == true`).
                        extract_from_edge(insts, p, true, yes, no, depth - 1, budget, out);
                        extract_from_edge(insts, tv, false, yes, no, depth - 1, budget, out);
                    }
                    Op::Select(p, tv, fv) if tv == yes => {
                        // `(p ? true : fv) == false` => `p == false && fv == false`.
                        extract_from_edge(insts, p, false, yes, no, depth - 1, budget, out);
                        extract_from_edge(insts, fv, false, yes, no, depth - 1, budget, out);
                    }
                    Op::Bin(Bin::Xor, a, b) if b == yes => {
                        extract_from_edge(insts, a, true, yes, no, depth - 1, budget, out);
                    }
                    Op::Bin(Bin::Xor, a, b) if a == yes => {
                        extract_from_edge(insts, b, true, yes, no, depth - 1, budget, out);
                    }
                    _ => {}
                }
            } else {
                // `v == true`
                if let Some((x, y)) = match_nand(insts, v, yes, no) {
                    push_unique(out, x, y);
                }
                match inst.op {
                    Op::Bin(Bin::And, p, q) => {
                        extract_from_edge(insts, p, true, yes, no, depth - 1, budget, out);
                        extract_from_edge(insts, q, true, yes, no, depth - 1, budget, out);
                    }
                    Op::Bin(Bin::Xor, a, b) if b == yes => {
                        extract_from_edge(insts, a, false, yes, no, depth - 1, budget, out);
                    }
                    Op::Bin(Bin::Xor, a, b) if a == yes => {
                        extract_from_edge(insts, b, false, yes, no, depth - 1, budget, out);
                    }
                    _ => {}
                }
            }
        }
        let mut proven_nand: Vec<Vec<(V, V)>> = vec![Vec::new(); self.blocks.len()];
        let mut folded = 0u32;
        for &b in &rpo {
            let parent = idom[b];
            if parent != b && parent != usize::MAX && !proven_nand[parent].is_empty() {
                let inherited = proven_nand[parent].clone();
                proven_nand[b].extend_from_slice(&inherited);
            }
            let dom_pred = if preds[b].len() == 1 {
                Some(preds[b][0])
            } else {
                let p = idom[b];
                if p != b
                    && p != usize::MAX
                    && preds[b].contains(&p)
                    && preds[b].iter().all(|&q| q == p || dominates(b, q))
                {
                    Some(p)
                } else {
                    None
                }
            };
            if let Some(p) = dom_pred
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
                && (t == b || f == b)
            {
                let mut budget = MAX_VISITS;
                extract_from_edge(
                    &self.insts,
                    c,
                    t == b,
                    yes,
                    no,
                    MAX_DEPTH,
                    &mut budget,
                    &mut proven_nand[b],
                );
            }
            if proven_nand[b].is_empty() {
                continue;
            }
            for i in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[i];
                let (f_idx, arg1) = match &self.insts[id as usize].op {
                    Op::Call(f, args) if args.len() == 2 => (*f, args[1]),
                    _ => continue,
                };
                if self.funcs[f_idx as usize].name != "dx.op.waveActiveBallot" || arg1 == yes {
                    continue;
                }
                let Some((a, b_val)) = match_nand(&self.insts, arg1, yes, no) else {
                    continue;
                };
                let holds = proven_nand[b]
                    .iter()
                    .any(|&(x, y)| (x == a && y == b_val) || (x == b_val && y == a));
                if holds && let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                    args[1] = yes;
                    folded += 1;
                }
            }
        }
        folded
    }

    pub fn write(&self) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        let precise_fp = self.precise_fp_insts();
        // DXIL `!dx.precise` attachment eligibility: non-void float/half/double `dx.op.*`
        // calls (e.g. `FMad`, `unary`, `binary`, `dot*`, `loadInput`) and float/half/double
        // binary ops (`fadd`/`fsub`/`fmul`/`fdiv`) in the `precise_fp` backward cone.
        let is_precise_inst = |i: u32| -> bool {
            if !precise_fp.get(i as usize).copied().unwrap_or(false) {
                return false;
            }
            let inst = &self.insts[i as usize];
            if !matches!(
                self.types[inst.ty.0 as usize],
                TypeDef::Float | TypeDef::Half | TypeDef::Double
            ) {
                return false;
            }
            match &inst.op {
                Op::Call(f, _) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    name.strip_prefix("dx.op.").is_some_and(|op| {
                        op.starts_with("loadInput.")
                            || op.starts_with("unary.")
                            || op.starts_with("binary.")
                            || op.starts_with("tertiary.")
                            || op.starts_with("dot")
                            || op.starts_with("legacyF")
                    })
                }
                Op::Bin(op, _, _) => matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv),
                _ => false,
            }
        };
        let needs_precise_md = !precise_fp.is_empty()
            && self
                .blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .any(|&i| is_precise_inst(i));
        let existing_i32_ty = self
            .ty_i32
            .or_else(|| self.type_ids.get(&TypeDef::Int(32)).copied().map(Ty));
        let (precise_i32_ty, extra_i32_ty) = if needs_precise_md {
            match existing_i32_ty {
                Some(t) => (Some(t), false),
                None => (Some(Ty(self.types.len() as u32)), true),
            }
        } else {
            (None, false)
        };
        let (precise_one_const, extra_one_const) = if let Some(t) = precise_i32_ty {
            match self.const_ids.get(&(t, Const::Int(1))).copied() {
                Some(id) => (Some(id), false),
                None => (Some(self.consts.len() as u32), true),
            }
        } else {
            (None, false)
        };

        w.enter(TYPE_BLOCK, 4);
        w.record(
            1,
            &[(self.types.len() + usize::from(extra_i32_ty)) as u64],
        );
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Vector(n, e) => w.record(12, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        if extra_i32_ty {
            w.record(7, &[32]);
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        w.record_bytes(
            3,
            &[],
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (u64::from(!g.private), first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        if extra_one_const && let Some(t) = precise_i32_ty {
            if current != Some(t) {
                w.record(1, &[u64::from(t.0)]);
            }
            w.record(4, &[signed(1)]);
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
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
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32 + u32::from(extra_one_const);
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        let precise_md_id = if let (Some(t), Some(one_cid)) = (precise_i32_ty, precise_one_const) {
            let val_md = self.mds.len() as u64;
            w.record(2, &[u64::from(t.0), u64::from(funcs + one_cid)]);
            let node_md = val_md + 1;
            w.record(3, &[val_md + 1]);
            Some(node_md)
        } else {
            None
        };
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
            "dx.temp",
            "dx.precise",
            "dx.dbg.varlayout",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        let strict_fp = if self.fast_fp || self.allow_arcp || self.fast_math_flags != 0 {
            self.strict_fp_insts()
        } else {
            Vec::new()
        };

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        let mut fn_inst_idx = 0u64;
        let mut precise_attach: Vec<u64> = Vec::new();
        for &cur_blk in &layout {
            let b = &self.blocks[cur_blk];
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(
                        a < inst_id,
                        "forward reference outside a phi: blk={cur_blk} inst={i} op={:?} ref={v:?} abs={a} inst_id={inst_id}",
                        inst.op
                    );
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => {
                        // Emit LLVM 3.7 `fast` (`0x1f`) on non-position/non-depth f32
                        // arithmetic so NVIDIA's DXIL->SASS backend can emit 1-inst
                        // `MUFU.RCP` for `1.0 / x` and fuse `FFMA`, while keeping the
                        // entire `SV_Position` / `SV_Depth*` / clip / cull backward cone,
                        // `isSpecialFloat` / `ord` / `uno` inputs, and `fsub -0.0, x`
                        // sign-bit negations strictly IEEE-exact.
                        let is_fneg = *op == Bin::Sub
                            && (self.f32_value(*a) == Some(0.0)
                                || matches!(
                                    *a,
                                    V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Half(0x0000 | 0x8000))
                                ));
                        const FMF_ARCP: u64 = 1 << 4;
                        if self.fast_fp
                            && !strict_fp[i as usize]
                            && !is_fneg
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Half)
                            && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv)
                        {
                            w.record(2, &[rel(*a), rel(*b), *op as u64, 0x1f]);
                        } else if self.fast_math_flags != 0
                            && !strict_fp[i as usize]
                            && !is_fneg
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                            && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv)
                        {
                            w.record(2, &[rel(*a), rel(*b), *op as u64, self.fast_math_flags]);
                        } else if self.allow_arcp
                            && !strict_fp[i as usize]
                            && *op == Bin::SDiv
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Half)
                        {
                            w.record(2, &[rel(*a), rel(*b), *op as u64, FMF_ARCP]);
                        } else {
                            w.record(2, &[rel(*a), rel(*b), *op as u64]);
                        }
                    }
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::ExtractElement(vec, idx) => w.record(6, &[rel(*vec), rel(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if precise_md_id.is_some() && is_precise_inst(i) {
                    precise_attach.push(fn_inst_idx);
                }
                fn_inst_idx += 1;
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
            fn_inst_idx += 1;
        }
        if let Some(md_id) = precise_md_id
            && !precise_attach.is_empty()
        {
            w.enter(METADATA_ATTACHMENT_BLOCK, 3);
            for &idx in &precise_attach {
                w.record(11, &[idx, MD_KIND_DX_PRECISE, md_id]);
            }
            w.exit();
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const METADATA_ATTACHMENT_BLOCK: u64 = 16;
const TYPE_BLOCK: u64 = 17;
const MD_KIND_DX_PRECISE: u64 = 15;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b)
        | Op::Cmp(_, a, b)
        | Op::Store(a, b)
        | Op::AtomicRmw(_, a, b)
        | Op::ExtractElement(a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b)
        | Op::Cmp(_, a, b)
        | Op::Store(a, b)
        | Op::AtomicRmw(_, a, b)
        | Op::ExtractElement(a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, byte offset after its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(words * 4),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        self.stack.push((width, self.bytes.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        let words = ((self.bytes.len() - start) / 4) as u32;
        self.bytes[start - 4..start].copy_from_slice(&words.to_le_bytes());
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_record_bytes_matches_record() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            assert_eq!(got, w_ref.finish());
        }
    }

    #[test]
    fn writer_preserves_nested_block_lengths_and_tail_padding() {
        let mut writer = Writer::default();
        writer.bytes(b"BC\xc0\xde");
        writer.enter(8, 3);
        writer.record(2, &[0, 31, 32, u64::MAX]);
        writer.enter(12, 4);
        writer.record_bytes(6, &[7], b"dx.op");
        writer.exit();
        writer.record(4, &[17, 63, 64]);
        writer.exit();
        writer.emit(5, 3);

        assert_eq!(
            writer.finish(),
            [
                0x42, 0x43, 0xc0, 0xde, 0x21, 0x0c, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
                0x13, 0x08, 0xe0, 0x03, 0x83, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0x27, 0x0c, 0x04, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x63,
                0x18, 0x07, 0x39, 0xe0, 0x83, 0x1b, 0xbc, 0x03, 0x3c, 0x00, 0x00, 0x23,
                0x86, 0xe8, 0x0f, 0x40, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
            ],
        );
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(
            m.types,
            vec![
                TypeDef::Float,
                TypeDef::Int(32),
                TypeDef::Int(1),
                TypeDef::Int(8),
                TypeDef::Void,
            ]
        );
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches(true);
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }

    /// Minimal LLVM 3.7 bitstream reader verifying `METADATA_BLOCK` kind `"dx.precise"`
    /// and `FUNCTION_BLOCK -> METADATA_ATTACHMENT_BLOCK` (block 16, record 11) records.
    fn decode_precise_attachments(bc: &[u8]) -> (Option<u64>, Vec<(u64, u64, u64)>) {
        struct Reader<'a> {
            b: &'a [u8],
            pos: usize,
        }
        impl<'a> Reader<'a> {
            fn read(&mut self, n: u32) -> u64 {
                let mut v = 0u64;
                for i in 0..n {
                    let byte = self.b[self.pos / 8];
                    v |= u64::from((byte >> (self.pos % 8)) & 1) << i;
                    self.pos += 1;
                }
                v
            }
            fn vbr(&mut self, w: u32) -> u64 {
                let mut v = 0u64;
                let mut shift = 0u32;
                let hi = 1u64 << (w - 1);
                loop {
                    let c = self.read(w);
                    v |= (c & (hi - 1)) << shift;
                    if c & hi == 0 {
                        return v;
                    }
                    shift += w - 1;
                }
            }
            fn align32(&mut self) {
                let rem = self.pos % 32;
                if rem != 0 {
                    self.pos += 32 - rem;
                }
            }
        }
        fn walk(
            r: &mut Reader<'_>,
            bid: u64,
            w: u32,
            end: usize,
            precise_kind: &mut Option<u64>,
            attaches: &mut Vec<(u64, u64, u64)>,
        ) {
            while r.pos < end {
                let code = r.read(w);
                match code {
                    0 => {
                        r.align32();
                        return;
                    }
                    1 => {
                        let sub = r.vbr(8);
                        let sw = r.vbr(4) as u32;
                        r.align32();
                        let words = r.read(32) as usize;
                        let sub_end = r.pos + words * 32;
                        if matches!(sub, 8 | 12 | 15 | 16) {
                            walk(r, sub, sw, sub_end, precise_kind, attaches);
                        }
                        r.pos = sub_end;
                    }
                    3 => {
                        let rc = r.vbr(6);
                        let nops = r.vbr(6) as usize;
                        let ops: Vec<u64> = (0..nops).map(|_| r.vbr(6)).collect();
                        if bid == 15 && rc == 6 && ops.len() > 1 {
                            let name: Vec<u8> = ops[1..].iter().map(|&x| x as u8).collect();
                            if name == b"dx.precise" {
                                *precise_kind = Some(ops[0]);
                            }
                        } else if bid == 16 && rc == 11 && ops.len() >= 3 {
                            attaches.push((ops[0], ops[1], ops[2]));
                        }
                    }
                    _ => panic!("unexpected abbrev code {code} in larp-shader bitstream"),
                }
            }
        }
        assert!(bc.starts_with(b"BC\xC0\xDE"));
        let mut r = Reader { b: bc, pos: 32 };
        let mut kind = None;
        let mut attaches = Vec::new();
        walk(&mut r, 0, 2, bc.len() * 8, &mut kind, &mut attaches);
        (kind, attaches)
    }

    #[test]
    fn dx_precise_metadata_attachment_validates_with_dxil_dll_multi_block() {
        use super::super::container::SigElement;
        use super::super::shader::Shader;
        use super::super::validator::Validator;

        // Multi-block VS: `SV_Position` (strict output 0) computed via `loadInput`,
        // `fmul` + `fadd`, and `dx.op.tertiary.f32(FMad)` across two blocks (proving
        // `fn_inst_idx` accounts for void instructions + terminators), while `TEXCOORD0`
        // (non-strict output 1) uses separate arithmetic that must NOT be marked precise.
        let mut s = Shader::new(false);
        s.inputs = vec![SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        }];
        s.outputs = vec![
            SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 9,
                interp: 2,
                row: Some(1),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
        ];
        let e = s.entry;
        let b1 = s.m.new_block();
        let undef = s.m.undef(s.t.i32);
        let z0 = s.m.i32(0);
        let c0 = s.m.i8(0);
        let vid = s.op(e, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[z0, z0, c0, undef]);
        let vf = s.m.cast(e, Cast::UiToFp, vid, s.t.f32);
        let two = s.m.f32(2.0_f32.to_bits());
        let half = s.m.f32(0.5_f32.to_bits());
        let one = s.m.f32(1.0_f32.to_bits());
        // Strict SV_Position path across block boundary:
        let pos_mul = s.m.bin(e, Bin::Mul, vf, two);
        s.m.terminate(e, Term::Br(b1));
        let pos_add = s.m.bin(b1, Bin::Add, pos_mul, half);
        let pos_fmad = s.op(
            b1,
            "tertiary.f32",
            Attr::ReadNone,
            s.t.f32,
            46,
            &[pos_add, half, one],
        );
        // Non-strict TEXCOORD0 path:
        let tex_mul = s.m.bin(b1, Bin::Mul, vf, half);
        let tex_add = s.m.bin(b1, Bin::Add, tex_mul, one);
        let id0 = s.m.i32(0);
        let id1 = s.m.i32(1);
        for (col, val) in [pos_fmad, pos_add, pos_mul, one].into_iter().enumerate() {
            let cv = s.m.i8(col as u8);
            s.op(b1, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id0, z0, cv, val]);
        }
        for (col, val) in [tex_add, tex_mul, half, one].into_iter().enumerate() {
            let cv = s.m.i8(col as u8);
            s.op(b1, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[id1, z0, cv, val]);
        }
        s.m.terminate(b1, Term::Ret);
        let mut dxil = s.finish();

        // Extract DXIL bitcode from container and verify METADATA_ATTACHMENT records.
        let container = crate::dxbc::Container::parse(&dxil).expect("parse DXBC");
        let part = container.part(crate::dxbc::FourCC::DXIL).expect("DXIL part");
        let bc_off = u32::from_le_bytes(part.data[16..20].try_into().unwrap()) as usize + 8;
        let (kind, attaches) = decode_precise_attachments(&part.data[bc_off..]);
        assert_eq!(kind, Some(MD_KIND_DX_PRECISE), "dx.precise kind must be id 15");
        assert!(
            attaches.len() >= 3,
            "expected >=3 !dx.precise attachments on SV_Position mul/add/FMad, got {attaches:?}"
        );
        assert!(
            attaches.iter().all(|&(_, k, _)| k == MD_KIND_DX_PRECISE),
            "every attachment must use kind 15 (dx.precise): {attaches:?}"
        );

        let vp = Validator::default_path().expect("dxil.dll not found");
        let mut validator = Validator::load(Some(&vp)).expect("load dxil.dll");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll must validate VS with !dx.precise METADATA_ATTACHMENT");
    }

    #[test]
    fn dom_false_nand_ballot_folds_to_true_and_validates() {
        use super::super::shader::{flags, Shader};
        use crate::emit::validator::Validator;

        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let b0 = s.entry;
        let b_body = s.m.new_block();
        let b_arm = s.m.new_block();
        let b_merge = s.m.new_block();
        let b_exit = s.m.new_block();
        let i32t = s.t.i32;
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let lane = s.op(b0, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let z0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let yes = s.m.bool(true);
        let p = s.m.cmp(b0, pred::NE, lane, z0);
        let a = s.m.cmp(b0, pred::EQ, lane, k1);
        let b = s.m.cmp(b0, pred::EQ, lane, k2);
        let both = s.m.bin(b0, Bin::And, a, b);
        let skip = s.m.select(b0, p, both, yes);
        s.m.terminate(b0, Term::CondBr(skip, b_exit, b_body));

        let nb = s.m.bin(b_body, Bin::Xor, b, yes);
        let g1 = s.m.select(b_body, a, nb, yes);
        let _bal1 = s.op(b_body, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g1]);
        s.m.terminate(b_body, Term::CondBr(p, b_arm, b_merge));

        s.m.terminate(b_arm, Term::Br(b_merge));

        // Dominated by `b_body`, commutative `(b, !a)` form must also fold.
        let na = s.m.bin(b_merge, Bin::Xor, yes, a);
        let g2 = s.m.select(b_merge, b, na, yes);
        let _bal2 = s.op(b_merge, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g2]);
        s.m.terminate(b_merge, Term::Ret);
        s.m.terminate(b_exit, Term::Ret);

        s.flags |= flags::WAVE_OPS;
        assert_eq!(s.m.fold_dom_false_nand_ballots(), 2);

        let non_true_ballots = s.m.blocks.iter().flat_map(|blk| blk.body.iter()).filter(|&&id| {
            matches!(&s.m.insts[id as usize].op, Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.waveActiveBallot" && args[1] != yes)
        }).count();
        assert_eq!(non_true_ballots, 0, "expected both dominated NAND ballots to fold to true");

        let mut dxil = s.finish();

        let vp = Validator::default_path().expect("dxil.dll not found");
        let mut validator = Validator::load(Some(&vp)).expect("load dxil.dll");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll must validate shader after dom_false_nand_ballot fold");
    }

    #[test]
    fn dom_false_nand_ballot_skips_true_edge_multipred_and_unrelated() {
        let mut m = Module::default();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = m.new_block();
        let b_true = m.new_block();
        let b_false = m.new_block();
        let b_join = m.new_block();
        let yes = m.bool(true);
        let f_bal = {
            let fty = m.func_ty(four, vec![i32t, i1t]);
            m.ptr(fty);
            m.function("dx.op.waveActiveBallot", fty, Some(Attr::NoUnwind), false)
        };
        let op116 = m.i32(116);
        let a = m.bool(false);
        let b = m.bool(false);
        let c = m.bool(false);
        let both = m.bin(b0, Bin::And, a, b);
        m.terminate(b0, Term::CondBr(both, b_true, b_false));

        // True edge: `!(a && b)` does NOT hold.
        let nb_t = m.bin(b_true, Bin::Xor, b, yes);
        let g_t = m.select(b_true, a, nb_t, yes);
        let _bt = m.call(b_true, f_bal, vec![op116, g_t]);
        m.terminate(b_true, Term::Br(b_join));

        // False edge with unrelated `(a, c)`: must NOT fold.
        let nc = m.bin(b_false, Bin::Xor, c, yes);
        let g_f = m.select(b_false, a, nc, yes);
        let _bf = m.call(b_false, f_bal, vec![op116, g_f]);
        m.terminate(b_false, Term::Br(b_join));

        // Multi-predecessor join: must NOT fold.
        let nb_j = m.bin(b_join, Bin::Xor, b, yes);
        let g_j = m.select(b_join, a, nb_j, yes);
        let _bj = m.call(b_join, f_bal, vec![op116, g_j]);
        m.terminate(b_join, Term::Ret);

        assert_eq!(m.fold_dom_false_nand_ballots(), 0);
    }

    #[test]
    fn dom_false_nand_ballot_canonical_forms_loop_header_and_edges() {
        use super::super::shader::{flags, Shader};
        use crate::emit::validator::Validator;

        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let b0 = s.entry;
        let b_false_or = s.m.new_block();
        let b_loop = s.m.new_block();
        let b_latch = s.m.new_block();
        let b_true_and = s.m.new_block();
        let b_unsound = s.m.new_block();
        let b_exit = s.m.new_block();
        let i32t = s.t.i32;
        let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let lane = s.op(b0, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let yes = s.m.bool(true);
        let no = s.m.bool(false);
        let (k0, k1, k2, k3, k4, k5, k6, k7, k8) = (
            s.m.i32(0),
            s.m.i32(1),
            s.m.i32(2),
            s.m.i32(3),
            s.m.i32(4),
            s.m.i32(5),
            s.m.i32(6),
            s.m.i32(7),
            s.m.i32(8),
        );
        let p = s.m.cmp(b0, pred::NE, lane, k0);
        let a = s.m.cmp(b0, pred::EQ, lane, k1);
        let b = s.m.cmp(b0, pred::EQ, lane, k2);
        let c = s.m.cmp(b0, pred::EQ, lane, k3);
        let d = s.m.cmp(b0, pred::EQ, lane, k4);
        let e = s.m.cmp(b0, pred::EQ, lane, k5);
        let f = s.m.cmp(b0, pred::EQ, lane, k6);
        let g = s.m.cmp(b0, pred::EQ, lane, k7);
        let h = s.m.cmp(b0, pred::EQ, lane, k8);

        // False edge of `Or(And(a, b), Select(p, And(c, d), true))` proves `!(a&&b)` and `!(c&&d)`.
        // Also wrap `Select(p, true, And(e, f))` to verify symmetric arm.
        let ab = s.m.bin(b0, Bin::And, a, b);
        let cd = s.m.bin(b0, Bin::And, c, d);
        let ef = s.m.bin(b0, Bin::And, e, f);
        let sel_cd = s.m.select(b0, p, cd, yes);
        let sel_ef = s.m.select(b0, p, yes, ef);
        let or1 = s.m.bin(b0, Bin::Or, ab, sel_cd);
        let or2 = s.m.bin(b0, Bin::Or, or1, sel_ef);
        s.m.terminate(b0, Term::CondBr(or2, b_true_and, b_false_or));

        // Test all canonical NAND forms in `b_false_or`:
        let nb = s.m.bin(b_false_or, Bin::Xor, b, yes);
        let na = s.m.bin(b_false_or, Bin::Xor, yes, a);
        let nc = s.m.bin(b_false_or, Bin::Xor, c, yes);
        let nd = s.m.bin(b_false_or, Bin::Xor, d, yes);
        let ne = s.m.bin(b_false_or, Bin::Xor, e, yes);
        let nf = s.m.bin(b_false_or, Bin::Xor, f, yes);
        // 1. `Select(a, !b, true)`
        let f_sel = s.m.select(b_false_or, a, nb, yes);
        let _b1 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[f_sel]);
        // 2. `Or(!a, !b)`
        let f_or = s.m.bin(b_false_or, Bin::Or, na, nb);
        let _b2 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[f_or]);
        // 3. `Xor(And(c, d), true)`
        let f_xor1 = s.m.bin(b_false_or, Bin::Xor, cd, yes);
        let _b3 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[f_xor1]);
        // 4. `Xor(true, And(e, f))`
        let f_xor2 = s.m.bin(b_false_or, Bin::Xor, yes, ef);
        let _b4 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[f_xor2]);
        // 5. `Select(!c, true, !d)`
        let f_sel_neg = s.m.select(b_false_or, nc, yes, nd);
        let _b5 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[f_sel_neg]);
        // Non-NAND forms must NOT fold: `Or(!a, b)` and `Select(a, true, !b)`.
        let bad_or = s.m.bin(b_false_or, Bin::Or, na, b);
        let _keep1 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bad_or]);
        let bad_sel = s.m.select(b_false_or, a, yes, nb);
        let _keep2 = s.op(b_false_or, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bad_sel]);
        // Unsound false-edge guard: `Select(p, false, And(g, h))` into `b_unsound`,
        // while `gh` NAND is proven via true edge of `b_false_or` into `b_loop` (loop header!).
        let gh = s.m.bin(b_false_or, Bin::And, g, h);
        let nand_gh = s.m.bin(b_false_or, Bin::Xor, gh, yes);
        let sel_ef_nand = s.m.select(b_false_or, e, nf, yes);
        let or_gh_neg = s.m.bin(b_false_or, Bin::Or, ne, nf);
        let true_guard1 = s.m.bin(b_false_or, Bin::And, nand_gh, sel_ef_nand);
        let true_guard = s.m.bin(b_false_or, Bin::And, true_guard1, or_gh_neg);
        s.m.terminate(b_false_or, Term::CondBr(true_guard, b_loop, b_unsound));

        // Loop header `b_loop`: preds are `[b_false_or, b_latch]` where `b_false_or = idom[b_loop]`
        // and `b_loop` dominates `b_latch`. Must learn `!(g && h)` from `b_false_or`'s true edge!
        let ng = s.m.bin(b_loop, Bin::Xor, g, yes);
        let nh = s.m.bin(b_loop, Bin::Xor, h, yes);
        let loop_nand = s.m.bin(b_loop, Bin::Or, ng, nh);
        let _b6 = s.op(b_loop, "waveActiveBallot", Attr::NoUnwind, four, 116, &[loop_nand]);
        s.m.terminate(b_loop, Term::CondBr(p, b_latch, b_exit));

        s.m.terminate(b_latch, Term::Br(b_loop));

        // `b_unsound`: test `Select(p, false, And(g, h))` false edge — must NOT fold `!(g && h)`.
        let bad_guard = s.m.select(b_unsound, p, no, gh);
        s.m.terminate(b_unsound, Term::CondBr(bad_guard, b_exit, b_true_and));

        // `b_true_and` is a multi-pred join (`b0` true edge + `b_unsound` false edge):
        // must NOT learn `!(g && h)` from either predecessor!
        let g_join = s.m.select(b_true_and, g, nh, yes);
        let _keep3 = s.op(b_true_and, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g_join]);
        s.m.terminate(b_true_and, Term::Br(b_exit));
        s.m.terminate(b_exit, Term::Ret);

        s.flags |= flags::WAVE_OPS;
        assert_eq!(s.m.fold_dom_false_nand_ballots(), 6);
        let mut non_true = 0usize;
        for blk in &s.m.blocks {
            for &id in &blk.body {
                if let Op::Call(f_idx, args) = &s.m.insts[id as usize].op
                    && s.m.funcs[*f_idx as usize].name == "dx.op.waveActiveBallot"
                    && args[1] != yes
                {
                    non_true += 1;
                }
            }
        }
        let _ = (_b1, _b2, _b3, _b4, _b5, _b6, _keep1, _keep2, _keep3);
        assert_eq!(non_true, 3, "only the 2 non-NAND forms and unsound/join ballot should remain");

        // Run full `Shader::finish()` (pre-finalize fold + ADCE) and verify `dxil.dll`.
        let mut s2 = Shader::new(false);
        s2.threads = Some([32, 1, 1]);
        s2.wave_size = Some(32);
        let e0 = s2.entry;
        let eb = s2.m.new_block();
        let ex = s2.m.new_block();
        let i32t2 = s2.t.i32;
        let four2 = s2.m.named_struct("dx.types.fouri32", vec![i32t2; 4]);
        let l2 = s2.op(e0, "waveGetLaneIndex", Attr::ReadOnly, i32t2, 111, &[]);
        let y2 = s2.m.bool(true);
        let (k1_2, k2_2) = (s2.m.i32(1), s2.m.i32(2));
        let a2 = s2.m.cmp(e0, pred::EQ, l2, k1_2);
        let b2 = s2.m.cmp(e0, pred::EQ, l2, k2_2);
        let both2 = s2.m.bin(e0, Bin::And, a2, b2);
        s2.m.terminate(e0, Term::CondBr(both2, ex, eb));
        let nb2 = s2.m.bin(eb, Bin::Xor, b2, y2);
        let g2 = s2.m.select(eb, a2, nb2, y2);
        let bal2 = s2.op(eb, "waveActiveBallot", Attr::NoUnwind, four2, 116, &[g2]);
        let w2 = s2.m.extract(eb, bal2, 0);
        let ptr2 = s2.m.global("out", i32t2, 3);
        s2.m.store(eb, ptr2, w2);
        s2.m.terminate(eb, Term::Br(ex));
        s2.m.terminate(ex, Term::Ret);
        s2.flags |= flags::WAVE_OPS;
        let mut dxil = s2.finish();
        let vp = Validator::default_path().expect("dxil.dll not found");
        let mut validator = Validator::load(Some(&vp)).expect("load dxil.dll");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll must validate shader after pre-finalize NAND ballot fold");
        if let Some(ir) = crate::emit::dxc_opt::disassemble_dxil(&dxil) {
            assert!(
                ir.contains("@dx.op.waveActiveBallot(i32 116, i1 true)"),
                "expected folded waveActiveBallot(116, true) in final DXIL:\n{ir}"
            );
            assert!(
                !ir.contains("select i1") && !ir.contains("xor i1"),
                "expected rust_dxil_finalize to prune dead NAND guard ops in final DXIL:\n{ir}"
            );
        }
    }

    #[test]
    fn dom_false_nand_ballot_skips_unsound_select_false_arm_and_negated_nand() {
        let mut m = Module::default();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = m.new_block();
        let b_f = m.new_block();
        let b_t = m.new_block();
        let yes = m.bool(true);
        let no = m.bool(false);
        let f_bal = {
            let fty = m.func_ty(four, vec![i32t, i1t]);
            m.function("dx.op.waveActiveBallot", fty, Some(Attr::NoUnwind), false)
        };
        let op116 = m.i32(116);
        let flag_ptr = m.global("flag", i32t, 3);
        let x = m.load(b0, flag_ptr);
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let p = m.cmp(b0, pred::NE, x, k0);
        let a = m.cmp(b0, pred::EQ, x, k1);
        let b = m.cmp(b0, pred::EQ, x, k2);
        let ab = m.bin(b0, Bin::And, a, b);
        // `Select(p, false, a && b)` false edge does NOT prove `!(a && b)`.
        let guard = m.select(b0, p, no, ab);
        assert!(matches!(guard, V::Inst(id) if matches!(m.insts[id as usize].op, Op::Select(..))));
        m.terminate(b0, Term::CondBr(guard, b_t, b_f));

        let g_unsound = m.bin(b_f, Bin::Xor, ab, yes);
        let _bu = m.call(b_f, f_bal, vec![op116, g_unsound]);
        m.terminate(b_f, Term::Ret);
        m.terminate(b_t, Term::Ret);
        assert_eq!(m.fold_dom_false_nand_ballots(), 0);

        // True edge of `Xor(Or(!a, !b), true)` means `a && b`, NOT `!(a && b)`.
        let mut m2 = Module::default();
        let i1t = m2.int(1);
        let i32t = m2.int(32);
        let four = m2.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let e0 = m2.new_block();
        let bt = m2.new_block();
        let bf = m2.new_block();
        let y2 = m2.bool(true);
        let f_bal2 = {
            let fty = m2.func_ty(four, vec![i32t, i1t]);
            m2.function("dx.op.waveActiveBallot", fty, Some(Attr::NoUnwind), false)
        };
        let op116_2 = m2.i32(116);
        let a2 = m2.bool(false);
        let b2 = m2.bool(false);
        let na2 = m2.bin(e0, Bin::Xor, a2, y2);
        let nb2 = m2.bin(e0, Bin::Xor, b2, y2);
        let nand2 = m2.bin(e0, Bin::Or, na2, nb2);
        let not_nand2 = m2.bin(e0, Bin::Xor, nand2, y2);
        m2.terminate(e0, Term::CondBr(not_nand2, bt, bf));
        let _bal_t = m2.call(bt, f_bal2, vec![op116_2, nand2]);
        m2.terminate(bt, Term::Ret);
        m2.terminate(bf, Term::Ret);
        assert_eq!(m2.fold_dom_false_nand_ballots(), 0);
    }

    #[test]
    fn wave32_cs_skips_both_ballot_words_and_folds_high_extract() {
        use super::super::shader::Shader;

        struct WaveGuard(Option<bool>);
        impl Drop for WaveGuard {
            fn drop(&mut self) {
                crate::emit::lower::TEST_HOST_WAVE32.set(self.0);
            }
        }
        let _w = WaveGuard(crate::emit::lower::TEST_HOST_WAVE32.replace(Some(false)));
        let build = |pixel: bool, wave_size: Option<u32>, read_words: &[u32]| {
            let mut s = Shader::new(pixel);
            if !pixel {
                s.threads = Some([64, 1, 1]);
            }
            s.wave_size = wave_size;
            let b = s.entry;
            let i32t = s.t.i32;
            let ptr = s.m.global("out", i32t, 3);
            let four = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let index = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let k3 = s.m.i32(3);
            let cond = s.m.cmp(b, pred::NE, index, k3);
            let ballot = s.op(b, "waveActiveBallot", Attr::NoUnwind, four, 116, &[cond]);
            for &w in read_words {
                let word = s.m.extract(b, ballot, w);
                let val = if w == 0 {
                    s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[word])
                } else {
                    word
                };
                s.m.store(b, ptr, val);
            }
            s.m.terminate(b, Term::Ret);
            (s, b, ballot)
        };
        let words_of = |m: &Module, b: usize, ballot: V| -> Vec<u32> {
            let mut out: Vec<u32> = m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match m.insts[i as usize].op {
                    Op::Extract(of, w) if of == ballot => Some(w),
                    _ => None,
                })
                .collect();
            out.sort_unstable();
            out
        };

        // Wave32 CS on Wave64 host (with both `ctx.wave_size` and `m.wave_size` set).
        {
            let (mut s, b, ballot) = build(false, Some(32), &[0]);
            let ctx = opt::OptContext {
                is_compute: true,
                wave_size: Some(32),
                host_wave: 64,
                ..Default::default()
            };
            s.m.set_wave_size(Some(32));
            s.m.optimise_with(opt::FOLD | opt::DEAD, &ctx);
            assert!(s.m.verify().is_ok());
            assert_eq!(words_of(&s.m, b, ballot), [0]);
        }
        // Wave32 CS skipped via `ctx.wave_size == Some(32)` even if `m.wave_size` is unset.
        {
            let (mut s, b, ballot) = build(false, Some(32), &[0]);
            let ctx = opt::OptContext {
                is_compute: true,
                wave_size: Some(32),
                host_wave: 64,
                ..Default::default()
            };
            s.m.optimise_with(opt::FOLD | opt::DEAD, &ctx);
            assert!(s.m.verify().is_ok());
            assert_eq!(words_of(&s.m, b, ballot), [0]);
        }
        // Wave32 CS folds explicit `Extract(ballot, 1)` and `Extract(ballot, 2)` to 0.
        {
            let (mut s, b, ballot) = build(false, Some(32), &[1, 2]);
            let ctx = opt::OptContext {
                is_compute: true,
                wave_size: Some(32),
                host_wave: 64,
                ..Default::default()
            };
            s.m.set_wave_size(Some(32));
            s.m.optimise_with(opt::FOLD | opt::DEAD, &ctx);
            assert!(s.m.verify().is_ok());
            assert!(words_of(&s.m, b, ballot).is_empty());
            let stores: Vec<Option<i64>> = s.m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match s.m.insts[i as usize].op {
                    Op::Store(_, v) => Some(s.m.int_value(v)),
                    _ => None,
                })
                .collect();
            assert_eq!(stores, vec![Some(0), Some(0)]);
        }
        // Wave64 PS still gets `look_at_both_ballot_words` rewrite (`[0, 1]`).
        {
            let (mut s, b, ballot) = build(true, None, &[0]);
            let ctx = opt::OptContext {
                pixel_stage: true,
                wave_size: None,
                host_wave: 64,
                ..Default::default()
            };
            s.m.set_pixel(true);
            s.m.optimise_with(opt::FOLD | opt::DEAD, &ctx);
            assert!(s.m.verify().is_ok());
            assert_eq!(words_of(&s.m, b, ballot), [0, 1]);
        }
        // Wave64 CS keeps `Extract(ballot, 1)` and folds `Extract(ballot, 2)` to 0.
        {
            let (mut s, b, ballot) = build(false, Some(64), &[1, 2]);
            let ctx = opt::OptContext {
                is_compute: true,
                wave_size: Some(64),
                host_wave: 64,
                ..Default::default()
            };
            s.m.set_wave_size(Some(64));
            s.m.optimise_with(opt::FOLD | opt::DEAD, &ctx);
            assert!(s.m.verify().is_ok());
            assert_eq!(words_of(&s.m, b, ballot), [1]);
        }
    }

    #[test]
    fn may_be_non_finite_propagates_and_stops_at_clamps() {
        let mut m = Module::default();
        let b = m.new_block();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let f32t = m.float();
        let ptr = m.global("x", f32t, 3);
        let input = m.load(b, ptr);
        let other = m.load(b, ptr);
        let one = m.f32(1.0_f32.to_bits());
        let zero = m.f32(0.0_f32.to_bits());
        let eps = m.f32(1.0e-4_f32.to_bits());
        let hi80 = m.f32(80.0_f32.to_bits());
        let hi90 = m.f32(90.0_f32.to_bits());
        let hi100 = m.f32(100.0_f32.to_bits());
        let unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let binary_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let tertiary_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let sat_fn = m.function("dx.op.saturate.f32", unary_ty, Some(Attr::ReadNone), false);
        let binary = m.function("dx.op.binary.f32", binary_ty, Some(Attr::ReadNone), false);
        let tertiary = m.function("dx.op.tertiary.f32", tertiary_ty, Some(Attr::ReadNone), false);
        let (k7, k21, k23, k24, k25, k35, k36, k46) = (
            m.i32(7),
            m.i32(21),
            m.i32(23),
            m.i32(24),
            m.i32(25),
            m.i32(35),
            m.i32(36),
            m.i32(46),
        );

        let inv = m.bin(b, Bin::SDiv, one, input);
        let add_nf = m.bin(b, Bin::Add, inv, other);
        let sub_nf = m.bin(b, Bin::Sub, other, inv);
        let mul_nf = m.bin(b, Bin::Mul, inv, other);
        let fmad_nf = m.call(b, tertiary, vec![k46, other, other, inv]);
        let sqrt_nf = m.call(b, unary, vec![k24, inv]);
        assert!(m.may_be_non_finite(add_nf, 3));
        assert!(m.may_be_non_finite(sub_nf, 3));
        assert!(m.may_be_non_finite(mul_nf, 3));
        assert!(m.may_be_non_finite(fmad_nf, 3));
        assert!(m.may_be_non_finite(sqrt_nf, 3));

        // 32-bit bit-ops propagate unless `And` clears an exponent bit.
        let bits = m.cast(b, Cast::Bitcast, inv, i32t);
        let abs_mask = m.i32(0x7FFF_FFFF);
        let sign_mask = m.i32(0x8000_0000);
        let fin_mask = m.i32(0x7F7F_FFFF);
        let and_keep = m.bin(b, Bin::And, bits, abs_mask);
        let or_sign = m.bin(b, Bin::Or, bits, sign_mask);
        let xor_sign = m.bin(b, Bin::Xor, bits, sign_mask);
        let and_clear = m.bin(b, Bin::And, bits, fin_mask);
        assert!(m.may_be_non_finite(and_keep, 3));
        assert!(m.may_be_non_finite(or_sign, 3));
        assert!(m.may_be_non_finite(xor_sign, 3));
        assert!(!m.may_be_non_finite(and_clear, 3));
        let flag = m.bool(true);
        let i1_and = m.bin(b, Bin::And, flag, flag);
        assert_eq!(m.type_of(i1_and), i1t);
        assert!(!m.may_be_non_finite(i1_and, 3));

        // Clamped/bounded ops stop propagation cleanly.
        let sat = m.call(b, sat_fn, vec![k7, inv]);
        let max_inv_pos = m.call(b, binary, vec![k35, inv, eps]);
        let max_inp_pos = m.call(b, binary, vec![k35, input, eps]);
        let max_inv_zero = m.call(b, binary, vec![k35, inv, zero]);
        let clamp_nonneg = m.call(b, binary, vec![k36, max_inv_zero, hi100]);
        let rcp_safe = m.bin(b, Bin::SDiv, one, max_inv_pos);
        let rcp_zero = m.bin(b, Bin::SDiv, one, max_inv_zero);
        let rsqrt_safe = m.call(b, unary, vec![k25, max_inv_pos]);
        let sqrt_safe = m.call(b, unary, vec![k24, max_inp_pos]);
        let sqrt_clamp = m.call(b, unary, vec![k24, clamp_nonneg]);
        let min_80 = m.call(b, binary, vec![k36, inv, hi80]);
        let min_90 = m.call(b, binary, vec![k36, inv, hi90]);
        let exp_safe = m.call(b, unary, vec![k21, min_80]);
        let exp_unsafe = m.call(b, unary, vec![k21, min_90]);
        let log_safe = m.call(b, unary, vec![k23, max_inp_pos]);
        let log_inv = m.call(b, unary, vec![k23, max_inv_pos]);
        let log_sat = m.call(b, unary, vec![k23, sat]);
        assert!(!m.may_be_non_finite(sat, 3));
        assert!(!m.may_be_non_finite(rcp_safe, 3));
        assert!(m.may_be_non_finite(rcp_zero, 3));
        assert!(!m.may_be_non_finite(rsqrt_safe, 3));
        assert!(!m.may_be_non_finite(sqrt_safe, 3));
        assert!(!m.may_be_non_finite(sqrt_clamp, 3));
        assert!(!m.may_be_non_finite(exp_safe, 3));
        assert!(m.may_be_non_finite(exp_unsafe, 3));
        assert!(!m.may_be_non_finite(log_safe, 3));
        assert!(m.may_be_non_finite(log_inv, 3));
        assert!(m.may_be_non_finite(log_sat, 3));
        m.terminate(b, Term::Ret);
    }

    #[test]
    fn strict_fp_insts_seeds_surviving_legacy_mul_guards_without_poisoning_inputs() {
        let mut m = Module::default();
        let b = m.new_block();
        let f32t = m.float();
        let ptr = m.global("x", f32t, 3);
        let a_in = m.load(b, ptr);
        let b_in = m.load(b, ptr);
        let producer = m.bin(b, Bin::Add, a_in, b_in);
        let zero = m.f32(0);

        let mul1 = m.bin(b, Bin::Mul, producer, b_in);
        let c_a = m.cmp(b, pred::OEQ, producer, zero);
        let c_b = m.cmp(b, pred::OEQ, b_in, zero);
        let c_or = m.bin(b, Bin::Or, c_a, c_b);
        let sel1 = m.select(b, c_or, zero, mul1);
        m.mark_legacy_mul_guard(sel1);

        let mul_unmarked = m.bin(b, Bin::Mul, producer, b_in);
        m.terminate(b, Term::Ret);

        let strict = m.strict_fp_insts();
        let id = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => panic!("expected inst"),
        };
        assert!(strict[id(sel1)], "surviving guard Select must be strict");
        assert!(strict[id(mul1)], "surviving guard Mul must be strict");
        assert!(strict[id(c_or)], "surviving guard Or must be strict");
        assert!(strict[id(c_a)] && strict[id(c_b)], "surviving guard Cmps must be strict");
        assert!(!strict[id(producer)], "unrelated producer ALU must stay non-strict");
        assert!(!strict[id(mul_unmarked)], "unrelated Mul must stay non-strict");
    }
}
