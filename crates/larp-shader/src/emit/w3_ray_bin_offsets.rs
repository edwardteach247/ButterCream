//! Pure-Rust SM 6.6 `cs_6_6` synthesis of `2809db6c31de483d` (`CS_GenerateRayBinOffsets`),
//! replacing the title's per-bin atomic contention loop (and `Rule::LanePairs` fallback) with a
//! 5-phase group-summed batch emitter (`119-tempo` `fb9c72b` algorithm, `0.40 -> 0.04 ms` 10x win;
//! ZERO `.hlsl`, ZERO `.dxil`, ZERO `dxc.exe`, ZERO SM6 `isfinite()`).
//!
//! ## Contract & Native ABI
//! - `b0, space0` (`ud[2]`, `8` dwords):
//!   - dword `5` (`ud[1].y`): `RootType::Table` byte offset into `t252, space1` (`SLOT_TABLES`).
//!   - dword `6` (`ud[1].z`): `RootType::Other(USER_GROUP_BASE)` (first thread-group X offset).
//! - Table entries read via `t252, space1` (unpacked cleanly for both `LARP_PACKED_T252=1` with
//!   zero `t253` dependency and `!packed_t252` with `t253, space1` `SLOT_SHIFTS`, plus dynamic
//!   `view_heap_limit()` / `heap_view_slot()` clamping inside `Shader::heap_handle`):
//!   - `0`: SRV `Buffer<float4>` ray counts (`tile * 8 + bin`, `.x` reinterpreted as `u32`).
//!   - `1`: UAV `RWBuffer<float4>` batch records (`(ray & 0x07FF_FFFF) | (last_size << 27)`).
//!   - `2`: UAV `RWByteAddressBuffer` global batch counter (handles `BYTES_IN_HEAP` + off-16 shift).
//!   - `3`: UAV `RWBuffer<float4>` per-bin start offsets within each tile (`tile * 8 + bin`).
//!   - `4`: SRV CBV (`grid.xy` @ `+144`, `rays_per_tile` @ `+500`; handles `CONSTANTS_IN_HEAP`).
//! - `[numthreads(64, 1, 1)]`, no fixed `WaveSize` (`TEAM = 4`, `UNROLL = 16`, `CHUNK = 64`
//!   divides both Wave32 and Wave64 cleanly).
//! - Exact LDS: `g_cell_batches[512] + g_cell_head[512] + g_sum[64] + g_first[513] + g_head[512]
//!   + g_next` = `2,114` dwords (`8,456` bytes).
//! - All three `dx.op.barrier(80, 9)` calls sit in unconditional uniform control flow, and the
//!   `total == 0` early return executes strictly after the third barrier.
//!
//! ## Lane E Wiring (`emit/mod.rs`)
//! - Declare `pub mod w3_ray_bin_offsets;` in `crates/larp-shader/src/emit/mod.rs`.
//! - Right after `rect_vs::try_emit(&c, &native)` in `emit::translate`:
//!   `if let Some(shader) = w3_ray_bin_offsets::try_emit(&c, &native) { return Ok(shader); }`
//! - Add `"emit/w3_ray_bin_offsets.rs"` to `build.rs::SCOPED_SOURCES` and its tag-47 gate
//!   `("emit/w3_ray_bin_offsets.rs", super::w3_ray_bin_offsets::is_cs_ray_bin_offsets(h))` in
//!   `emit/by_hash.rs::scoped_gates_eval`.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::{
    SLOT_SHIFTS, SLOT_STRIDES_COUNT, SLOT_TABLES, Shader, TABLE_SLOT_MASK, USER_GROUP_BASE,
    flags, heap_view_slot,
};
use super::{HostShader, StoreProvenance, UserData};
use crate::dxbc::Container;
use crate::native::{HwStage, NativeProgram, RootType};

/// Container hash of `CS_GenerateRayBinOffsets` replaced by [`emit_cs`].
pub const CS_RAY_BIN_OFFSETS_HASH: u64 = 0x2809_db6c_31de_483d;

const BINS: u32 = 8;
const CELLS: u32 = 64 * BINS;
const TEAM: u32 = 4;
const UNROLL: u32 = 16;
const CHUNK: u32 = TEAM * UNROLL;
const TEAMS: u32 = 64 / TEAM;

const RAY_MASK: u32 = 0x07FF_FFFF;
const COUNT_MASK: u32 = !RAY_MASK;
const ONE_CELL: u32 = 1 << 20;
const BATCH_MASK: u32 = ONE_CELL - 1;
const IN_HEAP_UNIT_MASK: u32 = 0x07FF_FFFF;

const BARRIER_SYNC_TGSM: u32 = 9; // BARRIER_SYNC (1) | BARRIER_TGSM (8)

// Flat `[2114 x i32]` addrspace(3) LDS layout (8,456 bytes).
const LDS_CELL_BATCHES: u32 = 0; // [512]
const LDS_CELL_HEAD: u32 = LDS_CELL_BATCHES + CELLS; // [512]
const LDS_SUM: u32 = LDS_CELL_HEAD + CELLS; // [64]
const LDS_FIRST: u32 = LDS_SUM + 64; // [513]
const LDS_HEAD: u32 = LDS_FIRST + CELLS + 1; // [512]
const LDS_NEXT: u32 = LDS_HEAD + CELLS; // [1]
const LDS_DWORDS: u32 = LDS_NEXT + 1; // 2114 dwords

/// Returns whether `hash` is `CS_GenerateRayBinOffsets` (`2809db6c31de483d`).
#[inline]
pub fn is_cs_ray_bin_offsets(hash: u64) -> bool {
    hash == CS_RAY_BIN_OFFSETS_HASH
}

/// Emits the pure-Rust SM 6.6 `cs_6_6` replacement for `2809db6c31de483d` when its native
/// layout matches `RootType::Table` at user-data dword `5` (and `USER_GROUP_BASE` at dword `6`).
pub fn try_emit(c: &Container, native: &NativeProgram) -> Option<HostShader> {
    if !is_cs_ray_bin_offsets(super::by_hash::hash(c)) || native.stage != HwStage::Cs {
        return None;
    }
    let table_slot = native
        .layout
        .iter()
        .find(|p| p.root == RootType::Table && p.user_data == 5)
        .map(|p| p.slot)?;
    Some(emit_cs(table_slot, super::packed_t252_enabled()))
}

fn lds_addr(s: &mut Shader, b: usize, lds: V, base: u32, idx: V) -> V {
    let off = if base == 0 {
        idx
    } else {
        let base_v = s.m.i32(base);
        s.m.bin(b, Bin::Add, base_v, idx)
    };
    s.m.element(b, lds, off)
}

fn lds_store(s: &mut Shader, b: usize, lds: V, base: u32, idx: V, val: V) {
    let ptr = lds_addr(s, b, lds, base, idx);
    s.m.store(b, ptr, val);
}

fn lds_load(s: &mut Shader, b: usize, lds: V, base: u32, idx: V) -> V {
    let ptr = lds_addr(s, b, lds, base, idx);
    s.m.load(b, ptr)
}

fn raw_load_u32(
    s: &mut Shader,
    b: usize,
    h: V,
    res_i32: super::bitcode::Ty,
    byte_off: V,
    i32_undef: V,
    mask1: V,
    align4: V,
) -> V {
    let res = s.op(
        b,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[h, byte_off, i32_undef, mask1, align4],
    );
    s.m.extract(b, res, 0)
}

fn store_f4_splat(
    s: &mut Shader,
    b: usize,
    h: V,
    elem_idx: V,
    val_i32: V,
    i32_undef: V,
    mask15: V,
) {
    let f = s.m.cast(b, Cast::Bitcast, val_i32, s.t.f32);
    let void_t = s.t.void;
    s.op(
        b,
        "bufferStore.f32",
        Attr::NoUnwind,
        void_t,
        69,
        &[h, elem_idx, i32_undef, f, f, f, f, mask15],
    );
}

fn umin_u32(s: &mut Shader, b: usize, a: V, c: V) -> V {
    let i32t = s.t.i32;
    s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[a, c])
}

/// Emits the pure-Rust SM 6.6 `cs_6_6` ray-bin-offset batch emitter for `table_slot`.
///
/// When `packed_t252` is `true`, non-heap table words unpack `(shift >> 2)` from bits `28..29`
/// and heap slots from `TABLE_SLOT_MASK` with zero `t253` (`SLOT_SHIFTS`) root SRV.
/// When `packed_t252` is `false`, `counter` reads its sub-16-byte raw-view shift from `t253`.
pub fn emit_cs(table_slot: u8, packed_t252: bool) -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.wave_size = None;
    s.user_data = 8;
    s.lds_dwords = LDS_DWORDS;
    s.flags |= flags::RAW_BUFFERS | flags::RESOURCE_HEAP | flags::WAVE_OPS;

    let lds = s.lds();
    let e = s.entry;
    let i32t = s.t.i32;
    let i1t = s.t.i1;
    let void_t = s.t.void;
    let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

    let zero_i = s.m.i32(0);
    let one_i = s.m.i32(1);
    let two_i = s.m.i32(2);
    let three_i = s.m.i32(3);
    let four_i = s.m.i32(4);
    let five_i = s.m.i32(5);
    let six_i = s.m.i32(6);
    let k12 = s.m.i32(12);
    let k15 = s.m.i32(15);
    let k20 = s.m.i32(20);
    let k26 = s.m.i32(26);
    let k27 = s.m.i32(27);
    let k31 = s.m.i32(31);
    let one_cell_v = s.m.i32(ONE_CELL);
    let batch_mask_v = s.m.i32(BATCH_MASK);
    let ray_mask_v = s.m.i32(RAY_MASK);
    let count_mask_v = s.m.i32(COUNT_MASK);
    let in_heap_mask_v = s.m.i32(IN_HEAP_UNIT_MASK);
    let barrier_mode = s.m.i32(BARRIER_SYNC_TGSM);
    let i32_undef = s.m.undef(i32t);
    let mask1 = s.m.i8(1);
    let mask3 = s.m.i8(3);
    let mask15 = s.m.i8(15);
    let heap_view_i = s.m.i32(heap_view_slot());
    let slot_mask_v = s.m.i32(TABLE_SLOT_MASK);

    // b0[1] = (ud4, table_off @ dword 5, first_group @ dword 6, ud7)
    let ud_h = s.user_data_handle();
    let ud1 = s.op(
        e,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[ud_h, one_i],
    );
    let table_off = s.m.extract(e, ud1, 1);
    let first_group = s.m.extract(e, ud1, 2);
    let table_dword = s.m.bin(e, Bin::LShr, table_off, five_i);

    let t252_h = s.root_srv_handle(SLOT_TABLES);
    let table_entry = |s: &mut Shader, idx: u32| -> V {
        let ent = if idx == 0 {
            table_dword
        } else {
            let k = s.m.i32(idx);
            s.m.bin(e, Bin::Add, table_dword, k)
        };
        let byte = s.m.bin(e, Bin::Shl, ent, two_i);
        raw_load_u32(s, e, t252_h, res_i32, byte, i32_undef, mask1, four_i)
    };
    let e0 = table_entry(&mut s, 0); // SRV counts (Buffer<float4>)
    let e1 = table_entry(&mut s, 1); // UAV records (RWBuffer<float4>)
    let e2 = table_entry(&mut s, 2); // UAV counter (RWByteAddressBuffer)
    let e3 = table_entry(&mut s, 3); // UAV starts (RWBuffer<float4>)
    let e4 = table_entry(&mut s, 4); // SRV CB (ByteAddressBuffer)

    let raw_slot_of = |s: &mut Shader, entry: V| -> V {
        if packed_t252 {
            s.m.bin(e, Bin::And, entry, slot_mask_v)
        } else {
            entry
        }
    };

    let counts_slot = raw_slot_of(&mut s, e0);
    let records_slot = raw_slot_of(&mut s, e1);
    let starts_slot = raw_slot_of(&mut s, e3);
    let counts_h = s.heap_handle(e, counts_slot, false, false, (10, 0x409));
    let records_h = s.heap_handle(e, records_slot, false, false, (10 | 0x1000, 0x409));
    let starts_h = s.heap_handle(e, starts_slot, false, false, (10 | 0x1000, 0x409));

    // Counter (entry 2): supports both BYTES_IN_HEAP (incl. off-16 BYTES_PLACE) and non-heap shift.
    let ctr_in_heap = s.m.cmp(e, pred::SLT, e2, zero_i);
    let ctr_raw_slot = raw_slot_of(&mut s, e2);
    let ctr_slot = s.m.select(e, ctr_in_heap, heap_view_i, ctr_raw_slot);
    let counter_h = s.heap_handle(e, ctr_slot, false, false, (11 | 0x1000, 0));
    let ctr_units = s.m.bin(e, Bin::And, e2, in_heap_mask_v);
    let ctr_heap_off = s.m.bin(e, Bin::Shl, ctr_units, four_i);
    let ctr_high = s.m.bin(e, Bin::LShr, e2, k26);
    let ctr_place = s.m.bin(e, Bin::And, ctr_high, k12);
    let ctr_heap_byte = s.m.bin(e, Bin::Or, ctr_heap_off, ctr_place);
    let ctr_shift = if packed_t252 {
        ctr_place
    } else {
        let t253_h = s.root_srv_handle(SLOT_SHIFTS);
        let max_slot = s.m.i32(SLOT_STRIDES_COUNT - 1);
        let clamped = umin_u32(&mut s, e, ctr_raw_slot, max_slot);
        let shift_byte = s.m.bin(e, Bin::Shl, clamped, two_i);
        raw_load_u32(&mut s, e, t253_h, res_i32, shift_byte, i32_undef, mask1, four_i)
    };
    let counter_byte = s.m.select(e, ctr_in_heap, ctr_heap_byte, ctr_shift);

    // CB (entry 4): supports CONSTANTS_IN_HEAP.
    let cb_in_heap = s.m.cmp(e, pred::SLT, e4, zero_i);
    let cb_raw_slot = raw_slot_of(&mut s, e4);
    let cb_slot = s.m.select(e, cb_in_heap, heap_view_i, cb_raw_slot);
    let cb_h = s.heap_handle(e, cb_slot, false, false, (11, 0));
    let cb_units = s.m.bin(e, Bin::And, e4, in_heap_mask_v);
    let cb_heap_base = s.m.bin(e, Bin::Shl, cb_units, four_i);
    let cb_base = s.m.select(e, cb_in_heap, cb_heap_base, zero_i);

    let grid_off = {
        let k144 = s.m.i32(144);
        s.m.bin(e, Bin::Add, cb_base, k144)
    };
    let grid_res = s.op(
        e,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[cb_h, grid_off, i32_undef, mask3, four_i],
    );
    let grid_x = s.m.extract(e, grid_res, 0);
    let grid_y = s.m.extract(e, grid_res, 1);
    let grid_area = s.m.bin(e, Bin::Mul, grid_x, grid_y);

    let rpt_off = {
        let k500 = s.m.i32(500);
        s.m.bin(e, Bin::Add, cb_base, k500)
    };
    let rays_per_tile = raw_load_u32(&mut s, e, cb_h, res_i32, rpt_off, i32_undef, mask1, four_i);

    let group_x = s.op(e, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero_i]);
    let lane = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let global_group = s.m.bin(e, Bin::Add, group_x, first_group);
    let group_tile = s.m.bin(e, Bin::Shl, global_group, six_i);
    let tile = s.m.bin(e, Bin::Add, group_tile, lane);
    let in_grid = s.m.cmp(e, pred::IULT, tile, grid_area);

    // -----------------------------------------------------------------------
    // Phase 1: load 8 counts (issued back-to-back), exclusive prefix -> starts,
    // pack g_cell_batches / g_cell_head ordered by (bin, lane), barrier(80, 9).
    // -----------------------------------------------------------------------
    let b_p1_load = s.m.new_block();
    let b_p1_merge = s.m.new_block();
    s.m.terminate(e, Term::CondBr(in_grid, b_p1_load, b_p1_merge));

    let tile_x8 = s.m.bin(b_p1_load, Bin::Shl, tile, three_i);
    let mut n_loaded = [zero_i; BINS as usize];
    for (bin, slot) in n_loaded.iter_mut().enumerate() {
        let idx = if bin == 0 {
            tile_x8
        } else {
            let k = s.m.i32(bin as u32);
            s.m.bin(b_p1_load, Bin::Add, tile_x8, k)
        };
        let loaded = s.op(
            b_p1_load,
            "bufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            68,
            &[counts_h, idx, i32_undef],
        );
        let fx = s.m.extract(b_p1_load, loaded, 0);
        *slot = s.m.cast(b_p1_load, Cast::Bitcast, fx, i32t);
    }
    let mut start_loaded = [zero_i; BINS as usize];
    for c in 1..BINS as usize {
        start_loaded[c] = s.m.bin(b_p1_load, Bin::Add, start_loaded[c - 1], n_loaded[c - 1]);
    }
    for (d, &st) in start_loaded.iter().enumerate() {
        let idx = if d == 0 {
            tile_x8
        } else {
            let k = s.m.i32(d as u32);
            s.m.bin(b_p1_load, Bin::Add, tile_x8, k)
        };
        store_f4_splat(&mut s, b_p1_load, starts_h, idx, st, i32_undef, mask15);
    }
    s.m.terminate(b_p1_load, Term::Br(b_p1_merge));

    let mut n_val = [zero_i; BINS as usize];
    let mut start_val = [zero_i; BINS as usize];
    for i in 0..BINS as usize {
        let np = s.m.phi(b_p1_merge, i32t);
        s.m.set_phi(np, vec![(n_loaded[i], b_p1_load), (zero_i, e)]);
        n_val[i] = np;
    }
    for i in 1..BINS as usize {
        let sp = s.m.phi(b_p1_merge, i32t);
        s.m.set_phi(sp, vec![(start_loaded[i], b_p1_load), (zero_i, e)]);
        start_val[i] = sp;
    }

    let tile_rays = s.m.bin(b_p1_merge, Bin::Mul, tile, rays_per_tile);
    let tile_base = s.m.bin(b_p1_merge, Bin::Shl, tile_rays, k15);
    for bin in 0..BINS as usize {
        let cell_idx = if bin == 0 {
            lane
        } else {
            let k = s.m.i32((bin as u32) * 64);
            s.m.bin(b_p1_merge, Bin::Add, lane, k)
        };
        let n_plus_31 = s.m.bin(b_p1_merge, Bin::Add, n_val[bin], k31);
        let batches = s.m.bin(b_p1_merge, Bin::LShr, n_plus_31, five_i);
        let head_raw = s.m.bin(b_p1_merge, Bin::Add, tile_base, start_val[bin]);
        let head_lo = s.m.bin(b_p1_merge, Bin::And, head_raw, ray_mask_v);
        let head_hi = s.m.bin(b_p1_merge, Bin::Shl, n_val[bin], k27);
        let packed_head = s.m.bin(b_p1_merge, Bin::Or, head_lo, head_hi);
        lds_store(&mut s, b_p1_merge, lds, LDS_CELL_BATCHES, cell_idx, batches);
        lds_store(&mut s, b_p1_merge, lds, LDS_CELL_HEAD, cell_idx, packed_head);
    }
    s.op(b_p1_merge, "barrier", Attr::NoDuplicate, void_t, 80, &[barrier_mode]);

    // -----------------------------------------------------------------------
    // Phase 2: 8-cell sum packing `(nonempty << 20) | batches` -> 64-step scan.
    // -----------------------------------------------------------------------
    let lane_x8 = s.m.bin(b_p1_merge, Bin::Shl, lane, three_i);
    let mut batches_arr = [zero_i; 8];
    let mut head_arr = [zero_i; 8];
    let mut before_arr = [zero_i; 8];
    let mut sum = zero_i;
    for i in 0..8usize {
        let cell_idx = if i == 0 {
            lane_x8
        } else {
            let k = s.m.i32(i as u32);
            s.m.bin(b_p1_merge, Bin::Add, lane_x8, k)
        };
        let bt = lds_load(&mut s, b_p1_merge, lds, LDS_CELL_BATCHES, cell_idx);
        let hd = lds_load(&mut s, b_p1_merge, lds, LDS_CELL_HEAD, cell_idx);
        batches_arr[i] = bt;
        head_arr[i] = hd;
        before_arr[i] = sum;
        let nonempty = s.m.cmp(b_p1_merge, pred::NE, bt, zero_i);
        let cell_bit = s.m.select(b_p1_merge, nonempty, one_cell_v, zero_i);
        let add_bt = s.m.bin(b_p1_merge, Bin::Add, bt, cell_bit);
        sum = s.m.bin(b_p1_merge, Bin::Add, sum, add_bt);
    }
    lds_store(&mut s, b_p1_merge, lds, LDS_SUM, lane, sum);
    s.op(b_p1_merge, "barrier", Attr::NoDuplicate, void_t, 80, &[barrier_mode]);

    let mut lanes_before = zero_i;
    let mut all = zero_i;
    for t in 0..64u32 {
        let tv = s.m.i32(t);
        let sv = lds_load(&mut s, b_p1_merge, lds, LDS_SUM, tv);
        let is_before = s.m.cmp(b_p1_merge, pred::IULT, tv, lane);
        let contrib = s.m.select(b_p1_merge, is_before, sv, zero_i);
        lanes_before = s.m.bin(b_p1_merge, Bin::Add, lanes_before, contrib);
        all = s.m.bin(b_p1_merge, Bin::Add, all, sv);
    }
    let total = s.m.bin(b_p1_merge, Bin::And, all, batch_mask_v);
    let cells = s.m.bin(b_p1_merge, Bin::LShr, all, k20);

    // -----------------------------------------------------------------------
    // Phase 3: compact non-empty cells + ONE atomicBinOp(Add) for g_next,
    // third uniform barrier, then early-return if total == 0.
    // -----------------------------------------------------------------------
    let mut cur_b = b_p1_merge;
    for j in 0..8usize {
        let bj = s.m.bin(cur_b, Bin::Add, before_arr[j], lanes_before);
        before_arr[j] = bj;
        let nonempty = s.m.cmp(cur_b, pred::NE, batches_arr[j], zero_i);
        let b_write = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(cur_b, Term::CondBr(nonempty, b_write, b_after));
        let compact_idx = s.m.bin(b_write, Bin::LShr, bj, k20);
        let compact_first = s.m.bin(b_write, Bin::And, bj, batch_mask_v);
        lds_store(&mut s, b_write, lds, LDS_FIRST, compact_idx, compact_first);
        lds_store(&mut s, b_write, lds, LDS_HEAD, compact_idx, head_arr[j]);
        s.m.terminate(b_write, Term::Br(b_after));
        cur_b = b_after;
    }

    let is_lane0 = s.m.cmp(cur_b, pred::EQ, lane, zero_i);
    let b_l0 = s.m.new_block();
    let b_l0_atomic = s.m.new_block();
    let b_l0_store = s.m.new_block();
    let b_p3_sync = s.m.new_block();
    s.m.terminate(cur_b, Term::CondBr(is_lane0, b_l0, b_p3_sync));

    lds_store(&mut s, b_l0, lds, LDS_FIRST, cells, total);
    let any_batches = s.m.cmp(b_l0, pred::NE, total, zero_i);
    s.m.terminate(b_l0, Term::CondBr(any_batches, b_l0_atomic, b_l0_store));

    let atomic_old = s.op(
        b_l0_atomic,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        i32t,
        78,
        &[counter_h, zero_i, counter_byte, i32_undef, i32_undef, total],
    );
    s.m.terminate(b_l0_atomic, Term::Br(b_l0_store));

    let next_to_store = s.m.phi(b_l0_store, i32t);
    s.m.set_phi(next_to_store, vec![(atomic_old, b_l0_atomic), (zero_i, b_l0)]);
    lds_store(&mut s, b_l0_store, lds, LDS_NEXT, zero_i, next_to_store);
    s.m.terminate(b_l0_store, Term::Br(b_p3_sync));

    s.op(b_p3_sync, "barrier", Attr::NoDuplicate, void_t, 80, &[barrier_mode]);
    let is_empty = s.m.cmp(b_p3_sync, pred::EQ, total, zero_i);
    let b_ret_empty = s.m.new_block();
    let b_p4 = s.m.new_block();
    s.m.terminate(b_p3_sync, Term::CondBr(is_empty, b_ret_empty, b_p4));
    s.m.terminate(b_ret_empty, Term::Ret);

    // -----------------------------------------------------------------------
    // Phase 4: emit last batch record of every non-empty cell.
    // -----------------------------------------------------------------------
    let next = lds_load(&mut s, b_p4, lds, LDS_NEXT, zero_i);
    let mut cur_p4 = b_p4;
    for l in 0..8usize {
        let nonempty = s.m.cmp(cur_p4, pred::NE, batches_arr[l], zero_i);
        let b_emit = s.m.new_block();
        let b_next = s.m.new_block();
        s.m.terminate(cur_p4, Term::CondBr(nonempty, b_emit, b_next));

        let last_batch = s.m.bin(b_emit, Bin::Sub, batches_arr[l], one_i);
        let first_off = s.m.bin(b_emit, Bin::And, before_arr[l], batch_mask_v);
        let rec_base = s.m.bin(b_emit, Bin::Add, next, first_off);
        let rec_idx = s.m.bin(b_emit, Bin::Add, rec_base, last_batch);
        let batch_rays = s.m.bin(b_emit, Bin::Shl, last_batch, five_i);
        let ray_sum = s.m.bin(b_emit, Bin::Add, head_arr[l], batch_rays);
        let ray_lo = s.m.bin(b_emit, Bin::And, ray_sum, ray_mask_v);
        let ray_hi = s.m.bin(b_emit, Bin::And, head_arr[l], count_mask_v);
        let rec_val = s.m.bin(b_emit, Bin::Or, ray_lo, ray_hi);
        store_f4_splat(&mut s, b_emit, records_h, rec_idx, rec_val, i32_undef, mask15);

        s.m.terminate(b_emit, Term::Br(b_next));
        cur_p4 = b_next;
    }

    // -----------------------------------------------------------------------
    // Phase 5: 16 teams (TEAM=4, UNROLL=16, CHUNK=64) binary-searching g_first
    // with WaveActiveAllTrue unrolled fast path.
    // -----------------------------------------------------------------------
    let team_mask = s.m.i32(TEAM - 1);
    let member = s.m.bin(cur_p4, Bin::And, lane, team_mask);
    let team_id = s.m.bin(cur_p4, Bin::LShr, lane, two_i);
    let teams_m1 = s.m.i32(TEAMS - 1);
    let total_plus_tm1 = s.m.bin(cur_p4, Bin::Add, total, teams_m1);
    let slice = s.m.bin(cur_p4, Bin::LShr, total_plus_tm1, four_i);
    let pos_raw = s.m.bin(cur_p4, Bin::Mul, team_id, slice);
    let pos0 = umin_u32(&mut s, cur_p4, pos_raw, total);
    let end_raw = s.m.bin(cur_p4, Bin::Add, pos0, slice);
    let end = umin_u32(&mut s, cur_p4, end_raw, total);

    let mut cell0 = zero_i;
    let mut step = CELLS / 2;
    while step != 0 {
        let step_v = s.m.i32(step);
        let cand = s.m.bin(cur_p4, Bin::Add, cell0, step_v);
        let cell_in = s.m.cmp(cur_p4, pred::IULT, cand, cells);
        // Safe clamped load: after total != 0, cells >= 1 so index 0 is always valid.
        let safe_idx = s.m.select(cur_p4, cell_in, cand, zero_i);
        let first_cand = lds_load(&mut s, cur_p4, lds, LDS_FIRST, safe_idx);
        let le_pos = s.m.cmp(cur_p4, pred::IULE, first_cand, pos0);
        let take = s.m.bin(cur_p4, Bin::And, cell_in, le_pos);
        let add_step = s.m.select(cur_p4, take, step_v, zero_i);
        cell0 = s.m.bin(cur_p4, Bin::Add, cell0, add_step);
        step >>= 1;
    }

    let cell0_next = s.m.bin(cur_p4, Bin::Add, cell0, one_i);
    let last0_hi = lds_load(&mut s, cur_p4, lds, LDS_FIRST, cell0_next);
    let last0 = s.m.bin(cur_p4, Bin::Sub, last0_hi, one_i);
    let first0 = lds_load(&mut s, cur_p4, lds, LDS_FIRST, cell0);
    let head0 = lds_load(&mut s, cur_p4, lds, LDS_HEAD, cell0);
    let rel0 = s.m.bin(cur_p4, Bin::Sub, pos0, first0);
    let rel0_m = s.m.bin(cur_p4, Bin::Add, rel0, member);
    let rel0_rays = s.m.bin(cur_p4, Bin::Shl, rel0_m, five_i);
    let ray0 = s.m.bin(cur_p4, Bin::Add, head0, rel0_rays);
    let member_rays = s.m.bin(cur_p4, Bin::Shl, member, five_i);

    let b_loop_hdr = s.m.new_block();
    let b_loop_body = s.m.new_block();
    let b_fast = s.m.new_block();
    let b_slow = s.m.new_block();
    let b_step = s.m.new_block();
    let b_stay = s.m.new_block();
    let b_adv = s.m.new_block();
    let b_adv_load = s.m.new_block();
    let b_loop_latch = s.m.new_block();
    let b_exit = s.m.new_block();

    s.m.terminate(cur_p4, Term::Br(b_loop_hdr));

    let pos_phi = s.m.phi(b_loop_hdr, i32t);
    let cell_phi = s.m.phi(b_loop_hdr, i32t);
    let last_phi = s.m.phi(b_loop_hdr, i32t);
    let ray_phi = s.m.phi(b_loop_hdr, i32t);
    let keep_loop = s.m.cmp(b_loop_hdr, pred::IULT, pos_phi, end);
    s.m.terminate(b_loop_hdr, Term::CondBr(keep_loop, b_loop_body, b_exit));

    let stop = umin_u32(&mut s, b_loop_body, last_phi, end);
    let pos_next_base = s.m.bin(b_loop_body, Bin::Add, next, pos_phi);
    let at = s.m.bin(b_loop_body, Bin::Add, pos_next_base, member);
    let chunk_v = s.m.i32(CHUNK);
    let pos_plus_chunk = s.m.bin(b_loop_body, Bin::Add, pos_phi, chunk_v);
    let fits_chunk = s.m.cmp(b_loop_body, pred::IULE, pos_plus_chunk, stop);
    let all_fit = s.op(b_loop_body, "waveAllTrue", Attr::NoUnwind, i1t, 114, &[fits_chunk]);
    s.m.terminate(b_loop_body, Term::CondBr(all_fit, b_fast, b_slow));

    // Fast path: full unrolled 16 stores/lane across the active wave.
    for u in 0..UNROLL {
        let rec_idx = if u == 0 {
            at
        } else {
            let k = s.m.i32(u * TEAM);
            s.m.bin(b_fast, Bin::Add, at, k)
        };
        let ray_u = if u == 0 {
            ray_phi
        } else {
            let k = s.m.i32(u * TEAM * 32);
            s.m.bin(b_fast, Bin::Add, ray_phi, k)
        };
        let rec_ray = s.m.bin(b_fast, Bin::And, ray_u, ray_mask_v);
        store_f4_splat(&mut s, b_fast, records_h, rec_idx, rec_ray, i32_undef, mask15);
    }
    s.m.terminate(b_fast, Term::Br(b_step));

    // Slow path: per-lane bounds-checked stores.
    let pos_plus_m = s.m.bin(b_slow, Bin::Add, pos_phi, member);
    let mut cur_slow = b_slow;
    for v in 0..UNROLL {
        let lane_pos = if v == 0 {
            pos_plus_m
        } else {
            let k = s.m.i32(v * TEAM);
            s.m.bin(cur_slow, Bin::Add, pos_plus_m, k)
        };
        let in_stop = s.m.cmp(cur_slow, pred::IULT, lane_pos, stop);
        let b_wr = s.m.new_block();
        let b_nx = if v + 1 == UNROLL { b_step } else { s.m.new_block() };
        s.m.terminate(cur_slow, Term::CondBr(in_stop, b_wr, b_nx));

        let rec_idx = if v == 0 {
            at
        } else {
            let k = s.m.i32(v * TEAM);
            s.m.bin(b_wr, Bin::Add, at, k)
        };
        let ray_v = if v == 0 {
            ray_phi
        } else {
            let k = s.m.i32(v * TEAM * 32);
            s.m.bin(b_wr, Bin::Add, ray_phi, k)
        };
        let rec_ray = s.m.bin(b_wr, Bin::And, ray_v, ray_mask_v);
        store_f4_splat(&mut s, b_wr, records_h, rec_idx, rec_ray, i32_undef, mask15);
        s.m.terminate(b_wr, Term::Br(b_nx));
        cur_slow = b_nx;
    }

    let more_in_cell = s.m.cmp(b_step, pred::IULT, pos_plus_chunk, stop);
    s.m.terminate(b_step, Term::CondBr(more_in_cell, b_stay, b_adv));

    let chunk_rays = s.m.i32(CHUNK * 32);
    let ray_stay = s.m.bin(b_stay, Bin::Add, ray_phi, chunk_rays);
    s.m.terminate(b_stay, Term::Br(b_loop_latch));

    let pos_adv = s.m.bin(b_adv, Bin::Add, last_phi, one_i);
    let cell_adv = s.m.bin(b_adv, Bin::Add, cell_phi, one_i);
    let adv_more = s.m.cmp(b_adv, pred::IULT, pos_adv, end);
    s.m.terminate(b_adv, Term::CondBr(adv_more, b_adv_load, b_loop_latch));

    let cell_adv_p1 = s.m.bin(b_adv_load, Bin::Add, cell_adv, one_i);
    let last_new_hi = lds_load(&mut s, b_adv_load, lds, LDS_FIRST, cell_adv_p1);
    let last_new = s.m.bin(b_adv_load, Bin::Sub, last_new_hi, one_i);
    let head_new = lds_load(&mut s, b_adv_load, lds, LDS_HEAD, cell_adv);
    let ray_new = s.m.bin(b_adv_load, Bin::Add, head_new, member_rays);
    s.m.terminate(b_adv_load, Term::Br(b_loop_latch));

    let pos_next = s.m.phi(b_loop_latch, i32t);
    let cell_next = s.m.phi(b_loop_latch, i32t);
    let last_next = s.m.phi(b_loop_latch, i32t);
    let ray_next = s.m.phi(b_loop_latch, i32t);
    s.m.set_phi(pos_next, vec![(pos_plus_chunk, b_stay), (pos_adv, b_adv), (pos_adv, b_adv_load)]);
    s.m.set_phi(cell_next, vec![(cell_phi, b_stay), (cell_adv, b_adv), (cell_adv, b_adv_load)]);
    s.m.set_phi(last_next, vec![(last_phi, b_stay), (last_phi, b_adv), (last_new, b_adv_load)]);
    s.m.set_phi(ray_next, vec![(ray_stay, b_stay), (ray_phi, b_adv), (ray_new, b_adv_load)]);
    s.m.terminate(b_loop_latch, Term::Br(b_loop_hdr));

    s.m.set_phi(pos_phi, vec![(pos0, cur_p4), (pos_next, b_loop_latch)]);
    s.m.set_phi(cell_phi, vec![(cell0, cur_p4), (cell_next, b_loop_latch)]);
    s.m.set_phi(last_phi, vec![(last0, cur_p4), (last_next, b_loop_latch)]);
    s.m.set_phi(ray_phi, vec![(ray0, cur_p4), (ray_next, b_loop_latch)]);

    s.m.terminate(b_exit, Term::Ret);

    let ud_reg = s.user_data_reg() as u8;
    let root_srvs = s.root_srvs.iter().map(|&(slot, _)| slot).collect();
    let mut stores = StoreProvenance::no_stores();
    let dxil = s.finish_with_stores(&mut stores);

    HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: vec![
            UserData {
                index: 5,
                slot: table_slot,
                root: RootType::Table,
                dword: 0,
            },
            UserData {
                index: 6,
                slot: 0,
                root: RootType::Other(USER_GROUP_BASE),
                dword: 0,
            },
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs,
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![(table_slot, 4, 504, 0)],
        slot_views: vec![(table_slot, 0), (table_slot, 1), (table_slot, 3)],
        user_data_reg: ud_reg,
        packed_t252,
        direct_constants: Vec::new(),
        direct_manifest: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    /// Naive reference oracle computing starts, counter delta, and exact per-cell records.
    fn reference_oracle(
        grid: [u32; 2],
        rays_per_tile: u32,
        group_x: u32,
        first_group: u32,
        counts: &[u32],
    ) -> (Vec<u32>, Vec<u32>, u32) {
        let area = grid[0] * grid[1];
        let mut starts = vec![0u32; (area * BINS) as usize];
        let mut per_cell: Vec<(u32, u32, u32)> = Vec::new();
        for bin in 0..BINS {
            for lane in 0..64u32 {
                let tile = (group_x + first_group) * 64 + lane;
                if tile >= area {
                    continue;
                }
                let mut acc = 0u32;
                let mut n_bin = 0u32;
                for b in 0..BINS {
                    let nb = counts[(tile * BINS + b) as usize];
                    if bin == 0 {
                        starts[(tile * BINS + b) as usize] = acc;
                    }
                    if b == bin {
                        n_bin = nb;
                    }
                    if b < bin {
                        acc = acc.wrapping_add(nb);
                    } else if b == bin {
                        let batches = (n_bin + 31) >> 5;
                        if batches != 0 {
                            let tile_base = tile.wrapping_mul(rays_per_tile).wrapping_shl(15);
                            let head = (tile_base.wrapping_add(acc) & RAY_MASK) | (n_bin << 27);
                            per_cell.push((batches, head, acc));
                        }
                        break;
                    }
                }
            }
        }
        let mut records = Vec::new();
        for (batches, head, _) in per_cell {
            for bi in 0..batches {
                let ray = head.wrapping_add(bi * 32) & RAY_MASK;
                let hi = if bi + 1 == batches { head & COUNT_MASK } else { 0 };
                records.push(ray | hi);
            }
        }
        let total = records.len() as u32;
        (starts, records, total)
    }

    /// Exact 5-phase 64-lane simulator matching `emit_cs` for both `wave = 32` and `wave = 64`.
    fn simulate_5_phase(
        grid: [u32; 2],
        rays_per_tile: u32,
        group_x: u32,
        first_group: u32,
        counts: &[u32],
        counter_init: u32,
        wave: usize,
    ) -> (Vec<u32>, Vec<u32>, u32) {
        let area = grid[0] * grid[1];
        let mut starts = vec![0u32; (area * BINS) as usize];
        let mut g_cell_batches = [0u32; CELLS as usize];
        let mut g_cell_head = [0u32; CELLS as usize];
        let mut g_sum = [0u32; 64];
        let mut g_first = [0u32; CELLS as usize + 1];
        let mut g_head = [0u32; CELLS as usize];
        let mut g_next = 0u32;
        let mut counter = counter_init;

        // Phase 1
        for lane in 0..64u32 {
            let tile = (group_x + first_group) * 64 + lane;
            let mut n = [0u32; BINS as usize];
            let mut st = [0u32; BINS as usize];
            if tile < area {
                for b in 0..BINS as usize {
                    n[b] = counts[(tile * BINS) as usize + b];
                }
                for c in 1..BINS as usize {
                    st[c] = st[c - 1].wrapping_add(n[c - 1]);
                }
                for d in 0..BINS as usize {
                    starts[(tile * BINS) as usize + d] = st[d];
                }
            }
            let tile_base = tile.wrapping_mul(rays_per_tile).wrapping_shl(15);
            for bin in 0..BINS as usize {
                g_cell_batches[bin * 64 + lane as usize] = (n[bin] + 31) >> 5;
                g_cell_head[bin * 64 + lane as usize] =
                    (tile_base.wrapping_add(st[bin]) & RAY_MASK) | (n[bin] << 27);
            }
        }

        // Phase 2
        let mut batches = [[0u32; 8]; 64];
        let mut head = [[0u32; 8]; 64];
        let mut before = [[0u32; 8]; 64];
        for lane in 0..64usize {
            let mut sum = 0u32;
            for i in 0..8usize {
                batches[lane][i] = g_cell_batches[lane * 8 + i];
                head[lane][i] = g_cell_head[lane * 8 + i];
                before[lane][i] = sum;
                sum += batches[lane][i] + if batches[lane][i] != 0 { ONE_CELL } else { 0 };
            }
            g_sum[lane] = sum;
        }
        let mut lanes_before = [0u32; 64];
        let mut total = 0u32;
        let mut cells = 0u32;
        for lane in 0..64usize {
            let mut lb = 0u32;
            let mut all = 0u32;
            for t in 0..64usize {
                if t < lane {
                    lb += g_sum[t];
                }
                all += g_sum[t];
            }
            lanes_before[lane] = lb;
            total = all & BATCH_MASK;
            cells = all >> 20;
        }

        // Phase 3
        for lane in 0..64usize {
            for j in 0..8usize {
                before[lane][j] += lanes_before[lane];
                if batches[lane][j] != 0 {
                    let ci = (before[lane][j] >> 20) as usize;
                    assert!(ci < cells as usize);
                    g_first[ci] = before[lane][j] & BATCH_MASK;
                    g_head[ci] = head[lane][j];
                }
            }
        }
        g_first[cells as usize] = total;
        if total != 0 {
            g_next = counter;
            counter += total;
        }
        if total == 0 {
            return (starts, Vec::new(), counter);
        }

        let mut records = vec![0xDEAD_BEEFu32; (counter_init + total) as usize];
        // Phase 4
        for lane in 0..64usize {
            for l in 0..8usize {
                if batches[lane][l] != 0 {
                    let last_batch = batches[lane][l] - 1;
                    let idx = (g_next + (before[lane][l] & BATCH_MASK) + last_batch) as usize;
                    let val = (head[lane][l].wrapping_add(32 * last_batch) & RAY_MASK)
                        | (head[lane][l] & COUNT_MASK);
                    records[idx] = val;
                }
            }
        }

        // Phase 5 per wave (`wave` = 32 or 64)
        let slice = (total + TEAMS - 1) / TEAMS;
        let mut pos = [0u32; 64];
        let mut end = [0u32; 64];
        let mut cell = [0u32; 64];
        let mut last = [0u32; 64];
        let mut ray = [0u32; 64];
        let mut member = [0u32; 64];
        for lane in 0..64usize {
            member[lane] = (lane as u32) & (TEAM - 1);
            pos[lane] = ((lane as u32 / TEAM) * slice).min(total);
            end[lane] = (pos[lane] + slice).min(total);
            let mut c = 0u32;
            let mut step = CELLS / 2;
            while step != 0 {
                let cand = c + step;
                let safe = if cand < cells { cand } else { 0 };
                let first_c = g_first[safe as usize];
                if cand < cells && first_c <= pos[lane] {
                    c = cand;
                }
                step >>= 1;
            }
            cell[lane] = c;
            last[lane] = g_first[c as usize + 1] - 1;
            ray[lane] = g_head[c as usize]
                .wrapping_add((pos[lane] - g_first[c as usize] + member[lane]) << 5);
        }
        for w_start in (0..64usize).step_by(wave) {
            loop {
                let active: Vec<usize> = (w_start..w_start + wave)
                    .filter(|&l| pos[l] < end[l])
                    .collect();
                if active.is_empty() {
                    break;
                }
                let all_fit = active
                    .iter()
                    .all(|&l| pos[l] + CHUNK <= last[l].min(end[l]));
                for &l in &active {
                    let stop = last[l].min(end[l]);
                    let at = g_next + pos[l] + member[l];
                    if all_fit {
                        for u in 0..UNROLL {
                            records[(at + u * TEAM) as usize] =
                                ray[l].wrapping_add(u * TEAM * 32) & RAY_MASK;
                        }
                    } else {
                        for v in 0..UNROLL {
                            if pos[l] + member[l] + v * TEAM < stop {
                                records[(at + v * TEAM) as usize] =
                                    ray[l].wrapping_add(v * TEAM * 32) & RAY_MASK;
                            }
                        }
                    }
                    if pos[l] + CHUNK < stop {
                        pos[l] += CHUNK;
                        ray[l] = ray[l].wrapping_add(CHUNK * 32);
                    } else {
                        pos[l] = last[l] + 1;
                        cell[l] += 1;
                        if pos[l] < end[l] {
                            last[l] = g_first[cell[l] as usize + 1] - 1;
                            ray[l] = g_head[cell[l] as usize].wrapping_add(member[l] << 5);
                        }
                    }
                }
            }
        }
        (starts, records[counter_init as usize..].to_vec(), counter)
    }

    #[test]
    fn cpu_oracle_matches_across_edge_cases_and_wave_sizes() {
        let cases: &[(&str, [u32; 2], u32, u32, u32, &[(u32, u32, u32)])] = &[
            ("all_empty", [8, 8], 1024, 0, 0, &[]),
            ("single_ray", [8, 8], 256, 0, 0, &[(0, 0, 1)]),
            ("full_batch_32", [8, 8], 256, 0, 0, &[(7, 3, 32)]),
            ("split_33", [8, 8], 256, 0, 0, &[(63, 7, 33)]),
            ("chunk_64_batches", [8, 8], 2048, 0, 0, &[(5, 2, 64 * 32)]),
            ("chunk_65_batches", [8, 8], 4096, 0, 0, &[(5, 2, 65 * 32)]),
            ("chunk_66_batches", [8, 8], 4096, 0, 0, &[(5, 2, 66 * 32)]),
            (
                "partial_grid_first_group_wrap",
                [9, 9],
                1024,
                0,
                1,
                &[(64, 0, 17), (64, 1, 95), (65, 7, 32), (80, 4, 129)],
            ),
        ];
        for (name, grid, rpt, gx, fg, entries) in cases {
            let mut counts = vec![0u32; (grid[0] * grid[1] * BINS) as usize];
            for &(tile, bin, n) in *entries {
                counts[(tile * BINS + bin) as usize] = n;
            }
            let (ref_s, ref_r, ref_total) = reference_oracle(*grid, *rpt, *gx, *fg, &counts);
            for wave in [32usize, 64usize] {
                let (got_s, got_r, got_ctr) =
                    simulate_5_phase(*grid, *rpt, *gx, *fg, &counts, 13, wave);
                assert_eq!(got_ctr, 13 + ref_total, "{name} wave={wave} counter");
                assert_eq!(got_s, ref_s, "{name} wave={wave} starts");
                assert_eq!(got_r, ref_r, "{name} wave={wave} records");
                assert!(got_r.iter().all(|&r| r != 0xDEAD_BEEF), "{name} wave={wave} unwritten");
            }
        }

        // Deterministic pseudo-random dense/sparse mix hitting multi-batch overflow & cell wrap.
        let grid = [16u32, 8u32];
        let mut counts = vec![0u32; (grid[0] * grid[1] * BINS) as usize];
        let mut seed = 0x1234_5678u32;
        for c in counts.iter_mut().take((64 * BINS) as usize) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *c = match (seed >> 28) & 15 {
                0..=7 => 0,
                8..=11 => (seed & 31) + 1,
                12..=14 => (seed & 127) + 1,
                _ => (seed & 255) + 65,
            };
        }
        let (ref_s, ref_r, ref_total) = reference_oracle(grid, 1024, 0, 0, &counts);
        for wave in [32usize, 64usize] {
            let (got_s, got_r, got_ctr) =
                simulate_5_phase(grid, 1024, 0, 0, &counts, 7, wave);
            assert_eq!(got_ctr, 7 + ref_total, "random wave={wave} counter");
            assert_eq!(got_s, ref_s, "random wave={wave} starts");
            assert_eq!(got_r, ref_r, "random wave={wave} records");
        }
    }

    #[test]
    fn emits_valid_cs_6_6_container_for_packed_and_unpacked_t252() {
        assert!(is_cs_ray_bin_offsets(CS_RAY_BIN_OFFSETS_HASH));
        assert!(!is_cs_ray_bin_offsets(CS_RAY_BIN_OFFSETS_HASH ^ 1));
        assert_eq!(LDS_DWORDS, 2114);
        assert_eq!(LDS_DWORDS * 4, 8456);

        for packed in [true, false] {
            let shader = emit_cs(2, packed);
            assert_eq!(shader.stage, HwStage::Cs);
            assert_eq!(shader.user_data_dwords(), 8);
            assert_eq!(shader.packed_t252, packed);
            assert_eq!(
                shader.root_srvs,
                if packed {
                    vec![SLOT_TABLES]
                } else {
                    vec![SLOT_TABLES, SLOT_SHIFTS]
                }
            );
            assert_eq!(shader.constant_reads, vec![(2, 4, 504, 0)]);
            assert_eq!(shader.slot_views, vec![(2, 0), (2, 1), (2, 3)]);
            assert_eq!(
                shader.user_data,
                vec![
                    UserData {
                        index: 5,
                        slot: 2,
                        root: RootType::Table,
                        dword: 0,
                    },
                    UserData {
                        index: 6,
                        slot: 0,
                        root: RootType::Other(USER_GROUP_BASE),
                        dword: 0,
                    },
                ]
            );
            assert!(!shader.dxil.is_empty());
            let container = Container::parse(&shader.dxil).expect("valid DXBC container");
            assert!(container.part(FourCC::DXIL).is_some(), "missing DXIL part");
            assert!(container.part(FourCC::PSV0).is_some(), "missing PSV0 part");
            assert!(container.part(FourCC::SFI0).is_some(), "missing SFI0 part");
        }
    }
}
