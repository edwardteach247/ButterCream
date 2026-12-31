//! Native-Rust recompilation of retail `1.0.2.1` `build_b`
//! (`RVA 0x0326_0DB0..0x0326_1FAD`, 4,606 B — `phase 78` RT BVH staging,
//! compaction, BLAS/TLAS batched builds, and dynamic updates).
//!
//! Default ON (`LARP_RECOMP_BUILD_B=0` or `LARP_RECOMP=0` disables). Fail-closed unless:
//! - `blake3_hex` starts with retail 1.0.2.1 prefix `b99f876b74d4a77f`,
//! - the mapped PE header's `SizeOfImage` covers all verified RVAs,
//! - the 24-byte entry prologue (`+0x0326_0DB0`), 6-byte Loop 1 header
//!   (`+0x0326_1032`), 17-byte epilogue (`+0x0326_1F9D`), and all 11 `i32`
//!   entries of jump table `+0x0675_6AF4` match retail `1.0.2.1` verbatim.
//!
//! Optimizations over stock `RVA 0x0326_0DB0` (preserving exact observable state):
//! - Memoizes Loop 1's resolved `items_634c` SwissTable value pointers into a
//!   reusable TLS buffer and reuses them in Loop 3 after validating matching
//!   `count`, `items` pointer, `table_idx`, live `groups` pointer, and
//!   `entry.key == item.key` (eliminating redundant SwissTable lookups while
//!   staying 100% immune to any Loop 1/Loop 2 rehash).
//! - Replaces stack `_chkstk` VLAs in Loops 2 and 3 with reusable TLS `Vec`s.
//! - Prefetches 4 entries ahead (`prefetcht0`) in Loops 1, 2, 3 (both item and
//!   memoized value pointer), and 5.
//! - Hoists Loop 1's PSO table pointer chain (`RVA_PSO_L1_OBJ`/`RVA_PSO_L1_IDX`,
//!   `RVA 0x0840_DAA8`/`0x0840_DAB8`) outside the loop and elides redundant
//!   `vtable+0x60` (`SetPSO`) calls when consecutive items pick the same non-null
//!   PSO (reloading and invalidating across the slow path `RVA 0x0326_1390..0x0326_140F`
//!   that calls `FN_0326_1FB0`).

#![cfg(all(windows, target_arch = "x86_64"))]

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

use crate::{DetourPool, FunctionTarget, RecompStatus, install_detour};

const BUILD_1021: &str = "b99f876b74d4a77f";

/// Stage indices emitted to the optional `LARP_P78_PROFILE` / Tracy probe.
pub const STAGE_PRE: u8 = 0;
pub const STAGE_L1: u8 = 1;
pub const STAGE_L2: u8 = 2;
pub const STAGE_RT_2E8: u8 = 3;
pub const STAGE_L3: u8 = 4;
pub const STAGE_RT_2E0_BLAS: u8 = 5;
pub const STAGE_RT_2F0: u8 = 6;
pub const STAGE_RT_2E0_TLAS: u8 = 7;
pub const STAGE_L4: u8 = 8;
pub const STAGE_L5: u8 = 9;
pub const STAGE_COUNT: usize = 10;

pub type StageProbeFn = extern "win64" fn(u8);

use larp_titledb::rvadb::recomp::rt_build::{
    FN_0003_7930, FN_0007_5420, FN_0261_DDC0, FN_0326_0D50, FN_0326_1FB0, FN_04E3_E310,
    FN_04E3_E340, FN_04E6_CF90, FN_04E8_F430, FN_04E9_29D0, FN_04FA_7A70, FN_04FA_7A90,
    FN_052A_0A00, FN_055D_B994, RVA_7C1_73B0, RVA_7C1_73B4, RVA_8D7_A9D0, RVA_999_EF14,
    RVA_840_C814, RVA_840_D8D0, RVA_840_DACA, RVA_840_DACC, RVA_840_DACE, RVA_840_DC78,
    RVA_840_DCB8, RVA_840_DCC0, RVA_840_63A0, RVA_840_63A8, RVA_840_63C2, RVA_840_63C6,
    RVA_840_63C8, RVA_840_63CC, RVA_840_63CE, RVA_840_6380, RVA_840_6388, RVA_840_6390,
    RVA_840_6398, RVA_840_6440, RVA_842_07B0, RVA_842_07B8, RVA_842_07C0, RVA_842_07C8,
    RVA_842_07D8, RVA_842_07F8, RVA_856_268A, RVA_856_268C, RVA_BUILD_B, RVA_DISP_D8F0,
    RVA_DISP_D8F4, RVA_EPILOGUE, RVA_FLAG_D8E1, RVA_FLAG_D8E3, RVA_FLAG_D8E4, RVA_ITEMS_634C,
    RVA_ITEMS_635C, RVA_ITEMS_6350, RVA_ITEMS_6360, RVA_ITEMS_D894, RVA_ITEMS_D898, RVA_JUMP_TABLE,
    RVA_LOOP1_HDR, RVA_NEG_ZERO_MASK, RVA_PSO_FIX_IDX, RVA_PSO_FIX_OBJ, RVA_PSO_L1_IDX,
    RVA_PSO_L1_OBJ, RVA_PSO_L4_IDX, RVA_PSO_L4_OBJ, RVA_PSO_L5_IDX, RVA_PSO_L5_OBJ, RVA_SWISS_A,
    RVA_SWISS_B, RVA_TABLE_IDX, VTBL_CMP_CTX_RVA, VTBL_GFX_CTX_RVA,
};

const MIN_IMAGE_SIZE: usize = RVA_JUMP_TABLE + JUMP_TABLE_1021.len() * 4;

// First 24 bytes of `RVA_BUILD_B` (`RVA 0x0326_0DB0`, stops before `mov rsi, rcx` and `gs:[0x58]`).
const PROLOGUE_1021: [u8; 24] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41,
    0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA8,
    0x00, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24, 0x80,
];

const LOOP1_HDR_1021: [u8; 6] = [0x8B, 0x1D, 0x14, 0x53, 0x1A, 0x05];

const EPILOGUE_1021: [u8; 17] = [
    0x48, 0x8D, 0x65, 0x28, 0x5B, 0x5F, 0x5E, 0x41,
    0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0x5D,
    0xC3,
];

// 11 `i32` offsets relative to `RVA_JUMP_TABLE` (`RVA 0x0675_6AF4`) for `kind` 0..=10.
const JUMP_TABLE_1021: [i32; 11] = [
    -0x34F_5881, // 0 -> RVA 0x0326_1273
    -0x34F_5881, // 1 -> RVA 0x0326_1273
    -0x34F_582E, // 2 -> RVA 0x0326_12C6
    -0x34F_57C4, // 3 -> RVA 0x0326_1330
    -0x34F_57B1, // 4 -> RVA 0x0326_1343
    -0x34F_5808, // 5 -> RVA 0x0326_12EC
    -0x34F_57F5, // 6 -> RVA 0x0326_12FF
    -0x34F_57CE, // 7 -> RVA 0x0326_1326
    -0x34F_56BE, // 8 -> RVA 0x0326_1436 (default)
    -0x34F_578E, // 9 -> RVA 0x0326_1366
    -0x34F_5798, // 10 -> RVA 0x0326_135C
];

// Compute/graphics command-context offsets (retail 1.0.2.1).
const CTX_GFX_CMD_LIST_OFF: usize = 0x127C8;
const CTX_CMP_CMD_LIST_OFF: usize = 0x12348;
const CTX_GFX_ROOT_CONSTS_OFF: usize = 0x475A0;
const CTX_CMP_ROOT_CONSTS_OFF: usize = 0x47120;
const CTX_DIRTY_MASK_OFF: usize = 0x20;
const CTX_DIRTY_ROOT_CONSTS_BIT: u64 = 1u64 << 38;
const MIN_INDIRECT_TAIL: usize = 2;

/// C-ABI dispatch record passed from `rt_build` Loop 1 / Loop 5 to the host
/// `larp-gpu::indirect` `ExecuteIndirect` batcher (`GPU-2d`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtBuildDispatchItem {
    pub consts: [u32; 4],
    pub groups_x: u32,
}

/// Host callback emitting `items[0..count]` as one `ExecuteIndirect` call
/// after the caller has already executed the anchor dispatch for the same PSO.
/// Returns `1` if all `count` items were emitted, `0` to fall back per-item.
pub type RtBuildDispatchBatchFn = extern "C" fn(
    cmd_list: *mut u8,
    title_pso: usize,
    title_ridx: u32,
    num_consts: u32,
    items: *const RtBuildDispatchItem,
    count: usize,
) -> u32;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static STAGE_PROBE: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static BATCH_DISPATCH_CB: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Default OFF (`NS3-4.2` Bucket 4 keep-OFF, §6.27 — matches `larp_gpu::rt::build_b::enabled`):
/// `LARP_RT_BUILD_INDIRECT=1|on|true|yes` opts in to batching consecutive same-PSO Loop 1 & Loop 5
/// dispatches into `DEFAULT`-VRAM `ExecuteIndirect`.
#[inline]
pub fn batch_indirect_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RT_BUILD_INDIRECT")
            .ok()
            .is_some_and(|v| crate::parse_bool(&v) == Some(true))
    })
}

/// Whether the zero-barrier direct host batch path is enabled (`NS3-4.2`, default ON).
/// `LARP_RT_BUILD_DIRECT_BATCH=0|off|false|no` reverts Loop 1 & Loop 5 to scalar title dispatches.
#[inline]
pub fn direct_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RT_BUILD_DIRECT_BATCH")
            .ok()
            .is_none_or(|v| crate::parse_bool(&v) != Some(false))
    })
}

/// Registers (or clears) the host batch callback wired by
/// `apps/larp/src/p78_parallel.rs` (direct host batch default ON; `ExecuteIndirect` opt-in).
pub fn set_batch_dispatch_cb(cb: Option<RtBuildDispatchBatchFn>) {
    let ptr = cb.map_or(std::ptr::null_mut(), |f| f as *mut ());
    BATCH_DISPATCH_CB.store(ptr, Ordering::Release);
}

#[inline(always)]
fn batch_dispatch_cb() -> Option<RtBuildDispatchBatchFn> {
    if !direct_batch_enabled() && !batch_indirect_enabled() {
        return None;
    }
    let ptr = BATCH_DISPATCH_CB.load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` was stored from a valid `RtBuildDispatchBatchFn`.
        Some(unsafe { std::mem::transmute::<*mut (), RtBuildDispatchBatchFn>(ptr) })
    }
}

#[inline]
fn ctx_offsets_for_vtable(base: usize, vtbl: usize) -> Option<(usize, usize)> {
    if vtbl == base + VTBL_GFX_CTX_RVA {
        Some((CTX_GFX_CMD_LIST_OFF, CTX_GFX_ROOT_CONSTS_OFF))
    } else if vtbl == base + VTBL_CMP_CTX_RVA {
        Some((CTX_CMP_CMD_LIST_OFF, CTX_CMP_ROOT_CONSTS_OFF))
    } else {
        None
    }
}

#[inline]
unsafe fn resolve_ctx_dispatch_info(base: usize, ctx: *mut u8) -> Option<(*mut u8, *mut u8, u32, u32, usize)> {
    unsafe {
        if ctx.is_null() {
            return None;
        }
        let vtbl = *(ctx as *const usize);
        let (cmd_list_off, root_consts_off) = ctx_offsets_for_vtable(base, vtbl)?;
        let inner = *(ctx.add(8) as *const *mut u8);
        if inner.is_null() {
            return None;
        }
        let pipe = *(inner.add(0x10) as *const *const u8);
        let cmd_list = *(inner.add(cmd_list_off) as *const *mut u8);
        if pipe.is_null() || cmd_list.is_null() {
            return None;
        }
        let ridx = u32::from(*pipe.add(0x10E));
        let num_consts = u32::from(*pipe.add(0x10F));
        if num_consts == 0 || num_consts > 4 {
            return None;
        }
        Some((inner, cmd_list, ridx, num_consts, root_consts_off))
    }
}

#[inline(always)]
fn should_attempt_indirect_batch(tail_len: usize) -> bool {
    tail_len >= MIN_INDIRECT_TAIL
}

/// Ordered same-PSO run batcher retained for unit tests; Loop 1 uses [`RtBuildPsoGroupBatcher`].
#[cfg(test)]
struct RtBuildBatcher<'a> {
    pso: usize,
    items: &'a mut Vec<RtBuildDispatchItem>,
    tail: &'a mut Vec<RtBuildDispatchItem>,
}

#[cfg(test)]
impl<'a> RtBuildBatcher<'a> {
    #[inline]
    fn new(items: &'a mut Vec<RtBuildDispatchItem>, tail: &'a mut Vec<RtBuildDispatchItem>) -> Self {
        items.clear();
        tail.clear();
        Self { pso: 0, items, tail }
    }

    #[inline]
    fn push(
        &mut self,
        pso: usize,
        item: RtBuildDispatchItem,
        mut flush: impl FnMut(usize, &[RtBuildDispatchItem], &mut Vec<RtBuildDispatchItem>),
    ) {
        if !self.items.is_empty() && self.pso != pso {
            flush(self.pso, self.items, self.tail);
            self.items.clear();
        }
        if self.items.is_empty() {
            self.pso = pso;
        }
        self.items.push(item);
    }

    #[inline]
    fn flush(
        &mut self,
        mut flush: impl FnMut(usize, &[RtBuildDispatchItem], &mut Vec<RtBuildDispatchItem>),
    ) {
        if !self.items.is_empty() {
            flush(self.pso, self.items, self.tail);
            self.items.clear();
        }
    }
}

#[derive(Default)]
struct PsoBucket {
    pso: usize,
    items: Vec<RtBuildDispatchItem>,
}

/// PSO-grouped zero-steady-state-allocation batcher for Loop 1 (`NS3-4.2`).
///
/// Non-`ran_slow` Loop 1 items write disjoint `[prefix_sum .. prefix_sum + r8d)` slices of the
/// same bound output buffer with zero intervening UAV barriers, so grouping dispatches by PSO
/// between `ran_slow` barriers is 100% commutative on the GPU while collapsing ~11-15 fragmented
/// PSO switches / singleton direct dispatches into 2-4 large `ExecuteIndirect` batches.
///
/// On `flush`, the bucket owning the chronologically last pushed item is emitted LAST so the
/// title context's final active PSO and root-constant shadow buffer match the sequential loop
/// verbatim.
struct RtBuildPsoGroupBatcher<'a> {
    buckets: &'a mut Vec<PsoBucket>,
    tail: &'a mut Vec<RtBuildDispatchItem>,
    active: usize,
    last_bucket: usize,
}

impl<'a> RtBuildPsoGroupBatcher<'a> {
    #[inline]
    fn new(buckets: &'a mut Vec<PsoBucket>, tail: &'a mut Vec<RtBuildDispatchItem>) -> Self {
        tail.clear();
        Self {
            buckets,
            tail,
            active: 0,
            last_bucket: 0,
        }
    }

    #[inline]
    fn push(&mut self, pso: usize, item: RtBuildDispatchItem) {
        if self.active > 0 && self.buckets[self.last_bucket].pso == pso {
            self.buckets[self.last_bucket].items.push(item);
            return;
        }
        for i in 0..self.active {
            if self.buckets[i].pso == pso {
                self.buckets[i].items.push(item);
                self.last_bucket = i;
                return;
            }
        }
        let idx = self.active;
        if idx < self.buckets.len() {
            self.buckets[idx].pso = pso;
            self.buckets[idx].items.clear();
            self.buckets[idx].items.push(item);
        } else {
            let mut items = Vec::with_capacity(32);
            items.push(item);
            self.buckets.push(PsoBucket { pso, items });
        }
        self.active = idx + 1;
        self.last_bucket = idx;
    }

    #[inline]
    fn flush(
        &mut self,
        mut emit: impl FnMut(usize, &[RtBuildDispatchItem], &mut Vec<RtBuildDispatchItem>),
    ) {
        if self.active == 0 {
            return;
        }
        let last = self.last_bucket;
        for i in 0..self.active {
            if i != last {
                let b = &mut self.buckets[i];
                if !b.items.is_empty() {
                    emit(b.pso, &b.items, self.tail);
                    b.items.clear();
                }
            }
        }
        let b = &mut self.buckets[last];
        if !b.items.is_empty() {
            emit(b.pso, &b.items, self.tail);
            b.items.clear();
        }
        self.active = 0;
        self.last_bucket = 0;
    }
}

#[inline(always)]
fn select_tail_slice<'a>(
    rest: &'a [RtBuildDispatchItem],
    tail: &'a mut Vec<RtBuildDispatchItem>,
) -> &'a [RtBuildDispatchItem] {
    if !rest.iter().any(|it| it.groups_x == 0) {
        return rest;
    }
    tail.clear();
    tail.reserve(rest.len());
    for &it in rest {
        if it.groups_x != 0 {
            tail.push(it);
        }
    }
    tail.as_slice()
}

#[inline]
unsafe fn emit_anchored_run(
    base: usize,
    ctx: *mut u8,
    pso: usize,
    items: &[RtBuildDispatchItem],
    tail: &mut Vec<RtBuildDispatchItem>,
    batch_cb: Option<RtBuildDispatchBatchFn>,
) {
    type VtSetPso = unsafe extern "win64" fn(*mut u8, usize);
    type Vt70 = unsafe extern "win64" fn(*mut u8, u32, u32, u32, u32);
    type Vt160 = unsafe extern "win64" fn(*mut u8, u32, u32, u32);

    if items.is_empty() {
        return;
    }
    unsafe {
        let final_consts = items[items.len() - 1].consts;
        let Some(first_nz) = items.iter().position(|it| it.groups_x != 0) else {
            vtbl_fn::<Vt70>(ctx, 0x70)(
                ctx,
                final_consts[0],
                final_consts[1],
                final_consts[2],
                final_consts[3],
            );
            return;
        };
        let cur_pso = *(*(ctx.add(8) as *const *const usize)).add(2);
        if cur_pso != pso {
            vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso);
        }
        let anchor = items[first_nz];
        vtbl_fn::<Vt70>(ctx, 0x70)(
            ctx,
            anchor.consts[0],
            anchor.consts[1],
            anchor.consts[2],
            anchor.consts[3],
        );
        vtbl_fn::<Vt160>(ctx, 0x160)(ctx, anchor.groups_x, 1, 1);

        let tail_slice = select_tail_slice(&items[first_nz + 1..], tail);
        if tail_slice.is_empty() {
            if first_nz != items.len() - 1 {
                vtbl_fn::<Vt70>(ctx, 0x70)(
                    ctx,
                    final_consts[0],
                    final_consts[1],
                    final_consts[2],
                    final_consts[3],
                );
            }
            return;
        }
        if should_attempt_indirect_batch(tail_slice.len())
            && let Some(cb) = batch_cb
            && let Some((inner, cmd_list, ridx, num_consts, root_consts_off)) =
                resolve_ctx_dispatch_info(base, ctx)
            && cb(cmd_list, pso, ridx, num_consts, tail_slice.as_ptr(), tail_slice.len()) != 0
        {
            // Keep title context's root-constant shadow buffer and dirty bit in
            // lockstep with the final item of the batch (including trailing gx==0).
            let dst = inner.add(root_consts_off) as *mut u32;
            for (k, &w) in final_consts.iter().enumerate() {
                dst.add(k).write(w);
            }
            let dirty = inner.add(CTX_DIRTY_MASK_OFF) as *mut u64;
            dirty.write(dirty.read() | CTX_DIRTY_ROOT_CONSTS_BIT);
            return;
        }
        for &it in tail_slice {
            vtbl_fn::<Vt70>(ctx, 0x70)(ctx, it.consts[0], it.consts[1], it.consts[2], it.consts[3]);
            vtbl_fn::<Vt160>(ctx, 0x160)(ctx, it.groups_x, 1, 1);
        }
        if items[items.len() - 1].groups_x == 0 {
            vtbl_fn::<Vt70>(ctx, 0x70)(
                ctx,
                final_consts[0],
                final_consts[1],
                final_consts[2],
                final_consts[3],
            );
        }
    }
}

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_RECOMP_BUILD_B")
            && let Some(b) = crate::parse_bool(&v)
        {
            return b;
        }
        // Respect master `LARP_RECOMP=0|off|false|none` kill switch; otherwise default ON
        // (proven +0.7 FPS Avg / +1.8 1% Low / -1.6 ms p99 on ThinLTO-750 PGO infgpu, V5-A6).
        !std::env::var("LARP_RECOMP")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "none"))
    })
}

#[inline]
pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Registers (or clears) an optional stage-transition callback used when
/// `LARP_P78_PROFILE=1` or Tracy is enabled alongside `LARP_RECOMP_BUILD_B=1`.
pub fn set_stage_probe(probe: Option<StageProbeFn>) {
    let ptr = probe.map_or(std::ptr::null_mut(), |f| f as *mut ());
    STAGE_PROBE.store(ptr, Ordering::Release);
}

#[inline(always)]
fn emit_stage(stage: u8) {
    let ptr = STAGE_PROBE.load(Ordering::Relaxed);
    if !ptr.is_null() {
        // SAFETY: `ptr` was stored from a valid `StageProbeFn` via `set_stage_probe`.
        let f: StageProbeFn = unsafe { std::mem::transmute(ptr) };
        f(stage);
    }
}

#[inline(always)]
fn prefetch_t0(ptr: *const u8) {
    if (ptr as usize) >= 0x10000 {
        // SAFETY: x86 `prefetcht0` is a non-faulting hint even on unmapped addresses.
        unsafe { core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0) };
    }
}

const SWISS_GROUP_BYTES: usize = 0x790;
const SWISS_ENTRY_BYTES: usize = 0x78;
const LOOP1_PIPE: usize = 4;
const L1_CTRL_PIPE: usize = 8;
const L1_DEP_PIPE: usize = 2;
const LOOP5_REC_STRIDE: usize = 0x44;
const LOOP5_PIPE: usize = 8;

#[derive(Clone, Copy)]
struct L1CtrlSlot {
    grp: *const u8,
    tbl_grp: *const u8,
    tag: u8,
    key: u64,
}

impl L1CtrlSlot {
    const EMPTY: Self = Self {
        grp: std::ptr::null(),
        tbl_grp: std::ptr::null(),
        tag: 0,
        key: 0,
    };
}

#[derive(Clone, Copy)]
struct L1ValSlot {
    val: *mut u8,
    tbl_grp: *const u8,
    key: u64,
}

impl L1ValSlot {
    const EMPTY: Self = Self {
        val: std::ptr::null_mut(),
        tbl_grp: std::ptr::null(),
        key: 0,
    };
}

#[inline(always)]
fn l1_ctrl_slot(index: usize) -> usize {
    index & (L1_CTRL_PIPE - 1)
}

#[inline(always)]
fn l1_entry_slot(index: usize) -> usize {
    index & (LOOP1_PIPE - 1)
}

#[inline(always)]
fn l1_dep_slot(index: usize) -> usize {
    index & (L1_DEP_PIPE - 1)
}

/// Prefetches dependent `p58` (`+0x00..+0x3B`) and `p28` (`+0x18`) targets for a
/// validated lookahead SwissTable record `val` (`r12`), returning `(val, p58)` if
/// `p58` is non-null / above `0x10000` so the next step can prefetch `p58->0x28`.
#[inline(always)]
unsafe fn l1_prefetch_dep(val: *const u8) -> (*const u8, *const u8) {
    if (val as usize) < 0x10000 {
        return (std::ptr::null(), std::ptr::null());
    }
    // SAFETY: caller passes a live occupied SwissTable record pointer.
    unsafe {
        let p58 = *(val.add(0x58) as *const *const u8);
        if (p58 as usize) < 0x10000 {
            return (std::ptr::null(), std::ptr::null());
        }
        prefetch_t0(p58);
        prefetch_t0(p58.add(0x38));
        let p28 = *(val.add(0x28) as *const *const u8);
        if (p28 as usize) >= 0x10000 {
            prefetch_t0(p28.add(0x18));
        }
        (val, p58)
    }
}

/// Prefetches `p58->0x28` (`sub`/`obj`) for a validated lookahead `(val, p58)` pair.
#[inline(always)]
unsafe fn l1_prefetch_obj(val: *const u8, p58: *const u8) {
    if (val as usize) < 0x10000 || (p58 as usize) < 0x10000 {
        return;
    }
    // SAFETY: caller passes a live `(r12, p58)` pair whose `p58` is non-null.
    unsafe {
        let kind = (*(val as *const u32)) & 0xF;
        if kind.wrapping_sub(1) < 2 {
            return;
        }
        let obj = *(p58.add(0x28) as *const *const u8);
        if (obj as usize) < 0x10000 {
            return;
        }
        if kind == 6 {
            prefetch_t0(obj);
        } else {
            prefetch_t0(obj.add(0xE4));
            prefetch_t0(obj.add(0x125));
        }
    }
}

const _: () = assert!(0x10 + 16 * SWISS_ENTRY_BYTES == SWISS_GROUP_BYTES);

/// Exact Murmur3 `fmix64` matching `crate::lookup::rt_swiss_fmix64`.
#[inline(always)]
fn swiss_fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    k ^= k >> 33;
    k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^= k >> 33;
    k
}

/// Inline read-only SwissTable home-group probe using a pre-hashed `(grp_ptr, tag)`.
///
/// Returns `Some(val_ptr)` strictly on an exact occupied tag+key hit in the home group,
/// bypassing `RT_SWISS_CACHE` TLS lookup, table header reloads, duplicate `fmix64` hashing,
/// and `rehash` fn-pointer setup. Returns `None` on any miss/collision so the caller falls
/// through to `crate::lookup::rt_swisstable_find_or_insert_direct`.
#[inline(always)]
unsafe fn swiss_probe_home_group(grp_ptr: *const u8, tag: u8, key: u64) -> Option<*mut u8> {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
    };
    unsafe {
        let ctrl = _mm_loadu_si128(grp_ptr.cast::<__m128i>());
        let eq = _mm_cmpeq_epi8(ctrl, _mm_set1_epi8(tag as i8));
        let mut match_mask = (_mm_movemask_epi8(eq) as u32) & 0xFFFF;
        while match_mask != 0 {
            let lane = match_mask.trailing_zeros() as usize;
            let entry = grp_ptr.add(0x10 + lane * SWISS_ENTRY_BYTES);
            if (entry as *const u64).read() == key {
                return Some(entry.add(8).cast_mut());
            }
            match_mask &= match_mask - 1;
        }
        None
    }
}

/// Non-faulting prefetch of the target SwissTable group control line (`0x790` stride).
#[inline(always)]
unsafe fn prefetch_swiss_group(group_count: u32, groups: *const u8, key: u64) {
    if group_count != 0 && (groups as usize) >= 0x10000 {
        let mask = group_count - 1;
        let g = ((swiss_fmix64(key) as u32) >> 7) & mask;
        // SAFETY: `prefetcht0` is a non-faulting x86 hint; `mask` bounds `g < group_count`.
        prefetch_t0(groups.wrapping_add((g as usize) * SWISS_GROUP_BYTES));
    }
}

#[inline(always)]
unsafe fn load_swiss_header(table: *const u8) -> (u32, *const u8) {
    // SAFETY: valid retail `1.0.2.1` SwissTable descriptor (`+0` group_count, `+8` groups ptr).
    unsafe { ((table as *const u32).read(), (table.add(8) as *const *const u8).read()) }
}

/// Two-stage software-pipelined Loop 5 collector (`PIPE = 8`, zero heap allocation).
///
/// Overlaps both dependent DRAM misses (`obj + 0x12E` and `tbl + idx * 0x44`),
/// deduplicates `items5` cache-line prefetches to 1 per 4 items, and stashes
/// `(idx, w)` in a stack ring so `items5[i]` and `obj + 0x12E` are never reloaded.
/// Emits items strictly in `0..count5` order (100% bit-exact with stock Loop 5).
unsafe fn loop5_collect_pipelined(
    items5: *const u8,
    count5: usize,
    tbl: *const u8,
    out: &mut Vec<RtBuildDispatchItem>,
) {
    let mut ring_idx = [0xFFFFu16; LOOP5_PIPE];
    let mut ring_w = [0u32; LOOP5_PIPE];

    let prime_s0 = count5.min(LOOP5_PIPE);
    for p in 0..prime_s0 {
        unsafe {
            if (p & 3) == 0 {
                prefetch_t0(items5.add(p * 16));
            }
            let obj = *(items5.add(p * 16) as *const *const u8);
            if (obj as usize) >= 0x10000 {
                prefetch_t0(obj.add(0x12E));
            }
        }
    }
    let prime_s1 = count5.min(4);
    for p in 0..prime_s1 {
        unsafe {
            let it = items5.add(p * 16);
            let obj = *(it as *const *const u8);
            let idx = *(obj.add(0x12E) as *const u16);
            let w = *(it.add(8) as *const u32);
            ring_idx[p & (LOOP5_PIPE - 1)] = idx;
            ring_w[p & (LOOP5_PIPE - 1)] = w;
            if idx != 0xFFFF {
                let rec = tbl.add(usize::from(idx) * LOOP5_REC_STRIDE);
                prefetch_t0(rec.add(0x28));
                prefetch_t0(rec.add(0x40));
            }
        }
    }

    out.reserve(count5);
    let base_out = out.as_mut_ptr();
    let mut out_len = out.len();

    for i in 0..count5 {
        unsafe {
            let s0 = i + LOOP5_PIPE;
            if s0 < count5 {
                if (s0 & 3) == 0 {
                    prefetch_t0(items5.add(s0 * 16));
                }
                let next_obj = *(items5.add(s0 * 16) as *const *const u8);
                if (next_obj as usize) >= 0x10000 {
                    prefetch_t0(next_obj.add(0x12E));
                }
            }
            let s1 = i + 4;
            if s1 < count5 {
                let it = items5.add(s1 * 16);
                let obj = *(it as *const *const u8);
                let idx = *(obj.add(0x12E) as *const u16);
                let w = *(it.add(8) as *const u32);
                ring_idx[s1 & (LOOP5_PIPE - 1)] = idx;
                ring_w[s1 & (LOOP5_PIPE - 1)] = w;
                if idx != 0xFFFF {
                    let rec = tbl.add(usize::from(idx) * LOOP5_REC_STRIDE);
                    prefetch_t0(rec.add(0x28));
                    prefetch_t0(rec.add(0x40));
                }
            }

            let slot = i & (LOOP5_PIPE - 1);
            let idx = ring_idx[slot];
            if idx == 0xFFFF {
                continue;
            }
            let rec = tbl.add(usize::from(idx) * LOOP5_REC_STRIDE);
            let v3c = *(rec.add(0x3C) as *const u32);
            if (v3c >> 16) == 0xFFFF {
                continue;
            }
            let w = ring_w[slot];
            let (edx, r8d, r9d, a5_u32, gx) = pack_loop5_args(
                v3c,
                w,
                *(rec.add(0x28) as *const u32),
                *(rec.add(0x38) as *const u32),
                *(rec.add(0x40) as *const u32),
            );
            base_out.add(out_len).write(RtBuildDispatchItem {
                consts: [edx, r8d, r9d, a5_u32],
                groups_x: gx,
            });
            out_len += 1;
        }
    }
    // SAFETY: `out.reserve(count5)` ensured capacity for all `<= count5` emitted items.
    unsafe { out.set_len(out_len) };
}

#[inline]
fn pe_size_of_image(base: usize) -> Option<usize> {
    if base < 0x10000 {
        return None;
    }
    // SAFETY: caller provides the base of a mapped PE image.
    unsafe {
        if (base as *const u16).read() != 0x5A4D {
            return None;
        }
        let lfanew = ((base + 0x3C) as *const u32).read() as usize;
        if !(0x40..=0x1000).contains(&lfanew) {
            return None;
        }
        if ((base + lfanew) as *const u32).read() != 0x0000_4550 {
            return None;
        }
        Some(((base + lfanew + 0x50) as *const u32).read() as usize)
    }
}

fn verify_jump_table(bytes: &[u8]) -> bool {
    if bytes.len() != JUMP_TABLE_1021.len() * 4 {
        return false;
    }
    for (i, &expected) in JUMP_TABLE_1021.iter().enumerate() {
        let got = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        if got != expected {
            return false;
        }
    }
    true
}

/// Installs the opt-in native `build_b` (`RVA_BUILD_B`, `RVA 0x0326_0DB0`) detour if
/// `LARP_RECOMP_BUILD_B=1` is set and all retail 1.0.2.1 byte signatures match.
///
/// # Safety
/// Must be called before `spawn_main` starts title threads, while `base` points
/// to the mapped title PE image and its stub slab is still writable.
pub unsafe fn install(blake3_hex: &str, base: usize) -> bool {
    if !enabled() || !blake3_hex.starts_with(BUILD_1021) {
        return false;
    }
    let Some(size) = pe_size_of_image(base) else {
        tracing::warn!("larp-recomp::rt_build: invalid PE header, staying on stock build_b");
        return false;
    };
    if size < MIN_IMAGE_SIZE {
        tracing::warn!(size, need = MIN_IMAGE_SIZE, "larp-recomp::rt_build: image too small, staying on stock");
        return false;
    }
    // SAFETY: `size >= MIN_IMAGE_SIZE` covers all three slices inside the mapped image.
    let (l1_ok, epi_ok, jt_ok) = unsafe {
        let l1 = std::slice::from_raw_parts((base + RVA_LOOP1_HDR) as *const u8, LOOP1_HDR_1021.len());
        let epi = std::slice::from_raw_parts((base + RVA_EPILOGUE) as *const u8, EPILOGUE_1021.len());
        let jt = std::slice::from_raw_parts((base + RVA_JUMP_TABLE) as *const u8, JUMP_TABLE_1021.len() * 4);
        (l1 == LOOP1_HDR_1021, epi == EPILOGUE_1021, verify_jump_table(jt))
    };
    if !l1_ok || !epi_ok || !jt_ok {
        tracing::warn!(
            l1_ok,
            epi_ok,
            jt_ok,
            "larp-recomp::rt_build: retail 1.0.2.1 signature mismatch, staying on stock build_b"
        );
        return false;
    }
    crate::sync::init_base(base);
    IMAGE_BASE.store(base, Ordering::Release);
    let Some(mut pool) = DetourPool::new(base) else {
        tracing::warn!("larp-recomp::rt_build: failed to allocate detour pool, staying on stock build_b");
        return false;
    };
    let target = FunctionTarget {
        name: "rt_build_b",
        offset: RVA_BUILD_B,
        prologue: &PROLOGUE_1021,
        replacement: build_b_entry as *const () as usize,
    };
    // SAFETY: pre-launch single-threaded detour install on verified prologue.
    let status = unsafe { install_detour(base, size, &mut pool, &target) };
    pool.seal();
    if status == RecompStatus::Done {
        INSTALLED.store(true, Ordering::Release);
        tracing::info!(
            "larp-recomp::rt_build: installed native build_b at +0x0326_0DB0 (default ON; LARP_RECOMP_BUILD_B=0 disables)"
        );
        true
    } else {
        tracing::warn!(?status, "larp-recomp::rt_build: detour failed, staying on stock build_b");
        false
    }
}

#[repr(C, align(16))]
struct Align16([u32; 8]);

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoEntry {
    groups: usize,
    val: *mut u8,
    key: u64,
}

#[derive(Default)]
struct BuildBScratch {
    memo: Vec<MemoEntry>,
    l2_a: Vec<usize>,
    l2_b: Vec<usize>,
    l2_c: Vec<usize>,
    rehyd_a: Vec<usize>,
    rehyd_b: Vec<usize>,
    rehyd_c: Vec<usize>,
    blas_a: Vec<usize>,
    blas_b: Vec<usize>,
    blas_c: Vec<u8>,
    pso_buckets: Vec<PsoBucket>,
    batch_items: Vec<RtBuildDispatchItem>,
    batch_tail: Vec<RtBuildDispatchItem>,
}

impl BuildBScratch {
    const fn new() -> Self {
        Self {
            memo: Vec::new(),
            l2_a: Vec::new(),
            l2_b: Vec::new(),
            l2_c: Vec::new(),
            rehyd_a: Vec::new(),
            rehyd_b: Vec::new(),
            rehyd_c: Vec::new(),
            blas_a: Vec::new(),
            blas_b: Vec::new(),
            blas_c: Vec::new(),
            pso_buckets: Vec::new(),
            batch_items: Vec::new(),
            batch_tail: Vec::new(),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<BuildBScratch> = const { RefCell::new(BuildBScratch::new()) };
}

#[derive(Clone, Copy)]
struct PsoTable {
    pso_arr: *const usize,
    meta: *const u8,
    base_slot: u32,
}

impl PsoTable {
    #[inline(always)]
    unsafe fn load(base: usize, obj_rva: usize, idx_rva: usize) -> Self {
        unsafe {
            let obj = *((base + obj_rva) as *const *const u8);
            let idx = *((base + idx_rva) as *const u8) as usize;
            let desc = *(obj.add(0xC68) as *const *const u32);
            let pso_arr = *(obj.add(0xC60) as *const *const usize);
            let meta = *(obj.add(0xC70) as *const *const u8);
            // `bextr ecx, dword ptr [desc + 4*idx], 0x90f` (start=15, len=9).
            let base_slot = (desc.add(idx).read() >> 15) & 0x1FF;
            Self { pso_arr, meta, base_slot }
        }
    }

    #[inline(always)]
    unsafe fn lookup(self, offset: u32, byte_off: usize) -> usize {
        unsafe {
            let row = self.base_slot.wrapping_add(offset) as usize;
            let pso_idx = self.meta.add(row * 24 + byte_off).read() as usize;
            self.pso_arr.add(pso_idx).read()
        }
    }
}

/// Exact mapping of the Loop 1 jump table (`RVA_JUMP_TABLE`, `RVA 0x0675_6AF4`, `kind` `0..=10`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn select_loop1_pso_offset(
    kind: u32,
    word0: u32,
    flag_a: u8,
    flag_b: u8,
    d8e1: bool,
    has_p8: bool,
    w38: u32,
    d10: i32,
) -> u32 {
    let fa2 = u32::from(flag_a).wrapping_add(u32::from(flag_a));
    match kind {
        0 | 1 => {
            let mut r8 = fa2;
            if has_p8 {
                r8 |= w38 >> 31;
            }
            if flag_b != 0 {
                r8 = 4;
            }
            if kind == 0 && (w38 & 0x4000_0000) != 0 {
                r8 = 5;
            }
            if d8e1 { r8.wrapping_add(0x15) } else { r8 }
        }
        2 => {
            let mut edx = fa2.wrapping_add(0x0A);
            if has_p8 {
                edx |= w38 >> 31;
            }
            if d8e1 { edx.wrapping_add(0x15) } else { edx }
        }
        3 => if d8e1 { 0x23 } else { 0x0F },
        4 => if d8e1 { 0x24 } else { 0x10 },
        5 => if d8e1 { 0x25 } else { 0x11 },
        6 => {
            let edx = if d10 == -1 {
                0x12
            } else if (word0 & (1 << 11)) != 0 {
                fa2.wrapping_add(7)
            } else {
                fa2.wrapping_add(6)
            };
            if d8e1 && edx != 0x12 { edx.wrapping_add(0x15) } else { edx }
        }
        7 => 0x0E,
        9 => 0x13,
        10 => 0x14,
        _ => 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loop3Emit {
    Skip,
    Rehydrate(usize, usize, usize),
    Blas(usize, usize, u8),
}

/// Exact decision logic of Loop 3 (`RVA 0x0326_19BC..0x0326_1A90`).
#[inline(always)]
fn classify_loop3_item(r8d: u32, p18: usize, p20: usize, p28: usize, w40: u32) -> Loop3Emit {
    if (r8d & (1 << 9)) != 0 && p18 != 0 && p20 != 0 && (w40 & 0x4000) == 0 {
        return Loop3Emit::Rehydrate(p18, p20, p28);
    }
    let r10d = r8d & 0x30;
    let is_20 = r10d == 0x20;
    if p28 == 0 {
        return Loop3Emit::Skip;
    }
    if p18 == 0 && !(is_20 && p20 != 0) {
        return Loop3Emit::Skip;
    }
    if (w40 & 0x4000) != 0 {
        let mode = (r8d >> 4) & 3;
        if mode == 0 || mode == 3 {
            return Loop3Emit::Skip;
        }
    }
    let second = if is_20 && p20 != 0 { p20 } else { p18 };
    Loop3Emit::Blas(p28, second, u8::from(is_20))
}

/// Exact bit-packing of Loop 5 (`RVA 0x0326_1ED4..0x0326_1F30`).
#[inline(always)]
fn pack_loop5_args(v3c: u32, w: u32, w28: u32, w38: u32, w40: u32) -> (u32, u32, u32, u32, u32) {
    let lo = v3c & 0xFFFF;
    let hi = v3c >> 16;
    let edx = hi | (w << 16);
    let r8d = ((w28 & !3) << 29) | (w & 0x7FFF_0000) | lo;
    let a5 = w38 & 0x7FFF_FFFF;
    let gx = (w >> 16).wrapping_add(0x1F) >> 5;
    (edx, r8d, w40, a5, gx)
}

#[cfg(test)]
#[inline(always)]
fn elide_pso(last: &mut usize, next: usize) -> bool {
    if next != 0 && *last == next {
        true
    } else {
        *last = next;
        false
    }
}

#[inline(always)]
unsafe fn is_mode_1_or_2(ctx: *mut u8) -> bool {
    unsafe {
        let inner = *(ctx.add(8) as *const *const u8);
        inner.add(0x12295).read().wrapping_sub(1) <= 1
    }
}

#[inline(always)]
unsafe fn swiss_table_ptr(base: usize, tidx: usize, flag: u8) -> *mut u8 {
    let root = if flag == 1 { RVA_SWISS_A } else { RVA_SWISS_B };
    (base + root + (tidx << 4)) as *mut u8
}

#[inline(always)]
unsafe fn swiss_lookup(base: usize, tidx: usize, flag: u8, item: *const u8) -> (*mut u8, *mut u8) {
    unsafe {
        let table = swiss_table_ptr(base, tidx, flag);
        let key = *(item as *const u64);
        crate::lookup::rt_swisstable_find_or_insert_direct(base, table, flag == 1, key)
    }
}

#[inline(always)]
unsafe fn vtbl_fn<T: Copy>(obj: *const u8, off: usize) -> T {
    unsafe {
        let vtbl = *(obj as *const *const u8);
        *(vtbl.add(off) as *const T)
    }
}

extern "win64" fn build_b_entry(
    ctx: *mut u8,
    a2: *const u8,
    a3: *const u8,
    a4: *const u8,
    a5: *const u8,
) {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            // SAFETY: verified retail 1.0.2.1 title image and valid caller pointers.
            unsafe { build_b_impl(base, ctx, a2, a3, a4, a5, &mut scratch) };
        } else {
            let mut local = BuildBScratch::default();
            // SAFETY: same as above (defensive re-entrancy fallback).
            unsafe { build_b_impl(base, ctx, a2, a3, a4, a5, &mut local) };
        }
    });
}

unsafe fn build_b_impl(
    base: usize,
    ctx: *mut u8,
    a2: *const u8,
    a3: *const u8,
    a4: *const u8,
    a5: *const u8,
    scratch: &mut BuildBScratch,
) {
    unsafe {
        let call_marker_begin: unsafe extern "win64" fn(*mut u8, u32) = std::mem::transmute(base + FN_04FA_7A70);
        let call_marker_end: unsafe extern "win64" fn(*mut u8) = std::mem::transmute(base + FN_04FA_7A90);
        let call_0007_5420: unsafe extern "win64" fn() -> usize = std::mem::transmute(base + FN_0007_5420);
        let call_04e3_e340: unsafe extern "win64" fn(u32) -> u8 = std::mem::transmute(base + FN_04E3_E340);
        let call_04e6_cf90: unsafe extern "win64" fn(*const u8) -> u32 = std::mem::transmute(base + FN_04E6_CF90);
        let call_055d_b994: unsafe extern "win64" fn() = std::mem::transmute(base + FN_055D_B994);

        type VtSetPso = unsafe extern "win64" fn(*mut u8, usize);
        type Vt70 = unsafe extern "win64" fn(*mut u8, u32, u32, u32, u32);
        type Vt78 = unsafe extern "win64" fn(*mut u8, u32, u32, u32);
        type Vt80 = unsafe extern "win64" fn(*mut u8, u32, u32);
        type Vt88 = unsafe extern "win64" fn(*mut u8, u32);
        type Vt90 = unsafe extern "win64" fn(*mut u8, u32, usize);
        type VtB8 = unsafe extern "win64" fn(*mut u8, u32, *const u8, u32);
        type VtF0 = unsafe extern "win64" fn(*mut u8, u32, usize, usize, usize);
        type Vt160 = unsafe extern "win64" fn(*mut u8, u32, u32, u32);
        type Vt1B0 = unsafe extern "win64" fn(*mut u8, usize, u16);
        type Vt298 = unsafe extern "win64" fn(*mut u8, usize);
        type Vt2E0 = unsafe extern "win64" fn(
            *mut u8,
            *const usize,
            *const usize,
            *const u8,
            u32,
            usize,
            usize,
            u8,
        );
        type Vt2E8 = unsafe extern "win64" fn(*mut u8, *const usize, *const usize, *const usize, u32);

        // --- Prologue / initial bindings (RVA 0x0326_0DB0..0x0326_1032) ---
        emit_stage(STAGE_PRE);
        call_marker_begin(*(ctx.add(8) as *const *mut u8), 0x33);

        let mut buf = Align16([0u32; 8]);
        buf.0[..4].copy_from_slice(&*((base + RVA_840_D8D0) as *const [u32; 4]));
        let tls = crate::sync::current_title_tls_block();
        if tls.add(8).read() == 0 {
            call_055d_b994();
        }
        let xor_mask = *((base + RVA_NEG_ZERO_MASK) as *const u32);
        let tls_obj = *(tls.add(0x12B8) as *const *const u8);
        let vec_e0 = *(tls_obj.add(0xE0) as *const [u32; 4]);
        for k in 0..4 {
            buf.0[4 + k] = vec_e0[k] ^ xor_mask;
        }
        let slot_b8 = u32::from(*((base + RVA_840_63C8) as *const u16));
        vtbl_fn::<VtB8>(ctx, 0xB8)(ctx, slot_b8, buf.0.as_ptr().cast::<u8>(), 0x20);

        let rdi_dc78 = *((base + RVA_840_DC78) as *const usize);
        if rdi_dc78 != 0 {
            let stride: usize = if *((base + RVA_842_07D8) as *const u8) != 0 { 0x10000 } else { 0x6000 };
            // Retail `RVA 0x0007_51B0` is `movzx eax, byte ptr [RVA_FLAG_D8E1]; inc eax; ret`.
            let fi = usize::from(*((base + RVA_FLAG_D8E1) as *const u8)) + 1;
            let slot_f0 = u32::from(*((base + RVA_840_63C6) as *const u16));
            vtbl_fn::<VtF0>(ctx, 0xF0)(ctx, slot_f0, rdi_dc78, fi.wrapping_mul(stride), 0x40);
        }

        let call_04e3_e310: unsafe extern "win64" fn() -> usize = std::mem::transmute(base + FN_04E3_E310);
        let rbx_res = call_04e3_e310();
        let dcb8_arr = *((base + RVA_840_DCB8) as *const *const *const u8);
        let dcb8_idx = call_04e6_cf90(dcb8_arr.cast::<u8>()) as usize;
        let rdi_res = *((*dcb8_arr.add(dcb8_idx)).add(0x28) as *const usize);

        if is_mode_1_or_2(ctx) {
            vtbl_fn::<Vt1B0>(ctx, 0x200)(ctx, *((base + RVA_842_07C0) as *const usize), 5);
            vtbl_fn::<Vt1B0>(ctx, 0x1F0)(ctx, *((base + RVA_842_07C8) as *const usize), 5);
            vtbl_fn::<Vt298>(ctx, 0x298)(ctx, rbx_res);
            vtbl_fn::<Vt298>(ctx, 0x298)(ctx, rdi_res);
        }
        vtbl_fn::<Vt90>(ctx, 0x90)(
            ctx,
            u32::from(*((base + RVA_840_63C2) as *const u16)),
            *((base + RVA_842_07B8) as *const usize),
        );
        vtbl_fn::<Vt90>(ctx, 0xD0)(ctx, u32::from(*((base + RVA_7C1_73B0) as *const u16)), rbx_res);
        if *((base + RVA_FLAG_D8E1) as *const u8) == 1 {
            let call_0003_7930: unsafe extern "win64" fn(u32) -> usize = std::mem::transmute(base + FN_0003_7930);
            let t = call_0003_7930(0);
            vtbl_fn::<Vt298>(ctx, 0x298)(ctx, t);
            vtbl_fn::<Vt90>(ctx, 0xD0)(ctx, u32::from(*((base + RVA_7C1_73B4) as *const u16)), t);
        }
        vtbl_fn::<Vt90>(ctx, 0xD0)(ctx, u32::from(*((base + RVA_840_DACC) as *const u16)), rdi_res);

        // --- Loop 1 (RVA 0x0326_1032..0x0326_171D) ---
        emit_stage(STAGE_L1);
        let count1 = *((base + RVA_ITEMS_634C) as *const u32) as usize;
        let mut memo_ptr1 = 0usize;
        let mut memo_count1 = 0usize;
        let mut memo_tidx1 = 0u32;
        if count1 != 0 {
            let items1 = *((base + RVA_ITEMS_6350) as *const *const u8);
            memo_ptr1 = items1 as usize;
            memo_count1 = count1;
            let mut tidx = *((base + RVA_TABLE_IDX) as *const u32);
            memo_tidx1 = tidx;
            let mut d8e1 = *((base + RVA_FLAG_D8E1) as *const u8) != 0;
            scratch.memo.clear();
            scratch.memo.reserve(count1);
            let mut pso_tbl = PsoTable::load(base, RVA_PSO_L1_OBJ, RVA_PSO_L1_IDX);
            let mut prefix_sum = 0u32;
            let batch_cb = batch_dispatch_cb();
            let mut batcher = RtBuildPsoGroupBatcher::new(&mut scratch.pso_buckets, &mut scratch.batch_tail);

            let mut tbl_a = swiss_table_ptr(base, tidx as usize, 1);
            let mut tbl_b = swiss_table_ptr(base, tidx as usize, 0);
            let (mut gc_a, mut grp_a) = load_swiss_header(tbl_a);
            let (mut gc_b, mut grp_b) = load_swiss_header(tbl_b);

            let memo_ptr = scratch.memo.as_mut_ptr();
            let mut ring_ctrl = [L1CtrlSlot::EMPTY; L1_CTRL_PIPE];
            let mut ring_val = [L1ValSlot::EMPTY; LOOP1_PIPE];
            let mut ring_p58 = [(std::ptr::null::<u8>(), std::ptr::null::<u8>()); L1_DEP_PIPE];
            let prime_l1 = |p: usize,
                            gc_a: u32,
                            grp_a: *const u8,
                            gc_b: u32,
                            grp_b: *const u8,
                            rc: &mut [L1CtrlSlot; L1_CTRL_PIPE]| {
                let slot = l1_ctrl_slot(p);
                if p < count1 {
                    let pf_it = items1.add(p * 16);
                    let pf_key = *(pf_it as *const u64);
                    let (gc, grp) = if pf_it.add(8).read() == 1 {
                        (gc_a, grp_a)
                    } else {
                        (gc_b, grp_b)
                    };
                    if gc != 0 && (grp as usize) >= 0x10000 {
                        let h = swiss_fmix64(pf_key);
                        let g = ((h as u32) >> 7) & (gc - 1);
                        let gp = grp.add((g as usize) * SWISS_GROUP_BYTES);
                        prefetch_t0(gp);
                        rc[slot] = L1CtrlSlot {
                            grp: gp,
                            tbl_grp: grp,
                            tag: (h as u8) & 0x7F,
                            key: pf_key,
                        };
                    } else {
                        rc[slot] = L1CtrlSlot::EMPTY;
                    }
                } else {
                    rc[slot] = L1CtrlSlot::EMPTY;
                }
            };
            for p in 0..count1.min(L1_CTRL_PIPE) {
                prime_l1(p, gc_a, grp_a, gc_b, grp_b, &mut ring_ctrl);
            }

            for i in 0..count1 {
                let ctrl_cur = ring_ctrl[l1_ctrl_slot(i)];
                let val_cur = ring_val[l1_entry_slot(i)];

                // Lookahead stage 1 (`i + 1`): prefetch `p58->0x28` (`sub`/`obj`).
                let (v1, p58_1) = ring_p58[l1_dep_slot(i + 1)];
                l1_prefetch_obj(v1, p58_1);

                // Lookahead stage 2 (`i + 2`): read `r12->0x58` / `r12->0x28` and prefetch targets.
                let v2 = ring_val[l1_entry_slot(i + L1_DEP_PIPE)].val;
                ring_p58[l1_dep_slot(i)] = l1_prefetch_dep(v2);

                // Lookahead stage 3 (`i + 4`): probe prefetched SwissTable ctrl group (read-only)
                // and prefetch both cache lines of entry `r12` (`+0x00` and `+0x58`).
                let ctrl_4 = ring_ctrl[l1_ctrl_slot(i + LOOP1_PIPE)];
                if !ctrl_4.grp.is_null()
                    && let Some(v4) = swiss_probe_home_group(ctrl_4.grp, ctrl_4.tag, ctrl_4.key)
                {
                    prefetch_t0(v4);
                    prefetch_t0(v4.add(0x58));
                    ring_val[l1_entry_slot(i)] = L1ValSlot {
                        val: v4,
                        tbl_grp: ctrl_4.tbl_grp,
                        key: ctrl_4.key,
                    };
                } else {
                    ring_val[l1_entry_slot(i)] = L1ValSlot::EMPTY;
                }

                // Lookahead stage 4 (`i + 8`): prefetch SwissTable ctrl group (`items1[i + 12]` every 4 items).
                if (i & 3) == 0 && i + L1_CTRL_PIPE + 4 < count1 {
                    prefetch_t0(items1.add((i + L1_CTRL_PIPE + 4) * 16));
                }
                prime_l1(i + L1_CTRL_PIPE, gc_a, grp_a, gc_b, grp_b, &mut ring_ctrl);

                let item = items1.add(i * 16);
                let flag = item.add(8).read();
                let key = *(item as *const u64);
                let is_a = flag == 1;
                let (tbl, cur_grp) = if is_a { (tbl_a, grp_a) } else { (tbl_b, grp_b) };
                let (groups_usize, r12) = if !val_cur.val.is_null()
                    && val_cur.tbl_grp == cur_grp
                    && val_cur.key == key
                    && *(val_cur.val.sub(8) as *const u64) == key
                {
                    (cur_grp as usize, val_cur.val)
                } else if !ctrl_cur.grp.is_null()
                    && ctrl_cur.tbl_grp == cur_grp
                    && ctrl_cur.key == key
                    && let Some(val) = swiss_probe_home_group(ctrl_cur.grp, ctrl_cur.tag, key)
                {
                    (cur_grp as usize, val)
                } else {
                    let (groups, val) =
                        crate::lookup::rt_swisstable_find_or_insert_direct(base, tbl, is_a, key);
                    if groups as *const u8 != cur_grp {
                        let hdr = load_swiss_header(tbl);
                        if is_a {
                            gc_a = hdr.0;
                            grp_a = hdr.1;
                        } else {
                            gc_b = hdr.0;
                            grp_b = hdr.1;
                        }
                        ring_val = [L1ValSlot::EMPTY; LOOP1_PIPE];
                        ring_p58 = [(std::ptr::null(), std::ptr::null()); L1_DEP_PIPE];
                        for p in (i + 1)..(i + 1 + L1_CTRL_PIPE) {
                            prime_l1(p, gc_a, grp_a, gc_b, grp_b, &mut ring_ctrl);
                        }
                    }
                    (groups as usize, val)
                };
                // SAFETY: `scratch.memo.reserve(count1)` guarantees capacity for all `0..count1` writes.
                memo_ptr.add(i).write(MemoEntry { groups: groups_usize, val: r12, key });

                let p58 = *(r12.add(0x58) as *const *const u8);
                if p58.is_null() {
                    continue;
                }
                let word0 = *(r12 as *const u32);
                let count44 = *(r12.add(0x44) as *const u32);
                let kind0 = word0 & 0xF;
                let r14d = if kind0 == 0xA { count44 / 3 } else { count44 };

                let (flag_a, flag_b, ran_slow) = if kind0.wrapping_sub(1) < 2 {
                    let mut found = 0u8;
                    let mut cur58 = p58;
                    let mut p28 = *(r12.add(0x28) as *const *const u8);
                    let mut limit = (*(p28.add(0x18) as *const u32) & 0x7FFF_FFFF) as usize;
                    let mut k = 0usize;
                    while k < limit {
                        let id = *(cur58.add(0x38 + k * 0x48) as *const u32) & 0x3FFF_FFFF;
                        if id != 0 {
                            if call_04e3_e340(id) != 0 {
                                found = 1;
                                break;
                            }
                            cur58 = *(r12.add(0x58) as *const *const u8);
                            p28 = *(r12.add(0x28) as *const *const u8);
                            limit = (*(p28.add(0x18) as *const u32) & 0x7FFF_FFFF) as usize;
                        }
                        k += 1;
                    }
                    (found, 0u8, false)
                } else if kind0 == 6 {
                    let sub = *(p58.add(0x28) as *const *const u8);
                    type Vt128 = unsafe extern "win64" fn(*const u8) -> *const u8;
                    let di = vtbl_fn::<Vt128>(sub, 0x128)(sub);
                    let mut found = 0u8;
                    let mut cur58 = p58;
                    let mut p28 = *(r12.add(0x28) as *const *const u8);
                    let mut limit_k = (*(p28.add(0x18) as *const u32) & 0x7FFF_FFFF) as usize;
                    let mut di_limit = u32::from(*(di.add(0x118) as *const u16));
                    let mut di_arr = *(di.add(0x110) as *const *const u32);
                    let mut k = 0usize;
                    while k < limit_k {
                        // `bextr ecx, dword ptr [cur58 + 0x30 + k*0x48], 0x811` (start=17, len=8).
                        let idx = (*(cur58.add(0x30 + k * 0x48) as *const u32) >> 17) & 0xFF;
                        if idx < di_limit {
                            let id = di_arr.add(idx as usize).read();
                            if id != 0 {
                                if call_04e3_e340(id) != 0 {
                                    found = 1;
                                    break;
                                }
                                cur58 = *(r12.add(0x58) as *const *const u8);
                                p28 = *(r12.add(0x28) as *const *const u8);
                                limit_k = (*(p28.add(0x18) as *const u32) & 0x7FFF_FFFF) as usize;
                                di_limit = u32::from(*(di.add(0x118) as *const u16));
                                di_arr = *(di.add(0x110) as *const *const u32);
                            }
                        }
                        k += 1;
                    }
                    (found, 0u8, false)
                } else {
                    let obj = *(p58.add(0x28) as *const *const u8);
                    if obj.is_null() {
                        (0u8, 0u8, false)
                    } else {
                        let id = *(obj.add(0xE4) as *const u32);
                        let b12a = obj.add(0x12A).read();
                        let fa = if id != 0 { call_04e3_e340(id) } else { 0 };
                        let fb = (b12a >> 4) & 1;
                        let b125 = obj.add(0x125).read() as i8;
                        let b126 = obj.add(0x126).read();
                        let mut slow = false;
                        if b125 < 0 || (b126 & 2) != 0 {
                            // Flush any prior grouped dispatches strictly BEFORE `call_0326_1fb0`
                            // mutates `ctx` bindings or emits side-effecting commands.
                            batcher.flush(|run_pso, run_items, run_tail| {
                                emit_anchored_run(base, ctx, run_pso, run_items, run_tail, batch_cb);
                            });
                            type Vt58 = unsafe extern "win64" fn(*const u8, *mut u32);
                            let mut tmp_id = 0u32;
                            vtbl_fn::<Vt58>(obj, 0x58)(obj, &mut tmp_id);
                            let call_04e9_29d0: unsafe extern "win64" fn(u32) -> usize =
                                std::mem::transmute(base + FN_04E9_29D0);
                            let res = call_04e9_29d0(tmp_id);
                            let mut arg = if res != 0 { *(res.wrapping_add(0x60) as *const usize) } else { 0 };
                            if (b126 & 2) != 0 {
                                let d = *((base + RVA_999_EF14) as *const u32);
                                let call_04e8_f430: unsafe extern "win64" fn(usize, u32) -> usize =
                                    std::mem::transmute(base + FN_04E8_F430);
                                let alt = call_04e8_f430(res.wrapping_add(0x10), d);
                                if alt != 0 {
                                    arg = *(alt.wrapping_add(8) as *const usize);
                                }
                            }
                            let call_0261_ddc0: unsafe extern "win64" fn(usize) =
                                std::mem::transmute(base + FN_0261_DDC0);
                            let call_0326_1fb0: unsafe extern "win64" fn(*mut u8, usize) =
                                std::mem::transmute(base + FN_0326_1FB0);
                            call_0261_ddc0(arg);
                            call_0326_1fb0(ctx, arg);
                            slow = true;
                        }
                        (fa, fb, slow)
                    }
                };

                let (kind, p58_now) = if ran_slow {
                    pso_tbl = PsoTable::load(base, RVA_PSO_L1_OBJ, RVA_PSO_L1_IDX);
                    tidx = *((base + RVA_TABLE_IDX) as *const u32);
                    tbl_a = swiss_table_ptr(base, tidx as usize, 1);
                    tbl_b = swiss_table_ptr(base, tidx as usize, 0);
                    (gc_a, grp_a) = load_swiss_header(tbl_a);
                    (gc_b, grp_b) = load_swiss_header(tbl_b);
                    ring_val = [L1ValSlot::EMPTY; LOOP1_PIPE];
                    ring_p58 = [(std::ptr::null(), std::ptr::null()); L1_DEP_PIPE];
                    for p in (i + 1)..(i + 1 + L1_CTRL_PIPE) {
                        prime_l1(p, gc_a, grp_a, gc_b, grp_b, &mut ring_ctrl);
                    }
                    d8e1 = *((base + RVA_FLAG_D8E1) as *const u8) != 0;
                    ((*(r12 as *const u32)) & 0xF, *(r12.add(0x58) as *const *const u8))
                } else {
                    (kind0, p58)
                };

                let has_p8 = *(p58_now.add(8) as *const usize) != 0;
                let w38 = *(p58_now.add(0x38) as *const u32);
                let d10 = *(p58_now.add(0x10) as *const i32);
                let pso_off = select_loop1_pso_offset(kind, word0, flag_a, flag_b, d8e1, has_p8, w38, d10);
                let pso = pso_tbl.lookup(pso_off, 5);
                let groups_x = r14d.wrapping_add(0x1F) >> 5;
                let dil = u32::from(d8e1);
                let r9d = dil + 2 * u32::from(kind == 1);
                let cur28 = *(r12.add(0x28) as *const *const u8);
                let a5_u32 = *(p58_now.add(0x30) as *const u32);
                let r8d = *(cur28.add(0x18) as *const u32) & 0x7FFF_FFFF;

                if ran_slow {
                    let cur_pso = *(*(ctx.add(8) as *const *const usize)).add(2);
                    if cur_pso != pso {
                        vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso);
                    }
                    vtbl_fn::<Vt70>(ctx, 0x70)(ctx, prefix_sum, r8d, r9d, a5_u32);
                    vtbl_fn::<Vt160>(ctx, 0x160)(ctx, groups_x, 1, 1);
                    let step = *((*(r12.add(0x28) as *const *const u8)).add(0x18) as *const u32);
                    prefix_sum = prefix_sum.wrapping_add(step & 0x7FFF_FFFF);
                } else if batch_cb.is_some() {
                    batcher.push(
                        pso,
                        RtBuildDispatchItem {
                            consts: [prefix_sum, r8d, r9d, a5_u32],
                            groups_x,
                        },
                    );
                    prefix_sum = prefix_sum.wrapping_add(r8d);
                } else {
                    let cur_pso = *(*(ctx.add(8) as *const *const usize)).add(2);
                    if cur_pso != pso {
                        vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso);
                    }
                    vtbl_fn::<Vt70>(ctx, 0x70)(ctx, prefix_sum, r8d, r9d, a5_u32);
                    vtbl_fn::<Vt160>(ctx, 0x160)(ctx, groups_x, 1, 1);
                    let step = *((*(r12.add(0x28) as *const *const u8)).add(0x18) as *const u32);
                    prefix_sum = prefix_sum.wrapping_add(step & 0x7FFF_FFFF);
                }
            }
            // SAFETY: every index `0..count1` was initialized before the `p58.is_null()` skip.
            scratch.memo.set_len(count1);
            batcher.flush(|run_pso, run_items, run_tail| {
                emit_anchored_run(base, ctx, run_pso, run_items, run_tail, batch_cb);
            });
        }

        // Post-Loop-1 fixed dispatches + marker end (RVA 0x0326_1522..0x0326_171D).
        if is_mode_1_or_2(ctx) {
            vtbl_fn::<Vt1B0>(ctx, 0x200)(ctx, *((base + RVA_840_6380) as *const usize), 5);
            vtbl_fn::<Vt1B0>(ctx, 0x200)(ctx, *((base + RVA_840_6390) as *const usize), 5);
        }
        if *((base + RVA_DISP_D8F0) as *const u32) != 0 {
            vtbl_fn::<Vt90>(ctx, 0x90)(ctx, u32::from(*((base + RVA_840_63CC) as *const u16)), *((base + RVA_840_6388) as *const usize));
            let pso = PsoTable::load(base, RVA_PSO_FIX_OBJ, RVA_PSO_FIX_IDX).lookup(0, 5);
            vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso);
            let r9d = u32::from(*((*((base + RVA_840_6380) as *const *const u8)).add(0xC) as *const u16)) & 0xFFF;
            vtbl_fn::<Vt78>(ctx, 0x78)(ctx, 0, *((base + RVA_840_C814) as *const u32), r9d);
            let gx = (*((base + RVA_DISP_D8F0) as *const u32)).wrapping_add(0x3F) >> 6;
            vtbl_fn::<Vt160>(ctx, 0x160)(ctx, gx, 1, 1);
        }
        if *((base + RVA_DISP_D8F4) as *const u32) != 0 {
            vtbl_fn::<Vt90>(ctx, 0x90)(ctx, u32::from(*((base + RVA_840_63CE) as *const u16)), *((base + RVA_840_6398) as *const usize));
            let pso = PsoTable::load(base, RVA_PSO_FIX_OBJ, RVA_PSO_FIX_IDX).lookup(0, 0x1D);
            vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso);
            vtbl_fn::<Vt80>(ctx, 0x80)(ctx, 0, *((base + RVA_840_C814) as *const u32));
            let gx = (*((base + RVA_DISP_D8F4) as *const u32)).wrapping_add(0x3F) >> 6;
            vtbl_fn::<Vt160>(ctx, 0x160)(ctx, gx, 1, 1);
        }
        call_marker_end(*(ctx.add(8) as *const *mut u8));

        // --- Loop 2 (RVA 0x0326_171D..0x0326_186E) ---
        emit_stage(STAGE_L2);
        let count2 = *((base + RVA_ITEMS_635C) as *const u32) as usize;
        if count2 != 0 {
            scratch.l2_a.clear();
            scratch.l2_b.clear();
            scratch.l2_c.clear();
            scratch.l2_a.reserve(count2);
            scratch.l2_b.reserve(count2);
            scratch.l2_c.reserve(count2);
            let items2 = *((base + RVA_ITEMS_6360) as *const *const u8);
            let tidx2 = *((base + RVA_TABLE_IDX) as *const u32) as usize;
            let tbl2_a = swiss_table_ptr(base, tidx2, 1);
            let tbl2_b = swiss_table_ptr(base, tidx2, 0);
            let (mut gc2_a, mut grp2_a) = load_swiss_header(tbl2_a);
            let (mut gc2_b, mut grp2_b) = load_swiss_header(tbl2_b);
            for i in 0..count2 {
                if (i & 3) == 0 && i + 8 < count2 {
                    prefetch_t0(items2.add((i + 8) * 16));
                }
                if i + 4 < count2 {
                    let pf_it = items2.add((i + 4) * 16);
                    let pf_key = *(pf_it as *const u64);
                    if pf_it.add(8).read() == 1 {
                        prefetch_swiss_group(gc2_a, grp2_a, pf_key);
                    } else {
                        prefetch_swiss_group(gc2_b, grp2_b, pf_key);
                    }
                }
                let item = items2.add(i * 16);
                let flag = item.add(8).read();
                let key = *(item as *const u64);
                let is_a = flag == 1;
                let (tbl, cur_grp) = if is_a { (tbl2_a, grp2_a) } else { (tbl2_b, grp2_b) };
                let (groups, val) =
                    crate::lookup::rt_swisstable_find_or_insert_direct(base, tbl, is_a, key);
                if groups as *const u8 != cur_grp {
                    let hdr = load_swiss_header(tbl);
                    if is_a {
                        gc2_a = hdr.0;
                        grp2_a = hdr.1;
                    } else {
                        gc2_b = hdr.0;
                        grp2_b = hdr.1;
                    }
                }
                let p28 = *(val.add(0x28) as *const usize);
                if p28 == 0 {
                    continue;
                }
                let p18 = *(val.add(0x18) as *const usize);
                if p18 == 0 {
                    continue;
                }
                let p20 = *(val.add(0x20) as *const usize);
                if p20 == 0 {
                    continue;
                }
                let b41 = val.add(0x41).read();
                if (b41 & 0x80) != 0 {
                    continue;
                }
                let p38 = *(val.add(0x38) as *const u64) & 0x0000_FFFF_FFFF_FFFF;
                scratch.l2_a.push(p18);
                scratch.l2_b.push(p20);
                scratch.l2_c.push(p38 as usize);
                val.add(0x41).write(b41 | 0x80);
            }
            emit_stage(STAGE_RT_2E8);
            vtbl_fn::<Vt2E8>(ctx, 0x2E8)(
                ctx,
                scratch.l2_a.as_ptr(),
                scratch.l2_b.as_ptr(),
                scratch.l2_c.as_ptr(),
                scratch.l2_a.len() as u32,
            );
        }

        // --- Loop 3 (RVA 0x0326_186E..0x0326_1B92) ---
        emit_stage(STAGE_L3);
        let obj_7b0 = *((base + RVA_842_07B0) as *const *const u8);
        *((base + RVA_842_07F8) as *mut usize) = *(obj_7b0.add(0x18) as *const usize);
        let count3 = *((base + RVA_ITEMS_634C) as *const u32) as usize;
        if count3 != 0 || *((base + RVA_FLAG_D8E4) as *const u8) == 0 {
            scratch.rehyd_a.clear();
            scratch.rehyd_b.clear();
            scratch.rehyd_c.clear();
            scratch.rehyd_a.reserve(count3);
            scratch.rehyd_b.reserve(count3);
            scratch.rehyd_c.reserve(count3);
            scratch.blas_a.clear();
            scratch.blas_b.clear();
            scratch.blas_c.clear();
            scratch.blas_a.reserve(count3 + 2);
            scratch.blas_b.reserve(count3 + 2);
            scratch.blas_c.reserve(count3 + 2);

            // Loop 3 never invokes any function that mutates `items_6350`, `table_idx`, or
            // SwissTable A/B `groups` unless a memo-miss fallback triggers `swiss_lookup`
            // (which could rehash); hoist invariant pointers outside the hot loop and only
            // refresh `groups_a`/`groups_b` on the cold miss path.
            let items3 = *((base + RVA_ITEMS_6350) as *const *const u8);
            let tidx3 = *((base + RVA_TABLE_IDX) as *const u32);
            let memo_ok = count3 == memo_count1
                && items3 as usize == memo_ptr1
                && tidx3 == memo_tidx1
                && count3 <= scratch.memo.len();
            let mut groups_a = *(swiss_table_ptr(base, tidx3 as usize, 1).add(8) as *const usize);
            let mut groups_b = *(swiss_table_ptr(base, tidx3 as usize, 0).add(8) as *const usize);

            for i in 0..count3 {
                if (i & 3) == 0 && i + 8 < count3 {
                    prefetch_t0(items3.add((i + 8) * 16));
                }
                if memo_ok && i + 4 < count3 {
                    let pf_val = scratch.memo[i + 4].val;
                    prefetch_t0(pf_val.wrapping_sub(8));
                    prefetch_t0(pf_val.wrapping_add(0x40));
                }
                let item = items3.add(i * 16);
                let flag = item.add(8).read();
                let key = *(item as *const u64);
                let val = if memo_ok {
                    let m = scratch.memo[i];
                    let cur_groups = if flag == 1 { groups_a } else { groups_b };
                    if cur_groups != 0
                        && m.groups == cur_groups
                        && m.key == key
                        && *(m.val.sub(8) as *const u64) == key
                    {
                        m.val
                    } else {
                        let (new_groups, v) = swiss_lookup(base, tidx3 as usize, flag, item);
                        if flag == 1 {
                            groups_a = new_groups as usize;
                        } else {
                            groups_b = new_groups as usize;
                        }
                        v
                    }
                } else {
                    swiss_lookup(base, tidx3 as usize, flag, item).1
                };
                let r8d = *(val as *const u32);
                let p18 = *(val.add(0x18) as *const usize);
                let p20 = *(val.add(0x20) as *const usize);
                let p28 = *(val.add(0x28) as *const usize);
                let w40 = *(val.add(0x40) as *const u32);
                match classify_loop3_item(r8d, p18, p20, p28, w40) {
                    Loop3Emit::Skip => {}
                    Loop3Emit::Rehydrate(a, b, c) => {
                        scratch.rehyd_a.push(a);
                        scratch.rehyd_b.push(b);
                        scratch.rehyd_c.push(c);
                        *(val.add(0x40) as *mut u32) = w40 | 0x4000;
                    }
                    Loop3Emit::Blas(a, b, c) => {
                        scratch.blas_a.push(a);
                        scratch.blas_b.push(b);
                        scratch.blas_c.push(c);
                        *(val.add(0x40) as *mut u32) = w40 | 0x4000;
                    }
                }
            }

            let mut blas_cnt = scratch.blas_a.len() as u32;
            // Retail `FN_0326_0D50` (`RVA 0x0326_0D50`) exits immediately when `[RVA_FLAG_D8E4] != 0`.
            if *((base + RVA_FLAG_D8E4) as *const u8) == 0 {
                let call_boot_append: unsafe extern "win64" fn(*mut usize, *mut usize, *mut u8, *mut u32) =
                    std::mem::transmute(base + FN_0326_0D50);
                call_boot_append(
                    scratch.blas_a.as_mut_ptr(),
                    scratch.blas_b.as_mut_ptr(),
                    scratch.blas_c.as_mut_ptr(),
                    &mut blas_cnt,
                );
            }
            let t0 = call_0007_5420();
            emit_stage(STAGE_RT_2E0_BLAS);
            vtbl_fn::<Vt2E0>(ctx, 0x2E0)(
                ctx,
                scratch.blas_a.as_ptr(),
                scratch.blas_b.as_ptr(),
                scratch.blas_c.as_ptr(),
                blas_cnt,
                *((base + RVA_842_07F8) as *const usize),
                t0,
                1,
            );
            emit_stage(STAGE_RT_2F0);
            vtbl_fn::<Vt2E8>(ctx, 0x2F0)(
                ctx,
                scratch.rehyd_a.as_ptr(),
                scratch.rehyd_b.as_ptr(),
                scratch.rehyd_c.as_ptr(),
                scratch.rehyd_a.len() as u32,
            );
            emit_stage(STAGE_L3);
        }

        let t1 = call_0007_5420();
        emit_stage(STAGE_RT_2E0_TLAS);
        vtbl_fn::<Vt2E0>(ctx, 0x2E0)(
            ctx,
            *(a2 as *const *const usize),
            *(a3 as *const *const usize),
            *(a4 as *const *const u8),
            *(a2.add(8) as *const u32),
            *((base + RVA_842_07F8) as *const usize),
            t1,
            0,
        );

        // --- Loop 4 (RVA 0x0326_1B92..0x0326_1CE2) ---
        emit_stage(STAGE_L4);
        let pso4 = PsoTable::load(base, RVA_PSO_L4_OBJ, RVA_PSO_L4_IDX).lookup(0, 5);
        let cur_pso4 = *(*(ctx.add(8) as *const *const usize)).add(2);
        if cur_pso4 != pso4 {
            vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso4);
        }
        let n4 = *(a5.add(8) as *const u32) as usize;
        if n4 != 0 {
            let arr4 = *(a5 as *const *const u8);
            let mode12 = is_mode_1_or_2(ctx);
            let slot_daca = u32::from(*((base + RVA_840_DACA) as *const u16));
            let slot_dace = u32::from(*((base + RVA_840_DACE) as *const u16));
            let vt_1f0 = vtbl_fn::<Vt1B0>(ctx, 0x1F0);
            let vt_90 = vtbl_fn::<Vt90>(ctx, 0x90);
            let vt_d0 = vtbl_fn::<Vt90>(ctx, 0xD0);
            let vt_88 = vtbl_fn::<Vt88>(ctx, 0x88);
            let vt_160 = vtbl_fn::<Vt160>(ctx, 0x160);
            for i4 in 0..n4 {
                if (i4 & 1) == 0 && i4 + 4 < n4 {
                    prefetch_t0(arr4.add((i4 + 4) * 0x18));
                }
                let e = arr4.add(i4 * 0x18);
                let r0 = *(e as *const usize);
                if mode12 {
                    vt_1f0(ctx, r0, 5);
                }
                vt_90(ctx, slot_daca, r0);
                vt_d0(ctx, slot_dace, *(e.add(8) as *const usize));
                let cnt = *(e.add(0x10) as *const u32);
                vt_88(ctx, cnt);
                vt_160(ctx, cnt.wrapping_add(0x3F) >> 6, 1, 1);
                if mode12 {
                    vt_1f0(ctx, r0, 3);
                }
            }
        }

        // --- Loop 5 (RVA 0x0326_1CE2..0x0326_1F9D) ---
        if *((base + RVA_FLAG_D8E3) as *const u8) != 0 {
            emit_stage(STAGE_L5);
            call_marker_begin(*(ctx.add(8) as *const *mut u8), 0);
            let pso5 = PsoTable::load(base, RVA_PSO_L5_OBJ, RVA_PSO_L5_IDX).lookup(0, 5);
            let cur_pso5 = *(*(ctx.add(8) as *const *const usize)).add(2);
            if cur_pso5 != pso5 {
                vtbl_fn::<VtSetPso>(ctx, 0x60)(ctx, pso5);
            }
            if is_mode_1_or_2(ctx) {
                vtbl_fn::<Vt1B0>(ctx, 0x1F0)(ctx, *((base + RVA_840_63A8) as *const usize), 5);
                vtbl_fn::<Vt1B0>(ctx, 0x1B0)(ctx, *((base + RVA_8D7_A9D0) as *const usize), 3);
                let arr = *((base + RVA_840_DCC0) as *const *const usize);
                let ai = call_04e6_cf90(arr.cast::<u8>()) as usize;
                vtbl_fn::<Vt1B0>(ctx, 0x1B0)(ctx, arr.add(ai).read(), 3);
            } else {
                if tls.add(8).read() == 0 {
                    call_055d_b994();
                }
                let obj = *(tls.add(0x12B8) as *const usize);
                let call_052a_0a00: unsafe extern "win64" fn(usize, *mut u8) =
                    std::mem::transmute(base + FN_052A_0A00);
                call_052a_0a00(obj, ctx);
            }
            vtbl_fn::<Vt90>(ctx, 0x90)(
                ctx,
                u32::from(*((base + RVA_856_268A) as *const u16)),
                *((base + RVA_840_63A8) as *const usize),
            );
            let arr = *((base + RVA_840_DCC0) as *const *const *const u8);
            let ai = call_04e6_cf90(arr.cast::<u8>()) as usize;
            vtbl_fn::<Vt90>(ctx, 0xD0)(
                ctx,
                u32::from(*((base + RVA_856_268C) as *const u16)),
                *((*arr.add(ai)).add(0x28) as *const usize),
            );
            let count5 = *((base + RVA_ITEMS_D894) as *const u32) as usize;
            if count5 != 0 {
                let items5 = *((base + RVA_ITEMS_D898) as *const *const u8);
                let tbl = *((base + RVA_840_6440) as *const *const u8);
                let batch_cb = batch_dispatch_cb();
                if batch_cb.is_some() {
                    scratch.batch_items.clear();
                    scratch.batch_items.reserve(count5);
                    loop5_collect_pipelined(items5, count5, tbl, &mut scratch.batch_items);
                    if !scratch.batch_items.is_empty() {
                        emit_anchored_run(
                            base,
                            ctx,
                            pso5,
                            &scratch.batch_items,
                            &mut scratch.batch_tail,
                            batch_cb,
                        );
                        scratch.batch_items.clear();
                    }
                } else {
                    for i in 0..count5 {
                        if (i & 3) == 0 && i + 8 < count5 {
                            prefetch_t0(items5.add((i + 8) * 16));
                        }
                        if i + 4 < count5 {
                            let next_obj = *(items5.add((i + 4) * 16) as *const *const u8);
                            if (next_obj as usize) >= 0x10000 {
                                prefetch_t0(next_obj.add(0x12E));
                            }
                        }
                        let it = items5.add(i * 16);
                        let obj = *(it as *const *const u8);
                        let idx = *(obj.add(0x12E) as *const u16);
                        if idx == 0xFFFF {
                            continue;
                        }
                        let rec = tbl.add(usize::from(idx) * LOOP5_REC_STRIDE);
                        let v3c = *(rec.add(0x3C) as *const u32);
                        if (v3c >> 16) == 0xFFFF {
                            continue;
                        }
                        let w = *(it.add(8) as *const u32);
                        let (edx, r8d, r9d, a5_u32, gx) = pack_loop5_args(
                            v3c,
                            w,
                            *(rec.add(0x28) as *const u32),
                            *(rec.add(0x38) as *const u32),
                            *(rec.add(0x40) as *const u32),
                        );
                        vtbl_fn::<Vt70>(ctx, 0x70)(ctx, edx, r8d, r9d, a5_u32);
                        vtbl_fn::<Vt160>(ctx, 0x160)(ctx, gx, 1, 1);
                    }
                }
            }
            if is_mode_1_or_2(ctx) {
                vtbl_fn::<Vt1B0>(ctx, 0x200)(ctx, *((base + RVA_840_63A0) as *const usize), 3);
            }
            call_marker_end(*(ctx.add(8) as *const *mut u8));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_titledb::rvadb::recomp::rt_build::JUMP_TABLE_TARGET_RVAS;
    use larp_titledb::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE, retail_va};

    #[test]
    fn jump_table_targets_match_retail_1021() {
        let base_va = retail_va(RVA_JUMP_TABLE) as i64;
        for (off, exp_rva) in JUMP_TABLE_1021.iter().zip(JUMP_TABLE_TARGET_RVAS) {
            assert_eq!(base_va + i64::from(*off), retail_va(exp_rva) as i64);
        }
        let mut raw = Vec::new();
        for off in JUMP_TABLE_1021 {
            raw.extend_from_slice(&off.to_le_bytes());
        }
        assert!(verify_jump_table(&raw));
        raw[0] ^= 1;
        assert!(!verify_jump_table(&raw));
        assert!(!verify_jump_table(&raw[..40]));
    }

    #[test]
    fn loop1_pso_offset_matches_all_cases() {
        // Case 0/1 base, bit31 (has_p8), flag_b=1 override, kind=0 bit30 override, d8e1 +0x15.
        assert_eq!(select_loop1_pso_offset(0, 0, 0, 0, false, false, 0, 0), 0);
        assert_eq!(select_loop1_pso_offset(0, 0, 1, 0, false, true, 0x8000_0000, 0), 3);
        assert_eq!(select_loop1_pso_offset(0, 0, 1, 0, false, false, 0x8000_0000, 0), 2);
        assert_eq!(select_loop1_pso_offset(0, 0, 0, 1, false, false, 0, 0), 4);
        assert_eq!(select_loop1_pso_offset(0, 0, 0, 1, false, false, 0x4000_0000, 0), 5);
        assert_eq!(select_loop1_pso_offset(1, 0, 0, 1, false, false, 0x4000_0000, 0), 4);
        assert_eq!(select_loop1_pso_offset(0, 0, 0, 0, true, false, 0x4000_0000, 0), 0x1A);
        // Case 2
        assert_eq!(select_loop1_pso_offset(2, 0, 0, 0, false, false, 0, 0), 0x0A);
        assert_eq!(select_loop1_pso_offset(2, 0, 1, 0, false, true, 0x8000_0000, 0), 0x0D);
        assert_eq!(select_loop1_pso_offset(2, 0, 1, 0, true, true, 0x8000_0000, 0), 0x22);
        // Cases 3, 4, 5
        assert_eq!(select_loop1_pso_offset(3, 0, 0, 0, false, false, 0, 0), 0x0F);
        assert_eq!(select_loop1_pso_offset(3, 0, 0, 0, true, false, 0, 0), 0x23);
        assert_eq!(select_loop1_pso_offset(4, 0, 0, 0, false, false, 0, 0), 0x10);
        assert_eq!(select_loop1_pso_offset(4, 0, 0, 0, true, false, 0, 0), 0x24);
        assert_eq!(select_loop1_pso_offset(5, 0, 0, 0, false, false, 0, 0), 0x11);
        assert_eq!(select_loop1_pso_offset(5, 0, 0, 0, true, false, 0, 0), 0x25);
        // Case 6 (d10 == -1 stays 0x12 even when d8e1 == true)
        assert_eq!(select_loop1_pso_offset(6, 0, 0, 0, false, false, 0, -1), 0x12);
        assert_eq!(select_loop1_pso_offset(6, 0, 0, 0, true, false, 0, -1), 0x12);
        assert_eq!(select_loop1_pso_offset(6, 0, 0, 0, false, false, 0, 0), 6);
        assert_eq!(select_loop1_pso_offset(6, 1 << 11, 1, 0, false, false, 0, 0), 9);
        assert_eq!(select_loop1_pso_offset(6, 1 << 11, 1, 0, true, false, 0, 0), 0x1E);
        // Cases 7, 8, 9, 10, default
        assert_eq!(select_loop1_pso_offset(7, 0, 0, 0, true, false, 0, 0), 0x0E);
        assert_eq!(select_loop1_pso_offset(8, 0, 0, 0, true, false, 0, 0), 0);
        assert_eq!(select_loop1_pso_offset(9, 0, 0, 0, true, false, 0, 0), 0x13);
        assert_eq!(select_loop1_pso_offset(10, 0, 0, 0, true, false, 0, 0), 0x14);
        assert_eq!(select_loop1_pso_offset(15, 0, 0, 0, true, false, 0, 0), 0);
    }

    #[test]
    fn loop3_classification_matches_retail_branches() {
        // Rehydrate requires bit9, p18!=0, p20!=0, bit14 clear.
        assert_eq!(classify_loop3_item(1 << 9, 1, 2, 3, 0), Loop3Emit::Rehydrate(1, 2, 3));
        // If bit14 is already set and mode==0, skip.
        assert_eq!(classify_loop3_item(1 << 9, 1, 2, 3, 0x4000), Loop3Emit::Skip);
        // If bit14 is set and mode==1 or 2, emit BLAS.
        assert_eq!(classify_loop3_item(0x10, 1, 2, 3, 0x4000), Loop3Emit::Blas(3, 1, 0));
        assert_eq!(classify_loop3_item(0x20, 1, 2, 3, 0x4000), Loop3Emit::Blas(3, 2, 1));
        // Mode==2 with p18==0 still emits using p20 when p20!=0 (RVA 0x0326_1A84 branch).
        assert_eq!(classify_loop3_item(0x20, 0, 2, 3, 0), Loop3Emit::Blas(3, 2, 1));
        // Mode==2 with p20==0 falls back to p18.
        assert_eq!(classify_loop3_item(0x20, 1, 0, 3, 0), Loop3Emit::Blas(3, 1, 1));
        // Mode==3 with bit14 set skips; without bit14 emits.
        assert_eq!(classify_loop3_item(0x30, 1, 0, 3, 0x4000), Loop3Emit::Skip);
        assert_eq!(classify_loop3_item(0x30, 1, 0, 3, 0), Loop3Emit::Blas(3, 1, 0));
        // Missing p28 or missing both p18 & p20 skips.
        assert_eq!(classify_loop3_item(0, 1, 2, 0, 0), Loop3Emit::Skip);
        assert_eq!(classify_loop3_item(0x20, 0, 0, 3, 0), Loop3Emit::Skip);
    }

    #[test]
    fn loop5_packing_and_pso_elision() {
        let (edx, r8d, r9d, a5, gx) = pack_loop5_args(0x0012_0034, 0x0041_5678, 0x0000_0007, 0x8000_00AB, 0xDEAD);
        assert_eq!(edx, 0x5678_0012);
        // bit2 of w28 (0x4) shifts left 29 -> bit31.
        assert_eq!(r8d, 0x8041_0034);
        assert_eq!(r9d, 0xDEAD);
        assert_eq!(a5, 0x0000_00AB);
        assert_eq!(gx, (0x41 + 31) >> 5);

        let mut last = 0usize;
        assert!(!elide_pso(&mut last, 0x1000));
        assert!(elide_pso(&mut last, 0x1000));
        assert!(!elide_pso(&mut last, 0x2000));
        // Null PSO is never elided.
        assert!(!elide_pso(&mut last, 0));
        assert!(!elide_pso(&mut last, 0));
    }

    #[test]
    fn pe_size_of_image_rejects_bad_headers_and_install_fails_closed() {
        let mut fake = vec![0u8; 0x200];
        assert_eq!(pe_size_of_image(0), None);
        assert_eq!(pe_size_of_image(fake.as_ptr() as usize), None);
        fake[0] = b'M';
        fake[1] = b'Z';
        fake[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        fake[0x80..0x84].copy_from_slice(b"PE\0\0");
        fake[0xD0..0xD4].copy_from_slice(&0x0B00_0000u32.to_le_bytes());
        assert_eq!(pe_size_of_image(fake.as_ptr() as usize), Some(0x0B00_0000));
        // Wrong build hash always fails closed.
        assert!(!unsafe { install("0000000000000000", fake.as_ptr() as usize) });
    }

    #[test]
    fn rt_build_batcher_splits_on_pso_and_slow_path_and_matches_abi_layout() {
        assert_eq!(std::mem::size_of::<RtBuildDispatchItem>(), 20);
        assert_eq!(std::mem::align_of::<RtBuildDispatchItem>(), 4);
        assert_eq!(std::mem::offset_of!(RtBuildDispatchItem, consts), 0);
        assert_eq!(std::mem::offset_of!(RtBuildDispatchItem, groups_x), 16);

        assert!(!should_attempt_indirect_batch(0));
        assert!(!should_attempt_indirect_batch(1));
        assert!(should_attempt_indirect_batch(2));
        assert!(should_attempt_indirect_batch(8));

        assert_eq!(
            ctx_offsets_for_vtable(RETAIL_1_0_2_1_IMAGE_BASE, retail_va(VTBL_GFX_CTX_RVA)),
            Some((0x127C8, 0x475A0))
        );
        assert_eq!(
            ctx_offsets_for_vtable(RETAIL_1_0_2_1_IMAGE_BASE, retail_va(VTBL_CMP_CTX_RVA)),
            Some((0x12348, 0x47120))
        );
        assert_eq!(ctx_offsets_for_vtable(RETAIL_1_0_2_1_IMAGE_BASE, retail_va(0x0600_0000)), None);

        let mk = |tag: u32, gx: u32| RtBuildDispatchItem { consts: [tag, 1, 2, 3], groups_x: gx };
        let mut items = Vec::new();
        let mut tail = Vec::new();
        let events = RefCell::new(Vec::<(usize, Vec<u32>)>::new());
        let mut b = RtBuildBatcher::new(&mut items, &mut tail);
        let mut rec = |pso: usize, run: &[RtBuildDispatchItem], _: &mut Vec<RtBuildDispatchItem>| {
            events.borrow_mut().push((pso, run.iter().map(|it| it.consts[0]).collect()));
        };

        // Two items on PSO 1, then PSO 2, then ran_slow flush, then PSO 2 again.
        b.push(0x100, mk(10, 4), &mut rec);
        b.push(0x100, mk(11, 5), &mut rec);
        b.push(0x200, mk(20, 6), &mut rec);
        b.push(0x200, mk(21, 7), &mut rec);
        b.flush(&mut rec); // ran_slow barrier
        events.borrow_mut().push((0x999, vec![99]));
        b.push(0x200, mk(30, 8), &mut rec);
        b.flush(&mut rec);

        assert_eq!(
            events.into_inner(),
            vec![
                (0x100, vec![10, 11]),
                (0x200, vec![20, 21]),
                (0x999, vec![99]),
                (0x200, vec![30]),
            ]
        );
    }

    #[test]
    fn rt_build_pso_group_batcher_coalesces_interleaved_psos_and_preserves_final_state() {
        let mk = |prefix: u32, gx: u32| RtBuildDispatchItem {
            consts: [prefix, 10, 0, 1],
            groups_x: gx,
        };
        let mut buckets = Vec::new();
        let mut tail = Vec::new();
        let events = RefCell::new(Vec::<(usize, Vec<u32>)>::new());
        let mut rec = |pso: usize, run: &[RtBuildDispatchItem], _: &mut Vec<RtBuildDispatchItem>| {
            events.borrow_mut().push((pso, run.iter().map(|it| it.consts[0]).collect()));
        };

        let mut g = RtBuildPsoGroupBatcher::new(&mut buckets, &mut tail);
        // Interleaved PSOs A(0), B(10), A(20), C(30), B(40), A(50):
        // A is chronologically last, so B & C emit first and A emits last (preserving exact
        // final PSO=0x100 and final consts prefix=50, while keeping exact per-PSO order).
        g.push(0x100, mk(0, 4));
        g.push(0x200, mk(10, 5));
        g.push(0x100, mk(20, 6));
        g.push(0x300, mk(30, 7));
        g.push(0x200, mk(40, 8));
        g.push(0x100, mk(50, 9));
        // `ran_slow` barrier flushes grouped buckets strictly before the slow item runs.
        g.flush(&mut rec);
        events.borrow_mut().push((0x999, vec![60]));
        // Post-barrier items reuse bucket Vec capacities with zero allocations.
        g.push(0x200, mk(70, 2));
        g.push(0x100, mk(80, 3));
        g.push(0x200, mk(90, 4));
        g.flush(&mut rec);

        assert_eq!(
            events.into_inner(),
            vec![
                (0x200, vec![10, 40]),
                (0x300, vec![30]),
                (0x100, vec![0, 20, 50]),
                (0x999, vec![60]),
                (0x100, vec![80]),
                (0x200, vec![70, 90]),
            ]
        );
        // Bucket storage kept alive across flushes (zero steady-state reallocation).
        assert_eq!(buckets.len(), 3);
        assert!(buckets.iter().all(|b| b.items.is_empty()));
    }

    #[test]
    fn loop5_collect_pipelined_matches_scalar_across_lengths_and_skips() {
        // Build 16 synthetic 0x44-byte table records with deterministic bit patterns and skips.
        let mut tbl = vec![0u8; 16 * LOOP5_REC_STRIDE];
        for r in 0..16usize {
            let off = r * LOOP5_REC_STRIDE;
            let v3c: u32 = if r % 5 == 4 {
                0xFFFF_0000 | (r as u32)
            } else {
                0x0012_0000 | (r as u32)
            };
            tbl[off + 0x28..off + 0x2C].copy_from_slice(&((r as u32 * 3 + 1) | 4).to_le_bytes());
            tbl[off + 0x38..off + 0x3C].copy_from_slice(&(0x8000_0000u32 | r as u32).to_le_bytes());
            tbl[off + 0x3C..off + 0x40].copy_from_slice(&v3c.to_le_bytes());
            tbl[off + 0x40..off + 0x44].copy_from_slice(&(0xCAFE_0000u32 | r as u32).to_le_bytes());
        }
        // Build 64 synthetic objects with `+0x12E` u16 index (mix of valid and 0xFFFF skip).
        let mut objs = vec![vec![0u8; 0x140]; 64];
        let mut items = vec![0u8; 64 * 16];
        for i in 0..64usize {
            let idx: u16 = if i % 7 == 3 { 0xFFFF } else { (i % 16) as u16 };
            objs[i][0x12E..0x130].copy_from_slice(&idx.to_le_bytes());
            let ptr = objs[i].as_ptr() as usize;
            let w: u32 = ((i as u32 * 3 + 17) << 16) | (i as u32 & 0xFFFF);
            items[i * 16..i * 16 + 8].copy_from_slice(&ptr.to_le_bytes());
            items[i * 16 + 8..i * 16 + 12].copy_from_slice(&w.to_le_bytes());
        }

        for count in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64] {
            let mut got = Vec::new();
            unsafe {
                loop5_collect_pipelined(items.as_ptr(), count, tbl.as_ptr(), &mut got);
            }
            let mut expected = Vec::new();
            for i in 0..count {
                let it = unsafe { items.as_ptr().add(i * 16) };
                let obj = unsafe { *(it as *const *const u8) };
                let idx = unsafe { *(obj.add(0x12E) as *const u16) };
                if idx == 0xFFFF {
                    continue;
                }
                let rec = unsafe { tbl.as_ptr().add(usize::from(idx) * LOOP5_REC_STRIDE) };
                let v3c = unsafe { *(rec.add(0x3C) as *const u32) };
                if (v3c >> 16) == 0xFFFF {
                    continue;
                }
                let w = unsafe { *(it.add(8) as *const u32) };
                let (edx, r8d, r9d, a5_u32, gx) = unsafe {
                    pack_loop5_args(
                        v3c,
                        w,
                        *(rec.add(0x28) as *const u32),
                        *(rec.add(0x38) as *const u32),
                        *(rec.add(0x40) as *const u32),
                    )
                };
                expected.push(RtBuildDispatchItem {
                    consts: [edx, r8d, r9d, a5_u32],
                    groups_x: gx,
                });
            }
            assert_eq!(got, expected, "loop5 mismatch for count={count}");
        }
    }

    #[test]
    fn swiss_fmix64_matches_reference_constants() {
        let mut h = 0x1234_5678_9ABC_DEF0u64;
        let got = swiss_fmix64(h);
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        h ^= h >> 33;
        assert_eq!(got, h);
    }

    #[test]
    fn swiss_probe_home_group_matches_occupied_keys_and_handles_collisions() {
        let mut grp = vec![0x80u8; SWISS_GROUP_BYTES + 3];
        let base = &mut grp[3..3 + SWISS_GROUP_BYTES]; // intentionally unaligned
        let put = |buf: &mut [u8], lane: usize, tag: u8, key: u64| {
            buf[lane] = tag;
            let off = 0x10 + lane * SWISS_ENTRY_BYTES;
            buf[off..off + 8].copy_from_slice(&key.to_le_bytes());
        };
        put(base, 0, 0x12, 0xAAAA_0000_0000_0001);
        put(base, 7, 0x12, 0xAAAA_0000_0000_0007); // colliding tag in lane 7
        put(base, 15, 0x7F, 0xBBBB_0000_0000_0015);

        unsafe {
            assert_eq!(
                swiss_probe_home_group(base.as_ptr(), 0x12, 0xAAAA_0000_0000_0001),
                Some(base.as_mut_ptr().add(0x18))
            );
            assert_eq!(
                swiss_probe_home_group(base.as_ptr(), 0x12, 0xAAAA_0000_0000_0007),
                Some(base.as_mut_ptr().add(0x18 + 7 * SWISS_ENTRY_BYTES))
            );
            assert_eq!(
                swiss_probe_home_group(base.as_ptr(), 0x7F, 0xBBBB_0000_0000_0015),
                Some(base.as_mut_ptr().add(0x18 + 15 * SWISS_ENTRY_BYTES))
            );
            assert_eq!(swiss_probe_home_group(base.as_ptr(), 0x12, 0xDEAD), None);
            assert_eq!(swiss_probe_home_group(base.as_ptr(), 0x33, 0xAAAA_0000_0000_0001), None);
        }
    }

    #[test]
    fn select_tail_slice_zero_copy_when_nonzero_and_filters_zeros() {
        let mk = |tag: u32, gx: u32| RtBuildDispatchItem { consts: [tag, 0, 0, 0], groups_x: gx };
        let dense = [mk(1, 2), mk(2, 3), mk(3, 4)];
        let mut tail = Vec::new();
        let s = select_tail_slice(&dense, &mut tail);
        assert!(std::ptr::eq(s.as_ptr(), dense.as_ptr()));
        assert_eq!(s.len(), 3);
        assert!(tail.is_empty());

        let sparse = [mk(1, 2), mk(2, 0), mk(3, 4)];
        let s2 = select_tail_slice(&sparse, &mut tail);
        assert_eq!(s2, &[mk(1, 2), mk(3, 4)]);
        assert!(std::ptr::eq(s2.as_ptr(), tail.as_ptr()));
    }

    #[test]
    fn loop1_prefetch_ring_slots_stay_disjoint_and_null_safe() {
        // Verify each pipeline stage reads strictly older indices than it overwrites.
        for i in 0..32usize {
            assert_ne!(l1_ctrl_slot(i + LOOP1_PIPE), l1_ctrl_slot(i));
            assert_eq!(l1_ctrl_slot(i + L1_CTRL_PIPE), l1_ctrl_slot(i));
            assert_ne!(l1_entry_slot(i + L1_DEP_PIPE), l1_entry_slot(i));
            assert_eq!(l1_entry_slot(i + LOOP1_PIPE), l1_entry_slot(i));
            assert_ne!(l1_dep_slot(i + 1), l1_dep_slot(i));
            assert_eq!(l1_dep_slot(i + L1_DEP_PIPE), l1_dep_slot(i));
        }

        // Verify null / low-pointer guards on dependent pointer-chase prefetches.
        unsafe {
            assert_eq!(l1_prefetch_dep(std::ptr::null()), (std::ptr::null(), std::ptr::null()));
            assert_eq!(l1_prefetch_dep(0x1000 as *const u8), (std::ptr::null(), std::ptr::null()));
            l1_prefetch_obj(std::ptr::null(), std::ptr::null());

            #[repr(C, align(8))]
            struct AlignedBuf<const N: usize>([u8; N]);

            let mut rec = AlignedBuf([0u8; 0x80]);
            let mut p58 = AlignedBuf([0u8; 0x60]);
            let p28 = AlignedBuf([0u8; 0x30]);
            let obj = AlignedBuf([0u8; 0x140]);
            // Null `p58` short-circuits cleanly.
            assert_eq!(l1_prefetch_dep(rec.0.as_ptr()), (std::ptr::null(), std::ptr::null()));
            // Valid `p58` + `p28` + `obj` returns `(rec, p58)` and issues safe hints.
            (rec.0.as_mut_ptr().add(0x58) as *mut *const u8).write(p58.0.as_ptr());
            (rec.0.as_mut_ptr().add(0x28) as *mut *const u8).write(p28.0.as_ptr());
            (p58.0.as_mut_ptr().add(0x28) as *mut *const u8).write(obj.0.as_ptr());
            (rec.0.as_mut_ptr() as *mut u32).write(3); // non-1/2/6 kind
            assert_eq!(l1_prefetch_dep(rec.0.as_ptr()), (rec.0.as_ptr(), p58.0.as_ptr()));
            l1_prefetch_obj(rec.0.as_ptr(), p58.0.as_ptr());
            (rec.0.as_mut_ptr() as *mut u32).write(6); // vtable-only prefetch path
            l1_prefetch_obj(rec.0.as_ptr(), p58.0.as_ptr());
            (rec.0.as_mut_ptr() as *mut u32).write(1); // kind 1 skips `p58->0x28`
            l1_prefetch_obj(rec.0.as_ptr(), p58.0.as_ptr());
        }
    }
}
