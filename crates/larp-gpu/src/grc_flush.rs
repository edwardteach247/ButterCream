//! `FN2-GFX.3`: Direct RAGE `grcContext::Flush` + `table_fill` decoders,
//! dry-run shadow equivalence harness (`--verify-flush` / `LARP_VERIFY_FLUSH=1`),
//! persistent 1:1 SM 6.6 bindless index bridge, and direct `larp_ir_cmd::IrStream`
//! POD IR emission hooks (`LARP_NATIVE_GRC_FLUSH=1`, default OFF until live
//! `--verify-flush` passes with zero mismatches).
//!
//! Architecture adapted cleanly in Rust from `OtherRepos/lowtide-vi`
//! (`src/port/src/flush.cpp`, `src/port/src/table_fill.cpp`, `GPL-3.0-or-later`).
//!
//! Contains **zero** raw executable RVAs; symbol addresses and prologue masks
//! live exclusively in `larp-titledb` (`SymbolId::TableFillGfx`,
//! `TableFillCompute`, `GrcFlushDrawState`, `GrcFlushDrawBindings`,
//! `GrcFlushComputeWide`, `GrcFlushComputeNarrow`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use larp_ir_cmd::{IndexBufferViewIr, IrCmd, IrStream, RectIr, VertexBufferViewIr, ViewportIr};

use crate::descriptor::indirection::{
    BindlessHeapKind, PersistentBindlessSlot, persistent_bindless_slot_count,
    persistent_bindless_table,
};

/// Size of a single RAGE SRV/UAV/CBV descriptor in bytes.
pub const DESCRIPTOR_BYTES: usize = 32;
/// Size of a draw pipeline lookup key in bytes.
pub const PIPELINE_KEY_BYTES: usize = 32;
/// Maximum number of dirty context write windows snapshotted during dry-run verification.
pub const MAX_SHADOW_WINDOWS: usize = 16;
/// Maximum total context bytes copied into a [`ContextShadow`] snapshot.
pub const MAX_SHADOW_BYTES: usize = 256;
/// Maximum destination position index supported by `table_fill` (`1 << 10`).
const MAX_TABLE_POSITIONS: usize = 1 << 10;

// ============================================================================
// Runtime Mode Toggles & Stage 0 Always-On Telemetry Counters
// ============================================================================

/// Active runtime mode for `grcContext::Flush` / `table_fill` replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushMode {
    /// Bypass-free original path (default).
    Off,
    /// Dry-run shadow equivalence (`--verify-flush` / `LARP_VERIFY_FLUSH=1`):
    /// engine runs live while Rust runs on a shadow copy and compares 1:1.
    Verify,
    /// Direct native Rust flush to PC POD IR (`LARP_NATIVE_GRC_FLUSH=1`,
    /// default OFF until live `--verify-flush` proves zero mismatches).
    Native,
}

fn parse_env_truthy(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// Pure env parser for [`FlushMode`]. When both flags are set, `Verify` wins
/// so dry-run verification always fails closed.
pub fn resolve_flush_mode(verify_env: Option<&str>, native_env: Option<&str>) -> FlushMode {
    if parse_env_truthy(verify_env) {
        FlushMode::Verify
    } else if parse_env_truthy(native_env) {
        FlushMode::Native
    } else {
        FlushMode::Off
    }
}

/// Returns whether `LARP_VERIFY_FLUSH` (`--verify-flush`) is active.
#[inline(always)]
pub fn verify_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Verify)
}

/// Returns whether `LARP_NATIVE_GRC_FLUSH` is active (default OFF).
#[inline(always)]
pub fn native_grc_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Native)
}

/// Cached process-wide [`FlushMode`] resolved from `LARP_VERIFY_FLUSH` and
/// `LARP_NATIVE_GRC_FLUSH`.
#[inline(always)]
pub fn active_flush_mode() -> FlushMode {
    static MODE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = MODE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return match cached {
            1 => FlushMode::Verify,
            2 => FlushMode::Native,
            _ => FlushMode::Off,
        };
    }
    #[cold]
    fn init() -> FlushMode {
        static INIT: OnceLock<FlushMode> = OnceLock::new();
        *INIT.get_or_init(|| {
            let mode = resolve_flush_mode(
                std::env::var("LARP_VERIFY_FLUSH").ok().as_deref(),
                std::env::var("LARP_NATIVE_GRC_FLUSH").ok().as_deref(),
            );
            if mode != FlushMode::Off {
                tracing::info!(
                    target: "larp_gpu::grc_flush",
                    ?mode,
                    "grc_flush: FN2-GFX.3 mode active"
                );
            }
            mode
        })
    }
    let m = init();
    let code = match m {
        FlushMode::Off => 0,
        FlushMode::Verify => 1,
        FlushMode::Native => 2,
    };
    MODE.store(code, Ordering::Relaxed);
    m
}

/// Always-on Stage 0 telemetry counters for `FN2-GFX.3`.
pub struct GrcFlushCounters {
    pub grc_flush_verified: AtomicU64,
    pub grc_flush_mismatches: AtomicU64,
    pub grc_flush_native_draws: AtomicU64,
    pub table_fill_verified: AtomicU64,
    pub table_fill_mismatches: AtomicU64,
    pub table_fill_pending_skipped: AtomicU64,
    pub table_fill_first_diff: AtomicU64,
    pub bindless_persistent_slots: AtomicU64,
    last_log_ms: AtomicU64,
    last_logged_sum: AtomicU64,
}

impl Default for GrcFlushCounters {
    fn default() -> Self {
        Self::new()
    }
}

impl GrcFlushCounters {
    pub const fn new() -> Self {
        Self {
            grc_flush_verified: AtomicU64::new(0),
            grc_flush_mismatches: AtomicU64::new(0),
            grc_flush_native_draws: AtomicU64::new(0),
            table_fill_verified: AtomicU64::new(0),
            table_fill_mismatches: AtomicU64::new(0),
            table_fill_pending_skipped: AtomicU64::new(0),
            table_fill_first_diff: AtomicU64::new(u64::MAX),
            bindless_persistent_slots: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
            last_logged_sum: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> GrcFlushStatsSnapshot {
        let persistent = persistent_bindless_slot_count();
        self.bindless_persistent_slots
            .store(persistent, Ordering::Relaxed);
        GrcFlushStatsSnapshot {
            grc_flush_verified: self.grc_flush_verified.load(Ordering::Relaxed),
            grc_flush_mismatches: self.grc_flush_mismatches.load(Ordering::Relaxed),
            grc_flush_native_draws: self.grc_flush_native_draws.load(Ordering::Relaxed),
            table_fill_verified: self.table_fill_verified.load(Ordering::Relaxed),
            table_fill_mismatches: self.table_fill_mismatches.load(Ordering::Relaxed),
            table_fill_pending_skipped: self.table_fill_pending_skipped.load(Ordering::Relaxed),
            table_fill_first_diff: self.table_fill_first_diff.load(Ordering::Relaxed),
            bindless_persistent_slots: persistent,
        }
    }

    fn total_activity(s: GrcFlushStatsSnapshot) -> u64 {
        s.grc_flush_verified
            .saturating_add(s.grc_flush_mismatches)
            .saturating_add(s.grc_flush_native_draws)
            .saturating_add(s.table_fill_verified)
            .saturating_add(s.table_fill_mismatches)
            .saturating_add(s.bindless_persistent_slots)
    }

    /// Emits a Stage 0 telemetry line when `context` is logged.
    pub fn log_snapshot(&self, context: &'static str) -> GrcFlushStatsSnapshot {
        let s = self.snapshot();
        let first_diff = (s.table_fill_first_diff != u64::MAX).then_some((
            (s.table_fill_first_diff >> 32) as u32,
            s.table_fill_first_diff as u32,
        ));
        tracing::info!(
            target: "larp_gpu::grc_flush",
            context,
            grc_flush_verified = s.grc_flush_verified,
            grc_flush_mismatches = s.grc_flush_mismatches,
            grc_flush_native_draws = s.grc_flush_native_draws,
            table_fill_verified = s.table_fill_verified,
            table_fill_mismatches = s.table_fill_mismatches,
            table_fill_pending_skipped = s.table_fill_pending_skipped,
            ?first_diff,
            bindless_persistent_slots = s.bindless_persistent_slots,
            "grc_flush stage0 summary"
        );
        s
    }
}

/// Copyable snapshot of [`GrcFlushCounters`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GrcFlushStatsSnapshot {
    pub grc_flush_verified: u64,
    pub grc_flush_mismatches: u64,
    pub grc_flush_native_draws: u64,
    pub table_fill_verified: u64,
    pub table_fill_mismatches: u64,
    pub table_fill_pending_skipped: u64,
    pub table_fill_first_diff: u64,
    pub bindless_persistent_slots: u64,
}

static GLOBAL_COUNTERS: GrcFlushCounters = GrcFlushCounters::new();

#[inline(always)]
pub fn counters() -> &'static GrcFlushCounters {
    &GLOBAL_COUNTERS
}

/// Rate-limited 5 s periodic Stage 0 telemetry log.
pub fn maybe_log_stats_5s(now_ms: u64) {
    let prev = GLOBAL_COUNTERS.last_log_ms.load(Ordering::Relaxed);
    if prev == 0 {
        let _ = GLOBAL_COUNTERS.last_log_ms.compare_exchange(
            0,
            now_ms.max(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        return;
    }
    if now_ms.saturating_sub(prev) < 5_000 {
        return;
    }
    if GLOBAL_COUNTERS
        .last_log_ms
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let s = GLOBAL_COUNTERS.snapshot();
    let sum = GrcFlushCounters::total_activity(s);
    if sum > 0 {
        GLOBAL_COUNTERS
            .last_logged_sum
            .store(sum, Ordering::Relaxed);
        GLOBAL_COUNTERS.log_snapshot("5s");
    }
}

/// Emits shutdown telemetry if any `grc_flush` / `table_fill` / persistent bindless
/// activity occurred since the last periodic summary.
pub fn log_stats_shutdown() {
    let s = GLOBAL_COUNTERS.snapshot();
    let sum = GrcFlushCounters::total_activity(s);
    if sum == 0 {
        return;
    }
    let prev = GLOBAL_COUNTERS.last_logged_sum.load(Ordering::Relaxed);
    if sum <= prev {
        return;
    }
    if GLOBAL_COUNTERS
        .last_logged_sum
        .compare_exchange(prev, sum, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        GLOBAL_COUNTERS.log_snapshot("shutdown");
    }
}

// ============================================================================
// Persistent 1:1 SM 6.6 Bindless Bridge
// ============================================================================

/// Allocates or retrieves the persistent 1:1 SM 6.6 bindless index bound to
/// `view_key` (separating streamed mip swap epochs from `BUFFER_SEQ`, `W18C-1`).
#[inline]
pub fn bindless_slot_for_view(
    view_key: u64,
    heap_kind: BindlessHeapKind,
    preferred_slot: u32,
) -> Option<PersistentBindlessSlot> {
    let (_seq, mip_epoch, buffer_seq) = crate::descriptor::stage::seq_and_mip_and_buffer_epochs();
    let slot = {
        let mut tbl = persistent_bindless_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tbl.get_or_assign(view_key, heap_kind, preferred_slot, mip_epoch, buffer_seq)?
    };
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(slot)
}

/// Updates the mip-swap epoch on an existing persistent 1:1 bindless slot in place
/// without moving its SM 6.6 heap index or bumping `BUFFER_SEQ` (`W18C-1`).
#[inline]
pub fn bindless_advance_mip_epoch(view_key: u64, new_mip_epoch: u64) -> Option<u32> {
    let mut tbl = persistent_bindless_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    tbl.update_mip_epoch(view_key, new_mip_epoch)
}

// ============================================================================
// Memory Helpers
// ============================================================================

#[inline]
fn read_unaligned_copy<T: Copy>(base: *const u8, offset: usize) -> T {
    // SAFETY: caller ensures `[base + offset, base + offset + size_of::<T>())` is mapped readable.
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

#[inline]
fn trunc_f32_to_i32(v: f32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_cvttss_si32(std::arch::x86_64::_mm_set_ss(v))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if !v.is_finite() {
            i32::MIN
        } else if v >= i32::MAX as f32 {
            i32::MIN
        } else if v <= i32::MIN as f32 {
            i32::MIN
        } else {
            v as i32
        }
    }
}

// ============================================================================
// `table_fill` Layout, Composer, and `compare_fill` Dry-Run Verifier
// ============================================================================

/// Resolver callback for pending SRV/CBV slots when running in live replace mode.
pub type SlotResolveFn = unsafe extern "C" fn(ctx: *mut u8, slot: u64, held: *mut u8) -> *mut u8;

/// Descriptor table group (SRV, UAV, or CBV) inside a [`TableFillLayout`].
#[derive(Clone, Copy, Debug)]
pub struct FillGroupLayout {
    /// Byte offset inside the table layout header holding the entry count (`u8`).
    pub count_off: usize,
    /// Byte offset inside `grcContext` holding the bound view object pointer array.
    pub slots_off: usize,
    /// Optional byte offset inside `grcContext` holding 16-bit pending flags (`0` = unused).
    pub pending_off: usize,
    /// Byte offset inside a bound view object holding its 32-byte descriptor pointer.
    pub view_desc_off: usize,
    /// Number of null descriptors indexed by shape (`1` or more).
    pub nulls_len: usize,
    /// Base pointer to array of null descriptor pointers (supplied by caller/image).
    pub null_ptrs: *const *const u8,
    /// Optional resolver routine invoked only when `resolve == true`.
    pub resolve_fn: Option<SlotResolveFn>,
}

// SAFETY: `null_ptrs` and `resolve_fn` are immutable image pointers valid for the table lifetime.
unsafe impl Send for FillGroupLayout {}
unsafe impl Sync for FillGroupLayout {}

impl Default for FillGroupLayout {
    fn default() -> Self {
        Self {
            count_off: 0,
            slots_off: 0,
            pending_off: 0,
            view_desc_off: 0,
            nulls_len: 0,
            null_ptrs: std::ptr::null(),
            resolve_fn: None,
        }
    }
}

/// Complete layout for RAGE's 3-group (SRV / UAV / CBV) descriptor table filler.
#[derive(Clone, Copy, Debug, Default)]
pub struct TableFillLayout {
    /// Offset of `ring_ctx` (the `block` arg) relative to `grcContext` start.
    pub list_block_off: usize,
    /// Offset of the first 32-bit packed table entry inside `table`.
    pub entries_off: usize,
    pub slot_mask: u32,
    pub shape_shift: u32,
    pub shape_mask: u32,
    pub shape_flag: u32,
    pub position_shift: u32,
    pub position_mask: u32,
    pub groups: [FillGroupLayout; 3],
}

impl TableFillLayout {
    /// Verified retail `1.0.2.1` graphics `table_fill` offsets (zero raw RVAs;
    /// caller attaches `null_ptrs` / `resolve_fn` from the mapped module).
    pub const fn retail_1_0_2_1_gfx(
        null_srvs: *const *const u8,
        null_uavs: *const *const u8,
        null_cbv: *const *const u8,
    ) -> Self {
        Self {
            list_block_off: 0x12780,
            entries_off: 0x18,
            slot_mask: 0x7FF,
            shape_shift: 12,
            shape_mask: 0x7,
            shape_flag: 0x8000,
            position_shift: 16,
            position_mask: 0x3FF,
            groups: [
                // Group 0: SRVs (`ring_ctx - 0x12740` = `ctx + 0x0040`, pending `ring_ctx - 0xC580` = `ctx + 0x6200`)
                FillGroupLayout {
                    count_off: 0x0B,
                    slots_off: 0x0040,
                    pending_off: 0x6200,
                    view_desc_off: 0x18,
                    nulls_len: 5,
                    null_ptrs: null_srvs,
                    resolve_fn: None,
                },
                // Group 1: UAVs (`ring_ctx - 0xEDC0` = `ctx + 0x39C0`, no pending flags)
                FillGroupLayout {
                    count_off: 0x0D,
                    slots_off: 0x39C0,
                    pending_off: 0,
                    view_desc_off: 0x18,
                    nulls_len: 5,
                    null_ptrs: null_uavs,
                    resolve_fn: None,
                },
                // Group 2: CBVs (`ring_ctx - 0xD240` = `ctx + 0x5540`, pending `ring_ctx - 0xB6C0` = `ctx + 0x70C0`)
                FillGroupLayout {
                    count_off: 0x0F,
                    slots_off: 0x5540,
                    pending_off: 0x70C0,
                    view_desc_off: 0x38,
                    nulls_len: 1,
                    null_ptrs: null_cbv,
                    resolve_fn: None,
                },
            ],
        }
    }
}

/// Composes a RAGE descriptor table into `dst`.
///
/// When `resolve == false` (dry-run `--verify-flush` mode), guest context memory
/// is NEVER mutated and pending slots are counted and returned instead.
///
/// # Safety
/// `block` must point to `grcContext + fill.list_block_off`, `table` to a valid
/// table description, `dst` to writable space covering all entry positions, and
/// non-null group `null_ptrs` must hold `nulls_len` valid descriptor pointers.
pub unsafe fn compose_table_fill(
    fill: &TableFillLayout,
    block: *mut u8,
    table: *const u8,
    dst: *mut u8,
    resolve: bool,
) -> (u64, u64) {
    let context = unsafe { block.sub(fill.list_block_off) };
    let mut entry_ptr = unsafe { table.add(fill.entries_off) }.cast::<u32>();
    let mut unresolved = 0u64;
    let mut entries = 0u64;

    for group in &fill.groups {
        let count = unsafe { *table.add(group.count_off) } as usize;
        for _ in 0..count {
            let mut word = unsafe { entry_ptr.read_unaligned() };
            entry_ptr = unsafe { entry_ptr.add(1) };
            entries += 1;

            let slot = (word & fill.slot_mask) as usize;
            let held_at = unsafe { context.add(group.slots_off + slot * 8) }.cast::<*mut u8>();
            let mut object = unsafe { held_at.read_unaligned() };

            if group.pending_off != 0 {
                let pending_at =
                    unsafe { context.add(group.pending_off + slot * 2) }.cast::<u16>();
                if unsafe { pending_at.read_unaligned() } != 0 {
                    if !resolve {
                        unresolved += 1;
                        continue;
                    }
                    let Some(resolver) = group.resolve_fn else {
                        unresolved += 1;
                        continue;
                    };
                    unsafe { pending_at.write_unaligned(0) };
                    object = unsafe { resolver(context, slot as u64, object) };
                    unsafe { held_at.write_unaligned(object) };
                    word = unsafe { entry_ptr.sub(1).read_unaligned() };
                }
            }

            let descriptor = if !object.is_null() {
                unsafe {
                    object
                        .add(group.view_desc_off)
                        .cast::<*const u8>()
                        .read_unaligned()
                }
            } else {
                if group.null_ptrs.is_null() || group.nulls_len == 0 {
                    unresolved += 1;
                    continue;
                }
                let shape = if group.nulls_len > 1 {
                    if (word & fill.shape_flag) != 0 {
                        group.nulls_len - 1
                    } else {
                        ((word >> fill.shape_shift) & fill.shape_mask) as usize
                    }
                } else {
                    0
                }
                .min(group.nulls_len - 1);
                unsafe { group.null_ptrs.add(shape).read_unaligned() }
            };

            if descriptor.is_null() {
                unresolved += 1;
                continue;
            }
            let position = ((word >> fill.position_shift) & fill.position_mask) as usize;
            if position < MAX_TABLE_POSITIONS {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        descriptor,
                        dst.add(position * DESCRIPTOR_BYTES),
                        DESCRIPTOR_BYTES,
                    );
                }
            }
        }
    }
    (entries, unresolved)
}

/// Result of a single [`compare_fill`] verification check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FillCompareResult {
    pub entries: u64,
    pub same: u64,
    pub different: u64,
    pub still_pending: u64,
    pub first_diff: Option<(u32, u32)>,
}

/// Dry-run equivalent of `table_fill.cpp::compare_fill`: composes `table` into
/// scratch memory without touching guest state, compares every non-pending
/// 32-byte descriptor against `engine_dst`, and updates Stage 0 counters.
///
/// # Safety
/// Same preconditions as [`compose_table_fill`]; `engine_dst` must remain readable
/// for every encoded entry position `* DESCRIPTOR_BYTES`.
pub unsafe fn compare_fill(
    fill: &TableFillLayout,
    block: *mut u8,
    table: *const u8,
    engine_dst: *const u8,
    stats: &GrcFlushCounters,
) -> FillCompareResult {
    if (fill.position_mask as usize) >= MAX_TABLE_POSITIONS {
        return FillCompareResult::default();
    }
    // Determine max touched slot so scratch allocation stays bounded.
    let total_entries = unsafe {
        fill.groups
            .iter()
            .map(|g| *table.add(g.count_off) as usize)
            .sum::<usize>()
    };
    let mut max_pos = 0usize;
    let mut scan_ptr = unsafe { table.add(fill.entries_off) }.cast::<u32>();
    for _ in 0..total_entries {
        let word = unsafe { scan_ptr.read_unaligned() };
        scan_ptr = unsafe { scan_ptr.add(1) };
        let pos = ((word >> fill.position_shift) & fill.position_mask) as usize;
        max_pos = max_pos.max(pos.saturating_add(1));
    }
    if max_pos == 0 {
        return FillCompareResult::default();
    }

    let mut scratch = vec![0u8; max_pos * DESCRIPTOR_BYTES];
    let (entries, unresolved) =
        unsafe { compose_table_fill(fill, block, table, scratch.as_mut_ptr(), false) };
    stats
        .table_fill_pending_skipped
        .fetch_add(unresolved, Ordering::Relaxed);

    let context = unsafe { block.sub(fill.list_block_off) };
    let mut entry_ptr = unsafe { table.add(fill.entries_off) }.cast::<u32>();
    let mut out = FillCompareResult {
        entries,
        still_pending: unresolved,
        ..FillCompareResult::default()
    };

    for (group_idx, group) in fill.groups.iter().enumerate() {
        let count = unsafe { *table.add(group.count_off) } as usize;
        for _ in 0..count {
            let word = unsafe { entry_ptr.read_unaligned() };
            entry_ptr = unsafe { entry_ptr.add(1) };
            let slot = (word & fill.slot_mask) as usize;
            if group.pending_off != 0 {
                let pending =
                    unsafe { context.add(group.pending_off + slot * 2).cast::<u16>().read_unaligned() };
                if pending != 0 {
                    continue;
                }
            }
            let pos = ((word >> fill.position_shift) & fill.position_mask) as usize;
            let byte_off = pos * DESCRIPTOR_BYTES;
            let theirs = unsafe { std::slice::from_raw_parts(engine_dst.add(byte_off), DESCRIPTOR_BYTES) };
            let ours = &scratch[byte_off..byte_off + DESCRIPTOR_BYTES];
            if theirs == ours {
                out.same += 1;
                stats.table_fill_verified.fetch_add(1, Ordering::Relaxed);
            } else {
                out.different += 1;
                stats.table_fill_mismatches.fetch_add(1, Ordering::Relaxed);
                let packed = ((group_idx as u64) << 32) | (slot as u64);
                let _ = stats.table_fill_first_diff.compare_exchange(
                    u64::MAX,
                    packed,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                if out.first_diff.is_none() {
                    out.first_diff = Some((group_idx as u32, slot as u32));
                }
            }
        }
    }
    out
}

// ============================================================================
// `grcContext::Flush` Layout & Shadow Context Windowing
// ============================================================================

/// Program descriptor field offsets for graphics or compute programs.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProgramFields {
    pub descriptions: usize,
    pub roots: usize,
    pub constants_root: usize,
    pub constants_count: usize,
    pub read_root: usize,
    pub read_count: usize,
    pub write_root: usize,
    pub write_count: usize,
    pub signature: usize,
}

/// Dirty-mask bits shared by the 4 `grcContext::Flush` entry points.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlushMasks {
    pub table_change: u64,
    pub draw_reemit: u64,
    pub compute_reemit: u64,
    pub root_read: u64,
    pub root_write: u64,
    pub root_constants: u64,
    pub pipeline_key: u64,
    pub index: u64,
    pub vertices: u64,
    pub stencil: u64,
    pub op142: u64,
    pub blend: u64,
    pub targets: u64,
    pub targets_emit: u64,
    pub depth_bounds: u64,
    pub scissor: u64,
    pub viewport: u64,
    pub bindings: u64,
    pub after_signature: u64,
    pub after_signature_op142: u64,
    pub compute_reset: u64,
    pub compute_after_signature: u64,
}

/// Wide context (draw + compute) field offsets.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawFields {
    pub list: usize,
    pub list_block: usize,
    pub draw_program: usize,
    pub compute_program: usize,
    pub blend: usize,
    pub blend_applied: usize,
    pub key_low: usize,
    pub given_pipeline: usize,
    pub applied_pipeline: usize,
    pub viewport: usize,
    pub viewport_applied: usize,
    pub scissor: usize,
    pub scissor_applied: usize,
    pub op142: usize,
    pub op142_applied: usize,
    pub stencil: usize,
    pub stencil_applied: usize,
    pub key_byte: usize,
    pub key_state: usize,
    pub key_state_applied: usize,
    pub depth_bounds: usize,
    pub depth_bounds_applied: usize,
    pub key_word: usize,
    pub key_bits: usize,
    pub topology: usize,
    pub topology_applied: usize,
    pub op126: usize,
    pub op126_applied: usize,
    pub key_formats: usize,
    pub key_formats_tail: usize,
    pub vertex_buffers: usize,
    pub vertex_count: usize,
    pub vertex_layout: usize,
    pub draw_mask: usize,
    pub compute_mask: usize,
    pub index_buffer: usize,
    pub color_targets: usize,
    pub depth_target: usize,
    pub color_count: usize,
    pub pipeline_wait: usize,
    pub track_active: usize,
    pub emitted_any: usize,
    pub pipeline: usize,
    pub compute_signature: usize,
    pub given_tables: usize,
    pub draw_tables: usize,
    pub compute_tables: usize,
    pub draw_read: usize,
    pub draw_write: usize,
    pub compute_read: usize,
    pub compute_write: usize,
    pub draw_constants: usize,
    pub compute_constants: usize,
    pub op75_applied: usize,
}

/// Narrow context (async compute only) field offsets.
#[derive(Clone, Copy, Debug, Default)]
pub struct NarrowFields {
    pub list: usize,
    pub list_block: usize,
    pub mask: usize,
    pub pipeline: usize,
    pub signature: usize,
    pub given_tables: usize,
    pub tables: usize,
    pub constants: usize,
}

/// Engine object sub-field offsets and topology/op126 constants.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectFields {
    pub draw_program: ProgramFields,
    pub compute_program: ProgramFields,
    pub draw_shared: usize,
    pub shared_flags: usize,
    pub shared_op75: u8,
    pub compute_pipeline: usize,
    pub compute_flags: usize,
    pub compute_skip_mask: u64,
    pub compute_skip_value: u64,
    pub table_count: usize,
    pub no_root: u8,
    pub pipeline_ready: usize,
    pub pipeline_record: usize,
    pub pipeline_object: usize,
    pub object_signature: usize,
    pub record_bytes: usize,
    pub buffer_count: usize,
    pub buffer_element: usize,
    pub buffer_element_mask: u32,
    pub buffer_address: usize,
    pub index_format_wide: u32,
    pub index_format_narrow: u32,
    pub index_wide_size: u32,
    pub view_resource: usize,
    pub view_handle: usize,
    pub resource_track_id: usize,
    pub depth_state_bounds: usize,
    pub topology_fan: u8,
    pub topology_quads: u8,
    pub topology_emulated: u8,
    pub class_point: u8,
    pub class_line: u8,
    pub class_special: u8,
    pub class_triangle: u8,
    pub class_patch: u8,
    pub class_patch_first: u8,
    pub op126_shift_a: u32,
    pub op126_shift_b: u32,
    pub op126_mask: u32,
    pub op126_compare: u32,
}

/// Byte offsets within the 32-byte draw pipeline lookup key.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyPlaces {
    pub program: usize,
    pub low: usize,
    pub word: usize,
    pub state: usize,
    pub byte: usize,
    pub bits: usize,
    pub bits_mask: u8,
    pub topology_class: usize,
    pub formats: usize,
    pub formats_tail: usize,
}

/// Complete layout description driving all 4 `grcContext::Flush` decoders.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlushLayout {
    pub masks: FlushMasks,
    pub draw: DrawFields,
    pub narrow: NarrowFields,
    pub objects: ObjectFields,
    pub key: KeyPlaces,
}

impl FlushLayout {
    /// Verified subset of retail `1.0.2.1` offsets sourced directly from
    /// `crates/larp-recomp/src/render.rs` (zero raw RVAs). Remaining fields not
    /// yet captured in-tree stay zeroed so callers only activate `draw_bindings`
    /// and wide/narrow `compute_state` until `GrcFlushDrawState` prologue + full
    /// field map are verified live.
    pub const fn retail_1_0_2_1_bindings_and_compute() -> Self {
        let mut layout = Self {
            masks: FlushMasks {
                table_change: 0x1011,
                draw_reemit: 1 << 16,
                compute_reemit: 1 << 17,
                root_read: 1 << 36,
                root_write: 1 << 37,
                root_constants: 1 << 38,
                pipeline_key: 0,
                index: 0,
                vertices: 0,
                stencil: 0,
                op142: 0,
                blend: 0,
                targets: 0,
                targets_emit: 0,
                depth_bounds: 0,
                scissor: 0,
                viewport: 0,
                bindings: 0,
                after_signature: 0,
                after_signature_op142: 0,
                compute_reset: 0x0000_03FF_FFFD_FFFF,
                compute_after_signature: 0x70,
            },
            draw: DrawFields {
                list: 0x127C8,
                list_block: 0x12780,
                draw_program: 0x12328,
                compute_program: 0x10,
                blend: 0,
                blend_applied: 0,
                key_low: 0,
                given_pipeline: 0,
                applied_pipeline: 0x123B0,
                viewport: 0,
                viewport_applied: 0,
                scissor: 0,
                scissor_applied: 0,
                op142: 0,
                op142_applied: 0,
                stencil: 0,
                stencil_applied: 0,
                key_byte: 0,
                key_state: 0,
                key_state_applied: 0,
                depth_bounds: 0,
                depth_bounds_applied: 0,
                key_word: 0,
                key_bits: 0,
                topology: 0,
                topology_applied: 0,
                op126: 0,
                op126_applied: 0,
                key_formats: 0,
                key_formats_tail: 0,
                vertex_buffers: 0x12420,
                vertex_count: 0x12530,
                vertex_layout: 0x12538,
                draw_mask: 0x12520,
                compute_mask: 0x12528,
                index_buffer: 0,
                color_targets: 0,
                depth_target: 0,
                color_count: 0,
                pipeline_wait: 0,
                track_active: 0,
                emitted_any: 0,
                pipeline: 0x32148,
                compute_signature: 0x32150,
                given_tables: 0x32160,
                draw_tables: 0x32180,
                compute_tables: 0x479E0,
                draw_read: 0xDA40,
                draw_write: 0xDA80,
                compute_read: 0xDAC0,
                compute_write: 0xDB00,
                draw_constants: 0x47A48,
                compute_constants: 0x475A0,
                op75_applied: 0,
            },
            narrow: NarrowFields {
                list: 0x12348,
                list_block: 0x12300,
                mask: 0x20,
                pipeline: 0x31CC8,
                signature: 0x31CD0,
                given_tables: 0x31CE0,
                tables: 0x31D00,
                constants: 0x47120,
            },
            objects: ObjectFields {
                draw_program: ProgramFields {
                    descriptions: 0x30,
                    roots: 0x50,
                    constants_root: 0x56,
                    constants_count: 0x57,
                    read_root: 0x58,
                    read_count: 0x59,
                    write_root: 0x5A,
                    write_count: 0x5B,
                    signature: 0x118,
                },
                compute_program: ProgramFields {
                    descriptions: 0xE8,
                    roots: 0x108,
                    constants_root: 0x10E,
                    constants_count: 0x10F,
                    read_root: 0x110,
                    read_count: 0x111,
                    write_root: 0x112,
                    write_count: 0x113,
                    signature: 0x118,
                },
                draw_shared: 0,
                shared_flags: 0,
                shared_op75: 0,
                compute_pipeline: 0x120,
                compute_flags: 0x50,
                compute_skip_mask: 0x0300_0000_0000_0000,
                compute_skip_value: 0x0200_0000_0000_0000,
                table_count: 0x08,
                no_root: 0xFF,
                pipeline_ready: 0,
                pipeline_record: 0,
                pipeline_object: 0,
                object_signature: 0,
                record_bytes: 0x10,
                buffer_count: 0x08,
                buffer_element: 0x0C,
                buffer_element_mask: 0x0FFF,
                buffer_address: 0x18,
                index_format_wide: 0,
                index_format_narrow: 0,
                index_wide_size: 4,
                view_resource: 0,
                view_handle: 0,
                resource_track_id: 0,
                depth_state_bounds: 0,
                topology_fan: 0,
                topology_quads: 0,
                topology_emulated: 0,
                class_point: 0,
                class_line: 0,
                class_special: 0,
                class_triangle: 0,
                class_patch: 0,
                class_patch_first: 0,
                op126_shift_a: 0,
                op126_shift_b: 0,
                op126_mask: 0,
                op126_compare: 0,
            },
            key: KeyPlaces {
                program: 0,
                low: 8,
                word: 16,
                state: 18,
                byte: 20,
                bits: 21,
                bits_mask: 0xFF,
                topology_class: 22,
                formats: 23,
                formats_tail: 31,
            },
        };
        layout.objects.draw_program.signature = 0x118;
        layout
    }
}

/// Byte span inside `grcContext` written by one flush function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextWindow {
    pub offset: usize,
    pub size: u32,
}

/// First divergence detected between the live engine context and our shadow copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextDiff {
    pub offset: usize,
    pub engine: u64,
    pub ours: u64,
}

/// Copy-on-write shadowed view of `grcContext` used by `--verify-flush`.
pub struct ContextShadow {
    live: *mut u8,
    dry: bool,
    windows: [ContextWindow; MAX_SHADOW_WINDOWS],
    starts: [u32; MAX_SHADOW_WINDOWS],
    count: usize,
    copy: [u8; MAX_SHADOW_BYTES],
    stray_writes: u64,
}

impl ContextShadow {
    /// Creates a live (read-through, write-through) context wrapper.
    pub fn live(live: *mut u8) -> Self {
        Self {
            live,
            dry: false,
            windows: [ContextWindow::default(); MAX_SHADOW_WINDOWS],
            starts: [0; MAX_SHADOW_WINDOWS],
            count: 0,
            copy: [0; MAX_SHADOW_BYTES],
            stray_writes: 0,
        }
    }

    /// Snapshots `windows` from `live` so subsequent writes stay isolated inside
    /// `self.copy` and can be compared against the engine's post-call context.
    pub fn shadow(&mut self, windows: &[ContextWindow]) -> bool {
        if windows.len() > MAX_SHADOW_WINDOWS {
            return false;
        }
        let mut used = 0usize;
        for (i, w) in windows.iter().enumerate() {
            let sz = w.size as usize;
            if used + sz > MAX_SHADOW_BYTES {
                return false;
            }
            self.windows[i] = *w;
            self.starts[i] = used as u32;
            // SAFETY: caller ensures each declared window lies inside mapped `live`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.live.add(w.offset),
                    self.copy.as_mut_ptr().add(used),
                    sz,
                );
            }
            used += sz;
        }
        self.count = windows.len();
        self.dry = true;
        self.stray_writes = 0;
        true
    }

    #[inline]
    pub fn is_dry(&self) -> bool {
        self.dry
    }

    #[inline]
    pub fn live_ptr(&self) -> *mut u8 {
        self.live
    }

    #[inline]
    pub fn stray_writes(&self) -> u64 {
        self.stray_writes
    }

    fn find_window(&self, offset: usize) -> Option<usize> {
        (0..self.count).find(|&i| {
            let w = self.windows[i];
            offset >= w.offset && offset < w.offset + w.size as usize
        })
    }

    pub fn read_bytes(&self, offset: usize, out: &mut [u8]) {
        if !self.dry {
            // SAFETY: caller ensures mapped live context range.
            unsafe {
                std::ptr::copy_nonoverlapping(self.live.add(offset), out.as_mut_ptr(), out.len());
            }
            return;
        }
        for (i, b) in out.iter_mut().enumerate() {
            let addr = offset + i;
            if let Some(wi) = self.find_window(addr) {
                let pos = self.starts[wi] as usize + (addr - self.windows[wi].offset);
                *b = self.copy[pos];
            } else {
                // SAFETY: unchanged context byte read directly from `live`.
                *b = unsafe { *self.live.add(addr) };
            }
        }
    }

    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) {
        if !self.dry {
            // SAFETY: caller ensures mapped live context range.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.live.add(offset), src.len());
            }
            return;
        }
        for (i, &b) in src.iter().enumerate() {
            let addr = offset + i;
            if let Some(wi) = self.find_window(addr) {
                let pos = self.starts[wi] as usize + (addr - self.windows[wi].offset);
                self.copy[pos] = b;
            } else {
                self.stray_writes += 1;
            }
        }
    }

    pub fn get_u8(&self, offset: usize) -> u8 {
        let mut buf = [0u8; 1];
        self.read_bytes(offset, &mut buf);
        buf[0]
    }

    pub fn get_u16(&self, offset: usize) -> u16 {
        let mut buf = [0u8; 2];
        self.read_bytes(offset, &mut buf);
        u16::from_le_bytes(buf)
    }

    pub fn get_u32(&self, offset: usize) -> u32 {
        let mut buf = [0u8; 4];
        self.read_bytes(offset, &mut buf);
        u32::from_le_bytes(buf)
    }

    pub fn get_u64(&self, offset: usize) -> u64 {
        let mut buf = [0u8; 8];
        self.read_bytes(offset, &mut buf);
        u64::from_le_bytes(buf)
    }

    pub fn get_f32(&self, offset: usize) -> f32 {
        f32::from_bits(self.get_u32(offset))
    }

    pub fn put_u8(&mut self, offset: usize, val: u8) {
        self.write_bytes(offset, &[val]);
    }

    pub fn put_u16(&mut self, offset: usize, val: u16) {
        self.write_bytes(offset, &val.to_le_bytes());
    }

    pub fn put_u32(&mut self, offset: usize, val: u32) {
        self.write_bytes(offset, &val.to_le_bytes());
    }

    pub fn put_u64(&mut self, offset: usize, val: u64) {
        self.write_bytes(offset, &val.to_le_bytes());
    }

    pub fn copy_range(&mut self, to: usize, from: usize, len: usize) {
        let mut tmp = [0u8; 64];
        let mut done = 0usize;
        while done < len {
            let step = (len - done).min(tmp.len());
            self.read_bytes(from + done, &mut tmp[..step]);
            self.write_bytes(to + done, &tmp[..step]);
            done += step;
        }
    }

    /// Returns the first 8-byte aligned field where `self.copy` diverges from `live`.
    pub fn first_difference(&self) -> Option<ContextDiff> {
        for i in 0..self.count {
            let w = self.windows[i];
            let base = self.starts[i] as usize;
            let sz = w.size as usize;
            for b in 0..sz {
                let ours_b = self.copy[base + b];
                let theirs_b = unsafe { *self.live.add(w.offset + b) };
                if ours_b == theirs_b {
                    continue;
                }
                let start = b & !7;
                let take = (sz - start).min(8);
                let mut eng = [0u8; 8];
                let mut mine = [0u8; 8];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.live.add(w.offset + start),
                        eng.as_mut_ptr(),
                        take,
                    );
                }
                mine[..take].copy_from_slice(&self.copy[base + start..base + start + take]);
                return Some(ContextDiff {
                    offset: w.offset + start,
                    engine: u64::from_le_bytes(eng),
                    ours: u64::from_le_bytes(mine),
                });
            }
        }
        None
    }
}

pub fn draw_bindings_windows(layout: &FlushLayout) -> [ContextWindow; 1] {
    [ContextWindow {
        offset: layout.draw.draw_tables,
        size: 32,
    }]
}

pub fn draw_state_windows(layout: &FlushLayout) -> [ContextWindow; 13] {
    let d = &layout.draw;
    [
        ContextWindow { offset: d.topology_applied, size: 1 },
        ContextWindow { offset: d.op126_applied, size: 4 },
        ContextWindow { offset: d.applied_pipeline, size: 8 },
        ContextWindow { offset: d.pipeline, size: 8 },
        ContextWindow { offset: d.op142_applied, size: 8 },
        ContextWindow { offset: d.op75_applied, size: 1 },
        ContextWindow { offset: d.stencil_applied, size: 4 },
        ContextWindow { offset: d.blend_applied, size: 16 },
        ContextWindow { offset: d.emitted_any, size: 1 },
        ContextWindow { offset: d.key_state_applied, size: 2 },
        ContextWindow { offset: d.depth_bounds_applied, size: 8 },
        ContextWindow { offset: d.scissor_applied, size: 16 },
        ContextWindow { offset: d.viewport_applied, size: 24 },
    ]
}

pub fn compute_wide_windows(layout: &FlushLayout) -> [ContextWindow; 6] {
    let d = &layout.draw;
    [
        ContextWindow { offset: d.pipeline, size: 8 },
        ContextWindow { offset: d.applied_pipeline, size: 8 },
        ContextWindow { offset: d.draw_mask, size: 8 },
        ContextWindow { offset: d.compute_signature, size: 8 },
        ContextWindow { offset: d.compute_mask, size: 8 },
        ContextWindow { offset: d.compute_tables, size: 32 },
    ]
}

pub fn compute_narrow_windows(layout: &FlushLayout) -> [ContextWindow; 4] {
    let n = &layout.narrow;
    [
        ContextWindow { offset: n.pipeline, size: 8 },
        ContextWindow { offset: n.signature, size: 8 },
        ContextWindow { offset: n.mask, size: 8 },
        ContextWindow { offset: n.tables, size: 32 },
    ]
}

// ============================================================================
// Decoded Flush Command Stream, `CmdSink`, and Dry-Run Comparator
// ============================================================================

/// Canonical command emitted by the 4 `grcContext::Flush` decoders.
#[derive(Debug, Clone, PartialEq)]
pub enum FlushCommand {
    Topology(u32),
    Op126 { value: u32, pair: [u32; 2] },
    Pipeline { record: u64 },
    Signature { compute: bool, signature: u64 },
    Op75(u32),
    IndexBuffer(Option<IndexBufferViewIr>),
    VertexBuffers(Vec<VertexBufferViewIr>),
    StencilRef(u32),
    Op142(u64),
    BlendFactor([f32; 4]),
    Targets { colors: Vec<u64>, depth: Option<u64> },
    DepthBounds { min: f32, max: f32 },
    Scissor(RectIr),
    Viewport(ViewportIr),
    Table { compute: bool, root: u16, handle: u64 },
    RootReadView { compute: bool, root: u16, address: u64 },
    RootWriteView { compute: bool, root: u16, address: u64 },
    RootConstants { compute: bool, root: u16, words: Vec<u32> },
    /// Dry-run annotation: table composition requested for `description`.
    NoteTableFill { description: u64, destination: u64 },
    /// Dry-run annotation: pipeline lookup key computed.
    NotePipelineLookup { wait: bool, key: [u8; PIPELINE_KEY_BYTES] },
    /// Dry-run annotation: nested `draw_bindings` invoked.
    NoteDrawBindings { mask: u64 },
}

/// Sink receiving decoded flush commands (implemented by dry-run verifier and
/// direct `larp_ir_cmd::IrStream` POD IR emitter).
pub trait CmdSink {
    fn emit(&mut self, cmd: FlushCommand);
}

/// Records decoded [`FlushCommand`] items for `--verify-flush` equivalence checks.
#[derive(Debug, Default)]
pub struct FlushVerifySink {
    pub commands: Vec<FlushCommand>,
}

impl CmdSink for FlushVerifySink {
    fn emit(&mut self, cmd: FlushCommand) {
        self.commands.push(cmd);
    }
}

/// Direct POD IR sink translating decoded [`FlushCommand`] records straight
/// into `larp_ir_cmd::IrStream` (resolving table handles through persistent
/// 1:1 SM 6.6 bindless slots when present).
pub struct IrStreamSink<'a> {
    pub stream: &'a mut IrStream,
    pub resolve_bindless: bool,
    pub emitted_cmds: u64,
}

impl<'a> IrStreamSink<'a> {
    pub fn new(stream: &'a mut IrStream, resolve_bindless: bool) -> Self {
        Self {
            stream,
            resolve_bindless,
            emitted_cmds: 0,
        }
    }

    fn resolve_table_handle(&self, raw_handle: u64) -> u64 {
        if !self.resolve_bindless || raw_handle == 0 {
            return raw_handle;
        }
        let tbl = persistent_bindless_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tbl.lookup(raw_handle)
            .map_or(raw_handle, |s| u64::from(s.slot_index))
    }
}

impl CmdSink for IrStreamSink<'_> {
    fn emit(&mut self, cmd: FlushCommand) {
        let ir = match cmd {
            FlushCommand::Topology(t) => Some(IrCmd::SetTopology(t)),
            FlushCommand::Pipeline { record } => Some(IrCmd::SetPso { handle: record, flags: 0 }),
            FlushCommand::Signature { compute, signature } => {
                Some(IrCmd::SetRootSig { compute, handle: signature })
            }
            FlushCommand::IndexBuffer(Some(ib)) => Some(IrCmd::SetIndexBuffer(ib)),
            FlushCommand::IndexBuffer(None) => Some(IrCmd::SetIndexBuffer(IndexBufferViewIr::default())),
            FlushCommand::VertexBuffers(views) => {
                Some(IrCmd::SetVertexBuffers { start_slot: 0, views })
            }
            FlushCommand::StencilRef(s) => Some(IrCmd::SetStencilRef(s)),
            FlushCommand::BlendFactor(f) => Some(IrCmd::SetBlendFactor(Some(f))),
            FlushCommand::Targets { colors, depth } => Some(IrCmd::SetRtvDsv {
                rtvs: colors,
                dsv: depth.unwrap_or(0),
            }),
            FlushCommand::DepthBounds { min, max } => Some(IrCmd::SetDepthBounds { min, max }),
            FlushCommand::Scissor(rect) => Some(IrCmd::SetScissors(vec![rect])),
            FlushCommand::Viewport(vp) => Some(IrCmd::SetViewports(vec![vp])),
            FlushCommand::Table { compute, root, handle } => Some(IrCmd::BindRootTable {
                compute,
                root_param: root,
                gpu_handle: self.resolve_table_handle(handle),
            }),
            FlushCommand::RootReadView { compute, root, address } => Some(IrCmd::BindRootSrv {
                compute,
                root_param: root,
                gpu_va: address,
            }),
            FlushCommand::RootWriteView { compute, root, address } => Some(IrCmd::BindRootUav {
                compute,
                root_param: root,
                gpu_va: address,
            }),
            FlushCommand::RootConstants { compute, root, words } => Some(IrCmd::SetRootConstants {
                compute,
                root_param: root,
                dest_offset: 0,
                words,
            }),
            FlushCommand::Op126 { .. }
            | FlushCommand::Op75(_)
            | FlushCommand::Op142(_)
            | FlushCommand::NoteTableFill { .. }
            | FlushCommand::NotePipelineLookup { .. }
            | FlushCommand::NoteDrawBindings { .. } => None,
        };
        if let Some(cmd) = ir {
            self.stream.push(&cmd);
            self.emitted_cmds += 1;
        }
    }
}

/// Emits a decoded flush command slice directly into `stream` and increments
/// the Stage 0 `grc_flush_native_draws` counter when any draw/state command is emitted.
pub fn emit_flush_to_pod_stream(
    commands: &[FlushCommand],
    stream: &mut IrStream,
    resolve_bindless: bool,
) -> u64 {
    let mut sink = IrStreamSink::new(stream, resolve_bindless);
    for cmd in commands {
        sink.emit(cmd.clone());
    }
    let count = sink.emitted_cmds;
    if count > 0 {
        GLOBAL_COUNTERS
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
    }
    count
}

/// Compares engine-recorded and shadow-decoded flush sequences 1:1.
/// Returns `None` on exact match or a human-readable first mismatch string.
pub fn compare_sequences(engine: &[FlushCommand], ours: &[FlushCommand]) -> Option<String> {
    let min_len = engine.len().min(ours.len());
    for i in 0..min_len {
        if engine[i] != ours[i] {
            return Some(format!(
                "cmd #{}: engine={:?} ours={:?}",
                i + 1,
                engine[i],
                ours[i]
            ));
        }
    }
    if engine.len() != ours.len() {
        return Some(format!(
            "command count mismatch: engine={} ours={}",
            engine.len(),
            ours.len()
        ));
    }
    None
}

/// Engine callback interface abstracting table allocation, barriers, pipeline
/// lookup, and nested bindings during dry-run verification or native flush.
pub trait FlushEngine {
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        description: *const u8,
        cached_field_off: usize,
        narrow: bool,
    ) -> u64;
    fn barriers(&mut self, ctx: *mut u8, narrow: bool);
    fn pipeline_lookup(
        &mut self,
        ctx: *mut u8,
        key: &[u8; PIPELINE_KEY_BYTES],
        wait: bool,
    ) -> *const u8;
    fn pipeline_record(&mut self, ctx: *mut u8, computed: u64, field_off: usize) -> u64 {
        let _ = (ctx, field_off);
        computed
    }
    fn draw_bindings(&mut self, ctx: *mut u8, mask: u64);
    fn resource_tracked(&self, resource: u64) -> bool {
        let _ = resource;
        false
    }
    fn depth_bounds_for_state(&self, state: u16, ctx_pair: u64) -> u64 {
        let _ = state;
        ctx_pair
    }
}

/// Dry-run [`FlushEngine`] that never mutates live title state and records
/// hook annotations matching `lowtide-vi`'s `DryEngine`.
pub struct DryFlushEngine<'a, S: CmdSink> {
    pub sink: &'a mut S,
    pub descriptor_delta: u64,
    pub late_records: u64,
}

impl<S: CmdSink> FlushEngine for DryFlushEngine<'_, S> {
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        description: *const u8,
        cached_field_off: usize,
        narrow: bool,
    ) -> u64 {
        let handle: u64 = read_unaligned_copy(ctx, cached_field_off);
        if !narrow {
            self.sink.emit(FlushCommand::NoteTableFill {
                description: description as u64,
                destination: handle.wrapping_sub(self.descriptor_delta),
            });
        }
        handle
    }

    fn barriers(&mut self, _ctx: *mut u8, _narrow: bool) {}

    fn pipeline_lookup(
        &mut self,
        ctx: *mut u8,
        key: &[u8; PIPELINE_KEY_BYTES],
        wait: bool,
    ) -> *const u8 {
        self.sink
            .emit(FlushCommand::NotePipelineLookup { wait, key: *key });
        read_unaligned_copy(ctx, 0)
    }

    fn pipeline_record(&mut self, ctx: *mut u8, computed: u64, field_off: usize) -> u64 {
        let seen: u64 = read_unaligned_copy(ctx, field_off);
        if seen != computed {
            self.late_records += 1;
        }
        seen
    }

    fn draw_bindings(&mut self, _ctx: *mut u8, mask: u64) {
        self.sink.emit(FlushCommand::NoteDrawBindings { mask });
    }
}

// ============================================================================
// The 4 `grcContext::Flush` Decoders
// ============================================================================

fn emit_root_arguments(
    layout: &FlushLayout,
    ctx: &ContextShadow,
    sink: &mut impl CmdSink,
    program: *const u8,
    fields: &ProgramFields,
    mask: u64,
    compute: bool,
    constants_off: usize,
) {
    let d = &layout.draw;
    let m = &layout.masks;
    if (mask & m.root_read) != 0 {
        let count = read_unaligned_copy::<u8>(program, fields.read_count) as usize;
        let base_root = read_unaligned_copy::<u8>(program, fields.read_root) as u16;
        let arr_off = if compute { d.compute_read } else { d.draw_read };
        for i in 0..count {
            let addr = ctx.get_u64(arr_off + i * 8);
            sink.emit(FlushCommand::RootReadView {
                compute,
                root: base_root + i as u16,
                address: addr,
            });
        }
    }
    if (mask & m.root_write) != 0 {
        let count = read_unaligned_copy::<u8>(program, fields.write_count) as usize;
        let base_root = read_unaligned_copy::<u8>(program, fields.write_root) as u16;
        let arr_off = if compute { d.compute_write } else { d.draw_write };
        for i in 0..count {
            let addr = ctx.get_u64(arr_off + i * 8);
            sink.emit(FlushCommand::RootWriteView {
                compute,
                root: base_root + i as u16,
                address: addr,
            });
        }
    }
    if (mask & m.root_constants) != 0 {
        let count = read_unaligned_copy::<u8>(program, fields.constants_count) as usize;
        if count != 0 {
            let root = read_unaligned_copy::<u8>(program, fields.constants_root) as u16;
            let mut raw = vec![0u8; count * 4];
            ctx.read_bytes(constants_off, &mut raw);
            let words = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            sink.emit(FlushCommand::RootConstants {
                compute,
                root,
                words,
            });
        }
    }
}

/// Builds the 32-byte draw pipeline lookup key from `ctx`.
pub fn build_pipeline_key(layout: &FlushLayout, ctx: &ContextShadow) -> [u8; PIPELINE_KEY_BYTES] {
    let d = &layout.draw;
    let o = &layout.objects;
    let k = &layout.key;
    let mut key = [0u8; PIPELINE_KEY_BYTES];
    ctx.read_bytes(d.draw_program, &mut key[k.program..k.program + 8]);
    ctx.read_bytes(d.key_low, &mut key[k.low..k.low + 8]);
    ctx.read_bytes(d.key_word, &mut key[k.word..k.word + 2]);
    ctx.read_bytes(d.key_state, &mut key[k.state..k.state + 2]);
    ctx.read_bytes(d.key_byte, &mut key[k.byte..k.byte + 1]);
    key[k.bits] = ctx.get_u8(d.key_bits) & k.bits_mask;
    let topo = ctx.get_u8(d.topology);
    let kind = if topo == o.class_point {
        o.class_point
    } else if (topo & !1) == o.class_line {
        o.class_line
    } else if topo == o.class_special {
        o.class_special
    } else if topo < o.class_patch_first {
        o.class_triangle
    } else {
        o.class_patch
    };
    key[k.topology_class] = kind;
    ctx.read_bytes(d.key_formats, &mut key[k.formats..k.formats + 8]);
    ctx.read_bytes(d.key_formats_tail, &mut key[k.formats_tail..k.formats_tail + 1]);
    key
}

/// Returns `true` when resource-state tracking is active for pending targets and
/// `draw_state` must delegate to the engine.
#[inline]
pub fn draw_state_needs_engine(layout: &FlushLayout, ctx: &ContextShadow, mask: u64) -> bool {
    (mask & layout.masks.targets) != 0 && ctx.get_u8(layout.draw.track_active) == 1
}

/// Decoder 1/4: `grcContext::Flush` graphics bindings (`SymbolId::GrcFlushDrawBindings`).
pub fn decode_draw_bindings(
    layout: &FlushLayout,
    ctx: &mut ContextShadow,
    sink: &mut impl CmdSink,
    engine: &mut impl FlushEngine,
    mask: u64,
) {
    let d = &layout.draw;
    let o = &layout.objects;
    let m = &layout.masks;
    let program = ctx.get_u64(d.draw_program) as *const u8;
    if program.is_null() {
        return;
    }
    for i in 0..4usize {
        let root = read_unaligned_copy::<u8>(program, o.draw_program.roots + i);
        if root == o.no_root {
            continue;
        }
        let desc = read_unaligned_copy::<*const u8>(program, o.draw_program.descriptions + i * 8);
        let given = ctx.get_u64(d.given_tables + i * 8);
        let field = d.draw_tables + i * 8;
        if ((mask >> i) & m.table_change) == 0 {
            let emitted = ctx.get_u64(field);
            if emitted != 0 {
                if (mask & m.draw_reemit) != 0 {
                    sink.emit(FlushCommand::Table {
                        compute: false,
                        root: root as u16,
                        handle: emitted,
                    });
                }
                continue;
            }
        }
        let handle = if given != 0 {
            given
        } else {
            if desc.is_null() || read_unaligned_copy::<u16>(desc, o.table_count) == 0 {
                continue;
            }
            engine.table_handle(ctx.live_ptr(), desc, field, false)
        };
        ctx.put_u64(field, handle);
        sink.emit(FlushCommand::Table {
            compute: false,
            root: root as u16,
            handle,
        });
    }
    emit_root_arguments(
        layout,
        ctx,
        sink,
        program,
        &o.draw_program,
        mask,
        false,
        d.draw_constants,
    );
}

/// Decoder 2/4: `grcContext::Flush` graphics state (`SymbolId::GrcFlushDrawState`).
pub fn decode_draw_state(
    layout: &FlushLayout,
    ctx: &mut ContextShadow,
    sink: &mut impl CmdSink,
    engine: &mut impl FlushEngine,
    mut mask: u64,
) {
    let d = &layout.draw;
    let o = &layout.objects;
    let m = &layout.masks;
    let program = ctx.get_u64(d.draw_program) as *const u8;
    if program.is_null() {
        return;
    }

    // Topology (fan / quad emulation matches RAGE).
    let topo = ctx.get_u8(d.topology);
    if topo != ctx.get_u8(d.topology_applied) {
        ctx.put_u8(d.topology_applied, topo);
        let emulated = topo == o.topology_fan || topo == o.topology_quads;
        sink.emit(FlushCommand::Topology(u32::from(if emulated {
            o.topology_emulated
        } else {
            topo
        })));
    }

    // Op126 (no dirty bit; compared directly with applied).
    let op126 = ctx.get_u32(d.op126);
    if ((op126 ^ ctx.get_u32(d.op126_applied)) & o.op126_compare) != 0 {
        let pair = [
            (op126 >> o.op126_shift_a) & o.op126_mask,
            (op126 >> o.op126_shift_b) & o.op126_mask,
        ];
        sink.emit(FlushCommand::Op126 {
            value: op126 & o.op126_mask,
            pair,
        });
        ctx.put_u32(d.op126_applied, op126);
    }

    // Pipeline state & root signature + op75.
    let mut record = 0u64;
    let mut signature = 0u64;
    let mut emit_pso = false;
    let given = ctx.get_u64(d.given_pipeline);
    if given == 0 {
        if (mask & m.pipeline_key) != 0 {
            let key = build_pipeline_key(layout, ctx);
            let wait = ctx.get_u8(d.pipeline_wait) != 0;
            let found = engine.pipeline_lookup(ctx.live_ptr(), &key, wait);
            ctx.put_u64(d.applied_pipeline, found as u64);
            if !found.is_null() {
                let raw_rec = read_unaligned_copy::<u64>(found, o.pipeline_record);
                record = engine.pipeline_record(ctx.live_ptr(), raw_rec, d.pipeline);
                ctx.put_u64(d.pipeline, record);
                let obj = read_unaligned_copy::<*const u8>(found, o.pipeline_object);
                if !obj.is_null() {
                    signature = read_unaligned_copy::<u64>(obj, o.object_signature);
                }
            }
            emit_pso = true;
        }
    } else if given != ctx.get_u64(d.applied_pipeline) {
        signature = read_unaligned_copy::<u64>(program, o.draw_program.signature);
        ctx.put_u64(d.applied_pipeline, given);
        let raw_rec = read_unaligned_copy::<u64>(given as *const u8, o.pipeline_record);
        record = engine.pipeline_record(ctx.live_ptr(), raw_rec, d.pipeline);
        ctx.put_u64(d.pipeline, record);
        emit_pso = true;
    }
    if emit_pso {
        if record != 0 {
            sink.emit(FlushCommand::Pipeline { record });
        }
        sink.emit(FlushCommand::Signature {
            compute: false,
            signature,
        });
        if ctx.get_u64(d.op142) == u64::MAX {
            mask |= m.after_signature;
        } else {
            mask |= m.after_signature_op142;
            ctx.put_u64(d.op142_applied, u64::MAX);
        }
        let shared = read_unaligned_copy::<*const u8>(program, o.draw_shared);
        let op75 = u8::from(
            !shared.is_null()
                && (read_unaligned_copy::<u8>(shared, o.shared_flags) & o.shared_op75) != 0,
        );
        if ctx.get_u8(d.op75_applied) != op75 {
            sink.emit(FlushCommand::Op75(u32::from(op75)));
            ctx.put_u8(d.op75_applied, op75);
        }
    }

    // Index buffer view.
    if (mask & m.index) != 0 {
        let buf = ctx.get_u64(d.index_buffer) as *const u8;
        if buf.is_null() {
            sink.emit(FlushCommand::IndexBuffer(None));
        } else {
            let elem = (read_unaligned_copy::<u16>(buf, o.buffer_element) as u32)
                & o.buffer_element_mask;
            let count = read_unaligned_copy::<u32>(buf, o.buffer_count);
            sink.emit(FlushCommand::IndexBuffer(Some(IndexBufferViewIr {
                gpu_va: read_unaligned_copy::<u64>(buf, o.buffer_address),
                size_bytes: count.wrapping_mul(elem),
                format: if elem == o.index_wide_size {
                    o.index_format_wide
                } else {
                    o.index_format_narrow
                },
            })));
        }
    }

    // Vertex buffers (up to 32).
    if (mask & m.vertices) != 0 {
        let count = ctx.get_u32(d.vertex_count).min(32) as usize;
        let mut views = Vec::with_capacity(count);
        for i in 0..count {
            let buf = ctx.get_u64(d.vertex_buffers + i * 8) as *const u8;
            if buf.is_null() {
                continue;
            }
            let packed = ctx.get_u64(d.vertex_layout + i * 8);
            let offset = (packed >> 32) as u32;
            let stride = packed as u32;
            let elem = (read_unaligned_copy::<u16>(buf, o.buffer_element) as u32)
                & o.buffer_element_mask;
            let buf_count = read_unaligned_copy::<u32>(buf, o.buffer_count);
            views.push(VertexBufferViewIr {
                gpu_va: read_unaligned_copy::<u64>(buf, o.buffer_address)
                    .wrapping_add(u64::from(offset)),
                size_bytes: elem.wrapping_mul(buf_count).wrapping_sub(offset),
                stride_bytes: stride,
            });
        }
        if !views.is_empty() {
            sink.emit(FlushCommand::VertexBuffers(views));
        }
    }

    // Stencil ref.
    if (mask & m.stencil) != 0 {
        let s = ctx.get_u32(d.stencil);
        ctx.put_u32(d.stencil_applied, s);
        sink.emit(FlushCommand::StencilRef(s));
    }

    // Op142.
    if (mask & m.op142) != 0 {
        let v = ctx.get_u64(d.op142);
        if ctx.get_u64(d.op142_applied) != v {
            ctx.put_u64(d.op142_applied, v);
            sink.emit(FlushCommand::Op142(v));
        }
    }

    // Blend factor.
    if (mask & m.blend) != 0 {
        let factor = [
            ctx.get_f32(d.blend),
            ctx.get_f32(d.blend + 4),
            ctx.get_f32(d.blend + 8),
            ctx.get_f32(d.blend + 12),
        ];
        sink.emit(FlushCommand::BlendFactor(factor));
        ctx.copy_range(d.blend_applied, d.blend, 16);
    }

    // Render targets + depth target.
    if (mask & m.targets) != 0 {
        let count = ctx.get_u32(d.color_count).min(8) as usize;
        let mut colors = Vec::with_capacity(count);
        for i in 0..count {
            let view = ctx.get_u64(d.color_targets + i * 8) as *const u8;
            if view.is_null() {
                break;
            }
            colors.push(read_unaligned_copy::<u64>(view, o.view_handle));
            let res = read_unaligned_copy::<u64>(view, o.view_resource);
            if engine.resource_tracked(res) {
                ctx.put_u8(d.emitted_any, 1);
            }
        }
        let dsv_view = ctx.get_u64(d.depth_target) as *const u8;
        let depth = if !dsv_view.is_null() {
            let res = read_unaligned_copy::<u64>(dsv_view, o.view_resource);
            if engine.resource_tracked(res) {
                ctx.put_u8(d.emitted_any, 1);
            }
            Some(read_unaligned_copy::<u64>(dsv_view, o.view_handle))
        } else {
            None
        };
        engine.barriers(ctx.live_ptr(), false);
        if (mask & m.targets_emit) != 0 {
            sink.emit(FlushCommand::Targets { colors, depth });
        }
        let ks = ctx.get_u16(d.key_state);
        ctx.put_u16(d.key_state_applied, ks);
    }

    // Depth bounds.
    if (mask & m.depth_bounds) != 0 {
        let state = ctx.get_u16(d.key_state);
        let pair = engine.depth_bounds_for_state(state, ctx.get_u64(d.depth_bounds));
        let min = f32::from_bits(pair as u32);
        let max = f32::from_bits((pair >> 32) as u32);
        let same = ctx.get_f32(d.depth_bounds_applied) == min
            && ctx.get_f32(d.depth_bounds_applied + 4) == max;
        if (mask & m.targets_emit) != 0 || !same {
            ctx.put_u64(d.depth_bounds_applied, pair);
            sink.emit(FlushCommand::DepthBounds { min, max });
        }
    }

    // Scissor clamped to truncated viewport bounds.
    if (mask & m.scissor) != 0 {
        let vx = ctx.get_f32(d.viewport);
        let vy = ctx.get_f32(d.viewport + 4);
        let vw = ctx.get_f32(d.viewport + 8);
        let vh = ctx.get_f32(d.viewport + 12);
        let low = [trunc_f32_to_i32(vx), trunc_f32_to_i32(vy)];
        let high = [trunc_f32_to_i32(vw + vx), trunc_f32_to_i32(vh + vy)];
        let mut sc = [0i32; 4];
        for (i, slot) in sc.iter_mut().enumerate() {
            *slot = ctx.get_u32(d.scissor + i * 4) as i32;
        }
        let rect_in = [
            sc[0],
            sc[1],
            sc[2].wrapping_add(sc[0]),
            sc[3].wrapping_add(sc[1]),
        ];
        let mut rect = [0i32; 4];
        for i in 0..4 {
            let lo = low[i & 1];
            let hi = high[i & 1];
            let clipped = if rect_in[i] < hi { rect_in[i] } else { hi };
            rect[i] = if lo > rect_in[i] { lo } else { clipped };
        }
        sink.emit(FlushCommand::Scissor(RectIr {
            left: rect[0],
            top: rect[1],
            right: rect[2],
            bottom: rect[3],
        }));
        ctx.copy_range(d.scissor_applied, d.scissor, 16);
    }

    // Viewport.
    if (mask & m.viewport) != 0 {
        sink.emit(FlushCommand::Viewport(ViewportIr {
            top_left_x: ctx.get_f32(d.viewport),
            top_left_y: ctx.get_f32(d.viewport + 4),
            width: ctx.get_f32(d.viewport + 8),
            height: ctx.get_f32(d.viewport + 12),
            min_depth: ctx.get_f32(d.viewport + 16),
            max_depth: ctx.get_f32(d.viewport + 20),
        }));
        ctx.copy_range(d.viewport_applied, d.viewport, 24);
    }

    engine.barriers(ctx.live_ptr(), false);
    if (mask & m.bindings) != 0 {
        engine.draw_bindings(ctx.live_ptr(), mask);
    }
}

/// Decoder 3/4 & 4/4: `grcContext::Flush` compute state (`narrow == false` for
/// `SymbolId::GrcFlushComputeWide`, `narrow == true` for `SymbolId::GrcFlushComputeNarrow`).
pub fn decode_compute_state(
    layout: &FlushLayout,
    ctx: &mut ContextShadow,
    sink: &mut impl CmdSink,
    engine: &mut impl FlushEngine,
    narrow: bool,
) {
    let d = &layout.draw;
    let n = &layout.narrow;
    let o = &layout.objects;
    let p = &o.compute_program;
    let m = &layout.masks;

    let pipeline_off = if narrow { n.pipeline } else { d.pipeline };
    let sig_off = if narrow { n.signature } else { d.compute_signature };
    let mask_off = if narrow { n.mask } else { d.compute_mask };
    let given_off = if narrow { n.given_tables } else { d.given_tables };
    let tables_off = if narrow { n.tables } else { d.compute_tables };
    let consts_off = if narrow { n.constants } else { d.compute_constants };

    let program = ctx.get_u64(d.compute_program) as *const u8;
    if program.is_null() {
        return;
    }

    let pipeline = read_unaligned_copy::<u64>(program, o.compute_pipeline);
    let skip_reset = !narrow
        && (read_unaligned_copy::<u64>(program, o.compute_flags) & o.compute_skip_mask)
            == o.compute_skip_value;
    if ctx.get_u64(pipeline_off) != pipeline && !skip_reset {
        ctx.put_u64(pipeline_off, pipeline);
        sink.emit(FlushCommand::Pipeline { record: pipeline });
        if !narrow {
            ctx.put_u64(d.applied_pipeline, 0);
            ctx.put_u64(d.draw_mask, m.compute_reset);
        }
    }

    let signature = read_unaligned_copy::<u64>(program, p.signature);
    if ctx.get_u64(sig_off) != signature {
        sink.emit(FlushCommand::Signature {
            compute: true,
            signature,
        });
        ctx.put_u64(sig_off, signature);
        let next_mask = ctx.get_u64(mask_off) | m.compute_after_signature;
        ctx.put_u64(mask_off, next_mask);
    }

    engine.barriers(ctx.live_ptr(), narrow);

    let all_empty = u32::from(o.no_root).wrapping_mul(0x0101_0101);
    if narrow || read_unaligned_copy::<u32>(program, p.roots) != all_empty {
        for i in 0..4usize {
            let root = read_unaligned_copy::<u8>(program, p.roots + i);
            if root == o.no_root {
                continue;
            }
            let desc = read_unaligned_copy::<*const u8>(program, p.descriptions + i * 8);
            let given = ctx.get_u64(given_off + i * 8);
            let field = tables_off + i * 8;
            let cur_mask = ctx.get_u64(mask_off);
            if ((cur_mask >> i) & m.table_change) == 0 {
                let emitted = ctx.get_u64(field);
                if emitted != 0 {
                    if (cur_mask & m.compute_reemit) != 0 {
                        sink.emit(FlushCommand::Table {
                            compute: true,
                            root: root as u16,
                            handle: emitted,
                        });
                    }
                    continue;
                }
            }
            let handle = if given != 0 {
                given
            } else {
                engine.table_handle(ctx.live_ptr(), desc, field, narrow)
            };
            ctx.put_u64(field, handle);
            sink.emit(FlushCommand::Table {
                compute: true,
                root: root as u16,
                handle,
            });
        }
    }

    let final_mask = ctx.get_u64(mask_off);
    emit_root_arguments(layout, ctx, sink, program, p, final_mask, true, consts_off);
    ctx.put_u64(mask_off, 0);
}

/// Runs dry-run equivalence verification for one flush call against `engine_cmds`
/// and the live post-original context, updating Stage 0 `grc_flush_verified` /
/// `grc_flush_mismatches`.
pub fn verify_flush_equivalence(
    shadow: &ContextShadow,
    engine_cmds: &[FlushCommand],
    our_cmds: &[FlushCommand],
    stats: &GrcFlushCounters,
) -> Result<(), String> {
    if let Some(diff) = compare_sequences(engine_cmds, our_cmds) {
        stats.grc_flush_mismatches.fetch_add(1, Ordering::Relaxed);
        return Err(diff);
    }
    if let Some(cd) = shadow.first_difference() {
        stats.grc_flush_mismatches.fetch_add(1, Ordering::Relaxed);
        return Err(format!(
            "context +{:#x}: engine={:#x} ours={:#x}",
            cd.offset, cd.engine, cd.ours
        ));
    }
    if shadow.stray_writes() != 0 {
        stats.grc_flush_mismatches.fetch_add(1, Ordering::Relaxed);
        return Err(format!("{} stray shadow bytes written", shadow.stray_writes()));
    }
    stats.grc_flush_verified.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layout() -> FlushLayout {
        let mut l = FlushLayout::retail_1_0_2_1_bindings_and_compute();
        // Compact synthetic offsets so tests stay inside a small stack/vec buffer.
        l.masks.table_change = 1;
        l.masks.draw_reemit = 1 << 4;
        l.masks.compute_reemit = 1 << 5;
        l.masks.root_read = 1 << 6;
        l.masks.root_write = 1 << 7;
        l.masks.root_constants = 1 << 8;
        l.masks.pipeline_key = 1 << 9;
        l.masks.index = 1 << 10;
        l.masks.vertices = 1 << 11;
        l.masks.stencil = 1 << 12;
        l.masks.op142 = 1 << 13;
        l.masks.blend = 1 << 14;
        l.masks.targets = 1 << 15;
        l.masks.targets_emit = 1 << 16;
        l.masks.depth_bounds = 1 << 17;
        l.masks.scissor = 1 << 18;
        l.masks.viewport = 1 << 19;
        l.masks.bindings = 1 << 20;
        l.masks.after_signature = 1 << 21;
        l.masks.after_signature_op142 = 1 << 22;
        l.masks.compute_reset = 0x1F_FFFF;
        l.masks.compute_after_signature = 0x70;

        l.draw = DrawFields {
            list: 0x00,
            list_block: 0x08,
            draw_program: 0x10,
            compute_program: 0x18,
            blend: 0x20,
            blend_applied: 0x30,
            key_low: 0x40,
            given_pipeline: 0x48,
            applied_pipeline: 0x50,
            viewport: 0x58,
            viewport_applied: 0x70,
            scissor: 0x88,
            scissor_applied: 0x98,
            op142: 0xA8,
            op142_applied: 0xB0,
            stencil: 0xB8,
            stencil_applied: 0xBC,
            key_byte: 0xC0,
            key_state: 0xC2,
            key_state_applied: 0xC4,
            depth_bounds: 0xC8,
            depth_bounds_applied: 0xD0,
            key_word: 0xD8,
            key_bits: 0xDA,
            topology: 0xDB,
            topology_applied: 0xDC,
            op126: 0xE0,
            op126_applied: 0xE4,
            key_formats: 0xE8,
            key_formats_tail: 0xF0,
            vertex_buffers: 0xF8,
            vertex_count: 0x138,
            vertex_layout: 0x140,
            draw_mask: 0x180,
            compute_mask: 0x188,
            index_buffer: 0x190,
            color_targets: 0x198,
            depth_target: 0x1D8,
            color_count: 0x1E0,
            pipeline_wait: 0x1E4,
            track_active: 0x1E5,
            emitted_any: 0x1E6,
            pipeline: 0x1E8,
            compute_signature: 0x1F0,
            given_tables: 0x1F8,
            draw_tables: 0x218,
            compute_tables: 0x238,
            draw_read: 0x258,
            draw_write: 0x268,
            compute_read: 0x278,
            compute_write: 0x288,
            draw_constants: 0x298,
            compute_constants: 0x2B8,
            op75_applied: 0x2D8,
        };
        l.narrow = NarrowFields {
            list: 0x300,
            list_block: 0x308,
            mask: 0x310,
            pipeline: 0x318,
            signature: 0x320,
            given_tables: 0x328,
            tables: 0x348,
            constants: 0x368,
        };
        l.objects.topology_fan = 6;
        l.objects.topology_quads = 13;
        l.objects.topology_emulated = 4;
        l.objects.class_point = 1;
        l.objects.class_line = 2;
        l.objects.class_special = 6;
        l.objects.class_triangle = 4;
        l.objects.class_patch = 33;
        l.objects.class_patch_first = 33;
        l.objects.op126_shift_a = 4;
        l.objects.op126_shift_b = 8;
        l.objects.op126_mask = 0xF;
        l.objects.op126_compare = 0xFFF;
        l.objects.shared_flags = 0x04;
        l.objects.shared_op75 = 0x02;
        l.objects.draw_shared = 0x60;
        l.objects.pipeline_record = 0x08;
        l.objects.pipeline_object = 0x10;
        l.objects.object_signature = 0x18;
        l.objects.view_resource = 0x08;
        l.objects.view_handle = 0x10;
        l
    }

    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn write_f32(buf: &mut [u8], off: usize, v: f32) {
        write_u32(buf, off, v.to_bits());
    }

    #[test]
    fn env_mode_resolution_prefers_verify_and_defaults_off() {
        assert_eq!(resolve_flush_mode(None, None), FlushMode::Off);
        assert_eq!(resolve_flush_mode(Some("0"), Some("0")), FlushMode::Off);
        assert_eq!(resolve_flush_mode(Some("1"), None), FlushMode::Verify);
        assert_eq!(resolve_flush_mode(Some("true"), Some("1")), FlushMode::Verify);
        assert_eq!(resolve_flush_mode(Some("0"), Some("1")), FlushMode::Native);
        assert_eq!(resolve_flush_mode(None, Some("on")), FlushMode::Native);
    }

    #[test]
    fn table_fill_compose_and_compare_fill_detect_match_pending_and_diff() {
        let d_srv = [0x11u8; DESCRIPTOR_BYTES];
        let d_null0 = [0xA0u8; DESCRIPTOR_BYTES];
        let d_null4 = [0xA4u8; DESCRIPTOR_BYTES];
        let d_uav = [0x22u8; DESCRIPTOR_BYTES];
        let d_cbv = [0x33u8; DESCRIPTOR_BYTES];
        let d_null_uav = [0xB0u8; DESCRIPTOR_BYTES];
        let d_null_cbv = [0xC0u8; DESCRIPTOR_BYTES];

        let null_srvs = [
            d_null0.as_ptr(),
            d_null0.as_ptr(),
            d_null0.as_ptr(),
            d_null0.as_ptr(),
            d_null4.as_ptr(),
        ];
        let null_uavs = [d_null_uav.as_ptr(); 5];
        let null_cbvs = [d_null_cbv.as_ptr(); 1];
        let layout = TableFillLayout::retail_1_0_2_1_gfx(
            null_srvs.as_ptr(),
            null_uavs.as_ptr(),
            null_cbvs.as_ptr(),
        );

        let mut view_srv = [0u8; 0x40];
        let mut view_uav = [0u8; 0x40];
        let mut view_cbv = [0u8; 0x40];
        write_u64(&mut view_srv, 0x18, d_srv.as_ptr() as u64);
        write_u64(&mut view_uav, 0x18, d_uav.as_ptr() as u64);
        write_u64(&mut view_cbv, 0x38, d_cbv.as_ptr() as u64);

        let mut ctx = vec![0u8; 0x13000];
        // SRV slot 1 -> valid, slot 2 -> null w/ shape_flag (picks null4), slot 3 -> pending (skipped)
        write_u64(&mut ctx, 0x0040 + 8, view_srv.as_ptr() as u64);
        write_u16(&mut ctx, 0x6200 + 3 * 2, 1); // pending!
        // UAV slot 0 -> valid
        write_u64(&mut ctx, 0x39C0, view_uav.as_ptr() as u64);
        // CBV slot 4 -> valid
        write_u64(&mut ctx, 0x5540 + 4 * 8, view_cbv.as_ptr() as u64);

        let mut table = vec![0u8; 0x18 + 5 * 4];
        table[0x0B] = 3; // 3 SRVs
        table[0x0D] = 1; // 1 UAV
        table[0x0F] = 1; // 1 CBV
        let entries: [u32; 5] = [
            (0 << 16) | 1,               // SRV slot 1 -> pos 0
            (1 << 16) | 0x8000 | 2,      // SRV slot 2 (null, shape_flag) -> pos 1
            (2 << 16) | 3,               // SRV slot 3 (pending) -> pos 2
            (3 << 16) | 0,               // UAV slot 0 -> pos 3
            (4 << 16) | 4,               // CBV slot 4 -> pos 4
        ];
        for (i, e) in entries.iter().enumerate() {
            write_u32(&mut table, 0x18 + i * 4, *e);
        }

        let block = unsafe { ctx.as_mut_ptr().add(layout.list_block_off) };
        let mut engine_dst = vec![0xEEu8; 5 * DESCRIPTOR_BYTES];
        engine_dst[0..32].copy_from_slice(&d_srv);
        engine_dst[32..64].copy_from_slice(&d_null4);
        // pos 2 is pending; engine resolved it to anything — compare_fill must skip it.
        engine_dst[96..128].copy_from_slice(&d_uav);
        engine_dst[128..160].copy_from_slice(&d_cbv);

        let stats = GrcFlushCounters::new();
        let ok = unsafe { compare_fill(&layout, block, table.as_ptr(), engine_dst.as_ptr(), &stats) };
        assert_eq!(ok.entries, 5);
        assert_eq!(ok.same, 4);
        assert_eq!(ok.different, 0);
        assert_eq!(ok.still_pending, 1);
        assert_eq!(ok.first_diff, None);
        assert_eq!(stats.table_fill_verified.load(Ordering::Relaxed), 4);
        assert_eq!(stats.table_fill_mismatches.load(Ordering::Relaxed), 0);

        // Corrupt pos 3 (UAV slot 0) and confirm mismatch detection records (group=1, slot=0).
        engine_dst[96] ^= 0xFF;
        let bad = unsafe { compare_fill(&layout, block, table.as_ptr(), engine_dst.as_ptr(), &stats) };
        assert_eq!(bad.different, 1);
        assert_eq!(bad.first_diff, Some((1, 0)));
        assert_eq!(stats.table_fill_mismatches.load(Ordering::Relaxed), 1);
        assert_eq!(
            stats.table_fill_first_diff.load(Ordering::Relaxed),
            (1u64 << 32) | 0
        );
    }

    #[test]
    fn context_shadow_isolates_writes_and_catches_stray_and_diffs() {
        let mut mem = [0u8; 128];
        write_u64(&mut mem, 16, 0x1111);
        let mut shadow = ContextShadow::live(mem.as_mut_ptr());
        assert!(shadow.shadow(&[ContextWindow { offset: 16, size: 8 }]));
        shadow.put_u64(16, 0x2222);
        assert_eq!(shadow.get_u64(16), 0x2222);
        assert_eq!(u64::from_le_bytes(mem[16..24].try_into().unwrap()), 0x1111);
        let diff = shadow.first_difference().unwrap();
        assert_eq!(diff, ContextDiff { offset: 16, engine: 0x1111, ours: 0x2222 });

        // Matching live update clears diff; writing outside declared window increments stray_writes.
        write_u64(&mut mem, 16, 0x2222);
        assert_eq!(shadow.first_difference(), None);
        shadow.put_u8(64, 0xAA);
        assert_eq!(shadow.stray_writes(), 1);
    }

    #[test]
    fn decode_all_four_flushes_and_verify_equivalence() {
        let l = test_layout();
        let mut ctx = vec![0u8; 0x400];
        let mut draw_prog = vec![0u8; 0x140];
        let mut cmp_prog = vec![0u8; 0x140];
        let mut shared = vec![0u8; 0x10];
        shared[l.objects.shared_flags] = l.objects.shared_op75;
        let desc = [0x01u8; 16]; // table_count (+8) != 0

        // Draw program: table 0 -> root 2, others 0xFF; 1 read @ root 5, 1 write @ root 6, 2 consts @ root 7.
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[2, 0xFF, 0xFF, 0xFF]);
        write_u64(&mut draw_prog, l.objects.draw_program.descriptions, desc.as_ptr() as u64);
        draw_prog[l.objects.draw_program.read_root] = 5;
        draw_prog[l.objects.draw_program.read_count] = 1;
        draw_prog[l.objects.draw_program.write_root] = 6;
        draw_prog[l.objects.draw_program.write_count] = 1;
        draw_prog[l.objects.draw_program.constants_root] = 7;
        draw_prog[l.objects.draw_program.constants_count] = 2;
        write_u64(&mut draw_prog, l.objects.draw_program.signature, 0xAAAA_0001);
        write_u64(&mut draw_prog, l.objects.draw_shared, shared.as_ptr() as u64);

        // Compute program: table 0 -> root 0, others 0xFF; pipeline 0xDEAD_BEEF, sig 0xBBBB_0002.
        cmp_prog[l.objects.compute_program.roots..l.objects.compute_program.roots + 4]
            .copy_from_slice(&[0, 0xFF, 0xFF, 0xFF]);
        write_u64(&mut cmp_prog, l.objects.compute_program.descriptions, desc.as_ptr() as u64);
        write_u64(&mut cmp_prog, l.objects.compute_pipeline, 0xDEAD_BEEF);
        write_u64(&mut cmp_prog, l.objects.compute_program.signature, 0xBBBB_0002);

        write_u64(&mut ctx, l.draw.draw_program, draw_prog.as_ptr() as u64);
        write_u64(&mut ctx, l.draw.compute_program, cmp_prog.as_ptr() as u64);
        write_u64(&mut ctx, l.draw.given_tables, 0x5555_0001);
        write_u64(&mut ctx, l.draw.draw_read, 0x9000_1000);
        write_u64(&mut ctx, l.draw.draw_write, 0x9000_2000);
        write_u32(&mut ctx, l.draw.draw_constants, 42);
        write_u32(&mut ctx, l.draw.draw_constants + 4, 99);

        // 1. Draw bindings
        let mut bind_shadow = ContextShadow::live(ctx.as_mut_ptr());
        let mask = l.masks.table_change | l.masks.root_read | l.masks.root_write | l.masks.root_constants;
        let mut bind_sink = FlushVerifySink::default();
        let mut dry2 = DryFlushEngine { sink: &mut FlushVerifySink::default(), descriptor_delta: 0, late_records: 0 };
        decode_draw_bindings(&l, &mut bind_shadow, &mut bind_sink, &mut dry2, mask);
        assert_eq!(
            bind_sink.commands,
            vec![
                FlushCommand::Table { compute: false, root: 2, handle: 0x5555_0001 },
                FlushCommand::RootReadView { compute: false, root: 5, address: 0x9000_1000 },
                FlushCommand::RootWriteView { compute: false, root: 6, address: 0x9000_2000 },
                FlushCommand::RootConstants { compute: false, root: 7, words: vec![42, 99] },
            ]
        );

        // 2. Draw state (fan -> emulated triangle, viewport/scissor clamp, stencil, blend, op142)
        let mut pipe_obj = [0u8; 0x20];
        write_u64(&mut pipe_obj, l.objects.pipeline_record, 0x7777_0001);
        write_u64(&mut ctx, l.draw.given_pipeline, pipe_obj.as_ptr() as u64);
        // Pre-populate post-engine `ctx.pipeline` matching dry-run snapshot semantics.
        write_u64(&mut ctx, l.draw.pipeline, 0x7777_0001);
        ctx[l.draw.topology] = l.objects.topology_fan;
        ctx[l.draw.topology_applied] = 1;
        write_u32(&mut ctx, l.draw.stencil, 0x5A);
        write_f32(&mut ctx, l.draw.viewport, 10.0);
        write_f32(&mut ctx, l.draw.viewport + 4, 20.0);
        write_f32(&mut ctx, l.draw.viewport + 8, 100.0);
        write_f32(&mut ctx, l.draw.viewport + 12, 80.0);
        write_f32(&mut ctx, l.draw.viewport + 20, 1.0);
        write_u32(&mut ctx, l.draw.scissor, 0);      // clamped to 10
        write_u32(&mut ctx, l.draw.scissor + 4, 25); // stays 25
        write_u32(&mut ctx, l.draw.scissor + 8, 200); // 200 clamped to 110
        write_u32(&mut ctx, l.draw.scissor + 12, 200); // 225 clamped to 100
        let mut state_shadow = ContextShadow::live(ctx.as_mut_ptr());
        assert!(state_shadow.shadow(&draw_state_windows(&l)));
        let mut state_sink = FlushVerifySink::default();
        let mut state_engine = DryFlushEngine { sink: &mut FlushVerifySink::default(), descriptor_delta: 0, late_records: 0 };
        let st_mask = l.masks.stencil | l.masks.scissor | l.masks.viewport;
        decode_draw_state(&l, &mut state_shadow, &mut state_sink, &mut state_engine, st_mask);
        assert_eq!(state_engine.late_records, 0);
        assert!(state_sink.commands.contains(&FlushCommand::Topology(4)));
        assert!(state_sink.commands.contains(&FlushCommand::Pipeline { record: 0x7777_0001 }));
        assert!(state_sink.commands.contains(&FlushCommand::Op75(1)));
        assert!(state_sink.commands.contains(&FlushCommand::StencilRef(0x5A)));
        assert!(state_sink.commands.contains(&FlushCommand::Scissor(RectIr {
            left: 10,
            top: 25,
            right: 110,
            bottom: 100,
        })));
        assert!(!draw_state_needs_engine(&l, &state_shadow, l.masks.targets));
        ctx[l.draw.track_active] = 1;
        assert!(draw_state_needs_engine(&l, &ContextShadow::live(ctx.as_mut_ptr()), l.masks.targets));

        // 3. Compute wide (resets draw_mask + applied_pipeline)
        write_u64(&mut ctx, l.draw.applied_pipeline, 0x1234);
        write_u64(&mut ctx, l.draw.compute_mask, 0);
        let mut wide_ctx = ctx.clone();
        let mut wide_shadow = ContextShadow::live(wide_ctx.as_mut_ptr());
        let mut wide_sink = FlushVerifySink::default();
        let mut wide_eng = DryFlushEngine { sink: &mut FlushVerifySink::default(), descriptor_delta: 0, late_records: 0 };
        decode_compute_state(&l, &mut wide_shadow, &mut wide_sink, &mut wide_eng, false);
        assert_eq!(wide_shadow.get_u64(l.draw.applied_pipeline), 0);
        assert_eq!(wide_shadow.get_u64(l.draw.draw_mask), l.masks.compute_reset);
        assert_eq!(wide_shadow.get_u64(l.draw.compute_mask), 0);
        assert!(wide_sink.commands.contains(&FlushCommand::Pipeline { record: 0xDEAD_BEEF }));
        assert!(wide_sink.commands.contains(&FlushCommand::Signature { compute: true, signature: 0xBBBB_0002 }));

        // 4. Compute narrow
        write_u64(&mut ctx, l.narrow.given_tables, 0x8888_0001);
        let mut narrow_shadow = ContextShadow::live(ctx.as_mut_ptr());
        let mut narrow_sink = FlushVerifySink::default();
        let mut narrow_eng = DryFlushEngine { sink: &mut FlushVerifySink::default(), descriptor_delta: 0, late_records: 0 };
        decode_compute_state(&l, &mut narrow_shadow, &mut narrow_sink, &mut narrow_eng, true);
        assert_eq!(narrow_shadow.get_u64(l.narrow.mask), 0);
        assert!(narrow_sink.commands.contains(&FlushCommand::Table { compute: true, root: 0, handle: 0x8888_0001 }));

        // Compare sequences + Stage 0 counters
        let stats = GrcFlushCounters::new();
        assert!(verify_flush_equivalence(
            &ContextShadow::live(ctx.as_mut_ptr()),
            &narrow_sink.commands,
            &narrow_sink.commands,
            &stats
        ).is_ok());
        assert_eq!(stats.grc_flush_verified.load(Ordering::Relaxed), 1);
        assert_eq!(stats.grc_flush_mismatches.load(Ordering::Relaxed), 0);

        let mut altered = narrow_sink.commands.clone();
        altered.pop();
        assert!(verify_flush_equivalence(
            &ContextShadow::live(ctx.as_mut_ptr()),
            &narrow_sink.commands,
            &altered,
            &stats
        ).is_err());
        assert_eq!(stats.grc_flush_mismatches.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn pod_ir_emission_resolves_persistent_bindless_slots() {
        let view_key = 0xFEED_FACE_0000_0042_u64;
        let slot = bindless_slot_for_view(view_key, BindlessHeapKind::Resource, 77)
            .expect("persistent slot assigned");
        assert_eq!(slot.slot_index, 77);
        assert!(persistent_bindless_slot_count() >= 1);

        let cmds = [
            FlushCommand::Pipeline { record: 0x4444 },
            FlushCommand::Signature { compute: false, signature: 0x5555 },
            FlushCommand::Table { compute: false, root: 2, handle: view_key },
            FlushCommand::RootConstants { compute: false, root: 7, words: vec![1, 2, 3] },
        ];
        let mut stream = IrStream::new(0, 0, 1);
        let emitted = emit_flush_to_pod_stream(&cmds, &mut stream, true);
        assert_eq!(emitted, 4);
        let decoded = stream.decode_all().expect("valid POD stream");
        assert_eq!(decoded.len(), 4);
        assert_eq!(
            decoded[2],
            IrCmd::BindRootTable { compute: false, root_param: 2, gpu_handle: 77 }
        );
        assert!(GLOBAL_COUNTERS.snapshot().grc_flush_native_draws >= 1);
    }
}
