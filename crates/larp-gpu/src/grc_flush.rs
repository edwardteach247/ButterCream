//! Thin runtime wrapper over [`larp_bindless`] (`FN2-ARC.2` / `FN2-GFX.3` Step B).
//!
//! All pure, D3D12-free `grcContext::Flush` / `table_fill` decoders, shadow
//! equivalence verification, zero-alloc recording helpers (`SmallDescKey`,
//! `RootDirtyMask`), and sharded lock-free persistent 1:1 SM 6.6 bindless slot
//! tables live in `crates/larp-bindless`. This module keeps only global runtime
//! state (`LARP_VERIFY_FLUSH` / `LARP_NATIVE_GRC_FLUSH`), `tracing` logging, and
//! the `descriptor::stage` epoch bridge.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub use larp_bindless::*;
use larp_rendergraph::trace::IrStream;

#[path = "descriptor/direct_manifest.rs"]
pub mod direct_manifest;

pub use direct_manifest::{
    DIRECT_MANIFEST_SHARDS, DirectManifestCache, DirectManifestRecord, ProgramHashCache,
    ProgramShaderHashes, SM66_MIN_SHADER_MODEL, capture_last_direct_manifest,
    capture_last_direct_manifest_hex, direct_sm66_bindless_enabled,
    direct_sm66_bindless_env_enabled, lookup_direct_manifest, lookup_direct_manifest_for_hashes,
    lookup_direct_manifest_record, lookup_program_shader_hashes, lookup_pso_shader_hashes,
    manifest_to_plan, parse_shader_hash_hex, register_direct_manifest,
    register_program_shader_hashes, register_pso_program_shader_hashes, registered_manifest_count,
    resolve_manifest_to_bindless_slots, sm66_capable, sm66_capable_from_caps,
    sm66_capability_known, user_data_dense_enabled, user_data_dense_env_enabled,
};

use crate::descriptor::indirection::{
    persistent_bindless_slot_count, persistent_bindless_table, persistent_borrow_tracker,
};

/// Returns whether `LARP_VERIFY_FLUSH` (`--verify-flush`) is active.
#[inline(always)]
pub fn verify_flush_enabled() -> bool {
    matches!(boot_flush_mode(), FlushMode::Verify)
}

/// Pure policy for whether `ShardedPersistentBindlessTable` / `BorrowTracker`
/// tracking and persistent-slot mirroring (`S-08`) must stay active.
#[inline(always)]
const fn eval_persistent_bindless_tracking(
    direct_native: bool,
    verify_flush: bool,
    shader_direct_sm66: bool,
) -> bool {
    direct_native || verify_flush || shader_direct_sm66
}

/// Returns `true` when native `grcContext::Flush` consumes persistent SM 6.6
/// bindless slots (`direct_sm66_native_enabled()`), `LARP_VERIFY_FLUSH=1` is
/// active, or direct SM 6.6 shader emission is armed (`S-08` MUST NOT call
/// `host.let_go()` on persistent slots read directly by SM 6.6 shaders).
/// When `false` (default, or capped-heap `LARP_DIRECT_SM66_BINDLESS=1` clamped
/// OFF by `probe_view_limit()`), `descriptor/host.rs` skips per-descriptor-write
/// `ShardedPersistentBindlessTable` and `BorrowTracker` lock/hash churn.
#[inline(always)]
pub fn persistent_bindless_tracking_active() -> bool {
    eval_persistent_bindless_tracking(
        direct_sm66_native_enabled(),
        verify_flush_enabled(),
        larp_shader::emit::direct_sm66_bindless(),
    )
}

/// Pure policy for whether `S-08` (`descriptor.rs:6751`) must mirror
/// persistent title table copies eagerly instead of skipping them.
/// Uncapped 1:1 native SM 6.6 and `LARP_VERIFY_FLUSH=1` stay eager;
/// capped-heap `IndirectionTable` SM 6.6 defers persistent title table copies
/// to `By::Draw` (`State::direct_tables` / `table_lists`), matching default
/// `SM66=0` (`SATURATED=0`).
#[inline(always)]
const fn eval_mirror_persistent_tables(
    direct_native: bool,
    verify_flush: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
) -> bool {
    direct_native || verify_flush || (shader_direct_sm66 && !indirection_enabled)
}

/// Returns `true` when `S-08` (`descriptor.rs:6751`) must mirror persistent
/// title table copies eagerly at `By::Write` instead of letting them go until
/// `By::Draw` (`BNT-105` `f5304..f5320` world-entry saturation fix).
#[inline(always)]
pub fn mirror_persistent_tables_active() -> bool {
    eval_mirror_persistent_tables(
        direct_sm66_native_enabled(),
        verify_flush_enabled(),
        larp_shader::emit::direct_sm66_bindless(),
        crate::descriptor::indirection::indirection_table_enabled(),
    )
}

/// Pure policy for whether `By::Write` buffer descriptors materialize eagerly.
/// Uncapped 1:1 native SM 6.6 (`!indirection_enabled`) stays eager so
/// `ResourceDescriptorHeap` holds live descriptors directly. Capped-heap
/// `IndirectionTable` SM 6.6 (`indirection_enabled == true`) MUST defer
/// `By::Write` buffers to `By::Draw` (`direct_tables` on `SkipDirect`,
/// `table_lists` on `FallbackLegacy`) so unused streaming buffers never
/// exhaust the physical descriptor heap (`BNT-105` saturation on `59bfaf47`).
#[inline(always)]
const fn eval_eager_sm66_write_mirror(
    direct_native: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
) -> bool {
    direct_native || (shader_direct_sm66 && !indirection_enabled)
}

/// Returns `true` when `By::Write` buffer descriptors must materialize eagerly
/// instead of deferring to `By::Draw` so direct uncapped SM 6.6 shaders never
/// observe `neutral_for` null slots (`BNT-105`).
/// Excludes `LARP_VERIFY_FLUSH=1` (non-intrusive shadow verify) and capped-heap
/// `IndirectionTable` mode (where `State::direct_tables` mirrors every drawn
/// view lazily at `By::Draw`).
#[inline(always)]
pub fn eager_sm66_write_mirror() -> bool {
    eval_eager_sm66_write_mirror(
        direct_sm66_native_enabled(),
        larp_shader::emit::direct_sm66_bindless(),
        crate::descriptor::indirection::indirection_table_enabled(),
    )
}

/// Returns whether `LARP_NATIVE_GRC_FLUSH` is active on the live GPU
/// (Step B default-ON on SM 6.6 + Binding Tier 3 GPUs; fail-closed OFF if
/// `!sm66`, `LARP_VERIFY_FLUSH=1`, or `LARP_NATIVE_GRC_FLUSH=0`).
#[inline(always)]
pub fn native_grc_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Native)
}

/// State encoding for [`DIRECT_SM66_NATIVE_GATE`] single-load fast path.
const NATIVE_GATE_UNINIT: u8 = 0;
const NATIVE_GATE_OFF: u8 = 1;
const NATIVE_GATE_ON: u8 = 2;

/// Process-wide cached gate (`0` = probe/device SM 6.6 unknown, `1` = OFF, `2` = ON)
/// so `try_native_draw_bindings` / `try_native_compute_{wide,narrow}` exit in
/// one relaxed byte load with zero manifest/hash/I-cache churn when native
/// SM 6.6 bypass is inactive.
static DIRECT_SM66_NATIVE_GATE: AtomicU8 = AtomicU8::new(NATIVE_GATE_UNINIT);

/// Process-wide cached gate (`0` = unknown, `1` = OFF, `2` = ON) for capped-heap
/// `IndirectionTable`-indexed direct SM 6.6 bindless (`BNT-105`, Option 1).
/// Strictly disjoint from [`DIRECT_SM66_NATIVE_GATE`]: never enables
/// un-indirected `native_grc_flush` on capped heaps.
static DIRECT_SM66_INDIRECTED_GATE: AtomicU8 = AtomicU8::new(NATIVE_GATE_UNINIT);

/// Pure eligibility predicate for direct SM 6.6 native `grcContext::Flush` bypass.
/// Requires all Step B host gates, actual SM 6.6 shader emission
/// (`larp_shader::emit::direct_sm66_bindless()`), legacy `IndirectionTable`
/// disabled (`!indirection_enabled`), and SM 6.6 + Binding Tier 3 hardware
/// (wide uncapped heap where `phys == virt`).
#[inline(always)]
pub const fn direct_sm66_native_predicate(
    flush_mode_native: bool,
    manifest_direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    sm66_capable: bool,
) -> bool {
    flush_mode_native
        && manifest_direct_sm66_env
        && user_data_dense_env
        && shader_direct_sm66
        && !indirection_enabled
        && sm66_capable
}

/// Pure eligibility predicate for capped-heap `IndirectionTable`-indexed
/// direct SM 6.6 bindless (`BNT-105`, `NS3-3.3` Option 1).
/// Requires host AND shader `IndirectionTable` to both remain enabled
/// (`indirection_enabled && shader_indirection_enabled`) so shaders emit
/// `ResourceDescriptorHeap[IndirectionTable[virt]]` while un-indirected
/// `native_grc_flush` (`phys == virt`) stays strictly OFF.
#[inline(always)]
pub const fn direct_sm66_indirected_predicate(
    flush_mode_native: bool,
    manifest_direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    shader_indirection_enabled: bool,
    sm66_capable: bool,
) -> bool {
    flush_mode_native
        && manifest_direct_sm66_env
        && user_data_dense_env
        && shader_direct_sm66
        && indirection_enabled
        && shader_indirection_enabled
        && sm66_capable
}

/// Heap-aware gate evaluator for capped-heap `IndirectionTable`-indexed direct
/// SM 6.6 (`BNT-105`). Strictly OFF on wide uncapped heaps (`capped_heap == Some(false)`)
/// or when host/shader `IndirectionTable` disagrees (e.g. `LARP_INDIRECTION_TABLE=0`).
/// Stays `NATIVE_GATE_UNINIT` while heap cap or SM 6.6 capability is unknown.
#[inline(always)]
const fn eval_direct_sm66_indirected_gate_for_heap(
    boot_native: bool,
    direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    shader_indirection_enabled: bool,
    capped_heap: Option<bool>,
    sm66_known: Option<bool>,
) -> u8 {
    if !boot_native
        || !direct_sm66_env
        || !user_data_dense_env
        || !shader_direct_sm66
        || !indirection_enabled
        || !shader_indirection_enabled
        || matches!(capped_heap, Some(false))
    {
        return NATIVE_GATE_OFF;
    }
    match (sm66_known, capped_heap) {
        (Some(false), _) => NATIVE_GATE_OFF,
        (Some(true), Some(true)) => NATIVE_GATE_ON,
        _ => NATIVE_GATE_UNINIT,
    }
}

/// Evaluates the cached gate byte without latching `NATIVE_GATE_OFF` while
/// hardware SM 6.6 capability is still unknown (`None`) and static flags are armed.
#[cfg(test)]
#[inline(always)]
const fn eval_direct_sm66_native_gate(
    boot_native: bool,
    direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    sm66_known: Option<bool>,
) -> u8 {
    eval_direct_sm66_native_gate_for_heap(
        boot_native,
        direct_sm66_env,
        user_data_dense_env,
        shader_direct_sm66,
        indirection_enabled,
        Some(false),
        sm66_known,
    )
}

/// Heap-aware gate evaluator keeping un-indirected `grcContext::Flush` native
/// bypass strictly OFF on capped heaps (`capped_heap == Some(true)`) and
/// undecided (`NATIVE_GATE_UNINIT`) while heap cap or SM 6.6 capability is unknown.
#[inline(always)]
const fn eval_direct_sm66_native_gate_for_heap(
    boot_native: bool,
    direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    capped_heap: Option<bool>,
    sm66_known: Option<bool>,
) -> u8 {
    if !(boot_native
        && direct_sm66_env
        && user_data_dense_env
        && shader_direct_sm66
        && !indirection_enabled)
        || matches!(capped_heap, Some(true))
    {
        return NATIVE_GATE_OFF;
    }
    match (sm66_known, capped_heap) {
        (Some(false), _) => NATIVE_GATE_OFF,
        (Some(true), Some(false)) => NATIVE_GATE_ON,
        _ => NATIVE_GATE_UNINIT,
    }
}

/// Pure helper evaluating whether legacy `IndirectionTable` is fully bypassed
/// by at least one live native SM 6.6 flush draw.
#[inline(always)]
const fn eval_native_bypass_active(
    direct_sm66_native: bool,
    indirection_enabled: bool,
    native_draws: u64,
) -> bool {
    direct_sm66_native && !indirection_enabled && native_draws > 0
}

/// Finalizes the resolved gate byte against effective runtime
/// `indirection_table_enabled()` once `sm66_known` and `capped_heap` are resolved,
/// ensuring `NATIVE_GATE_ON` can NEVER latch when `IndirectionTable` remains ON.
#[inline(always)]
const fn finalize_direct_sm66_native_gate(gate: u8, indirection_effective: bool) -> u8 {
    if gate == NATIVE_GATE_ON && indirection_effective {
        NATIVE_GATE_OFF
    } else {
        gate
    }
}

#[cold]
#[inline(never)]
fn direct_sm66_native_enabled_slow() -> bool {
    let boot_native = matches!(boot_flush_mode(), FlushMode::Native);
    let direct_env = direct_manifest::direct_sm66_bindless_env_enabled();
    let dense_env = direct_manifest::user_data_dense_env_enabled();
    let shader_direct = larp_shader::emit::direct_sm66_bindless();
    let indirection_env_on = crate::descriptor::indirection::indirection_table_env_enabled();
    let title_limit = larp_shader::emit::view_title_limit();
    let capped_heap =
        (title_limit != 0).then_some(title_limit < crate::descriptor::indirection::VIRTUAL_VIEWS_MAX);
    let sm66_known = direct_manifest::sm66_capability_known();
    let next = eval_direct_sm66_native_gate_for_heap(
        boot_native,
        direct_env,
        dense_env,
        shader_direct,
        indirection_env_on,
        capped_heap,
        sm66_known,
    );
    if next != NATIVE_GATE_UNINIT {
        let indirection_on = crate::descriptor::indirection::indirection_table_enabled();
        let next = finalize_direct_sm66_native_gate(next, indirection_on);
        static LOG_ONCE: std::sync::Once = std::sync::Once::new();
        LOG_ONCE.call_once(|| {
            tracing::info!(
                target: "larp_gpu::grc_flush",
                native_gate = next == NATIVE_GATE_ON,
                boot_native,
                direct_env,
                dense_env,
                shader_direct,
                indirection_env_on,
                indirection_on,
                title_limit,
                capped_heap = ?capped_heap,
                sm66_capable = ?sm66_known,
                "grc_flush: resolved direct SM 6.6 native bypass gate (no half-bypass)"
            );
        });
        // Keep the process-global latch clean under `#[cfg(test)]` where
        // `TEST_DIRECT_SM66_BINDLESS` is a per-thread override.
        #[cfg(not(test))]
        DIRECT_SM66_NATIVE_GATE.store(next, Ordering::Relaxed);
        return next == NATIVE_GATE_ON;
    }
    false
}

/// Boot-time env-only check (safe BEFORE `D3D12CreateDevice`) for whether all
/// Step B paired switches AND actual shader emission (`LARP_DIRECT_SM66_BINDLESS=1`,
/// `LARP_INDIRECTION_TABLE=0`, `LARP_USER_DATA_DENSE=1`, `LARP_NATIVE_GRC_FLUSH!=0`,
/// `!LARP_VERIFY_FLUSH`) are armed. Runtime dispatch additionally gates on [`sm66_capable`].
#[inline(always)]
pub fn step_b_env_enabled() -> bool {
    matches!(boot_flush_mode(), FlushMode::Native)
        && direct_manifest::direct_sm66_bindless_env_enabled()
        && direct_manifest::user_data_dense_env_enabled()
        && larp_shader::emit::direct_sm66_bindless()
        && !crate::descriptor::indirection::indirection_table_env_enabled()
}

/// Returns `true` iff all Step B switches are active, shaders actually emit
/// SM 6.6 direct bindless (`larp_shader::emit::direct_sm66_bindless()`), legacy
/// `IndirectionTable` is disabled (`LARP_INDIRECTION_TABLE=0`), AND the live
/// host GPU is confirmed SM 6.6 + Binding Tier 3 capable.
/// Fast path is one relaxed byte load from [`DIRECT_SM66_NATIVE_GATE`].
#[inline(always)]
pub fn direct_sm66_native_enabled() -> bool {
    match DIRECT_SM66_NATIVE_GATE.load(Ordering::Relaxed) {
        NATIVE_GATE_OFF => false,
        NATIVE_GATE_ON => true,
        _ => direct_sm66_native_enabled_slow(),
    }
}

#[cold]
#[inline(never)]
fn direct_sm66_indirected_enabled_slow() -> bool {
    let boot_native = matches!(boot_flush_mode(), FlushMode::Native);
    let direct_env = direct_manifest::direct_sm66_bindless_env_enabled();
    let dense_env = direct_manifest::user_data_dense_env_enabled();
    let shader_direct = larp_shader::emit::direct_sm66_bindless();
    let indirection_on = crate::descriptor::indirection::indirection_table_enabled();
    let shader_indirection_on = larp_shader::emit::indirection_table_enabled();
    let title_limit = larp_shader::emit::view_title_limit();
    let capped_heap =
        (title_limit != 0).then_some(title_limit < crate::descriptor::indirection::VIRTUAL_VIEWS_MAX);
    let sm66_known = direct_manifest::sm66_capability_known();
    let next = eval_direct_sm66_indirected_gate_for_heap(
        boot_native,
        direct_env,
        dense_env,
        shader_direct,
        indirection_on,
        shader_indirection_on,
        capped_heap,
        sm66_known,
    );
    if next != NATIVE_GATE_UNINIT {
        static LOG_ONCE: std::sync::Once = std::sync::Once::new();
        LOG_ONCE.call_once(|| {
            tracing::info!(
                target: "larp_gpu::grc_flush",
                indirected_gate = next == NATIVE_GATE_ON,
                boot_native,
                direct_env,
                dense_env,
                shader_direct,
                indirection_on,
                shader_indirection_on,
                title_limit,
                capped_heap = ?capped_heap,
                sm66_capable = ?sm66_known,
                "grc_flush: resolved capped-heap IndirectionTable-indexed direct SM 6.6 gate (native_grc_flush stays OFF)"
            );
        });
        // Keep the process-global latch clean under `#[cfg(test)]` where
        // `TEST_DIRECT_SM66_BINDLESS` is a per-thread override.
        #[cfg(not(test))]
        DIRECT_SM66_INDIRECTED_GATE.store(next, Ordering::Relaxed);
        return next == NATIVE_GATE_ON;
    }
    false
}

/// Returns `true` iff capped-heap `IndirectionTable`-indexed direct SM 6.6
/// bindless (`BNT-105` Option 1) is live on both host and shader.
/// Strictly disjoint from [`direct_sm66_native_enabled`]: `native_grc_flush` and
/// `ShardedPersistentBindlessTable` direct-manifest bypass stay OFF here so
/// nothing assumes `phys == virt` on capped heaps, while
/// [`eager_sm66_write_mirror`] and [`persistent_bindless_tracking_active`]
/// remain active for safe `SkipDirect` draws.
/// Fast path is one relaxed byte load from [`DIRECT_SM66_INDIRECTED_GATE`].
#[inline(always)]
pub fn direct_sm66_indirected_enabled() -> bool {
    match DIRECT_SM66_INDIRECTED_GATE.load(Ordering::Relaxed) {
        NATIVE_GATE_OFF => false,
        NATIVE_GATE_ON => true,
        _ => direct_sm66_indirected_enabled_slow(),
    }
}

/// Returns `true` when Step B direct SM 6.6 native flush is live AND at least
/// one `DirectBindingManifest` (cold-emitted or warm `v6` cached) is registered.
#[inline(always)]
pub fn direct_manifest_fast_path_active() -> bool {
    direct_sm66_native_enabled() && direct_manifest::registered_manifest_count() > 0
}

/// Returns `true` only when direct SM 6.6 native flush is active, legacy
/// `IndirectionTable` is sunset/disabled (`LARP_INDIRECTION_TABLE=0`), AND at
/// least one native flush draw has bypassed legacy descriptor tables.
/// Keeps `IndirectionTable` active whenever `LARP_INDIRECTION_TABLE != 0` so
/// legacy/replaced shaders and virtual slots above `PORTABLE_VIEWS` stay safe.
#[inline(always)]
pub fn native_bypass_active() -> bool {
    eval_native_bypass_active(
        direct_sm66_native_enabled(),
        crate::descriptor::indirection::indirection_table_enabled(),
        GLOBAL_COUNTERS
            .grc_flush_native_draws
            .load(Ordering::Relaxed),
    )
}

/// Cached process-wide env-only [`FlushMode`] resolved from `LARP_VERIFY_FLUSH`,
/// `LARP_NATIVE_GRC_FLUSH`, `LARP_DIRECT_SM66_BINDLESS`, and `LARP_USER_DATA_DENSE`
/// (assuming SM 6.6 capability; safe to call during boot before `D3D12CreateDevice`).
#[inline(always)]
pub fn boot_flush_mode() -> FlushMode {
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
            let act = resolve_step_b_activation(
                std::env::var("LARP_VERIFY_FLUSH").ok().as_deref(),
                std::env::var("LARP_NATIVE_GRC_FLUSH").ok().as_deref(),
                std::env::var("LARP_DIRECT_SM66_BINDLESS").ok().as_deref(),
                std::env::var("LARP_USER_DATA_DENSE").ok().as_deref(),
                true,
            );
            tracing::info!(
                target: "larp_gpu::grc_flush",
                mode = ?act.flush_mode,
                paired_env = act.paired_active,
                direct_sm66_env = act.direct_sm66_bindless,
                user_data_dense_env = act.user_data_dense,
                "grc_flush: NS3-3.3 Step B boot policy resolved (runtime gated on SM 6.6)"
            );
            act.flush_mode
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

/// Live process-wide [`FlushMode`] combining [`boot_flush_mode`] with runtime
/// SM 6.6 + Binding Tier 3 hardware capability (`!sm66` fails closed to `Off`
/// while `FlushMode::Verify` always remains honored).
#[inline(always)]
pub fn active_flush_mode() -> FlushMode {
    match boot_flush_mode() {
        FlushMode::Verify => FlushMode::Verify,
        FlushMode::Off => FlushMode::Off,
        FlushMode::Native => {
            if direct_manifest::sm66_capable() {
                FlushMode::Native
            } else {
                FlushMode::Off
            }
        }
    }
}

static GLOBAL_COUNTERS: GrcFlushCounters = GrcFlushCounters::new();

#[inline(always)]
pub fn counters() -> &'static GrcFlushCounters {
    &GLOBAL_COUNTERS
}

/// Logs a Stage 0 telemetry snapshot with live persistent bindless, quarantine,
/// generation-tag, L1-cache, borrow-cooldown, and null-RT-fallback counters.
pub fn log_snapshot(context: &'static str) -> GrcFlushStatsSnapshot {
    let lifetime = persistent_bindless_table().lifetime_snapshot();
    let borrow = persistent_borrow_tracker().stats();
    let s = GLOBAL_COUNTERS.snapshot(lifetime.bindless_persistent_slots);
    let first_diff = (s.table_fill_first_diff != u64::MAX).then_some((
        (s.table_fill_first_diff >> 32) as u32,
        s.table_fill_first_diff as u32,
    ));
    let (sm66_direct_table_skips, sm66_direct_draws, sm66_fallback_draws) =
        crate::draw::sm66_direct_stats();
    tracing::info!(
        target: "larp_gpu::grc_flush",
        context,
        flush_mode = ?active_flush_mode(),
        sm66_capable = direct_manifest::sm66_capable(),
        direct_sm66_native = direct_sm66_native_enabled(),
        direct_sm66_gate = DIRECT_SM66_NATIVE_GATE.load(Ordering::Relaxed),
        direct_sm66_indirected = direct_sm66_indirected_enabled(),
        direct_sm66_indirected_gate = DIRECT_SM66_INDIRECTED_GATE.load(Ordering::Relaxed),
        shader_direct_sm66 = larp_shader::emit::direct_sm66_bindless(),
        shader_user_data_dense = larp_shader::emit::user_data_layout().0,
        direct_bindless_bypass = crate::descriptor::indirection::direct_bindless_bypass_ready(),
        native_bypass_active = native_bypass_active(),
        indirection_enabled = crate::descriptor::indirection::indirection_table_enabled(),
        sm66_direct_table_skips,
        sm66_direct_draws,
        sm66_fallback_draws,
        grc_flush_verified = s.grc_flush_verified,
        grc_flush_mismatches = s.grc_flush_mismatches,
        grc_flush_native_draws = s.grc_flush_native_draws,
        flush_verify_gfx_checked = s.flush_verify_gfx_checked,
        flush_verify_cmp_checked = s.flush_verify_cmp_checked,
        flush_verify_mismatches = s.flush_verify_mismatches,
        direct_sm66_draws_dispatched = s.direct_sm66_draws_dispatched,
        bindless_table_live_slots = lifetime.bindless_persistent_slots,
        bindless_quarantine_retired = lifetime.quarantine_reclaimed,
        table_fill_verified = s.table_fill_verified,
        table_fill_mismatches = s.table_fill_mismatches,
        table_fill_pending_skipped = s.table_fill_pending_skipped,
        ?first_diff,
        bindless_persistent_slots = s.bindless_persistent_slots,
        bindless_l1_hits = lifetime.bindless_l1_hits,
        bindless_l1_misses = lifetime.bindless_l1_misses,
        gen_mismatch_fallbacks = lifetime.gen_mismatch_fallbacks,
        quarantine_held = lifetime.quarantine_held,
        quarantine_reclaimed = lifetime.quarantine_reclaimed,
        quarantine_peak = lifetime.quarantine_peak,
        quarantine_early = lifetime.quarantine_early,
        borrow_hits = borrow.borrow_hits,
        borrow_cooldown_rejects = borrow.borrow_cooldown_rejects,
        borrow_word_mismatch_rejects = borrow.borrow_word_mismatch_rejects,
        null_rt_fallbacks = lifetime.null_rt_fallbacks,
        direct_manifest_registered = s.direct_manifest_registered,
        direct_manifest_hits = s.direct_manifest_hits,
        direct_manifest_misses = s.direct_manifest_misses,
        direct_cbvs_bound = s.direct_cbvs_bound,
        direct_srvs_bound = s.direct_srvs_bound,
        direct_uavs_bound = s.direct_uavs_bound,
        direct_samplers_bound = s.direct_samplers_bound,
        "grc_flush stage0 summary"
    );
    s
}

/// Minimum wall-clock interval (ms) between `native_progress` Stage 0 log pairs.
const PROGRESS_LOG_INTERVAL_MS: u64 = 5_000;
static NATIVE_PROGRESS_LAST_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn monotonic_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Emits `true` on the first hit and at most once per `interval_ms` thereafter.
fn should_emit_throttled_log(slot: &AtomicU64, now_ms: u64, interval_ms: u64) -> bool {
    let now = now_ms.max(1);
    loop {
        let prev = slot.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < interval_ms {
            return false;
        }
        if slot
            .compare_exchange_weak(prev, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

/// Returns `true` when `native_progress` Stage 0 summary + relay progress logs
/// should be emitted (first hit immediately, then at most once every 5 seconds).
#[inline]
pub fn should_log_native_progress() -> bool {
    should_emit_throttled_log(
        &NATIVE_PROGRESS_LAST_MS,
        monotonic_ms(),
        PROGRESS_LOG_INTERVAL_MS,
    )
}

/// Rate-limited 5 s periodic Stage 0 telemetry log.
pub fn maybe_log_stats_5s(now_ms: u64) {
    let prev = GLOBAL_COUNTERS.last_log_ms_slot().load(Ordering::Relaxed);
    if prev == 0 {
        let _ = GLOBAL_COUNTERS.last_log_ms_slot().compare_exchange(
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
        .last_log_ms_slot()
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let s = GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count());
    let sum = GrcFlushCounters::total_activity(s);
    if sum > 0 {
        GLOBAL_COUNTERS
            .last_logged_sum_slot()
            .store(sum, Ordering::Relaxed);
        let _ = log_snapshot("5s");
    }
}

/// Emits shutdown telemetry if any `grc_flush` / `table_fill` / persistent bindless
/// activity occurred since the last periodic summary.
pub fn log_stats_shutdown() {
    let s = GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count());
    let sum = GrcFlushCounters::total_activity(s);
    if sum == 0 {
        return;
    }
    let prev = GLOBAL_COUNTERS.last_logged_sum_slot().load(Ordering::Relaxed);
    if sum <= prev {
        return;
    }
    if GLOBAL_COUNTERS
        .last_logged_sum_slot()
        .compare_exchange(prev, sum, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        let _ = log_snapshot("shutdown");
    }
}

/// Allocates or retrieves the persistent 1:1 SM 6.6 bindless index bound to
/// `view_key` (separating streamed mip swap epochs from `BUFFER_SEQ`, `W18C-1`).
#[inline]
pub fn bindless_slot_for_view(
    view_key: u64,
    heap_kind: BindlessHeapKind,
    preferred_slot: u32,
) -> Option<PersistentBindlessSlot> {
    bindless_slot_for_object(view_key, heap_kind, preferred_slot, 0)
}

/// Allocates or retrieves the persistent 1:1 SM 6.6 bindless index tagged with
/// a monotonic 16-bit generation for `object_addr` (`CoinTosser` `records.rs`).
#[inline]
pub fn bindless_slot_for_object(
    view_key: u64,
    heap_kind: BindlessHeapKind,
    preferred_slot: u32,
    object_addr: u64,
) -> Option<PersistentBindlessSlot> {
    let (_seq, mip_epoch, buffer_seq) = crate::descriptor::stage::seq_and_mip_and_buffer_epochs();
    let slot = persistent_bindless_table().get_or_assign_for_object(
        view_key,
        heap_kind,
        preferred_slot,
        object_addr,
        mip_epoch,
        buffer_seq,
    )?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(slot)
}

/// Lock-free hot-path persistent bindless slot lookup (seqlock L1 -> shard `RwLock`).
#[inline(always)]
pub fn bindless_lookup_slot_lock_free(view_key: u64) -> Option<u32> {
    persistent_bindless_table().lookup_slot(view_key)
}

/// Updates the mip-swap epoch on an existing persistent 1:1 bindless slot in place
/// without moving its SM 6.6 heap index, generation, or `BUFFER_SEQ` (`W18C-1`).
#[inline]
pub fn bindless_advance_mip_epoch(view_key: u64, new_mip_epoch: u64) -> Option<u32> {
    persistent_bindless_table().update_mip_epoch(view_key, new_mip_epoch)
}

/// Releases a single-view slot into fence-deferred quarantine (`>= 6` frames).
#[inline]
pub fn bindless_quarantine_release(
    view_key: u64,
    frame_or_fence: u64,
) -> Option<PersistentBindlessSlot> {
    let removed = persistent_bindless_table().release_quarantined(view_key, frame_or_fence)?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(removed)
}

/// Releases a persistent slot immediately when overwritten in place (no GPU quarantine).
#[inline]
pub fn bindless_release_immediate(view_key: u64) -> Option<PersistentBindlessSlot> {
    let removed = persistent_bindless_table().release(view_key)?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(removed)
}

/// Lock-free direct-mapped lender hint table (`(tag32 << 32) | lender_slot`)
/// connecting `descriptor::host` slot writes to `BorrowTracker::try_borrow`
/// (`CoinTosser` `places.rs` 120-frame scratch-slot cooldown, zero mutexes).
const BORROW_LENDER_HINT_SLOTS: usize = 16_384;
static BORROW_LENDER_HINTS: [AtomicU64; BORROW_LENDER_HINT_SLOTS] =
    [const { AtomicU64::new(0) }; BORROW_LENDER_HINT_SLOTS];

/// Attempts zero-copy scratch-slot borrowing via the 120-frame [`BorrowTracker`]
/// when another unchanged lender slot already holds `words_hash`; otherwise
/// registers `slot` as the new lender (unless the existing lender already holds
/// `words_hash` and is actively aging through cooldown) and detaches any
/// invalidated borrowers. Returns `Some(lender_slot)` on a live borrow hit.
#[inline]
pub fn bindless_try_borrow_or_register_lender(slot: u32, words_hash: u64) -> Option<u32> {
    let bt = persistent_borrow_tracker();
    if words_hash == 0 {
        bt.own(slot);
        let evicted = bt.on_lender_written(slot, 0);
        for borrower in evicted {
            bt.own(borrower);
        }
        return None;
    }
    let hint_idx = (words_hash as usize) & (BORROW_LENDER_HINT_SLOTS - 1);
    let tag = ((words_hash >> 32) as u32) | 1;
    let hint = BORROW_LENDER_HINTS[hint_idx].load(Ordering::Relaxed);
    let mut preserve_hint = false;
    if (hint >> 32) as u32 == tag {
        let lender = hint as u32;
        if lender != slot {
            if bt.try_borrow(slot, lender, words_hash).is_some() {
                return Some(lender);
            }
            preserve_hint = bt.is_cooldown_active_for(lender, words_hash);
        }
    }
    bt.own(slot);
    let evicted = bt.on_lender_written(slot, words_hash);
    for borrower in evicted {
        bt.own(borrower);
    }
    if !preserve_hint {
        BORROW_LENDER_HINTS[hint_idx].store(
            (u64::from(tag) << 32) | u64::from(slot),
            Ordering::Relaxed,
        );
    }
    None
}

/// Notifies the 120-frame [`BorrowTracker`] that `slot` changed descriptor words
/// (`0` = cleared/retired), attempting zero-copy borrow reuse against unchanged
/// lenders and detaching any invalidated borrowers back to own slots.
#[inline]
pub fn bindless_note_lender_written(slot: u32, words_hash: u64) {
    let _ = bindless_try_borrow_or_register_lender(slot, words_hash);
}

/// Reclaims single-view slots whose `>= 6`-frame quarantine elapsed and advances
/// the 120-frame borrow cooldown tracker.
#[inline]
pub fn bindless_advance_frame(completed_frame_or_fence: u64) -> usize {
    persistent_borrow_tracker().advance_frame();
    persistent_bindless_table().reclaim_quarantined(completed_frame_or_fence)
}

/// Advances persistent bindless quarantine and 120-frame borrow cooldown at most
/// once per newly landed GPU frame (zero lock overhead on repeated calls within
/// the same frame).
#[inline]
pub fn bindless_maybe_advance_frame(completed_frame_or_fence: u64) -> usize {
    static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
    if completed_frame_or_fence == 0 {
        return 0;
    }
    let mut prev = LAST_FRAME.load(Ordering::Relaxed);
    loop {
        if completed_frame_or_fence <= prev {
            return 0;
        }
        match LAST_FRAME.compare_exchange_weak(
            prev,
            completed_frame_or_fence,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return bindless_advance_frame(completed_frame_or_fence),
            Err(actual) => prev = actual,
        }
    }
}

/// Returns the 5 dedicated persistent empty-AS / null RT structure fallback
/// slots (`[0x000E_FFF0..=0x000E_FFF4]`) registered on the live global table.
#[inline]
pub fn ensure_null_rt_fallback_slots() -> [u32; NULL_RT_STRUCTURE_SLOTS] {
    persistent_bindless_table().null_rt_slots().slots()
}

/// Maps an unbuilt/freed/zero-address RT structure view onto one of the 5
/// dedicated null RT structure fallback slots (`[0x000E_FFF0..=0x000E_FFF4]`)
/// and bumps `null_rt_fallbacks`.
#[inline]
pub fn resolve_null_rt_fallback_slot(object_addr: u64, shape_hint: u32) -> (u32, bool) {
    persistent_bindless_table().null_rt_slots().resolve_rt_or_fallback(
        object_addr,
        (shape_hint as usize) % NULL_RT_STRUCTURE_SLOTS,
        None,
    )
}

/// Emits a decoded flush command slice directly into `stream` and increments
/// the Stage 0 `grc_flush_native_draws` counter when any draw/state command is emitted.
/// Uses lock-free persistent bindless slot lookups (zero global mutex contention).
pub fn emit_flush_to_pod_stream(
    commands: &[FlushCommand],
    stream: &mut IrStream,
    resolve_bindless: bool,
) -> u64 {
    let resolver =
        resolve_bindless.then_some(|raw_handle: u64| bindless_lookup_slot_lock_free(raw_handle));
    let count = emit_flush_to_pod_stream_with(commands, stream, resolver);
    if count > 0 {
        GLOBAL_COUNTERS
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
    }
    count
}

/// Resolves RAGE table entries through `shader_hash`'s cached
/// [`DirectBindingManifest`](larp_shader::emit::DirectBindingManifest) directly
/// into SM 6.6 `ResourceDescriptorHeap` / `SamplerDescriptorHeap` indices and
/// root CBV/SRV GPU VAs (honoring all 4 CoinTosser invariants), then emits into
/// `stream` and bumps Stage 0 counters.
///
/// Fails closed (without incrementing `grc_flush_native_draws`) whenever either
/// `LARP_NATIVE_GRC_FLUSH=1` or `LARP_DIRECT_SM66_BINDLESS=1` is off, when
/// `shader_hash` lacks a cached manifest, or when resolution fails validation.
pub fn resolve_and_emit_direct_flush(
    shader_hash: u64,
    entries: &[TableEntrySource],
    compute: bool,
    stream: &mut IrStream,
) -> Result<(DirectResolvedBinding, u64), DirectFallbackReason> {
    if !direct_sm66_native_enabled() {
        return Err(DirectFallbackReason::Disabled);
    }
    resolve_and_emit_direct_flush_inner(
        shader_hash,
        entries,
        compute,
        stream,
        persistent_bindless_table(),
        persistent_borrow_tracker(),
        &GLOBAL_COUNTERS,
    )
}

fn resolve_and_emit_direct_flush_inner(
    shader_hash: u64,
    entries: &[TableEntrySource],
    compute: bool,
    stream: &mut IrStream,
    table: &ShardedPersistentBindlessTable,
    borrows: &BorrowTracker,
    counters: &GrcFlushCounters,
) -> Result<(DirectResolvedBinding, u64), DirectFallbackReason> {
    let record = direct_manifest::lookup_direct_manifest_record(shader_hash)
        .ok_or(DirectFallbackReason::ManifestMissing)?;
    let (resolved, delta) =
        resolve_direct_manifest_bindings(&record.plan, entries, table, Some(borrows))?;
    let emitted = emit_direct_bindings_to_pod_stream(&resolved, compute, stream);
    counters
        .direct_cbvs_bound
        .fetch_add(delta.cbvs_bound, Ordering::Relaxed);
    counters
        .direct_srvs_bound
        .fetch_add(delta.srvs_bound, Ordering::Relaxed);
    counters
        .direct_uavs_bound
        .fetch_add(delta.uavs_bound, Ordering::Relaxed);
    counters
        .direct_samplers_bound
        .fetch_add(delta.samplers_bound, Ordering::Relaxed);
    if emitted > 0 {
        counters
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
        counters
            .direct_sm66_draws_dispatched
            .fetch_add(1, Ordering::Relaxed);
    }
    Ok((resolved, emitted))
}

// ============================================================================
// Step-A Real Shadow Equivalence Verifier (`verify_flush_equivalence_typed`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushVerifyKind {
    DrawState,
    DrawBindings,
    ComputeWide,
    ComputeNarrow,
}

/// Retail-aware dry-run [`FlushEngine`] that reads post-call `applied_pipeline`
/// (`+0x123B0`) instead of `ctx + 0` and routes annotation events away from the
/// compared command stream.
struct ShadowVerifyEngine<'a, S: CmdSink> {
    layout: &'a FlushLayout,
    notes: &'a mut S,
    late_records: u64,
}

impl<S: CmdSink> FlushEngine for ShadowVerifyEngine<'_, S> {
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        description: *const u8,
        cached_field_off: usize,
        narrow: bool,
    ) -> u64 {
        // SAFETY: `ctx + cached_field_off` is a valid post-call table slot in live `grcContext`.
        let handle = unsafe { ctx.add(cached_field_off).cast::<u64>().read_unaligned() };
        if !narrow {
            self.notes.emit(FlushCommand::NoteTableFill {
                description: description as u64,
                destination: handle,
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
        self.notes
            .emit(FlushCommand::NotePipelineLookup { wait, key: *key });
        // SAFETY: read post-call `applied_pipeline` (`+0x123B0`), never `ctx + 0`.
        let applied = unsafe {
            ctx.add(self.layout.draw.applied_pipeline)
                .cast::<u64>()
                .read_unaligned()
        };
        applied as *const u8
    }

    fn pipeline_record(&mut self, ctx: *mut u8, computed: u64, field_off: usize) -> u64 {
        // SAFETY: read post-call `pipeline` (`+0x32148`).
        let seen = unsafe { ctx.add(field_off).cast::<u64>().read_unaligned() };
        if seen != computed {
            self.late_records += 1;
        }
        seen
    }

    fn draw_bindings(&mut self, _ctx: *mut u8, mask: u64) {
        self.notes.emit(FlushCommand::NoteDrawBindings { mask });
    }
}

/// Pre-call `grcContext` shadow guard executing real command-for-command Step-A
/// equivalence verification via [`verify_flush_equivalence_typed`].
pub struct FlushShadowGuard {
    shadow: ContextShadow,
    layout: FlushLayout,
    kind: FlushVerifyKind,
    pre_applied_pipeline: u64,
    pre_pipeline: u64,
    pre_signature: u64,
    pre_mask: u64,
    pre_tables: [u64; 4],
    pre_shading_rate_applied: u32,
}

impl FlushShadowGuard {
    /// Snapshots verified non-zero `draw_state` windows before RAGE runs.
    /// Returns `None` when `ctx == 0` or `draw_program == 0` (safe on zeroed test stubs).
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_draw_state(ctx: u64) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers at least `draw_program` (`0x12328`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.draw_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let (wins, win_len) = draw_state_windows_verified(&layout);
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        if !shadow.shadow(&wins[..win_len]) {
            return None;
        }
        let pre_applied_pipeline = shadow.get_u64(layout.draw.applied_pipeline);
        let pre_pipeline = shadow.get_u64(layout.draw.pipeline);
        let pre_shading_rate_applied = if layout.draw.shading_rate_applied != 0 {
            shadow.get_u32(layout.draw.shading_rate_applied)
        } else {
            0
        };
        Some(Self {
            shadow,
            layout,
            kind: FlushVerifyKind::DrawState,
            pre_applied_pipeline,
            pre_pipeline,
            pre_signature: 0,
            pre_mask: 0,
            pre_tables: [0; 4],
            pre_shading_rate_applied,
        })
    }

    /// Snapshots `draw_bindings` table cache windows before RAGE runs.
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_draw_bindings(ctx: u64) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers `draw_program` (`0x12328`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.draw_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let wins = draw_bindings_windows(&layout);
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        if !shadow.shadow(&wins) {
            return None;
        }
        let mut pre_tables = [0u64; 4];
        for (i, slot) in pre_tables.iter_mut().enumerate() {
            *slot = shadow.get_u64(layout.draw.draw_tables + i * 8);
        }
        Some(Self {
            shadow,
            layout,
            kind: FlushVerifyKind::DrawBindings,
            pre_applied_pipeline: 0,
            pre_pipeline: 0,
            pre_signature: 0,
            pre_mask: 0,
            pre_tables,
            pre_shading_rate_applied: 0,
        })
    }

    /// Snapshots compute-wide (`narrow == false`) or compute-narrow (`narrow == true`)
    /// state windows before RAGE runs.
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_compute(ctx: u64, narrow: bool) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers `compute_program` (`0x10`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.compute_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        let ok = if narrow {
            shadow.shadow(&compute_narrow_windows(&layout))
        } else {
            shadow.shadow(&compute_wide_windows(&layout))
        };
        if !ok {
            return None;
        }
        let (pipe_off, sig_off, mask_off, tables_off) = if narrow {
            (
                layout.narrow.pipeline,
                layout.narrow.signature,
                layout.narrow.mask,
                layout.narrow.tables,
            )
        } else {
            (
                layout.draw.pipeline,
                layout.draw.compute_signature,
                layout.draw.compute_mask,
                layout.draw.compute_tables,
            )
        };
        let mut pre_tables = [0u64; 4];
        for (i, slot) in pre_tables.iter_mut().enumerate() {
            *slot = shadow.get_u64(tables_off + i * 8);
        }
        let pre_applied_pipeline = if narrow {
            0
        } else {
            shadow.get_u64(layout.draw.applied_pipeline)
        };
        let pre_pipeline = shadow.get_u64(pipe_off);
        let pre_signature = shadow.get_u64(sig_off);
        let pre_mask = shadow.get_u64(mask_off);
        Some(Self {
            shadow,
            layout,
            kind: if narrow {
                FlushVerifyKind::ComputeNarrow
            } else {
                FlushVerifyKind::ComputeWide
            },
            pre_applied_pipeline,
            pre_pipeline,
            pre_signature,
            pre_mask,
            pre_tables,
            pre_shading_rate_applied: 0,
        })
    }

    /// Runs the matching `larp_bindless::flush::decode_*` decoder on the
    /// snapshotted shadow, independently reconstructs `engine_cmds` from RAGE's
    /// post-call `grcContext`, and invokes [`verify_flush_equivalence_typed`].
    ///
    /// # Safety
    /// The underlying `grcContext` pointer must remain valid until this returns.
    pub unsafe fn finish_and_verify(self, dirty: u64) -> bool {
        self.finish_and_verify_with(dirty, &GLOBAL_COUNTERS).is_ok()
    }

    fn finish_and_verify_with(
        mut self,
        dirty: u64,
        counters: &GrcFlushCounters,
    ) -> Result<(), String> {
        let mut our_sink = FlushVerifySink::default();
        let mut note_sink = FlushVerifySink::default();
        let layout = self.layout;
        let compute = matches!(
            self.kind,
            FlushVerifyKind::ComputeWide | FlushVerifyKind::ComputeNarrow
        );
        let engine_cmds = {
            let mut engine = ShadowVerifyEngine {
                layout: &layout,
                notes: &mut note_sink,
                late_records: 0,
            };
            match self.kind {
                FlushVerifyKind::DrawState => {
                    decode_draw_state(&layout, &mut self.shadow, &mut our_sink, &mut engine, dirty);
                    self.capture_engine_draw_state(&layout, dirty)
                }
                FlushVerifyKind::DrawBindings => {
                    decode_draw_bindings(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        dirty,
                    );
                    self.capture_engine_draw_bindings(&layout, dirty)
                }
                FlushVerifyKind::ComputeWide => {
                    decode_compute_state(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        false,
                    );
                    self.capture_engine_compute(&layout, false)
                }
                FlushVerifyKind::ComputeNarrow => {
                    decode_compute_state(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        true,
                    );
                    self.capture_engine_compute(&layout, true)
                }
            }
        };
        let res = verify_flush_equivalence_typed(
            compute,
            &self.shadow,
            &engine_cmds,
            &our_sink.commands,
            counters,
        );
        if let Err(ref diff) = res {
            let n = counters.flush_verify_mismatches.load(Ordering::Relaxed);
            if n == 1 || n.is_power_of_two() {
                tracing::warn!(
                    target: "larp_gpu::grc_flush",
                    kind = ?self.kind,
                    mismatches = n,
                    %diff,
                    "grc_flush: Step-A shadow equivalence mismatch"
                );
            }
        }
        res
    }

    fn capture_engine_draw_state(&self, layout: &FlushLayout, dirty: u64) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(2);
        let d = &layout.draw;
        let o = &layout.objects;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_draw_state`.
        unsafe {
            let program = live.add(d.draw_program).cast::<*const u8>().read_unaligned();
            if program.is_null() {
                return out;
            }
            if d.shading_rate != 0 && d.shading_rate_applied != 0 {
                let post_req = live.add(d.shading_rate).cast::<u32>().read_unaligned();
                if shading_rate_dirty(post_req, self.pre_shading_rate_applied) {
                    let (base_rate, combiners) = unpack_shading_rate(post_req);
                    out.push(FlushCommand::ShadingRate {
                        base_rate,
                        combiners,
                    });
                }
            }
            let given = live.add(d.given_pipeline).cast::<u64>().read_unaligned();
            let post_applied = live.add(d.applied_pipeline).cast::<u64>().read_unaligned();
            let post_pipeline = live.add(d.pipeline).cast::<u64>().read_unaligned();
            if given == 0 {
                if (dirty & m.pipeline_key) != 0 {
                    if post_applied != 0 && post_pipeline != 0 {
                        out.push(FlushCommand::Pipeline {
                            record: post_pipeline,
                        });
                    }
                    out.push(FlushCommand::Signature {
                        compute: false,
                        signature: 0,
                    });
                }
            } else if given != self.pre_applied_pipeline {
                if post_pipeline != 0 {
                    out.push(FlushCommand::Pipeline {
                        record: post_pipeline,
                    });
                }
                let sig = program
                    .add(o.draw_program.signature)
                    .cast::<u64>()
                    .read_unaligned();
                out.push(FlushCommand::Signature {
                    compute: false,
                    signature: sig,
                });
            }
        }
        let _ = self.pre_pipeline;
        out
    }

    fn capture_engine_root_args(
        &self,
        layout: &FlushLayout,
        program: *const u8,
        fields: &ProgramFields,
        mask: u64,
        compute: bool,
        constants_off: usize,
        out: &mut Vec<FlushCommand>,
    ) {
        let d = &layout.draw;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` and program header are mapped readable.
        unsafe {
            if (mask & m.root_read) != 0 {
                let count = (*program.add(fields.read_count) as usize).min(8);
                let base_root = *program.add(fields.read_root) as u16;
                let arr_off = if compute { d.compute_read } else { d.draw_read };
                for i in 0..count {
                    let addr = live.add(arr_off + i * 8).cast::<u64>().read_unaligned();
                    out.push(FlushCommand::RootReadView {
                        compute,
                        root: base_root + i as u16,
                        address: addr,
                    });
                }
            }
            if (mask & m.root_write) != 0 {
                let count = (*program.add(fields.write_count) as usize).min(8);
                let base_root = *program.add(fields.write_root) as u16;
                let arr_off = if compute { d.compute_write } else { d.draw_write };
                for i in 0..count {
                    let addr = live.add(arr_off + i * 8).cast::<u64>().read_unaligned();
                    out.push(FlushCommand::RootWriteView {
                        compute,
                        root: base_root + i as u16,
                        address: addr,
                    });
                }
            }
            if (mask & m.root_constants) != 0 {
                let count = (*program.add(fields.constants_count) as usize).min(64);
                if count != 0 {
                    let root = *program.add(fields.constants_root) as u16;
                    let mut words = Vec::with_capacity(count);
                    for i in 0..count {
                        words.push(
                            live.add(constants_off + i * 4)
                                .cast::<u32>()
                                .read_unaligned(),
                        );
                    }
                    out.push(FlushCommand::RootConstants {
                        compute,
                        root,
                        words,
                    });
                }
            }
        }
    }

    fn capture_engine_draw_bindings(&self, layout: &FlushLayout, dirty: u64) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(8);
        let d = &layout.draw;
        let o = &layout.objects;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_draw_bindings`.
        unsafe {
            let program = live.add(d.draw_program).cast::<*const u8>().read_unaligned();
            if program.is_null() {
                return out;
            }
            for i in 0..4usize {
                let root = *program.add(o.draw_program.roots + i);
                if root == o.no_root {
                    continue;
                }
                let desc = program
                    .add(o.draw_program.descriptions + i * 8)
                    .cast::<*const u8>()
                    .read_unaligned();
                let given = live
                    .add(d.given_tables + i * 8)
                    .cast::<u64>()
                    .read_unaligned();
                let post_handle = live
                    .add(d.draw_tables + i * 8)
                    .cast::<u64>()
                    .read_unaligned();
                if ((dirty >> i) & m.table_change) == 0 && self.pre_tables[i] != 0 {
                    if (dirty & m.draw_reemit) != 0 {
                        out.push(FlushCommand::Table {
                            compute: false,
                            root: root as u16,
                            handle: self.pre_tables[i],
                        });
                    }
                    continue;
                }
                if given == 0
                    && (desc.is_null()
                        || desc.add(o.table_count).cast::<u16>().read_unaligned() == 0)
                {
                    continue;
                }
                out.push(FlushCommand::Table {
                    compute: false,
                    root: root as u16,
                    handle: post_handle,
                });
            }
            self.capture_engine_root_args(
                layout,
                program,
                &o.draw_program,
                dirty,
                false,
                d.draw_constants,
                &mut out,
            );
        }
        out
    }

    fn capture_engine_compute(&self, layout: &FlushLayout, narrow: bool) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(8);
        let d = &layout.draw;
        let n = &layout.narrow;
        let o = &layout.objects;
        let p = &o.compute_program;
        let m = &layout.masks;
        let (given_off, tables_off, consts_off) = if narrow {
            (n.given_tables, n.tables, n.constants)
        } else {
            (d.given_tables, d.compute_tables, d.compute_constants)
        };
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_compute`.
        unsafe {
            let program = live
                .add(d.compute_program)
                .cast::<*const u8>()
                .read_unaligned();
            if program.is_null() {
                return out;
            }
            let pipeline = program
                .add(o.compute_pipeline)
                .cast::<u64>()
                .read_unaligned();
            let skip_reset = !narrow
                && (program.add(o.compute_flags).cast::<u64>().read_unaligned()
                    & o.compute_skip_mask)
                    == o.compute_skip_value;
            if self.pre_pipeline != pipeline && !skip_reset {
                out.push(FlushCommand::Pipeline { record: pipeline });
            }
            let mut mask = self.pre_mask;
            let sig = program.add(p.signature).cast::<u64>().read_unaligned();
            if self.pre_signature != sig {
                out.push(FlushCommand::Signature {
                    compute: true,
                    signature: sig,
                });
                mask |= m.compute_after_signature;
            }
            let all_empty = u32::from(o.no_root).wrapping_mul(0x0101_0101);
            if narrow || program.add(p.roots).cast::<u32>().read_unaligned() != all_empty {
                for i in 0..4usize {
                    let root = *program.add(p.roots + i);
                    if root == o.no_root {
                        continue;
                    }
                    let post_handle = live
                        .add(tables_off + i * 8)
                        .cast::<u64>()
                        .read_unaligned();
                    let _ = live
                        .add(given_off + i * 8)
                        .cast::<u64>()
                        .read_unaligned();
                    if ((mask >> i) & m.table_change) == 0 && self.pre_tables[i] != 0 {
                        if (mask & m.compute_reemit) != 0 {
                            out.push(FlushCommand::Table {
                                compute: true,
                                root: root as u16,
                                handle: self.pre_tables[i],
                            });
                        }
                        continue;
                    }
                    out.push(FlushCommand::Table {
                        compute: true,
                        root: root as u16,
                        handle: post_handle,
                    });
                }
            }
            self.capture_engine_root_args(layout, program, p, mask, true, consts_off, &mut out);
        }
        out
    }
}

/// Verifies `table_fill` byte-for-byte via `larp_bindless::flush::compare_fill`
/// for BOTH graphics (`compute == false`, `TableFillLayout::retail_1_0_2_1_gfx`,
/// `list_block_off = 0x12780`) AND narrow async-compute (`compute == true`,
/// `TableFillLayout::retail_1_0_2_1_cmp`, `list_block_off = 0x12300`).
///
/// # Safety
/// `block`, `layout`, and `table` must be readable live pointers when non-zero.
pub unsafe fn verify_table_fill_shadow(compute: bool, block: u64, layout: u64, table: u64) -> bool {
    if block == 0 || layout == 0 || table == 0 {
        return true;
    }
    let fill = if compute {
        TableFillLayout::retail_1_0_2_1_cmp(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    } else {
        TableFillLayout::retail_1_0_2_1_gfx(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    // SAFETY: `table_fill_gfx` (`N == 0`) or `cctx_descriptor_table_fill_impl` (`N == 1`)
    // just populated `table` from `block` + `layout`.
    let cmp = unsafe {
        compare_fill(
            &fill,
            block as *mut u8,
            layout as *const u8,
            table as *const u8,
            &GLOBAL_COUNTERS,
        )
    };
    if cmp.different == 0 {
        if compute {
            GLOBAL_COUNTERS
                .flush_verify_cmp_checked
                .fetch_add(1, Ordering::Relaxed);
        } else {
            GLOBAL_COUNTERS
                .flush_verify_gfx_checked
                .fetch_add(1, Ordering::Relaxed);
        }
        true
    } else {
        GLOBAL_COUNTERS
            .flush_verify_mismatches
            .fetch_add(cmp.different, Ordering::Relaxed);
        false
    }
}

// ============================================================================
// Safe `grcProgram` / `ID3D12PipelineState` -> `shader_hash` Resolution &
// Zero-Alloc Native Flush Emission into `DirectSegmentedRecorder` (`larp-gpu::list`)
// ============================================================================

const PIPELINE_IID_PRIMARY: crate::object::Iid = crate::object::guid(
    0x765a30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);

#[inline(always)]
fn is_valid_user_ptr(ptr: u64) -> bool {
    ptr >= 0x1_0000 && ptr < 0x0000_7FFF_FFFF_0000 && (ptr & 7) == 0
}

/// Probes `larp_gpu::pipeline`'s immutable COM vtable pointer once by creating
/// and immediately releasing an empty zero-shader `Pipeline` (`0` shader/make/
/// cache side effects) so raw `grcContext` pipeline pointers can be validated
/// before calling `crate::pipeline::peek_host_pipeline`.
#[inline]
fn pipeline_vtable() -> usize {
    static VT: OnceLock<usize> = OnceLock::new();
    *VT.get_or_init(|| {
        let head = std::mem::MaybeUninit::<crate::pipeline::ComputeHead>::zeroed();
        let mut out: crate::object::This = std::ptr::null();
        // SAFETY: zeroed `ComputeHead` has `code = null, size = 0` so `create_compute`
        // skips shader compilation/caching and returns a fresh boxed `Pipeline`.
        let hr = crate::pipeline::create_compute(
            std::ptr::null(),
            head.as_ptr(),
            &PIPELINE_IID_PRIMARY,
            &mut out,
        );
        if hr != 0 || out.is_null() {
            return 0;
        }
        // SAFETY: `out` is a freshly allocated `Pipeline` whose first word is `&FUNCTIONS.0`.
        let vt = unsafe { (*out).table() as usize };
        // Release our temporary reference via `IUnknown::Release` (slot 2) to free the Box.
        unsafe {
            let release_fn: extern "system" fn(crate::object::This) -> u32 =
                std::mem::transmute(*(vt as *const *const ()).add(2));
            let _ = release_fn(out);
        }
        vt
    })
}

#[inline]
fn is_larp_pipeline(ptr: u64) -> bool {
    if !is_valid_user_ptr(ptr) {
        return false;
    }
    let expected = pipeline_vtable();
    if expected == 0 {
        return false;
    }
    // SAFETY: live mapped COM object pointer validated canonical & 8-byte aligned.
    unsafe { *(ptr as *const usize) == expected }
}

#[inline]
fn direct_list_hooks_cached() -> crate::list::DirectListHooks {
    static HOOKS: OnceLock<crate::list::DirectListHooks> = OnceLock::new();
    *HOOKS.get_or_init(crate::list::direct_list_hooks)
}

#[inline]
fn is_direct_larp_list(ptr: u64) -> Option<crate::list::DirectListHooks> {
    if !is_valid_user_ptr(ptr) {
        return None;
    }
    let hooks = direct_list_hooks_cached();
    if hooks.vtable_std == 0 && hooks.vtable_newer == 0 {
        return None;
    }
    // SAFETY: live mapped command list object validated canonical & 8-byte aligned.
    let vt = unsafe { *(ptr as *const usize) };
    (vt == hooks.vtable_std || vt == hooks.vtable_newer).then_some(hooks)
}

/// Hoisted static retail `1.0.2.1` `grcContext` layout so hot native flush paths
/// never reconstruct `FlushLayout` (~500 B) on the stack per draw/dispatch (`devpc-lead` ETW `-0.62%` CPU).
static RETAIL_LAYOUT: FlushLayout = FlushLayout::retail_1_0_2_1();

/// Resolves RAGE's guest `program` (`draw_program` or `compute_program`) and
/// active `ID3D12PipelineState*` into canonical 64-bit `shader_hash`es keyed to
/// `DirectManifestCache` (never passing raw guest `program` pointers as hashes).
fn resolve_program_shader_hashes(
    ctx: u64,
    program: u64,
    compute: bool,
    narrow: bool,
) -> Option<ProgramShaderHashes> {
    let layout = &RETAIL_LAYOUT;
    let pso_ptr = unsafe {
        if compute {
            let from_prog = (program as *const u8)
                .add(layout.objects.compute_pipeline)
                .cast::<u64>()
                .read_unaligned();
            if from_prog != 0 {
                from_prog
            } else {
                let cache_off = if narrow {
                    layout.narrow.pipeline
                } else {
                    layout.draw.pipeline
                };
                (ctx as *const u8)
                    .add(cache_off)
                    .cast::<u64>()
                    .read_unaligned()
            }
        } else {
            (ctx as *const u8)
                .add(layout.draw.pipeline)
                .cast::<u64>()
                .read_unaligned()
        }
    };

    if pso_ptr != 0 {
        let epoch = crate::pipeline::invalidation_epoch();
        if let Some(cached) = direct_manifest::lookup_pso_shader_hashes(pso_ptr, epoch) {
            if direct_manifest::lookup_program_shader_hashes(program) != Some(cached) {
                direct_manifest::register_program_shader_hashes(program, cached);
            }
            return Some(cached);
        }
        if is_larp_pipeline(pso_ptr)
            && let Some(hp) = crate::pipeline::peek_host_pipeline(pso_ptr as crate::object::This)
            && !hp.stages.is_empty()
        {
            let mut hashes = ProgramShaderHashes::new();
            // Iterate in reverse so PS precedes VS/MS for graphics (CS alone for compute),
            // matching `GlobalGfx` promoted PS direct slots (`8..15`).
            for stage in hp.stages.iter().rev() {
                if let Some(h) = direct_manifest::parse_shader_hash_hex(&stage.shader.hash) {
                    hashes.push(h);
                }
            }
            if !hashes.is_empty() {
                direct_manifest::register_pso_program_shader_hashes(program, pso_ptr, epoch, hashes);
                return Some(hashes);
            }
        }
    }

    direct_manifest::lookup_program_shader_hashes(program)
}

/// Learns `program -> shader_hashes` right after `GrcFlushDrawState` updates
/// `ctx + 0x32148` (`draw.pipeline`) so the very next `draw_bindings` hits
/// `DirectManifestCache` immediately with zero misses.
#[inline(always)]
pub fn observe_post_draw_state(ctx: u64) {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return;
    }
    observe_post_draw_state_hot(ctx);
}

#[inline(never)]
fn observe_post_draw_state_hot(ctx: u64) {
    if direct_manifest::registered_manifest_count() == 0 {
        return;
    }
    let layout = &RETAIL_LAYOUT;
    // SAFETY: `ctx` is a live `grcContext` just returned from `GrcFlushDrawState`.
    let program = unsafe {
        (ctx as *const u8)
            .add(layout.draw.draw_program)
            .cast::<u64>()
            .read_unaligned()
    };
    if program != 0 {
        let _ = resolve_program_shader_hashes(ctx, program, false, false);
    }
}

type SetPsoFn = unsafe extern "system" fn(crate::object::This, crate::object::This);
type SetTablesBatchFn =
    unsafe extern "C" fn(crate::object::This, *const crate::list::DirectTableEntry, usize);
type SetRootViewFn = unsafe extern "system" fn(crate::object::This, u32, u64);
type SetRootConstsFn =
    unsafe extern "system" fn(crate::object::This, u32, u32, *const u32, u32);
/// Optional RAGE `pre_bind(ring_ctx)` barrier flusher registered for compute flushes.
pub type ComputePreBindFn = unsafe extern "win64" fn(*mut u8);

static COMPUTE_PRE_BIND_FNS: [std::sync::atomic::AtomicUsize; 2] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

/// Registers optional `[wide_pre_bind, narrow_pre_bind]` callbacks so
/// `try_native_compute_wide` / `try_native_compute_narrow` can flush RAGE
/// barriers and bypass `orig` natively without ever dropping a barrier.
pub fn register_compute_pre_bind_callbacks(wide: usize, narrow: usize) {
    COMPUTE_PRE_BIND_FNS[0].store(wide, Ordering::Release);
    COMPUTE_PRE_BIND_FNS[1].store(narrow, Ordering::Release);
}

/// Returns whether `[wide_pre_bind, narrow_pre_bind]` barrier callbacks are registered.
#[inline(always)]
pub fn compute_pre_bind_registered() -> (bool, bool) {
    (
        COMPUTE_PRE_BIND_FNS[0].load(Ordering::Acquire) != 0,
        COMPUTE_PRE_BIND_FNS[1].load(Ordering::Acquire) != 0,
    )
}

/// Zero-allocation [`FastCmdSink`] emitting decoded bindings directly into
/// `larp_gpu::list::List` (`DirectSegmentedRecorder`) via [`DirectListHooks`].
struct DirectListFastSink {
    cmd_list: crate::object::This,
    hooks: crate::list::DirectListHooks,
    batch: [crate::list::DirectTableEntry; 4],
    batch_len: usize,
    bound_tables: [Option<(u8, u64)>; 4],
    bound_len: usize,
}

impl DirectListFastSink {
    #[inline(always)]
    fn new(cmd_list: crate::object::This, hooks: crate::list::DirectListHooks) -> Self {
        Self {
            cmd_list,
            hooks,
            batch: [crate::list::DirectTableEntry::default(); 4],
            batch_len: 0,
            bound_tables: [None; 4],
            bound_len: 0,
        }
    }

    #[inline(always)]
    fn flush_tables(&mut self, compute: bool) {
        if self.batch_len == 0 {
            return;
        }
        let f_addr = if compute {
            self.hooks.set_cmp_tables_batch
        } else {
            self.hooks.set_gfx_tables_batch
        };
        if f_addr != 0 {
            // SAFETY: `cmd_list` is a validated `larp_gpu::list::List` and `f_addr` is
            // `list::state::{graphics,compute}_tables_batch` (`extern "C"`).
            unsafe {
                let f: SetTablesBatchFn = std::mem::transmute(f_addr);
                f(self.cmd_list, self.batch.as_ptr(), self.batch_len);
            }
        }
        self.batch_len = 0;
    }
}

impl FastCmdSink for DirectListFastSink {
    #[inline(always)]
    fn set_table(&mut self, _compute: bool, root: u16, handle: u64) {
        if self.batch_len < self.batch.len() {
            self.batch[self.batch_len] = crate::list::DirectTableEntry {
                slot: u32::from(root),
                _pad: 0,
                handle,
                layout: 0,
            };
            self.batch_len += 1;
        }
        if self.bound_len < self.bound_tables.len() {
            self.bound_tables[self.bound_len] = Some((root as u8, handle));
            self.bound_len += 1;
        }
    }

    #[inline(always)]
    fn set_root_read_view(&mut self, compute: bool, root: u16, address: u64) {
        let f_addr = if compute {
            self.hooks.set_cmp_srv
        } else {
            self.hooks.set_gfx_srv
        };
        if f_addr != 0 {
            // SAFETY: validated `larp_gpu::list::List` and `list::state::{graphics,compute}_srv`.
            unsafe {
                let f: SetRootViewFn = std::mem::transmute(f_addr);
                f(self.cmd_list, u32::from(root), address);
            }
        }
    }

    #[inline(always)]
    fn set_root_write_view(&mut self, compute: bool, root: u16, address: u64) {
        let f_addr = if compute {
            self.hooks.set_cmp_uav
        } else {
            self.hooks.set_gfx_uav
        };
        if f_addr != 0 {
            // SAFETY: validated `larp_gpu::list::List` and `list::state::{graphics,compute}_uav`.
            unsafe {
                let f: SetRootViewFn = std::mem::transmute(f_addr);
                f(self.cmd_list, u32::from(root), address);
            }
        }
    }

    #[inline(always)]
    fn set_root_constants(&mut self, compute: bool, root: u16, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        let f_addr = if compute {
            self.hooks.set_cmp_constants
        } else {
            self.hooks.set_gfx_constants
        };
        if f_addr != 0 {
            // SAFETY: validated `larp_gpu::list::List` and `list::state::{graphics,compute}_constants`.
            unsafe {
                let f: SetRootConstsFn = std::mem::transmute(f_addr);
                f(
                    self.cmd_list,
                    u32::from(root),
                    words.len() as u32,
                    words.as_ptr(),
                    0,
                );
            }
        }
    }
}

struct CachedTableFlushEngine;

impl FlushEngine for CachedTableFlushEngine {
    #[inline(always)]
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        _description: *const u8,
        cached_field_off: usize,
        _narrow: bool,
    ) -> u64 {
        // SAFETY: pre-flight guarantees only cached/persistent tables reach native bypass.
        unsafe { ctx.add(cached_field_off).cast::<u64>().read_unaligned() }
    }

    #[inline(always)]
    fn barriers(&mut self, _ctx: *mut u8, _narrow: bool) {}

    #[inline(always)]
    fn pipeline_lookup(
        &mut self,
        ctx: *mut u8,
        _key: &[u8; PIPELINE_KEY_BYTES],
        _wait: bool,
    ) -> *const u8 {
        // SAFETY: read `applied_pipeline` (`+0x123B0`).
        let p = unsafe { ctx.add(0x123B0).cast::<u64>().read_unaligned() };
        p as *const u8
    }

    #[inline(always)]
    fn draw_bindings(&mut self, _ctx: *mut u8, _mask: u64) {}
}

thread_local! {
    static TLS_FLUSH_SCRATCH: RefCell<ZeroAllocFlushScratch> =
        const { RefCell::new(ZeroAllocFlushScratch::new()) };
}

/// Zero-allocation O(1) accounting & RT-only persistent SM 6.6 bindless
/// cross-check for one natively bypassed draw/dispatch carrying `record`.
#[inline]
fn account_direct_manifest_native(
    record: &DirectManifestRecord,
    bound_tables: &[Option<(u8, u64)>; 4],
    counters: &GrcFlushCounters,
) {
    if record.has_rt_views && persistent_bindless_tracking_active() {
        let tbl = persistent_bindless_table();
        for &((table_param, entry), _reg, shape, _props1) in &record.plan.views {
            if (shape & SHIFT_FLAG_RT_STRUCTURE) == 0 {
                continue;
            }
            let table_handle = bound_tables
                .iter()
                .flatten()
                .find(|&&(slot, _)| slot == table_param)
                .map_or(0, |&(_, h)| h);
            let in_heaps =
                table_handle != 0 && crate::descriptor::host::handle_in_shader_heaps(table_handle);
            let resolved_slot = if in_heaps
                && let Some(slot_va) =
                    table_handle.checked_add(u64::from(entry) * DESCRIPTOR_BYTES as u64)
            {
                crate::descriptor::host::lookup_bindless_slot_for_handle(slot_va)
            } else {
                None
            };
            if resolved_slot.is_none() {
                if in_heaps {
                    let _ = resolve_null_rt_fallback_slot(0, entry);
                } else {
                    let _ = tbl
                        .null_rt_slots()
                        .slot_for_shape(entry as usize % NULL_RT_STRUCTURE_SLOTS);
                }
            }
        }
    }

    if record.direct_cbv_count > 0 {
        counters
            .direct_cbvs_bound
            .fetch_add(record.direct_cbv_count, Ordering::Relaxed);
    }
    if record.direct_srv_count > 0 {
        counters
            .direct_srvs_bound
            .fetch_add(record.direct_srv_count, Ordering::Relaxed);
    }
    if record.direct_uav_count > 0 {
        counters
            .direct_uavs_bound
            .fetch_add(record.direct_uav_count, Ordering::Relaxed);
    }
    if record.direct_sampler_count > 0 {
        counters
            .direct_samplers_bound
            .fetch_add(record.direct_sampler_count, Ordering::Relaxed);
    }
    counters
        .grc_flush_native_draws
        .fetch_add(1, Ordering::Relaxed);
    counters
        .direct_sm66_draws_dispatched
        .fetch_add(1, Ordering::Relaxed);
}

/// Clean-room testable `WL-A15` VRS forwarding core: checks `grcContext`
/// requested (`+0x12380`) vs applied (`+0x12400`) shading rate, maps according
/// to `(vrs_tier, additional_rates)` (`Tier 0` = strict no-op), calls `emit`
/// (which flushes pending draws before `RSSetShadingRate`), and records
/// `shading_rate_applied = requested` only when `emit` succeeds.
fn forward_shading_rate_with(
    ctx: u64,
    vrs_tier: u32,
    additional_rates: bool,
    mut emit: impl FnMut(u64, u32, Option<[u32; 2]>) -> bool,
) -> bool {
    if ctx == 0 {
        return false;
    }
    let layout = &RETAIL_LAYOUT;
    let live = ctx as *mut u8;
    // SAFETY: `ctx` is a live `grcContext` covering `shading_rate` (`+0x12380`),
    // `shading_rate_applied` (`+0x12400`), and `list` (`+0x127C8`).
    let (requested, applied, cmd_list) = unsafe {
        (
            live.add(layout.draw.shading_rate)
                .cast::<u32>()
                .read_unaligned(),
            live.add(layout.draw.shading_rate_applied)
                .cast::<u32>()
                .read_unaligned(),
            live.add(layout.draw.list).cast::<u64>().read_unaligned(),
        )
    };
    if !shading_rate_dirty(requested, applied) {
        return false;
    }
    let Some((base_rate, combiners)) =
        map_shading_rate_for_tier(requested, vrs_tier, additional_rates)
    else {
        return false;
    };
    if cmd_list == 0 || !emit(cmd_list, base_rate, combiners) {
        return false;
    }
    // SAFETY: `ctx` remains valid for the duration of the flush call.
    unsafe {
        live.add(layout.draw.shading_rate_applied)
            .cast::<u32>()
            .write_unaligned(requested);
    }
    true
}

/// Forwards dirty `grcContext` shading-rate changes onto the active host
/// `ID3D12GraphicsCommandList5` after flushing pending draws (`WL-A15`).
/// Fails closed with zero errors when `LARP_VRS=0`, no host exists, or
/// `VariableShadingRateTier == Tier0`.
#[inline]
pub fn forward_shading_rate_from_ctx(ctx: u64) -> bool {
    if ctx == 0 {
        return false;
    }
    let Some(caps) = crate::vrs::active_caps() else {
        return false;
    };
    forward_shading_rate_with(ctx, caps.tier, caps.additional_rates, |cmd_list, base, comb| {
        is_direct_larp_list(cmd_list).is_some()
            && crate::list::flush_and_set_shading_rate(cmd_list as crate::object::This, base, comb)
    })
}

/// Native `grcContext::Flush` draw-state sink hook (`0x0003_2520`).
/// Clean-room `WL-A15` forwards dirty VRS state (`RSSetShadingRate`) onto
/// `ID3D12GraphicsCommandList5` after flushing pending draws when `Tier >= 1`,
/// then delegates fixed-function state/targets/barriers/PSO lookup safely to
/// `orig` (which updates `ctx.pipeline` before invoking `draw_bindings` ->
/// [`try_native_draw_bindings`] and post-hook [`observe_post_draw_state`]).
/// Deliberately avoids reading `ctx.pipeline` pre-`orig` so a newly bound
/// `draw_program` is never mis-associated with the previous draw's PSO.
#[inline(always)]
pub fn try_native_draw_state(ctx: u64, _dirty: u64) -> bool {
    let _ = forward_shading_rate_from_ctx(ctx);
    false
}

/// Core testable implementation of [`try_native_draw_bindings`] accepting
/// explicit [`DirectListHooks`] and [`GrcFlushCounters`].
///
/// Pre-flights all 4 graphics tables before mutating `ctx` or `cmd_list`:
/// - When every active table is clean/cached, empty (`count == 0`), or
///   persistent (`given != 0`), decodes via [`decode_draw_bindings_fast`] into
///   `DirectListFastSink` (`larp-gpu::list` -> `DirectSegmentedRecorder`),
///   accounts the matched [`DirectManifestPlan`] against
///   [`ShardedPersistentBindlessTable`], and returns `true` (bypassing `orig`).
/// - When any dirty non-empty transient table requires RAGE ring allocation +
///   `table_fill_gfx`, fails closed (`false`) cleanly without partial mutations.
fn try_native_draw_bindings_with(
    ctx: u64,
    dirty: u64,
    hooks: crate::list::DirectListHooks,
    counters: &GrcFlushCounters,
) -> bool {
    let layout = &RETAIL_LAYOUT;
    let d = &layout.draw;
    let o = &layout.objects;
    let m = &layout.masks;
    let live = ctx as *mut u8;

    // SAFETY: `ctx` is a live `grcContext` pointer passed by the detoured draw-bindings hook.
    let (program, cmd_list) = unsafe {
        (
            live.add(d.draw_program).cast::<u64>().read_unaligned(),
            live.add(d.list).cast::<u64>().read_unaligned(),
        )
    };
    if program == 0 || cmd_list == 0 {
        return false;
    }

    // Pre-flight read-only scan of all 4 table slots BEFORE taking any sharded
    // `ProgramHashCache` / `DirectManifestCache` read locks or mutating `ctx`/`cmd_list`.
    // Dirty non-empty transient tables (`persistent == 0 && table_count != 0`) require
    // RAGE's descriptor ring allocator + `table_fill_gfx` and must fail closed.
    let prog_ptr = program as *const u8;
    let mut active_tables: [Option<(u8, u64)>; 4] = [None; 4];
    let all_empty_word = u32::from(o.no_root).wrapping_mul(0x0101_0101);
    // SAFETY: `prog_ptr` is a live `grcProgram`; `ctx` covers `given_tables` & `draw_tables`.
    let skip_tables =
        unsafe { prog_ptr.add(o.draw_program.roots).cast::<u32>().read_unaligned() }
            == all_empty_word;
    if !skip_tables {
        for i in 0..4usize {
            // SAFETY: `prog_ptr` is a live `grcProgram`; `ctx` covers `given_tables` & `draw_tables`.
            unsafe {
                let root = *prog_ptr.add(o.draw_program.roots + i);
                if root == o.no_root {
                    continue;
                }
                let table_dirty = ((dirty >> i) & m.table_change) != 0;
                let cached = live.add(d.draw_tables + i * 8).cast::<u64>().read_unaligned();
                if table_dirty || cached == 0 {
                    let persistent = live
                        .add(d.given_tables + i * 8)
                        .cast::<u64>()
                        .read_unaligned();
                    if persistent != 0 {
                        active_tables[i] = Some((root, persistent));
                    } else {
                        let desc = prog_ptr
                            .add(o.draw_program.descriptions + i * 8)
                            .cast::<*const u8>()
                            .read_unaligned();
                        if !desc.is_null()
                            && desc.add(o.table_count).cast::<u16>().read_unaligned() != 0
                        {
                            // Dirty/uncached non-empty transient table needs RAGE descriptor ring alloc + fill.
                            return false;
                        }
                    }
                } else {
                    active_tables[i] = Some((root, cached));
                }
            }
        }
    }

    let Some(hashes) = resolve_program_shader_hashes(ctx, program, false, false) else {
        return false;
    };
    let Some(record) = direct_manifest::lookup_direct_manifest_for_hashes(hashes.as_slice()) else {
        return false;
    };

    // All 4 tables are clean/cached, empty, or persistent -> emit natively into `DirectSegmentedRecorder`!
    let mut live_ctx = ContextShadow::live(live);
    let mut fast_sink = DirectListFastSink::new(cmd_list as crate::object::This, hooks);
    let mut engine = CachedTableFlushEngine;
    TLS_FLUSH_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if (dirty & m.draw_reemit) != 0 {
            scratch.reset_on_signature_change();
        }
        decode_draw_bindings_fast(
            layout,
            &mut live_ctx,
            &mut fast_sink,
            &mut engine,
            &mut scratch,
            dirty,
        );
    });
    fast_sink.flush_tables(false);
    account_direct_manifest_native(&record, &active_tables, counters);
    true
}

/// Native `grcContext::Flush` draw-bindings bridge (`0x0003_2130`) called from
/// `apps/larp/src/hooks.rs` when Step B paired SM 6.6 native flush is active
/// (`LARP_DIRECT_SM66_BINDLESS=1`, `LARP_INDIRECTION_TABLE=0`,
/// `LARP_USER_DATA_DENSE=1`, `LARP_NATIVE_GRC_FLUSH!=0`, `!LARP_VERIFY_FLUSH`,
/// on an SM 6.6 + Binding Tier 3 GPU).
/// Hot entry exits in one relaxed byte load when gated off so zero manifest
/// lookups, hash lookups, or I-cache bloat occur on default `IndirectionTable=1` runs.
#[inline(always)]
pub fn try_native_draw_bindings(ctx: u64, dirty: u64) -> bool {
    match DIRECT_SM66_NATIVE_GATE.load(Ordering::Relaxed) {
        NATIVE_GATE_OFF => false,
        NATIVE_GATE_ON => ctx != 0 && try_native_draw_bindings_hot(ctx, dirty),
        _ => try_native_draw_bindings_slow(ctx, dirty),
    }
}

#[cold]
#[inline(never)]
fn try_native_draw_bindings_slow(ctx: u64, dirty: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled_slow() {
        return false;
    }
    try_native_draw_bindings_hot(ctx, dirty)
}

#[inline(never)]
fn try_native_draw_bindings_hot(ctx: u64, dirty: u64) -> bool {
    if direct_manifest::registered_manifest_count() == 0 {
        return false;
    }
    let layout = &RETAIL_LAYOUT;
    // SAFETY: `ctx` is a live `grcContext` pointer; `draw.list` sits at `+0x127C8`.
    let cmd_list = unsafe {
        (ctx as *const u8)
            .add(layout.draw.list)
            .cast::<u64>()
            .read_unaligned()
    };
    let Some(hooks) = is_direct_larp_list(cmd_list) else {
        return false;
    };
    try_native_draw_bindings_with(ctx, dirty, hooks, &GLOBAL_COUNTERS)
}

/// Core testable native compute flush emitter (`compute_wide` `narrow == false`
/// and `compute_narrow` `narrow == true`). Executes 100% natively into
/// `larp_gpu::list::List` (`DirectSegmentedRecorder`) when `pre_bind` is
/// supplied, `program -> shader_hash` hits `DirectManifestCache`, and all
/// active compute tables are clean/cached/empty/persistent.
fn try_native_compute_with(
    ctx: u64,
    narrow: bool,
    hooks: crate::list::DirectListHooks,
    pre_bind: Option<ComputePreBindFn>,
    counters: &GrcFlushCounters,
) -> bool {
    let layout = &RETAIL_LAYOUT;
    let d = &layout.draw;
    let n = &layout.narrow;
    let o = &layout.objects;
    let p = &o.compute_program;
    let m = &layout.masks;
    let live = ctx as *mut u8;

    let (list_off, ring_off, pipe_off, sig_off, mask_off, given_off, tables_off, consts_off) =
        if narrow {
            (
                n.list,
                n.list_block,
                n.pipeline,
                n.signature,
                n.mask,
                n.given_tables,
                n.tables,
                n.constants,
            )
        } else {
            (
                d.list,
                d.list_block,
                d.pipeline,
                d.compute_signature,
                d.compute_mask,
                d.given_tables,
                d.compute_tables,
                d.compute_constants,
            )
        };

    // SAFETY: `ctx` is a live compute `grcContext`.
    let (program, cmd_list) = unsafe {
        (
            live.add(d.compute_program).cast::<u64>().read_unaligned(),
            live.add(list_off).cast::<u64>().read_unaligned(),
        )
    };
    if program == 0 || cmd_list == 0 {
        return false;
    }
    // Never bypass compute `orig` without a verified `pre_bind` barrier flusher.
    // Check BEFORE taking any sharded `ProgramHashCache` / `DirectManifestCache` read locks.
    let Some(pre_bind_fn) = pre_bind else {
        return false;
    };

    let prog_ptr = program as *const u8;
    // SAFETY: `prog_ptr` is a live `grcComputeProgram`; pre-flight scan before any
    // sharded cache lock or context mutation. Dirty/uncached non-empty transient
    // compute tables (`persistent == 0 && table_count != 0`) require RAGE ring alloc + fill.
    let (pso, skip_reset, sig, effective_mask, all_empty, active_tables, table_updates) = unsafe {
        let pso = prog_ptr
            .add(o.compute_pipeline)
            .cast::<u64>()
            .read_unaligned();
        if pso == 0 {
            return false;
        }
        let skip_reset = !narrow
            && (prog_ptr.add(o.compute_flags).cast::<u64>().read_unaligned()
                & o.compute_skip_mask)
                == o.compute_skip_value;
        let sig = prog_ptr.add(p.signature).cast::<u64>().read_unaligned();
        let pre_sig = live.add(sig_off).cast::<u64>().read_unaligned();
        let mut mask = live.add(mask_off).cast::<u64>().read_unaligned();
        if pre_sig != sig {
            mask |= m.compute_after_signature;
        }
        let all_empty_word = u32::from(o.no_root).wrapping_mul(0x0101_0101);
        let skip_tables =
            !narrow && prog_ptr.add(p.roots).cast::<u32>().read_unaligned() == all_empty_word;
        let mut active: [Option<(u8, u64)>; 4] = [None; 4];
        let mut updates: [(usize, u8, u64, bool); 4] = [(0, 0, 0, false); 4];
        let mut update_len = 0usize;
        if !skip_tables {
            for i in 0..4usize {
                let root = *prog_ptr.add(p.roots + i);
                if root == o.no_root {
                    continue;
                }
                let table_dirty = ((mask >> i) & m.table_change) != 0;
                let cached = live.add(tables_off + i * 8).cast::<u64>().read_unaligned();
                if table_dirty || cached == 0 {
                    let persistent = live.add(given_off + i * 8).cast::<u64>().read_unaligned();
                    if persistent != 0 {
                        active[i] = Some((root, persistent));
                        updates[update_len] = (i, root, persistent, true);
                        update_len += 1;
                    } else {
                        let desc = prog_ptr
                            .add(p.descriptions + i * 8)
                            .cast::<*const u8>()
                            .read_unaligned();
                        if !desc.is_null()
                            && desc.add(o.table_count).cast::<u16>().read_unaligned() != 0
                        {
                            // Dirty/uncached non-empty transient compute table needs RAGE ring alloc + fill.
                            return false;
                        }
                    }
                } else {
                    active[i] = Some((root, cached));
                    if (mask & m.compute_reemit) != 0 {
                        updates[update_len] = (i, root, cached, false);
                        update_len += 1;
                    }
                }
            }
        }
        (
            pso,
            skip_reset,
            sig,
            mask,
            skip_tables,
            active,
            (updates, update_len),
        )
    };

    let Some(hashes) = resolve_program_shader_hashes(ctx, program, true, narrow) else {
        return false;
    };
    let Some(record) = direct_manifest::lookup_direct_manifest_for_hashes(hashes.as_slice()) else {
        return false;
    };

    // Execute natively: PSO -> root signature -> `pre_bind` barriers -> tables -> root args -> mask=0.
    unsafe {
        if live.add(pipe_off).cast::<u64>().read_unaligned() != pso && !skip_reset {
            live.add(pipe_off).cast::<u64>().write_unaligned(pso);
            if is_larp_pipeline(pso) && is_direct_larp_list(cmd_list).is_some() {
                std::ptr::copy_nonoverlapping(
                    (pso as *const u8).add(0x10),
                    (cmd_list as *mut u8).add(0x544),
                    32,
                );
            }
            if hooks.set_pipeline != 0 {
                let set_pso: SetPsoFn = std::mem::transmute(hooks.set_pipeline);
                set_pso(cmd_list as crate::object::This, pso as crate::object::This);
            }
            if !narrow {
                live.add(d.applied_pipeline).cast::<u64>().write_unaligned(0);
                live.add(d.draw_mask)
                    .cast::<u64>()
                    .write_unaligned(m.compute_reset);
            }
        }
        if live.add(sig_off).cast::<u64>().read_unaligned() != sig {
            live.add(sig_off).cast::<u64>().write_unaligned(sig);
        }
        pre_bind_fn(live.add(ring_off));

        let mut fast_sink = DirectListFastSink::new(cmd_list as crate::object::This, hooks);
        if !all_empty {
            let (updates, update_len) = table_updates;
            for &(i, root, handle, write_cache) in &updates[..update_len] {
                if write_cache {
                    live.add(tables_off + i * 8)
                        .cast::<u64>()
                        .write_unaligned(handle);
                }
                fast_sink.set_table(true, u16::from(root), handle);
            }
            fast_sink.flush_tables(true);
        }

        if (effective_mask & m.root_read) != 0 {
            let count = usize::from(*prog_ptr.add(p.read_count)).min(8);
            let base_root = u16::from(*prog_ptr.add(p.read_root));
            for k in 0..count {
                let addr = live
                    .add(d.compute_read + k * 8)
                    .cast::<u64>()
                    .read_unaligned();
                fast_sink.set_root_read_view(true, base_root + k as u16, addr);
            }
        }
        if (effective_mask & m.root_write) != 0 {
            let count = usize::from(*prog_ptr.add(p.write_count)).min(8);
            let base_root = u16::from(*prog_ptr.add(p.write_root));
            for k in 0..count {
                let addr = live
                    .add(d.compute_write + k * 8)
                    .cast::<u64>()
                    .read_unaligned();
                fast_sink.set_root_write_view(true, base_root + k as u16, addr);
            }
        }
        if (effective_mask & m.root_constants) != 0 {
            let count = usize::from(*prog_ptr.add(p.constants_count)).min(64);
            if count != 0 {
                let root = u16::from(*prog_ptr.add(p.constants_root));
                let live_shadow = ContextShadow::live(live);
                TLS_FLUSH_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    if let Some(words) =
                        scratch.read_root_constants_inline(&live_shadow, consts_off, count)
                    {
                        fast_sink.set_root_constants(true, root, words);
                    }
                });
            }
        }
        live.add(mask_off).cast::<u64>().write_unaligned(0);
    }

    account_direct_manifest_native(&record, &active_tables, counters);
    true
}

/// Native compute-wide flush sink hook (`0x0248_C2A0`).
/// Hot entry exits in one relaxed byte load when gated off.
#[inline(always)]
pub fn try_native_compute_wide(ctx: u64) -> bool {
    match DIRECT_SM66_NATIVE_GATE.load(Ordering::Relaxed) {
        NATIVE_GATE_OFF => false,
        NATIVE_GATE_ON => ctx != 0 && try_native_compute_hot(ctx, false),
        _ => try_native_compute_slow(ctx, false),
    }
}

/// Native compute-narrow flush sink hook (`0x0248_C6B0`).
/// Hot entry exits in one relaxed byte load when gated off.
#[inline(always)]
pub fn try_native_compute_narrow(ctx: u64) -> bool {
    match DIRECT_SM66_NATIVE_GATE.load(Ordering::Relaxed) {
        NATIVE_GATE_OFF => false,
        NATIVE_GATE_ON => ctx != 0 && try_native_compute_hot(ctx, true),
        _ => try_native_compute_slow(ctx, true),
    }
}

#[cold]
#[inline(never)]
fn try_native_compute_slow(ctx: u64, narrow: bool) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled_slow() {
        return false;
    }
    try_native_compute_hot(ctx, narrow)
}

#[inline(never)]
fn try_native_compute_hot(ctx: u64, narrow: bool) -> bool {
    if direct_manifest::registered_manifest_count() == 0 {
        return false;
    }
    let layout = &RETAIL_LAYOUT;
    let (list_off, slot) = if narrow {
        (layout.narrow.list, 1)
    } else {
        (layout.draw.list, 0)
    };
    // SAFETY: `ctx` is a live compute `grcContext`.
    let cmd_list = unsafe {
        (ctx as *const u8)
            .add(list_off)
            .cast::<u64>()
            .read_unaligned()
    };
    let pre_bind_addr = COMPUTE_PRE_BIND_FNS[slot].load(Ordering::Acquire);
    let pre_bind = (pre_bind_addr != 0)
        .then(|| unsafe { std::mem::transmute::<usize, ComputePreBindFn>(pre_bind_addr) });
    if let Some(hooks) = is_direct_larp_list(cmd_list) {
        return try_native_compute_with(ctx, narrow, hooks, pre_bind, &GLOBAL_COUNTERS);
    }
    false
}

pub extern "system" fn native_sink_draw_state(ctx: u64, dirty: u64) -> u64 {
    u64::from(try_native_draw_state(ctx, dirty))
}

pub extern "system" fn native_sink_draw_bindings(ctx: u64, dirty: u64) -> u64 {
    u64::from(try_native_draw_bindings(ctx, dirty))
}

pub extern "system" fn native_sink_compute_wide(ctx: u64) -> u64 {
    u64::from(try_native_compute_wide(ctx))
}

pub extern "system" fn native_sink_compute_narrow(ctx: u64) -> u64 {
    u64::from(try_native_compute_narrow(ctx))
}

/// Returns the 4 registered native flush sink callbacks
/// `[draw_state, draw_bindings, compute_wide, compute_narrow]` for
/// `apps/larp/src/hooks.rs`'s `NATIVE_FLUSH_SINKS[0..4]`.
pub fn native_flush_sink_addrs() -> [usize; 4] {
    [
        native_sink_draw_state as *const () as usize,
        native_sink_draw_bindings as *const () as usize,
        native_sink_compute_wide as *const () as usize,
        native_sink_compute_narrow as *const () as usize,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_rendergraph::trace::IrCmd;

    #[test]
    fn pod_ir_emission_resolves_persistent_bindless_slots() {
        let view_key = 0xFEED_FACE_0000_0042_u64;
        let slot = bindless_slot_for_view(view_key, BindlessHeapKind::Resource, 77)
            .expect("persistent slot assigned");
        assert_eq!(slot.slot_index, 77);
        assert!(slot.generation >= 1);
        assert_eq!(bindless_lookup_slot_lock_free(view_key), Some(77));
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
        assert!(
            GLOBAL_COUNTERS
                .snapshot(persistent_bindless_slot_count())
                .grc_flush_native_draws
                >= 1
        );
    }

    #[test]
    fn step_b_lifetime_helpers_quarantine_and_zero_alloc_keys() {
        let view_key = 0xCAFE_BABE_0000_0099_u64;
        let obj = 0xABCD_0000_1000_u64;
        let s = bindless_slot_for_object(view_key, BindlessHeapKind::Resource, 88, obj)
            .expect("object-tagged slot assigned");
        assert_eq!(bindless_lookup_slot_lock_free(view_key), Some(88));
        assert!(bindless_quarantine_release(view_key, 500).is_some());
        assert_eq!(bindless_lookup_slot_lock_free(view_key), None);
        let snap = persistent_bindless_table().lifetime_snapshot();
        assert!(snap.quarantine_held >= 1);
        assert!(snap.quarantine_peak >= 1);
        let _ = s;

        let inline_key = SmallDescKey::from_slice(&[1, 2, 3, 4]);
        let spill_key = SmallDescKey::from_slice(&[1, 2, 3, 4, 5]);
        assert!(inline_key.is_inline());
        assert!(!spill_key.is_inline());

        let mut dirty = RootDirtyMask::EMPTY;
        dirty.mark_dirty(4);
        assert!(dirty.is_dirty(4));
        dirty.clear_root(4);
        assert!(dirty.is_empty());

        // Step B `resolve_flush_mode` defaults Native on SM 6.6, honors `=0` kill-switch,
        // fails closed on `!sm66`, and always lets `LARP_VERIFY_FLUSH=1` win.
        assert_eq!(resolve_flush_mode(None, None), FlushMode::Native);
        assert_eq!(resolve_flush_mode(None, Some("0")), FlushMode::Off);
        assert_eq!(resolve_flush_mode_for_sm66(None, None, false), FlushMode::Off);
        assert_eq!(resolve_flush_mode(Some("1"), Some("1")), FlushMode::Verify);
        assert_eq!(resolve_flush_mode(Some("0"), Some("1")), FlushMode::Native);
    }

    #[test]
    fn direct_flush_bridge_fails_closed_without_manifest_and_updates_stage0_counters() {
        let mut stream = IrStream::new(0, 0, 1);
        let tbl = ShardedPersistentBindlessTable::new();
        let bt = BorrowTracker::new(64);
        let counters = GrcFlushCounters::new();

        // Missing manifest fails closed without touching `grc_flush_native_draws`.
        assert_eq!(
            resolve_and_emit_direct_flush_inner(
                0xBAD0_0000_0000_0001,
                &[],
                false,
                &mut stream,
                &tbl,
                &bt,
                &counters,
            ),
            Err(DirectFallbackReason::ManifestMissing)
        );
        assert_eq!(counters.grc_flush_native_draws.load(Ordering::Relaxed), 0);

        // Register a real `DirectBindingManifest` and resolve it end-to-end.
        let hash = 0xFACE_0000_0000_0042_u64;
        let _ = register_direct_manifest(
            hash,
            larp_shader::emit::DirectBindingManifest {
                stage: larp_shader::native::HwStage::Ps,
                cbvs: vec![((0, 0), 128)],
                root_srvs: vec![((0, 1), 129, 256)],
                views: vec![((1, 0), 4, 2, 0)],
                shared_from: Some(0),
                bundle_raw: true,
                unordered: vec![((2, 0), 3, 0x100b, 0)],
                unordered_shift_base: 0,
                sampler_runs: vec![(0, 5, 3)],
                raw_shifts: vec![((0, 1), 0)],
                dwords: 14,
            },
        );
        let s_uav = tbl
            .get_or_assign_for_object(0x7001, BindlessHeapKind::Resource, 30, 0x5000_0000, 1, 1)
            .unwrap();
        let _ = tbl
            .get_or_assign_for_object(0x7002, BindlessHeapKind::Resource, 31, 0x6000_0000, 1, 1)
            .unwrap();
        let entries = [
            TableEntrySource {
                table_param: 0,
                entry: 0,
                gpu_va: 0x1000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 1,
                gpu_va: 0x2000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 1,
                entry: 0,
                view_key: 0x7002,
                object_addr: 0x6000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 2,
                entry: 0,
                view_key: 0x7001,
                object_addr: 0x5000_0000,
                expected_gen: s_uav.generation,
                is_uav: true,
                ..Default::default()
            },
        ];
        let (resolved, emitted) = resolve_and_emit_direct_flush_inner(
            hash,
            &entries,
            false,
            &mut stream,
            &tbl,
            &bt,
            &counters,
        )
        .expect("direct flush resolves registered manifest");
        assert_eq!(emitted, 5);
        assert_eq!(resolved.root_cbvs, vec![(8, 0x1000_0000)]);
        assert_eq!(resolved.root_srvs, vec![(9, 0x2000_0000)]);
        assert_eq!(resolved.uav_heap_slots, vec![(3, 30)]);
        let snap = counters.snapshot(tbl.slot_count_u64());
        assert_eq!(snap.grc_flush_native_draws, 1);
        assert_eq!(snap.direct_sm66_draws_dispatched, 1);
        assert_eq!(snap.direct_cbvs_bound, 1);
        assert_eq!(snap.direct_srvs_bound, 2);
        assert_eq!(snap.direct_uavs_bound, 1);
        assert_eq!(snap.direct_samplers_bound, 3);
        // `try_native_draw_bindings` stays fail-closed on null ctx or default env flags.
        assert!(!try_native_draw_bindings(0, 0));
    }

    #[test]
    fn step_a_shadow_guard_verifies_gfx_and_compute_and_catches_mismatch() {
        let l = FlushLayout::retail_1_0_2_1();
        let mut ctx = vec![0u8; 0x48000];
        let mut draw_prog = vec![0u8; 0x140];
        let mut cmp_prog = vec![0u8; 0x140];
        let mut desc = [0u8; 16];
        desc[8] = 1; // table_count != 0

        // Draw program: table 0 -> root 2, others 0xFF, sig 0xAAAA_1111.
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[2, 0xFF, 0xFF, 0xFF]);
        draw_prog[l.objects.draw_program.descriptions..l.objects.draw_program.descriptions + 8]
            .copy_from_slice(&(desc.as_ptr() as u64).to_le_bytes());
        draw_prog[l.objects.draw_program.signature..l.objects.draw_program.signature + 8]
            .copy_from_slice(&0xAAAA_1111u64.to_le_bytes());

        // Compute program: table 0 -> root 0, others 0xFF, pso 0xDEAD_0001, sig 0xBBBB_2222.
        cmp_prog[l.objects.compute_program.roots..l.objects.compute_program.roots + 4]
            .copy_from_slice(&[0, 0xFF, 0xFF, 0xFF]);
        cmp_prog[l.objects.compute_program.descriptions..l.objects.compute_program.descriptions + 8]
            .copy_from_slice(&(desc.as_ptr() as u64).to_le_bytes());
        cmp_prog[l.objects.compute_pipeline..l.objects.compute_pipeline + 8]
            .copy_from_slice(&0xDEAD_0001u64.to_le_bytes());
        cmp_prog[l.objects.compute_program.signature..l.objects.compute_program.signature + 8]
            .copy_from_slice(&0xBBBB_2222u64.to_le_bytes());

        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let counters = GrcFlushCounters::new();

        // 1. Graphics draw_bindings matching + mismatch.
        put64(&mut ctx, l.draw.draw_program, draw_prog.as_ptr() as u64);
        put64(&mut ctx, l.draw.given_tables, 0x5555_0001);
        let g_ok = unsafe { FlushShadowGuard::begin_draw_bindings(ctx.as_mut_ptr() as u64) }
            .expect("draw_bindings guard");
        put64(&mut ctx, l.draw.draw_tables, 0x5555_0001);
        assert!(g_ok.finish_and_verify_with(l.masks.table_change, &counters).is_ok());

        let g_bad = unsafe { FlushShadowGuard::begin_draw_bindings(ctx.as_mut_ptr() as u64) }
            .expect("draw_bindings mismatch guard");
        put64(&mut ctx, l.draw.draw_tables, 0x5555_9999);
        assert!(g_bad.finish_and_verify_with(l.masks.table_change, &counters).is_err());

        // 2. Compute narrow matching + mismatch.
        put64(&mut ctx, l.draw.compute_program, cmp_prog.as_ptr() as u64);
        put64(&mut ctx, l.narrow.given_tables, 0x7777_0001);
        put64(&mut ctx, l.narrow.mask, l.masks.table_change);
        let c_ok = unsafe { FlushShadowGuard::begin_compute(ctx.as_mut_ptr() as u64, true) }
            .expect("compute_narrow guard");
        put64(&mut ctx, l.narrow.pipeline, 0xDEAD_0001);
        put64(&mut ctx, l.narrow.signature, 0xBBBB_2222);
        put64(&mut ctx, l.narrow.tables, 0x7777_0001);
        put64(&mut ctx, l.narrow.mask, 0);
        assert!(c_ok.finish_and_verify_with(0, &counters).is_ok());

        let c_bad = unsafe { FlushShadowGuard::begin_compute(ctx.as_mut_ptr() as u64, true) }
            .expect("compute_narrow mismatch guard");
        // Leave mask dirty (non-zero) to verify mismatch detection catches residual mask!
        put64(&mut ctx, l.narrow.mask, 0x1);
        assert!(c_bad.finish_and_verify_with(0, &counters).is_err());

        // 3. Graphics draw_state matching.
        put64(&mut ctx, l.draw.given_pipeline, 0x3333_0001);
        put64(&mut ctx, l.draw.applied_pipeline, 0);
        let s_ok = unsafe { FlushShadowGuard::begin_draw_state(ctx.as_mut_ptr() as u64) }
            .expect("draw_state guard");
        put64(&mut ctx, l.draw.applied_pipeline, 0x3333_0001);
        put64(&mut ctx, l.draw.pipeline, 0x3333_0002);
        assert!(s_ok.finish_and_verify_with(0, &counters).is_ok());

        let snap = counters.snapshot(0);
        assert_eq!(snap.flush_verify_gfx_checked, 2);
        assert_eq!(snap.flush_verify_cmp_checked, 1);
        assert_eq!(snap.flush_verify_mismatches, 2);

        // 4. Null RT fallback slots and native sink table.
        assert_eq!(
            ensure_null_rt_fallback_slots(),
            [0x000E_FFF0, 0x000E_FFF1, 0x000E_FFF2, 0x000E_FFF3, 0x000E_FFF4]
        );
        let (fb_slot, used_fb) = resolve_null_rt_fallback_slot(0, 2);
        assert!(used_fb);
        assert_eq!(fb_slot, 0x000E_FFF2);
        assert!(native_flush_sink_addrs().iter().all(|&a| a != 0));
    }

    #[test]
    fn native_draw_bindings_and_compute_resolve_program_hash_and_emit_directly() {
        use std::sync::Mutex;

        // Verify pipeline vtable probe detects bogus vs real Pipeline COM objects.
        assert_ne!(pipeline_vtable(), 0);
        assert!(!is_larp_pipeline(0));
        assert!(!is_larp_pipeline(0x100)); // below 0x1_0000
        let dummy_word = 0usize;
        assert!(!is_larp_pipeline(&dummy_word as *const usize as u64));

        #[derive(Default)]
        struct RecordedCalls {
            psos: Vec<usize>,
            gfx_tables: Vec<(u32, u64)>,
            cmp_tables: Vec<(u32, u64)>,
            gfx_srvs: Vec<(u32, u64)>,
            gfx_uavs: Vec<(u32, u64)>,
            gfx_consts: Vec<(u32, Vec<u32>)>,
            cmp_srvs: Vec<(u32, u64)>,
            cmp_uavs: Vec<(u32, u64)>,
            cmp_consts: Vec<(u32, Vec<u32>)>,
            pre_binds: usize,
        }
        static RECORDED: OnceLock<Mutex<RecordedCalls>> = OnceLock::new();
        let rec = || RECORDED.get_or_init(|| Mutex::new(RecordedCalls::default()));

        extern "system" fn mock_set_pso(_list: crate::object::This, pso: crate::object::This) {
            RECORDED.get().unwrap().lock().unwrap().psos.push(pso as usize);
        }
        extern "C" fn mock_gfx_batch(
            _list: crate::object::This,
            entries: *const crate::list::DirectTableEntry,
            count: usize,
        ) {
            let slice = unsafe { std::slice::from_raw_parts(entries, count) };
            let mut g = RECORDED.get().unwrap().lock().unwrap();
            for e in slice {
                g.gfx_tables.push((e.slot, e.handle));
            }
        }
        extern "C" fn mock_cmp_batch(
            _list: crate::object::This,
            entries: *const crate::list::DirectTableEntry,
            count: usize,
        ) {
            let slice = unsafe { std::slice::from_raw_parts(entries, count) };
            let mut g = RECORDED.get().unwrap().lock().unwrap();
            for e in slice {
                g.cmp_tables.push((e.slot, e.handle));
            }
        }
        extern "system" fn mock_gfx_srv(_list: crate::object::This, slot: u32, addr: u64) {
            RECORDED.get().unwrap().lock().unwrap().gfx_srvs.push((slot, addr));
        }
        extern "system" fn mock_gfx_uav(_list: crate::object::This, slot: u32, addr: u64) {
            RECORDED.get().unwrap().lock().unwrap().gfx_uavs.push((slot, addr));
        }
        extern "system" fn mock_gfx_consts(
            _list: crate::object::This,
            slot: u32,
            count: u32,
            vals: *const u32,
            _off: u32,
        ) {
            let slice = unsafe { std::slice::from_raw_parts(vals, count as usize) };
            RECORDED
                .get()
                .unwrap()
                .lock()
                .unwrap()
                .gfx_consts
                .push((slot, slice.to_vec()));
        }
        extern "system" fn mock_cmp_srv(_list: crate::object::This, slot: u32, addr: u64) {
            RECORDED.get().unwrap().lock().unwrap().cmp_srvs.push((slot, addr));
        }
        extern "system" fn mock_cmp_uav(_list: crate::object::This, slot: u32, addr: u64) {
            RECORDED.get().unwrap().lock().unwrap().cmp_uavs.push((slot, addr));
        }
        extern "system" fn mock_cmp_consts(
            _list: crate::object::This,
            slot: u32,
            count: u32,
            vals: *const u32,
            _off: u32,
        ) {
            let slice = unsafe { std::slice::from_raw_parts(vals, count as usize) };
            RECORDED
                .get()
                .unwrap()
                .lock()
                .unwrap()
                .cmp_consts
                .push((slot, slice.to_vec()));
        }
        unsafe extern "win64" fn mock_pre_bind(_ring_ctx: *mut u8) {
            RECORDED.get().unwrap().lock().unwrap().pre_binds += 1;
        }

        let mock_hooks = crate::list::DirectListHooks {
            vtable_std: 0,
            vtable_newer: 0,
            set_pipeline: mock_set_pso as *const () as usize,
            set_cmp_table: 0,
            set_gfx_table: 0,
            set_cmp_tables_batch: mock_cmp_batch as *const () as usize,
            set_gfx_tables_batch: mock_gfx_batch as *const () as usize,
            set_cmp_constants: mock_cmp_consts as *const () as usize,
            set_gfx_constants: mock_gfx_consts as *const () as usize,
            set_cmp_srv: mock_cmp_srv as *const () as usize,
            set_gfx_srv: mock_gfx_srv as *const () as usize,
            set_cmp_uav: mock_cmp_uav as *const () as usize,
            set_gfx_uav: mock_gfx_uav as *const () as usize,
            execute_indirect: 0,
            execute_indirect_gfx_va: 0,
            execute_indirect_gfx_buf: 0,
        };

        let _ = rec();
        let l = FlushLayout::retail_1_0_2_1();
        let mut ctx = vec![0u8; 0x48000];
        let mut draw_prog = vec![0u8; 0x140];
        let mut unresolved_prog = vec![0u8; 0x1C0];
        let mut cmp_prog = vec![0u8; 0x140];
        let mut non_empty_desc = [0u8; 16];
        non_empty_desc[8] = 4; // count != 0
        let fake_list = 0x0000_0100_0000_1000_u64;

        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };

        // Setup graphics program: table 0 -> root 2 (persistent), 1 read @ root 5, 1 write @ root 6, 2 consts @ root 7.
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[2, 0xFF, 0xFF, 0xFF]);
        draw_prog[l.objects.draw_program.read_root] = 5;
        draw_prog[l.objects.draw_program.read_count] = 1;
        draw_prog[l.objects.draw_program.write_root] = 6;
        draw_prog[l.objects.draw_program.write_count] = 1;
        draw_prog[l.objects.draw_program.constants_root] = 7;
        draw_prog[l.objects.draw_program.constants_count] = 2;

        let draw_prog_ptr = draw_prog.as_ptr() as u64;
        put64(&mut ctx, l.draw.draw_program, draw_prog_ptr);
        put64(&mut ctx, l.draw.list, fake_list);
        put64(&mut ctx, l.draw.given_tables, 0x7777_1000);
        put64(&mut ctx, l.draw.draw_read, 0x8000_0100);
        put64(&mut ctx, l.draw.draw_write, 0x8000_0200);
        put32(&mut ctx, l.draw.draw_constants, 11);
        put32(&mut ctx, l.draw.draw_constants + 4, 22);

        let local_counters = GrcFlushCounters::new();
        let dirty = l.masks.table_change | l.masks.root_read | l.masks.root_write | l.masks.root_constants;

        // 1. Unresolved program fails closed WITHOUT incrementing global `direct_manifest_misses`.
        unresolved_prog[..0x140].copy_from_slice(&draw_prog);
        put64(&mut ctx, l.draw.draw_program, unresolved_prog.as_ptr() as u64);
        let misses_before = GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed);
        assert!(!try_native_draw_bindings_with(
            ctx.as_mut_ptr() as u64,
            dirty,
            mock_hooks,
            &local_counters,
        ));
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed),
            misses_before
        );
        put64(&mut ctx, l.draw.draw_program, draw_prog_ptr);

        // 2. Register real PS manifest + `program -> shader_hash` mapping -> native bypass succeeds!
        let ps_hash = 0x5151_5151_0000_0001_u64;
        let _ = register_direct_manifest(
            ps_hash,
            larp_shader::emit::DirectBindingManifest {
                stage: larp_shader::native::HwStage::Ps,
                cbvs: vec![((2, 0), 128)],
                root_srvs: vec![((2, 1), 129, 256)],
                views: vec![((2, 2), 4, 2, 0)],
                shared_from: Some(0),
                bundle_raw: true,
                unordered: vec![((2, 3), 3, 0x100b, 0)],
                unordered_shift_base: 0,
                sampler_runs: vec![(0, 1, 2)],
                raw_shifts: Vec::new(),
                dwords: 14,
            },
        );
        let mut prog_hashes = ProgramShaderHashes::new();
        prog_hashes.push(ps_hash);
        register_program_shader_hashes(draw_prog_ptr, prog_hashes);

        let hits_before = GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed);
        *rec().lock().unwrap() = RecordedCalls::default();
        assert!(try_native_draw_bindings_with(
            ctx.as_mut_ptr() as u64,
            dirty,
            mock_hooks,
            &local_counters,
        ));
        assert!(GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed) > hits_before);
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed),
            misses_before
        );
        // `ctx.draw_tables[0]` updated to persistent handle and direct hooks invoked.
        assert_eq!(
            u64::from_le_bytes(ctx[l.draw.draw_tables..l.draw.draw_tables + 8].try_into().unwrap()),
            0x7777_1000
        );
        {
            let g = rec().lock().unwrap();
            assert_eq!(g.gfx_tables, vec![(2, 0x7777_1000)]);
            assert_eq!(g.gfx_srvs, vec![(5, 0x8000_0100)]);
            assert_eq!(g.gfx_uavs, vec![(6, 0x8000_0200)]);
            assert_eq!(g.gfx_consts, vec![(7, vec![11, 22])]);
        }
        let snap = local_counters.snapshot(0);
        assert_eq!(snap.grc_flush_native_draws, 1);
        assert_eq!(snap.direct_sm66_draws_dispatched, 1);
        assert_eq!(snap.direct_cbvs_bound, 1);
        assert_eq!(snap.direct_srvs_bound, 2);
        assert_eq!(snap.direct_uavs_bound, 1);
        assert_eq!(snap.direct_samplers_bound, 2);

        // 3. Dirty non-empty transient table (`persistent == 0 && count > 0`) fails closed BEFORE mutating anything.
        put64(&mut ctx, l.draw.given_tables, 0);
        put64(&mut draw_prog, l.objects.draw_program.descriptions, non_empty_desc.as_ptr() as u64);
        *rec().lock().unwrap() = RecordedCalls::default();
        assert!(!try_native_draw_bindings_with(
            ctx.as_mut_ptr() as u64,
            dirty,
            mock_hooks,
            &local_counters,
        ));
        assert!(rec().lock().unwrap().gfx_tables.is_empty());
        assert!(rec().lock().unwrap().gfx_srvs.is_empty());

        // 4. Compute narrow native bypass with `pre_bind` barrier callback.
        let cs_hash = 0x6262_6262_0000_0002_u64;
        let _ = register_direct_manifest(
            cs_hash,
            larp_shader::emit::DirectBindingManifest {
                stage: larp_shader::native::HwStage::Cs,
                cbvs: vec![((0, 0), 128)],
                root_srvs: Vec::new(),
                views: vec![((0, 1), 2, 2, 0)],
                shared_from: None,
                bundle_raw: false,
                unordered: Vec::new(),
                unordered_shift_base: 0,
                sampler_runs: Vec::new(),
                raw_shifts: Vec::new(),
                dwords: 10,
            },
        );
        cmp_prog[l.objects.compute_program.roots..l.objects.compute_program.roots + 4]
            .copy_from_slice(&[1, 0xFF, 0xFF, 0xFF]);
        cmp_prog[l.objects.compute_program.constants_root] = 4;
        cmp_prog[l.objects.compute_program.constants_count] = 2;
        put64(&mut cmp_prog, l.objects.compute_pipeline, 0x9999_0001);
        put64(&mut cmp_prog, l.objects.compute_program.signature, 0xCCCC_0002);
        let cmp_prog_ptr = cmp_prog.as_ptr() as u64;
        let mut cmp_hashes = ProgramShaderHashes::new();
        cmp_hashes.push(cs_hash);
        register_program_shader_hashes(cmp_prog_ptr, cmp_hashes);

        put64(&mut ctx, l.draw.compute_program, cmp_prog_ptr);
        put64(&mut ctx, l.narrow.list, fake_list);
        put64(&mut ctx, l.narrow.given_tables, 0x8888_2000);
        put64(&mut ctx, l.narrow.mask, l.masks.table_change | l.masks.root_constants);
        put32(&mut ctx, l.narrow.constants, 77);
        put32(&mut ctx, l.narrow.constants + 4, 88);

        // Without `pre_bind` callback -> fails closed so barriers are never dropped.
        assert!(!try_native_compute_with(
            ctx.as_mut_ptr() as u64,
            true,
            mock_hooks,
            None,
            &local_counters,
        ));
        // With `pre_bind` callback -> bypasses natively and clears narrow mask to 0.
        *rec().lock().unwrap() = RecordedCalls::default();
        assert!(try_native_compute_with(
            ctx.as_mut_ptr() as u64,
            true,
            mock_hooks,
            Some(mock_pre_bind),
            &local_counters,
        ));
        assert_eq!(
            u64::from_le_bytes(ctx[l.narrow.mask..l.narrow.mask + 8].try_into().unwrap()),
            0
        );
        {
            let g = rec().lock().unwrap();
            assert_eq!(g.pre_binds, 1);
            assert_eq!(g.psos, vec![0x9999_0001]);
            assert_eq!(g.cmp_tables, vec![(1, 0x8888_2000)]);
            assert_eq!(g.cmp_consts, vec![(4, vec![77, 88])]);
        }

        // 5. Real byte-level `verify_table_fill_shadow(compute == true, ...)` check.
        let d_srv = [0x9Au8; DESCRIPTOR_BYTES];
        let mut view_srv = [0u8; 0x40];
        put64(&mut view_srv, 0x18, d_srv.as_ptr() as u64);
        let mut cmp_ctx = vec![0u8; 0x12400];
        put64(&mut cmp_ctx, 0x0040 + 8, view_srv.as_ptr() as u64);
        let mut tbl_layout = vec![0u8; 0x18 + 4];
        tbl_layout[0x0B] = 1;
        put32(&mut tbl_layout, 0x18, (0 << 16) | 1);
        let mut engine_dst = vec![0x9Au8; DESCRIPTOR_BYTES];
        let cmp_block = unsafe { cmp_ctx.as_mut_ptr().add(0x12300) } as u64;
        assert!(unsafe {
            verify_table_fill_shadow(
                true,
                cmp_block,
                tbl_layout.as_ptr() as u64,
                engine_dst.as_ptr() as u64,
            )
        });
        engine_dst[7] ^= 0xFF;
        assert!(!unsafe {
            verify_table_fill_shadow(
                true,
                cmp_block,
                tbl_layout.as_ptr() as u64,
                engine_dst.as_ptr() as u64,
            )
        });

        // 6. Live BorrowTracker lender hint exercises `try_borrow` (CoinTosser Invariant C).
        let h_a = hash_descriptor_words(&[0x1234, 0x5678, 0x9ABC, 0xDEF0]);
        let h_b = hash_descriptor_words(&[0x2234, 0x5678, 0x9ABC, 0xDEF0]);
        assert_eq!(bindless_try_borrow_or_register_lender(700_010, h_a), None);
        assert_eq!(
            bindless_try_borrow_or_register_lender(700_011, h_a),
            Some(700_010)
        );
        // Overwriting lender evicts borrower & starts 120-frame cooldown.
        // A second freshly mutated slot with the same hash must NOT replace the aging lender hint.
        assert_eq!(bindless_try_borrow_or_register_lender(700_010, h_b), None);
        assert_eq!(bindless_try_borrow_or_register_lender(700_011, h_b), None);
        let hint_idx_b = (h_b as usize) & (BORROW_LENDER_HINT_SLOTS - 1);
        assert_eq!(
            BORROW_LENDER_HINTS[hint_idx_b].load(Ordering::Relaxed) as u32,
            700_010,
            "cooling lender hint must stay preserved so its 120-frame cooldown can expire"
        );
        assert!(persistent_borrow_tracker().stats().borrow_hits >= 1);
        assert!(persistent_borrow_tracker().stats().borrow_cooldown_rejects >= 1);

        // 7. `try_native_draw_state` must NOT associate a newly bound `draw_program` with
        // a stale pre-`orig` `ctx.pipeline`, and `try_native_compute_with` fails closed on `pso == 0`.
        let stale_pso_ptr = 0x0000_0200_0000_5555_u64;
        let new_prog_ptr = 0x0000_0200_0000_9999_u64;
        let mut stale_hashes = ProgramShaderHashes::new();
        stale_hashes.push(ps_hash);
        register_pso_program_shader_hashes(
            0x0000_0200_0000_1111_u64,
            stale_pso_ptr,
            crate::pipeline::invalidation_epoch(),
            stale_hashes,
        );
        put64(&mut ctx, l.draw.draw_program, new_prog_ptr);
        put64(&mut ctx, l.draw.pipeline, stale_pso_ptr);
        assert!(!try_native_draw_state(ctx.as_mut_ptr() as u64, 0));
        assert_eq!(
            lookup_program_shader_hashes(new_prog_ptr),
            None,
            "try_native_draw_state must never poison ProgramHashCache with pre-orig PSO"
        );
        // Zero compute PSO fails closed before invoking hooks or mutating `ctx.narrow.mask`.
        put64(&mut cmp_prog, l.objects.compute_pipeline, 0);
        put64(&mut ctx, l.narrow.mask, l.masks.table_change);
        *rec().lock().unwrap() = RecordedCalls::default();
        assert!(!try_native_compute_with(
            ctx.as_mut_ptr() as u64,
            true,
            mock_hooks,
            Some(mock_pre_bind),
            &local_counters,
        ));
        assert!(rec().lock().unwrap().psos.is_empty());
        assert_eq!(
            u64::from_le_bytes(ctx[l.narrow.mask..l.narrow.mask + 8].try_into().unwrap()),
            l.masks.table_change
        );

        // 8. Compute `pre_bind` callback registration + in-place mip-epoch update (`W18C-1`).
        register_compute_pre_bind_callbacks(0x1111_0000, 0x2222_0000);
        assert_eq!(compute_pre_bind_registered(), (true, true));
        register_compute_pre_bind_callbacks(0, 0);
        assert_eq!(compute_pre_bind_registered(), (false, false));

        let mip_view = 0xBEEF_CAFE_0000_4242_u64;
        let s_mip = bindless_slot_for_object(mip_view, BindlessHeapKind::Resource, 712_345, 0x7777_0000)
            .expect("assign mip-swap slot");
        assert_eq!(bindless_advance_mip_epoch(mip_view, s_mip.mip_epoch + 5), Some(712_345));
        let updated = persistent_bindless_table().lookup(mip_view).expect("slot preserved");
        assert_eq!(updated.slot_index, 712_345);
        assert_eq!(updated.generation, s_mip.generation);
        assert_eq!(updated.buffer_seq, s_mip.buffer_seq);
        assert_eq!(updated.mip_epoch, s_mip.mip_epoch + 5);
        let _ = bindless_release_immediate(mip_view);
    }

    #[test]
    fn native_progress_log_throttles_to_five_second_cadence() {
        let slot = AtomicU64::new(0);
        // First hit emits immediately (even if caller passes 0 ms).
        assert!(should_emit_throttled_log(&slot, 0, PROGRESS_LOG_INTERVAL_MS));
        // Rapid 65,536-call bursts inside the 5 s window are suppressed.
        assert!(!should_emit_throttled_log(&slot, 1, PROGRESS_LOG_INTERVAL_MS));
        assert!(!should_emit_throttled_log(&slot, 150, PROGRESS_LOG_INTERVAL_MS));
        assert!(!should_emit_throttled_log(&slot, 4_999, PROGRESS_LOG_INTERVAL_MS));
        assert!(!should_emit_throttled_log(&slot, 5_000, PROGRESS_LOG_INTERVAL_MS));
        // Next hit >= 5,000 ms after first emission (`1 + 5_000 = 5_001`) emits once.
        assert!(should_emit_throttled_log(&slot, 5_001, PROGRESS_LOG_INTERVAL_MS));
        assert!(!should_emit_throttled_log(&slot, 6_000, PROGRESS_LOG_INTERVAL_MS));
        assert!(!should_emit_throttled_log(&slot, 10_000, PROGRESS_LOG_INTERVAL_MS));
        assert!(should_emit_throttled_log(&slot, 10_001, PROGRESS_LOG_INTERVAL_MS));
    }

    #[test]
    fn direct_sm66_native_gate_prevents_half_bypass_and_activates_when_paired() {
        // Default state (`shader_direct_sm66=false`, `indirection=true`) MUST fail closed
        // with `NATIVE_GATE_OFF` even on SM 6.6 GPUs with `FlushMode::Native` + `user_data_dense`.
        assert!(!direct_sm66_native_predicate(true, true, true, false, true, true));
        assert!(!direct_sm66_native_predicate(true, true, true, false, false, true));
        assert!(!direct_sm66_native_predicate(true, true, true, true, true, true));
        assert!(!direct_sm66_native_predicate(true, true, false, true, false, true));
        assert!(!direct_sm66_native_predicate(true, false, true, true, false, true));
        assert!(!direct_sm66_native_predicate(false, true, true, true, false, true));
        assert!(!direct_sm66_native_predicate(true, true, true, true, false, false));

        assert_eq!(
            eval_direct_sm66_native_gate(true, true, true, false, true, Some(true)),
            NATIVE_GATE_OFF
        );
        assert_eq!(
            eval_direct_sm66_native_gate(true, true, true, true, true, Some(true)),
            NATIVE_GATE_OFF
        );
        // When all static gates are armed before `D3D12CreateDevice`, stay `UNINIT` (never latch OFF).
        assert_eq!(
            eval_direct_sm66_native_gate(true, true, true, true, false, None),
            NATIVE_GATE_UNINIT
        );
        assert_eq!(
            eval_direct_sm66_native_gate(true, true, true, true, false, Some(false)),
            NATIVE_GATE_OFF
        );
        // Full paired SM 6.6 activation (`DIRECT_SM66=1`, `INDIRECTION=0`, `DENSE=1`, SM 6.6).
        assert!(direct_sm66_native_predicate(true, true, true, true, false, true));
        assert_eq!(
            eval_direct_sm66_native_gate(true, true, true, true, false, Some(true)),
            NATIVE_GATE_ON
        );
        assert!(!eval_native_bypass_active(true, true, 10));
        assert!(!eval_native_bypass_active(true, false, 0));
        assert!(eval_native_bypass_active(true, false, 1));

        // Cross-check `BNT-061` lockstep between `grc_flush` and `descriptor::indirection`:
        // (a) `LARP_VERIFY_FLUSH=1` + `LARP_INDIRECTION_TABLE=0` + `LARP_DIRECT_SM66_BINDLESS=1`
        // keeps `indirection_enabled = true` and `NATIVE_GATE_OFF` (zero half-bypass).
        let verify_act = resolve_step_b_activation(Some("1"), None, Some("1"), None, true);
        let verify_boot_native = matches!(verify_act.flush_mode, FlushMode::Native);
        assert!(!verify_boot_native);
        assert_eq!(
            crate::descriptor::indirection::eval_indirection_table_enabled(
                false,
                verify_boot_native,
                verify_act.direct_sm66_bindless,
                verify_act.user_data_dense,
                true,
                Some(true),
            ),
            Some(true)
        );
        assert_eq!(
            eval_direct_sm66_native_gate(
                verify_boot_native,
                verify_act.direct_sm66_bindless,
                verify_act.user_data_dense,
                true,
                false,
                Some(true),
            ),
            NATIVE_GATE_OFF
        );
        // (b) `FlushMode::Native` + all SM 6.6 flags + `sm66_capable=true` allows disabling
        // indirection AND enables `NATIVE_GATE_ON`.
        let native_act = resolve_step_b_activation(None, None, Some("1"), Some("1"), true);
        let native_boot_native = matches!(native_act.flush_mode, FlushMode::Native);
        assert!(native_boot_native);
        assert_eq!(
            crate::descriptor::indirection::eval_indirection_table_enabled(
                false,
                native_boot_native,
                native_act.direct_sm66_bindless,
                native_act.user_data_dense,
                true,
                Some(true),
            ),
            Some(false)
        );
        assert_eq!(
            eval_direct_sm66_native_gate(
                native_boot_native,
                native_act.direct_sm66_bindless,
                native_act.user_data_dense,
                true,
                false,
                Some(true),
            ),
            NATIVE_GATE_ON
        );
        // (c) `sm66_capable=false` forces `indirection_enabled = true` and `NATIVE_GATE_OFF`.
        assert_eq!(
            crate::descriptor::indirection::eval_indirection_table_enabled(
                false,
                native_boot_native,
                native_act.direct_sm66_bindless,
                native_act.user_data_dense,
                true,
                Some(false),
            ),
            Some(true)
        );
        assert_eq!(
            eval_direct_sm66_native_gate(
                native_boot_native,
                native_act.direct_sm66_bindless,
                native_act.user_data_dense,
                true,
                false,
                Some(false),
            ),
            NATIVE_GATE_OFF
        );

        // (d) Full `BNT-061` + `BNT-105` + `NS3-3.3` safety matrix over
        // `(sm66, indirection, shader_indirection, capped_heap, verify_mode)`.
        for sm66 in [false, true] {
            for indirection in [false, true] {
                for shader_indirection in [false, true] {
                    for capped_heap in [false, true] {
                        for verify_mode in [false, true] {
                            let flush_native = !verify_mode;
                            let native_ok = !capped_heap
                                && !shader_indirection
                                && direct_sm66_native_predicate(
                                    flush_native,
                                    true,
                                    true,
                                    true,
                                    indirection,
                                    sm66,
                                );
                            let native_gate = eval_direct_sm66_native_gate_for_heap(
                                flush_native,
                                true,
                                true,
                                true,
                                indirection,
                                Some(capped_heap),
                                Some(sm66),
                            );
                            let indirected_ok = capped_heap
                                && direct_sm66_indirected_predicate(
                                    flush_native,
                                    true,
                                    true,
                                    true,
                                    indirection,
                                    shader_indirection,
                                    sm66,
                                );
                            let indirected_gate = eval_direct_sm66_indirected_gate_for_heap(
                                flush_native,
                                true,
                                true,
                                true,
                                indirection,
                                shader_indirection,
                                Some(capped_heap),
                                Some(sm66),
                            );
                            if !sm66 || verify_mode {
                                assert!(
                                    !native_ok
                                        && !indirected_ok
                                        && native_gate == NATIVE_GATE_OFF
                                        && indirected_gate == NATIVE_GATE_OFF
                                );
                            } else if capped_heap {
                                // Capped heap (`BNT-105`, Option 1): un-indirected
                                // `native_grc_flush` (`phys == virt`) MUST stay OFF.
                                // Capped-indirected SM 6.6 enables ONLY when host AND
                                // shader `IndirectionTable` are both ON.
                                assert!(!native_ok && native_gate == NATIVE_GATE_OFF);
                                let want = indirection && shader_indirection;
                                assert_eq!(indirected_ok, want);
                                assert_eq!(
                                    indirected_gate,
                                    if want {
                                        NATIVE_GATE_ON
                                    } else {
                                        NATIVE_GATE_OFF
                                    }
                                );
                            } else {
                                // Uncapped wide heap: capped-indirected stays OFF;
                                // native bypass requires host+shader indirection OFF.
                                assert!(!indirected_ok && indirected_gate == NATIVE_GATE_OFF);
                                assert_eq!(native_ok, !indirection && !shader_indirection);
                                assert_eq!(
                                    native_gate,
                                    if !indirection {
                                        NATIVE_GATE_ON
                                    } else {
                                        NATIVE_GATE_OFF
                                    }
                                );
                            }
                        }
                    }
                }
            }
        }
        // Default (`LARP_DIRECT_SM66_BINDLESS=0` / `shader_direct=false`): both paths OFF.
        assert!(!direct_sm66_native_predicate(true, false, true, false, false, true));
        assert!(!direct_sm66_indirected_predicate(true, false, true, false, true, true, true));
        assert_eq!(
            eval_direct_sm66_indirected_gate_for_heap(true, false, true, false, true, true, Some(true), Some(true)),
            NATIVE_GATE_OFF
        );
        // Unknown heap cap or SM 6.6 capability stays `NATIVE_GATE_UNINIT`.
        assert_eq!(
            eval_direct_sm66_native_gate_for_heap(true, true, true, true, false, None, Some(true)),
            NATIVE_GATE_UNINIT
        );
        assert_eq!(
            eval_direct_sm66_indirected_gate_for_heap(true, true, true, true, true, true, None, Some(true)),
            NATIVE_GATE_UNINIT
        );
        assert_eq!(
            eval_direct_sm66_indirected_gate_for_heap(true, true, true, true, true, true, Some(true), None),
            NATIVE_GATE_UNINIT
        );
        // Mismatch (`LARP_INDIRECTION_TABLE=0` on capped heap) fails closed without waiting.
        assert_eq!(
            eval_direct_sm66_indirected_gate_for_heap(true, true, true, true, true, false, None, None),
            NATIVE_GATE_OFF
        );
        // `finalize_direct_sm66_native_gate` forbids latching `NATIVE_GATE_ON`
        // if effective runtime `indirection_table_enabled()` remained `true`.
        assert_eq!(finalize_direct_sm66_native_gate(NATIVE_GATE_ON, true), NATIVE_GATE_OFF);
        assert_eq!(finalize_direct_sm66_native_gate(NATIVE_GATE_ON, false), NATIVE_GATE_ON);
        assert_eq!(finalize_direct_sm66_native_gate(NATIVE_GATE_OFF, false), NATIVE_GATE_OFF);
        assert_eq!(finalize_direct_sm66_native_gate(NATIVE_GATE_UNINIT, true), NATIVE_GATE_UNINIT);
        // `S-08` persistent mirror tracking stays OFF only when native, verify,
        // and shader-side SM 6.6 emission are all OFF (default & clamped capped heap).
        assert!(!eval_persistent_bindless_tracking(false, false, false));
        assert!(eval_persistent_bindless_tracking(true, false, false));
        assert!(eval_persistent_bindless_tracking(false, true, false));
        assert!(eval_persistent_bindless_tracking(false, false, true));

        // Verify live default-env entry points do 0 manifest lookups and 0 hash churn.
        let mut fake_ctx = vec![0u8; 0x48000];
        let hits_before = GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed);
        let misses_before = GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed);
        assert!(!direct_sm66_native_enabled());
        assert!(!direct_sm66_indirected_enabled());
        assert!(!try_native_draw_bindings(fake_ctx.as_mut_ptr() as u64, 1));
        assert!(!try_native_compute_wide(fake_ctx.as_mut_ptr() as u64));
        assert!(!try_native_compute_narrow(fake_ctx.as_mut_ptr() as u64));
        observe_post_draw_state(fake_ctx.as_mut_ptr() as u64);
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed),
            hits_before
        );
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed),
            misses_before
        );
    }

    #[test]
    fn dirty_transient_table_bails_before_manifest_lookup_and_empty_roots_skip_scan() {
        let l = FlushLayout::retail_1_0_2_1();
        let mut ctx = vec![0u8; 0x48000];
        let mut draw_prog = vec![0u8; 0x160];
        let mut desc = [0u8; 16];
        desc[8] = 2; // non-empty transient table
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[1, 0xFF, 0xFF, 0xFF]);
        draw_prog[l.objects.draw_program.descriptions..l.objects.draw_program.descriptions + 8]
            .copy_from_slice(&(desc.as_ptr() as u64).to_le_bytes());

        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        put64(&mut ctx, l.draw.draw_program, draw_prog.as_ptr() as u64);
        put64(&mut ctx, l.draw.list, 0x0000_0100_0000_2000);
        put64(&mut ctx, l.draw.given_tables, 0);
        let noop_hooks = crate::list::DirectListHooks {
            vtable_std: 0,
            vtable_newer: 0,
            set_pipeline: 0,
            set_cmp_table: 0,
            set_gfx_table: 0,
            set_cmp_tables_batch: 0,
            set_gfx_tables_batch: 0,
            set_cmp_constants: 0,
            set_gfx_constants: 0,
            set_cmp_srv: 0,
            set_gfx_srv: 0,
            set_cmp_uav: 0,
            set_gfx_uav: 0,
            execute_indirect: 0,
            execute_indirect_gfx_va: 0,
            execute_indirect_gfx_buf: 0,
        };
        let counters = GrcFlushCounters::new();
        let hits_before = GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed);
        let misses_before = GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed);
        assert!(!try_native_draw_bindings_with(
            ctx.as_mut_ptr() as u64,
            l.masks.table_change,
            noop_hooks,
            &counters,
        ));
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_hits.load(Ordering::Relaxed),
            hits_before
        );
        assert_eq!(
            GLOBAL_COUNTERS.direct_manifest_misses.load(Ordering::Relaxed),
            misses_before
        );

        // All-empty roots (`0xFF_FF_FF_FF`) skip the table loop and succeed once manifest resolves.
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        let ps_hash = 0x7373_7373_0000_0009_u64;
        let _ = register_direct_manifest(
            ps_hash,
            larp_shader::emit::DirectBindingManifest {
                stage: larp_shader::native::HwStage::Ps,
                cbvs: Vec::new(),
                root_srvs: Vec::new(),
                views: Vec::new(),
                shared_from: None,
                bundle_raw: false,
                unordered: Vec::new(),
                unordered_shift_base: 0,
                sampler_runs: Vec::new(),
                raw_shifts: Vec::new(),
                dwords: 0,
            },
        );
        let mut hashes = ProgramShaderHashes::new();
        hashes.push(ps_hash);
        register_program_shader_hashes(draw_prog.as_ptr() as u64, hashes);
        assert!(try_native_draw_bindings_with(
            ctx.as_mut_ptr() as u64,
            l.masks.table_change,
            noop_hooks,
            &counters,
        ));
        assert_eq!(counters.grc_flush_native_draws.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn wl_a15_vrs_forwarding_respects_tier_and_shadow_verify_parity() {
        let l = FlushLayout::retail_1_0_2_1();
        let mut ctx = vec![0u8; 0x48000];
        let prog = vec![0u8; 0x140];
        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Back `fake_list` with readable non-larp memory (vtable=0) so live
        // `forward_shading_rate_from_ctx` safely probes `is_direct_larp_list`
        // even when a real D3D12 GPU host initializes inside the test binary.
        let fake_list_storage = [0usize; 4];
        let fake_list = fake_list_storage.as_ptr() as u64;
        put64(&mut ctx, l.draw.draw_program, prog.as_ptr() as u64);
        put64(&mut ctx, l.draw.list, fake_list);

        // 4x4 base rate, combiner0 = OVERRIDE (1), combiner1 = MAX (3).
        let packed_4x4 = (3u32 << 16) | (1u32 << 8) | 0xA;
        put32(&mut ctx, l.draw.shading_rate, packed_4x4);
        put32(&mut ctx, l.draw.shading_rate_applied, 0);

        let mut emitted = Vec::new();
        // Tier 0: strict no-op, leaves `shading_rate_applied` untouched.
        assert!(!forward_shading_rate_with(
            ctx.as_mut_ptr() as u64,
            0,
            false,
            |list, base, comb| {
                emitted.push((list, base, comb));
                true
            },
        ));
        assert!(emitted.is_empty());
        assert_eq!(
            u32::from_le_bytes(ctx[l.draw.shading_rate_applied..l.draw.shading_rate_applied + 4].try_into().unwrap()),
            0
        );

        // Tier 1 without additional rates: clamps 4x4 -> 2x2 (0x5), drops combiners.
        assert!(forward_shading_rate_with(
            ctx.as_mut_ptr() as u64,
            1,
            false,
            |list, base, comb| {
                emitted.push((list, base, comb));
                true
            },
        ));
        assert_eq!(emitted, vec![(fake_list, 0x5, None)]);
        assert_eq!(
            u32::from_le_bytes(ctx[l.draw.shading_rate_applied..l.draw.shading_rate_applied + 4].try_into().unwrap()),
            packed_4x4
        );

        // Repeat with unchanged rate or upper padding byte only -> no-op.
        put32(&mut ctx, l.draw.shading_rate, packed_4x4 | 0xFF00_0000);
        assert!(!forward_shading_rate_with(
            ctx.as_mut_ptr() as u64,
            2,
            true,
            |list, base, comb| {
                emitted.push((list, base, comb));
                true
            },
        ));
        assert_eq!(emitted.len(), 1);

        // Tier 2 with additional rates: forwards full 4x4 + [OVERRIDE, MAX].
        put32(&mut ctx, l.draw.shading_rate_applied, 0);
        put32(&mut ctx, l.draw.shading_rate, packed_4x4);
        assert!(forward_shading_rate_with(
            ctx.as_mut_ptr() as u64,
            2,
            true,
            |list, base, comb| {
                emitted.push((list, base, comb));
                true
            },
        ));
        assert_eq!(emitted[1], (fake_list, 0xA, Some([1, 3])));

        // Without initialized host (unit-test env), live wrapper returns false with 0 errors.
        put32(&mut ctx, l.draw.shading_rate_applied, 0);
        assert!(!forward_shading_rate_from_ctx(ctx.as_mut_ptr() as u64));

        // Shadow verify parity (`LARP_VERIFY_FLUSH=1`): both decoder and post-call capture agree.
        let guard = unsafe { FlushShadowGuard::begin_draw_state(ctx.as_mut_ptr() as u64) }
            .expect("shadow guard initialized");
        put32(&mut ctx, l.draw.shading_rate_applied, packed_4x4);
        let local_counters = GrcFlushCounters::new();
        assert!(guard.finish_and_verify_with(0, &local_counters).is_ok());
        assert_eq!(local_counters.flush_verify_gfx_checked.load(Ordering::Relaxed), 1);
        assert_eq!(local_counters.flush_verify_mismatches.load(Ordering::Relaxed), 0);
        let _ = prog.len();
    }

    #[test]
    fn bnt105_eager_sm66_write_mirror_defers_on_indirection_heap() {
        // Default OFF -> always lazy.
        assert!(!eval_eager_sm66_write_mirror(false, false, false));
        assert!(!eval_eager_sm66_write_mirror(false, false, true));
        // Capped-heap `IndirectionTable` SM 6.6 -> MUST defer `By::Write` buffers
        // to `By::Draw` (`direct_tables` / `table_lists`) so physical heap never saturates.
        assert!(!eval_eager_sm66_write_mirror(false, true, true));
        // Uncapped 1:1 SM 6.6 (no `IndirectionTable`) -> stays eager.
        assert!(eval_eager_sm66_write_mirror(false, true, false));
        assert!(eval_eager_sm66_write_mirror(true, true, false));
        assert!(eval_eager_sm66_write_mirror(true, false, false));
    }

    #[test]
    fn bnt105_mirror_persistent_tables_skips_on_indirection_heap() {
        // Default OFF -> skip persistent table mirroring (`false`).
        assert!(!eval_mirror_persistent_tables(false, false, false, false));
        assert!(!eval_mirror_persistent_tables(false, false, false, true));
        // Capped-heap `IndirectionTable` SM 6.6 -> MUST skip persistent table mirroring
        // at `By::Write` so world-entry table copies never saturate the 770k physical heap.
        assert!(!eval_mirror_persistent_tables(false, false, true, true));
        // Uncapped 1:1 SM 6.6, native flush, or `LARP_VERIFY_FLUSH=1` -> stays eager.
        assert!(eval_mirror_persistent_tables(false, false, true, false));
        assert!(eval_mirror_persistent_tables(true, false, true, false));
        assert!(eval_mirror_persistent_tables(true, false, false, true));
        assert!(eval_mirror_persistent_tables(false, true, false, true));
    }
}
