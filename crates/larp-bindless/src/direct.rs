//! Pure-Rust SM 6.6 direct bindless planning & resolution over
//! `larp_shader::emit::DirectBindingManifest` (`FN2-GFX.3` Step B <-> `FN2-SHD.4`).
//!
//! Zero `windows` / D3D12 COM dependencies and zero `larp-shader` dependency so
//! `larp-bindless` stays fast to compile and unit-test headlessly.

use larp_rendergraph::trace::{IrCmd, IrStream};

use crate::flush::{FlushMode, parse_env_falsy, resolve_flush_mode_for_sm66};
use crate::slots::{
    BorrowTracker, SHIFT_FLAG_RT_STRUCTURE, ShardedPersistentBindlessTable, ViewRecordTag,
};

/// Base shader register (`b128..` / `t128..`) used by `larp-shader`'s promoted
/// direct root CBVs and root SRVs (`FN2-SHD.4`).
const SLOT_DIRECT_BASE: u8 = 128;
/// Maximum promoted direct slots in `GlobalGfx` dense pixel root signature (`8..15`).
const GLOBAL_GFX_PS_DIRECT_SLOTS: u8 = 7;
/// First root parameter index for promoted PS direct CBVs/SRVs in `GlobalGfx`.
const GLOBAL_GFX_PS_DIRECT_BASE_PARAM: u16 = 8;
/// Maximum promoted direct slots in `GlobalCompute` root signature (`15..21`).
const GLOBAL_CS_DIRECT_SLOTS: u8 = 6;
/// First root parameter index for promoted CS direct CBVs/SRVs in `GlobalCompute`.
const GLOBAL_CS_DIRECT_BASE_PARAM: u16 = 15;

/// Namespace bases encoded into `IrCmd::BindRootTable::root_param` by
/// [`emit_direct_bindings_to_pod_stream`] so SRV, UAV, and sampler SM 6.6 heap
/// indices stay lossless and disjoint.
const DIRECT_IR_PARAM_UAV_BASE: u16 = 0x1000;
const DIRECT_IR_PARAM_SAMPLER_BASE: u16 = 0x2000;

/// Pure env + SM 6.6 capability parser for `LARP_DIRECT_SM66_BINDLESS`
/// (`NS3-3.3` Step B: default-ON on SM 6.6 capable GPUs; `0`/`off`/`false`/`no`
/// acts as the 1-release burn-in kill-switch; `!sm66_capable` fails closed OFF).
#[inline]
pub fn resolve_direct_sm66_enabled_for_sm66(raw: Option<&str>, sm66_capable: bool) -> bool {
    sm66_capable && !parse_env_falsy(raw)
}

/// Pure env parser for `LARP_DIRECT_SM66_BINDLESS` assuming an SM 6.6 capable GPU
/// (Step B default-ON; `0`/`off`/`false`/`no` disables).
#[inline]
pub fn resolve_direct_sm66_enabled(raw: Option<&str>) -> bool {
    resolve_direct_sm66_enabled_for_sm66(raw, true)
}

/// Pure env + SM 6.6 capability parser for `LARP_USER_DATA_DENSE`
/// (`NS3-3.3` Step B paired default-ON on SM 6.6 capable GPUs; `0`/`off`/`false`/`no`
/// acts as the 1-release burn-in kill-switch; `!sm66_capable` fails closed OFF).
#[inline]
pub fn resolve_user_data_dense_for_sm66(raw: Option<&str>, sm66_capable: bool) -> bool {
    sm66_capable && !parse_env_falsy(raw)
}

/// Resolved Step B paired activation state across `LARP_VERIFY_FLUSH`,
/// `LARP_NATIVE_GRC_FLUSH`, `LARP_DIRECT_SM66_BINDLESS`, `LARP_USER_DATA_DENSE`,
/// and hardware SM 6.6 capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepBActivation {
    pub flush_mode: FlushMode,
    pub sm66_capable: bool,
    pub native_flush: bool,
    pub direct_sm66_bindless: bool,
    pub user_data_dense: bool,
    /// `true` iff all 3 Step B gates are active on an SM 6.6 capable GPU and
    /// `LARP_VERIFY_FLUSH` is not forcing shadow-verification mode.
    pub paired_active: bool,
}

/// Evaluates the full `NS3-3.3` Step B paired activation chain:
/// - `LARP_VERIFY_FLUSH=1` always forces `FlushMode::Verify` (`paired_active = false`).
/// - `!sm66_capable` fails closed (`FlushMode::Off`, all gates `false`).
/// - Any explicit `=0`/`off`/`false`/`no` kill-switch on `LARP_NATIVE_GRC_FLUSH`,
///   `LARP_DIRECT_SM66_BINDLESS`, or `LARP_USER_DATA_DENSE` disables `paired_active`.
///   When `LARP_NATIVE_GRC_FLUSH` is unset (default), killing `LARP_DIRECT_SM66_BINDLESS=0`
///   or `LARP_USER_DATA_DENSE=0` also keeps `flush_mode = FlushMode::Off` so Wave B
///   `A-B-A-B` baselines stay cleanly bypass-free (explicit `LARP_NATIVE_GRC_FLUSH=1`
///   still arms `FlushMode::Native` for isolated relay testing).
pub fn resolve_step_b_activation(
    verify_env: Option<&str>,
    native_env: Option<&str>,
    direct_sm66_env: Option<&str>,
    user_data_dense_env: Option<&str>,
    sm66_capable: bool,
) -> StepBActivation {
    let base_mode = resolve_flush_mode_for_sm66(verify_env, native_env, sm66_capable);
    let direct_sm66_bindless = resolve_direct_sm66_enabled_for_sm66(direct_sm66_env, sm66_capable);
    let user_data_dense = resolve_user_data_dense_for_sm66(user_data_dense_env, sm66_capable);
    let explicit_native_on = native_env.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    });
    let flush_mode = match base_mode {
        FlushMode::Verify => FlushMode::Verify,
        FlushMode::Off => FlushMode::Off,
        FlushMode::Native => {
            if explicit_native_on || (direct_sm66_bindless && user_data_dense) {
                FlushMode::Native
            } else {
                FlushMode::Off
            }
        }
    };
    let native_flush = flush_mode == FlushMode::Native;
    let paired_active = native_flush && direct_sm66_bindless && user_data_dense;
    StepBActivation {
        flush_mode,
        sm66_capable,
        native_flush,
        direct_sm66_bindless,
        user_data_dense,
        paired_active,
    }
}

/// Hardware shader stage corresponding to `larp_shader::native::HwStage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DirectStage {
    Ls = 0,
    Hs = 1,
    Es = 2,
    Gs = 3,
    Vs = 4,
    Ps = 5,
    Ms = 6,
    Cs = 7,
}

/// Pure-Rust mirror of `larp_shader::emit::DirectBindingManifest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectManifestPlan {
    pub stage: DirectStage,
    /// Promoted root CBVs: `((table_param, entry), root_cbv_slot)`.
    pub cbvs: Vec<((u8, u32), u8)>,
    /// Promoted root SRVs: `((table_param, entry), root_srv_slot, max_bytes)`.
    pub root_srvs: Vec<((u8, u32), u8, u32)>,
    /// Raw table SRVs, individual table views, and bundled views:
    /// `((table_param, entry), reg, shape, props1)`.
    pub views: Vec<((u8, u32), u8, u32, u32)>,
    /// First register sharing the 1-DWORD SRV bundle (`Some(0)` when `bundle_raw`).
    pub shared_from: Option<u8>,
    /// True when `raw_tables` and `bundled` share one contiguous 1-DWORD SRV table.
    pub bundle_raw: bool,
    /// Table UAV views: `((table_param, entry), reg, shape_with_uav_bit, props1)`.
    pub unordered: Vec<((u8, u32), u8, u32, u32)>,
    /// Number of raw table SRVs occupying lower raw shift slots before raw UAVs.
    pub unordered_shift_base: u8,
    /// Contiguous sampler heap runs: `(base_register, first_heap_sampler, count)`.
    pub sampler_runs: Vec<(u8, u32, u8)>,
    /// Sorted two-bit `USER_RAW_SHIFTS` index per raw view `((table_param, entry), index)`.
    pub raw_shifts: Vec<((u8, u32), u8)>,
    /// Total root-signature DWORDs consumed by the source plan.
    pub dwords: u32,
}

impl DirectManifestPlan {
    /// Two-bit index inside `USER_RAW_SHIFTS` for raw view `(table_param, entry)`.
    #[inline]
    pub fn raw_shift_index(&self, table_param: u8, entry: u32) -> Option<u8> {
        let key = (table_param, entry);
        self.raw_shifts
            .binary_search_by_key(&key, |&(p, _)| p)
            .ok()
            .map(|i| self.raw_shifts[i].1)
    }

    /// True when no bindings were promoted or tabulated for this stage.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cbvs.is_empty()
            && self.root_srvs.is_empty()
            && self.views.is_empty()
            && self.unordered.is_empty()
            && self.sampler_runs.is_empty()
    }
}

/// Maps a promoted `SLOT_DIRECT_BASE + k` register onto its `GlobalGfx` /
/// `GlobalCompute` root parameter index (matching `pipeline/host.rs:6181-6272`).
#[inline]
pub const fn direct_root_param(stage: DirectStage, slot: u8) -> Option<u16> {
    if slot < SLOT_DIRECT_BASE {
        return None;
    }
    let idx = slot - SLOT_DIRECT_BASE;
    match stage {
        DirectStage::Cs if idx < GLOBAL_CS_DIRECT_SLOTS => {
            Some(GLOBAL_CS_DIRECT_BASE_PARAM + idx as u16)
        }
        DirectStage::Ps if idx < GLOBAL_GFX_PS_DIRECT_SLOTS => {
            Some(GLOBAL_GFX_PS_DIRECT_BASE_PARAM + idx as u16)
        }
        _ => None,
    }
}

/// Host-supplied RAGE table entry source resolved against [`DirectManifestPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TableEntrySource {
    pub table_param: u8,
    pub entry: u32,
    pub view_key: u64,
    pub object_addr: u64,
    /// Non-zero checks the live 16-bit generation tag (`CoinTosser` invariant A).
    pub expected_gen: u16,
    /// GPU virtual address for promoted root CBVs and root SRVs.
    pub gpu_va: u64,
    /// Index `0..5` selecting a dedicated empty-AS fallback (`CoinTosser` invariant D).
    pub rt_shape_index: usize,
    pub is_rt_structure: bool,
    pub is_uav: bool,
    pub is_sampler: bool,
    /// Optional `(lender_place, words_hash)` enabling 120-frame borrow reuse (`CoinTosser` invariant C).
    pub borrow_lender: Option<(u32, u64)>,
    /// Borrower's place index when `borrow_lender` is `Some`.
    pub borrower_place: u32,
}

/// Fail-closed reason forcing fallback to the standard descriptor-table path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectFallbackReason {
    Disabled,
    ManifestMissing,
    EmptyManifest,
    UnmappableRootSlot { slot: u8 },
    MissingCbv { table_param: u8, entry: u32 },
    MissingRootSrv { table_param: u8, entry: u32 },
    StaleGeneration { table_param: u8, entry: u32 },
    MissingUavSlot { table_param: u8, entry: u32 },
}

/// Resolved SM 6.6 direct binding packet for one draw or dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DirectResolvedBinding {
    /// `(root_param, gpu_va)` for promoted root CBVs.
    pub root_cbvs: Vec<(u16, u64)>,
    /// `(root_param, gpu_va)` for promoted root SRVs.
    pub root_srvs: Vec<(u16, u64)>,
    /// `(shader_reg, heap_slot, used_null_rt_fallback)` for `ResourceDescriptorHeap` SRVs.
    pub srv_heap_slots: Vec<(u8, u32, bool)>,
    /// `(shader_reg, heap_slot)` for `ResourceDescriptorHeap` UAVs.
    pub uav_heap_slots: Vec<(u8, u32)>,
    /// `(base_reg, first_heap_sampler, count)` for `SamplerDescriptorHeap` runs.
    pub sampler_runs: Vec<(u8, u32, u8)>,
    /// Forwarded `USER_RAW_SHIFTS` mapping for raw buffer views.
    pub raw_shifts: Vec<((u8, u32), u8)>,
}

/// Stage 0 delta counters produced by one [`resolve_direct_manifest_bindings`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirectBindingCounts {
    pub cbvs_bound: u64,
    pub srvs_bound: u64,
    pub uavs_bound: u64,
    pub samplers_bound: u64,
    pub borrow_hits: u64,
    pub null_rt_fallbacks: u64,
}

#[inline]
fn find_entry(entries: &[TableEntrySource], table_param: u8, entry: u32) -> Option<&TableEntrySource> {
    entries
        .iter()
        .find(|e| e.table_param == table_param && e.entry == entry)
}

#[inline]
fn find_sampler_entry(entries: &[TableEntrySource], first_heap_sampler: u32) -> Option<&TableEntrySource> {
    entries
        .iter()
        .find(|e| e.is_sampler && e.entry == first_heap_sampler)
}

/// Resolves `manifest` entries directly into root CBV/SRV GPU VAs and SM 6.6
/// `ResourceDescriptorHeap` / `SamplerDescriptorHeap` indices while enforcing
/// all 4 `CoinTosser` bindless lifetime invariants:
/// - Invariant A: 16-bit generation check on objects and slots.
/// - Invariant B: 6-frame quarantine enforced by `table`.
/// - Invariant C: 120-frame borrow cooldown enforced via `borrows`.
/// - Invariant D: 5 dedicated null RT structure fallback slots for missing/zero-addr SRVs.
///
/// Fails closed (`Err(...)`) whenever a manifest is empty, a promoted root slot
/// is unmappable, or a required root CBV/SRV/UAV is missing or stale.
pub fn resolve_direct_manifest_bindings(
    manifest: &DirectManifestPlan,
    entries: &[TableEntrySource],
    table: &ShardedPersistentBindlessTable,
    borrows: Option<&BorrowTracker>,
) -> Result<(DirectResolvedBinding, DirectBindingCounts), DirectFallbackReason> {
    if manifest.is_empty() {
        return Err(DirectFallbackReason::EmptyManifest);
    }

    let mut out = DirectResolvedBinding {
        root_cbvs: Vec::with_capacity(manifest.cbvs.len()),
        root_srvs: Vec::with_capacity(manifest.root_srvs.len()),
        srv_heap_slots: Vec::with_capacity(manifest.views.len()),
        uav_heap_slots: Vec::with_capacity(manifest.unordered.len()),
        sampler_runs: Vec::with_capacity(manifest.sampler_runs.len()),
        raw_shifts: manifest.raw_shifts.clone(),
    };
    let mut counts = DirectBindingCounts::default();

    // 1. Promoted root CBVs (`gpu_va` bound straight to GlobalGfx/GlobalCompute root param).
    for &((table_param, entry), slot) in &manifest.cbvs {
        let root_param = direct_root_param(manifest.stage, slot)
            .ok_or(DirectFallbackReason::UnmappableRootSlot { slot })?;
        let src = find_entry(entries, table_param, entry)
            .ok_or(DirectFallbackReason::MissingCbv { table_param, entry })?;
        if src.gpu_va == 0 {
            return Err(DirectFallbackReason::MissingCbv { table_param, entry });
        }
        if src.expected_gen != 0
            && src.object_addr != 0
            && !table.is_record_live(ViewRecordTag::new(src.object_addr, src.expected_gen))
        {
            return Err(DirectFallbackReason::StaleGeneration { table_param, entry });
        }
        out.root_cbvs.push((root_param, src.gpu_va));
        counts.cbvs_bound += 1;
    }

    // 2. Promoted root SRVs (`gpu_va` bound straight to GlobalGfx/GlobalCompute root param).
    for &((table_param, entry), slot, _max_bytes) in &manifest.root_srvs {
        let root_param = direct_root_param(manifest.stage, slot)
            .ok_or(DirectFallbackReason::UnmappableRootSlot { slot })?;
        let src = find_entry(entries, table_param, entry)
            .ok_or(DirectFallbackReason::MissingRootSrv { table_param, entry })?;
        if src.gpu_va == 0 {
            return Err(DirectFallbackReason::MissingRootSrv { table_param, entry });
        }
        if src.expected_gen != 0
            && src.object_addr != 0
            && !table.is_record_live(ViewRecordTag::new(src.object_addr, src.expected_gen))
        {
            return Err(DirectFallbackReason::StaleGeneration { table_param, entry });
        }
        out.root_srvs.push((root_param, src.gpu_va));
        counts.srvs_bound += 1;
    }

    // 3. Table SRVs -> SM 6.6 `ResourceDescriptorHeap` indices (or 5 null RT fallback slots).
    for &((table_param, entry), reg, shape, _props1) in &manifest.views {
        let rt_bit = (shape & SHIFT_FLAG_RT_STRUCTURE) != 0;
        let Some(src) = find_entry(entries, table_param, entry) else {
            let fallback = table.null_rt_slots().slot_for_shape(entry as usize % 5);
            out.srv_heap_slots.push((reg, fallback, true));
            counts.srvs_bound += 1;
            counts.null_rt_fallbacks += 1;
            continue;
        };

        // Invariant C: honor 120-frame scratch-slot borrow cooldown when provided.
        if let (Some(bt), Some((lender_place, words_hash))) = (borrows, src.borrow_lender)
            && bt.try_borrow(src.borrower_place, lender_place, words_hash).is_some()
        {
            counts.borrow_hits += 1;
            let borrowed_slot = bt.of(src.borrower_place);
            out.srv_heap_slots.push((reg, borrowed_slot, false));
            counts.srvs_bound += 1;
            continue;
        }

        let is_rt = src.is_rt_structure || rt_bit;
        if is_rt || src.expected_gen != 0 || src.view_key == 0 || src.object_addr == 0 {
            let (slot, used_fb) = table.resolve_or_null_rt(
                src.view_key,
                src.expected_gen,
                src.object_addr,
                src.rt_shape_index,
            );
            out.srv_heap_slots.push((reg, slot, used_fb));
            if used_fb {
                counts.null_rt_fallbacks += 1;
            }
        } else if let Some(slot) = table.lookup_slot(src.view_key) {
            out.srv_heap_slots.push((reg, slot, false));
        } else {
            let (slot, used_fb) = table.resolve_or_null_rt(
                src.view_key,
                src.expected_gen,
                src.object_addr,
                src.rt_shape_index,
            );
            out.srv_heap_slots.push((reg, slot, used_fb));
            if used_fb {
                counts.null_rt_fallbacks += 1;
            }
        }
        counts.srvs_bound += 1;
    }

    // 4. Table UAVs -> SM 6.6 `ResourceDescriptorHeap` indices (fail closed on missing/stale).
    for &((table_param, entry), reg, _shape, _props1) in &manifest.unordered {
        let src = find_entry(entries, table_param, entry)
            .ok_or(DirectFallbackReason::MissingUavSlot { table_param, entry })?;
        if src.expected_gen != 0
            && src.object_addr != 0
            && !table.is_record_live(ViewRecordTag::new(src.object_addr, src.expected_gen))
        {
            return Err(DirectFallbackReason::StaleGeneration { table_param, entry });
        }
        let slot = table
            .lookup_slot_checked(src.view_key, src.expected_gen)
            .ok_or(DirectFallbackReason::MissingUavSlot { table_param, entry })?;
        out.uav_heap_slots.push((reg, slot));
        counts.uavs_bound += 1;
    }

    // 5. Sampler runs -> SM 6.6 `SamplerDescriptorHeap` indices.
    for &(base_reg, first_heap_sampler, count) in &manifest.sampler_runs {
        let resolved_first = find_sampler_entry(entries, first_heap_sampler)
            .and_then(|src| table.lookup_slot_checked(src.view_key, src.expected_gen))
            .unwrap_or(first_heap_sampler);
        out.sampler_runs.push((base_reg, resolved_first, count));
        counts.samplers_bound += u64::from(count);
    }

    Ok((out, counts))
}

/// Emits a [`DirectResolvedBinding`] into `stream` as canonical POD IR commands:
/// - Root CBVs -> `IrCmd::BindRootCbv`
/// - Root SRVs -> `IrCmd::BindRootSrv`
/// - Direct SRV heap indices -> `IrCmd::BindRootTable { root_param: reg, .. }`
/// - Direct UAV heap indices -> `IrCmd::BindRootTable { root_param: DIRECT_IR_PARAM_UAV_BASE | reg, .. }`
/// - Sampler runs -> `IrCmd::BindRootTable { root_param: DIRECT_IR_PARAM_SAMPLER_BASE | base_reg, .. }`
pub fn emit_direct_bindings_to_pod_stream(
    resolved: &DirectResolvedBinding,
    compute: bool,
    stream: &mut IrStream,
) -> u64 {
    let mut emitted = 0u64;
    for &(root_param, gpu_va) in &resolved.root_cbvs {
        stream.push(&IrCmd::BindRootCbv {
            compute,
            root_param,
            gpu_va,
        });
        emitted += 1;
    }
    for &(root_param, gpu_va) in &resolved.root_srvs {
        stream.push(&IrCmd::BindRootSrv {
            compute,
            root_param,
            gpu_va,
        });
        emitted += 1;
    }
    for &(reg, slot, _fallback) in &resolved.srv_heap_slots {
        stream.push(&IrCmd::BindRootTable {
            compute,
            root_param: u16::from(reg),
            gpu_handle: u64::from(slot),
        });
        emitted += 1;
    }
    for &(reg, slot) in &resolved.uav_heap_slots {
        stream.push(&IrCmd::BindRootTable {
            compute,
            root_param: DIRECT_IR_PARAM_UAV_BASE | u16::from(reg),
            gpu_handle: u64::from(slot),
        });
        emitted += 1;
    }
    for &(base_reg, first_heap_sampler, _count) in &resolved.sampler_runs {
        stream.push(&IrCmd::BindRootTable {
            compute,
            root_param: DIRECT_IR_PARAM_SAMPLER_BASE | u16::from(base_reg),
            gpu_handle: u64::from(first_heap_sampler),
        });
        emitted += 1;
    }
    emitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slots::{BindlessHeapKind, DEFAULT_NULL_RT_FALLBACK_SLOTS, hash_descriptor_words};

    fn sample_manifest() -> DirectManifestPlan {
        DirectManifestPlan {
            stage: DirectStage::Ps,
            cbvs: vec![((0, 1), SLOT_DIRECT_BASE)],
            root_srvs: vec![((0, 2), SLOT_DIRECT_BASE + 1, 256)],
            views: vec![
                ((1, 0), 4, 2, 0),
                ((1, 1), 5, SHIFT_FLAG_RT_STRUCTURE, 0),
                ((1, 2), 6, 2, 0),
            ],
            shared_from: Some(0),
            bundle_raw: true,
            unordered: vec![((2, 0), 3, 0x100b, 0)],
            unordered_shift_base: 1,
            sampler_runs: vec![(0, 12, 4)],
            raw_shifts: vec![((0, 2), 0)],
            dwords: 14,
        }
    }

    #[test]
    fn direct_root_param_matches_global_gfx_and_cs_layouts() {
        assert_eq!(direct_root_param(DirectStage::Ps, SLOT_DIRECT_BASE), Some(8));
        assert_eq!(direct_root_param(DirectStage::Ps, SLOT_DIRECT_BASE + 6), Some(14));
        assert_eq!(direct_root_param(DirectStage::Ps, SLOT_DIRECT_BASE + 7), None);
        assert_eq!(direct_root_param(DirectStage::Cs, SLOT_DIRECT_BASE), Some(15));
        assert_eq!(direct_root_param(DirectStage::Cs, SLOT_DIRECT_BASE + 5), Some(20));
        assert_eq!(direct_root_param(DirectStage::Cs, SLOT_DIRECT_BASE + 6), None);
        assert_eq!(direct_root_param(DirectStage::Vs, SLOT_DIRECT_BASE), None);
        assert_eq!(direct_root_param(DirectStage::Ps, 10), None);
    }

    #[test]
    fn resolve_direct_bindings_honors_all_four_invariants_and_emits_pod_ir() {
        assert!(resolve_direct_sm66_enabled(None));
        assert!(!resolve_direct_sm66_enabled(Some("0")));
        assert!(!resolve_direct_sm66_enabled(Some("off")));
        assert!(resolve_direct_sm66_enabled(Some("1")));
        assert!(!resolve_direct_sm66_enabled_for_sm66(None, false));
        assert!(!resolve_direct_sm66_enabled_for_sm66(Some("1"), false));
        assert!(resolve_user_data_dense_for_sm66(None, true));
        assert!(!resolve_user_data_dense_for_sm66(Some("0"), true));
        assert!(!resolve_user_data_dense_for_sm66(Some("1"), false));

        // Paired Step B default-ON on SM 6.6 capable GPUs.
        let def_sm66 = resolve_step_b_activation(None, None, None, None, true);
        assert_eq!(def_sm66.flush_mode, FlushMode::Native);
        assert!(def_sm66.paired_active);
        assert!(def_sm66.native_flush && def_sm66.direct_sm66_bindless && def_sm66.user_data_dense);

        // Fail-closed auto-OFF when `!sm66`.
        let no_sm66 = resolve_step_b_activation(None, Some("1"), Some("1"), Some("1"), false);
        assert_eq!(no_sm66.flush_mode, FlushMode::Off);
        assert!(!no_sm66.paired_active);
        assert!(!no_sm66.native_flush && !no_sm66.direct_sm66_bindless && !no_sm66.user_data_dense);

        // Each 1-release burn-in `=0` kill-switch cleanly disables Step B.
        let kill_native = resolve_step_b_activation(None, Some("0"), None, None, true);
        assert_eq!(kill_native.flush_mode, FlushMode::Off);
        assert!(!kill_native.paired_active);
        let kill_direct = resolve_step_b_activation(None, None, Some("0"), None, true);
        assert_eq!(kill_direct.flush_mode, FlushMode::Off);
        assert!(!kill_direct.paired_active);
        let kill_dense = resolve_step_b_activation(None, None, None, Some("0"), true);
        assert_eq!(kill_dense.flush_mode, FlushMode::Off);
        assert!(!kill_dense.paired_active);

        // Explicit `LARP_NATIVE_GRC_FLUSH=1` still arms relays even if a sibling switch is 0,
        // while keeping `paired_active == false`.
        let solo_native = resolve_step_b_activation(None, Some("1"), Some("0"), None, true);
        assert_eq!(solo_native.flush_mode, FlushMode::Native);
        assert!(!solo_native.paired_active);

        // `LARP_VERIFY_FLUSH=1` ALWAYS wins (even on `!sm66` or with native flags set).
        let verify_sm66 = resolve_step_b_activation(Some("1"), Some("1"), Some("1"), Some("1"), true);
        assert_eq!(verify_sm66.flush_mode, FlushMode::Verify);
        assert!(!verify_sm66.paired_active);
        let verify_legacy = resolve_step_b_activation(Some("1"), None, None, None, false);
        assert_eq!(verify_legacy.flush_mode, FlushMode::Verify);
        assert!(!verify_legacy.paired_active);

        let tbl = ShardedPersistentBindlessTable::new();
        let bt = BorrowTracker::new(64);
        let obj_cbv = 0x1000_0000_u64;
        let obj_srv = 0x2000_0000_u64;
        let obj_uav = 0x3000_0000_u64;

        let s_cbv = tbl
            .get_or_assign_for_object(0xA001, BindlessHeapKind::Resource, 200, obj_cbv, 1, 1)
            .unwrap();
        let s_srv = tbl
            .get_or_assign_for_object(0xA002, BindlessHeapKind::Resource, 201, obj_srv, 1, 1)
            .unwrap();
        let s_uav = tbl
            .get_or_assign_for_object(0xA003, BindlessHeapKind::Resource, 202, obj_uav, 1, 1)
            .unwrap();
        let s_smp = tbl
            .get_or_assign(0xB012, BindlessHeapKind::Sampler, 55, 1, 1)
            .unwrap();

        let words = hash_descriptor_words(&[11, 22, 33, 44]);
        assert!(bt.on_lender_written(10, words).is_empty());

        let entries = [
            TableEntrySource {
                table_param: 0,
                entry: 1,
                object_addr: obj_cbv,
                expected_gen: s_cbv.generation,
                gpu_va: 0x8000_0100,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 2,
                object_addr: obj_srv,
                expected_gen: s_srv.generation,
                gpu_va: 0x8000_0200,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 1,
                entry: 0,
                view_key: 0xA002,
                object_addr: obj_srv,
                expected_gen: s_srv.generation,
                ..Default::default()
            },
            // Zero-address RT structure -> must pick dedicated null RT fallback slot!
            TableEntrySource {
                table_param: 1,
                entry: 1,
                object_addr: 0,
                rt_shape_index: 2,
                is_rt_structure: true,
                ..Default::default()
            },
            // Eligible scratch-slot borrow (lender 10 unchanged since frame 0).
            TableEntrySource {
                table_param: 1,
                entry: 2,
                borrow_lender: Some((10, words)),
                borrower_place: 20,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 2,
                entry: 0,
                view_key: 0xA003,
                object_addr: obj_uav,
                expected_gen: s_uav.generation,
                is_uav: true,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 12,
                view_key: 0xB012,
                is_sampler: true,
                ..Default::default()
            },
        ];

        let manifest = sample_manifest();
        let (resolved, counts) =
            resolve_direct_manifest_bindings(&manifest, &entries, &tbl, Some(&bt)).unwrap();
        assert_eq!(resolved.root_cbvs, vec![(8, 0x8000_0100)]);
        assert_eq!(resolved.root_srvs, vec![(9, 0x8000_0200)]);
        assert_eq!(
            resolved.srv_heap_slots,
            vec![
                (4, 201, false),
                (5, DEFAULT_NULL_RT_FALLBACK_SLOTS[2], true),
                (6, 10, false),
            ]
        );
        assert_eq!(resolved.uav_heap_slots, vec![(3, 202)]);
        assert_eq!(resolved.sampler_runs, vec![(0, s_smp.slot_index, 4)]);
        assert_eq!(counts.cbvs_bound, 1);
        assert_eq!(counts.srvs_bound, 4);
        assert_eq!(counts.uavs_bound, 1);
        assert_eq!(counts.samplers_bound, 4);
        assert_eq!(counts.borrow_hits, 1);
        assert_eq!(counts.null_rt_fallbacks, 1);

        let mut stream = IrStream::new(0, 0, 1);
        let emitted = emit_direct_bindings_to_pod_stream(&resolved, false, &mut stream);
        assert_eq!(emitted, 7);
        let decoded = stream.decode_all().unwrap();
        assert_eq!(
            decoded[0],
            IrCmd::BindRootCbv {
                compute: false,
                root_param: 8,
                gpu_va: 0x8000_0100
            }
        );
        assert_eq!(
            decoded[1],
            IrCmd::BindRootSrv {
                compute: false,
                root_param: 9,
                gpu_va: 0x8000_0200
            }
        );
        assert_eq!(
            decoded[5],
            IrCmd::BindRootTable {
                compute: false,
                root_param: DIRECT_IR_PARAM_UAV_BASE | 3,
                gpu_handle: 202
            }
        );
        assert_eq!(
            decoded[6],
            IrCmd::BindRootTable {
                compute: false,
                root_param: DIRECT_IR_PARAM_SAMPLER_BASE,
                gpu_handle: 55
            }
        );

        // Stale UAV generation fails closed instead of aliasing onto another resource.
        let mut stale = entries;
        stale[5].expected_gen = s_uav.generation.wrapping_add(1);
        assert_eq!(
            resolve_direct_manifest_bindings(&manifest, &stale, &tbl, Some(&bt)),
            Err(DirectFallbackReason::StaleGeneration {
                table_param: 2,
                entry: 0
            })
        );
    }

    #[test]
    fn empty_and_unmappable_manifests_fail_closed() {
        let tbl = ShardedPersistentBindlessTable::new();
        let empty = DirectManifestPlan {
            stage: DirectStage::Ps,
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
        };
        assert_eq!(
            resolve_direct_manifest_bindings(&empty, &[], &tbl, None),
            Err(DirectFallbackReason::EmptyManifest)
        );
        let bad_slot = DirectManifestPlan {
            cbvs: vec![((0, 0), 250)],
            ..empty
        };
        assert_eq!(
            resolve_direct_manifest_bindings(&bad_slot, &[], &tbl, None),
            Err(DirectFallbackReason::UnmappableRootSlot { slot: 250 })
        );
    }
}
