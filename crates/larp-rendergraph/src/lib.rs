//! Pure-Rust pass-level RenderGraph DAG compiler & `NullGpuBackend` offline CI suite.
//!
//! Zero `windows` COM dependencies and zero `BTreeMap`/`BTreeSet` heap allocations —
//! compiles and verifies full 50–60 pass frame DAGs (Enhanced Barriers, `SYNC_SPLIT`
//! hoisting, cross-segment `BoundaryBridgePlan` synthesis, pass clustering, async
//! `COMPUTE` windows, transient resource interval aliasing, and full-overwrite clear
//! elision) in `<80 µs` steady-state (`<50 ms` cold offline CI).

pub mod alias;
pub mod arena;
pub mod async_compute;
pub mod barriers;
pub mod bridge;
pub mod cluster;
pub mod null_gpu;
pub mod trace;
pub mod types;

pub use alias::AliasPlanStats;
pub use arena::{BitSet, FlatIdMap, PassArena, ResourceArena};
pub use async_compute::{AsyncCostModel, AsyncPlanStats, is_proven_heavy_async_pass};
pub use barriers::{BarrierSolveStats, solve_barriers, split_pair_legal};
pub use bridge::{
    BridgeSolver, global_barrier_copy_common_safe, null_uav_to_global_barrier,
    solve_segment_bridges,
};
pub use cluster::{ClusterResult, cluster_passes, count_subchsw, passes_have_dependency};
pub use null_gpu::{HazardError, NullGpuBackend, ScheduleMetrics};
pub use trace::{TraceError, decode_trace, encode_trace};
pub use types::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleConfig {
    pub enable_sync_split: bool,
    pub enable_clustering: bool,
    pub enable_async_compute: bool,
    pub enable_aliasing: bool,
    pub dlss_rr_active: bool,
    pub unified_tier2_heap: bool,
    pub async_cost_model: AsyncCostModel,
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            enable_sync_split: true,
            enable_clustering: true,
            enable_async_compute: true,
            enable_aliasing: true,
            dlss_rr_active: false,
            unified_tier2_heap: true,
            async_cost_model: AsyncCostModel::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    UnknownResource { pass: PassId, resource: ResourceId },
    DuplicatePassId(PassId),
}

/// Pure-Rust RenderGraph builder storing logical resources and passes in flat arenas.
#[derive(Clone, Debug, Default)]
pub struct FrameGraph {
    pub resources: ResourceArena,
    pub passes: Vec<PassNode>,
    next_res: u32,
    next_pass: u32,
}

impl FrameGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_transient_resource(
        &mut self,
        name: impl Into<String>,
        kind: ResourceKind,
        dxgi_format: u32,
        byte_size: u64,
        alignment: u64,
    ) -> ResourceId {
        let id = ResourceId(self.next_res);
        self.next_res += 1;
        self.resources.insert(
            id,
            ResourceDesc::transient(id, name, kind, dxgi_format, byte_size, alignment),
        );
        id
    }

    pub fn add_persistent_resource(
        &mut self,
        name: impl Into<String>,
        kind: ResourceKind,
        dxgi_format: u32,
        byte_size: u64,
        initial_layout: ResourceLayout,
    ) -> ResourceId {
        let id = ResourceId(self.next_res);
        self.next_res += 1;
        self.resources.insert(
            id,
            ResourceDesc::persistent(id, name, kind, dxgi_format, byte_size, initial_layout),
        );
        id
    }

    pub fn set_exclusion(&mut self, id: ResourceId, reason: ExclusionReason) {
        if let Some(desc) = self.resources.get_mut(&id) {
            desc.exclusion = reason;
            desc.can_alias = reason == ExclusionReason::None;
        }
    }

    pub fn add_pass(&mut self, mut pass: PassNode) -> PassId {
        let id = PassId(self.next_pass);
        self.next_pass += 1;
        pass.id = id;
        self.passes.push(pass);
        id
    }

    pub fn new_pass(&mut self, name: impl Into<String>, kind: PassKind) -> PassId {
        let id = PassId(self.next_pass);
        self.next_pass += 1;
        self.passes.push(PassNode::new(id, name, kind));
        id
    }

    pub fn pass_mut(&mut self, id: PassId) -> Option<&mut PassNode> {
        self.passes.iter_mut().find(|p| p.id == id)
    }

    pub fn insert_resource(&mut self, desc: ResourceDesc) {
        self.next_res = self.next_res.max(desc.id.0.saturating_add(1));
        self.resources.insert(desc.id, desc);
    }

    pub fn insert_pass(&mut self, pass: PassNode) {
        self.next_pass = self.next_pass.max(pass.id.0.saturating_add(1));
        self.passes.push(pass);
    }

    /// Compiles the logical DAG into an executable [`CompiledSchedule`] with
    /// cross-segment [`BoundaryBridgePlan`]s (`NS3-3.2`).
    pub fn compile(&self, cfg: &ScheduleConfig) -> Result<CompiledSchedule, CompileError> {
        // Validate resource references and uniqueness up front via a flat dense map
        // (avoids oversized bitsets if sparse high `PassId`s appear in decoded traces).
        let mut seen_passes: FlatIdMap<()> = FlatIdMap::with_capacity(self.passes.len());
        for p in &self.passes {
            if seen_passes.insert(p.id.0, ()).is_some() {
                return Err(CompileError::DuplicatePassId(p.id));
            }
            for u in p.reads.iter().chain(p.writes.iter()) {
                if !self.resources.contains_key(&u.resource) {
                    return Err(CompileError::UnknownResource {
                        pass: p.id,
                        resource: u.resource,
                    });
                }
            }
        }

        // 1. Pass clustering to minimize Graphics <-> Compute `subchsw` & `go_idle`.
        let cluster_res = if cfg.enable_clustering {
            cluster::cluster_passes(&self.passes)
        } else {
            let order: Vec<usize> = (0..self.passes.len()).collect();
            let sub = cluster::count_subchsw(self.passes.iter().map(|p| p.kind));
            let idle = cluster::count_go_idle(&self.passes, &order);
            ClusterResult {
                order,
                subchsw_before: sub,
                subchsw_after: sub,
                subchsw_saved: 0,
                go_idle_before: idle,
                go_idle_after: idle,
            }
        };

        let mut scheduled: Vec<ScheduledPass> = cluster_res
            .order
            .iter()
            .enumerate()
            .map(|(slot, &idx)| {
                let p = &self.passes[idx];
                ScheduledPass {
                    slot,
                    pass_id: p.id,
                    name: p.name.clone(),
                    kind: p.kind,
                    queue: if p.kind == PassKind::Copy {
                        PassKind::Copy
                    } else {
                        PassKind::Graphics
                    },
                    async_window: None,
                    pre_barriers: Vec::new(),
                    post_barriers: Vec::new(),
                    pre_fences: Vec::new(),
                    post_fences: Vec::new(),
                    clears_required: Vec::new(),
                    clears_elided: Vec::new(),
                }
            })
            .collect();

        // 2. Async COMPUTE window scheduling (with cost-model gate).
        let async_stats = if cfg.enable_async_compute {
            async_compute::plan_async_compute_windows(
                &self.passes,
                &cluster_res.order,
                &mut scheduled,
                cfg.async_cost_model,
            )
        } else {
            AsyncPlanStats::default()
        };

        // 3. Universal transient alias interval coloring + full-overwrite clear elision.
        let alias_stats = if cfg.enable_aliasing {
            alias::pack_transient_aliases(
                &self.resources,
                &self.passes,
                &cluster_res.order,
                &async_stats.windows,
                &mut scheduled,
                cfg.dlss_rr_active,
                cfg.unified_tier2_heap,
            )
        } else {
            AliasPlanStats::default()
        };

        // 4. Global Enhanced Barrier + `SYNC_SPLIT` solver (run AFTER aliasing so
        //    aliasing barriers precede per-pass transition barriers cleanly).
        let barrier_stats = barriers::solve_barriers(
            &self.resources,
            &self.passes,
            &mut scheduled,
            cfg.enable_sync_split,
        );

        // 5. Synthesize executable cross-segment `BoundaryBridgePlan`s strictly where
        //    transitions, aliasing activations, global barriers, or `SYNC_SPLIT` ends apply.
        let boundary_bridges =
            bridge::build_boundary_bridges_from_schedule(&self.resources, &scheduled);
        let bridge_lists_emitted = boundary_bridges.len();
        let bridge_barriers_emitted: usize =
            boundary_bridges.iter().map(BoundaryBridgePlan::barrier_count).sum();

        let mut graphics_passes = 0usize;
        let mut compute_passes = 0usize;
        let mut copy_passes = 0usize;
        for p in &self.passes {
            match p.kind {
                PassKind::Graphics => graphics_passes += 1,
                PassKind::Compute => compute_passes += 1,
                PassKind::Copy => copy_passes += 1,
            }
        }

        let metrics = ScheduleMetrics {
            passes: self.passes.len(),
            graphics_passes,
            compute_passes,
            copy_passes,
            raw_barriers: barrier_stats.raw_barriers,
            optimized_barriers: barrier_stats.emitted_barriers,
            rar_elided: barrier_stats.rar_elided,
            sync_splits_hoisted: barrier_stats.sync_splits_hoisted,
            bridge_lists_emitted,
            bridge_barriers_emitted,
            subchsw_before: cluster_res.subchsw_before,
            subchsw_after: cluster_res.subchsw_after,
            subchsw_saved: cluster_res.subchsw_saved,
            go_idle_before: cluster_res.go_idle_before,
            go_idle_after: cluster_res.go_idle_after,
            async_windows: async_stats.windows.len(),
            async_compute_passes: async_stats.async_compute_passes,
            async_blocked_cost_model: async_stats.blocked_cost_model,
            async_blocked_dependency: async_stats.blocked_dependency,
            alias_unaliased_bytes: alias_stats.unaliased_bytes,
            alias_packed_bytes: alias_stats.packed_bytes,
            alias_vram_saved_bytes: alias_stats.vram_saved_bytes,
            alias_barriers_emitted: alias_stats.aliasing_barriers_emitted,
            clears_total: alias_stats.clears_total,
            clears_elided: alias_stats.clears_elided,
        };

        let mut source_passes = PassArena::with_capacity(self.passes.len());
        for p in &self.passes {
            source_passes.insert(p.id, p.clone());
        }

        Ok(CompiledSchedule {
            resources: self.resources.clone(),
            source_passes,
            passes: scheduled,
            boundary_bridges,
            async_windows: async_stats.windows,
            alias_placements: alias_stats.placements,
            heap_sizes: alias_stats.heap_sizes,
            metrics,
        })
    }
}

/// Executable RenderGraph schedule verified offline via [`NullGpuBackend`] and
/// consumed live by `larp-gpu::barriers::graph`.
#[derive(Clone, Debug)]
pub struct CompiledSchedule {
    pub resources: ResourceArena,
    pub source_passes: PassArena,
    pub passes: Vec<ScheduledPass>,
    pub boundary_bridges: Vec<BoundaryBridgePlan>,
    pub async_windows: Vec<AsyncComputeWindow>,
    pub alias_placements: Vec<AliasPlacement>,
    pub heap_sizes: Vec<u64>,
    pub metrics: ScheduleMetrics,
}

/// Decodes a binary `.bcrg` trace, compiles it, and verifies it via [`NullGpuBackend`].
pub fn replay_trace(
    bytes: &[u8],
    cfg: &ScheduleConfig,
) -> Result<(CompiledSchedule, ScheduleMetrics), String> {
    let fg = decode_trace(bytes).map_err(|e| format!("trace decode failed: {e:?}"))?;
    let sched = fg
        .compile(cfg)
        .map_err(|e| format!("rendergraph compile failed: {e:?}"))?;
    let metrics = NullGpuBackend::verify(&sched)
        .map_err(|errs| format!("null-gpu verification failed: {errs:?}"))?;
    Ok((sched, metrics))
}
