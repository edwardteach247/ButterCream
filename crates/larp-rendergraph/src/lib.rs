//! Pure-Rust pass-level RenderGraph DAG compiler & `NullGpuBackend` offline CI suite.
//!
//! Zero `windows` COM dependencies and zero `BTreeMap`/`BTreeSet` heap allocations —
//! compiles and verifies full 50–60 pass frame DAGs (Enhanced Barriers, `SYNC_SPLIT`
//! hoisting, cross-segment `BoundaryBridgePlan` synthesis, pass clustering, async
//! `COMPUTE` windows, transient resource interval aliasing, full-overwrite clear
//! elision, and cross-frame tail/head overlap hazard planning) in `<80 µs`
//! steady-state (`<50 ms` cold offline CI).

mod alias;
mod arena;
mod async_compute;
mod barriers;
mod bridge;
pub mod cluster;
mod null_gpu;
pub mod overlap;
pub mod trace;
mod types;

pub use arena::{PassArena, ResourceArena};
pub use async_compute::AsyncCostModel;
pub use barriers::split_pair_legal;
pub use bridge::{BridgeSolver, global_barrier_copy_common_safe};
pub use cluster::{ClusterResult, cluster_passes, count_subchsw};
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

/// Reusable flat-arena scratch state for [`FrameGraph::compile_with_scratch`] so
/// repeated per-submit compiles avoid allocating fresh intermediate DAG/alias/barrier buffers.
#[derive(Default)]
pub struct CompileScratch {
    seen_passes: arena::FlatIdMap<()>,
    cluster: cluster::ClusterScratch,
    alias: alias::AliasScratch,
    barriers: barriers::BarrierScratch,
}

impl CompileScratch {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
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

    /// Clears all resources and passes, recycling cleared [`PassNode`] allocations
    /// into `spare_passes` (bounded to 128 entries) for reuse on the next submit.
    pub fn reset_for_reuse(&mut self, spare_passes: &mut Vec<PassNode>) {
        self.resources.clear();
        for mut p in self.passes.drain(..) {
            if spare_passes.len() < 128 {
                p.clear_for_reuse();
                spare_passes.push(p);
            }
        }
        if self.passes.capacity() > 256 {
            self.passes.shrink_to(128);
        }
        self.next_res = 0;
        self.next_pass = 0;
    }

    /// Appends a pass reusing a cleared [`PassNode`] from `spare_passes` when available.
    pub fn push_reused_pass(
        &mut self,
        spare_passes: &mut Vec<PassNode>,
        name: &str,
        kind: PassKind,
    ) -> (PassId, &mut PassNode) {
        let id = PassId(self.next_pass);
        self.next_pass += 1;
        let pass = if let Some(mut p) = spare_passes.pop() {
            p.reinit(id, name, kind);
            p
        } else {
            PassNode::new(id, name, kind)
        };
        let idx = self.passes.len();
        self.passes.push(pass);
        (id, &mut self.passes[idx])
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

    pub(crate) fn insert_resource(&mut self, desc: ResourceDesc) {
        self.next_res = self.next_res.max(desc.id.0.saturating_add(1));
        self.resources.insert(desc.id, desc);
    }

    pub(crate) fn insert_pass(&mut self, pass: PassNode) {
        self.next_pass = self.next_pass.max(pass.id.0.saturating_add(1));
        self.passes.push(pass);
    }

    /// Compiles the logical DAG into an executable [`CompiledSchedule`] with
    /// cross-segment [`BoundaryBridgePlan`]s (`NS3-3.2`).
    pub fn compile(&self, cfg: &ScheduleConfig) -> Result<CompiledSchedule, CompileError> {
        let mut scratch = CompileScratch::default();
        self.compile_with_scratch(cfg, &mut scratch)
    }

    fn validate_with_scratch(&self, scratch: &mut CompileScratch) -> Result<(), CompileError> {
        // Validate resource references and uniqueness up front via a flat dense map
        // (avoids oversized bitsets if sparse high `PassId`s appear in decoded traces).
        scratch.seen_passes.clear();
        for p in &self.passes {
            if scratch.seen_passes.insert(p.id.0, ()).is_some() {
                scratch.seen_passes.clear();
                scratch.seen_passes.trim_if_oversized(1024, 64);
                return Err(CompileError::DuplicatePassId(p.id));
            }
            for u in p.reads.iter().chain(p.writes.iter()) {
                if !self.resources.contains_key(&u.resource) {
                    scratch.seen_passes.clear();
                    scratch.seen_passes.trim_if_oversized(1024, 64);
                    return Err(CompileError::UnknownResource {
                        pass: p.id,
                        resource: u.resource,
                    });
                }
            }
        }
        scratch.seen_passes.clear();
        scratch.seen_passes.trim_if_oversized(1024, 64);
        Ok(())
    }

    /// Lightweight async-window verification helper that validates pass/resource IDs,
    /// optionally runs pass clustering, and runs [`async_compute::plan_async_compute_windows`]
    /// WITHOUT aliasing, Enhanced Barrier solving, `BoundaryBridgePlan` synthesis, or
    /// cloning `ResourceArena`/`PassNode`s into a full [`CompiledSchedule`].
    pub fn verify_async_windows_with_scratch(
        &self,
        cfg: &ScheduleConfig,
        scratch: &mut CompileScratch,
    ) -> Result<usize, CompileError> {
        self.validate_with_scratch(scratch)?;
        if !cfg.enable_async_compute || self.passes.is_empty() {
            return Ok(0);
        }
        let order: Vec<usize> = if cfg.enable_clustering {
            cluster::cluster_passes_with_scratch(&self.passes, &mut scratch.cluster).order
        } else {
            (0..self.passes.len()).collect()
        };
        let mut scheduled: Vec<ScheduledPass> = order
            .iter()
            .enumerate()
            .map(|(slot, &idx)| {
                let p = &self.passes[idx];
                ScheduledPass {
                    slot,
                    pass_id: p.id,
                    name: String::new(),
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
        let async_stats = async_compute::plan_async_compute_windows(
            &self.passes,
            &order,
            &mut scheduled,
            cfg.async_cost_model,
        );
        Ok(async_stats.windows.len())
    }

    /// Compiles the logical DAG reusing caller-owned [`CompileScratch`] allocations.
    pub fn compile_with_scratch(
        &self,
        cfg: &ScheduleConfig,
        scratch: &mut CompileScratch,
    ) -> Result<CompiledSchedule, CompileError> {
        self.validate_with_scratch(scratch)?;

        // 1. Pass clustering to minimize Graphics <-> Compute `subchsw` & `go_idle`.
        let cluster_res = if cfg.enable_clustering {
            cluster::cluster_passes_with_scratch(&self.passes, &mut scratch.cluster)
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
            async_compute::AsyncPlanStats::default()
        };

        // 3. Universal transient alias interval coloring + full-overwrite clear elision.
        let alias_stats = if cfg.enable_aliasing {
            alias::pack_transient_aliases_with_scratch(
                &self.resources,
                &self.passes,
                &cluster_res.order,
                &async_stats.windows,
                &mut scheduled,
                cfg.dlss_rr_active,
                cfg.unified_tier2_heap,
                &mut scratch.alias,
            )
        } else {
            alias::AliasPlanStats::default()
        };

        // 4. Global Enhanced Barrier + `SYNC_SPLIT` solver (run AFTER aliasing so
        //    aliasing barriers precede per-pass transition barriers cleanly).
        let barrier_stats = barriers::solve_barriers_with_scratch(
            &self.resources,
            &self.passes,
            &mut scheduled,
            cfg.enable_sync_split,
            &mut scratch.barriers,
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

#[cfg(test)]
mod compile_scratch_tests {
    use super::*;

    #[test]
    fn compile_with_scratch_matches_fresh_and_reuses_frame_graph_passes() {
        let mut fg = FrameGraph::new();
        let mut spare_passes = Vec::new();
        let mut scratch = CompileScratch::new();
        let cfg = ScheduleConfig::default();

        let build = |g: &mut FrameGraph, spare: &mut Vec<PassNode>, variant: bool| {
            g.reset_for_reuse(spare);
            let r0 = g.add_transient_resource("t0", ResourceKind::TextureRtDs, 28, 128 << 10, 64 << 10);
            let r1 = g.add_transient_resource("t1", ResourceKind::TextureNonRtDs, 28, 128 << 10, 64 << 10);
            let r2 = g.add_persistent_resource("p0", ResourceKind::Buffer, 0, 64 << 10, ResourceLayout::Common);
            let (_, p0) = g.push_reused_pass(spare, "g0", PassKind::Graphics);
            p0.writes.push(ResourceUsage::texture(r0, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
            let (_, p1) = g.push_reused_pass(spare, "c0", PassKind::Compute);
            p1.reads.push(ResourceUsage::buffer(r2, sync::COMPUTE_SHADING, access::SHADER_RESOURCE));
            p1.writes.push(ResourceUsage::texture(r1, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS, ResourceLayout::UnorderedAccess));
            if variant {
                let (_, p2) = g.push_reused_pass(spare, "g1", PassKind::Graphics);
                p2.reads.push(ResourceUsage::texture(r0, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
                p2.reads.push(ResourceUsage::texture(r1, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
            }
        };

        for variant in [true, false, true] {
            build(&mut fg, &mut spare_passes, variant);
            let fresh = fg.compile(&cfg).expect("fresh compile");
            let reused = fg.compile_with_scratch(&cfg, &mut scratch).expect("reused compile");
            assert_eq!(reused.passes, fresh.passes);
            assert_eq!(reused.boundary_bridges, fresh.boundary_bridges);
            assert_eq!(reused.async_windows, fresh.async_windows);
            assert_eq!(reused.alias_placements, fresh.alias_placements);
            assert_eq!(reused.heap_sizes, fresh.heap_sizes);
            assert_eq!(reused.metrics, fresh.metrics);
        }
        fg.reset_for_reuse(&mut spare_passes);
        assert!(fg.passes.is_empty());
        assert_eq!(spare_passes.len(), 3);
    }

    #[test]
    fn verify_async_windows_matches_full_compile() {
        let mut fg = FrameGraph::new();
        let mut scratch = CompileScratch::new();
        let r0 = fg.add_transient_resource("rt0", ResourceKind::TextureRtDs, 28, 128 << 10, 64 << 10);
        let r1 = fg.add_transient_resource("uav0", ResourceKind::TextureNonRtDs, 28, 128 << 10, 64 << 10);
        let r2 = fg.add_persistent_resource("buf0", ResourceKind::Buffer, 0, 64 << 10, ResourceLayout::Common);
        let p0 = fg.new_pass("g0", PassKind::Graphics);
        fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(r0, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        let p1 = fg.new_pass("BesideAsync_Compute", PassKind::Compute);
        {
            let cp = fg.pass_mut(p1).unwrap();
            cp.allow_async = true;
            cp.dispatch_count = 1;
            cp.estimated_gpu_us = 250;
            cp.reads.push(ResourceUsage::buffer(r2, sync::COMPUTE_SHADING, access::SHADER_RESOURCE));
            cp.writes.push(ResourceUsage::texture(r1, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS, ResourceLayout::UnorderedAccess));
        }
        let p2 = fg.new_pass("g1", PassKind::Graphics);
        {
            let gp = fg.pass_mut(p2).unwrap();
            gp.estimated_gpu_us = 300;
            gp.reads.push(ResourceUsage::texture(r0, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        }

        for enable_clustering in [true, false] {
            for allow_cross_submit_overlap in [false, true] {
                for enable_async_compute in [true, false] {
                    let cfg = ScheduleConfig {
                        enable_clustering,
                        enable_async_compute,
                        async_cost_model: AsyncCostModel {
                            min_dispatches: 1,
                            min_window_gpu_us: 0,
                            fence_overhead_us: 0,
                            allow_cross_submit_overlap,
                        },
                        ..ScheduleConfig::default()
                    };
                    let full = fg.compile(&cfg).expect("full compile");
                    let fast = fg
                        .verify_async_windows_with_scratch(&cfg, &mut scratch)
                        .expect("fast verify");
                    assert_eq!(fast, full.metrics.async_windows);
                }
            }
        }
        // Invalid resource reference still fails with the same CompileError.
        let bad = fg.new_pass("bad", PassKind::Compute);
        fg.pass_mut(bad).unwrap().reads.push(ResourceUsage::buffer(ResourceId(999), sync::COMPUTE_SHADING, access::SHADER_RESOURCE));
        let err = fg.verify_async_windows_with_scratch(&ScheduleConfig::default(), &mut scratch);
        assert_eq!(err, Err(CompileError::UnknownResource { pass: bad, resource: ResourceId(999) }));
    }
}
