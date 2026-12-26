//! End-to-end `<1s` offline CI pipeline exercising all 4 COM-free/exec crates together:
//! `larp-rendergraph::trace` (`.bcpod` codec) -> `larp-bindless` (persistent 1:1 SM 6.6 slots +
//! flush IR emitter) -> `larp-d3d12-exec` (`FrameCadenceEngine` + `PodExecPlan` +
//! `FenceRetirementTracker`) -> `larp-vram` (`TransientAliasPacker`, `GeometrySlabIndex`,
//! `ReadbackRing`, `VirtualMipLedger`) -> `larp-rendergraph` (`SYNC_SPLIT`, async
//! compute windows, discard overwrite elision, and `NullGpuBackend` verifier).

use std::time::{Duration, Instant};

use larp_bindless::{
    BindlessHeapKind, FlushCommand, PersistentBindlessTable, emit_flush_to_pod_stream_with,
};
use larp_d3d12_exec::{
    AuthorityInputs, CadenceAuthority, FenceRetirementTracker, FrameBatchConfig,
    FrameCadenceEngine, plan_ir_streams, select_authority,
};
use larp_rendergraph::trace::{
    BcpodTrace, BufferBarrierIr, DispatchArgsIr, DrawArgsIr, IrCmd, IrStream, PassEdge,
    PodPassKind, SyncKind, TextureBarrierIr, summarize_ir_stream,
};
use larp_rendergraph::{
    FrameGraph, FullOverwriteSpec, NullGpuBackend, PassKind, ResourceKind, ResourceLayout,
    ResourceUsage, ScheduleConfig, access, dxgi_fmt, sync,
};
use larp_vram::{
    GeometrySlabIndex, ReadbackRing, SlabProbe, StandardMipTiling, TexTilePlan,
    VirtualMipLedger,
};

#[test]
fn bcpod_end_to_end_null_gpu_ci_pipeline_runs_under_1s() {
    let t0 = Instant::now();

    // 1. Assign persistent 1:1 SM 6.6 bindless slots (`larp-bindless`).
    let mut bindless = PersistentBindlessTable::new();
    let tex_view = 0x1000_0001_u64;
    let buf_view = 0x2000_0002_u64;
    let slot_tex = bindless
        .get_or_assign(tex_view, BindlessHeapKind::Resource, 42, 1, 10)
        .expect("tex slot");
    let slot_buf = bindless
        .get_or_assign(buf_view, BindlessHeapKind::Resource, 43, 1, 10)
        .expect("buf slot");
    assert_eq!((slot_tex.slot_index, slot_buf.slot_index), (42, 43));

    // 2. Build realistic multi-pass `.bcpod` frame stream (`larp-rendergraph::trace` + `larp-bindless`).
    let mut streams = Vec::new();
    let gbuf_albedo = 10u64;
    let gbuf_depth = 11u64;
    let shadow_rt = 12u64;
    let hdr_rt = 13u64;
    let post0 = 14u64;
    let post1 = 15u64;
    let particles_buf = 20u64;
    let irrad_buf = 21u64;
    let backbuffer = 99u64;

    // Stream 0: G-Buffer graphics pass emitted via `larp-bindless` flush IR sink.
    let mut s_gbuf = IrStream::new(0, 0, 1);
    s_gbuf.push(&IrCmd::PassBoundary { pass_id: 0, kind: PodPassKind::RenderPass, edge: PassEdge::Begin });
    let flush_cmds = [
        FlushCommand::Pipeline { record: 0xAA01 },
        FlushCommand::Signature { compute: false, signature: 0xBB01 },
        FlushCommand::Table { compute: false, root: 0, handle: tex_view },
        FlushCommand::Table { compute: false, root: 1, handle: buf_view },
    ];
    let emitted = emit_flush_to_pod_stream_with(
        &flush_cmds,
        &mut s_gbuf,
        Some(|raw: u64| bindless.lookup(raw).map(|s| s.slot_index)),
    );
    assert_eq!(emitted, 4);
    s_gbuf.push(&IrCmd::EnhancedTextureBarrier(vec![TextureBarrierIr {
        sync_before: sync::NONE,
        sync_after: sync::RENDER_TARGET,
        access_before: access::NO_ACCESS,
        access_after: access::RENDER_TARGET,
        layout_before: ResourceLayout::Undefined as u32,
        layout_after: ResourceLayout::RenderTarget as u32,
        resource_handle: gbuf_albedo,
        subresources: [u32::MAX, 0, 0, 0, 0, 0],
        flags: 0,
    }]));
    s_gbuf.push(&IrCmd::EnhancedTextureBarrier(vec![TextureBarrierIr {
        sync_before: sync::NONE,
        sync_after: sync::DEPTH_STENCIL,
        access_before: access::NO_ACCESS,
        access_after: access::DEPTH_STENCIL_WRITE,
        layout_before: ResourceLayout::Undefined as u32,
        layout_after: ResourceLayout::DepthStencilWrite as u32,
        resource_handle: gbuf_depth,
        subresources: [u32::MAX, 0, 0, 0, 0, 0],
        flags: 0,
    }]));
    s_gbuf.push(&IrCmd::DrawIndexedInstanced(DrawArgsIr {
        pso_id: 1,
        count: 3600,
        instance_count: 64,
        ..Default::default()
    }));
    s_gbuf.push(&IrCmd::PassBoundary { pass_id: 0, kind: PodPassKind::RenderPass, edge: PassEdge::End });
    streams.push(s_gbuf);

    // Stream 1: Shadow cascade pass.
    let mut s_sh = IrStream::new(1, 0, 2);
    s_sh.push(&IrCmd::PassBoundary { pass_id: 1, kind: PodPassKind::RenderPass, edge: PassEdge::Begin });
    s_sh.push(&IrCmd::EnhancedTextureBarrier(vec![TextureBarrierIr {
        sync_before: sync::NONE,
        sync_after: sync::DEPTH_STENCIL,
        access_before: access::NO_ACCESS,
        access_after: access::DEPTH_STENCIL_WRITE,
        layout_before: ResourceLayout::Undefined as u32,
        layout_after: ResourceLayout::DepthStencilWrite as u32,
        resource_handle: shadow_rt,
        subresources: [u32::MAX, 0, 0, 0, 0, 0],
        flags: 0,
    }]));
    s_sh.push(&IrCmd::DrawInstanced(DrawArgsIr {
        pso_id: 2,
        count: 1024,
        instance_count: 8,
        ..Default::default()
    }));
    s_sh.push(&IrCmd::PassBoundary { pass_id: 1, kind: PodPassKind::RenderPass, edge: PassEdge::End });
    streams.push(s_sh);

    // Stream 2: Heavy async compute pass (particles + irradiance cache).
    let mut s_cmp = IrStream::new(2, 1, 3);
    s_cmp.push(&IrCmd::PassBoundary { pass_id: 2, kind: PodPassKind::ComputePass, edge: PassEdge::Begin });
    s_cmp.push(&IrCmd::EnhancedBufferBarrier(vec![
        BufferBarrierIr {
            sync_before: sync::NONE,
            sync_after: sync::COMPUTE_SHADING,
            access_before: access::NO_ACCESS,
            access_after: access::UNORDERED_ACCESS,
            resource_handle: particles_buf,
            offset: 0,
            size: u64::MAX,
        },
        BufferBarrierIr {
            sync_before: sync::NONE,
            sync_after: sync::COMPUTE_SHADING,
            access_before: access::NO_ACCESS,
            access_after: access::UNORDERED_ACCESS,
            resource_handle: irrad_buf,
            offset: 0,
            size: u64::MAX,
        },
    ]));
    for i in 0..6u32 {
        s_cmp.push(&IrCmd::Dispatch(DispatchArgsIr {
            pso_id: 10 + i,
            groups_x: 32,
            groups_y: 8,
            groups_z: 1,
            pass_id: 2,
            flags: 0,
        }));
    }
    s_cmp.push(&IrCmd::SyncBoundary { fence_value: 101, queue_id: 1, kind: SyncKind::FenceSignal });
    s_cmp.push(&IrCmd::PassBoundary { pass_id: 2, kind: PodPassKind::ComputePass, edge: PassEdge::End });
    streams.push(s_cmp);

    // Stream 3: Deferred lighting + PostFX ping-pong + Present.
    let mut s_light = IrStream::new(3, 0, 4);
    s_light.push(&IrCmd::SyncBoundary { fence_value: 101, queue_id: 0, kind: SyncKind::FenceWait });
    s_light.push(&IrCmd::PassBoundary { pass_id: 3, kind: PodPassKind::RenderPass, edge: PassEdge::Begin });
    s_light.push(&IrCmd::EnhancedTextureBarrier(vec![
        TextureBarrierIr {
            sync_before: sync::RENDER_TARGET,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::RENDER_TARGET,
            access_after: access::SHADER_RESOURCE,
            layout_before: ResourceLayout::RenderTarget as u32,
            layout_after: ResourceLayout::ShaderResource as u32,
            resource_handle: gbuf_albedo,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        },
        TextureBarrierIr {
            sync_before: sync::DEPTH_STENCIL,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::DEPTH_STENCIL_WRITE,
            access_after: access::DEPTH_STENCIL_READ,
            layout_before: ResourceLayout::DepthStencilWrite as u32,
            layout_after: ResourceLayout::DepthStencilRead as u32,
            resource_handle: gbuf_depth,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        },
        TextureBarrierIr {
            sync_before: sync::DEPTH_STENCIL,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::DEPTH_STENCIL_WRITE,
            access_after: access::SHADER_RESOURCE,
            layout_before: ResourceLayout::DepthStencilWrite as u32,
            layout_after: ResourceLayout::ShaderResource as u32,
            resource_handle: shadow_rt,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        },
        TextureBarrierIr {
            sync_before: sync::NONE,
            sync_after: sync::RENDER_TARGET,
            access_before: access::NO_ACCESS,
            access_after: access::RENDER_TARGET,
            layout_before: ResourceLayout::Undefined as u32,
            layout_after: ResourceLayout::RenderTarget as u32,
            resource_handle: hdr_rt,
            subresources: [u32::MAX, 0, 0, 0, 0, 0],
            flags: 0,
        },
    ]));
    s_light.push(&IrCmd::EnhancedBufferBarrier(vec![
        BufferBarrierIr {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::VERTEX_SHADING,
            access_before: access::UNORDERED_ACCESS,
            access_after: access::SHADER_RESOURCE,
            resource_handle: particles_buf,
            offset: 0,
            size: u64::MAX,
        },
        BufferBarrierIr {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::UNORDERED_ACCESS,
            access_after: access::SHADER_RESOURCE,
            resource_handle: irrad_buf,
            offset: 0,
            size: u64::MAX,
        },
    ]));
    s_light.push(&IrCmd::DrawInstanced(DrawArgsIr { pso_id: 20, count: 3, instance_count: 1, ..Default::default() }));
    s_light.push(&IrCmd::PassBoundary { pass_id: 3, kind: PodPassKind::RenderPass, edge: PassEdge::End });
    s_light.push(&IrCmd::SyncBoundary { fence_value: 102, queue_id: 0, kind: SyncKind::Present });
    streams.push(s_light);

    let trace = BcpodTrace {
        frame_index: 42,
        flags: 0,
        streams,
    };

    // 3. Serialize & deserialize `.bcpod` binary bytes with full CRC integrity check.
    let mut wire = Vec::new();
    trace.write_to(&mut wire).expect("serialize .bcpod");
    let roundtrip = BcpodTrace::read_from(&mut wire.as_slice()).expect("deserialize .bcpod");
    assert_eq!(roundtrip, trace);

    // 4. Plan physical batches + cadence + fence retirement (`larp-d3d12-exec`).
    let exec_plan = plan_ir_streams(FrameBatchConfig::default(), &roundtrip.streams)
        .expect("plan physical batches");
    assert!(exec_plan.batches().len() <= 4);
    assert!(exec_plan.stats().coalesced_stream_joins >= 1);
    assert_eq!(
        select_authority(AuthorityInputs { cap_fps: 144, present_gate_enabled: true, ..Default::default() }),
        CadenceAuthority::TwoStageFlatLimiter
    );
    let mut cadence = FrameCadenceEngine::new();
    let now = Instant::now();
    let interval = Duration::from_micros(6_944);
    assert!(cadence.split_flip(now, interval, now + interval, interval).is_some());
    let mut retire = FenceRetirementTracker::new();
    retire.enqueue(101, 2u32);
    retire.enqueue(102, 3u32);
    let mut retired = Vec::new();
    assert_eq!(retire.drain_completed(101, |x| retired.push(x)), 1);
    assert_eq!(retired, vec![2]);

    // 5. Exercise `larp-vram` pure Single-Truth planners alongside the frame.
    let mut slab = GeometrySlabIndex::new();
    slab.register(0x5000, 1, 9, 0x10_0000, 0x4000);
    assert!(matches!(
        slab.probe(0x1, 9, 0x10_0200, 0x1000, |_| Some(true)),
        SlabProbe::Ready { view_address: 0x5200, .. }
    ));
    let mut rb_ring = ReadbackRing::new(3);
    assert!(rb_ring.acquire(101, 0, 1024, || Some(1u32)).is_some());
    let mut mips = VirtualMipLedger::new();
    assert!(mips.register(
        tex_view,
        TexTilePlan {
            mip_levels: 4,
            array_size: 1,
            num_standard_mips: 2,
            num_packed_mips: 2,
            num_tiles_for_packed: 1,
            standard: vec![
                StandardMipTiling { width_in_tiles: 2, height_in_tiles: 2, tile_count: 4 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
            ],
        },
        1,
    ));
    assert_eq!(mips.mip_in(tex_view, 0), vec![(0, 0)]);

    // 6. Lower deserialized `.bcpod` stream summaries into a `FrameGraph`.
    let summaries: Vec<_> = roundtrip
        .streams
        .iter()
        .enumerate()
        .map(|(i, s)| summarize_ir_stream(i as u32, s).expect("summarize IrStream"))
        .collect();
    assert_eq!(summaries.len(), 4);
    assert!(summaries[2].is_compute_only);
    assert_eq!(summaries[2].dispatch_count, 6);

    let mut fg = FrameGraph::new();
    let mib = |n: u64| n << 20;
    let rg_gbuf_a = fg.add_transient_resource("GBuf_Albedo", ResourceKind::TextureRtDs, dxgi_fmt::R8G8B8A8_UNORM, mib(16), 64 << 10);
    let rg_gbuf_d = fg.add_transient_resource("GBuf_Depth", ResourceKind::TextureRtDs, dxgi_fmt::D32_FLOAT, mib(16), 64 << 10);
    let rg_sh = fg.add_transient_resource("Shadow_RT", ResourceKind::TextureRtDs, dxgi_fmt::D32_FLOAT, mib(16), 64 << 10);
    let rg_hdr = fg.add_transient_resource("HDR_Color", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(16), 64 << 10);
    let rg_p0 = fg.add_transient_resource("Post0", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(16), 64 << 10);
    let rg_p1 = fg.add_transient_resource("Post1", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(16), 64 << 10);
    let rg_part = fg.add_transient_resource("Particles", ResourceKind::Buffer, 0, mib(4), 64 << 10);
    let rg_irrad = fg.add_transient_resource("Irradiance", ResourceKind::Buffer, 0, mib(4), 64 << 10);
    let rg_bb = fg.add_persistent_resource("Backbuffer", ResourceKind::TextureRtDs, dxgi_fmt::R8G8B8A8_UNORM, mib(16), ResourceLayout::Present);

    let _ = (post0, post1, backbuffer);

    let p0 = fg.new_pass("BCPOD_GBuffer", PassKind::Graphics);
    {
        let p = fg.pass_mut(p0).unwrap();
        p.writes.push(ResourceUsage::texture(rg_gbuf_a, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.writes.push(ResourceUsage::texture(rg_gbuf_d, sync::DEPTH_STENCIL, access::DEPTH_STENCIL_WRITE, ResourceLayout::DepthStencilWrite).with_discard());
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(rg_gbuf_a));
        p.estimated_gpu_us = 850;
    }
    let p1 = fg.new_pass("BCPOD_Shadow", PassKind::Graphics);
    {
        let p = fg.pass_mut(p1).unwrap();
        p.writes.push(ResourceUsage::texture(rg_sh, sync::DEPTH_STENCIL, access::DEPTH_STENCIL_WRITE, ResourceLayout::DepthStencilWrite).with_discard());
        p.estimated_gpu_us = 400;
    }
    let p2 = fg.new_pass("BCPOD_AsyncCompute", PassKind::Compute);
    {
        let p = fg.pass_mut(p2).unwrap();
        p.writes.push(ResourceUsage::buffer(rg_part, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.writes.push(ResourceUsage::buffer(rg_irrad, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = summaries[2].dispatch_count;
        p.estimated_gpu_us = 700;
        p.allow_async = true;
    }
    let p3 = fg.new_pass("BCPOD_DeferredLighting", PassKind::Graphics);
    {
        let p = fg.pass_mut(p3).unwrap();
        p.reads.push(ResourceUsage::texture(rg_gbuf_a, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.reads.push(ResourceUsage::texture(rg_gbuf_d, sync::PIXEL_SHADING, access::DEPTH_STENCIL_READ, ResourceLayout::DepthStencilRead));
        p.reads.push(ResourceUsage::texture(rg_sh, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.reads.push(ResourceUsage::buffer(rg_part, sync::VERTEX_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(rg_irrad, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.writes.push(ResourceUsage::texture(rg_hdr, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(rg_hdr));
        p.estimated_gpu_us = 900;
    }
    let p4 = fg.new_pass("BCPOD_Post0", PassKind::Graphics);
    {
        let p = fg.pass_mut(p4).unwrap();
        p.reads.push(ResourceUsage::texture(rg_hdr, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.writes.push(ResourceUsage::texture(rg_p0, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(rg_p0));
        p.estimated_gpu_us = 250;
    }
    let p5 = fg.new_pass("BCPOD_Post1", PassKind::Graphics);
    {
        let p = fg.pass_mut(p5).unwrap();
        p.reads.push(ResourceUsage::texture(rg_p0, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.writes.push(ResourceUsage::texture(rg_p1, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(rg_p1));
        p.estimated_gpu_us = 250;
    }
    let p6 = fg.new_pass("BCPOD_UI_Present", PassKind::Graphics);
    {
        let p = fg.pass_mut(p6).unwrap();
        p.reads.push(ResourceUsage::texture(rg_p1, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.writes.push(ResourceUsage::texture(rg_bb, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        p.estimated_gpu_us = 120;
    }

    // 7. Compile DAG (SYNC_SPLIT + async compute + `larp-vram` alias coloring + clear elision)
    //    and execute on `NullGpuBackend`.
    let sched = fg.compile(&ScheduleConfig::default()).expect("compile RenderGraph");
    let metrics = NullGpuBackend::verify(&sched).expect("NullGpuBackend verification passed");
    let elapsed = t0.elapsed();

    assert!(elapsed.as_millis() < 1000, "full offline CI must finish <1s, took {elapsed:?}");
    assert_eq!(metrics.passes, 7);
    assert!(metrics.alias_vram_saved_bytes > 0, "expected transient alias savings from larp-vram");
    assert!(metrics.clears_elided > 0, "expected discard full-overwrite clear elision");
    assert!(metrics.sync_splits_hoisted >= 1 || metrics.async_windows >= 1, "expected SYNC_SPLIT or async compute offload");
}

#[test]
fn bcpod_direct_segmented_recorder_and_bridges_run_under_50ms() {
    use larp_d3d12_exec::{
        DEFAULT_MAX_LOGICAL_PER_SEGMENT, MultiWorkerSegmentPlanner, SegmentBoundaryInput,
        SegmentQueueKind,
    };
    use larp_rendergraph::{
        BridgeSolver, ByteRange, ResourceId, SegmentBoundary, SegmentResourceTouch,
        SubresourceRange,
    };

    let t0 = Instant::now();
    let mut workers = MultiWorkerSegmentPlanner::new(8, DEFAULT_MAX_LOGICAL_PER_SEGMENT);
    for i in 0..256u32 {
        let _ = workers.step_worker(
            (i as usize) % 8,
            &SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 8,
                barriers: 1,
                baphomet_loose_rotation: i % 3 == 0,
                baphomet_unawaited_label: i % 5 == 0,
                raw_ends_at_write: i % 5 == 0,
                view_heap_ptr: 0xFEED_0000,
                ..Default::default()
            },
        );
    }
    let mut summaries = Vec::new();
    let closes = workers.flush_frame(&mut summaries);
    assert!((8..=20).contains(&closes), "got {closes} physical closes");

    // Solve cross-segment BoundaryBridgeLists across all emitted segments with 0 SYNC_ALL.
    let rt = ResourceId(0);
    let initial = [(rt, ResourceKind::TextureRtDs, ResourceLayout::Common)];
    let segs: Vec<SegmentBoundary> = summaries
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let is_rt = idx % 2 == 0;
            let touch = SegmentResourceTouch {
                resource: rt,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::ALL,
                byte_range: ByteRange::ALL,
                sync: if is_rt { sync::RENDER_TARGET } else { sync::PIXEL_SHADING },
                access: if is_rt { access::RENDER_TARGET } else { access::SHADER_RESOURCE },
                layout: if is_rt {
                    ResourceLayout::RenderTarget
                } else {
                    ResourceLayout::ShaderResource
                },
                is_write: is_rt,
                discard: false,
            };
            SegmentBoundary {
                segment_id: s.segment_id as u32,
                kind: PassKind::Graphics,
                first_touches: vec![touch],
                final_touches: vec![touch],
                ..Default::default()
            }
        })
        .collect();
    let mut solver = BridgeSolver::new();
    let mut bridges = Vec::new();
    solver.solve_segments_into(&initial, &segs, &mut bridges);
    assert!(!bridges.is_empty());
    assert!(bridges.iter().all(|b| !b.has_sync_all_drain()));
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 50,
        "NS3-3.1/3.2 .bcpod Null-GPU CI must stay <50 ms, took {elapsed:?}"
    );
}
