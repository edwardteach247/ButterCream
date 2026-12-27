use std::time::Instant;

use larp_rendergraph::{
    AsyncCostModel, BarrierOp, ExclusionReason, FrameGraph, FullOverwriteSpec, HazardError,
    NullGpuBackend, PassKind, ResourceKind, ResourceLayout, ResourceUsage,
    ScheduleConfig, SubresourceRange, access, decode_trace, dxgi_fmt, encode_trace, replay_trace,
    split_pair_legal, sync,
};

/// Builds a realistic 50-pass GTA-like frame DAG with G-buffer, shadow cascades,
/// particles, irradiance cache, RT BLAS/TLAS builds, GPU decompression, deferred
/// lighting, volumetric fog, bloom/postfx, and UI compose.
fn build_gta_50_pass_frame(dlss_rr_active: bool) -> FrameGraph {
    let mut fg = FrameGraph::new();
    let mib = |n: u64| n << 20;

    // Persistent imported resources.
    let scene_cb = fg.add_persistent_resource(
        "SceneConstants",
        ResourceKind::Buffer,
        0,
        mib(1),
        ResourceLayout::Common,
    );
    let backbuffer = fg.add_persistent_resource(
        "Backbuffer",
        ResourceKind::TextureRtDs,
        dxgi_fmt::R8G8B8A8_UNORM,
        mib(16),
        ResourceLayout::Present,
    );
    let tlas_buf = fg.add_persistent_resource(
        "TLAS_Buffer",
        ResourceKind::Buffer,
        0,
        mib(8),
        ResourceLayout::Common,
    );
    let _ = tlas_buf;

    // Transient G-buffer & depth (R8G8B8A8 excluded automatically when DLSS-RR is active).
    let gbuf_albedo = fg.add_transient_resource(
        "GBuffer_Albedo",
        ResourceKind::TextureRtDs,
        dxgi_fmt::R8G8B8A8_UNORM,
        mib(16),
        64 << 10,
    );
    let gbuf_normal = fg.add_transient_resource(
        "GBuffer_Normal",
        ResourceKind::TextureRtDs,
        dxgi_fmt::R16G16B16A16_FLOAT,
        mib(32),
        64 << 10,
    );
    let gbuf_depth = fg.add_transient_resource(
        "GBuffer_Depth",
        ResourceKind::TextureRtDs,
        dxgi_fmt::D32_FLOAT,
        mib(16),
        64 << 10,
    );
    let hdr_color = fg.add_transient_resource(
        "HDR_Color",
        ResourceKind::TextureRtDs,
        dxgi_fmt::R11G11B10_FLOAT,
        mib(16),
        64 << 10,
    );

    // Non-overlapping transient pools across shadows, async compute, and postfx
    // so interval coloring reuses heap memory aggressively (>50% VRAM savings!).
    let mut shadow_rts = Vec::new();
    for i in 0..8 {
        shadow_rts.push(fg.add_transient_resource(
            format!("ShadowCascade_{i}"),
            ResourceKind::TextureRtDs,
            dxgi_fmt::D32_FLOAT,
            mib(16),
            64 << 10,
        ));
    }

    let mut postfx_rts = Vec::new();
    for i in 0..16 {
        postfx_rts.push(fg.add_transient_resource(
            format!("PostFxTemp_{i}"),
            ResourceKind::TextureRtDs,
            dxgi_fmt::R16G16B16A16_FLOAT,
            mib(16),
            64 << 10,
        ));
    }

    let mut async_bufs = Vec::new();
    for i in 0..4 {
        async_bufs.push(fg.add_transient_resource(
            format!("AsyncWorkBuf_{i}"),
            ResourceKind::Buffer,
            0,
            mib(4),
            64 << 10,
        ));
    }

    let particles_out = fg.add_transient_resource(
        "Particles_Out",
        ResourceKind::Buffer,
        0,
        mib(4),
        64 << 10,
    );

    // 1. Pass 0..7: 8 Shadow cascade passes (interleaved with async compute in input order).
    let p_gbuf = fg.new_pass("GBuffer_Opaque", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_gbuf).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::ALL_SHADING, access::CONSTANT_BUFFER));
        p.writes.push(ResourceUsage::texture(
            gbuf_albedo,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            ResourceLayout::RenderTarget,
        ).with_discard());
        p.writes.push(ResourceUsage::texture(
            gbuf_normal,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            ResourceLayout::RenderTarget,
        ).with_discard());
        p.writes.push(ResourceUsage::texture(
            gbuf_depth,
            sync::DEPTH_STENCIL,
            access::DEPTH_STENCIL_WRITE,
            ResourceLayout::DepthStencilWrite,
        ).with_discard());
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(gbuf_albedo));
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(gbuf_normal));
        p.estimated_gpu_us = 900;
    }

    for (i, &sh_rt) in shadow_rts.iter().enumerate() {
        let p_sh = fg.new_pass(format!("ShadowCascade_{i}"), PassKind::Graphics);
        let p = fg.pass_mut(p_sh).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::VERTEX_SHADING, access::CONSTANT_BUFFER));
        p.writes.push(
            ResourceUsage::texture(
                sh_rt,
                sync::DEPTH_STENCIL,
                access::DEPTH_STENCIL_WRITE,
                ResourceLayout::DepthStencilWrite,
            )
            .with_discard(),
        );
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(sh_rt));
        p.estimated_gpu_us = 350;

        // Pass reads shadow immediately in next mini-pass so shadow_rt lifetime is tight.
        let p_eval = fg.new_pass(format!("ShadowResolve_{i}"), PassKind::Graphics);
        let pe = fg.pass_mut(p_eval).unwrap();
        pe.reads.push(ResourceUsage::texture(
            sh_rt,
            sync::PIXEL_SHADING,
            access::SHADER_RESOURCE,
            ResourceLayout::ShaderResource,
        ));
        pe.reads.push(ResourceUsage::texture(
            gbuf_depth,
            sync::PIXEL_SHADING,
            access::DEPTH_STENCIL_READ,
            ResourceLayout::DepthStencilRead,
        ));
        pe.estimated_gpu_us = 180;
    }

    // Interleaved independent compute passes (particles, irradiance, BLAS build, GPU decomp)
    // designed to be clustered and offloaded onto an async COMPUTE window.
    let compute_names = [
        ("CS_UpdateParticles", 420u32, 4u32),
        ("CS_IrradianceCache", 680, 6),
        ("CS_BLAS_Build", 510, 5),
        ("CS_GpuDecomp_BC7", 290, 4),
    ];
    for (i, &(name, gpu_us, dispatches)) in compute_names.iter().enumerate() {
        let pc = fg.new_pass(name, PassKind::Compute);
        let p = fg.pass_mut(pc).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::COMPUTE_SHADING, access::CONSTANT_BUFFER));
        p.writes.push(ResourceUsage::buffer(async_bufs[i], sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        if i == 0 {
            p.writes.push(ResourceUsage::buffer(particles_out, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        }
        p.estimated_gpu_us = gpu_us;
        p.dispatch_count = dispatches;
        p.allow_async = true;
    }

    // Deferred lighting reads G-buffer + scene constants + writes HDR color.
    let p_light = fg.new_pass("DeferredLighting", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_light).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::PIXEL_SHADING, access::CONSTANT_BUFFER));
        p.reads.push(ResourceUsage::texture(
            gbuf_albedo,
            sync::PIXEL_SHADING,
            access::SHADER_RESOURCE,
            ResourceLayout::ShaderResource,
        ));
        p.reads.push(ResourceUsage::texture(
            gbuf_normal,
            sync::PIXEL_SHADING,
            access::SHADER_RESOURCE,
            ResourceLayout::ShaderResource,
        ));
        p.reads.push(ResourceUsage::texture(
            gbuf_depth,
            sync::PIXEL_SHADING,
            access::DEPTH_STENCIL_READ,
            ResourceLayout::DepthStencilRead,
        ));
        p.writes.push(
            ResourceUsage::texture(
                hdr_color,
                sync::RENDER_TARGET,
                access::RENDER_TARGET,
                ResourceLayout::RenderTarget,
            )
            .with_discard(),
        );
        p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(hdr_color));
        p.estimated_gpu_us = 1200;
    }

    // 4 independent graphics passes to provide clean overlap headroom + clustering targets.
    for i in 0..4 {
        let pd = fg.new_pass(format!("DecalOverlay_{i}"), PassKind::Graphics);
        let p = fg.pass_mut(pd).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::PIXEL_SHADING, access::CONSTANT_BUFFER));
        p.estimated_gpu_us = 320;
    }

    // 4 additional GTA-like passes bringing total to exactly 50 passes.
    for name in [
        "VolumetricFog_Resolve",
        "Bloom_Downsample",
        "RT_Reflections_Compose",
        "Tonemap_LUT_Apply",
    ] {
        let px = fg.new_pass(name, PassKind::Graphics);
        let p = fg.pass_mut(px).unwrap();
        p.reads.push(ResourceUsage::texture(
            hdr_color,
            sync::PIXEL_SHADING,
            access::SHADER_RESOURCE,
            ResourceLayout::ShaderResource,
        ));
        p.estimated_gpu_us = 210;
    }

    // 16 sequential PostFX passes (16 * 16 MiB = 256 MiB unaliased -> 2 * 16 MiB = 32 MiB aliased!).
    let mut prev_rt = hdr_color;
    for (i, &rt) in postfx_rts.iter().enumerate() {
        let pp = fg.new_pass(format!("PostFx_{i}"), PassKind::Graphics);
        let p = fg.pass_mut(pp).unwrap();
        p.reads.push(ResourceUsage::texture(
            prev_rt,
            sync::PIXEL_SHADING,
            access::SHADER_RESOURCE,
            ResourceLayout::ShaderResource,
        ));
        p.writes.push(
            ResourceUsage::texture(
                rt,
                sync::RENDER_TARGET,
                access::RENDER_TARGET,
                ResourceLayout::RenderTarget,
            )
            .with_discard(),
        );
        if i % 2 == 0 {
            p.full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(rt));
        }
        p.estimated_gpu_us = 150;
        prev_rt = rt;
    }

    // Async consumer barrier test + final particles draw + UI compose + Present.
    let p_part_draw = fg.new_pass("DrawParticles", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_part_draw).unwrap();
        p.reads.push(ResourceUsage::buffer(particles_out, sync::VERTEX_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(async_bufs[1], sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(async_bufs[2], sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(async_bufs[3], sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.estimated_gpu_us = 250;
    }

    let p_copy = fg.new_pass("CopyExposureLog", PassKind::Copy);
    {
        let p = fg.pass_mut(p_copy).unwrap();
        p.reads.push(ResourceUsage::texture(
            prev_rt,
            sync::COPY,
            access::COPY_SOURCE,
            ResourceLayout::CopySource,
        ));
        p.writes.push(ResourceUsage::texture(
            backbuffer,
            sync::COPY,
            access::COPY_DEST,
            ResourceLayout::CopyDest,
        ));
        p.estimated_gpu_us = 60;
    }

    let p_ui = fg.new_pass("UI_Compose", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_ui).unwrap();
        p.writes.push(ResourceUsage::texture(
            backbuffer,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            ResourceLayout::RenderTarget,
        ));
        p.estimated_gpu_us = 110;
    }

    let p_pres = fg.new_pass("Present_Transition", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_pres).unwrap();
        p.reads.push(ResourceUsage::texture(
            backbuffer,
            sync::NONE,
            access::COMMON,
            ResourceLayout::Present,
        ));
        p.estimated_gpu_us = 20;
    }

    if dlss_rr_active {
        // Explicit annotation mirrors `W18A-6` check (alias_eligible already gates RGBA8 too).
        let _ = gbuf_albedo;
    }
    fg
}

#[test]
fn gta_50_pass_frame_compiles_and_verifies_under_50ms() {
    let fg = build_gta_50_pass_frame(false);
    assert_eq!(fg.passes.len(), 50);
    let t0 = Instant::now();
    let sched = fg.compile(&ScheduleConfig::default()).expect("compile ok");
    let metrics = NullGpuBackend::verify(&sched).expect("null-gpu verify ok");
    let elapsed = t0.elapsed();

    assert!(elapsed.as_millis() < 50, "expected <50 ms offline CI, got {elapsed:?}");
    assert_eq!(metrics.passes, 50);
    assert!(metrics.rar_elided > 0);
    assert!(metrics.alias_vram_saved_bytes > metrics.alias_unaliased_bytes / 2,
        "expected >50% transient alias savings, unaliased={} packed={} saved={}",
        metrics.alias_unaliased_bytes, metrics.alias_packed_bytes, metrics.alias_vram_saved_bytes);
    assert!(metrics.clears_elided > 0, "expected full-overwrite clears elided");
    assert!(metrics.clears_elided < metrics.clears_total, "non-overwrite passes must stay cleared");
}

#[test]
fn null_gpu_catches_injected_missing_raw_barrier() {
    let mut fg = FrameGraph::new();
    let rt = fg.add_transient_resource("RT", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10);
    let p0 = fg.new_pass("Write", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(rt, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p1 = fg.new_pass("Read", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().reads.push(ResourceUsage::texture(rt, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));

    let mut sched = fg.compile(&ScheduleConfig { enable_sync_split: false, ..Default::default() }).unwrap();
    assert!(NullGpuBackend::verify(&sched).is_ok());

    // Delete barrier before Read -> NullGpu MUST report missing RAW barrier + layout mismatch.
    sched.passes[1].pre_barriers.clear();
    let errs = NullGpuBackend::verify(&sched).expect_err("must detect missing barrier");
    assert!(errs.iter().any(|e| matches!(e, HazardError::MissingBarrier { .. })));
    assert!(errs.iter().any(|e| matches!(e, HazardError::LayoutMismatch { .. })));
}

#[test]
fn null_gpu_catches_uninitialized_read() {
    let mut fg = FrameGraph::new();
    let tex = fg.add_transient_resource("UninitTex", ResourceKind::TextureRtDs, dxgi_fmt::R16G16B16A16_FLOAT, 1 << 20, 64 << 10);
    let p0 = fg.new_pass("ReadBeforeWrite", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().reads.push(ResourceUsage::texture(tex, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
    let sched = fg.compile(&ScheduleConfig::default()).unwrap();
    let errs = NullGpuBackend::verify(&sched).expect_err("must catch uninit read");
    assert!(errs.iter().any(|e| matches!(e, HazardError::UninitializedRead { resource, .. } if *resource == tex)));
}

#[test]
fn null_gpu_catches_overlapping_alias_interval() {
    let mut fg = FrameGraph::new();
    let a = fg.add_transient_resource("A", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10);
    let b = fg.add_transient_resource("B", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10);
    let p0 = fg.new_pass("WriteA", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(a, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p1 = fg.new_pass("WriteB", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().writes.push(ResourceUsage::texture(b, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p2 = fg.new_pass("ReadBoth", PassKind::Graphics);
    fg.pass_mut(p2).unwrap().reads.push(ResourceUsage::texture(a, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
    fg.pass_mut(p2).unwrap().reads.push(ResourceUsage::texture(b, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));

    let mut sched = fg.compile(&ScheduleConfig::default()).unwrap();
    assert!(NullGpuBackend::verify(&sched).is_ok());

    // Force B onto A's live heap offset!
    sched.alias_placements[1].heap_index = sched.alias_placements[0].heap_index;
    sched.alias_placements[1].offset = sched.alias_placements[0].offset;
    let errs = NullGpuBackend::verify(&sched).expect_err("must catch overlapping live alias");
    assert!(errs.iter().any(|e| matches!(e, HazardError::OverlappingAlias { .. })));
}

#[test]
fn null_gpu_catches_illegal_war_no_access() {
    let mut fg = FrameGraph::new();
    let buf = fg.add_transient_resource("Buf", ResourceKind::Buffer, 0, 64 << 10, 64 << 10);
    let p0 = fg.new_pass("Init", PassKind::Compute);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::buffer(buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
    let p1 = fg.new_pass("Read", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().reads.push(ResourceUsage::buffer(buf, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
    let p2 = fg.new_pass("WriteWar", PassKind::Compute);
    fg.pass_mut(p2).unwrap().writes.push(ResourceUsage::buffer(buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));

    let mut sched = fg.compile(&ScheduleConfig::default()).unwrap();
    assert!(NullGpuBackend::verify(&sched).is_ok());

    // Inject forbidden `ACCESS_NO_ACCESS` on WAR barrier.
    if let Some(BarrierOp::Buffer(bb)) = sched.passes[2].pre_barriers.get_mut(0) {
        bb.access_before = access::NO_ACCESS;
    }
    let errs = NullGpuBackend::verify(&sched).expect_err("must catch illegal WAR NO_ACCESS");
    assert!(errs.iter().any(|e| matches!(e, HazardError::IllegalWarNoAccess { .. })));
}

#[test]
fn sync_split_hoists_across_independent_passes_and_verifies_symmetry() {
    let mut fg = FrameGraph::new();
    let rt = fg.add_transient_resource("MainRT", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);
    let ind = fg.add_transient_resource("Indep", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);

    let p0 = fg.new_pass("Producer", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(rt, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p1 = fg.new_pass("MidIndep0", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().writes.push(ResourceUsage::texture(ind, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p2 = fg.new_pass("Consumer", PassKind::Graphics);
    fg.pass_mut(p2).unwrap().reads.push(ResourceUsage::texture(rt, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));

    let sched = fg.compile(&ScheduleConfig { enable_clustering: false, enable_async_compute: false, ..Default::default() }).unwrap();
    let metrics = NullGpuBackend::verify(&sched).expect("split schedule valid");
    assert_eq!(metrics.sync_splits_hoisted, 1);

    let begin = match sched.passes[0].post_barriers[0] {
        BarrierOp::Texture(t) => t,
        _ => panic!("expected split begin"),
    };
    let end = match sched.passes[2].pre_barriers[0] {
        BarrierOp::Texture(t) => t,
        _ => panic!("expected split end"),
    };
    assert!(split_pair_legal(begin, end));

    // Dropping split End must fail verification cleanly.
    let mut broken = sched.clone();
    broken.passes[2].pre_barriers.clear();
    let errs = NullGpuBackend::verify(&broken).expect_err("unclosed split must fail");
    assert!(errs.iter().any(|e| matches!(e, HazardError::UnbalancedSplit { .. })));
}

#[test]
fn pass_clustering_reduces_subchsw_while_preserving_dependencies() {
    let mut fg = FrameGraph::new();
    let g_res = [
        fg.add_transient_resource("G0", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10),
        fg.add_transient_resource("G1", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10),
        fg.add_transient_resource("G2", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 1 << 20, 64 << 10),
    ];
    let c_res = [
        fg.add_transient_resource("C0", ResourceKind::Buffer, 0, 1 << 20, 64 << 10),
        fg.add_transient_resource("C1", ResourceKind::Buffer, 0, 1 << 20, 64 << 10),
        fg.add_transient_resource("C2", ResourceKind::Buffer, 0, 1 << 20, 64 << 10),
    ];
    for i in 0..3 {
        let pg = fg.new_pass(format!("Gfx_{i}"), PassKind::Graphics);
        fg.pass_mut(pg).unwrap().writes.push(ResourceUsage::texture(g_res[i], sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        let pc = fg.new_pass(format!("Cmp_{i}"), PassKind::Compute);
        fg.pass_mut(pc).unwrap().writes.push(ResourceUsage::buffer(c_res[i], sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
    }

    let sched = fg.compile(&ScheduleConfig { enable_async_compute: false, ..Default::default() }).unwrap();
    let metrics = NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(metrics.subchsw_before, 5);
    assert_eq!(metrics.subchsw_after, 1);
    assert_eq!(metrics.subchsw_saved, 4);
    assert!(metrics.go_idle_after < metrics.go_idle_before);
}

#[test]
fn async_compute_window_emits_fences_and_respects_cost_model_gate() {
    let mut fg = FrameGraph::new();
    let init_b = fg.add_persistent_resource("Init", ResourceKind::Buffer, 0, 64 << 10, ResourceLayout::Common);
    let c_buf = fg.add_transient_resource("CBuf", ResourceKind::Buffer, 0, 1 << 20, 64 << 10);
    let g_rt = fg.add_transient_resource("GRt", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);

    let p_pre = fg.new_pass("PreGfx", PassKind::Graphics);
    fg.pass_mut(p_pre).unwrap().reads.push(ResourceUsage::buffer(init_b, sync::VERTEX_SHADING, access::SHADER_RESOURCE));

    let p_cmp = fg.new_pass("CS_HeavyParticles", PassKind::Compute);
    {
        let p = fg.pass_mut(p_cmp).unwrap();
        p.reads.push(ResourceUsage::buffer(init_b, sync::COMPUTE_SHADING, access::SHADER_RESOURCE));
        p.writes.push(ResourceUsage::buffer(c_buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = 6;
        p.estimated_gpu_us = 800;
    }

    let p_ov = fg.new_pass("IndependentGfxOverlap", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_ov).unwrap();
        p.writes.push(ResourceUsage::texture(g_rt, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        p.estimated_gpu_us = 600;
    }

    let p_join = fg.new_pass("JoinConsumer", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_join).unwrap();
        p.reads.push(ResourceUsage::buffer(c_buf, sync::VERTEX_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::texture(g_rt, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
    }

    // With default cost model (`min_dispatches = 3`), offload happens with explicit fences!
    let cfg = ScheduleConfig { enable_clustering: false, ..Default::default() };
    let sched = fg.compile(&cfg).unwrap();
    let metrics = NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(metrics.async_windows, 1);
    assert_eq!(metrics.async_compute_passes, 1);
    assert_eq!(sched.passes[1].queue, PassKind::Compute);
    assert!(!sched.passes[0].post_fences.is_empty());
    assert!(!sched.passes[1].pre_fences.is_empty());
    assert!(!sched.passes[1].post_fences.is_empty());
    assert!(!sched.passes[3].pre_fences.is_empty());

    // Raising `min_dispatches` above 6 keeps the window on DIRECT cleanly!
    let gated_cfg = ScheduleConfig {
        enable_clustering: false,
        async_cost_model: AsyncCostModel {
            min_dispatches: 8,
            min_window_gpu_us: 120,
            fence_overhead_us: 45,
            allow_cross_submit_overlap: false,
        },
        ..Default::default()
    };
    let gated = fg.compile(&gated_cfg).unwrap();
    let gm = NullGpuBackend::verify(&gated).unwrap();
    assert_eq!(gm.async_windows, 0);
    assert_eq!(gm.async_blocked_cost_model, 1);
    assert_eq!(gated.passes[1].queue, PassKind::Graphics);
}

#[test]
fn transient_alias_coloring_saves_over_50_percent_vram() {
    let mut fg = FrameGraph::new();
    let mut prev = fg.add_transient_resource("Start", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 8 << 20, 64 << 10);
    let p0 = fg.new_pass("Seed", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(prev, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));

    for i in 0..9 {
        let next = fg.add_transient_resource(format!("Stage_{i}"), ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 8 << 20, 64 << 10);
        let pid = fg.new_pass(format!("StagePass_{i}"), PassKind::Graphics);
        let p = fg.pass_mut(pid).unwrap();
        p.reads.push(ResourceUsage::texture(prev, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.writes.push(ResourceUsage::texture(next, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        prev = next;
    }

    let sched = fg.compile(&ScheduleConfig::default()).unwrap();
    let metrics = NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(metrics.alias_unaliased_bytes, 80 << 20);
    assert_eq!(metrics.alias_packed_bytes, 16 << 20);
    assert_eq!(metrics.alias_vram_saved_bytes, 64 << 20); // 80% saved!
    assert!(metrics.alias_barriers_emitted >= 8);
}

#[test]
fn dlss_rr_gbuffer_rgba8_exclusion_prevents_aliasing() {
    let mut fg = FrameGraph::new();
    let rr_gbuf = fg.add_transient_resource("RR_Albedo", ResourceKind::TextureRtDs, dxgi_fmt::R8G8B8A8_UNORM, 4 << 20, 64 << 10);
    let other = fg.add_transient_resource("TempAfter", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 4 << 20, 64 << 10);
    let p0 = fg.new_pass("WriteRR", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(rr_gbuf, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p1 = fg.new_pass("WriteOther", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().writes.push(ResourceUsage::texture(other, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));

    let without_rr = fg.compile(&ScheduleConfig { dlss_rr_active: false, ..Default::default() }).unwrap();
    assert_eq!(without_rr.metrics.alias_packed_bytes, 4 << 20);

    let with_rr = fg.compile(&ScheduleConfig { dlss_rr_active: true, ..Default::default() }).unwrap();
    NullGpuBackend::verify(&with_rr).unwrap();
    assert_eq!(with_rr.metrics.alias_packed_bytes, 8 << 20);
    assert!(with_rr.alias_placements.iter().any(|p| p.resource == rr_gbuf && p.excluded_reason == ExclusionReason::DlssRrGbuffer));
}

#[test]
fn async_window_widens_alias_lifetimes_so_concurrent_passes_never_overlap() {
    let mut fg = FrameGraph::new();
    let c_tmp = fg.add_transient_resource("AsyncScratch", ResourceKind::Buffer, 0, 2 << 20, 64 << 10);
    let g_tmp = fg.add_transient_resource("GfxScratch", ResourceKind::Buffer, 0, 2 << 20, 64 << 10);

    let pc = fg.new_pass("CS_Async", PassKind::Compute);
    {
        let p = fg.pass_mut(pc).unwrap();
        p.writes.push(ResourceUsage::buffer(c_tmp, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = 4;
        p.estimated_gpu_us = 500;
    }
    let pg = fg.new_pass("Gfx_Concurrent", PassKind::Graphics);
    {
        let p = fg.pass_mut(pg).unwrap();
        p.writes.push(ResourceUsage::buffer(g_tmp, sync::RENDER_TARGET, access::UNORDERED_ACCESS));
        p.estimated_gpu_us = 500;
    }
    let p_end = fg.new_pass("JoinEnd", PassKind::Graphics);
    fg.pass_mut(p_end).unwrap().reads.push(ResourceUsage::buffer(c_tmp, sync::VERTEX_SHADING, access::SHADER_RESOURCE));
    fg.pass_mut(p_end).unwrap().reads.push(ResourceUsage::buffer(g_tmp, sync::PIXEL_SHADING, access::SHADER_RESOURCE));

    let sched = fg.compile(&ScheduleConfig { enable_clustering: false, ..Default::default() }).unwrap();
    NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(sched.metrics.async_windows, 1);
    let p_c = sched.alias_placements.iter().find(|p| p.resource == c_tmp).unwrap();
    let p_g = sched.alias_placements.iter().find(|p| p.resource == g_tmp).unwrap();
    assert!(p_c.offset + p_c.size <= p_g.offset || p_g.offset + p_g.size <= p_c.offset);
}

#[test]
fn full_overwrite_clear_elision_is_strictly_fail_closed() {
    let mut fg = FrameGraph::new();
    let r0 = fg.add_transient_resource("First", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);
    let r_good = fg.add_transient_resource("FullOverwrite", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);
    let r_bad = fg.add_transient_resource("BlendedPartial", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);

    let p0 = fg.new_pass("P0", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(r0, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));

    let p1 = fg.new_pass("P1_Good", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().writes.push(ResourceUsage::texture(r_good, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
    fg.pass_mut(p1).unwrap().full_overwrite_targets.push(FullOverwriteSpec::fullscreen_opaque(r_good));

    let p2 = fg.new_pass("P2_Bad", PassKind::Graphics);
    fg.pass_mut(p2).unwrap().writes.push(ResourceUsage::texture(r_bad, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
    fg.pass_mut(p2).unwrap().full_overwrite_targets.push(FullOverwriteSpec {
        blend_enabled: true,
        ..FullOverwriteSpec::fullscreen_opaque(r_bad)
    });

    let sched = fg.compile(&ScheduleConfig { enable_clustering: false, ..Default::default() }).unwrap();
    let metrics = NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(metrics.clears_total, 2);
    assert_eq!(metrics.clears_elided, 1);
    assert_eq!(sched.passes[1].clears_elided, vec![r_good]);
    assert_eq!(sched.passes[2].clears_required, vec![r_bad]);
}

#[test]
fn binary_bcrg_trace_round_trip_and_crc_tamper_detection() {
    let fg = build_gta_50_pass_frame(true);
    let bytes = encode_trace(&fg);
    let decoded = decode_trace(&bytes).expect("decode valid trace");
    assert_eq!(decoded.passes.len(), fg.passes.len());
    assert_eq!(decoded.resources.len(), fg.resources.len());

    let (_, metrics) = replay_trace(&bytes, &ScheduleConfig { dlss_rr_active: true, ..Default::default() })
        .expect("replay trace ok");
    assert_eq!(metrics.passes, fg.passes.len());

    // Tamper 1 payload byte -> CRC32 must reject!
    let mut corrupt = bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x5A;
    assert!(replay_trace(&corrupt, &ScheduleConfig::default()).is_err());
}

#[test]
fn rar_elision_drops_redundant_same_layout_reads_and_preserves_subresource_ranges() {
    let mut fg = FrameGraph::new();
    let tex = fg.add_transient_resource("Tex", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, 2 << 20, 64 << 10);
    let p0 = fg.new_pass("Prod", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(tex, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let p1 = fg.new_pass("Read1", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().reads.push(ResourceUsage::texture(tex, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
    let p2 = fg.new_pass("Read2", PassKind::Graphics);
    fg.pass_mut(p2).unwrap().reads.push(ResourceUsage::texture(tex, sync::VERTEX_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));

    let sched = fg.compile(&ScheduleConfig { enable_sync_split: false, ..Default::default() }).unwrap();
    let metrics = NullGpuBackend::verify(&sched).unwrap();
    assert_eq!(metrics.rar_elided, 1);
    assert!(sched.passes[2].pre_barriers.is_empty());

    // Verify subresource range helper sanity.
    assert!(SubresourceRange::ALL.covers(SubresourceRange::single(0, 0)));
    assert!(!SubresourceRange::single(0, 0).overlaps(SubresourceRange::single(1, 0)));
}

#[test]
fn full_frame_pod_async_windows_route_disjoint_compute_and_block_conflicts() {
    let t0 = Instant::now();
    let mut fg = FrameGraph::new();
    let mib = |n: u64| n << 20;

    let scene_cb = fg.add_persistent_resource("SceneCB", ResourceKind::Buffer, 0, mib(1), ResourceLayout::Common);
    let gbuf_rt = fg.add_transient_resource("GBuf_RT", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(8), 64 << 10);
    let gfx_indep = fg.add_transient_resource("Gfx_Indep", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(8), 64 << 10);
    let backbuffer = fg.add_persistent_resource("Backbuffer", ResourceKind::TextureRtDs, dxgi_fmt::R8G8B8A8_UNORM, mib(8), ResourceLayout::Present);

    let particles = fg.add_transient_resource("CS_UpdateParticles_Out", ResourceKind::Buffer, 0, mib(2), 64 << 10);
    let irradiance = fg.add_transient_resource("CS_IrradianceCache_Out", ResourceKind::Buffer, 0, mib(2), 64 << 10);
    let blas = fg.add_transient_resource("RT_BLAS_Scratch", ResourceKind::Buffer, 0, mib(4), 64 << 10);
    let decomp = fg.add_transient_resource("FN2_IO1_GpuDecomp_Out", ResourceKind::Buffer, 0, mib(4), 64 << 10);
    let l2_conflict = fg.add_transient_resource("L2_Conflict_Buf", ResourceKind::Buffer, 0, mib(4), 64 << 10);

    // 0: Graphics G-buffer producer.
    let p_gbuf = fg.new_pass("GBuffer_Pass", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_gbuf).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::ALL_SHADING, access::CONSTANT_BUFFER));
        p.writes.push(ResourceUsage::texture(gbuf_rt, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.estimated_gpu_us = 900;
    }
    // 1..=4: Disjoint heavy compute window (all 4 target passes).
    for (name, buf, us, dispatches) in [
        ("CS_UpdateParticles", particles, 1170u32, 4u32),
        ("CS_IrradianceCache_GatherVBuffer", irradiance, 2670, 6),
        ("RT_BLAS_Build", blas, 1290, 3),
        ("FN2_IO1_GpuDecomp", decomp, 420, 4),
    ] {
        let pc = fg.new_pass(name, PassKind::Compute);
        let p = fg.pass_mut(pc).unwrap();
        p.reads.push(ResourceUsage::buffer(scene_cb, sync::COMPUTE_SHADING, access::CONSTANT_BUFFER));
        p.writes.push(ResourceUsage::buffer(buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = dispatches;
        p.estimated_gpu_us = us;
        p.allow_async = true;
    }
    // 5: Independent graphics pass providing overlap window on DIRECT.
    let p_indep = fg.new_pass("Shadow_Overlap", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_indep).unwrap();
        p.writes.push(ResourceUsage::texture(gfx_indep, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget).with_discard());
        p.estimated_gpu_us = 1800;
    }
    // 6: Hazard/L2-conflicting compute pass sharing `gbuf_rt` directly with the next pass
    //    AND marked `allow_async = false` (L2/bandwidth contention gate).
    let p_l2 = fg.new_pass("CS_L2_BandwidthConflict", PassKind::Compute);
    {
        let p = fg.pass_mut(p_l2).unwrap();
        p.reads.push(ResourceUsage::texture(gbuf_rt, sync::COMPUTE_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.writes.push(ResourceUsage::buffer(l2_conflict, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = 8;
        p.estimated_gpu_us = 950;
        p.allow_async = false;
    }
    // 7: Final compose waiting on all compute outputs + overlapping graphics pass.
    let p_final = fg.new_pass("DeferredCompose", PassKind::Graphics);
    {
        let p = fg.pass_mut(p_final).unwrap();
        p.reads.push(ResourceUsage::texture(gfx_indep, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.reads.push(ResourceUsage::buffer(particles, sync::VERTEX_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(irradiance, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(blas, sync::RAYTRACING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(decomp, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.reads.push(ResourceUsage::buffer(l2_conflict, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.writes.push(ResourceUsage::texture(backbuffer, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        p.estimated_gpu_us = 600;
    }

    let sched = fg.compile(&ScheduleConfig { enable_clustering: false, ..Default::default() }).expect("compile ok");
    let metrics = NullGpuBackend::verify(&sched).expect("null-gpu verify ok");
    assert!(t0.elapsed().as_millis() < 50);
    assert_eq!(metrics.async_windows, 1);
    assert_eq!(metrics.async_compute_passes, 4);
    for slot in 1..=4 {
        assert_eq!(sched.passes[slot].queue, PassKind::Compute, "disjoint compute must route to COMPUTE");
        assert_eq!(sched.passes[slot].async_window, Some(0));
    }
    assert_eq!(sched.passes[5].queue, PassKind::Graphics, "overlap pass stays on DIRECT");
    assert_eq!(sched.passes[6].queue, PassKind::Graphics, "L2-conflicting compute stays serialized on DIRECT");
    assert_eq!(sched.passes[6].async_window, None);
    assert!(!sched.passes[0].post_fences.is_empty());
    assert!(!sched.passes[1].pre_fences.is_empty());
    assert!(!sched.passes[4].post_fences.is_empty());
    // Join wait sits on slot 6 (immediately after overlapped Graphics slot 5, before L2-conflicting compute continues on DIRECT).
    assert!(!sched.passes[6].pre_fences.is_empty());
}

#[test]
fn backward_async_overlap_after_clustering_stays_verified_and_preserves_alias_space() {
    let mut fg = FrameGraph::new();
    let mib = |n: u64| n << 20;
    let g_pre = fg.add_transient_resource("G_Pre", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(4), 64 << 10);
    let g_ov = fg.add_transient_resource("G_Overlap", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(4), 64 << 10);
    let c_buf = fg.add_transient_resource("C_Async", ResourceKind::Buffer, 0, mib(4), 64 << 10);
    let g_end = fg.add_persistent_resource("G_End", ResourceKind::TextureRtDs, dxgi_fmt::R8G8B8A8_UNORM, mib(4), ResourceLayout::Present);

    let p0 = fg.new_pass("SeedGfx", PassKind::Graphics);
    fg.pass_mut(p0).unwrap().writes.push(ResourceUsage::texture(g_pre, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    fg.pass_mut(p0).unwrap().estimated_gpu_us = 200;

    let p1 = fg.new_pass("IndepGfx", PassKind::Graphics);
    fg.pass_mut(p1).unwrap().writes.push(ResourceUsage::texture(g_ov, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    fg.pass_mut(p1).unwrap().estimated_gpu_us = 700;

    // Placed AFTER `IndepGfx`: only backward overlap matches!
    let p2 = fg.new_pass("CS_Backward", PassKind::Compute);
    {
        let p = fg.pass_mut(p2).unwrap();
        p.writes.push(ResourceUsage::buffer(c_buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = 4;
        p.estimated_gpu_us = 600;
        p.allow_async = true;
    }

    let p3 = fg.new_pass("ConsumeAll", PassKind::Graphics);
    {
        let p = fg.pass_mut(p3).unwrap();
        p.reads.push(ResourceUsage::texture(g_pre, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.reads.push(ResourceUsage::texture(g_ov, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        p.reads.push(ResourceUsage::buffer(c_buf, sync::PIXEL_SHADING, access::SHADER_RESOURCE));
        p.writes.push(ResourceUsage::texture(g_end, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    }

    let sched = fg.compile(&ScheduleConfig { enable_clustering: false, ..Default::default() }).expect("compile ok");
    let metrics = NullGpuBackend::verify(&sched).expect("backward overlap valid");
    assert_eq!(metrics.async_windows, 1);
    assert_eq!(sched.passes[2].queue, PassKind::Compute);
    assert!(sched.async_windows[0].overlap_end < sched.async_windows[0].first_slot);
    // Transient `c_buf` and `g_ov` must NOT alias each other across backward overlap!
    let pc = sched.alias_placements.iter().find(|p| p.resource == c_buf).unwrap();
    let pg = sched.alias_placements.iter().find(|p| p.resource == g_ov).unwrap();
    assert!(pc.offset + pc.size <= pg.offset || pg.offset + pg.size <= pc.offset);

    // Verify `cluster_passes` preserves non-zero `alias_space` ordering strictly!
    let mut fg_alias = FrameGraph::new();
    let a = fg_alias.add_transient_resource("AliasA", ResourceKind::Buffer, 0, mib(1), 64 << 10);
    let b = fg_alias.add_transient_resource("AliasB", ResourceKind::Buffer, 0, mib(1), 64 << 10);
    let c = fg_alias.add_transient_resource("IndepC", ResourceKind::TextureRtDs, dxgi_fmt::R11G11B10_FLOAT, mib(1), 64 << 10);
    let mut ua = ResourceUsage::buffer(a, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS);
    ua.alias_space = 7;
    let mut ub = ResourceUsage::buffer(b, sync::PIXEL_SHADING, access::SHADER_RESOURCE);
    ub.alias_space = 7;
    let q0 = fg_alias.new_pass("AliasWrite", PassKind::Compute);
    fg_alias.pass_mut(q0).unwrap().writes.push(ua);
    let q1 = fg_alias.new_pass("AliasRead", PassKind::Graphics);
    fg_alias.pass_mut(q1).unwrap().reads.push(ub);
    let q2 = fg_alias.new_pass("GfxOther", PassKind::Graphics);
    fg_alias.pass_mut(q2).unwrap().writes.push(ResourceUsage::texture(c, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
    let clustered = larp_rendergraph::cluster_passes(&fg_alias.passes);
    let pos_w = clustered.order.iter().position(|&i| i == 0).unwrap();
    let pos_r = clustered.order.iter().position(|&i| i == 1).unwrap();
    assert!(pos_w < pos_r, "alias_space conflict must stay serialized, got order={:?}", clustered.order);
}

#[test]
fn cross_submit_pure_compute_window_verifies_on_null_gpu_for_heavy_async_passes() {
    let mut fg = FrameGraph::new();
    let particles = fg.add_transient_resource("CS_UpdateParticles_Out", ResourceKind::Buffer, 0, 2 << 20, 64 << 10);
    let blas = fg.add_transient_resource("RT_BLAS_Build_Out", ResourceKind::Buffer, 0, 4 << 20, 64 << 10);

    let p0 = fg.new_pass("CS_UpdateParticles", PassKind::Compute);
    {
        let p = fg.pass_mut(p0).unwrap();
        p.writes.push(ResourceUsage::buffer(particles, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS));
        p.dispatch_count = 1;
        p.estimated_gpu_us = 350;
        p.allow_async = true;
    }
    let p1 = fg.new_pass("RT_BLAS_Build", PassKind::Compute);
    {
        let p = fg.pass_mut(p1).unwrap();
        p.writes.push(ResourceUsage::buffer(blas, sync::BUILD_RTAS, access::RTAS_WRITE));
        p.dispatch_count = 1;
        p.estimated_gpu_us = 450;
        p.allow_async = true;
    }

    // Without cross-submit overlap, pure-compute micro-submit has 0 intra-submit Graphics overlap.
    let strict = fg.compile(&ScheduleConfig::default()).unwrap();
    assert_eq!(strict.metrics.async_windows, 0);

    // With cross-submit overlap enabled, pure-compute batch verifies cleanly with 0 dangling fences.
    let cross_cfg = ScheduleConfig {
        async_cost_model: AsyncCostModel {
            min_dispatches: 2,
            min_window_gpu_us: 0,
            fence_overhead_us: 0,
            allow_cross_submit_overlap: true,
        },
        ..Default::default()
    };
    let sched = fg.compile(&cross_cfg).unwrap();
    let metrics = NullGpuBackend::verify(&sched).expect("cross-submit pure compute schedule valid");
    assert_eq!(metrics.async_windows, 1);
    assert_eq!(metrics.async_compute_passes, 2);
    assert_eq!(sched.passes[0].queue, PassKind::Compute);
    assert_eq!(sched.passes[1].queue, PassKind::Compute);
}
