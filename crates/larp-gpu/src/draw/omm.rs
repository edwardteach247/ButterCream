//! Opacity Micromap (OMM) alpha-texture/sampler inspection, IA input selection,
//! TLS vertex deduplication, and source capture helpers (`V4-D1`).

use super::*;

impl State {
    /// Resolves the pixel shader's alpha texture (named table SRVs, root-indexed
    /// table SRVs, or bindless resource-heap indices in root constants / CBVs) and
    /// whether its foliage sampler prefers `CLAMP` over `WRAP`.
    #[cold]
    #[inline(never)]
    pub(super) fn resolve_omm_ps_alpha(
        &self,
        ps: &crate::pipeline::host::Stage,
        view_heap: &crate::descriptor::Heap,
        host_heap: &crate::descriptor::host::HostHeap,
    ) -> Option<(usize, std::sync::Arc<crate::resource::HostTexture>, u64, bool)> {
        use crate::rt::omm;

        const TARGET_DEPTH_UNORDERED: u32 = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32;

        let try_handle = |handle: u64| -> Option<(usize, std::sync::Arc<crate::resource::HostTexture>, u64)> {
            let raw_view = crate::descriptor::view(handle)?;
            let view = crate::descriptor::host::placed_texture(&raw_view).unwrap_or(raw_view);
            let View::Shader(res_id, _) = view else {
                return None;
            };
            if res_id == 0 || self.depth == res_id || self.targets.contains(&res_id) {
                return None;
            }
            let tex = crate::resource::host_copy_made(res_id as This)?;
            if tex.rest().is_some() || (tex.flags() & TARGET_DEPTH_UNORDERED) != 0 {
                return None;
            }
            // SAFETY: live shared host texture copy retained by `Arc`.
            let desc = unsafe { tex.texture.GetDesc() };
            if desc.Width < 2 || desc.Height < 2 {
                return None;
            }
            let srv_fmt = omm::validate_texture2d_srv_desc(&desc)?;
            if !omm_format_has_alpha(srv_fmt) {
                return None;
            }
            Some((res_id, tex, handle))
        };

        let mut picked: Option<(usize, std::sync::Arc<crate::resource::HostTexture>, u64)> = None;
        'tables: for table_plan in &ps.plan.tables {
            let Some(&Root::Table(table)) = self.graphics.get(usize::from(table_plan.slot)) else {
                continue;
            };
            for (k, named) in table_plan.named.iter().enumerate() {
                let k32 = k as u32;
                if named.is_none() || k32 >= LIST_MOST {
                    continue;
                }
                if let Some(hit) = try_handle(table + u64::from(k32) * 32) {
                    picked = Some(hit);
                    break 'tables;
                }
            }
            for index in &table_plan.indexed {
                let k32 = self.indexed_entry(false, index);
                if k32 >= LIST_MOST {
                    continue;
                }
                if let Some(hit) = try_handle(table + u64::from(k32) * 32) {
                    picked = Some(hit);
                    break 'tables;
                }
            }
        }

        let ps_t = ps.translated();
        if picked.is_none() {
            let ps_bindless = ps.plan.tables.iter().any(|tp| tp.every_slot)
                || ps_t.used.iter().any(|u| u.root == RootType::ResourceHeap);
            if ps_bindless {
                let max_slots = host_heap.count();
                let mut words = [0u32; 64];
                let mut words_len = 0usize;
                for u in &ps_t.used {
                    if words_len >= words.len() {
                        break;
                    }
                    if u.root == RootType::Constants {
                        if let Some(Root::Constants) = self.graphics.get(usize::from(u.slot))
                            && let Some(rc) = self.root_constants[0].get(usize::from(u.slot))
                        {
                            for &w in rc.as_slice() {
                                if words_len >= words.len() {
                                    break;
                                }
                                words[words_len] = w;
                                words_len += 1;
                            }
                        }
                    } else if u.root == RootType::Table
                        && u.kind == ResourceType::Cbv
                        && let Some(&Root::Table(table_va)) = self.graphics.get(usize::from(u.slot))
                        && let Some(View::Constant(addr, size)) =
                            crate::descriptor::view(table_va + u64::from(u.table_offset_dwords) * 4)
                    {
                        let mut bytes = [0u8; 256];
                        let n = (usize::try_from(size).unwrap_or(256).min(bytes.len())) & !3;
                        if n > 0 && crate::host::read_into(addr as *const u8, &mut bytes[..n]) {
                            for chunk in bytes[..n].chunks_exact(4) {
                                if words_len >= words.len() {
                                    break;
                                }
                                words[words_len] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                words_len += 1;
                            }
                        }
                    }
                }
                let mut seen = [0u32; 32];
                let mut seen_len = 0usize;
                for &w in &words[..words_len] {
                    if w == 0 || w >= max_slots || seen[..seen_len].contains(&w) {
                        continue;
                    }
                    if seen_len >= seen.len() {
                        break;
                    }
                    seen[seen_len] = w;
                    seen_len += 1;
                    if let Some(handle) = view_heap.handle(w)
                        && let Some(hit) = try_handle(handle)
                    {
                        picked = Some(hit);
                        break;
                    }
                }
            }
        }

        let (alpha_res, alpha_tex, alpha_handle) = picked?;
        let mut table_modes = [0u32; 16];
        let mut table_modes_len = 0usize;
        for u in &ps_t.used {
            if u.kind != ResourceType::Sampler || u.root != RootType::Table {
                continue;
            }
            if table_modes_len + 2 > table_modes.len() {
                break;
            }
            let Some(&Root::Table(table)) = self.graphics.get(usize::from(u.slot)) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                continue;
            };
            let (addr_u, addr_v) = match view {
                View::Sampler(words) => (words[1], words[2]),
                View::ConsoleSampler(words) => {
                    let desc = crate::sampler::console(&words, false);
                    (desc.AddressU.0 as u32, desc.AddressV.0 as u32)
                }
                _ => continue,
            };
            table_modes[table_modes_len] = addr_u;
            table_modes[table_modes_len + 1] = addr_v;
            table_modes_len += 2;
        }
        let sampler_clamp = omm_ps_prefers_clamp(
            &ps_t.host.static_samplers,
            ps_t.host.global_samplers_mask,
            &table_modes[..table_modes_len],
        );
        Some((alpha_res, alpha_tex, alpha_handle, sampler_clamp))
    }

    /// Extracts optional per-pixel-shader CBV alpha-cutoff/UV parameters for OMM
    /// capture (`V6-B3`), scanning promoted `SLOT_DIRECT_BASE` CBVs first and
    /// performing zero guest memory reads when no CBV hint is registered for `ps`.
    pub(super) fn resolve_omm_ps_alpha_params(
        &self,
        ps: &crate::pipeline::host::Stage,
        fallback_uv_offset: u32,
        uv_elem_bytes: u32,
        uv_stride: u32,
    ) -> crate::rt::omm::AlphaMaterialParams {
        use crate::rt::omm;

        let ps_hash_lo = u64::from_str_radix(&ps.shader.hash, 16).unwrap_or(0);
        if omm::cbv_alpha_hint(ps_hash_lo).is_none() {
            return omm::extract_cbv_alpha_params(
                ps_hash_lo,
                &[],
                fallback_uv_offset,
                uv_elem_bytes,
                uv_stride,
            );
        }
        let mut bytes = [0u8; 256];
        let mut n = 0usize;
        // Prefer promoted `SLOT_DIRECT_BASE` CBV bindings when available.
        let mut direct_bindings = Vec::with_capacity(ps.plan.direct.len());
        for d in &ps.plan.direct {
            let is_cbv = self
                .graphics
                .get(usize::from(d.table_param))
                .and_then(|r| match r {
                    Root::Table(table) => crate::descriptor::view(table + u64::from(d.entry) * 32),
                    _ => None,
                })
                .is_some_and(|v| matches!(v, View::Constant(..)));
            if is_cbv {
                direct_bindings.push(omm::DirectRootBinding::from_direct_constant(*d, true));
            }
        }
        let scan_plan = omm::collect_direct_base_scan_targets(&direct_bindings);
        for b in &scan_plan.alpha_cbvs {
            if let Some(&Root::Table(table_va)) = self.graphics.get(usize::from(b.table_param))
                && let Some(View::Constant(addr, size)) =
                    crate::descriptor::view(table_va + u64::from(b.entry) * 32)
            {
                let len = usize::try_from(size).unwrap_or(bytes.len()).min(bytes.len());
                if len > 0 && crate::host::read_into(addr as *const u8, &mut bytes[..len]) {
                    n = len;
                    break;
                }
            }
        }
        if n == 0 {
            let ps_t = ps.translated();
            for u in &ps_t.used {
                if u.root == RootType::Table
                    && u.kind == ResourceType::Cbv
                    && let Some(&Root::Table(table_va)) = self.graphics.get(usize::from(u.slot))
                    && let Some(View::Constant(addr, size)) =
                        crate::descriptor::view(table_va + u64::from(u.table_offset_dwords) * 4)
                {
                    let len = usize::try_from(size).unwrap_or(bytes.len()).min(bytes.len());
                    if len > 0 && crate::host::read_into(addr as *const u8, &mut bytes[..len]) {
                        n = len;
                        break;
                    }
                }
            }
        }
        omm::extract_cbv_alpha_params(
            ps_hash_lo,
            &bytes[..n],
            fallback_uv_offset,
            uv_elem_bytes,
            uv_stride,
        )
    }

    /// `V5-B1` mesh-shader and bindless/vertexless foliage OMM capture: extracts
    /// geometry/vertex/index SRV buffer spans (root SRVs, named + indexed table
    /// SRVs, and bindless root-constant slots) and registers position spans ->
    /// UV/alpha-texture/sampler mappings with `rt/omm.rs`.
    #[cold]
    #[inline(never)]
    pub(super) fn capture_mesh_omm_source_cold(&mut self, p: &HostPipeline, is_mesh: bool) {
        use crate::rt::omm;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

        const MAX_MESH_BUFS_PER_DRAW: usize = 24;
        let view_heap_this = self.heaps[0];
        let view_heap = (view_heap_this != 0).then(|| crate::descriptor::heap(view_heap_this as This));
        let host_heap = view_heap.and_then(|h| h.host());

        let mut spans: [omm::MeshGeomSpan; MAX_MESH_BUFS_PER_DRAW] = [omm::MeshGeomSpan {
            title_va: 0,
            len_bytes: 0,
            dxgi_fmt: 0,
            stride: 0,
            is_raw: false,
        }; MAX_MESH_BUFS_PER_DRAW];
        let mut span_len = 0usize;

        let push_span = |spans: &mut [omm::MeshGeomSpan; MAX_MESH_BUFS_PER_DRAW],
                         span_len: &mut usize,
                         cand: omm::MeshGeomSpan| {
            if cand.title_va == 0 || cand.len_bytes == 0 {
                return;
            }
            for cur in &mut spans[..*span_len] {
                if cur.title_va == cand.title_va {
                    if cur.stride == 0 && cand.stride > 0 {
                        cur.stride = cand.stride;
                        cur.is_raw = cand.is_raw;
                    } else if cur.is_raw && !cand.is_raw && cand.stride > 0 {
                        cur.stride = cand.stride;
                        cur.is_raw = false;
                    }
                    if cur.dxgi_fmt == 0 && cand.dxgi_fmt > 0 {
                        cur.dxgi_fmt = cand.dxgi_fmt;
                    }
                    if cand.len_bytes > cur.len_bytes {
                        cur.len_bytes = cand.len_bytes;
                    }
                    return;
                }
            }
            if *span_len < MAX_MESH_BUFS_PER_DRAW {
                spans[*span_len] = cand;
                *span_len += 1;
            }
        };

        if !is_mesh && p.slots != 0 {
            let mut rem = p.slots;
            while rem != 0 {
                let slot = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let dxgi_fmt = p
                    .inputs
                    .iter()
                    .find(|e| e.slot as usize == slot && !e.per_instance)
                    .map_or(0, |e| e.format);
                push_span(
                    &mut spans,
                    &mut span_len,
                    omm::MeshGeomSpan {
                        title_va: v.address,
                        len_bytes: u64::from(v.size),
                        dxgi_fmt,
                        stride: v.stride,
                        is_raw: false,
                    },
                );
            }
        }

        let target_stage = if is_mesh { "mesh" } else { "vertex" };
        for stage in p.stages.iter().filter(|s| s.shader.stage == target_stage) {
            let (regular_srvs, direct_srvs) = omm::partition_direct_root_slots(&stage.root_srvs);
            for (slot, _) in regular_srvs {
                if let Some(&Root::View(addr, size)) = self.graphics.get(usize::from(slot))
                    && addr != 0
                {
                    let len = if size > 0 {
                        size
                    } else {
                        self.memo
                            .find_ref(addr, 1, Asker::RootSrv)
                            .map_or(0, |s| s.left(addr))
                    };
                    if len > 0 {
                        push_span(
                            &mut spans,
                            &mut span_len,
                            omm::MeshGeomSpan {
                                title_va: addr,
                                len_bytes: len,
                                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                                stride: 4,
                                is_raw: true,
                            },
                        );
                    }
                }
            }
            if !direct_srvs.is_empty() && !stage.plan.direct.is_empty() {
                let mut direct_bindings = Vec::with_capacity(direct_srvs.len());
                for (slot, _) in direct_srvs {
                    if let Some(&d) = find_direct_constant(&stage.plan, slot) {
                        let is_cbv = self
                            .graphics
                            .get(usize::from(d.table_param))
                            .and_then(|r| match r {
                                Root::Table(table) => {
                                    crate::descriptor::view(table + u64::from(d.entry) * 32)
                                }
                                _ => None,
                            })
                            .is_some_and(|v| matches!(v, View::Constant(..)));
                        direct_bindings.push(omm::DirectRootBinding::from_direct_constant(d, is_cbv));
                    }
                }
                let scan_plan = omm::collect_direct_base_scan_targets(&direct_bindings);
                for b in &scan_plan.geometry_srvs {
                    if let Some(&Root::Table(table)) = self.graphics.get(usize::from(b.table_param))
                        && let Some(view) = crate::descriptor::view(table + u64::from(b.entry) * 32)
                        && let Some((addr, len, dxgi_fmt, stride, is_raw)) =
                            omm_inspect_buffer_view(&view)
                    {
                        push_span(
                            &mut spans,
                            &mut span_len,
                            omm::MeshGeomSpan {
                                title_va: addr,
                                len_bytes: len,
                                dxgi_fmt,
                                stride,
                                is_raw,
                            },
                        );
                    }
                }
            }
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = self.graphics.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                for (k, named) in table_plan.named.iter().enumerate() {
                    let k32 = k as u32;
                    if named.is_none() || k32 >= LIST_MOST {
                        continue;
                    }
                    let Some(view) = crate::descriptor::view(table + u64::from(k32) * 32) else {
                        continue;
                    };
                    if let Some((addr, len, dxgi_fmt, view_stride, is_raw)) = omm_inspect_buffer_view(&view) {
                        let stride = if view_stride > 0 {
                            view_stride
                        } else {
                            table_plan
                                .used
                                .iter()
                                .find(|u| u.kind == ResourceType::Srv && u.table_offset_dwords / 8 == k32)
                                .map_or(0, |u| u.stride)
                        };
                        push_span(
                            &mut spans,
                            &mut span_len,
                            omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                        );
                    }
                }
                for index in &table_plan.indexed {
                    let k32 = self.indexed_entry(false, index);
                    if k32 >= LIST_MOST {
                        continue;
                    }
                    let Some(view) = crate::descriptor::view(table + u64::from(k32) * 32) else {
                        continue;
                    };
                    if let Some((addr, len, dxgi_fmt, stride, is_raw)) = omm_inspect_buffer_view(&view) {
                        push_span(
                            &mut spans,
                            &mut span_len,
                            omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                        );
                    }
                }
            }
            let st_t = stage.translated();
            let geom_bindless = stage.plan.tables.iter().any(|tp| tp.every_slot)
                || st_t.used.iter().any(|u| u.root == RootType::ResourceHeap);
            if geom_bindless
                && let (Some(vh), Some(hh)) = (view_heap, host_heap)
            {
                let max_slots = hh.count();
                let mut seen = [0u32; 24];
                let mut seen_len = 0usize;
                for (slot, root) in self.graphics.iter().enumerate() {
                    if !matches!(root, Root::Constants) {
                        continue;
                    }
                    let Some(rc) = self.root_constants[0].get(slot) else {
                        continue;
                    };
                    for &w in rc.as_slice() {
                        if w == 0 || w >= max_slots || seen[..seen_len].contains(&w) {
                            continue;
                        }
                        if seen_len >= seen.len() {
                            break;
                        }
                        seen[seen_len] = w;
                        seen_len += 1;
                        if let Some(handle) = vh.handle(w)
                            && let Some(view) = crate::descriptor::view(handle)
                            && let Some((addr, len, dxgi_fmt, stride, is_raw)) = omm_inspect_buffer_view(&view)
                        {
                            push_span(
                                &mut spans,
                                &mut span_len,
                                omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                            );
                        }
                    }
                }
            }
        }

        if span_len == 0 {
            return;
        }
        let spans_slice = &spans[..span_len];
        for s in spans_slice {
            omm_note_observed_buf_cached(
                s.title_va,
                s.len_bytes,
                s.dxgi_fmt,
                if s.is_raw { 0 } else { s.stride },
                is_mesh,
            );
        }

        let Some(ps) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        let (Some(view_heap), Some(host_heap)) = (view_heap, host_heap) else {
            return;
        };
        let Some((uv_idx, uv_fmt)) = omm::pick_mesh_uv_index(spans_slice) else {
            return;
        };
        let uv_span = spans_slice[uv_idx];
        let uv_elem_bytes: u64 = if uv_fmt == omm::bake::UvFormat::F32x2 { 8 } else { 4 };
        if u64::from(uv_span.stride) < uv_elem_bytes || uv_span.len_bytes < uv_elem_bytes {
            return;
        }
        let Some(uv_shadow) = self
            .memo
            .find_ref(uv_span.title_va, uv_span.len_bytes.max(1), Asker::TableView)
            .cloned()
        else {
            return;
        };
        let uv_backed = uv_span.len_bytes.min(uv_shadow.left(uv_span.title_va));
        if uv_backed < 4 || uv_backed < uv_elem_bytes || uv_backed < u64::from(uv_span.stride) {
            return;
        }
        let uv_gpu_va = uv_shadow.gpu(uv_span.title_va);
        if uv_gpu_va == 0 {
            return;
        }
        let Some((alpha_res, alpha_tex, alpha_handle, sampler_clamp)) =
            self.resolve_omm_ps_alpha(ps, view_heap, host_heap)
        else {
            return;
        };
        let alpha_srv = view_heap
            .index(alpha_handle)
            .map_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }, |idx| host_heap.gpu_handle(idx));

        let pos_stride_hint = spans_slice
            .iter()
            .enumerate()
            .find_map(|(i, s)| {
                (omm::is_mesh_position_span(spans_slice, i, uv_idx) && !s.is_raw && s.stride > 0)
                    .then_some(s.stride)
            })
            .unwrap_or(0);
        let mat_params = self.resolve_omm_ps_alpha_params(ps, 0, uv_elem_bytes as u32, uv_span.stride);
        let generation = omm::mix_material_params_into_generation(
            omm_source_generation(
                pos_stride_hint,
                uv_span.title_va,
                uv_gpu_va,
                uv_backed,
                uv_span.stride,
                mat_params.uv_offset,
                uv_fmt as u32,
                alpha_res,
                alpha_tex.texture.as_raw() as usize,
                alpha_srv.ptr,
                sampler_clamp,
            ),
            &mat_params,
        );

        let mut any_pos = false;
        let mut all_tls_hit = true;
        for (i, s) in spans_slice.iter().enumerate() {
            if !omm::is_mesh_position_span(spans_slice, i, uv_idx) {
                continue;
            }
            any_pos = true;
            if !omm_tls_vertex_hit(s.title_va, generation) {
                all_tls_hit = false;
                break;
            }
        }
        if !any_pos || all_tls_hit {
            return;
        }

        let mut all_reg_hit = true;
        for (i, s) in spans_slice.iter().enumerate() {
            if !omm::is_mesh_position_span(spans_slice, i, uv_idx) {
                continue;
            }
            if !omm::has_vertex_source(s.title_va, generation) {
                all_reg_hit = false;
                break;
            }
        }
        if all_reg_hit {
            for (i, s) in spans_slice.iter().enumerate() {
                if omm::is_mesh_position_span(spans_slice, i, uv_idx) {
                    omm_tls_vertex_store(s.title_va, generation);
                }
            }
            return;
        }

        let source = omm::AlphaSource {
            uv_gpu_va,
            uv_buf_bytes: uv_backed,
            uv_stride: uv_span.stride,
            uv_offset: mat_params.uv_offset,
            uv_format: uv_fmt as u32,
            srv_heap: host_heap.heap.clone(),
            alpha_srv,
            cutoff: mat_params.cutoff,
            alpha_channel: mat_params.alpha_channel,
            flags: mat_params.flags,
            level: omm::bake::configured_level(),
            format: omm::bake::configured_format(),
            generation,
            source_kind: if is_mesh { omm::SourceKind::Mesh } else { omm::SourceKind::Bindless },
            sampler_clamp,
            uv_refresh: Some((std::sync::Arc::clone(&uv_shadow), uv_span.title_va)),
            keep: vec![uv_shadow.buffer.clone(), alpha_tex.texture.clone()],
            alpha_host_tex: Some(alpha_tex),
        };
        let _ = omm::register_mesh_spans(spans_slice, uv_idx, source);
        for (i, s) in spans_slice.iter().enumerate() {
            if omm::is_mesh_position_span(spans_slice, i, uv_idx) {
                omm_tls_vertex_store(s.title_va, generation);
            }
        }
    }

    /// `V4-D1` / `V5-B1` DXR 1.2 OMM draw-time capture (called ONLY behind
    /// `crate::rt::omm::is_capture_active()`, so RTX 30 / AMD / disabled hosts
    /// pay one predicted-not-taken branch and zero calls, allocs, or locks).
    /// Records observed IA/mesh draw buffers and registers position-span ->
    /// UV/alpha-texture/sampler mappings keyed by the **title** vertex buffer VA
    /// (`rt.rs` resolves via `omm::source_for_vertex_with_header(title_vb, ...)`).
    #[cold]
    #[inline(never)]
    pub(super) fn capture_omm_source_cold(&mut self, p: &HostPipeline) {
        use crate::rt::omm;

        if p.compute {
            return;
        }
        if p.mesh {
            self.capture_mesh_omm_source_cold(p, true);
            return;
        }
        if p.slots == 0 {
            self.capture_mesh_omm_source_cold(p, false);
            return;
        }
        let mut rem = p.slots;
        while rem != 0 {
            let slot = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let v = self.vertex[slot];
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let dxgi_fmt = p
                .inputs
                .iter()
                .find(|e| e.slot as usize == slot && !e.per_instance)
                .map_or(0, |e| e.format);
            omm_note_observed_buf_cached(v.address, u64::from(v.size), dxgi_fmt, v.stride, false);
        }

        let Some(ps) = p.stages.iter().find(|s| s.shader.stage == "pixel") else {
            return;
        };
        let Some((pos_in, uv_in, uv_fmt)) = omm_pick_ia_inputs(&p.inputs) else {
            self.capture_mesh_omm_source_cold(p, false);
            return;
        };
        let pos_v = self.vertex[pos_in.slot as usize];
        let uv_v = self.vertex[uv_in.slot as usize];
        if pos_v.address == 0 || pos_v.stride == 0 || uv_v.address == 0 || uv_v.stride == 0 {
            return;
        }
        let uv_elem_bytes: u32 = if uv_fmt == omm::bake::UvFormat::F32x2 { 8 } else { 4 };
        let Some(uv_end) = uv_in.offset.checked_add(uv_elem_bytes) else {
            return;
        };
        if uv_end > uv_v.stride || u64::from(uv_end) > u64::from(uv_v.size) {
            return;
        }
        let Some(pos_title_va) = pos_v.address.checked_add(u64::from(pos_in.offset)) else {
            return;
        };
        let Some(pos_span_bytes) = u64::from(pos_v.size).checked_sub(u64::from(pos_in.offset)) else {
            return;
        };
        if pos_title_va == 0 || pos_span_bytes < u64::from(pos_v.stride) {
            return;
        }
        let view_heap_this = self.heaps[0];
        if view_heap_this == 0 {
            return;
        }
        let view_heap = crate::descriptor::heap(view_heap_this as This);
        let Some(host_heap) = view_heap.host() else {
            return;
        };

        let Some((alpha_res, alpha_tex, alpha_handle, sampler_clamp)) =
            self.resolve_omm_ps_alpha(ps, view_heap, host_heap)
        else {
            return;
        };

        let Some(uv_shadow) = self.memo.find_ref(uv_v.address, u64::from(uv_v.size), Asker::Vertex).cloned() else {
            return;
        };
        let uv_backed = u64::from(backed_view_size(uv_v.size, uv_shadow.left(uv_v.address)));
        if uv_backed < 4 || uv_backed < u64::from(uv_end) {
            return;
        }
        let uv_gpu_va = uv_shadow.gpu(uv_v.address);
        if uv_gpu_va == 0 {
            return;
        }
        let alpha_srv = view_heap
            .index(alpha_handle)
            .map_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }, |idx| host_heap.gpu_handle(idx));
        let mat_params = self.resolve_omm_ps_alpha_params(ps, uv_in.offset, uv_elem_bytes, uv_v.stride);
        let generation = omm::mix_material_params_into_generation(
            omm_source_generation(
                pos_v.stride,
                uv_v.address,
                uv_gpu_va,
                uv_backed,
                uv_v.stride,
                mat_params.uv_offset,
                uv_fmt as u32,
                alpha_res,
                alpha_tex.texture.as_raw() as usize,
                alpha_srv.ptr,
                sampler_clamp,
            ),
            &mat_params,
        );
        if omm_tls_vertex_hit(pos_title_va, generation) {
            return;
        }
        if omm::has_vertex_source(pos_title_va, generation) {
            omm_tls_vertex_store(pos_title_va, generation);
            return;
        }
        let source = omm::AlphaSource {
            uv_gpu_va,
            uv_buf_bytes: uv_backed,
            uv_stride: uv_v.stride,
            uv_offset: mat_params.uv_offset,
            uv_format: uv_fmt as u32,
            srv_heap: host_heap.heap.clone(),
            alpha_srv,
            cutoff: mat_params.cutoff,
            alpha_channel: mat_params.alpha_channel,
            flags: mat_params.flags,
            level: omm::bake::configured_level(),
            format: omm::bake::configured_format(),
            generation,
            source_kind: omm::SourceKind::Ia,
            sampler_clamp,
            uv_refresh: Some((std::sync::Arc::clone(&uv_shadow), uv_v.address)),
            keep: vec![uv_shadow.buffer.clone(), alpha_tex.texture.clone()],
            alpha_host_tex: Some(alpha_tex),
        };
        omm::register_vertex_span(pos_title_va, pos_span_bytes, pos_v.stride, source);
        omm_tls_vertex_store(pos_title_va, generation);
    }

}

#[inline]
/// Selects `(position, uv, uv_format)` from per-vertex IA input elements for `V4-D1`
/// OMM capture: prefers lowest `(slot, offset)` 3/4-component position, then lowest
/// distinct `(slot, offset)` 2-component UV (falling back to packed `R16G16B16A16`
/// float/unorm UV pairs only when no 2-component UV is present).
pub(super) fn omm_pick_ia_inputs(
    inputs: &[crate::pipeline::host::Input],
) -> Option<(crate::pipeline::host::Input, crate::pipeline::host::Input, crate::rt::omm::bake::UvFormat)> {
    use crate::rt::omm::bake::UvFormat;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let is_pos = |fmt: u32| {
        matches!(
            DXGI_FORMAT(fmt as i32),
            DXGI_FORMAT_R32G32B32_FLOAT
                | DXGI_FORMAT_R32G32B32A32_FLOAT
                | DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_UNORM
                | DXGI_FORMAT_R16G16B16A16_SNORM
                | DXGI_FORMAT_R10G10B10A2_UNORM
        )
    };
    let uv2 = |fmt: u32| match DXGI_FORMAT(fmt as i32) {
        DXGI_FORMAT_R32G32_FLOAT => Some(UvFormat::F32x2),
        DXGI_FORMAT_R16G16_FLOAT => Some(UvFormat::F16x2),
        DXGI_FORMAT_R16G16_UNORM => Some(UvFormat::U16Unorm2),
        DXGI_FORMAT_R16G16_SNORM => Some(UvFormat::I16Snorm2),
        _ => None,
    };
    let uv4_fallback = |fmt: u32| match DXGI_FORMAT(fmt as i32) {
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(UvFormat::F16x2),
        DXGI_FORMAT_R16G16B16A16_UNORM => Some(UvFormat::U16Unorm2),
        _ => None,
    };

    let pos = inputs
        .iter()
        .copied()
        .filter(|e| !e.per_instance && e.slot < 32 && is_pos(e.format))
        .min_by_key(|e| (e.slot, e.offset))?;
    let uv = inputs
        .iter()
        .copied()
        .filter(|e| !e.per_instance && e.slot < 32 && (e.slot, e.offset) != (pos.slot, pos.offset))
        .filter_map(|e| uv2(e.format).map(|f| (e, f)))
        .min_by_key(|(e, _)| (e.slot, e.offset))
        .or_else(|| {
            inputs
                .iter()
                .copied()
                .filter(|e| !e.per_instance && e.slot < 32 && (e.slot, e.offset) != (pos.slot, pos.offset))
                .filter_map(|e| uv4_fallback(e.format).map(|f| (e, f)))
                .min_by_key(|(e, _)| (e.slot, e.offset))
        })?;
    Some((pos, uv.0, uv.1))
}

/// Whether a concrete `Texture2D` SRV format carries an alpha channel suitable for
/// `rt::omm::bake` (`alpha_channel = 3`, excluding normal-map/scalar formats like BC4/BC5/R8G8).
pub(super) fn omm_format_has_alpha(fmt: DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    matches!(
        fmt,
        DXGI_FORMAT_BC1_UNORM
            | DXGI_FORMAT_BC1_UNORM_SRGB
            | DXGI_FORMAT_BC2_UNORM
            | DXGI_FORMAT_BC2_UNORM_SRGB
            | DXGI_FORMAT_BC3_UNORM
            | DXGI_FORMAT_BC3_UNORM_SRGB
            | DXGI_FORMAT_BC7_UNORM
            | DXGI_FORMAT_BC7_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_SNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R16G16B16A16_UNORM
            | DXGI_FORMAT_R16G16B16A16_SNORM
            | DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R10G10B10A2_UNORM
            | DXGI_FORMAT_B5G5R5A1_UNORM
            | DXGI_FORMAT_B4G4R4A4_UNORM
            | DXGI_FORMAT_A8_UNORM
    )
}

/// Extracts `(title_va, len_bytes, dxgi_format, stride, is_raw)` from a
/// read-only buffer SRV descriptor (`V5-B1`, adapted from `47-clancy-larp`, GPL-3.0-or-later).
pub(super) fn omm_inspect_buffer_view(view: &View) -> Option<(u64, u64, u32, u32, bool)> {
    const BUFFER: u32 = 1;
    let (va, len) = crate::descriptor::host::buffer_range(view)?;
    if va == 0 || len == 0 {
        return None;
    }
    let words: &[u32; 10] = match view {
        View::Shader(_, Some(desc)) => desc,
        View::Placed(false, resource, desc) if resource[0] == BUFFER => desc[..10].try_into().ok()?,
        _ => return None,
    };
    let mut w = *words;
    w[0] = crate::resource::pc_format(w[0]);
    // SAFETY: 40 bytes in `D3D12_SHADER_RESOURCE_VIEW_DESC`'s layout (matches `descriptor::host::srv_desc`).
    let desc = unsafe {
        std::ptr::from_ref(&w)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    };
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return None;
    }
    // SAFETY: `ViewDimension == D3D12_SRV_DIMENSION_BUFFER`.
    let buf = unsafe { desc.Anonymous.Buffer };
    let is_raw = (buf.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0) != 0;
    let fmt = desc.Format.0 as u32;
    let stride = if buf.StructureByteStride > 0 {
        buf.StructureByteStride
    } else if is_raw {
        4
    } else {
        crate::resource::element(fmt).map_or(0, |(b, _)| b as u32)
    };
    Some((va, len, fmt, stride, is_raw))
}

/// Returns `true` when the pixel shader's foliage samplers unambiguously prefer
/// `CLAMP` (`D3D12_TEXTURE_ADDRESS_MODE_CLAMP == 3`) over `WRAP` (`1`).
pub(super) fn omm_ps_prefers_clamp(
    static_samplers: &[larp_shader::emit::StaticSampler],
    global_samplers_mask: u32,
    table_modes: &[u32],
) -> bool {
    const WRAP: u32 = D3D12_TEXTURE_ADDRESS_MODE_WRAP.0 as u32;
    const CLAMP: u32 = D3D12_TEXTURE_ADDRESS_MODE_CLAMP.0 as u32;
    let mut saw_clamp = false;
    let mut saw_wrap = false;
    let mut note = |mode: u32| {
        if mode == WRAP {
            saw_wrap = true;
        } else if mode == CLAMP {
            saw_clamp = true;
        }
    };
    for s in static_samplers {
        note(s.address[0]);
        note(s.address[1]);
    }
    let mut mask = global_samplers_mask;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if let Some(words) = larp_shader::emit::CANONICAL_SAMPLERS.get(idx) {
            note(words[1]);
            note(words[2]);
        }
    }
    for &mode in table_modes {
        note(mode);
    }
    saw_clamp && !saw_wrap
}

#[allow(clippy::too_many_arguments)]
pub(super) fn omm_source_generation(
    pos_stride: u32,
    uv_title_va: u64,
    uv_gpu_va: u64,
    uv_buf_bytes: u64,
    uv_stride: u32,
    uv_offset: u32,
    uv_format: u32,
    alpha_res: usize,
    alpha_tex_ptr: usize,
    alpha_srv_ptr: u64,
    sampler_clamp: bool,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, u64::from(pos_stride));
    mix(&mut h, uv_title_va);
    mix(&mut h, uv_gpu_va);
    mix(&mut h, uv_buf_bytes);
    mix(&mut h, u64::from(uv_stride) | (u64::from(uv_offset) << 32));
    mix(&mut h, u64::from(uv_format) | (u64::from(sampler_clamp) << 32));
    mix(&mut h, alpha_res as u64);
    mix(&mut h, alpha_tex_ptr as u64);
    mix(&mut h, alpha_srv_ptr);
    if h == 0 { 1 } else { h }
}

pub(super) const OMM_TLS_CACHE_LEN: usize = 128;

thread_local! {
    static OMM_SEEN_BUFS: std::cell::RefCell<[(u64, u64); OMM_TLS_CACHE_LEN]> =
        const { std::cell::RefCell::new([(0, 0); OMM_TLS_CACHE_LEN]) };
    static OMM_SEEN_VERTS: std::cell::RefCell<[(u64, u64); OMM_TLS_CACHE_LEN]> =
        const { std::cell::RefCell::new([(0, 0); OMM_TLS_CACHE_LEN]) };
}

#[inline]
pub(super) fn omm_tls_slot(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 57) as usize & (OMM_TLS_CACHE_LEN - 1)
}

pub(super) fn omm_note_observed_buf_cached(va: u64, len: u64, dxgi_fmt: u32, stride: u32, mesh: bool) {
    let tag = len
        .rotate_left(7)
        ^ u64::from(dxgi_fmt)
        ^ (u64::from(stride) << 32)
        ^ (u64::from(mesh) << 63);
    let already = OMM_SEEN_BUFS.with_borrow_mut(|cache| {
        let slot = &mut cache[omm_tls_slot(va)];
        if *slot == (va, tag) {
            true
        } else {
            *slot = (va, tag);
            false
        }
    });
    if !already {
        crate::rt::omm::note_observed_draw_buffer(va, len, dxgi_fmt, stride, mesh);
    }
}

pub(super) fn omm_tls_vertex_hit(vertex_va: u64, generation: u64) -> bool {
    OMM_SEEN_VERTS.with_borrow(|cache| cache[omm_tls_slot(vertex_va)] == (vertex_va, generation))
}

pub(super) fn omm_tls_vertex_store(vertex_va: u64, generation: u64) {
    OMM_SEEN_VERTS.with_borrow_mut(|cache| cache[omm_tls_slot(vertex_va)] = (vertex_va, generation));
}
