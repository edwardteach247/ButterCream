//! Opacity Micromap (OMM) alpha-texture/sampler inspection, IA input selection,
//! TLS vertex deduplication, and source capture helpers (`V4-D1`).

use super::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;

const OMM_TARGET_DEPTH_UNORDERED: u32 = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
    | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32;

/// Validated alpha `Texture2D` SRV resolved from a pixel shader's bound views
/// (supports both title-object `View::Shader` / `placed_texture` AND streamed
/// world `View::Placed` textures owned by `crate::texevents`).
pub(super) struct ResolvedOmmAlpha {
    /// Stable identity key (`res_id` for `View::Shader`, placed VA for `texevents`).
    pub(super) key: usize,
    /// Live host `ID3D12Resource` pinned for the bake pass.
    pub(super) resource: ID3D12Resource,
    /// Present ONLY for title-tracked `HostTexture` objects that need `HostList`
    /// barrier bracketing (`None` for resting-state `texevents::Hosted` and
    /// `HostTexture::at_handle` textures already in `SHADER_READ` / `COMMON`).
    pub(super) host_tex: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Descriptor handle in the title's view heap.
    pub(super) handle: u64,
    /// Finest resident/mapped mip level to bind on the bake `Texture2D` SRV.
    pub(super) most_detailed_mip: u32,
    /// Normalized `D3D12_SHADER_4_COMPONENT_MAPPING` preserving shader alpha swizzle.
    pub(super) component_mapping: u32,
    /// Whether the pixel shader's foliage sampler prefers `CLAMP` over `WRAP`.
    pub(super) sampler_clamp: bool,
}

/// Resolves and fail-closed validates an alpha `Texture2D` SRV from a title
/// descriptor handle (supporting both streamed `View::Placed` world textures
/// owned by `crate::texevents` and title-object `View::Shader` / `placed_texture`).
/// Shared by draw-time OMM capture and `rt::omm` `grcRtHitRecord` resolution.
pub(crate) fn resolve_omm_alpha_handle(
    handle: u64,
    exclude_targets: &[usize],
    exclude_depth: usize,
) -> Option<(usize, ID3D12Resource, Option<std::sync::Arc<crate::resource::HostTexture>>, u32, u32)> {
    let raw_view = crate::descriptor::view(handle)?;

    // Path A: Streamed world placed textures owned by `crate::texevents`
    // (foliage, bushes, chain-link fences loaded via DirectStorage / `crate::mips`).
    // `descriptor::host::placed_texture` explicitly returns `None` for these,
    // so we must resolve them directly via `texevents::lookup` with strict
    // fail-closed residency, state, dimension, mip, and alpha checks.
    if let View::Placed(false, resource, desc) = &raw_view
        && crate::texevents::takes(&raw_view)
    {
        if resource[0] != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32 {
            return None;
        }
        let placed_va = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
        if placed_va == 0 {
            return None;
        }
        let view_words: &[u32; 10] = desc[..10].try_into().ok()?;
        if !omm_precheck_tex2d_alpha_view_words(view_words, resource[8]) {
            return None;
        }
        let Ok((hosted, adjusted_words)) = crate::texevents::lookup(&raw_view) else {
            return None;
        };
        if !hosted.ready() || hosted.unlanded() {
            return None;
        }
        let sf = hosted.stream_fence();
        if sf != 0 && !crate::host::upload_fence_completed(sf) {
            return None;
        }
        if !omm_rest_state_compute_readable(hosted.rest().0 as u32) {
            return None;
        }
        let tex = hosted.made()?.clone();
        let (_, most_detailed_mip, component_mapping) =
            omm_validate_tex2d_alpha_view(hosted.desc(), Some(&adjusted_words))?;
        return Some((placed_va as usize, tex, None, most_detailed_mip, component_mapping));
    }

    // Path B: Title-object `View::Shader` (direct or aliased via `placed_texture`).
    let view = crate::descriptor::host::placed_texture(&raw_view).unwrap_or(raw_view);
    let View::Shader(res_id, opt_words) = view else {
        return None;
    };
    if res_id == 0
        || exclude_depth == res_id
        || exclude_targets.contains(&res_id)
        || crate::resource::buffer_bytes(res_id as This).is_some()
    {
        return None;
    }
    let tex = crate::resource::host_copy_made(res_id as This)?;
    if (tex.flags() & OMM_TARGET_DEPTH_UNORDERED) != 0 {
        return None;
    }
    let is_resting_own = match tex.rest() {
        None => false,
        Some(rest) if omm_rest_state_compute_readable(rest) => true,
        Some(_) => return None,
    };
    // SAFETY: live shared host texture copy retained by `Arc`.
    let desc = unsafe { tex.texture.GetDesc() };
    let (_, most_detailed_mip, component_mapping) =
        omm_validate_tex2d_alpha_view(&desc, opt_words.as_ref())?;
    let resource = tex.texture.clone();
    let host_tex = (!is_resting_own).then_some(tex);
    Some((res_id, resource, host_tex, most_detailed_mip, component_mapping))
}

impl State {
    /// Resolves the pixel shader's alpha texture (named table SRVs, root-indexed
    /// table SRVs, or bindless resource-heap indices in root constants / promoted
    /// direct CBVs / root CBVs / table CBVs) and whether its foliage sampler
    /// prefers `CLAMP` over `WRAP`.
    #[cold]
    #[inline(never)]
    pub(super) fn resolve_omm_ps_alpha(
        &self,
        ps: &crate::pipeline::host::Stage,
        view_heap: &crate::descriptor::Heap,
        host_heap: &crate::descriptor::host::HostHeap,
    ) -> Option<ResolvedOmmAlpha> {
        let try_handle = |handle: u64| -> Option<ResolvedOmmAlpha> {
            let (key, resource, host_tex, most_detailed_mip, component_mapping) =
                resolve_omm_alpha_handle(handle, &self.targets, self.depth)?;
            Some(ResolvedOmmAlpha {
                key,
                resource,
                host_tex,
                handle,
                most_detailed_mip,
                component_mapping,
                sampler_clamp: false,
            })
        };

        let mut picked: Option<ResolvedOmmAlpha> = None;
        'tables: for table_plan in &ps.plan.tables {
            let Some(&Root::Table(table)) = self.graphics.get(usize::from(table_plan.slot)) else {
                continue;
            };
            for (k, named) in table_plan.named.iter().enumerate() {
                let k32 = k as u32;
                if !matches!(named, Some(ResourceType::Srv)) || k32 >= LIST_MOST {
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
                let mut seen_slots = [0u32; 64];
                let mut seen_slots_len = 0usize;
                let mut try_slot = |w: u32, out: &mut Option<ResolvedOmmAlpha>| -> bool {
                    if w == 0 || w >= max_slots || seen_slots[..seen_slots_len].contains(&w) {
                        return false;
                    }
                    if seen_slots_len >= seen_slots.len() {
                        return false;
                    }
                    seen_slots[seen_slots_len] = w;
                    seen_slots_len += 1;
                    if let Some(handle) = view_heap.handle(w)
                        && let Some(hit) = try_handle(handle)
                    {
                        *out = Some(hit);
                        return true;
                    }
                    false
                };

                // 1. Root constants first (fastest, zero guest memory reads).
                'rc: for u in &ps_t.used {
                    if u.root == RootType::Constants
                        && let Some(Root::Constants) = self.graphics.get(usize::from(u.slot))
                        && let Some(rc) = self.root_constants[0].get(usize::from(u.slot))
                    {
                        for &w in rc.as_slice() {
                            if try_slot(w, &mut picked) {
                                break 'rc;
                            }
                        }
                    }
                }

                // 2. Stage CBVs (promoted `plan.direct`, root `Root::View`, and table CBVs),
                // scanned independently (up to 8 unique CBVs x 256 B) so global scene CBVs
                // never starve subsequent material CBVs.
                if picked.is_none() {
                    let mut seen_cbvs = [0u64; 8];
                    let mut seen_cbvs_len = 0usize;
                    let mut scan_cbv = |addr: u64, size: u32, out: &mut Option<ResolvedOmmAlpha>| -> bool {
                        if addr == 0
                            || seen_cbvs_len >= seen_cbvs.len()
                            || seen_cbvs[..seen_cbvs_len].contains(&addr)
                        {
                            return false;
                        }
                        seen_cbvs[seen_cbvs_len] = addr;
                        seen_cbvs_len += 1;
                        let mut bytes = [0u8; 256];
                        let n = (usize::try_from(size).unwrap_or(256).min(bytes.len())) & !3;
                        if n == 0 || !crate::host::read_into(addr as *const u8, &mut bytes[..n]) {
                            return false;
                        }
                        for chunk in bytes[..n].chunks_exact(4) {
                            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            if try_slot(w, out) {
                                return true;
                            }
                        }
                        false
                    };

                    for d in &ps.plan.direct {
                        if let Some(&Root::Table(table_va)) = self.graphics.get(usize::from(d.table_param))
                            && let Some(View::Constant(addr, size)) =
                                crate::descriptor::view(table_va + u64::from(d.entry) * 32)
                            && scan_cbv(addr, size, &mut picked)
                        {
                            break;
                        }
                    }
                    if picked.is_none() {
                        for u in &ps_t.used {
                            if u.kind != ResourceType::Cbv {
                                continue;
                            }
                            let cbv = match u.root {
                                RootType::Descriptor => match self.graphics.get(usize::from(u.slot)) {
                                    Some(&Root::View(addr, size)) => {
                                        Some((addr, u32::try_from(size).unwrap_or(256)))
                                    }
                                    _ => None,
                                },
                                RootType::Table => match self.graphics.get(usize::from(u.slot)) {
                                    Some(&Root::Table(table_va)) => {
                                        match crate::descriptor::view(
                                            table_va + u64::from(u.table_offset_dwords) * 4,
                                        ) {
                                            Some(View::Constant(addr, size)) => Some((addr, size)),
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some((addr, size)) = cbv
                                && scan_cbv(addr, size, &mut picked)
                            {
                                break;
                            }
                        }
                    }
                }
            }
        }

        let mut alpha = picked?;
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
        alpha.sampler_clamp = omm_ps_prefers_clamp(
            &ps_t.host.static_samplers,
            ps_t.host.global_samplers_mask,
            &table_modes[..table_modes_len],
        );
        Some(alpha)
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
        let mut span_uv_offsets = [0u32; MAX_MESH_BUFS_PER_DRAW];
        let mut span_len = 0usize;

        if !is_mesh && p.slots != 0 {
            let mut rem = p.slots;
            while rem != 0 {
                let slot = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let (dxgi_fmt, uv_off) = omm_pick_ia_slot_span_attr(&p.inputs, slot, v.stride);
                omm_merge_mesh_span(
                    &mut spans,
                    &mut span_uv_offsets,
                    &mut span_len,
                    omm::MeshGeomSpan {
                        title_va: v.address,
                        len_bytes: u64::from(v.size),
                        dxgi_fmt,
                        stride: v.stride,
                        is_raw: false,
                    },
                    uv_off,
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
                        omm_merge_mesh_span(
                            &mut spans,
                            &mut span_uv_offsets,
                            &mut span_len,
                            omm::MeshGeomSpan {
                                title_va: addr,
                                len_bytes: len,
                                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                                stride: 4,
                                is_raw: true,
                            },
                            0,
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
                        omm_merge_mesh_span(
                            &mut spans,
                            &mut span_uv_offsets,
                            &mut span_len,
                            omm::MeshGeomSpan {
                                title_va: addr,
                                len_bytes: len,
                                dxgi_fmt,
                                stride,
                                is_raw,
                            },
                            0,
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
                    if !matches!(named, Some(ResourceType::Srv)) || k32 >= LIST_MOST {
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
                        omm_merge_mesh_span(
                            &mut spans,
                            &mut span_uv_offsets,
                            &mut span_len,
                            omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                            0,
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
                        omm_merge_mesh_span(
                            &mut spans,
                            &mut span_uv_offsets,
                            &mut span_len,
                            omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                            0,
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
                let mut seen = [0u32; 32];
                let mut seen_len = 0usize;
                let mut inspect_slot = |w: u32,
                                        spans: &mut [omm::MeshGeomSpan; MAX_MESH_BUFS_PER_DRAW],
                                        span_uv_offsets: &mut [u32; MAX_MESH_BUFS_PER_DRAW],
                                        span_len: &mut usize| {
                    if w == 0 || w >= max_slots || seen[..seen_len].contains(&w) {
                        return;
                    }
                    if seen_len >= seen.len() {
                        return;
                    }
                    seen[seen_len] = w;
                    seen_len += 1;
                    if let Some(handle) = vh.handle(w)
                        && let Some(view) = crate::descriptor::view(handle)
                        && let Some((addr, len, dxgi_fmt, stride, is_raw)) = omm_inspect_buffer_view(&view)
                    {
                        omm_merge_mesh_span(
                            spans,
                            span_uv_offsets,
                            span_len,
                            omm::MeshGeomSpan { title_va: addr, len_bytes: len, dxgi_fmt, stride, is_raw },
                            0,
                        );
                    }
                };
                for (slot, root) in self.graphics.iter().enumerate() {
                    if !matches!(root, Root::Constants) {
                        continue;
                    }
                    let Some(rc) = self.root_constants[0].get(slot) else {
                        continue;
                    };
                    for &w in rc.as_slice() {
                        inspect_slot(w, &mut spans, &mut span_uv_offsets, &mut span_len);
                    }
                }
                if omm::pick_mesh_uv_index(&spans[..span_len]).is_none() {
                    let mut seen_cbvs = [0u64; 4];
                    let mut seen_cbvs_len = 0usize;
                    let mut scan_stage_cbv = |addr: u64,
                                              size: u32,
                                              spans: &mut [omm::MeshGeomSpan; MAX_MESH_BUFS_PER_DRAW],
                                              span_uv_offsets: &mut [u32; MAX_MESH_BUFS_PER_DRAW],
                                              span_len: &mut usize| {
                        if addr == 0
                            || seen_cbvs_len >= seen_cbvs.len()
                            || seen_cbvs[..seen_cbvs_len].contains(&addr)
                        {
                            return;
                        }
                        seen_cbvs[seen_cbvs_len] = addr;
                        seen_cbvs_len += 1;
                        let mut bytes = [0u8; 256];
                        let n = (usize::try_from(size).unwrap_or(256).min(bytes.len())) & !3;
                        if n == 0
                            || crate::regions::touches_taken(addr as usize, n)
                            || !crate::host::read_into(addr as *const u8, &mut bytes[..n])
                        {
                            return;
                        }
                        for chunk in bytes[..n].chunks_exact(4) {
                            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            inspect_slot(w, spans, span_uv_offsets, span_len);
                        }
                    };
                    for d in &stage.plan.direct {
                        if let Some(&Root::Table(table_va)) = self.graphics.get(usize::from(d.table_param))
                            && let Some(View::Constant(addr, size)) =
                                crate::descriptor::view(table_va + u64::from(d.entry) * 32)
                        {
                            scan_stage_cbv(addr, size, &mut spans, &mut span_uv_offsets, &mut span_len);
                        }
                    }
                    for u in &st_t.used {
                        if u.kind != ResourceType::Cbv {
                            continue;
                        }
                        let cbv = match u.root {
                            RootType::Descriptor => match self.graphics.get(usize::from(u.slot)) {
                                Some(&Root::View(addr, size)) => Some((addr, u32::try_from(size).unwrap_or(256))),
                                _ => None,
                            },
                            RootType::Table => match self.graphics.get(usize::from(u.slot)) {
                                Some(&Root::Table(table_va)) => {
                                    match crate::descriptor::view(table_va + u64::from(u.table_offset_dwords) * 4) {
                                        Some(View::Constant(addr, size)) => Some((addr, size)),
                                        _ => None,
                                    }
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some((addr, size)) = cbv {
                            scan_stage_cbv(addr, size, &mut spans, &mut span_uv_offsets, &mut span_len);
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
        let fallback_uv_offset = span_uv_offsets[uv_idx];
        let Some(fallback_uv_end) = fallback_uv_offset.checked_add(uv_elem_bytes as u32) else {
            return;
        };
        if fallback_uv_end > uv_span.stride || u64::from(fallback_uv_end) > uv_span.len_bytes {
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
        if uv_backed < 4
            || uv_backed < u64::from(fallback_uv_end)
            || uv_backed < u64::from(uv_span.stride)
        {
            return;
        }
        let uv_gpu_va = uv_shadow.gpu(uv_span.title_va);
        if uv_gpu_va == 0 {
            return;
        }
        let Some(alpha) = self.resolve_omm_ps_alpha(ps, view_heap, host_heap) else {
            return;
        };
        let alpha_srv = view_heap
            .index(alpha.handle)
            .map_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }, |idx| host_heap.gpu_handle(idx));

        let pos_stride_hint = spans_slice
            .iter()
            .enumerate()
            .find_map(|(i, s)| {
                (omm::is_mesh_position_span(spans_slice, i, uv_idx) && !s.is_raw && s.stride > 0)
                    .then_some(s.stride)
            })
            .unwrap_or(0);
        let mat_params =
            self.resolve_omm_ps_alpha_params(ps, fallback_uv_offset, uv_elem_bytes as u32, uv_span.stride);
        let Some(mat_uv_end) = mat_params.uv_offset.checked_add(uv_elem_bytes as u32) else {
            return;
        };
        if mat_uv_end > uv_span.stride || u64::from(mat_uv_end) > uv_backed {
            return;
        }
        let generation = omm::mix_material_params_into_generation(
            omm_source_generation(
                pos_stride_hint,
                uv_span.title_va,
                uv_gpu_va,
                uv_backed,
                uv_span.stride,
                mat_params.uv_offset,
                uv_fmt as u32,
                alpha.key,
                alpha.resource.as_raw() as usize,
                alpha_srv.ptr
                    ^ (u64::from(alpha.most_detailed_mip) << 48)
                    ^ (u64::from(alpha.component_mapping) << 32),
                alpha.sampler_clamp,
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
            sampler_clamp: alpha.sampler_clamp,
            uv_refresh: Some((std::sync::Arc::clone(&uv_shadow), uv_span.title_va)),
            keep: vec![uv_shadow.buffer.clone(), alpha.resource],
            alpha_host_tex: alpha.host_tex,
            alpha_most_detailed_mip: alpha.most_detailed_mip,
            alpha_component_mapping: alpha.component_mapping,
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

        let Some(alpha) = self.resolve_omm_ps_alpha(ps, view_heap, host_heap) else {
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
            .index(alpha.handle)
            .map_or(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }, |idx| host_heap.gpu_handle(idx));
        let mat_params = self.resolve_omm_ps_alpha_params(ps, uv_in.offset, uv_elem_bytes, uv_v.stride);
        let Some(mat_uv_end) = mat_params.uv_offset.checked_add(uv_elem_bytes) else {
            return;
        };
        if mat_uv_end > uv_v.stride || u64::from(mat_uv_end) > uv_backed {
            return;
        }
        let generation = omm::mix_material_params_into_generation(
            omm_source_generation(
                pos_v.stride,
                uv_v.address,
                uv_gpu_va,
                uv_backed,
                uv_v.stride,
                mat_params.uv_offset,
                uv_fmt as u32,
                alpha.key,
                alpha.resource.as_raw() as usize,
                alpha_srv.ptr
                    ^ (u64::from(alpha.most_detailed_mip) << 48)
                    ^ (u64::from(alpha.component_mapping) << 32),
                alpha.sampler_clamp,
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
            sampler_clamp: alpha.sampler_clamp,
            uv_refresh: Some((std::sync::Arc::clone(&uv_shadow), uv_v.address)),
            keep: vec![uv_shadow.buffer.clone(), alpha.resource],
            alpha_host_tex: alpha.host_tex,
            alpha_most_detailed_mip: alpha.most_detailed_mip,
            alpha_component_mapping: alpha.component_mapping,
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
                | DXGI_FORMAT_R16G16B16A16_UINT
                | DXGI_FORMAT_R16G16B16A16_SINT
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

/// Decodes a 10-dword title SRV descriptor (`pc_format` applied to word 0) into
/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, matching `descriptor::host::srv_desc`.
#[inline]
pub(super) fn omm_parse_srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    #[repr(C, align(8))]
    struct Aligned10([u32; 10]);
    let mut aligned = Aligned10(*words);
    aligned.0[0] = crate::resource::pc_format(aligned.0[0]);
    // SAFETY: 40 bytes in `D3D12_SHADER_RESOURCE_VIEW_DESC`'s layout, 8-byte aligned.
    unsafe {
        std::ptr::from_ref(&aligned)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read()
    }
}

/// Normalizes a D3D12 `Shader4ComponentMapping`, returning
/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING` when `mapping` is `0` or malformed.
#[inline]
pub(super) fn omm_normalize_component_mapping(mapping: u32) -> u32 {
    let valid = mapping != 0
        && (mapping & !0x1fff) == 0
        && (mapping & 0x1000) != 0
        && (0..4).all(|c| ((mapping >> (c * 3)) & 7) <= 5);
    if valid {
        mapping
    } else {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    }
}

/// Returns `true` when component 3 (alpha) of `mapping` reads from a live memory
/// channel (`0..=3`), rejecting `FORCE_VALUE_0` (`4`) and `FORCE_VALUE_1` (`5`).
#[inline]
pub(super) fn omm_swizzle_allows_alpha(mapping: u32) -> bool {
    let m = omm_normalize_component_mapping(mapping);
    ((m >> 9) & 7) <= 3
}

/// Returns `true` when a resting-state texture (`texevents::Hosted` or
/// `HostTexture::at_handle`) is compute-SRV-readable without barrier bracketing:
/// `COMMON` (implicit promote/decay) or includes `NON_PIXEL_SHADER_RESOURCE`.
#[inline]
pub(super) fn omm_rest_state_compute_readable(rest: u32) -> bool {
    rest == D3D12_RESOURCE_STATE_COMMON.0 as u32
        || (rest & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32) != 0
}

/// Cheap pre-filter for `View::Placed` streamed texture SRV words before taking
/// `texevents`'s registry lock: rejects non-`Texture2D` views, non-zero planes,
/// forced-constant alpha swizzles, and known non-alpha formats (e.g. BC4/BC5).
pub(super) fn omm_precheck_tex2d_alpha_view_words(words: &[u32; 10], res_format_raw: u32) -> bool {
    let vd = omm_parse_srv_desc(words);
    if vd.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return false;
    }
    // SAFETY: `ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D`.
    let t2d = unsafe { vd.Anonymous.Texture2D };
    if t2d.PlaneSlice != 0 || !omm_swizzle_allows_alpha(vd.Shader4ComponentMapping) {
        return false;
    }
    let fmt = if vd.Format != DXGI_FORMAT_UNKNOWN {
        vd.Format
    } else if res_format_raw != 0 {
        DXGI_FORMAT(crate::resource::pc_format(res_format_raw) as i32)
    } else {
        return true;
    };
    crate::rt::omm::valid_texture2d_srv_format(fmt).is_some_and(omm_format_has_alpha)
}

/// Fail-closed validation of a candidate alpha `Texture2D` resource + optional SRV
/// view descriptor. Rejects render targets, depth/stencil, UAVs, non-2D/arrays/MSAA,
/// non-alpha formats, forced-constant alpha swizzles, out-of-range mips, and `<2x2`
/// resident mip levels. Returns `(srv_fmt, most_detailed_mip, normalized_mapping)`.
pub(super) fn omm_validate_tex2d_alpha_view(
    res_desc: &D3D12_RESOURCE_DESC,
    view_words: Option<&[u32; 10]>,
) -> Option<(DXGI_FORMAT, u32, u32)> {
    if (res_desc.Flags.0 as u32 & OMM_TARGET_DEPTH_UNORDERED) != 0 {
        return None;
    }
    if res_desc.Width < 2 || res_desc.Height < 2 {
        return None;
    }
    let res_fmt = crate::rt::omm::validate_texture2d_srv_desc(res_desc)?;
    if !omm_format_has_alpha(res_fmt) {
        return None;
    }
    let total_mips = u32::from(res_desc.MipLevels.max(1));
    let Some(words) = view_words else {
        return Some((res_fmt, 0, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING));
    };
    let vd = omm_parse_srv_desc(words);
    if vd.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return None;
    }
    // SAFETY: `ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D`.
    let t2d = unsafe { vd.Anonymous.Texture2D };
    if t2d.PlaneSlice != 0 || !omm_swizzle_allows_alpha(vd.Shader4ComponentMapping) {
        return None;
    }
    if vd.Format != DXGI_FORMAT_UNKNOWN {
        let view_fmt = crate::rt::omm::valid_texture2d_srv_format(vd.Format)?;
        if !omm_format_has_alpha(view_fmt) {
            return None;
        }
    }
    let mip = t2d.MostDetailedMip;
    if mip >= total_mips {
        return None;
    }
    let mip_w = (res_desc.Width >> mip).max(1);
    let mip_h = (res_desc.Height >> mip).max(1);
    if mip_w < 2 || mip_h < 2 {
        return None;
    }
    Some((res_fmt, mip, omm_normalize_component_mapping(vd.Shader4ComponentMapping)))
}

/// Picks the best `(dxgi_fmt, byte_offset)` attribute from an IA vertex slot for
/// hybrid IA+SRV capture: prefers a valid in-stride 2-comp UV attribute, then a
/// packed 4-comp float/unorm UV attribute, else the lowest-offset slot attribute.
pub(super) fn omm_pick_ia_slot_span_attr(
    inputs: &[crate::pipeline::host::Input],
    slot: usize,
    stride: u32,
) -> (u32, u32) {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let fits = |offset: u32, elem_bytes: u32| {
        stride > 0 && offset.checked_add(elem_bytes).is_some_and(|end| end <= stride)
    };
    if let Some(uv2) = inputs
        .iter()
        .filter(|e| {
            e.slot as usize == slot
                && !e.per_instance
                && crate::rt::omm::is_two_comp_uv_format(e.format)
                && crate::rt::omm::uv_format_of_dxgi(e.format).is_some_and(|f| {
                    fits(e.offset, if f == crate::rt::omm::bake::UvFormat::F32x2 { 8 } else { 4 })
                })
        })
        .min_by_key(|e| e.offset)
    {
        return (uv2.format, uv2.offset);
    }
    if let Some(uv4) = inputs
        .iter()
        .filter(|e| {
            e.slot as usize == slot
                && !e.per_instance
                && matches!(
                    DXGI_FORMAT(e.format as i32),
                    DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_UNORM
                )
                && fits(e.offset, 4)
        })
        .min_by_key(|e| e.offset)
    {
        return (uv4.format, uv4.offset);
    }
    inputs
        .iter()
        .filter(|e| e.slot as usize == slot && !e.per_instance)
        .min_by_key(|e| e.offset)
        .map_or((0, 0), |e| (e.format, e.offset))
}

/// Deduplicates and merges a geometry buffer span into `spans[..*span_len]`,
/// upgrading raw `R32_TYPELESS` entries when a typed/structured SRV at the same
/// VA carries explicit format/stride metadata.
pub(super) fn omm_merge_mesh_span<const N: usize>(
    spans: &mut [crate::rt::omm::MeshGeomSpan; N],
    uv_offsets: &mut [u32; N],
    span_len: &mut usize,
    cand: crate::rt::omm::MeshGeomSpan,
    cand_uv_offset: u32,
) {
    if cand.title_va == 0 || cand.len_bytes == 0 {
        return;
    }
    for i in 0..*span_len {
        let cur = &mut spans[i];
        if cur.title_va == cand.title_va {
            let upgraded_from_raw = cur.is_raw && !cand.is_raw;
            if cur.stride == 0 && cand.stride > 0 {
                cur.stride = cand.stride;
                cur.is_raw = cand.is_raw;
            } else if upgraded_from_raw && cand.stride > 0 {
                cur.stride = cand.stride;
                cur.is_raw = false;
            }
            if (cur.dxgi_fmt == 0 || upgraded_from_raw) && cand.dxgi_fmt > 0 {
                cur.dxgi_fmt = cand.dxgi_fmt;
                uv_offsets[i] = cand_uv_offset;
            } else if !cand.is_raw
                && !crate::rt::omm::is_two_comp_uv_format(cur.dxgi_fmt)
                && crate::rt::omm::is_two_comp_uv_format(cand.dxgi_fmt)
            {
                cur.dxgi_fmt = cand.dxgi_fmt;
                if cand.stride > 0 {
                    cur.stride = cand.stride;
                }
                uv_offsets[i] = cand_uv_offset;
            }
            if cand.len_bytes > cur.len_bytes {
                cur.len_bytes = cand.len_bytes;
            }
            return;
        }
    }
    if *span_len < N {
        spans[*span_len] = cand;
        uv_offsets[*span_len] = cand_uv_offset;
        *span_len += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn tex2d_desc(fmt: DXGI_FORMAT, w: u64, h: u32, mips: u16, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        }
    }

    fn tex2d_srv_words(fmt: DXGI_FORMAT, mapping: u32, mip: u32, levels: u32, plane: u32) -> [u32; 10] {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: mapping,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: levels,
                    PlaneSlice: plane,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        let mut out = [0u32; 10];
        // SAFETY: `D3D12_SHADER_RESOURCE_VIEW_DESC` is 40 bytes (`[u32; 10]`).
        let src = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&desc).cast::<u32>(), 10) };
        out.copy_from_slice(src);
        out
    }

    #[test]
    fn omm_validate_tex2d_alpha_view_accepts_streamed_cutouts_and_fails_closed() {
        let def_map = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        // Streamed BC7 / BC3 / BC1 foliage & fence textures with resident mip clamp pass.
        let bc7 = tex2d_desc(DXGI_FORMAT_BC7_TYPELESS, 512, 512, 10, D3D12_RESOURCE_FLAG_NONE);
        let words_mip2 = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM_SRGB, def_map, 2, 8, 0);
        assert!(omm_precheck_tex2d_alpha_view_words(&words_mip2, 0));
        assert_eq!(
            omm_validate_tex2d_alpha_view(&bc7, Some(&words_mip2)),
            Some((DXGI_FORMAT_BC7_UNORM, 2, def_map))
        );

        // Forced-constant alpha swizzle (FORCE_VALUE_1 = 5 or FORCE_VALUE_0 = 4) rejected.
        let force_a1 = 0x1000 | 0 | (1 << 3) | (2 << 6) | (5 << 9);
        let force_a0 = 0x1000 | 0 | (1 << 3) | (2 << 6) | (4 << 9);
        assert!(!omm_swizzle_allows_alpha(force_a1));
        assert!(!omm_swizzle_allows_alpha(force_a0));
        let words_a1 = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM, force_a1, 0, 10, 0);
        assert!(!omm_precheck_tex2d_alpha_view_words(&words_a1, 0));
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&words_a1)), None);

        // Render target, depth, UAV, non-alpha (BC5), array, MSAA, 1x1 mip, OOB mip, plane 1 rejected.
        let rt = tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        assert_eq!(omm_validate_tex2d_alpha_view(&rt, None), None);
        let ds = tex2d_desc(DXGI_FORMAT_R32_TYPELESS, 256, 256, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        assert_eq!(omm_validate_tex2d_alpha_view(&ds, None), None);
        let uav = tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(omm_validate_tex2d_alpha_view(&uav, None), None);
        let bc5 = tex2d_desc(DXGI_FORMAT_BC5_UNORM, 256, 256, 8, D3D12_RESOURCE_FLAG_NONE);
        assert_eq!(omm_validate_tex2d_alpha_view(&bc5, None), None);
        let bc5_words = tex2d_srv_words(DXGI_FORMAT_BC5_UNORM, def_map, 0, 8, 0);
        assert!(!omm_precheck_tex2d_alpha_view_words(&bc5_words, 0));

        // 1x1 tail mip (mip 9 on 512x512 -> 1x1) rejected; mip 8 -> 2x2 accepted; mip 10 OOB rejected.
        let tail_1x1 = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM, def_map, 9, 1, 0);
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&tail_1x1)), None);
        let mip_2x2 = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM, def_map, 8, 2, 0);
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&mip_2x2)), Some((DXGI_FORMAT_BC7_UNORM, 8, def_map)));
        let oob_mip = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM, def_map, 10, 1, 0);
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&oob_mip)), None);

        // Plane slice 1 and Texture2DArray view dimension rejected.
        let plane1 = tex2d_srv_words(DXGI_FORMAT_BC7_UNORM, def_map, 0, 10, 1);
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&plane1)), None);
        let mut array_words = words_mip2;
        array_words[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        assert!(!omm_precheck_tex2d_alpha_view_words(&array_words, 0));
        assert_eq!(omm_validate_tex2d_alpha_view(&bc7, Some(&array_words)), None);

        // Non-alpha view cast over a typeless RGBA8/BGRA8 texture rejected.
        let bgra_typeless = tex2d_desc(DXGI_FORMAT_B8G8R8A8_TYPELESS, 128, 128, 1, D3D12_RESOURCE_FLAG_NONE);
        let bgrx_cast = tex2d_srv_words(DXGI_FORMAT_B8G8R8X8_UNORM, def_map, 0, 1, 0);
        assert_eq!(omm_validate_tex2d_alpha_view(&bgra_typeless, Some(&bgrx_cast)), None);

        // Rest-state compute readability check: COMMON and NON_PIXEL_SHADER_RESOURCE pass; COPY_DEST/UAV fail.
        assert!(omm_rest_state_compute_readable(D3D12_RESOURCE_STATE_COMMON.0 as u32));
        assert!(omm_rest_state_compute_readable(
            (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as u32
        ));
        assert!(!omm_rest_state_compute_readable(D3D12_RESOURCE_STATE_COPY_DEST.0 as u32));
        assert!(!omm_rest_state_compute_readable(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32));
        assert!(!omm_rest_state_compute_readable(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32));
    }

    #[test]
    fn omm_merge_mesh_span_upgrades_raw_to_typed_and_preserves_ia_uv_offset() {
        use crate::pipeline::host::Input;
        use crate::rt::omm::{MeshGeomSpan, bake::UvFormat, pick_mesh_uv_index};

        // Raw root SRV (`R32_TYPELESS`) followed by typed UV SRV at the same VA must upgrade `dxgi_fmt`.
        let mut spans = [MeshGeomSpan {
            title_va: 0,
            len_bytes: 0,
            dxgi_fmt: 0,
            stride: 0,
            is_raw: false,
        }; 8];
        let mut offs = [0u32; 8];
        let mut len = 0usize;

        omm_merge_mesh_span(
            &mut spans,
            &mut offs,
            &mut len,
            MeshGeomSpan {
                title_va: 0x1000_0000,
                len_bytes: 4096,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
            0,
        );
        omm_merge_mesh_span(
            &mut spans,
            &mut offs,
            &mut len,
            MeshGeomSpan {
                title_va: 0x2000_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
            0,
        );
        omm_merge_mesh_span(
            &mut spans,
            &mut offs,
            &mut len,
            MeshGeomSpan {
                title_va: 0x2000_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16G16_UNORM.0 as u32,
                stride: 4,
                is_raw: false,
            },
            0,
        );
        assert_eq!(len, 2);
        assert!(!spans[1].is_raw);
        assert_eq!(spans[1].dxgi_fmt, DXGI_FORMAT_R16G16_UNORM.0 as u32);
        assert_eq!(spans[1].len_bytes, 2048);
        assert_eq!(pick_mesh_uv_index(&spans[..len]), Some((1, UvFormat::U16Unorm2)));

        // Hybrid IA slot with normal at offset 0 and UV at offset 12 picks UV + offset 12.
        let inputs = [
            Input { slot: 0, offset: 0, format: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, per_instance: false },
            Input { slot: 0, offset: 12, format: DXGI_FORMAT_R16G16_FLOAT.0 as u32, per_instance: false },
        ];
        assert_eq!(
            omm_pick_ia_slot_span_attr(&inputs, 0, 16),
            (DXGI_FORMAT_R16G16_FLOAT.0 as u32, 12)
        );
        // Out-of-stride UV attribute is rejected cleanly (falls back to offset 0 non-UV).
        assert_eq!(
            omm_pick_ia_slot_span_attr(&inputs, 0, 14),
            (DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, 0)
        );

        // Quantized RAGE integer position (`R16G16B16A16_UINT`) + 2-comp UV matches `omm_pick_ia_inputs`.
        let quant_inputs = [
            Input { slot: 0, offset: 0, format: DXGI_FORMAT_R16G16B16A16_UINT.0 as u32, per_instance: false },
            Input { slot: 0, offset: 8, format: DXGI_FORMAT_R16G16_UNORM.0 as u32, per_instance: false },
        ];
        let (pos, uv, fmt) = omm_pick_ia_inputs(&quant_inputs).expect("quantized UINT pos + UV");
        assert_eq!((pos.offset, uv.offset, fmt), (0, 8, UvFormat::U16Unorm2));
    }
}
