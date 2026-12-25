//! Neutral UAV clearing for dropped ray-tracing dispatches (`W12A-18a`),
//! layout transitions, and guard predicates.

use super::*;

impl State {
    /// `W12A-18a` (`47-clancy-larp 4c187ff+afe5de6`, `ka1qux`, GPL-3.0-or-later):
    /// clears declared UAV texture outputs of a ray-tracing compute dispatch dropped for
    /// AMD RT hold or unbuilt structures/walks to neutral values (`0u`, or `255u` for the
    /// 4 directional-light distant shadow traces at entry `10` on 1-channel 16/32-bit
    /// formats) so temporal passes do not sample stale/aliased memory. Buffer views,
    /// depth-twin views, non-UAV layouts, and programs that already ran earlier in the
    /// same frame are left untouched.
    #[cold]
    #[inline(never)]
    pub(super) fn rt_drop_clear_cold(&mut self, list: &HostList, stage: &crate::pipeline::host::Stage) {
        RT_DROP_CLEAR_TRACK_RAN.store(2, Ordering::Relaxed);
        let hash = stage.shader.hash.as_str();
        if !rt_drop_clear_due(hash) {
            return;
        }
        let t = stage.translated();
        let mut outputs: Vec<(u64, u32)> = Vec::new();
        {
            let roots = self.roots_ref(true);
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                for u in table_plan.used.iter().filter(|u| u.kind == ResourceType::Uav) {
                    let k = u.table_offset_dwords / 8;
                    if !outputs.contains(&(table, k)) {
                        outputs.push((table, k));
                    }
                }
            }
        }
        if outputs.is_empty() {
            rt_drop_cleared_log(hash, 0, 0, 0, RtDropUnmade::default());
            return;
        }
        let pod_on = crate::host::frame_compiler::enabled();
        let pod_q = pod_queue_id(list);
        // `bind_heaps_root_pso_cold` already bound `self.heaps[0]`; defensively require it.
        if self.heaps[0] == 0 || self.host_heaps[0] != self.heaps[0] {
            rt_drop_cleared_log(hash, 0, 0, 0, RtDropUnmade::view_only(outputs.len() as u32));
            return;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        let Some(host_heap) = heap.host() else {
            rt_drop_cleared_log(hash, 0, 0, 0, RtDropUnmade::view_only(outputs.len() as u32));
            return;
        };
        let Some(device_host) = crate::host::host() else {
            rt_drop_cleared_log(hash, 0, 0, 0, RtDropUnmade::view_only(outputs.len() as u32));
            return;
        };
        let heap_key = heap.key();
        // SAFETY: plain query on the open host command list (`#[cold]` path).
        let is_compute = unsafe { list.list7.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let (mut views, mut cleared_buffers, mut buffers, mut unmade) =
            (0u32, 0u32, 0u32, RtDropUnmade::default());
        let mut fenced = false;
        for (table, k) in outputs {
            // An entry the title left without a view: the dispatch would write nothing there.
            let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) else {
                continue;
            };
            let (texture, desc, format, restore) = match rt_drop_output(&view, list, is_compute) {
                RtDropOutput::Texture(texture, desc, format, restore) => {
                    (texture, desc, format, restore)
                }
                RtDropOutput::Buffer => {
                    if let Some(bits) = rt_drop_buffer_clear_bits(hash, k)
                        && let Some((shadow, address, len)) =
                            crate::descriptor::host::buffer_copy(&view)
                    {
                        let shadow = shadow.shared();
                        // SAFETY: live host `ID3D12Resource`.
                        let buf_desc = unsafe { shadow.buffer.GetDesc() };
                        let uav_ok = (buf_desc.Flags.0
                            & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0)
                            != 0;
                        if uav_ok
                            && let Some(host_offset) = shadow.offset_in(address)
                            && let Some((first_elem, num_elems)) =
                                rt_drop_buffer_uav_elements(host_offset, len, buf_desc.Width)
                            && let Some(cpu) = rt_drop_clear_cpu_slot()
                            && let Some(index) = self.single(heap_key, host_heap)
                        {
                            let buf_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV {
                                        FirstElement: first_elem,
                                        NumElements: num_elems,
                                        StructureByteStride: 0,
                                        CounterOffsetInBytes: 0,
                                        Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                                    },
                                },
                            };
                            // SAFETY: validated buffer & `R32_UINT` UAV desc written to both our
                            // bound shader-visible dynamic slot and our per-thread CPU slot.
                            unsafe {
                                device_host.device.CreateUnorderedAccessView(
                                    &shadow.buffer,
                                    None::<&ID3D12Resource>,
                                    Some(&buf_uav_desc),
                                    host_heap.cpu(index),
                                );
                                device_host.device.CreateUnorderedAccessView(
                                    &shadow.buffer,
                                    None::<&ID3D12Resource>,
                                    Some(&buf_uav_desc),
                                    cpu,
                                );
                            }
                            if !fenced {
                                crate::barriers::full(list);
                                fenced = true;
                            }
                            shadow.gpu_writes_held(list, address, len);
                            if shadow.writes_stay() || shadow.owned() {
                                list.note_gpu_write(&shadow, address, len);
                            }
                            list.keep(&shadow.buffer);
                            let (sync_common, access_common) = if is_compute {
                                (
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING
                                        | D3D12_BARRIER_SYNC_COPY
                                        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                                    D3D12_BARRIER_ACCESS_COMMON,
                                )
                            } else {
                                (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
                            };
                            // SAFETY: `shadow.buffer` is kept alive by `list`; barrier brackets
                            // `ClearUnorderedAccessViewUint` cleanly inside `UNORDERED_ACCESS`.
                            let to_uav = D3D12_BUFFER_BARRIER {
                                SyncBefore: sync_common,
                                SyncAfter: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                                AccessBefore: access_common,
                                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                pResource: unsafe { std::mem::transmute_copy(&shadow.buffer) },
                                Offset: 0,
                                Size: u64::MAX,
                            };
                            let to_group = D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_BUFFER,
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 {
                                    pBufferBarriers: &to_uav,
                                },
                            };
                            let from_uav = D3D12_BUFFER_BARRIER {
                                SyncBefore: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                                SyncAfter: sync_common,
                                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                AccessAfter: access_common,
                                pResource: unsafe { std::mem::transmute_copy(&shadow.buffer) },
                                Offset: 0,
                                Size: u64::MAX,
                            };
                            let from_group = D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_BUFFER,
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 {
                                    pBufferBarriers: &from_uav,
                                },
                            };
                            // SAFETY: open list; `host_heap` is bound, `index` and `cpu` hold
                            // matching UAV descriptors, and `shadow.buffer` is kept alive.
                            if pod_on {
                                crate::host::frame_compiler::pod_record_enhanced_barriers(
                                    list.id(),
                                    pod_q,
                                    &[],
                                    &[(
                                        shadow.buffer.clone(),
                                        sync_common.0 as u32,
                                        D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
                                        access_common.0 as u32,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                                        0,
                                        u64::MAX,
                                    )],
                                );
                                crate::host::frame_compiler::pod_record_clear_uav_uint(
                                    list.id(),
                                    pod_q,
                                    host_heap.gpu_handle(index).ptr,
                                    &shadow.buffer,
                                    Some(buf_uav_desc),
                                    [bits; 4],
                                    None,
                                );
                                crate::host::frame_compiler::pod_record_enhanced_barriers(
                                    list.id(),
                                    pod_q,
                                    &[],
                                    &[(
                                        shadow.buffer.clone(),
                                        D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
                                        sync_common.0 as u32,
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                                        access_common.0 as u32,
                                        0,
                                        u64::MAX,
                                    )],
                                );
                            }
                            if !pod_skip_worker_com(list.id()) {
                                unsafe {
                                    list.list7.Barrier(&[to_group]);
                                    crate::barriers::note_cbv_write_barrier();
                                    list.list.ClearUnorderedAccessViewUint(
                                        host_heap.gpu_handle(index),
                                        cpu,
                                        &shadow.buffer,
                                        &[bits; 4],
                                        &[],
                                    );
                                    list.list7.Barrier(&[from_group]);
                                    crate::barriers::note_cbv_write_barrier();
                                }
                            }
                            cleared_buffers += 1;
                            continue;
                        }
                    }
                    buffers += 1;
                    continue;
                }
                RtDropOutput::UnmadeView => {
                    unmade.view += 1;
                    continue;
                }
                RtDropOutput::Twin => {
                    unmade.twin += 1;
                    continue;
                }
                RtDropOutput::BadLayout => {
                    unmade.bad_layout += 1;
                    continue;
                }
                RtDropOutput::BadDesc => {
                    unmade.bad_desc += 1;
                    continue;
                }
                RtDropOutput::OutOfTexture => {
                    unmade.out_of_texture += 1;
                    continue;
                }
            };
            // A program that stores to no texture leaves its texture views as they are.
            if !t.stores_images {
                continue;
            }
            // Skip texture UAVs proved read-only or partial-channel-preserving in `shaders/replace/`.
            if rt_drop_skip_texture(hash, k, format) {
                continue;
            }
            let Some(cpu) = rt_drop_clear_cpu_slot() else {
                unmade.view += 1;
                continue;
            };
            let Some(index) = self.single(heap_key, host_heap) else {
                unmade.view += 1;
                continue;
            };
            // SAFETY: validated texture & UAV desc written to both our bound shader-visible
            // dynamic slot and our per-thread non-shader-visible CPU descriptor slot.
            unsafe {
                device_host.device.CreateUnorderedAccessView(
                    &texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    host_heap.cpu(index),
                );
                device_host.device.CreateUnorderedAccessView(
                    &texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    cpu,
                );
            }
            if !fenced {
                crate::barriers::full(list);
                fenced = true;
            }
            // Mirror the dispatch bind's texture-write note so list state/refreshes stay coherent.
            let _ = readable(
                list,
                ResourceType::Uav,
                &view,
                None,
                true,
                &mut self.cast_use_dirty,
                &mut self.cast_use,
                &mut self.fed_held_list,
            );
            self.seen.textures_now(list);
            list.keep(&texture);
            let bits = rt_drop_clear_bits(hash, k, format);
            if let Some(trans) = restore {
                let sub = D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: u32::MAX,
                    NumMipLevels: 0,
                    FirstArraySlice: 0,
                    NumArraySlices: 0,
                    FirstPlane: 0,
                    NumPlanes: 0,
                };
                // SAFETY: `texture` is kept alive by `list`; round-trip restores `original_layout`
                // so `list.entries` layout tracking stays exact.
                let to_uav = D3D12_TEXTURE_BARRIER {
                    SyncBefore: trans.layout_sync,
                    SyncAfter: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                    AccessBefore: trans.layout_access,
                    AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    LayoutBefore: trans.original_layout,
                    LayoutAfter: trans.uav_layout,
                    pResource: unsafe { std::mem::transmute_copy(&texture) },
                    Subresources: sub,
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                };
                let to_group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: &to_uav,
                    },
                };
                let (from_sync_after, from_acc_after) =
                    if trans.original_layout == D3D12_BARRIER_LAYOUT_UNDEFINED {
                        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_NO_ACCESS)
                    } else {
                        (trans.layout_sync, trans.layout_access)
                    };
                let from_uav = D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                    SyncAfter: from_sync_after,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: from_acc_after,
                    LayoutBefore: trans.uav_layout,
                    LayoutAfter: trans.original_layout,
                    pResource: unsafe { std::mem::transmute_copy(&texture) },
                    Subresources: sub,
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                };
                let from_group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: &from_uav,
                    },
                };
                // SAFETY: open list; `host_heap` is currently bound on `list`, `index` is reserved
                // for this list's lifetime, `cpu` holds the identical non-shader-visible view, and
                // `texture` is kept alive by `list`.
                let mut pod_uav_ok = !pod_on;
                if pod_on {
                    let sub_arr = [u32::MAX, 0, 0, 0, 0, 0];
                    let to_ok = crate::host::frame_compiler::pod_record_texture_barriers(
                        list.id(),
                        pod_q,
                        &[crate::host::frame_compiler::PodTextureBarrierInput {
                            resource: texture.clone(),
                            sync_before: trans.layout_sync.0 as u32,
                            sync_after: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
                            acc_before: trans.layout_access.0 as u32,
                            acc_after: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                            layout_before: trans.original_layout.0 as u32,
                            layout_after: trans.uav_layout.0 as u32,
                            sub: sub_arr,
                            flags: 0,
                        }],
                    );
                    if to_ok {
                        crate::host::frame_compiler::pod_record_clear_uav_uint(
                            list.id(),
                            pod_q,
                            host_heap.gpu_handle(index).ptr,
                            &texture,
                            desc,
                            [bits; 4],
                            None,
                        );
                        pod_uav_ok = crate::host::frame_compiler::pod_record_texture_barriers(
                            list.id(),
                            pod_q,
                            &[crate::host::frame_compiler::PodTextureBarrierInput {
                                resource: texture.clone(),
                                sync_before: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32,
                                sync_after: from_sync_after.0 as u32,
                                acc_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
                                acc_after: from_acc_after.0 as u32,
                                layout_before: trans.uav_layout.0 as u32,
                                layout_after: trans.original_layout.0 as u32,
                                sub: sub_arr,
                                flags: 0,
                            }],
                        );
                    }
                    if !pod_uav_ok {
                        list.materialize_pod_prefix(
                            crate::host::frame_compiler::PodFallbackReason::TexBarrier,
                        );
                    }
                }
                if !pod_uav_ok || !pod_skip_worker_com(list.id()) {
                    unsafe {
                        list.list7.Barrier(&[to_group]);
                        list.list.ClearUnorderedAccessViewUint(
                            host_heap.gpu_handle(index),
                            cpu,
                            &texture,
                            &[bits; 4],
                            &[],
                        );
                        list.list7.Barrier(&[from_group]);
                    }
                }
            } else {
                // SAFETY: open list; `host_heap` is currently bound on `list`, `index` is reserved
                // for this list's lifetime, `cpu` holds the identical non-shader-visible view, and
                // `texture` is kept alive by `list`.
                if pod_on {
                    crate::host::frame_compiler::pod_record_clear_uav_uint(
                        list.id(),
                        pod_q,
                        host_heap.gpu_handle(index).ptr,
                        &texture,
                        desc,
                        [bits; 4],
                        None,
                    );
                }
                if !pod_skip_worker_com(list.id()) {
                    unsafe {
                        list.list.ClearUnorderedAccessViewUint(
                            host_heap.gpu_handle(index),
                            cpu,
                            &texture,
                            &[bits; 4],
                            &[],
                        );
                    }
                }
            }
            views += 1;
        }
        if fenced {
            // Clear `last_global_valid` + mark real GPU work before the trailing `full` barrier
            // so `BF_DEDUP_GLOBAL` never elides it and `opt_skip_empty_lists` never skips the list.
            list.mark_gpu_work();
            list.note_all_stages();
            list.note_prior_gpu_write();
            crate::barriers::full(list);
        }
        rt_drop_cleared_log(hash, views, cleared_buffers, buffers, unmade);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RtGuardOutcome {
    Pass,
    Drop,
    DropAndClear,
}

#[inline]
pub(super) const fn rt_drop_clear_eligible(pool_ready: bool, rt_disabled: bool) -> bool {
    pool_ready || rt_disabled
}

#[cold]
#[inline(never)]
pub(super) fn check_stage_rt_guards_cold(
    list: &HostList,
    stage: &crate::pipeline::host::Stage,
    plan: &crate::pipeline::host::Plan,
) -> RtGuardOutcome {
    if stage.walks_listed {
        crate::rt::walks_bound(&stage.shader.hash);
    }
    if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
        // Clear UAV outputs when dropped by either the RT hold (`pool_ready`) or
        // explicit/RDNA2 HW-RT-off without EmptyFallback (`rt_disabled`); pre-init stays `Drop`.
        return if rt_drop_clear_eligible(crate::rt::pool().is_some(), crate::rt::is_disabled()) {
            RtGuardOutcome::DropAndClear
        } else {
            RtGuardOutcome::Drop
        };
    }
    if plan.memory && !plan.structures {
        crate::rt::walks_unbuilt(&stage.shader.hash);
        if crate::rt::drop_unbuilt_walks() {
            return RtGuardOutcome::DropAndClear;
        }
    }
    RtGuardOutcome::Pass
}

/// `0` = uninitialized, `1` = tracking off (NVIDIA/Intel default with no RT hold),
/// `2` = tracking on (AMD, explicit `LARP_RT_HOLD_FRAMES > 0`, or after any RT drop clear).
pub(super) static RT_DROP_CLEAR_TRACK_RAN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline(always)]
pub(super) fn rt_drop_clear_track_ran_active() -> bool {
    let s = RT_DROP_CLEAR_TRACK_RAN.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    rt_drop_clear_track_ran_init()
}

#[cold]
#[inline(never)]
pub(super) fn rt_drop_clear_track_ran_init() -> bool {
    let amd = crate::host::host().is_some_and(|h| h.is_amd());
    let hold_frames = std::env::var("LARP_RT_HOLD_FRAMES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(if amd { 60 } else { 0 });
    let track = crate::rt::drop_unbuilt_walks() || hold_frames > 0;
    // Preserve `2` if a drop clear already flipped it concurrently.
    let target = if track { 2 } else { 1 };
    let _ = RT_DROP_CLEAR_TRACK_RAN.compare_exchange(0, target, Ordering::Relaxed, Ordering::Relaxed);
    RT_DROP_CLEAR_TRACK_RAN.load(Ordering::Relaxed) == 2
}

/// Programs whose RT dispatches ran in the current frame (`(hash_u64, frame)`), so a later
/// dropped dispatch of the same program in the same frame does not clear its prior output.
pub(super) static RT_DROP_CLEAR_RAN: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Counters for `W12A-18a` dropped RT output clears:
/// `[0]` dispatches cleared, `[1]` views cleared, `[2]` buffers skipped,
/// `[3]` dispatches skipped (ran earlier this frame),
/// `[4]` unmade view/heap/resource, `[5]` depth twin, `[6]` bad barrier layout,
/// `[7]` incompatible UAV desc, `[8]` out-of-texture view range.
pub(super) const RT_DC_DISPATCHES: usize = 0;
pub(super) const RT_DC_VIEWS: usize = 1;
pub(super) const RT_DC_BUFFERS: usize = 2;
pub(super) const RT_DC_RAN_NOW: usize = 3;
pub(super) const RT_DC_UNMADE_VIEW: usize = 4;
pub(super) const RT_DC_UNMADE_TWIN: usize = 5;
pub(super) const RT_DC_UNMADE_BAD_LAYOUT: usize = 6;
pub(super) const RT_DC_UNMADE_BAD_DESC: usize = 7;
pub(super) const RT_DC_UNMADE_OUT_OF_TEXTURE: usize = 8;
pub(super) const RT_DC_BUFFERS_CLEARED: usize = 9;
pub(super) static RT_DROP_CLEAR_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RtDropUnmade {
    pub(super) view: u32,
    pub(super) twin: u32,
    pub(super) bad_layout: u32,
    pub(super) bad_desc: u32,
    pub(super) out_of_texture: u32,
}

impl RtDropUnmade {
    pub(super) const fn total(self) -> u32 {
        self.view + self.twin + self.bad_layout + self.bad_desc + self.out_of_texture
    }

    pub(super) const fn view_only(n: u32) -> Self {
        Self {
            view: n,
            twin: 0,
            bad_layout: 0,
            bad_desc: 0,
            out_of_texture: 0,
        }
    }
}

pub(super) fn rt_drop_clear_note_ran_in(ran: &mut Vec<(u64, u64)>, key: u64, now: u64) {
    match ran.iter_mut().find(|(k, _)| *k == key) {
        Some(at) => at.1 = now,
        None => ran.push((key, now)),
    }
}

pub(super) fn rt_drop_clear_is_due_in(ran: &[(u64, u64)], key: u64, now: u64) -> bool {
    !(now != 0 && ran.iter().any(|&(k, at)| k == key && at == now))
}

#[cold]
#[inline(never)]
pub(super) fn rt_drop_clear_note_ran_cold(p: &HostPipeline) {
    thread_local! {
        // Per-thread dedup ring so repeated dispatches of the same RT program within one
        // frame avoid re-locking `RT_DROP_CLEAR_RAN`.
        static TLS_RAN: std::cell::Cell<([(u64, u64); 8], usize)> =
            const { std::cell::Cell::new(([(0, 0); 8], 0)) };
    }
    let now = crate::frame::current();
    if now == 0 {
        return;
    }
    for stage in &p.stages {
        if !(stage.heap_structures || stage.plan.structures || stage.plan.memory) {
            continue;
        }
        let Ok(key) = u64::from_str_radix(&stage.shader.hash, 16) else {
            continue;
        };
        let already_noted = TLS_RAN.with(|c| {
            let (mut ring, mut next) = c.get();
            if ring.contains(&(key, now)) {
                return true;
            }
            ring[next % ring.len()] = (key, now);
            next = next.wrapping_add(1);
            c.set((ring, next));
            false
        });
        if !already_noted {
            let mut ran = RT_DROP_CLEAR_RAN.lock().unwrap_or_else(|e| e.into_inner());
            rt_drop_clear_note_ran_in(&mut ran, key, now);
        }
    }
}

pub(super) fn rt_drop_clear_due(hash: &str) -> bool {
    let now = crate::frame::current();
    let due = u64::from_str_radix(hash, 16).map_or(true, |key| {
        let ran = RT_DROP_CLEAR_RAN.lock().unwrap_or_else(|e| e.into_inner());
        rt_drop_clear_is_due_in(&ran, key, now)
    });
    if !due {
        RT_DROP_CLEAR_STATS[RT_DC_RAN_NOW].fetch_add(1, Ordering::Relaxed);
    }
    due
}

pub(super) fn rt_drop_cleared_log(
    hash: &str,
    views: u32,
    cleared_buffers: u32,
    buffers: u32,
    unmade: RtDropUnmade,
) {
    let add = |i: usize, n: u32| -> u64 {
        if n == 0 {
            0
        } else {
            RT_DROP_CLEAR_STATS[i].fetch_add(u64::from(n), Ordering::Relaxed)
        }
    };
    add(RT_DC_VIEWS, views);
    add(RT_DC_BUFFERS_CLEARED, cleared_buffers);
    add(RT_DC_BUFFERS, buffers);
    add(RT_DC_UNMADE_VIEW, unmade.view);
    add(RT_DC_UNMADE_TWIN, unmade.twin);
    add(RT_DC_UNMADE_BAD_LAYOUT, unmade.bad_layout);
    add(RT_DC_UNMADE_BAD_DESC, unmade.bad_desc);
    add(RT_DC_UNMADE_OUT_OF_TEXTURE, unmade.out_of_texture);
    let cleared_any = views > 0 || cleared_buffers > 0;
    let dispatches = if cleared_any { add(RT_DC_DISPATCHES, 1) + 1 } else { 0 };
    {
        static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.iter().any(|h| h == hash) {
            said.push(hash.to_owned());
            let total = unmade.total();
            if cleared_any {
                tracing::info!(
                    hash,
                    views,
                    cleared_buffers,
                    buffers,
                    unmade = total,
                    unmade_view = unmade.view,
                    unmade_twin = unmade.twin,
                    unmade_bad_layout = unmade.bad_layout,
                    unmade_bad_desc = unmade.bad_desc,
                    unmade_out_of_texture = unmade.out_of_texture,
                    "host ray tracing: cleared dropped dispatch's declared UAV outputs"
                );
            } else {
                tracing::warn!(
                    hash,
                    buffers,
                    unmade = total,
                    unmade_view = unmade.view,
                    unmade_twin = unmade.twin,
                    unmade_bad_layout = unmade.bad_layout,
                    unmade_bad_desc = unmade.bad_desc,
                    unmade_out_of_texture = unmade.out_of_texture,
                    "host ray tracing: dropped dispatch had no clearable UAV output, left dropped as-is"
                );
            }
        }
    }
    if dispatches.is_power_of_two() {
        let c = |i: usize| RT_DROP_CLEAR_STATS[i].load(Ordering::Relaxed);
        let unmade_view = c(RT_DC_UNMADE_VIEW);
        let unmade_twin = c(RT_DC_UNMADE_TWIN);
        let unmade_bad_layout = c(RT_DC_UNMADE_BAD_LAYOUT);
        let unmade_bad_desc = c(RT_DC_UNMADE_BAD_DESC);
        let unmade_out_of_texture = c(RT_DC_UNMADE_OUT_OF_TEXTURE);
        let textures_unmade = unmade_view
            + unmade_twin
            + unmade_bad_layout
            + unmade_bad_desc
            + unmade_out_of_texture;
        tracing::info!(
            dispatches,
            views = c(RT_DC_VIEWS),
            buffers_cleared = c(RT_DC_BUFFERS_CLEARED),
            buffers_left = c(RT_DC_BUFFERS),
            textures_unmade,
            unmade_view,
            unmade_twin,
            unmade_bad_layout,
            unmade_bad_desc,
            unmade_out_of_texture,
            left_ran_this_frame = c(RT_DC_RAN_NOW),
            "host ray tracing: dropped dispatches whose UAV outputs were cleared, so far"
        );
    }
}

/// The directional-light distant shadow trace programs whose output at table entry `10`
/// stores `255` (`1.0` lit, 0 accumulated frames) where rays miss (`47-clancy-larp 4c187ff`,
/// `W12A-18a`, GPL-3.0-or-later), plus `CS_TraceShadowRays_Checkerboard`
/// (`559d9f0184e15fe3`, entries `10` and `11` on `R8`/`R16`/`R32`):
/// `CS_RTDistantShadowTraceLeakPlug32_Tiled`,
/// `CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled`,
/// `CS_RTDistantShadowTrace32_Tiled`,
/// `CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled`,
/// `CS_TraceShadowRays_Checkerboard`.
pub(super) const RT_DROP_LIT_WHERE_MISSED: [&str; 5] = [
    "e8c962358d862e3f",
    "afeea48bbb9913ad",
    "a1b20bc47e3c9597",
    "17829ac71aab4e8d",
    "559d9f0184e15fe3",
];
pub(super) const RT_DROP_LIT_ENTRY: u32 = 10;

/// Verified ray-miss scalar clear values for dropped RT buffer UAV outputs (`5.0.3`, `#28`).
/// Atomic bin counters, read-modify-write bitfields, and stride-3 packed hit records are
/// intentionally excluded so shared/structured buffers are never corrupted.
pub(super) fn rt_drop_buffer_clear_bits(hash: &str, entry: u32) -> Option<u32> {
    if crate::rt::parse_drop_neutral_buf_env() == Some(false) {
        return None;
    }
    crate::rt::drop_neutral_buf_clear_bits(hash, entry)
}

/// Computes a 4-byte-aligned `(FirstElement, NumElements)` range for a `DXGI_FORMAT_R32_UINT`
/// buffer UAV clear, strictly clamped inside the backing host buffer's byte length `host_len`.
pub(super) fn rt_drop_buffer_uav_elements(host_offset: u64, view_len: u64, host_len: u64) -> Option<(u64, u32)> {
    if (host_offset & 3) != 0 || host_offset >= host_len {
        return None;
    }
    let avail = host_len - host_offset;
    let clamped = view_len.min(avail);
    let elems = clamped / 4;
    if elems == 0 {
        return None;
    }
    Some((host_offset / 4, elems.min(u64::from(u32::MAX)) as u32))
}

/// Skips dropped-RT texture UAV clears that would corrupt read-only inputs, partial-channel
/// textures, or unexpected shader-bin formats verified in `shaders/replace/`.
pub(super) fn rt_drop_skip_texture(hash: &str, entry: u32, format: DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match (hash, entry) {
        // `RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`:
        // - `k = 18` (+576u, L11738) writes only `.x` while preserving `.yzw`.
        // - `k = 20` (+640u, L337) is read-only input.
        ("6d7fe7745ab9c6d8", 18 | 20) => true,
        // - `k = 19` (+608u, L11932-11958) holds shader bin ID (`0xFFFF` = no hit); only clear on
        //   R16/R32 integer formats.
        ("6d7fe7745ab9c6d8", 19) => !matches!(format, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT),
        _ => false,
    }
}

pub(super) fn rt_drop_one_wide_channel(format: DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    matches!(
        format,
        DXGI_FORMAT_R32_FLOAT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
            | DXGI_FORMAT_R8_UNORM
    )
}

pub(super) fn rt_drop_clear_bits(hash: &str, entry: u32, format: DXGI_FORMAT) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    if hash == "6d7fe7745ab9c6d8" && entry == 19 {
        return if matches!(format, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
            0xFFFF
        } else {
            0
        };
    }
    let lit_entry = entry == RT_DROP_LIT_ENTRY
        || (hash == "559d9f0184e15fe3" && entry == 11);
    if !lit_entry || !RT_DROP_LIT_WHERE_MISSED.contains(&hash) {
        return 0;
    }
    if rt_drop_one_wide_channel(format) {
        return 255;
    }
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(
            hash,
            format = format.0,
            "host ray tracing: dropped distant shadow output format does not take 255 lit value; clearing to 0"
        );
    }
    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RtDropLayoutTransition {
    pub(super) original_layout: D3D12_BARRIER_LAYOUT,
    pub(super) uav_layout: D3D12_BARRIER_LAYOUT,
    pub(super) layout_sync: D3D12_BARRIER_SYNC,
    pub(super) layout_access: D3D12_BARRIER_ACCESS,
}

pub(super) fn rt_drop_layout_is_depth(layout: u32) -> bool {
    layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32
        || layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 as u32
}

pub(super) fn rt_drop_clear_layout_transition(layout: u32, is_compute: bool) -> Option<RtDropLayoutTransition> {
    if rt_drop_layout_is_depth(layout) {
        return None;
    }
    let uav_layout = if is_compute {
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
    } else {
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
    };
    let (layout_sync, layout_access) = match layout {
        x if x == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32 => (
            if is_compute {
                D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING
            } else {
                D3D12_BARRIER_SYNC_ALL_SHADING
            },
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ),
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0 as u32 && !is_compute => (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ),
        x if x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32 => (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ),
        x if x == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32 =>
        {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE.0 as u32 && !is_compute => {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
        }
        x if x == D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32 =>
        {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST.0 as u32 && !is_compute => {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
        }
        x if x == D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32 =>
        {
            (
                if is_compute {
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING
                        | D3D12_BARRIER_SYNC_RAYTRACING
                        | D3D12_BARRIER_SYNC_COPY
                } else {
                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY
                },
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE,
            )
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32 && !is_compute => {
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        }
        x if x == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32 && !is_compute => (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
        ),
        x if x == D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE.0 as u32 && !is_compute => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
        ),
        x if x == D3D12_BARRIER_LAYOUT_RESOLVE_DEST.0 as u32 && !is_compute => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_DEST,
        ),
        x if x == D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32 && !is_compute => (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        ),
        _ => return None,
    };
    Some(RtDropLayoutTransition {
        original_layout: D3D12_BARRIER_LAYOUT(layout as i32),
        uav_layout,
        layout_sync,
        layout_access,
    })
}

pub(super) fn rt_drop_clear_layout_ok(layout: u32) -> bool {
    matches!(
        layout,
        x if x == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMMON.0 as u32
            || x == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32
            || x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON.0 as u32
            || x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32
    )
}

pub(super) enum RtDropOutput {
    Texture(
        ID3D12Resource,
        Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        DXGI_FORMAT,
        Option<RtDropLayoutTransition>,
    ),
    Buffer,
    UnmadeView,
    Twin,
    BadLayout,
    BadDesc,
    OutOfTexture,
}

pub(super) fn rt_drop_uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    #[repr(C, align(8))]
    struct Aligned10([u32; 10]);
    const {
        assert!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
        assert!(std::mem::align_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() <= 8);
    }
    let mut aligned = Aligned10(*words);
    aligned.0[0] = crate::resource::pc_format(aligned.0[0]);
    // SAFETY: 40 bytes in the host's layout, 8-byte aligned.
    unsafe { std::ptr::from_ref(&aligned).cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>().read() }
}

pub(super) fn rt_drop_typed_uav_supported(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static FAST: [AtomicU8; 192] = [const { AtomicU8::new(0) }; 192];
    if let Some(cell) = FAST.get(format as usize) {
        let v = cell.load(Relaxed);
        if v != 0 {
            return v == 2;
        }
    }
    static KNOWN: std::sync::Mutex<Vec<(u32, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        if let Some(cell) = FAST.get(format as usize) {
            cell.store(if ok { 2 } else { 1 }, Relaxed);
        }
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = crate::host::host().is_some_and(|h| {
        // SAFETY: plain `CheckFeatureSupport` query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && (support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0
    });
    known.push((format, ok));
    if let Some(cell) = FAST.get(format as usize) {
        cell.store(if ok { 2 } else { 1 }, Relaxed);
    }
    ok
}

/// Validates that `tex_desc` + optional UAV `desc` (normalizing sRGB/same-family format
/// in place just like `descriptor::host::fits_desc`) can legally create a texture UAV
/// for `ClearUnorderedAccessViewUint`.
pub(super) fn rt_drop_uav_fits_desc(
    tex_desc: &D3D12_RESOURCE_DESC,
    mut desc: Option<&mut D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    typed_uav_ok: impl Fn(u32) -> bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, SRGB, family, target_format};
    if tex_desc.SampleDesc.Count > 1 {
        return false;
    }
    let view_dim = desc.as_ref().map(|d| d.ViewDimension);
    let dim_ok = matches!(
        (tex_desc.Dimension, view_dim),
        (
            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            None | Some(D3D12_UAV_DIMENSION_TEXTURE1D | D3D12_UAV_DIMENSION_TEXTURE1DARRAY),
        ) | (
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            None | Some(D3D12_UAV_DIMENSION_TEXTURE2D | D3D12_UAV_DIMENSION_TEXTURE2DARRAY),
        ) | (D3D12_RESOURCE_DIMENSION_TEXTURE3D, None | Some(D3D12_UAV_DIMENSION_TEXTURE3D))
    );
    if !dim_ok {
        return false;
    }
    let allowed = (tex_desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0;
    let own = tex_desc.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        return false;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    let mut format = desc.as_deref_mut().map(|d| &mut d.Format);
    if let Some(fmt) = format.as_deref_mut()
        && let Some(&(_, linear)) = SRGB.iter().find(|&&(s, _)| s == fmt.0 as u32)
    {
        fmt.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && typed_uav_ok(own);
    }
    if view != own && target_format(view) == own {
        if let Some(fmt) = format {
            *fmt = tex_desc.Format;
        }
        return typed_uav_ok(own);
    }
    if family(view) != family(own) {
        return false;
    }
    if let Some(fmt) = format
        && !typeless
    {
        *fmt = tex_desc.Format;
        return typed_uav_ok(own);
    }
    typed_uav_ok(view)
}

pub(super) fn rt_drop_output(view: &View, list: &HostList, is_compute: bool) -> RtDropOutput {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
    let resolved;
    let (resource, desc_words) = match view {
        View::Unordered(resource, _, desc) => (*resource as This, desc.as_ref()),
        View::Placed(true, resource, _) if resource[0] == 1 => return RtDropOutput::Buffer,
        View::Placed(true, ..) => {
            resolved = crate::descriptor::host::placed_texture(view);
            match resolved.as_ref() {
                Some(View::Unordered(resource, _, desc)) => (*resource as This, desc.as_ref()),
                _ => return RtDropOutput::UnmadeView,
            }
        }
        View::Constant(..) => return RtDropOutput::Buffer,
        _ => return RtDropOutput::UnmadeView,
    };
    if crate::resource::buffer_bytes(resource).is_some() {
        return RtDropOutput::Buffer;
    }
    let Some(texture) = crate::resource::host_resource(resource) else {
        return RtDropOutput::UnmadeView;
    };
    // Depth texture UAVs live on a colour twin not named by title barriers: peek without marking asked (`V7-A2`).
    if crate::resource::twin_peek(resource).is_some() {
        return RtDropOutput::Twin;
    }
    let restore = if let Some((copy, _)) = crate::resource::host_side(resource)
        && let Some(layout) = list.layout_now(&copy)
        && !rt_drop_clear_layout_ok(layout)
    {
        let Some(trans) = rt_drop_clear_layout_transition(layout, is_compute) else {
            return RtDropOutput::BadLayout;
        };
        Some(trans)
    } else {
        None
    };
    // SAFETY: live host `ID3D12Resource`.
    let tex_desc = unsafe { texture.GetDesc() };
    let mut desc = desc_words.map(rt_drop_uav_desc);
    if !rt_drop_uav_fits_desc(&tex_desc, desc.as_mut(), rt_drop_typed_uav_supported) {
        return RtDropOutput::BadDesc;
    }
    if let Some(d) = &desc
        && !crate::descriptor::host::in_texture(texture, &crate::descriptor::host::view_words(d), 2, true)
    {
        return RtDropOutput::OutOfTexture;
    }
    let format = match desc.as_ref().map(|d| d.Format) {
        Some(f) if f != DXGI_FORMAT_UNKNOWN => f,
        _ => tex_desc.Format,
    };
    RtDropOutput::Texture(texture.clone(), desc, format, restore)
}

/// Per-thread 16-slot non-shader-visible CBV/SRV/UAV descriptor heap ring for
/// `ClearUnorderedAccessViewUint`'s CPU descriptor handle argument (`W12A-18a`).
pub(super) fn rt_drop_clear_cpu_slot() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    const SLOTS: u32 = 16;
    thread_local! {
        static HEAP: std::cell::RefCell<Option<(ID3D12DescriptorHeap, usize, u32, u32)>> =
            const { std::cell::RefCell::new(None) };
    }
    HEAP.with_borrow_mut(|heap| {
        if heap.is_none() {
            let host = crate::host::host()?;
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: plain descriptor heap creation on live device.
            let made: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&desc) }.ok()?;
            // SAFETY: live heap.
            let start = unsafe { made.GetCPUDescriptorHandleForHeapStart() }.ptr;
            // SAFETY: plain device query.
            let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
            *heap = Some((made, start, step, 0));
        }
        let (_, start, step, next) = heap.as_mut()?;
        let at = *start + (*next as usize) * (*step as usize);
        *next = (*next + 1) % SLOTS;
        Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at })
    })
}
