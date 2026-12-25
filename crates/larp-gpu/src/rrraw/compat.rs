//! Self-contained compatibility and Enhanced Barrier helpers for `rrraw`,
//! keeping unowned files (`barriers.rs`, `dlss.rs`, `rr.rs`, `indirect.rs`,
//! `resource.rs`, `vendor.rs`, `descriptor/host.rs`, `list.rs`) untouched until
//! the coordinator wires final glue.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

use crate::barriers::{
    self, ACCESS_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING,
    SYNC_COMPUTE_SHADING,
};
use crate::descriptor::View;
use crate::host::HostList;

// ---------------------------------------------------------------------------
// Enhanced Barrier helpers (zero legacy barrier calls)
// ---------------------------------------------------------------------------

/// Flushes open barrier batches and pending splits on `list` before a raw pass.
#[inline]
pub(crate) fn flush_barriers(list: &HostList) {
    barriers::flush_open_guest_splits(list);
}

/// Emits Enhanced texture barriers on `list7` directly (`barriers::record_textures7`),
/// chaining through `barriers::loom_flush_with_textures` when Loom has pending work.
#[inline]
pub(crate) fn record_textures(list: &HostList, tex: &[barriers::Texture]) {
    if tex.is_empty() {
        return;
    }
    list.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::Other);
    if !barriers::loom_flush_with_textures(list, tex) {
        barriers::record_textures7(&list.list7, tex);
    }
    list.mark_gpu_work();
}

/// Converts legacy state transitions on `rrraw`-owned private textures into
/// D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`).
pub(crate) fn transition_textures(
    list: &ID3D12GraphicsCommandList,
    transitions: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    if transitions.is_empty() {
        return;
    }
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return;
    };
    let list_type = unsafe { list.GetType() };
    let tex: Vec<barriers::Texture> = transitions
        .iter()
        .map(|&(res, before, after)| barriers::state_transition_texture(res, before, after, list_type))
        .collect();
    barriers::record_textures7(&list7, &tex);
}

/// Converts a single legacy state transition on a `rrraw`-owned private buffer into
/// a whole-buffer Enhanced Barrier (`ID3D12GraphicsCommandList7::Barrier`).
pub(crate) fn transition_buffer(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return;
    };
    let list_type = unsafe { list.GetType() };
    let (bs, ba, _) = barriers::state_to_barrier_sync_access_layout(before);
    let (as_, aa, _) = barriers::state_to_barrier_sync_access_layout(after);
    barriers::transition_buffer_enhanced7(
        &list7,
        res,
        barriers::queue_safe_sync(bs, list_type),
        barriers::queue_safe_sync(as_, list_type),
        ba,
        aa,
    );
}

/// Emits Enhanced whole-buffer barriers given `(sync, access)` pairs in ONE `Barrier()` call on `list7`.
pub(crate) fn record_whole_buffers(
    list7: &ID3D12GraphicsCommandList7,
    items: &[([u32; 2], [u32; 2], &ID3D12Resource)],
) {
    const STACK_CAP: usize = 4;
    if items.is_empty() {
        return;
    }
    let make = |(sync, access, res): ([u32; 2], [u32; 2], &ID3D12Resource)| D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
        Offset: 0,
        Size: u64::MAX,
    };
    let submit = |barriers: &mut [D3D12_BUFFER_BARRIER]| {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: barriers.as_ptr(),
            },
        };
        // SAFETY: `barriers` holds live cloned `ID3D12Resource` handles for the duration of
        // `Barrier`, and each `ManuallyDrop` handle is explicitly dropped immediately after.
        unsafe {
            list7.Barrier(&[group]);
            for barrier in barriers {
                std::mem::ManuallyDrop::drop(&mut barrier.pResource);
            }
        }
    };
    if items.len() <= STACK_CAP {
        let mut stack: [std::mem::MaybeUninit<D3D12_BUFFER_BARRIER>; STACK_CAP] =
            [const { std::mem::MaybeUninit::uninit() }; STACK_CAP];
        for (slot, &item) in stack.iter_mut().zip(items.iter()) {
            slot.write(make(item));
        }
        // SAFETY: the first `items.len()` elements were just initialized.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(stack.as_mut_ptr().cast::<D3D12_BUFFER_BARRIER>(), items.len())
        };
        submit(slice);
    } else {
        let mut raw: Vec<D3D12_BUFFER_BARRIER> = items.iter().copied().map(make).collect();
        submit(&mut raw);
    }
}

/// Emits an Enhanced UAV barrier for a private texture or buffer resource on `list7`.
pub(crate) fn uav_resource_barrier(
    list7: &ID3D12GraphicsCommandList7,
    res: &ID3D12Resource,
    is_buffer: bool,
    list_type: D3D12_COMMAND_LIST_TYPE,
) {
    let sync = barriers::queue_safe_sync(SYNC_ALL_SHADING, list_type);
    if is_buffer {
        let b = barriers::buffer_uav_raw(res.as_raw(), sync);
        barriers::record_globals_and_buffers7(list7, &[], &[b]);
    } else {
        let t = barriers::state_transition_texture(
            res,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            list_type,
        );
        barriers::record_textures7(list7, &[t]);
    }
}

/// Emits a batch of Enhanced barriers (texture state transitions + buffer UAV barriers)
/// in minimal `Barrier()` calls directly via `ID3D12GraphicsCommandList7`.
pub(crate) fn record_mixed_enhanced(
    list: &ID3D12GraphicsCommandList,
    textures: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
    buffers_uav: &[&ID3D12Resource],
    buffers_trans: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return;
    };
    let list_type = unsafe { list.GetType() };
    let mut tex_b = Vec::with_capacity(textures.len());
    for &(res, before, after) in textures {
        if before == after && before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            continue;
        }
        tex_b.push(barriers::state_transition_texture(res, before, after, list_type));
    }
    let sync = barriers::queue_safe_sync(SYNC_COMPUTE_SHADING, list_type);
    let mut buf_b = Vec::with_capacity(buffers_uav.len());
    for &res in buffers_uav {
        buf_b.push(barriers::buffer_uav_raw(res.as_raw(), sync));
    }
    if !tex_b.is_empty() {
        barriers::record_textures7(&list7, &tex_b);
    }
    if !buf_b.is_empty() {
        barriers::record_globals_and_buffers7(&list7, &[], &buf_b);
    }
    for &(res, before, after) in buffers_trans {
        let (bs, ba, _) = barriers::state_to_barrier_sync_access_layout(before);
        let (as_, aa, _) = barriers::state_to_barrier_sync_access_layout(after);
        barriers::transition_buffer_enhanced7(
            &list7,
            res,
            barriers::queue_safe_sync(bs, list_type),
            barriers::queue_safe_sync(as_, list_type),
            ba,
            aa,
        );
    }
}

/// Real per-list layout lookup backed by `HostList::layout_behind` (`W17D-1`).
#[inline]
pub(crate) fn layout_behind_on(
    list: &HostList,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    binding: super::Binding,
) -> Option<u32> {
    list.layout_behind(copy, binding)
}

/// Real per-list subresource layout lookup backed by `HostList::layout_of_now` (`W17D-1`).
#[inline]
#[allow(dead_code)] // For `rrraw.rs` / `guides/surfaces.rs` follow-up callers.
pub(crate) fn layout_of_now(
    list: &HostList,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    subresource: u32,
) -> Option<u32> {
    list.layout_of_now(copy, subresource)
}

/// Real queue-fence handle and completed-fence query wired to `host.rs` (`W17D-1`).
pub(crate) use crate::host::{QueueFence, capture_completed};

/// Registers a post-signal callback on `list` backed by `HostList::after_signal` (`W17D-1`).
#[inline]
pub(crate) fn after_signal(list: &HostList, f: impl FnOnce(QueueFence) + Send + 'static) {
    list.after_signal(f);
}

/// Presents counter (uses `crate::queue::presented()`, with thread-local override for unit tests).
#[inline]
pub(crate) fn presented() -> u64 {
    #[cfg(test)]
    if let Some(v) = TEST_PRESENTED.with(|c| c.get()) {
        return v;
    }
    crate::queue::presented()
}

#[cfg(test)]
thread_local! {
    static TEST_PRESENTED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn present_for_test(frames: u64) {
    TEST_PRESENTED.with(|c| c.set(Some(c.get().unwrap_or(0).saturating_add(frames))));
}

/// Compiles a small HLSL compute pass (`cs_5_1`) directly with `crate::host::compile`.
pub(crate) fn make_pass(
    device: &ID3D12Device,
    source: &str,
    root: &ID3D12RootSignature,
) -> windows::core::Result<ID3D12PipelineState> {
    let bytes = crate::host::compile(source, s!("main"), s!("cs_5_1"))?;
    // SAFETY: valid compiled DXBC byte slice and live root signature.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })
    }
}

// ---------------------------------------------------------------------------
// Unowned-module bridges (`vendor`, `dlss`, `rr`, `descriptor`, `list`)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn vendor_selected() -> bool {
    crate::vendor::vendor() != 0
}

#[inline]
pub(crate) fn vendor_nvidia() -> bool {
    crate::vendor::vendor() == crate::vendor::NVIDIA
}

#[inline]
pub(crate) fn runs_under_wine() -> bool {
    crate::host::on_wine()
}

/// True when NVIDIA DLSS + Ray Reconstruction is active right now (used by `Mode::Auto`
/// so FSR/XeSS/TAAU/AMD/Intel/Legacy/non-RR NVIDIA stay a 0% overhead no-op).
#[inline]
pub(crate) fn dlss_rr_auto_eligible() -> bool {
    let v = crate::vendor::vendor();
    let is_nv = v == 0 || v == crate::vendor::NVIDIA;
    is_nv && rr_own_choice() && crate::dlss::ray_reconstruction_active()
}

/// Executes already-closed command lists on a temporary direct queue and waits on a fence
/// until completion (keeps unowned `host.rs` untouched until coordinator wires `Host::wait_for_test`).
#[cfg(test)]
pub(crate) fn wait_for_test(host: &crate::host::Host, lists: &[&HostList]) {
    if lists.is_empty() {
        return;
    }
    unsafe {
        let queue: ID3D12CommandQueue = host
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let cmd_lists: Vec<Option<ID3D12CommandList>> = lists
            .iter()
            .map(|l| Some(l.list.cast().unwrap()))
            .collect();
        queue.ExecuteCommandLists(&cmd_lists);
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while fence.GetCompletedValue() == 0 {
            assert!(std::time::Instant::now() < deadline, "rrraw compat wait_for_test fence timed out");
            std::thread::yield_now();
        }
        host.device.GetDeviceRemovedReason().unwrap();
    }
}

/// Checks whether the user chose DLSS (backed by `dlss::dlss_chosen()`).
#[inline]
pub(crate) fn dlss_chosen() -> bool {
    crate::dlss::dlss_chosen()
}

/// Current live render size `(w, h)` (backed by `dlss::raw_render()`).
#[inline]
pub(crate) fn raw_render() -> Option<[u32; 2]> {
    crate::dlss::raw_render()
}

#[cfg(test)]
pub(crate) fn set_test_raw_render(size: [u32; 2]) {
    crate::dlss::raw_render_for_test(size);
}

pub(crate) mod rr_bridge {
    #[inline]
    pub(crate) fn own_choice() -> bool {
        crate::rr::own_choice()
    }

    #[inline]
    pub(crate) fn given_up() -> bool {
        crate::rr::given_up()
    }

    #[inline]
    pub(crate) fn creation_failed() {
        crate::rr::creation_failed();
    }

    #[inline]
    pub(crate) fn release_raw_picture() {
        crate::rr::release_raw_picture();
    }
}

pub(crate) trait RrOwnChoiceExt {
    fn own_choice_fallback() -> bool;
}

impl RrOwnChoiceExt for crate::rr::Backend {
    fn own_choice_fallback() -> bool {
        rr_bridge::own_choice()
    }
}

impl crate::rr::Backend {}

/// Shim for `rr::own_choice` exposed cleanly inside `compat`.
#[inline]
pub(crate) fn rr_own_choice() -> bool {
    crate::rr::own_choice()
}

/// Safe `buffer_copy` helper over `descriptor::host::buffer_range` returning `(shadow, addr, size)`.
#[inline]
pub(crate) fn try_buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (addr, size) = crate::descriptor::host::buffer_range(view)?;
    let shadow = crate::shadow::find(addr, size)?;
    Some((shadow, addr, size))
}

#[allow(dead_code)]
pub(crate) const _UNUSED_BARRIER_CONSTS: (u32, u32, u32) = (SYNC_ALL, ACCESS_COMMON, ACCESS_UNORDERED_ACCESS);
