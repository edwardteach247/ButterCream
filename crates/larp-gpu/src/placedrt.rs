//! Render targets placed in a heap of their own instead of committed: an
//! opt-in test, `LARP_COMMITTED_RT_PLACED_TEST`, off by default (`02-larpcity` #3285/#4573).
//!
//! On NVIDIA drivers measured in #3285, a committed render target described by
//! [`eligible`] can take 3× its `GetResourceAllocationInfo` size of VRAM, whereas
//! placing it at offset 0 of a dedicated heap of that exact size takes only 1×.
//! With `LARP_COMMITTED_RT_PLACED_TEST=1`, `crate::resource::host_texture` routes
//! eligible committed-fallback render targets through [`make`], which places the
//! texture at offset 0 of its own heap, binds the heap lifetime to the texture via
//! `SetPrivateDataInterface`, and discards+clears every subresource to 0 on a
//! dedicated init queue before returning. Any refusal warns once and falls back
//! cleanly to `CreateCommittedResource3`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
};

fn parse_env(val: Option<&str>) -> Option<bool> {
    match val.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// Pure enable policy (`W12A-20a`, `47-clancy-larp 970adcc`, GPL-3.0-or-later):
/// - Explicit `LARP_COMMITTED_RT_PLACED_TEST=0|1` always wins.
/// - Auto-enabled on native Windows `NvidiaArch::Blackwell` even `>= 12 GiB`
///   (NVIDIA 3x committed RT VRAM bug causing `E_OUTOFMEMORY` on 16 GB RTX 5070 Ti).
/// - Auto-enabled on `low_vram()` NVIDIA GPUs (`<= 10 GiB`).
/// - Disabled otherwise.
#[inline]
fn decide_enabled(
    env: Option<&str>,
    low_vram: bool,
    is_nvidia: bool,
    is_blackwell: bool,
    on_wine: bool,
) -> (bool, &'static str) {
    match parse_env(env) {
        Some(on) => (on, "LARP_COMMITTED_RT_PLACED_TEST set"),
        None if !on_wine && is_nvidia && is_blackwell => {
            (true, "native Windows NVIDIA Blackwell (RTX 50): on unless LARP_COMMITTED_RT_PLACED_TEST=0")
        }
        None if low_vram && is_nvidia => {
            (true, "low-VRAM NVIDIA: on unless LARP_COMMITTED_RT_PLACED_TEST=0")
        }
        None => (false, "default off unless low-VRAM NVIDIA or native Windows Blackwell"),
    }
}

/// Whether `LARP_COMMITTED_RT_PLACED_TEST` is on (`02-larpcity #3285`,
/// `47-clancy-larp 970adcc`):
/// - Auto-enabled on native Windows `NvidiaArch::Blackwell` even `>= 12 GiB`
///   (mitigates NVIDIA's 3x committed RT VRAM bug),
/// - Auto-enabled on `low_vram()` NVIDIA GPUs (`<= 10 GiB`),
/// - Explicit `=0`/`=1` kill switch always wins.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let env = std::env::var("LARP_COMMITTED_RT_PLACED_TEST").ok();
    let Some(host) = crate::host::host_if_initialized() else {
        return parse_env(env.as_deref()).unwrap_or(false);
    };
    *ON.get_or_init(|| {
        let is_nvidia = crate::vendor::vendor() == crate::vendor::NVIDIA;
        let is_blackwell = is_nvidia
            && (crate::vendor::classify_nvidia_device(crate::vendor::device())
                == crate::vendor::NvidiaArch::Blackwell
                || host.is_nvidia_blackwell());
        let (on, why) = decide_enabled(
            env.as_deref(),
            crate::cardmem::low_vram(),
            is_nvidia,
            is_blackwell,
            crate::host::on_wine(),
        );
        if on {
            tracing::info!(
                why,
                "committed render targets (2D, one sample, R8G8B8A8_UNORM, _SRGB, B8G8R8A8_UNORM, \
                 R10G10B10A2_UNORM) placed in a heap of their own instead \
                 (LARP_COMMITTED_RT_PLACED_TEST, #3285)"
            );
        }
        on
    })
}

/// The formats measured in #3285.
const FORMATS: [DXGI_FORMAT; 4] = [
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM,
];

/// Whether a texture of host description `d` is placed ([`make`]) instead
/// of committed: 2D, one sample, a render target, in one of [`FORMATS`].
pub(crate) fn eligible(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0
        && FORMATS.contains(&d.Format)
}

/// The size and alignment of the heap of a texture of allocation size and
/// alignment `plain` and, where known, those made castable: the larger of
/// each, the alignment at least a heap's 64 KiB, the size a multiple of it.
fn heap_size(plain: (u64, u64), castable: Option<(u64, u64)>) -> (u64, u64) {
    let (size, alignment) = castable.map_or(plain, |c| (plain.0.max(c.0), plain.1.max(c.1)));
    let alignment = alignment.max(64 << 10);
    (size.next_multiple_of(alignment), alignment)
}

/// Whether a direct queue may take a texture to `layout`: the common and
/// generic layouts (0 to 11) and the direct queue's own (18 to 23).
fn direct_layout(layout: u32) -> bool {
    matches!(layout, 0..=11 | 18..=23)
}

/// The mip levels of a texture of `d` (0 in the description: all).
fn mips(d: &D3D12_RESOURCE_DESC) -> u32 {
    match d.MipLevels {
        0 => 64 - d.Width.max(u64::from(d.Height)).max(1).leading_zeros(),
        n => u32::from(n),
    }
}

/// Textures placed, their heaps' bytes and those made committed after a
/// refusal, since the start; the initialisations' microseconds, in all and
/// the longest.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const PLACED: usize = 0;
const BYTES: usize = 1;
const REFUSED: usize = 2;
const INIT_US: usize = 3;
const INIT_US_MAX: usize = 4;

/// A texture [`make`] placed, and its heap, which the texture holds: the
/// caller counts the heap and sets its residency priority.
pub(crate) struct Placed {
    pub(crate) texture: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
}

/// The texture of host description `plain` ([`eligible`]; `desc1`: the
/// same) in host layout `layout`, with clear value `clear` and castable to
/// `casts`, as `host_texture` would make it committed, placed at offset 0 of a heap of
/// its own and initialised. `None`: a step was refused (warned once,
/// counted) and nothing is left made.
pub(crate) fn make(
    host: &crate::host::Host,
    device: &ID3D12Device10,
    plain: &D3D12_RESOURCE_DESC,
    desc1: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<*const D3D12_CLEAR_VALUE>,
    casts: &[u32],
) -> Option<Placed> {
    let made = if mips(plain) <= RTV_SLOTS && rtv_heap_ready(&host.device) {
        let castable = crate::poolheap::castable_info(host, plain, casts);
        place(device, plain, desc1, layout, clear, casts, castable).map(|p| {
            enqueue_clear(&p.texture, plain, layout);
            p
        })
    } else {
        Err(("ClearRtvHeap", E_FAIL.into()))
    };
    match made {
        Ok(p) => {
            COUNTS[PLACED].fetch_add(1, Relaxed);
            // SAFETY: a plain query of a live heap.
            COUNTS[BYTES].fetch_add(unsafe { p.heap.GetDesc() }.SizeInBytes, Relaxed);
            crate::host::name(&p.heap, || {
                let (w, h, f) = (plain.Width, plain.Height, plain.Format.0);
                format!("heap of texture {w}x{h} f{f} flags {:#x}", plain.Flags.0)
            });
            Some(p)
        }
        Err((step, error)) => {
            COUNTS[REFUSED].fetch_add(1, Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    step, %error, desc = ?plain, layout,
                    "a render target could not be placed in a heap of its own: committed \
                     instead (LARP_COMMITTED_RT_PLACED_TEST; said once, counted)"
                );
            });
            None
        }
    }
}

type Refused = (&'static str, windows::core::Error);

/// [`make`]'s texture and heap, not initialised; `castable`: the size and
/// alignment of the texture made castable, where known.
fn place(
    device: &ID3D12Device10,
    plain: &D3D12_RESOURCE_DESC,
    desc1: &D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<*const D3D12_CLEAR_VALUE>,
    casts: &[u32],
    castable: Option<(u64, u64)>,
) -> Result<Placed, Refused> {
    let refused = |step| move |e| (step, e);
    if !direct_layout(layout) {
        return Err(("layout", E_INVALIDARG.into()));
    }
    // SAFETY: a plain query on a live device.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[*plain]) };
    if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
        return Err(("GetResourceAllocationInfo", E_INVALIDARG.into()));
    }
    let (size, alignment) = heap_size((info.SizeInBytes, info.Alignment), castable);
    // DEFAULT, not CREATE_NOT_ZEROED: as a committed resource's heap.
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: alignment,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&heap_desc, &mut heap) }.map_err(refused("CreateHeap"))?;
    let heap = heap.ok_or(("CreateHeap", E_FAIL.into()))?;
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a live heap of the size the device gives the description (and
    // its castable list) at offset 0; the description, clear value and
    // formats as the committed creation is given them.
    unsafe {
        device.CreatePlacedResource2(
            &heap,
            0,
            desc1,
            D3D12_BARRIER_LAYOUT(layout as i32),
            clear,
            (!formats.is_empty()).then_some(formats.as_slice()),
            &mut texture,
        )
    }
    .map_err(refused("CreatePlacedResource2"))?;
    let texture = texture.ok_or(("CreatePlacedResource2", E_FAIL.into()))?;
    // {81569552-310B-41D2-8548-0CD5B6218052}
    const HOLD: windows::core::GUID =
        windows::core::GUID::from_u128(0x8156_9552_310b_41d2_8548_0cd5_b621_8052);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the texture.
    unsafe { texture.SetPrivateDataInterface(&HOLD, &heap) }
        .map_err(refused("SetPrivateDataInterface"))?;
    Ok(Placed { texture, heap })
}

/// Max mip levels cleared per placed render target.
const RTV_SLOTS: u32 = 16;
/// Non-shader-visible CPU RTV heap capacity for batching placed-RT clears
/// onto `Host::submit`'s `PreBatch` (Wave 4D-1 / D-OFF #3: zero 4th DIRECT
/// queue, zero cross-queue `queue.Wait()`, zero `INIT.lock()` contention).
const CLEAR_RTV_HEAP_SIZE: usize = 256;

struct PendingClear {
    texture: ID3D12Resource,
    layout: u32,
    mips: u32,
    format: DXGI_FORMAT,
    array_size: u16,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for PendingClear {}

/// Placed/aliased/pooled RT or DS texture awaiting a one-time birth
/// `DiscardResource` on `PreBatch` (`UNDEFINED -> RT/DSW` + `FLAG_DISCARD` ->
/// `DiscardResource` -> initial layout) so first-use `CopyTextureRegion` /
/// `CopyResource` never triggers D3D12 `id=1422` (`CREATE_NOT_ZEROED`).
struct PendingBirthDiscard {
    texture: ID3D12Resource,
    layout: u32,
    flags: u32,
    legacy_state: Option<D3D12_RESOURCE_STATES>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for PendingBirthDiscard {}

static PENDING_RT_CLEARS: Mutex<Vec<PendingClear>> = Mutex::new(Vec::new());
static PENDING_BIRTH_DISCARDS: Mutex<Vec<PendingBirthDiscard>> = Mutex::new(Vec::new());
static HAS_PENDING: AtomicBool = AtomicBool::new(false);

struct ClearRtvHeap {
    _heap: ID3D12DescriptorHeap,
    base: usize,
    step: usize,
    cursor: usize,
}

// SAFETY: CPU-only descriptor heap mutated solely under `CLEAR_RTV_HEAP`'s mutex.
unsafe impl Send for ClearRtvHeap {}

static CLEAR_RTV_HEAP: Mutex<Option<Result<ClearRtvHeap, ()>>> = Mutex::new(None);

fn rtv_heap_ready(device: &ID3D12Device) -> bool {
    let mut g = CLEAR_RTV_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let entry = g.get_or_insert_with(|| {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: CLEAR_RTV_HEAP_SIZE as u32,
            ..Default::default()
        };
        // SAFETY: plain CPU-only RTV descriptor heap creation on live device.
        let res = (|| -> windows::core::Result<ClearRtvHeap> {
            unsafe {
                let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&desc)?;
                let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
                Ok(ClearRtvHeap { _heap: heap, base, step, cursor: 0 })
            }
        })();
        res.map_err(|e| tracing::warn!(error = %e, "placedrt: could not create ClearRtvHeap"))
    });
    entry.is_ok()
}

fn enqueue_clear(texture: &ID3D12Resource, plain: &D3D12_RESOURCE_DESC, layout: u32) {
    let mut q = PENDING_RT_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
    q.push(PendingClear {
        texture: texture.clone(),
        layout,
        mips: mips(plain),
        format: plain.Format,
        array_size: plain.DepthOrArraySize,
    });
    drop(q);
    HAS_PENDING.store(true, Ordering::SeqCst);
}

/// Enqueues a one-time birth `DiscardResource` on `PreBatch` (`UNDEFINED ->
/// RT/DSW` with `FLAG_DISCARD` -> `DiscardResource` -> `layout`) for an
/// Enhanced-Barrier placed/aliased/pooled RT/DS texture (`id=1422`).
/// Returns `false` if `layout` cannot be reached on a DIRECT command list.
pub(crate) fn enqueue_birth_discard(texture: &ID3D12Resource, flags: u32, layout: u32) -> bool {
    let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
    if layout != undef && !direct_layout(layout) {
        return false;
    }
    let mut q = PENDING_BIRTH_DISCARDS.lock().unwrap_or_else(|e| e.into_inner());
    q.push(PendingBirthDiscard {
        texture: texture.clone(),
        layout,
        flags,
        legacy_state: None,
    });
    drop(q);
    HAS_PENDING.store(true, Ordering::SeqCst);
    true
}

/// Enqueues a one-time birth `DiscardResource` on `PreBatch` for a legacy
/// `CreatePlacedResource` RT/DS texture (`texheap::texture` / `placed_host_texture`).
/// Textures created in `COMMON` use Enhanced Barriers; textures created in any
/// other legacy state use legacy `ResourceBarrier` to avoid `id=1350`.
pub(crate) fn enqueue_birth_discard_legacy(
    texture: &ID3D12Resource,
    flags: u32,
    state: D3D12_RESOURCE_STATES,
) -> bool {
    let (layout, legacy_state) = if state == D3D12_RESOURCE_STATE_COMMON {
        (D3D12_BARRIER_LAYOUT_COMMON.0 as u32, None)
    } else {
        (D3D12_BARRIER_LAYOUT_COMMON.0 as u32, Some(state))
    };
    let mut q = PENDING_BIRTH_DISCARDS.lock().unwrap_or_else(|e| e.into_inner());
    q.push(PendingBirthDiscard {
        texture: texture.clone(),
        layout,
        flags,
        legacy_state,
    });
    drop(q);
    HAS_PENDING.store(true, Ordering::SeqCst);
    true
}

/// Returns a D3D12-valid `(SyncAfter, AccessAfter)` pair for transitioning a
/// freshly birth-discarded RT/DS texture back to its initial `layout` on
/// `PreBatch` (avoiding `SYNC_NONE` `id=1417` if the same submission immediately
/// copies into or reads the texture).
fn post_discard_sync_access(
    layout: D3D12_BARRIER_LAYOUT,
    is_depth: bool,
    deny_srv: bool,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    match layout {
        D3D12_BARRIER_LAYOUT_COMMON | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON => {
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        }
        D3D12_BARRIER_LAYOUT_GENERIC_READ => {
            if deny_srv {
                (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
            } else {
                (
                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                )
            }
        }
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ => {
            let mut sync = D3D12_BARRIER_SYNC_COPY;
            let mut access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            if !deny_srv {
                sync |= D3D12_BARRIER_SYNC_ALL_SHADING;
                access |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
            }
            if is_depth {
                sync |= D3D12_BARRIER_SYNC_DEPTH_STENCIL;
                access |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
            }
            (sync, access)
        }
        D3D12_BARRIER_LAYOUT_RENDER_TARGET => (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
        ),
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS => (
            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
        ),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
        ),
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE => (
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ),
        D3D12_BARRIER_LAYOUT_COPY_SOURCE | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE => {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
        }
        D3D12_BARRIER_LAYOUT_COPY_DEST | D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST => {
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
        }
        D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
        ),
        D3D12_BARRIER_LAYOUT_RESOLVE_DEST => (
            D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RESOLVE_DEST,
        ),
        D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE => (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        ),
        _ => (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
    }
}

/// Lock-free fast check: true iff any newly placed render targets or placed/aliased
/// RT/DS textures await birth discard/clear before the next GPU submission uses them.
#[inline]
pub(crate) fn has_pending() -> bool {
    HAS_PENDING.load(Ordering::Acquire)
}

/// Drains all pending birth-discard and placed-RT discard+clear operations directly
/// into `list7` (the submission's `PreBatch` command list on `GRAPHICS`), appending
/// the initialized textures to `retain` so they stay alive until that submission finishes.
pub(crate) fn drain_into(
    host: &crate::host::Host,
    list7: &ID3D12GraphicsCommandList7,
    retain: &mut Vec<ID3D12Resource>,
) -> usize {
    if !HAS_PENDING.load(Ordering::Acquire) {
        return 0;
    }
    // Dekker clear before taking both queues so any concurrent push re-arms HAS_PENDING.
    HAS_PENDING.store(false, Ordering::SeqCst);
    let discards = {
        let mut q = PENDING_BIRTH_DISCARDS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    let items = {
        let mut q = PENDING_RT_CLEARS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    if discards.is_empty() && items.is_empty() {
        return 0;
    }
    let began = Instant::now();
    let mut total_count = 0usize;

    // 1. Placed/aliased/pooled RT/DS birth DiscardResource (`id=1422`, no RTV heap needed).
    if !discards.is_empty() {
        let mut enhanced_pre = Vec::new();
        let mut enhanced_post = Vec::new();
        let mut enhanced_textures: Vec<&ID3D12Resource> = Vec::new();
        let mut legacy_pre: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut legacy_post: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut legacy_textures: Vec<&ID3D12Resource> = Vec::new();

        for d in &discards {
            let is_depth = (d.flags & 2) != 0;
            let deny_srv = (d.flags & 8) != 0;
            if let Some(st) = d.legacy_state {
                let target_state = if is_depth {
                    D3D12_RESOURCE_STATE_DEPTH_WRITE
                } else {
                    D3D12_RESOURCE_STATE_RENDER_TARGET
                };
                if st != target_state {
                    legacy_pre.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                // SAFETY: borrowed; `retain` keeps `d.texture` alive until GPU completion.
                                pResource: unsafe { std::mem::transmute_copy(&d.texture) },
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: st,
                                StateAfter: target_state,
                            }),
                        },
                    });
                    legacy_post.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                // SAFETY: borrowed; `retain` keeps `d.texture` alive until GPU completion.
                                pResource: unsafe { std::mem::transmute_copy(&d.texture) },
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: target_state,
                                StateAfter: st,
                            }),
                        },
                    });
                }
                legacy_textures.push(&d.texture);
            } else {
                let (target, sync, access) = if is_depth {
                    (
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                        D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                    )
                } else {
                    (
                        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                        D3D12_BARRIER_SYNC_RENDER_TARGET,
                        D3D12_BARRIER_ACCESS_RENDER_TARGET,
                    )
                };
                enhanced_pre.push(D3D12_TEXTURE_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_NONE,
                    SyncAfter: sync,
                    AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
                    AccessAfter: access,
                    LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
                    LayoutAfter: target,
                    // SAFETY: borrowed; `retain` keeps `d.texture` alive until GPU completion.
                    pResource: unsafe { std::mem::transmute_copy(&d.texture) },
                    Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: u32::MAX,
                        ..Default::default()
                    },
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
                });
                enhanced_textures.push(&d.texture);
                let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
                if d.layout != target.0 as u32 && d.layout != undef {
                    let after_layout = D3D12_BARRIER_LAYOUT(d.layout as i32);
                    let (after_sync, after_access) =
                        post_discard_sync_access(after_layout, is_depth, deny_srv);
                    enhanced_post.push(D3D12_TEXTURE_BARRIER {
                        SyncBefore: sync,
                        SyncAfter: after_sync,
                        AccessBefore: access,
                        AccessAfter: after_access,
                        LayoutBefore: target,
                        LayoutAfter: after_layout,
                        // SAFETY: borrowed; `retain` keeps `d.texture` alive until GPU completion.
                        pResource: unsafe { std::mem::transmute_copy(&d.texture) },
                        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                            IndexOrFirstMipLevel: u32::MAX,
                            ..Default::default()
                        },
                        Flags: Default::default(),
                    });
                }
            }
        }

        // SAFETY: open DIRECT `list7`; all discarded textures are pushed to `retain`.
        unsafe {
            if !enhanced_pre.is_empty() {
                let pre_group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: enhanced_pre.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: enhanced_pre.as_ptr(),
                    },
                };
                list7.Barrier(&[pre_group]);
                for tex in enhanced_textures {
                    list7.DiscardResource(tex, None);
                }
                if !enhanced_post.is_empty() {
                    let post_group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_TEXTURE,
                        NumBarriers: enhanced_post.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pTextureBarriers: enhanced_post.as_ptr(),
                        },
                    };
                    list7.Barrier(&[post_group]);
                }
            }
            if !legacy_textures.is_empty() {
                if !legacy_pre.is_empty() {
                    list7.ResourceBarrier(&legacy_pre);
                }
                for tex in legacy_textures {
                    list7.DiscardResource(tex, None);
                }
                if !legacy_post.is_empty() {
                    list7.ResourceBarrier(&legacy_post);
                }
            }
        }
        total_count += discards.len();
        for d in discards {
            retain.push(d.texture);
        }
    }

    if items.is_empty() {
        return total_count;
    }
    let count = items.len();
    let mut heap_guard = CLEAR_RTV_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Ok(rtv)) = heap_guard.as_mut() else {
        return total_count;
    };
    let target = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    let (none, rt) = (
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
        ),
    );
    let mut pre_barriers = Vec::with_capacity(count);
    let mut post_barriers = Vec::with_capacity(count);
    let mut handles = Vec::with_capacity(count * 4);
    for item in &items {
        pre_barriers.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: none.0,
            SyncAfter: rt.0,
            AccessBefore: none.1,
            AccessAfter: rt.1,
            LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
            LayoutAfter: target,
            // SAFETY: borrowed; `retain` keeps `item.texture` alive until GPU completion.
            pResource: unsafe { std::mem::transmute_copy(&item.texture) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::MAX,
                ..Default::default()
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
        });
        for m in 0..item.mips {
            let slot_idx = rtv.cursor;
            rtv.cursor = (rtv.cursor + 1) % CLEAR_RTV_HEAP_SIZE;
            let h = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: rtv.base + slot_idx * rtv.step,
            };
            let view = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: item.format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                        MipSlice: m,
                        ArraySize: u32::from(item.array_size),
                        ..Default::default()
                    },
                },
            };
            // SAFETY: valid live texture and CPU RTV descriptor handle inside `rtv.heap`.
            unsafe { host.device.CreateRenderTargetView(&item.texture, Some(&view), h) };
            handles.push(h);
        }
        let undef = D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32;
        if item.layout != target.0 as u32 && item.layout != undef {
            let after_layout = D3D12_BARRIER_LAYOUT(item.layout as i32);
            let (after_sync, after_access) =
                post_discard_sync_access(after_layout, false, false);
            post_barriers.push(D3D12_TEXTURE_BARRIER {
                SyncBefore: rt.0,
                SyncAfter: after_sync,
                AccessBefore: rt.1,
                AccessAfter: after_access,
                LayoutBefore: target,
                LayoutAfter: after_layout,
                // SAFETY: borrowed; `retain` keeps `item.texture` alive until GPU completion.
                pResource: unsafe { std::mem::transmute_copy(&item.texture) },
                Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                    IndexOrFirstMipLevel: u32::MAX,
                    ..Default::default()
                },
                Flags: Default::default(),
            });
        }
    }
    let pre_group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: pre_barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: pre_barriers.as_ptr(),
        },
    };
    // SAFETY: open DIRECT `list7`; all textures retained in `retain`; all RTV CPU descriptors
    // are copied by D3D12 at `ClearRenderTargetView` record time.
    unsafe {
        list7.Barrier(&[pre_group]);
        for h in handles {
            list7.ClearRenderTargetView(h, &[0.0; 4], None);
        }
        if !post_barriers.is_empty() {
            let post_group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: post_barriers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: post_barriers.as_ptr(),
                },
            };
            list7.Barrier(&[post_group]);
        }
    }
    drop(heap_guard);
    for item in items {
        retain.push(item.texture);
    }
    let us = began.elapsed().as_micros() as u64;
    COUNTS[INIT_US].fetch_add(us, Relaxed);
    COUNTS[INIT_US_MAX].fetch_max(us, Relaxed);
    total_count + count
}

/// Once a second: with the switch on, what was placed, when it changed, at
/// most once a minute.
pub(crate) fn second() {
    static SAID: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    if !enabled() {
        return;
    }
    let [placed, bytes, refused, us, us_max] = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let seen = placed + refused;
    if seen == 0 || said.is_some_and(|(at, n)| n == seen || at.elapsed().as_secs() < 60) {
        return;
    }
    *said = Some((Instant::now(), seen));
    tracing::info!(
        "render targets placed in a heap of their own since the start \
         (LARP_COMMITTED_RT_PLACED_TEST): {placed}, {} MB; made committed after a refusal: \
         {refused}; their initialisation {} ms in all, the longest {} ms",
        bytes >> 20,
        us / 1000,
        us_max / 1000,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_SAMPLE_DESC,
    };

    fn target(
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        w: u64,
        h: u32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        }
    }

    #[test]
    fn only_single_sample_2d_targets_of_the_four_formats_are_eligible() {
        let rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for format in FORMATS {
            assert!(eligible(&target(format, rt, 3840, 2160)), "{format:?}");
            assert!(
                eligible(&target(format, rt | uav, 3840, 2160)),
                "{format:?} with UAV"
            );
            assert!(
                !eligible(&target(format, uav, 3840, 2160)),
                "{format:?} not a target"
            );
            let mut d = target(format, rt, 3840, 2160);
            d.SampleDesc.Count = 4;
            assert!(!eligible(&d), "{format:?} with 4 samples");
            d = target(format, rt, 3840, 2160);
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
            assert!(!eligible(&d), "{format:?} 3D");
        }
        for format in [
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
        ] {
            assert!(!eligible(&target(format, rt, 3840, 2160)), "{format:?}");
        }
        let depth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        assert!(!eligible(&target(DXGI_FORMAT_D32_FLOAT, depth, 3840, 2160)));
    }

    #[test]
    fn heap_size_is_the_larger_size_on_the_larger_alignment_at_least_64_kib() {
        let k64 = 64 << 10;
        assert_eq!(heap_size((33_423_360, k64), None), (33_423_360, k64));
        assert_eq!(
            heap_size((33_423_360, k64), Some((33_488_896, k64))),
            (33_488_896, k64)
        );
        assert_eq!(
            heap_size((33_423_360, k64), Some((k64, k64))),
            (33_423_360, k64)
        );
        assert_eq!(heap_size((100_000, 4096), None), (131_072, k64));
        assert_eq!(
            heap_size((131_072, k64), Some((131_072, 4 << 20))),
            (4 << 20, 4 << 20)
        );
    }

    #[test]
    fn direct_layouts_and_mip_counts() {
        assert!((0..=11).chain(18..=23).all(direct_layout));
        assert!(
            !(12..=17)
                .chain([24, 30, 31, D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32])
                .any(direct_layout)
        );
        let mut d = target(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            3840,
            2160,
        );
        assert_eq!(mips(&d), 1);
        d.MipLevels = 0;
        assert_eq!(mips(&d), 12);
        (d.Width, d.Height) = (1, 1);
        assert_eq!(mips(&d), 1);
    }

    #[test]
    fn blackwell_auto_enables_on_native_windows_with_kill_switch() {
        // Native Windows Blackwell auto-enables even on >= 12 GiB (low_vram == false).
        assert!(decide_enabled(None, false, true, true, false).0);
        // Explicit kill switch =0 always wins even on Blackwell / low-VRAM.
        assert!(!decide_enabled(Some("0"), false, true, true, false).0);
        assert!(!decide_enabled(Some("off"), true, true, true, false).0);
        // Wine does not auto-enable Blackwell placed RTs on >= 12 GiB.
        assert!(!decide_enabled(None, false, true, true, true).0);
        // Non-Blackwell >= 12 GiB stays off by default; low-VRAM NVIDIA stays on.
        assert!(!decide_enabled(None, false, true, false, false).0);
        assert!(decide_enabled(None, true, true, false, false).0);
        // Non-NVIDIA stays off by default, unless explicitly set =1.
        assert!(!decide_enabled(None, true, false, false, false).0);
        assert!(decide_enabled(Some("1"), false, false, false, false).0);
    }

    #[test]
    fn post_discard_sync_access_matches_layout_without_sync_none_hazards() {
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_COMMON, false, false),
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        );
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_COPY_DEST, false, false),
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
        );
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_COPY_SOURCE, true, true),
            (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
        );
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, false, false),
            (
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            )
        );
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, true, false),
            (
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
            )
        );
        assert_eq!(
            post_discard_sync_access(D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ, true, true),
            (
                D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
            )
        );
    }
}
