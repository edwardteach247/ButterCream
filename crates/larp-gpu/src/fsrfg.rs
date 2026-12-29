//! AMD FSR frame generation: the second of [`crate::dlssfg`]'s two
//! generators, through AMD's runtime ([`crate::ffx`]), which runs the newest
//! version the card has (FSR 4's frame generation on the cards that have
//! it, else FSR 3.1's frame interpolation). It generates one frame to each
//! of the title's.
//!
//! It is driven by hand (`frame-interpolation-api.md`, "Dispatch frame
//! generation"): AMD's replacement swap chain is not made, since
//! [`crate::dlssfg`] shows and paces the pictures itself. The configuration
//! and the preparation name `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`
//! (the generation has no flags), which keeps the
//! context off the swap chain, as AMD's sample does where it has no
//! replacement swap chain (`fsrapirendermodule.cpp`).
//!
//! A frame of the title's is given to it by three calls, in the order FSR 4
//! requires (`frame-interpolation-ml.md`, "Call order"), all recorded at the
//! title's present on [`crate::dlssfg`]'s list, on the graphics queue
//! (no asynchronous work): the configuration; the preparation, with the
//! frame's depth, motion vectors, jitter and camera, as the title gives
//! them to its own FidelityFX upscaler; and the generation, with the
//! title's picture in and the frame before it out. The three name one
//! frame number, one more than the last frame's: any other step, or a
//! reset, starts the generation anew.
//!
//! The context is not thread-safe (`frame-interpolation-api.md`, "Thread
//! safety"): it is made, used and destroyed under [`crate::dlssfg`]'s lock
//! of its presenting side.
//!
//! DittoSR's frame generation is the same three calls on its runtime
//! ([`ffx::Library::Ditto`]), which makes a context of its own (no
//! swap chain) and answers its preparation and generation with its warp.
//! It takes FSR 3.1's preparation (`ffxDispatchDescFrameGenerationPrepare`),
//! not FSR 4's second one: the first's fields are the start of the second's,
//! so the same description is passed with the first's type, and the camera's
//! axes after them are not read.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, ID3D12DescriptorHeap, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::core::Interface;

use crate::ffx::{self, Header, OK, Resource};

/// `FfxApiCreateContextFramegenerationFlags`.
const MOTION_VECTORS_AT_OUTPUT: u32 = 1 << 1;
const MOTION_VECTORS_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
const HIGH_DYNAMIC_RANGE: u32 = 1 << 5;

/// `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`.
const NO_SWAP_CHAIN: u32 = 1 << 3;

/// `FFX_FRAMEGENERATION_VERSION`: the headers these descriptions are from
/// (4.0.2).
const HEADERS_VERSION: u32 = (4 << 22) | 2;

/// `FfxApiBackbufferTransferFunction`.
const TRANSFER_SRGB: u32 = 0;
const TRANSFER_PQ: u32 = 1;
const TRANSFER_SCRGB: u32 = 2;

/// `ffxCreateContextDescFrameGeneration`.
#[repr(C)]
struct CreateDesc {
    header: Header,
    flags: u32,
    display: [u32; 2],
    max_render: [u32; 2],
    format: u32,
}

/// `ffxCreateContextDescFrameGenerationVersion`.
#[repr(C)]
struct CreateVersion {
    header: Header,
    version: u32,
}

/// `ffxConfigureDescFrameGeneration`.
#[repr(C)]
struct Configure {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_context: *mut c_void,
    generation_callback: *const c_void,
    generation_callback_context: *mut c_void,
    enabled: bool,
    allow_async: bool,
    hudless: Resource,
    flags: u32,
    only_generated: bool,
    rect: [i32; 4],
    frame: u64,
}

/// `ffxDispatchDescFrameGenerationPrepareV2`.
#[repr(C)]
struct Prepare {
    header: Header,
    frame: u64,
    flags: u32,
    list: *mut c_void,
    render: [u32; 2],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    frame_ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    meters: f32,
    depth: Resource,
    vectors: Resource,
    position: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    forward: [f32; 3],
}

/// `ffxDispatchDescFrameGeneration`.
#[repr(C)]
struct Generate {
    header: Header,
    list: *mut c_void,
    picture: Resource,
    outputs: [Resource; 4],
    count: u32,
    reset: bool,
    transfer: u32,
    luminance: [f32; 2],
    rect: [i32; 4],
    frame: u64,
}

/// `FfxApiEffectMemoryUsage` and `ffxQueryDescFrameGenerationGetGPUMemoryUsage`.
#[repr(C)]
#[derive(Default)]
struct MemoryUsage {
    total: u64,
    aliasable: u64,
}

/// `ffxConfigureDescFrameGenerationRegisterDistortionFieldResource`.
#[repr(C)]
struct RegisterDistortion {
    header: Header,
    resource: Resource,
}

const REGISTER_DISTORTION: u64 = 0x0002_0008;

#[repr(C)]
struct MemoryQuery {
    header: Header,
    usage: *mut MemoryUsage,
}

// The headers' layouts on x64.
const _: () = {
    assert!(std::mem::size_of::<Resource>() == 48);
    assert!(std::mem::size_of::<CreateDesc>() == 40);
    assert!(std::mem::size_of::<Configure>() == 144);
    assert!(std::mem::size_of::<RegisterDistortion>() == 64);
    assert!(std::mem::offset_of!(RegisterDistortion, resource) == 16);
    assert!(std::mem::size_of::<Prepare>() == 232);
    assert!(std::mem::size_of::<Generate>() == 312);
};

/// The context's creation flags for these inputs and pictures; a context
/// is made again when they change.
pub(crate) fn flags(depth_inverted: bool, vectors_jittered: bool, vectors_at_output: bool, picture: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    for (on, flag) in [
        (depth_inverted, DEPTH_INVERTED),
        (vectors_jittered, MOTION_VECTORS_JITTERED),
        (vectors_at_output, MOTION_VECTORS_AT_OUTPUT),
        (hdr(picture), HIGH_DYNAMIC_RANGE),
    ] {
        if on {
            flags |= flag;
        }
    }
    flags
}

fn is_pq(picture: DXGI_FORMAT) -> bool {
    picture == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_pq_active()
}

fn is_scrgb(picture: DXGI_FORMAT) -> bool {
    picture == DXGI_FORMAT_R16G16B16A16_FLOAT
}

/// High dynamic range back buffers: linear scRGB (FP16) or HDR10 PQ (10-bit).
fn hdr(picture: DXGI_FORMAT) -> bool {
    is_scrgb(picture) || is_pq(picture)
}

/// A frame generation context of the runtime's.
pub(crate) struct Context {
    /// The runtime that made it.
    library: ffx::Library,
    handle: ffx::Context,
    /// The number of the next frame given to it.
    next: AtomicU64,
    /// Pending history-only reset requested by a same-size resize notification.
    pending_reset: AtomicBool,
    /// The version the runtime runs for it, as it names it.
    pub(crate) provider: String,
    /// The card memory it took, in bytes (0: not said).
    pub(crate) memory: u64,
    /// AMD FSR 3.1 passes swapped for our patched builds (`crate::fgcar`).
    pub(crate) patched: crate::fgcar::swap::Passes,
}

// SAFETY: the runtime's handle, used under [`crate::dlssfg`]'s lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

/// Extra frames to retain a replaced FidelityFX frame generation context
/// before destroying it so no in-flight GPU work references a freed handle
/// (`134-doomsday 544be6a7b`, `#33`).
pub(crate) const DESTROY_DELAY_FRAMES: u64 = 2;

/// Shader-visible `CBV_SRV_UAV` descriptor heap counts that AMD FidelityFX
/// frame generation v4.0.2.4555 creates without checking `HRESULT` before
/// calling `GetDesc()` (`134-doomsday 544be6a7b`, `#33`).
const PREFLIGHT_CBV_SRV_UAV_HEAPS: [u32; 2] = [512, 475_136];

/// Monotonic lifecycle generation bumped on FFX context teardown and input
/// resets so off-lock [`Context::make`] calls discard stale results.
static LIFECYCLE_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn lifecycle_gen() -> u64 {
    LIFECYCLE_GEN.load(Acquire)
}

pub(crate) fn bump_lifecycle_gen() -> u64 {
    LIFECYCLE_GEN.fetch_add(1, AcqRel).wrapping_add(1)
}

/// Validates whether an off-lock [`Context::make`] result may be committed
/// after re-acquiring the presenting mutex.
pub(crate) const fn can_commit_created(
    create_gen: u64,
    current_gen: u64,
    target_matches: bool,
    slot_matches: bool,
) -> bool {
    create_gen == current_gen && target_matches && slot_matches
}

/// Disposition of a swap-chain resize notification for a live FidelityFX
/// frame generation context (`134-doomsday 544be6a7b`, `#33`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResizeAction {
    /// Width, height, and format are unchanged: preserve the live FFX context
    /// and reset temporal history only (no destroy/recreate).
    PreserveResetHistory,
    /// Width, height, or format changed: bump `lifecycle_gen` to invalidate
    /// in-flight off-lock creates and defer destruction of the old context.
    RecreateDeferred,
}

/// Classifies whether a resize event preserves the live FFX context with a
/// history-only reset or requires a deferred recreate.
pub(crate) const fn classify_resize(
    old_size: [u32; 2],
    old_format: DXGI_FORMAT,
    new_size: [u32; 2],
    new_format: DXGI_FORMAT,
) -> ResizeAction {
    if old_size[0] == new_size[0] && old_size[1] == new_size[1] && old_format.0 == new_format.0 {
        ResizeAction::PreserveResetHistory
    } else {
        ResizeAction::RecreateDeferred
    }
}

fn apply_resize_with(
    old_size: [u32; 2],
    old_format: DXGI_FORMAT,
    new_size: [u32; 2],
    new_format: DXGI_FORMAT,
    on_recreate: impl FnOnce(),
) -> ResizeAction {
    let action = classify_resize(old_size, old_format, new_size, new_format);
    if action == ResizeAction::RecreateDeferred {
        on_recreate();
    }
    action
}

/// Records a resize event against `lifecycle_gen`: same-size resizes preserve
/// the generation and in-flight creates, while dimension/format changes bump
/// `lifecycle_gen` to discard stale off-lock creates.
pub(crate) fn apply_resize(
    old_size: [u32; 2],
    old_format: DXGI_FORMAT,
    new_size: [u32; 2],
    new_format: DXGI_FORMAT,
) -> ResizeAction {
    apply_resize_with(old_size, old_format, new_size, new_format, || {
        bump_lifecycle_gen();
    })
}

/// Atomically consumes a pending history-only reset flag and combines it with
/// `frame_reset` without short-circuiting the clear.
fn consume_history_reset(pending: &AtomicBool, frame_reset: bool) -> bool {
    pending.swap(false, AcqRel) || frame_reset
}

/// Runs the pre-`api.create` device-loss and descriptor-heap preflight checks.
/// Both heaps are held together briefly to match FFX's internal allocation
/// pair, then dropped immediately before `ffxCreateContext` runs.
fn preflight_with<H>(
    device_ok: bool,
    mut alloc_heap: impl FnMut(u32) -> Result<H, String>,
) -> Result<(), String> {
    if !device_ok {
        return Err("the host device is removed".to_owned());
    }
    let mut probed = Vec::with_capacity(PREFLIGHT_CBV_SRV_UAV_HEAPS.len());
    for count in PREFLIGHT_CBV_SRV_UAV_HEAPS {
        let heap = alloc_heap(count)
            .map_err(|err| format!("preflight CBV_SRV_UAV heap ({count} descriptors) failed: {err}"))?;
        probed.push(heap);
    }
    drop(probed);
    Ok(())
}

fn preflight_device(device: &ID3D12Device) -> Result<(), String> {
    // SAFETY: plain status query on the live host device.
    let device_ok = unsafe { device.GetDeviceRemovedReason() }.is_ok();
    preflight_with(device_ok, |count| {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: plain shader-visible descriptor heap probe, dropped before FFX runs.
        unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc) }
            .map_err(|e| e.to_string())
    })
}

/// Owns a raw FidelityFX context handle until `host::retire` runs after all
/// in-flight submissions complete (skipping destroy on device loss).
struct DeferredDestroy {
    library: ffx::Library,
    handle: ffx::Context,
}

// SAFETY: ownership of the handle moves out of `Context` once on drop and is
// destroyed once by `host::retire` after running submissions finish.
unsafe impl Send for DeferredDestroy {}

impl Drop for DeferredDestroy {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        if ffx::device_removed() {
            tracing::warn!(
                generator = self.library.name(),
                "frame generation: skipping FidelityFX context destroy after device removal"
            );
            return;
        }
        let Some(api) = ffx::api(self.library) else { return };
        // Every list of ours that named the context has run (as for NGX's
        // feature, `crate::dlssfg`). The SDK's shutdown configures the
        // context off first to flush its replacement swap chain's work,
        // which there is none of here.
        // SAFETY: a context the runtime made; in-flight GPU work has drained.
        let result = unsafe { (api.destroy)(&mut self.handle, std::ptr::null()) };
        if result != OK {
            tracing::warn!(result, generator = self.library.name(), "frame generation: the context could not be destroyed");
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if handle.is_null() {
            return;
        }
        bump_lifecycle_gen();
        // Flush already-completed retired objects and shadow windows before
        // retiring the handle so destroy never races in-flight GPU work.
        crate::host::drain_for_context_reset();
        crate::host::retire(DeferredDestroy { library: self.library, handle });
    }
}

/// What one generation is given.
pub(crate) struct Frame<'a> {
    /// The swap chain the pictures are shown on.
    pub swap_chain: *mut c_void,
    /// Our copies of the frame's depth and motion vectors, in the state of
    /// a shader's read outside the pixel stage.
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    /// The title's picture, in the same state; and the generated one's
    /// texture, in the state of unordered access. Each is left as it was.
    pub picture: &'a ID3D12Resource,
    pub output: &'a ID3D12Resource,
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    pub render: [u32; 2],
    /// As the title gives them to its upscaler: jitter in render pixels,
    /// the motion vectors' scale to pixels, the two plane distances in its
    /// order and the vertical field of view in radians.
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub planes: [f32; 2],
    pub fov: f32,
    pub frame_ms: f32,
    pub reset: bool,
    /// The camera in the world: its position and its unit axes.
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    /// The colour without the interface (`crate::hudless`), read by the
    /// configuration; none: the input stays empty.
    pub hudless: Option<&'a ID3D12Resource>,
    /// The car's marks (`crate::fgcar`), in a non-pixel shader read state.
    pub distortion: Option<&'a ID3D12Resource>,
}

impl Context {
    /// The runtime that made it.
    pub(crate) fn library(&self) -> ffx::Library {
        self.library
    }

    /// Marks the live context to reset temporal history on its next dispatch
    /// without destroying or recreating the underlying FFX handle.
    pub(crate) fn request_history_reset(&self) {
        self.pending_reset.store(true, Release);
    }

    /// A context for pictures of `size` and `format`, from inputs of
    /// `render` at most, with creation `flags` ([`flags`]).
    pub(crate) fn make(
        library: ffx::Library,
        size: [u32; 2],
        format: DXGI_FORMAT,
        render: [u32; 2],
        flags: u32,
    ) -> Result<Context, String> {
        let api = ffx::api(library).ok_or("no FidelityFX runtime")?;
        let host = crate::host::host().ok_or("no host device")?;
        preflight_device(&host.device)?;
        if ffx::device_removed() {
            return Err("the host device is removed".to_owned());
        }
        let mut backend = ffx::backend().ok_or("no host device")?;
        let mut version =
            CreateVersion { header: Header { kind: ffx::CREATE_FRAMEGENERATION_VERSION, next: &mut backend.header }, version: HEADERS_VERSION };
        let mut desc = CreateDesc {
            header: Header { kind: ffx::CREATE_FRAMEGENERATION, next: &mut version.header },
            flags,
            display: size,
            max_render: render,
            format: ffx::surface_format(format),
        };
        let mut handle: ffx::Context = std::ptr::null_mut();
        // AMD FSR 3.1 car/shadow/edge fixes (`crate::fgcar`): swap AMD's compute passes
        // during `api.create` only for AMD's runtime (DittoSR is untouched).
        let wanted = crate::fgcar::wanted();
        let fgcar_host = (library == ffx::Library::Amd && wanted.any()).then_some(host);
        // SAFETY: a chain of descriptions that live until the call returns;
        // no allocation callbacks.
        let (result, patched) = match &fgcar_host {
            Some(host) => crate::fgcar::swap::creating(
                &host.device,
                flags & DEPTH_INVERTED != 0,
                wanted,
                || unsafe { (api.create)(&mut handle, &mut desc.header, std::ptr::null()) },
            ),
            None => (
                unsafe { (api.create)(&mut handle, &mut desc.header, std::ptr::null()) },
                crate::fgcar::swap::Passes::default(),
            ),
        };
        if result != OK || handle.is_null() {
            return Err(format!("the context could not be made (FidelityFX {result})"));
        }
        // (DittoSR's own context answers no version query.)
        let provider = ffx::provider(library, &mut handle).unwrap_or_else(|| match library {
            ffx::Library::Amd => "?".to_owned(),
            ffx::Library::Ditto => "DittoSR".to_owned(),
        });
        let mut usage = MemoryUsage::default();
        let mut query = MemoryQuery { header: Header::new(ffx::QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE), usage: &mut usage };
        // SAFETY: a context the runtime made; it writes the usage.
        let memory = if unsafe { (api.query)(&mut handle, &mut query.header) } == OK { usage.total } else { 0 };
        if fgcar_host.is_some() {
            let shadow = crate::fgcar::shadow_on();
            if patched.interpolation && (patched.disocclusion || !wanted.car) {
                tracing::info!(provider, ?wanted, shadow, "FSR frame generation fixes: AMD's passes swapped for ours");
            } else {
                tracing::warn!(provider, ?wanted, ?patched, "FSR frame generation fixes: AMD's passes not found; off");
            }
        }
        Ok(Context {
            library,
            handle,
            next: AtomicU64::new(0),
            pending_reset: AtomicBool::new(false),
            provider,
            memory,
            patched,
        })
    }

    /// Records the generation of the frame before `f`'s picture on `list`;
    /// Err: the call that failed and its code.
    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &Frame) -> Result<(), String> {
        let api = ffx::api(self.library).ok_or("no FidelityFX runtime")?;
        if ffx::device_removed() {
            return Err("the host device is removed".to_owned());
        }
        let frame = self.next.fetch_add(1, Relaxed);
        let reset = consume_history_reset(&self.pending_reset, f.reset);
        let rect = [0, 0, f.size[0] as i32, f.size[1] as i32];
        let mut handle = self.handle;
        let mut distortion = f.distortion.map(|field| RegisterDistortion {
            header: Header::new(REGISTER_DISTORTION),
            resource: ffx::resource(field, ffx::STATE_COMPUTE_READ),
        });
        let mut configure = Configure {
            header: Header::new(ffx::CONFIGURE_FRAMEGENERATION),
            swap_chain: f.swap_chain,
            present_callback: std::ptr::null(),
            present_callback_context: std::ptr::null_mut(),
            generation_callback: std::ptr::null(),
            generation_callback_context: std::ptr::null_mut(),
            enabled: true,
            allow_async: false,
            hudless: f.hudless.map_or(Resource::NONE, |t| ffx::resource(t, ffx::STATE_COMPUTE_READ)),
            flags: NO_SWAP_CHAIN,
            only_generated: false,
            rect,
            frame,
        };
        if let Some(d) = &mut distortion {
            configure.header.next = &mut d.header;
        }
        // SAFETY: a context the runtime made and a chain of descriptions that
        // live until the call returns.
        let result = unsafe { (api.configure)(&mut handle, &configure.header) };
        if result != OK {
            return Err(format!("configuring returned FidelityFX {result}"));
        }
        let prepare = Prepare {
            header: Header::new(match self.library {
                ffx::Library::Amd => ffx::DISPATCH_FRAMEGENERATION_PREPARE_V2,
                // The first preparation's fields: the start of this one
                // (module comment).
                ffx::Library::Ditto => ffx::DISPATCH_FRAMEGENERATION_PREPARE,
            }),
            frame,
            flags: NO_SWAP_CHAIN,
            list: list.as_raw(),
            render: f.render,
            jitter: f.jitter,
            vectors_scale: f.vectors_scale.map(|v| if v == 0.0 { 1.0 } else { v }),
            frame_ms: f.frame_ms,
            reset,
            near: f.planes[0],
            far: f.planes[1],
            fov: f.fov,
            // As AMD's sample: the runtime's own unit.
            meters: 0.0,
            depth: ffx::resource(f.depth, ffx::STATE_COMPUTE_READ),
            vectors: ffx::resource(f.vectors, ffx::STATE_COMPUTE_READ),
            position: f.position,
            up: f.up,
            right: f.right,
            forward: f.forward,
        };
        // SAFETY: as above; an open list of ours and live textures.
        let result = unsafe { (api.dispatch)(&mut handle, &prepare.header) };
        if result != OK {
            return Err(format!("the preparation returned FidelityFX {result}"));
        }
        let mut outputs = [Resource::NONE; 4];
        outputs[0] = ffx::resource(f.output, ffx::STATE_UNORDERED_ACCESS);
        let (transfer, luminance) = if is_pq(f.format) {
            let [min_nits, max_nits, _] = crate::hdr::display_info().unwrap_or([0.001, 1000.0, 1000.0]);
            // FidelityFX optical flow computes `ffxLinearFromPQ(rgb) * (10000.0 / MaxLuminance())`
            // in TRANSFER_PQ; `luminance[1]` must stay strictly positive to avoid INF/NaN.
            (TRANSFER_PQ, [min_nits.max(0.0), max_nits.max(100.0)])
        } else if is_scrgb(f.format) {
            // scRGB's 1.0 is 80 nits: a range of 0 to 80 leaves its values
            // as they are in the runtime's linear colour.
            (TRANSFER_SCRGB, [0.0, 80.0])
        } else {
            (TRANSFER_SRGB, [0.0, 0.0])
        };
        let generate = Generate {
            header: Header::new(ffx::DISPATCH_FRAMEGENERATION),
            list: list.as_raw(),
            picture: ffx::resource(f.picture, ffx::STATE_COMPUTE_READ),
            outputs,
            count: 1,
            reset,
            transfer,
            luminance,
            rect,
            frame,
        };
        // SAFETY: as above.
        let result = unsafe { (api.dispatch)(&mut handle, &generate.header) };
        if result != OK {
            return Err(format!("the generation returned FidelityFX {result}"));
        }
        Ok(())
    }
}

/// `LARP_FRAME_GENERATION` (`var`) fixes frame generation off for the run (safe
/// start sets `off`): the F10 menu cannot turn it on, so AMD's replacement swap
/// chain would only stand between the title and the screen with nothing to
/// generate (`60-vodka-rdna 001fa6e`).
fn generation_fixed_off(var: Option<&str>) -> bool {
    var.map(str::trim)
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Whether AMD's FSR FG replacement swap chain should be requested
/// (`LARP_FSR_FG_PROXY`: `1`/`on` on, `0`/`off` off; unset: on for AMD hosts
/// unless `LARP_FRAME_GENERATION` fixes frame generation off).
#[allow(dead_code)]
pub(crate) fn proxy_asked() -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        match std::env::var("LARP_FSR_FG_PROXY").ok().as_deref().map(str::trim) {
            Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => {
                Some(true)
            }
            Some(v)
                if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") =>
            {
                Some(false)
            }
            _ => None,
        }
    });
    asked.unwrap_or_else(|| {
        !generation_fixed_off(std::env::var("LARP_FRAME_GENERATION").ok().as_deref())
            && crate::vendor::vendor() == crate::vendor::AMD
    })
}

/// Positive DXGI Present statuses (`DXGI_STATUS_OCCLUDED`, `DXGI_STATUS_MODE_CHANGED`)
/// are not failures and must not trigger a second Present or device-removed check
/// (`60-vodka-rdna ab6c29c`).
#[allow(dead_code)]
pub(crate) fn adaptive_flip_failed(has_flip_queue: bool, result: windows::core::HRESULT) -> bool {
    has_flip_queue && result.is_err()
}

/// Classification of a DXGI `Present` return code for driver-paced AMD FSR FG
/// replacement swap chains (`CR-2` / `67-moist-larp`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresentOutcome {
    Shown,
    OccludedOrModeChanged,
    Error,
}

/// Classifies a DXGI `Present` `HRESULT` without treating positive status codes
/// (`DXGI_STATUS_OCCLUDED`, `DXGI_STATUS_MODE_CHANGED`) as fatal device loss.
#[allow(dead_code)]
pub(crate) fn classify_present(result: windows::core::HRESULT) -> PresentOutcome {
    use windows::Win32::Foundation::{DXGI_STATUS_MODE_CHANGED, DXGI_STATUS_OCCLUDED};
    if result.is_err() {
        PresentOutcome::Error
    } else if result == DXGI_STATUS_OCCLUDED || result == DXGI_STATUS_MODE_CHANGED {
        PresentOutcome::OccludedOrModeChanged
    } else {
        PresentOutcome::Shown
    }
}

/// Clean-room driver-paced AMD FSR FG swap-chain configuration plan (`CR-2`).
/// Strictly isolated to AMD hosts when `LARP_FSR_FG_PROXY` asks for the proxy
/// swap chain; NVIDIA DLSS FG and default manual dispatch always keep
/// `NO_SWAP_CHAIN` set.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProxyConfigurePlan {
    pub flags: u32,
    pub attach_hudless: bool,
    pub allow_async: bool,
    pub swap_chain_driven: bool,
}

/// Computes the `ffxConfigureDescFrameGeneration` plan for driver-paced vs manual
/// dispatch. Falls back cleanly to `NO_SWAP_CHAIN` when not on a live AMD proxy
/// swap chain or when the swap chain pointer is null.
#[allow(dead_code)]
pub(crate) const fn plan_proxy_configure(
    is_amd_runtime: bool,
    proxy_enabled: bool,
    has_swap_chain: bool,
    has_hudless: bool,
    allow_async: bool,
) -> ProxyConfigurePlan {
    let swap_chain_driven = is_amd_runtime && proxy_enabled && has_swap_chain;
    ProxyConfigurePlan {
        flags: if swap_chain_driven { 0 } else { NO_SWAP_CHAIN },
        attach_hudless: has_hudless,
        allow_async: swap_chain_driven && allow_async,
        swap_chain_driven,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AtomicBool, DESTROY_DELAY_FRAMES, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT, NO_SWAP_CHAIN, PREFLIGHT_CBV_SRV_UAV_HEAPS,
        PresentOutcome, ResizeAction, adaptive_flip_failed, apply_resize_with, bump_lifecycle_gen,
        can_commit_created, classify_present, classify_resize, consume_history_reset,
        generation_fixed_off, lifecycle_gen, plan_proxy_configure, preflight_with,
    };

    #[test]
    fn only_a_run_wide_off_keeps_amds_swap_chain_out() {
        assert!(generation_fixed_off(Some("off")));
        assert!(generation_fixed_off(Some(" OFF ")));
        assert!(generation_fixed_off(Some("0")));
        assert!(!generation_fixed_off(None));
        for on in ["2x", "1", "2", "3", "4", ""] {
            assert!(!generation_fixed_off(Some(on)), "{on}");
        }
    }

    #[test]
    fn adaptive_flip_only_fails_on_error_status() {
        use windows::Win32::Foundation::{DXGI_STATUS_MODE_CHANGED, DXGI_STATUS_OCCLUDED, S_OK};
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET};

        for status in [S_OK, DXGI_STATUS_MODE_CHANGED, DXGI_STATUS_OCCLUDED] {
            assert!(!adaptive_flip_failed(true, status));
        }
        assert_eq!(classify_present(S_OK), PresentOutcome::Shown);
        assert_eq!(
            classify_present(DXGI_STATUS_OCCLUDED),
            PresentOutcome::OccludedOrModeChanged
        );
        assert_eq!(
            classify_present(DXGI_STATUS_MODE_CHANGED),
            PresentOutcome::OccludedOrModeChanged
        );
        for error in [DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET] {
            assert!(adaptive_flip_failed(true, error));
            assert!(!adaptive_flip_failed(false, error));
            assert_eq!(classify_present(error), PresentOutcome::Error);
        }
    }

    #[test]
    fn proxy_configure_isolates_non_amd_and_null_swapchain() {
        let amd_live = plan_proxy_configure(true, true, true, true, true);
        assert!(amd_live.swap_chain_driven);
        assert_eq!(amd_live.flags, 0);
        assert!(amd_live.attach_hudless);
        assert!(amd_live.allow_async);

        // Non-AMD / default / null swapchain always stays on NO_SWAP_CHAIN.
        for plan in [
            plan_proxy_configure(false, true, true, true, true),
            plan_proxy_configure(true, false, true, true, true),
            plan_proxy_configure(true, true, false, false, true),
        ] {
            assert!(!plan.swap_chain_driven);
            assert_eq!(plan.flags, NO_SWAP_CHAIN);
            assert!(!plan.allow_async);
        }
    }

    #[test]
    fn preflight_rejects_removed_device_and_heap_failure_and_drops_probes() {
        use std::cell::{Cell, RefCell};

        struct Probe<'a> {
            live: &'a Cell<usize>,
            dropped: &'a RefCell<Vec<u32>>,
            count: u32,
        }
        impl Drop for Probe<'_> {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
                self.dropped.borrow_mut().push(self.count);
            }
        }

        // Device already removed: fails before allocating either heap.
        let mut called = 0usize;
        let err = preflight_with::<()>(false, |_| {
            called += 1;
            Ok(())
        })
        .unwrap_err();
        assert!(err.contains("removed"), "{err}");
        assert_eq!(called, 0);

        // Failure on the first (512) heap returns clean Err.
        let err = preflight_with::<()>(true, |count| Err(format!("oom {count}"))).unwrap_err();
        assert!(err.contains("512"), "{err}");

        // Failure on the second (475_136) heap returns clean Err and drops the 512 probe.
        let live = Cell::new(0usize);
        let dropped = RefCell::new(Vec::new());
        let err = preflight_with(true, |count| {
            if count == PREFLIGHT_CBV_SRV_UAV_HEAPS[1] {
                assert_eq!(live.get(), 1);
                return Err("E_OUTOFMEMORY".to_owned());
            }
            live.set(live.get() + 1);
            Ok(Probe { live: &live, dropped: &dropped, count })
        })
        .unwrap_err();
        assert!(err.contains("475136"), "{err}");
        assert_eq!(live.get(), 0);
        assert_eq!(*dropped.borrow(), vec![512]);

        // Success holds both probes together, then drops both before returning.
        let mut seen = Vec::new();
        let mut peak_live = 0usize;
        dropped.borrow_mut().clear();
        preflight_with(true, |count| {
            seen.push(count);
            live.set(live.get() + 1);
            peak_live = peak_live.max(live.get());
            Ok(Probe { live: &live, dropped: &dropped, count })
        })
        .unwrap();
        assert_eq!(seen, PREFLIGHT_CBV_SRV_UAV_HEAPS.to_vec());
        assert_eq!(peak_live, 2);
        assert_eq!(live.get(), 0);
        assert_eq!(dropped.borrow().len(), 2);
    }

    #[test]
    fn lifecycle_gen_and_commit_guard_reject_stale_creates() {
        assert_eq!(DESTROY_DELAY_FRAMES, 2);
        let before = lifecycle_gen();
        let after = bump_lifecycle_gen();
        assert!(after > before);
        assert!(lifecycle_gen() >= after);

        assert!(can_commit_created(after, after, true, true));
        assert!(!can_commit_created(before, after, true, true));
        assert!(!can_commit_created(after, after, false, true));
        assert!(!can_commit_created(after, after, true, false));
    }

    #[test]
    fn same_size_resize_preserves_context_and_resets_history_only() {
        let mut bumps = 0u32;
        let same = apply_resize_with(
            [2560, 1440],
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            [2560, 1440],
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            || bumps += 1,
        );
        assert_eq!(same, ResizeAction::PreserveResetHistory);
        assert_eq!(bumps, 0);

        // Width, height, or format change triggers deferred recreate + lifecycle_gen bump.
        for (size, fmt) in [
            ([1920, 1080], DXGI_FORMAT_R16G16B16A16_FLOAT),
            ([2560, 1080], DXGI_FORMAT_R16G16B16A16_FLOAT),
            ([2560, 1440], DXGI_FORMAT_R10G10B10A2_UNORM),
        ] {
            let act = apply_resize_with(
                [2560, 1440],
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                size,
                fmt,
                || bumps += 1,
            );
            assert_eq!(act, ResizeAction::RecreateDeferred);
            assert_eq!(classify_resize([2560, 1440], DXGI_FORMAT_R16G16B16A16_FLOAT, size, fmt), act);
        }
        assert_eq!(bumps, 3);

        // History reset flag triggers once even when frame_reset is false, and clears when true.
        let pending = AtomicBool::new(true);
        assert!(consume_history_reset(&pending, false));
        assert!(!consume_history_reset(&pending, false));
        pending.store(true, std::sync::atomic::Ordering::Release);
        assert!(consume_history_reset(&pending, true));
        assert!(!consume_history_reset(&pending, false));

        // Dimension change invalidates an in-flight off-lock create via bumped lifecycle_gen.
        let gen0 = 41u64;
        let mut gen_now = gen0;
        let act = apply_resize_with(
            [2560, 1440],
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            [1920, 1080],
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            || gen_now += 1,
        );
        assert_eq!(act, ResizeAction::RecreateDeferred);
        assert!(!can_commit_created(gen0, gen_now, true, true));
        assert!(can_commit_created(gen_now, gen_now, true, true));
    }
}
