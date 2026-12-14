//! Neural rendering (DLSS 5's NR model) on the title's frame before its
//! upscaler, by DLSSNR-AMD's network (`kgnr.dll`, KittyGasm 2.0 only;
//! `LARP_NR` names it).
//!
//! The network runs on a Vulkan device of its own beside ours: the
//! upscaler's colour, depth and motion vectors go across in images both
//! APIs share, and the two queues meet at a shared fence, on the card. So
//! nothing can stand in the middle of a host list for it: at the title's
//! upscaler dispatch the title's list is cut ([`crate::list::cut_for_queue`]),
//! the host list so far closes with a job for its queue, and the
//! dispatch records into the next. When the host sends the lists, the job
//! runs on the queue between the two (`crate::host`): copies in, the
//! network, copies back into the colour the upscaler then reads.
//!
//! A frame the network does not take (it is building, off, or refused)
//! passes through as the title made it.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Resource};
use windows::core::Interface;

/// `KgnrFrame` in `kgnr.cpp`.
#[repr(C)]
struct Frame {
    size: u32,
    device: *mut c_void,
    queue: *mut c_void,
    colour: *mut c_void,
    colour_state: u32,
    motion: *mut c_void,
    motion_state: u32,
    depth: *mut c_void,
    depth_state: u32,
    depth_inverted: u32,
    motion_scale: [f32; 2],
    reset: u32,
    linear_hdr: u32,
}

struct Library {
    run: unsafe extern "C" fn(*const Frame) -> i32,
    status: unsafe extern "C" fn(*mut u8, i32) -> i32,
}

// SAFETY: plain function pointers into a module that stays loaded.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
static INI_PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
static LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static CUT: AtomicU64 = AtomicU64::new(0);
static RAN: AtomicU64 = AtomicU64::new(0);
static PASSED: AtomicU64 = AtomicU64::new(0);

/// Loads `LARP_NR` and starts it (settings, log, ACO Mode): the line to
/// print, or none when the variable is not set.
pub(crate) fn prepare() -> Option<String> {
    let path = std::env::var("LARP_NR").ok().filter(|p| !p.trim().is_empty())?;
    let _ = INI_PATH.set(std::path::Path::new(&path).parent().map(|dir| dir.join("dlssnr-amd.ini")));
    let mut line = None;
    LIBRARY.get_or_init(|| match load(&path) {
        Ok((library, on)) => {
            line = Some(if on {
                format!("neural rendering by {path} before the upscaler (LARP_NR; settings in dlssnr-amd.ini beside it)")
            } else {
                format!("neural rendering library {path} loaded, but [DlssNr] Enabled = 0 in its dlssnr-amd.ini")
            });
            on.then_some(library)
        }
        Err(why) => {
            line = Some(format!("neural rendering not used: {why}"));
            None
        }
    });
    line
}

fn load(path: &str) -> Result<(Library, bool), String> {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated path; the module stays loaded for the process.
    let module = unsafe { LoadLibraryExW(windows::core::PCWSTR(wide.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
        .map_err(|e| format!("{path} would not load ({e})"))?;
    let export = |name: &[u8]| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, windows::core::PCSTR(name.as_ptr())) }
            .ok_or_else(|| format!("{path} has no {}", String::from_utf8_lossy(&name[..name.len() - 1])))
    };
    let abi = export(b"kgnr_abi\0")?;
    let open = export(b"kgnr_open\0")?;
    let run = export(b"kgnr_run\0")?;
    let status = export(b"kgnr_status\0")?;
    // SAFETY: the exports' signatures, as kgnr.cpp declares them.
    unsafe {
        let abi: unsafe extern "C" fn() -> u32 = std::mem::transmute(abi);
        if abi() != 1 {
            return Err(format!("{path} speaks another interface ({})", abi()));
        }
        let open: unsafe extern "C" fn() -> i32 = std::mem::transmute(open);
        let on = open() != 0;
        Ok((Library { run: std::mem::transmute(run), status: std::mem::transmute(status) }, on))
    }
}

fn library() -> Option<&'static Library> {
    LIBRARY.get().and_then(Option::as_ref)
}

/// Whether `kgnr.dll` was loaded and enabled at startup.
pub fn is_loaded() -> bool {
    library().is_some()
}

/// Whether live DLSS 5 NR processing is currently active (toggled via F6 or F10).
pub fn live_enabled() -> bool {
    LIVE_ENABLED.load(Relaxed)
}

/// Turns DLSS 5 NR on or off live without tearing down the resident network.
pub fn set_live_enabled(on: bool) {
    let prev = LIVE_ENABLED.swap(on, Relaxed);
    if prev != on {
        let state = if on { "on" } else { "off" };
        println!("dlss           neural rendering live -> {state}");
        tracing::info!("neural rendering: live toggle -> {state}");
    }
}

/// Toggles DLSS 5 NR on or off live (F6 hotkey) and returns the new state.
pub fn toggle_live() -> bool {
    let next = !LIVE_ENABLED.load(Relaxed);
    set_live_enabled(next);
    next
}

/// Path to `dlssnr-amd.ini` beside the loaded `kgnr.dll` (or beside `LARP_NR`).
pub fn ini_path() -> Option<std::path::PathBuf> {
    if let Some(p) = INI_PATH.get().and_then(|o| o.clone()) {
        return Some(p);
    }
    let raw = std::env::var("LARP_NR").ok().filter(|p| !p.trim().is_empty())?;
    std::path::Path::new(&raw).parent().map(|dir| dir.join("dlssnr-amd.ini"))
}

/// Whether frames go through the network.
pub(crate) fn on() -> bool {
    library().is_some() && LIVE_ENABLED.load(Relaxed)
}

/// One of the upscaler's inputs as the job needs it: the host resource and
/// its legacy state at the cut.
pub(crate) struct Input {
    pub(crate) resource: ID3D12Resource,
    pub(crate) state: u32,
}

/// The frame the title hands its upscaler.
pub(crate) struct Upscaled {
    pub(crate) colour: Input,
    pub(crate) depth: Option<Input>,
    pub(crate) motion: Option<Input>,
    pub(crate) motion_scale: [f32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
}

/// Cuts the title's list `title_list` before its upscaler dispatch, the
/// network's job between the halves ([`crate::list::cut_for_queue`]).
/// Whether it was cut: if not, the frame passes through.
pub(crate) fn before_upscale(title_list: crate::object::This, frame: Upscaled) -> bool {
    if library().is_none() || !LIVE_ENABLED.load(Relaxed) {
        return false;
    }
    let Some(host) = crate::host::host() else { return false };
    let device = host.device.clone();
    let linear = float_format(&frame.colour.resource);
    let motion_scale = frame.motion_scale;
    let job: crate::host::QueueJob = Box::new(move |queue: &ID3D12CommandQueue| run(&device, queue, &frame, linear));
    let cut = crate::list::cut_for_queue(title_list, job);
    if cut && CUT.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            motion_scale = ?motion_scale,
            "neural rendering: the first frame is cut at its upscaler for the network"
        );
    }
    cut
}

/// The colour is light, not a picture: a float format (the title's
/// upscaler input before its tone map).
fn float_format(resource: &ID3D12Resource) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    // SAFETY: a live resource.
    let format = unsafe { resource.GetDesc() }.Format;
    matches!(
        format,
        DXGI_FORMAT_R16G16B16A16_FLOAT
            | DXGI_FORMAT_R16G16B16A16_TYPELESS
            | DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R11G11B10_FLOAT
            | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
    )
}

fn run(device: &ID3D12Device, queue: &ID3D12CommandQueue, f: &Upscaled, linear: bool) {
    let Some(library) = library() else { return };
    let raw = |i: &Option<Input>| i.as_ref().map_or((std::ptr::null_mut(), 0), |i| (i.resource.as_raw(), i.state));
    let (motion, motion_state) = raw(&f.motion);
    let (depth, depth_state) = raw(&f.depth);
    let frame = Frame {
        size: std::mem::size_of::<Frame>() as u32,
        device: device.as_raw(),
        queue: queue.as_raw(),
        colour: f.colour.resource.as_raw(),
        colour_state: f.colour.state,
        motion,
        motion_state,
        depth,
        depth_state,
        depth_inverted: u32::from(f.depth_inverted),
        motion_scale: f.motion_scale,
        reset: u32::from(f.reset),
        linear_hdr: u32::from(linear),
    };
    let started = std::time::Instant::now();
    // SAFETY: live resources and queue, held by the job until it has run.
    let ran = unsafe { (library.run)(&frame) } != 0;
    let held = started.elapsed().as_secs_f64() * 1000.0;
    let (count, of) = if ran { (&RAN, "ran") } else { (&PASSED, "passed through") };
    let n = count.fetch_add(1, Relaxed) + 1;
    static SAID: AtomicBool = AtomicBool::new(false);
    if (ran && !SAID.swap(true, Relaxed)) || n.is_power_of_two() && n >= 64 {
        tracing::info!("neural rendering: {n} frames {of}; {}", status());
    }
    if ran {
        held_on_thread(held);
    }
}

/// How long the network's call holds larp's submitting thread, over 300 frames at a time, with the
/// library's own GPU time beside it: where the frame's cost goes in the game.
fn held_on_thread(ms: f64) {
    static WINDOW: std::sync::Mutex<(u32, f64, f64)> = std::sync::Mutex::new((0, 0.0, 0.0));
    let Ok(mut w) = WINDOW.lock() else { return };
    w.0 += 1;
    w.1 += ms;
    w.2 = w.2.max(ms);
    if w.0 >= 300 {
        let (frames, sum, most) = *w;
        *w = (0, 0.0, 0.0);
        drop(w);
        tracing::info!(
            "neural rendering: the call held larp's thread {:.2} ms a frame (longest {:.2}) over {frames} frames; {}",
            sum / f64::from(frames),
            most,
            status()
        );
    }
}

/// The library's own account: building, ready or failed, its counts and
/// where its log is.
pub(crate) fn status() -> String {
    let Some(library) = library() else { return "off".to_owned() };
    let mut buf = [0u8; 512];
    // SAFETY: a buffer of that many bytes.
    let n = unsafe { (library.status)(buf.as_mut_ptr(), buf.len() as i32) }.clamp(0, buf.len() as i32 - 1) as usize;
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// A job a synchronous submission could not run (`LARP_GPU_TIMING`): that
/// frame passes through.
pub(crate) fn dropped() {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!("neural rendering: synchronous submissions (LARP_GPU_TIMING) do not run the network; frames pass through");
    }
}
