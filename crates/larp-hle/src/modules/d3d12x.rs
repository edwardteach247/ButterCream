//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `larp-gpu`.

use std::ffi::c_void;

use larp_gpu::device;
use larp_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Holds `[8 GiB + 16 MiB, 128 GiB)` via [`super::xmem::HighVaInitGuard`] on
/// AMD GPUs across the first lazy D3D12 device initialization so oversized
/// `amdxc64` VA reservations land above 128 GiB instead of crowding out the
/// title's 24 GiB VA range (clean-room `L16 0404e9e`).
///
/// Latches completion only once `larp_gpu`'s host device is actually
/// initialized; if `f` skips D3D12 creation (e.g. `LARP_UPSCALER=off`), later
/// callers such as `D3D12XboxCreateDevice` still guard device creation.
pub fn with_high_va_init_guard<R>(f: impl FnOnce() -> R) -> R {
    static HIGH_VA_INIT_DONE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    run_with_high_va_init_guard(
        &HIGH_VA_INIT_DONE,
        larp_gpu::primary_adapter_is_amd,
        || larp_gpu::host_has_async_compute_queue().is_some(),
        super::xmem::HighVaInitGuard::reserve_if_amd,
        f,
    )
}

fn run_with_high_va_init_guard<G, R>(
    done: &std::sync::atomic::AtomicBool,
    is_amd: impl FnOnce() -> bool,
    host_initialized: impl FnOnce() -> bool,
    reserve: impl FnOnce(bool) -> G,
    f: impl FnOnce() -> R,
) -> R {
    if done.load(std::sync::atomic::Ordering::Acquire) || !is_amd() {
        return f();
    }
    let _high_va_guard = reserve(true);
    let out = f();
    if host_initialized() {
        done.store(true, std::sync::atomic::Ordering::Release);
    }
    out
}

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    let _float_guard = super::placement::HostFloatGuard::enter();
    tracing::debug!("d3d12x: HostFloatGuard active across D3D12XboxCreateDevice");
    larp_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
    larp_gpu::on_failure(host_gpu_failed);
    with_high_va_init_guard(|| {
        let hr = device::create(adapter, parameters, iid, out);
        if hr == 0 {
            let _ = larp_gpu::warm_host_for_init();
        }
        hr
    })
}

const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;

/// Extracts the first failure `HRESULT`/`NTSTATUS` (exact 8-hex-digit `0xXXXXXXXX`
/// token with severity bit 31 set) from `text`, preferring parenthesized
/// `(0xXXXXXXXX)` tokens emitted by `windows_core::Error::fmt`.
fn extract_failure_hresult(text: &str) -> Option<u32> {
    let bytes = text.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut bare: Option<u32> = None;
    for i in 0..bytes.len().saturating_sub(9) {
        if bytes[i] != b'0' || !matches!(bytes[i + 1], b'x' | b'X') {
            continue;
        }
        if i > 0 && is_ident(bytes[i - 1]) {
            continue;
        }
        if i + 10 < bytes.len() && is_ident(bytes[i + 10]) {
            continue;
        }
        let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 10]) else {
            continue;
        };
        let Ok(code) = u32::from_str_radix(hex, 16) else {
            continue;
        };
        if (code & 0x8000_0000) == 0 {
            continue;
        }
        if i > 0 && bytes[i - 1] == b'(' && i + 10 < bytes.len() && bytes[i + 10] == b')' {
            return Some(code);
        }
        if bare.is_none() {
            bare = Some(code);
        }
    }
    bare
}

/// Resolves the exit code for [`host_gpu_failed`]: preserves the actual failure
/// HRESULT (e.g. `0x80070057` `E_INVALIDARG` or `0x887A0006` `DXGI_ERROR_DEVICE_HUNG`)
/// instead of masking every failure as `DXGI_ERROR_DEVICE_REMOVED` (`0x887A0005`),
/// falling back to `0x887A0005` only when no failure HRESULT is present.
fn failure_exit_code(what: &str) -> u32 {
    let head = what
        .split("; debug layer:")
        .next()
        .unwrap_or(what)
        .split("; no debug layer messages")
        .next()
        .unwrap_or(what);
    let (primary, removed) = match head.split_once("; device removed:") {
        Some((p, r)) => (p, Some(r)),
        None => (head, None),
    };
    let primary_hr = extract_failure_hresult(primary);
    let removed_hr = removed.and_then(extract_failure_hresult);
    match (primary_hr, removed_hr) {
        (Some(hr), _) if hr != DXGI_ERROR_DEVICE_REMOVED => hr,
        (_, Some(hr)) => hr,
        (Some(hr), None) => hr,
        (None, None) => DXGI_ERROR_DEVICE_REMOVED,
    }
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// drains controller haptics and accepted saves (`W11A++-6`), then the process
/// ends as the console ends a title.
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    larp_loader::log_crash(&format!("larp: host GPU failure: {what}"));
    super::gameinput::shutdown();
    super::xgamesave::shutdown();
    let code = failure_exit_code(what);
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
    unreachable!("the process has ended")
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`) unless `use_pipeline_cache` overrides the pipelines folder.
pub fn use_shader_cache(dir: std::path::PathBuf) {
    larp_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
    larp_gpu::shader_cache::use_shader_cache(dir);
}

/// Overrides the compiled pipelines folder separately from the shader
/// translation cache (`LARP_PIPELINE_CACHE_DIR`, Safe Mode `safe-pipelines`).
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    larp_gpu::pipeline::use_pipeline_cache(dir);
}

/// Sets the folder for persistent 5-run `dred-next-start` markers (called only
/// by gameplay runs in `apps/larp/src/run.rs`, never by `precompile`).
pub fn set_dred_mark_folder(dir: std::path::PathBuf) {
    larp_gpu::dred_mark_folder(dir);
}

pub use larp_gpu::grc_flush;
pub use larp_gpu::notices_from;
pub use larp_gpu::pipeline::{
    on_preload_exit, precompile, preload_done, render_phases_hooked, save_pipeline_cache,
    stacks_at_stall, wait_until_all_made,
};
/// Our own compiled shaders in place of translations, for the run's start and the offline
/// translator.
pub use larp_gpu::shader_replace;

/// The title's watchdog heartbeat is at `at`: it is fed while the title's
/// threads wait for pipelines.
pub fn feed_watchdog_at(at: usize) {
    larp_gpu::pipeline::feed_watchdog_at(at);
}

/// Checks or enables Windows Developer Mode (`larp windows-dev-mode`).
pub fn probe_max_vram_bytes() -> Option<u64> {
    larp_gpu::probe_max_vram_bytes()
}

pub fn windows_dev_mode() -> i32 {
    larp_gpu::background::command()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: device::configure_virtual_memory as *const () as usize,
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: create_device as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: larp_gpu::root::serialize as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: larp_gpu::root::serialize_versioned as *const () as usize,
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: larp_gpu::root::create_deserializer as *const () as usize,
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

/// Computes the experimental title-side HUD dimensions selected in settings.
pub use larp_gpu::hud_layout::{enable_live, selected_edges, selected_virtual_size, set_active_virtual_size};

#[cfg(test)]
mod tests {
    use super::{DXGI_ERROR_DEVICE_REMOVED, failure_exit_code};

    #[test]
    fn failure_exit_code_preserves_actual_hresult_and_falls_back_to_device_removed() {
        // GH #2: non-TDR E_INVALIDARG must not be masked as DXGI_ERROR_DEVICE_REMOVED.
        assert_eq!(
            failure_exit_code(
                "the pre-submission upload batch did not close (The parameter is incorrect. (0x80070057)); \
                 no debug layer messages (LARP_D3D12_DEBUG=1)"
            ),
            0x8007_0057
        );
        // Device-removed reason when primary text has no HRESULT (e.g. DXGI_ERROR_DEVICE_HUNG).
        assert_eq!(
            failure_exit_code(
                "host GPU device removed while 11 flights were in flight; \
                 device removed: The GPU will not respond... (0x887A0006); no debug layer messages"
            ),
            0x887A_0006
        );
        // More specific device-removed reason overrides generic DXGI_ERROR_DEVICE_REMOVED primary.
        assert_eq!(
            failure_exit_code(
                "reset failed (suspended (0x887A0005)); device removed: hung (0x887A0006)"
            ),
            0x887A_0006
        );
        // Specific primary HRESULT (E_INVALIDARG) wins over subsequent device-removed reason.
        assert_eq!(
            failure_exit_code(
                "close failed (invalid arg (0x80070057)); device removed: hung (0x887A0006)"
            ),
            0x8007_0057
        );
        // Debug-layer payloads, 64-bit pointers, and zero/non-failure codes are ignored.
        assert_eq!(
            failure_exit_code(
                "no host list at (0x0000021080070057) (0x00000000); debug layer: (0x80004005)"
            ),
            DXGI_ERROR_DEVICE_REMOVED
        );
        // Bare lowercase 8-digit failure HRESULT is still recognized.
        assert_eq!(failure_exit_code("alloc failed: 0x8007000e"), 0x8007_000E);
        assert_eq!(failure_exit_code("no host list for the copy queue"), DXGI_ERROR_DEVICE_REMOVED);
    }

    #[test]
    fn high_va_init_guard_runs_before_body_skips_non_amd_and_retries_until_init() {
        use std::cell::RefCell;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TraceGuard<'a>(&'a RefCell<Vec<&'static str>>);
        impl Drop for TraceGuard<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().push("release");
            }
        }

        let events = RefCell::new(Vec::new());
        let done = AtomicBool::new(false);

        // Non-AMD skips reservation entirely.
        let r = super::run_with_high_va_init_guard(
            &done,
            || false,
            || true,
            |_| {
                events.borrow_mut().push("reserve");
                TraceGuard(&events)
            },
            || {
                events.borrow_mut().push("body");
                42
            },
        );
        assert_eq!(r, 42);
        assert!(!done.load(Ordering::Acquire));
        assert_eq!(*events.borrow(), ["body"]);

        // AMD call that does NOT initialize host D3D12 yet wraps body and leaves `done == false`.
        events.borrow_mut().clear();
        super::run_with_high_va_init_guard(
            &done,
            || true,
            || false,
            |_| {
                events.borrow_mut().push("reserve");
                TraceGuard(&events)
            },
            || events.borrow_mut().push("body"),
        );
        assert!(!done.load(Ordering::Acquire));
        assert_eq!(*events.borrow(), ["reserve", "body", "release"]);

        // Next AMD call that initializes host D3D12 wraps body in exact reserve->body->release order and latches.
        events.borrow_mut().clear();
        super::run_with_high_va_init_guard(
            &done,
            || true,
            || true,
            |_| {
                events.borrow_mut().push("reserve");
                TraceGuard(&events)
            },
            || events.borrow_mut().push("body"),
        );
        assert!(done.load(Ordering::Acquire));
        assert_eq!(*events.borrow(), ["reserve", "body", "release"]);

        // Subsequent calls short-circuit cleanly.
        events.borrow_mut().clear();
        super::run_with_high_va_init_guard(
            &done,
            || panic!("is_amd must not re-run once latched"),
            || true,
            |_| TraceGuard(&events),
            || events.borrow_mut().push("body"),
        );
        assert_eq!(*events.borrow(), ["body"]);
    }
}
