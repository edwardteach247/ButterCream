//! On-demand 0-ns-idle 1-frame Release forensic GPU X-Ray (`PEG-23`).
//!
//! Complements `Ctrl+F12` [`crate::bug_bundle`] (which archives logs, config,
//! save metadata, and a single final screenshot) by capturing one full frame's
//! pass timeline (`passes.json`) plus up to [`MAX_SNAPSHOTS`] (`8`) barrier-safe
//! intermediate render target PNG snapshots, and optionally triggering a
//! programmatic `WinPixGpuCapturer` `.wpix` capture via [`crate::pix`] when
//! already loaded (`LARP_PIX=1`).
//!
//! Idle cost when disarmed is a single relaxed [`AtomicBool`] load
//! ([`is_armed`]). Arm via `LARP_XRAY_FRAME=<N>` (optional `LARP_XRAY_DIR`),
//! [`arm_next_frame`], or [`arm_hotkey`]. Claiming a frame automatically disarms
//! in a single 1-shot transition.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Default output folder name beside the install root.
pub const FOLDER: &str = "xray-reports";
/// Maximum number of intermediate render target PNG snapshots per X-Ray frame.
pub const MAX_SNAPSHOTS: usize = 8;
/// Maximum PNG width (matching [`crate::bug_bundle`]).
const MAX_PNG_WIDTH: u32 = 1920;

static XRAY_ARMED: AtomicBool = AtomicBool::new(false);
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);
static ARM_STATE: Mutex<ArmState> = Mutex::new(ArmState::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingArm {
    request_id: u64,
    target_frame: u64,
    out_dir: PathBuf,
}

/// Armed-frame request returned by [`claim_frame`] when the 1-shot fires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XrayRequest {
    pub request_id: u64,
    pub frame: u64,
    pub out_dir: PathBuf,
}

#[derive(Debug, Default)]
struct ArmState {
    pending: Option<PendingArm>,
}

impl ArmState {
    const fn new() -> Self {
        Self { pending: None }
    }

    fn arm(&mut self, request_id: u64, target_frame: u64, out_dir: PathBuf) {
        self.pending = Some(PendingArm { request_id, target_frame, out_dir });
    }

    fn claim(&mut self, frame: u64) -> Option<XrayRequest> {
        let ready = self.pending.as_ref().is_some_and(|p| frame >= p.target_frame);
        if !ready {
            return None;
        }
        let pending = self.pending.take()?;
        Some(XrayRequest {
            request_id: pending.request_id,
            frame,
            out_dir: pending.out_dir,
        })
    }

    fn is_pending(&self) -> bool {
        self.pending.is_some()
    }
}

/// Single relaxed atomic load (~0 ns idle when disarmed).
#[inline]
pub fn is_armed() -> bool {
    XRAY_ARMED.load(Ordering::Relaxed)
}

fn default_out_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let exe_dir = exe.parent().unwrap_or_else(|| Path::new("."));
    let root = exe_dir.parent().unwrap_or(exe_dir);
    std::env::var_os("LARP_XRAY_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(FOLDER))
}

/// Arms one-shot capture from `LARP_XRAY_FRAME=<N>` once during device startup.
pub(crate) fn init_from_env() {
    let Some(raw) = std::env::var("LARP_XRAY_FRAME").ok() else {
        return;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let Ok(target_frame) = trimmed.parse::<u64>() else {
        tracing::warn!(value = trimmed, "xray: ignoring invalid LARP_XRAY_FRAME (expected u64)");
        return;
    };
    let out_dir = default_out_dir();
    let req_id = arm_internal(target_frame, out_dir.clone());
    tracing::info!(
        request_id = req_id,
        target_frame,
        out_dir = %out_dir.display(),
        "xray: armed 1-shot Release forensic capture from LARP_XRAY_FRAME"
    );
}

fn arm_internal(target_frame: u64, out_dir: PathBuf) -> u64 {
    let request_id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    let mut state = lock(&ARM_STATE);
    state.arm(request_id, target_frame, out_dir);
    XRAY_ARMED.store(true, Ordering::Release);
    request_id
}

/// Programmatically arms a 1-shot X-Ray capture on the next presented frame.
pub fn arm_next_frame(out_dir: PathBuf) -> u64 {
    arm_internal(0, out_dir)
}

/// Hotkey entry point: arms a 1-shot X-Ray capture into the default folder.
pub fn arm_hotkey() -> u64 {
    let out_dir = default_out_dir();
    let req_id = arm_internal(0, out_dir.clone());
    tracing::info!(
        request_id = req_id,
        out_dir = %out_dir.display(),
        "xray: hotkey armed 1-shot capture for next frame"
    );
    req_id
}

/// Claims the pending X-Ray request if `frame` reached its target, atomically
/// disarming `XRAY_ARMED` so exactly one frame is captured.
#[cold]
#[inline(never)]
pub fn claim_frame(frame: u64) -> Option<XrayRequest> {
    let mut state = lock(&ARM_STATE);
    let claimed = state.claim(frame);
    if !state.is_pending() {
        XRAY_ARMED.store(false, Ordering::Release);
    }
    claimed
}

/// One pass entry recorded into `passes.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassRecord {
    pub index: usize,
    pub name: String,
    pub kind: String,
    pub width: u32,
    pub height: u32,
    pub format: i32,
    pub state_before: String,
    pub state_after: String,
}

/// Metadata written per snapshot into `passes.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotMeta {
    pub index: usize,
    pub label: String,
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub format: i32,
    pub saved: bool,
    pub error: Option<String>,
}

/// Full frame report serialized to `passes.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameManifest {
    pub request_id: u64,
    pub frame: u64,
    pub timestamp_utc_s: u64,
    pub output_width: u32,
    pub output_height: u32,
    pub format: i32,
    pub hdr_active: bool,
    pub dlssnr_applied: bool,
    pub sharpen_active: bool,
    pub pix_capturer_loaded: bool,
    pub wpix_triggered: bool,
    pub wpix_note: String,
    pub passes: Vec<PassRecord>,
    pub snapshots: Vec<SnapshotMeta>,
}

/// Sanitizes snapshot labels into safe `<NN>-<slug>.png` filenames.
pub fn sanitize_filename(index: usize, label: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if (ch == '_' || ch == '-' || ch == ' ' || ch == '.' || ch == '/' || ch == '\\') && !slug.is_empty() && !last_dash {
            slug.push(if ch == '_' { '_' } else { '-' });
            last_dash = ch != '_';
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches(|c| c == '-' || c == '_');
    let clean = if trimmed.is_empty() { "target" } else { trimmed };
    format!("{index:02}-{clean}.png")
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Serializes [`FrameManifest`] to deterministic formatted JSON (`passes.json`).
pub fn serialize_manifest_json(m: &FrameManifest) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("{\n");
    out.push_str(&format!("  \"request_id\": {},\n", m.request_id));
    out.push_str(&format!("  \"frame\": {},\n", m.frame));
    out.push_str(&format!("  \"timestamp_utc_s\": {},\n", m.timestamp_utc_s));
    out.push_str(&format!("  \"output_width\": {},\n", m.output_width));
    out.push_str(&format!("  \"output_height\": {},\n", m.output_height));
    out.push_str(&format!("  \"format\": {},\n", m.format));
    out.push_str(&format!("  \"hdr_active\": {},\n", m.hdr_active));
    out.push_str(&format!("  \"dlssnr_applied\": {},\n", m.dlssnr_applied));
    out.push_str(&format!("  \"sharpen_active\": {},\n", m.sharpen_active));
    out.push_str(&format!("  \"pix_capturer_loaded\": {},\n", m.pix_capturer_loaded));
    out.push_str(&format!("  \"wpix_triggered\": {},\n", m.wpix_triggered));
    out.push_str(&format!("  \"wpix_note\": {},\n", json_escape(&m.wpix_note)));
    out.push_str("  \"passes\": [\n");
    for (i, p) in m.passes.iter().enumerate() {
        let comma = if i + 1 < m.passes.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"index\": {}, \"name\": {}, \"kind\": {}, \"width\": {}, \"height\": {}, \"format\": {}, \"state_before\": {}, \"state_after\": {}}}{comma}\n",
            p.index,
            json_escape(&p.name),
            json_escape(&p.kind),
            p.width,
            p.height,
            p.format,
            json_escape(&p.state_before),
            json_escape(&p.state_after),
        ));
    }
    out.push_str("  ],\n");
    out.push_str("  \"snapshots\": [\n");
    for (i, s) in m.snapshots.iter().enumerate() {
        let comma = if i + 1 < m.snapshots.len() { "," } else { "" };
        let err = match &s.error {
            Some(e) => json_escape(e),
            None => "null".to_owned(),
        };
        out.push_str(&format!(
            "    {{\"index\": {}, \"label\": {}, \"filename\": {}, \"width\": {}, \"height\": {}, \"format\": {}, \"saved\": {}, \"error\": {}}}{comma}\n",
            s.index,
            json_escape(&s.label),
            json_escape(&s.filename),
            s.width,
            s.height,
            s.format,
            s.saved,
            err,
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

struct CapturedSnapshot {
    index: usize,
    label: String,
    filename: String,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

/// Active 1-frame capture recorder (constructed ONLY when [`claim_frame`] succeeds).
pub(crate) struct FrameRecorder {
    req: XrayRequest,
    output_size: [u32; 2],
    output_format: DXGI_FORMAT,
    dlssnr_applied: bool,
    sharpen_active: bool,
    passes: Vec<PassRecord>,
    snapshots: Vec<CapturedSnapshot>,
}

impl FrameRecorder {
    pub(crate) fn new(req: XrayRequest, output_size: [u32; 2], output_format: DXGI_FORMAT) -> Self {
        Self {
            req,
            output_size,
            output_format,
            dlssnr_applied: false,
            sharpen_active: false,
            passes: Vec::new(),
            snapshots: Vec::new(),
        }
    }

    pub(crate) fn can_snapshot(&self) -> bool {
        self.snapshots.len() < MAX_SNAPSHOTS
    }

    pub(crate) fn note_dlssnr_applied(&mut self) {
        self.dlssnr_applied = true;
    }

    pub(crate) fn note_sharpen_active(&mut self) {
        self.sharpen_active = true;
    }

    pub(crate) fn record_pass(
        &mut self,
        name: &str,
        kind: &str,
        size: [u32; 2],
        format: DXGI_FORMAT,
        state_before: &str,
        state_after: &str,
    ) {
        let index = self.passes.len();
        self.passes.push(PassRecord {
            index,
            name: name.to_owned(),
            kind: kind.to_owned(),
            width: size[0],
            height: size[1],
            format: format.0,
            state_before: state_before.to_owned(),
            state_after: state_after.to_owned(),
        });
    }

    /// Reads back a copy-source resource without altering its tracked state.
    pub(crate) fn snapshot_resource(
        &mut self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        label: &str,
        resource: &ID3D12Resource,
        size: [u32; 2],
        format: DXGI_FORMAT,
        state_desc: &str,
    ) -> bool {
        if !self.can_snapshot() || !crate::capture::can_read_format(format) {
            return false;
        }
        let Some((buffer, footprint)) = crate::capture::read_back(device, list, resource) else {
            return false;
        };
        let index = self.snapshots.len();
        let filename = sanitize_filename(index, label);
        self.snapshots.push(CapturedSnapshot {
            index,
            label: label.to_owned(),
            filename,
            width: size[0],
            height: size[1],
            format,
            buffer,
            footprint,
        });
        self.record_pass(label, "snapshot", size, format, state_desc, state_desc);
        true
    }

    /// Writes `passes.json` and PNG snapshots on a background worker thread
    /// after synchronous command-list submission has finished.
    pub(crate) fn finish(self) {
        let now_s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let folder = self.req.out_dir.join(format!("xray-frame-{}-{now_s}", self.req.frame));
        let pix_loaded = crate::pix::capturing();
        let (wpix_triggered, wpix_note) = if pix_loaded {
            trigger_pix_wpix(&folder.join(format!("frame-{}.wpix", self.req.frame)))
        } else {
            (false, "WinPixGpuCapturer.dll not loaded (set LARP_PIX=1 to enable .wpix)".to_owned())
        };
        let spawned = std::thread::Builder::new().name("larp-xray".into()).spawn(move || {
            if let Err(e) = std::fs::create_dir_all(&folder) {
                tracing::warn!(error = %e, dir = %folder.display(), "xray: failed to create output folder");
                return;
            }
            let mut snap_meta = Vec::with_capacity(self.snapshots.len());
            for snap in self.snapshots {
                match crate::capture::encode_readback_png(&snap.buffer, &snap.footprint, MAX_PNG_WIDTH) {
                    Ok((_, _, png)) => {
                        let path = folder.join(&snap.filename);
                        match std::fs::write(&path, png) {
                            Ok(()) => snap_meta.push(SnapshotMeta {
                                index: snap.index,
                                label: snap.label,
                                filename: snap.filename,
                                width: snap.width,
                                height: snap.height,
                                format: snap.format.0,
                                saved: true,
                                error: None,
                            }),
                            Err(e) => snap_meta.push(SnapshotMeta {
                                index: snap.index,
                                label: snap.label,
                                filename: snap.filename,
                                width: snap.width,
                                height: snap.height,
                                format: snap.format.0,
                                saved: false,
                                error: Some(e.to_string()),
                            }),
                        }
                    }
                    Err(e) => snap_meta.push(SnapshotMeta {
                        index: snap.index,
                        label: snap.label,
                        filename: snap.filename,
                        width: snap.width,
                        height: snap.height,
                        format: snap.format.0,
                        saved: false,
                        error: Some(e),
                    }),
                }
            }
            let manifest = FrameManifest {
                request_id: self.req.request_id,
                frame: self.req.frame,
                timestamp_utc_s: now_s,
                output_width: self.output_size[0],
                output_height: self.output_size[1],
                format: self.output_format.0,
                hdr_active: crate::hdr::hdr_active(),
                dlssnr_applied: self.dlssnr_applied,
                sharpen_active: self.sharpen_active,
                pix_capturer_loaded: pix_loaded,
                wpix_triggered,
                wpix_note,
                passes: self.passes,
                snapshots: snap_meta,
            };
            let json = serialize_manifest_json(&manifest);
            let json_path = folder.join("passes.json");
            if let Err(e) = std::fs::write(&json_path, json) {
                tracing::warn!(error = %e, path = %json_path.display(), "xray: failed to write passes.json");
            } else {
                tracing::info!(
                    frame = manifest.frame,
                    snapshots = manifest.snapshots.len(),
                    passes = manifest.passes.len(),
                    dir = %folder.display(),
                    "xray: saved 1-frame forensic capture"
                );
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "xray: failed to spawn writer thread");
        }
    }
}

/// Export names for `HRESULT (WINAPI*)(PCWSTR, UINT32)` in `WinPixGpuCapturer.dll`:
/// `PIX 2612.02` exports `CaptureNextFrame` (wrapped by `pix3_win.h`'s inline
/// `PIXGpuCaptureNextFrames`); keep `PIXGpuCaptureNextFrames` as a fallback for shims.
const PIX_CAPTURE_EXPORTS: [(&str, &std::ffi::CStr); 2] = [
    ("CaptureNextFrame", c"CaptureNextFrame"),
    ("PIXGpuCaptureNextFrames", c"PIXGpuCaptureNextFrames"),
];

fn resolve_capture_export<T>(mut lookup: impl FnMut(&std::ffi::CStr) -> Option<T>) -> Option<(&'static str, T)> {
    for (name, c_name) in PIX_CAPTURE_EXPORTS {
        if let Some(sym) = lookup(c_name) {
            return Some((name, sym));
        }
    }
    None
}

fn trigger_pix_wpix(wpix_path: &Path) -> (bool, String) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    type PfnPixGpuCaptureNextFrames = unsafe extern "system" fn(*const u16, u32) -> i32;

    if let Some(parent) = wpix_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let dll: Vec<u16> = "WinPixGpuCapturer.dll".encode_utf16().chain([0]).collect();
    // SAFETY: never loads a DLL — only queries the already-loaded `pix.rs` module.
    let module = unsafe { GetModuleHandleW(dll.as_ptr()) };
    if module.is_null() {
        return (false, "WinPixGpuCapturer.dll handle not found".to_owned());
    }
    // SAFETY: loaded module and NUL-terminated ASCII export names (`pix3_win.h`).
    let Some((export_name, proc_addr)) = resolve_capture_export(|name| unsafe {
        GetProcAddress(module, name.as_ptr().cast())
    }) else {
        return (
            false,
            "CaptureNextFrame / PIXGpuCaptureNextFrames export not found".to_owned(),
        );
    };
    let path_w: Vec<u16> = wpix_path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: documented `CaptureNextFrame` / `PIXGpuCaptureNextFrames` signature: `(PCWSTR, UINT32) -> HRESULT`.
    let hr = unsafe {
        let f: PfnPixGpuCaptureNextFrames = std::mem::transmute(proc_addr);
        f(path_w.as_ptr(), 1)
    };
    if hr >= 0 {
        (true, format!("triggered {} via {export_name}", wpix_path.display()))
    } else {
        (false, format!("{export_name} returned {:#x}", hr as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_state_is_idle_then_one_shot_claims_and_disarms() {
        let mut arm = ArmState::new();
        assert!(!arm.is_pending());
        assert_eq!(arm.claim(10), None);

        arm.arm(7, 42, PathBuf::from("C:/tmp/xray"));
        assert!(arm.is_pending());
        assert_eq!(arm.claim(41), None);
        assert!(arm.is_pending());

        let claimed = arm.claim(42).expect("target frame fires");
        assert_eq!(claimed.request_id, 7);
        assert_eq!(claimed.frame, 42);
        assert_eq!(claimed.out_dir, PathBuf::from("C:/tmp/xray"));
        assert!(!arm.is_pending());
        assert_eq!(arm.claim(43), None);

        // Next-frame arm (`target_frame = 0`) fires immediately once.
        arm.arm(8, 0, PathBuf::from("C:/tmp/xray2"));
        assert_eq!(arm.claim(1).map(|r| r.request_id), Some(8));
        assert!(!arm.is_pending());
    }

    #[test]
    fn passes_json_serializes_manifest_and_escapes_strings() {
        let manifest = FrameManifest {
            request_id: 9,
            frame: 120,
            timestamp_utc_s: 1_700_000_000,
            output_width: 1920,
            output_height: 1080,
            format: 28,
            hdr_active: true,
            dlssnr_applied: false,
            sharpen_active: true,
            pix_capturer_loaded: false,
            wpix_triggered: false,
            wpix_note: "not \"loaded\"\nline2".to_owned(),
            passes: vec![PassRecord {
                index: 0,
                name: "world_plane_0".to_owned(),
                kind: "snapshot".to_owned(),
                width: 1920,
                height: 1080,
                format: 28,
                state_before: "COPY_SOURCE".to_owned(),
                state_after: "COPY_SOURCE".to_owned(),
            }],
            snapshots: vec![SnapshotMeta {
                index: 0,
                label: "world_plane_0".to_owned(),
                filename: "00-world_plane_0.png".to_owned(),
                width: 1920,
                height: 1080,
                format: 28,
                saved: true,
                error: None,
            }],
        };
        let json = serialize_manifest_json(&manifest);
        assert!(json.contains("\"request_id\": 9"));
        assert!(json.contains("\"frame\": 120"));
        assert!(json.contains("\"hdr_active\": true"));
        assert!(json.contains("\"wpix_note\": \"not \\\"loaded\\\"\\nline2\""));
        assert!(json.contains("\"filename\": \"00-world_plane_0.png\""));
        assert!(json.contains("\"error\": null"));
    }

    #[test]
    fn resolve_capture_export_prefers_capture_next_frame_with_fallback() {
        let both = resolve_capture_export(|name| match name.to_bytes() {
            b"CaptureNextFrame" => Some(1u8),
            b"PIXGpuCaptureNextFrames" => Some(2u8),
            _ => None,
        });
        assert_eq!(both, Some(("CaptureNextFrame", 1u8)));

        let legacy_only = resolve_capture_export(|name| match name.to_bytes() {
            b"PIXGpuCaptureNextFrames" => Some(2u8),
            _ => None,
        });
        assert_eq!(legacy_only, Some(("PIXGpuCaptureNextFrames", 2u8)));

        let none: Option<(&'static str, u8)> = resolve_capture_export(|_| None);
        assert_eq!(none, None);
    }

    #[test]
    fn snapshot_cap_is_eight_and_filenames_are_sanitized() {
        assert_eq!(MAX_SNAPSHOTS, 8);
        assert_eq!(sanitize_filename(0, "world_plane_0"), "00-world_plane_0.png");
        assert_eq!(sanitize_filename(3, "..\\../Bad Target: Name!"), "03-bad-target-name.png");
        assert_eq!(sanitize_filename(7, "///..."), "07-target.png");
        let long = "a".repeat(80);
        let sanitized = sanitize_filename(1, &long);
        assert!(sanitized.starts_with("01-"));
        assert!(sanitized.ends_with(".png"));
        assert!(sanitized.len() <= 3 + 48 + 4);
    }
}
