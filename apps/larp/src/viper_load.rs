// Attribution (GPL-3.0-or-later, section 7(b)):
// Uses `viper-link` built on VIper Framework (`viper-community/viper` v0.3.12).
// In-process section linker and PE parser derived from Z-ROX (`zrox-patch`) by
// KLVS and Z-ROX. See `CREDITS.md` and `NOTICE-ZROX.md`.

//! Pure-Rust in-process `.viper` loader for deterministic benchmark tours
//! (`LARP_BENCH=<tour>`).
//!
//! When `LARP_BENCH` is unset, [`requested()`] returns `false` and **zero**
//! allocations, VA probes, or code patches occur. Player trainers and mods load
//! separately through **VIper Framework** (`viper_asi.dll` via ButterCream
//! Launcher Tab 4).

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use larp_hle::bench_ipc::{BenchShare, CamGlideMode};
use larp_loader::LoadedImage;
use viper_link::{
    ModInput,
    layout::game::{SET_CAM_COORD, SET_CAM_ROT, SUPPORTED},
};

/// Verified build 1.0.2.1 call site invoking `camManager::PreUpdate` (`0x0073_7740`)
/// once per game frame before every camera director updates.
const CAM_PRE_UPDATE_CALL_RVA: usize = 0x0073_7734;
const CAM_PRE_UPDATE_TARGET_RVA: usize = 0x0073_7740;
const CAM_ROT_ORDER: u32 = 2;

static CAM_GLIDE_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static CAM_GLIDE_STATE: Mutex<CamGlideRuntime> = Mutex::new(CamGlideRuntime::new());

struct CamGlideRuntime {
    last_seq: u32,
    last_us: u64,
    ground_z: f32,
}

impl CamGlideRuntime {
    const fn new() -> Self {
        Self { last_seq: 0, last_us: 0, ground_z: 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct CamGlideSnap {
    seq: u32,
    mode: CamGlideMode,
    cam_handle: i32,
    start_us: u64,
    dur_us: u64,
    start: [f32; 3],
    delta: [f32; 3],
    cam_dz: f32,
    heading_deg: f32,
    pitch_deg: f32,
    orbit_radius: f32,
}

#[repr(C)]
struct ScriptCmdCtx {
    args: *mut u64,
    result: *mut u64,
    arg_count: u32,
    result_count: u32,
}

#[inline]
fn wrap_rad(rad: f64) -> f64 {
    let mut r = rad % std::f64::consts::TAU;
    if r <= -std::f64::consts::PI {
        r += std::f64::consts::TAU;
    } else if r > std::f64::consts::PI {
        r -= std::f64::consts::TAU;
    }
    r
}

#[inline]
fn deg_to_rad_wrapped(deg: f64) -> f64 {
    wrap_rad(deg * (std::f64::consts::PI / 180.0))
}

#[inline]
fn look_rotation(from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let flat = (dx * dx + dy * dy).sqrt();
    let yaw = if flat > 1e-6 { wrap_rad((-dx).atan2(dy)) } else { 0.0 };
    [dz.atan2(flat), 0.0, yaw]
}

fn eval_cam_glide(snap: &CamGlideSnap, now_us: u64, ground_z: f32) -> (Option<[f32; 3]>, [f32; 3]) {
    let dur = snap.dur_us.max(1) as f64;
    let elapsed = now_us.saturating_sub(snap.start_us) as f64;
    let frac = (elapsed / dur).clamp(0.0, 1.0);
    let [sx, sy, sz] = [snap.start[0] as f64, snap.start[1] as f64, snap.start[2] as f64];
    let [dx, dy, dz] = [snap.delta[0] as f64, snap.delta[1] as f64, snap.delta[2] as f64];
    let cam_dz = snap.cam_dz as f64;

    match snap.mode {
        CamGlideMode::Glide => {
            let bx = sx + dx * frac;
            let by = sy + dy * frac;
            let bz = sz + cam_dz;
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
            let fwd_scale = 60.0 / len;
            let look_drop = if cam_dz >= 10.0 {
                (cam_dz * 0.55).max(7.5)
            } else {
                (cam_dz * 0.30).clamp(0.5, 3.0)
            };
            let aim = [bx + dx * fwd_scale, by + dy * fwd_scale, bz + dz * fwd_scale - look_drop];
            let mut rot = look_rotation([bx, by, bz], aim);
            let sway = (frac * std::f64::consts::TAU).sin() * 0.25;
            rot[2] = wrap_rad(rot[2] + sway);
            (Some([bx as f32, by as f32, bz as f32]), [rot[0] as f32, 0.0, rot[2] as f32])
        }
        CamGlideMode::StreetGlide => {
            let bx = sx + dx * frac;
            let by = sy + dy * frac;
            let bz = ground_z as f64 + cam_dz;
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
            let look_drop = (cam_dz * 0.25).clamp(0.4, 2.2);
            let aim = [bx + (dx / len) * 75.0, by + (dy / len) * 75.0, bz - look_drop];
            let mut rot = look_rotation([bx, by, bz], aim);
            let sway = (frac * std::f64::consts::TAU * 2.0).sin() * 0.14;
            rot[2] = wrap_rad(rot[2] + sway);
            (Some([bx as f32, by as f32, bz as f32]), [rot[0] as f32, 0.0, rot[2] as f32])
        }
        CamGlideMode::HighwayGlide | CamGlideMode::HighwayGlideFlat => {
            let bx = sx + dx * frac;
            let by = sy + dy * frac;
            let bz = if snap.mode == CamGlideMode::HighwayGlide {
                ground_z as f64 + cam_dz
            } else {
                sz + cam_dz
            };
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
            let look_drop = (cam_dz * 0.22).clamp(0.4, 2.2);
            let aim = [
                bx + (dx / len) * 90.0,
                by + (dy / len) * 90.0,
                bz + (dz / len) * 90.0 - look_drop,
            ];
            let mut rot = look_rotation([bx, by, bz], aim);
            if snap.pitch_deg.abs() >= 0.05 {
                rot[0] = deg_to_rad_wrapped(snap.pitch_deg as f64);
            }
            (Some([bx as f32, by as f32, bz as f32]), [rot[0] as f32, 0.0, rot[2] as f32])
        }
        CamGlideMode::Orbit => {
            let angle = deg_to_rad_wrapped(snap.heading_deg as f64) + std::f64::consts::PI + frac * std::f64::consts::TAU;
            let r = snap.orbit_radius as f64;
            let cx = sx + (-angle.sin()) * r;
            let cy = sy + angle.cos() * r;
            let cz = sz + cam_dz;
            let rot = look_rotation([cx, cy, cz], [sx, sy, sz + 1.5]);
            (Some([cx as f32, cy as f32, cz as f32]), [rot[0] as f32, 0.0, rot[2] as f32])
        }
        CamGlideMode::Pan => {
            let yaw = deg_to_rad_wrapped(snap.heading_deg as f64 + dx * (frac * std::f64::consts::TAU).sin());
            let pitch = deg_to_rad_wrapped(snap.pitch_deg as f64);
            (None, [pitch as f32, 0.0, yaw as f32])
        }
        CamGlideMode::Pan360 => {
            let yaw = deg_to_rad_wrapped(snap.heading_deg as f64 + frac * 360.0);
            let pitch = deg_to_rad_wrapped(snap.pitch_deg as f64);
            (None, [pitch as f32, 0.0, yaw as f32])
        }
        CamGlideMode::Off => (None, [0.0; 3]),
    }
}

fn read_cam_glide_snapshot(share: &BenchShare) -> Option<CamGlideSnap> {
    let g = &share.cam_glide;
    let seq1 = g.seq.load(Ordering::Acquire);
    if seq1 == 0 || (seq1 & 1) != 0 {
        return None;
    }
    let mode = CamGlideMode::from_u32(g.mode.load(Ordering::Relaxed));
    if mode == CamGlideMode::Off {
        return None;
    }
    let snap = CamGlideSnap {
        seq: seq1,
        mode,
        cam_handle: g.cam_handle.load(Ordering::Relaxed) as i32,
        start_us: g.start_us.load(Ordering::Relaxed),
        dur_us: g.dur_us.load(Ordering::Relaxed),
        start: [
            f32::from_bits(g.start_x_bits.load(Ordering::Relaxed)),
            f32::from_bits(g.start_y_bits.load(Ordering::Relaxed)),
            f32::from_bits(g.start_z_bits.load(Ordering::Relaxed)),
        ],
        delta: [
            f32::from_bits(g.delta_x_bits.load(Ordering::Relaxed)),
            f32::from_bits(g.delta_y_bits.load(Ordering::Relaxed)),
            f32::from_bits(g.delta_z_bits.load(Ordering::Relaxed)),
        ],
        cam_dz: f32::from_bits(g.cam_dz_bits.load(Ordering::Relaxed)),
        heading_deg: f32::from_bits(g.heading_deg_bits.load(Ordering::Relaxed)),
        pitch_deg: f32::from_bits(g.pitch_deg_bits.load(Ordering::Relaxed)),
        orbit_radius: f32::from_bits(g.orbit_radius_bits.load(Ordering::Relaxed)),
    };
    std::sync::atomic::fence(Ordering::Acquire);
    let seq2 = g.seq.load(Ordering::Relaxed);
    if seq1 != seq2 {
        return None;
    }
    Some(snap)
}

#[inline]
fn vec3_slots(v: [f32; 3]) -> [u64; 2] {
    [
        u64::from(v[0].to_bits()) | (u64::from(v[1].to_bits()) << 32),
        u64::from(v[2].to_bits()),
    ]
}

unsafe fn invoke_cmd(handler: usize, args: &mut [u64], arg_count: u32, result_count: u32) {
    let mut result = [0u64; 8];
    let mut ctx = ScriptCmdCtx {
        args: args.as_mut_ptr(),
        result: result.as_mut_ptr(),
        arg_count,
        result_count,
    };
    // SAFETY: `handler` is verified build-1.0.2.1 `SET_CAM_COORD` or `SET_CAM_ROT`.
    let f: extern "C" fn(*mut ScriptCmdCtx) = unsafe { std::mem::transmute(handler) };
    f(&mut ctx);
}

unsafe extern "C" fn cam_glide_pre_update(_regs: *mut larp_loader::callhook::Regs) {
    let base = CAM_GLIDE_IMAGE_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    // SAFETY: `BenchShare` is permanently mapped when `LARP_BENCH` installs this hook.
    let share = unsafe { &*(larp_hle::bench_ipc::ADDRESS as *const BenchShare) };
    share.cam_glide.hook_calls.fetch_add(1, Ordering::Relaxed);
    let Some(snap) = read_cam_glide_snapshot(share) else {
        return;
    };
    if snap.cam_handle < 0 {
        return;
    }
    let now_us = larp_core::flight::qpc_to_us(
        larp_core::flight::qpc_now(),
        larp_core::flight::qpc_freq(),
    );
    let target_z = f32::from_bits(share.cam_glide.ground_target_z_bits.load(Ordering::Acquire));
    let (ground_z, gap_us) = {
        let mut st = CAM_GLIDE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let gap = if st.last_seq != snap.seq {
            st.last_seq = snap.seq;
            st.last_us = now_us;
            st.ground_z = snap.start[2];
            None
        } else {
            let dt_us = now_us.saturating_sub(st.last_us);
            st.last_us = now_us;
            if matches!(snap.mode, CamGlideMode::StreetGlide | CamGlideMode::HighwayGlide)
                && target_z.is_finite()
            {
                let dt_s = (dt_us as f64 * 1e-6).clamp(0.0, 1.0);
                let tau = if snap.mode == CamGlideMode::HighwayGlide { 0.25 } else { 0.40 };
                let alpha = (1.0 - (-dt_s / tau).exp()) as f32;
                st.ground_z += (target_z - st.ground_z) * alpha;
            }
            Some(dt_us.min(u64::from(u32::MAX)) as u32)
        };
        (st.ground_z, gap)
    };
    if let Some(gap) = gap_us {
        share.cam_glide.max_gap_us.fetch_max(gap, Ordering::Relaxed);
    }
    share.cam_glide.glide_updates.fetch_add(1, Ordering::Relaxed);

    let (pos_opt, rot) = eval_cam_glide(&snap, now_us, ground_z);
    if matches!(snap.mode, CamGlideMode::HighwayGlide | CamGlideMode::HighwayGlideFlat)
        && let Some(pos) = pos_opt
        && pos.iter().all(|v| v.is_finite())
    {
        let ddx = pos[0] - snap.start[0];
        let ddy = pos[1] - snap.start[1];
        larp_hle::bench_ipc::maybe_highway_checkpoint(snap.seq, (ddx * ddx + ddy * ddy).sqrt());
    }
    let h = u64::from(snap.cam_handle as u32);
    if let Some(pos) = pos_opt
        && pos.iter().all(|v| v.is_finite())
    {
        let p = vec3_slots(pos);
        let mut args = [h, p[0], p[1], 0];
        // SAFETY: `SET_CAM_COORD(i32 cam, Vec3 pos, bool)` takes 4 slots, 0 results.
        unsafe { invoke_cmd(base + SET_CAM_COORD.handler.rva as usize, &mut args, 4, 0) };
    }
    if rot.iter().all(|v| v.is_finite()) {
        let r = vec3_slots(rot);
        let mut args = [h, r[0], r[1], u64::from(CAM_ROT_ORDER), 0];
        // SAFETY: `SET_CAM_ROT(i32 cam, Vec3 rot, i32 order, bool)` takes 5 slots, 1 result.
        unsafe { invoke_cmd(base + SET_CAM_ROT.handler.rva as usize, &mut args, 5, 1) };
    }
}

#[cfg(windows)]
fn install_cam_glide_hook(base: usize) {
    let coord_va = base + SET_CAM_COORD.handler.rva as usize;
    let rot_va = base + SET_CAM_ROT.handler.rva as usize;
    // SAFETY: mapped game image verified against `SUPPORTED` before this call.
    let (coord_ok, rot_ok) = unsafe {
        let c = std::slice::from_raw_parts(coord_va as *const u8, SET_CAM_COORD.handler.bytes.len());
        let r = std::slice::from_raw_parts(rot_va as *const u8, SET_CAM_ROT.handler.bytes.len());
        (c == SET_CAM_COORD.handler.bytes, r == SET_CAM_ROT.handler.bytes)
    };
    if !coord_ok || !rot_ok {
        tracing::warn!(coord_ok, rot_ok, "viper_load: SET_CAM_* prologue mismatch; keeping worker-thread glide fallback");
        return;
    }
    CAM_GLIDE_IMAGE_BASE.store(base, Ordering::Release);
    // SAFETY: mapped title code before title threads run; `redirect_call` checks exact target bytes.
    match unsafe {
        larp_loader::callhook::redirect_call(
            base + CAM_PRE_UPDATE_CALL_RVA,
            base + CAM_PRE_UPDATE_TARGET_RVA,
            cam_glide_pre_update,
        )
    } {
        Ok(()) => {
            // SAFETY: `BenchShare` is mapped in `Mode::Bench` before `install_cam_glide_hook`.
            let share = unsafe { &*(larp_hle::bench_ipc::ADDRESS as *const BenchShare) };
            share.cam_glide.host_active.store(
                1 | larp_hle::bench_ipc::HOST_CAP_HIGHWAY_GLIDE | larp_hle::bench_ipc::HOST_CAP_PAN,
                Ordering::Release,
            );
            tracing::info!(
                site = format_args!("{:#x}", CAM_PRE_UPDATE_CALL_RVA),
                "viper_load: per-frame camera glide hook installed (1:1 frame-locked)"
            );
        }
        Err(e) => {
            CAM_GLIDE_IMAGE_BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "viper_load: per-frame camera glide hook skipped; keeping fallback");
        }
    }
}

#[cfg(not(windows))]
fn install_cam_glide_hook(_base: usize) {}

/// Lightweight embedded `viper.toml` for `viper_bench.dll`: no interactive hotkeys.
const BENCH_CONFIG: &str = r#"[viper]
log_file = true
model_wait_ms = 5000
"#;

#[derive(Clone, Debug)]
pub enum Mode {
    Off,
    Bench {
        tour_path: PathBuf,
        dll_path: PathBuf,
        phases_out: PathBuf,
        auto_exit: bool,
    },
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("0") && !s.eq_ignore_ascii_case("off") && !s.eq_ignore_ascii_case("false"))
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn find_dll(env_override: Option<String>, candidates: &[PathBuf]) -> Result<PathBuf> {
    if let Some(p) = env_override {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Ok(path);
        }
        bail!("VIper benchmark DLL override not found: {}", path.display());
    }
    for c in candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
    bail!("could not locate required VIper benchmark DLL (checked: {})", tried.join(", "))
}

/// Fast check whether the in-process benchmark director (`LARP_BENCH`) was requested.
/// Remains active even when `LARP_NO_MODS=1` so automated benchmarks run cleanly.
pub fn requested() -> bool {
    non_empty_env("LARP_BENCH").is_some()
}

pub fn detect_mode() -> Result<Mode> {
    if let Some(bench_arg) = non_empty_env("LARP_BENCH") {
        let dir = exe_dir();
        let tour_path = resolve_tour_path(&bench_arg, &dir)?;
        let dll_candidates = [
            dir.join("viper").join("viper_bench.dll"),
            PathBuf::from("tools/viper-bench/target/x86_64-pc-windows-msvc/release/viper_bench.dll"),
            PathBuf::from("viper/viper_bench.dll"),
        ];
        let dll_path = find_dll(non_empty_env("LARP_BENCH_DLL"), &dll_candidates)?;
        let phases_out = if let Some(p) = non_empty_env("LARP_BENCH_PHASES_OUT") {
            PathBuf::from(p)
        } else if let Some(csv) = std::env::var_os("LARP_FRAME_TIMES_FILE").filter(|v| !v.is_empty()) {
            PathBuf::from(csv).with_file_name("phases.json")
        } else {
            dir.join("phases.json")
        };
        let auto_exit = non_empty_env("LARP_BENCH_AUTO_EXIT").is_some();
        return Ok(Mode::Bench { tour_path, dll_path, phases_out, auto_exit });
    }
    Ok(Mode::Off)
}

fn resolve_tour_path(spec: &str, exe_dir: &Path) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Ok(std::fs::canonicalize(&direct).unwrap_or(direct));
    }
    let named = if spec.ends_with(".txt") { spec.to_owned() } else { format!("{spec}.txt") };
    let candidates = [
        PathBuf::from("scripts/bench/tours").join(&named),
        exe_dir.join("tours").join(&named),
        exe_dir.join("../../scripts/bench/tours").join(&named),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(std::fs::canonicalize(c).unwrap_or_else(|_| c.clone()));
        }
    }
    bail!("LARP_BENCH tour file not found: '{spec}' (also checked scripts/bench/tours/{named})")
}

/// Reserved +2 GiB RWX VA range right after the mapped game image so later DLL
/// loads / heaps cannot crowd out `.viper` placement before `spawn_main()`.
pub struct Reservation {
    pub base: usize,
    pub section_rva: u32,
    pub size: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.base != 0 {
            #[cfg(windows)]
            // SAFETY: releasing an unused reservation created by `reserve_near`.
            unsafe {
                windows_sys::Win32::System::Memory::VirtualFree(
                    self.base as *mut c_void,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
        }
    }
}

/// Reserves `reserve_bytes` of free VA within +2 GiB above `image_base + size_of_image`
/// immediately after `larp_loader::load()` so rel32 jumps from `0x01BA_E8B0` always reach.
#[cfg(windows)]
pub fn reserve_near(image_base: usize, size_of_image: u32, reserve_bytes: usize) -> Option<Reservation> {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        VirtualQuery,
    };
    const GRAIN: usize = 0x1_0000;
    const REACH: usize = 0x7FC0_0000;
    let size = reserve_bytes.max(0x40_0000).next_multiple_of(GRAIN);
    let mut at = (image_base + size_of_image as usize).next_multiple_of(GRAIN);
    let limit = image_base.saturating_add(REACH);
    while at.saturating_add(size) < limit {
        // SAFETY: querying our own process VA space.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 {
            break;
        }
        let end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if mbi.State == MEM_FREE && end >= at.saturating_add(size) {
            // SAFETY: reserving free region at 64 KiB-aligned `at`.
            let got = unsafe { VirtualAlloc(at as *const c_void, size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) };
            if got as usize == at {
                let section_rva = (at - image_base) as u32;
                return Some(Reservation { base: at, section_rva, size });
            }
        }
        at = end.next_multiple_of(GRAIN);
    }
    None
}

#[cfg(not(windows))]
pub fn reserve_near(_image_base: usize, _size_of_image: u32, _reserve_bytes: usize) -> Option<Reservation> {
    None
}

/// Links, rebases, maps, and activates `viper_bench.dll` in-process right
/// before `spawn_main()`. Zero-cost no-op when [`Mode::Off`].
pub fn install(
    image: &LoadedImage,
    original_exe: &[u8],
    reservation: Option<Reservation>,
) -> Result<()> {
    let Mode::Bench { tour_path, dll_path, phases_out, auto_exit } = detect_mode()? else {
        return Ok(());
    };
    larp_hle::bench_ipc::set_profile_trigger(larp_hle::profile::key);
    larp_hle::bench_ipc::init(tour_path.as_path(), phases_out, auto_exit)
        .map_err(anyhow::Error::msg)?;
    println!(
        "viper          BENCHMARK DIRECTOR LOADED (VIper SDK v0.3.12; credit: KLVS and Z-ROX) — tour: {}",
        tour_path.display()
    );

    let dll_bytes = std::fs::read(&dll_path)
        .with_context(|| format!("reading VIper benchmark DLL {}", dll_path.display()))?;
    let mod_input = ModInput {
        name: "viper_bench".to_owned(),
        dll: &dll_bytes,
        config: BENCH_CONFIG.to_owned(),
    };
    let needed = viper_link::estimate_section_size(std::slice::from_ref(&mod_input))
        .map_err(anyhow::Error::msg)?;

    let mut res = match reservation {
        Some(r) if r.size >= needed => r,
        _ => reserve_near(image.base(), image.info().size_of_image, needed)
            .ok_or_else(|| anyhow::anyhow!("viper_load: no free VA within +2 GiB of game image ({needed} bytes needed)"))?,
    };

    let mut linked = viper_link::link_section(
        original_exe,
        std::slice::from_ref(&mod_input),
        &SUPPORTED,
        res.section_rva,
    )
    .map_err(|e| anyhow::anyhow!("viper_link refused image/mod: {e}"))?;

    if linked.section.len() > res.size {
        bail!(
            "viper_load: linked section ({} bytes) exceeded reserved VA ({} bytes)",
            linked.section.len(),
            res.size
        );
    }
    linked.rebase_to(image.base() as u64).map_err(anyhow::Error::msg)?;

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // SAFETY: committing inside our own reserved VA range `res.base..res.base + res.size`.
        let committed = unsafe {
            VirtualAlloc(
                res.base as *const c_void,
                linked.section.len(),
                MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if committed as usize != res.base {
            bail!("viper_load: VirtualAlloc(MEM_COMMIT) at {:#x} failed", res.base);
        }
        // SAFETY: committed RWX memory of `linked.section.len()` bytes; no title thread runs yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                linked.section.as_ptr(),
                res.base as *mut u8,
                linked.section.len(),
            );
            FlushInstructionCache(GetCurrentProcess(), res.base as *const c_void, linked.section.len());
        }
    }

    // Disarm Drop on Reservation now that `.viper` is permanently live for the process.
    let section_va = res.base;
    res.base = 0;

    // Verify the live bytes at `hook_site` match `hook_old` before patching.
    let hook_va = image.base() + linked.hook_site as usize;
    // SAFETY: `hook_site` is inside the mapped game image and verified by `viper_link::check_game`.
    let live_bytes = unsafe { std::slice::from_raw_parts(hook_va as *const u8, linked.hook_old.len()) };
    if live_bytes != linked.hook_old.as_slice() {
        bail!(
            "viper_load: live bytes at hook site {:#x} changed before VIper bench patch (expected {:02x?}, found {:02x?})",
            linked.hook_site,
            linked.hook_old,
            live_bytes
        );
    }

    // SAFETY: no title threads running yet; `hook_site` is verified and trampoline is committed.
    unsafe {
        larp_loader::patch(hook_va, &linked.hook_old, &linked.hook_new)
            .map_err(|e| anyhow::anyhow!("viper_load: failed to patch hook at {hook_va:#x}: {e}"))?;
    }

    larp_loader::set_bench_mode("bench");
    install_cam_glide_hook(image.base());
    tracing::info!(
        dll = %dll_path.display(),
        section_va = format_args!("{section_va:#x}"),
        section_bytes = linked.section.len(),
        relocs = linked.new_relocs.len(),
        imports = linked.imports_resolved,
        hook_site = format_args!("{:#x}", linked.hook_site),
        hook_entry = format_args!("{:#x}", linked.hook_entry),
        "viper_load: in-process .viper bench section linked and hooked"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CamGlideMode, CamGlideSnap, eval_cam_glide};

    #[test]
    fn eval_cam_glide_interpolates_smoothly_across_modes() {
        let mut snap = CamGlideSnap {
            seq: 2,
            mode: CamGlideMode::Glide,
            cam_handle: 7,
            start_us: 1_000_000,
            dur_us: 10_000_000,
            start: [0.0, 0.0, 10.0],
            delta: [100.0, 0.0, 0.0],
            cam_dz: 16.0,
            heading_deg: 0.0,
            pitch_deg: -5.0,
            orbit_radius: 20.0,
        };
        let (p0, _) = eval_cam_glide(&snap, 1_000_000, 10.0);
        let (p50, _) = eval_cam_glide(&snap, 6_000_000, 10.0);
        let (p100, _) = eval_cam_glide(&snap, 15_000_000, 10.0);
        assert_eq!(p0, Some([0.0, 0.0, 26.0]));
        assert!((p50.unwrap()[0] - 50.0).abs() < 1e-3);
        assert_eq!(p100, Some([100.0, 0.0, 26.0]));

        snap.mode = CamGlideMode::StreetGlide;
        let (ps, _) = eval_cam_glide(&snap, 3_500_000, 4.5);
        assert!((ps.unwrap()[0] - 25.0).abs() < 1e-3);
        assert!((ps.unwrap()[2] - 20.5).abs() < 1e-3);

        snap.mode = CamGlideMode::Orbit;
        let (po0, _) = eval_cam_glide(&snap, 1_000_000, 10.0);
        let (po50, _) = eval_cam_glide(&snap, 6_000_000, 10.0);
        assert!((po0.unwrap()[1] - (-20.0)).abs() < 1e-3);
        assert!((po50.unwrap()[1] - 20.0).abs() < 1e-3);

        snap.mode = CamGlideMode::Pan360;
        let (pp, r25) = eval_cam_glide(&snap, 3_500_000, 10.0);
        assert_eq!(pp, None);
        assert!((r25[2] - std::f32::consts::FRAC_PI_2).abs() < 1e-4);

        // HighwayGlide: zero yaw sway, tracks ground_z + cam_dz.
        snap.mode = CamGlideMode::HighwayGlide;
        snap.pitch_deg = 0.0;
        let (ph0, rh0) = eval_cam_glide(&snap, 1_000_000, 4.5);
        let (ph50, rh50) = eval_cam_glide(&snap, 6_000_000, 7.5);
        assert_eq!(ph0, Some([0.0, 0.0, 20.5]));
        assert!((ph50.unwrap()[0] - 50.0).abs() < 1e-3);
        assert!((ph50.unwrap()[2] - 23.5).abs() < 1e-3);
        assert!((rh0[2] - (-std::f32::consts::FRAC_PI_2)).abs() < 1e-4);
        assert!((rh50[2] - (-std::f32::consts::FRAC_PI_2)).abs() < 1e-4);

        // HighwayGlideFlat: ignores ground_z, holds start.z + cam_dz, honors explicit pitch.
        snap.mode = CamGlideMode::HighwayGlideFlat;
        snap.pitch_deg = -10.0;
        let (pf50, rf50) = eval_cam_glide(&snap, 6_000_000, 99.0);
        assert!((pf50.unwrap()[2] - 26.0).abs() < 1e-3);
        assert!((rf50[0] - (-10.0f32).to_radians()).abs() < 1e-4);
        assert!((rf50[2] - (-std::f32::consts::FRAC_PI_2)).abs() < 1e-4);

        // Pan: smooth sinusoidal yaw sweep around heading_deg (+/- delta[0] degrees).
        snap.mode = CamGlideMode::Pan;
        snap.heading_deg = 274.0;
        snap.pitch_deg = 10.0;
        snap.delta = [5.0, 0.0, 0.0];
        let (pn0, rn0) = eval_cam_glide(&snap, 1_000_000, 10.0);
        let (pn25, rn25) = eval_cam_glide(&snap, 3_500_000, 10.0);
        let (pn50, rn50) = eval_cam_glide(&snap, 6_000_000, 10.0);
        let (pn75, rn75) = eval_cam_glide(&snap, 8_500_000, 10.0);
        let (pn100, rn100) = eval_cam_glide(&snap, 11_000_000, 10.0);
        assert_eq!(pn0, None);
        assert_eq!(pn25, None);
        assert_eq!(pn50, None);
        assert_eq!(pn75, None);
        assert_eq!(pn100, None);
        assert!((rn0[0] - 10.0f32.to_radians()).abs() < 1e-4);
        assert!((rn0[2] - (-86.0f32).to_radians()).abs() < 1e-4);
        assert!((rn25[2] - (-81.0f32).to_radians()).abs() < 1e-4);
        assert!((rn50[2] - (-86.0f32).to_radians()).abs() < 1e-4);
        assert!((rn75[2] - (-91.0f32).to_radians()).abs() < 1e-4);
        assert!((rn100[2] - (-86.0f32).to_radians()).abs() < 1e-4);
    }
}
