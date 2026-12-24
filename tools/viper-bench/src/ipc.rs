// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Fixed 64 KiB-aligned address mapped by ButterCream's `bench_ipc::init`.
pub const ADDRESS: usize = 0x5A52_4F59_0000;
pub const MAGIC: u32 = 0x4243_424D;
pub const VERSION: u32 = 1;

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BenchPhase {
    Idle = 0,
    WaitingForWorld = 1,
    SetupEnv = 2,
    Teleporting = 3,
    StreamingBurst = 4,
    Settle = 5,
    SteadyHold = 6,
    CameraPan = 7,
    TourComplete = 8,
    Error = 9,
}

#[repr(C)]
pub struct BenchShare {
    pub magic: AtomicU32,
    pub version: AtomicU32,
    pub heartbeat: AtomicU32,
    pub phase_seq: AtomicU32,

    pub scene_index: AtomicU32,
    pub scene_count: AtomicU32,
    pub phase: AtomicU32,
    pub flags: AtomicU32,

    pub ped_count: AtomicU32,
    pub ped_cap: AtomicU32,
    pub veh_count: AtomicU32,
    pub veh_cap: AtomicU32,
    pub obj_count: AtomicU32,
    pub obj_cap: AtomicU32,
    pub clock_hm: AtomicU32,
    pub weather_hash: AtomicU32,
    pub pos_x_bits: AtomicU32,
    pub pos_y_bits: AtomicU32,
    pub pos_z_bits: AtomicU32,
    pub hook_mean_us: AtomicU32,
    pub hook_max_us: AtomicU32,

    pub host_cmd: AtomicU32,
    pub host_ready: AtomicU32,

    pub scene_id: [u8; 64],
    pub tour_path: [u8; 512],
    pub heading_bits: AtomicU32,
    pub pitch_bits: AtomicU32,
    pub _pad_glide: AtomicU32,
    pub cam_glide: BenchCamGlide,
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CamGlideMode {
    Off = 0,
    Glide = 1,
    StreetGlide = 2,
    Orbit = 3,
    Pan360 = 4,
    /// Zero-sway, ground-following high-speed highway glide (requires host capability bit `HOST_CAP_HIGHWAY_GLIDE`).
    HighwayGlide = 5,
    /// Zero-sway, constant-altitude high-speed highway glide (requires host capability bit `HOST_CAP_HIGHWAY_GLIDE`).
    HighwayGlideFlat = 6,
    /// Smooth sinusoidal yaw sweep around `heading_deg` (`delta[0]` = amplitude in degrees; requires `HOST_CAP_PAN`).
    Pan = 7,
}

/// Capability bit in `BenchCamGlide::host_active` advertising host support for
/// [`CamGlideMode::HighwayGlide`] on `camManager::PreUpdate`.
pub const HOST_CAP_HIGHWAY_GLIDE: u32 = 1 << 1;

/// Capability bit in `BenchCamGlide::host_active` advertising host support for
/// [`CamGlideMode::Pan`] on `camManager::PreUpdate`.
pub const HOST_CAP_PAN: u32 = 1 << 2;

#[repr(C)]
pub struct BenchCamGlide {
    pub host_active: AtomicU32,
    pub mode: AtomicU32,
    pub seq: AtomicU32,
    pub cam_handle: AtomicU32,
    pub start_us: AtomicU64,
    pub dur_us: AtomicU64,
    pub start_x_bits: AtomicU32,
    pub start_y_bits: AtomicU32,
    pub start_z_bits: AtomicU32,
    pub delta_x_bits: AtomicU32,
    pub delta_y_bits: AtomicU32,
    pub delta_z_bits: AtomicU32,
    pub cam_dz_bits: AtomicU32,
    pub heading_deg_bits: AtomicU32,
    pub pitch_deg_bits: AtomicU32,
    pub orbit_radius_bits: AtomicU32,
    pub ground_target_z_bits: AtomicU32,
    pub hook_calls: AtomicU32,
    pub glide_updates: AtomicU32,
    pub max_gap_us: AtomicU32,
}

pub struct CamGlideParams {
    pub mode: CamGlideMode,
    pub cam_handle: i32,
    pub start_us: u64,
    pub dur_us: u64,
    pub start: [f32; 3],
    pub delta: [f32; 3],
    pub cam_dz: f32,
    pub heading_deg: f32,
    pub pitch_deg: f32,
    pub orbit_radius: f32,
}

const _: () = {
    assert!(core::mem::size_of::<BenchCamGlide>() == 88);
    assert!(core::mem::size_of::<BenchShare>() == 768);
};

pub fn publish_cam_glide(share: &BenchShare, p: &CamGlideParams) {
    let g = &share.cam_glide;
    let prev = g.seq.load(Ordering::Relaxed);
    let odd = if prev & 1 == 1 { prev.wrapping_add(2) } else { prev.wrapping_add(1) };
    let odd = if odd == 0 { 1 } else { odd };
    g.seq.store(odd, Ordering::Release);
    core::sync::atomic::fence(Ordering::Release);
    g.mode.store(p.mode as u32, Ordering::Relaxed);
    g.cam_handle.store(p.cam_handle as u32, Ordering::Relaxed);
    g.start_us.store(p.start_us, Ordering::Relaxed);
    g.dur_us.store(p.dur_us, Ordering::Relaxed);
    g.start_x_bits.store(p.start[0].to_bits(), Ordering::Relaxed);
    g.start_y_bits.store(p.start[1].to_bits(), Ordering::Relaxed);
    g.start_z_bits.store(p.start[2].to_bits(), Ordering::Relaxed);
    g.delta_x_bits.store(p.delta[0].to_bits(), Ordering::Relaxed);
    g.delta_y_bits.store(p.delta[1].to_bits(), Ordering::Relaxed);
    g.delta_z_bits.store(p.delta[2].to_bits(), Ordering::Relaxed);
    g.cam_dz_bits.store(p.cam_dz.to_bits(), Ordering::Relaxed);
    g.heading_deg_bits.store(p.heading_deg.to_bits(), Ordering::Relaxed);
    g.pitch_deg_bits.store(p.pitch_deg.to_bits(), Ordering::Relaxed);
    g.orbit_radius_bits.store(p.orbit_radius.to_bits(), Ordering::Relaxed);
    g.ground_target_z_bits.store(p.start[2].to_bits(), Ordering::Relaxed);
    g.glide_updates.store(0, Ordering::Relaxed);
    g.max_gap_us.store(0, Ordering::Relaxed);
    g.seq.store(odd.wrapping_add(1), Ordering::Release);
}

/// Disables per-frame host camera glide and returns `(updates, max_gap_us, hook_calls)`.
pub fn clear_cam_glide(share: &BenchShare) -> (u32, u32, u32) {
    let g = &share.cam_glide;
    let updates = g.glide_updates.load(Ordering::Relaxed);
    let max_gap_us = g.max_gap_us.load(Ordering::Relaxed);
    let hook_calls = g.hook_calls.load(Ordering::Relaxed);
    if g.mode.load(Ordering::Relaxed) != CamGlideMode::Off as u32 {
        let prev = g.seq.load(Ordering::Relaxed);
        let odd = if prev & 1 == 1 { prev.wrapping_add(2) } else { prev.wrapping_add(1) };
        let odd = if odd == 0 { 1 } else { odd };
        g.seq.store(odd, Ordering::Release);
        core::sync::atomic::fence(Ordering::Release);
        g.mode.store(CamGlideMode::Off as u32, Ordering::Relaxed);
        g.seq.store(odd.wrapping_add(1), Ordering::Release);
    }
    (updates, max_gap_us, hook_calls)
}

/// Returns a reference to the mapped [`BenchShare`] page if present and valid.
///
/// # Safety
/// Only called inside a ButterCream process that mapped `ADDRESS` before
/// `spawn_main()` when `LARP_BENCH` is set.
pub fn share() -> Option<&'static BenchShare> {
    // SAFETY: ButterCream commits `ADDRESS` before `spawn_main()` whenever
    // `viper_bench.dll` is loaded. We verify magic and ABI version before use.
    let s = unsafe { &*(ADDRESS as *const BenchShare) };
    if s.magic.load(Ordering::Acquire) == MAGIC && s.version.load(Ordering::Relaxed) == VERSION {
        Some(s)
    } else {
        None
    }
}

pub fn read_c_str(buf: &[u8]) -> &str {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    core::str::from_utf8(&buf[..n]).unwrap_or("")
}

pub fn write_scene_id(share: &BenchShare, id: &str) {
    // SAFETY: `viper_bench` is the sole writer of `scene_id`, synchronized via
    // `phase_seq.fetch_add(1, Ordering::Release)` before host reads it.
    let ptr = share.scene_id.as_ptr() as *mut u8;
    let bytes = id.as_bytes();
    let n = bytes.len().min(63);
    unsafe {
        core::ptr::write_bytes(ptr, 0, 64);
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, n);
    }
}

pub fn publish_phase(
    share: &BenchShare,
    scene_index: u32,
    scene_count: u32,
    scene_id: &str,
    phase: BenchPhase,
    flags: u32,
) {
    write_scene_id(share, scene_id);
    share.scene_index.store(scene_index, Ordering::Relaxed);
    share.scene_count.store(scene_count, Ordering::Relaxed);
    share.phase.store(phase as u32, Ordering::Relaxed);
    share.flags.store(flags, Ordering::Relaxed);
    share.phase_seq.fetch_add(1, Ordering::Release);
}
