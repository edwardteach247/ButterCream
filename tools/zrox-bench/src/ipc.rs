// Z-ROX attribution (GPL-3.0-or-later, section 7(b)):
// Built on the Z-ROX SDK by KLVS and Z-ROX. See `NOTICE-ZROX.md`.

use core::sync::atomic::{AtomicU32, Ordering};

/// Fixed 64 KiB-aligned address mapped by ButterCreme's `bench_ipc::init`.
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
}

/// Returns a reference to the mapped [`BenchShare`] page if present and valid.
///
/// # Safety
/// Only called inside a ButterCreme process that mapped `ADDRESS` before
/// `spawn_main()` when `LARP_BENCH` is set.
pub fn share() -> Option<&'static BenchShare> {
    // SAFETY: ButterCreme commits `ADDRESS` before `spawn_main()` whenever
    // `zrox_bench.dll` is loaded. We verify magic and ABI version before use.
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
    // SAFETY: `zrox_bench` is the sole writer of `scene_id`, synchronized via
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
