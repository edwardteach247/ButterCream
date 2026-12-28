//! Slimmed `LARP_RECORD_SIDE` P-core reservation & priority separation on
//! hybrid / high-core CPUs (`LARP_RECORD_SIDE=0` disables; auto-active when
//! `LARP_CORES=fast` binds `>= 12` fast logical CPUs).
//!
//! Classifies title threads (`Render`, `Recorder`, `Submit`, `Pool0..Pool3`,
//! `PoolLow`) and layer frame threads (`Relay`, `Lander`, `Helper`) at creation:
//! - Reserves the top `LARP_RECORD_SIDE_RESERVE` (10..=14; default 12 on hybrid
//!   CPUs with `>= 16` fast logical CPUs and `e_mask != 0`, else 10) fast logical
//!   CPUs for `Render`, `Recorder`, `Submit`, `Relay`, and `Lander`.
//! - Places title job pools (`Pool0`, `Pool1`) and layer helpers on the
//!   remaining fast logical CPUs, and `Pool3`/`PoolLow` on remaining fast +
//!   slow (E-core) CPUs.
//! - Zero background polling threads, zero A/B cycling overhead, zero handle
//!   leaks.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    ReserveOnly,
    Full,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_RECORD_SIDE").ok().as_deref().map(str::trim) {
        Some("0" | "off" | "false") => Mode::Off,
        Some("1" | "on" | "full") => Mode::Full,
        Some("reserve") => Mode::ReserveOnly,
        None | Some("") => {
            // Auto-enable P-core reservation when hybrid/multi-CCD fast mask has >= 12 logical CPUs.
            if split().is_ok() {
                Mode::ReserveOnly
            } else {
                Mode::Off
            }
        }
        Some(other) => {
            tracing::warn!("record side: unknown LARP_RECORD_SIDE={other}; using auto");
            if split().is_ok() { Mode::ReserveOnly } else { Mode::Off }
        }
    })
}

pub(super) fn on() -> bool {
    mode() != Mode::Off
}

fn default_reserve_count(fast_count: u32, has_slow: bool) -> u32 {
    // On hybrid 8P+8E (`>= 16` fast logical CPUs + non-empty E-core mask), widen
    // the reservation from 10 (5P) to 12 (6P) so Render+Recorders+p78+Submit+Relay+Lander
    // do not cram onto 5 physical P-cores while still leaving 2 physical P-cores in `rest`.
    if has_slow && fast_count >= 16 {
        12
    } else {
        10
    }
}

fn parse_reserve_override(raw: Option<&str>) -> Option<u32> {
    match raw.map(str::trim) {
        None | Some("") => None,
        Some(text) => match text.parse::<u32>() {
            Ok(n) if (10..=14).contains(&n) => Some(n),
            _ => None,
        },
    }
}

fn reserve_override() -> Option<u32> {
    static N: OnceLock<Option<u32>> = OnceLock::new();
    *N.get_or_init(|| parse_reserve_override(std::env::var("LARP_RECORD_SIDE_RESERVE").ok().as_deref()))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Sets {
    record: u64,
    rest: u64,
    rest_slow: u64,
}

fn resolve_split(
    bound: Option<u64>,
    slow: Option<u64>,
    reserve_override: Option<u32>,
) -> Result<Sets, &'static str> {
    let Some(fast) = bound else {
        return Err("nothing is bound (uniform CPU or LARP_CORES != fast)");
    };
    let slow_mask = slow.unwrap_or(0);
    let fast_count = fast.count_ones();
    let n = reserve_override.unwrap_or_else(|| default_reserve_count(fast_count, slow_mask != 0));
    if fast_count < n + 2 {
        return Err("fewer fast logical CPUs than reserve + 2");
    }
    let (mut record, mut left) = (0u64, n);
    for bit in (0..64).rev() {
        if left == 0 {
            break;
        }
        if fast >> bit & 1 == 1 {
            record |= 1 << bit;
            left -= 1;
        }
    }
    let rest = fast & !record;
    debug_assert_ne!(rest, 0, "record side: rest P-core mask must never be empty");
    Ok(Sets { record, rest, rest_slow: rest | slow_mask })
}

fn dual_ccd_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DUAL_CCD_SPLIT")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Pure role-to-CCD mask mapper for dual-CCD X3D / Ryzen 9 CPUs (Wave C.2 + V3-2.7):
/// - CCD0 (3D V-Cache / Render CCD): `Main`, `Render`, `Recorder` (workers 0..7), `Submit`, `Relay`
/// - CCD1 (Secondary / Frequency CCD): `RecorderCcd1` (workers 8..15 — avoids CCD0 cramming on 16C/32T!),
///   `Pool0`, `Pool1`, `Pool3`, `PoolLow`, `Lander`, `Helper`
fn dual_ccd_role_mask(class: Class, ccd0: u64, ccd1: u64) -> Option<usize> {
    match class {
        Class::Main | Class::Render | Class::Recorder | Class::Submit | Class::Relay => Some(ccd0 as usize),
        Class::RecorderCcd1
        | Class::Pool0
        | Class::Pool1
        | Class::Pool3
        | Class::PoolLow
        | Class::Lander
        | Class::Helper => Some(ccd1 as usize),
        Class::Other => None,
    }
}

fn split() -> Result<Sets, &'static str> {
    static SPLIT: OnceLock<Result<Sets, &'static str>> = OnceLock::new();
    *SPLIT.get_or_init(|| {
        // Wave C.2: Dual-CCD X3D role splitting keeps Render+Recorders+Submit+Relay
        // on the 3D V-Cache CCD (CCD0) and shifts Pool0/Pool1/Pool3/Lander/Helper
        // onto the frequency CCD (CCD1) with zero cross-CCD render-loop chatter!
        if dual_ccd_split_enabled()
            && let Some((ccd0, ccd1)) = super::dual_ccd_masks()
        {
            let sets = Sets { record: ccd0, rest: ccd1, rest_slow: ccd1 };
            tracing::info!(
                ccd0_render = super::listed(ccd0),
                ccd1_pools = super::listed(ccd1),
                "record side: dual-CCD X3D role split active (CCD0=Render/Recorders/Submit/Relay, CCD1=Pools/Landers/Helpers; LARP_DUAL_CCD_SPLIT=0 disables)"
            );
            return Ok(sets);
        }
        let bound = super::bound_to().map(|m| m as u64);
        let slow = super::slow_cores().map(|s| s as u64);
        let sets = resolve_split(bound, slow, reserve_override())?;
        tracing::info!(
            record = super::listed(sets.record),
            rest = super::listed(sets.rest),
            rest_slow = super::listed(sets.rest_slow),
            reserve_n = sets.record.count_ones(),
            fast_n = bound.map_or(0, u64::count_ones),
            has_slow = slow.unwrap_or(0) != 0,
            "record side: P-core reservation split active (LARP_RECORD_SIDE=0 disables)"
        );
        Ok(sets)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Class {
    Main,
    Render,
    Recorder,
    /// Recording workers `8..15` spilled onto CCD1 on dual-CCD X3D CPUs (`V3-2.7`).
    RecorderCcd1,
    Submit,
    Pool0,
    Pool1,
    Pool3,
    PoolLow,
    Relay,
    Lander,
    Helper,
    Other,
}

impl Class {
    fn mapped_mask(self) -> Option<usize> {
        if dual_ccd_split_enabled()
            && let Some((ccd0, ccd1)) = super::dual_ccd_masks()
        {
            return dual_ccd_role_mask(self, ccd0, ccd1);
        }
        let sets = split().ok()?;
        let wide = std::env::var("LARP_RECORD_SIDE_POOLS")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("wide"));
        match self {
            Class::Render | Class::Recorder | Class::RecorderCcd1 | Class::Submit | Class::Relay | Class::Lander => {
                Some(sets.record as usize)
            }
            Class::Pool0 | Class::Pool1 if wide => Some(sets.rest_slow as usize),
            Class::Pool0 | Class::Pool1 | Class::Helper => Some(sets.rest as usize),
            Class::Pool3 | Class::PoolLow => Some(sets.rest_slow as usize),
            _ => None,
        }
    }

    fn priority_boost(self) -> Option<i32> {
        // Explicit `LARP_RECORD_SIDE=1` raises Render/Recorder above NORMAL job pools
        // (HIGHEST=2 when raw title priorities are enabled, ABOVE_NORMAL=1 under BC's reshaping).
        if !matches!(self, Class::Render | Class::Recorder | Class::RecorderCcd1) || mode() != Mode::Full {
            return None;
        }
        let raw = std::env::var_os("LARP_TITLE_PRIORITIES").is_some_and(|v| v == "0");
        Some(if raw { 2 } else { 1 })
    }
}

const TRAMPOLINE: usize = 0x2215ea0;
const RENDER: usize = 0x23cefb0;
const RECORDER: usize = 0x43c4140;
const SUBMIT: usize = 0x2481e90;
const JOB_WORKER: usize = 0x221c1f0;

fn process() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)()
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    if at == 0 {
        return None;
    }
    let rpm = host!("kernel32.dll", "ReadProcessMemory": extern "system" fn(*mut c_void, *const c_void, *mut c_void, usize, *mut usize) -> i32);
    let mut buf = [0u8; N];
    let mut got = 0usize;
    (rpm(process(), at as *const c_void, buf.as_mut_ptr().cast(), N, &mut got) != 0 && got == N).then_some(buf)
}

fn read_usize(at: usize) -> Option<usize> {
    read::<8>(at).map(usize::from_le_bytes)
}

fn read_u32(at: usize) -> Option<u32> {
    read::<4>(at).map(u32::from_le_bytes)
}

pub(super) fn title_class(start: usize, parameter: usize) -> Class {
    let Some(base) = crate::runtime::main_image() else {
        return Class::Other;
    };
    if start != base + TRAMPOLINE {
        return Class::Other;
    }
    let Some(entry) = read_usize(parameter) else {
        return Class::Other;
    };
    static RECORDER_ORDINAL: AtomicUsize = AtomicUsize::new(0);
    match entry.wrapping_sub(base) {
        RENDER => Class::Render,
        RECORDER => {
            let ord = RECORDER_ORDINAL.fetch_add(1, Ordering::Relaxed);
            if ord >= 8 { Class::RecorderCcd1 } else { Class::Recorder }
        }
        SUBMIT => Class::Submit,
        JOB_WORKER => {
            let pool = read_usize(parameter + 8)
                .and_then(|record| read_usize(record + 8))
                .and_then(|pool| read_u32(pool + 0x10));
            match pool {
                Some(0) => Class::Pool0,
                Some(1) => Class::Pool1,
                Some(2) => Class::PoolLow,
                Some(3) => Class::Pool3,
                _ => Class::Other,
            }
        }
        _ => Class::Other,
    }
}

fn encode_placement_class() -> Class {
    static CLASS: OnceLock<Class> = OnceLock::new();
    *CLASS.get_or_init(|| {
        match std::env::var("LARP_ENCODE_PLACEMENT")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("recorder") => Class::Recorder,
            Some("helper") => Class::Helper,
            _ => Class::Other,
        }
    })
}

fn classify_frame_thread_name(name: Option<&str>) -> Class {
    match name {
        Some("larp-relay") => Class::Relay,
        // `host.rs` names the dedicated async copy-queue workers `larp-copy-frame` (frame-critical)
        // and `larp-copy-stream` (streaming); accept `larp-copy-submit` as an alias as well.
        Some("larp-copy-submit" | "larp-copy-frame" | "larp-rt-record") => Class::Submit,
        Some(name) if name.starts_with("larp-land-") => Class::Lander,
        Some(name) if name.starts_with("larp-encode-") => encode_placement_class(),
        Some(
            "larp-late-wait" | "larp-value-wait" | "larp-frame-pacer"
            | "larp-copy-stream",
        ) => Class::Helper,
        Some(name) if name.starts_with("larp-textures-") => Class::Helper,
        Some(name) if name.starts_with("larp-p78-") => Class::Recorder,
        Some(name) if name.starts_with("larp-wide-") => Class::Helper,
        Some(name) if name.starts_with("larp-pipelines-urgent-") => Class::Helper,
        _ => Class::Other,
    }
}

pub(super) fn frame_thread_class() -> Class {
    let current = std::thread::current();
    classify_frame_thread_name(current.name())
}

static CLASSES: Mutex<Option<HashMap<u32, Class>>> = Mutex::new(None);

fn thread_id(thread: *mut c_void) -> u32 {
    host!("kernel32.dll", "GetThreadId": extern "system" fn(*mut c_void) -> u32)(thread)
}

pub(super) fn register(thread: *mut c_void, class: Class) {
    if !on() {
        return;
    }
    let id = thread_id(thread);
    if id != 0 {
        CLASSES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(id, class);
    }
    if let Some(prio) = class.priority_boost() {
        let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
        let _ = set(thread, prio);
    }
}

pub(super) fn live_mask(class: Class) -> Option<usize> {
    if !on() {
        return None;
    }
    class.mapped_mask()
}

/// Optional priority override for `kernel::SetThreadPriority` when
/// `LARP_RECORD_SIDE=1` is active.
pub(crate) fn priority_override(thread: *mut c_void, asked: i32) -> Option<i32> {
    if mode() != Mode::Full || matches!(asked, 0x10000 | 0x20000) {
        return None;
    }
    let id = thread_id(thread);
    if id == 0 {
        return None;
    }
    let class = CLASSES.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&id).copied()?;
    class.priority_boost()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_ccd_x3d_role_split_assigns_render_to_vcache_and_pools_to_freq_ccd() {
        // Synthetic Ryzen 9 9950X3D: CCD0 = 96 MiB L3 (CPUs 0..15), CCD1 = 32 MiB L3 (CPUs 16..31).
        let caches = [(96 << 20, 0x0000_FFFFu64), (32 << 20, 0xFFFF_0000u64)];
        let (ccd0, ccd1) = super::super::detect_dual_ccd_masks(&caches, 0xFFFF_FFFF, 0xFFFF_FFFF)
            .expect("9950X3D detected as dual-CCD");
        assert_eq!(ccd0, 0x0000_FFFF);
        assert_eq!(ccd1, 0xFFFF_0000);
        // Render-critical roles stay on V-Cache CCD0.
        for c in [Class::Main, Class::Render, Class::Recorder, Class::Submit, Class::Relay] {
            assert_eq!(dual_ccd_role_mask(c, ccd0, ccd1), Some(ccd0 as usize), "{c:?}");
        }
        // Background / job pools / landers / overflow recording workers 8..15 offload to frequency CCD1.
        for c in [Class::RecorderCcd1, Class::Pool0, Class::Pool1, Class::Pool3, Class::PoolLow, Class::Lander, Class::Helper] {
            assert_eq!(dual_ccd_role_mask(c, ccd0, ccd1), Some(ccd1 as usize), "{c:?}");
        }
        // Single-CCD 7700X (1 L3 domain) must NOT trigger dual-CCD splitting.
        let single = [(32 << 20, 0xFFFFu64)];
        assert_eq!(super::super::detect_dual_ccd_masks(&single, 0xFFFF, 0xFFFF), None);
    }

    #[test]
    fn frame_thread_names_classify_p78_rt_record_and_copy_submit() {
        assert_eq!(classify_frame_thread_name(Some("larp-p78-1")), Class::Recorder);
        assert_eq!(classify_frame_thread_name(Some("larp-p78-3")), Class::Recorder);
        assert_eq!(classify_frame_thread_name(Some("larp-rt-record")), Class::Submit);
        assert_eq!(classify_frame_thread_name(Some("larp-copy-submit")), Class::Submit);
        assert_eq!(classify_frame_thread_name(Some("larp-copy-frame")), Class::Submit);
        assert_eq!(classify_frame_thread_name(Some("larp-copy-stream")), Class::Helper);
        assert_eq!(classify_frame_thread_name(Some("larp-relay")), Class::Relay);
        assert_eq!(classify_frame_thread_name(Some("larp-land-0")), Class::Lander);
        assert_eq!(classify_frame_thread_name(Some("larp-land")), Class::Other);
        assert_eq!(classify_frame_thread_name(Some("larp-textures-0")), Class::Helper);
        assert_eq!(classify_frame_thread_name(Some("larp-textures")), Class::Other);
        assert_eq!(classify_frame_thread_name(Some("larp-wide-0")), Class::Helper);
        assert_eq!(classify_frame_thread_name(Some("unrelated")), Class::Other);
        assert_eq!(classify_frame_thread_name(None), Class::Other);
    }

    #[test]
    fn hybrid_8p8e_widens_reserve_to_12_and_honors_override_14() {
        let fast = 0x0000_FFFFu64;
        let slow = 0x00FF_0000u64;
        let sets = resolve_split(Some(fast), Some(slow), None).expect("8P+8E split");
        assert_eq!(
            sets,
            Sets { record: 0x0000_FFF0, rest: 0x0000_000F, rest_slow: 0x00FF_000F }
        );
        assert_eq!(sets.record.count_ones(), 12);
        assert_eq!(sets.rest.count_ones(), 4);
        assert_eq!(sets.record & sets.rest, 0);
        assert_eq!(sets.record | sets.rest, fast);

        let wide = resolve_split(Some(fast), Some(slow), Some(14)).expect("8P+8E reserve=14");
        assert_eq!(
            wide,
            Sets { record: 0x0000_FFFC, rest: 0x0000_0003, rest_slow: 0x00FF_0003 }
        );
        assert_eq!(wide.record.count_ones(), 14);
        assert_eq!(wide.rest.count_ones(), 2);

        let narrow = resolve_split(Some(fast), Some(slow), Some(10)).expect("8P+8E reserve=10");
        assert_eq!(narrow.record, 0x0000_FFC0);
        assert_eq!(narrow.rest, 0x0000_003F);
        assert_eq!(parse_reserve_override(None), None);
        assert_eq!(parse_reserve_override(Some("12")), Some(12));
        assert_eq!(parse_reserve_override(Some("14")), Some(14));
        assert_eq!(parse_reserve_override(Some("9")), None);
        assert_eq!(parse_reserve_override(Some("15")), None);
    }

    #[test]
    fn hybrid_6p8e_keeps_reserve_10_and_never_leaves_rest_empty() {
        let fast = 0x0000_0FFFu64;
        let slow = 0x000F_F000u64;
        let sets = resolve_split(Some(fast), Some(slow), None).expect("6P+8E split");
        assert_eq!(
            sets,
            Sets { record: 0x0000_0FFC, rest: 0x0000_0003, rest_slow: 0x000F_F003 }
        );
        assert_eq!(sets.record.count_ones(), 10);
        assert_eq!(sets.rest.count_ones(), 2);
        // Reserve 12 on 12P would leave rest empty and must be rejected.
        assert!(resolve_split(Some(fast), Some(slow), Some(12)).is_err());
    }

    #[test]
    fn non_hybrid_7700x_16p0e_stays_disabled() {
        // Uniform single-CCD 7700X: `bound_to()` and `slow_cores()` are both `None`.
        assert!(resolve_split(None, None, None).is_err());
        // Even if manually bound with zero slow cores, default stays conservative at 10.
        let uniform = resolve_split(Some(0x0000_FFFF), None, None).expect("manual uniform bind");
        assert_eq!(
            uniform,
            Sets { record: 0x0000_FFC0, rest: 0x0000_003F, rest_slow: 0x0000_003F }
        );
    }
}
