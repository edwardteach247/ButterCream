//! Slimmed `LARP_RECORD_SIDE` P-core reservation & priority separation on
//! hybrid / high-core CPUs (`LARP_RECORD_SIDE=0` disables; auto-active when
//! `LARP_CORES=fast` binds `>= 12` fast logical CPUs).
//!
//! Classifies title threads (`Render`, `Recorder`, `Submit`, `Pool0..Pool3`,
//! `PoolLow`) and layer frame threads (`Relay`, `Lander`, `Helper`) at creation:
//! - Reserves the top `LARP_RECORD_SIDE_RESERVE` (10..=12, default 10) fast
//!   logical CPUs for `Render`, `Recorder`, `Submit`, `Relay`, and `Lander`.
//! - Places title job pools (`Pool0`, `Pool1`) and layer helpers on the
//!   remaining fast logical CPUs, and `Pool3`/`PoolLow` on remaining fast +
//!   slow (E-core) CPUs.
//! - Zero background polling threads, zero A/B cycling overhead, zero handle
//!   leaks.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::c_void;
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

fn reserve_count() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("LARP_RECORD_SIDE_RESERVE").as_deref().map(str::trim) {
        Err(_) | Ok("") => 10,
        Ok(text) => match text.parse::<u32>() {
            Ok(n) if (10..=12).contains(&n) => n,
            _ => 10,
        },
    })
}

#[derive(Clone, Copy)]
struct Sets {
    record: u64,
    rest: u64,
    rest_slow: u64,
}

fn split() -> Result<Sets, &'static str> {
    static SPLIT: OnceLock<Result<Sets, &'static str>> = OnceLock::new();
    *SPLIT.get_or_init(|| {
        let Some(fast) = super::bound_to() else {
            return Err("nothing is bound (uniform CPU or LARP_CORES != fast)");
        };
        let fast = fast as u64;
        let n = reserve_count();
        if fast.count_ones() < n + 2 {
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
        let slow = super::slow_cores().map_or(0, |s| s as u64);
        let sets = Sets { record, rest, rest_slow: rest | slow };
        tracing::info!(
            record = super::listed(sets.record),
            rest = super::listed(sets.rest),
            rest_slow = super::listed(sets.rest_slow),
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
        let sets = split().ok()?;
        let wide = std::env::var("LARP_RECORD_SIDE_POOLS")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("wide"));
        match self {
            Class::Render | Class::Recorder | Class::Submit | Class::Relay | Class::Lander => Some(sets.record as usize),
            Class::Pool0 | Class::Pool1 if wide => Some(sets.rest_slow as usize),
            Class::Pool0 | Class::Pool1 | Class::Helper => Some(sets.rest as usize),
            Class::Pool3 | Class::PoolLow => Some(sets.rest_slow as usize),
            _ => None,
        }
    }

    fn priority_boost(self) -> Option<i32> {
        // Explicit `LARP_RECORD_SIDE=1` raises Render/Recorder above NORMAL job pools
        // (HIGHEST=2 when raw title priorities are enabled, ABOVE_NORMAL=1 under BC's reshaping).
        if !matches!(self, Class::Render | Class::Recorder) || mode() != Mode::Full {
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
    match entry.wrapping_sub(base) {
        RENDER => Class::Render,
        RECORDER => Class::Recorder,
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

pub(super) fn frame_thread_class() -> Class {
    let current = std::thread::current();
    match current.name() {
        Some("larp-relay") => Class::Relay,
        Some("larp-land") => Class::Lander,
        Some("larp-late-wait" | "larp-value-wait" | "larp-textures" | "larp-frame-pacer") => Class::Helper,
        Some(name) if name.starts_with("larp-wide-") => Class::Helper,
        Some(name) if name.starts_with("larp-pipelines-urgent-") => Class::Helper,
        _ => Class::Other,
    }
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
