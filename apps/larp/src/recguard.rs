//! Optional opt-in `LARP_RECGUARD=report|1` (default OFF) type-`0x1a` record-set
//! overflow guard (`W12A-23c`, adapted from `L5-thanos-doomsday 02b71a8`, GPL-3.0-or-later).
//!
//! Trims the title's type-`0x1a` pusher (`title+0x04e4_e010`) before its 16-bit
//! `cap` field overflows when `used > 0xffe0`, killing the oldest live records via
//! `title+0x04e4_e790` and compacting via `title+0x0529_6600` down to `<= 0x8000`
//! live bytes. All 7 retail `1.0.2.1` byte signatures are verified fail-closed
//! before installing the `callhook::hook_entry` detour.
//!
//! When unset (default OFF), `run.rs` uses the default `larp_hle::recguard`
//! (`LARP_RECSET_GUARD`) instead so `+0x04e4_e010` is never double-hooked.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use larp_loader::callhook::{self, Regs};
use larp_loader::larp_titledb::{SymbolId, TitleDb};

/// Type-`0x1a` pusher (`SymbolId::RecguardPusher` in retail 1.0.2.1).
const PUSHER: usize = 0x04e4_e010;
const PUSHER_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28];
const KILL: usize = 0x04e4_e790;
const COMPACT: usize = 0x0529_6600;

/// Threshold right before 16-bit `cap` overflow (`W12A-23c`: `> 0xffe0`).
const TRIM_THRESHOLD: u32 = 0xffe0;
const KEEP_LIVE: u32 = 0x8000;
const LOG_CAP: u64 = 16;

const CHECKS: &[(usize, &[u8], &str)] = &[
    (
        PUSHER,
        &[
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4d, 0x89, 0xce, 0x4c, 0x89, 0xc3, 0x41, 0xb0, 0x1a,
            0x41, 0xb1, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x63, 0x4d, 0xf5, 0xff,
        ],
        "type-0x1a pusher +0x04e4e010",
    ),
    (
        KILL,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x41, 0x0c, 0xa9, 0x00, 0x10, 0x00, 0x00, 0x75, 0x1a, 0x25, 0xff,
            0xef, 0x00, 0x00, 0xc7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00, 0xc6, 0x41, 0x0f, 0x00, 0x66, 0x89, 0x41, 0x0c,
        ],
        "record kill +0x04e4e790",
    ),
    (0x04e4_e7ba, &[0x48, 0x89, 0xce, 0xe8, 0xde, 0x34, 0xf8, 0xff], "record kill release call"),
    (
        COMPACT,
        &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x18],
        "compact +0x05296600",
    ),
    (0x04da_2eac, &[0x49, 0x89, 0x5e, 0x08, 0x66, 0x41, 0x89, 0x7e, 0x28], "grow 16-bit cap store +0x04da2eac"),
    (0x04e4_e59e, &[0x80, 0xfb, 0x1a, 0x74, 0xb8], "dedup type-0x1a exemption +0x04e4e59e"),
    (0x04e4_df49, &[0xe8, 0xc2, 0x00, 0x00, 0x00], "pusher call site +0x04e4df49"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Report,
    Act,
}

/// Parses `LARP_RECGUARD` (default OFF when unset/empty/0/off/false/no).
pub fn parse_mode(raw: Option<&str>) -> Option<Mode> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => None,
        Some("report") => Some(Mode::Report),
        Some("1" | "on" | "true" | "yes") => Some(Mode::Act),
        Some(_) => None,
    }
}

/// Returns the active opt-in `LARP_RECGUARD` mode, or `None` (default OFF).
pub fn env_mode() -> Option<Mode> {
    parse_mode(std::env::var("LARP_RECGUARD").ok().as_deref())
}

static ACT: AtomicBool = AtomicBool::new(false);
static BASE: AtomicU64 = AtomicU64::new(0);
static EVENTS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Head {
    base: u64,
    count: u16,
    used: u16,
    cap: u16,
}

fn head_from(b: &[u8; 0x30]) -> Head {
    Head {
        base: u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8])),
        count: u16::from_le_bytes([b[0x24], b[0x25]]),
        used: u16::from_le_bytes([b[0x26], b[0x27]]),
        cap: u16::from_le_bytes([b[0x28], b[0x29]]),
    }
}

fn needs_trim(used: u16) -> bool {
    u32::from(used) > TRIM_THRESHOLD
}

fn parse_records(h: &Head, rd: impl Fn(u64) -> [u8; 16]) -> Option<Vec<(u64, u8, u8)>> {
    if h.cap == 0
        || h.used > h.cap
        || h.base < (1 << 16)
        || h.base >= (1 << 47)
        || u32::from(h.count) * 0x10 > u32::from(h.used)
    {
        return None;
    }
    let end = h.base + u64::from(h.cap);
    let mut pos = end - u64::from(h.used);
    let mut out = Vec::with_capacity(usize::from(h.count));
    for _ in 0..h.count {
        if pos + 0x10 > end {
            return None;
        }
        let rec = rd(pos);
        let (size, ty) = (rec[0x0e], rec[0x0f]);
        if size < 0x10 || ty > 0x24 || pos + u64::from(size) > end {
            return None;
        }
        out.push((pos, size, ty));
        pos += u64::from(size);
    }
    (pos == end).then_some(out)
}

fn oldest_to_kill(recs: &[(u64, u8, u8)], keep: u32) -> (Vec<u64>, u32) {
    let mut live: u32 = recs.iter().filter(|r| r.2 != 0).map(|r| u32::from(r.1)).sum();
    let mut kill = Vec::new();
    for &(at, size, ty) in recs.iter().rev() {
        if live <= keep {
            break;
        }
        if ty != 0 {
            kill.push(at);
            live -= u32::from(size);
        }
    }
    (kill, live)
}

type TitleFn = unsafe extern "C" fn(u64);

unsafe extern "C" fn on_push(regs: *mut Regs) {
    // SAFETY: `callhook` passes a live `Regs` pointer.
    let c = unsafe { (*regs).rcx };
    if c < (1 << 16) || c >= (1 << 47) {
        return;
    }
    // Single u16 fast path: bail immediately unless `used > 0xffe0`.
    // SAFETY: `c` is the live record-set container passed in `rcx`.
    let used = unsafe { ((c + 0x26) as *const u16).read_volatile() };
    if !needs_trim(used) {
        return;
    }
    let entered = BUSY.with(|b| {
        if b.get() {
            false
        } else {
            b.set(true);
            true
        }
    });
    if !entered {
        return;
    }
    // SAFETY: `c` is valid on this title thread.
    let h = head_from(&unsafe { std::ptr::read_volatile(c as *const [u8; 0x30]) });
    let Some(recs) = parse_records(&h, |addr| unsafe { std::ptr::read_volatile(addr as *const [u8; 16]) }) else {
        BUSY.with(|b| b.set(false));
        return;
    };
    let (kill, remaining) = oldest_to_kill(&recs, KEEP_LIVE);
    let n = EVENTS.fetch_add(1, Relaxed) + 1;
    if ACT.load(Relaxed) {
        let base = BASE.load(Relaxed) as usize;
        let db = TitleDb::retail_1_0_2_1();
        if let (Some(kill_addr), Some(compact_addr)) = (
            db.resolve(base, SymbolId::RecguardKill),
            db.resolve(base, SymbolId::RecguardCompact),
        ) {
            // SAFETY: verified retail 1.0.2.1 `RecguardKill` and `RecguardCompact` entry points.
            let kill_fn: TitleFn = unsafe { std::mem::transmute(kill_addr) };
            let compact_fn: TitleFn = unsafe { std::mem::transmute(compact_addr) };
            for rec in &kill {
                unsafe { kill_fn(*rec) };
            }
            unsafe { compact_fn(c) };
        }
        if n <= LOG_CAP {
            tracing::warn!(
                used = format_args!("{:#x}", h.used),
                cap = format_args!("{:#x}", h.cap),
                killed = kill.len(),
                remaining = format_args!("{remaining:#x}"),
                "recguard: trimmed type-0x1a record set before 16-bit cap overflow (LARP_RECGUARD=1)"
            );
        }
    } else if n <= LOG_CAP {
        tracing::warn!(
            used = format_args!("{:#x}", h.used),
            cap = format_args!("{:#x}", h.cap),
            would_kill = kill.len(),
            remaining = format_args!("{remaining:#x}"),
            "recguard: type-0x1a record set exceeded 0xffe0 (LARP_RECGUARD=report, no trim applied)"
        );
    }
    BUSY.with(|b| b.set(false));
}

fn verify_bytes(image: &[u8]) -> Result<(), String> {
    for &(rva, want, label) in CHECKS {
        let Some(end) = rva.checked_add(want.len()) else {
            return Err(format!("{label}: offset overflow"));
        };
        let Some(got) = image.get(rva..end) else {
            return Err(format!("{label}: outside image ({rva:#x}..{end:#x})"));
        };
        if got != want {
            return Err(format!("{label}: byte mismatch at title+{rva:#x}"));
        }
    }
    Ok(())
}

/// Installs the opt-in `LARP_RECGUARD=report|1` detour when explicitly enabled.
/// Returns `true` if installed (so caller skips `larp_hle::recguard` at the same site).
///
/// # Safety
/// `base..base+image_size` must be the mapped title image before title threads run.
pub unsafe fn install(blake3_hex: &str, base: usize, image_size: usize) -> bool {
    let Some(mode) = env_mode() else {
        return false;
    };
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(blake3_hex) {
        tracing::warn!("recguard: unsupported build; LARP_RECGUARD skipped");
        return false;
    }
    let Some(pusher_addr) = db.resolve(base, SymbolId::RecguardPusher) else {
        tracing::warn!("recguard: RecguardPusher missing from TitleDb; LARP_RECGUARD skipped");
        return false;
    };
    // SAFETY: mapped title image, single-threaded before title entry.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, image_size) };
    if let Err(why) = verify_bytes(image) {
        tracing::warn!("recguard: {why}; LARP_RECGUARD skipped");
        return false;
    }
    ACT.store(mode == Mode::Act, Relaxed);
    BASE.store(base as u64, Relaxed);
    // SAFETY: prologue bytes verified above before title threads start.
    match unsafe { callhook::hook_entry(pusher_addr, &PUSHER_PROLOGUE, on_push) } {
        Ok(()) => {
            tracing::info!(
                mode = if mode == Mode::Act { "1" } else { "report" },
                threshold = format_args!("{TRIM_THRESHOLD:#x}"),
                "recguard: opt-in type-0x1a pusher guard installed at title+0x04e4e010"
            );
            true
        }
        Err(e) => {
            BASE.store(0, Relaxed);
            tracing::warn!("recguard: hook_entry at title+0x04e4e010 failed: {e}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_defaults_off_and_accepts_report_or_one() {
        assert_eq!(parse_mode(None), None);
        assert_eq!(parse_mode(Some("")), None);
        assert_eq!(parse_mode(Some("0")), None);
        assert_eq!(parse_mode(Some("off")), None);
        assert_eq!(parse_mode(Some("report")), Some(Mode::Report));
        assert_eq!(parse_mode(Some("REPORT")), Some(Mode::Report));
        assert_eq!(parse_mode(Some("1")), Some(Mode::Act));
        assert_eq!(parse_mode(Some("on")), Some(Mode::Act));
    }

    #[test]
    fn trims_only_above_0xffe0_and_kills_oldest_live_records() {
        assert!(!needs_trim(0xffe0));
        assert!(needs_trim(0xffe1));
        assert!(needs_trim(0xfff0));
        let recs = [(0x100, 0x40, 0x1a), (0x140, 0x40, 0x00), (0x180, 0x40, 0x1a)];
        let (kill, live) = oldest_to_kill(&recs, 0x40);
        assert_eq!(kill, vec![0x180]);
        assert_eq!(live, 0x40);
    }
}
