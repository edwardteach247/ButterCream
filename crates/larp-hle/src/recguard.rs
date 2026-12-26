//! `LARP_RECSET_GUARD` (default ON; `=0`/`off` disables, `=report` logs only):
//! prevents deterministic 16-bit record-set capacity overflow heap corruption
//! when type-0x1a records approach `0xff00` bytes.
//!
//! Uses ButterCream's 256-bit YMM-safe `larp_loader::callhook::hook_entry` at
//! `rvadb::hle::recguard::PUSHER` (all bytes verified before patching). Fast
//! path is a single `u16` read + compare (`used + 0x30 <= 0xff00`) with zero
//! locks, zero `_rdtsc`, zero hash tables, and zero background threads.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use larp_loader::callhook::{self, Regs};
use larp_titledb::rvadb::{
    self,
    hle::recguard::{
        COMPACT, DEDUP_EXEMPTION, GROW_CAP_STORE, KILL, KILL_RELEASE_CALL, PUSHER,
        PUSHER_CALL_SITE,
    },
};

use crate::hookguard::guard;

/// Its prologue: push r14; push rsi; push rdi; push rbx; sub rsp,0x28.
const PUSHER_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28];

/// Every byte relied on in the known title build.
const CHECKS: &[(usize, &[u8], &str)] = &[
    (
        PUSHER,
        &[
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4d, 0x89, 0xce, 0x4c, 0x89, 0xc3, 0x41, 0xb0, 0x1a,
            0x41, 0xb1, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x63, 0x4d, 0xf5, 0xff,
        ],
        "type-0x1a pusher (RVA 0x04e4_e010)",
    ),
    (
        KILL,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x41, 0x0c, 0xa9, 0x00, 0x10, 0x00, 0x00, 0x75, 0x1a, 0x25, 0xff,
            0xef, 0x00, 0x00, 0xc7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00, 0xc6, 0x41, 0x0f, 0x00, 0x66, 0x89, 0x41, 0x0c,
        ],
        "record kill (RVA 0x04e4_e790)",
    ),
    (KILL_RELEASE_CALL, &[0x48, 0x89, 0xce, 0xe8, 0xde, 0x34, 0xf8, 0xff], "record kill's release call"),
    (
        COMPACT,
        &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x18],
        "compact (RVA 0x0529_6600)",
    ),
    (GROW_CAP_STORE, &[0x49, 0x89, 0x5e, 0x08, 0x66, 0x41, 0x89, 0x7e, 0x28], "grow's 16-bit cap store (RVA 0x04da_2eb0)"),
    (DEDUP_EXEMPTION, &[0x80, 0xfb, 0x1a, 0x74, 0xb8], "dedup's type-0x1a exemption (RVA 0x04e4_e59e)"),
    (PUSHER_CALL_SITE, &[0xe8, 0xc2, 0x00, 0x00, 0x00], "the pusher's call site (RVA 0x04e4_df49)"),
];

const NEAR: u32 = 0xff00;
const KEEP: u32 = 0x8000;
const TOLD_MOST: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Report,
    Act,
}

pub(crate) fn parse(v: Option<&str>) -> Option<Mode> {
    match v.map(str::trim).unwrap_or("1") {
        "0" | "off" | "false" => None,
        "report" => Some(Mode::Report),
        _ => Some(Mode::Act),
    }
}

static ACT: AtomicBool = AtomicBool::new(false);
static BASE: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WOULD: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Head {
    pub base: u64,
    pub count: u16,
    pub used: u16,
    pub cap: u16,
    pub flags: u16,
}

pub(crate) fn head_from(b: &[u8; 0x30]) -> Head {
    Head {
        base: u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8])),
        count: u16::from_le_bytes([b[0x24], b[0x25]]),
        used: u16::from_le_bytes([b[0x26], b[0x27]]),
        cap: u16::from_le_bytes([b[0x28], b[0x29]]),
        flags: u16::from_le_bytes([b[0x2a], b[0x2b]]),
    }
}

unsafe fn head(c: u64) -> Head {
    // SAFETY: `c` is a set the title is pushing into on this thread.
    head_from(&unsafe { std::ptr::read_volatile(c as *const [u8; 0x30]) })
}

fn head_text(h: &Head) -> String {
    format!("count {} used {:#x} cap {:#x} flags {:#x} base {:#x}", h.count, h.used, h.cap, h.flags, h.base)
}

pub(crate) fn records(h: &Head, rd: impl Fn(u64) -> [u8; 16]) -> Option<Vec<(u64, u8, u8)>> {
    if h.cap == 0
        || h.used > h.cap
        || h.base < 1 << 16
        || h.base >= 1 << 47
        || u32::from(h.count) * 0x10 > u32::from(h.used)
    {
        return None;
    }
    let end = h.base + u64::from(h.cap);
    let mut pos = end - u64::from(h.used);
    let mut v = Vec::with_capacity(usize::from(h.count));
    for _ in 0..h.count {
        if pos + 0x10 > end {
            return None;
        }
        let r = rd(pos);
        let (size, ty) = (r[0xe], r[0xf]);
        if size < 0x10 || ty > 0x24 || pos + u64::from(size) > end {
            return None;
        }
        v.push((pos, size, ty));
        pos += u64::from(size);
    }
    (pos == end).then_some(v)
}

pub(crate) fn oldest_to_kill(recs: &[(u64, u8, u8)], keep: u32) -> (Vec<u64>, u32) {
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

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

type TitleFn = unsafe extern "C" fn(u64);

struct Plan {
    kill: Vec<u64>,
    before: Head,
    frame: u64,
}

/// Entry hook at type-0x1a pusher (`rcx` = record set).
/// Fast path: single `u16` read + compare.
unsafe extern "C" fn e_pusher(regs: *mut Regs) {
    // SAFETY: valid saved-register block from YMM-safe `callhook` thunk.
    let c = unsafe { (*regs).rcx };
    if c == 0 || c & 7 != 0 || c >= 1 << 47 {
        return;
    }
    // SAFETY: `c` is the title's live 0x30-byte record set header; `+0x26` is `used: u16`.
    let used = unsafe { std::ptr::read_volatile((c + 0x26) as *const u16) };
    if u32::from(used) + 0x30 <= NEAR {
        return;
    }
    if BUSY.try_with(Cell::get).unwrap_or(true) {
        return;
    }
    let plan = guard("recset guard: type-0x1a pusher", || {
        // SAFETY: live set header on the pushing thread.
        let h = unsafe { head(c) };
        if u32::from(h.used) + 0x30 <= NEAR {
            return None;
        }
        unsafe { near(c, &h) }
    });
    if let Some(plan) = plan {
        let _ = BUSY.try_with(|b| b.set(true));
        let base = BASE.load(Relaxed) as usize;
        // SAFETY: byte-verified title routines called on the pushing thread outside `catch_unwind`.
        let (kill_fn, compact_fn): (TitleFn, TitleFn) =
            unsafe { (std::mem::transmute(base + KILL), std::mem::transmute(base + COMPACT)) };
        for &at in &plan.kill {
            // SAFETY: live record in `c` verified by `records()`.
            unsafe { kill_fn(at) };
        }
        // SAFETY: valid record set `c`.
        unsafe { compact_fn(c) };
        let _ = BUSY.try_with(|b| b.set(false));
        guard("recset guard: after compact", || unsafe { acted(c, &plan) });
    }
}

#[cold]
unsafe fn near(c: u64, h: &Head) -> Option<Plan> {
    let frame = larp_gpu::frame::current();
    let Some(recs) = records(h, |at| unsafe { std::ptr::read_volatile(at as *const [u8; 16]) }) else {
        if BROKEN.fetch_add(1, Relaxed) < TOLD_MOST {
            tracing::warn!("recset guard: set {c:#x} near 16-bit limit with broken walk: {} frame {frame}", head_text(h));
        }
        return None;
    };
    let live: u32 = recs.iter().filter(|r| r.2 != 0).map(|r| u32::from(r.1)).sum();
    if live + 0x30 <= NEAR {
        return None;
    }
    let (kill, left) = oldest_to_kill(&recs, KEEP);
    if !ACT.load(Relaxed) {
        let n = WOULD.fetch_add(1, Relaxed) + 1;
        if n <= TOLD_MOST {
            tracing::warn!(
                "recset guard (report): set {c:#x} frame {frame}: {}; live {live:#x}, would drop {} oldest (left {left:#x})",
                head_text(h),
                kill.len()
            );
        }
        return None;
    }
    Some(Plan { kill, before: *h, frame })
}

#[cold]
unsafe fn acted(c: u64, plan: &Plan) {
    let after = unsafe { head(c) };
    let ok = records(&after, |at| unsafe { std::ptr::read_volatile(at as *const [u8; 16]) }).is_some()
        && u32::from(after.used) + 0x30 <= NEAR;
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    if n <= TOLD_MOST || !ok {
        tracing::warn!(
            "recset guard: compacted set {c:#x} (#{n}, frame {}): before [{}], dropped {} oldest -> after [{}]{}",
            plan.frame,
            head_text(&plan.before),
            plan.kill.len(),
            head_text(&after),
            if ok { "" } else { " (AFTER CHECK FAILED)" }
        );
    }
}

fn differences(base: usize, size: usize, checks: &[(usize, &[u8], &str)]) -> Vec<String> {
    let mut bad = Vec::new();
    for &(rva, want, what) in checks {
        if rva + want.len() > size {
            bad.push(format!("{:#x} ({what}): outside image", rvadb::retail_va_u64(rva as u64)));
            continue;
        }
        // SAFETY: inside the mapped title image (size checked).
        let got = unsafe { std::slice::from_raw_parts(rvadb::resolve_rva(base, rva) as *const u8, want.len()) };
        if got != want {
            bad.push(format!("{:#x} ({what}): bytes mismatch", rvadb::retail_va_u64(rva as u64)));
        }
    }
    bad
}

/// Installs the YMM-safe 16-bit record-set overflow guard (`LARP_RECSET_GUARD`,
/// default ON; `=0` disables). Byte-verifies every relied-on instruction first.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes and no title thread runs yet.
pub unsafe fn install(base: usize, size: usize, known_build: bool) {
    let Some(mode) = parse(std::env::var("LARP_RECSET_GUARD").ok().as_deref()) else {
        return;
    };
    if !known_build || size < COMPACT + 0x200 {
        return;
    }
    let bad = differences(base, size, CHECKS);
    if !bad.is_empty() {
        tracing::warn!("recset guard: image bytes differ, skipped ({})", bad.join("; "));
        return;
    }
    BASE.store(base as u64, Relaxed);
    ACT.store(mode == Mode::Act, Relaxed);
    // SAFETY: mapped image, prologue checked above and re-checked by `hook_entry`.
    if let Err(e) = unsafe { callhook::hook_entry(base + PUSHER, &PUSHER_PROLOGUE, e_pusher) } {
        tracing::warn!(error = %e, "recset guard: failed to place YMM-safe entry hook");
        return;
    }
    tracing::info!(
        mode = if mode == Mode::Act { "1" } else { "report" },
        at = format_args!("{:#x}", rvadb::retail_va(PUSHER)),
        "recset guard: active (YMM-safe, LARP_RECSET_GUARD=0 disables)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse(None), Some(Mode::Act));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("report")), Some(Mode::Report));
        assert_eq!(parse(Some(" 1 ")), Some(Mode::Act));
    }

    fn set(n: usize, cap: u16) -> (Vec<u8>, Head) {
        let mut buf = vec![0u8; usize::from(cap)];
        let used = n * 0x30;
        let start = usize::from(cap) - used;
        for i in 0..n {
            let at = start + i * 0x30;
            buf[at + 0xe] = 0x30;
            buf[at + 0xf] = 0x1a;
        }
        let base = 0x10_0000u64;
        (buf, Head { base, count: n as u16, used: used as u16, cap, flags: 0x5000 })
    }

    fn rd(buf: &[u8], base: u64) -> impl Fn(u64) -> [u8; 16] + '_ {
        move |at| {
            let o = (at - base) as usize;
            buf[o..o + 16].try_into().unwrap()
        }
    }

    #[test]
    fn walk_and_oldest_half() {
        let (buf, h) = set(1364, 0xffe0);
        let recs = records(&h, rd(&buf, h.base)).unwrap();
        assert_eq!(recs.len(), 1364);
        let (kill, left) = oldest_to_kill(&recs, KEEP);
        assert!(left <= KEEP && left + 0x30 > KEEP);
        assert_eq!(kill[0], recs.last().unwrap().0);
        assert_eq!(kill.len() + (left / 0x30) as usize, 1364);
    }

    #[test]
    fn broken_walk_is_refused() {
        let (mut buf, h) = set(10, 0x200);
        let start = 0x200 - 10 * 0x30;
        buf[start + 0x30 + 0xe] = 0x08;
        assert!(records(&h, rd(&buf, h.base)).is_none());
        let (buf, mut h) = set(10, 0x200);
        h.count = 11;
        assert!(records(&h, rd(&buf, h.base)).is_none());
    }
}
