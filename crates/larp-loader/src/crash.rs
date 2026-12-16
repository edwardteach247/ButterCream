//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Panics of ours go to the crash log too.

use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, M128A, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
/// Tags crash reports with `zrox_mode=off|bench|trainer` for clean bug triage.
static ZROX_MODE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

pub fn set_zrox_mode(mode: &'static str) {
    let _ = ZROX_MODE.set(mode);
}

fn zrox_mode() -> &'static str {
    ZROX_MODE.get().copied().unwrap_or("off")
}

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    if let Some(folder) = file.parent() {
        crate::crash_dump::prepare(folder);
    }
    if LOG.set(file).is_ok() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            print(info);
            append_to_log(&format!(
                "larp: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's) to the crash
/// log, with the title's last debug output, and prints it.
pub fn log_crash(text: &str) {
    let text = format!("{text}
{}", title_output());
    eprint!("{text}");
    append_to_log(&text);
}

/// Cap `crashes.log` at 512 KiB (`32-tequesta` `3de09f8`, GPL-3.0), retaining
/// the newest 256 KiB tail whenever an append would exceed the cap.
const MAX_CRASH_LOG_BYTES: u64 = 512 * 1024;
const KEEP_CRASH_LOG_TAIL: usize = 256 * 1024;

fn append_to_log(text: &str) {
    use std::io::Write;
    let Some(file) = LOG.get() else { return };
    if let Ok(meta) = std::fs::metadata(file)
        && meta.len() >= MAX_CRASH_LOG_BYTES
        && let Ok(bytes) = std::fs::read(file)
    {
        let start = bytes.len().saturating_sub(KEEP_CRASH_LOG_TAIL);
        let cut = bytes[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(start, |p| start + p + 1);
        let _ = std::fs::write(file, &bytes[cut..]);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let opened = std::fs::OpenOptions::new().create(true).append(true).open(file);
    if let Ok(mut f) = opened {
        let _ = write!(
            f,
            "unix time {now}, process {}, zrox_mode={}\n{text}\n",
            std::process::id(),
            zrox_mode()
        );
    }
}

/// The title's last lines of debug output, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_LINES: usize = 8;

/// Keeps a line of the title's debug output for the next crash report.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds
/// them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter().map(|l| format!("  title said: {l}\n")).collect()
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: registers handlers that only read the exception they are
    // given; the title's own filter, once it sets one, takes the place of
    // ours and calls `report_unhandled` first.
    unsafe {
        AddVectoredExceptionHandler(0, Some(handler));
        SetUnhandledExceptionFilter(Some(filter));
    }
    #[cfg(feature = "diagnostics")]
    crate::tls_watch::install();
}

/// What the vectored handler reports as it happens.
const FATAL: [i32; 6] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
];

/// Faulting places that are given a full first-chance report only a few times (`04-jaxe`).
const REPORT_SITES: usize = 32;
/// Full reports each place gets as it happens; after them only a line at each power of ten.
const FULL_REPORTS: u32 = 3;

/// Lock-free first-chance fault rate limiter so a mod probing memory under its
/// own SEH handler cannot stall the thread with 35-line reports per probe.
struct Repeats {
    at: [AtomicUsize; REPORT_SITES],
    seen: [AtomicU32; REPORT_SITES],
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Full,
    Count(u32),
    Nothing,
}

impl Repeats {
    const fn new() -> Self {
        Repeats {
            at: [const { AtomicUsize::new(0) }; REPORT_SITES],
            seen: [const { AtomicU32::new(0) }; REPORT_SITES],
        }
    }

    fn note(&self, at: usize) -> Verdict {
        if at == 0 {
            return Verdict::Full;
        }
        for i in 0..REPORT_SITES {
            let mut have = self.at[i].load(Relaxed);
            if have == 0 {
                have = self.at[i]
                    .compare_exchange(0, at, Relaxed, Relaxed)
                    .map_or_else(|other| other, |_| at);
            }
            if have == at {
                let n = self.seen[i].fetch_add(1, Relaxed).saturating_add(1);
                return if n <= FULL_REPORTS {
                    Verdict::Full
                } else if n >= 10 && is_power_of_ten(n) {
                    Verdict::Count(n)
                } else {
                    Verdict::Nothing
                };
            }
        }
        Verdict::Full
    }
}

fn fault_key(code: i32, at: usize, data: usize) -> usize {
    let mut key = at as u64;
    key = key.rotate_left(21) ^ u64::from(code as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    key = key.rotate_left(21) ^ (data as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (key | 1) as usize
}

fn is_power_of_ten(mut n: u32) -> bool {
    while n >= 10 && n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

static REPEATS: Repeats = Repeats::new();

/// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs
/// lack. Does their job instead: `clzero` (`0f 01 fc`) zeroes the 64-byte
/// line at `rax`; `monitorx`/`mwaitx` (`0f 01 fa`/`fb`) are wait hints, so
/// a spin loop around them works with mwaitx as a yield.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes valid exception pointers; the faulting
    // instruction's bytes are readable, as the CPU just fetched them.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        let code = context.Rip as *const u8;
        match code.cast::<[u8; 3]>().read_unaligned() {
            [0x0f, 0x01, 0xfc] => ((context.Rax & !63) as *mut u8).write_bytes(0, 64),
            [0x0f, 0x01, 0xfa] => {}
            [0x0f, 0x01, 0xfb] => std::thread::yield_now(),
            _ => {
                // Only bytes inside the faulting instruction's page are read: the next page may
                // not be mapped.
                let room = 0x1000 - (context.Rip as usize & 0xfff);
                let mut bytes = [0u8; 32];
                let n = room.min(bytes.len());
                std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
                if let Some(pass) = clwb_loop(&bytes[..n]) {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    let base = gpr(context, pass.base);
                    *base = if *base <= limit {
                        base.wrapping_add(((limit - *base) / 64 + 1) * 64)
                    } else {
                        base.wrapping_add(64)
                    };
                    let flags = cmp_flags(*base, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    return true;
                }
                if n >= 15
                    && let Some(len) = clwb_len(bytes[..15].try_into().unwrap_or([0; 15]))
                {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    return true;
                }
                let Some(len) = sse4a(code, &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: [u8; 15]) -> Option<usize> {
    let at = if code[1] & 0xf0 == 0x40 { 2 } else { 1 };
    if code[0] != 0x66 || code[at] != 0x0f || code[at + 1] != 0xae {
        return None;
    }
    let modrm = code[at + 2];
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = code[len] & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The general register numbered `n` as instructions encode it.
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length.
unsafe fn sse4a(code: *const u8, xmm: &mut [M128A; 16]) -> Option<usize> {
    // SAFETY: the caller's code bytes are readable up to the instruction's end.
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    let (rex, at) = if b(1) & 0xf0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if !matches!(prefix, 0x66 | 0xf2) || b(at) != 0x0f || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = b(at + 1) == 0x78;
    let (fields, len) = if immediate {
        ((b(at + 3), b(at + 4)), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 { xmm[src].Low } else { xmm[src].High as u64 };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

/// Known benign title `int3` assertion sites whose `int3; jmp short` (`0xcc 0xeb`)
/// sequence recovers cleanly when stepped over (`09-darner` `ab62c477`).
/// ButterCreme names the prepared image `larp-image-<hash16>.dll`.
const BENIGN_ASSERTS: &[(&str, &str)] = &[
    ("larp-image-b99f876b74d4a77f", "+0x2279daa"),
];

/// Whether the byte following `int3` begins a recovery jump (`jmp rel8`, `jmp rel32`,
/// `mov`, `xor`, etc.) when `LARP_SKIP_TITLE_ASSERTS=1` is explicitly enabled.
fn goes_on_after(next: u8) -> bool {
    matches!(next, 0xeb | 0xe9)
}

/// Steps past a known benign title watchdog `int3` (`0xcc 0xeb`) before fatal
/// reporting, preventing 1-minute soft-hang watchdog kills during long shader
/// compiles (`+0x2279daa`).
///
/// # Safety
/// `info` is a live `EXCEPTION_POINTERS` delivered by Windows VEH.
unsafe fn skip_title_assert(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: `info` and its record/context pointers are valid for the VEH call.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT {
        return false;
    }
    let at = context.Rip as usize;
    if !readable(at, 2) {
        return false;
    }
    // SAFETY: `readable(at, 2)` confirmed `[at, at + 2)` is committed readable memory.
    let code = unsafe { [*(at as *const u8), *((at + 1) as *const u8)] };
    if code[0] != 0xcc {
        return false;
    }
    let Some(site) = module_of(at) else {
        return false;
    };
    let known = code[1] == 0xeb
        && BENIGN_ASSERTS
            .iter()
            .any(|(image, offset)| site.starts_with(image) && site.ends_with(offset));
    let forced = !known
        && goes_on_after(code[1])
        && site.starts_with("larp-image-")
        && std::env::var_os("LARP_SKIP_TITLE_ASSERTS").is_some_and(|v| v == "1");
    if !known && !forced {
        return false;
    }
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(
            site = %site,
            bytes = format_args!("{:#04x} {:#04x}", code[0], code[1]),
            known,
            "crash: stepped over recoverable title int3 watchdog assert"
        );
    }
    context.Rip = (at as u64).wrapping_add(1);
    true
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // an instruction of the console's CPU this one lacks: emulated, the title goes on
    // SAFETY: the system passes valid exception pointers.
    if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: the faulting thread's context, for the exception being dispatched.
        let r = unsafe { crate::console_insn::emulate(&mut *(*info).ContextRecord) };
        if r != 0 {
            return r;
        }
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { skip_title_assert(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // Opt-in parachute mission null-receiver guard (`LARP_PARACHUTE_GUARD=1`, `01-vodka`).
    // SAFETY: the system passes valid exception pointers.
    if unsafe { crate::parachute_guard::recover(&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: as above.
    let (code, at, data) = unsafe {
        let record = &*(*info).ExceptionRecord;
        let data = if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2 {
            record.ExceptionInformation[1]
        } else {
            0
        };
        (record.ExceptionCode, record.ExceptionAddress as usize, data)
    };
    if FATAL.contains(&code) {
        // SAFETY: `info` points to live exception record and context for this VEH call.
        unsafe { crate::fixup_miss::report(&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
        match REPEATS.note(fault_key(code, at, data)) {
            // SAFETY: as above.
            Verdict::Full => unsafe { report("first-chance exception", info, false) },
            Verdict::Count(n) => eprintln!(
                "larp: first-chance exception {:#010x} at {} again: {n} times so far (the full report is said {FULL_REPORTS} times for one fault at one place)",
                code as u32,
                locate(at)
            ),
            Verdict::Nothing => {}
        }
        // SAFETY: as above.
        if unsafe { writes_zero(&*(*info).ExceptionRecord) } && stacks_at_kill() {
            crate::stacks::dump_stacks();
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// A write to address 0: how the title kills itself on purpose. Its
/// watchdog (`hooks::HEARTBEAT`) writes there 30 s after the frame loop
/// stops (`+0x23cf683`).
fn writes_zero(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> bool {
    record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == 1
        && record.ExceptionInformation[1] == 0
}

/// `LARP_STACKS_AT_KILL=1`: on the first such write, every other thread's
/// stack, to name what the frame loop was stuck in.
fn stacks_at_kill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    *ON.get_or_init(|| std::env::var_os("LARP_STACKS_AT_KILL").is_some_and(|v| v == "1"))
        && !DONE.swap(true, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn default_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true) };
    // SAFETY: as above.
    unsafe { dump(info) };
}

/// Writes a memory dump next to the crash log (`LARP_CRASH_DUMP`, see
/// [`crate::crash_dump`]) and logs where it landed (`#6188`).
///
/// # Safety
/// See [`report_unhandled`].
unsafe fn dump(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    let line = match unsafe { crate::crash_dump::write(info) } {
        Ok((path, size)) => format!("larp: memory dump written: {} ({} MB)", path.display(), size >> 20),
        Err(why) => format!("larp: no memory dump: {why}"),
    };
    eprintln!("{line}");
    append_to_log(&line);
}

/// The bytes at `at` as hex, as many as the longest x86 instruction (15),
/// but none past the end of `at`'s page: the next page may not be mapped.
/// For an instruction the CPU refused, they name it (`0f 01 fd` is
/// `rdpru`), which the address alone does not.
///
/// # Safety
/// `at`'s page is readable.
unsafe fn instruction_bytes(at: usize) -> String {
    let n = (0x1000 - (at & 0xfff)).min(15);
    // SAFETY: `n` bytes from `at` stay inside its page, which the caller
    // says is readable.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, n) };
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

/// Reads a `u32` only when `[at, at + 4)` is committed readable memory.
fn read_u32_if_readable(at: usize) -> Option<u32> {
    if at == 0 || !readable(at, size_of::<u32>()) {
        return None;
    }
    // SAFETY: `[at, at + 4)` is committed readable memory per `readable`.
    Some(unsafe { (at as *const u32).read_unaligned() })
}

/// Reads a `usize` only when `[at, at + size_of::<usize>())` is committed
/// readable memory.
fn read_usize_if_readable(at: usize) -> Option<usize> {
    if at == 0 || !readable(at, size_of::<usize>()) {
        return None;
    }
    // SAFETY: `[at, at + size_of::<usize>())` is committed readable memory per `readable`.
    Some(unsafe { (at as *const usize).read_unaligned() })
}

/// Reads a NUL-terminated byte string up to `max_len` bytes, checking
/// page-by-page with [`readable`] so dangling pointers never fault in the crash handler.
fn read_cstr_if_readable(at: usize, max_len: usize) -> Option<String> {
    if at == 0 || max_len == 0 {
        return None;
    }
    let mut cur = at;
    let mut buf = Vec::new();
    while buf.len() < max_len {
        let remain = max_len - buf.len();
        let room_in_page = 0x1000 - (cur & 0xfff);
        let take = remain.min(room_in_page);
        if !readable(cur, take) {
            return None;
        }
        // SAFETY: `[cur, cur + take)` is committed readable memory per `readable`.
        let slice = unsafe { std::slice::from_raw_parts(cur as *const u8, take) };
        if let Some(nul) = slice.iter().position(|&b| b == 0) {
            buf.extend_from_slice(&slice[..nul]);
            return Some(String::from_utf8_lossy(&buf).into_owned());
        }
        buf.extend_from_slice(slice);
        cur = cur.checked_add(take)?;
    }
    Some(format!("{}...", String::from_utf8_lossy(&buf)))
}

/// Reads the title TLS block's `+0x180..+0x1d0` diagnostic words only when
/// `block` is committed readable memory.
fn read_tls_block_words_at(block: usize) -> Option<(usize, [u64; 10])> {
    if block == 0 || block.checked_add(0x1D0).is_none() || !readable(block, 0x1D0) {
        return None;
    }
    let mut words = [0u64; 10];
    for (i, word) in words.iter_mut().enumerate() {
        // SAFETY: `[block, block + 0x1D0)` is committed readable memory per `readable`.
        *word = unsafe { ((block + 0x180 + i * 8) as *const u64).read_unaligned() };
    }
    Some((block, words))
}

/// Whether `len` bytes at `address` are committed memory that reads do not
/// fault on (no guard page, some access), queried via `VirtualQuery`.
pub(crate) fn readable(address: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let mut at = address;
    while at < end {
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: reads the address space's bookkeeping, not `at` itself.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0
            || info.State != MEM_COMMIT
            || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
            || info.Protect & 0xff == 0
        {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

/// MSVC's code for a C++ `throw`, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// What a C++ throw threw: the decorated name of its type, then its value
/// where that names the cause (an integer, e.g. an HRESULT; a standard
/// exception's message).
///
/// # Safety
/// `p` are the parameters of a live MSVC throw (`p[0]` the magic).
unsafe fn thrown(p: &[usize]) -> Option<String> {
    if p.len() < 4 || p[0] != CPP_MAGIC || p[2] == 0 || p[3] == 0 {
        return None;
    }
    const MAX_CATCHABLE_TYPES: usize = 64;
    let rva = |at: usize| -> Option<usize> {
        let value = read_u32_if_readable(at)? as usize;
        (value != 0).then_some(value)
    };
    let types = p[3].checked_add(rva(p[2].checked_add(12)?)?)?;
    let count = read_u32_if_readable(types)? as usize;
    if count == 0 || count > MAX_CATCHABLE_TYPES {
        return None;
    }
    let name = |i: usize| -> Option<String> {
        let entry = types.checked_add(4usize.checked_add(i.checked_mul(4)?)?)?;
        let catchable = p[3].checked_add(rva(entry)?)?;
        let descriptor = p[3].checked_add(rva(catchable.checked_add(4)?)?)?;
        let at = descriptor.checked_add(16)?;
        read_cstr_if_readable(at, 256)
    };
    let first = name(0)?;
    let value = match first.as_str() {
        ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
            if let Some(value) = read_u32_if_readable(p[1]) {
                format!(" = {value:#010x}")
            } else {
                String::new()
            }
        }
        _ if (0..count).any(|i| name(i).as_deref() == Some(".?AVexception@std@@")) => {
            if let Some(at) = (p[1] != 0).then(|| p[1].checked_add(size_of::<usize>())).flatten()
                && let Some(message) = read_usize_if_readable(at)
                && let Some(text) = read_cstr_if_readable(message, 512)
            {
                format!(": {text}")
            } else {
                String::new()
            }
        }
        _ => String::new(),
    };
    Some(format!("{first}{value}"))
}

/// Retail 1.0.2.1 title image prefix (`larp-image-<blake3[..16]>.dll`).
const RETAIL_IMAGE_PREFIX: &str = "larp-image-b99f876b74d4a77f";

/// Guard so sibling thread stacks are dumped at most once for a title watchdog abort.
static WATCHDOG_STACKS_DUMPED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Recognizes the retail 1.0.2.1 title's hang watchdog abort (`08-victory-xmem`):
/// deliberate store to address 0 after 30 s without a frame heartbeat or a 300 s
/// watched entry (`+0x2215c35`, `+0x2215da9`, `+0x23cf683`).
fn title_watchdog_reason(
    module: &str,
    offset: usize,
    code: &[u8],
    written: Option<usize>,
    rbx: u64,
    rbp: u64,
) -> Option<String> {
    const STORE_TO_ZERO: [u8; 7] = [0xc7, 0x04, 0x25, 0, 0, 0, 0];
    let value: u32 = match offset {
        0x23c_f683 => 0x4d8b_d421,
        0x221_5c35 | 0x221_5da9 => 0,
        _ => return None,
    };
    if written != Some(0) {
        return None;
    }
    let lower = module.to_ascii_lowercase();
    if !lower.starts_with(RETAIL_IMAGE_PREFIX) && lower != "game_scarlett_master.exe" {
        return None;
    }
    let mut expected = [0u8; 11];
    expected[..7].copy_from_slice(&STORE_TO_ZERO);
    expected[7..].copy_from_slice(&value.to_le_bytes());
    if !code.starts_with(&expected) {
        return None;
    }
    let why = if rbx == 0 && rbp == 0 {
        "no frame heartbeat for 30 s".to_owned()
    } else {
        format!("a watched entry 300 s old (countdown {rbp})")
    };
    let during = if value != 0 {
        ", via the GPU wait handler (+0x23cf6a0)"
    } else {
        ""
    };
    Some(format!(
        "title hang watchdog: {why}{during}; the cause is the thread that stopped, not this one"
    ))
}

/// Checks whether recent title output indicates corrupt `packs.rpf` reads (`01-vodka #927`).
fn packs_rpf_hint(title_log: &str) -> Option<&'static str> {
    let lower = title_log.to_ascii_lowercase();
    if lower.contains("packs.rpf") && (lower.contains("error") || lower.contains("fail") || lower.contains("corrupt")) {
        Some("hint: recent title output reported packs.rpf read failures — verify your game files and try again")
    } else {
        None
    }
}

/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    let p = record.ExceptionInformation;
    let watchdog = if code == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && p[0] == 1
        && readable(at, 11)
        && let Some(site) = module_of(at)
        && let Some((module, off_hex)) = site.split_once("+0x")
        && let Ok(offset) = usize::from_str_radix(off_hex, 16)
    {
        // SAFETY: `readable(at, 11)` confirmed `[at, at + 11)` is committed readable memory.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 11) };
        title_watchdog_reason(module, offset, bytes, Some(p[1]), context.Rbx, context.Rbp)
    } else {
        None
    };
    let detail = if code == EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        // SAFETY: a live MSVC throw, guarded by `readable`.
        match unsafe { thrown(&p) } {
            Some(thrown) => format!(" (C++ {thrown} thrown)"),
            None => " (C++ exception metadata unavailable)".into(),
        }
    } else if (code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION) && readable(at, 1) {
        // SAFETY: `at`'s page is readable, checked above.
        format!(" (code {})", unsafe { instruction_bytes(at) })
    } else {
        String::new()
    };
    // Printed line by line (a fault while unwinding must not lose the
    // lines before it), and kept for the file.
    let mut text = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        text.push_str(&l);
        text.push('\n');
    };
    line(format!(
        "larp: {what} {:#010x} at {}{detail}",
        code as u32,
        locate(at)
    ));
    if let Some(why) = &watchdog {
        line(format!("  {why}"));
    }
    // A crash a refused commit may explain: the refusal and the system's
    // commit, with what the player can do, before the frames too (`W9A-9`).
    if to_file && let Some(note) = commit_note(record) {
        for l in note.lines() {
            line(l.to_owned());
        }
    }
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.Rax,
        context.Rbx,
        context.Rcx,
        context.Rdx,
        context.Rsi,
        context.Rdi,
        context.Rsp,
        context.Rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.R8,
        context.R9,
        context.R10,
        context.R11,
        context.R12,
        context.R13,
        context.R14,
        context.R15
    ));
    for (i, pc) in unwind(*context).into_iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    // A breakpoint is a title assertion. One of them fires on a pointer
    // read from the thread's static block (the texture-request job's lists
    // at +0x188 to +0x1C8): the words
    // there say how wide the write that spoiled it was.
    if code as u32 == 0x8000_0003 {
        // SAFETY: reads the calling thread's title static TLS block via direct inline TEB
        // slots (supporting both manual large-page mapping and OS loader TLS).
        let block = unsafe { crate::tls::current_title_tls_block() };
        if let Some((block, words)) = read_tls_block_words_at(block) {
            let formatted: Vec<String> = words.iter().map(|w| format!("{w:#x}")).collect();
            line(format!(
                "  the title's thread-local block at {block:#x}, +0x180 to +0x1c8: {}",
                formatted.join(" ")
            ));
            #[cfg(feature = "diagnostics")]
            line(crate::tls_watch::at_assertion(block));
        }
    }
    if watchdog.is_some()
        && !WATCHDOG_STACKS_DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        eprintln!("larp: title hang watchdog triggered; every thread's stack:");
        crate::stacks::dump_stacks();
    }
    if to_file {
        let said = title_output();
        if let Some(hint) = packs_rpf_hint(&said) {
            line(format!("  {hint}"));
        }
        eprint!("{said}");
        text.push_str(&said);
        append_to_log(&text);
    }
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
pub(crate) fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// [`unwind`] for any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    while frames.len() < MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            // A function that keeps a frame register is unwound through it:
            // RtlVirtualUnwind reads the stack at that register. Walking a
            // thread that was stopped anywhere (`stacks::dump_stacks`), the
            // register can hold anything, and the read faulted inside ntdll.
            // Stop where it does not point into this thread's stack.
            // SAFETY: `entry` is the table entry the lookup gave for `image`;
            // its unwind information lies in that image, the frame register
            // in the low four bits of its fourth byte.
            let frame_register = unsafe {
                let info = image as usize + (*entry).Anonymous.UnwindInfoAddress as usize;
                (info as *const u8).add(3).read() & 0x0F
            };
            if frame_register != 0 {
                let value = register(context, frame_register) as usize;
                if value < low || value >= high {
                    break;
                }
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// The general register an unwind code numbers `n` (0 rax .. 15 r15).
fn register(context: &CONTEXT, n: u8) -> u64 {
    match n {
        1 => context.Rcx,
        2 => context.Rdx,
        3 => context.Rbx,
        4 => context.Rsp,
        5 => context.Rbp,
        6 => context.Rsi,
        7 => context.Rdi,
        8 => context.R8,
        9 => context.R9,
        10 => context.R10,
        11 => context.R11,
        12 => context.R12,
        13 => context.R13,
        14 => context.R14,
        15 => context.R15,
        _ => context.Rax,
    }
}

/// [`unwind_into`] over a copy of a thread's stack: `copy` holds the bytes
/// from `context.Rsp` up (`len` of them, then zeros), taken while the
/// thread was suspended. Every address the unwind data makes it read is
/// then in the copy, never in a live stack the thread may have grown or
/// left (walking live threads read reserved stack pages and faulted).
/// Registers that point into the copied range are moved into the copy; a
/// frame register that points elsewhere ends the walk.
pub(crate) fn unwind_copy(context: CONTEXT, copy: &[u8], len: usize, frames: &mut Vec<u64>) {
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    let (real_lo, buf_lo) = (context.Rsp as usize, copy.as_ptr() as usize);
    let (real_hi, buf_hi) = (real_lo + len, buf_lo + len);
    let moved = |x: u64| -> u64 {
        let x = x as usize;
        (if x >= real_lo && x < real_hi { x - real_lo + buf_lo } else { x }) as u64
    };
    let move_all = |c: &mut CONTEXT| {
        for r in [
            &mut c.Rbx, &mut c.Rbp, &mut c.Rsi, &mut c.Rdi, &mut c.R12, &mut c.R13, &mut c.R14,
            &mut c.R15,
        ] {
            *r = moved(*r);
        }
    };
    context.Rsp = buf_lo as u64;
    move_all(context);
    while frames.len() < MAX_FRAMES {
        let rsp = context.Rsp as usize;
        if rsp < buf_lo || rsp + 8 > buf_hi {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside the copy.
            context.Rip = unsafe { (rsp as *const u64).read_unaligned() };
            context.Rsp += 8;
        } else {
            // SAFETY: as in `unwind_into`.
            let frame_register = unsafe {
                let info = image as usize + (*entry).Anonymous.UnwindInfoAddress as usize;
                (info as *const u8).add(3).read() & 0x0F
            };
            if frame_register != 0 {
                let register = match frame_register {
                    1 => &mut context.Rcx,
                    2 => &mut context.Rdx,
                    3 => &mut context.Rbx,
                    5 => &mut context.Rbp,
                    6 => &mut context.Rsi,
                    7 => &mut context.Rdi,
                    8 => &mut context.R8,
                    9 => &mut context.R9,
                    10 => &mut context.R10,
                    11 => &mut context.R11,
                    12 => &mut context.R12,
                    13 => &mut context.R13,
                    14 => &mut context.R14,
                    15 => &mut context.R15,
                    _ => break,
                };
                *register = moved(*register);
                let at = *register as usize;
                if at < buf_lo || at >= buf_hi {
                    break;
                }
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy and
            // its stack registers point into `copy`, whose zeros after `len`
            // take reads past the frames copied.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
            move_all(context);
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// `module+rva`, or the bare address.
pub fn locate(address: usize) -> String {
    module_of(address).unwrap_or_else(|| format!("{address:#x}"))
}

static MANUAL_MODULES: std::sync::Mutex<Vec<(usize, usize, String)>> = std::sync::Mutex::new(Vec::new());

/// Registers a manually mapped (`V3-2.4` `MEM_LARGE_PAGES`) image range so crash
/// stack walks resolve `larp-image+0x...` even without `LoadLibraryExW`.
pub(crate) fn register_manual_module(base: usize, size: usize, name: String) {
    if let Ok(mut list) = MANUAL_MODULES.lock() {
        list.retain(|(b, _, _)| *b != base);
        list.push((base, base.saturating_add(size), name));
    }
}

pub(crate) fn unregister_manual_module(base: usize) {
    if let Ok(mut list) = MANUAL_MODULES.lock() {
        list.retain(|(b, _, _)| *b != base);
    }
}

fn module_of(address: usize) -> Option<String> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        if let Ok(list) = MANUAL_MODULES.try_lock() {
            for (base, end, name) in list.iter() {
                if address >= *base && address < *end {
                    return Some(format!("{name}+{:#x}", address - *base));
                }
            }
        }
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    Some(format!("{name}+{:#x}", address - module as usize))
}

/// The commit note ([`larp_core::commit::format_crash_note`]) for the
/// exception `record`, when a refused commit may explain it
/// ([`commit_may_explain`]).
fn commit_note(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> Option<String> {
    let failure = larp_core::commit::last_failure();
    let recorded_limit = failure.is_some_and(|f| larp_core::commit::is_commitment_limit_code(Some(f.os_error)));
    let reserved = record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && reserved_uncommitted(record.ExceptionInformation[1]);
    if !commit_may_explain(record.ExceptionCode, reserved, recorded_limit) {
        return None;
    }
    larp_core::commit::format_crash_note(failure, larp_core::commit::system_commit_mib())
}

/// Whether a refused commit may explain an exception of `code`: one was
/// recorded in this run, the access hit memory reserved but never committed
/// (`reserved_target`: an allocation whose commit failed), or a stack could
/// not grow (a stack overflow is also what a refused commit of the next
/// stack page raises).
fn commit_may_explain(code: i32, reserved_target: bool, recorded: bool) -> bool {
    recorded || code == EXCEPTION_STACK_OVERFLOW || (code == EXCEPTION_ACCESS_VIOLATION && reserved_target)
}

/// The address space's record of the region holding `address`, or `None`
/// above the process's address space.
fn query(address: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// Whether `address` is memory reserved but never committed.
fn reserved_uncommitted(address: usize) -> bool {
    query(address).is_some_and(|info| info.State == windows_sys::Win32::System::Memory::MEM_RESERVE)
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> String {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_IMAGE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let Some(info) = query(address) else {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    };
    let protect = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => match info.Protect & 0xff {
            PAGE_NOACCESS => "no access".into(),
            PAGE_READONLY => "read-only".into(),
            PAGE_READWRITE => "read-write".into(),
            PAGE_WRITECOPY => "copy-on-write".into(),
            PAGE_EXECUTE => "execute-only".into(),
            PAGE_EXECUTE_READ => "read-execute".into(),
            PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
            PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
            _ => format!("protection {:#x}", info.Protect),
        },
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE => format!("{protect}, in {module}"),
        _ => protect,
    }
}

#[cfg(test)]
mod w9_commit_tests {
    use super::*;

    #[test]
    fn a_commit_note_is_for_crashes_a_refused_commit_may_explain() {
        for code in [EXCEPTION_ACCESS_VIOLATION, EXCEPTION_STACK_OVERFLOW, EXCEPTION_BREAKPOINT] {
            assert!(commit_may_explain(code, false, true), "{code:#x}");
        }
        assert!(commit_may_explain(EXCEPTION_STACK_OVERFLOW, false, false));
        assert!(commit_may_explain(EXCEPTION_ACCESS_VIOLATION, true, false));
        assert!(!commit_may_explain(EXCEPTION_ACCESS_VIOLATION, false, false));
        assert!(!commit_may_explain(EXCEPTION_BREAKPOINT, true, false));
        assert!(!commit_may_explain(EXCEPTION_ILLEGAL_INSTRUCTION, false, false));
    }

    #[test]
    fn reserved_uncommitted_tells_a_reservation_from_committed_and_free_memory() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: reserves two pages, released below; the second is committed.
        let reserved = unsafe { VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(reserved, 0);
        // SAFETY: the second page of the reservation above.
        let committed = unsafe { VirtualAlloc((reserved + 0x1000) as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null());
        assert!(reserved_uncommitted(reserved + 0x10));
        assert_eq!(memory_at(reserved + 0x10), "reserved, never committed");
        assert!(!reserved_uncommitted(reserved + 0x1010), "a committed page");
        let local = 0u64;
        assert!(!reserved_uncommitted(std::ptr::from_ref(&local) as usize), "the stack's committed page");
        assert!(!reserved_uncommitted(usize::MAX - 7), "outside the address space");
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(reserved as *mut _, 0, MEM_RELEASE) };
        assert!(!reserved_uncommitted(reserved + 0x10), "released: free now");
    }

    #[test]
    fn default_on_parses_off_words_cleanly() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("yes")] {
            assert!(default_on(on), "{on:?}");
        }
        for off in [Some("0"), Some("0 "), Some("OFF"), Some("false"), Some(" no")] {
            assert!(!default_on(off), "{off:?}");
        }
    }
}
