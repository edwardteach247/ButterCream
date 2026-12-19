//! Retail `1.0.2.1` VEH NULL-pointer crash guards (`W11A++-14` + Wave 12 `47-clancy-larp 14749f4`):
//!
//! 1. Opt-in parachute mission null-receiver guard (`LARP_PARACHUTE_GUARD=1`, `01-vodka ad61e45`),
//!    checked FIRST ahead of generalized Script VM recovery.
//! 2. Generalized Script VM NULL-page recovery (`+0x3de5030`, `+0x3de5cea`, `+0x3de5f4f` ->
//!    `+0x3de7d66`; `62-linkoarts` + `47-clancy-larp 14749f4` `Ending::Returned` fallback when the
//!    base frame's result slot does not match caller `r15`). Default ON on verified retail 1.0.2.1;
//!    `LARP_SCRIPT_FAULT=1` disables it.
//! 3. Entity-search missing-model VEH (`+0x4aad563` read `0x8` with `r14 == 0` -> `+0x4aad5e9`;
//!    `62-linkoarts` / `47-clancy-larp`). Default ON on verified retail 1.0.2.1;
//!    `LARP_ENTITY_FAULT=1` disables it.
//!
//! Every code byte sequence is verified against the mapped image before redirecting `Rip`; any
//! mismatch fails closed to normal crash reporting.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_RECORD, ReadProcessMemory, WriteProcessMemory,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_READWRITE,
    VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const NULL_PAGE_END: usize = 0x1_0000;
const MOST_LEVELS: usize = 4096;

// --- Parachute-specific guard (`LARP_PARACHUTE_GUARD=1`, `01-vodka`) ---
const FAULT_RVA: usize = 0x3de5cea;
const DISPATCH_RVA: usize = 0x3de5e47;
const FAULT_CODE: [u8; 9] = [0x49, 0x8b, 0x3f, 0x48, 0x89, 0xf9, 0xc5, 0xf8, 0x77];
const DISPATCH_CODE: [u8; 12] = [
    0x4c, 0x8d, 0x25, 0xb2, 0xda, 0x76, 0x02, 0xe9, 0xd2, 0x37, 0, 0,
];
const PROGRAM_ID: u32 = 0x3f825ed2;
const NEXT_PC: usize = 0x1d31e;
const NEXT_CODE: [u8; 8] = [0x20, 0xa6, 0xc7, 0x7a, 0x08, 0xb2, 0xc9, 0xbd];
const SUBJECT: usize = 0x863939b8;
const METHOD_TYPE: u64 = 0x82a6;
const METHOD_SLOT: u64 = 40;
const ARG_COUNT: usize = 3;
const SLOT_BYTES: usize = size_of::<u64>();

// --- Generalized Script VM retail 1.0.2.1 constants (`47-clancy-larp 14749f4`) ---
mod script {
    use std::ops::Range;

    pub(super) const BODY: Range<usize> = 0x3de256c..0x3de9bab;
    pub(super) const THREAD_SLOT: usize = 0x58;
    pub(super) const STACK_SLOT: usize = 0x70;
    pub(super) const R15_SLOT: usize = 0x510;
    pub(super) const RETURN_SLOT: usize = 0x518;
    pub(super) const CALLED_FROM: usize = 0x3de2054;
    pub(super) const WRAPPER_SLOT: usize = 0x588;
    pub(super) const WRAPPER_RETURN: usize = 0x5188f;

    pub(super) const STATE: usize = 0x10;
    pub(super) const RUNNING: u8 = 1;
    pub(super) const RETURNED: u8 = 2;
    pub(super) const FRAME: usize = 0x48;
    pub(super) const BASE_FRAME: usize = 0x50;
    pub(super) const LOCALS: usize = 0x70;
    pub(super) const STACK: usize = 0x90;

    pub(super) const FRAME_SIZE: usize = 0x38;
    pub(super) const FRAME_ARGUMENTS: usize = 0x10;
    pub(super) const FRAME_LOCALS: usize = 0x20;

    pub(super) const TLS_CALLS: usize = 0xb28;
    pub(super) const TLS_DEPTH: usize = 0xf30;
    pub(super) const TLS_OVERFLOW: usize = 0xf34;
    pub(super) const TLS_MAX_DEPTH: i32 = 0x80;

    pub(super) const EXIT: usize = 0x3de7d66;

    pub(super) const CODE: &[(usize, &[u8])] = &[
        (0x3de256c, &[0x80, 0x79, 0x10, 0x01]),
        (0x3de25d0, &[0x4c, 0x8d, 0xad, 0x90, 0x00, 0x00, 0x00]),
        (0x3de25e1, &[0x48, 0x89, 0x6c, 0x24, 0x58, 0x4c, 0x89, 0x6c, 0x24, 0x70]),
        (
            0x3de6d1e,
            &[
                0x48, 0x8b, 0x45, 0x48, 0x48, 0x8b, 0x8d, 0x90, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x40,
                0x10, 0x48, 0x8b, 0x49, 0xf8, 0x48, 0x89, 0x08, 0x48, 0x8b, 0x45, 0x48, 0x48, 0x8b,
                0x48, 0x10,
            ],
        ),
        (
            0x3de6d3c,
            &[
                0x48, 0x83, 0xc1, 0x08, 0x48, 0x89, 0x8d, 0x90, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x48,
                0x20, 0x48, 0x89, 0x4d, 0x70, 0x48, 0x8d, 0x48, 0xc8, 0x48, 0x3b, 0x45, 0x50, 0x48,
                0x89, 0x4d, 0x48,
            ],
        ),
        (
            0x3de7c5e,
            &[
                0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00, 0x48, 0x63,
                0x80, 0x30, 0x0f, 0x00, 0x00,
            ],
        ),
        (0x3de7ca2, &[0x48, 0xc7, 0x84, 0xc1, 0x28, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
        (0x3de7cfd, &[0x8b, 0x80, 0x34, 0x0f, 0x00, 0x00]),
        (
            0x3de7d5e,
            &[
                0xff, 0xc8, 0x89, 0x01, 0xc6, 0x45, 0x10, 0x02, 0xc5, 0xf8, 0x77, 0xe8, 0x92, 0x9d,
                0x88, 0xfc,
            ],
        ),
        (
            0x3de7d6e,
            &[
                0xc5, 0xf8, 0x28, 0xb4, 0x24, 0xc0, 0x04, 0x00, 0x00, 0x48, 0x81, 0xc4, 0xd8, 0x04,
                0x00, 0x00, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f,
                0xc3,
            ],
        ),
        (0x3de9bab, &[0xcc]),
        (0x3de1f10, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30]),
        (
            0x3de2021,
            &[
                0xe8, 0x6a, 0x03, 0x00, 0x00, 0x48, 0x8b, 0x46, 0x48, 0x48, 0x8b, 0x5e, 0x50, 0x48,
                0x89, 0xf1, 0x48, 0x89, 0x46, 0x50,
            ],
        ),
        (0x3de204f, &[0xe8, 0xec, 0x04, 0x00, 0x00]),
        (
            0x3de205f,
            &[
                0x48, 0x8b, 0x86, 0x90, 0x00, 0x00, 0x00, 0x4c, 0x29, 0xf8, 0x74, 0x35, 0x80, 0x7e,
                0x10, 0x02, 0x75, 0x2f,
            ],
        ),
        (
            0x3de23c9,
            &[
                0x48, 0x8b, 0x83, 0x90, 0x00, 0x00, 0x00, 0x48, 0x89, 0x41, 0x10, 0x48, 0x8b, 0x43,
                0x70, 0x48, 0x89, 0x41, 0x18, 0x48, 0x89, 0x41, 0x20,
            ],
        ),
        (0x3de23ec, &[0x48, 0x83, 0x43, 0x70, 0x20]),
        (
            0x3de24a8,
            &[
                0x65, 0x48, 0x8b, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00, 0x8d, 0x48, 0x01, 0x48, 0x8b,
                0x12, 0x89, 0x8a, 0x30, 0x0f, 0x00, 0x00,
            ],
        ),
        (0x51872, &[0x8a, 0x5e, 0x10, 0xc6, 0x46, 0x10, 0x01]),
        (0x51888, &[0x41, 0xff, 0x92, 0x88, 0x00, 0x00, 0x00, 0x88, 0x5e, 0x10]),
    ];
}

// --- Entity-search missing-model VEH retail 1.0.2.1 constants (`62-linkoarts`) ---
mod entity {
    pub(super) const MODEL_READ: usize = 0x4aad563;
    pub(super) const MODEL_FIELD: usize = 0x8;
    pub(super) const NO_MATCH: usize = 0x4aad5e9;
    pub(super) const CODE: &[(usize, &[u8])] = &[
        (
            0x4aad3a0,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xec, 0x78,
            ],
        ),
        (0x4aad519, &[0xe8, 0x62, 0x62, 0x40, 0x00, 0x49, 0x89, 0xc7, 0x49, 0x89, 0xc6]),
        (0x4aad563, &[0x49, 0x8b, 0x4e, 0x08, 0xe8, 0x14, 0x8d, 0x30, 0x00]),
        (0x4aad5c6, &[0xff, 0xc3, 0xeb, 0x99]),
        (
            0x4aad5e9,
            &[
                0x31, 0xed, 0x89, 0xe8, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c,
                0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3,
            ],
        ),
        (0x4ab3863, &[0xe8, 0x38, 0x9b, 0xff, 0xff, 0x84, 0xc0, 0x74, 0x15]),
    ];
}

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static PARACHUTE_OPT_IN: AtomicBool = AtomicBool::new(false);

/// Arms retail `1.0.2.1` VEH NULL-pointer recovery (opt-in parachute guard when
/// `LARP_PARACHUTE_GUARD=1`, plus generalized Script VM & entity-search VEH guards).
/// Preserves the public signature exported by `larp-loader`.
pub fn enable_parachute_guard(hash: &str, base: usize) -> bool {
    let matched = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if matched { base } else { 0 }, Ordering::Release);
    let parachute = matched
        && std::env::var_os("LARP_PARACHUTE_GUARD").is_some_and(|v| v == "1");
    PARACHUTE_OPT_IN.store(parachute, Ordering::Release);
    matched
}

fn matches_image(base: usize) -> bool {
    base != 0
        && base.checked_add(FAULT_RVA).and_then(read) == Some(FAULT_CODE)
        && base.checked_add(DISPATCH_RVA).and_then(read) == Some(DISPATCH_CODE)
}

fn read<const N: usize>(address: usize) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    let mut copied = 0;
    // SAFETY: the OS checks the source range; destination is a live N-byte array.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            N,
            &mut copied,
        )
    };
    (ok != 0 && copied == N).then_some(bytes)
}

fn word(base: usize, offset: usize) -> Option<usize> {
    Some(usize::from_le_bytes(read(base.checked_add(offset)?)?))
}

fn matched_call(ctx: &CONTEXT) -> Option<(usize, usize)> {
    let program = word(ctx.Rsp as usize, 0x50)?;
    let vm = word(ctx.Rsp as usize, 0x58)?;
    let stack_pointer = vm.checked_add(0x90)?;
    if stack_pointer != ctx.R13 as usize
        || !stack_pointer.is_multiple_of(SLOT_BYTES)
        || read::<4>(program.checked_add(0x10)?)? != PROGRAM_ID.to_le_bytes()
    {
        return None;
    }
    let code = word(program, 0xe8)?;
    let pc = code.checked_add(NEXT_PC)?;
    let frame = word(vm, 0x48)?;
    if pc != ctx.Rsi as usize || word(frame, 0)? != pc || read::<8>(pc)? != NEXT_CODE {
        return None;
    }
    let top = word(stack_pointer, 0)?;
    let args = top.checked_sub(ARG_COUNT * SLOT_BYTES)?;
    if !args.is_multiple_of(SLOT_BYTES)
        || word(args, 0)? != 0
        || word(args, SLOT_BYTES)? != SUBJECT
        || word(args, 2 * SLOT_BYTES)? != 1
    {
        return None;
    }
    Some((vm, args + SLOT_BYTES))
}

fn recover_parachute(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    if !PARACHUTE_OPT_IN.load(Ordering::Acquire) {
        return false;
    }
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters != 2
        || fault.ExceptionInformation[..2] != [0, 0]
        || base.checked_add(FAULT_RVA) != Some(ctx.Rip as usize)
        || fault.ExceptionAddress as usize != ctx.Rip as usize
        || ctx.R15 != 0
        || ctx.R14 != ARG_COUNT as u64
        || ctx.Rbx != METHOD_TYPE
        || ctx.Rbp != METHOD_SLOT
        || !matches_image(base)
    {
        return false;
    }
    let Some((vm, top)) = matched_call(ctx) else {
        return false;
    };
    let mut copied = 0;
    // SAFETY: OS checks destination; `matched_call` verified faulting VM stack pointer.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            ctx.R13 as *mut _,
            (&top as *const usize).cast(),
            SLOT_BYTES,
            &mut copied,
        )
    };
    if ok == 0 || copied != SLOT_BYTES {
        return false;
    }
    ctx.Rbp = vm as u64;
    ctx.Rdi = (ARG_COUNT * SLOT_BYTES) as u64;
    ctx.Rip = (base + DISPATCH_RVA) as u64;
    true
}

// --- Pure testable memory abstraction for Script VM + Entity VEH guards ---

trait Memory {
    fn read(&self, at: usize, buf: &mut [u8]) -> bool;
    fn writable(&self, at: usize, len: usize) -> bool;
    fn write(&mut self, at: usize, bytes: &[u8]);

    fn word(&self, at: usize) -> Option<usize> {
        let mut b = [0u8; 8];
        self.read(at, &mut b).then(|| usize::from_le_bytes(b))
    }

    fn dword(&self, at: usize) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read(at, &mut b).then(|| u32::from_le_bytes(b))
    }
}

fn page_writable(address: usize) -> bool {
    // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: queries virtual memory metadata without dereferencing `address`.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && matches!(info.Protect & 0xff, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
}

struct Live;

impl Memory for Live {
    fn read(&self, at: usize, buf: &mut [u8]) -> bool {
        if at < NULL_PAGE_END || !crate::crash::readable(at, buf.len()) {
            return false;
        }
        // SAFETY: `crate::crash::readable` verified committed readable pages.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, buf.as_mut_ptr(), buf.len()) };
        true
    }

    fn writable(&self, at: usize, len: usize) -> bool {
        len > 0
            && at >= NULL_PAGE_END
            && at.checked_add(len - 1).is_some_and(|end| page_writable(at) && page_writable(end))
    }

    fn write(&mut self, at: usize, bytes: &[u8]) {
        // SAFETY: caller verified `writable(at, bytes.len())`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CallEnd {
    thread: usize,
    base_frame: usize,
    levels: usize,
    result: usize,
    locals: usize,
    resume: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum Ending {
    Unwound(CallEnd),
    /// Wave 12 (`47-clancy-larp 14749f4`): base frame result slot != caller `r15`,
    /// so end as a returned script function (`thread+0x10 = 2`, jump to `+0x3de7d66`).
    Returned { thread: usize, resume: usize },
}

fn in_script_call(
    memory: &impl Memory,
    base: usize,
    rip: usize,
    rsp: usize,
    kind: usize,
    address: usize,
) -> Option<usize> {
    if !matches!(kind, 0 | 1)
        || address >= NULL_PAGE_END
        || !script::BODY.contains(&rip.checked_sub(base)?)
    {
        return None;
    }
    let mut found = [0u8; 32];
    for &(rva, want) in script::CODE {
        let slot = found.get_mut(..want.len())?;
        if !memory.read(base.checked_add(rva)?, slot) || slot != want {
            return None;
        }
    }
    let at = |offset: usize| rsp.checked_add(offset);
    let thread = memory.word(at(script::THREAD_SLOT)?)?;
    let mut state = [0u8];
    if thread < NULL_PAGE_END
        || memory.word(at(script::STACK_SLOT)?)? != thread.checked_add(script::STACK)?
        || !memory.read(thread + script::STATE, &mut state)
        || state[0] != script::RUNNING
        || memory.word(at(script::RETURN_SLOT)?)? != base.checked_add(script::CALLED_FROM)?
        || memory.word(at(script::WRAPPER_SLOT)?)? != base.checked_add(script::WRAPPER_RETURN)?
    {
        return None;
    }
    Some(thread)
}

fn unwound(memory: &impl Memory, base: usize, rsp: usize, thread: usize) -> Option<CallEnd> {
    let at = |offset: usize| rsp.checked_add(offset);
    let frame = memory.word(thread + script::FRAME)?;
    let base_frame = memory.word(thread + script::BASE_FRAME)?;
    let depth = frame.checked_sub(base_frame)?;
    let levels = depth / script::FRAME_SIZE + 1;
    if base_frame < NULL_PAGE_END || depth % script::FRAME_SIZE != 0 || levels > MOST_LEVELS {
        return None;
    }
    let result = memory.word(base_frame + script::FRAME_ARGUMENTS)?;
    let top = memory.word(thread + script::STACK)?;
    if result < NULL_PAGE_END || result != memory.word(at(script::R15_SLOT)?)? || result > top {
        return None;
    }
    let locals = memory.word(base_frame + script::FRAME_LOCALS)?;
    let fields = [script::FRAME, script::BASE_FRAME, script::LOCALS, script::STACK];
    if !memory.writable(result, 8)
        || !memory.writable(thread + script::STATE, 1)
        || !fields.iter().all(|&f| memory.writable(thread + f, 8))
    {
        return None;
    }
    Some(CallEnd {
        thread,
        base_frame,
        levels,
        result,
        locals,
        resume: base.checked_add(script::EXIT)?,
    })
}

fn script_ending(
    memory: &impl Memory,
    base: usize,
    rip: usize,
    rsp: usize,
    kind: usize,
    address: usize,
) -> Option<Ending> {
    let thread = in_script_call(memory, base, rip, rsp, kind, address)?;
    if let Some(end) = unwound(memory, base, rsp, thread) {
        return Some(Ending::Unwound(end));
    }
    if !memory.writable(thread.checked_add(script::STATE)?, 1) {
        return None;
    }
    Some(Ending::Returned { thread, resume: base.checked_add(script::EXIT)? })
}

fn pop_tls_calls(memory: &mut impl Memory, tls: usize, levels: usize) {
    for _ in 0..levels {
        let Some(depth) = memory.dword(tls + script::TLS_DEPTH).map(|d| d as i32) else {
            return;
        };
        if !(1..=script::TLS_MAX_DEPTH).contains(&depth) {
            return;
        }
        let slot = tls + script::TLS_CALLS + ((depth - 1) as usize) * 8;
        if memory.writable(slot, 8) {
            memory.write(slot, &0u64.to_le_bytes());
        }
        let overflow = memory.dword(tls + script::TLS_OVERFLOW).unwrap_or(0);
        if overflow > 0 {
            if memory.writable(tls + script::TLS_OVERFLOW, 4) {
                memory.write(tls + script::TLS_OVERFLOW, &(overflow - 1).to_le_bytes());
            }
        } else if memory.writable(tls + script::TLS_DEPTH, 4) {
            memory.write(tls + script::TLS_DEPTH, &(depth - 1).to_le_bytes());
        }
    }
}

fn apply_script_ending(ending: &Ending, memory: &mut impl Memory, tls: usize) -> (usize, usize, &'static str) {
    match ending {
        Ending::Unwound(end) => {
            memory.write(end.result, &0usize.to_le_bytes());
            memory.write(end.thread + script::STACK, &(end.result + 8).to_le_bytes());
            memory.write(end.thread + script::LOCALS, &end.locals.to_le_bytes());
            memory.write(end.thread + script::FRAME, &(end.base_frame - script::FRAME_SIZE).to_le_bytes());
            if tls >= NULL_PAGE_END {
                pop_tls_calls(memory, tls, end.levels);
            }
            memory.write(end.thread + script::STATE, &[script::RETURNED]);
            (end.resume, end.levels, "unwound")
        }
        Ending::Returned { thread, resume } => {
            memory.write(thread + script::STATE, &[script::RETURNED]);
            (*resume, 0, "as a returned function")
        }
    }
}

fn recover_script_vm(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    static ENDED: AtomicU64 = AtomicU64::new(0);
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || fault.NumberParameters < 2 {
        return false;
    }
    if *OFF.get_or_init(|| std::env::var("LARP_SCRIPT_FAULT").is_ok_and(|v| v.trim() == "1")) {
        return false;
    }
    let rip = ctx.Rip as usize;
    let (kind, address) = (fault.ExceptionInformation[0], fault.ExceptionInformation[1]);
    let Some(ending) = script_ending(&Live, base, rip, ctx.Rsp as usize, kind, address) else {
        return false;
    };
    // SAFETY: queries current thread's mapped title TLS block pointer (or 0 if none).
    let tls = unsafe { crate::tls::current_title_tls_block() }.map_or(0, |p| p as usize);
    let (resume, levels, how) = apply_script_ending(&ending, &mut Live, tls);
    ctx.Rip = resume as u64;
    let n = ENDED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let access = if kind == 1 { "wrote" } else { "read" };
        let rva = rip.saturating_sub(base);
        tracing::warn!(
            at = format_args!("title+{rva:#x}"),
            address = format_args!("{address:#x}"),
            ended = n,
            levels,
            how,
            "script: a script {access} through a null object in a call the game made: \
             call ended ({how}) and the game continues (LARP_SCRIPT_FAULT=1 ends the run instead)"
        );
    }
    true
}

fn entity_model_no_match(
    memory: &impl Memory,
    base: usize,
    rip: usize,
    r14: usize,
    kind: usize,
    address: usize,
) -> Option<usize> {
    if kind != 0
        || r14 != 0
        || address != entity::MODEL_FIELD
        || rip != base.checked_add(entity::MODEL_READ)?
    {
        return None;
    }
    let mut found = [0u8; 32];
    for &(rva, want) in entity::CODE {
        let slot = found.get_mut(..want.len())?;
        if !memory.read(base.checked_add(rva)?, slot) || slot != want {
            return None;
        }
    }
    base.checked_add(entity::NO_MATCH)
}

fn recover_entity_missing_model(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    static PASSED: AtomicU64 = AtomicU64::new(0);
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || fault.NumberParameters < 2 {
        return false;
    }
    if *OFF.get_or_init(|| std::env::var("LARP_ENTITY_FAULT").is_ok_and(|v| v.trim() == "1")) {
        return false;
    }
    let rip = ctx.Rip as usize;
    let (kind, address) = (fault.ExceptionInformation[0], fault.ExceptionInformation[1]);
    let Some(no_match) = entity_model_no_match(&Live, base, rip, ctx.R14 as usize, kind, address) else {
        return false;
    };
    ctx.Rip = no_match as u64;
    let n = PASSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            at = format_args!("title+{:#x}", rip.saturating_sub(base)),
            address = format_args!("{address:#x}"),
            passed = n,
            "entity: entity search read missing model (r14=0); treated as no match \
             (LARP_ENTITY_FAULT=1 ends the run instead)"
        );
    }
    true
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // Keep opt-in parachute mission guard strictly ahead of generalized Script VM recovery.
    if recover_parachute(base, fault, ctx) {
        return true;
    }
    if recover_script_vm(base, fault, ctx) {
        return true;
    }
    recover_entity_missing_model(base, fault, ctx)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const BASE: usize = 0x1_4000_0000;
    const RSP: usize = 0x2000_0000;
    const THREAD: usize = 0x3000_0000;
    const BASE_FRAME: usize = 0x4000_0100;
    const RESULT: usize = 0x5000_0000;
    const TLS: usize = 0x6000_0000;

    struct Synthetic {
        bytes: BTreeMap<usize, u8>,
    }

    impl Synthetic {
        fn new() -> Self {
            Self { bytes: BTreeMap::new() }
        }

        fn set(&mut self, at: usize, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.bytes.insert(at + i, b);
            }
        }

        fn set_word(&mut self, at: usize, val: usize) {
            self.set(at, &val.to_le_bytes());
        }

        fn of_script_call(levels: usize) -> Self {
            let mut m = Self::new();
            for &(rva, code) in script::CODE {
                m.set(BASE + rva, code);
            }
            let frame = BASE_FRAME + (levels - 1) * script::FRAME_SIZE;
            m.set_word(RSP + script::THREAD_SLOT, THREAD);
            m.set_word(RSP + script::STACK_SLOT, THREAD + script::STACK);
            m.set_word(RSP + script::R15_SLOT, RESULT);
            m.set_word(RSP + script::RETURN_SLOT, BASE + script::CALLED_FROM);
            m.set_word(RSP + script::WRAPPER_SLOT, BASE + script::WRAPPER_RETURN);
            m.set(THREAD + script::STATE, &[script::RUNNING]);
            m.set_word(THREAD + script::FRAME, frame);
            m.set_word(THREAD + script::BASE_FRAME, BASE_FRAME);
            m.set_word(THREAD + script::LOCALS, 0x7777);
            m.set_word(THREAD + script::STACK, RESULT + 16);
            m.set_word(BASE_FRAME + script::FRAME_ARGUMENTS, RESULT);
            m.set_word(BASE_FRAME + script::FRAME_LOCALS, 0x8888);
            m.set_word(RESULT, 0xDEAD_BEEF);
            m.set(TLS + script::TLS_DEPTH, &(levels as u32).to_le_bytes());
            m.set(TLS + script::TLS_OVERFLOW, &0u32.to_le_bytes());
            for i in 0..levels {
                m.set_word(TLS + script::TLS_CALLS + i * 8, 0xAAAA + i);
            }
            m
        }

        fn of_entity_code() -> Self {
            let mut m = Self::new();
            for &(rva, code) in entity::CODE {
                m.set(BASE + rva, code);
            }
            m
        }
    }

    impl Memory for Synthetic {
        fn read(&self, at: usize, buf: &mut [u8]) -> bool {
            for (i, dst) in buf.iter_mut().enumerate() {
                let Some(&b) = self.bytes.get(&(at + i)) else {
                    return false;
                };
                *dst = b;
            }
            true
        }

        fn writable(&self, at: usize, len: usize) -> bool {
            at >= NULL_PAGE_END && (0..len).all(|i| self.bytes.contains_key(&(at + i)))
        }

        fn write(&mut self, at: usize, bytes: &[u8]) {
            self.set(at, bytes);
        }
    }

    #[test]
    fn script_vm_unwinds_and_falls_back_to_returned_when_r15_differs() {
        for (rva, kind, addr) in [(0x3de5030, 0, 0x2c), (0x3de5cea, 0, 0), (0x3de5f4f, 1, 0x8)] {
            let mut m = Synthetic::of_script_call(3);
            let end = script_ending(&m, BASE, BASE + rva, RSP, kind, addr).expect("unwound");
            assert!(matches!(end, Ending::Unwound(ref c) if c.levels == 3 && c.resume == BASE + script::EXIT));
            let (resume, levels, how) = apply_script_ending(&end, &mut m, TLS);
            assert_eq!((resume, levels, how), (BASE + script::EXIT, 3, "unwound"));
            assert_eq!(m.word(RESULT), Some(0));
            assert_eq!(m.word(THREAD + script::STACK), Some(RESULT + 8));
            assert_eq!(m.word(THREAD + script::LOCALS), Some(0x8888));
            assert_eq!(m.word(THREAD + script::FRAME), Some(BASE_FRAME - script::FRAME_SIZE));
            assert_eq!(m.dword(TLS + script::TLS_DEPTH), Some(0));
            let mut st = [0u8];
            assert!(m.read(THREAD + script::STATE, &mut st) && st[0] == script::RETURNED);
        }

        // Wave 12 (`47-clancy-larp 14749f4`): base frame result slot != caller r15 -> Ending::Returned.
        let mut fallback = Synthetic::of_script_call(1);
        fallback.set_word(RSP + script::R15_SLOT, 0x6000_0030);
        let end = script_ending(&fallback, BASE, BASE + 0x3de5030, RSP, 0, 0x2c).expect("returned fallback");
        assert_eq!(end, Ending::Returned { thread: THREAD, resume: BASE + script::EXIT });
        let (resume, levels, how) = apply_script_ending(&end, &mut fallback, TLS);
        assert_eq!((resume, levels, how), (BASE + script::EXIT, 0, "as a returned function"));
        let mut st = [0u8];
        assert!(fallback.read(THREAD + script::STATE, &mut st) && st[0] == script::RETURNED);

        // Wrong wrapper return address or non-null-page address must fail closed.
        let mut bad = Synthetic::of_script_call(1);
        assert!(script_ending(&bad, BASE, BASE + 0x3de5030, RSP, 0, NULL_PAGE_END).is_none());
        bad.set_word(RSP + script::WRAPPER_SLOT, BASE + 0x10);
        assert!(script_ending(&bad, BASE, BASE + 0x3de5030, RSP, 0, 0x2c).is_none());
    }

    #[test]
    fn entity_missing_model_redirects_to_no_match_and_fails_closed_on_mismatch() {
        let mut m = Synthetic::of_entity_code();
        assert_eq!(
            entity_model_no_match(&m, BASE, BASE + entity::MODEL_READ, 0, 0, entity::MODEL_FIELD),
            Some(BASE + entity::NO_MATCH)
        );
        assert_eq!(entity_model_no_match(&m, BASE, BASE + entity::MODEL_READ, 1, 0, 8), None);
        assert_eq!(entity_model_no_match(&m, BASE, BASE + entity::MODEL_READ, 0, 1, 8), None);
        assert_eq!(entity_model_no_match(&m, BASE, BASE + entity::MODEL_READ, 0, 0, 0x10), None);
        // Corrupt one code byte -> fail closed.
        m.set(BASE + entity::MODEL_READ, &[0x90]);
        assert_eq!(entity_model_no_match(&m, BASE, BASE + entity::MODEL_READ, 0, 0, 8), None);
    }
}
