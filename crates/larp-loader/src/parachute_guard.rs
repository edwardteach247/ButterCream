//! Opt-in recovery for the Series X 1.0.2.1 parachute stage (`LARP_PARACHUTE_GUARD=1`).
//! The stage can clear its optional object before one unchecked virtual call (`0x3de5cea`).
//! Other exceptions continue through ordinary crash diagnostics.
//! Ported from `01-vodka` `ad61e45` / `Whiskey-0.1.1` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_RECORD, ReadProcessMemory, WriteProcessMemory,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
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

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Enables the opt-in recovery for one mapped Series X 1.0.2.1 image.
pub fn enable_parachute_guard(hash: &str, base: usize) -> bool {
    let enabled = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if enabled { base } else { 0 }, Ordering::Relaxed);
    enabled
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

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return false;
    }
    recover_for(base, fault, ctx)
}

fn recover_for(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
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
