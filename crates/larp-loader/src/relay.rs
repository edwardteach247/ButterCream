//! `.pdata` unwind-safe trampoline slab & 8-byte atomic relay hook engine (`FN2-ARC.1`).
//!
//! Architecture adapted cleanly in Rust from `OtherRepos/lowtide-vi`
//! (`src/hook/include/lt/hook/hook_manager.h`, `src/hook/src/{code_zone.cpp,
//! hook_manager.cpp,patch_plan.cpp}`, `GPL-3.0-or-later`).
//!
//! ```text
//! function:   jmp relay                   ; E9 rel32 over >= 5 whole prologue bytes
//! relay:      jmp qword ptr [rip + slot]  ; FF 25 disp32 -> 8-byte AtomicUsize in data region
//! original:   <iced-x86 relocated bytes>  ; RIP-relative ops & short branches fixed/widened
//!             jmp back                    ; 3E E9 rel32 (branch-hint avoids tail-call unwind)
//! probe:      save rax,rcx,rdx,r8..r11 + xmm0..5 -> call probe_enter -> restore -> jmp [rip+tramp]
//! ```
//!
//! The code region stays `PAGE_EXECUTE_READWRITE` only while installing hooks and
//! can be sealed to `PAGE_EXECUTE_READ` via [`RelayZone::seal`]. The data region
//! stays `PAGE_READWRITE` so [`AtomicRelayHook::set_mode`] and
//! [`AtomicRelayHook::set_target`] switch executing title threads via a single
//! 8-byte atomic store without ever rewriting `.text` at runtime.
//!
//! Every emitted trampoline (and optional probe thunk) registers synthetic
//! `RUNTIME_FUNCTION` + `UNWIND_INFO` entries via `RtlAddFunctionTable` (removed
//! via `RtlDeleteFunctionTable` when the zone drops), so Windows SEH, C++
//! exceptions, ETW stackwalks, and crash dumps unwind cleanly across hooks.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
use larp_titledb::HookMode;
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
    RtlAddFunctionTable, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READWRITE,
    VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::detour::DetourError;

unsafe extern "system" {
    fn RtlDeleteFunctionTable(function_table: *mut c_void) -> u8;
}

const ALLOC_GRANULARITY: usize = 0x1_0000;
const PAGE_SIZE: usize = 0x1000;
const PATCH_SIZE: usize = 5;
const PUSH_SLOT_SIZE: usize = 6;
const JUMP_BACK_SIZE: usize = 6;
const RELAY_CODE_SIZE: usize = 6;
const UNKNOWN_SIZE_LIMIT: usize = 4096;
/// Margin below 2 GiB so every byte of the zone reaches every byte of the image.
const MAX_ZONE_REACH: usize = 0x7FF0_0000;
/// Lowest and highest typical user-mode addresses scanned when searching free spans.
const USER_MIN_ADDR: usize = 0x0001_0000;
const USER_MAX_ADDR: usize = 0x7FFF_FFFE_0000;

/// Probe thunk prologue (`18` bytes): saves volatile arg GPRs + reserves `0x80`
/// bytes (`0x20` Win64 shadow space + `xmm0..xmm5`), keeping `rsp % 16 == 0`.
const PROBE_PROLOGUE: [u8; 18] = [
    0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
    0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00,
];
const PROBE_EPILOGUE: [u8; 18] = [
    0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00,
    0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58,
];
const PROBE_XMM_COUNT: usize = 6;
const PROBE_THUNK_SIZE: usize =
    PROBE_PROLOGUE.len() + PROBE_XMM_COUNT * 5 + 7 + 8 + 6 + PROBE_XMM_COUNT * 5 + PROBE_EPILOGUE.len() + 6;

/// Exact Windows x64 `UNWIND_INFO` describing [`PROBE_PROLOGUE`]:
/// version 1, prolog 18 bytes, 9 unwind-code slots (padded to 10 slots = 24 bytes).
const PROBE_UNWIND_INFO: [u8; 24] = [
    0x01, 18, 9, 0x00,
    18, 0x01, 0x10, 0x00, // UWOP_ALLOC_LARGE (OpInfo=0 -> 0x10 * 8 = 0x80)
    11, 0x02, 9, 0x02, 7, 0x02, 5, 0x02, 3, 0x02, 2, 0x02, 1, 0x02, // 7x 8-byte pushes
    0x00, 0x00,
];

/// Global Stage 0 telemetry counters for unwind-safe relay hooks.
static STAT_INSTALLED: AtomicU64 = AtomicU64::new(0);
static STAT_UNWIND_TABLES_REGISTERED: AtomicU64 = AtomicU64::new(0);
static STAT_MODE_SWITCHES: AtomicU64 = AtomicU64::new(0);
static STAT_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of global relay hook telemetry counters (Stage 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RelayStats {
    pub installed: u64,
    pub unwind_tables_registered: u64,
    pub mode_switches: u64,
    pub verify_mismatches: u64,
}

/// Returns the live Stage 0 telemetry snapshot for unwind-safe relay hooks.
#[inline]
pub fn relay_stats() -> RelayStats {
    RelayStats {
        installed: STAT_INSTALLED.load(Ordering::Relaxed),
        unwind_tables_registered: STAT_UNWIND_TABLES_REGISTERED.load(Ordering::Relaxed),
        mode_switches: STAT_MODE_SWITCHES.load(Ordering::Relaxed),
        verify_mismatches: STAT_VERIFY_MISMATCHES.load(Ordering::Relaxed),
    }
}

/// Increments the global shadow-verifier mismatch counter reported by [`relay_stats`].
#[inline]
pub fn record_verify_mismatch() {
    STAT_VERIFY_MISMATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Emits a Stage 0 telemetry log line (`target: "larp_loader::relay"`).
pub fn log_relay_stats(context: &str) -> RelayStats {
    let s = relay_stats();
    tracing::info!(
        target: "larp_loader::relay",
        context,
        installed = s.installed,
        unwind_tables_registered = s.unwind_tables_registered,
        mode_switches = s.mode_switches,
        verify_mismatches = s.verify_mismatches,
        "relay stage0 snapshot"
    );
    s
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MovedKind {
    Copy,
    RipOperand,
    Rel32,
    WidenJump,
    WidenCond,
    CallDirect,
    CallIndirect { rip_relative: bool, disp_offset: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovedInstruction {
    pub source_offset: u8,
    pub length: u8,
    pub new_length: u8,
    pub field_offset: u8,
    pub target: u64,
    kind: MovedKind,
}

/// Complete instruction-boundary & relocation plan produced by `iced-x86`.
#[derive(Debug, Clone, Default)]
pub struct RelayPatchPlan {
    pub moved_bytes: usize,
    pub trampoline_bytes: usize,
    pub first_resized_offset: usize,
    pub body_bytes: usize,
    pub body_scanned: bool,
    pub ends_flow: bool,
    pub call_returns_to_function: bool,
    pub moved: Vec<MovedInstruction>,
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

#[inline]
fn align_down(value: usize, align: usize) -> usize {
    value & !(align - 1)
}

#[inline]
fn fits_rel32(next_ip: u64, target: u64) -> bool {
    let delta = target as i128 - next_ip as i128;
    i32::try_from(delta).is_ok()
}

#[inline]
fn write_rel32(out: &mut [u8], next_ip: u64, target: u64) -> Result<(), DetourError> {
    let delta = i32::try_from(target as i128 - next_ip as i128)
        .map_err(|_| DetourError::Reach(target as usize))?;
    out[..4].copy_from_slice(&delta.to_le_bytes());
    Ok(())
}

/// Analyzes `function` with `iced-x86`, validating prologue instruction boundaries,
/// relocation support, and absence of incoming direct branches into the stolen bytes.
///
/// # Safety
/// `readable` bytes starting at `function` must be mapped readable memory.
pub unsafe fn plan_relay_patch(
    function: usize,
    known_size: usize,
    readable: usize,
) -> Result<RelayPatchPlan, DetourError> {
    let limit = if known_size != 0 {
        readable.min(known_size)
    } else {
        readable.min(UNKNOWN_SIZE_LIMIT)
    };
    if limit < PATCH_SIZE {
        return Err(DetourError::TooShort(limit));
    }
    // SAFETY: caller guarantees `limit <= readable` mapped bytes at `function`.
    let bytes = unsafe { std::slice::from_raw_parts(function as *const u8, limit) };
    plan_relay_patch_bytes(function as u64, bytes, known_size)
}

/// Pure slice-based planner used by [`plan_relay_patch`] and unit tests.
pub fn plan_relay_patch_bytes(
    function_ip: u64,
    bytes: &[u8],
    known_size: usize,
) -> Result<RelayPatchPlan, DetourError> {
    let limit = if known_size != 0 {
        bytes.len().min(known_size)
    } else {
        bytes.len().min(UNKNOWN_SIZE_LIMIT)
    };
    if limit < PATCH_SIZE {
        return Err(DetourError::TooShort(limit));
    }

    let mut plan = RelayPatchPlan::default();
    let mut decoder = Decoder::with_ip(64, &bytes[..limit], function_ip, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    let mut offset = 0usize;
    let mut resized = false;

    while offset < PATCH_SIZE {
        if plan.ends_flow {
            return Err(DetourError::TooShort(offset));
        }
        if offset >= limit || !decoder.can_decode() {
            return Err(DetourError::TooShort(offset));
        }
        decoder.decode_out(&mut instr);
        if instr.is_invalid() {
            return Err(DetourError::Split(offset));
        }
        let len = instr.len();
        let co = decoder.get_constant_offsets(&instr);
        let flow = instr.flow_control();
        let raw = &bytes[offset..offset + len];

        let (kind, new_len, field_offset, target) = match flow {
            FlowControl::IndirectCall => {
                if instr.memory_base() == iced_x86::Register::RSP {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
                let bare = raw[0] == 0xFF;
                let extended = (raw[0] & 0xF0) == 0x40 && raw.get(1) == Some(&0xFF);
                if !bare && !extended {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
                let (rip_rel, disp_off, tgt) = if instr.is_ip_rel_memory_operand() {
                    if co.displacement_size() != 4 {
                        return Err(DetourError::UnsupportedRelocation(offset));
                    }
                    (true, co.displacement_offset() as u8, instr.ip_rel_memory_address())
                } else {
                    (false, 0, 0)
                };
                let extra = usize::from(bare);
                (
                    MovedKind::CallIndirect {
                        rip_relative: rip_rel,
                        disp_offset: disp_off,
                    },
                    PUSH_SLOT_SIZE + len + extra,
                    disp_off,
                    tgt,
                )
            }
            FlowControl::Call => {
                if !co.has_immediate() || co.immediate_size() != 4 {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
                (
                    MovedKind::CallDirect,
                    PUSH_SLOT_SIZE + 5,
                    co.immediate_offset() as u8,
                    instr.near_branch_target(),
                )
            }
            FlowControl::UnconditionalBranch => {
                if !co.has_immediate() {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
                (
                    MovedKind::WidenJump,
                    JUMP_BACK_SIZE,
                    co.immediate_offset() as u8,
                    instr.near_branch_target(),
                )
            }
            FlowControl::ConditionalBranch => {
                let imm_sz = co.immediate_size();
                if imm_sz == 4 {
                    (
                        MovedKind::Rel32,
                        len,
                        co.immediate_offset() as u8,
                        instr.near_branch_target(),
                    )
                } else if imm_sz == 1 && (0x70..=0x7F).contains(&raw[0]) {
                    (
                        MovedKind::WidenCond,
                        6,
                        co.immediate_offset() as u8,
                        instr.near_branch_target(),
                    )
                } else {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
            }
            FlowControl::XbeginXabortXend => {
                return Err(DetourError::UnsupportedRelocation(offset));
            }
            _ if instr.is_ip_rel_memory_operand() => {
                if co.displacement_size() != 4 {
                    return Err(DetourError::UnsupportedRelocation(offset));
                }
                (
                    MovedKind::RipOperand,
                    len,
                    co.displacement_offset() as u8,
                    instr.ip_rel_memory_address(),
                )
            }
            _ => (MovedKind::Copy, len, 0, 0),
        };

        if new_len != len && !resized {
            resized = true;
            plan.first_resized_offset = offset;
        }
        plan.trampoline_bytes += new_len;
        plan.moved.push(MovedInstruction {
            source_offset: offset as u8,
            length: len as u8,
            new_length: new_len as u8,
            field_offset,
            target,
            kind,
        });

        plan.ends_flow = matches!(
            flow,
            FlowControl::Return
                | FlowControl::UnconditionalBranch
                | FlowControl::IndirectBranch
                | FlowControl::Exception
                | FlowControl::Interrupt
        );
        offset += len;
    }

    plan.moved_bytes = offset;
    if !resized {
        plan.first_resized_offset = plan.moved_bytes;
    }

    for (idx, m) in plan.moved.iter().enumerate() {
        let is_call = matches!(m.kind, MovedKind::CallDirect | MovedKind::CallIndirect { .. });
        if is_call {
            if idx + 1 != plan.moved.len() {
                return Err(DetourError::UnsupportedRelocation(m.source_offset as usize));
            }
            plan.call_returns_to_function = true;
        }
    }
    if !plan.ends_flow && !plan.call_returns_to_function {
        plan.trampoline_bytes += JUMP_BACK_SIZE;
    }

    let moved_begin = function_ip;
    let moved_end = function_ip + plan.moved_bytes as u64;
    let body_limit = function_ip + limit as u64;
    let mut furthest_target = 0u64;

    for m in &plan.moved {
        let is_jump = matches!(
            m.kind,
            MovedKind::Rel32 | MovedKind::WidenJump | MovedKind::WidenCond
        );
        let is_branch = is_jump || matches!(m.kind, MovedKind::CallDirect);
        if is_branch && m.target >= moved_begin && m.target < moved_end {
            return Err(DetourError::IncomingBranch(m.target as usize));
        }
        if is_jump && m.target >= moved_end && m.target < body_limit {
            furthest_target = furthest_target.max(m.target);
        }
    }

    let mut flow_open = !plan.ends_flow;
    plan.body_scanned = true;
    loop {
        if known_size != 0 {
            if offset >= limit {
                break;
            }
        } else if !flow_open && furthest_target < function_ip + offset as u64 {
            break;
        }
        if offset >= limit || !decoder.can_decode() {
            plan.body_scanned = false;
            break;
        }
        decoder.decode_out(&mut instr);
        if instr.is_invalid() {
            plan.body_scanned = false;
            break;
        }
        let flow = instr.flow_control();
        let is_direct_branch = matches!(
            flow,
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        );
        if is_direct_branch {
            let target = instr.near_branch_target();
            if target >= moved_begin && target < moved_end {
                return Err(DetourError::IncomingBranch(target as usize));
            }
            if target > furthest_target && target < body_limit {
                furthest_target = target;
            }
        }
        offset += instr.len();
        flow_open = !matches!(
            flow,
            FlowControl::Return
                | FlowControl::UnconditionalBranch
                | FlowControl::IndirectBranch
                | FlowControl::Exception
                | FlowControl::Interrupt
        );
    }
    plan.body_bytes = offset;
    Ok(plan)
}

fn emit_trampoline(
    function: &[u8],
    function_ip: u64,
    plan: &RelayPatchPlan,
    trampoline_ip: u64,
    return_slot: u64,
) -> Result<Vec<u8>, DetourError> {
    let mut out = vec![0xCCu8; plan.trampoline_bytes];
    let mut at = 0usize;
    for m in &plan.moved {
        let src = &function[m.source_offset as usize..m.source_offset as usize + m.length as usize];
        let next_ip = trampoline_ip + (at + m.new_length as usize) as u64;
        let mut dst_at = at;

        let is_call = matches!(m.kind, MovedKind::CallDirect | MovedKind::CallIndirect { .. });
        if is_call {
            let after_push = trampoline_ip + (dst_at + PUSH_SLOT_SIZE) as u64;
            if return_slot == 0 || !fits_rel32(after_push, return_slot) {
                return Err(DetourError::Reach(return_slot as usize));
            }
            out[dst_at] = 0xFF;
            out[dst_at + 1] = 0x35;
            write_rel32(&mut out[dst_at + 2..dst_at + 6], after_push, return_slot)?;
            dst_at += PUSH_SLOT_SIZE;
        }

        match m.kind {
            MovedKind::Copy => {
                out[dst_at..dst_at + src.len()].copy_from_slice(src);
            }
            MovedKind::RipOperand | MovedKind::Rel32 => {
                out[dst_at..dst_at + src.len()].copy_from_slice(src);
                let f = dst_at + m.field_offset as usize;
                write_rel32(&mut out[f..f + 4], next_ip, m.target)?;
            }
            MovedKind::WidenJump => {
                // `3E` prefix avoids Windows x64 treating this as a tail-call epilogue jump.
                out[dst_at] = 0x3E;
                out[dst_at + 1] = 0xE9;
                write_rel32(&mut out[dst_at + 2..dst_at + 6], next_ip, m.target)?;
            }
            MovedKind::WidenCond => {
                let cond = src[m.field_offset as usize - 1] & 0x0F;
                out[dst_at] = 0x0F;
                out[dst_at + 1] = 0x80 | cond;
                write_rel32(&mut out[dst_at + 2..dst_at + 6], next_ip, m.target)?;
            }
            MovedKind::CallDirect => {
                out[dst_at] = 0xE9;
                write_rel32(&mut out[dst_at + 1..dst_at + 5], next_ip, m.target)?;
            }
            MovedKind::CallIndirect {
                rip_relative,
                disp_offset,
            } => {
                let shift = if src[0] == 0xFF {
                    out[dst_at] = 0x48;
                    1usize
                } else {
                    0usize
                };
                out[dst_at + shift..dst_at + shift + src.len()].copy_from_slice(src);
                if shift == 0 {
                    out[dst_at] |= 0x08;
                }
                let modrm_at = dst_at + 2;
                out[modrm_at] = (out[modrm_at] & !0x38) | 0x20; // FF /2 (call) -> FF /4 (jmp)
                if rip_relative {
                    let f = dst_at + shift + disp_offset as usize;
                    write_rel32(&mut out[f..f + 4], next_ip, m.target)?;
                }
            }
        }
        at += m.new_length as usize;
    }

    if !plan.ends_flow && !plan.call_returns_to_function {
        let back = function_ip + plan.moved_bytes as u64;
        let next_ip = trampoline_ip + (at + JUMP_BACK_SIZE) as u64;
        out[at] = 0x3E;
        out[at + 1] = 0xE9;
        write_rel32(&mut out[at + 2..at + 6], next_ip, back)?;
        at += JUMP_BACK_SIZE;
    }
    debug_assert_eq!(at, plan.trampoline_bytes);
    Ok(out)
}

fn put_bytes(out: &mut [u8], at: usize, bytes: &[u8]) -> usize {
    out[at..at + bytes.len()].copy_from_slice(bytes);
    at + bytes.len()
}

fn put_rip_rel(
    out: &mut [u8],
    at: usize,
    thunk_ip: u64,
    opcode: &[u8],
    target: u64,
) -> Result<usize, DetourError> {
    let at = put_bytes(out, at, opcode);
    let next_ip = thunk_ip + (at + 4) as u64;
    write_rel32(&mut out[at..at + 4], next_ip, target)?;
    Ok(at + 4)
}

fn emit_probe_thunk(
    thunk_ip: u64,
    context_slot: u64,
    handler_slot: u64,
    trampoline_slot: u64,
) -> Result<[u8; PROBE_THUNK_SIZE], DetourError> {
    let mut out = [0xCCu8; PROBE_THUNK_SIZE];
    let mut at = put_bytes(&mut out, 0, &PROBE_PROLOGUE);
    for i in 0..PROBE_XMM_COUNT {
        let save = [0x0F, 0x11, 0x44 | ((i as u8) << 3), 0x24, 0x20 + (i as u8) * 0x10];
        at = put_bytes(&mut out, at, &save);
    }
    at = put_rip_rel(&mut out, at, thunk_ip, &[0x48, 0x8B, 0x0D], context_slot)?;
    at = put_bytes(&mut out, at, &[0x48, 0x8B, 0x94, 0x24, 0xB8, 0x00, 0x00, 0x00]);
    at = put_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x15], handler_slot)?;
    for i in 0..PROBE_XMM_COUNT {
        let restore = [0x0F, 0x10, 0x44 | ((i as u8) << 3), 0x24, 0x20 + (i as u8) * 0x10];
        at = put_bytes(&mut out, at, &restore);
    }
    at = put_bytes(&mut out, at, &PROBE_EPILOGUE);
    at = put_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x25], trampoline_slot)?;
    debug_assert_eq!(at, PROBE_THUNK_SIZE);
    Ok(out)
}

fn is_executable_protect(protect: u32) -> bool {
    if (protect & PAGE_GUARD) != 0 {
        return false;
    }
    matches!(
        protect & 0xFF,
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

/// Computes how many 2-byte `UNWIND_CODE` slots an x64 unwind entry occupies.
fn unwind_code_slots(op: u8, info: u8) -> Option<usize> {
    match op {
        0 | 2 | 3 | 6 | 10 => Some(1), // PUSH_NONVOL, ALLOC_SMALL, SET_FPREG, EPILOG, PUSH_MACHFRAME
        1 => Some(if info == 0 { 2 } else { 3 }), // ALLOC_LARGE
        4 | 7 | 8 => Some(2),          // SAVE_NONVOL, SPARE_CODE, SAVE_XMM128
        5 | 9 => Some(3),              // SAVE_NONVOL_FAR, SAVE_XMM128_FAR
        _ => None,
    }
}

/// Copies a function's `UNWIND_INFO` (v1 or v2) for its relocated trampoline,
/// stripping epilog/handler/chain flags and keeping only codes within `moved_bytes`.
fn copy_unwind_info(src: *const u8, moved_bytes: usize) -> Option<(Vec<u8>, u8)> {
    // SAFETY: `src` comes from `RtlLookupFunctionEntry` inside a mapped PE image.
    unsafe {
        let header = std::slice::from_raw_parts(src, 4);
        let version = header[0] & 0x07;
        let flags = header[0] >> 3;
        let prolog_size = header[1];
        let count = usize::from(header[2]);
        let frame = header[3];
        if version != 1 && version != 2 {
            return None;
        }
        if (flags & 0x04) != 0 {
            // Chained unwind info cannot describe a standalone trampoline prefix.
            return None;
        }
        let codes = std::slice::from_raw_parts(src.add(4), count * 2);
        let mut kept: Vec<u8> = Vec::with_capacity(count * 2);
        let mut i = 0usize;
        while i < count {
            let code_off = codes[i * 2];
            let op_byte = codes[i * 2 + 1];
            let op = op_byte & 0x0F;
            let info = op_byte >> 4;
            let slots = unwind_code_slots(op, info)?;
            if i + slots > count {
                return None;
            }
            let skip_epilog = version == 2 && op == 6;
            if !skip_epilog && usize::from(code_off) <= moved_bytes {
                kept.extend_from_slice(&codes[i * 2..(i + slots) * 2]);
            }
            i += slots;
        }
        let kept_slots = kept.len() / 2;
        if kept_slots > u8::MAX as usize {
            return None;
        }
        let padded_slots = (kept_slots + 1) & !1usize;
        let mut out = vec![0u8; 4 + padded_slots * 2];
        out[0] = 0x01; // version 1, no handler/chain flags
        out[1] = prolog_size.min(moved_bytes.min(u8::MAX as usize) as u8);
        out[2] = kept_slots as u8;
        out[3] = frame;
        out[4..4 + kept.len()].copy_from_slice(&kept);
        Some((out, prolog_size))
    }
}

/// Minimal valid leaf `UNWIND_INFO` (version 1, 0 prolog bytes, 0 unwind codes).
const LEAF_UNWIND_INFO: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// Lock-free caller frequency table updated by `probe_thunk`.
struct ProbeState {
    calls: AtomicU64,
    dropped: AtomicU64,
    slots: [(AtomicU64, AtomicU64); 64],
}

impl ProbeState {
    fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            slots: std::array::from_fn(|_| (AtomicU64::new(0), AtomicU64::new(0))),
        }
    }

    fn record(&self, caller: usize) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let caller_u64 = caller as u64;
        let start = ((caller_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize;
        for step in 0..self.slots.len() {
            let (addr, count) = &self.slots[(start + step) % self.slots.len()];
            let mut seen = addr.load(Ordering::Relaxed);
            if seen == 0 {
                match addr.compare_exchange(0, caller_u64, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => seen = caller_u64,
                    Err(actual) => seen = actual,
                }
            }
            if seen == caller_u64 {
                count.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        self.dropped.fetch_add(1, Ordering::Relaxed);
    }

    fn callers(&self) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        for (addr, count) in &self.slots {
            let a = addr.load(Ordering::Relaxed);
            if a != 0 {
                out.push((a as usize, count.load(Ordering::Relaxed)));
            }
        }
        out.sort_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        out
    }
}

extern "C" fn probe_enter(state: *const ProbeState, caller: usize) {
    if !state.is_null() {
        // SAFETY: `state` points to `ProbeState` pinned inside `RelayZoneInner` until drop.
        unsafe { (*state).record(caller) };
    }
}

struct FreeSpan {
    begin: usize,
    last: usize,
}

fn free_spans(low: usize, high: usize, size: usize) -> Vec<FreeSpan> {
    let mut spans = Vec::new();
    let window_end = high.saturating_add(size);
    let mut cursor = low;
    for _ in 0..4_000_000 {
        if cursor >= window_end {
            break;
        }
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                cursor as *const c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 {
            break;
        }
        let region_begin = info.BaseAddress as usize;
        let region_end = region_begin.saturating_add(info.RegionSize);
        if info.State == MEM_FREE {
            let first = align_up(region_begin.max(low), ALLOC_GRANULARITY);
            let usable_end = region_end.min(window_end);
            if usable_end >= size && first <= usable_end - size {
                let last = align_down((usable_end - size).min(high), ALLOC_GRANULARITY);
                if last >= first {
                    spans.push(FreeSpan { begin: first, last });
                }
            }
        }
        if region_end <= cursor {
            break;
        }
        cursor = region_end;
    }
    spans
}

fn reserve_near(module_low: usize, module_high: usize, total: usize) -> Option<usize> {
    let low = USER_MIN_ADDR.max(module_high.saturating_sub(MAX_ZONE_REACH));
    let high_limit = module_low.saturating_add(MAX_ZONE_REACH).checked_sub(total)?;
    let high = high_limit.min(USER_MAX_ADDR.saturating_sub(total));
    if low > high {
        return None;
    }
    let spans = free_spans(low, high, total);
    let above_min = align_up(module_high, ALLOC_GRANULARITY);
    for span in &spans {
        let candidate = span.begin.max(above_min);
        if candidate <= span.last {
            let p = unsafe {
                VirtualAlloc(
                    candidate as *const c_void,
                    total,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Some(p as usize);
            }
        }
    }
    for span in spans.iter().rev() {
        if span.begin >= module_low {
            continue;
        }
        let candidate = if module_low >= total {
            span.last.min(align_down(module_low - total, ALLOC_GRANULARITY))
        } else {
            span.last
        };
        if candidate >= span.begin {
            let p = unsafe {
                VirtualAlloc(
                    candidate as *const c_void,
                    total,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Some(p as usize);
            }
        }
    }
    None
}

struct RelayZoneState {
    code_used: usize,
    data_used: usize,
    sealed: bool,
    unwind_tables: Vec<usize>,
    probes: Vec<Arc<ProbeState>>,
}

struct RelayZoneInner {
    base: usize,
    code_bytes: usize,
    data_bytes: usize,
    probe_unwind_rva: u32,
    leaf_unwind_rva: u32,
    probe_handler_slot: usize,
    state: Mutex<RelayZoneState>,
}

// SAFETY: `base` is an exclusively owned VirtualAlloc slab freed only on Drop
// after all `Arc<RelayZoneInner>` handles have been released; mutable cursors
// live inside `state: Mutex<_>`.
unsafe impl Send for RelayZoneInner {}
unsafe impl Sync for RelayZoneInner {}

impl RelayZoneInner {
    fn alloc_code_locked(state: &mut RelayZoneState, code_bytes: usize, len: usize, align: usize) -> Option<usize> {
        if state.sealed || len == 0 {
            return None;
        }
        let at = align_up(state.code_used, align);
        if at > code_bytes || len > code_bytes - at {
            return None;
        }
        state.code_used = at + len;
        Some(at)
    }

    fn alloc_data_locked(
        &self,
        state: &mut RelayZoneState,
        len: usize,
        align: usize,
    ) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let at = align_up(state.data_used, align);
        if at > self.data_bytes || len > self.data_bytes - at {
            return None;
        }
        state.data_used = at + len;
        Some(self.base + self.code_bytes + at)
    }

    fn register_unwind_table_locked(
        &self,
        state: &mut RelayZoneState,
        entries: &[IMAGE_RUNTIME_FUNCTION_ENTRY],
    ) -> Result<(), DetourError> {
        let bytes = std::mem::size_of_val(entries);
        let addr = self
            .alloc_data_locked(state, bytes, 8)
            .ok_or(DetourError::NoRoom(self.base))?;
        let ptr = addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
        // SAFETY: freshly carved 8-byte-aligned slot inside writable `data_bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), ptr, entries.len());
            if !RtlAddFunctionTable(ptr, entries.len() as u32, self.base as u64) {
                return Err(DetourError::UnwindFailed(self.base));
            }
        }
        state.unwind_tables.push(addr);
        STAT_UNWIND_TABLES_REGISTERED.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for RelayZoneInner {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        for &table_addr in &state.unwind_tables {
            // SAFETY: registered via `RtlAddFunctionTable` inside this zone.
            unsafe {
                let _ = RtlDeleteFunctionTable(table_addr as *mut c_void);
            }
        }
        state.unwind_tables.clear();
        state.probes.clear();
        if self.base != 0 {
            // SAFETY: matches our `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`.
            unsafe {
                let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}

/// A `±2 GiB` executable code + writable atomic-slot data slab with registered
/// Windows x64 `.pdata` unwind tables.
#[derive(Clone)]
pub struct RelayZone {
    inner: Arc<RelayZoneInner>,
}

impl RelayZone {
    /// Reserves a contiguous code+data zone within `±2 GiB` of `[module_base, module_base + module_size)`.
    pub fn create_near(
        module_base: usize,
        module_size: usize,
        code_bytes: usize,
        data_bytes: usize,
    ) -> Result<Self, DetourError> {
        let code_bytes = align_up(code_bytes.max(1), PAGE_SIZE);
        let data_bytes = align_up(data_bytes.max(1), PAGE_SIZE);
        let total = code_bytes
            .checked_add(data_bytes)
            .ok_or(DetourError::NoRoom(module_base))?;
        if module_size >= MAX_ZONE_REACH || total >= MAX_ZONE_REACH - module_size {
            return Err(DetourError::Reach(module_base));
        }
        let module_high = module_base
            .checked_add(module_size)
            .ok_or(DetourError::Reach(module_base))?;
        let base = reserve_near(module_base, module_high, total)
            .ok_or(DetourError::NoRoom(module_base))?;

        let mut old = 0u32;
        // SAFETY: fresh reservation owned exclusively by us.
        unsafe {
            if VirtualProtect(base as *const c_void, code_bytes, PAGE_EXECUTE_READWRITE, &mut old)
                == 0
            {
                let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
                return Err(DetourError::Protect(base));
            }
            std::ptr::write_bytes(base as *mut u8, 0xCC, code_bytes);
        }

        // Reserve shared unwind records + probe handler slot in data region.
        let data_base = base + code_bytes;
        let probe_unwind_addr = data_base;
        let leaf_unwind_addr = align_up(probe_unwind_addr + PROBE_UNWIND_INFO.len(), 4);
        let handler_slot_addr = align_up(leaf_unwind_addr + LEAF_UNWIND_INFO.len(), 8);
        let initial_data_used = handler_slot_addr - data_base + std::mem::size_of::<usize>();
        if initial_data_used > data_bytes {
            unsafe {
                let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
            }
            return Err(DetourError::NoRoom(base));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                PROBE_UNWIND_INFO.as_ptr(),
                probe_unwind_addr as *mut u8,
                PROBE_UNWIND_INFO.len(),
            );
            std::ptr::copy_nonoverlapping(
                LEAF_UNWIND_INFO.as_ptr(),
                leaf_unwind_addr as *mut u8,
                LEAF_UNWIND_INFO.len(),
            );
            (handler_slot_addr as *mut usize).write(probe_enter as *const () as usize);
        }

        Ok(Self {
            inner: Arc::new(RelayZoneInner {
                base,
                code_bytes,
                data_bytes,
                probe_unwind_rva: (probe_unwind_addr - base) as u32,
                leaf_unwind_rva: (leaf_unwind_addr - base) as u32,
                probe_handler_slot: handler_slot_addr,
                state: Mutex::new(RelayZoneState {
                    code_used: 0,
                    data_used: initial_data_used,
                    sealed: false,
                    unwind_tables: Vec::new(),
                    probes: Vec::new(),
                }),
            }),
        })
    }

    #[inline]
    pub fn base(&self) -> usize {
        self.inner.base
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.inner.code_bytes
    }

    #[inline]
    pub fn data_len(&self) -> usize {
        self.inner.data_bytes
    }

    pub fn is_sealed(&self) -> bool {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).sealed
    }

    pub fn unwind_table_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwind_tables
            .len()
    }

    /// Transitions the executable region from `PAGE_EXECUTE_READWRITE` to
    /// `PAGE_EXECUTE_READ` (W^X). The data region stays writable so 8-byte
    /// atomic relay slots remain switchable at runtime.
    pub fn seal(&self) -> Result<(), DetourError> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sealed {
            return Ok(());
        }
        let mut old = 0u32;
        // SAFETY: owned slab code region.
        unsafe {
            if VirtualProtect(
                self.inner.base as *const c_void,
                self.inner.code_bytes,
                PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                return Err(DetourError::Protect(self.inner.base));
            }
            FlushInstructionCache(
                GetCurrentProcess(),
                self.inner.base as *const c_void,
                self.inner.code_bytes,
            );
        }
        state.sealed = true;
        Ok(())
    }

    /// Installs an unwind-safe 8-byte atomic relay hook at `target`.
    ///
    /// # Safety
    /// `target` must point to the start of a mapped executable function whose
    /// prologue can be rewritten before title threads execute those bytes.
    /// `replacement` (and optional `verify_target`) must match the function's
    /// calling convention and live for the lifetime of the hook.
    pub unsafe fn install(
        &self,
        target: usize,
        known_size: usize,
        replacement: usize,
        initial_mode: HookMode,
    ) -> Result<AtomicRelayHook, DetourError> {
        // SAFETY: delegated contract from caller.
        unsafe { self.install_with_verify(target, known_size, replacement, 0, initial_mode) }
    }

    /// Same as [`Self::install`], additionally binding an optional
    /// shadow-verification thunk invoked when switched to [`HookMode::VerifyShadow`].
    ///
    /// # Safety
    /// Same contract as [`Self::install`].
    pub unsafe fn install_with_verify(
        &self,
        target: usize,
        known_size: usize,
        replacement: usize,
        verify_target: usize,
        initial_mode: HookMode,
    ) -> Result<AtomicRelayHook, DetourError> {
        if target == 0 {
            return Err(DetourError::InvalidTarget(target));
        }

        // Validate target region is committed executable memory.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                target as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || mbi.State != MEM_COMMIT || !is_executable_protect(mbi.Protect) {
            return Err(DetourError::InvalidTarget(target));
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        let readable = region_end.saturating_sub(target);

        // Query existing PE unwind entry to verify function start & infer size.
        let mut image_base = 0u64;
        let rt_entry = unsafe { RtlLookupFunctionEntry(target as u64, &mut image_base, std::ptr::null_mut()) };
        let (eff_size, copied_unwind) = if !rt_entry.is_null() {
            let entry = unsafe { *rt_entry };
            if image_base + u64::from(entry.BeginAddress) != target as u64 {
                return Err(DetourError::InvalidTarget(target));
            }
            let fn_size = (entry.EndAddress.saturating_sub(entry.BeginAddress)) as usize;
            let eff = if known_size != 0 { known_size } else { fn_size };
            let mut unwind_rva = unsafe { entry.Anonymous.UnwindInfoAddress };
            let mut hops = 0usize;
            while (unwind_rva & 1) != 0 {
                hops += 1;
                if hops > 8 {
                    return Err(DetourError::UnwindFailed(target));
                }
                let other = (image_base + u64::from(unwind_rva & !1u32))
                    as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
                unwind_rva = unsafe { (*other).Anonymous.UnwindInfoAddress };
            }
            let src = (image_base + u64::from(unwind_rva)) as *const u8;
            (eff, Some(src))
        } else {
            (known_size, None)
        };

        let plan = unsafe { plan_relay_patch(target, eff_size, readable)? };

        let copied_info = if let Some(src) = copied_unwind {
            if let Some((info, prolog_size)) = copy_unwind_info(src, plan.moved_bytes) {
                if plan.first_resized_offset < plan.moved_bytes
                    && plan.first_resized_offset < usize::from(prolog_size)
                {
                    return Err(DetourError::UnsupportedRelocation(plan.first_resized_offset));
                }
                Some(info)
            } else {
                None
            }
        } else {
            None
        };

        let probe = Arc::new(ProbeState::new());
        let saved_bytes =
            unsafe { std::slice::from_raw_parts(target as *const u8, plan.moved_bytes).to_vec() };

        let (trampoline, relay, probe_thunk, slot_addr) = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.sealed {
                return Err(DetourError::AlreadySealed);
            }
            let tramp_off = RelayZoneInner::alloc_code_locked(
                &mut state,
                self.inner.code_bytes,
                plan.trampoline_bytes,
                16,
            )
            .ok_or(DetourError::NoRoom(target))?;
            let relay_off = RelayZoneInner::alloc_code_locked(
                &mut state,
                self.inner.code_bytes,
                RELAY_CODE_SIZE,
                8,
            )
            .ok_or(DetourError::NoRoom(target))?;
            let probe_off = RelayZoneInner::alloc_code_locked(
                &mut state,
                self.inner.code_bytes,
                PROBE_THUNK_SIZE,
                16,
            )
            .ok_or(DetourError::NoRoom(target))?;

            let slot_addr = self
                .inner
                .alloc_data_locked(&mut state, std::mem::size_of::<usize>(), 8)
                .ok_or(DetourError::NoRoom(target))?;
            let return_slot = if plan.call_returns_to_function {
                let rs = self
                    .inner
                    .alloc_data_locked(&mut state, std::mem::size_of::<usize>(), 8)
                    .ok_or(DetourError::NoRoom(target))?;
                unsafe { (rs as *mut u64).write((target + plan.moved_bytes) as u64) };
                rs
            } else {
                0
            };
            let ctx_slot = self
                .inner
                .alloc_data_locked(&mut state, std::mem::size_of::<usize>(), 8)
                .ok_or(DetourError::NoRoom(target))?;
            let tramp_slot = self
                .inner
                .alloc_data_locked(&mut state, std::mem::size_of::<usize>(), 8)
                .ok_or(DetourError::NoRoom(target))?;

            let tramp_addr = self.inner.base + tramp_off;
            let relay_addr = self.inner.base + relay_off;
            let probe_addr = self.inner.base + probe_off;

            // Check rel32 reach before writing code.
            if !fits_rel32((target + PATCH_SIZE) as u64, relay_addr as u64)
                || !fits_rel32((relay_addr + RELAY_CODE_SIZE) as u64, slot_addr as u64)
            {
                return Err(DetourError::Reach(relay_addr));
            }

            let tramp_bytes = emit_trampoline(
                &saved_bytes,
                target as u64,
                &plan,
                tramp_addr as u64,
                return_slot as u64,
            )?;

            unsafe {
                (ctx_slot as *mut usize).write(Arc::as_ptr(&probe) as usize);
                (tramp_slot as *mut usize).write(tramp_addr);
            }
            let probe_bytes = emit_probe_thunk(
                probe_addr as u64,
                ctx_slot as u64,
                self.inner.probe_handler_slot as u64,
                tramp_slot as u64,
            )?;

            let mut relay_bytes = [0u8; RELAY_CODE_SIZE];
            relay_bytes[0] = 0xFF;
            relay_bytes[1] = 0x25;
            write_rel32(
                &mut relay_bytes[2..6],
                (relay_addr + RELAY_CODE_SIZE) as u64,
                slot_addr as u64,
            )?;

            let tramp_unwind_rva = if let Some(info) = copied_info {
                let addr = self
                    .inner
                    .alloc_data_locked(&mut state, info.len(), 4)
                    .ok_or(DetourError::NoRoom(target))?;
                unsafe { std::ptr::copy_nonoverlapping(info.as_ptr(), addr as *mut u8, info.len()) };
                (addr - self.inner.base) as u32
            } else {
                self.inner.leaf_unwind_rva
            };

            let initial_dest = effective_dest(
                initial_mode,
                tramp_addr,
                replacement,
                probe_addr,
                verify_target,
            );
            unsafe {
                (slot_addr as *mut AtomicUsize).write(AtomicUsize::new(initial_dest));
                std::ptr::copy_nonoverlapping(
                    tramp_bytes.as_ptr(),
                    tramp_addr as *mut u8,
                    tramp_bytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    relay_bytes.as_ptr(),
                    relay_addr as *mut u8,
                    relay_bytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    probe_bytes.as_ptr(),
                    probe_addr as *mut u8,
                    probe_bytes.len(),
                );
            }

            // Register sorted RUNTIME_FUNCTION entries for trampoline + probe thunk.
            let rf_tramp = IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (tramp_addr - self.inner.base) as u32,
                EndAddress: (tramp_addr + plan.trampoline_bytes - self.inner.base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: tramp_unwind_rva,
                },
            };
            let rf_probe = IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (probe_addr - self.inner.base) as u32,
                EndAddress: (probe_addr + PROBE_THUNK_SIZE - self.inner.base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: self.inner.probe_unwind_rva,
                },
            };
            self.inner
                .register_unwind_table_locked(&mut state, &[rf_tramp, rf_probe])?;
            state.probes.push(Arc::clone(&probe));

            unsafe {
                FlushInstructionCache(
                    GetCurrentProcess(),
                    tramp_addr as *const c_void,
                    (probe_addr + PROBE_THUNK_SIZE) - tramp_addr,
                );
            }

            (tramp_addr, relay_addr, probe_addr, slot_addr)
        };

        // Finally write the 5-byte `jmp relay` + `int3` padding over target prologue.
        let mut jump_patch = vec![0xCCu8; plan.moved_bytes];
        jump_patch[0] = 0xE9;
        write_rel32(
            &mut jump_patch[1..5],
            (target + PATCH_SIZE) as u64,
            relay as u64,
        )?;
        unsafe {
            let mut old = 0u32;
            if !crate::windows::protect_for_patch(
                target,
                plan.moved_bytes,
                PAGE_EXECUTE_READWRITE,
                &mut old,
            ) {
                return Err(DetourError::Protect(target));
            }
            std::ptr::copy_nonoverlapping(
                jump_patch.as_ptr(),
                target as *mut u8,
                plan.moved_bytes,
            );
            crate::windows::restore_after_patch(target, plan.moved_bytes, old);
            FlushInstructionCache(GetCurrentProcess(), target as *const c_void, plan.moved_bytes);
        }

        STAT_INSTALLED.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(
            target = format_args!("{target:#x}"),
            relay = format_args!("{relay:#x}"),
            trampoline = format_args!("{trampoline:#x}"),
            moved = plan.moved_bytes,
            mode = ?initial_mode,
            "relay: installed unwind-safe atomic hook"
        );

        Ok(AtomicRelayHook {
            zone: self.inner.clone(),
            function: target,
            saved_bytes,
            trampoline,
            relay,
            probe_thunk,
            slot_addr,
            probe,
            replacement: AtomicUsize::new(replacement),
            verify_target: AtomicUsize::new(verify_target),
            mode: AtomicU8::new(initial_mode.as_u8()),
            installed: AtomicBool::new(true),
            switch_lock: Mutex::new(()),
        })
    }
}

#[inline]
fn effective_dest(
    mode: HookMode,
    trampoline: usize,
    replacement: usize,
    probe_thunk: usize,
    verify_target: usize,
) -> usize {
    match mode {
        HookMode::Off => trampoline,
        HookMode::Replace => {
            if replacement != 0 {
                replacement
            } else {
                trampoline
            }
        }
        HookMode::Probe => probe_thunk,
        HookMode::VerifyShadow => {
            if verify_target != 0 {
                verify_target
            } else {
                probe_thunk
            }
        }
    }
}

/// Handle to an installed unwind-safe hook backed by an 8-byte `AtomicUsize` relay slot.
pub struct AtomicRelayHook {
    #[allow(dead_code)]
    zone: Arc<RelayZoneInner>,
    function: usize,
    saved_bytes: Vec<u8>,
    trampoline: usize,
    relay: usize,
    probe_thunk: usize,
    slot_addr: usize,
    probe: Arc<ProbeState>,
    replacement: AtomicUsize,
    verify_target: AtomicUsize,
    mode: AtomicU8,
    installed: AtomicBool,
    /// Serializes concurrent *control* writers only; executing title threads never lock.
    switch_lock: Mutex<()>,
}

// SAFETY: control state is atomic or guarded by `switch_lock`; the backing zone
// lives until all `AtomicRelayHook` handles drop.
unsafe impl Send for AtomicRelayHook {}
unsafe impl Sync for AtomicRelayHook {}

impl AtomicRelayHook {
    #[inline]
    fn slot(&self) -> &AtomicUsize {
        // SAFETY: `self.slot_addr` lives inside `self.zone.data_bytes` for `self`'s lifetime.
        unsafe { &*(self.slot_addr as *const AtomicUsize) }
    }

    #[inline]
    pub fn original(&self) -> usize {
        self.trampoline
    }

    #[inline]
    pub fn relay_addr(&self) -> usize {
        self.relay
    }

    #[inline]
    pub fn slot_addr(&self) -> usize {
        self.slot_addr
    }

    #[inline]
    pub fn moved_bytes(&self) -> usize {
        self.saved_bytes.len()
    }

    #[inline]
    pub fn mode(&self) -> HookMode {
        HookMode::from_u8(self.mode.load(Ordering::Acquire)).unwrap_or(HookMode::Off)
    }

    #[inline]
    pub fn target(&self) -> usize {
        self.replacement.load(Ordering::Acquire)
    }

    /// Switches the executing relay target via a single 8-byte atomic store.
    /// Returns the previous [`HookMode`].
    pub fn set_mode(&self, mode: HookMode) -> HookMode {
        let _guard = self.switch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let prev = HookMode::from_u8(self.mode.swap(mode.as_u8(), Ordering::AcqRel))
            .unwrap_or(HookMode::Off);
        if self.installed.load(Ordering::Acquire) {
            let dest = effective_dest(
                mode,
                self.trampoline,
                self.replacement.load(Ordering::Acquire),
                self.probe_thunk,
                self.verify_target.load(Ordering::Acquire),
            );
            self.slot().store(dest, Ordering::Release);
            if prev != mode {
                STAT_MODE_SWITCHES.fetch_add(1, Ordering::Relaxed);
            }
        }
        prev
    }

    /// Updates the replacement function pointer atomically. When currently in
    /// [`HookMode::Replace`], active title threads pivot via one 8-byte store.
    pub fn set_target(&self, fn_ptr: usize) {
        let _guard = self.switch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.replacement.store(fn_ptr, Ordering::Release);
        if self.installed.load(Ordering::Acquire) && self.mode() == HookMode::Replace {
            let dest = if fn_ptr != 0 { fn_ptr } else { self.trampoline };
            self.slot().store(dest, Ordering::Release);
            STAT_MODE_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Updates the optional shadow-verifier function pointer used in [`HookMode::VerifyShadow`].
    pub fn set_verify_target(&self, fn_ptr: usize) {
        let _guard = self.switch_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.verify_target.store(fn_ptr, Ordering::Release);
        if self.installed.load(Ordering::Acquire) && self.mode() == HookMode::VerifyShadow {
            let dest = if fn_ptr != 0 { fn_ptr } else { self.probe_thunk };
            self.slot().store(dest, Ordering::Release);
            STAT_MODE_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn calls(&self) -> u64 {
        self.probe.calls.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn callers_dropped(&self) -> u64 {
        self.probe.dropped.load(Ordering::Relaxed)
    }

    pub fn callers(&self) -> Vec<(usize, u64)> {
        self.probe.callers()
    }

    /// Queries Windows `RtlLookupFunctionEntry` to confirm the trampoline has a
    /// registered `RUNTIME_FUNCTION` entry inside the zone.
    pub fn unwind_entry_registered(&self) -> bool {
        let mut image_base = 0u64;
        let entry = unsafe {
            RtlLookupFunctionEntry(self.trampoline as u64, &mut image_base, std::ptr::null_mut())
        };
        !entry.is_null() && image_base == self.zone.base as u64
    }

    /// Restores the original function prologue bytes and aims the relay slot back
    /// at the trampoline.
    pub fn uninstall(&self) -> Result<(), DetourError> {
        let _guard = self.switch_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.installed.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        self.slot().store(self.trampoline, Ordering::Release);
        unsafe {
            let mut old = 0u32;
            if !crate::windows::protect_for_patch(
                self.function,
                self.saved_bytes.len(),
                PAGE_EXECUTE_READWRITE,
                &mut old,
            ) {
                return Err(DetourError::Protect(self.function));
            }
            std::ptr::copy_nonoverlapping(
                self.saved_bytes.as_ptr(),
                self.function as *mut u8,
                self.saved_bytes.len(),
            );
            crate::windows::restore_after_patch(self.function, self.saved_bytes.len(), old);
            FlushInstructionCache(
                GetCurrentProcess(),
                self.function as *const c_void,
                self.saved_bytes.len(),
            );
        }
        self.mode.store(HookMode::Off.as_u8(), Ordering::Release);
        Ok(())
    }
}

impl Drop for AtomicRelayHook {
    fn drop(&mut self) {
        let _ = self.uninstall();
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::Barrier;

    // Real in-process Rust extern "C" target with a RIP-relative static read.
    static BASE_VALUE: AtomicU64 = AtomicU64::new(100);
    static ORIG_TRAMP: AtomicUsize = AtomicUsize::new(0);
    static REPLACE_CALLS: AtomicU64 = AtomicU64::new(0);
    static VERIFY_CALLS: AtomicU64 = AtomicU64::new(0);

    #[inline(never)]
    extern "C" fn target_rip_rel(x: u64) -> u64 {
        let b = BASE_VALUE.load(Ordering::Relaxed);
        std::hint::black_box(x.wrapping_add(b))
    }

    #[inline(never)]
    extern "C" fn hook_add_1000(x: u64) -> u64 {
        REPLACE_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(ORIG_TRAMP.load(Ordering::Acquire)) };
        orig(x).wrapping_add(1000)
    }

    #[inline(never)]
    extern "C" fn hook_mul_2(x: u64) -> u64 {
        let orig: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(ORIG_TRAMP.load(Ordering::Acquire)) };
        orig(x).wrapping_mul(2)
    }

    #[inline(never)]
    extern "C" fn hook_verify_shadow(x: u64) -> u64 {
        VERIFY_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(ORIG_TRAMP.load(Ordering::Acquire)) };
        orig(x)
    }

    #[test]
    fn atomic_relay_rip_rel_relocation_unwind_and_concurrent_modes() {
        let fn_addr = target_rip_rel as *const () as usize;
        // Allocate a dedicated RWX synthetic function buffer with a guaranteed
        // RIP-relative `mov eax, [rip + disp32]; add eax, ecx; ret` prologue so
        // relocation works deterministically regardless of MSVC optimization level.
        let buf = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE_SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        } as usize;
        assert_ne!(buf, 0);
        // Place a u64 constant at buf + 0x100 (= 42).
        unsafe { ((buf + 0x100) as *mut u64).write(42) };
        // At buf + 0x00:
        //   48 8B 05 F9 00 00 00   mov rax, [rip + 0xF9]  (next=0x07 -> 0x100)
        //   48 01 C8               add rax, rcx
        //   C3                     ret
        let stub: [u8; 11] = [
            0x48, 0x8B, 0x05, 0xF9, 0x00, 0x00, 0x00,
            0x48, 0x01, 0xC8,
            0xC3,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), buf as *mut u8, stub.len());
            FlushInstructionCache(GetCurrentProcess(), buf as *const c_void, stub.len());
        }

        let zone = RelayZone::create_near(buf, PAGE_SIZE, 0x4000, 0x4000).expect("zone near stub");
        let before = relay_stats();
        let hook = unsafe {
            zone.install_with_verify(
                buf,
                stub.len(),
                hook_add_1000 as *const () as usize,
                hook_verify_shadow as *const () as usize,
                HookMode::Off,
            )
        }
        .expect("install relay hook");
        ORIG_TRAMP.store(hook.original(), Ordering::Release);
        zone.seal().expect("seal code zone to RX");
        assert!(zone.is_sealed());
        assert!(hook.unwind_entry_registered(), "trampoline must have registered RUNTIME_FUNCTION");

        // Confirm RtlLookupFunctionEntry resolves both trampoline and probe thunk inside zone.
        let mut img_base = 0u64;
        let rf = unsafe {
            RtlLookupFunctionEntry(hook.original() as u64, &mut img_base, std::ptr::null_mut())
        };
        assert!(!rf.is_null());
        assert_eq!(img_base, zone.base() as u64);

        let f: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(buf) };
        assert_eq!(f(8), 50); // Off -> 42 + 8

        hook.set_mode(HookMode::Replace);
        assert_eq!(f(8), 1050); // Replace -> (42 + 8) + 1000

        hook.set_target(hook_mul_2 as *const () as usize);
        assert_eq!(f(8), 100); // Live 8-byte target swap -> (42 + 8) * 2

        hook.set_mode(HookMode::Probe);
        assert_eq!(f(8), 50); // Probe runs original and counts
        assert_eq!(hook.calls(), 1);
        assert!(!hook.callers().is_empty());

        hook.set_mode(HookMode::VerifyShadow);
        assert_eq!(f(8), 50);
        assert!(VERIFY_CALLS.load(Ordering::Relaxed) >= 1);

        // Concurrent mode toggling across threads: Off -> Replace -> Probe -> Off.
        hook.set_target(hook_add_1000 as *const () as usize);
        hook.set_mode(HookMode::Off);
        let barrier = Arc::new(Barrier::new(5));
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let b = Arc::clone(&barrier);
            let s = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let func: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(buf) };
                b.wait();
                let mut seen = 0usize;
                while !s.load(Ordering::Acquire) {
                    let v = func(8);
                    assert!(v == 50 || v == 1050, "unexpected return value {v}");
                    seen += 1;
                }
                seen
            }));
        }
        barrier.wait();
        for _ in 0..200 {
            hook.set_mode(HookMode::Off);
            hook.set_mode(HookMode::Replace);
            hook.set_mode(HookMode::Probe);
            hook.set_mode(HookMode::Off);
        }
        stop.store(true, Ordering::Release);
        let total_calls: usize = readers.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(total_calls > 0);

        let after = log_relay_stats("unit-test");
        assert!(after.installed >= before.installed + 1);
        assert!(after.unwind_tables_registered >= before.unwind_tables_registered + 1);
        assert!(after.mode_switches > before.mode_switches);

        hook.uninstall().expect("restore original bytes");
        assert_eq!(f(8), 50);

        // Confirm dropping the zone deletes the unwind table via RtlDeleteFunctionTable.
        let tramp = hook.original();
        drop(hook);
        drop(zone);
        let mut after_drop_base = 0u64;
        let rf_after = unsafe {
            RtlLookupFunctionEntry(tramp as u64, &mut after_drop_base, std::ptr::null_mut())
        };
        assert!(rf_after.is_null(), "dropped zone must unregister RUNTIME_FUNCTION");

        unsafe {
            let _ = VirtualFree(buf as *mut c_void, 0, MEM_RELEASE);
        }

        // Also smoke-test planning against a real Rust extern "C" function.
        let _ = unsafe { plan_relay_patch(fn_addr, 0, 64) };
    }

    #[test]
    fn rejects_incoming_branch_into_stolen_bytes() {
        // Prologue:
        //   0x00: 48 83 EC 28   sub rsp, 0x28
        //   0x04: 48 85 C9      test rcx, rcx   (stolen byte range is [0x00, 0x07))
        //   0x07: 74 FA         je 0x03         (lands strictly inside stolen bytes!)
        //   0x09: 48 83 C4 28   add rsp, 0x28
        //   0x0D: C3            ret
        let code: [u8; 14] = [
            0x48, 0x83, 0xEC, 0x28,
            0x48, 0x85, 0xC9,
            0x74, 0xFA,
            0x48, 0x83, 0xC4, 0x28,
            0xC3,
        ];
        let err = plan_relay_patch_bytes(0x1_4000_1000, &code, code.len()).unwrap_err();
        assert!(matches!(err, DetourError::IncomingBranch(0x1_4000_1003)), "got {err:?}");
    }

    #[test]
    fn rejects_loop_to_function_start() {
        //   0x00: 48 FF C9      dec rcx
        //   0x03: 48 85 C9      test rcx, rcx   (stolen range [0x00, 0x06))
        //   0x06: 75 F8         jne 0x00        (jumps to function start)
        //   0x08: C3            ret
        let code: [u8; 9] = [0x48, 0xFF, 0xC9, 0x48, 0x85, 0xC9, 0x75, 0xF8, 0xC3];
        let err = plan_relay_patch_bytes(0x1_4000_2000, &code, code.len()).unwrap_err();
        assert!(matches!(err, DetourError::IncomingBranch(0x1_4000_2000)), "got {err:?}");
    }

    #[test]
    fn real_rust_extern_c_hook_and_unwind() {
        // Install on a real compiler-emitted Rust `extern "C"` function that has
        // compiler-generated `.pdata` unwind info, verify `original()` works and
        // `RtlLookupFunctionEntry` resolves the trampoline.
        #[inline(never)]
        extern "C" fn rust_fn(a: u64, b: u64) -> u64 {
            std::hint::black_box(a.wrapping_mul(3).wrapping_add(b).wrapping_add(7))
        }
        static TRAMP: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn repl(a: u64, b: u64) -> u64 {
            let orig: extern "C" fn(u64, u64) -> u64 =
                unsafe { std::mem::transmute(TRAMP.load(Ordering::Acquire)) };
            orig(a, b) + 100
        }

        let target = rust_fn as *const () as usize;
        let zone = RelayZone::create_near(target, 0x1000, 0x4000, 0x4000).expect("zone");
        let hook = unsafe { zone.install(target, 0, repl as *const () as usize, HookMode::Off) }
            .expect("install on real Rust fn");
        TRAMP.store(hook.original(), Ordering::Release);
        assert!(hook.unwind_entry_registered());

        assert_eq!(rust_fn(4, 5), 24);
        hook.set_mode(HookMode::Replace);
        assert_eq!(rust_fn(4, 5), 124);
        hook.set_mode(HookMode::Probe);
        assert_eq!(rust_fn(4, 5), 24);
        assert_eq!(hook.calls(), 1);
        hook.uninstall().expect("uninstall");
        assert_eq!(rust_fn(4, 5), 24);
    }
}
