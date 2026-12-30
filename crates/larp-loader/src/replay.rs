//! A title function run again for threads the title was not built for.
//!
//! The title keeps a copy of its render state per recording thread ("slot")
//! and its state setters have two ways through them: on a recording thread
//! (a flag byte in the thread's TLS block is 1) a setter changes that
//! thread's slot, found by an index byte beside the flag; on any other
//! thread it changes every slot, with code written out for the slots the
//! build has. Slots added behind the title's back are reached by the first
//! way and not by the second.
//!
//! So each such function is detoured to a thunk. On a recording thread the
//! thunk is a jump to the function. Elsewhere it first calls the function
//! once for every added slot with the thread's TLS bytes saying "recording
//! thread, that slot", so the function does for the added slot what it is
//! about to do for the title's own, by its own code; then, with the bytes
//! as they were, it calls it as the title did, last, so that what the
//! function leaves in the calling thread's own state is what the title
//! leaves there. Functions the function calls meanwhile see the same bytes
//! and follow. A detoured function entered while another one's call is
//! under way on the thread (flag 0) is not run again by itself: the outer
//! one's added runs went through it, once per slot.
//!
//! Some setters store to the calling thread's slot only and mark every
//! slot dirty. Those are not run again: the thunk sets their dirty bits in
//! the added slots' words after the call.
//!
//! What must hold of a function for this to be the same as a longer loop in
//! it is the caller's to know: that it does nothing else that a repeat with
//! the same arguments would change.
//!
//! The thunk passes on rcx, rdx, r8, r9, r10, xmm0 to xmm3 and eight
//! stack arguments, afresh for each run, and returns the last run's rax and
//! xmm0.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect};

use crate::detour::{DetourError, detour};

/// The most slots that can be added.
pub const MAX_ADDED: usize = 16;

/// Where the thread's TLS array holds the title's block (the index by 8),
/// optional direct TEB `gs:[offset]` slot for the title's TLS block (0 = fallback),
/// and the offsets in the block of the flag and the index bytes.
static TLS_SLOT: AtomicUsize = AtomicUsize::new(0);
static DIRECT_BLOCK_OFF: AtomicUsize = AtomicUsize::new(0);
static FLAG_AT: AtomicUsize = AtomicUsize::new(0);
static INDEX_AT: AtomicUsize = AtomicUsize::new(0);
/// The index byte of each added slot's thread, and how many there are.
static ADDED: [AtomicU8; MAX_ADDED] = [const { AtomicU8::new(0) }; MAX_ADDED];
static ADDED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Calls that were run again (diagnostics).
static REPLAYED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Detoured functions under way on this thread with the flag 0, and the
    /// index byte the thread had before its first added run.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static INDEX_WAS: Cell<u8> = const { Cell::new(0) };
    /// The thread's two bytes are an added slot's now.
    static FAKED: Cell<bool> = const { Cell::new(false) };
}

/// Where the three rows of the slots' dirty words are (a word per slot).
static DIRTY_ROWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// A detoured function: what runs it as it was. The thunk reads this at +0.
#[repr(C)]
struct Entry {
    original: AtomicUsize,
    /// Not 0: the function is not run again; these bits are set in the
    /// added slots' dirty words after it instead (off a recording thread it
    /// stores to the first slot only and marks every slot).
    dirty: u32,
}

/// The calling thread's block of the title's static TLS.
#[inline(always)]
fn block() -> usize {
    // SAFETY: title static TLS was initialized before replay hooks run.
    let direct = unsafe { crate::tls::current_title_tls_block() };
    if direct != 0 {
        return direct;
    }
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    // SAFETY: the array has a slot for every TLS index of the process.
    unsafe { ((array + TLS_SLOT.load(Ordering::Relaxed)) as *const usize).read() }
}

/// Called by the thunk with the flag 0, before the function's first run:
/// how many more runs follow it.
extern "C" fn begin(entry: *const Entry) -> u32 {
    // SAFETY: an entry of `replay_install`, never freed.
    if unsafe { (*entry).dirty } != 0 {
        // Not a call under way in the sense of the others: what it calls
        // is run again as if called by itself.
        return 0;
    }
    let depth = DEPTH.get();
    DEPTH.set(depth + 1);
    if depth > 0 {
        return 0;
    }
    ADDED_COUNT.load(Ordering::Relaxed) as u32
}

/// Before each added run (`left` of them still to make, this one counted):
/// the thread's bytes say it records for that slot.
extern "C" fn pass(_entry: *const Entry, left: u32) {
    let count = ADDED_COUNT.load(Ordering::Relaxed);
    let Some(slot) = count.checked_sub(left as usize) else { return };
    let block = block();
    // SAFETY: the title's TLS block of this thread, which a thread running
    // title code has, at the offsets of the title's two bytes.
    unsafe {
        let index = (block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8;
        if slot == 0 {
            INDEX_WAS.set(index.read());
            FAKED.set(true);
            REPLAYED.fetch_add(1, Ordering::Relaxed);
        }
        index.write(ADDED[slot].load(Ordering::Relaxed));
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(1);
    }
}

/// After the added runs, before the function runs as the title called it
/// (last, so what it leaves in the calling thread's own state is what the
/// title left there): the thread's two bytes as they were.
extern "C" fn restore(_entry: *const Entry) {
    if !FAKED.replace(false) {
        return;
    }
    let block = block();
    // SAFETY: as in `pass`.
    unsafe {
        ((block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8).write(INDEX_WAS.get());
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(0);
    }
}

extern "C" fn end(entry: *const Entry) {
    // SAFETY: an entry of `replay_install`, never freed.
    let dirty = unsafe { (*entry).dirty };
    if dirty == 0 {
        DEPTH.set(DEPTH.get() - 1);
        return;
    }
    for added in &ADDED[..ADDED_COUNT.load(Ordering::Acquire)] {
        let slot = added.load(Ordering::Relaxed) as usize + 1;
        for row in &DIRTY_ROWS {
            // SAFETY: a dirty word of an added slot, in memory the caller
            // of `replay_dirty` keeps for good; its thread clears bits in
            // it meanwhile.
            unsafe { (*((row.load(Ordering::Relaxed) + slot * 4) as *const std::sync::atomic::AtomicU32)).fetch_or(dirty, Ordering::Relaxed) };
        }
    }
}

/// One run of the function at [rbx] with the arguments the thunk saved.
macro_rules! run {
    () => {
        "
        lea rsi, [rbp + 0x30]
        lea rdi, [rsp + 0x20]
        mov ecx, 8
        rep movsq
        mov rcx, [rsp + 0x80]
        mov rdx, [rsp + 0x88]
        mov r8, [rsp + 0x90]
        mov r9, [rsp + 0x98]
        mov r10, [rsp + 0xA0]
        movaps xmm0, [rsp + 0xB0]
        movaps xmm1, [rsp + 0xC0]
        movaps xmm2, [rsp + 0xD0]
        movaps xmm3, [rsp + 0xE0]
        call qword ptr [rbx]
        "
    };
}

// In: r11 = the function's `Entry`; everything else as the function's
// caller left it. rax and r11 carry nothing between functions in the
// title's calling convention.
std::arch::global_asm!(
    concat!(
        "
        .section .text,\"xr\"
        .globl larp_replay_thunk
        .def larp_replay_thunk; .scl 2; .type 32; .endef
        .seh_proc larp_replay_thunk
    larp_replay_thunk:
        mov rax, [rip + {direct_off}]
        test rax, rax
        jz 1f
        mov rax, gs:[rax]
        test rax, rax
        jnz 5f
    1:
        mov rax, gs:[0x58]
        add rax, [rip + {tls_slot}]
        mov rax, [rax]
    5:
        add rax, [rip + {flag_at}]
        cmp byte ptr [rax], 0
        je 2f
        jmp qword ptr [r11]
    2:
        push rbp
        .seh_pushreg rbp
        mov rbp, rsp
        .seh_setframe rbp, 0
        push rbx
        .seh_pushreg rbx
        push rsi
        .seh_pushreg rsi
        push rdi
        .seh_pushreg rdi
        push r12
        .seh_pushreg r12
        sub rsp, 0x100
        .seh_stackalloc 0x100
        .seh_endprologue
        mov [rsp + 0x80], rcx
        mov [rsp + 0x88], rdx
        mov [rsp + 0x90], r8
        mov [rsp + 0x98], r9
        mov [rsp + 0xA0], r10
        movaps [rsp + 0xB0], xmm0
        movaps [rsp + 0xC0], xmm1
        movaps [rsp + 0xD0], xmm2
        movaps [rsp + 0xE0], xmm3
        mov rbx, r11
        mov rcx, rbx
        call {begin}
        mov r12d, eax
    3:
        test r12d, r12d
        jz 4f
        mov rcx, rbx
        mov edx, r12d
        call {pass}
        ",
        run!(),
        "
        dec r12d
        jmp 3b
    4:
        mov rcx, rbx
        call {restore}
        ",
        run!(),
        "
        mov [rsp + 0xA8], rax
        movaps [rsp + 0xF0], xmm0
        mov rcx, rbx
        call {end}
        mov rax, [rsp + 0xA8]
        movaps xmm0, [rsp + 0xF0]
        add rsp, 0x100
        pop r12
        pop rdi
        pop rsi
        pop rbx
        pop rbp
        ret
        .seh_endproc
        "
    ),
    direct_off = sym DIRECT_BLOCK_OFF,
    tls_slot = sym TLS_SLOT,
    flag_at = sym FLAG_AT,
    begin = sym begin,
    pass = sym pass,
    restore = sym restore,
    end = sym end,
);

unsafe extern "C" {
    fn larp_replay_thunk();
}

/// The first whole instructions of the function at `target`, five bytes or
/// more, with the offsets of the 32-bit fields that are relative to the
/// instruction's end (RIP-relative operands, direct calls): what a detour
/// displaces. `None` if they hold a branch, or if code of the function up
/// to `end` branches into them.
///
/// # Safety
/// `[target, end)` is mapped code that starts at an instruction.
fn displaced_in(code: &[u8], target: u64) -> Option<(Vec<u8>, Vec<usize>)> {
    if code.len() < 5 {
        return None;
    }
    let mut decoder = Decoder::with_ip(64, code, target, DecoderOptions::NONE);
    let mut len = 0usize;
    let mut relative = Vec::new();
    while len < 5 {
        if !decoder.can_decode() {
            return None;
        }
        let ins = decoder.decode();
        if ins.is_invalid() {
            return None;
        }
        let offsets = decoder.get_constant_offsets(&ins);
        match ins.flow_control() {
            FlowControl::Next => {
                if ins.is_ip_rel_memory_operand() {
                    // `build_detour_code` re-aims a RIP-relative operand from
                    // the field's end (`target + at + 4`), so the field must
                    // be the instruction's last bytes: an immediate after the
                    // displacement would make the recomputed target wrong by
                    // the immediate's length. Refuse such instructions.
                    if offsets.displacement_size() != 4
                        || len + offsets.displacement_offset() + 4 != len + ins.len()
                    {
                        return None;
                    }
                    relative.push(len + offsets.displacement_offset());
                }
            }
            // `call rel32`: its field is aimed like a RIP-relative one.
            FlowControl::Call if ins.len() == 5 && code[len] == 0xE8 => relative.push(len + 1),
            _ => return None,
        }
        len += ins.len();
    }
    let displaced_end = target.checked_add(len as u64)?;
    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.is_invalid() {
            break;
        }
        if matches!(ins.flow_control(), FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch) {
            let to = ins.near_branch_target();
            if to >= target && to < displaced_end {
                return None;
            }
        }
    }
    Some((code[..len].to_vec(), relative))
}

unsafe fn displaced(target: usize, end: usize) -> Option<(Vec<u8>, Vec<usize>)> {
    let code_len = end.checked_sub(target)?;
    if target == 0 || code_len < 5 {
        return None;
    }
    // SAFETY: by contract.
    let code = unsafe { std::slice::from_raw_parts(target as *const u8, code_len) };
    displaced_in(code, target as u64)
}

/// [`detour`] with the displaced instructions found by decoding the function
/// `[target, end)`: refused if its first five bytes hold a branch or are
/// branched into.
///
/// # Safety
/// As [`detour`]; `[target, end)` is a whole function of mapped code.
pub unsafe fn detour_found(target: usize, end: usize, hook: usize, original: &AtomicUsize) -> Result<(), DetourError> {
    // SAFETY: by contract.
    unsafe {
        match displaced(target, end) {
            Some((bytes, relative)) => detour(target, &bytes, &relative, hook, original),
            None => Err(DetourError::OtherCode(target)),
        }
    }
}

/// Says which TLS bytes the thunk and its helpers read: the title's TLS
/// index, and the offsets of the flag and the index bytes in its block.
pub fn replay_bytes(tls_index: u32, flag_at: usize, index_at: usize) {
    TLS_SLOT.store(tls_index as usize * 8, Ordering::Relaxed);
    DIRECT_BLOCK_OFF.store(crate::tls::direct_tls_block_offset().unwrap_or(0), Ordering::Relaxed);
    FLAG_AT.store(flag_at, Ordering::Relaxed);
    INDEX_AT.store(index_at, Ordering::Relaxed);
}

/// The index bytes of the added slots' threads: from now on a detoured
/// function called off the recording threads runs once more for each.
pub fn replay_for(index_bytes: &[u8]) {
    let count = index_bytes.len().min(MAX_ADDED);
    for (slot, &byte) in ADDED.iter().zip(&index_bytes[..count]) {
        slot.store(byte, Ordering::Relaxed);
    }
    ADDED_COUNT.store(count, Ordering::Release);
}

/// Says where the three rows of the slots' dirty words are.
pub fn replay_dirty(rows: [usize; 3]) {
    for (to, row) in DIRTY_ROWS.iter().zip(rows) {
        to.store(row, Ordering::Relaxed);
    }
}

/// Calls run again since the process started.
pub fn replayed() -> usize {
    REPLAYED.load(Ordering::Relaxed)
}

/// Detours each function of `functions` (its start, its end, and the dirty
/// bits it sets in the added slots instead of running again, or 0) to the
/// replay thunk. Returns the ones that could not be detoured, with why.
/// [`replay_bytes`] is called first.
///
/// # Safety
/// Each range is a whole function of mapped title code; no title code runs
/// yet.
pub unsafe fn replay_install(functions: &[(usize, usize, u32)]) -> Vec<(usize, DetourError)> {
    // One stub per function: `mov r11, entry; mov rax, thunk; jmp rax`.
    const STUB: usize = 24;
    let entries: &'static [Entry] = Vec::leak(functions.iter().map(|&(.., dirty)| Entry { original: AtomicUsize::new(0), dirty }).collect());
    let bytes = (functions.len() * STUB).max(1);
    let (stubs, from_slab) = match crate::windows::alloc_from_stub_slab(bytes, 64) {
        Some(addr) => (addr, true),
        None => {
            // SAFETY: a fresh allocation of ours.
            let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
            (p, false)
        }
    };
    let mut failed = Vec::new();
    if stubs == 0 {
        return functions.iter().map(|&(target, ..)| (target, DetourError::NoRoom(target))).collect();
    }
    for (i, entry) in entries.iter().enumerate() {
        let mut code = [0xCCu8; STUB];
        code[..2].copy_from_slice(&[0x49, 0xBB]);
        code[2..10].copy_from_slice(&(entry as *const Entry as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        code[12..20].copy_from_slice(&(larp_replay_thunk as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        // SAFETY: inside the allocation above, still writable.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (stubs + i * STUB) as *mut u8, STUB) };
    }
    if !from_slab {
        let mut old = 0u32;
        // SAFETY: the allocation above.
        unsafe { VirtualProtect(stubs as *const _, bytes, PAGE_EXECUTE_READ, &mut old) };
    }
    for (i, &(target, end, _)) in functions.iter().enumerate() {
        // SAFETY: a whole function of mapped code, by contract; the detour
        // displaces whole instructions with no branch among them and none
        // into them, found by decoding.
        let placed = unsafe {
            match displaced(target, end) {
                Some((bytes, relative)) => detour(target, &bytes, &relative, stubs + i * STUB, &entries[i].original),
                None => Err(DetourError::OtherCode(target)),
            }
        };
        if let Err(e) = placed {
            failed.push((target, e));
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displaced_in_refuses_rip_relative_operand_followed_by_immediate() {
        // `cmp rax, qword ptr [rip+0x1000]; imm32 0` — the disp field is
        // not the instruction's last bytes, so re-aiming from the field's
        // end would address the wrong location. Refuse.
        let code = [
            0x48, 0x3B, 0x05, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC3,
        ];
        assert!(displaced_in(&code, 0x1_4000_1000).is_none());
    }

    #[test]
    fn displaced_in_accepts_rip_relative_operand_at_instruction_end() {
        // `mov rax, qword ptr [rip+0x1000]` (disp is last) then `ret`.
        let code = [0x48, 0x8B, 0x05, 0x00, 0x10, 0x00, 0x00, 0xC3];
        let (bytes, relative) = displaced_in(&code, 0x1_4000_1000).expect("disp-at-end is detourable");
        assert_eq!(bytes, &code[..7]);
        assert_eq!(relative, vec![3]);
    }
}
