//! Ported from Darner (crates/darner-loader/src/callhook.rs, GPL-3.0, TrustNo1,
//! git.gtahub.st/trustno1/Darner, release v2026.12.04.01) for the native mouse camera
//! (`larp_hle::mousehook`). Unchanged but for this note.
//!
//! Small hooks in the title's code: a `call rel32` redirected to a thunk
//! (call-site redirect), or a function entry turned into a jump to one
//! (entry hook). Same mechanism as the static TLS redirect (`crate::tls`):
//! generated code on a page within `rel32` reach of the image, the title's
//! bytes rewritten while no title code runs, after checking them.
//!
//! The thunk saves every volatile register, the flags and xmm0-5, calls a
//! routine of ours with a pointer to the saved general registers
//! ([`Regs`]), restores everything, runs the bytes it replaced (an entry
//! hook's prologue; nothing for a call site) and jumps on to the original
//! code: the title sees the same registers, flags and stack as without it.
//! The routine runs on a 16-byte aligned stack with its shadow space.
//!
//! A routine may replace [`Regs::ret`] (the return address of the call
//! being made) with an [`after_stub`]: the function then returns there,
//! the stub calls a second routine with the function's `rax` and a slot to
//! put the real return address in, and returns there with `rax` and xmm0
//! as the function left them.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The general registers as the thunk saved them, lowest address first;
/// `ret` is the return address on the stack (writable: see the module).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);
/// Called when a function whose return an [`after_stub`] took returns:
/// its `rax`, and the slot to write the real return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Whether `code` (5 bytes at address `site`) is `call target`.
pub fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]]))) as usize == target
}

/// The thunk: saves, calls `before`, restores, runs `replaced`, jumps to
/// `resume`. Position independent. Dynamically aligns `rsp` to 16 bytes via
/// `rbx` (`W8A-9`) so mid-function hooks where `rsp % 16 == 0` never fault on
/// aligned vector instructions, while preserving full 256-bit `ymm0..ymm5`.
fn before_thunk(before: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x53, 0x48, 0x89, 0xE3, 0x48, 0x83, 0xE4, 0xF0]); // push rbx; mov rbx, rsp; and rsp, -16
    c.extend([0x48, 0x81, 0xEC, 0xE0, 0, 0, 0]); // sub rsp, 0xE0 (0x20 shadow + 6*0x20 ymm)
    for x in 0..6u8 {
        let off = 0x20u32 + 0x20 * u32::from(x);
        if off < 0x80 {
            c.extend([0xC5, 0xFE, 0x7F, 0x44 | (x << 3), 0x24, off as u8]); // vmovdqu [rsp+disp8], ymmN
        } else {
            c.extend([0xC5, 0xFE, 0x7F, 0x84 | (x << 3), 0x24]);
            c.extend(off.to_le_bytes()); // vmovdqu [rsp+disp32], ymmN
        }
    }
    c.extend([0x48, 0x8D, 0x4B, 0x08]); // lea rcx, [rbx+8]: the saved Regs
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        let off = 0x20u32 + 0x20 * u32::from(x);
        if off < 0x80 {
            c.extend([0xC5, 0xFE, 0x6F, 0x44 | (x << 3), 0x24, off as u8]); // vmovdqu ymmN, [rsp+disp8]
        } else {
            c.extend([0xC5, 0xFE, 0x6F, 0x84 | (x << 3), 0x24]);
            c.extend(off.to_le_bytes()); // vmovdqu ymmN, [rsp+disp32]
        }
    }
    c.extend([0x48, 0x89, 0xDC, 0x5B]); // mov rsp, rbx; pop rbx
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// Thin integer-ABI thunk for verified integer-argument function boundaries
/// (`rcx/rdx/r8/r9` only, no live `xmm0..xmm5` arguments). Dynamically aligns
/// `rsp` to 16 bytes via `rbx` (`W8A-9`) so both entry and mid-function hooks stay safe.
fn before_thunk_int(before: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x53, 0x48, 0x89, 0xE3, 0x48, 0x83, 0xE4, 0xF0]); // push rbx; mov rbx, rsp; and rsp, -16
    c.extend([0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20 (shadow space)
    c.extend([0x48, 0x8D, 0x4B, 0x08]); // lea rcx, [rbx+8]: &Regs
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0x48, 0x89, 0xDC, 0x5B]); // mov rsp, rbx; pop rbx
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// The stub a function returns to when a [`Before`] routine took its
/// return ([`after_stub`]). Dynamically aligns `rsp` via `rbx` (`W8A-9`).
fn after_code(after: usize) -> Vec<u8> {
    let mut c = vec![
        0x48, 0x83, 0xEC, 0x08, // sub rsp, 8 (slot for real return address)
        0x50, // push rax
        0x53, // push rbx
        0x48, 0x89, 0xE3, // mov rbx, rsp ([rbx+0x10] = return slot)
        0x48, 0x83, 0xE4, 0xF0, // and rsp, -16
        0x48, 0x83, 0xEC, 0x40, // sub rsp, 0x40 (0x20 shadow + 0x20 ymm0)
    ];
    c.extend([0xC5, 0xFE, 0x7F, 0x44, 0x24, 0x20]); // vmovdqu [rsp+0x20], ymm0
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x53, 0x10]); // mov rcx, rax; lea rdx, [rbx+0x10]
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0xC5, 0xFE, 0x6F, 0x44, 0x24, 0x20]); // vmovdqu ymm0, [rsp+0x20]
    c.extend([0x48, 0x89, 0xDC, 0x5B, 0x58, 0xC3]); // mov rsp, rbx; pop rbx; pop rax; ret
    c
}

/// Thin integer-return [`after_stub_int`] stub (no `ymm0` save/restore; for
/// functions returning in `rax` or `void`). Dynamically aligns `rsp` via `rbx` (`W8A-9`).
fn after_code_int(after: usize) -> Vec<u8> {
    let mut c = vec![
        0x48, 0x83, 0xEC, 0x08, // sub rsp, 8
        0x50, // push rax
        0x53, // push rbx
        0x48, 0x89, 0xE3, // mov rbx, rsp ([rbx+0x10] = return slot)
        0x48, 0x83, 0xE4, 0xF0, // and rsp, -16
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20 (shadow)
    ];
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x53, 0x10]); // mov rcx, rax; lea rdx, [rbx+0x10]
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0x48, 0x89, 0xDC, 0x5B, 0x58, 0xC3]); // mov rsp, rbx; pop rbx; pop rax; ret
    c
}

/// Shared 64 KiB executable thunk arena so all callhooks near an image pack
/// into 1-2 4 KiB pages instead of allocating one separate 4 KiB page (and
/// iTLB entry) per hook.
const ARENA_SIZE: usize = 64 * 1024;
const ARENA_ALIGN: usize = 16;
const MAX_REL32_DIST: usize = crate::tls::MAX_REL32_DIST;

struct ThunkArena {
    base: usize,
    used: usize,
    cap: usize,
}

static THUNK_ARENAS: std::sync::Mutex<Vec<ThunkArena>> = std::sync::Mutex::new(Vec::new());

/// Places `code` (16-byte aligned) inside the co-located `stub_slab` when
/// available (and within `±0x7FFF_0000` of `near_to` when `require_near` is set),
/// falling back to a shared 64 KiB executable arena near `near_to`.
fn place(near_to: usize, code: &[u8]) -> Result<usize> {
    place_with_slab(near_to, true, code, crate::windows::alloc_from_stub_slab)
}

fn place_with_slab(
    near_to: usize,
    require_near: bool,
    code: &[u8],
    slab_alloc: impl FnOnce(usize, usize) -> Option<usize>,
) -> Result<usize> {
    if code.len() > ARENA_SIZE {
        bail!("hook thunk too large");
    }
    let slot_len = code.len().max(1).next_multiple_of(ARENA_ALIGN);
    let slab_addr = if require_near {
        crate::tls::try_stub_slab_near_with(near_to, 5, slot_len, ARENA_ALIGN, MAX_REL32_DIST, slab_alloc)
    } else {
        slab_alloc(slot_len, ARENA_ALIGN)
    };
    if let Some(addr) = slab_addr {
        // SAFETY: exclusively carved slice inside `stub_slab` (never freed via `VirtualFree`;
        // `write_slab_code` preserves pre-launch RWX for `finalize_large_page_protections`).
        if !unsafe { crate::tls::write_slab_code(addr, slot_len, code) } {
            bail!("VirtualProtect(hook thunk slab) failed: {}", std::io::Error::last_os_error());
        }
        return Ok(addr);
    }
    let mut arenas = THUNK_ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    let chosen = arenas.iter_mut().find(|a| {
        let aligned = a.used.next_multiple_of(ARENA_ALIGN);
        aligned + code.len() <= a.cap
            && (a.base + aligned).abs_diff(near_to) <= MAX_REL32_DIST
    });
    let (slot, page_start, page_len) = if let Some(arena) = chosen {
        let off = arena.used.next_multiple_of(ARENA_ALIGN);
        let addr = arena.base + off;
        arena.used = off + code.len();
        let ps = addr & !4095usize;
        let pe = (addr + code.len()).next_multiple_of(4096);
        (addr, ps, pe - ps)
    } else {
        let block = crate::tls::near_block(near_to, 0, ARENA_SIZE)? as usize;
        // Fill unused bytes with `int3` (0xCC) before exposing as RX.
        // SAFETY: freshly allocated writable `ARENA_SIZE`-byte region.
        unsafe { std::ptr::write_bytes(block as *mut u8, 0xCC, ARENA_SIZE) };
        let mut old = 0;
        // SAFETY: our fresh arena.
        if unsafe { VirtualProtect(block as _, ARENA_SIZE, PAGE_EXECUTE_READ, &mut old) } == 0 {
            bail!("VirtualProtect(hook arena) failed: {}", std::io::Error::last_os_error());
        }
        arenas.push(ThunkArena {
            base: block,
            used: code.len(),
            cap: ARENA_SIZE,
        });
        (block, block, code.len().next_multiple_of(4096))
    };
    let mut old = 0;
    // SAFETY: startup-only hook placement into our exclusively owned arena slice.
    if unsafe { VirtualProtect(page_start as _, page_len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        bail!("VirtualProtect(hook thunk RWX) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: writable slice within our owned arena.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), slot as *mut u8, code.len()) };
    let mut dummy = 0;
    // SAFETY: restore W^X (`PAGE_EXECUTE_READ`) and flush icache.
    if unsafe { VirtualProtect(page_start as _, page_len, PAGE_EXECUTE_READ, &mut dummy) } == 0 {
        bail!("VirtualProtect(hook thunk RX) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: flush icache for the freshly written thunk bytes.
    unsafe { FlushInstructionCache(GetCurrentProcess(), slot as _, code.len()) };
    Ok(slot)
}

/// Writes `bytes` over the code at `at`.
///
/// # Safety
/// `at..at + bytes.len()` is mapped code no thread is running.
unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<()> {
    let mut old = 0;
    // SAFETY: the caller's range.
    if !unsafe { crate::windows::protect_for_patch(at, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } {
        bail!("VirtualProtect(code) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: writable now; see the caller's promise.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        crate::windows::restore_after_patch(at, bytes.len(), old);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
    }
    Ok(())
}

fn rel32(from_end: usize, to: usize) -> Result<[u8; 4]> {
    let rel = to as i64 - from_end as i64;
    match i32::try_from(rel) {
        Ok(r) => Ok(r.to_le_bytes()),
        Err(_) => bail!("hook thunk out of rel32 reach"),
    }
}

/// Redirects the `call target` at `site` to a thunk that runs `before`,
/// then `target`. Refuses (and changes nothing) unless the 5 bytes there
/// are that call.
///
/// # Safety
/// `site` is mapped title code that no thread runs yet.
pub unsafe fn redirect_call(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if !is_call_to(found, site, target) {
        bail!("bytes at {site:#x} are {found:02x?}, not a call to {target:#x}");
    }
    let thunk = place(site, &before_thunk(before as usize, &[], target))?;
    let mut call = vec![0xE8];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller's promise.
    unsafe { write_code(site, &call) }
}

/// Redirects the `call target` at `site` to a thin integer-ABI thunk (no YMM
/// save/restore; only for verified integer-argument function call sites).
///
/// # Safety
/// `site` is mapped title code that no thread runs yet, and `target` takes no
/// floating-point/vector arguments in `xmm0..xmm5`.
pub unsafe fn redirect_call_int(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if !is_call_to(found, site, target) {
        bail!("bytes at {site:#x} are {found:02x?}, not a call to {target:#x}");
    }
    let thunk = place(site, &before_thunk_int(before as usize, &[], target))?;
    let mut call = vec![0xE8];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller's promise.
    unsafe { write_code(site, &call) }
}

/// Turns the function entry at `entry`, whose first bytes must be
/// `prologue` (whole instructions, position independent, at least 5
/// bytes), into a jump to a thunk that runs `before`, then the prologue,
/// then the function from `entry + prologue.len()`. Refuses (and changes
/// nothing) if the bytes differ.
///
/// # Safety
/// `entry` is mapped title code that no thread runs yet, and no code jumps
/// into the middle of the prologue.
pub unsafe fn hook_entry(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
    if prologue.len() < 5 {
        bail!("a prologue of {} bytes has no room for a jump", prologue.len());
    }
    if !crate::detour::whole_instructions(prologue) {
        bail!("prologue of {} bytes at {entry:#x} splits an x86-64 instruction", prologue.len());
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
    }
    let thunk = place(entry, &before_thunk(before as usize, prologue, entry + prologue.len()))?;
    let mut jump = vec![0xE9];
    jump.extend(rel32(entry + 5, thunk)?);
    jump.resize(prologue.len(), 0x90);
    // SAFETY: the caller's promise.
    unsafe { write_code(entry, &jump) }
}

/// Turns the integer-ABI function entry at `entry` into a jump to a thin
/// GPR-only thunk (no YMM save/restore; only for verified function entries
/// whose callers pass no FP/vector args in `xmm0..xmm5`).
///
/// # Safety
/// `entry` is mapped title code that no thread runs yet, no code jumps into
/// the middle of `prologue`, and the hooked function takes only GPR arguments.
pub unsafe fn hook_entry_int(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
    if prologue.len() < 5 {
        bail!("a prologue of {} bytes has no room for a jump", prologue.len());
    }
    if !crate::detour::whole_instructions(prologue) {
        bail!("prologue of {} bytes at {entry:#x} splits an x86-64 instruction", prologue.len());
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
    }
    let thunk = place(entry, &before_thunk_int(before as usize, prologue, entry + prologue.len()))?;
    let mut jump = vec![0xE9];
    jump.extend(rel32(entry + 5, thunk)?);
    jump.resize(prologue.len(), 0x90);
    // SAFETY: the caller's promise.
    unsafe { write_code(entry, &jump) }
}

/// Writes `new` over the code at `at` if the bytes there are `expected`
/// and `[at, at + new.len())` lies inside `[base, base + size)` (`09-darner ec8010af`).
///
/// # Safety
/// `[base, base + size)` is a mapped title image that no thread runs yet.
pub unsafe fn patch_bytes_in(
    base: usize,
    size: usize,
    at: usize,
    expected: &[u8],
    new: &[u8],
) -> Result<()> {
    if new.len() != expected.len() {
        bail!(
            "a patch of {} bytes over the {} checked at {at:#x} would write what it did not check",
            new.len(),
            expected.len()
        );
    }
    if at
        .checked_sub(base)
        .and_then(|offset| offset.checked_add(new.len()))
        .is_none_or(|end| end > size)
    {
        bail!(
            "a patch of {} bytes at {at:#x} is not inside the image at {base:#x} ({size} bytes)",
            new.len()
        );
    }
    // SAFETY: checked to lie within `[base, base + size)` with equal lengths.
    unsafe { patch_bytes(at, expected, new) }
}

/// Writes `new` over the code at `at` if the bytes there are `expected`
/// (refuses, changing nothing, if lengths differ or bytes differ).
///
/// # Safety
/// `at` is mapped title code that no thread runs yet.
pub unsafe fn patch_bytes(at: usize, expected: &[u8], new: &[u8]) -> Result<()> {
    if new.len() != expected.len() {
        bail!(
            "a patch of {} bytes over the {} checked at {at:#x} would write what it did not check",
            new.len(),
            expected.len()
        );
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, expected.len()) };
    if found != expected {
        bail!("bytes at {at:#x} are {found:02x?}, expected {expected:02x?}");
    }
    // SAFETY: the caller's promise; same length as checked above.
    unsafe { write_code(at, new) }
}

/// The address of a stub that calls `after` (see the module); one per
/// routine, made once.
pub fn after_stub(after: After) -> Result<usize> {
    static MADE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    static NEAR: AtomicUsize = AtomicUsize::new(0);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = made.iter().find(|m| m.0 == after as usize) {
        return Ok(stub);
    }
    // Anywhere does: the stub is reached by a return, not a rel32.
    let near_to = match NEAR.load(Ordering::Relaxed) {
        0 => after as usize,
        n => n,
    };
    let stub = place_with_slab(
        near_to,
        false,
        &after_code(after as usize),
        crate::windows::alloc_from_stub_slab,
    )?;
    NEAR.store(stub, Ordering::Relaxed);
    made.push((after as usize, stub));
    Ok(stub)
}

/// Thin integer-return variant of [`after_stub`] (no `ymm0` save/restore; for
/// hooked functions returning in `rax` or `void`).
pub fn after_stub_int(after: After) -> Result<usize> {
    static MADE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    static NEAR: AtomicUsize = AtomicUsize::new(0);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = made.iter().find(|m| m.0 == after as usize) {
        return Ok(stub);
    }
    let near_to = match NEAR.load(Ordering::Relaxed) {
        0 => after as usize,
        n => n,
    };
    let stub = place_with_slab(
        near_to,
        false,
        &after_code_int(after as usize),
        crate::windows::alloc_from_stub_slab,
    )?;
    NEAR.store(stub, Ordering::Relaxed);
    made.push((after as usize, stub));
    Ok(stub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static ENTRY_SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static RETURNED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    static STUB: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn target(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a * 1000 + b * 100 + c * 10 + d
    }

    unsafe extern "C" fn record(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { *regs };
        SEEN.lock().unwrap().push(r);
    }

    thread_local! {
        static RETURNS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn take_return(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { &mut *regs };
        ENTRY_SEEN.lock().unwrap().push(*r);
        RETURNS.with(|s| s.borrow_mut().push(r.ret));
        r.ret = STUB.load(Ordering::Relaxed) as u64;
    }

    unsafe extern "C" fn returned(rax: u64, slot: *mut u64) {
        let ret = RETURNS.with(|s| s.borrow_mut().pop()).expect("a taken return");
        RETURNED.lock().unwrap().push((rax, ret));
        // SAFETY: the stub's slot.
        unsafe { *slot = ret };
    }

    /// Writable code of ours near `to`: `bytes` at its start.
    fn code_page(to: usize, bytes: &[u8]) -> usize {
        let page = crate::tls::near(to, 0).unwrap();
        // SAFETY: our fresh page.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), page, bytes.len()) };
        let mut old = 0;
        // SAFETY: our page.
        unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) };
        page as usize
    }

    #[test]
    fn a_call_is_recognised_by_its_bytes() {
        let site = 0x1_4000_1000usize;
        let target = 0x1_4000_1040usize;
        let mut code = vec![0xE8];
        code.extend(((target - site - 5) as i32).to_le_bytes());
        assert!(is_call_to(&code, site, target));
        assert!(!is_call_to(&code, site, target + 1));
        code[0] = 0xE9;
        assert!(!is_call_to(&code, site, target));
        assert!(!is_call_to(&code[..4], site, target));
    }

    #[test]
    fn a_redirected_call_runs_the_routine_then_the_target_with_the_same_registers() {
        let t = target as *const () as usize;
        // sub rsp,0x28; call target; add rsp,0x28; ret
        let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let probe = crate::tls::near(t, 0).unwrap() as usize;
        code[5..9].copy_from_slice(&rel32(probe + 9, t).unwrap());
        // SAFETY: our fresh page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), probe as *mut u8, code.len()) };
        let mut old = 0;
        // SAFETY: our page.
        unsafe { VirtualProtect(probe as _, 4096, PAGE_EXECUTE_READ, &mut old) };
        let site = probe + 4;
        // SAFETY: our executable page with that four-argument Win64 routine.
        let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(probe) };
        // Wrong target: refused, nothing changed.
        // SAFETY: our page, not running.
        assert!(unsafe { redirect_call(site, t + 1, record) }.is_err());
        // SAFETY: our page, not running.
        unsafe { redirect_call(site, t, record) }.unwrap();
        SEEN.lock().unwrap().clear();
        assert_eq!(f(1, 2, 3, 4), 1234);
        assert_eq!(f(5, 6, 7, 8), 5678);
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!((seen[0].rcx, seen[0].rdx, seen[0].r8, seen[0].r9), (1, 2, 3, 4));
        assert_eq!(seen[0].ret as usize, site + 5);
        assert_eq!((seen[1].rcx, seen[1].r9), (5, 8));
    }

    #[test]
    fn an_entry_hook_sees_the_arguments_and_the_return() {
        // push rsi; push rdi; push rbx; sub rsp,0x20 | lea rax,[rcx+rdx] |
        // add rsp,0x20; pop rbx; pop rdi; pop rsi; ret
        let prologue = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
        let mut code = prologue.to_vec();
        code.extend([0x48, 0x8D, 0x04, 0x11, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
        let entry = code_page(record as *const () as usize, &code);
        STUB.store(after_stub(returned).unwrap(), Ordering::Relaxed);
        // SAFETY: our page, not running.
        assert!(unsafe { hook_entry(entry, &[0x55, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], take_return) }.is_err());
        // SAFETY: as above: refused, so the bytes are as they were.
        assert_eq!(unsafe { std::slice::from_raw_parts(entry as *const u8, 7) }, &prologue);
        // SAFETY: our page, not running.
        unsafe { hook_entry(entry, &prologue, take_return) }.unwrap();
        // SAFETY: our executable page with that two-argument Win64 routine.
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        ENTRY_SEEN.lock().unwrap().clear();
        RETURNED.lock().unwrap().clear();
        assert_eq!(f(40, 2), 42);
        assert_eq!(f(7, 8), 15);
        let seen = ENTRY_SEEN.lock().unwrap().clone();
        assert_eq!((seen[0].rcx, seen[0].rdx), (40, 2));
        let back = RETURNED.lock().unwrap().clone();
        assert_eq!(back.iter().map(|b| b.0).collect::<Vec<_>>(), [42, 15]);
        assert_eq!(back[0].1, seen[0].ret);
    }

    #[test]
    fn thin_int_hooks_pack_into_shared_arena_and_preserve_regs_and_return() {
        let prologue = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
        let mut code = prologue.to_vec();
        code.extend([0x48, 0x8D, 0x04, 0x11, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
        let entry = code_page(record as *const () as usize, &code);
        let stub1 = after_stub_int(returned).unwrap();
        let stub2 = place(stub1, &before_thunk_int(record as *const () as usize, &[], entry)).unwrap();
        // Both placements near each other must share the same 64 KiB arena.
        assert_eq!(stub1 & !(ARENA_SIZE - 1), stub2 & !(ARENA_SIZE - 1));
        STUB.store(stub1, Ordering::Relaxed);
        // SAFETY: our fresh executable page, not running.
        unsafe { hook_entry_int(entry, &prologue, take_return) }.unwrap();
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        ENTRY_SEEN.lock().unwrap().clear();
        RETURNED.lock().unwrap().clear();
        assert_eq!(f(100, 23), 123);
        let seen = ENTRY_SEEN.lock().unwrap().clone();
        assert_eq!((seen[0].rcx, seen[0].rdx), (100, 23));
        let back = RETURNED.lock().unwrap().clone();
        assert_eq!(back[0].0, 123);
        assert_eq!(back[0].1, seen[0].ret);
    }

    #[test]
    fn place_uses_in_range_stub_slab_and_falls_back_when_far_or_none() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        let near_to = record as *const () as usize;
        let code = [0x90u8, 0x90, 0xC3];

        // 1. Out-of-range slab allocation is rejected and falls back cleanly within rel32 reach.
        let far = near_to.wrapping_add(0x8000_0000);
        let fallback_far = place_with_slab(near_to, true, &code, |_, _| Some(far)).unwrap();
        assert_ne!(fallback_far, far);
        assert!(fallback_far.abs_diff(near_to) <= MAX_REL32_DIST);

        // 2. Exhausted slab (`None`) falls back cleanly within rel32 reach.
        let fallback_none = place_with_slab(near_to, true, &code, |_, _| None).unwrap();
        assert!(fallback_none.abs_diff(near_to) <= MAX_REL32_DIST);

        // 3. In-range RWX slab slice is used directly, padded with 0xCC, and keeps RWX pre-finalize.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let placed = place_with_slab(page, true, &code, |_, _| Some(page + 32)).unwrap();
        assert_eq!(placed, page + 32);
        let slice = unsafe { std::slice::from_raw_parts(placed as *const u8, ARENA_ALIGN) };
        assert_eq!(&slice[..3], &code);
        assert!(slice[3..].iter().all(|&b| b == 0xCC));
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(unsafe { VirtualQuery(page as _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) }, 0);
        assert_eq!(mbi.Protect, PAGE_EXECUTE_READWRITE);
        // SAFETY: freeing our test-only page (not a real `stub_slab`).
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }
}
