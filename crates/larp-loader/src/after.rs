//! Something of ours done right after one call in the title's code returns,
//! whatever the function called takes and returns.
//!
//! The call (`E8 rel32`) is aimed at a stub that names the site and jumps
//! to a thunk. The thunk keeps the return address aside, puts its own
//! second half in its place and jumps to the function the title called,
//! which so runs with the argument registers (rcx, rdx, r8, r9, r10, xmm0
//! to xmm3) and the stack exactly as the title set them. When it returns, the thunk calls what was asked for, with the
//! first argument (rcx) the function was called with, and returns to the
//! title with the function's rax and xmm0. While the function runs, a walk
//! of the thread's stack is wrong above it: the address it returns to is
//! no function's.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::detour::{DetourError, call_site};

/// Shared 64 KiB RX stub slab packing all `call_after` 32-byte stubs into
/// 1–2 contiguous pages instead of allocating one full 4 KiB page + iTLB entry per site (Wave C.3).
struct AfterSlab {
    base: usize,
    used: usize,
}
const AFTER_SLAB_BYTES: usize = 64 * 1024;
const AFTER_STUB_STRIDE: usize = 32;
static AFTER_SLAB: Mutex<AfterSlab> = Mutex::new(AfterSlab { base: 0, used: 0 });

unsafe fn alloc_after_stub(code: &[u8]) -> Option<usize> {
    if code.len() > AFTER_STUB_STRIDE {
        return None;
    }
    // Prefer the trailing co-located `stub_slab` (when active and within ±2 GiB of the
    // image, `call_site` also emits a direct `call rel32` without a relay).
    if let Some(addr) = crate::windows::alloc_from_stub_slab(AFTER_STUB_STRIDE, AFTER_STUB_STRIDE) {
        // SAFETY: exclusively carved slice inside `stub_slab` (never freed via `VirtualFree`;
        // `write_slab_code` preserves pre-launch RWX instead of stripping execute permission).
        return unsafe { crate::tls::write_slab_code(addr, AFTER_STUB_STRIDE, code) }.then_some(addr);
    }
    let mut slab = AFTER_SLAB.lock().unwrap_or_else(|e| e.into_inner());
    if slab.base == 0 || slab.used + AFTER_STUB_STRIDE > AFTER_SLAB_BYTES {
        // SAFETY: reserving a fresh RW slab that we immediately flip to RX after writing.
        let p = unsafe { VirtualAlloc(std::ptr::null(), AFTER_SLAB_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        if p == 0 {
            return None;
        }
        slab.base = p;
        slab.used = 0;
    }
    let addr = slab.base + slab.used;
    let mut old = 0u32;
    // SAFETY: called at startup before title threads run; toggle RW -> write -> RX + FlushInstructionCache.
    unsafe {
        if VirtualProtect(addr as *const _, AFTER_STUB_STRIDE, PAGE_READWRITE, &mut old) == 0 {
            return None;
        }
        std::ptr::write_bytes(addr as *mut u8, 0xCC, AFTER_STUB_STRIDE);
        std::ptr::copy_nonoverlapping(code.as_ptr(), addr as *mut u8, code.len());
        let mut ignored = 0u32;
        VirtualProtect(addr as *const _, AFTER_STUB_STRIDE, PAGE_EXECUTE_READ, &mut ignored);
        FlushInstructionCache(GetCurrentProcess(), addr as *const _, AFTER_STUB_STRIDE);
    }
    slab.used += AFTER_STUB_STRIDE;
    Some(addr)
}

/// Panics of a routine run after a call, caught so `extern "C"` never aborts.
static ROUTINE_PANICS: AtomicU64 = AtomicU64::new(0);
/// Returns met with no call entered on their thread (must be 0).
static UNPAIRED: AtomicU64 = AtomicU64::new(0);

/// Panics caught in routines run after a call (must be 0).
pub fn after_routine_panics() -> u64 {
    ROUTINE_PANICS.load(Ordering::Relaxed)
}

/// Returns met with no call entered on their thread (must be 0).
pub fn after_unpaired() -> u64 {
    UNPAIRED.load(Ordering::Relaxed)
}

/// A site: the function its call named, and what runs after it (with the
/// call's rcx and the site's cookie). Leaked once at detour install so `enter`
/// and `leave` never touch a global mutex.
#[derive(Clone, Copy)]
struct Site {
    callee: usize,
    after: fn(usize, usize),
    cookie: usize,
}

thread_local! {
    /// The calls under way on this thread: site pointer, return address, rcx.
    static UNDER_WAY: RefCell<Vec<(*const Site, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

extern "C" fn enter(site: *const Site, back: usize, first: usize) -> usize {
    UNDER_WAY.with_borrow_mut(|calls| calls.push((site, back, first)));
    // SAFETY: `site` is a leaked `&'static Site` created in `call_after`.
    unsafe { (*site).callee }
}

extern "C" fn leave() -> usize {
    let Some((site, back, first)) =
        UNDER_WAY.try_with(|c| c.try_borrow_mut().ok().and_then(|mut c| c.pop())).ok().flatten()
    else {
        UNPAIRED.fetch_add(1, Ordering::Relaxed);
        let text = "larp: after-call stub reached with no call entered on this thread (larp-loader after.rs); aborting";
        eprintln!("{text}");
        tracing::error!("{text}");
        std::process::abort();
    };
    // SAFETY: `site` is a leaked `&'static Site` created in `call_after`.
    let site = unsafe { *site };
    // Our routine only: the title's function has returned already. A panic in
    // it is caught and logged so the title continues instead of aborting across
    // the `extern "C"` boundary.
    if let Err(p) = std::panic::catch_unwind(move || (site.after)(first, site.cookie)) {
        routine_panicked(site.callee, p);
    }
    back
}

#[cold]
#[inline(never)]
fn routine_panicked(callee: usize, p: Box<dyn std::any::Any + Send>) {
    let n = ROUTINE_PANICS.fetch_add(1, Ordering::Relaxed) + 1;
    let what = p
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(non-string panic)".into());
    if n <= 16 {
        let text = format!(
            "hook guard: after-call routine for callee {callee:#x} panicked ({what}); skipped (count {n})"
        );
        eprintln!("{text}");
        tracing::error!("{text}");
    }
}

unsafe extern "C" {
    fn larp_after_thunk();
}

std::arch::global_asm!(
    "
    .globl larp_after_thunk
    .def larp_after_thunk; .scl 2; .type 32; .endef
larp_after_thunk:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0xA8
    vmovdqu [rsp + 0x20], ymm0
    vmovdqu [rsp + 0x40], ymm1
    vmovdqu [rsp + 0x60], ymm2
    vmovdqu [rsp + 0x80], ymm3
    mov [rsp + 0xA0], r10
    mov r8, rcx
    mov rdx, [rsp + 0xC8]
    mov rcx, r11
    call {enter}
    vmovdqu ymm0, [rsp + 0x20]
    vmovdqu ymm1, [rsp + 0x40]
    vmovdqu ymm2, [rsp + 0x60]
    vmovdqu ymm3, [rsp + 0x80]
    mov r10, [rsp + 0xA0]
    add rsp, 0xA8
    pop r9
    pop r8
    pop rdx
    pop rcx
    lea r11, [rip + 2f]
    mov [rsp], r11
    jmp rax
2:
    sub rsp, 0x50
    mov [rsp + 0x20], rax
    vmovdqu [rsp + 0x28], ymm0
    call {leave}
    mov r11, rax
    mov rax, [rsp + 0x20]
    vmovdqu ymm0, [rsp + 0x28]
    add rsp, 0x50
    jmp r11
    ",
    enter = sym enter,
    leave = sym leave,
);

/// Makes the call at `target` (the bytes `old`, `E8 rel32`) run `after`
/// when the function it names has returned, with the rcx that function
/// was called with and `cookie`.
///
/// # Safety
/// `target` is a call instruction of mapped title code with the bytes
/// `old`; the function it names returns to its caller (no jump out past
/// it, no exception through it); no title code runs yet.
pub unsafe fn call_after(target: usize, old: &[u8; 5], after: fn(usize, usize), cookie: usize) -> Result<(), DetourError> {
    const STUB: usize = 24;
    // SAFETY: mapped code, by contract; check before leaking `Site` or consuming a slab slot.
    if old[0] != 0xE8 || unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let callee = (target + 5).wrapping_add_signed(i32::from_le_bytes([old[1], old[2], old[3], old[4]]) as isize);
    let site: *const Site = Box::leak(Box::new(Site { callee, after, cookie }));
    // `mov r11, site_ptr; mov rax, thunk; jmp rax`, in a page of its own.
    let mut code = [0xCCu8; STUB];
    code[..2].copy_from_slice(&[0x49, 0xBB]);
    code[2..10].copy_from_slice(&(site as usize as u64).to_le_bytes());
    code[10..12].copy_from_slice(&[0x48, 0xB8]);
    code[12..20].copy_from_slice(&(larp_after_thunk as *const () as u64).to_le_bytes());
    code[20..22].copy_from_slice(&[0xFF, 0xE0]);
    // SAFETY: packed into shared RX slab (toggled RW -> RX + FlushInstructionCache);
    // the call is replaced as `call_site` requires, by contract.
    unsafe {
        let Some(stub) = alloc_after_stub(&code) else {
            return Err(DetourError::NoRoom(target));
        };
        call_site(target, old, stub)
    }
}
