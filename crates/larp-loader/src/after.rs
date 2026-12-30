//! Something of ours done right after one call in the title's code returns.
//! Preserves Windows x64 integer arguments (`rcx, rdx, r8, r9`), volatile `r10`,
//! and `YMM0..YMM5` across entry, plus return registers `rax, rdx`, and
//! `YMM0..YMM3` across return (`02-larpcity #506`, `3208b5d6a`, GPL-3.0-or-later).
//!
//! The call (`E8 rel32`) is aimed at a stub packed into our shared RX slab that
//! names the leaked `Site` and jumps to `larp_after_thunk`. The thunk saves the
//! return slot, redirects it to `larp_after_return`, restores argument registers
//! and jumps to the callee. On return, `larp_after_return` restores the original
//! return slot *before* calling `after`, so stack walking from the callback sees
//! the title caller. Panics in `after` are logged and abort cleanly instead of
//! unwinding through the asm thunk.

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
    /// The calls under way on this thread: site pointer, return address, rcx, return slot.
    static UNDER_WAY: RefCell<Vec<(*const Site, usize, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

#[cold]
#[inline(never)]
fn abort_after_logging(text: &str) -> ! {
    eprintln!("{text}");
    tracing::error!("{text}");
    crate::log_crash(text);
    std::process::abort()
}

extern "C" fn enter(site: *const Site, ret_slot: *mut usize, first: usize) -> usize {
    if site.is_null() {
        abort_after_logging("call_after: enter received a null site");
    }
    if ret_slot.is_null() {
        abort_after_logging("call_after: enter received a null return slot");
    }
    // SAFETY: `site` is a leaked `&'static Site` created in `call_after`;
    // `ret_slot` points to the live call return slot on the current stack.
    let callee = unsafe { (*site).callee };
    let back = unsafe { ret_slot.read() };
    UNDER_WAY.with_borrow_mut(|calls| calls.push((site, back, first, ret_slot as usize)));
    // SAFETY: same live return slot; `larp_after_return` restores `back` before
    // invoking `after`, so stack walks from the callback reach the caller.
    unsafe { ret_slot.write(larp_after_return as *const () as usize) };
    callee
}

extern "C" fn leave(ret_slot: *mut usize) -> usize {
    let Some((site, back, first, saved_slot)) =
        UNDER_WAY.try_with(|c| c.try_borrow_mut().ok().and_then(|mut c| c.pop())).ok().flatten()
    else {
        UNPAIRED.fetch_add(1, Ordering::Relaxed);
        abort_after_logging(
            "larp: after-call stub reached with no call entered on this thread (larp-loader after.rs); aborting",
        );
    };
    if ret_slot.is_null() {
        abort_after_logging("call_after: return thunk received a null return slot");
    }
    if saved_slot != ret_slot as usize {
        abort_after_logging("call_after: return thunk received a different return slot than enter");
    }
    if site.is_null() {
        abort_after_logging("call_after: return thunk received a null site");
    }
    // SAFETY: restore original caller return address before running `after`.
    unsafe { ret_slot.write(back) };
    // SAFETY: `site` is a leaked `&'static Site` created in `call_after`.
    let site = unsafe { *site };
    if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (site.after)(first, site.cookie))) {
        routine_panicked(site.callee, p);
        abort_after_logging(&format!(
            "call_after: the hook after the call to {:#x} panicked; stopping",
            site.callee
        ));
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
            "hook guard: after-call routine for callee {callee:#x} panicked ({what}) (count {n})"
        );
        eprintln!("{text}");
        tracing::error!("{text}");
    }
}

unsafe extern "C" {
    fn larp_after_thunk();
    fn larp_after_return();
}

std::arch::global_asm!(
    "
    .section .text,\"xr\"
    .globl larp_after_thunk
    .def larp_after_thunk; .scl 2; .type 32; .endef
    .seh_proc larp_after_thunk
larp_after_thunk:
    sub rsp, 0x118
    .seh_stackalloc 0x118
    .seh_endprologue
    mov [rsp + 0x20], rcx
    mov [rsp + 0x28], rdx
    mov [rsp + 0x30], r8
    mov [rsp + 0x38], r9
    mov [rsp + 0x40], r10
    vmovdqu [rsp + 0x50], ymm0
    vmovdqu [rsp + 0x70], ymm1
    vmovdqu [rsp + 0x90], ymm2
    vmovdqu [rsp + 0xB0], ymm3
    vmovdqu [rsp + 0xD0], ymm4
    vmovdqu [rsp + 0xF0], ymm5
    mov r8, rcx
    lea rdx, [rsp + 0x118]
    mov rcx, r11
    call {enter}
    mov rcx, [rsp + 0x20]
    mov rdx, [rsp + 0x28]
    mov r8, [rsp + 0x30]
    mov r9, [rsp + 0x38]
    mov r10, [rsp + 0x40]
    vmovdqu ymm0, [rsp + 0x50]
    vmovdqu ymm1, [rsp + 0x70]
    vmovdqu ymm2, [rsp + 0x90]
    vmovdqu ymm3, [rsp + 0xB0]
    vmovdqu ymm4, [rsp + 0xD0]
    vmovdqu ymm5, [rsp + 0xF0]
    add rsp, 0x118
    jmp rax
    .seh_endproc

    .globl larp_after_return
    .def larp_after_return; .scl 2; .type 32; .endef
    .seh_proc larp_after_return
larp_after_return:
    # Callee's ret popped the hook address; RSP is 16-byte aligned.
    # Reserve 0xB8 bytes below the caller's restored return slot at [rsp + 0xB8].
    sub rsp, 0xC0
    .seh_stackalloc 0xB8
    .seh_endprologue
    mov [rsp + 0x20], rax
    mov [rsp + 0x28], rdx
    vmovdqu [rsp + 0x30], ymm0
    vmovdqu [rsp + 0x50], ymm1
    vmovdqu [rsp + 0x70], ymm2
    vmovdqu [rsp + 0x90], ymm3
    lea rcx, [rsp + 0xB8]
    call {leave}
    mov [rsp + 0xB8], rax
    mov rax, [rsp + 0x20]
    mov rdx, [rsp + 0x28]
    vmovdqu ymm0, [rsp + 0x30]
    vmovdqu ymm1, [rsp + 0x50]
    vmovdqu ymm2, [rsp + 0x70]
    vmovdqu ymm3, [rsp + 0x90]
    add rsp, 0xB8
    ret
    .seh_endproc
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
    let site: *mut Site = Box::into_raw(Box::new(Site { callee, after, cookie }));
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
            drop(Box::from_raw(site));
            return Err(DetourError::NoRoom(target));
        };
        let res = call_site(target, old, stub);
        if res.is_err() {
            drop(Box::from_raw(site));
        }
        res
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::arch::x86_64::__m128;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::Memory::VirtualFree;
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    #[test]
    fn call_after_preserves_win64_regs_and_unwinds_to_caller() {
        static SEEN_FIRST: AtomicUsize = AtomicUsize::new(0);
        static SEEN_COOKIE: AtomicUsize = AtomicUsize::new(0);
        static UNWIND_FOUND: AtomicBool = AtomicBool::new(false);

        fn clobber_and_record(first: usize, cookie: usize) {
            SEEN_FIRST.store(first, Ordering::Relaxed);
            SEEN_COOKIE.store(cookie, Ordering::Relaxed);
            let mut frames: [*mut std::ffi::c_void; 32] = [std::ptr::null_mut(); 32];
            let count = unsafe {
                RtlCaptureStackBackTrace(
                    0,
                    frames.len() as u32,
                    frames.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) as usize
            };
            UNWIND_FOUND.store(
                frames[..count].iter().any(|f| *f as usize == cookie),
                Ordering::Relaxed,
            );
            unsafe {
                std::arch::asm!(
                    "xor rdx, rdx",
                    "xorps xmm0, xmm0",
                    "xorps xmm1, xmm1",
                    "xorps xmm2, xmm2",
                    "xorps xmm3, xmm3",
                    "xorps xmm4, xmm4",
                    "xorps xmm5, xmm5",
                    out("rdx") _,
                    out("xmm0") _,
                    out("xmm1") _,
                    out("xmm2") _,
                    out("xmm3") _,
                    out("xmm4") _,
                    out("xmm5") _,
                );
            }
        }

        const PAGE: usize = 0x1000;
        unsafe {
            let anchor = clobber_and_record as *const () as usize;
            let page = crate::tls::near(anchor, PAGE).expect("near test page") as usize;
            let caller_code: [u8; 14] = [
                0x48, 0x83, 0xEC, 0x28, 0xE8, 0x1B, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3,
            ];
            let callee_code: [u8; 14] = [
                0x48, 0x8D, 0x81, 0x00, 0x01, 0x00, 0x00, // lea rax, [rcx + 0x100]
                0x0F, 0x58, 0xC4, // addps xmm0, xmm4
                0x0F, 0x58, 0xCD, // addps xmm1, xmm5
                0xC3,
            ];
            std::ptr::copy_nonoverlapping(caller_code.as_ptr(), page as *mut u8, caller_code.len());
            std::ptr::copy_nonoverlapping(callee_code.as_ptr(), (page + 0x24) as *mut u8, callee_code.len());
            let mut was = 0u32;
            assert_ne!(VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut was), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x40);
            call_after(page + 4, &[0xE8, 0x1B, 0x00, 0x00, 0x00], clobber_and_record, page + 9)
                .expect("call_after install");
            let v = |f: f32| -> __m128 { std::mem::transmute([f, f + 1.0, f + 2.0, f + 3.0]) };
            let back = |m: __m128| -> [f32; 4] { std::mem::transmute(m) };
            let (mut x0, mut x1, mut x2, mut x3) = (v(1.0), v(10.0), v(20.0), v(30.0));
            let (x4, x5) = (v(100.0), v(200.0));
            let (out_rax, out_rdx): (usize, usize);
            std::arch::asm!(
                "sub rsp, 0x20",
                "call {entry}",
                "add rsp, 0x20",
                entry = in(reg) page,
                in("rcx") 0x42usize,
                lateout("rax") out_rax,
                inout("rdx") 0x55AA_55AAusize => out_rdx,
                inout("xmm0") x0,
                inout("xmm1") x1,
                inout("xmm2") x2,
                inout("xmm3") x3,
                in("xmm4") x4,
                in("xmm5") x5,
                clobber_abi("win64"),
            );
            assert_eq!(SEEN_FIRST.load(Ordering::Relaxed), 0x42);
            assert_eq!(SEEN_COOKIE.load(Ordering::Relaxed), page + 9);
            assert_eq!(out_rax, 0x142);
            assert_eq!(out_rdx, 0x55AA_55AA);
            assert!(UNWIND_FOUND.load(Ordering::Relaxed));
            assert_eq!(back(x0), [101.0, 103.0, 105.0, 107.0]);
            assert_eq!(back(x1), [210.0, 212.0, 214.0, 216.0]);
            assert_eq!(back(x2), [20.0, 21.0, 22.0, 23.0]);
            assert_eq!(back(x3), [30.0, 31.0, 32.0, 33.0]);
            assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
        }
    }
}
