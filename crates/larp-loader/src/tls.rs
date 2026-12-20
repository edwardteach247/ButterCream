//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index.
//!
//! Fast path (`LARP_TLS_DIRECT`, default ON): allocate two Win32 dynamic TLS
//! slots `(slot_block, slot_ptr)` in `TEB->TlsSlots[0..64]` (`gs:[0x1480 + s*8]`),
//! runtime-verified on the current thread before patching. Each thread stores
//! its static TLS block pointer `tls_array[index]` in `TlsSlots[slot_block]`
//! and `&TEB->TlsSlots[slot_block]` in `TlsSlots[slot_ptr]` (initialized here
//! and at the top of `.CRT$XLAV` `threads::on_thread(DLL_THREAD_ATTACH)`).
//! Every 9-byte `mov r64, gs:[0x58]` in the title is then rewritten in place to
//! `mov r64, gs:[0x1480 + slot_ptr * 8]` — identical 9-byte length, zero calls,
//! zero rets, zero thunk pages, zero BTB/RSB overhead.
//!
//! Fallback (`LARP_TLS_DIRECT=0` or if `< 64` TEB slots are unavailable / TEB
//! self-check fails): turn each load into a call to a per-register thunk that
//! yields `&array[index]`. In both modes the image's `_tls_index` is set to 0.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use anyhow::{Result, bail};
use larp_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    GetProcessHeap, HEAP_ZERO_MEMORY, HeapAlloc, HeapFree, MEM_COMMIT, MEM_RESERVE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, TLS_OUT_OF_INDEXES, TlsAlloc, TlsFree, TlsGetValue, TlsSetValue,
};

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
const THUNK_SIZE: usize = 32;
/// Offset of `TEB::TlsSlots[0]` on x86-64 Windows (`64` inline pointer slots).
#[cfg(target_arch = "x86_64")]
const TEB_TLS_SLOTS_OFFSET: usize = 0x1480;
#[cfg(target_arch = "x86_64")]
const TEB_INLINE_TLS_SLOTS: u32 = 64;

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
static TITLE_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);
/// Direct TEB `TlsSlots` slot holding the thread's title static TLS block pointer.
static DIRECT_BLOCK_SLOT: AtomicU32 = AtomicU32::new(u32::MAX);
/// Direct TEB `TlsSlots` slot holding `&TEB->TlsSlots[DIRECT_BLOCK_SLOT]`.
static DIRECT_PTR_SLOT: AtomicU32 = AtomicU32::new(u32::MAX);
/// Manual static TLS template used when the title image is manually mapped
/// (`V3-2.4` `2 MiB MEM_LARGE_PAGES` loader, bypassing `LoadLibraryExW`).
static MANUAL_TLS_ACTIVE: AtomicBool = AtomicBool::new(false);
static MANUAL_RAW_START: AtomicUsize = AtomicUsize::new(0);
static MANUAL_RAW_LEN: AtomicUsize = AtomicUsize::new(0);
static MANUAL_ZERO_FILL: AtomicUsize = AtomicUsize::new(0);

const MANUAL_TLS_ALIGN: usize = 64;

/// Allocates a 64-byte-aligned manual static TLS block directly from Win32
/// `GetProcessHeap()` (zero Rust std TLS touches — safe inside `.CRT$XLAV`
/// `DLL_THREAD_ATTACH`!), copying the PE TLS raw data template and zeroing
/// `zero_fill` bytes. Stores the raw `HeapAlloc` pointer right before the
/// returned aligned address for [`free_manual_tls_block`].
#[cfg(target_arch = "x86_64")]
unsafe fn alloc_manual_tls_block() -> usize {
    let raw_start = MANUAL_RAW_START.load(Ordering::Relaxed);
    let raw_len = MANUAL_RAW_LEN.load(Ordering::Relaxed);
    let zero_fill = MANUAL_ZERO_FILL.load(Ordering::Relaxed);
    let total = raw_len.saturating_add(zero_fill).max(64);
    let alloc_len = total + MANUAL_TLS_ALIGN + std::mem::size_of::<usize>();
    // SAFETY: direct Win32 process heap allocation, zeroed.
    let raw = unsafe { HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, alloc_len) } as usize;
    if raw == 0 {
        return 0;
    }
    let aligned = (raw + std::mem::size_of::<usize>() + MANUAL_TLS_ALIGN - 1) & !(MANUAL_TLS_ALIGN - 1);
    unsafe {
        *((aligned - std::mem::size_of::<usize>()) as *mut usize) = raw;
        if raw_start != 0 && raw_len > 0 {
            std::ptr::copy_nonoverlapping(raw_start as *const u8, aligned as *mut u8, raw_len);
        }
    }
    aligned
}

#[cfg(target_arch = "x86_64")]
unsafe fn free_manual_tls_block(aligned: usize) {
    if aligned == 0 {
        return;
    }
    // SAFETY: `aligned` came from `alloc_manual_tls_block`.
    unsafe {
        let raw = *((aligned - std::mem::size_of::<usize>()) as *const usize);
        if raw != 0 {
            HeapFree(GetProcessHeap(), 0, raw as *const c_void);
        }
    }
}

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. `None` before the image is mapped,
/// or if it has no static TLS.
#[inline(always)]
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Byte offset inside the Windows x86-64 TEB (`gs:[offset]`) that directly holds
/// the calling thread's title static TLS block pointer (`TEB->TlsSlots[slot_block]`),
/// or `None` when `LARP_TLS_DIRECT` is disabled or not yet initialized.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn direct_tls_block_offset() -> Option<usize> {
    let slot = DIRECT_BLOCK_SLOT.load(Ordering::Relaxed);
    (slot != u32::MAX).then_some(TEB_TLS_SLOTS_OFFSET + (slot as usize) * 8)
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub fn direct_tls_block_offset() -> Option<usize> {
    None
}

/// Returns the calling thread's static TLS block pointer for the mapped title.
///
/// Uses a single `gs:[offset]` read into our dedicated inline `TEB->TlsSlots`
/// entry when `LARP_TLS_DIRECT` is active (avoiding the dependent `gs:[0x58]` ->
/// `[tls_array + index * 8]` double dereference), with an automatic fallback to
/// the TLS array if direct TLS is disabled or not yet populated on this thread.
///
/// # Safety
/// Must be called after the title image's static TLS has been redirected on a
/// Windows thread that has a valid TEB.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn current_title_tls_block() -> usize {
    let slot = DIRECT_BLOCK_SLOT.load(Ordering::Relaxed);
    if slot != u32::MAX {
        let off = TEB_TLS_SLOTS_OFFSET + (slot as usize) * 8;
        let block: usize;
        // SAFETY: `gs:[off]` is our exclusively owned Win32 `TlsAlloc()` slot in
        // `TEB->TlsSlots[0..64]`, verified at redirect time and populated per thread.
        unsafe {
            std::arch::asm!(
                "mov {out}, gs:[{off}]",
                off = in(reg) off,
                out = out(reg) block,
                options(nostack, readonly, preserves_flags),
            );
        }
        if block != 0 {
            return block;
        }
        if MANUAL_TLS_ACTIVE.load(Ordering::Acquire) {
            init_current_thread();
            let block2: usize;
            unsafe {
                std::arch::asm!(
                    "mov {out}, gs:[{off}]",
                    off = in(reg) off,
                    out = out(reg) block2,
                    options(nostack, readonly, preserves_flags),
                );
            }
            if block2 != 0 {
                return block2;
            }
        }
    }
    let index = TITLE_INDEX.load(Ordering::Relaxed);
    if index == u32::MAX {
        return 0;
    }
    let array: *const usize;
    // SAFETY: `gs:[0x58]` is `TEB::ThreadLocalStoragePointer`; `index` is the
    // title image's OS-assigned TLS slot index.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) array,
            options(nostack, readonly, preserves_flags),
        );
        *array.add(index as usize)
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub unsafe fn current_title_tls_block() -> usize {
    0
}

fn direct_tls_enabled() -> bool {
    !matches!(
        std::env::var("LARP_TLS_DIRECT").ok().as_deref(),
        Some("0" | "false" | "off")
    )
}

/// Allocates two inline `TEB->TlsSlots` indices (`< 64`) and verifies the exact
/// x86-64 TEB layout (`gs:[0x30]` = `TEB::Self`, `gs:[0x1480 + s*8]` = `TlsSlots[s]`)
/// on the calling thread before patching any title code.
#[cfg(target_arch = "x86_64")]
fn allocate_direct_slots() -> Option<(u32, u32)> {
    // SAFETY: Win32 TLS slot allocation.
    let slot_block = unsafe { TlsAlloc() };
    if slot_block == TLS_OUT_OF_INDEXES || slot_block >= TEB_INLINE_TLS_SLOTS {
        if slot_block != TLS_OUT_OF_INDEXES {
            // SAFETY: freeing a valid allocated TLS slot.
            unsafe { TlsFree(slot_block) };
        }
        return None;
    }
    // SAFETY: Win32 TLS slot allocation.
    let slot_ptr = unsafe { TlsAlloc() };
    if slot_ptr == TLS_OUT_OF_INDEXES || slot_ptr >= TEB_INLINE_TLS_SLOTS {
        // SAFETY: freeing valid allocated TLS slots.
        unsafe {
            TlsFree(slot_block);
            if slot_ptr != TLS_OUT_OF_INDEXES {
                TlsFree(slot_ptr);
            }
        }
        return None;
    }

    const SENTINEL: usize = 0x5A17_C0DE_BEEF_F00D;
    let block_off = TEB_TLS_SLOTS_OFFSET + (slot_block as usize) * 8;
    let ptr_off = TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8;

    let ok = unsafe {
        if TlsSetValue(slot_block, SENTINEL as *mut c_void) == 0 {
            false
        } else {
            let teb: usize;
            std::arch::asm!("mov {}, gs:[0x30]", out(reg) teb, options(nostack, readonly, preserves_flags));
            let via_api = TlsGetValue(slot_block) as usize;
            let via_teb = if teb != 0 {
                ((teb + block_off) as *const usize).read()
            } else {
                0
            };
            let ptr_target = teb.wrapping_add(block_off);
            let set_ptr = TlsSetValue(slot_ptr, ptr_target as *mut c_void) != 0;
            let ptr_via_teb = if teb != 0 && set_ptr {
                ((teb + ptr_off) as *const usize).read()
            } else {
                0
            };
            let deref_ok = ptr_via_teb == ptr_target && (ptr_via_teb as *const usize).read() == SENTINEL;
            let _ = TlsSetValue(slot_block, std::ptr::null_mut());
            let _ = TlsSetValue(slot_ptr, std::ptr::null_mut());
            via_api == SENTINEL && via_teb == SENTINEL && deref_ok
        }
    };

    if !ok {
        // SAFETY: freeing valid allocated TLS slots on self-check mismatch.
        unsafe {
            TlsFree(slot_block);
            TlsFree(slot_ptr);
        }
        return None;
    }
    Some((slot_block, slot_ptr))
}

#[cfg(not(target_arch = "x86_64"))]
fn allocate_direct_slots() -> Option<(u32, u32)> {
    None
}

/// Populates the calling thread's direct inline TEB slots for the title's
/// static TLS block. Pure TEB/register writes: safe inside `.CRT$XLAV`
/// `DLL_THREAD_ATTACH` before Rust std TLS is initialized.
#[cfg(target_arch = "x86_64")]
pub fn init_current_thread() {
    let slot_ptr = DIRECT_PTR_SLOT.load(Ordering::Acquire);
    if slot_ptr == u32::MAX {
        return;
    }
    let slot_block = DIRECT_BLOCK_SLOT.load(Ordering::Relaxed);
    if slot_block == u32::MAX {
        return;
    }
    if MANUAL_TLS_ACTIVE.load(Ordering::Acquire) {
        // SAFETY: reads `TEB::Self` (`gs:[0x30]`) and initializes our exclusively
        // owned Win32 `TlsAlloc()` slots with a per-thread manual static TLS copy.
        unsafe {
            let teb: usize;
            std::arch::asm!(
                "mov {teb}, gs:[0x30]",
                teb = out(reg) teb,
                options(nostack, readonly, preserves_flags)
            );
            if teb == 0 {
                return;
            }
            let block_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_block as usize) * 8;
            let ptr_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8;
            let cur = (block_slot_addr as *const usize).read();
            if cur == 0 {
                let block = alloc_manual_tls_block();
                if block == 0 {
                    return;
                }
                (block_slot_addr as *mut usize).write(block);
            }
            (ptr_slot_addr as *mut usize).write(block_slot_addr);
        }
        return;
    }
    let index = TITLE_INDEX.load(Ordering::Relaxed);
    if index == u32::MAX {
        return;
    }
    // SAFETY: reads TEB::Self (`gs:[0x30]`), TEB::ThreadLocalStoragePointer (`gs:[0x58]`),
    // and writes our exclusively owned Win32 `TlsAlloc()` slots in `TEB->TlsSlots`.
    unsafe {
        let teb: usize;
        let tls_array: usize;
        std::arch::asm!(
            "mov {teb}, gs:[0x30]",
            "mov {arr}, gs:[0x58]",
            teb = out(reg) teb,
            arr = out(reg) tls_array,
            options(nostack, readonly, preserves_flags)
        );
        if teb == 0 || tls_array == 0 {
            return;
        }
        let title_block = ((tls_array + (index as usize) * 8) as *const usize).read();
        let block_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_block as usize) * 8;
        let ptr_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8;
        (block_slot_addr as *mut usize).write(title_block);
        (ptr_slot_addr as *mut usize).write(block_slot_addr);
    }
}

/// Releases the calling thread's manually allocated static TLS block (if any) on
/// `DLL_THREAD_DETACH`, AFTER title TLS callbacks have completed.
#[cfg(target_arch = "x86_64")]
pub(crate) fn free_current_thread() {
    if !MANUAL_TLS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let slot_ptr = DIRECT_PTR_SLOT.load(Ordering::Acquire);
    let slot_block = DIRECT_BLOCK_SLOT.load(Ordering::Relaxed);
    if slot_ptr == u32::MAX || slot_block == u32::MAX {
        return;
    }
    unsafe {
        let teb: usize;
        std::arch::asm!(
            "mov {teb}, gs:[0x30]",
            teb = out(reg) teb,
            options(nostack, readonly, preserves_flags)
        );
        if teb == 0 {
            return;
        }
        let block_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_block as usize) * 8;
        let ptr_slot_addr = teb + TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8;
        let cur = (block_slot_addr as *const usize).read();
        (block_slot_addr as *mut usize).write(0);
        (ptr_slot_addr as *mut usize).write(0);
        if cur != 0 {
            free_manual_tls_block(cur);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn free_current_thread() {}

#[cfg(not(target_arch = "x86_64"))]
pub fn init_current_thread() {}

/// Sets up manual static TLS for a manually mapped (`V3-2.4` `2 MiB MEM_LARGE_PAGES`)
/// title image whose relocations have already been applied.
///
/// Reuses `LARP_TLS_DIRECT` inline TEB `TlsSlots` so every `mov r64, gs:[0x58]` in
/// `.text` reads our per-thread manually allocated static TLS block with zero calls
/// or OS loader TLS index dependency.
///
/// # Safety
/// `base` is the manually mapped image described by `info` (already relocated,
/// currently writable, no title code running yet).
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn redirect_manual(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    let dir = base + tls.directory_rva as usize;
    // SAFETY: `IMAGE_TLS_DIRECTORY64` inside the relocated mapped image:
    // +0x00 StartAddressOfRawData, +0x08 EndAddressOfRawData,
    // +0x10 AddressOfIndex, +0x20 SizeOfZeroFill.
    let (raw_start, raw_end, index_at, zero_fill) = unsafe {
        (
            (dir as *const usize).read(),
            ((dir + 8) as *const usize).read(),
            ((dir + TLS64_ADDRESS_OF_INDEX) as *const usize).read() as *mut u32,
            ((dir + 32) as *const u32).read() as usize,
        )
    };
    let raw_len = raw_end.saturating_sub(raw_start);
    let Some((slot_block, slot_ptr)) = allocate_direct_slots() else {
        bail!("manual static TLS requires 2 inline TEB TlsSlots (< 64)");
    };
    MANUAL_RAW_START.store(raw_start, Ordering::Relaxed);
    MANUAL_RAW_LEN.store(raw_len, Ordering::Relaxed);
    MANUAL_ZERO_FILL.store(zero_fill, Ordering::Relaxed);
    TITLE_INDEX.store(0, Ordering::Relaxed);
    DIRECT_BLOCK_SLOT.store(slot_block, Ordering::Relaxed);
    MANUAL_TLS_ACTIVE.store(true, Ordering::Release);
    DIRECT_PTR_SLOT.store(slot_ptr, Ordering::Release);
    init_current_thread();

    let disp = (TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8) as u32;
    let mut patched = 0usize;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0u32;
        if !unsafe { crate::windows::protect_for_patch(start, len, PAGE_EXECUTE_READWRITE, &mut old) } {
            bail!(
                "VirtualProtect(manual code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable during pre-launch manual mapping; no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += patch_direct(code, disp);
        unsafe {
            crate::windows::restore_after_patch(start, len, old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    if !index_at.is_null() {
        // SAFETY: relocated `AddressOfIndex` in writable `.data`.
        unsafe { index_at.write(0) };
    }
    tracing::info!(
        raw_len,
        zero_fill,
        patched,
        gs_offset = format_args!("{disp:#x}"),
        "static TLS: manual large-page inline TEB redirect active (0 OS loader TLS slot)"
    );
    Ok(patched)
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn redirect_manual(_base: usize, _info: &ImageInfo) -> Result<usize> {
    bail!("manual static TLS is only supported on x86-64 Windows")
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, Ordering::Release);
    if index == 0 {
        return Ok(0);
    }
    let direct_disp = if direct_tls_enabled()
        && let Some((slot_block, slot_ptr)) = allocate_direct_slots()
    {
        DIRECT_BLOCK_SLOT.store(slot_block, Ordering::Relaxed);
        DIRECT_PTR_SLOT.store(slot_ptr, Ordering::Release);
        init_current_thread();
        #[cfg(target_arch = "x86_64")]
        {
            Some((TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8) as u32)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (slot_block, slot_ptr);
            None
        }
    } else {
        None
    };
    let viper_compat = crate::viper_compat_active();
    let thunks = if direct_disp.is_none() || viper_compat {
        const THUNK_BLOCK_LEN: usize = 16 * THUNK_SIZE;
        let image_len = info.size_of_image as usize;
        let (block, from_slab) =
            match try_stub_slab_near(base, image_len, THUNK_BLOCK_LEN, 64, MAX_REL32_DIST) {
                Some(addr) => (addr as *mut u8, true),
                None => (near(base, image_len)?, false),
            };
        Some(thunks(block, index, from_slab)?)
    } else {
        None
    };
    let mut patched = 0;
    let mut viper_thunked = 0usize;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if !unsafe { crate::windows::protect_for_patch(start, len, PAGE_EXECUTE_READWRITE, &mut old) } {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += match direct_disp {
            Some(disp) if viper_compat => {
                let (d, t) = patch_direct_with_viper_thunks(
                    code,
                    section.rva as usize,
                    start,
                    disp,
                    thunks.unwrap(),
                );
                viper_thunked += t;
                d + t
            }
            Some(disp) => patch_direct(code, disp),
            None => patch(code, start, thunks.unwrap()),
        };
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            crate::windows::restore_after_patch(start, len, old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    if let Some(disp) = direct_disp {
        if viper_compat {
            tracing::info!(
                index,
                patched,
                direct = patched.saturating_sub(viper_thunked),
                viper_thunked,
                gs_offset = format_args!("{disp:#x}"),
                "static TLS: inline TEB direct redirect with surgical VIper signature thunks (VIPER_OFF=1 or LARP_VIPER_COMPAT=0 restores 100% direct)"
            );
        } else {
            tracing::info!(
                index,
                patched,
                gs_offset = format_args!("{disp:#x}"),
                "static TLS: inline TEB direct redirect (LARP_TLS_DIRECT=1, 0 call thunks)"
            );
        }
    } else {
        tracing::debug!(index, patched, "static TLS: redirected via call thunks");
    }
    Ok(patched)
}

/// The 6 exact retail `1.0.2.1` signature windows verified by upstream VIper Framework
/// (`v0.3.12`) whose verified bytes include a `mov r64, gs:[0x58]` TLS read.
/// Upstream `viper-loader::same_code()` accepts `call rel32; nop4` at these sites while
/// the remaining `53,240 / 53,246` (99.99%) TLS sites stay fast inline `gs:[disp32]`.
const VIPER_TLS_SIGNATURE_WINDOWS: &[(usize, usize)] = &[
    (0x0000_4B40, 0x0000_4B60), // LOCK_ENTER (+18)
    (0x0006_5FD0, 0x0006_5FF0), // POP_SCRIPT_CONTEXT (+10)
    (0x002C_59F0, 0x002C_5A10), // READ_LOCK_LEAVE (+16)
    (0x0064_3CD0, 0x0064_3CF0), // ASSET_MANAGER (+5)
    (0x0064_4920, 0x0064_4940), // JOB_CHANNEL_LEAVE (+19)
    (0x04F6_1F00, 0x04F6_1F20), // CURRENT_SCRIPT_READ (+0)
];

#[inline]
fn is_viper_tls_signature_rva(rva: usize) -> bool {
    VIPER_TLS_SIGNATURE_WINDOWS
        .iter()
        .any(|&(lo, hi)| rva >= lo && rva < hi)
}

/// Hybrid direct+thunk TLS redirect used ONLY when VIper compatibility is active:
/// keeps 99.99% of TLS reads at zero-call inline `mov r64, gs:[disp32]`, and emits
/// `call thunks[r]; nop4` strictly on the 6 upstream VIper-verified signature sites.
fn patch_direct_with_viper_thunks(
    code: &mut [u8],
    section_rva: usize,
    at: usize,
    disp32: u32,
    thunks: usize,
) -> (usize, usize) {
    if code.len() < LOAD_LEN {
        return (0, 0);
    }
    let disp = disp32.to_le_bytes();
    let limit = code.len() - LOAD_LEN + 1;
    let mut direct_count = 0usize;
    let mut thunk_count = 0usize;
    let mut i = 0usize;
    while i < limit {
        let Some(rel) = memchr::memchr(0x65, &code[i..limit]) else {
            break;
        };
        i += rel;
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        if (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            if is_viper_tls_signature_rva(section_rva + i) {
                let rel_call = (thunks + reg * THUNK_SIZE) as i64 - (at + i + 5) as i64;
                code[i] = 0xE8;
                code[i + 1..i + 5].copy_from_slice(&(rel_call as i32).to_le_bytes());
                code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
                thunk_count += 1;
            } else {
                code[i + 5..i + 9].copy_from_slice(&disp);
                direct_count += 1;
            }
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    (direct_count, thunk_count)
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` in place to
/// `mov r64, gs:[disp32]` (same 9 bytes: zero calls, zero thunks).
fn patch_direct(code: &mut [u8], disp32: u32) -> usize {
    if code.len() < LOAD_LEN {
        return 0;
    }
    let disp = disp32.to_le_bytes();
    let limit = code.len() - LOAD_LEN + 1;
    let mut count = 0;
    let mut i = 0;
    while i < limit {
        let Some(rel) = memchr::memchr(0x65, &code[i..limit]) else {
            break;
        };
        i += rel;
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        if (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            code[i + 5..i + 9].copy_from_slice(&disp);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` (at address `at`) as
/// `call thunks[r]; nop4`. `thunks` must be within 2 GiB of `code`.
fn patch(code: &mut [u8], at: usize, thunks: usize) -> usize {
    if code.len() < LOAD_LEN {
        return 0;
    }
    let limit = code.len() - LOAD_LEN + 1;
    let mut count = 0;
    let mut i = 0;
    while i < limit {
        let Some(rel) = memchr::memchr(0x65, &code[i..limit]) else {
            break;
        };
        i += rel;
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            let rel_call = (thunks + reg * THUNK_SIZE) as i64 - (at + i + 5) as i64;
            code[i] = 0xE8;
            code[i + 1..i + 5].copy_from_slice(&(rel_call as i32).to_le_bytes());
            code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
/// When `from_slab` is `true`, writes through [`write_slab_code`] and leaves
/// final `PAGE_EXECUTE_READ` sealing to `LoadedImage::finalize_large_page_protections`.
fn thunks(block: *mut u8, index: u32, from_slab: bool) -> Result<usize> {
    const THUNK_BLOCK_LEN: usize = 16 * THUNK_SIZE;
    let disp = (index * 8).to_le_bytes();
    let mut buf = [0xCCu8; THUNK_BLOCK_LEN];
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        let off = usize::from(reg) * THUNK_SIZE;
        buf[off..off + code.len()].copy_from_slice(&code);
    }
    if from_slab {
        // SAFETY: `block` is an exclusively carved `THUNK_BLOCK_LEN`-byte slice of `stub_slab`.
        if !unsafe { write_slab_code(block as usize, THUNK_BLOCK_LEN, &buf) } {
            bail!(
                "VirtualProtect(TLS thunk slab) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        return Ok(block as usize);
    }
    // SAFETY: `block` is our freshly allocated writable 4 KiB page.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), block, THUNK_BLOCK_LEN);
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: flush icache for the freshly emitted TLS thunks.
    unsafe { FlushInstructionCache(GetCurrentProcess(), block as _, THUNK_BLOCK_LEN) };
    Ok(block as usize)
}

/// Maximum `±2 GiB` displacement guard (64 KiB below `i32::MAX`) for routing a
/// 5-byte `rel32` `jmp`/`call` into the trailing co-located `stub_slab`.
pub(crate) const MAX_REL32_DIST: usize = 0x7FFF_0000;

/// Returns `true` iff `[stub, stub + stub_len)` is non-null, non-empty, does
/// not overflow, and lies within `±max_dist` of every byte in `[site, site + site_len)`.
pub(crate) fn in_rel32_range(
    site: usize,
    site_len: usize,
    stub: usize,
    stub_len: usize,
    max_dist: usize,
) -> bool {
    if stub == 0 || stub_len == 0 {
        return false;
    }
    let (Some(site_end), Some(stub_end)) = (site.checked_add(site_len), stub.checked_add(stub_len))
    else {
        return false;
    };
    stub.abs_diff(site) <= max_dist
        && stub.abs_diff(site_end) <= max_dist
        && stub_end.abs_diff(site) <= max_dist
        && stub_end.abs_diff(site_end) <= max_dist
}

/// Allocates `len` bytes aligned to `align` via `alloc` (the `stub_slab` bump
/// allocator) and returns `Some(addr)` only if it lies within `±max_dist` of
/// `[site, site + site_len)`. Never calls `VirtualFree` on a slab slice.
pub(crate) fn try_stub_slab_near_with(
    site: usize,
    site_len: usize,
    len: usize,
    align: usize,
    max_dist: usize,
    alloc: impl FnOnce(usize, usize) -> Option<usize>,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let addr = alloc(len, align)?;
    in_rel32_range(site, site_len, addr, len, max_dist).then_some(addr)
}

/// Attempts to carve `len` bytes aligned to `align` from `crate::windows::alloc_from_stub_slab`
/// within `±max_dist` of `[site, site + site_len)`.
pub(crate) fn try_stub_slab_near(
    site: usize,
    site_len: usize,
    len: usize,
    align: usize,
    max_dist: usize,
) -> Option<usize> {
    try_stub_slab_near_with(
        site,
        site_len,
        len,
        align,
        max_dist,
        crate::windows::alloc_from_stub_slab,
    )
}

/// Writes `code` into an exclusively carved `[addr, addr + slot_len)` slice of
/// `stub_slab`, padding any trailing bytes with `0xCC` (`int3`), preserving the
/// slab's protection via `protect_for_patch` / `restore_after_patch` (a zero-syscall
/// no-op while pre-launch RWX, and `2 MiB`-aligned if finalized concurrently), and
/// flushing the instruction cache.
///
/// # Safety
/// `[addr, addr + slot_len)` must be an exclusively owned mapped slice returned
/// by `alloc_from_stub_slab` (or a writable test buffer) with `code.len() <= slot_len`.
pub(crate) unsafe fn write_slab_code(addr: usize, slot_len: usize, code: &[u8]) -> bool {
    if addr == 0 || slot_len == 0 || code.len() > slot_len {
        return false;
    }
    let mut old = 0u32;
    // SAFETY: caller owns `[addr, addr + slot_len)`.
    if !unsafe { crate::windows::protect_for_patch(addr, slot_len, PAGE_EXECUTE_READWRITE, &mut old) } {
        return false;
    }
    // SAFETY: writable now (pre-launch RWX or elevated via `protect_for_patch`).
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), addr as *mut u8, code.len());
        if slot_len > code.len() {
            std::ptr::write_bytes((addr + code.len()) as *mut u8, 0xCC, slot_len - code.len());
        }
        crate::windows::restore_after_patch(addr, slot_len, old);
        FlushInstructionCache(GetCurrentProcess(), addr as _, slot_len);
    }
    true
}

/// One writable page within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into it for the life of the process (these thunks, and
/// the blocks of `crate::detour`).
pub(crate) fn near(base: usize, size: usize) -> Result<*mut u8> {
    near_block(base, size, 4096)
}

/// `len` writable, zeroed bytes within `rel32` reach of `[base, base +
/// size)`, leaked like [`near`]'s page.
pub(crate) fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    block_near(base, size, len, true)
}

/// [`near_block`], but only above `base + size`: for a block whose unwind
/// data counts its offsets from `base` (`crate::zeroloops`), which an
/// unsigned 32-bit offset then reaches.
pub(crate) fn near_block_above(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    block_near(base, size, len, false)
}

fn block_near(base: usize, size: usize, len: usize, below: bool) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(len.next_multiple_of(GRANULE) + k * GRANULE).filter(|_| below),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
            // At the commit limit every other address fails the same way:
            // said at once, not as a full search's "no free page" (`W9A-9`).
            let error = std::io::Error::last_os_error();
            if larp_core::commit::is_commitment_limit(&error) {
                larp_core::commit::record_failure(
                    larp_core::commit::Subsystem::TlsNear,
                    hint,
                    len,
                    larp_core::commit::ERROR_COMMITMENT_LIMIT,
                );
                bail!(
                    "{}",
                    larp_core::commit::format_limit_message(
                        "a code page near the title's image",
                        len,
                        &error,
                        larp_core::commit::system_commit_mib(),
                    )
                    .trim_end()
                );
            }
        }
    }
    bail!("no free page near the image")
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn direct_teb_tls_slots_self_check_and_patch_encoding() {
        let (slot_block, slot_ptr) = allocate_direct_slots().expect("Windows x64 TEB inline TLS slots available");
        assert!(slot_block < TEB_INLINE_TLS_SLOTS);
        assert!(slot_ptr < TEB_INLINE_TLS_SLOTS);
        assert_ne!(slot_block, slot_ptr);
        let disp = (TEB_TLS_SLOTS_OFFSET + (slot_ptr as usize) * 8) as u32;

        // Build `mov r, gs:[0x58]` for all 16 GPRs; reg=4 (rsp) must be skipped.
        let mut code = Vec::new();
        for reg in 0..16u8 {
            let (r, low) = (reg >> 3, reg & 7);
            code.extend([0x65, 0x48 | (r << 2), 0x8B, (low << 3) | 4, 0x25, 0x58, 0, 0, 0]);
        }
        let n = patch_direct(&mut code, disp);
        assert_eq!(n, 15, "all 15 non-RSP GPRs must be patched in place");
        for reg in 0..16u8 {
            let insn = &code[usize::from(reg) * 9..(usize::from(reg) + 1) * 9];
            let got_disp = u32::from_le_bytes([insn[5], insn[6], insn[7], insn[8]]);
            if reg == 4 {
                assert_eq!(got_disp, 0x58, "RSP load must remain untouched");
            } else {
                assert_eq!(got_disp, disp, "reg {reg} must point at TEB TlsSlots[slot_ptr]");
            }
        }
        unsafe {
            TlsFree(slot_block);
            TlsFree(slot_ptr);
        }
    }

    #[test]
    fn stub_slab_range_check_and_fallback() {
        let site = 0x1_4000_0000usize;
        // Exact boundary passes; 1 byte past fails.
        assert!(in_rel32_range(site, 0, site + MAX_REL32_DIST - 16, 16, MAX_REL32_DIST));
        assert!(!in_rel32_range(site, 0, site + MAX_REL32_DIST - 15, 16, MAX_REL32_DIST));
        assert!(in_rel32_range(site, 5, site - MAX_REL32_DIST + 5, 16, MAX_REL32_DIST));
        assert!(!in_rel32_range(site, 5, site - MAX_REL32_DIST + 4, 16, MAX_REL32_DIST));
        // Null, empty, and overflow inputs are rejected.
        assert!(!in_rel32_range(site, 5, 0, 16, MAX_REL32_DIST));
        assert!(!in_rel32_range(site, 5, site + 0x1000, 0, MAX_REL32_DIST));
        assert!(!in_rel32_range(usize::MAX - 4, 16, usize::MAX - 4, 4, MAX_REL32_DIST));
        assert!(!in_rel32_range(site, 5, usize::MAX - 4, 16, MAX_REL32_DIST));

        // `try_stub_slab_near_with` accepts in-range, rejects out-of-range, and propagates `None`.
        assert_eq!(
            try_stub_slab_near_with(site, 0x1000, 64, 16, MAX_REL32_DIST, |_, _| Some(site + 0x800_0000)),
            Some(site + 0x800_0000)
        );
        assert_eq!(
            try_stub_slab_near_with(site, 0x1000, 64, 16, MAX_REL32_DIST, |_, _| Some(site + 0x8000_0000)),
            None
        );
        assert_eq!(
            try_stub_slab_near_with(site, 0x1000, 64, 16, MAX_REL32_DIST, |_, _| None),
            None
        );
        assert_eq!(
            try_stub_slab_near_with(site, 0x1000, 0, 16, MAX_REL32_DIST, |_, _| Some(site + 0x1000)),
            None
        );
    }

    #[test]
    fn hybrid_viper_tls_patch_only_thunks_six_signature_windows() {
        // Section starting at RVA 0x4B00:
        // - offset 0x52 -> RVA 0x4B52 (inside LOCK_ENTER 0x4B40..0x4B60) -> must use call thunk + nop4
        // - offset 0x80 -> RVA 0x4B80 (outside VIper windows) -> must stay inline gs:[disp32]
        let mut code = vec![0x90u8; 0x100];
        let mov_rax_tls: [u8; 9] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
        code[0x52..0x5B].copy_from_slice(&mov_rax_tls);
        code[0x80..0x89].copy_from_slice(&mov_rax_tls);
        let section_rva = 0x4B00usize;
        let at = 0x1_4000_4B00usize;
        let thunks = 0x1_4001_0000usize;
        let disp = 0x1520u32;

        let (direct, thunked) =
            patch_direct_with_viper_thunks(&mut code, section_rva, at, disp, thunks);
        assert_eq!((direct, thunked), (1, 1));
        assert_eq!(code[0x52], 0xE8, "VIper LOCK_ENTER TLS load must use call thunk");
        assert_eq!(&code[0x57..0x5B], &[0x0F, 0x1F, 0x40, 0x00]);
        assert_eq!(&code[0x80..0x85], &mov_rax_tls[0..5], "ordinary TLS load stays inline direct");
        assert_eq!(u32::from_le_bytes(code[0x85..0x89].try_into().unwrap()), disp);
    }
}
