//! Loading a prepared image as a real Windows module and binding it.

use std::collections::HashSet;
use std::ffi::{CString, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use larp_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_NOT_ALL_ASSIGNED, FreeLibrary, GetLastError, HANDLE, HMODULE, LUID,
};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};
use windows_sys::Win32::System::Memory::{
    GetLargePageMinimum, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE,
    MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY,
    PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

use crate::thunks::{ImportSite, ThunkBlock, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

/// Active manually mapped (`V3-2.4` `2 MiB MEM_LARGE_PAGES` or `LARP_MANUAL_MAP_TEST`)
/// span metadata used by [`protect_for_patch`], [`restore_after_patch`], and
/// [`alloc_from_stub_slab`].
static MANUAL_BASE: AtomicUsize = AtomicUsize::new(0);
static MANUAL_END: AtomicUsize = AtomicUsize::new(0);
static MANUAL_GRANULARITY: AtomicUsize = AtomicUsize::new(4096);
static MANUAL_LARGE_PAGES: AtomicBool = AtomicBool::new(false);
static MANUAL_FINALIZED: AtomicBool = AtomicBool::new(false);
static STUB_SLAB_CUR: AtomicUsize = AtomicUsize::new(0);
static STUB_SLAB_END: AtomicUsize = AtomicUsize::new(0);

/// Lock-free mapped PE image span registry (`[base, end)`) covering both
/// manually mapped `2 MiB MEM_LARGE_PAGES` / `LARP_MANUAL_MAP_TEST` images
/// (which Windows reports as `MEM_PRIVATE` rather than `MEM_IMAGE`) and
/// standard `LoadLibraryExW` modules. Safe to query from inside VEH handlers
/// (`console_insn::insertq_thunk`).
const MAX_MAPPED_IMAGES: usize = 64;
const SLOT_BUSY: usize = 1;
static MAPPED_IMAGE_BASES: [AtomicUsize; MAX_MAPPED_IMAGES] =
    [const { AtomicUsize::new(0) }; MAX_MAPPED_IMAGES];
static MAPPED_IMAGE_ENDS: [AtomicUsize; MAX_MAPPED_IMAGES] =
    [const { AtomicUsize::new(0) }; MAX_MAPPED_IMAGES];

fn register_mapped_image(base: usize, size: usize) {
    if base <= SLOT_BUSY || size == 0 {
        return;
    }
    let Some(end) = base.checked_add(size) else {
        return;
    };
    for i in 0..MAX_MAPPED_IMAGES {
        if MAPPED_IMAGE_BASES[i]
            .compare_exchange(0, SLOT_BUSY, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            MAPPED_IMAGE_ENDS[i].store(end, Ordering::Release);
            MAPPED_IMAGE_BASES[i].store(base, Ordering::Release);
            return;
        }
    }
    tracing::warn!(
        base = format_args!("{base:#x}"),
        size = format_args!("{size:#x}"),
        "mapped image span registry full ({MAX_MAPPED_IMAGES} entries)"
    );
}

fn unregister_mapped_image(base: usize) {
    if base <= SLOT_BUSY {
        return;
    }
    for i in 0..MAX_MAPPED_IMAGES {
        if MAPPED_IMAGE_BASES[i]
            .compare_exchange(base, SLOT_BUSY, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            MAPPED_IMAGE_ENDS[i].store(0, Ordering::Release);
            MAPPED_IMAGE_BASES[i].store(0, Ordering::Release);
            return;
        }
    }
}

/// Returns `true` if `at` lies inside any PE image mapped by `larp-loader`
/// (including `2 MiB MEM_LARGE_PAGES` and `4 KiB` manually mapped executables
/// whose `VirtualQuery` `Type` is `MEM_PRIVATE`). Lock-free and VEH-safe.
#[inline]
pub(crate) fn in_mapped_image(at: u64) -> bool {
    let Ok(addr) = usize::try_from(at) else {
        return false;
    };
    if addr <= SLOT_BUSY {
        return false;
    }
    for i in 0..MAX_MAPPED_IMAGES {
        let base = MAPPED_IMAGE_BASES[i].load(Ordering::Acquire);
        if base <= SLOT_BUSY {
            continue;
        }
        let end = MAPPED_IMAGE_ENDS[i].load(Ordering::Acquire);
        if addr >= base && addr < end {
            return true;
        }
    }
    false
}

/// Pure predicate for `protect_for_patch` on `MEM_LARGE_PAGES` spans where
/// Windows rejects `VirtualProtect`: if the span already has `RWX` protection,
/// requests for `RWX` or `RW` are already satisfied without changing protection.
#[inline]
fn large_page_already_writable(current_prot: u32, requested_prot: u32) -> bool {
    (current_prot & 0xFF) == PAGE_EXECUTE_READWRITE
        && matches!(requested_prot & 0xFF, PAGE_EXECUTE_READWRITE | PAGE_READWRITE)
}

/// Returns `true` if `addr` lies inside a manually mapped `2 MiB MEM_LARGE_PAGES` image.
#[inline(always)]
pub fn is_large_page_image(addr: usize) -> bool {
    if !MANUAL_LARGE_PAGES.load(Ordering::Relaxed) {
        return false;
    }
    let base = MANUAL_BASE.load(Ordering::Relaxed);
    let end = MANUAL_END.load(Ordering::Relaxed);
    base != 0 && addr >= base && addr < end
}

/// Returns `true` if `addr` lies inside a manually mapped image that is still in its
/// pre-launch `PAGE_EXECUTE_READWRITE` phase (before [`LoadedImage::finalize_large_page_protections`]).
#[inline(always)]
fn is_manual_rwx_prelaunch(addr: usize) -> bool {
    if MANUAL_FINALIZED.load(Ordering::Acquire) {
        return false;
    }
    let base = MANUAL_BASE.load(Ordering::Relaxed);
    let end = MANUAL_END.load(Ordering::Relaxed);
    base != 0 && addr >= base && addr < end
}

/// Carves `len` bytes aligned to `align` from the trailing `2 MiB` huge-page stub slab
/// co-located adjacent to a manually mapped image (`V3-2.4` / `V3-2.5`), keeping
/// `larp-recomp::DetourPool` and `replay` stubs in the same huge page as `.text.hot`.
pub fn alloc_from_stub_slab(len: usize, align: usize) -> Option<usize> {
    if len == 0 || MANUAL_FINALIZED.load(Ordering::Acquire) {
        return None;
    }
    let align = align.max(16).next_power_of_two();
    let end = STUB_SLAB_END.load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let mut cur = STUB_SLAB_CUR.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return None;
        }
        let aligned = (cur + align - 1) & !(align - 1);
        let next = aligned.checked_add(len)?;
        if next > end {
            return None;
        }
        match STUB_SLAB_CUR.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(aligned),
            Err(actual) => cur = actual,
        }
    }
}

/// Safe `VirtualProtect` wrapper for pre-launch (and runtime VEH) patching that
/// respects Windows `MEM_LARGE_PAGES` `2 MiB` protection granularity:
/// - Before `finalize_large_page_protections()`, manually mapped images are already
///   `PAGE_EXECUTE_READWRITE`, so small-range `VirtualProtect` calls are fast no-ops.
/// - After finalization on a `2 MiB` large-page image, aligns `[addr, addr + len)` to
///   `2 MiB` boundaries so runtime patches (e.g. `console_insn`) never fail with
///   `ERROR_INVALID_PARAMETER`.
///
/// # Safety
/// `[addr, addr + len)` must be mapped readable/executable memory.
pub unsafe fn protect_for_patch(addr: usize, len: usize, new_prot: u32, old: &mut u32) -> bool {
    if is_manual_rwx_prelaunch(addr) {
        *old = PAGE_EXECUTE_READWRITE;
        return true;
    }
    let large = is_large_page_image(addr);
    let (p_addr, p_len) = if large {
        let g = MANUAL_GRANULARITY.load(Ordering::Relaxed).max(2 << 20);
        let start = addr & !(g - 1);
        let end = addr.saturating_add(len.max(1)).next_multiple_of(g);
        (start, end.saturating_sub(start))
    } else {
        (addr, len)
    };
    if unsafe { VirtualProtect(p_addr as *const c_void, p_len, new_prot, old) } != 0 {
        return true;
    }
    if large {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(addr as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        if got != 0 && large_page_already_writable(info.Protect, new_prot) {
            *old = info.Protect & 0xFF;
            return true;
        }
    }
    false
}

/// Companion to [`protect_for_patch`], restoring protection after a patch write.
///
/// # Safety
/// Same range and `old` protection previously passed to [`protect_for_patch`].
pub unsafe fn restore_after_patch(addr: usize, len: usize, old: u32) {
    if is_manual_rwx_prelaunch(addr) {
        return;
    }
    let large = is_large_page_image(addr);
    let (p_addr, p_len) = if large {
        let g = MANUAL_GRANULARITY.load(Ordering::Relaxed).max(2 << 20);
        let start = addr & !(g - 1);
        let end = addr.saturating_add(len.max(1)).next_multiple_of(g);
        (start, end.saturating_sub(start))
    } else {
        (addr, len)
    };
    let mut ignored = 0u32;
    if unsafe { VirtualProtect(p_addr as *const c_void, p_len, old, &mut ignored) } == 0 {
        if large {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe {
                VirtualQuery(
                    addr as *const c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if got != 0 && (info.Protect & 0xFF) == (old & 0xFF) {
                return;
            }
        }
        tracing::warn!(
            addr = format_args!("{p_addr:#x}"),
            len = format_args!("{p_len:#x}"),
            old = format_args!("{old:#x}"),
            error = %std::io::Error::last_os_error(),
            "restore_after_patch: VirtualProtect failed"
        );
    }
}

#[derive(Debug, Clone)]
struct ManualMapping {
    image_alloc_size: usize,
    total_alloc_size: usize,
    large_pages: bool,
    granularity: usize,
    pdata_table: usize,
    stub_slab_base: usize,
    stub_slab_len: usize,
}

/// A title image mapped into this process. A clone names the same mapping
/// (no reference of its own): unload one copy only.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    module: HMODULE,
    path: PathBuf,
    info: ImageInfo,
    manual: Option<ManualMapping>,
}

// SAFETY: HMODULE is a process-wide handle (the base address); using it from
// any thread is fine.
unsafe impl Send for LoadedImage {}
// SAFETY: as above; `LoadedImage` has no interior mutability.
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

/// Outcome of [`LoadedImage::bind_imports`].
#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

fn large_pages_enabled() -> bool {
    let raw = std::env::var("LARP_LARGE_PAGES").ok();
    match raw.as_deref().map(str::trim) {
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO") => false,
        Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES") => true,
        _ => {
            if crate::viper_compat_active() {
                tracing::info!(
                    "V3-2.4 2 MiB MEM_LARGE_PAGES deferred for VIper compatibility (upstream v0.3.12 VirtualProtect 87 on 2 MiB pages; VIPER_OFF=1 or LARP_VIPER_COMPAT=0 restores)"
                );
                return false;
            }
            true
        }
    }
}

fn manual_map_test_enabled() -> bool {
    matches!(
        std::env::var("LARP_MANUAL_MAP_TEST").ok().as_deref().map(str::trim),
        Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES")
    )
}

/// Attempts to enable `SeLockMemoryPrivilege` on the current process token
/// (does NOT alter OS security policy; returns `Err` cleanly if unassigned).
fn enable_lock_memory_privilege() -> Result<()> {
    let mut token: HANDLE = std::ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) } == 0 {
        bail!("OpenProcessToken failed: {}", std::io::Error::last_os_error());
    }
    let name: Vec<u16> = "SeLockMemoryPrivilege".encode_utf16().chain(Some(0)).collect();
    let mut luid = LUID { LowPart: 0, HighPart: 0 };
    let lookup_ok = unsafe { LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) } != 0;
    if !lookup_ok {
        let err = std::io::Error::last_os_error();
        unsafe { CloseHandle(token) };
        bail!("LookupPrivilegeValueW(SeLockMemoryPrivilege) failed: {err}");
    }
    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES {
            Luid: luid,
            Attributes: SE_PRIVILEGE_ENABLED,
        }],
    };
    let ok = unsafe {
        AdjustTokenPrivileges(
            token,
            0,
            &tp,
            std::mem::size_of::<TOKEN_PRIVILEGES>() as u32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } != 0;
    let last_err = unsafe { GetLastError() };
    unsafe { CloseHandle(token) };
    if !ok || last_err == ERROR_NOT_ALL_ASSIGNED {
        bail!(
            "SeLockMemoryPrivilege not assigned to current Windows user (grant 'Lock pages in memory' in secpol.msc and sign out/in for 2 MiB large pages)"
        );
    }
    Ok(())
}

/// Applies PE32+ base relocations (`IMAGE_DIRECTORY_ENTRY_BASERELOC`) to a
/// manually mapped image in `[base .. base + image_size)`.
unsafe fn apply_base_relocations(base: usize, image_size: usize, delta: i64) -> Result<usize> {
    if delta == 0 {
        return Ok(0);
    }
    let img = base as *const u8;
    let e_lfanew = unsafe { (img.add(0x3C) as *const u32).read_unaligned() } as usize;
    let opt = unsafe { img.add(e_lfanew + 24) };
    let num_dirs = unsafe { (opt.add(108) as *const u32).read_unaligned() };
    if num_dirs <= 5 {
        bail!("image lacks BASERELOC directory");
    }
    let reloc_rva = unsafe { (opt.add(112 + 5 * 8) as *const u32).read_unaligned() } as usize;
    let reloc_size = unsafe { (opt.add(112 + 5 * 8 + 4) as *const u32).read_unaligned() } as usize;
    if reloc_rva == 0 || reloc_size == 0 {
        bail!("image has empty BASERELOC directory (delta={delta:#x})");
    }
    if reloc_rva.saturating_add(reloc_size) > image_size {
        bail!("BASERELOC directory out of image bounds");
    }
    let mut off = 0usize;
    let mut applied = 0usize;
    while off + 8 <= reloc_size {
        let blk = base + reloc_rva + off;
        let page_rva = unsafe { (blk as *const u32).read_unaligned() } as usize;
        let blk_size = unsafe { ((blk + 4) as *const u32).read_unaligned() } as usize;
        if blk_size < 8 || off + blk_size > reloc_size {
            break;
        }
        let entries = (blk_size - 8) / 2;
        for i in 0..entries {
            let entry = unsafe { ((blk + 8 + i * 2) as *const u16).read_unaligned() };
            let kind = entry >> 12;
            let ofs = usize::from(entry & 0x0FFF);
            match kind {
                0 => {} // IMAGE_REL_BASED_ABSOLUTE (padding)
                10 => {
                    // IMAGE_REL_BASED_DIR64
                    let target_rva = page_rva.saturating_add(ofs);
                    if target_rva + 8 > image_size {
                        bail!("DIR64 relocation out of bounds at rva {target_rva:#x}");
                    }
                    let ptr = (base + target_rva) as *mut u64;
                    unsafe {
                        let v = ptr.read_unaligned();
                        ptr.write_unaligned(v.wrapping_add(delta as u64));
                    }
                    applied += 1;
                }
                3 => {
                    // IMAGE_REL_BASED_HIGHLOW
                    let target_rva = page_rva.saturating_add(ofs);
                    if target_rva + 4 > image_size {
                        bail!("HIGHLOW relocation out of bounds at rva {target_rva:#x}");
                    }
                    let ptr = (base + target_rva) as *mut u32;
                    unsafe {
                        let v = ptr.read_unaligned();
                        ptr.write_unaligned(v.wrapping_add(delta as u32));
                    }
                    applied += 1;
                }
                other => bail!("unsupported PE relocation type {other}"),
            }
        }
        off += blk_size;
    }
    Ok(applied)
}

/// Computes the union Windows page protection for a `[chunk_start .. chunk_end)` RVA
/// range given the PE's section table (`2 MiB` chunks for `MEM_LARGE_PAGES`, `4 KiB`
/// chunks for 4 KiB manual mapping).
fn chunk_protection_for_sections(
    sections: &[larp_pe::SectionInfo],
    chunk_start: u32,
    chunk_end: u32,
) -> u32 {
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const SCN_MEM_WRITE: u32 = 0x8000_0000;
    let mut exec = false;
    let mut write = false;
    for s in sections {
        let s_start = s.rva;
        let s_end = s.rva.saturating_add(s.virtual_size.max(s.file_size));
        if s_start < chunk_end && s_end > chunk_start {
            if s.characteristics & SCN_MEM_EXECUTE != 0 {
                exec = true;
            }
            if s.characteristics & SCN_MEM_WRITE != 0 {
                write = true;
            }
        }
    }
    match (exec, write) {
        (true, true) => PAGE_EXECUTE_READWRITE,
        (true, false) => PAGE_EXECUTE_READ,
        (false, true) => PAGE_READWRITE,
        (false, false) => PAGE_READONLY,
    }
}

/// Manually maps a prepared title executable onto `2 MiB MEM_LARGE_PAGES` (or
/// `4 KiB` pages under `LARP_MANUAL_MAP_TEST=1`), applying base relocations,
/// manual direct static TLS, `.pdata` `RtlAddFunctionTable`, and reserving a
/// trailing co-located stub slab for `larp-recomp::DetourPool` / `replay`.
fn try_load_manual(prepared: &PreparedImage, path: PathBuf, want_large_pages: bool) -> Result<LoadedImage> {
    let info = &prepared.info;
    let raw = &prepared.bytes;
    if raw.len() < 0x100 || raw[0] != b'M' || raw[1] != b'Z' {
        bail!("prepared bytes are not a valid MZ/PE image");
    }
    let e_lfanew = u32::from_le_bytes(raw[0x3C..0x40].try_into().unwrap()) as usize;
    let opt_off = e_lfanew + 24;
    if opt_off + 64 > raw.len() {
        bail!("PE optional header truncated");
    }
    let size_of_headers = u32::from_le_bytes(raw[opt_off + 60..opt_off + 64].try_into().unwrap()) as usize;
    if size_of_headers > raw.len() || size_of_headers > info.size_of_image as usize {
        bail!("invalid SizeOfHeaders ({size_of_headers})");
    }

    let (granularity, alloc_flags, stub_slab_len) = if want_large_pages {
        enable_lock_memory_privilege()?;
        let lp = unsafe { GetLargePageMinimum() };
        if lp == 0 || !lp.is_power_of_two() {
            bail!("GetLargePageMinimum returned invalid granularity ({lp})");
        }
        (lp, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, lp)
    } else {
        (4096usize, MEM_RESERVE | MEM_COMMIT, 256 * 1024)
    };

    let image_alloc_size = (info.size_of_image as usize).next_multiple_of(granularity);
    let total_alloc_size = image_alloc_size.saturating_add(stub_slab_len);
    let preferred = info.image_base as usize;
    let mut mem = if preferred != 0 && preferred.is_multiple_of(granularity) {
        unsafe { VirtualAlloc(preferred as *const c_void, total_alloc_size, alloc_flags, PAGE_EXECUTE_READWRITE) }
    } else {
        std::ptr::null_mut()
    };
    if mem.is_null() {
        mem = unsafe { VirtualAlloc(std::ptr::null(), total_alloc_size, alloc_flags, PAGE_EXECUTE_READWRITE) };
    }
    if mem.is_null() {
        bail!(
            "VirtualAlloc(size={} MiB, large_pages={}) failed: {}",
            total_alloc_size >> 20,
            want_large_pages,
            std::io::Error::last_os_error()
        );
    }

    let base = mem as usize;
    // Copy headers & sections (VirtualAlloc memory is already zero-filled for BSS tails).
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), base as *mut u8, size_of_headers);
        for sec in &info.sections {
            let f_off = sec.file_offset as usize;
            let f_sz = sec.file_size as usize;
            let v_off = sec.rva as usize;
            let copy_len = f_sz.min(raw.len().saturating_sub(f_off)).min(image_alloc_size.saturating_sub(v_off));
            if copy_len > 0 {
                std::ptr::copy_nonoverlapping(raw.as_ptr().add(f_off), (base + v_off) as *mut u8, copy_len);
            }
        }
    }

    let delta = (base as i64).wrapping_sub(info.image_base as i64);
    let relocs_applied = match unsafe { apply_base_relocations(base, image_alloc_size, delta) } {
        Ok(n) => n,
        Err(e) => {
            unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
            return Err(e);
        }
    };

    // Publish manual RWX span BEFORE `tls::redirect_manual` so `protect_for_patch`
    // handles sub-2MiB ranges cleanly throughout pre-launch setup.
    MANUAL_BASE.store(base, Ordering::Relaxed);
    MANUAL_END.store(base + total_alloc_size, Ordering::Relaxed);
    MANUAL_GRANULARITY.store(granularity, Ordering::Relaxed);
    MANUAL_LARGE_PAGES.store(want_large_pages, Ordering::Relaxed);
    MANUAL_FINALIZED.store(false, Ordering::Release);
    let stub_slab_base = base + image_alloc_size;
    STUB_SLAB_CUR.store(stub_slab_base, Ordering::Relaxed);
    STUB_SLAB_END.store(stub_slab_base + stub_slab_len, Ordering::Release);

    if let Err(e) = unsafe { crate::tls::redirect_manual(base, info) } {
        MANUAL_BASE.store(0, Ordering::Release);
        MANUAL_END.store(0, Ordering::Release);
        MANUAL_LARGE_PAGES.store(false, Ordering::Release);
        STUB_SLAB_CUR.store(0, Ordering::Release);
        STUB_SLAB_END.store(0, Ordering::Release);
        unsafe { VirtualFree(mem, 0, MEM_RELEASE) };
        return Err(e);
    }

    let pdata_table = ensure_guest_pdata_registered(base, &path);
    let mod_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "larp-image".to_owned());
    crate::crash::register_manual_module(base, total_alloc_size, mod_name);
    register_mapped_image(base, info.size_of_image as usize);

    let loaded = LoadedImage {
        module: mem as HMODULE,
        path,
        info: info.clone(),
        manual: Some(ManualMapping {
            image_alloc_size,
            total_alloc_size,
            large_pages: want_large_pages,
            granularity,
            pdata_table,
            stub_slab_base,
            stub_slab_len,
        }),
    };
    crate::threads::mapped(&loaded);
    tracing::info!(
        mode = if want_large_pages { "2MiB MEM_LARGE_PAGES" } else { "manual-4KiB-test" },
        base = format_args!("{base:#x}"),
        preferred = format_args!("{:#x}", info.image_base),
        pages = image_alloc_size / granularity,
        granularity_kb = granularity >> 10,
        relocs_applied,
        stub_slab = format_args!("{stub_slab_base:#x}+{}KiB", stub_slab_len >> 10),
        "V3-2.4 manual PE image mapped"
    );
    Ok(loaded)
}

/// Writes the prepared copy into `dir` and maps it (preferring `2 MiB MEM_LARGE_PAGES`
/// for the main title executable when `LARP_LARGE_PAGES != 0` and `SeLockMemoryPrivilege`
/// is held, with seamless fallback to `LoadLibraryExW`).
///
/// `dir` receives derived game data, so it must be outside the repository.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    larp_core::ensure_outside_repo(dir)?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join(prepared.file_name());

    if !prepared.info.is_dll() {
        if manual_map_test_enabled() {
            match try_load_manual(prepared, path.clone(), false) {
                Ok(loaded) => return Ok(loaded),
                Err(e) => tracing::warn!(error = %e, "LARP_MANUAL_MAP_TEST failed; falling back to LoadLibraryExW"),
            }
        } else if large_pages_enabled() {
            match try_load_manual(prepared, path.clone(), true) {
                Ok(loaded) => return Ok(loaded),
                Err(e) => tracing::info!(
                    reason = %e,
                    "V3-2.4 2 MiB MEM_LARGE_PAGES unavailable; falling back cleanly to 4 KiB LoadLibraryExW"
                ),
            }
        }
    }

    write_if_changed(&path, &prepared.bytes)?;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: `wide` is a NUL-terminated path. The image has no entry point
    // and no imports, so loading it runs no title code.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
    if module.is_null() {
        bail!(
            "LoadLibraryExW({}) failed: {}{}",
            path.display(),
            std::io::Error::last_os_error(),
            if prepared.info.has_relocations {
                ""
            } else {
                " (image has no relocations; its preferred base may be taken)"
            }
        );
    }
    let loaded = LoadedImage {
        module,
        path,
        info: prepared.info.clone(),
        manual: None,
    };
    // A DLL indexes its TLS properly; only an exe assumes index 0.
    if !loaded.info.is_dll() {
        // SAFETY: just mapped, and no title code has run.
        unsafe { crate::tls::redirect(loaded.base(), &loaded.info) }?;
    }
    tracing::debug!(
        base = format_args!("{:#x}", loaded.base()),
        preferred = format_args!("{:#x}", loaded.info.image_base),
        path = %loaded.path.display(),
        "image mapped"
    );
    let _ = ensure_guest_pdata_registered(loaded.base(), &loaded.path);
    register_mapped_image(loaded.base(), loaded.info.size_of_image as usize);
    crate::threads::mapped(&loaded);
    Ok(loaded)
}

/// Ensures the guest image's x86-64 `.pdata` (`IMAGE_DIRECTORY_ENTRY_EXCEPTION`)
/// is registered with Windows unwind tables via `RtlAddFunctionTable` when not
/// already indexed by `LoadLibraryExW`, enabling accurate ETW/PerfView/uProf
/// stack unwinding inside `larp-image` (Wave A.3 / OBS #1).
fn ensure_guest_pdata_registered(base: usize, path: &Path) -> usize {
    #[repr(C)]
    struct RuntimeFunction {
        begin_address: u32,
        end_address: u32,
        unwind_info: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *const RuntimeFunction;
        fn RtlAddFunctionTable(
            function_table: *mut RuntimeFunction,
            entry_count: u32,
            base_address: u64,
        ) -> u8;
    }
    unsafe {
        let img = base as *const u8;
        if *img != b'M' || *img.add(1) != b'Z' {
            return 0;
        }
        let e_lfanew = (img.add(0x3C) as *const u32).read_unaligned() as usize;
        let nt = img.add(e_lfanew);
        if *(nt as *const u32) != 0x0000_4550 {
            return 0;
        }
        let opt = nt.add(24);
        let magic = (opt as *const u16).read_unaligned();
        if magic != 0x20B {
            return 0;
        }
        let num_dirs = (opt.add(108) as *const u32).read_unaligned();
        if num_dirs <= 3 {
            return 0;
        }
        let exc_rva = (opt.add(112 + 3 * 8) as *const u32).read_unaligned() as usize;
        let exc_size = (opt.add(112 + 3 * 8 + 4) as *const u32).read_unaligned() as usize;
        let entry_count = (exc_size / std::mem::size_of::<RuntimeFunction>()) as u32;
        if exc_rva == 0 || entry_count == 0 {
            return 0;
        }
        let table = img.add(exc_rva) as *mut RuntimeFunction;
        let first_pc = base as u64 + u64::from((*table).begin_address);
        let mut found_base = 0u64;
        let already = !RtlLookupFunctionEntry(first_pc, &mut found_base, std::ptr::null_mut()).is_null();
        if !already {
            let ok = RtlAddFunctionTable(table, entry_count, base as u64) != 0;
            tracing::info!(
                path = %path.display(),
                entries = entry_count,
                registered = ok,
                "guest .pdata registered via RtlAddFunctionTable"
            );
            if ok { table as usize } else { 0 }
        } else {
            tracing::debug!(
                path = %path.display(),
                entries = entry_count,
                "guest .pdata already indexed by Windows loader"
            );
            0
        }
    }
}

/// Maps the DLLs the title ships in `title_dir` that `main` imports,
/// directly or through each other, in initialisation order (dependencies
/// first). Only DLL names `wanted` accepts are considered, so DLLs the host
/// or our runtime provide stay with them. Imports are not bound.
pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_imports(main, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

/// Maps the DLL `name` from `title_dir` like [`load_title_dlls`] does, with
/// the title DLLs it imports (dependencies first, `name` last); empty if
/// `wanted` refuses it or the folder has no such file. For DLLs a title
/// loads itself; `wanted` must refuse those already mapped.
pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_dll(name, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    Ok(())
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let name = name.to_ascii_lowercase();
    let path = dirs.0.join(&name);
    if !seen.insert(name.clone()) || !wanted(&name) || !path.is_file() {
        return Ok(());
    }
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = prepare(&original).with_context(|| format!("preparing {}", path.display()))?;
    let image = load(&prepared, dirs.1).with_context(|| format!("loading {}", path.display()))?;
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((name, image));
    Ok(())
}

/// Resolves through `inner`, then through the exports of the title's DLLs.
pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    if std::fs::read(path).is_ok_and(|existing| existing == bytes) {
        return Ok(());
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.module as usize
    }

    /// `true` when mapped onto `2 MiB MEM_LARGE_PAGES` (already resident & locked).
    pub fn is_large_page(&self) -> bool {
        self.manual.as_ref().is_some_and(|m| m.large_pages)
    }

    /// `true` when manually mapped (either `2 MiB MEM_LARGE_PAGES` or `LARP_MANUAL_MAP_TEST`).
    pub fn is_manual_mapped(&self) -> bool {
        self.manual.is_some()
    }

    /// Tightens page protections on a manually mapped image (`2 MiB`-aligned spans
    /// for `MEM_LARGE_PAGES`, `4 KiB`-aligned spans for 4 KiB manual mapping) and
    /// seals the trailing co-located stub slab to `PAGE_EXECUTE_READ`. Call once
    /// right before [`Self::spawn_main`] after all pre-launch hooks are placed.
    pub fn finalize_large_page_protections(&self) {
        let Some(m) = &self.manual else { return };
        let base = self.base();
        let g = m.granularity;
        let n_chunks = m.image_alloc_size / g;
        let (mut rx, mut ro, mut rw, mut rwx, mut failed) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut stub_sealed = false;
        if m.large_pages {
            // Windows does not permit VirtualProtect on MEM_LARGE_PAGES allocations
            // (always fails with ERROR_INVALID_ADDRESS / os error 487). Keep them RWX
            // without emitting 6 spurious warnings on every launch.
            rwx = n_chunks;
            MANUAL_FINALIZED.store(true, Ordering::Release);
            unsafe {
                FlushInstructionCache(GetCurrentProcess(), base as *const c_void, m.total_alloc_size);
            }
            tracing::info!(
                large_pages = true,
                granularity_kb = g >> 10,
                rwx,
                stub_sealed,
                "V3-2.4 finalized manual image page protections (2 MiB MEM_LARGE_PAGES remain RWX per Windows API)"
            );
            return;
        }
        let mut i = 0usize;
        while i < n_chunks {
            let start_rva = (i * g) as u32;
            let end_rva = ((i + 1) * g) as u32;
            let prot = chunk_protection_for_sections(&self.info.sections, start_rva, end_rva);
            let mut run_end = i + 1;
            while run_end < n_chunks {
                let nrva = (run_end * g) as u32;
                if chunk_protection_for_sections(&self.info.sections, nrva, nrva.saturating_add(g as u32)) != prot {
                    break;
                }
                run_end += 1;
            }
            let count = run_end - i;
            let span_addr = base + i * g;
            let span_len = count * g;
            let mut old = 0u32;
            if unsafe { VirtualProtect(span_addr as *const c_void, span_len, prot, &mut old) } == 0 {
                failed += 1;
                rwx += count;
                tracing::warn!(
                    large_pages = m.large_pages,
                    addr = format_args!("{span_addr:#x}"),
                    rva = format_args!("{start_rva:#x}"),
                    len = format_args!("{span_len:#x}"),
                    prot = format_args!("{prot:#x}"),
                    error = %std::io::Error::last_os_error(),
                    "V3-2.4 finalize_large_page_protections: VirtualProtect failed; span remains RWX"
                );
            } else {
                match prot {
                    PAGE_EXECUTE_READ => rx += count,
                    PAGE_READONLY => ro += count,
                    PAGE_READWRITE => rw += count,
                    _ => rwx += count,
                }
            }
            i = run_end;
        }
        if m.stub_slab_base != 0 && m.stub_slab_len > 0 {
            let mut old = 0u32;
            if unsafe {
                VirtualProtect(m.stub_slab_base as *const c_void, m.stub_slab_len, PAGE_EXECUTE_READ, &mut old)
            } == 0
            {
                failed += 1;
                tracing::warn!(
                    large_pages = m.large_pages,
                    addr = format_args!("{:#x}", m.stub_slab_base),
                    len = format_args!("{:#x}", m.stub_slab_len),
                    prot = format_args!("{PAGE_EXECUTE_READ:#x}"),
                    error = %std::io::Error::last_os_error(),
                    "V3-2.4 finalize_large_page_protections: VirtualProtect failed for stub slab; slab remains RWX"
                );
            } else {
                stub_sealed = true;
            }
        }
        MANUAL_FINALIZED.store(true, Ordering::Release);
        unsafe {
            FlushInstructionCache(GetCurrentProcess(), base as *const c_void, m.total_alloc_size);
        }
        tracing::info!(
            large_pages = m.large_pages,
            granularity_kb = g >> 10,
            rx,
            ro,
            rw,
            rwx,
            stub_sealed,
            failed,
            "V3-2.4 finalized manual image page protections"
        );
    }

    /// Parsed from the original image (imports, entry point, TLS callbacks).
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Address of an export of the image, if it has one by that name.
    pub fn export(&self, name: &str) -> Option<usize> {
        if self.manual.is_some() {
            return self
                .info
                .exports
                .iter()
                .find(|e| e.name.as_deref() == Some(name))
                .and_then(|e| e.rva)
                .map(|rva| self.base() + rva as usize);
        }
        let name = CString::new(name).ok()?;
        // SAFETY: valid module handle and NUL-terminated name.
        unsafe { GetProcAddress(self.module, name.as_ptr().cast()) }
            .map(|f| f as *const () as usize)
    }

    /// Address of an export, by name or ordinal.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        if self.manual.is_some() {
            return match symbol {
                ImportSymbol::Name { name, .. } => self.export(name),
                ImportSymbol::Ordinal(o) => self
                    .info
                    .exports
                    .iter()
                    .find(|e| e.ordinal == *o)
                    .and_then(|e| e.rva)
                    .map(|rva| self.base() + rva as usize),
            };
        }
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
            ImportSymbol::Ordinal(o) => unsafe { GetProcAddress(self.module, *o as usize as _) }
                .map(|f| f as *const () as usize),
        }
    }

    /// Fills every IAT slot of the image.
    ///
    /// Each import goes to `resolver`; whatever it cannot resolve gets an
    /// unimplemented-import stub that behaves according to `policy`.
    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Delay-load slots are bound eagerly too, so the title's own
        // delay-load helper (which would ask the host) never runs.
        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        self.write_slots(&slots)?;
        Ok(report)
    }

    /// The IAT slot (RVA) of the import of a DLL whose name holds `dll`
    /// (any case) and whose symbol name holds `symbol`, and the address it
    /// was bound to; None if the image has no such import.
    pub fn bound_import(&self, dll: &str, symbol: &str) -> Option<(u32, usize)> {
        let dll = dll.to_ascii_lowercase();
        let entry = self
            .info
            .imports
            .iter()
            .filter(|m| m.dll.to_ascii_lowercase().contains(&dll))
            .flat_map(|m| &m.entries)
            .find(|e| matches!(&e.symbol, ImportSymbol::Name { name, .. } if name.contains(symbol)))?;
        let slot = (self.base() + entry.iat_slot_rva as usize) as *const u64;
        // SAFETY: the parser only yields slots inside the image, which are
        // readable once mapped.
        Some((entry.iat_slot_rva, unsafe { slot.read_volatile() } as usize))
    }

    /// Puts `hook` in the IAT slot [`Self::bound_import`] finds, once
    /// imports are bound; returns what the slot held (the function to call
    /// on). None if the image has no such import. The title must not run
    /// yet.
    pub fn hook_import(&self, dll: &str, symbol: &str, hook: usize) -> Result<Option<usize>> {
        let Some((rva, original)) = self.bound_import(dll, symbol) else {
            return Ok(None);
        };
        self.write_slots(&[(rva, hook)])?;
        Ok(Some(original))
    }

    fn in_code(&self, rva: u32, len: u32) -> Option<bool> {
        const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
        let end = rva.checked_add(len)?;
        self.info
            .sections
            .iter()
            .find(|section| {
                let section_end = section.rva.checked_add(section.virtual_size);
                rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
            })
            .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
    }

    fn pointer_slot(&self, rva: u32) -> Result<*mut usize, SlotError> {
        if !rva
            .checked_add(8)
            .is_some_and(|end| end <= self.info.size_of_image)
        {
            return Err(SlotError::OutsideImage { rva });
        }
        if !rva.is_multiple_of(8) {
            return Err(SlotError::Misaligned { rva });
        }
        if self.in_code(rva, 8) != Some(false) {
            return Err(SlotError::NotData { rva });
        }
        Ok((self.base() + rva as usize) as *mut usize)
    }

    /// The address of the code at `rva`, in a code section.
    pub fn code_address(&self, rva: u32) -> Result<usize, SlotError> {
        if rva >= self.info.size_of_image {
            return Err(SlotError::OutsideImage { rva });
        }
        if self.in_code(rva, 1) != Some(true) {
            return Err(SlotError::NotCode { rva });
        }
        Ok(self.base() + rva as usize)
    }

    /// The pointer in the slot at `rva`, read before a hook is placed there.
    ///
    /// # Safety
    /// No title thread runs yet, and the slot's page is readable.
    pub unsafe fn read_pointer(&self, rva: u32) -> Result<usize, SlotError> {
        let slot = self.pointer_slot(rva)?;
        Ok(unsafe { slot.read_volatile() })
    }

    /// Puts `pointer` in the slot at `rva`, for a hook placed before the
    /// title runs.
    ///
    /// # Safety
    /// No title thread runs yet.
    pub unsafe fn write_pointer(&self, rva: u32, pointer: usize) -> Result<(), SlotError> {
        let slot = self.pointer_slot(rva)?;
        unsafe { write_slot(slot, rva, pointer) }
    }

    /// Protects and restores each slot on its own: import tables can sit in
    /// sections with different protections (delay-load tables in `.didat`).
    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        for &(rva, address) in slots {
            let slot = (self.base() + rva as usize) as *mut u64;
            let mut old = 0;
            // SAFETY: the parser only yields slots inside the image.
            if !unsafe { protect_for_patch(slot as usize, 8, PAGE_READWRITE, &mut old) } {
                bail!(
                    "VirtualProtect(IAT slot {rva:#x}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: inside the image, now writable, 8-byte aligned by the PE format.
            unsafe { slot.write_volatile(address as u64) };
            // SAFETY: restoring the protection we just changed.
            unsafe { restore_after_patch(slot as usize, 8, old) };
        }
        Ok(())
    }

    /// Calls the image's TLS callbacks with `reason` (e.g. `DLL_PROCESS_ATTACH`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, std::ptr::null_mut()) }
    }

    /// # Safety
    /// See [`Self::run_tls_callbacks`].
    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
            // SAFETY: the RVA came from the image's own TLS directory.
            let callback: TlsCallback = unsafe { std::mem::transmute(self.base() + rva as usize) };
            // SAFETY: the caller guarantees imports are bound.
            unsafe { callback(self.module, reason, reserved) };
        }
    }

    /// Initialises a DLL as the Windows loader would: its TLS callbacks,
    /// then `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every
    /// thread start and end (see `threads`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first, and the DLLs this one
    /// depends on attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: forwarded from the caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        crate::threads::attached(self.base());
        Ok(())
    }

    /// `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
    /// `DllMain`); the image hears of no more threads.
    ///
    /// # Safety
    /// Runs title code. The image must have been attached (or its attach
    /// failed), and no other thread may be using it.
    pub unsafe fn detach(&self) {
        crate::threads::detached(self.base());
        // SAFETY: forwarded from the caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, std::ptr::null_mut()) };
    }

    /// Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
    /// the image is a DLL with an entry point, its `DllMain`, whose result
    /// is returned. `reserved` is the entry points' third argument.
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
        // SAFETY: the entry RVA came from the original image header.
        let main: DllMain =
            unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(self.module, reason, reserved) })
    }

    /// Starts the title: on a new thread with the stack size from the image
    /// header, attaches `dlls` in order (see [`Self::attach`]), runs the
    /// image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its original entry
    /// point. `on_start` runs first on that thread, before any title code.
    /// Returns the thread so the caller can join it.
    ///
    /// # Safety
    /// Runs title code. Imports of the image and of `dlls` must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
        on_start: fn(),
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                on_start();
                #[cfg(feature = "diagnostics")]
                crate::tls_watch::arm_this_thread();
                for (name, dll) in &dlls {
                    // SAFETY: forwarded from the caller of `spawn_main`.
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                // SAFETY: forwarded from the caller of `spawn_main`.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                crate::threads::attached(self.base());
                type Entry = unsafe extern "system" fn(*mut c_void) -> u32;
                // SAFETY: the entry RVA came from the original image header.
                let entry: Entry =
                    unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
                // SAFETY: forwarded from the caller of `spawn_main`.
                Ok(unsafe { entry(std::ptr::null_mut()) })
            })
            .context("spawning title main thread")
    }

    /// Unmaps the image.
    ///
    /// # Safety
    /// No title code may be running or run later, and no pointer into the
    /// image may be used afterwards.
    pub unsafe fn unload(self) {
        let base = self.base();
        unregister_mapped_image(base);
        crate::threads::unmapped(base);
        if let Some(m) = self.manual {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn RtlDeleteFunctionTable(function_table: *mut c_void) -> u8;
            }
            if m.pdata_table != 0 {
                unsafe {
                    let _ = RtlDeleteFunctionTable(m.pdata_table as *mut c_void);
                }
            }
            crate::crash::unregister_manual_module(base);
            if MANUAL_BASE.load(Ordering::Relaxed) == base {
                MANUAL_BASE.store(0, Ordering::Release);
                MANUAL_END.store(0, Ordering::Release);
                MANUAL_LARGE_PAGES.store(false, Ordering::Release);
                MANUAL_FINALIZED.store(false, Ordering::Release);
                STUB_SLAB_CUR.store(0, Ordering::Release);
                STUB_SLAB_END.store(0, Ordering::Release);
            }
            unsafe {
                let _ = VirtualFree(self.module as *mut c_void, 0, MEM_RELEASE);
            }
            return;
        }
        // SAFETY: guaranteed by the caller.
        unsafe { FreeLibrary(self.module) };
    }
}

/// Why an address in an image could not be used for a hook.
#[derive(Debug, thiserror::Error)]
pub enum SlotError {
    #[error("{rva:#x} is outside the image")]
    OutsideImage { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not 8-byte aligned")]
    Misaligned { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not in a data section")]
    NotData { rva: u32 },
    #[error("{rva:#x} is not in a code section")]
    NotCode { rva: u32 },
    #[error("the page of the slot at {rva:#x} could not be made writable: {error}")]
    Unwritable { rva: u32, error: std::io::Error },
}

unsafe fn write_slot(slot: *mut usize, rva: u32, value: usize) -> Result<(), SlotError> {
    let mut old = 0;
    if !unsafe { protect_for_patch(slot as usize, 8, PAGE_READWRITE, &mut old) } {
        return Err(SlotError::Unwritable {
            rva,
            error: std::io::Error::last_os_error(),
        });
    }
    unsafe { slot.write_volatile(value) };
    unsafe { restore_after_patch(slot as usize, 8, old) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_protection_unions_overlapping_sections_at_2mib_boundaries() {
        let sections = vec![
            larp_pe::SectionInfo {
                name: ".text".into(),
                rva: 0x1000,
                virtual_size: 0x3FF_000, // ends at 0x400_000 (straddles 2 MiB boundary cleanly)
                file_offset: 0x400,
                file_size: 0x3FF_000,
                characteristics: 0x6000_0020, // RX
            },
            larp_pe::SectionInfo {
                name: ".rdata".into(),
                rva: 0x400_000,
                virtual_size: 0x100_000,
                file_offset: 0x400_000,
                file_size: 0x100_000,
                characteristics: 0x4000_0040, // R
            },
            larp_pe::SectionInfo {
                name: ".data".into(),
                rva: 0x500_000,
                virtual_size: 0x200_000,
                file_offset: 0x500_000,
                file_size: 0x100_000,
                characteristics: 0xC000_0040, // RW
            },
        ];
        // [0..2MiB): headers + .text -> RX
        assert_eq!(chunk_protection_for_sections(&sections, 0, 0x200_000), PAGE_EXECUTE_READ);
        // [2MiB..4MiB): pure .text -> RX
        assert_eq!(chunk_protection_for_sections(&sections, 0x200_000, 0x400_000), PAGE_EXECUTE_READ);
        // [4MiB..6MiB): .rdata (RO) + .data (RW) -> RW
        assert_eq!(chunk_protection_for_sections(&sections, 0x400_000, 0x600_000), PAGE_READWRITE);
        // [8MiB..10MiB): beyond sections -> RO
        assert_eq!(chunk_protection_for_sections(&sections, 0x800_000, 0xA00_000), PAGE_READONLY);
    }

    #[test]
    fn mapped_image_registry_tracks_large_page_and_standard_spans() {
        let base_a = 0x1_4000_0000usize;
        let size_a = 0x0B06_D000usize;
        let base_b = 0x7FF8_2000_0000usize;
        let size_b = 0x0040_0000usize;

        assert!(!in_mapped_image(0));
        assert!(!in_mapped_image(1));
        assert!(!in_mapped_image(base_a as u64));

        register_mapped_image(base_a, size_a);
        register_mapped_image(base_b, size_b);

        assert!(!in_mapped_image((base_a - 1) as u64));
        assert!(in_mapped_image(base_a as u64));
        assert!(in_mapped_image((base_a + 0x55B_1811) as u64));
        assert!(in_mapped_image((base_a + size_a - 1) as u64));
        assert!(!in_mapped_image((base_a + size_a) as u64));

        assert!(in_mapped_image(base_b as u64));
        assert!(in_mapped_image((base_b + size_b - 1) as u64));
        assert!(!in_mapped_image((base_b + size_b) as u64));
        assert!(!in_mapped_image(u64::MAX));

        unregister_mapped_image(base_a);
        assert!(!in_mapped_image((base_a + 0x1000) as u64));
        assert!(in_mapped_image((base_b + 0x1000) as u64));

        unregister_mapped_image(base_b);
        assert!(!in_mapped_image((base_b + 0x1000) as u64));
    }

    #[test]
    fn large_page_writable_fallback_only_accepts_existing_rwx() {
        assert!(large_page_already_writable(PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READWRITE));
        assert!(large_page_already_writable(PAGE_EXECUTE_READWRITE, PAGE_READWRITE));
        assert!(!large_page_already_writable(PAGE_EXECUTE_READWRITE, PAGE_READONLY));
        assert!(!large_page_already_writable(PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE));
        assert!(!large_page_already_writable(PAGE_READONLY, PAGE_READWRITE));
    }
}
