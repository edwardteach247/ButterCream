//! Opt-in RAM call-site hooks (`LARP_RAM=count|trim`, default `off`; adapted
//! from `Mangrove VIr 5765dd7`/`c9bf210`, GPL-3.0).
//!
//! When `LARP_RAM` is unset or `off`: does NOTHING (zero detours, zero thread).

use std::sync::atomic::AtomicUsize;

use larp_hle::ramcut;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn module(name: &str) -> Option<(usize, usize)> {
    let w = wide(name);
    // SAFETY: NUL-terminated UTF-16 module name.
    let mut h = unsafe { GetModuleHandleW(w.as_ptr()) };
    if h.is_null() && name.eq_ignore_ascii_case("win32u.dll") {
        // SAFETY: system graphics DLL loaded by every D3D12 process.
        h = unsafe { LoadLibraryW(w.as_ptr()) };
    }
    if h.is_null() {
        return None;
    }
    let base = h as usize;
    // SAFETY: mapped PE header (`e_lfanew` + optional header `SizeOfImage`).
    let size = unsafe {
        let pe = base + (base as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
        (pe as *const u8).add(0x18 + 0x38).cast::<u32>().read_unaligned() as usize
    };
    Some((base, size))
}

fn hook(dll: &str, function: &str, hook: usize, original: &AtomicUsize) -> bool {
    let Some((base, _)) = module(dll) else {
        tracing::warn!(dll, "ram count: {dll} not loaded; {function} not hooked");
        return false;
    };
    let name: Vec<u8> = function.bytes().chain(std::iter::once(0)).collect();
    // SAFETY: loaded module + NUL-terminated export name.
    let Some(at) = (unsafe { GetProcAddress(base as _, name.as_ptr()) }) else {
        tracing::warn!(function, "ram count: {function} not found; not hooked");
        return false;
    };
    let at = at as usize;
    // SAFETY: first 8 bytes of syscall stub (`mov r10, rcx; mov eax, imm32`).
    let bytes: [u8; 8] = unsafe { (at as *const [u8; 8]).read_unaligned() };
    if bytes[..4] != [0x4C, 0x8B, 0xD1, 0xB8] {
        tracing::warn!(function, bytes = ?bytes, "ram count: {function} is not a standard syscall stub; not hooked");
        return false;
    }
    // SAFETY: 8 non-RIP-relative bytes verified above; installed at startup before title runs.
    match unsafe { larp_loader::detour(at, &bytes, &[], hook, original) } {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(function, %error, "ram count: {function} not hooked");
            false
        }
    }
}

#[cfg(feature = "mimalloc")]
fn collect() {
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    // SAFETY: mimalloc public C entry, thread-safe.
    unsafe { mi_collect(true) };
}

#[cfg(not(feature = "mimalloc"))]
fn collect() {}

/// Installs the 5 allocation call-site detours and starts `larp-ram-cut` ONLY
/// when `LARP_RAM=count` or `LARP_RAM=trim` (default `off` = no-op).
pub fn install() {
    let mode = ramcut::mode();
    if mode == ramcut::Mode::Off {
        return;
    }
    for dll in [
        "ntdll.dll",
        "kernelbase.dll",
        "kernel32.dll",
        "win32u.dll",
        "gdi32.dll",
        "gdi32full.dll",
        "ucrtbase.dll",
        "msvcrt.dll",
    ] {
        if let Some((base, size)) = module(dll) {
            ramcut::skip_module(base, size);
        }
    }
    let mut armed = 0u8;
    let hooks: [(&str, &str, usize, &AtomicUsize); 5] = [
        ("ntdll.dll", "NtAllocateVirtualMemory", ramcut::hook_alloc as *const () as usize, &ramcut::ORIGINAL_ALLOC),
        ("ntdll.dll", "NtAllocateVirtualMemoryEx", ramcut::hook_alloc_ex as *const () as usize, &ramcut::ORIGINAL_ALLOC_EX),
        ("ntdll.dll", "NtMapViewOfSection", ramcut::hook_view as *const () as usize, &ramcut::ORIGINAL_VIEW),
        ("ntdll.dll", "NtMapViewOfSectionEx", ramcut::hook_view_ex as *const () as usize, &ramcut::ORIGINAL_VIEW_EX),
        ("win32u.dll", "NtGdiDdDDILock2", ramcut::hook_lock2 as *const () as usize, &ramcut::ORIGINAL_LOCK2),
    ];
    for (i, (dll, function, at, original)) in hooks.into_iter().enumerate() {
        if hook(dll, function, at, original) {
            armed |= 1 << i;
        }
    }
    ramcut::armed(armed);
    ramcut::collect_with(collect);
    tracing::info!(
        mode = ?mode,
        hooks = armed.count_ones(),
        "ram cut: LARP_RAM={mode:?} ({}/5 allocation hooks armed)",
        armed.count_ones()
    );
    ramcut::start();
}
