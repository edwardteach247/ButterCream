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

// ---------------------------------------------------------------------------
// `W11C-10c` (`58-lmb-biscuit 633649a + 3991518`, `Utkarsh Mahajan`, GPL-3.0-or-later):
// Live Heap 0 / Heap 2 resource allocator & deallocator hooks feeding
// `larp-gpu::host::recomp_mem::{on_alloc, on_free}` when `LARP_RECOMP_READBACK=1|2`.
// Verifies the FULL 61-byte retail `1.0.2.1` functions at `+0x247_4690` and
// `+0x10_86b0` before patching either site (strictly fail-closed on any mismatch).
// ---------------------------------------------------------------------------

const RETAIL_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const ALLOC_HEAP0OR2_RVA: usize = 0x247_4690;
const FREE_HEAP0OR2_RVA: usize = 0x10_86b0;

const ALLOC_HEAP2_WC_RVA: usize = 0x221_ad20;
const ALLOC_HEAP0_CACHED_RVA: usize = 0x247_46d0;
const CHECK_SPECIAL_POOL_RVA: usize = 0x247_2e80;
const FREE_HEAP2_WC_RVA: usize = 0x247_2ef0;
const FREE_HEAP0_CACHED_RVA: usize = 0x0bf_ae70;

/// Full 61-byte retail `1.0.2.1` `vic_AllocResourceMemoryFromHeap0or2` body (`+0x247_4690`).
const ALLOC_HEAP0OR2_FULL: [u8; 61] = [
    0x4d, 0x85, 0xc0, 0x74, 0x2d, 0xf6, 0xc1, 0x01, 0x74, 0x18, 0x49, 0x83, 0xc0, 0x7f, 0xb8, 0x80,
    0x00, 0x00, 0x00, 0x49, 0x83, 0xe0, 0x80, 0x49, 0x81, 0xf9, 0x81, 0x00, 0x00, 0x00, 0x4c, 0x0f,
    0x42, 0xc8, 0x4c, 0x89, 0xc1, 0x80, 0xfa, 0x01, 0x77, 0x0b, 0x4c, 0x89, 0xca, 0xe9, 0x5e, 0x66,
    0xda, 0xff, 0x31, 0xc0, 0xc3, 0x4c, 0x89, 0xca, 0xe9, 0x03, 0x00, 0x00, 0x00,
];

/// Full 61-byte retail `1.0.2.1` `vic_FreeResourceMemoryFromHeap0or2` body (`+0x10_86b0`).
const FREE_HEAP0OR2_FULL: [u8; 61] = [
    0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x89, 0xcb, 0x48, 0x89, 0xd1, 0x48, 0x89, 0xd6, 0xe8, 0xbd,
    0xa7, 0x36, 0x02, 0x84, 0xc0, 0x74, 0x07, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5e, 0xc3, 0x48, 0x89,
    0xf1, 0x80, 0xfb, 0x01, 0x77, 0x0b, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5e, 0xe9, 0x0f, 0xa8, 0x36,
    0x02, 0x90, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5e, 0xe9, 0x83, 0x27, 0xaf, 0x00,
];

/// First 14 bytes of `ALLOC_HEAP0OR2_FULL` (non-RIP-relative; `jmp rel32` or 14-byte detour).
const ALLOC_PROLOGUE_LEN: usize = 14;
/// First 14 bytes of `FREE_HEAP0OR2_FULL` (stops cleanly before `call +0x247_2e80`).
const FREE_PROLOGUE_LEN: usize = 14;

static RECOMP_MEM_BASE: AtomicUsize = AtomicUsize::new(0);
static RECOMP_MEM_ORIG_ALLOC: AtomicUsize = AtomicUsize::new(0);
static RECOMP_MEM_ORIG_FREE: AtomicUsize = AtomicUsize::new(0);
static RECOMP_MEM_ON_ALLOC: AtomicUsize = AtomicUsize::new(0);
static RECOMP_MEM_ON_FREE: AtomicUsize = AtomicUsize::new(0);

type HeapAllocFn = unsafe extern "win64" fn(u64, u64) -> *mut u8;
type CheckSpecialFn = unsafe extern "win64" fn(*mut u8) -> u8;
type HeapFreeFn = unsafe extern "win64" fn(*mut u8);
type OnAllocCb = extern "system" fn(u64, u64, u8, u8);
type OnFreeCb = extern "system" fn(u64);

#[inline(always)]
fn effective_size_align(cpu_access: u64, size: u64, align: u64) -> (u64, u64) {
    if (cpu_access & 1) != 0 {
        let eff_size = size.wrapping_add(0x7f) & !0x7fu64;
        let eff_align = if align < 0x81 { 0x80 } else { align };
        (eff_size, eff_align)
    } else {
        (size, align)
    }
}

unsafe extern "win64" fn hook_alloc_heap0or2(
    cpu_access: u64,
    heap_bits: u8,
    size: u64,
    align: u64,
) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let (eff_size, eff_align) = effective_size_align(cpu_access, size, align);
    let base = RECOMP_MEM_BASE.load(std::sync::atomic::Ordering::Acquire);
    // SAFETY: verified retail 1.0.2.1 image mapped at `base`.
    let ptr = unsafe {
        let alloc_fn: HeapAllocFn = if heap_bits <= 1 {
            std::mem::transmute(base + ALLOC_HEAP2_WC_RVA)
        } else {
            std::mem::transmute(base + ALLOC_HEAP0_CACHED_RVA)
        };
        alloc_fn(eff_size, eff_align)
    };
    if !ptr.is_null() {
        let cb = RECOMP_MEM_ON_ALLOC.load(std::sync::atomic::Ordering::Relaxed);
        if cb != 0 {
            // SAFETY: registered `'static` `OnAllocCb` from `larp_hle::stallfeed::recomp_mem_bridge`.
            let on_alloc: OnAllocCb = unsafe { std::mem::transmute(cb) };
            on_alloc(ptr as u64, eff_size, (cpu_access & 3) as u8, heap_bits);
        }
    }
    ptr
}

unsafe extern "win64" fn hook_free_heap0or2(heap_bits: u8, ptr: *mut u8) {
    let base = RECOMP_MEM_BASE.load(std::sync::atomic::Ordering::Acquire);
    // SAFETY: verified retail 1.0.2.1 image mapped at `base`.
    unsafe {
        let check: CheckSpecialFn = std::mem::transmute(base + CHECK_SPECIAL_POOL_RVA);
        if check(ptr) != 0 {
            return;
        }
        let cb = RECOMP_MEM_ON_FREE.load(std::sync::atomic::Ordering::Relaxed);
        if cb != 0 {
            let on_free: OnFreeCb = std::mem::transmute(cb);
            on_free(ptr as u64);
        }
        let free_fn: HeapFreeFn = if heap_bits <= 1 {
            std::mem::transmute(base + FREE_HEAP2_WC_RVA)
        } else {
            std::mem::transmute(base + FREE_HEAP0_CACHED_RVA)
        };
        free_fn(ptr);
    }
}

fn verify_recomp_mem_bytes<FRead>(image_size: usize, mut read: FRead) -> Result<(), &'static str>
where
    FRead: FnMut(usize, usize) -> Option<Vec<u8>>,
{
    let checks: [(usize, &[u8], &str); 2] = [
        (ALLOC_HEAP0OR2_RVA, &ALLOC_HEAP0OR2_FULL, "alloc Heap 0/2 (+0x2474690)"),
        (FREE_HEAP0OR2_RVA, &FREE_HEAP0OR2_FULL, "free Heap 0/2 (+0x1086b0)"),
    ];
    for (rva, expected, label) in checks {
        let Some(end) = rva.checked_add(expected.len()) else {
            return Err(label);
        };
        if end > image_size {
            return Err(label);
        }
        let Some(actual) = read(rva, expected.len()) else {
            return Err(label);
        };
        if actual.as_slice() != expected {
            return Err(label);
        }
    }
    Ok(())
}

/// Installs the live Heap 0/2 alloc/free detours feeding `larp-gpu::host::recomp_mem`
/// when `LARP_RECOMP_READBACK` is `1` or `2`. Fails closed if the build hash or any
/// byte of either 61-byte retail `1.0.2.1` function differs.
///
/// # Safety
/// `base` is the mapped title image of `image_size` bytes and no title thread runs yet.
pub unsafe fn install_recomp_mem(blake3_hex: &str, base: usize, image_size: usize) -> bool {
    let (on_alloc, on_free, mode) = larp_hle::stallfeed::recomp_mem_bridge();
    if mode == 0 {
        return false;
    }
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1) {
        tracing::warn!(mode, "recomp_mem: unsupported build; Heap 0/2 hooks skipped");
        return false;
    }
    let verified = verify_recomp_mem_bytes(image_size, |rva, len| {
        // SAFETY: `rva + len <= image_size` verified before closure runs; single-threaded init.
        Some(unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) }.to_vec())
    });
    if let Err(which) = verified {
        tracing::warn!(mode, which, "recomp_mem: retail 1.0.2.1 byte mismatch; failing closed without hooking");
        return false;
    }
    RECOMP_MEM_BASE.store(base, std::sync::atomic::Ordering::Release);
    RECOMP_MEM_ON_ALLOC.store(on_alloc as usize, std::sync::atomic::Ordering::Release);
    RECOMP_MEM_ON_FREE.store(on_free as usize, std::sync::atomic::Ordering::Release);

    // SAFETY: exact 61-byte retail functions verified above before title threads start.
    let alloc_ok = unsafe {
        larp_loader::detour(
            base + ALLOC_HEAP0OR2_RVA,
            &ALLOC_HEAP0OR2_FULL[..ALLOC_PROLOGUE_LEN],
            &[],
            hook_alloc_heap0or2 as *const () as usize,
            &RECOMP_MEM_ORIG_ALLOC,
        )
    };
    if let Err(e) = alloc_ok {
        tracing::warn!(error = %e, "recomp_mem: alloc detour at +0x2474690 failed; skipping free hook");
        return false;
    }
    // SAFETY: as above; `FREE_HEAP0OR2_FULL[..14]` contains zero RIP-relative instructions.
    let free_ok = unsafe {
        larp_loader::detour(
            base + FREE_HEAP0OR2_RVA,
            &FREE_HEAP0OR2_FULL[..FREE_PROLOGUE_LEN],
            &[],
            hook_free_heap0or2 as *const () as usize,
            &RECOMP_MEM_ORIG_FREE,
        )
    };
    if let Err(e) = free_ok {
        // Roll back the alloc hook cleanly if free hook fails so we never leak untracked frees!
        RECOMP_MEM_ON_ALLOC.store(0, std::sync::atomic::Ordering::Release);
        tracing::warn!(error = %e, "recomp_mem: free detour at +0x1086b0 failed; disabled on_alloc callback");
        return false;
    }
    tracing::info!(
        mode,
        alloc_rva = format_args!("{ALLOC_HEAP0OR2_RVA:#x}"),
        free_rva = format_args!("{FREE_HEAP0OR2_RVA:#x}"),
        "recomp_mem: live Heap 0/2 alloc/free hooks armed (LARP_RECOMP_READBACK={mode})"
    );
    true
}

#[cfg(test)]
mod recomp_mem_tests {
    use super::*;

    #[test]
    fn effective_size_align_matches_retail_alloc_logic() {
        // cpu_access bit 0 == 0 (GPU-only=0 or CPU-read=2): untouched.
        assert_eq!(effective_size_align(0, 100, 16), (100, 16));
        assert_eq!(effective_size_align(2, 100, 16), (100, 16));
        // cpu_access bit 0 == 1 (CPU-write=1 or CPU-RW=3): 128-byte size round-up, min align 128.
        assert_eq!(effective_size_align(1, 1, 16), (128, 128));
        assert_eq!(effective_size_align(3, 128, 64), (128, 128));
        assert_eq!(effective_size_align(1, 129, 0x80), (256, 0x80));
        assert_eq!(effective_size_align(3, 256, 0x100), (256, 0x100));
    }

    #[test]
    fn verify_recomp_mem_bytes_fails_closed_on_any_mismatch_or_truncation() {
        let img = ALLOC_HEAP0OR2_RVA + ALLOC_HEAP0OR2_FULL.len() + 64;
        let ok = verify_recomp_mem_bytes(img, |rva, len| match rva {
            ALLOC_HEAP0OR2_RVA => Some(ALLOC_HEAP0OR2_FULL[..len].to_vec()),
            FREE_HEAP0OR2_RVA => Some(FREE_HEAP0OR2_FULL[..len].to_vec()),
            _ => None,
        });
        assert!(ok.is_ok());

        // Single bit flip in alloc body fails closed.
        let mut bad_alloc = ALLOC_HEAP0OR2_FULL;
        bad_alloc[45] ^= 1;
        assert!(verify_recomp_mem_bytes(img, |rva, len| match rva {
            ALLOC_HEAP0OR2_RVA => Some(bad_alloc[..len].to_vec()),
            FREE_HEAP0OR2_RVA => Some(FREE_HEAP0OR2_FULL[..len].to_vec()),
            _ => None,
        }).is_err());

        // Single bit flip in free body fails closed.
        let mut bad_free = FREE_HEAP0OR2_FULL;
        bad_free[14] ^= 1;
        assert!(verify_recomp_mem_bytes(img, |rva, len| match rva {
            ALLOC_HEAP0OR2_RVA => Some(ALLOC_HEAP0OR2_FULL[..len].to_vec()),
            FREE_HEAP0OR2_RVA => Some(bad_free[..len].to_vec()),
            _ => None,
        }).is_err());

        // Truncated image fails closed.
        assert!(verify_recomp_mem_bytes(ALLOC_HEAP0OR2_RVA + 10, |_, _| Some(vec![0; 61])).is_err());
    }
}
