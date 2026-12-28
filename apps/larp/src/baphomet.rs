//! Baphomet Patch (`FN2-GFX.1` / `NS3-3.1`, adapted from `09-darner` `9fb71388`, GPL-3.0-or-later).
//!
//! Resolves the retail `1.0.2.1` `SymbolId::BAPHOMET_PROGRESS` (`LabelWord`) entry
//! point exclusively via `larp_titledb::TitleDb::retail_1_0_2_1()` (zero raw hex
//! RVAs or hardcoded prologues) and installs a `.pdata`-safe
//! [`larp_loader::AtomicRelayHook`] relay behind a tiny pure-GPR / zero-XMM/YMM
//! pre-call thunk:
//! - Fast path (Win32 `TlsAlloc()` slot `< 64`, self-checked against `gs:[0x1480 + slot*8]`):
//!   19-byte leaf thunk (`mov qword ptr gs:[0x1480 + slot*8], 1; jmp [rip+orig]`).
//!   Zero GPR clobbers, zero `rflags` clobbers, zero stack traffic, zero XMM/YMM touches,
//!   zero `call`, zero AVX-SSE transition penalty.
//! - Fallback path (`TlsAlloc()` slot `>= 64` or unavailable, self-checked against
//!   `gs:[0x48] == GetCurrentThreadId()`): 44-byte pure-GPR thunk writing the current
//!   thread ID into `direct_recorder`'s 8192-entry static `AtomicU32` table.
//!   Zero `call`, zero XMM/YMM touches, zero `vmovups`.
//!
//! `SymbolId::BAPHOMET_ROTATE` (`ListSplits`) was removed in Round 2: it only fed
//! the planner-only `C_RG_DIRECT_SUMMARIES_FED` counter while running a 325-byte
//! `ymm0..15` `vmovups` thunk with no `vzeroupper` (~123-160 calls/frame).
//!
//! Controlled by kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::ffi::c_void;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use larp_loader::larp_titledb::HookMode;
use larp_loader::larp_titledb::{SymbolEntry, SymbolId, TitleDb};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
    RtlAddFunctionTable,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, TLS_OUT_OF_INDEXES, TlsAlloc, TlsFree, TlsGetValue,
    TlsSetValue,
};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe extern "system" {
    fn RtlDeleteFunctionTable(function_table: *mut c_void) -> u8;
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TEB_TLS_SLOTS_OFFSET: usize = 0x1480;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TEB_DIRECT_TLS_LIMIT: u32 = 64;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPH_TID_TABLE_LEN: usize = 8192;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPH_TID_HASH_MUL: u32 = 0x9E37_79B1;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPH_TID_HASH_SHIFT: u8 = 19; // 32 - 13 = 19 -> 0..8191

/// `13` (`mov qword ptr gs:[0x1480 + slot*8], 1`) + `6` (`jmp [rip+orig]`) = `19` bytes.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TLS_SLOT_THUNK_SIZE: usize = 19;
/// `5` prologue + `8` read `gs:[0x48]` + `6` `imul` + `3` `shr` + `7` load table ptr +
/// `4` store `[r10+rcx*4]` + `5` epilogue + `6` `jmp [rip+orig]` = `44` bytes.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TID_TABLE_THUNK_SIZE: usize = 44;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SLAB_PAGE_SIZE: usize = 0x1000;

/// Pure-leaf unwind info (0 prolog, 0 unwind codes).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const LEAF_UNWIND_INFO: [u8; 4] = [0x01, 0x00, 0x00, 0x00];

/// Exact Windows x64 `UNWIND_INFO` for the 44-byte TID-table thunk prologue:
/// `pushfq` (end=1), `push rax` (end=2), `push rcx` (end=3), `push r10` (end=5).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TID_TABLE_UNWIND_INFO: [u8; 12] = [
    0x01, 5, 4, 0x00,
    5, 0xA0, // UWOP_PUSH_NONVOL(r10=10) at offset 5
    3, 0x10, // UWOP_PUSH_NONVOL(rcx=1) at offset 3
    2, 0x00, // UWOP_PUSH_NONVOL(rax=0) at offset 2
    1, 0x02, // UWOP_ALLOC_SMALL(8 bytes for pushfq) at offset 1
];

static INSTALLED: AtomicBool = AtomicBool::new(false);
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
static INSTALLED_RELAY: OnceLock<(larp_loader::AtomicRelayHook, BaphometThunkSlab)> =
    OnceLock::new();

#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
unsafe extern "C" {
    fn larp_baphomet_set_tls_slot(slot: u32);
    fn larp_baphomet_label_tid_table(len_out: *mut usize) -> *const std::sync::atomic::AtomicU32;
}

#[inline]
pub fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no")
    )
}

#[inline]
pub fn env_enabled() -> bool {
    parse_enabled(std::env::var("LARP_BAPHOMET_COALESCE").ok().as_deref())
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline]
unsafe fn read_gs_u64(off: usize) -> u64 {
    let val: u64;
    // SAFETY: caller passes a verified Windows x64 TEB field offset.
    unsafe {
        std::arch::asm!(
            "mov {out}, gs:[{off}]",
            off = in(reg) off,
            out = out(reg) val,
            options(nostack, readonly, preserves_flags),
        );
    }
    val
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline]
unsafe fn read_gs_u32(off: usize) -> u32 {
    let val: u32;
    // SAFETY: caller passes a verified Windows x64 TEB field offset.
    unsafe {
        std::arch::asm!(
            "mov {out:e}, gs:[{off}]",
            off = in(reg) off,
            out = out(reg) val,
            options(nostack, readonly, preserves_flags),
        );
    }
    val
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline]
fn verify_teb_tls_slot(slot: u32) -> bool {
    if slot >= TEB_DIRECT_TLS_LIMIT {
        return false;
    }
    const SENTINEL: usize = 0x5A17_C0DE_BEEF_F00D;
    let off = TEB_TLS_SLOTS_OFFSET + (slot as usize) * 8;
    // SAFETY: `slot` is an exclusively owned Win32 `TlsAlloc()` slot `< 64`.
    unsafe {
        if TlsSetValue(slot, SENTINEL as *mut c_void) == 0 {
            return false;
        }
        let via_api = TlsGetValue(slot) as usize;
        let via_gs = read_gs_u64(off) as usize;
        let _ = TlsSetValue(slot, std::ptr::null_mut());
        via_api == SENTINEL && via_gs == SENTINEL
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline]
fn verify_teb_tid_offset() -> bool {
    // SAFETY: plain TEB `ClientId.UniqueThread` (`gs:[0x48]`) self-check vs `GetCurrentThreadId`.
    unsafe {
        let tid = GetCurrentThreadId();
        tid != 0 && read_gs_u32(0x48) == tid
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn write_rip_rel(
    out: &mut [u8],
    mut at: usize,
    thunk_ip: u64,
    opcode: &[u8],
    target: u64,
) -> Result<usize, String> {
    out[at..at + opcode.len()].copy_from_slice(opcode);
    at += opcode.len();
    let next_ip = thunk_ip + (at + 4) as u64;
    let disp = i32::try_from(target as i128 - next_ip as i128).map_err(|_| {
        format!("baphomet: RIP-relative target {target:#x} out of range from {next_ip:#x}")
    })?;
    out[at..at + 4].copy_from_slice(&disp.to_le_bytes());
    Ok(at + 4)
}

/// Emits the 19-byte zero-GPR, zero-flag, zero-stack, zero-XMM/YMM `TEB.TlsSlots`
/// thunk: `mov qword ptr gs:[0x1480 + slot*8], 1; jmp qword ptr [rip + orig_slot]`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn emit_tls_slot_thunk(
    thunk_ip: u64,
    tls_slot: u32,
    orig_slot: u64,
) -> Result<[u8; TLS_SLOT_THUNK_SIZE], String> {
    if tls_slot >= TEB_DIRECT_TLS_LIMIT {
        return Err(format!("baphomet: tls_slot {tls_slot} outside TEB.TlsSlots[0..64]"));
    }
    let disp = (TEB_TLS_SLOTS_OFFSET + (tls_slot as usize) * 8) as u32;
    let disp_bytes = disp.to_le_bytes();
    let mut out = [0xCCu8; TLS_SLOT_THUNK_SIZE];
    let mov = [
        0x65, 0x48, 0xC7, 0x04, 0x25, // mov qword ptr gs:[disp32], imm32
        disp_bytes[0], disp_bytes[1], disp_bytes[2], disp_bytes[3],
        0x01, 0x00, 0x00, 0x00, // imm32 = 1
    ];
    out[..mov.len()].copy_from_slice(&mov);
    let at = write_rip_rel(&mut out, mov.len(), thunk_ip, &[0xFF, 0x25], orig_slot)?;
    debug_assert_eq!(at, TLS_SLOT_THUNK_SIZE);
    Ok(out)
}

/// Emits the 44-byte pure-GPR fallback thunk (zero `call`, zero XMM/YMM, zero `vmovups`):
/// saves `rflags, rax, rcx, r10`, writes `gs:[0x48]` (`tid`) into
/// `table[(tid.wrapping_mul(0x9E37_79B1) >> 19) & 8191]`, restores, and tail-jumps.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn emit_tid_table_thunk(
    thunk_ip: u64,
    table_ptr_slot: u64,
    orig_slot: u64,
) -> Result<[u8; TID_TABLE_THUNK_SIZE], String> {
    let mul = BAPH_TID_HASH_MUL.to_le_bytes();
    let mut out = [0xCCu8; TID_TABLE_THUNK_SIZE];
    let mut at = 0usize;
    let head: [u8; 22] = [
        0x9C, // pushfq (end=1)
        0x50, // push rax (end=2)
        0x51, // push rcx (end=3)
        0x41, 0x52, // push r10 (end=5)
        0x65, 0x8B, 0x04, 0x25, 0x48, 0x00, 0x00, 0x00, // mov eax, dword ptr gs:[0x48]
        0x69, 0xC8, mul[0], mul[1], mul[2], mul[3], // imul ecx, eax, 0x9E3779B1
        0xC1, 0xE9, BAPH_TID_HASH_SHIFT, // shr ecx, 19
    ];
    out[at..at + head.len()].copy_from_slice(&head);
    at += head.len();
    at = write_rip_rel(&mut out, at, thunk_ip, &[0x4C, 0x8B, 0x15], table_ptr_slot)?; // mov r10, [rip+tbl]
    let tail_store_and_pop: [u8; 9] = [
        0x41, 0x89, 0x04, 0x8A, // mov dword ptr [r10 + rcx*4], eax
        0x41, 0x5A, // pop r10
        0x59, // pop rcx
        0x58, // pop rax
        0x9D, // popfq
    ];
    out[at..at + tail_store_and_pop.len()].copy_from_slice(&tail_store_and_pop);
    at += tail_store_and_pop.len();
    at = write_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x25], orig_slot)?; // jmp [rip+orig]
    debug_assert_eq!(at, TID_TABLE_THUNK_SIZE);
    Ok(out)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
enum ThunkBackend {
    TlsSlot(u32),
    TidTable(usize),
}

/// W^X 2-page slab (`PAGE_EXECUTE_READ` code + `PAGE_READWRITE` data) holding
/// the single `BAPHOMET_PROGRESS` pre-call thunk with a registered `.pdata` entry.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
struct BaphometThunkSlab {
    base: usize,
    table_ptr: usize,
    thunk: usize,
    orig_slot: usize,
    tls_slot: Option<u32>,
    free_tls_on_drop: bool,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
// SAFETY: slab memory is exclusively owned until Drop; mutable trampoline
// target lives in an atomic slot inside the writable data page.
unsafe impl Send for BaphometThunkSlab {}
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe impl Sync for BaphometThunkSlab {}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl BaphometThunkSlab {
    fn new(backend: ThunkBackend) -> Result<Self, String> {
        let (tls_slot, free_tls_on_drop) = match backend {
            ThunkBackend::TlsSlot(s) => (Some(s), true),
            ThunkBackend::TidTable(_) => (None, false),
        };
        // SAFETY: reserves two adjacent pages (`[code | data]`) owned exclusively by `Self`.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SLAB_PAGE_SIZE * 2,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        if base == 0 {
            if let Some(slot) = tls_slot {
                // SAFETY: freeing un-registered slot on allocation failure.
                unsafe { let _ = TlsFree(slot); }
            }
            return Err("baphomet: VirtualAlloc for .pdata thunk slab failed".to_owned());
        }
        let cleanup = |base: usize, table: usize, free_slot: Option<u32>| unsafe {
            if table != 0 {
                let _ = RtlDeleteFunctionTable(table as *mut c_void);
            }
            let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
            if let Some(slot) = free_slot {
                let _ = TlsFree(slot);
            }
        };

        let data_base = base + SLAB_PAGE_SIZE;
        let unwind_addr = data_base;
        let (unwind_bytes, thunk_len): (&[u8], usize) = match backend {
            ThunkBackend::TlsSlot(_) => (&LEAF_UNWIND_INFO, TLS_SLOT_THUNK_SIZE),
            ThunkBackend::TidTable(_) => (&TID_TABLE_UNWIND_INFO, TID_TABLE_THUNK_SIZE),
        };
        let table_addr = unwind_addr + unwind_bytes.len(); // 4-byte aligned (`4` or `12`)
        let orig_slot = (table_addr + std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>() + 7) & !7;
        let table_ptr_slot = orig_slot + 8;

        // SAFETY: `base..base + 2*SLAB_PAGE_SIZE` is freshly committed `PAGE_READWRITE`.
        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0xCC, SLAB_PAGE_SIZE);
            std::ptr::copy_nonoverlapping(unwind_bytes.as_ptr(), unwind_addr as *mut u8, unwind_bytes.len());
            (orig_slot as *mut AtomicUsize).write(AtomicUsize::new(0));
            if let ThunkBackend::TidTable(tbl) = backend {
                (table_ptr_slot as *mut usize).write(tbl);
            }
        }

        let code_res: Result<Vec<u8>, String> = match backend {
            ThunkBackend::TlsSlot(slot) => {
                emit_tls_slot_thunk(base as u64, slot, orig_slot as u64).map(|b| b.to_vec())
            }
            ThunkBackend::TidTable(_) => {
                emit_tid_table_thunk(base as u64, table_ptr_slot as u64, orig_slot as u64)
                    .map(|b| b.to_vec())
            }
        };
        let code = match code_res {
            Ok(c) => c,
            Err(e) => {
                cleanup(base, 0, tls_slot);
                return Err(e);
            }
        };
        debug_assert_eq!(code.len(), thunk_len);
        // SAFETY: non-overlapping destination inside freshly committed code page.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), base as *mut u8, code.len());
        }

        let entry = IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: 0,
            EndAddress: thunk_len as u32,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                UnwindInfoAddress: (unwind_addr - base) as u32,
            },
        };

        let mut old = 0u32;
        // SAFETY: seal code page W^X (`PAGE_EXECUTE_READ`), flush icache, register `.pdata`.
        unsafe {
            if VirtualProtect(
                base as *const c_void,
                SLAB_PAGE_SIZE,
                PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                cleanup(base, 0, tls_slot);
                return Err("baphomet: VirtualProtect(PAGE_EXECUTE_READ) failed".to_owned());
            }
            FlushInstructionCache(GetCurrentProcess(), base as *const c_void, SLAB_PAGE_SIZE);
            let tbl = table_addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            tbl.write(entry);
            if !RtlAddFunctionTable(tbl, 1, base as u64) {
                cleanup(base, 0, tls_slot);
                return Err("baphomet: RtlAddFunctionTable failed".to_owned());
            }
        }

        Ok(Self {
            base,
            table_ptr: table_addr,
            thunk: base,
            orig_slot,
            tls_slot,
            free_tls_on_drop,
        })
    }

    #[inline]
    fn thunk_addr(&self) -> usize {
        self.thunk
    }

    #[inline]
    fn orig_slot(&self) -> &AtomicUsize {
        // SAFETY: `orig_slot` is an 8-byte-aligned `AtomicUsize` living inside
        // the owned data page for the lifetime of `&self`.
        unsafe { &*(self.orig_slot as *const AtomicUsize) }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl Drop for BaphometThunkSlab {
    fn drop(&mut self) {
        // SAFETY: matches `RtlAddFunctionTable` and `VirtualAlloc` in `Self::new`.
        unsafe {
            let _ = RtlDeleteFunctionTable(self.table_ptr as *mut c_void);
            let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
            if self.free_tls_on_drop
                && let Some(slot) = self.tls_slot
            {
                let _ = TlsFree(slot);
            }
        }
    }
}

fn resolve_progress_spec(db: &TitleDb) -> Option<&'static SymbolEntry> {
    let progress = db.get(SymbolId::BAPHOMET_PROGRESS)?;
    progress.has_verified_prologue().then_some(progress)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn pe_image_size(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is the mapped title PE image header verified before title threads start.
    unsafe {
        let dos = base as *const u8;
        if dos.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = dos.add(0x3C).cast::<u32>().read_unaligned() as usize;
        if e_lfanew == 0 || e_lfanew > 0x1000 {
            return None;
        }
        let nt = dos.add(e_lfanew);
        if nt.cast::<u32>().read_unaligned() != 0x0000_4550 {
            return None;
        }
        let size = nt.add(0x50).cast::<u32>().read_unaligned() as usize;
        (size > 0x1000).then_some(size)
    }
}

/// Installs the `BAPHOMET_PROGRESS` Patch (`SymbolId::BAPHOMET_PROGRESS`) via
/// `larp-titledb` verification and a `.pdata`-registered `AtomicRelayHook` relay
/// behind a pure-GPR / zero-XMM/YMM pre-call thunk before title threads start.
/// Safe no-op on non-retail builds or when `LARP_BAPHOMET_COALESCE=0`.
pub fn install(blake3_hex: &str, base: usize) {
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = (blake3_hex, base);
        return;
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if !env_enabled() {
            tracing::info!("baphomet: disabled (LARP_BAPHOMET_COALESCE=0)");
            return;
        }
        let db = TitleDb::retail_1_0_2_1();
        if !db.build().matches_hex(blake3_hex) {
            tracing::debug!("baphomet: skipping non-retail build");
            return;
        }
        let Some(image_size) = pe_image_size(base) else {
            tracing::warn!("baphomet: could not read mapped PE SizeOfImage; skipping relay");
            return;
        };
        let Some(progress) = resolve_progress_spec(db) else {
            tracing::warn!("baphomet: TitleDb BAPHOMET_PROGRESS missing or unverified; skipping relay");
            return;
        };
        let end = (progress.rva as usize).saturating_add(progress.mask_byte_len());
        if end > image_size {
            tracing::warn!(
                symbol = progress.name,
                rva = format_args!("{:#x}", progress.rva),
                image_size,
                "baphomet: symbol outside mapped image"
            );
            return;
        }
        // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads run.
        if let Err(err) = unsafe { db.verify_prologue(base, progress) } {
            tracing::warn!(symbol = progress.name, %err, "baphomet: prologue mismatch");
            return;
        }
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return;
        }

        // Prefer 19-byte zero-GPR/zero-flag/zero-stack `TEB.TlsSlots[0..64]` fast path;
        // fall back cleanly to 44-byte pure-GPR `TID`-table thunk if `slot >= 64`.
        let backend = {
            // SAFETY: Win32 `TlsAlloc` query before title threads start.
            let slot = unsafe { TlsAlloc() };
            if slot != TLS_OUT_OF_INDEXES && verify_teb_tls_slot(slot) {
                ThunkBackend::TlsSlot(slot)
            } else {
                if slot != TLS_OUT_OF_INDEXES {
                    // SAFETY: freeing unusable slot (`>= 64` or failed TEB self-check).
                    unsafe { let _ = TlsFree(slot); }
                }
                if !verify_teb_tid_offset() {
                    INSTALLED.store(false, Ordering::Release);
                    tracing::warn!("baphomet: TEB `gs:[0x48]` self-check failed; skipping relay");
                    return;
                }
                #[cfg(not(test))]
                let (tbl_ptr, tbl_len) = {
                    let mut len = 0usize;
                    // SAFETY: exported `#[unsafe(no_mangle)]` static-BSS getter in `larp-gpu`.
                    let ptr = unsafe { larp_baphomet_label_tid_table(&mut len) };
                    (ptr as usize, len)
                };
                #[cfg(test)]
                let (tbl_ptr, tbl_len) = (0usize, 0usize);
                if tbl_ptr == 0 || tbl_len != BAPH_TID_TABLE_LEN {
                    INSTALLED.store(false, Ordering::Release);
                    tracing::warn!("baphomet: TID table unavailable or mismatched; skipping relay");
                    return;
                }
                ThunkBackend::TidTable(tbl_ptr)
            }
        };
        let mode_label = match backend {
            ThunkBackend::TlsSlot(_) => "teb-tls-19B",
            ThunkBackend::TidTable(_) => "gpr-tid-44B",
        };
        #[cfg_attr(test, allow(unused_mut))]
        let mut thunk_slab = match BaphometThunkSlab::new(backend) {
            Ok(slab) => slab,
            Err(why) => {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!("{why}; skipping relay");
                return;
            }
        };
        let Ok(zone) = larp_loader::RelayZone::create_near(base, image_size, 0x1_0000, 0x4000) else {
            INSTALLED.store(false, Ordering::Release);
            tracing::warn!("baphomet: failed to reserve .pdata RelayZone near title image");
            return;
        };
        let Some(target) = base.checked_add(progress.rva as usize) else {
            INSTALLED.store(false, Ordering::Release);
            tracing::warn!("baphomet: address overflow for {}", progress.name);
            return;
        };
        // Install in `HookMode::Off` first so `orig_slot` always holds the
        // `.pdata`-registered trampoline before switching live to `HookMode::Replace`.
        // SAFETY: exact retail 1.0.2.1 prologue verified via `TitleDb::verify_prologue`.
        let relay = match unsafe { zone.install(target, 0, thunk_slab.thunk_addr(), HookMode::Off) } {
            Ok(r) => r,
            Err(err) => {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!(
                    symbol = progress.name,
                    rva = format_args!("{:#x}", progress.rva),
                    %err,
                    "baphomet: .pdata relay failed"
                );
                return;
            }
        };
        thunk_slab.orig_slot().store(relay.original(), Ordering::Release);
        let registered_tls = thunk_slab.tls_slot;
        #[cfg(not(test))]
        if let Some(slot) = registered_tls {
            // Register TLS slot BEFORE activating the relay so zero calls are missed.
            // SAFETY: `slot` is an exclusively owned Win32 TLS slot verified `< 64`.
            unsafe { larp_baphomet_set_tls_slot(slot) };
            thunk_slab.free_tls_on_drop = false;
        }
        let _ = relay.set_mode(HookMode::Replace);
        let _ = zone.seal();
        let progress_rva = progress.rva;
        let _ = INSTALLED_RELAY.set((relay, thunk_slab));
        tracing::info!(
            mode = mode_label,
            tls_slot = ?registered_tls,
            progress_rva = format_args!("{progress_rva:#x}"),
            "baphomet: installed BAPHOMET_PROGRESS-only zero-XMM relay (BAPHOMET_ROTATE deleted)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_enabled_defaults_on_and_respects_kill_switch() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));
    }

    #[test]
    fn resolves_progress_only_titledb_entry() {
        let db = TitleDb::retail_1_0_2_1();
        let entry = resolve_progress_spec(db)
            .expect("BAPHOMET_PROGRESS registered with verified prologue");
        assert_eq!(entry.id, SymbolId::BAPHOMET_PROGRESS);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn pdata_tls_slot_19b_thunk_decodes_zero_xmm_unwinds_and_sets_slot() {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        extern "system" fn test_target(a: u64, b: u64, c: u64, d: u64) -> u64 {
            a.wrapping_mul(3).wrapping_add(b).wrapping_add(c << 4).wrapping_add(d)
        }

        let slot = unsafe { TlsAlloc() };
        if slot == TLS_OUT_OF_INDEXES || !verify_teb_tls_slot(slot) {
            if slot != TLS_OUT_OF_INDEXES {
                unsafe { let _ = TlsFree(slot); }
            }
            return;
        }
        let slab = BaphometThunkSlab::new(ThunkBackend::TlsSlot(slot))
            .expect("create 19-byte TLS-slot thunk slab");

        let code = unsafe {
            std::slice::from_raw_parts(slab.thunk_addr() as *const u8, TLS_SLOT_THUNK_SIZE)
        };
        let mut decoder = iced_x86::Decoder::with_ip(
            64,
            code,
            slab.thunk_addr() as u64,
            iced_x86::DecoderOptions::NONE,
        );
        let mut mnemonics = Vec::new();
        while decoder.can_decode() {
            let insn = decoder.decode();
            assert!(!insn.is_invalid(), "invalid instruction at {:#x}", insn.ip());
            mnemonics.push(insn.mnemonic());
        }
        assert_eq!(
            mnemonics,
            vec![iced_x86::Mnemonic::Mov, iced_x86::Mnemonic::Jmp],
            "19B TLS-slot thunk must be exactly mov gs:[disp],1 + jmp [rip+orig] (zero XMM/YMM/call)"
        );

        let mut img_base = 0u64;
        let rf = unsafe {
            RtlLookupFunctionEntry(slab.thunk_addr() as u64, &mut img_base, std::ptr::null_mut())
        };
        assert!(!rf.is_null());
        assert_eq!(img_base, slab.base as u64);

        unsafe { let _ = TlsSetValue(slot, std::ptr::null_mut()); }
        slab.orig_slot()
            .store(test_target as *const () as usize, Ordering::Release);
        let f: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(slab.thunk_addr()) };
        assert_eq!(f(10, 20, 3, 7), test_target(10, 20, 3, 7));
        assert_eq!(unsafe { TlsGetValue(slot) as usize }, 1);
        unsafe { let _ = TlsSetValue(slot, std::ptr::null_mut()); }

        let thunk = slab.thunk_addr();
        drop(slab);
        let mut after_base = 0u64;
        assert!(unsafe {
            RtlLookupFunctionEntry(thunk as u64, &mut after_base, std::ptr::null_mut())
        }
        .is_null());
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn pdata_tid_table_44b_thunk_decodes_gpr_only_unwinds_and_writes_tid() {
        use std::sync::atomic::AtomicU32;
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        extern "system" fn test_target(a: u64, b: u64, c: u64, d: u64) -> u64 {
            a.wrapping_mul(5).wrapping_add(b).wrapping_add(c << 3).wrapping_add(d)
        }

        assert!(verify_teb_tid_offset());
        let table: Box<[AtomicU32]> = (0..BAPH_TID_TABLE_LEN)
            .map(|_| AtomicU32::new(0))
            .collect();
        let slab = BaphometThunkSlab::new(ThunkBackend::TidTable(table.as_ptr() as usize))
            .expect("create 44-byte GPR TID-table thunk slab");

        let code = unsafe {
            std::slice::from_raw_parts(slab.thunk_addr() as *const u8, TID_TABLE_THUNK_SIZE)
        };
        let mut decoder = iced_x86::Decoder::with_ip(
            64,
            code,
            slab.thunk_addr() as u64,
            iced_x86::DecoderOptions::NONE,
        );
        let mut mnemonics = Vec::new();
        while decoder.can_decode() {
            let insn = decoder.decode();
            assert!(!insn.is_invalid(), "invalid instruction at {:#x}", insn.ip());
            mnemonics.push(insn.mnemonic());
        }
        use iced_x86::Mnemonic;
        assert_eq!(
            mnemonics,
            vec![
                Mnemonic::Pushfq,
                Mnemonic::Push,
                Mnemonic::Push,
                Mnemonic::Push,
                Mnemonic::Mov,
                Mnemonic::Imul,
                Mnemonic::Shr,
                Mnemonic::Mov,
                Mnemonic::Mov,
                Mnemonic::Pop,
                Mnemonic::Pop,
                Mnemonic::Pop,
                Mnemonic::Popfq,
                Mnemonic::Jmp,
            ],
            "44B TID-table thunk must be pure GPR + jmp (zero XMM/YMM/vmovups/call)"
        );

        let mut img_base = 0u64;
        let rf = unsafe {
            RtlLookupFunctionEntry(slab.thunk_addr() as u64, &mut img_base, std::ptr::null_mut())
        };
        assert!(!rf.is_null());
        assert_eq!(img_base, slab.base as u64);

        slab.orig_slot()
            .store(test_target as *const () as usize, Ordering::Release);
        let f: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(slab.thunk_addr()) };
        assert_eq!(f(11, 22, 4, 9), test_target(11, 22, 4, 9));
        let tid = unsafe { GetCurrentThreadId() };
        let idx = (tid.wrapping_mul(BAPH_TID_HASH_MUL) >> BAPH_TID_HASH_SHIFT) as usize;
        assert_eq!(table[idx].load(Ordering::Acquire), tid);

        let thunk = slab.thunk_addr();
        drop(slab);
        let mut after_base = 0u64;
        assert!(unsafe {
            RtlLookupFunctionEntry(thunk as u64, &mut after_base, std::ptr::null_mut())
        }
        .is_null());
    }
}
