//! Baphomet Patch (`FN2-GFX.1` / `NS3-3.1`, adapted from `09-darner` `9fb71388`, GPL-3.0-or-later).
//!
//! Resolves both retail `1.0.2.1` RAGE command-list entry points exclusively via
//! `larp_titledb::TitleDb::retail_1_0_2_1()` (zero raw hex RVAs or hardcoded
//! prologues) and installs `.pdata`-safe [`larp_loader::AtomicRelayHook`] relays
//! behind `ymm0..ymm15`-preserving pre-call thunks:
//! - `SymbolId::BAPHOMET_ROTATE` (`ListSplits`): RAGE rotates its guest list token
//!   within the same segment strictly to sort draw packets. Marks the thread's
//!   state `loose = true` so the open `DirectSegmentedRecorder` / `PodStream`
//!   segment carries across the token rotation without closing or emitting a
//!   global barrier.
//! - `SymbolId::BAPHOMET_PROGRESS` (`LabelWord`): RAGE writes an unawaited GPU
//!   progress marker word. Classifies the marker `goes_on(false)` so it records
//!   inline as `WriteBufferImmediate` instead of splitting physical segments.
//!
//! Controlled by kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::ffi::c_void;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_loader::larp_titledb::{SymbolEntry, SymbolId, TitleDb};
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use larp_loader::larp_titledb::HookMode;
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
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe extern "system" {
    fn RtlDeleteFunctionTable(function_table: *mut c_void) -> u8;
}

const WHICH_LIST_SPLITS: u32 = 2;
const WHICH_LABEL_WORD: u32 = 4;

static INSTALLED: AtomicBool = AtomicBool::new(false);
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
static INSTALLED_RELAYS: OnceLock<(Vec<larp_loader::AtomicRelayHook>, BaphometThunkSlab)> =
    OnceLock::new();

#[cfg(not(test))]
unsafe extern "C" {
    fn larp_baphomet_set_loose_split(loose: bool);
    fn larp_baphomet_mark_unawaited_label_word();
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

#[inline]
fn dispatch_before(which: u32, set_loose: impl FnOnce(bool), mark_label: impl FnOnce()) {
    match which {
        WHICH_LIST_SPLITS => set_loose(true),
        WHICH_LABEL_WORD => mark_label(),
        _ => {}
    }
}

#[cfg(not(test))]
extern "system" fn before(which: u32) {
    dispatch_before(
        which,
        // SAFETY: exported `#[unsafe(no_mangle)]` pure-TLS/atomic entry in `larp-gpu::host::direct_recorder`.
        |loose| unsafe { larp_baphomet_set_loose_split(loose) },
        || unsafe { larp_baphomet_mark_unawaited_label_word() },
    );
}

#[cfg(test)]
extern "system" fn before(_which: u32) {}

/// 19-byte prologue: saves RFLAGS + volatile GPRs and allocates 552 bytes
/// (`0x20` Win64 shadow space + `16 * 32` B `ymm0..ymm15` + 8 B alignment pad),
/// maintaining `rsp % 16 == 0` for the call to `before(which)`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPHOMET_PROLOGUE: [u8; 19] = [
    0x9C, // pushfq (end=1)
    0x50, // push rax (end=2)
    0x51, // push rcx (end=3)
    0x52, // push rdx (end=4)
    0x41, 0x50, // push r8 (end=6)
    0x41, 0x51, // push r9 (end=8)
    0x41, 0x52, // push r10 (end=10)
    0x41, 0x53, // push r11 (end=12)
    0x48, 0x81, 0xEC, 0x28, 0x02, 0x00, 0x00, // sub rsp, 552 (0x228, end=19)
];

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPHOMET_EPILOGUE: [u8; 19] = [
    0x48, 0x81, 0xC4, 0x28, 0x02, 0x00, 0x00, // add rsp, 552
    0x41, 0x5B, // pop r11
    0x41, 0x5A, // pop r10
    0x41, 0x59, // pop r9
    0x41, 0x58, // pop r8
    0x5A, // pop rdx
    0x59, // pop rcx
    0x58, // pop rax
    0x9D, // popfq
];

/// Exact Windows x64 `UNWIND_INFO` for [`BAPHOMET_PROLOGUE`]:
/// version 1, prolog 19 bytes, 10 unwind-code slots (`4 + 10*2 = 24` bytes).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPHOMET_UNWIND_INFO: [u8; 24] = [
    0x01, 19, 10, 0x00,
    19, 0x01, 0x45, 0x00, // UWOP_ALLOC_LARGE(OpInfo=0 -> 0x45 * 8 = 552)
    12, 0x02, // push r11
    10, 0x02, // push r10
    8, 0x02, // push r9
    6, 0x02, // push r8
    4, 0x02, // push rdx
    3, 0x02, // push rcx
    2, 0x02, // push rax
    1, 0x02, // pushfq
];

/// `19` prologue + `135` save ymm0..15 + `5` mov ecx + `6` call [rip] +
/// `135` restore ymm0..15 + `19` epilogue + `6` jmp [rip] = `325` bytes.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPHOMET_THUNK_SIZE: usize = 325;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const BAPHOMET_THUNK_STRIDE: usize = (BAPHOMET_THUNK_SIZE + 15) & !15;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const SLAB_PAGE_SIZE: usize = 0x1000;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn emit_vmovups_ymm_rsp(out: &mut [u8], mut at: usize, opcode: u8) -> usize {
    for i in 0..16u32 {
        let off = 32 + i * 32;
        let vex1 = if i < 8 { 0xFC } else { 0x7C };
        let reg = (i as u8) & 7;
        if off < 128 {
            let insn = [0xC5, vex1, opcode, 0x44 | (reg << 3), 0x24, off as u8];
            out[at..at + insn.len()].copy_from_slice(&insn);
            at += insn.len();
        } else {
            let disp = off.to_le_bytes();
            let insn = [
                0xC5,
                vex1,
                opcode,
                0x84 | (reg << 3),
                0x24,
                disp[0],
                disp[1],
                disp[2],
                disp[3],
            ];
            out[at..at + insn.len()].copy_from_slice(&insn);
            at += insn.len();
        }
    }
    at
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
    let disp = i32::try_from(target as i128 - next_ip as i128)
        .map_err(|_| format!("baphomet: RIP-relative target {target:#x} out of range from {next_ip:#x}"))?;
    out[at..at + 4].copy_from_slice(&disp.to_le_bytes());
    Ok(at + 4)
}

/// Emits a `.pdata`-compatible x64 pre-call thunk preserving `rflags`,
/// `rax, rcx, rdx, r8..r11`, and `ymm0..ymm15` across `before(which)` before
/// tail-jumping to `*orig_slot`.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn emit_baphomet_thunk(
    thunk_ip: u64,
    which: u32,
    before_slot: u64,
    orig_slot: u64,
) -> Result<[u8; BAPHOMET_THUNK_SIZE], String> {
    let mut out = [0xCCu8; BAPHOMET_THUNK_SIZE];
    let mut at = 0usize;
    out[at..at + BAPHOMET_PROLOGUE.len()].copy_from_slice(&BAPHOMET_PROLOGUE);
    at += BAPHOMET_PROLOGUE.len();
    at = emit_vmovups_ymm_rsp(&mut out, at, 0x11); // vmovups [rsp + off], ymmN
    out[at] = 0xB9; // mov ecx, imm32
    out[at + 1..at + 5].copy_from_slice(&which.to_le_bytes());
    at += 5;
    at = write_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x15], before_slot)?; // call [rip+before]
    at = emit_vmovups_ymm_rsp(&mut out, at, 0x10); // vmovups ymmN, [rsp + off]
    out[at..at + BAPHOMET_EPILOGUE.len()].copy_from_slice(&BAPHOMET_EPILOGUE);
    at += BAPHOMET_EPILOGUE.len();
    at = write_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x25], orig_slot)?; // jmp [rip+orig]
    debug_assert_eq!(at, BAPHOMET_THUNK_SIZE);
    Ok(out)
}

/// W^X 2-page slab (`PAGE_EXECUTE_READ` code + `PAGE_READWRITE` data) holding
/// both Baphomet pre-call thunks with Windows x64 `.pdata` unwind entries
/// registered via `RtlAddFunctionTable` (removed on `Drop`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
struct BaphometThunkSlab {
    base: usize,
    table_ptr: usize,
    thunks: [usize; 2],
    orig_slots: [usize; 2],
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
// SAFETY: slab memory is exclusively owned until Drop; mutable trampoline
// targets live in atomic slots inside the writable data page.
unsafe impl Send for BaphometThunkSlab {}
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe impl Sync for BaphometThunkSlab {}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl BaphometThunkSlab {
    fn new(before_fn: usize) -> Result<Self, String> {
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
            return Err("baphomet: VirtualAlloc for .pdata thunk slab failed".to_owned());
        }
        let cleanup = |base: usize, table: usize| unsafe {
            if table != 0 {
                let _ = RtlDeleteFunctionTable(table as *mut c_void);
            }
            let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        };

        let data_base = base + SLAB_PAGE_SIZE;
        let unwind_addr = data_base;
        let table_addr = unwind_addr + BAPHOMET_UNWIND_INFO.len(); // +0x18 (8-byte aligned)
        let before_slot = table_addr + 2 * std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>();
        let orig_slots = [before_slot + 8, before_slot + 16];
        let thunks = [base, base + BAPHOMET_THUNK_STRIDE];
        let whiches = [WHICH_LIST_SPLITS, WHICH_LABEL_WORD];

        // SAFETY: `base..base + 2*SLAB_PAGE_SIZE` is freshly committed `PAGE_READWRITE`.
        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0xCC, SLAB_PAGE_SIZE);
            std::ptr::copy_nonoverlapping(
                BAPHOMET_UNWIND_INFO.as_ptr(),
                unwind_addr as *mut u8,
                BAPHOMET_UNWIND_INFO.len(),
            );
            (before_slot as *mut usize).write(before_fn);
            for &slot in &orig_slots {
                (slot as *mut AtomicUsize).write(AtomicUsize::new(0));
            }
        }

        for i in 0..2 {
            let code = match emit_baphomet_thunk(
                thunks[i] as u64,
                whiches[i],
                before_slot as u64,
                orig_slots[i] as u64,
            ) {
                Ok(c) => c,
                Err(e) => {
                    cleanup(base, 0);
                    return Err(e);
                }
            };
            // SAFETY: non-overlapping slices within the code page.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), thunks[i] as *mut u8, code.len());
            }
        }

        let unwind_rva = (unwind_addr - base) as u32;
        let entries = [
            IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (thunks[0] - base) as u32,
                EndAddress: (thunks[0] + BAPHOMET_THUNK_SIZE - base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: unwind_rva,
                },
            },
            IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (thunks[1] - base) as u32,
                EndAddress: (thunks[1] + BAPHOMET_THUNK_SIZE - base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: unwind_rva,
                },
            },
        ];

        // Seal code page to W^X (`PAGE_EXECUTE_READ`), flush icache, then register `.pdata`.
        let mut old = 0u32;
        // SAFETY: owned code page & data page inside `base`.
        unsafe {
            if VirtualProtect(
                base as *const c_void,
                SLAB_PAGE_SIZE,
                PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                cleanup(base, 0);
                return Err("baphomet: VirtualProtect(PAGE_EXECUTE_READ) failed".to_owned());
            }
            FlushInstructionCache(GetCurrentProcess(), base as *const c_void, SLAB_PAGE_SIZE);
            let tbl = table_addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            std::ptr::copy_nonoverlapping(entries.as_ptr(), tbl, entries.len());
            if !RtlAddFunctionTable(tbl, entries.len() as u32, base as u64) {
                cleanup(base, 0);
                return Err("baphomet: RtlAddFunctionTable failed".to_owned());
            }
        }

        Ok(Self {
            base,
            table_ptr: table_addr,
            thunks,
            orig_slots,
        })
    }

    #[inline]
    fn thunk_addr(&self, idx: usize) -> usize {
        self.thunks[idx]
    }

    #[inline]
    fn orig_slot(&self, idx: usize) -> &AtomicUsize {
        // SAFETY: `orig_slots[idx]` is an 8-byte-aligned `AtomicUsize` living
        // inside the owned data page for the lifetime of `&self`.
        unsafe { &*(self.orig_slots[idx] as *const AtomicUsize) }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl Drop for BaphometThunkSlab {
    fn drop(&mut self) {
        // SAFETY: matches `RtlAddFunctionTable` and `VirtualAlloc` in `Self::new`.
        unsafe {
            let _ = RtlDeleteFunctionTable(self.table_ptr as *mut c_void);
            let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

struct RelaySpec<'a> {
    entry: &'static SymbolEntry,
    hook: usize,
    original: &'a AtomicUsize,
}

fn resolve_specs<'a>(
    db: &TitleDb,
    rotate_hook: usize,
    progress_hook: usize,
    rotate_orig: &'a AtomicUsize,
    progress_orig: &'a AtomicUsize,
) -> Option<[RelaySpec<'a>; 2]> {
    let rotate = db.get(SymbolId::BAPHOMET_ROTATE)?;
    let progress = db.get(SymbolId::BAPHOMET_PROGRESS)?;
    if !rotate.has_verified_prologue() || !progress.has_verified_prologue() {
        return None;
    }
    Some([
        RelaySpec {
            entry: rotate,
            hook: rotate_hook,
            original: rotate_orig,
        },
        RelaySpec {
            entry: progress,
            hook: progress_hook,
            original: progress_orig,
        },
    ])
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

fn install_all_atomic<H, FInstall, FActivate, FRollback>(
    base: usize,
    specs: &[RelaySpec<'_>; 2],
    mut install_one: FInstall,
    mut activate_one: FActivate,
    mut rollback_one: FRollback,
) -> Result<Vec<H>, String>
where
    FInstall: FnMut(usize, usize, &AtomicUsize) -> Result<H, String>,
    FActivate: FnMut(&H),
    FRollback: FnMut(H),
{
    let mut placed: Vec<(H, &AtomicUsize)> = Vec::with_capacity(specs.len());
    for spec in specs {
        let target = base
            .checked_add(spec.entry.rva as usize)
            .ok_or_else(|| format!("baphomet: address overflow for {}", spec.entry.name))?;
        match install_one(target, spec.hook, spec.original) {
            Ok(handle) => placed.push((handle, spec.original)),
            Err(err) => {
                for (handle, orig_slot) in placed.into_iter().rev() {
                    rollback_one(handle);
                    orig_slot.store(0, Ordering::Release);
                }
                return Err(format!(
                    "baphomet: {} at title+{:#x} .pdata relay failed: {err}; rolled back all baphomet hooks",
                    spec.entry.name, spec.entry.rva
                ));
            }
        }
    }
    // Activate only after EVERY trampoline pointer is stored with Release ordering.
    let mut handles = Vec::with_capacity(placed.len());
    for (handle, _) in placed {
        activate_one(&handle);
        handles.push(handle);
    }
    Ok(handles)
}

/// Installs the Baphomet Patch (`SymbolId::BAPHOMET_ROTATE` & `SymbolId::BAPHOMET_PROGRESS`)
/// via `larp-titledb` verification and `.pdata`-registered `AtomicRelayHook` relays
/// before title threads start. Safe no-op on non-retail builds, non-AVX CPUs, or
/// when `LARP_BAPHOMET_COALESCE=0`.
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
        if !std::is_x86_feature_detected!("avx") {
            tracing::info!("baphomet: AVX unavailable; skipping ymm-preserving relays");
            return;
        }
        let Some(image_size) = pe_image_size(base) else {
            tracing::warn!("baphomet: could not read mapped PE SizeOfImage; skipping relays");
            return;
        };
        let thunk_slab = match BaphometThunkSlab::new(before as *const () as usize) {
            Ok(slab) => slab,
            Err(why) => {
                tracing::warn!("{why}; skipping relays");
                return;
            }
        };
        let Some(specs) = resolve_specs(
            db,
            thunk_slab.thunk_addr(0),
            thunk_slab.thunk_addr(1),
            thunk_slab.orig_slot(0),
            thunk_slab.orig_slot(1),
        ) else {
            tracing::warn!("baphomet: TitleDb entries missing or unverified; skipping relays");
            return;
        };
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return;
        }
        for spec in &specs {
            let end = (spec.entry.rva as usize).saturating_add(spec.entry.mask_byte_len());
            if end > image_size {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!(
                    symbol = spec.entry.name,
                    rva = format_args!("{:#x}", spec.entry.rva),
                    image_size,
                    "baphomet: symbol outside mapped image"
                );
                return;
            }
            // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads run.
            if let Err(err) = unsafe { db.verify_prologue(base, spec.entry) } {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!(symbol = spec.entry.name, %err, "baphomet: prologue mismatch");
                return;
            }
        }
        let Ok(zone) = larp_loader::RelayZone::create_near(base, image_size, 0x1_0000, 0x4000) else {
            INSTALLED.store(false, Ordering::Release);
            tracing::warn!("baphomet: failed to reserve .pdata RelayZone near title image");
            return;
        };
        match install_all_atomic(
            base,
            &specs,
            |target, hook, orig_slot| {
                // Install in `HookMode::Off` first so `orig_slot` always holds the
                // `.pdata`-registered trampoline before switching live to `HookMode::Replace`.
                // SAFETY: exact retail 1.0.2.1 prologues verified via `TitleDb::verify_prologue`.
                let relay = unsafe { zone.install(target, 0, hook, HookMode::Off) }
                    .map_err(|e| e.to_string())?;
                orig_slot.store(relay.original(), Ordering::Release);
                Ok(relay)
            },
            |relay| {
                let _ = relay.set_mode(HookMode::Replace);
            },
            |relay| {
                if let Err(e) = relay.uninstall() {
                    tracing::error!("baphomet: relay rollback failed: {e}");
                }
            },
        ) {
            Ok(relays) => {
                let _ = zone.seal();
                let placed = relays.len();
                let rotate_rva = specs[0].entry.rva;
                let progress_rva = specs[1].entry.rva;
                let _ = INSTALLED_RELAYS.set((relays, thunk_slab));
                tracing::info!(
                    placed,
                    rotate_rva = format_args!("{rotate_rva:#x}"),
                    progress_rva = format_args!("{progress_rva:#x}"),
                    "baphomet: installed TitleDb .pdata relays (loose=true & goes_on=false)"
                );
            }
            Err(why) => {
                INSTALLED.store(false, Ordering::Release);
                tracing::warn!("{why}");
            }
        }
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
    fn dispatch_before_routes_split_and_label_exclusively() {
        let mut loose = false;
        let mut label = 0u32;
        dispatch_before(WHICH_LIST_SPLITS, |v| loose = v, || label += 1);
        assert!(loose);
        assert_eq!(label, 0);

        loose = false;
        dispatch_before(WHICH_LABEL_WORD, |v| loose = v, || label += 1);
        assert!(!loose);
        assert_eq!(label, 1);

        dispatch_before(99, |v| loose = v, || label += 1);
        assert!(!loose);
        assert_eq!(label, 1);
    }

    #[test]
    fn resolves_titledb_entries_and_rolls_back_partial_relay_failure() {
        let db = TitleDb::retail_1_0_2_1();
        let orig0 = AtomicUsize::new(0);
        let orig1 = AtomicUsize::new(0);
        let specs = resolve_specs(db, 0x1000, 0x2000, &orig0, &orig1)
            .expect("both Baphomet symbols registered with verified prologues");
        assert_eq!(specs[0].entry.id, SymbolId::BAPHOMET_ROTATE);
        assert_eq!(specs[1].entry.id, SymbolId::BAPHOMET_PROGRESS);

        let mut rolled_back = Vec::new();
        let mut activated = Vec::new();
        let mut calls = 0usize;
        let err = install_all_atomic(
            0x1_0000_0000,
            &specs,
            |addr, _hook, slot| {
                calls += 1;
                if calls == 2 {
                    return Err("injected failure".to_owned());
                }
                slot.store(addr + 0x40, Ordering::Release);
                Ok(addr)
            },
            |&addr| activated.push(addr),
            |addr| rolled_back.push(addr),
        )
        .expect_err("second relay fails");
        assert!(err.contains("rolled back"));
        assert_eq!(rolled_back, vec![0x1_0000_0000 + specs[0].entry.rva as usize]);
        assert!(activated.is_empty(), "must not activate before both trampolines exist");
        assert_eq!(orig0.load(Ordering::Acquire), 0);
        assert_eq!(orig1.load(Ordering::Acquire), 0);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn pdata_baphomet_thunk_decodes_unwinds_and_executes_cleanly() {
        use std::sync::atomic::AtomicU32;
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

        static SEEN_WHICH: AtomicU32 = AtomicU32::new(0);
        extern "system" fn test_before(which: u32) {
            SEEN_WHICH.store(which, Ordering::Relaxed);
        }
        extern "system" fn test_target(a: u64, b: u64, c: u64, d: u64) -> u64 {
            a.wrapping_mul(3).wrapping_add(b).wrapping_add(c << 4).wrapping_add(d)
        }

        let slab = BaphometThunkSlab::new(test_before as *const () as usize)
            .expect("create .pdata baphomet thunk slab");

        // Verify emitted bytes decode cleanly with `iced_x86` and match exact size.
        let code = unsafe {
            std::slice::from_raw_parts(slab.thunk_addr(0) as *const u8, BAPHOMET_THUNK_SIZE)
        };
        let mut decoder = iced_x86::Decoder::with_ip(
            64,
            code,
            slab.thunk_addr(0) as u64,
            iced_x86::DecoderOptions::NONE,
        );
        let mut insns = Vec::new();
        while decoder.can_decode() {
            let insn = decoder.decode();
            assert!(!insn.is_invalid(), "invalid instruction at {:#x}", insn.ip());
            insns.push(insn);
        }
        assert_eq!(insns.first().unwrap().mnemonic(), iced_x86::Mnemonic::Pushfq);
        assert_eq!(insns.last().unwrap().mnemonic(), iced_x86::Mnemonic::Jmp);

        // Verify Windows `.pdata` lookup resolves both thunks inside `slab.base`.
        for idx in 0..2 {
            let mut img_base = 0u64;
            let rf = unsafe {
                RtlLookupFunctionEntry(
                    slab.thunk_addr(idx) as u64,
                    &mut img_base,
                    std::ptr::null_mut(),
                )
            };
            assert!(!rf.is_null(), "thunk {idx} missing .pdata RUNTIME_FUNCTION");
            assert_eq!(img_base, slab.base as u64);
        }

        if std::is_x86_feature_detected!("avx") {
            slab.orig_slot(0)
                .store(test_target as *const () as usize, Ordering::Release);
            slab.orig_slot(1)
                .store(test_target as *const () as usize, Ordering::Release);
            let f0: extern "system" fn(u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(slab.thunk_addr(0)) };
            let f1: extern "system" fn(u64, u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(slab.thunk_addr(1)) };
            assert_eq!(f0(10, 20, 3, 7), test_target(10, 20, 3, 7));
            assert_eq!(SEEN_WHICH.load(Ordering::Relaxed), WHICH_LIST_SPLITS);
            assert_eq!(f1(5, 9, 2, 11), test_target(5, 9, 2, 11));
            assert_eq!(SEEN_WHICH.load(Ordering::Relaxed), WHICH_LABEL_WORD);
        }

        let thunk0 = slab.thunk_addr(0);
        drop(slab);
        let mut after_base = 0u64;
        let rf_after = unsafe {
            RtlLookupFunctionEntry(thunk0 as u64, &mut after_base, std::ptr::null_mut())
        };
        assert!(rf_after.is_null(), "Drop must unregister .pdata via RtlDeleteFunctionTable");
    }
}
