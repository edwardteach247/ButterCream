//! An entry of a game pack that has no type in any of the title's tables
//! (build 1.0.2.1): answers the title's own "no type" (`0xFF`) in place of the
//! null-deref read of offset `0x0E` at `EntryTypeRead` (`+0x56EDAB`).
//!
//! Adapted from `02-larpcity 93cc13846` (`#1405`, `GPL-3.0-or-later`).
//! All retail `1.0.2.1` RVAs and byte masks are resolved exclusively from
//! [`larp_titledb`] (`SymbolId::EntryType*`, `larp_titledb::ns3_15`).
//!
//! Only the callers verified to tolerate `0xFF` are answered; whole-pack
//! registration (whose "no handle" becomes a negative array index) is left to
//! fault as before. Opt out via `LARP_ENTRY_TYPE_GUARD=0`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use larp_titledb::{BuildId, SymbolId, TitleDb, ns3_15};
use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, GetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

use crate::crash::read_usize_if_readable;

/// Restores the faulting thread's Win32 last-error value on drop.
struct LastErrorOnExit(u32);
impl Drop for LastErrorOnExit {
    fn drop(&mut self) {
        // SAFETY: updates the calling thread's own TEB last-error slot.
        unsafe { windows_sys::Win32::Foundation::SetLastError(self.0) };
    }
}

fn switch_disabled(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

const SWITCH: &str = "LARP_ENTRY_TYPE_GUARD";

struct Sites {
    read: usize,
    resume: usize,
    registers: usize,
    walks: [usize; 2],
    readers: [usize; 6],
}

fn sites() -> Option<Sites> {
    let db = TitleDb::retail_1_0_2_1();
    let rva = |id| db.rva(id).map(|v| v as usize);
    Some(Sites {
        read: rva(SymbolId::EntryTypeRead)?,
        resume: rva(SymbolId::EntryTypeResume)?,
        registers: rva(SymbolId::EntryTypeRegisters)?,
        walks: [rva(SymbolId::EntryTypeWalk0)?, rva(SymbolId::EntryTypeWalk1)?],
        readers: [
            rva(SymbolId::EntryTypeReader0)?,
            rva(SymbolId::EntryTypeReader1)?,
            rva(SymbolId::EntryTypeReader2)?,
            rva(SymbolId::EntryTypeReader3)?,
            rva(SymbolId::EntryTypeReader4)?,
            rva(SymbolId::EntryTypeReader5)?,
        ],
    })
}

/// Mapped image base of `RETAIL_1_0_2_1`; `0` when inactive or disabled.
static BASE: AtomicUsize = AtomicUsize::new(0);
static SAID: AtomicBool = AtomicBool::new(false);
/// Stage 0 counter: total null-type pack-entry reads answered safely.
static ANSWERED: AtomicU64 = AtomicU64::new(0);

/// Returns how many null-type pack-entry reads have been safely answered.
#[inline]
pub fn answered_count() -> u64 {
    ANSWERED.load(Ordering::Relaxed)
}

/// Arms the null-type guard for `base` when `hash` matches retail `1.0.2.1`
/// and the instruction bytes match `TitleDb`'s `EntryTypeRead` mask.
pub fn install(hash: &str, base: usize) {
    if switch_disabled(SWITCH) {
        tracing::info!("entry types: guard disabled ({SWITCH}=0)");
        return;
    }
    if !BuildId::RETAIL_1_0_2_1.matches_hex(hash) {
        tracing::debug!("entry types: non-retail build; guard not installed");
        return;
    }
    let Some(s) = sites() else {
        tracing::warn!("entry types: missing TitleDb symbols; guard not installed");
        return;
    };
    let Some(addr) = base.checked_add(s.read) else {
        return;
    };
    // SAFETY: `addr` lies inside the mapped retail title image; read-only byte check.
    let found = unsafe { std::slice::from_raw_parts(addr as *const u8, ns3_15::ENTRY_TYPE_READ_BYTES.len()) };
    if found != ns3_15::ENTRY_TYPE_READ_BYTES {
        tracing::warn!(
            rva = format_args!("{:#x}", s.read),
            "entry types: code at EntryTypeRead did not match TitleDb mask; guard not installed"
        );
        return;
    }
    BASE.store(base, Ordering::Release);
    tracing::info!(rva = format_args!("{:#x}", s.read), "entry types: null-type pack guard active");
}

/// Answers the unchecked null-type read when raised by a safe caller.
///
/// # Safety
/// `record` and `context` must be valid pointers supplied by Windows VEH dispatch.
pub(crate) fn answer(record: &EXCEPTION_RECORD, context: &mut CONTEXT) -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !answer_in(base, record, context) {
        return false;
    }
    ANSWERED.fetch_add(1, Ordering::Relaxed);
    if !SAID.swap(true, Ordering::Relaxed) {
        say(context.Rsi as u16);
    }
    true
}

fn answer_in(base: usize, record: &EXCEPTION_RECORD, context: &mut CONTEXT) -> bool {
    let Some(s) = sites() else { return false };
    let Some(read_va) = base.checked_add(s.read) else { return false };
    let Some(resume_va) = base.checked_add(s.resume) else { return false };
    let null_field_read = record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[..2] == [0, ns3_15::ENTRY_TYPE_FIELD]
        && record.ExceptionAddress as usize == read_va
        && context.Rip as usize == read_va
        && context.Rax == 0;
    if !null_field_read || !reader_takes_no_type(base, context.Rsp as usize, &s) {
        return false;
    }
    context.Rax = ns3_15::ENTRY_TYPE_NO_TYPE;
    context.Rip = resume_va as u64;
    true
}

fn reader_takes_no_type(base: usize, rsp: usize, s: &Sites) -> bool {
    let returns_to = |at: usize| {
        let address = rsp.checked_add(at).and_then(read_usize_if_readable)?;
        address.checked_sub(base)
    };
    match returns_to(ns3_15::ENTRY_TYPE_READER_AT) {
        Some(r) if r == s.registers => {
            returns_to(ns3_15::ENTRY_TYPE_REGISTRANT_AT).is_some_and(|walk| s.walks.contains(&walk))
        }
        Some(reader) => s.readers.contains(&reader),
        None => false,
    }
}

#[cold]
fn say(entry: u16) {
    // SAFETY: reads calling thread's last-error slot and restores it on drop.
    let _last_error = unsafe { LastErrorOnExit(GetLastError()) };
    tracing::warn!(
        entry,
        "entry types: pack entry has no type in any title table; passed over with NO_TYPE (0xff). Run `larp.exe check-files` to inspect game archives"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: usize = 0x2_0000_0000;

    fn stack(reader: usize, registrant: usize) -> [usize; 32] {
        let mut words = [0x5555; 32];
        words[ns3_15::ENTRY_TYPE_READER_AT / 8] = reader;
        words[ns3_15::ENTRY_TYPE_REGISTRANT_AT / 8] = registrant;
        words
    }

    fn fault(read_rva: usize) -> EXCEPTION_RECORD {
        // SAFETY: plain POD struct zero-init.
        let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        record.ExceptionAddress = (IMAGE + read_rva) as *mut _;
        record.NumberParameters = 2;
        record.ExceptionInformation[1] = ns3_15::ENTRY_TYPE_FIELD;
        record
    }

    fn at_the_read(read_rva: usize, stack: &[usize; 32]) -> CONTEXT {
        // SAFETY: plain POD struct zero-init.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = (IMAGE + read_rva) as u64;
        context.Rsp = stack.as_ptr() as u64;
        context
    }

    fn answered(s: &Sites, reader: usize, registrant: usize) -> Option<u64> {
        let stack = stack(reader, registrant);
        let mut context = at_the_read(s.read, &stack);
        if !answer_in(IMAGE, &fault(s.read), &mut context) {
            assert_eq!(
                (context.Rip, context.Rax),
                ((IMAGE + s.read) as u64, 0),
                "context mutated without answering"
            );
            return None;
        }
        assert_eq!(context.Rip, (IMAGE + s.resume) as u64);
        Some(context.Rax)
    }

    #[test]
    fn each_reader_that_takes_no_type_is_answered() {
        let s = sites().unwrap();
        for walk in s.walks {
            assert_eq!(answered(&s, IMAGE + s.registers, IMAGE + walk), Some(ns3_15::ENTRY_TYPE_NO_TYPE));
        }
        for reader in s.readers {
            assert_eq!(answered(&s, IMAGE + reader, 0), Some(ns3_15::ENTRY_TYPE_NO_TYPE));
        }
    }

    #[test]
    fn registering_the_pack_itself_is_left_alone() {
        let s = sites().unwrap();
        // Whole-pack registrant call site (outside WALKS) and unverified readers remain untouched.
        assert_eq!(answered(&s, IMAGE + s.registers, IMAGE + s.walks[1] - 5), None);
        assert_eq!(answered(&s, IMAGE + s.registers, IMAGE + s.read), None);
        assert_eq!(answered(&s, IMAGE + s.read, IMAGE + s.walks[1]), None);
        assert_eq!(answered(&s, s.readers[0], 0), None);
    }

    #[test]
    fn only_the_unchecked_read_of_a_null_answer_counts() {
        let s = sites().unwrap();
        let stack = stack(IMAGE + s.readers[0], 0);
        type Change = fn(&mut EXCEPTION_RECORD, &mut CONTEXT);
        let changes: [(&str, bool, Change); 8] = [
            ("read itself", true, |_, _| {}),
            ("write", false, |r, _| r.ExceptionInformation[0] = 1),
            ("other field", false, |r, _| r.ExceptionInformation[1] = ns3_15::ENTRY_TYPE_FIELD + 1),
            ("other code", false, |r, _| r.ExceptionCode += 1),
            ("no params", false, |r, _| r.NumberParameters = 0),
            ("non-null rax", false, |_, c| c.Rax = 0x1000),
            ("other exc addr", false, |r, _| r.ExceptionAddress = (r.ExceptionAddress as usize + 3) as *mut _),
            ("other rip", false, |_, c| c.Rip += 3),
        ];
        for (what, expected, change) in changes {
            let (mut record, mut context) = (fault(s.read), at_the_read(s.read, &stack));
            change(&mut record, &mut context);
            assert_eq!(answer_in(IMAGE, &record, &mut context), expected, "{what}");
        }
        let mut context = at_the_read(s.read, &stack);
        context.Rsp = 0x10;
        assert!(!answer_in(IMAGE, &fault(s.read), &mut context));
    }

    #[test]
    fn another_build_or_other_code_is_not_installed() {
        let s = sites().unwrap();
        BASE.store(0, Ordering::Release);
        install("0000", 0x10);
        assert_eq!(BASE.load(Ordering::Acquire), 0);
        let mut code = ns3_15::ENTRY_TYPE_READ_BYTES;
        code[2] ^= 1;
        install(BuildId::RETAIL_1_0_2_1.blake3_hex, (code.as_ptr() as usize).wrapping_sub(s.read));
        assert_eq!(BASE.load(Ordering::Acquire), 0);
        let code = ns3_15::ENTRY_TYPE_READ_BYTES;
        let base = (code.as_ptr() as usize).wrapping_sub(s.read);
        install(BuildId::RETAIL_1_0_2_1.blake3_hex, base);
        assert_eq!(BASE.swap(0, Ordering::AcqRel), base);
    }

    #[test]
    fn a_real_read_goes_on_with_no_type() {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };

        static TEST_BASE: AtomicUsize = AtomicUsize::new(0);
        static ANSWERS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: OS-supplied exception record and context.
            let done = unsafe {
                answer_in(TEST_BASE.load(Ordering::Acquire), &*(*info).ExceptionRecord, &mut *(*info).ContextRecord)
            };
            ANSWERS.fetch_add(usize::from(done), Ordering::Relaxed);
            if done { -1 } else { 0 }
        }

        let s = sites().unwrap();
        const SIZE: usize = 0x290_0000;
        // SAFETY: private address-space reservation released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let place = |at: usize, code: &[u8]| {
            assert!(at + code.len() <= SIZE);
            // SAFETY: inside reserved region above.
            unsafe {
                assert!(!VirtualAlloc((base + at) as *const _, code.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + at) as *mut u8, code.len());
            }
        };
        let call = |at: usize, to: usize| {
            let mut code = [0xE8; 5];
            code[1..].copy_from_slice(&(to.wrapping_sub(at + 5) as u32).to_le_bytes());
            place(at, &code);
        };
        let walk_entry = s.walks[1] - 9;
        place(walk_entry, &[0x48, 0x83, 0xEC, 0x28]);
        call(s.walks[1] - 5, s.registers - 0x32);
        place(s.walks[1], &[0x48, 0x83, 0xC4, 0x28, 0xC3]);

        let reg_entry = s.registers - 0x32;
        place(
            reg_entry,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48],
        );
        place(reg_entry + 16, &[0x90; 0x1D]);
        call(s.registers - 5, s.read - 0x3B);
        place(
            s.registers,
            &[0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3],
        );

        let getter_entry = s.read - 0x3B;
        let helper = s.readers[5] + 0x20;
        place(getter_entry, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28]);
        place(getter_entry + 6, &[0x90; 0x30]);
        call(s.read - 5, helper);
        place(s.read, &ns3_15::ENTRY_TYPE_READ_BYTES);
        place(helper, &[0x31, 0xC0, 0xC3]); // xor eax, eax; ret

        ANSWERS.store(0, Ordering::Relaxed);
        TEST_BASE.store(base, Ordering::Release);
        // SAFETY: VEH added and removed symmetrically around the test call.
        let added = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
        assert!(!added.is_null());
        // SAFETY: synthesized ABI-compliant stub inside `base`.
        let walk: extern "system" fn() -> u32 = unsafe { std::mem::transmute(base + walk_entry) };
        let got = walk();
        // SAFETY: matches handle returned above; memory unmapped after handler removal.
        unsafe {
            RemoveVectoredExceptionHandler(added);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
        assert_eq!(got, ns3_15::ENTRY_TYPE_NO_TYPE as u32);
        assert_eq!(ANSWERS.load(Ordering::Relaxed), 1);
    }
}
