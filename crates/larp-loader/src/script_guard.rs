//! Recovery from two null objects of the title: one in a script, one in the entity search (Series 1.0.2.1).
//! On by default, as the alternative is a certain crash. `LARP_SCRIPT_GUARD=0` turns both off.
//!
//! 1. Handle release (title+0x3de5030). A clean-up function of script 0x6c653e50 does, for each of two
//!    handles, `d = this.data; if (!Equals(d.handle, 0)) { d.handle = 0; release(ref d.handle) }`. When it runs
//!    without its data, `d` is null and the first read ends the title. The script goes on where its own
//!    "handle is 0" branch goes. Why the data is missing is not known, and what the script needs later may be
//!    missing too: whether the mission can be finished is not confirmed.
//! 2. Entity search (title+0x4aad563). The model lookup gave nothing and the search reads through it. It
//!    leaves by its own "no match" exit, as its other filters do.
//!
//! Each fault is checked against the title's live code, the registers its instructions leave and the script
//! thread. Anything else, and a place that repeats without the title getting on, goes to the crash report.
//! The handler only counts: [`script_guard_notice`] has a normal thread say it.
//!
//! The entity search answer is from the LinkoArts fork of larp, the interpreter's frame layout from
//! clancy-larp by ka1qux (commits c1b11e4a1 and 14749f486, crates/clancy-loader/src/script_vm.rs and
//! hooks.rs). Both are GPL-3.0-or-later.

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD, WriteProcessMemory};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::script_report::{LOAD_RVA, TITLE_HASH, read, script, word};
use larp_titledb::fn2_p07::{SCRIPT_AFTER_LIST_RVA, SCRIPT_LIST_READ_RVA};
use larp_titledb::rvadb::resolve_rva;
use larp_titledb::rvadb::wl7_safety::veh_gone::{
    GONE_OBJECT_SITES, GoneObjectRow, STAND_IN_READ_SITES, STAND_IN_ZEROS_BYTES, StandInKind,
    StandInReadRow,
};
use larp_titledb::w22_b2::{EMPTY_READ_SITES, EMPTY_SEARCH_SITES, EmptyReadKind, EmptyReadReg};
use larp_titledb::{SymbolId, TitleDb};

/// The interpreter's 32-bit load: `mov rcx,[r13]`, `mov rdx,[rcx-8]`, `mov edx,[rdx]` (the fault), `jmp`.
const LOAD_START: usize = LOAD_RVA - 8;
const LOAD: [u8; 15] = [0x49, 0x8b, 0x4d, 0x00, 0x48, 0x8b, 0x51, 0xf8, 0x8b, 0x12, 0xe9, 0xab, 0x2d, 0x00, 0x00];
/// The interpreter's branch: goes on with the instruction at `rsi + rcx`.
const BRANCH_RVA: usize = 0x3de7e32;
const BRANCH: [u8; 22] = [
    0x4c, 0x8d, 0x7c, 0x0e, 0x02, 0x48, 0x8d, 0x04, 0x0e, 0xc4, 0xc1, 0x7b, 0x10, 0x07, 0x48, 0x89, 0xc6, 0xe9,
    0x03, 0xa8, 0xff, 0xff,
];
/// The interpreter's table of handlers, in `r12`.
const TABLE_RVA: usize = 0x6553900;

const RELEASE_PROGRAM: u32 = 0x6c65_3e50;
/// The encoded script block that releases a handle, once per handle, as three players' reports have it. They
/// differ in the local that holds `d` and the handle's field.
const RELEASE_BLOCKS: [[u8; 50]; 2] = [release_block(0x7b, 0xb1), release_block(0xe6, 0x4d)];
/// The address the load reads in each: the field's offset in a null object.
const HANDLE_AT: [usize; 2] = [0x2c, 0x30];
/// Where `rsi` is in the block at the load.
const LOAD_AT: usize = 11;

const fn release_block(local: u8, field: u8) -> [u8; 50] {
    [
        0x03, 0x8b, 0xd5, 0xa0, 0x87, local, 0x7d, 0x93, field, 0x6d, 0x7d, 0x81, 0xf7, 0xd2, 0xdd, 0x0b, 0x81,
        0xf7, 0xd2, 0xe2, 0x48, 0x7c, 0x94, 0xd7, 0x32, 0x58, 0xdc, 0x32, local, 0x7d, 0x93, field, 0xdd, 0x0b,
        0x9e, 0x12, 0xdc, 0x32, local, 0x7d, 0x93, field, 0x1f, 0xcd, 0xa5, 0xd9, 0x5b, 0x22, 0xa4, 0xd0,
    ]
}

/// The entity search's loop: `mov rcx,[r14+8]` (the fault) and the call after it.
const SEARCH_RVA: usize = 0x4aad563;
const SEARCH: [u8; 9] = [0x49, 0x8b, 0x4e, 0x08, 0xe8, 0x14, 0x8d, 0x30, 0x00];
/// Its exit with "no match", up to and with the `ret`.
const NO_MATCH_RVA: usize = 0x4aad5e9;
const NO_MATCH: [u8; 21] = [
    0x31, 0xed, 0x89, 0xe8, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e,
    0x41, 0x5f, 0xc3,
];

/// The mapped image, or 0 if it is not the known one or the guard is off.
static GUARDED_BASE: AtomicUsize = AtomicUsize::new(0);

/// What was answered so far: the first handle, the second, entity searches,
/// null script-list reads (`+0x3de39f1`), then repeats given up on.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const SEARCHES: usize = 2;
const LIST_READS: usize = 3;
const GIVEN_UP: usize = 4;

/// Arms the recovery for the known image. Call before running title code, with the original title hash and
/// mapped base.
pub fn enable_script_guard(hash: &str, base: usize) -> bool {
    // Read `LARP_EMPTY_READS` once outside VEH so the exception handler never touches
    // the Windows PEB environment lock or heap allocator.
    EMPTY_READS_DISABLED.store(
        std::env::var_os("LARP_EMPTY_READS").is_some_and(|v| v == "0"),
        Ordering::Relaxed,
    );
    let on = hash == TITLE_HASH && base != 0 && load_code(base) && search_code(base);
    GUARDED_BASE.store(if on { base } else { 0 }, Ordering::Relaxed);
    on
}

fn has_symbol(base: usize, id: SymbolId) -> bool {
    let db = TitleDb::retail_1_0_2_1();
    let Some(entry) = db.get(id) else {
        return false;
    };
    let len = entry.mask_byte_len();
    if len == 0 || len > 32 {
        return false;
    }
    let Some(addr) = base.checked_add(entry.rva as usize) else {
        return false;
    };
    let mut buf = [0u8; 32];
    let mut copied = 0;
    // SAFETY: OS validates the readable range via `ReadProcessMemory`.
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const _,
            buf.as_mut_ptr().cast(),
            len,
            &mut copied,
        )
    };
    ok != 0 && copied == len && db.verify_prologue_slice(&buf[..len], entry, None).is_ok()
}

fn list_code(base: usize) -> bool {
    has_symbol(base, SymbolId::ScriptListRead) && has_symbol(base, SymbolId::ScriptAfterList)
}

fn load_code(base: usize) -> bool {
    has(base, LOAD_START, LOAD) && has(base, BRANCH_RVA, BRANCH)
}

fn search_code(base: usize) -> bool {
    has(base, SEARCH_RVA, SEARCH) && has(base, NO_MATCH_RVA, NO_MATCH)
}

/// Whether the image has `code` at `rva` now.
fn has<const N: usize>(base: usize, rva: usize, code: [u8; N]) -> bool {
    base.checked_add(rva).and_then(read) == Some(code)
}

/// What the guard has done so far.
pub(crate) struct Counts([u64; 5]);

/// The counts for a crash report, if the guard is on. No lock and no allocation.
pub(crate) fn counts() -> Option<Counts> {
    (GUARDED_BASE.load(Ordering::Relaxed) != 0).then(now)
}

fn now() -> Counts {
    Counts(std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed)))
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [first, second, searches, list_reads, given_up] = self.0;
        let empty = empty_read_count();
        let gone = gone_object_count();
        write!(
            f,
            "script guard: handles of a missing object skipped {first} and {second} times, entity searches without \
             a model answered {searches} times, null list reads answered {list_reads} times, empty reads answered \
             {empty} times, gone-object reads answered {gone} times, repeats given up {given_up}"
        )
    }
}

/// One-line crash report note when `#1415` answered any null-address read before a fault.
pub(crate) fn empty_read_note() -> Option<String> {
    let n = empty_read_count();
    (n != 0).then(|| {
        format!("  before this, {n} read(s) through a null address were answered (LARP_EMPTY_READS)")
    })
}

/// Parameterized `#1415` / `WL-B06` empty-read table materialized from
/// `larp_titledb::w22_b2::EMPTY_READ_SITES` and sorted ascending by `rva` at
/// compile time for O(log n) lock-free binary search inside VEH.
const EMPTY_SITES: [EmptyReadSite; EMPTY_READ_SITES.len()] = {
    let mut out = [EmptyReadSite {
        rva: 0,
        code: &[],
        action: EmptyReadAction::ZeroReg(EmptyReg::Rax),
    }; EMPTY_READ_SITES.len()];
    let mut i = 0;
    while i < EMPTY_READ_SITES.len() {
        let row = EMPTY_READ_SITES[i];
        let reg = match row.kind {
            EmptyReadKind::Zero(r) | EmptyReadKind::CmpZero(r) => match r {
                EmptyReadReg::Rax => EmptyReg::Rax,
                EmptyReadReg::Rcx => EmptyReg::Rcx,
                EmptyReadReg::Rdx => EmptyReg::Rdx,
            },
        };
        let action = match row.kind {
            EmptyReadKind::Zero(_) => EmptyReadAction::ZeroReg(reg),
            EmptyReadKind::CmpZero(_) => EmptyReadAction::CmpZeroReg(reg),
        };
        out[i] = EmptyReadSite { rva: row.rva, code: row.code, action };
        i += 1;
    }
    let mut k = 1;
    while k < out.len() {
        let key = out[k];
        let mut j = k;
        while j > 0 && out[j - 1].rva > key.rva {
            out[j] = out[j - 1];
            j -= 1;
        }
        out[j] = key;
        k += 1;
    }
    out
};

/// What a normal thread should log, if there is something new: each of the first eight of a kind, then each
/// doubling. For one thread that asks now and then.
pub fn script_guard_notice() -> Option<String> {
    static SAID: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    let counts = now();
    let new = |(said, &n): (&AtomicU64, &u64)| {
        let said = said.load(Ordering::Relaxed);
        n > said && (said < 8 || n >= 2 * said)
    };
    if !SAID.iter().zip(&counts.0).any(new) {
        return None;
    }
    for (said, &n) in SAID.iter().zip(&counts.0) {
        said.store(n, Ordering::Relaxed);
    }
    Some(counts.to_string())
}

/// For the exception handler: `true` if `ctx` now goes on past the fault. `false` leaves everything as it was.
///
/// INVARIANT: ZERO mutex locks, ZERO heap allocations, ZERO env lookups, and ZERO tracing/logging.
pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = GUARDED_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return false;
    }
    if let Some(kind) = recover_for(base, fault, ctx, Instant::now) {
        COUNTS[kind].fetch_add(1, Ordering::Relaxed);
        return kind != GIVEN_UP;
    }
    answer_empty_read(base, &EMPTY_SITES, fault, ctx)
        || answer_empty_search(base, fault, ctx)
        || answer_gone_object(base, GONE_OBJECT_SITES, fault, ctx)
        || answer_stand_in(base, STAND_IN_READ_SITES, fault, ctx)
}

/// Which of [`COUNTS`] the fault counts as. `ctx` is changed only for an answer.
fn recover_for(
    base: usize,
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
    now: impl FnOnce() -> Instant,
) -> Option<usize> {
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters != 2
        || fault.ExceptionInformation[0] != 0
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return None;
    }
    let address = fault.ExceptionInformation[1];
    let rva = (ctx.Rip as usize).wrapping_sub(base);
    if rva == LOAD_RVA {
        let (handle, top) = release(base, address, ctx)?;
        if !gets_on(ctx.Rsi as usize, now()) {
            return Some(GIVEN_UP);
        }
        // The one change to the title's memory: an aligned word, so all of it or nothing.
        if !write(ctx.R13 as usize, top) {
            return None;
        }
        ctx.Rcx = (RELEASE_BLOCKS[handle].len() - LOAD_AT) as u64;
        ctx.Rip = (base + BRANCH_RVA) as u64;
        Some(handle)
    } else if rva == SEARCH_RVA {
        let entity = search(base, address, ctx)?;
        if !gets_on(entity, now()) {
            return Some(GIVEN_UP);
        }
        ctx.Rip = (base + NO_MATCH_RVA) as u64;
        Some(SEARCHES)
    } else if rva == SCRIPT_LIST_READ_RVA {
        // Lock-free, alloc-free null-list recovery (`09-darner e9f9f360` idea routed
        // strictly through lock-free `COUNTS` + `>64/100ms` storm fuse, `FN2-P0.7`).
        let place = null_list_read(base, address, ctx)?;
        if !gets_on(place, now()) {
            return Some(GIVEN_UP);
        }
        ctx.Rip = (base + SCRIPT_AFTER_LIST_RVA) as u64;
        Some(LIST_READS)
    } else {
        None
    }
}

/// Verifies the interpreter's null-list read (`cmp edx, [rax+8]` with `rax == 0`),
/// where the stack slot at `rcx` already holds `0` and `[r13]` sits two words above it.
fn null_list_read(base: usize, address: usize, ctx: &CONTEXT) -> Option<usize> {
    if address != 8 || ctx.Rax != 0 || !list_code(base) {
        return None;
    }
    let place = ctx.Rcx as usize;
    let stack_ok = word(ctx.R13 as usize) == Some(place.checked_add(16)?) && word(place) == Some(0);
    stack_ok.then_some(ctx.Rsi as usize)
}

/// Which handle the script was about to release, and the script's stack top without the load's address, which
/// is the one value the block has there.
fn release(base: usize, address: usize, ctx: &CONTEXT) -> Option<(usize, usize)> {
    let handle = HANDLE_AT.iter().position(|&at| at == address)?;
    let thread = word((ctx.Rsp as usize).checked_add(0x58)?)?;
    let stack = thread.checked_add(0x90)?;
    let top = word(stack)?;
    let slot = top.checked_sub(8)?;
    let rsi = ctx.Rsi as usize;
    let block = rsi.checked_sub(LOAD_AT)?;
    let next = block.checked_add(RELEASE_BLOCKS[handle].len())?;
    let sound = load_code(base)
        // The script thread, running, as the interpreter's frame and registers have it.
        && word((ctx.Rsp as usize).checked_add(0x70)?)? == stack
        && ctx.R13 as usize == stack
        && ctx.Rbp as usize == thread
        && ctx.R12 as usize == base + TABLE_RVA
        && read::<1>(thread.checked_add(0x10)?)? == [1]
        // What the load's two instructions before the fault left.
        && ctx.Rcx as usize == top
        && ctx.Rdx as usize == address
        && word(slot)? == address
        && stack.is_multiple_of(8)
        && top.is_multiple_of(8)
        // The script, the block and the instruction after it with its operands.
        && script(ctx)?.0 == RELEASE_PROGRAM
        && read(block)? == RELEASE_BLOCKS[handle]
        && read::<10>(next).is_some();
    sound.then_some((handle, slot))
}

/// The entity whose search met no model. The loop's first read is the one that fails, so its registers are as
/// they are set before the loop, and nothing is held there.
fn search(base: usize, address: usize, ctx: &CONTEXT) -> Option<usize> {
    let sound = address == 8
        && (ctx.R14, ctx.R15, ctx.Rbx, ctx.Rbp) == (0, 0x40, 0, 0)
        && search_code(base);
    sound.then(|| word((ctx.Rsp as usize).checked_add(0x60)?))?
}

fn write(address: usize, value: usize) -> bool {
    let mut copied = 0;
    // SAFETY: the OS checks the destination range; the source is a live word.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            (&raw const value).cast(),
            size_of::<usize>(),
            &mut copied,
        )
    };
    ok != 0 && copied == size_of::<usize>()
}

/// More answers than this on one thread for one place within [`TIGHT`] is a loop that does not get on. A
/// retry in each frame stays far below.
const MOST: u32 = 64;
const TIGHT: Duration = Duration::from_millis(100);

/// A place of a thread (the script's instruction or the entity), since when, and how often.
#[derive(Clone, Copy)]
struct Repeat(usize, Option<Instant>, u32);

thread_local! {
    static REPEATS: Cell<[Repeat; 8]> = const { Cell::new([Repeat(0, None, 0); 8]) };
}

/// Counts an answer for `place` on this thread. `false` if it repeats without the title getting on.
fn gets_on(place: usize, now: Instant) -> bool {
    REPEATS
        .try_with(|repeats| {
            let mut all = repeats.get();
            let on = counted(&mut all, place, now);
            repeats.set(all);
            on
        })
        .unwrap_or(false)
}

fn counted(repeats: &mut [Repeat; 8], place: usize, now: Instant) -> bool {
    let recent = |r: &Repeat| r.1.is_some_and(|since| now.saturating_duration_since(since) < TIGHT);
    if let Some(repeat) = repeats.iter_mut().find(|r| r.0 == place && recent(r)) {
        repeat.2 += 1;
        return repeat.2 <= MOST;
    }
    // The oldest makes room; an unused one is older than any.
    if let Some(oldest) = repeats.iter_mut().min_by_key(|r| r.1) {
        *oldest = Repeat(place, Some(now), 1);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        VirtualProtect,
    };

    fn image() -> Vec<u8> {
        let mut image = vec![0u8; NO_MATCH_RVA + 64];
        image[LOAD_START..][..LOAD.len()].copy_from_slice(&LOAD);
        image[BRANCH_RVA..][..BRANCH.len()].copy_from_slice(&BRANCH);
        image[SEARCH_RVA..][..SEARCH.len()].copy_from_slice(&SEARCH);
        image[NO_MATCH_RVA..][..NO_MATCH.len()].copy_from_slice(&NO_MATCH);
        image
    }

    fn fault(rip: usize, address: usize) -> (EXCEPTION_RECORD, CONTEXT) {
        // SAFETY: the Windows structs contain integral fields, pointers and byte arrays.
        let (mut fault, mut ctx): (EXCEPTION_RECORD, CONTEXT) = unsafe { std::mem::zeroed() };
        fault.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
        fault.ExceptionAddress = rip as *mut _;
        fault.NumberParameters = 2;
        fault.ExceptionInformation[1] = address;
        ctx.Rip = rip as u64;
        (fault, ctx)
    }

    /// An entity search at its first read, with the registers the code before the loop sets.
    fn searching(base: usize, frame: &[usize; 16]) -> (EXCEPTION_RECORD, CONTEXT) {
        let (record, mut ctx) = fault(base + SEARCH_RVA, 8);
        ctx.R15 = 0x40;
        ctx.Rsp = frame.as_ptr() as u64;
        (record, ctx)
    }

    /// A script thread at the load, with the registers and slots of a player's minidump. The thread is on a
    /// page of its own, so a test can take the write away.
    struct Script {
        base: usize,
        page: *mut usize,
        code: Vec<u8>,
        program: Vec<usize>,
        frame: Vec<usize>,
        values: Vec<usize>,
    }

    impl Script {
        fn new(base: usize) -> Self {
            // SAFETY: a new page, freed in `drop`.
            let page = unsafe {
                VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
            }
            .cast::<usize>();
            assert!(!page.is_null());
            let mut it = Self {
                base,
                page,
                code: [&RELEASE_BLOCKS.concat()[..], &[0x03, 0x8b, 0, 0, 0, 0, 0, 0, 0, 0]].concat(),
                program: vec![0; 30],
                frame: vec![0; 16],
                values: vec![7; 4],
            };
            it.program[0x10 / 8] = RELEASE_PROGRAM as usize;
            it.program[0xe8 / 8] = it.code.as_ptr() as usize;
            it.frame[0x50 / 8] = it.program.as_ptr() as usize;
            it.frame[0x58 / 8] = page as usize;
            it.frame[0x70 / 8] = page as usize + 0x90;
            it.set(0x10, 1);
            it.set(0x90, it.values.as_ptr() as usize + 3 * 8);
            it
        }

        fn set(&mut self, at: usize, value: usize) {
            // SAFETY: inside the page, which is writable here.
            unsafe { self.page.add(at / 8).write_volatile(value) };
        }

        fn top(&self) -> usize {
            // SAFETY: inside the page, which stays readable.
            unsafe { self.page.add(0x90 / 8).read_volatile() }
        }

        /// The fault at the load of `handle`, with the address on the script's stack.
        fn at(&mut self, handle: usize) -> (EXCEPTION_RECORD, CONTEXT) {
            let address = HANDLE_AT[handle];
            self.values[2] = address;
            let (record, mut ctx) = fault(self.base + LOAD_RVA, address);
            ctx.Rsp = self.frame.as_ptr() as u64;
            ctx.Rbp = self.page as u64;
            ctx.R13 = self.page as u64 + 0x90;
            ctx.R12 = (self.base + TABLE_RVA) as u64;
            ctx.Rcx = self.values.as_ptr() as u64 + 3 * 8;
            ctx.Rdx = address as u64;
            ctx.Rsi = (self.code.as_ptr() as usize + handle * 50 + LOAD_AT) as u64;
            (record, ctx)
        }

        fn protect(&self, how: u32) {
            let mut before = 0;
            // SAFETY: the page is this struct's own.
            assert_ne!(unsafe { VirtualProtect(self.page.cast(), 0x1000, how, &mut before) }, 0);
        }

        /// The fault is refused, and nothing has changed.
        fn refuses(&self, record: &EXCEPTION_RECORD, mut ctx: CONTEXT, what: &str) {
            let (rip, rcx, top) = (ctx.Rip, ctx.Rcx, self.top());
            assert_eq!(recover_for(self.base, record, &mut ctx, Instant::now), None, "{what}");
            assert_eq!((ctx.Rip, ctx.Rcx, self.top()), (rip, rcx, top), "{what}");
        }
    }

    impl Drop for Script {
        fn drop(&mut self) {
            // SAFETY: allocated in `new`, not used after.
            unsafe { VirtualFree(self.page.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn both_handles_take_the_scripts_own_branch() {
        let image = image();
        let base = image.as_ptr() as usize;
        for handle in 0..2 {
            let mut script = Script::new(base);
            let (record, mut ctx) = script.at(handle);
            let (rsi, top) = (ctx.Rsi, script.top());
            assert_eq!(recover_for(base, &record, &mut ctx, Instant::now), Some(handle));
            assert_eq!(ctx.Rip as usize, base + BRANCH_RVA);
            // The branch adds rcx to rsi: the end of this block, with the address off the stack.
            assert_eq!((ctx.Rsi + ctx.Rcx) as usize, script.code.as_ptr() as usize + (handle + 1) * 50);
            assert_eq!(ctx.Rsi, rsi);
            assert_eq!(script.top(), top - 8);
        }
    }

    #[test]
    fn a_load_that_does_not_check_is_left_alone() {
        let mut image = image();
        let base = image.as_ptr() as usize;
        let registers: [(&str, fn(&mut CONTEXT)); 8] = [
            ("rcx", |c| c.Rcx += 8),
            ("rdx", |c| c.Rdx = 0),
            ("rbp", |c| c.Rbp += 8),
            ("rsi", |c| c.Rsi += 1),
            ("rsp", |c| c.Rsp += 8),
            ("r12", |c| c.R12 += 8),
            ("r13", |c| c.R13 += 8),
            ("no frame", |c| c.Rsp = 0),
        ];
        let mut script = Script::new(base);
        for (what, spoil) in registers {
            let (record, mut ctx) = script.at(0);
            spoil(&mut ctx);
            script.refuses(&record, ctx, what);
        }
        let (mut record, ctx) = script.at(0);
        record.ExceptionInformation[1] = 0x30;
        script.refuses(&record, ctx, "the other handle's field");
        record.ExceptionInformation[1] = 0x2c;
        record.ExceptionInformation[0] = 1;
        script.refuses(&record, ctx, "a write");

        let (record, ctx) = script.at(0);
        for at in 0..50 {
            script.code[at] ^= 1;
            script.refuses(&record, ctx, "another script block");
            script.code[at] ^= 1;
        }
        // A local and a field of the two blocks, but not a pair that was seen.
        let mixed = release_block(0x7b, 0x4d);
        script.code[..50].copy_from_slice(&mixed);
        script.refuses(&record, ctx, "a mixed block");
        script.code[..50].copy_from_slice(&RELEASE_BLOCKS[0]);
        script.program[0x10 / 8] ^= 1;
        script.refuses(&record, ctx, "another script");
        script.program[0x10 / 8] ^= 1;
        script.set(0x10, 2);
        script.refuses(&record, ctx, "a thread that has returned");
        script.set(0x10, 1);
        script.values[2] = 0x30;
        script.refuses(&record, ctx, "another value on the stack");
        script.values[2] = 0x2c;

        // The title's code, changed after the guard was armed.
        for at in [LOAD_START, LOAD_RVA, BRANCH_RVA, BRANCH_RVA + BRANCH.len() - 1] {
            image[at] ^= 1;
            script.refuses(&record, ctx, "changed code");
            image[at] ^= 1;
        }
        // The write fails.
        script.protect(PAGE_READONLY);
        script.refuses(&record, ctx, "a stack top that cannot be written");
        script.protect(PAGE_READWRITE);
        // Nothing above was left spoiled.
        let mut ctx = ctx;
        assert_eq!(recover_for(base, &record, &mut ctx, Instant::now), Some(0));
    }

    #[test]
    fn a_tight_loop_is_given_up_and_a_retry_each_frame_is_not() {
        let image = image();
        let base = image.as_ptr() as usize;
        let mut script = Script::new(base);
        let full = script.top();
        let start = Instant::now();
        let mut run = |handle: usize, at: Duration| {
            script.set(0x90, full);
            let (record, mut ctx) = script.at(handle);
            recover_for(base, &record, &mut ctx, || start + at) == Some(handle)
        };
        // Both handles in each frame of 4 ms, for four seconds.
        for frame in 0..1000 {
            let at = Duration::from_millis(frame * 4);
            assert!(run(0, at) && run(1, at), "{frame}");
        }
        let later = Duration::from_secs(10);
        assert!((0..MOST).all(|_| run(0, later)));
        assert!(!run(0, later));
        // The other place still has its own count, and so has this one once time has passed.
        assert!(run(1, later));
        assert!(run(0, later + TIGHT));
    }

    #[test]
    fn a_search_without_a_model_leaves_by_the_no_match_exit() {
        let mut image = image();
        let base = image.as_ptr() as usize;
        let mut frame = [0usize; 16];
        frame[0x60 / 8] = 0x1234;
        let run = |spoil: fn(&mut EXCEPTION_RECORD, &mut CONTEXT)| {
            let (mut record, mut ctx) = searching(base, &frame);
            spoil(&mut record, &mut ctx);
            let before = ctx.Rip;
            let answered = recover_for(base, &record, &mut ctx, Instant::now);
            assert_eq!(ctx.Rip != before, answered.is_some());
            answered.map(|kind| (kind, ctx.Rip as usize - base))
        };
        assert_eq!(run(|_, _| ()), Some((SEARCHES, NO_MATCH_RVA)));
        assert_eq!(run(|_, c| c.R14 = 0x10), None);
        assert_eq!(run(|_, c| c.R15 = 0), None);
        assert_eq!(run(|_, c| c.Rbx = 1), None);
        assert_eq!(run(|_, c| c.Rsp = 0), None);
        assert_eq!(run(|r, _| r.ExceptionInformation[1] = 0x10), None);
        assert_eq!(run(|r, _| r.ExceptionInformation[0] = 1), None);
        // Every byte of the exit up to the `ret` counts, also after arming.
        for at in [SEARCH_RVA, NO_MATCH_RVA, NO_MATCH_RVA + NO_MATCH.len() - 1] {
            image[at] ^= 1;
            assert_eq!(run(|_, _| ()), None, "{at:#x}");
            image[at] ^= 1;
        }
    }

    #[test]
    fn arms_only_for_the_known_code_and_counts_for_a_normal_thread() {
        let mut image = image();
        let base = image.as_ptr() as usize;
        let frame = [0usize; 16];
        let (record, ctx) = searching(base, &frame);
        assert!(!enable_script_guard("other image", base));
        assert!(!enable_script_guard(TITLE_HASH, 0));
        image[BRANCH_RVA] ^= 1;
        assert!(!enable_script_guard(TITLE_HASH, base));
        image[BRANCH_RVA] ^= 1;
        assert!(!recover(&record, &mut { ctx }));
        assert!(counts().is_none());

        assert!(enable_script_guard(TITLE_HASH, base));
        assert!(recover(&record, &mut { ctx }));
        assert_eq!(counts().unwrap().0[SEARCHES], 1);
        let said = script_guard_notice().unwrap();
        assert!(said.contains("answered 1 times"), "{said}");
        // Nothing new, and nothing done once it is off.
        COUNTS[SEARCHES].store(8, Ordering::Relaxed);
        assert!(script_guard_notice().is_some());
        COUNTS[SEARCHES].store(15, Ordering::Relaxed);
        assert!(script_guard_notice().is_none());
        COUNTS[SEARCHES].store(16, Ordering::Relaxed);
        assert!(script_guard_notice().is_some());
        assert!(!enable_script_guard("other image", base));
        assert!(!recover(&record, &mut { ctx }));
    }

    #[test]
    fn null_script_list_read_advances_to_after_list_without_locks() {
        let mut image = image();
        let list_bytes = [0x3B, 0x50, 0x08, 0x73, 0x11, 0x0F, 0xAF, 0x50, 0x10];
        let after_bytes = [0x49, 0x83, 0x45, 0x00, 0xF8, 0xE9, 0x24, 0x13, 0x00, 0x00];
        image[SCRIPT_LIST_READ_RVA..][..list_bytes.len()].copy_from_slice(&list_bytes);
        image[SCRIPT_AFTER_LIST_RVA..][..after_bytes.len()].copy_from_slice(&after_bytes);
        let base = image.as_ptr() as usize;

        // Valid null list read advances Rip to SCRIPT_AFTER_LIST_RVA.
        let stack_local = [0u64, 3, 9];
        let top_local = stack_local.as_ptr() as usize + 16;
        let (rec, mut ctx) = fault(base + SCRIPT_LIST_READ_RVA, 8);
        ctx.Rax = 0;
        ctx.Rcx = stack_local.as_ptr() as u64;
        ctx.R13 = &raw const top_local as u64;
        ctx.Rsi = 0x1234;
        assert_eq!(recover_for(base, &rec, &mut ctx, Instant::now), Some(LIST_READS));
        assert_eq!(ctx.Rip as usize, base + SCRIPT_AFTER_LIST_RVA);

        // Non-zero rax, wrong fault address, non-zero stack slot, and wrong stack top are rejected.
        for (rax, addr, slot0, bad_top) in [
            (0x10, 8, 0, false),
            (0, 0x10, 0, false),
            (0, 8, 1, false),
            (0, 8, 0, true),
        ] {
            let stack_local = [slot0, 3, 9];
            let top_local = stack_local.as_ptr() as usize + if bad_top { 8 } else { 16 };
            let (rec, mut ctx) = fault(base + SCRIPT_LIST_READ_RVA, addr);
            ctx.Rax = rax;
            ctx.Rcx = stack_local.as_ptr() as u64;
            ctx.R13 = &raw const top_local as u64;
            ctx.Rsi = 0x1234;
            let before = ctx.Rip;
            assert_eq!(recover_for(base, &rec, &mut ctx, Instant::now), None);
            assert_eq!(ctx.Rip, before);
        }
        // Storm fuse (>64 / 100 ms) gives up cleanly.
        let stack_local = [0u64, 3, 9];
        let top_local = stack_local.as_ptr() as usize + 16;
        let t0 = Instant::now();
        for _ in 0..MOST {
            let (rec, mut ctx) = fault(base + SCRIPT_LIST_READ_RVA, 8);
            ctx.Rax = 0;
            ctx.Rcx = stack_local.as_ptr() as u64;
            ctx.R13 = &raw const top_local as u64;
            ctx.Rsi = 0x9999;
            assert_eq!(recover_for(base, &rec, &mut ctx, || t0), Some(LIST_READS));
        }
        let (rec, mut ctx) = fault(base + SCRIPT_LIST_READ_RVA, 8);
        ctx.Rax = 0;
        ctx.Rcx = stack_local.as_ptr() as u64;
        ctx.R13 = &raw const top_local as u64;
        ctx.Rsi = 0x9999;
        assert_eq!(recover_for(base, &rec, &mut ctx, || t0), Some(GIVEN_UP));
        // Mutated instruction bytes fail closed.
        image[SCRIPT_AFTER_LIST_RVA] ^= 1;
        let (rec, mut ctx) = fault(base + SCRIPT_LIST_READ_RVA, 8);
        ctx.Rax = 0;
        ctx.Rcx = stack_local.as_ptr() as u64;
        ctx.R13 = &raw const top_local as u64;
        ctx.Rsi = 0x7777;
        assert_eq!(recover_for(base, &rec, &mut ctx, Instant::now), None);
    }

    #[test]
    fn empty_read_answers_zero_and_cmp_flags_only_below_64k() {
        const MOV_EDX: [u8; 2] = [0x8b, 0x12]; // mov edx, [rdx]
        const CMP_EAX: [u8; 3] = [0x3b, 0x50, 0x08]; // cmp edx, [rax + 8]
        let mut image = vec![0u8; 0x100];
        image[0x20..0x22].copy_from_slice(&MOV_EDX);
        image[0x40..0x43].copy_from_slice(&CMP_EAX);
        let base = image.as_ptr() as usize;
        let sites = [
            EmptyReadSite { rva: 0x20, code: &MOV_EDX, action: EmptyReadAction::ZeroReg(EmptyReg::Rdx) },
            EmptyReadSite { rva: 0x40, code: &CMP_EAX, action: EmptyReadAction::CmpZeroReg(EmptyReg::Rdx) },
        ];

        // Valid mov read through null -> Rdx = 0, Rip += 2.
        let (rec, mut ctx) = fault(base + 0x20, 0);
        ctx.Rdx = 0xDEAD_BEEF;
        assert!(answer_empty_read(base, &sites, &rec, &mut ctx));
        assert_eq!(ctx.Rdx, 0);
        assert_eq!(ctx.Rip as usize, base + 0x22);

        // Read at >= 0x10000 is rejected.
        let (rec_hi, mut ctx_hi) = fault(base + 0x20, EMPTY_READ_LIMIT);
        ctx_hi.Rdx = 0xDEAD_BEEF;
        assert!(!answer_empty_read(base, &sites, &rec_hi, &mut ctx_hi));
        assert_eq!(ctx_hi.Rdx, 0xDEAD_BEEF);

        // Write fault is rejected.
        let (mut rec_w, mut ctx_w) = fault(base + 0x20, 0);
        rec_w.ExceptionInformation[0] = 1;
        assert!(!answer_empty_read(base, &sites, &rec_w, &mut ctx_w));

        // Cmp edx, 0 sets ZF=1 when edx == 0 and CF=0 when edx > 0.
        let (rec_c, mut ctx_c) = fault(base + 0x40, 8);
        ctx_c.Rdx = 0;
        assert!(answer_empty_read(base, &sites, &rec_c, &mut ctx_c));
        assert_ne!(ctx_c.EFlags & (1 << 6), 0); // ZF
        assert_eq!(ctx_c.Rip as usize, base + 0x43);

        let (rec_c2, mut ctx_c2) = fault(base + 0x40, 8);
        ctx_c2.Rdx = 5;
        assert!(answer_empty_read(base, &sites, &rec_c2, &mut ctx_c2));
        assert_eq!(ctx_c2.EFlags & (1 << 6), 0); // !ZF
        assert_eq!(ctx_c2.EFlags & 1, 0); // !CF
    }

    #[test]
    fn veh_site_tables_are_sorted_deduped_disjoint_and_decodable() {
        use std::collections::BTreeSet;
        use iced_x86::{Decoder, DecoderOptions, Register};

        assert_eq!(EMPTY_SITES.len(), 49);
        assert_eq!(EMPTY_SEARCH_SITES.len(), 5);
        assert_eq!(GONE_OBJECT_SITES.len(), 18);
        assert_eq!(STAND_IN_READ_SITES.len(), 9);

        for pair in EMPTY_SITES.windows(2) {
            assert!(pair[0].rva < pair[1].rva, "EMPTY_SITES unsorted/dup: {:#x} >= {:#x}", pair[0].rva, pair[1].rva);
        }
        for pair in GONE_OBJECT_SITES.windows(2) {
            assert!(pair[0].at < pair[1].at, "GONE_OBJECT_SITES unsorted/dup: {:#x} >= {:#x}", pair[0].at, pair[1].at);
        }
        for pair in STAND_IN_READ_SITES.windows(2) {
            assert!(pair[0].at < pair[1].at, "STAND_IN_READ_SITES unsorted/dup: {:#x} >= {:#x}", pair[0].at, pair[1].at);
        }

        let mut all = BTreeSet::new();
        for s in &EMPTY_SITES {
            assert!(all.insert(s.rva), "duplicate empty-read rva {:#x}", s.rva);
            let i = Decoder::new(64, s.code, DecoderOptions::NONE).decode();
            assert!(!i.is_invalid() && i.len() == s.code.len(), "bad empty-read insn {:#x}", s.rva);
        }
        for s in EMPTY_SEARCH_SITES {
            assert!(all.insert(s.at), "duplicate empty-search rva {:#x}", s.at);
            let i = Decoder::new(64, s.code, DecoderOptions::NONE).decode();
            assert!(!i.is_invalid() && i.len() <= s.code.len(), "bad empty-search insn {:#x}", s.at);
        }
        for g in GONE_OBJECT_SITES {
            assert!(all.insert(g.at), "duplicate gone-object rva {:#x}", g.at);
            for bytes in [Some(g.code), Some(g.end_code), g.or_else.map(|(_, c)| c)].into_iter().flatten() {
                let i = Decoder::new(64, bytes, DecoderOptions::NONE).decode();
                assert!(!i.is_invalid() && i.len() <= bytes.len(), "bad gone-object insn {:#x}", g.at);
            }
        }
        for v in STAND_IN_READ_SITES {
            assert!(all.insert(v.at), "duplicate stand-in rva {:#x}", v.at);
            let i = Decoder::new(64, v.code, DecoderOptions::NONE).decode();
            assert!(!i.is_invalid() && i.len() == v.code.len(), "bad stand-in insn {:#x}", v.at);
            assert_eq!(i.memory_base(), Register::RAX, "stand-in {:#x} must read through rax", v.at);
            assert_eq!(i.memory_displacement64() as usize, v.field, "stand-in {:#x} field mismatch", v.at);
        }
        assert_eq!(all.len(), 49 + 5 + 18 + 9);
    }

    #[test]
    fn audio_effect_and_late_helper_gone_sites_route_reads_and_reject_writes() {
        use iced_x86::{Decoder, DecoderOptions};

        const W37_C10_RVAS: [usize; 11] = [
            0x0007_ACF6, 0x04BA_E4FB, 0x04E5_978C, 0x04E5_984B, 0x04E5_9AE4, 0x04E5_9BCA,
            0x04EE_E4EC, 0x04EE_E543, 0x04EE_E65A, 0x04EE_E682, 0x04EE_E6ED,
        ];
        // Synthetic contiguous buffer mapping each site and continuation locally.
        for rva in W37_C10_RVAS {
            let row = GONE_OBJECT_SITES
                .iter()
                .find(|g| g.at == rva)
                .expect("W37-C10 site registered in GONE_OBJECT_SITES");
            let dec = Decoder::new(64, row.code, DecoderOptions::NONE).decode();
            assert_eq!(dec.memory_displacement64() as usize, row.reads[0], "{rva:#x}");
            assert_eq!(dec.len(), row.code.len(), "{rva:#x}");
            assert!(row.or_else.is_none(), "{rva:#x}");
            assert!(!row.end_code.windows(3).any(|w| w == [0x65, 0x48, 0x8B]), "{rva:#x}");

            const SITE_OFF: usize = 0x20;
            const END_OFF: usize = 0x60;
            let mut img = vec![0u8; 0x100];
            img[SITE_OFF..SITE_OFF + row.code.len()].copy_from_slice(row.code);
            img[END_OFF..END_OFF + row.end_code.len()].copy_from_slice(row.end_code);
            let base = img.as_ptr() as usize;
            let local = [GoneObjectRow {
                at: SITE_OFF,
                code: row.code,
                reads: row.reads,
                end: END_OFF,
                end_code: row.end_code,
                or_else: None,
            }];

            // Read through null at exact field offset routes cleanly to `end`.
            let (rec, mut ctx) = fault(resolve_rva(base, SITE_OFF), row.reads[0]);
            assert!(answer_gone_object(base, &local, &rec, &mut ctx), "{rva:#x}");
            assert_eq!(ctx.Rip as usize, resolve_rva(base, END_OFF), "{rva:#x}");

            // Writes (e.g. omitted `#1671` list writes) MUST be rejected.
            let (mut rec_w, mut ctx_w) = fault(resolve_rva(base, SITE_OFF), row.reads[0]);
            rec_w.ExceptionInformation[0] = 1;
            assert!(!answer_gone_object(base, &local, &rec_w, &mut ctx_w), "{rva:#x} write");

            // Wrong field offset rejected.
            let (rec_f, mut ctx_f) = fault(resolve_rva(base, SITE_OFF), row.reads[0] + 0x10);
            assert!(!answer_gone_object(base, &local, &rec_f, &mut ctx_f), "{rva:#x} field");

            // Mutated continuation bytes fail closed.
            img[END_OFF] ^= 1;
            let (rec_m, mut ctx_m) = fault(resolve_rva(base, SITE_OFF), row.reads[0]);
            assert!(!answer_gone_object(base, &local, &rec_m, &mut ctx_m), "{rva:#x} mutated");
        }
    }

    #[test]
    fn gone_object_sites_route_to_expected_end_and_fail_closed() {
        const SITE_A: usize = 0x20;
        const END_A: usize = 0x40;
        const ALT_A: usize = 0x60;
        const SITE_B: usize = 0x80;
        const END_B: usize = 0xA0;
        const CODE_A: [u8; 7] = [0x80, 0xBA, 0x56, 0x01, 0x00, 0x00, 0x03];
        const END_CODE_A: [u8; 5] = [0xE8, 0x17, 0x01, 0x00, 0x00];
        const ALT_CODE_A: [u8; 4] = [0x90, 0x48, 0x83, 0xC4];
        const CODE_B: [u8; 4] = [0x48, 0x8B, 0x58, 0x08];
        const END_CODE_B: [u8; 4] = [0x48, 0x83, 0xC4, 0x28];

        let mut img = vec![0u8; 0x100];
        img[SITE_A..SITE_A + CODE_A.len()].copy_from_slice(&CODE_A);
        img[END_A..END_A + END_CODE_A.len()].copy_from_slice(&END_CODE_A);
        img[ALT_A..ALT_A + ALT_CODE_A.len()].copy_from_slice(&ALT_CODE_A);
        img[SITE_B..SITE_B + CODE_B.len()].copy_from_slice(&CODE_B);
        img[END_B..END_B + END_CODE_B.len()].copy_from_slice(&END_CODE_B);
        let base = img.as_ptr() as usize;

        let sites = [
            GoneObjectRow {
                at: SITE_A,
                code: &CODE_A,
                reads: &[0x156],
                end: END_A,
                end_code: &END_CODE_A,
                or_else: Some((ALT_A, &ALT_CODE_A)),
            },
            GoneObjectRow {
                at: SITE_B,
                code: &CODE_B,
                reads: &[0x08, 0x0A],
                end: END_B,
                end_code: &END_CODE_B,
                or_else: None,
            },
        ];

        // eax == 0 -> primary end; eax != 0 -> or_else continuation.
        let (rec, mut ctx) = fault(resolve_rva(base, SITE_A), 0x156);
        ctx.Rax = 0;
        assert!(answer_gone_object(base, &sites, &rec, &mut ctx));
        assert_eq!(ctx.Rip as usize, resolve_rva(base, END_A));

        let (rec, mut ctx) = fault(resolve_rva(base, SITE_A), 0x156);
        ctx.Rax = 1;
        assert!(answer_gone_object(base, &sites, &rec, &mut ctx));
        assert_eq!(ctx.Rip as usize, resolve_rva(base, ALT_A));

        // Multi-address site accepts 0x8 and 0xA, rejects 0x18 and writes.
        for addr in [0x08, 0x0A] {
            let (rec, mut ctx) = fault(resolve_rva(base, SITE_B), addr);
            assert!(answer_gone_object(base, &sites, &rec, &mut ctx));
            assert_eq!(ctx.Rip as usize, resolve_rva(base, END_B));
        }
        let (rec_bad, mut ctx_bad) = fault(resolve_rva(base, SITE_B), 0x18);
        assert!(!answer_gone_object(base, &sites, &rec_bad, &mut ctx_bad));

        // Mutated continuation bytes fail closed.
        img[END_B] ^= 1;
        let (rec_mut, mut ctx_mut) = fault(resolve_rva(base, SITE_B), 0x08);
        assert!(!answer_gone_object(base, &sites, &rec_mut, &mut ctx_mut));
    }

    #[test]
    fn stand_in_sites_redirect_rax_without_advancing_rip() {
        const SITE_ZERO: usize = 0x20;
        const SITE_BOX: usize = 0x40;
        const CODE_ZERO: [u8; 6] = [0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00];
        const CODE_BOX: [u8; 4] = [0xC5, 0xF8, 0x28, 0x08];

        let mut img = vec![0u8; 0x80];
        img[SITE_ZERO..SITE_ZERO + CODE_ZERO.len()].copy_from_slice(&CODE_ZERO);
        img[SITE_BOX..SITE_BOX + CODE_BOX.len()].copy_from_slice(&CODE_BOX);
        let base = img.as_ptr() as usize;

        let sites = [
            StandInReadRow {
                at: SITE_ZERO,
                code: &CODE_ZERO,
                holds: 0,
                field: 0x0E5D,
                kind: StandInKind::Zeros,
            },
            StandInReadRow {
                at: SITE_BOX,
                code: &CODE_BOX,
                holds: 0x70,
                field: 0,
                kind: StandInKind::EmptyBox,
            },
        ];

        let (rec, mut ctx) = fault(resolve_rva(base, SITE_ZERO), 0x0E5D);
        ctx.Rax = 0;
        assert!(answer_stand_in(base, &sites, &rec, &mut ctx));
        assert_eq!(ctx.Rip as usize, resolve_rva(base, SITE_ZERO));
        assert_ne!((ctx.Rax as usize) + 0x0E5D, 0);
        // SAFETY: `ctx.Rax` points to our static `STAND_IN_ZEROS` buffer.
        assert_eq!(unsafe { (((ctx.Rax as usize) + 0x0E5D) as *const u8).read() }, 0);

        // Wrong `rax` value is rejected.
        let (rec_wrong, mut ctx_wrong) = fault(resolve_rva(base, SITE_ZERO), 0x0E5D);
        ctx_wrong.Rax = 8;
        assert!(!answer_stand_in(base, &sites, &rec_wrong, &mut ctx_wrong));

        // EmptyBox stand-in is 16-byte aligned and has `min > max`.
        let (rec_box, mut ctx_box) = fault(resolve_rva(base, SITE_BOX), 0x70);
        ctx_box.Rax = 0x70;
        assert!(answer_stand_in(base, &sites, &rec_box, &mut ctx_box));
        assert_eq!(ctx_box.Rip as usize, resolve_rva(base, SITE_BOX));
        assert_eq!(ctx_box.Rax % 16, 0);
        // SAFETY: `ctx_box.Rax` points to `STAND_IN_EMPTY_BOX`.
        let box_vals = unsafe { std::slice::from_raw_parts(ctx_box.Rax as *const f32, 8) };
        assert!((0..3).all(|k| box_vals[k] > box_vals[k + 4]));
    }
}

/// Windows leaves `[0, 0x10000)` unmapped; only faults below this bound are
/// eligible for empty-read recovery (`02-larpcity 797c7e0f5 #1415`, GPL-3.0-or-later).
pub const EMPTY_READ_LIMIT: usize = 0x1_0000;

/// Target GPR for parameterized script empty-read recovery (`02-larpcity #1415`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyReg {
    Rax,
    Rcx,
    Rdx,
}

/// Effect of a verified interpreter read-through-null instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyReadAction {
    ZeroReg(EmptyReg),
    CmpZeroReg(EmptyReg),
}

/// One verified read-through-null site supplied by `larp-titledb`
/// (keeps zero raw RVAs outside `larp-titledb`).
#[derive(Debug, Clone, Copy)]
pub struct EmptyReadSite {
    pub rva: usize,
    pub code: &'static [u8],
    pub action: EmptyReadAction,
}

static EMPTY_READ_COUNT: AtomicU64 = AtomicU64::new(0);
static GONE_OBJECT_COUNT: AtomicU64 = AtomicU64::new(0);
/// Cached once in [`enable_script_guard`] so VEH never calls `std::env::var_os`.
static EMPTY_READS_DISABLED: AtomicBool = AtomicBool::new(false);

/// Aligned read-only stand-in backing memory for `#1633` null-read retries.
#[repr(C, align(64))]
struct StandInBuf<const N: usize>([f32; N]);

static STAND_IN_ZEROS: StandInBuf<{ STAND_IN_ZEROS_BYTES / 4 }> =
    StandInBuf([0.0; STAND_IN_ZEROS_BYTES / 4]);
static STAND_IN_EMPTY_BOX: StandInBuf<16> = StandInBuf([
    1.0, 1.0, 1.0, 0.0,
    -1.0, -1.0, -1.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
]);

/// Total script empty reads, empty searches, and gone-object reads answered across the process.
pub fn empty_read_count() -> u64 {
    EMPTY_READ_COUNT.load(Ordering::Relaxed)
}

/// Total `#1633` gone-object and stand-in null reads answered across the process.
pub fn gone_object_count() -> u64 {
    GONE_OBJECT_COUNT.load(Ordering::Relaxed)
}

#[inline]
fn stand_in_addr(kind: StandInKind) -> usize {
    match kind {
        StandInKind::Zeros => (&raw const STAND_IN_ZEROS) as usize,
        StandInKind::EmptyBox => (&raw const STAND_IN_EMPTY_BOX) as usize,
    }
}

fn reg_get(ctx: &CONTEXT, reg: EmptyReg) -> u64 {
    match reg {
        EmptyReg::Rax => ctx.Rax,
        EmptyReg::Rcx => ctx.Rcx,
        EmptyReg::Rdx => ctx.Rdx,
    }
}

fn reg_zero(ctx: &mut CONTEXT, reg: EmptyReg) {
    match reg {
        EmptyReg::Rax => ctx.Rax = 0,
        EmptyReg::Rcx => ctx.Rcx = 0,
        EmptyReg::Rdx => ctx.Rdx = 0,
    }
}

/// Answers a verified read-through-null access violation below [`EMPTY_READ_LIMIT`]
/// from a `larp-titledb`-supplied table sorted ascending by `rva`
/// (`02-larpcity 797c7e0f5 #1415` / `WL-B06`).
/// Rejects writes, execute faults, faults `>= 0x10000`, and mismatched code bytes.
/// Lock-free, allocation-free, and log-free for VEH safety.
pub fn answer_empty_read(
    base: usize,
    sites: &[EmptyReadSite],
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
) -> bool {
    if EMPTY_READS_DISABLED.load(Ordering::Relaxed)
        || fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters < 2
        || fault.ExceptionInformation[0] != 0
        || fault.ExceptionInformation[1] >= EMPTY_READ_LIMIT
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return false;
    }
    let rva = (ctx.Rip as usize).wrapping_sub(base);
    let Ok(idx) = sites.binary_search_by_key(&rva, |s| s.rva) else {
        return false;
    };
    let site = &sites[idx];
    let len = site.code.len();
    if len == 0 || len > 15 || !verify_live_bytes(base, rva, site.code) {
        return false;
    }
    match site.action {
        EmptyReadAction::ZeroReg(r) => reg_zero(ctx, r),
        EmptyReadAction::CmpZeroReg(r) => {
            // Update CF(0), PF(2), AF(4), ZF(6), SF(7), OF(11) for `cmp reg32, 0`.
            let v = reg_get(ctx, r) as u32;
            const CMP_MASK: u32 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 11);
            let mut flags = ctx.EFlags & !CMP_MASK;
            if v == 0 {
                flags |= 1 << 6; // ZF
            }
            if (v as i32) < 0 {
                flags |= 1 << 7; // SF
            }
            if (v & 0xFF).count_ones() % 2 == 0 {
                flags |= 1 << 2; // PF
            }
            ctx.EFlags = flags;
        }
    }
    ctx.Rip = ctx.Rip.wrapping_add(len as u64);
    EMPTY_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

/// Answers the 5 verified empty-result searches from `02-larpcity #1415`
/// (`EMPTY_SEARCH_SITES` in `larp-titledb::w22_b2`) by jumping to each
/// function's own "nothing found" epilogue after verifying live code bytes.
/// Lock-free, allocation-free, and log-free for VEH safety.
fn answer_empty_search(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    if EMPTY_READS_DISABLED.load(Ordering::Relaxed)
        || fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters < 2
        || fault.ExceptionInformation[0] != 0
        || fault.ExceptionInformation[1] >= EMPTY_READ_LIMIT
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return false;
    }
    let rva = (ctx.Rip as usize).wrapping_sub(base);
    let Some(site) = EMPTY_SEARCH_SITES.iter().find(|s| s.at == rva) else {
        return false;
    };
    if fault.ExceptionInformation[1] != site.field {
        return false;
    }
    if !verify_live_bytes(base, site.at, site.code)
        || !verify_live_bytes(base, site.end, site.end_code)
    {
        return false;
    }
    if let Some((rsp_off, callers)) = site.callers {
        let Some(ret_addr) = (ctx.Rsp as usize).checked_add(rsp_off).and_then(word) else {
            return false;
        };
        let call_rva = ret_addr.wrapping_sub(base).wrapping_sub(5);
        if !callers.contains(&call_rva) {
            return false;
        }
    }
    ctx.Rip = resolve_rva(base, site.end) as u64;
    EMPTY_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

/// Answers the 18 verified read-only gone-object reads from `02-larpcity 3a4cf54bd #1633`
/// and `8644d7615 #1671` (`sites` sorted ascending by `at`) by jumping to the verified skip continuation.
/// List writes are strictly omitted. Lock-free, allocation-free, and log-free for VEH safety.
pub fn answer_gone_object(
    base: usize,
    sites: &[GoneObjectRow],
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
) -> bool {
    if EMPTY_READS_DISABLED.load(Ordering::Relaxed)
        || fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters < 2
        || fault.ExceptionInformation[0] != 0
        || fault.ExceptionInformation[1] >= EMPTY_READ_LIMIT
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return false;
    }
    let address = fault.ExceptionInformation[1];
    let rva = (ctx.Rip as usize).wrapping_sub(base);
    let Ok(idx) = sites.binary_search_by_key(&rva, |s| s.at) else {
        return false;
    };
    let site = &sites[idx];
    if !site.reads.contains(&address)
        || !verify_live_bytes(base, site.at, site.code)
        || !verify_live_bytes(base, site.end, site.end_code)
    {
        return false;
    }
    let target_end = match site.or_else {
        Some((alt_end, alt_code)) => {
            if !verify_live_bytes(base, alt_end, alt_code) {
                return false;
            }
            if (ctx.Rax as u32) != 0 { alt_end } else { site.end }
        }
        None => site.end,
    };
    ctx.Rip = resolve_rva(base, target_end) as u64;
    EMPTY_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    GONE_OBJECT_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

/// Answers the 9 verified stand-in null reads from `02-larpcity 3a4cf54bd #1633`
/// (`sites` sorted ascending by `at`) by pointing `rax` at an aligned read-only
/// zero or empty-box stand-in so the faulting read retries cleanly.
/// Lock-free, allocation-free, and log-free for VEH safety.
pub fn answer_stand_in(
    base: usize,
    sites: &[StandInReadRow],
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
) -> bool {
    if EMPTY_READS_DISABLED.load(Ordering::Relaxed)
        || fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters < 2
        || fault.ExceptionInformation[0] != 0
        || fault.ExceptionInformation[1] >= EMPTY_READ_LIMIT
        || fault.ExceptionAddress as usize != ctx.Rip as usize
    {
        return false;
    }
    let address = fault.ExceptionInformation[1];
    let rva = (ctx.Rip as usize).wrapping_sub(base);
    let Ok(idx) = sites.binary_search_by_key(&rva, |s| s.at) else {
        return false;
    };
    let site = &sites[idx];
    if (ctx.Rax as usize) != site.holds
        || address != site.holds.wrapping_add(site.field)
        || !verify_live_bytes(base, site.at, site.code)
    {
        return false;
    }
    ctx.Rax = stand_in_addr(site.kind) as u64;
    EMPTY_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    GONE_OBJECT_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

fn verify_live_bytes(base: usize, rva: usize, expected: &[u8]) -> bool {
    let len = expected.len();
    if len == 0 || len > 32 {
        return false;
    }
    let Some(addr) = base.checked_add(rva) else {
        return false;
    };
    let mut live = [0u8; 32];
    let mut copied = 0;
    // SAFETY: OS validates readability of `addr..addr+len` via `ReadProcessMemory`.
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const _,
            live.as_mut_ptr().cast(),
            len,
            &mut copied,
        )
    };
    ok != 0 && copied == len && &live[..len] == expected
}
