//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.

mod insertq_thunk;

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The answers a remembered next page gives before it is forgotten, so that
/// a page freed or protected meanwhile does not stay readable for long (`#4362`).
const ANSWER_USES: u32 = 4096;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    /// The title's pointer-register zeroing loop (`LARP_CLZERO_PTR_LOOP`,
    /// `eyyun #1386` / `30-port-gellhorn`, GPL-3.0): `mov rax, ptr; add ptr, 0x40;
    /// clzero; cmp ptr, limit; jb start`.
    ZeroLoopPtr {
        ptr: usize,
        limit: usize,
        start: u64,
        after: u64,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// A short jump where an instruction faulted: another thread put it over
    /// a `clwb` ([`jump_over`]) after this one faulted on it, so the thread
    /// resumes at the same address. Only the jump that function writes
    /// counts: two bytes, to the end of an instruction a `clwb` can be.
    Replaced,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::ZeroLoopPtr { .. } => ("clzero pointer loop", 1 << 10),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced clwb", 1 << 9),
        }
    }
}

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::PtrLoop { ptr, limit, start, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoopPtr { ptr, limit, start, after: next }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        // What replaces a wait or a zeroing loop (`LARP_PATCH_*=1`): another
        // thread wrote it after this one faulted on the old bytes.
        Code::Jmp_rel32_64 | Code::Pause if patches_live() => Some(Op::Replaced),
        Code::Nop_rm32 if ins.len() == 3 && patches_live() => Some(Op::Replaced),
        _ => None,
    };
    Decoded { op, next, short }
}

/// The title's zeroing loop at `ip` ([`Op::ZeroLoop`]), from its bytes
/// `bytes`: its limit register's number and the address after its `jb`
/// (`crate::zeroloops`, which puts stores of ours in its place).
pub(crate) fn zero_loop_at(bytes: &[u8], ip: u64) -> Option<(usize, u64)> {
    match classify(bytes, ip) {
        Decoded { op: Some(Op::ZeroLoop { limit }), next, short: false } => Some((limit, next)),
        _ => None,
    }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    /// Pointer-register zeroing loop (`mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb start`).
    PtrLoop {
        ptr: usize,
        limit: usize,
        start: u64,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(first) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        first.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && first.op0_kind() == OpKind::Register
        && first.op0_register() == Register::RAX
        && first.try_immediate(1).is_ok_and(|v| v == LINE);
    if adds {
        let Some(cmp) = next() else {
            return Tail::Short;
        };
        let limit = match cmp.code() {
            Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
                if cmp.op0_kind() == OpKind::Register
                    && cmp.op1_kind() == OpKind::Register
                    && cmp.op0_register() == Register::RAX
                    && cmp.op1_register() != Register::RAX =>
            {
                gpr_number(cmp.op1_register())
            }
            _ => None,
        };
        let Some(limit) = limit else { return Tail::Not };
        let Some(jb) = next() else { return Tail::Short };
        return if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
            Tail::Loop {
                limit,
                end: jb.next_ip(),
            }
        } else {
            Tail::Not
        };
    }
    // Second Intel `clzero` loop shape (`eyyun #1386` / `30-port-gellhorn`):
    // `mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb start`.
    let cmp_regs = match first.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if first.op0_kind() == OpKind::Register
                && first.op1_kind() == OpKind::Register
                && first.op0_register() != Register::RAX
                && first.op0_register() != Register::RSP
                && first.op1_register() != Register::RAX
                && first.op1_register() != Register::RSP
                && first.op0_register() != first.op1_register() =>
        {
            gpr_number(first.op0_register()).zip(gpr_number(first.op1_register()))
        }
        _ => None,
    };
    let Some((ptr, limit)) = cmp_regs else {
        return Tail::Not;
    };
    let Some(jb) = next() else {
        return Tail::Short;
    };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) {
        let start = jb.near_branch_target();
        let back = at.wrapping_sub(start);
        if (7..=10).contains(&back) {
            return Tail::PtrLoop {
                ptr,
                limit,
                start,
                end: jb.next_ip(),
            };
        }
    }
    Tail::Not
}

/// Verifies that the `[start..rip]` prologue before `clzero` is exactly
/// `mov rax, ptr; add ptr, 0x40`.
fn ptr_loop_head(head: &[u8], start: u64, ptr: usize) -> bool {
    let mut decoder = Decoder::with_ip(64, head, start, DecoderOptions::NONE);
    let mov = decoder.decode();
    if decoder.last_error() != DecoderError::None {
        return false;
    }
    let is_mov = matches!(mov.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        && mov.op0_kind() == OpKind::Register
        && mov.op1_kind() == OpKind::Register
        && mov.op0_register() == Register::RAX
        && gpr_number(mov.op1_register()) == Some(ptr);
    if !is_mov {
        return false;
    }
    let add = decoder.decode();
    if decoder.last_error() != DecoderError::None {
        return false;
    }
    let is_add = matches!(add.code(), Code::Add_rm64_imm8 | Code::Add_rm64_imm32)
        && add.op0_kind() == OpKind::Register
        && gpr_number(add.op0_register()) == Some(ptr)
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    is_add && add.next_ip() == start + head.len() as u64
}

fn clzero_ptr_loop_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_CLZERO_PTR_LOOP").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Confirms a decoded `Op::ZeroLoopPtr` by inspecting the `[start..rip]` bytes
/// on the same code page; falls back to plain `Op::Clzero` otherwise.
#[cfg(windows)]
unsafe fn ptr_loop_or_clzero(op: Op, rip: u64, end: u64) -> (Op, u64) {
    let Op::ZeroLoopPtr { ptr, start, after, .. } = op else {
        return (op, end);
    };
    if clzero_ptr_loop_on()
        && start < rip
        && (start & !(PAGE - 1)) == (rip & !(PAGE - 1))
    {
        let len = (rip - start) as usize;
        if (7..=10).contains(&len) {
            let mut head = [0u8; 10];
            // SAFETY: `[start..rip]` lies inside the same fetched executable page as `rip`.
            unsafe { std::ptr::copy_nonoverlapping(start as *const u8, head.as_mut_ptr(), len) };
            if ptr_loop_head(&head[..len], start, ptr) {
                return (op, end);
            }
        }
    }
    (Op::Clzero { addr32: false }, after)
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); 4],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); 4],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, whether that page is readable, and the answers left
/// (0: the slot is empty, `#4362`).
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [(u64, bool, u32); 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [(0, false, 0); 4],
        next: 0,
    };

    fn get(&mut self, at: u64) -> Option<bool> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(a, _, uses)| *uses > 0 && *a == at)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (at, readable, ANSWER_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::Cell<Regions> = const { std::cell::Cell::new(Regions::EMPTY) };
    /// The last run of resident, writable pages `resident_writable_end` gave
    /// (`#4991`): `(start, end, uses_left)`.
    static RUN: std::cell::Cell<(u64, u64, u32)> = const { std::cell::Cell::new((0, 0, 0)) };
    static ANSWERS: std::cell::Cell<Answers> = const { std::cell::Cell::new(Answers::EMPTY) };
}

/// `QueryWorkingSetEx` answers that gave a resident writable run vs misses (`#4991`).
#[cfg(windows)]
static RESIDENT_ANSWERS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static RESIDENT_MISSES: AtomicU64 = AtomicU64::new(0);

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing a `clwb` / `clzero` / `monitorx` / `mwaitx` instruction.
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);
/// Odd epoch while an atomic instruction patch is being written (`08-victory-xmem 16fbb96`),
/// plus the published replacements so concurrent `#UD` faults resume cleanly after a race.
#[cfg(windows)]
static PATCH_EPOCH: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static PATCHED_SITES: std::sync::Mutex<Vec<(u64, Vec<u8>)>> = std::sync::Mutex::new(Vec::new());

/// Lock-free seqlock snapshot of `n <= WINDOW` readable bytes at `rip` (`16fbb96`).
/// Avoids decoding a torn instruction while another thread writes an atomic patch.
///
/// # Safety
/// `n <= WINDOW` readable bytes exist at `rip`.
#[cfg(windows)]
#[inline]
unsafe fn code_snapshot(rip: u64, n: usize) -> [u8; WINDOW] {
    use std::sync::atomic::Ordering::Acquire;
    let mut snapshot = [0u8; WINDOW];
    if n >= 16 {
        let before = PATCH_EPOCH.load(Acquire);
        if before & 1 == 0 {
            let bits: std::arch::x86_64::__m128i;
            // SAFETY: unaligned 16-byte load within checked readable window.
            unsafe {
                std::arch::asm!(
                    "movdqu {bits}, xmmword ptr [{rip}]",
                    bits = lateout(xmm_reg) bits,
                    rip = in(reg) rip as usize,
                    options(nostack, preserves_flags),
                );
            }
            // SAFETY: `__m128i` is 16 bytes; copy tail bytes (`16..n`) while
            // still inside the seqlock read window.
            let first16: [u8; 16] = unsafe { std::mem::transmute(bits) };
            snapshot[..16].copy_from_slice(&first16);
            if n > 16 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (rip as *const u8).add(16),
                        snapshot.as_mut_ptr().add(16),
                        n - 16,
                    );
                }
            }
            if PATCH_EPOCH.load(Acquire) == before {
                return snapshot;
            }
        }
    }
    let _sites = PATCHED_SITES.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: caller guarantees `n <= WINDOW` readable bytes at `rip`.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, snapshot.as_mut_ptr(), n) };
    snapshot
}

#[cfg(windows)]
fn was_patched(at: u64, code: &[u8]) -> bool {
    if !matches!(code.first(), Some(0xeb | 0xe9))
        && !code.starts_with(&[0x0f, 0x1f, 0x00])
        && !code.starts_with(&[0xf3, 0x90, 0x90])
    {
        return false;
    }
    let sites = PATCHED_SITES.lock().unwrap_or_else(|e| e.into_inner());
    sites.iter().any(|(site, bytes)| *site == at && code.starts_with(bytes))
}

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    let mut bytes = unsafe { code_snapshot(rip, room) };
    let mut valid_len = room;
    let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
    if decoded.short && room < WINDOW && next_page_readable(rip) {
        // SAFETY: the rest of the window lies in the page after `Rip`'s,
        // which Windows said is readable.
        bytes = unsafe { code_snapshot(rip, WINDOW) };
        valid_len = WINDOW;
        decoded = classify(&bytes, rip);
    }
    let Some(op) = decoded.op else {
        // Another thread may have patched this site to a jump/NOP/SSE2 thunk while we faulted (`16fbb96`).
        let slice = bytes.get(..valid_len).unwrap_or(&[]);
        return if insertq_thunk::resumes(rip) || was_patched(rip, slice) { -1 } else { 0 };
    };
    // SAFETY: `rip` is the faulting executable address just fetched by the CPU.
    let (op, next) = unsafe { ptr_loop_or_clzero(op, rip, decoded.next) };
    let len = (next.wrapping_sub(rip) as usize).min(WINDOW);
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, next, bytes.get(..len).unwrap_or(&[])) } {
        return 0;
    }
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::debug!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        tracing::debug!(
            emulated = count,
            memory_queries = QUERIES.load(Relaxed),
            zeroed_mib = ZEROED.load(Relaxed) >> 20,
            "console instructions"
        );
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it. False when it
/// cannot be done (memory that may not be written), `ctx` then unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64, code: &[u8]) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_none() {
                return false;
            }
            // SAFETY: the line lies in a region Windows said is writable
            // (lines are aligned, regions are whole pages).
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
        }
        Op::ZeroLoop { limit } => {
            let Some(limit) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            if PATCH_CLZERO.load(Relaxed) == LIVE {
                // SAFETY: the title's code, where the loop's `clzero` just faulted.
                unsafe { patch_clzero(ctx.Rip, code) };
            }
            // SAFETY: forwarded from the caller.
            return unsafe { zero(ctx, limit, next) };
        }
        Op::ZeroLoopPtr { ptr, limit, start, after } => {
            if PATCH_CLZERO.load(Relaxed) == LIVE {
                // SAFETY: `start..next` is the verified pointer-register `clzero` loop in mapped title code.
                unsafe { patch_clzero_ptr(start, next) };
            }
            // SAFETY: forwarded from the caller.
            return unsafe { zero_ptr(ctx, ptr, limit, start, after, next) };
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx => {
            if PATCH_WAITS.load(Relaxed) == LIVE {
                // SAFETY: the title's code, where `monitorx` just faulted.
                unsafe { patch_wait(op, ctx.Rip, code) };
            }
        }
        Op::Mwaitx => {
            if PATCH_WAITS.load(Relaxed) == LIVE {
                // SAFETY: the title's code, where `mwaitx` just faulted.
                unsafe { patch_wait(op, ctx.Rip, code) };
            }
            std::hint::spin_loop();
        }
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            if let Field::Immediate { len, index } = field {
                // SAFETY: the instruction the processor ran, ending at `next`.
                unsafe { insertq_thunk::patch_extrq(ctx.Rip, next, dst, len, index) };
            }
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            if let Field::Immediate { len, index } = field {
                // SAFETY: the instruction the processor ran, ending at `next`.
                unsafe { insertq_thunk::patch(ctx.Rip, next, dst, src, len, index) };
            }
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// Emulates `mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb start`
/// (`LARP_CLZERO_PTR_LOOP`, `eyyun #1386` / `30-port-gellhorn`, GPL-3.0).
#[cfg(windows)]
unsafe fn zero_ptr(ctx: &mut CONTEXT, ptr_reg: usize, limit_reg: usize, start: u64, after: u64, end: u64) -> bool {
    let Some(mut p) = gpr(ctx, ptr_reg).map(|r| *r) else {
        return false;
    };
    let Some(limit) = gpr(ctx, limit_reg).map(|r| *r) else {
        return false;
    };
    let first_line = ctx.Rax & !(LINE - 1);
    if writable_end(first_line).is_none() {
        return false;
    }
    // SAFETY: `first_line` lies in a writable page.
    unsafe { std::ptr::write_bytes(first_line as *mut u8, 0, LINE as usize) };
    let mut zeroed = LINE;
    if p >= limit {
        // The `cmp ptr, limit; jb start` falls through after this single line.
        ZEROED.fetch_add(zeroed, Relaxed);
        ctx.Rip = after;
        return true;
    }
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = p & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            break;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(p, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` cache lines fit in the checked writable region.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax.wrapping_sub(LINE);
        p = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    if let Some(r) = gpr(ctx, ptr_reg) {
        *r = p;
    }
    if let Some(f) = flags {
        ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | f;
        ctx.Rip = if done { end } else { start };
    } else {
        ctx.Rip = after;
    }
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

#[cfg(windows)]
const SHARED_SLOTS: usize = 8;
#[cfg(windows)]
const SHARED_LIFE: std::time::Duration = std::time::Duration::from_secs(2);
#[cfg(windows)]
const REFRESH_AGE: std::time::Duration = std::time::Duration::from_millis(400);
#[cfg(windows)]
const REFRESH_TURN: std::time::Duration = std::time::Duration::from_millis(100);
#[cfg(windows)]
const REFRESH_IDLE: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(windows)]
#[derive(Clone, Copy)]
struct SharedRegion {
    start: u64,
    end: u64,
    at: Option<std::time::Instant>,
    used: Option<std::time::Instant>,
}

#[cfg(windows)]
static SHARED: std::sync::Mutex<([SharedRegion; SHARED_SLOTS], usize)> = std::sync::Mutex::new((
    [SharedRegion { start: 0, end: 0, at: None, used: None }; SHARED_SLOTS],
    0,
));
#[cfg(windows)]
static SHARED_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static REFRESHED: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static REFRESH_US: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
fn shared_off(said: Option<&str>) -> bool {
    said.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
}

#[cfg(windows)]
fn shared_regions_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !shared_off(std::env::var("LARP_CLZERO_SHARED_REGIONS").ok().as_deref()))
}

#[cfg(windows)]
fn refresh_off(said: Option<&str>) -> bool {
    said.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
}

#[cfg(windows)]
fn host_has_clzero() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // AMD extended leaf 0x8000_0008 EBX bit 0 = CLZERO.
        let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
        max_ext >= 0x8000_0008 && (core::arch::x86_64::__cpuid_count(0x8000_0008, 0).ebx & 1) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(windows)]
fn shared_find(at: u64) -> Option<(u64, u64)> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    shared.0.iter_mut().find_map(|r| {
        let fresh = r.at.is_some_and(|t| now.saturating_duration_since(t) < SHARED_LIFE);
        (fresh && r.start <= at && at < r.end).then(|| {
            r.used = Some(now);
            SHARED_HITS.fetch_add(1, Relaxed);
            (r.start, r.end)
        })
    })
}

#[cfg(windows)]
fn shared_put(start: u64, end: u64) {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let (slots, next) = &mut *shared;
    if let Some(slot) = slots.iter_mut().find(|r| r.start == start) {
        *slot = SharedRegion { start, end, at: Some(now), used: Some(now) };
        return;
    }
    let i = *next;
    slots[i] = SharedRegion { start, end, at: Some(now), used: Some(now) };
    *next = (i + 1) % SHARED_SLOTS;
}

#[cfg(windows)]
fn refresh_due(
    now: std::time::Instant,
    at: Option<std::time::Instant>,
    used: Option<std::time::Instant>,
) -> bool {
    let age = |t: std::time::Instant| now.saturating_duration_since(t);
    at.is_some_and(|t| age(t) >= REFRESH_AGE && age(t) < SHARED_LIFE)
        && used.is_some_and(|t| age(t) < REFRESH_IDLE)
}

#[cfg(windows)]
fn refreshed(
    slots: &mut [SharedRegion],
    start: u64,
    asked: std::time::Instant,
    answer: Option<(u64, u64)>,
) {
    for slot in slots.iter_mut().filter(|r| r.start == start && r.at.is_some_and(|t| t < asked)) {
        match answer {
            Some((s, end)) if s == start => {
                slot.end = end;
                slot.at = Some(asked);
            }
            _ => slot.at = None,
        }
    }
}

/// Off-thread refresh of shared writable regions on non-`clzero` CPUs
/// (`104-favela cdb9656` / `FAVELA-42`, `LARP_CLZERO_REFRESH=0|off` disables).
#[cfg(windows)]
fn start_refresher() {
    if refresh_off(std::env::var("LARP_CLZERO_REFRESH").ok().as_deref())
        || !shared_regions_on()
        || host_has_clzero()
    {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("clzero-refresh".into()).spawn(|| loop {
            std::thread::sleep(REFRESH_TURN);
            let now = std::time::Instant::now();
            let due: [Option<u64>; SHARED_SLOTS] = {
                let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
                std::array::from_fn(|i| {
                    shared.0.get(i).filter(|r| refresh_due(now, r.at, r.used)).map(|r| r.start)
                })
            };
            for start in due.into_iter().flatten() {
                let asked = std::time::Instant::now();
                // Lock is NOT held across VirtualQuery's page walk.
                let answer = ask(start).and_then(|info| writable_region(&info));
                REFRESHED.fetch_add(1, Relaxed);
                REFRESH_US.fetch_add(asked.elapsed().as_micros() as u64, Relaxed);
                let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
                refreshed(&mut shared.0, start, asked, answer);
            }
        });
        tracing::info!(
            started = spawned.is_ok(),
            "console instructions: shared writable regions refresh off title threads (LARP_CLZERO_SHARED_REGIONS/LARP_CLZERO_REFRESH=0 disables)"
        );
    });
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    ask(at)
}

#[cfg(windows)]
fn ask(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

#[cfg(windows)]
fn writable_region(info: &MEMORY_BASIC_INFORMATION) -> Option<(u64, u64)> {
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    Some((start, start.saturating_add(info.RegionSize as u64)))
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable: committed, read-write or execute-read-write (a
/// caching modifier aside; a guard page is not). Asks Windows only when the
/// thread and shared cache remember no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| {
        let mut regions = r.get();
        let end = regions.find(at);
        r.set(regions);
        end
    });
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let in_run = RUN.try_with(|r| {
        let (start, end, uses) = r.get();
        let inside = uses > 0 && start <= at && at < end;
        if inside {
            r.set((start, end, uses - 1));
        }
        inside.then_some(end)
    });
    if let Ok(Some(end)) = in_run {
        return Some(end);
    }
    if let Some(end) = resident_writable_end(at) {
        let _ = RUN.try_with(|r| r.set((at & !(PAGE - 1), end, REGION_USES)));
        return Some(end);
    }
    let shared = shared_regions_on();
    if shared && let Some((start, end)) = shared_find(at) {
        let _ = REGIONS.try_with(|r| {
            let mut regions = r.get();
            regions.remember(start, end);
            r.set(regions);
        });
        return Some(end);
    }
    let info = query(at)?;
    let (start, end) = writable_region(&info)?;
    if shared {
        shared_put(start, end);
    }
    let _ = REGIONS.try_with(|r| {
        let mut regions = r.get();
        regions.remember(start, end);
        r.set(regions);
    });
    Some(end)
}

/// Pages [`resident_writable_end`] asks about at once (`02-larpcity #4991`).
#[cfg(windows)]
const RESIDENT_ASK: usize = 64;

/// Fast non-walking working-set query (`QueryWorkingSetEx`, `#4991`): avoids
/// `VirtualQuery`'s 1-18 ms region walk on large title heaps for resident RW pages.
#[cfg(windows)]
fn resident_writable_end(at: u64) -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    let first = at & !(PAGE - 1);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; RESIDENT_ASK] = unsafe { std::mem::zeroed() };
    for (i, entry) in info.iter_mut().enumerate() {
        entry.VirtualAddress = first.wrapping_add(i as u64 * PAGE) as *mut _;
    }
    // SAFETY: `RESIDENT_ASK` entries of the size given; our own process.
    let asked = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            info.as_mut_ptr().cast(),
            std::mem::size_of_val(&info) as u32,
        )
    } != 0;
    let run = if asked {
        info.iter()
            // SAFETY: plain data the query filled in.
            .take_while(|entry| resident_writable(unsafe { entry.VirtualAttributes.Flags } as u64))
            .count() as u64
    } else {
        0
    };
    let counter = if run > 0 { &RESIDENT_ANSWERS } else { &RESIDENT_MISSES };
    counter.fetch_add(1, Relaxed);
    (run > 0).then(|| first + run * PAGE)
}

/// Whether a `QueryWorkingSetEx` answer is a resident page whose protection
/// (bits 4-14) is RW or ERW (ignoring NOCACHE/WRITECOMBINE).
fn resident_writable(flags: u64) -> bool {
    const RW: u32 = 0x04;
    const ERW: u32 = 0x40;
    const NOCACHE_WRITECOMBINE: u32 = 0x200 | 0x400;
    let protect = ((flags >> 4) & 0x7ff) as u32 & !NOCACHE_WRITECOMBINE;
    flags & 1 != 0 && (protect == RW || protect == ERW)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    let remembered = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        let readable = answers.get(rip);
        a.set(answers);
        readable
    });
    if let Ok(Some(readable)) = remembered {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        answers.put(rip, readable);
        a.set(answers);
    });
    readable
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]); that
/// needs them inside one aligned 8-byte word, as they are at seven addresses
/// of eight. One thread replaces at a time, so that each gives the page back
/// the protection it found. False where any of this cannot be had: the
/// instruction is as it was.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    let word = at & !7;
    let shift = 8 * (at - word);
    // `EB rel8`: the displacement counts from the jump's end.
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    if shift > 48 {
        return false;
    }
    if REPLACING.swap(true, std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let jump = (0xeb | u64::from(displacement as u8) << 8) << shift;
    let mask = 0xffff << shift;
    let mut old = 0;
    // SAFETY: an aligned word of code, made writable while it changes and
    // given its protection back; the store is atomic, so a thread running
    // the code sees the old instruction or the jump.
    let replaced = unsafe {
        let mut sites = PATCHED_SITES.lock().unwrap_or_else(|e| e.into_inner());
        let writable = crate::windows::protect_for_patch(word as usize, 8, PAGE_EXECUTE_READWRITE, &mut old);
        if writable {
            PATCH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let cell = AtomicU64::from_ptr(word as *mut u64);
            let _ = cell.try_update(Relaxed, Relaxed, |v| Some((v & !mask) | jump));
            sites.retain(|(site, _)| *site != at);
            sites.push((at, vec![0xeb, displacement as u8]));
            crate::windows::restore_after_patch(word as usize, 8, old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 2);
            PATCH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        writable
    };
    REPLACING.store(false, std::sync::atomic::Ordering::Release);
    replaced
}

// ---------------------------------------------------------------------------
// `LARP_PATCH_CLZERO` and `LARP_PATCH_WAITS` (default ON; `=0`/`off` disables).
// Atomically patches Intel-unsupported 12-byte `clzero` zeroing loops (via
// near-jump 256 KiB RWX trampoline) and `monitorx`/`mwaitx` instructions on
// first `#UD` fault using `cmpxchg16b`, eliminating thousands of VEH faults/s.
// ---------------------------------------------------------------------------

const OFF: u8 = 0;
const LIVE: u8 = 1;

static PATCH_CLZERO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(OFF);
static PATCH_WAITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(OFF);

fn patches_live() -> bool {
    use std::sync::atomic::Ordering::Relaxed as R;
    PATCH_CLZERO.load(R) == LIVE || PATCH_WAITS.load(R) == LIVE
}

/// Enables in-place atomic patching of `clzero` loops (`LARP_PATCH_CLZERO`,
/// default ON) and `monitorx`/`mwaitx` (`LARP_PATCH_WAITS`, default ON).
/// Call once with the title image's base address before title code runs.
#[cfg(windows)]
pub fn patches_start(image: usize) {
    start_refresher();
    insertq_thunk::configure();
    fn read(name: &str) -> u8 {
        match std::env::var(name).ok().as_deref().map(str::trim) {
            Some("0" | "off" | "false") => OFF,
            _ => LIVE,
        }
    }
    let (mut zero, mut waits) = (read("LARP_PATCH_CLZERO"), read("LARP_PATCH_WAITS"));
    if zero == OFF && waits == OFF {
        return;
    }
    if !std::is_x86_feature_detected!("cmpxchg16b") {
        tracing::warn!("console instruction patches: processor lacks cmpxchg16b; leaving patches off");
        return;
    }
    if zero == LIVE {
        match near(image as u64) {
            Some(room) => ROOM_AT.store(room, Relaxed),
            None => {
                tracing::warn!("console instruction patches: no trampoline room near title image; clzero patching off");
                zero = OFF;
            }
        }
    }
    PATCH_CLZERO.store(zero, Relaxed);
    PATCH_WAITS.store(waits, Relaxed);
    if zero == LIVE || waits == LIVE {
        tracing::info!(
            clzero = zero == LIVE,
            waits = waits == LIVE,
            room = format_args!("{:#x}", ROOM_AT.load(Relaxed)),
            "console instruction patches: active (LARP_PATCH_CLZERO/LARP_PATCH_WAITS=0 disables)"
        );
    }
    let _ = &mut waits;
}

#[cfg(windows)]
static ZERO_PATCHED: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static WAIT_PATCHED: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static ROOM_AT: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static ROOM_USED: AtomicU64 = AtomicU64::new(0);

const ROOM_LEN: u64 = 256 << 10;
const STUB_SLOT: u64 = 128;

#[cfg(windows)]
fn near(at: u64) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000u64)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            // SAFETY: reserves free memory at that address or fails.
            let got = unsafe {
                VirtualAlloc(place as *const _, ROOM_LEN as usize, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
            } as u64;
            (got != 0).then_some(got)
        })
}

fn wait_patch(op: Op) -> Option<[u8; 3]> {
    match op {
        Op::Monitorx => Some([0x0f, 0x1f, 0x00]), // nop dword [rax]
        Op::Mwaitx => Some([0xf3, 0x90, 0x90]),   // pause; nop
        _ => None,
    }
}

fn jump(at: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from((to as i64).wrapping_sub((at as i64).wrapping_add(5))).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Replaces the 12-byte zeroing loop (`clzero; add rax, 0x40; cmp rax, reg; jb -12`)
/// with an equivalent AVX2-vectorized (when available) or scalar store loop in a near trampoline.
fn clzero_stub(at: u64, stub: u64, cmp: [u8; 3]) -> Option<([u8; STUB_SLOT as usize], usize)> {
    if !matches!(cmp[0], 0x48 | 0x4c) || cmp[1] != 0x39 || cmp[2] & 0xc7 != 0xc0 || (cmp[0] == 0x48 && cmp[2] == 0xc0) {
        return None;
    }
    fn put(code: &mut [u8], n: &mut usize, bytes: &[u8]) {
        if let Some(to) = code.get_mut(*n..*n + bytes.len()) {
            to.copy_from_slice(bytes);
        }
        *n += bytes.len();
    }
    let mut code = [0u8; STUB_SLOT as usize];
    let mut n = 0;
    let use_avx2 = cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2");
    if use_avx2 {
        // Save ymm0 ONCE outside the loop, zero each 64B line with TWO 32B `vmovdqa`
        // stores (`4x` fewer store uops than scalar `mov qword`), keeping `rcx` live for `cmp rax, rcx`.
        put(&mut code, &mut n, &[0x48, 0x83, 0xec, 0x20]); // sub rsp, 0x20
        put(&mut code, &mut n, &[0xc5, 0xfe, 0x7f, 0x04, 0x24]); // vmovdqu [rsp], ymm0
        put(&mut code, &mut n, &[0xc5, 0xfd, 0xef, 0xc0]); // vpxor ymm0, ymm0, ymm0
        let loop_start = n;
        put(&mut code, &mut n, &[0x51]); // push rcx
        put(&mut code, &mut n, &[0x48, 0x89, 0xc1]); // mov rcx, rax
        put(&mut code, &mut n, &[0x48, 0x83, 0xe1, 0xc0]); // and rcx, -64
        put(&mut code, &mut n, &[0xc5, 0xfd, 0x7f, 0x01]); // vmovdqa [rcx], ymm0
        put(&mut code, &mut n, &[0xc5, 0xfd, 0x7f, 0x41, 0x20]); // vmovdqa [rcx+0x20], ymm0
        put(&mut code, &mut n, &[0x59]); // pop rcx
        put(&mut code, &mut n, &[0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
        put(&mut code, &mut n, &cmp);
        let back = i8::try_from((loop_start as i64) - (n as i64 + 2)).ok()?;
        put(&mut code, &mut n, &[0x72, back as u8]); // jb loop_start
        put(&mut code, &mut n, &[0xc5, 0xfe, 0x6f, 0x04, 0x24]); // vmovdqu ymm0, [rsp]
        put(&mut code, &mut n, &[0x48, 0x83, 0xc4, 0x20]); // add rsp, 0x20
        put(&mut code, &mut n, &[0xc5, 0xf8, 0x77]); // vzeroupper
    } else {
        put(&mut code, &mut n, &[0x51]); // push rcx
        put(&mut code, &mut n, &[0x48, 0x89, 0xc1]); // mov rcx, rax
        put(&mut code, &mut n, &[0x48, 0x83, 0xe1, 0xc0]); // and rcx, -64
        for k in 0..8u8 {
            put(&mut code, &mut n, &[0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
        }
        put(&mut code, &mut n, &[0x59]); // pop rcx
        put(&mut code, &mut n, &[0x48, 0x83, 0xc0, 0x40]); // add rax, 40h
        put(&mut code, &mut n, &cmp);
        let back = i8::try_from(-(n as i64 + 2)).ok()?;
        put(&mut code, &mut n, &[0x72, back as u8]); // jb start
    }
    let end = stub + n as u64;
    put(&mut code, &mut n, &jump(end, at + 12)?); // jmp after loop
    (n <= code.len()).then_some((code, n))
}

/// Binary-patches `Op::ZeroLoopPtr` (`mov rax, ptr; add ptr, 0x40; clzero; cmp ptr, limit; jb start`)
/// at `start` (first 5 bytes) to jump to an AVX2/scalar near-trampoline executing the exact loop
/// with zero subsequent Intel VEH exceptions (Wave C.3).
#[cfg(windows)]
unsafe fn patch_clzero_ptr(start: u64, end_after_jb: u64) {
    let total_len = end_after_jb.saturating_sub(start) as usize;
    if total_len < 12 || total_len > 24 || (start & 15) + 5 > 16 {
        return;
    }
    let room = ROOM_AT.load(Relaxed);
    if room == 0 || jump(start, room).is_none() || jump(start, room + ROOM_LEN).is_none() {
        return;
    }
    // SAFETY: `start..end_after_jb` was already verified readable & decoded by `classify`/`confirm_zero_ptr`.
    let raw = unsafe { std::slice::from_raw_parts(start as *const u8, total_len) };
    // Locate the 3-byte `clzero` (`0F 01 FC`) inside `[start..end_after_jb]`.
    let Some(clzero_off) = raw.windows(3).position(|w| w == [0x0f, 0x01, 0xfc]) else {
        return;
    };
    let prefix = &raw[..clzero_off]; // `mov rax, ptr; add ptr, 0x40` (or `add; mov`)
    let suffix_end = total_len.saturating_sub(2); // strip `jb rel8` (2 bytes at end)
    if clzero_off + 3 >= suffix_end || raw[suffix_end] != 0x72 {
        return;
    }
    let cmp_bytes = &raw[clzero_off + 3..suffix_end]; // `cmp ptr, limit`
    let offset = ROOM_USED.fetch_add(STUB_SLOT, Relaxed);
    if offset + STUB_SLOT > ROOM_LEN {
        return;
    }
    let stub = room + offset;
    fn put(buf: &mut [u8], n: &mut usize, bytes: &[u8]) {
        if let Some(to) = buf.get_mut(*n..*n + bytes.len()) {
            to.copy_from_slice(bytes);
        }
        *n += bytes.len();
    }
    let mut body = [0u8; STUB_SLOT as usize];
    let mut n = 0usize;
    let use_avx2 = cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2");
    if use_avx2 {
        put(&mut body, &mut n, &[0x48, 0x83, 0xec, 0x20]); // sub rsp, 0x20
        put(&mut body, &mut n, &[0xc5, 0xfe, 0x7f, 0x04, 0x24]); // vmovdqu [rsp], ymm0
        put(&mut body, &mut n, &[0xc5, 0xfd, 0xef, 0xc0]); // vpxor ymm0, ymm0, ymm0
        let loop_start = n;
        put(&mut body, &mut n, prefix); // mov rax, ptr; add ptr, 0x40
        put(&mut body, &mut n, &[0x51]); // push rcx
        put(&mut body, &mut n, &[0x48, 0x89, 0xc1]); // mov rcx, rax
        put(&mut body, &mut n, &[0x48, 0x83, 0xe1, 0xc0]); // and rcx, -64
        put(&mut body, &mut n, &[0xc5, 0xfd, 0x7f, 0x01]); // vmovdqa [rcx], ymm0
        put(&mut body, &mut n, &[0xc5, 0xfd, 0x7f, 0x41, 0x20]); // vmovdqa [rcx+0x20], ymm0
        put(&mut body, &mut n, &[0x59]); // pop rcx
        put(&mut body, &mut n, cmp_bytes); // cmp ptr, limit
        let Some(back) = i8::try_from((loop_start as i64) - (n as i64 + 2)).ok() else { return };
        put(&mut body, &mut n, &[0x72, back as u8]); // jb loop_start
        put(&mut body, &mut n, &[0xc5, 0xfe, 0x6f, 0x04, 0x24]); // vmovdqu ymm0, [rsp]
        put(&mut body, &mut n, &[0x48, 0x83, 0xc4, 0x20]); // add rsp, 0x20
        put(&mut body, &mut n, &[0xc5, 0xf8, 0x77]); // vzeroupper
    } else {
        let loop_start = n;
        put(&mut body, &mut n, prefix);
        put(&mut body, &mut n, &[0x51]); // push rcx
        put(&mut body, &mut n, &[0x48, 0x89, 0xc1]); // mov rcx, rax
        put(&mut body, &mut n, &[0x48, 0x83, 0xe1, 0xc0]); // and rcx, -64
        for k in 0..8u8 {
            put(&mut body, &mut n, &[0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]);
        }
        put(&mut body, &mut n, &[0x59]); // pop rcx
        put(&mut body, &mut n, cmp_bytes);
        let Some(back) = i8::try_from((loop_start as i64) - (n as i64 + 2)).ok() else { return };
        put(&mut body, &mut n, &[0x72, back as u8]);
    }
    let Some(to_end) = jump(stub + n as u64, end_after_jb) else { return };
    put(&mut body, &mut n, &to_end);
    if n > body.len() {
        return;
    }
    let (Some(to_stub), Some(was)) = (jump(start, stub), raw.first_chunk::<5>()) else {
        return;
    };
    // SAFETY: our own trampoline slab, published atomically by `patch` below.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, n);
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, n);
    }
    if unsafe { patch(start, *was, to_stub) } && ZERO_PATCHED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(at = format_args!("{start:#x}"), stub = format_args!("{stub:#x}"), "console_insn: patched first clzero pointer loop");
    }
}

fn with_patch(word: u128, at: u64, patch: &[u8]) -> Option<u128> {
    let offset = (at & 15) as usize;
    let mut bytes = word.to_le_bytes();
    bytes.get_mut(offset..offset + patch.len())?.copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

fn clzero_can_patch(at: u64, code: &[u8]) -> bool {
    let &[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    clzero_stub(at, at, [x, y, z]).is_some() && (at & 15) + 5 <= 16
}

#[cfg(windows)]
unsafe fn patch_clzero(at: u64, code: &[u8]) {
    if !clzero_can_patch(at, code) {
        return;
    }
    let room = ROOM_AT.load(Relaxed);
    if room == 0 || jump(at, room).is_none() || jump(at, room + ROOM_LEN).is_none() {
        return;
    }
    let offset = ROOM_USED.fetch_add(STUB_SLOT, Relaxed);
    if offset + STUB_SLOT > ROOM_LEN {
        return;
    }
    let stub = room + offset;
    let (Some((body, n)), Some(to_stub), Some(was)) = (
        clzero_stub(at, stub, [code[7], code[8], code[9]]),
        jump(at, stub),
        code.first_chunk::<5>(),
    ) else {
        return;
    };
    // SAFETY: our own RWX trampoline buffer, published atomically by `patch` below.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, n);
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, n);
    }
    // SAFETY: `at` is mapped title code; `to_stub` performs the identical loop.
    if unsafe { patch(at, *was, to_stub) } && ZERO_PATCHED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(at = format_args!("{at:#x}"), stub = format_args!("{stub:#x}"), "console_insn: patched first clzero loop");
    }
}

#[cfg(windows)]
unsafe fn patch_wait(op: Op, at: u64, code: &[u8]) {
    let (&[a, b, c], Some(new)) = (code, wait_patch(op)) else {
        return;
    };
    // SAFETY: `at` is mapped title code; `new` matches the emulation semantics.
    if unsafe { patch(at, [a, b, c], new) } && WAIT_PATCHED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(at = format_args!("{at:#x}"), op = op.kind().0, "console_insn: patched first wait instruction");
    }
}

#[cfg(windows)]
unsafe fn patch<const N: usize>(at: u64, was: [u8; N], new: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release, SeqCst};
    if (at & 15) as usize + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    if REPLACING.swap(true, Acquire) {
        return false;
    }
    let word = (at & !15) as *mut u128;
    let here = (at & 15) as usize..(at & 15) as usize + N;
    let mut old = 0;
    // SAFETY: aligned 16 bytes in one mapped code page, patched atomically with cmpxchg16b.
    let done = unsafe {
        let mut sites = PATCHED_SITES.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::windows::protect_for_patch(word as usize, 16, PAGE_EXECUTE_READWRITE, &mut old) {
            false
        } else {
            PATCH_EPOCH.fetch_add(1, SeqCst);
            let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
            let done = loop {
                let bytes = &now.to_le_bytes()[here.clone()];
                if bytes == new {
                    break true;
                }
                let Some(next) = (bytes == was).then(|| with_patch(now, at, &new)).flatten() else {
                    break false;
                };
                let there = std::arch::x86_64::cmpxchg16b(word, now, next, SeqCst, SeqCst);
                if there == now {
                    sites.retain(|(site, _)| *site != at);
                    sites.push((at, new.to_vec()));
                    break true;
                }
                now = there;
            };
            crate::windows::restore_after_patch(word as usize, 16, old);
            FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
            PATCH_EPOCH.fetch_add(1, SeqCst);
            done
        }
    };
    REPLACING.store(false, Release);
    done
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    #[test]
    fn clzero_stub_validates_cmp_and_fits_slot() {
        use larp_titledb::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE_U64, retail_va_u64};
        let code = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4];
        let site = RETAIL_1_0_2_1_IMAGE_BASE_U64;
        let stub = retail_va_u64(0x10_0000);
        assert!(clzero_can_patch(site, &code));
        // Crossing a 16-byte boundary at offset 12 cannot fit 5-byte jmp in one cmpxchg16b.
        assert!(!clzero_can_patch(retail_va_u64(0x0c), &code));
        let (buf, len) = clzero_stub(site, stub, [0x48, 0x39, 0xd0]).unwrap();
        assert!(len <= STUB_SLOT as usize);
        assert!(buf[0] == 0x48 || buf[0] == 0x51); // AVX2 (`sub rsp, 0x20`) or scalar (`push rcx`)
        assert!(clzero_stub(site, stub, [0x48, 0x39, 0xc8]).is_some()); // `cmp rax, rcx` safe
        // Reject cmp rax, rax.
        assert!(clzero_stub(site, stub, [0x48, 0x39, 0xc0]).is_none());
    }

    #[test]
    fn wait_patches_and_with_patch_work() {
        assert_eq!(wait_patch(Op::Monitorx), Some([0x0f, 0x1f, 0x00]));
        assert_eq!(wait_patch(Op::Mwaitx), Some([0xf3, 0x90, 0x90]));
        let patched = with_patch(0u128, 4, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(&patched.to_le_bytes()[4..7], &[0xf3, 0x90, 0x90]);
        assert!(with_patch(0u128, 14, &[0xf3, 0x90, 0x90]).is_none());
    }
}

#[cfg(all(test, windows))]
mod refresh_tests {
    use std::time::{Duration, Instant};

    use super::{
        REFRESH_AGE, REFRESH_IDLE, SHARED_LIFE, SharedRegion, refresh_due, refresh_off, refreshed,
        shared_off,
    };

    fn region(start: u64, end: u64, at: Instant) -> SharedRegion {
        SharedRegion { start, end, at: Some(at), used: Some(at) }
    }

    #[test]
    fn due_only_while_old_enough_unexpired_and_in_use() {
        let t = Instant::now();
        assert!(!refresh_due(t, Some(t), Some(t)));
        assert!(refresh_due(t + REFRESH_AGE, Some(t), Some(t)));
        assert!(!refresh_due(t + SHARED_LIFE, Some(t), Some(t)));
        let late = t + REFRESH_IDLE;
        assert!(!refresh_due(late + REFRESH_AGE, Some(late), Some(t)));
        assert!(!refresh_due(t, None, Some(t)));
    }

    #[test]
    fn answer_takes_question_timestamp_and_forgets_moved_or_gone_regions() {
        let t = Instant::now();
        let asked = t + Duration::from_millis(400);
        let mut slots = [region(0x1000, 0x9000, t), region(0x10000, 0x20000, t)];
        refreshed(&mut slots, 0x1000, asked, Some((0x1000, 0x5000)));
        assert_eq!((slots[0].end, slots[0].at), (0x5000, Some(asked)));
        assert_eq!((slots[1].end, slots[1].at), (0x20000, Some(t)));

        refreshed(&mut slots, 0x1000, asked + Duration::from_millis(1), None);
        assert_eq!(slots[0].at, None);

        let mut moved = [region(0x1000, 0x9000, t)];
        refreshed(&mut moved, 0x1000, asked, Some((0x0, 0x9000)));
        assert_eq!(moved[0].at, None);

        let newer = t + Duration::from_millis(10);
        let mut keep = [region(0x1000, 0x9000, newer)];
        refreshed(&mut keep, 0x1000, t, None);
        assert_eq!(keep[0].at, Some(newer));
    }

    #[test]
    fn shared_regions_and_refresh_default_on_unless_told_off() {
        assert!(!shared_off(None));
        assert!(!shared_off(Some("1")));
        assert!(shared_off(Some("0 ")));
        assert!(shared_off(Some("OFF")));
        assert!(!refresh_off(None));
        assert!(!refresh_off(Some("1")));
        assert!(refresh_off(Some("0")));
        assert!(refresh_off(Some("false")));
    }
}
