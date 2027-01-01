//! Patches all title `clzero; add rax, 40h; cmp rax, <reg>; jb` zeroing loops
//! to plain 64-byte zeroing stubs on processors without `CLZERO` (Intel), with
//! chained `RtlAddFunctionTable` unwind info (`02-larpcity #428` `75e9118a3`,
//! ported from `Clancy` `6b96c6f2d`, GPL-3.0-or-later).
//!
//! Opt out with `LARP_ZERO_LOOPS=0`. On AMD CPUs with native `CLZERO`, this is
//! a complete no-op.

use std::ffi::OsStr;
use std::ptr::null_mut;
use std::sync::OnceLock;

use anyhow::{Result, bail};
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind};
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
    RtlAddFunctionTable, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub const SWITCH: &str = "LARP_ZERO_LOOPS";
const CLZERO: [u8; 3] = [0x0F, 0x01, 0xFC];
const ADDR32: u8 = 0x67;
const WINDOW: usize = 64;
const STUB: usize = 96;
const POPPED: usize = 72;
const STUB_CODE: usize = 88;
const INFO: usize = 36;
const UNWIND_V1: u8 = 1;
const CHAININFO: u8 = 4 << 3;
const UWOP_ALLOC_SMALL: u8 = 2;
const MOST: usize = 16 << 10;
const EXECUTE: u32 = 0x2000_0000;
const JMP: u8 = 0xE9;
const JMP_LEN: usize = 5;

struct Stubs {
    block: usize,
    sites: Box<[usize]>,
}
static STUBS: OnceLock<Stubs> = OnceLock::new();

/// Title loop address corresponding to a zero-loop stub address, for crash reports.
pub(crate) fn stub_site(address: usize) -> Option<usize> {
    let stubs = STUBS.get()?;
    stubs.sites.get(address.checked_sub(stubs.block)? / STUB).copied()
}

fn wanted_from(value: Option<&OsStr>, has_clzero: bool) -> bool {
    if has_clzero {
        return false;
    }
    !value
        .and_then(OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn has_clzero() -> bool {
    use std::arch::x86_64::__cpuid;
    __cpuid(0x8000_0000).eax >= 0x8000_0008 && (__cpuid(0x8000_0008).ebx & 1) != 0
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Found {
    at: usize,
    limit: usize,
    end: usize,
    bytes: Vec<u8>,
    replaced: usize,
}

impl Found {
    fn replaced(&self) -> &[u8] {
        &self.bytes[..self.replaced]
    }
}

fn find(code: &[u8], start: usize) -> Vec<Found> {
    let mut found = Vec::new();
    let mut i = 0;
    while let Some(k) = code
        .get(i..)
        .and_then(|rest| rest.windows(CLZERO.len()).position(|w| w == CLZERO))
    {
        let at = i + k;
        i = at + 1;
        if at > 0 && code[at - 1] == ADDR32 {
            continue;
        }
        let window = &code[at..(at + WINDOW).min(code.len())];
        let Some((limit, end)) = crate::console_insn::zero_loop_at(window, (start + at) as u64) else {
            continue;
        };
        let add = Decoder::with_ip(
            64,
            &window[CLZERO.len()..],
            (start + at + CLZERO.len()) as u64,
            DecoderOptions::NONE,
        )
        .decode();
        let replaced = CLZERO.len() + add.len();
        let len = end as usize - (start + at);
        if replaced < JMP_LEN || len > window.len() {
            continue;
        }
        found.push(Found {
            at: start + at,
            limit,
            end: end as usize,
            bytes: window[..len].to_vec(),
            replaced,
        });
        i = at + len;
    }
    found
}

fn kept(code: &[u8], start: usize, found: Vec<Found>) -> (Vec<Found>, usize) {
    if found.is_empty() {
        return (found, 0);
    }
    let mut met = vec![false; found.len()];
    let mut entered = vec![false; found.len()];
    let inside = |to: usize| {
        let after = found.partition_point(|f| f.at < to);
        after.checked_sub(1).filter(|&n| to < found[n].at + found[n].replaced)
    };
    let mut decoder = Decoder::with_ip(64, code, start as u64, DecoderOptions::NONE);
    let mut ins = Instruction::default();
    while decoder.can_decode() {
        decoder.decode_out(&mut ins);
        if let Ok(n) = found.binary_search_by_key(&(ins.ip() as usize), |f| f.at) {
            met[n] = true;
        }
        if ins.op0_kind() == OpKind::NearBranch64
            && let Some(n) = inside(ins.near_branch_target() as usize)
        {
            entered[n] = true;
        }
    }
    let total = found.len();
    let kept: Vec<Found> = found
        .into_iter()
        .zip(met.into_iter().zip(entered))
        .filter_map(|(f, (met, entered))| (met && !entered).then_some(f))
        .collect();
    let refused = total - kept.len();
    (kept, refused)
}

fn stub(limit: usize, at: usize, end: usize) -> Option<Vec<u8>> {
    let mut c = vec![0x51, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xE1, 0xC0]; // push rcx; mov rcx, rax; and rcx, -64
    c.extend([0x48, 0xC7, 0x01, 0, 0, 0, 0]); // mov qword [rcx], 0
    for k in 1..8u8 {
        c.extend([0x48, 0xC7, 0x41, 8 * k, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    c.push(0x59); // pop rcx
    debug_assert_eq!(c.len(), POPPED);
    c.extend([0x48, 0x83, 0xC0, 0x40]); // add rax, 40h
    let rex = 0x48 | if limit >= 8 { 0x04 } else { 0 };
    c.extend([rex, 0x39, 0xC0 | ((limit as u8 & 7) << 3)]); // cmp rax, limit
    let back = -(c.len() as i64 + 2);
    c.extend([0x72, back as i8 as u8]); // jb L
    let rel = i32::try_from(end as i64 - (at + c.len() + 6) as i64).ok()?;
    c.extend([0x0F, 0x83]); // jae end
    c.extend(rel.to_le_bytes());
    c.push(0xCC);
    debug_assert_eq!(c.len(), STUB_CODE);
    Some(c)
}

#[derive(Clone, Copy)]
struct Owner {
    image: usize,
    entry: IMAGE_RUNTIME_FUNCTION_ENTRY,
    frame: u8,
}

fn owner_of(at: usize) -> Option<Owner> {
    let mut image = 0u64;
    // SAFETY: queries unwind metadata for mapped address `at`.
    let entry = unsafe { RtlLookupFunctionEntry(at as u64, &mut image, null_mut()) };
    if entry.is_null() {
        return None;
    }
    // SAFETY: valid entry returned by `RtlLookupFunctionEntry` within `image`.
    unsafe {
        let entry = *entry;
        let frame = ((image as usize + entry.Anonymous.UnwindInfoAddress as usize) as *const u8)
            .add(3)
            .read();
        Some(Owner { image: image as usize, entry, frame })
    }
}

fn unwind_data(
    image: usize,
    block: usize,
    infos: usize,
    owners: &[Option<Owner>],
    placed: &[bool],
) -> Option<(Vec<u8>, Vec<IMAGE_RUNTIME_FUNCTION_ENTRY>)> {
    let rva = |at: usize| u32::try_from(at.checked_sub(image)?).ok();
    let chained = |o: &Owner| -> [u8; 12] {
        let mut e = [0; 12];
        e[0..4].copy_from_slice(&o.entry.BeginAddress.to_le_bytes());
        e[4..8].copy_from_slice(&o.entry.EndAddress.to_le_bytes());
        // SAFETY: plain integer union field.
        e[8..12].copy_from_slice(&unsafe { o.entry.Anonymous.UnwindInfoAddress }.to_le_bytes());
        e
    };
    let entry = |begin: usize, end: usize, info: usize| -> Option<IMAGE_RUNTIME_FUNCTION_ENTRY> {
        Some(IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: rva(begin)?,
            EndAddress: rva(end)?,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindInfoAddress: rva(info)? },
        })
    };
    let mut bytes = vec![0u8; owners.len() * INFO];
    let mut table = Vec::with_capacity(owners.len() * 2);
    for (n, (owner, &placed)) in owners.iter().zip(placed).enumerate() {
        if !placed {
            continue;
        }
        let stub_at = block + n * STUB;
        let info = &mut bytes[n * INFO..(n + 1) * INFO];
        let flags = if owner.is_some() { UNWIND_V1 | CHAININFO } else { UNWIND_V1 };
        let frame = owner.map_or(0, |o| o.frame);
        info[..8].copy_from_slice(&[flags, 1, 1, frame, 1, UWOP_ALLOC_SMALL, 0, 0]);
        table.push(entry(stub_at, stub_at + POPPED, infos + n * INFO)?);
        if let Some(owner) = owner {
            debug_assert_eq!(owner.image, image);
            let chain = chained(owner);
            info[8..20].copy_from_slice(&chain);
            info[20..24].copy_from_slice(&[flags, 0, 0, frame]);
            info[24..36].copy_from_slice(&chain);
            table.push(entry(stub_at + POPPED, stub_at + STUB_CODE, infos + n * INFO + 20)?);
        }
    }
    Some((bytes, table))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Outcome {
    patched: usize,
    refused: usize,
}

unsafe fn patch(base: usize, size: usize, ranges: &[(usize, usize)]) -> Result<Outcome> {
    let mut found = Vec::new();
    let mut refused = 0;
    for &(at, len) in ranges {
        // SAFETY: caller guarantees mapped executable section ranges.
        let code = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        let (kept, left) = kept(code, at, find(code, at));
        found.extend(kept);
        refused += left;
    }
    if found.is_empty() {
        return Ok(Outcome { patched: 0, refused });
    }
    refused += found.len().saturating_sub(MOST);
    found.truncate(MOST);
    let owners: Vec<Option<Owner>> = found.iter().map(|f| owner_of(f.at)).collect();
    let infos = found.len() * STUB;
    let table_at = infos + found.len() * INFO;
    let block_len = (table_at + found.len() * 2 * size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>())
        .next_multiple_of(4096);
    let block = crate::tls::near_block_above(base, size, block_len)
        .or_else(|_| crate::tls::near_block(base, size, block_len))? as usize;
    // Unsigned 32-bit unwind RVAs count from the lower of `base` and `block`.
    // When `block < base`, any loop with an owner (chained unwind data relative
    // to `base`) is left to the exception handler (`W37-B07`, 02-larpcity 4eb16e7c8).
    let counts_from = base.min(block);
    let mut placed = vec![false; found.len()];
    for (n, f) in found.iter().enumerate() {
        if owners[n].is_some_and(|o| o.image != counts_from) {
            continue;
        }
        let Some(code) = stub(f.limit, block + n * STUB, f.end) else {
            continue;
        };
        placed[n] = true;
        // SAFETY: fresh writable block allocated above image.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), (block + n * STUB) as *mut u8, code.len())
        };
    }
    let Some((info_bytes, table)) = unwind_data(counts_from, block, block + infos, &owners, &placed) else {
        bail!("the stubs' unwind data is out of 32-bit reach of the title's");
    };
    let functions = (block + table_at) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
    // SAFETY: block has reserved room for both buffers (4-byte aligned).
    unsafe {
        std::ptr::copy_nonoverlapping(info_bytes.as_ptr(), (block + infos) as *mut u8, info_bytes.len());
        std::ptr::copy_nonoverlapping(table.as_ptr(), functions, table.len());
    }
    let mut old = 0;
    // SAFETY: flip stub block RW -> RX before publishing jumps.
    if unsafe { VirtualProtect(block as _, block_len, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!("VirtualProtect(zero loop stubs) failed: {}", std::io::Error::last_os_error());
    }
    unsafe { FlushInstructionCache(GetCurrentProcess(), block as _, block_len) };
    if !table.is_empty() && !unsafe { RtlAddFunctionTable(functions, table.len() as u32, counts_from as u64) } {
        bail!("the stubs' unwind data was refused");
    }
    let _ = STUBS.set(Stubs { block, sites: found.iter().map(|f| f.at).collect() });
    let mut patched = 0;
    for (n, f) in found.iter().enumerate() {
        let rel = i32::try_from((block + n * STUB) as i64 - (f.at + JMP_LEN) as i64);
        let (true, Ok(rel)) = (placed[n], rel) else {
            refused += 1;
            continue;
        };
        let mut jmp = vec![0x90u8; f.replaced];
        jmp[0] = JMP;
        jmp[1..JMP_LEN].copy_from_slice(&rel.to_le_bytes());
        // SAFETY: exact loop header bytes verified before patching.
        if unsafe { crate::detour::patch(f.at, f.replaced(), &jmp) }.is_ok() {
            patched += 1;
        } else {
            refused += 1;
        }
    }
    Ok(Outcome { patched, refused })
}

/// Patches all `clzero; add rax, 40h; cmp rax, <reg>; jb` loops in executable
/// sections of the mapped title image when `!has_clzero()` and `LARP_ZERO_LOOPS != 0`.
///
/// # Safety
/// Must be called single-threaded on the mapped image before title code executes.
pub unsafe fn install(base: usize, info: &larp_pe::ImageInfo) {
    if !wanted_from(std::env::var_os(SWITCH).as_deref(), has_clzero()) {
        return;
    }
    let ranges: Vec<(usize, usize)> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & EXECUTE != 0 && s.virtual_size > 0)
        .filter_map(|s| {
            let start = base.checked_add(s.rva as usize)?;
            let len = (s.virtual_size as usize).min((info.size_of_image as usize).saturating_sub(s.rva as usize));
            (len > 0).then_some((start, len))
        })
        .collect();
    if ranges.is_empty() {
        return;
    }
    // SAFETY: caller guarantees mapped image before title threads run.
    match unsafe { patch(base, info.size_of_image as usize, &ranges) } {
        Ok(out) => tracing::info!(
            patched = out.patched,
            refused = out.refused,
            "zero loops: patched Intel !has_clzero() clzero loops to plain stores ({SWITCH}=0 disables)"
        ),
        Err(err) => tracing::warn!(
            error = %err,
            "zero loops: failed to patch clzero loops; leaving to console_insn VEH"
        ),
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn wanted_only_when_no_clzero_and_not_disabled() {
        assert!(!wanted_from(None, true));
        assert!(!wanted_from(Some(OsStr::new("1")), true));
        assert!(wanted_from(None, false));
        assert!(wanted_from(Some(OsStr::new("1")), false));
        assert!(!wanted_from(Some(OsStr::new("0")), false));
        assert!(!wanted_from(Some(OsStr::new("off")), false));
    }

    #[test]
    fn finds_and_keeps_valid_clzero_loop_and_rejects_interior_branch() {
        // clzero; add rax, 0x40; cmp rax, rdx; jb -13
        let loop_bytes: [u8; 12] = [
            0x0F, 0x01, 0xFC,
            0x48, 0x83, 0xC0, 0x40,
            0x48, 0x39, 0xD0,
            0x72, 0xF4,
        ];
        let found = find(&loop_bytes, 0x1000);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].limit, 2); // rdx
        assert_eq!(found[0].replaced, 7);
        let (k, r) = kept(&loop_bytes, 0x1000, found.clone());
        assert_eq!((k.len(), r), (1, 0));

        // jmp +3 enters at `add rax, 0x40` inside replaced bytes -> refused.
        let mut bad = vec![0xEB, 0x03];
        bad.extend_from_slice(&loop_bytes);
        let found_bad = find(&bad, 0x1000);
        let (k, r) = kept(&bad, 0x1000, found_bad);
        assert_eq!((k.len(), r), (0, 1));
    }

    #[test]
    fn stub_zeroes_lines_and_preserves_rcx_and_flags() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        unsafe {
            let page = VirtualAlloc(
                null_mut(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(page, 0);
            let s = stub(2, page, page + 0x100).expect("stub");
            assert_eq!(s.len(), STUB_CODE);
            std::ptr::copy_nonoverlapping(s.as_ptr(), page as *mut u8, s.len());
            // Put `ret` at page + 0x100 so `jae` returns directly.
            *((page + 0x100) as *mut u8) = 0xC3;
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x110);

            #[repr(C, align(64))]
            struct Aligned([u8; 256]);
            let mut aligned = Aligned([0xAAu8; 256]);
            let buf = &mut aligned.0;
            let start = buf.as_mut_ptr() as usize;
            assert_eq!(start & 63, 0, "clzero/stub zeroes 64-byte-aligned cache lines");
            let limit = start + 128;
            let out_rax: usize;
            let out_rcx: usize;
            std::arch::asm!(
                "call {entry}",
                entry = in(reg) page,
                inout("rax") start => out_rax,
                inout("rcx") 0xDEAD_BEEFusize => out_rcx,
                in("rdx") limit,
                clobber_abi("win64"),
            );
            assert_eq!(out_rax, limit);
            assert_eq!(out_rcx, 0xDEAD_BEEF);
            assert!(buf[..128].iter().all(|&b| b == 0));
            assert!(buf[128..].iter().all(|&b| b == 0xAA));
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
