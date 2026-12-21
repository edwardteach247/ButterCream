// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larpcity/larp #371 (ExzoTikStyle, sanleesam, vanya890).
//! Thread-local overflow scratch fallback and bounds validation for the
//! 48-byte draw record pool (`02-larpcity #371`).
//!
//! When the 48-byte record pool's free list runs dry (`0x1_FFFF` sentinel),
//! redirecting a losing worker's write to a private, internally 64-byte-aligned
//! TLS cache line prevents NULL writes while leaving every other thread's
//! record untouched. Wine can align PE TLS to only 16 bytes, so [`Scratch`]
//! embeds 128 bytes and computes a 64-byte-aligned interior slice.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Reserved empty/sentinel index mask value (`0x1_FFFF`).
pub(crate) const EMPTY_INDEX: u32 = 0x1_FFFF;

// Wine can place PE TLS at only 16-byte alignment. Align inside the buffer so
// even `&Scratch` carries no alignment requirement beyond 1 byte.
struct Scratch(UnsafeCell<[u8; 128]>);

impl Scratch {
    #[inline]
    fn aligned(&self) -> *mut u8 {
        let base = self.0.get().cast::<u8>();
        let offset = base.addr().wrapping_neg() & 63;
        // SAFETY: `offset <= 63`, so `offset + 64 <= 127 < 128` inside our private buffer.
        unsafe { base.add(offset) }
    }
}

thread_local! {
    static SCRATCH: Scratch = const { Scratch(UnsafeCell::new([0; 128])) };
}

static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Total record-pool overflow writes redirected to TLS scratch.
pub(crate) fn refused() -> u64 {
    REFUSED.load(Ordering::Relaxed)
}

/// Validates a returned record-pool slot index before reporting a write to
/// `heapfeed`, skipping the reserved empty sentinel, undersized strides,
/// out-of-bounds offsets (when `bytes` is known), and address wraparound.
pub(crate) fn record_address(
    index_mask: u64,
    record_size: usize,
    result: u64,
    none: u32,
    records: usize,
    stride: usize,
    bytes: Option<usize>,
) -> Option<usize> {
    let index = result & index_mask;
    if index == u64::from(none) & index_mask || records == 0 || stride < record_size {
        return None;
    }
    let offset = (index as usize).checked_mul(stride)?;
    let end = offset.checked_add(record_size)?;
    if let Some(limit) = bytes
        && end > limit
    {
        return None;
    }
    let address = records.checked_add(offset)?;
    address.checked_add(record_size)?;
    Some(address)
}

/// Returns this thread's 64-byte-aligned overflow scratch sink and increments
/// [`refused`].
#[allow(dead_code)] // Entry point for `poolfix.rs` / Win64 `taken_stub` integration.
pub(crate) extern "system" fn full() -> *mut u8 {
    if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            "record pool: full, redirecting overflow write to TLS scratch (02-larpcity #371, said once)"
        );
    }
    SCRATCH.with(Scratch::aligned)
}

/// Builds the flag-preserving, RSP-16-aligned Win64 overflow stub redirecting
/// NULL allocations (`test rdi, rdi`) to `overflow` and publishing `*none` into
/// `[rsi]`/`eax` (`02-larpcity #371`).
#[allow(dead_code)] // Ready for `poolfix.rs` / `larp-game` `RecordPool` metadata hookup.
pub(crate) fn taken_stub(none: usize, publish: &[u8], overflow: usize) -> Vec<u8> {
    let mut code = vec![0x9C, 0x48, 0x85, 0xFF, 0x75, 0]; // pushfq; test rdi,rdi; jnz popfq
    code.extend([0x48, 0x83, 0xEC, 0x20, 0x48, 0xB8]); // sub rsp, 20h; mov rax, overflow
    code.extend(overflow.to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x20]); // call rax; add rsp, 20h
    code.extend([0x48, 0x89, 0xC7, 0x48, 0xB9]); // mov rdi, rax; mov rcx, none
    code.extend(none.to_le_bytes());
    code.extend([0x8B, 0x01]); // mov eax, [rcx]
    code[5] = i8::try_from(code.len() - 6).expect("fixed null path fits rel8") as u8;
    code.push(0x9D); // popfq
    code.extend(publish); // mov [rsi], eax; mov rax, rdi
    code.push(0xC3); // ret
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[test]
    fn record_writes_follow_live_extent_and_skip_empty_sentinel() {
        let mask = 0x1_FFFFu64;
        assert_eq!(record_address(mask, 48, 19_999, 77, 0x1000, 48, Some(960_000)), Some(0x1000 + 959_952));
        assert_eq!(record_address(mask, 48, 20_000, 77, 0x1000, 48, Some(960_000)), None);
        assert_eq!(record_address(mask, 48, 0x8000_0000 | 39_999, 77, 0x1000, 48, Some(1_920_000)), Some(0x1000 + 1_919_952));
        assert_eq!(record_address(mask, 48, 40_000, 77, 0x1000, 48, Some(1_920_000)), None);
        assert_eq!(record_address(mask, 48, 0x8000_0000 | 77, 77, 0x1000, 48, Some(1_920_000)), None);
        assert_eq!(record_address(mask, 48, EMPTY_INDEX as u64, EMPTY_INDEX, 0x1000, 48, None), None);
        assert_eq!(record_address(mask, 48, 1, 77, usize::MAX - 60, 48, Some(960_000)), None);
        assert_eq!(record_address(mask, 48, 1, 77, 0x1000, 32, None), None);
    }

    #[test]
    fn scratch_contains_full_cache_line_at_every_base_alignment() {
        assert_eq!(align_of::<Scratch>(), 1);
        assert_eq!(size_of::<Scratch>(), 128);
        let mut bytes = [0u8; 128 + 63];
        for offset in 0..64 {
            let base = bytes[offset..].as_mut_ptr();
            // SAFETY: layout assertions allow any alignment inside this exclusive buffer.
            let scratch = unsafe { &*base.cast::<Scratch>() };
            let ptr = scratch.aligned().addr();
            assert_eq!(ptr % 64, 0);
            assert!(base.addr() <= ptr && ptr + 64 <= base.addr() + 128);
        }
    }

    static NONE: u32 = 77;
    const PUBLISH: &[u8] = &[0x89, 0x06, 0x48, 0x89, 0xF8]; // mov [rsi], eax; mov rax, rdi

    #[test]
    fn taken_stub_preserves_flags_and_win64_stack_alignment() {
        const STATUS_MASK: u64 = 0x8D5;
        type Probe = unsafe extern "system" fn(*mut u32, *mut u8, u32, u64) -> u64;

        let mut code = vec![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, // save rsi, rdi; shadow space
            0x48, 0x89, 0xCE, // mov rsi, rcx
            0x48, 0x89, 0xD7, // mov rdi, rdx
            0x44, 0x89, 0xC0, // mov eax, r8d
            0x41, 0x51, 0x9D, // push r9; popfq
        ];
        let site = code.len();
        code.extend(PUBLISH);
        code.extend([
            0x9C, 0x41, 0x58, // pushfq; pop r8
            0x48, 0x39, 0xF8, 0x74, 0x09, // cmp rax, rdi; je ok
            0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov rax, -1
            0xEB, 0x03, // jmp epilogue
            0x4C, 0x89, 0xC0, // mov rax, r8
            0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3,
        ]);
        let overflow = code.len();
        // Record callee-entry RSP % 16 into [rsi + 4], return non-null dummy ptr.
        code.extend([
            0x48, 0x89, 0xE0, // mov rax, rsp
            0x83, 0xE0, 0x0F, // and eax, 15
            0x89, 0x46, 0x04, // mov [rsi+4], eax
            0x48, 0xB8, // mov rax, imm64 (filled below)
        ]);
        let mut sink = [0u8; 48];
        code.extend(sink.as_mut_ptr().addr().to_le_bytes());
        code.push(0xC3);

        // SAFETY: fresh executable page owned by this test only.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                code.len(),
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page, code.len(), PAGE_EXECUTE_READ, &mut old), 0);
            assert_ne!(FlushInstructionCache(GetCurrentProcess(), page, code.len()), 0);
            let stub = taken_stub(&raw const NONE as usize, PUBLISH, page.add(overflow).addr());
            larp_loader::call_stub(page as usize + site, PUBLISH, &stub).unwrap();
            let run: Probe = std::mem::transmute(page);

            let mut record = [0u8; 48];
            for pattern in [0x000u64, STATUS_MASK, 0x001 | 0x080, 0x040 | 0x800] {
                let mut index = [0u32; 2];
                let got_ok = run(index.as_mut_ptr(), record.as_mut_ptr(), 42, pattern);
                assert_ne!(got_ok, u64::MAX);
                assert_eq!(got_ok & STATUS_MASK, pattern);
                assert_eq!(index, [42, 0]);

                let mut overflow_index = [0u32; 2];
                let got_null = run(overflow_index.as_mut_ptr(), std::ptr::null_mut(), 42, pattern);
                assert_ne!(got_null, u64::MAX);
                assert_eq!(got_null & STATUS_MASK, pattern);
                assert_eq!(overflow_index, [NONE, 8]);
            }
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn losing_workers_write_only_to_private_tls_scratch() {
        const WORKERS: usize = 6;
        const WAIT: Duration = Duration::from_secs(5);
        type Allocate = unsafe extern "system" fn(&mut u32, *mut u8, u32) -> *mut u8;
        let mut code = vec![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, 0x44, 0x89, 0xC0,
        ];
        let site = code.len();
        code.extend(PUBLISH);
        code.extend([0x48, 0x39, 0xF8, 0x74, 0x02, 0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]);
        let stub = taken_stub(&raw const NONE as usize, PUBLISH, full as *const () as usize);
        let last = Mutex::new(Some([0u8; 48]));
        let (send, results) = mpsc::channel();
        // SAFETY: page stays live across the entire thread scope.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                code.len(),
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page, code.len(), PAGE_EXECUTE_READ, &mut old), 0);
            assert_ne!(FlushInstructionCache(GetCurrentProcess(), page, code.len()), 0);
            larp_loader::call_stub(page as usize + site, PUBLISH, &stub).unwrap();
            let run: Allocate = std::mem::transmute(page);

            std::thread::scope(|scope| {
                let mut gates = Vec::new();
                for pattern in 1..=WORKERS as u8 {
                    let (gate, wait) = mpsc::channel();
                    gates.push(gate);
                    let send = send.clone();
                    let last = &last;
                    scope.spawn(move || {
                        wait.recv_timeout(WAIT).unwrap();
                        let mut record = last.lock().unwrap().take();
                        let ptr = record.as_mut().map_or(std::ptr::null_mut(), |r| r.as_mut_ptr());
                        let mut index = 0u32;
                        let dst = run(&mut index, ptr, 39_999);
                        if ptr.is_null() {
                            assert_eq!(index, NONE);
                            assert_eq!(dst, SCRATCH.with(Scratch::aligned));
                            assert_eq!(dst.addr() % 64, 0);
                        } else {
                            assert_eq!((dst, index), (ptr, 39_999));
                        }
                        dst.write_bytes(pattern, 48);
                        assert_eq!(dst.add(0x10).read(), pattern);
                        send.send((index, dst.addr())).unwrap();
                        drop(send);
                        wait.recv_timeout(WAIT).unwrap();
                    });
                }
                drop(send);
                for gate in &gates {
                    gate.send(()).unwrap();
                }
                let mut winners = 0usize;
                let mut addrs = std::collections::HashSet::new();
                for _ in 0..WORKERS {
                    let (index, addr) = results.recv_timeout(WAIT).unwrap();
                    winners += usize::from(index == 39_999);
                    assert!(addrs.insert(addr));
                }
                assert_eq!(winners, 1);
                for gate in gates {
                    gate.send(()).unwrap();
                }
            });
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }
}
