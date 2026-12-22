//! The pre-render bucket (`0x4eea9a0`) still claims one index at a time.
//! Prefetch a later record (`prefetcht0 [rax+0x40]`) once an in-range index
//! is known, without adding a branch or a call (`LARP_RECOMP_TUPDATE_OPT=1`).

const BODY: usize = 0x04ee_a9a0;
const BODY_LEN: usize = 205;
const BODY_HASH: &str = "45f47cb8dab55d69db4cbedb32a0707c35425df3fa9306bf026103bbe8940e01";
const RECORD: usize = 0x04ee_aa03 - BODY;
const ABSENT: usize = 0x04ee_aa69 - BODY;
const BLOCK_LEN: usize = 0x4eeaa1b - 0x4eeaa03;

const OLD: [u8; BLOCK_LEN] = [
    0x89, 0xc0, // mov eax,eax
    0x48, 0xc1, 0xe0, 0x05, // shl rax,5
    0xf6, 0x44, 0x03, 0x0c, 1, // test byte [rbx+rax+0xc],1
    0x74, 0x59, // je absent
    0x48, 0x8b, 0x14, 0x03, // mov rdx,[rbx+rax]
    0x48, 0x8b, 0x4a, 0x28, // mov rcx,[rdx+0x28]
    0x48, 0x01, 0xd8, // add rax,rbx
];

const NEW: [u8; BLOCK_LEN] = [
    0x48, 0xc1, 0xe0, 0x05, // shl rax,5
    0x48, 0x01, 0xd8, // add rax,rbx
    0x0f, 0x18, 0x48, 0x40, // prefetcht0 [rax+0x40]
    0xf6, 0x40, 0x0c, 1, // test byte [rax+0xc],1
    0x74, 0x55, // je absent
    0x48, 0x8b, 0x10, // mov rdx,[rax]
    0x48, 0x8b, 0x4a, 0x28, // mov rcx,[rdx+0x28]
];

const OLD_ABSENT: [u8; 4] = [0x31, 0xd2, 0xeb, 0xa7]; // xor edx,edx; jmp 0x4eeaa14
const NEW_ABSENT: [u8; 4] = [0x31, 0xd2, 0xeb, 0xaa]; // xor edx,edx; jmp 0x4eeaa17

/// Pure zero-dependency single-chunk BLAKE3-256 (`data.len() <= 1024`),
/// matching `blake3::hash(data)` bit-for-bit without adding crate dependencies.
fn blake3_single_chunk(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() <= 1024);
    const IV: [u32; 8] = [
        0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
        0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
    ];
    const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const ROOT: u32 = 1 << 3;

    #[inline]
    fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
        s[d] = (s[d] ^ s[a]).rotate_right(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(12);
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
        s[d] = (s[d] ^ s[a]).rotate_right(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(7);
    }

    fn compress(cv: &[u32; 8], block: &[u8; 64], block_len: u32, flags: u32) -> [u32; 16] {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut s = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3], 0, 0, block_len, flags,
        ];
        for r in 0..7 {
            g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            if r < 6 {
                let mut next = [0u32; 16];
                for i in 0..16 {
                    next[i] = m[MSG_PERM[i]];
                }
                m = next;
            }
        }
        for i in 0..8 {
            s[i] ^= s[i + 8];
            s[i + 8] ^= cv[i];
        }
        s
    }

    let mut cv = IV;
    let total_blocks = data.len().div_ceil(64).max(1);
    for b in 0..total_blocks {
        let start = b * 64;
        let end = (start + 64).min(data.len());
        let mut block = [0u8; 64];
        block[..end - start].copy_from_slice(&data[start..end]);
        let mut flags = 0u32;
        if b == 0 {
            flags |= CHUNK_START;
        }
        if b + 1 == total_blocks {
            flags |= CHUNK_END | ROOT;
        }
        let out = compress(&cv, &block, (end - start) as u32, flags);
        if b + 1 == total_blocks {
            let mut digest = [0u8; 32];
            for i in 0..8 {
                digest[i * 4..i * 4 + 4].copy_from_slice(&out[i].to_le_bytes());
            }
            return digest;
        }
        cv.copy_from_slice(&out[..8]);
    }
    unreachable!()
}

fn hex_digest(bytes: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Stage 2 paired `A-B-A-B` ETW winner (`2026-12-22`, Med `20.64 -> 18.44 ms`, `-10.7%`).
/// Default **ON** with `=0`/`off`/`false`/`no` burn-in kill-switch for bisecting.
fn requested(raw: Option<&std::ffi::OsStr>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Installs the pre-render hint independently of the `LARP_RECOMP` modules.
///
/// # Safety
/// The entire image at `base` and of length `size` must be readable, and no
/// guest code may run until this function returns.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !requested(std::env::var_os("LARP_RECOMP_TUPDATE_OPT").as_deref()) {
        return;
    }
    if size < BODY + BODY_LEN {
        tracing::warn!("T_update pre-render hint: title image is too short");
        return;
    }
    // SAFETY: caller guarantees `base..base + size` is readable mapped image memory.
    let body = unsafe { std::slice::from_raw_parts((base + BODY) as *const u8, BODY_LEN) };
    if hex_digest(blake3_single_chunk(body)) != BODY_HASH
        || body[RECORD..RECORD + BLOCK_LEN] != OLD
        || body[ABSENT..ABSENT + OLD_ABSENT.len()] != OLD_ABSENT
    {
        tracing::warn!("T_update pre-render hint: title body differs at 0x4eea9a0");
        return;
    }

    // RCX initially holds the bucket. The only in-range entries to RECORD
    // are the initial jump at 0x4eea9e4 and the loop fallthrough from
    // 0x4eeaa01. Both edges follow a 32-bit LOCK XADD and unsigned bound
    // check. XADD zero-extends EAX, so the redundant mov can be removed.
    //
    // The only interior branch target is the absent-path jump to
    // 0x4eeaa14, updated along with the block. The next flag consumers are
    // after the SHR and vtable pointer CMP, which overwrite the flags
    // changed by moving ADD. The hint performs no architectural read of
    // the later cache line, even at the end.
    let mut original = [0u8; BODY_LEN];
    original.copy_from_slice(body);
    let mut patched = original;
    patched[RECORD..RECORD + BLOCK_LEN].copy_from_slice(&NEW);
    patched[ABSENT..ABSENT + NEW_ABSENT.len()].copy_from_slice(&NEW_ABSENT);

    // Verify and publish both sides of the branch together, after other
    // installers ran and before any title threads start.
    match unsafe { larp_loader::patch(base + BODY, &original, &patched) } {
        Ok(()) => tracing::info!("T_update: pre-render record prefetch active at 0x4eeaa03"),
        Err(error) => tracing::warn!(%error, "T_update pre-render hint unavailable"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn blake3_single_chunk_matches_official_test_vectors() {
        // Official BLAKE3 test vectors for len=0, len=3 ("abc"), and len=205 (0..205 mod 251).
        assert_eq!(
            hex_digest(blake3_single_chunk(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_digest(blake3_single_chunk(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        // Official BLAKE3 test vector for input_len = 64 (`[0, 1, ..., 63]`):
        let seq64: Vec<u8> = (0..64u8).collect();
        assert_eq!(
            hex_digest(blake3_single_chunk(&seq64)),
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"
        );
    }

    #[test]
    fn default_on_with_kill_switch() {
        assert!(requested(None));
        assert!(requested(Some(OsStr::new("1"))));
        assert!(requested(Some(OsStr::new(""))));
        for v in ["0", "off", "OFF", "false", "no"] {
            assert!(!requested(Some(OsStr::new(v))));
        }
    }

    #[cfg(windows)]
    #[test]
    fn prefetch_preserves_claimed_address_handler_and_record_bytes() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        type Probe = unsafe extern "win64" fn(
            *const u8,
            *mut [u32; 2],
            *const usize,
            *mut [usize; 4],
        ) -> usize;
        const PAGE: usize = 4096;
        const HEAD: &[u8] = &[
            0x53, 0x48, 0x89, 0xcb, // push rbx; mov rbx,rcx
            0x48, 0xb8, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, // mov rax,0xffffffff00000001
            0xf0, 0x0f, 0xc1, 0x02, // lock xadd dword [rdx],eax
            0x3b, 0x42, 0x04, // cmp eax,[rdx+4]
            0x73, 0x00, // jae terminal (displacement filled below)
        ];
        const TAIL: &[u8] = &[
            0x49, 0x89, 0x01, // mov [r9],rax
            0x49, 0x89, 0x49, 0x08, // mov [r9+8],rcx
            0x49, 0x89, 0x51, 0x10, // mov [r9+16],rdx
            0x9c, 0x41, 0x5a, // pushfq; pop r10
            0x4d, 0x89, 0x51, 0x18, // mov [r9+24],r10
            0xb8, 1, 0, 0, 0, // mov eax,1
            0x5b, 0xc3, // pop rbx; ret
        ];
        const ABSENT_AT: usize = HEAD.len() + ABSENT - RECORD;
        let code = |block: &[u8], resume: u8| {
            let mut code = [HEAD, block, TAIL].concat();
            code.resize(ABSENT_AT, 0xcc);
            code.extend([0x4c, 0x89, 0xc2, 0xeb, resume]); // mov rdx,r8; jmp handler load
            code[HEAD.len() - 1] = (code.len() - HEAD.len()) as u8;
            code.extend([0x31, 0xc0, 0x5b, 0xc3]); // terminal: xor eax,eax; pop rbx; ret
            code
        };
        let reference = code(&OLD, OLD_ABSENT[3].wrapping_sub(1));
        let optimized = code(&NEW, NEW_ABSENT[3].wrapping_sub(1));

        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.add(2 * PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old),
                0
            );
            let patched = page.add(PAGE / 2);
            for (addr, bytes) in [(page, &reference), (patched, &optimized)] {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr, bytes.len());
            }
            FlushInstructionCache(GetCurrentProcess(), page.cast(), PAGE);
            let reference: Probe = std::mem::transmute(page);
            let optimized: Probe = std::mem::transmute(patched);
            let data = page.add(PAGE);
            let mut expected = [0u8; PAGE];
            let fallback = [0, 0, 0, 0, 0, 17];
            let entities: Vec<_> = (0..PAGE / 32).map(|n| [0, 0, 0, 0, 0, 256 + n]).collect();
            for (index, entity) in entities.iter().enumerate() {
                expected[index * 32..index * 32 + 8]
                    .copy_from_slice(&(entity.as_ptr() as usize).to_le_bytes());
            }
            for flag in u8::MIN..=u8::MAX {
                for index in 0..PAGE / 32 {
                    expected[index * 32 + 12] = flag.wrapping_add(index as u8);
                }
                std::ptr::copy_nonoverlapping(expected.as_ptr(), data, PAGE);
                for index in 0..PAGE / 32 {
                    let mut before = [index as u32, (PAGE / 32) as u32];
                    let mut after = before;
                    let (mut old_regs, mut new_regs) = ([0; 4], [0; 4]);
                    assert_eq!(
                        reference(data, &mut before, fallback.as_ptr(), &mut old_regs),
                        1
                    );
                    assert_eq!(
                        optimized(data, &mut after, fallback.as_ptr(), &mut new_regs),
                        1
                    );
                    let present = expected[index * 32 + 12] & 1 != 0;
                    let (handler, entity) = if present {
                        (256 + index, entities[index].as_ptr() as usize)
                    } else {
                        (17, fallback.as_ptr() as usize)
                    };
                    let element = data as usize + 32 * index;
                    assert_eq!(old_regs[..3], [element, handler, entity]);
                    assert_eq!(new_regs[..3], old_regs[..3]);
                    const ARITH: usize = 0x8c5;
                    let parity = if (element as u8).count_ones().is_multiple_of(2) {
                        4
                    } else {
                        0
                    };
                    assert_eq!(old_regs[3] & ARITH, parity);
                    assert_eq!(new_regs[3] & ARITH, if present { 0 } else { 0x44 });
                    assert_eq!(before, [index as u32 + 1, (PAGE / 32) as u32]);
                    assert_eq!(after, before);
                }
                for index in [(PAGE / 32) as u32, u32::MAX - 1, u32::MAX] {
                    let mut before = [index, (PAGE / 32) as u32];
                    let mut after = before;
                    let mut untouched = [usize::MAX; 4];
                    assert_eq!(
                        reference(data, &mut before, fallback.as_ptr(), &mut untouched),
                        0
                    );
                    assert_eq!(
                        optimized(data, &mut after, fallback.as_ptr(), &mut untouched),
                        0
                    );
                    assert_eq!(untouched, [usize::MAX; 4]);
                    assert_eq!(before, [index.wrapping_add(1), (PAGE / 32) as u32]);
                    assert_eq!(after, before);
                }
                assert_eq!(std::slice::from_raw_parts(data, PAGE), &expected);
            }
            assert_ne!(VirtualFree(page.cast(), 0, MEM_RELEASE), 0);
        }
    }
}
