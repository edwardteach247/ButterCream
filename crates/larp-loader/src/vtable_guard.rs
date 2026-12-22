//! Guards the retail 1.0.2.1 devirtualized boolean getter (`title+0x4dfa570`)
//! against out-of-image vtable pointers during streaming object teardown
//! (`36-revictory-punk` `7af42a5`, GPL-3.0-or-later).
//!
//! At `+0x4dfa570`, the title loads `rax = [rcx]`, `rdx = title+0x5f0a2b0`,
//! `rax = [rax+0x38]`, compares `rax == rdx` (fast inline path returning
//! `*(u8*)(rcx + 0x19)`), and on mismatch jumps via `jmp rax` at `+0x4dfa590`.
//! A recycled/freed object can hold non-pointer data in slot `+0x38`
//! (observed: `rax = 0x100000001`), causing an unhandled execute AV.
//!
//! Patching `+0x4dfa590..+0x4dfa595` (`jmp rax ; int3 ; int3`) to a 27-byte
//! stub verifies `rax` lies inside `[image_base, image_base + size)` before
//! tail-calling `jmp rax`, returning `0` (`false`) otherwise. The inline fast
//! path is untouched. Opt out via `LARP_VTABLE_GUARD=0`.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SWITCH: &str = "LARP_VTABLE_GUARD";
pub const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `+0x4dfa570`: start of the devirtualized getter.
pub const FUNC_RVA: usize = 0x04df_a570;
/// Offset of `jmp rax ; int3 ; int3` (`+0x4dfa590`) from [`FUNC_RVA`].
const JMP_OFF: usize = 0x20;
/// `rdx` holds `image_base + DEVIRT_TARGET_RVA` when `+0x4dfa590` is reached.
const DEVIRT_TARGET_RVA: u32 = 0x05f0_a2b0;

/// Exact stock bytes of `+0x4dfa570..+0x4dfa595` in retail 1.0.2.1.
const STOCK_BYTES: [u8; 37] = [
    0x48, 0x85, 0xc9, // test rcx, rcx
    0x74, 0x17, // jz +0x17
    0x48, 0x8b, 0x01, // mov rax, [rcx]
    0x48, 0x8d, 0x15, 0x31, 0xfd, 0x10, 0x01, // lea rdx, [rip+0x110fd31] (title+0x5f0a2b0)
    0x48, 0x8b, 0x40, 0x38, // mov rax, [rax+0x38]
    0x48, 0x39, 0xd0, // cmp rax, rdx
    0x75, 0x08, // jne +0x08 (+0x4dfa590)
    0x8a, 0x41, 0x19, // mov al, [rcx+0x19]
    0xc3, // ret
    0x31, 0xc0, // xor eax, eax
    0xeb, 0xfb, // jmp -5 (ret)
    0x48, 0xff, 0xe0, // jmp rax
    0xcc, 0xcc, // int3 padding
];

/// Outcome of [`apply_asked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    Differs,
    Failed(&'static str),
}

fn enabled(switch: Option<&std::ffi::OsStr>) -> bool {
    switch.is_none_or(|v| v != "0")
}

/// Builds the 27-byte bounds-check stub:
/// `sub rdx, DEVIRT_TARGET_RVA ; sub rax, rdx ; cmp rax, image_size ; jae ret_zero ; add rax, rdx ; jmp rax ; ret_zero: xor eax, eax ; ret`.
pub fn build_stub(image_size: u32) -> Option<[u8; 27]> {
    if image_size == 0 || image_size > i32::MAX as u32 {
        return None;
    }
    let mut out = [0u8; 27];
    out[0..3].copy_from_slice(&[0x48, 0x81, 0xea]);
    out[3..7].copy_from_slice(&DEVIRT_TARGET_RVA.to_le_bytes());
    out[7..10].copy_from_slice(&[0x48, 0x29, 0xd0]);
    out[10..12].copy_from_slice(&[0x48, 0x3d]);
    out[12..16].copy_from_slice(&image_size.to_le_bytes());
    out[16..18].copy_from_slice(&[0x73, 0x06]);
    out[18..21].copy_from_slice(&[0x48, 0x01, 0xd0]);
    out[21..24].copy_from_slice(&[0x48, 0xff, 0xe0]);
    out[24..27].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    Some(out)
}

/// Applies the `+0x4dfa570` vtable guard and `+0x27efb8` stale-job guard (`W15A-8`,
/// `L11-moscow-squirrel 82eeaab`, GPL-3.0-or-later) on retail 1.0.2.1 unless `LARP_VTABLE_GUARD=0`.
///
/// # Safety
/// The image at `base` of `size` bytes is mapped and no title thread runs yet.
pub unsafe fn apply_asked(base: usize, size: usize, build_hash: &str) -> Option<Patched> {
    if !enabled(std::env::var_os(SWITCH).as_deref()) {
        tracing::info!("vtable guard: off ({SWITCH}=0)");
        return None;
    }
    if build_hash != RETAIL_BUILD {
        return None;
    }
    // SAFETY: caller guarantees mapped image before title execution.
    let res = unsafe { apply(base, size) };
    match res {
        Patched::Done => tracing::info!(
            "vtable guard: title+0x4dfa570 guarded against out-of-image vtable targets ({SWITCH}=0 disables)"
        ),
        Patched::Differs => {
            tracing::warn!("vtable guard: not patched, bytes at title+0x4dfa570 differ")
        }
        Patched::Failed(why) => tracing::warn!(why, "vtable guard: not patched"),
    }
    // SAFETY: caller guarantees mapped image before title execution.
    match unsafe { apply_stale_job_guard(base, size) } {
        Patched::Done => tracing::info!(
            "vtable guard: title+0x27efb8 stale-job vtable guarded against non-.rdata targets (W15A-8)"
        ),
        Patched::Differs => {
            tracing::warn!("vtable guard: not patched, bytes at title+0x27efb8 differ")
        }
        Patched::Failed(why) => tracing::warn!(why, "vtable guard: title+0x27efb8 not patched"),
    }
    Some(res)
}

/// Retail `1.0.2.1` stale-job site (`W15A-8`, `L11-moscow-squirrel 82eeaab`).
pub const JOB_SITE_RVA: usize = 0x0027_efb8;
const JOB_STOCK_BYTES: [u8; 9] = [
    0x49, 0x8b, 0x07, // mov rax, [r15]
    0x4c, 0x89, 0xf9, // mov rcx, r15
    0xff, 0x50, 0x08, // call qword ptr [rax+8]
];
const RDATA_START_RVA: u32 = 0x05f4_1000;
const RDATA_LEN: u32 = 0x067e_1c0c - RDATA_START_RVA;

/// Builds the position-independent stale-job guard stub (`W15A-8`):
/// checks `[r15]` lies in `[rdata_start, rdata_start + rdata_len)` before
/// executing `mov rcx, r15; call [rax+8]`, returning straight to `ret_addr`.
pub fn build_stale_job_stub(rdata_start: u64, rdata_len: u32, ret_addr: u64) -> [u8; 48] {
    let mut out = [0u8; 48];
    let mut i = 0;
    // mov rax, [r15]
    out[i..i + 3].copy_from_slice(&[0x49, 0x8b, 0x07]);
    i += 3;
    // mov rcx, rdata_start
    out[i..i + 2].copy_from_slice(&[0x48, 0xb9]);
    i += 2;
    out[i..i + 8].copy_from_slice(&rdata_start.to_le_bytes());
    i += 8;
    // mov rdx, rax
    out[i..i + 3].copy_from_slice(&[0x48, 0x89, 0xc2]);
    i += 3;
    // sub rdx, rcx
    out[i..i + 3].copy_from_slice(&[0x48, 0x29, 0xca]);
    i += 3;
    // cmp rdx, rdata_len
    out[i..i + 3].copy_from_slice(&[0x48, 0x81, 0xfa]);
    i += 3;
    out[i..i + 4].copy_from_slice(&rdata_len.to_le_bytes());
    i += 4;
    // jae skip (+6 bytes: mov rcx, r15; call [rax+8])
    out[i..i + 2].copy_from_slice(&[0x73, 0x06]);
    i += 2;
    // mov rcx, r15
    out[i..i + 3].copy_from_slice(&[0x4c, 0x89, 0xf9]);
    i += 3;
    // call qword ptr [rax+8]
    out[i..i + 3].copy_from_slice(&[0xff, 0x50, 0x08]);
    i += 3;
    // skip: jmp qword ptr [rip+0] (abs64 ret_addr)
    out[i..i + 6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    i += 6;
    out[i..i + 8].copy_from_slice(&ret_addr.to_le_bytes());
    debug_assert_eq!(i + 8, out.len());
    out
}

unsafe fn apply_stale_job_guard(base: usize, size: usize) -> Patched {
    if JOB_SITE_RVA
        .checked_add(JOB_STOCK_BYTES.len())
        .is_none_or(|end| end > size)
        || (RDATA_START_RVA as usize).saturating_add(RDATA_LEN as usize) > size
    {
        return Patched::Failed("outside the image");
    }
    let at = base + JOB_SITE_RVA;
    // SAFETY: checked inside mapped image above.
    let there = unsafe { std::slice::from_raw_parts(at as *const u8, JOB_STOCK_BYTES.len()) };
    if there != JOB_STOCK_BYTES {
        return Patched::Differs;
    }
    let Ok(page) = crate::tls::near(at, 4096) else {
        return Patched::Failed("no room for stub near title");
    };
    let to = page as usize;
    let Ok(rel) = i32::try_from(to as i64 - (at + 5) as i64) else {
        return Patched::Failed("stub out of rel32 reach");
    };
    let stub = build_stale_job_stub(
        (base as u64).wrapping_add(u64::from(RDATA_START_RVA)),
        RDATA_LEN,
        (at + JOB_STOCK_BYTES.len()) as u64,
    );
    let mut patch = [0x90u8; JOB_STOCK_BYTES.len()];
    patch[0] = 0xE9;
    patch[1..5].copy_from_slice(&rel.to_le_bytes());

    let mut old = 0u32;
    // SAFETY: fresh RW page from `tls::near`, made RX before publishing `jmp`.
    unsafe {
        std::ptr::copy_nonoverlapping(stub.as_ptr(), page, stub.len());
        if VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Patched::Failed("VirtualProtect(stub) failed");
        }
        FlushInstructionCache(GetCurrentProcess(), page.cast(), stub.len());
        let mut old_code = 0u32;
        if !crate::windows::protect_for_patch(at, patch.len(), PAGE_EXECUTE_READWRITE, &mut old_code) {
            return Patched::Failed("VirtualProtect(site) failed");
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
        crate::windows::restore_after_patch(at, patch.len(), old_code);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, patch.len());
    }
    Patched::Done
}

unsafe fn apply(base: usize, size: usize) -> Patched {
    if FUNC_RVA
        .checked_add(STOCK_BYTES.len())
        .is_none_or(|end| end > size)
    {
        return Patched::Failed("outside the image");
    }
    let Some(size_u32) = u32::try_from(size).ok().filter(|&s| s <= i32::MAX as u32) else {
        return Patched::Failed("image size out of range");
    };
    let Some(stub) = build_stub(size_u32) else {
        return Patched::Failed("could not build stub");
    };
    let func_ptr = base + FUNC_RVA;
    // SAFETY: checked inside mapped image above.
    let there = unsafe { std::slice::from_raw_parts(func_ptr as *const u8, STOCK_BYTES.len()) };
    if there != STOCK_BYTES {
        return Patched::Differs;
    }
    let at = func_ptr + JMP_OFF;
    let Ok(page) = crate::tls::near(at, 4096) else {
        return Patched::Failed("no room for stub near title");
    };
    let to = page as usize;
    let Ok(rel) = i32::try_from(to as i64 - (at + 5) as i64) else {
        return Patched::Failed("stub out of rel32 reach");
    };
    let mut jmp = [0xE9u8; 5];
    jmp[1..5].copy_from_slice(&rel.to_le_bytes());

    let mut old = 0u32;
    // SAFETY: fresh RW page from `tls::near`, made RX before publishing `jmp`.
    unsafe {
        std::ptr::copy_nonoverlapping(stub.as_ptr(), page, stub.len());
        if VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Patched::Failed("VirtualProtect(stub) failed");
        }
        FlushInstructionCache(GetCurrentProcess(), page.cast(), stub.len());
        let mut old_code = 0u32;
        if !crate::windows::protect_for_patch(at, jmp.len(), PAGE_EXECUTE_READWRITE, &mut old_code) {
            return Patched::Failed("VirtualProtect(site) failed");
        }
        std::ptr::copy_nonoverlapping(jmp.as_ptr(), at as *mut u8, jmp.len());
        crate::windows::restore_after_patch(at, jmp.len(), old_code);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, jmp.len());
    }
    Patched::Done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_on_and_zero_disables() {
        assert!(enabled(None));
        assert!(enabled(Some(std::ffi::OsStr::new("1"))));
        assert!(!enabled(Some(std::ffi::OsStr::new("0"))));
    }

    #[test]
    fn stub_calls_in_range_targets_and_returns_zero_for_garbage() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let image_size: u32 = 0x10000;
        let stub = build_stub(image_size).unwrap();
        let wrapper: [u8; 5] = [0x48, 0x89, 0xc8, 0xeb, 0x0b];
        let callee: [u8; 6] = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
        // SAFETY: self-contained fake image allocated and freed within this test.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                image_size as usize,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert!(base != 0);
            std::ptr::copy_nonoverlapping(wrapper.as_ptr(), base as *mut u8, wrapper.len());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (base + 0x10) as *mut u8, stub.len());
            std::ptr::copy_nonoverlapping(callee.as_ptr(), (base + 0x200) as *mut u8, callee.len());
            FlushInstructionCache(GetCurrentProcess(), base as *const _, 0x210);
            let f: unsafe extern "system" fn(u64, u64) -> u8 = std::mem::transmute(base);
            let fake_rdx = (base as u64).wrapping_add(u64::from(DEVIRT_TARGET_RVA));
            assert_eq!(f((base + 0x200) as u64, fake_rdx), 1);
            assert_eq!(f(0x1_0000_0001, fake_rdx), 0);
            assert_eq!(f(0, fake_rdx), 0);
            assert_eq!(f((base + image_size as usize) as u64, fake_rdx), 0);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn stale_job_stub_encodes_rdata_bounds_and_return_jump() {
        let stub = build_stale_job_stub(0x1_45f4_1000, RDATA_LEN, 0x1_4027_efc1);
        assert_eq!(&stub[0..3], &[0x49, 0x8b, 0x07]);
        assert_eq!(&stub[3..5], &[0x48, 0xb9]);
        assert_eq!(u64::from_le_bytes(stub[5..13].try_into().unwrap()), 0x1_45f4_1000);
        assert_eq!(&stub[22..26], &RDATA_LEN.to_le_bytes());
        assert_eq!(&stub[26..28], &[0x73, 0x06]);
        assert_eq!(&stub[34..40], &[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(u64::from_le_bytes(stub[40..48].try_into().unwrap()), 0x1_4027_efc1);
    }
}
