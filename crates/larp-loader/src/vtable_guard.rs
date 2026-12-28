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
    // `W22A-3(b)` (`02-larpcity f5b818880 #1400`): pre-lock stale-job check before `lock(obj+0x10)`.
    // MUST run BEFORE `apply_stale_job_guard()` because `STALE_JOB_PRELOCK_RVA` (`0x27efa9`, 32 B)
    // covers `JOB_SITE_RVA` (`0x27efb8`, 9 B); patching `0x27efb8` first makes pre-lock fail with `Differs`.
    let prelock = StaleJobPreLockSpec {
        rva: larp_titledb::w22_b2::STALE_JOB_PRELOCK_RVA,
        code: larp_titledb::w22_b2::STALE_JOB_PRELOCK_CODE,
        call_at: larp_titledb::w22_b2::STALE_JOB_PRELOCK_CALL_AT,
        lock_rva: larp_titledb::w22_b2::STALE_JOB_LOCK_RVA,
        lock_entry: larp_titledb::w22_b2::STALE_JOB_LOCK_ENTRY,
        rdata_start_rva: larp_titledb::w22_b2::RDATA_START_RVA,
        rdata_len: larp_titledb::w22_b2::RDATA_LEN,
    };
    // SAFETY: caller guarantees mapped image before title execution.
    let prelock_res = unsafe { apply_stale_job_prelock_guard(base, size, prelock) };
    match prelock_res {
        Patched::Done => tracing::info!(
            "vtable guard: title+0x27efa9 pre-lock stale-job guard active (#1400, LARP_STALE_JOB_GUARD=0 disables)"
        ),
        Patched::Differs => {
            tracing::warn!("vtable guard: not patched, bytes at pre-lock stale-job site differ")
        }
        Patched::Failed(why) => tracing::warn!(why, "vtable guard: pre-lock stale-job guard not patched"),
    }
    if should_apply_stale_job_fallback(prelock_res) {
        // SAFETY: caller guarantees mapped image before title execution.
        match unsafe { apply_stale_job_guard(base, size) } {
            Patched::Done => tracing::info!(
                "vtable guard: title+0x27efb8 stale-job vtable guarded against non-.rdata targets (W15A-8 fallback)"
            ),
            Patched::Differs => {
                tracing::warn!("vtable guard: not patched, bytes at title+0x27efb8 differ")
            }
            Patched::Failed(why) => tracing::warn!(why, "vtable guard: title+0x27efb8 not patched"),
        }
    }
    Some(res)
}

#[inline]
fn should_apply_stale_job_fallback(prelock: Patched) -> bool {
    prelock != Patched::Done
}

/// Retail `1.0.2.1` stale-job site (`W15A-8`, `L11-moscow-squirrel 82eeaab`).
pub const JOB_SITE_RVA: usize = 0x0027_efb8;
const JOB_STOCK_BYTES: [u8; 9] = [
    0x49, 0x8b, 0x07, // mov rax, [r15]
    0x4c, 0x89, 0xf9, // mov rcx, r15
    0xff, 0x50, 0x08, // call qword ptr [rax+8]
];
const RDATA_START_RVA: u32 = larp_titledb::w22_b2::RDATA_START_RVA;
const RDATA_LEN: u32 = larp_titledb::w22_b2::RDATA_LEN;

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
    fn stale_job_fallback_runs_only_when_prelock_not_done() {
        assert!(!should_apply_stale_job_fallback(Patched::Done));
        assert!(should_apply_stale_job_fallback(Patched::Differs));
        assert!(should_apply_stale_job_fallback(Patched::Failed("disabled")));

        // Verify the exact overlap that required running pre-lock first.
        let pre_start = larp_titledb::w22_b2::STALE_JOB_PRELOCK_RVA;
        let pre_end = pre_start + larp_titledb::w22_b2::STALE_JOB_PRELOCK_CODE.len();
        let job_end = JOB_SITE_RVA + JOB_STOCK_BYTES.len();
        assert!(pre_start <= JOB_SITE_RVA && job_end <= pre_end);
    }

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

    #[test]
    fn stale_job_prelock_stub_calls_lock_in_rdata_and_skips_outside() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const SZ: usize = 0x1000;
        // SAFETY: self-contained scratch code/data page allocated and freed in this test.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                SZ,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert!(mem != 0);
            let rdata_start = (mem + 0x400) as u64;
            let rdata_len = 0x100u32;
            // lock_fn: mov eax, 1 ; ret
            let lock_fn: [u8; 6] = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
            std::ptr::copy_nonoverlapping(lock_fn.as_ptr(), (mem + 0x100) as *mut u8, lock_fn.len());
            // skip_fn: mov eax, 2 ; ret
            let skip_fn: [u8; 6] = [0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3];
            std::ptr::copy_nonoverlapping(skip_fn.as_ptr(), (mem + 0x120) as *mut u8, skip_fn.len());
            // stub at mem + 0x200
            let stub = build_stale_job_prelock_stub(
                rdata_start,
                rdata_len,
                (mem + 0x100) as u64,
                (mem + 0x120) as u64,
            );
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (mem + 0x200) as *mut u8, stub.len());
            // harness(obj_ptr: rcx): push r15 ; mov r15, rcx ; call stub ; pop r15 ; ret
            // Wait: `call stub` pushes return addr into harness; if invalid skips `add rsp, 8` and
            // jumps to `skip_fn` (`mov eax, 2; ret`), wait — keep `r15` restored by putting `ret_ok`!
            // harness(obj_ptr: rcx) returns 1 if valid lock ran, 2 if invalid jumped to skip_addr:
            //   push r15 ; mov r15, rcx ; call stub(rel32) ; pop r15 ; ret
            // On invalid path, `add rsp, 8` drops `call stub`'s return addr, leaving saved r15 on stack,
            // so `skip_addr` pops r15, sets eax=2, ret: `[0x41, 0x5f, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3]`.
            let skip_pop: [u8; 8] = [0x41, 0x5f, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3];
            std::ptr::copy_nonoverlapping(skip_pop.as_ptr(), (mem + 0x120) as *mut u8, skip_pop.len());
            let mut harness = [0u8; 13];
            harness[0..5].copy_from_slice(&[0x41, 0x57, 0x49, 0x89, 0xcf]); // push r15; mov r15, rcx
            harness[5] = 0xe8; // call mem + 0x200
            harness[6..10].copy_from_slice(&(0x200i32 - 10).to_le_bytes());
            harness[10..13].copy_from_slice(&[0x41, 0x5f, 0xc3]); // pop r15; ret
            std::ptr::copy_nonoverlapping(harness.as_ptr(), mem as *mut u8, harness.len());
            FlushInstructionCache(GetCurrentProcess(), mem as *const _, 0x300);

            let valid_obj = rdata_start + 0x20;
            let invalid_obj = (mem + 0x600) as u64;
            let f: unsafe extern "system" fn(*const u64) -> u32 = std::mem::transmute(mem);
            assert_eq!(f(&valid_obj), 1, "valid .rdata vtable must call lock");
            assert_eq!(f(&invalid_obj), 2, "non-.rdata vtable must pop return and jump to skip");
            let null_vtable = 0u64;
            assert_eq!(f(&null_vtable), 2, "null vtable must skip");
            VirtualFree(mem as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// Parameterized pre-lock stale-job vtable guard (`02-larpcity f5b818880 #1400`,
/// GPL-3.0-or-later): checks `[r15]` lies in `[rdata_start, rdata_start + rdata_len)`
/// **before** calling `lock(object + 0x10)` so a recycled freed object neither
/// deadlocks on a garbage lock nor executes a non-`.rdata` vtable. All RVAs come
/// from `larp-titledb`.
#[derive(Debug, Clone, Copy)]
pub struct StaleJobPreLockSpec {
    pub rva: usize,
    pub code: [u8; 32],
    pub call_at: usize,
    pub lock_rva: usize,
    pub lock_entry: [u8; 8],
    pub rdata_start_rva: u32,
    pub rdata_len: u32,
}

/// Builds a 58-byte stub replacing the `call lock` (`E8 rel32`) instruction inside
/// the job worker:
/// - `[r15]` inside `.rdata`: tail-calls `lock_addr` (`mov rax, lock_addr; jmp rax`),
///   leaving `call`'s return address (`at + 5`) and `rcx` untouched.
/// - `[r15]` outside `.rdata`: pops `call`'s return address (`add rsp, 8`) and jumps
///   straight past the unlock (`skip_addr`).
pub fn build_stale_job_prelock_stub(
    rdata_start: u64,
    rdata_len: u32,
    lock_addr: u64,
    skip_addr: u64,
) -> [u8; 58] {
    let mut out = [0u8; 58];
    let mut i = 0;
    // mov rax, [r15] (3 B)
    out[i..i + 3].copy_from_slice(&[0x49, 0x8b, 0x07]);
    i += 3;
    // mov r10, rdata_start (10 B; volatile GPR, leaves rcx intact)
    out[i..i + 2].copy_from_slice(&[0x49, 0xba]);
    i += 2;
    out[i..i + 8].copy_from_slice(&rdata_start.to_le_bytes());
    i += 8;
    // mov r11, rax (3 B)
    out[i..i + 3].copy_from_slice(&[0x49, 0x89, 0xc3]);
    i += 3;
    // sub r11, r10 (3 B)
    out[i..i + 3].copy_from_slice(&[0x4d, 0x29, 0xd3]);
    i += 3;
    // cmp r11, rdata_len (7 B)
    out[i..i + 3].copy_from_slice(&[0x49, 0x81, 0xfb]);
    i += 3;
    out[i..i + 4].copy_from_slice(&rdata_len.to_le_bytes());
    i += 4;
    // jae invalid (+12 B: mov rax, imm64 [10 B] + jmp rax [2 B])
    out[i..i + 2].copy_from_slice(&[0x73, 0x0c]);
    i += 2;
    // valid: mov rax, lock_addr; jmp rax (12 B)
    out[i..i + 2].copy_from_slice(&[0x48, 0xb8]);
    i += 2;
    out[i..i + 8].copy_from_slice(&lock_addr.to_le_bytes());
    i += 8;
    out[i..i + 2].copy_from_slice(&[0xff, 0xe0]);
    i += 2;
    // invalid: add rsp, 8 (4 B); jmp qword ptr [rip+0] (6 B); skip_addr (8 B)
    out[i..i + 4].copy_from_slice(&[0x48, 0x83, 0xc4, 0x08]);
    i += 4;
    out[i..i + 6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    i += 6;
    out[i..i + 8].copy_from_slice(&skip_addr.to_le_bytes());
    debug_assert_eq!(i + 8, out.len());
    out
}

/// Installs the parameterized pre-lock stale-job guard (`02-larpcity f5b818880 #1400`)
/// replacing `spec.rva + spec.call_at` (`call lock`) with a `call rel32` into our stub
/// only when `LARP_STALE_JOB_GUARD != 0` and all stock bytes match.
///
/// # Safety
/// The image at `base` of `size` bytes is mapped and no title thread is running yet.
pub unsafe fn apply_stale_job_prelock_guard(
    base: usize,
    size: usize,
    spec: StaleJobPreLockSpec,
) -> Patched {
    if std::env::var_os("LARP_STALE_JOB_GUARD").is_some_and(|v| v == "0") {
        return Patched::Failed("disabled by LARP_STALE_JOB_GUARD=0");
    }
    if spec.call_at + 5 > spec.code.len()
        || spec.rva.checked_add(spec.code.len()).is_none_or(|end| end > size)
        || spec.lock_rva.checked_add(spec.lock_entry.len()).is_none_or(|end| end > size)
        || (spec.rdata_start_rva as usize).saturating_add(spec.rdata_len as usize) > size
    {
        return Patched::Failed("outside the image");
    }
    // SAFETY: range verified inside mapped image above.
    let (there, lock_there) = unsafe {
        (
            std::slice::from_raw_parts((base + spec.rva) as *const u8, spec.code.len()),
            std::slice::from_raw_parts((base + spec.lock_rva) as *const u8, spec.lock_entry.len()),
        )
    };
    if there != spec.code || lock_there != spec.lock_entry {
        return Patched::Differs;
    }
    let at = base + spec.rva + spec.call_at;
    let Ok(page) = crate::tls::near(at, 4096) else {
        return Patched::Failed("no room for stub near title");
    };
    let to = page as usize;
    let Ok(rel) = i32::try_from(to as i64 - (at + 5) as i64) else {
        return Patched::Failed("stub out of rel32 reach");
    };
    let stub = build_stale_job_prelock_stub(
        (base as u64).wrapping_add(u64::from(spec.rdata_start_rva)),
        spec.rdata_len,
        (base + spec.lock_rva) as u64,
        (base + spec.rva + spec.code.len()) as u64,
    );
    let mut patch = [0u8; 5];
    patch[0] = 0xE8; // call rel32 into stub (valid tail-calls lock; invalid pops + jumps to skip_addr)
    patch[1..5].copy_from_slice(&rel.to_le_bytes());
    let mut old = 0u32;
    // SAFETY: caller guarantees mapped image before title execution; make stub RX before patching site.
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
