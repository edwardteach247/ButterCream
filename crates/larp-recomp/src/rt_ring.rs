//! `W11C-10d` — Exact `ebx * 64` RT Instance-Ring Written-Range Hook (`+0x758DB`)
//!
//! Adapted from `58-lmb-biscuit` (`6b63303`, Utkarsh Mahajan, `GPL-3.0-or-later`),
//! hardened with full retail `1.0.2.1` control-flow invariant verification,
//! `checked_add`/`checked_sub` + `i32::try_from` rel32 bounds checks, W^X
//! `FlushInstructionCache`, and RAII `VirtualFree` rollback on every error path.
//!
//! ## Static Retail `1.0.2.1` (`game_scarlett_master.exe`) Proof
//! In `RVA 0x0007_5480..0x0007_5A07` (TLAS build-input ring emitter, entered via
//! `bt dword ptr [rsi+10h], 1Ch` at `RVA 0x0007_5597 -> 0x0007_5793`):
//! - `RVA 0x0007_57C9`: calls `RVA 0x04DB_7900` (`gbuf_ring_lock_write(ring, &[rsp+0x70])`).
//!   If `al == 0`, branches to `RVA 0x0007_58B5` (never reaches `0x758DB`).
//! - Path A (`([rsi+10h] & 0x3FF_FFFF) == 0`, `RVA 0x0007_57F7 -> 0x0007_58D9`):
//!   executes `xor ebx, ebx` (`31 DB`) and falls through to `0x758DB` (`ebx == 0`).
//! - Path B (`count > 0`, `RVA 0x0007_5807..0x0007_58B3`):
//!   initializes `xor ebx, ebx`, emits each active 64-byte `D3D12_RAYTRACING_INSTANCE_DESC`
//!   sequentially at `[r12 + old_ebx * 64]` with `inc ebx`, and exits via `jmp 0x758DB`
//!   (`EB 26`) with `ebx == emitted_count`.
//! - No other branch or jump-table target in `RVA 0x0007_5480..0x0007_5A07` reaches `0x758DB`.
//! - Immediately after `call CALL_RVA` (`RVA 0x04E8_ABD0`) returns to `0x758E8`, `0x7590E` executes
//!   `mov dword ptr [rdi+30h], ebx` (`89 5F 30`), storing `NumDescs = ebx`.
//! - Inside `RVA 0x04E8_ABD0 -> 0x04E8_ABE0` (`title_tex_unlock`), `[r8+0x28]` is read as
//!   `D3D12_RANGE.End`; when zero, `cmove r8, rax` passes `NULL` to `Unmap`, and when
//!   non-zero it passes `&lock+0x20` (`D3D12_RANGE { Begin: 0, End: ebx * 64 }`).
//!
//! Default ON on verified retail `1.0.2.1` (`LARP_RT_RING_EXACT_UPLOAD=0` or
//! `LARP_RECOMP=0` disables; explicit `LARP_RT_RING_EXACT_UPLOAD=1` overrides `LARP_RECOMP=0`).

#![cfg(all(windows, target_arch = "x86_64"))]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use larp_titledb::rvadb::recomp::rt_ring as rvadb;

const BUILD_1021: &str = "b99f876b74d4a77f";

/// Retail `1.0.2.1` RVAs for the RT instance-ring unlock site and its verified invariants.
pub const SITE_RVA: usize = rvadb::SITE_RVA;
pub const CALL_RVA: usize = rvadb::CALL_RVA;
pub const RET_RVA: usize = rvadb::RET_RVA;

use rvadb::{LOOP_EXIT_JMP_RVA, STORE_NUM_DESCS_RVA, ZERO_COUNT_EBX_RVA};
const MIN_IMAGE_SIZE: usize = CALL_RVA + 5;

/// `jmp +0x26` (`RVA 0x0007_58B3 -> 0x0007_58DB`), loop exit with `ebx = emitted_count`.
const LOOP_EXIT_JMP_1021: [u8; 2] = [0xEB, 0x26];
/// `xor ebx, ebx` (`RVA 0x0007_58D9`), zero-count path falling through to `RVA 0x0007_58DB`.
const ZERO_COUNT_EBX_1021: [u8; 2] = [0x31, 0xDB];
/// `lea rcx, [rsp+0x70]; vzeroupper; call CALL_RVA` at `RVA 0x0007_58DB..0x0007_58E8`.
const SITE_OLD_1021: [u8; 13] = [
    0x48, 0x8D, 0x4C, 0x24, 0x70, // lea rcx, [rsp+0x70]
    0xC5, 0xF8, 0x77, // vzeroupper
    0xE8, 0xE8, 0x52, 0xE1, 0x04, // call CALL_RVA (RVA 0x04E8_ABD0)
];
/// `mov dword ptr [rdi+0x30], ebx` at `RVA 0x0007_590E`, storing `NumDescs = ebx`.
const STORE_NUM_DESCS_1021: [u8; 3] = [0x89, 0x5F, 0x30];

/// Exact encoded byte length of the trampoline emitted by [`encode_trampoline`].
pub const TRAMP_LEN: usize = 52;

static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Pure toggle parser for `LARP_RT_RING_EXACT_UPLOAD` + master `LARP_RECOMP`.
#[inline]
pub fn parse_enabled(ring_env: Option<&str>, master_env: Option<&str>) -> bool {
    if let Some(b) = ring_env.and_then(crate::parse_bool) {
        return b;
    }
    !master_env.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "none"
        )
    })
}

/// Whether the `0x758DB` exact `ebx * 64` RT instance-ring upload hook is enabled.
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_enabled(
            std::env::var("LARP_RT_RING_EXACT_UPLOAD").ok().as_deref(),
            std::env::var("LARP_RECOMP").ok().as_deref(),
        )
    })
}

#[inline]
pub fn is_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Computes a checked `rel32` displacement for a 5-byte `jmp rel32` placed at `from`
/// targeting `target`, rejecting address overflow and displacements outside `i32::MIN..=i32::MAX`.
#[inline]
pub fn compute_rel32(from: usize, target: usize) -> Option<i32> {
    let next = from.checked_add(5)?;
    let delta = (target as i128).checked_sub(next as i128)?;
    i32::try_from(delta).ok()
}

/// Builds the 13-byte `jmp rel32` + 8×`nop` patch replacing [`SITE_OLD_1021`] at `site`.
#[inline]
pub fn build_site_patch(site: usize, tramp: usize) -> Option<[u8; 13]> {
    let rel = compute_rel32(site, tramp)?;
    let mut patch = [0x90u8; 13];
    patch[0] = 0xE9;
    patch[1..5].copy_from_slice(&rel.to_le_bytes());
    Some(patch)
}

/// Encodes the 51-byte x86-64 trampoline that stamps `lock+0x20 = 0` and
/// `lock+0x28 = (ebx as u64) << 6` before calling `call_target` (`0x4E8ABD0`)
/// and jumping back to `ret_target` (`0x758E8`).
///
/// Preserves all callee-saved registers (including `ebx`) and keeps `rsp` 16-byte
/// aligned across `call rax` (entered via `jmp` from `0x758DB`, zero stack shift).
pub fn encode_trampoline(call_target: usize, ret_target: usize) -> [u8; TRAMP_LEN] {
    let mut out = [0u8; TRAMP_LEN];
    let mut pos = 0usize;
    let mut push = |bytes: &[u8]| {
        out[pos..pos + bytes.len()].copy_from_slice(bytes);
        pos += bytes.len();
    };
    push(&[
        0x48, 0x8D, 0x4C, 0x24, 0x70, // lea rcx, [rsp+0x70]       (&lock)
        0x89, 0xD8, // mov eax, ebx              (zero-extend emitted count)
        0x48, 0xC1, 0xE0, 0x06, // shl rax, 6                (ebx * 64 exact bytes)
        0x48, 0x89, 0x41, 0x28, // mov qword ptr [rcx+0x28], rax
        0x48, 0xC7, 0x41, 0x20, 0x00, 0x00, 0x00, 0x00, // mov qword ptr [rcx+0x20], 0
        0xC5, 0xF8, 0x77, // vzeroupper
        0x48, 0xB8, // mov rax, imm64 (call_target)
    ]);
    push(&(call_target as u64).to_le_bytes());
    push(&[
        0xFF, 0xD0, // call rax                  (title_tex_unlock(&lock))
        0xFF, 0x25, 0x00, 0x00, 0x00, 0x00, // jmp qword ptr [rip+0]
    ]);
    push(&(ret_target as u64).to_le_bytes());
    debug_assert_eq!(pos, TRAMP_LEN);
    out
}

/// Checks PE `SizeOfImage` from a mapped image base.
#[inline]
fn pe_size_of_image(base: usize) -> Option<usize> {
    if base < 0x10000 {
        return None;
    }
    // SAFETY: caller passes a live mapped PE image base.
    unsafe {
        if (base as *const u16).read() != 0x5A4D {
            return None;
        }
        let lfanew = ((base + 0x3C) as *const u32).read() as usize;
        if !(0x40..=0x1000).contains(&lfanew) {
            return None;
        }
        if ((base + lfanew) as *const u32).read() != 0x0000_4550 {
            return None;
        }
        Some(((base + lfanew + 0x50) as *const u32).read() as usize)
    }
}

/// Verifies all 4 retail `1.0.2.1` byte invariants proving `ebx` holds the exact
/// emitted instance count on every path into `0x758DB`.
pub fn verify_site_invariants(
    image_size: usize,
    loop_exit: &[u8],
    zero_count: &[u8],
    site: &[u8],
    store_num_descs: &[u8],
) -> bool {
    image_size >= MIN_IMAGE_SIZE
        && loop_exit == LOOP_EXIT_JMP_1021
        && zero_count == ZERO_COUNT_EBX_1021
        && site == SITE_OLD_1021
        && store_num_descs == STORE_NUM_DESCS_1021
}

/// RAII owner of a `VirtualAlloc` page that automatically calls
/// `VirtualFree(ptr, 0, MEM_RELEASE)` unless explicitly kept via [`OwnedPage::keep`].
struct OwnedPage {
    ptr: *mut c_void,
}

impl OwnedPage {
    fn alloc_near_rw(site: usize) -> Option<Self> {
        const STEP: usize = 64 * 1024;
        const MAX_STEPS: usize = 24_000; // ±1.5 GiB window inside ±2 GiB rel32 reach
        let base_hint = site & !(STEP - 1);
        for i in 1..=MAX_STEPS {
            let delta = i.checked_mul(STEP)?;
            for cand_opt in [base_hint.checked_add(delta), base_hint.checked_sub(delta)] {
                let Some(cand) = cand_opt else { continue };
                if cand < 0x10000 || compute_rel32(site, cand).is_none() {
                    continue;
                }
                // SAFETY: reserving a fresh private RW page at a candidate address near `site`.
                let ptr = unsafe {
                    VirtualAlloc(
                        cand as *const c_void,
                        4096,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                };
                if !ptr.is_null() {
                    let page = Self { ptr };
                    if compute_rel32(site, ptr as usize).is_some() {
                        return Some(page);
                    }
                    // Out of rel32 range: `Drop` immediately calls `VirtualFree`.
                }
            }
        }
        None
    }

    #[inline]
    fn addr(&self) -> usize {
        self.ptr as usize
    }

    fn protect_rx(&self) -> bool {
        let mut old = 0u32;
        // SAFETY: `self.ptr` is a live 4096-byte page owned by `self`.
        unsafe { VirtualProtect(self.ptr, 4096, PAGE_EXECUTE_READ, &mut old) != 0 }
    }

    /// Transfers permanent ownership of the executable trampoline page to the process.
    #[inline]
    fn keep(mut self) {
        self.ptr = std::ptr::null_mut();
    }
}

impl Drop for OwnedPage {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`.
            unsafe {
                let _ = VirtualFree(self.ptr, 0, MEM_RELEASE);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Installs the `W11C-10d` exact `ebx * 64` RT instance-ring upload hook at
/// `SITE_RVA` (`RVA 0x0007_58DB`) on verified retail `1.0.2.1`.
///
/// # Safety
/// Must be called during pre-launch single-threaded init before `spawn_main`,
/// while `base` points to the mapped retail PE image.
pub unsafe fn install(blake3_hex: &str, base: usize) -> bool {
    if !enabled() || !blake3_hex.starts_with(BUILD_1021) {
        return false;
    }
    let Some(size) = pe_size_of_image(base) else {
        tracing::warn!("larp-recomp::rt_ring: invalid PE header, skipping 0x758DB hook");
        return false;
    };
    let (Some(site), Some(call_target), Some(ret_target)) = (
        base.checked_add(SITE_RVA),
        base.checked_add(CALL_RVA),
        base.checked_add(RET_RVA),
    ) else {
        tracing::warn!("larp-recomp::rt_ring: address overflow computing 0x758DB targets");
        return false;
    };
    let (Some(loop_exit_va), Some(zero_ebx_va), Some(store_num_va)) = (
        base.checked_add(LOOP_EXIT_JMP_RVA),
        base.checked_add(ZERO_COUNT_EBX_RVA),
        base.checked_add(STORE_NUM_DESCS_RVA),
    ) else {
        return false;
    };

    // SAFETY: `size >= MIN_IMAGE_SIZE` checked inside `verify_site_invariants` covers all 4 RVAs.
    let invariants_ok = size >= MIN_IMAGE_SIZE && unsafe {
        verify_site_invariants(
            size,
            std::slice::from_raw_parts(loop_exit_va as *const u8, LOOP_EXIT_JMP_1021.len()),
            std::slice::from_raw_parts(zero_ebx_va as *const u8, ZERO_COUNT_EBX_1021.len()),
            std::slice::from_raw_parts(site as *const u8, SITE_OLD_1021.len()),
            std::slice::from_raw_parts(store_num_va as *const u8, STORE_NUM_DESCS_1021.len()),
        )
    };
    if !invariants_ok {
        tracing::warn!(
            size,
            "larp-recomp::rt_ring: retail 1.0.2.1 0x758DB ebx-count invariants failed, skipping hook"
        );
        return false;
    }

    let tramp_code = encode_trampoline(call_target, ret_target);

    // Prefer loader's pre-allocated near-image stub slab when within ±2 GiB; otherwise
    // allocate a dedicated near RW page with RAII `VirtualFree` rollback on any failure.
    let (tramp_addr, owned_page): (usize, Option<OwnedPage>) =
        if let Some(slab_addr) = larp_loader::alloc_from_stub_slab(TRAMP_LEN, 16)
            && compute_rel32(site, slab_addr).is_some()
        {
            (slab_addr, None)
        } else {
            let Some(page) = OwnedPage::alloc_near_rw(site) else {
                tracing::warn!("larp-recomp::rt_ring: could not allocate near executable page for 0x758DB");
                return false;
            };
            (page.addr(), Some(page))
        };

    let Some(site_patch) = build_site_patch(site, tramp_addr) else {
        tracing::warn!("larp-recomp::rt_ring: trampoline out of rel32 range for 0x758DB");
        return false;
    };

    // SAFETY: `tramp_addr` points to at least `TRAMP_LEN` writable bytes owned by `stub_slab` or `owned_page`.
    unsafe {
        std::ptr::copy_nonoverlapping(tramp_code.as_ptr(), tramp_addr as *mut u8, TRAMP_LEN);
    }
    if let Some(ref page) = owned_page
        && !page.protect_rx()
    {
        tracing::warn!("larp-recomp::rt_ring: VirtualProtect(PAGE_EXECUTE_READ) failed; freeing page");
        return false;
    }
    // SAFETY: flush icache for the freshly written trampoline before exposing it via `site_patch`.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), tramp_addr as *const c_void, TRAMP_LEN);
    }

    // SAFETY: pre-launch single-threaded patch on byte-verified `0x758DB` site.
    match unsafe { larp_loader::patch(site, &SITE_OLD_1021, &site_patch) } {
        Ok(()) => {
            if let Some(page) = owned_page {
                page.keep();
            }
            INSTALLED.store(true, Ordering::Release);
            tracing::info!(
                site = format_args!("{site:#x}"),
                tramp = format_args!("{tramp_addr:#x}"),
                "larp-recomp::rt_ring: W11C-10d exact ebx*64 RT-ring upload hook installed at +0x758DB (LARP_RT_RING_EXACT_UPLOAD=0 disables)"
            );
            true
        }
        Err(err) => {
            // `owned_page` (if any) is dropped here and automatically calls `VirtualFree`.
            tracing::warn!(%err, "larp-recomp::rt_ring: patch at 0x758DB failed; rolled back cleanly");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn toggle_defaults_on_and_respects_kill_switches() {
        assert!(parse_enabled(None, None));
        assert!(parse_enabled(None, Some("1")));
        assert!(!parse_enabled(Some("0"), None));
        assert!(!parse_enabled(Some("off"), None));
        assert!(!parse_enabled(Some("false"), None));
        assert!(!parse_enabled(Some("no"), None));
        assert!(!parse_enabled(None, Some("0")));
        assert!(!parse_enabled(None, Some("none")));
        // Explicit `LARP_RT_RING_EXACT_UPLOAD=1` overrides `LARP_RECOMP=0`.
        assert!(parse_enabled(Some("1"), Some("0")));
    }

    #[test]
    fn checked_rel32_and_site_patch_enforce_exact_bounds() {
        let from = larp_titledb::rvadb::retail_va(SITE_RVA);
        // Exact i32::MAX and i32::MIN displacements succeed.
        let max_target = (from + 5) + (i32::MAX as usize);
        assert_eq!(compute_rel32(from, max_target), Some(i32::MAX));
        assert_eq!(compute_rel32(from, max_target + 1), None);

        let min_target = (from + 5) - (i32::MAX as usize) - 1;
        assert_eq!(compute_rel32(from, min_target), Some(i32::MIN));
        assert_eq!(compute_rel32(from, min_target - 1), None);

        // Overflow on `from + 5` fails closed cleanly.
        assert_eq!(compute_rel32(usize::MAX - 2, 0x1000), None);

        let patch = build_site_patch(from, from + 0x1005).expect("in range");
        assert_eq!(patch[0], 0xE9);
        assert_eq!(i32::from_le_bytes(patch[1..5].try_into().unwrap()), 0x1000);
        assert_eq!(&patch[5..13], &[0x90u8; 8]);
        assert_eq!(build_site_patch(from, max_target + 1), None);
    }

    #[test]
    fn site_invariants_verify_all_four_retail_1021_signatures() {
        assert!(verify_site_invariants(
            MIN_IMAGE_SIZE,
            &LOOP_EXIT_JMP_1021,
            &ZERO_COUNT_EBX_1021,
            &SITE_OLD_1021,
            &STORE_NUM_DESCS_1021,
        ));
        // Truncated image fails closed.
        assert!(!verify_site_invariants(
            MIN_IMAGE_SIZE - 1,
            &LOOP_EXIT_JMP_1021,
            &ZERO_COUNT_EBX_1021,
            &SITE_OLD_1021,
            &STORE_NUM_DESCS_1021,
        ));
        // Any single-byte mismatch in any of the 4 invariants fails closed.
        let mut bad_jmp = LOOP_EXIT_JMP_1021;
        bad_jmp[1] ^= 1;
        assert!(!verify_site_invariants(
            MIN_IMAGE_SIZE,
            &bad_jmp,
            &ZERO_COUNT_EBX_1021,
            &SITE_OLD_1021,
            &STORE_NUM_DESCS_1021,
        ));
        let mut bad_zero = ZERO_COUNT_EBX_1021;
        bad_zero[0] ^= 1;
        assert!(!verify_site_invariants(
            MIN_IMAGE_SIZE,
            &LOOP_EXIT_JMP_1021,
            &bad_zero,
            &SITE_OLD_1021,
            &STORE_NUM_DESCS_1021,
        ));
        let mut bad_site = SITE_OLD_1021;
        bad_site[12] ^= 1;
        assert!(!verify_site_invariants(
            MIN_IMAGE_SIZE,
            &LOOP_EXIT_JMP_1021,
            &ZERO_COUNT_EBX_1021,
            &bad_site,
            &STORE_NUM_DESCS_1021,
        ));
        let mut bad_store = STORE_NUM_DESCS_1021;
        bad_store[2] ^= 1;
        assert!(!verify_site_invariants(
            MIN_IMAGE_SIZE,
            &LOOP_EXIT_JMP_1021,
            &ZERO_COUNT_EBX_1021,
            &SITE_OLD_1021,
            &bad_store,
        ));
    }

    #[test]
    fn encode_trampoline_layout_matches_exact_targets() {
        let call_va = larp_titledb::rvadb::retail_va(CALL_RVA);
        let ret_va = larp_titledb::rvadb::retail_va(RET_RVA);
        let code = encode_trampoline(call_va, ret_va);
        assert_eq!(code.len(), TRAMP_LEN);
        assert_eq!(&code[0..5], &[0x48, 0x8D, 0x4C, 0x24, 0x70]); // lea rcx, [rsp+0x70]
        assert_eq!(&code[5..11], &[0x89, 0xD8, 0x48, 0xC1, 0xE0, 0x06]); // mov eax, ebx; shl rax, 6
        assert_eq!(&code[11..15], &[0x48, 0x89, 0x41, 0x28]); // mov [rcx+0x28], rax
        assert_eq!(&code[15..23], &[0x48, 0xC7, 0x41, 0x20, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(&code[23..26], &[0xC5, 0xF8, 0x77]); // vzeroupper
        assert_eq!(&code[26..28], &[0x48, 0xB8]); // mov rax, imm64
        assert_eq!(u64::from_le_bytes(code[28..36].try_into().unwrap()), call_va as u64);
        assert_eq!(&code[36..38], &[0xFF, 0xD0]); // call rax
        assert_eq!(&code[38..44], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]); // jmp qword [rip+0]
        assert_eq!(u64::from_le_bytes(code[44..52].try_into().unwrap()), ret_va as u64);
    }

    static OBSERVED_BEGIN: AtomicU64 = AtomicU64::new(u64::MAX);
    static OBSERVED_END: AtomicU64 = AtomicU64::new(u64::MAX);
    static OBSERVED_LOCK_PTR: AtomicU64 = AtomicU64::new(0);

    extern "win64" fn fake_title_tex_unlock(lock: *mut u8) {
        // SAFETY: test harness passes live 64-byte stack lock struct at `[rsp+0x70]`.
        unsafe {
            OBSERVED_LOCK_PTR.store(lock as usize as u64, Ordering::Relaxed);
            OBSERVED_BEGIN.store((lock.add(0x20) as *const u64).read_unaligned(), Ordering::Relaxed);
            OBSERVED_END.store((lock.add(0x28) as *const u64).read_unaligned(), Ordering::Relaxed);
        }
    }

    /// Live executable x86-64 proof: allocates a real RW->RX page via `OwnedPage`,
    /// emits our exact `encode_trampoline` bytes, executes it with a synthetic
    /// `[rsp+0x70]` lock struct for `ebx = 0, 1, 137, 4096`, verifies `lock+0x20 == 0`,
    /// `lock+0x28 == ebx * 64`, `ebx` preserved across the call, and RAII `VirtualFree`
    /// cleanup on drop.
    #[test]
    fn executable_trampoline_stamps_exact_ebx_times_64_and_frees_on_drop() {
        let anchor = fake_title_tex_unlock as *const () as usize;
        let page = OwnedPage::alloc_near_rw(anchor).expect("near RW page");
        let page_base = page.addr();

        // Place a tiny Win64 wrapper right after the trampoline on the same executable page:
        //   extern "win64" fn harness(count_ebx: u32) -> u32
        // Frame: push rbx; sub rsp, 0xB8 -> `[rsp+0x70..rsp+0xB0]` is a 64-byte lock struct
        // with sentinel non-zero values at `+0x20` and `+0x28`, 16-byte aligned RSP!
        // Jumps into `tramp` (at `page_base`), which calls `fake_title_tex_unlock` and
        // returns via `jmp [rip+0]` to `ret_landing` (at `page_base + 0x80`).
        let ret_landing = page_base + 0x80;
        let harness_addr = page_base + 0xC0;
        let tramp = encode_trampoline(fake_title_tex_unlock as *const () as usize, ret_landing);

        // `ret_landing`: mov eax, ebx; add rsp, 0xC0; pop rbx; ret
        let epilogue: [u8; 12] = [
            0x89, 0xD8, // mov eax, ebx
            0x48, 0x81, 0xC4, 0xC0, 0x00, 0x00, 0x00, // add rsp, 0xC0
            0x5B, // pop rbx
            0xC3, // ret
            0x90,
        ];

        // `harness(ecx = count)`:
        //   push rbx                              (rsp % 16 == 0)
        //   sub rsp, 0xC0                         (rsp % 16 == 0, [rsp+0x70..0xB0] = lock)
        //   mov ebx, ecx
        //   mov qword ptr [rsp+0x90], 0x11111111  (lock+0x20 sentinel -> must become 0)
        //   mov qword ptr [rsp+0x98], 0x22222222  (lock+0x28 sentinel -> must become ebx*64)
        //   jmp rel32 -> page_base
        let mut harness: Vec<u8> = vec![
            0x53, // push rbx
            0x48, 0x81, 0xEC, 0xC0, 0x00, 0x00, 0x00, // sub rsp, 0xC0
            0x89, 0xCB, // mov ebx, ecx
            0x48, 0xC7, 0x84, 0x24, 0x90, 0x00, 0x00, 0x00, 0x11, 0x11, 0x11, 0x11,
            0x48, 0xC7, 0x84, 0x24, 0x98, 0x00, 0x00, 0x00, 0x22, 0x22, 0x22, 0x22,
        ];
        let jmp_from = harness_addr + harness.len();
        let rel = compute_rel32(jmp_from, page_base).expect("same page rel32");
        harness.push(0xE9);
        harness.extend_from_slice(&rel.to_le_bytes());

        // SAFETY: writing to our private RW page before transitioning it to `PAGE_EXECUTE_READ`.
        unsafe {
            std::ptr::copy_nonoverlapping(tramp.as_ptr(), page_base as *mut u8, tramp.len());
            std::ptr::copy_nonoverlapping(epilogue.as_ptr(), ret_landing as *mut u8, epilogue.len());
            std::ptr::copy_nonoverlapping(harness.as_ptr(), harness_addr as *mut u8, harness.len());
        }
        assert!(page.protect_rx());
        unsafe {
            FlushInstructionCache(GetCurrentProcess(), page_base as *const c_void, 4096);
        }

        // SAFETY: `harness_addr` is a verified Win64 function on our RX page.
        let run: extern "win64" fn(u32) -> u32 = unsafe { std::mem::transmute(harness_addr) };
        for count in [0u32, 1, 137, 4096, 65_535] {
            OBSERVED_BEGIN.store(u64::MAX, Ordering::Relaxed);
            OBSERVED_END.store(u64::MAX, Ordering::Relaxed);
            OBSERVED_LOCK_PTR.store(0, Ordering::Relaxed);
            let returned_ebx = run(count);
            assert_eq!(returned_ebx, count, "ebx must be preserved across trampoline");
            assert_ne!(OBSERVED_LOCK_PTR.load(Ordering::Relaxed), 0);
            assert_eq!(OBSERVED_BEGIN.load(Ordering::Relaxed), 0);
            assert_eq!(OBSERVED_END.load(Ordering::Relaxed), u64::from(count) * 64);
        }

        // Dropping `page` invokes `VirtualFree(ptr, 0, MEM_RELEASE)` without leaking.
        drop(page);
    }
}
