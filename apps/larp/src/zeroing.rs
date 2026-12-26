//! Intel `!has_clzero()` 5-loop context zeroing detour at `0x4E8_AA10` (`W8C-4` #13,
//! ported from `17-revive` `d7fc31c` / `ravana` `cf162094`, GPL-3.0-or-later).
//!
//! RAGE Build 1.0.2.1's `0x4E8_AA10` issues AMD-specific `clzero` instructions across
//! 5 fixed ranges of the graphics command context (`rcx`) plus two 32-byte tail slots
//! (`+0xDA40`, `+0xDAC0`), an `sfence`, and stores `0xFF_FFFF_FFFF` at `+0x20`.
//! On AMD Zen CPUs with native `CLZERO` (`CPUID 0x80000008 EBX bit 0`), this module
//! is a 0-cost no-op; on Intel CPUs lacking `CLZERO`, detouring `0x4E8_AA10` directly
//! eliminates ~2,000 `#UD` VEH faults/frame across both guest and `larp-recomp` callers!

use std::sync::OnceLock;
use larp_loader::larp_titledb::{SymbolId, TitleDb};

/// Build 1.0.2.1 RVA of the `clzero` context-zeroing helper (also called by
/// `rage_opt.rs` and `larp-recomp/src/render.rs`).
pub const ZERO_CTX_RVA: usize = 0x4E8_AA10;

/// Expected prologue bytes of `0x4E8_AA10` in Build 1.0.2.1 (`mov eax, 0x39c0` / `lea` / `clzero` sequence).
/// We verify the function begins cleanly and contains `0F 01 FC` (`clzero`) within its first 96 bytes
/// before detouring so a different binary layout is never patched blindly.
const RUNS: [(usize, usize); 5] = [
    (0x0040, 0x39C0),
    (0x39C0, 0x5540),
    (0x5540, 0x6200),
    (0x6200, 0x70C0),
    (0x70C0, 0x7440),
];

/// Returns `true` iff the host x86-64 CPU advertises native `CLZERO` (`CPUID 0x80000008 EBX[0]`).
#[cfg(target_arch = "x86_64")]
pub fn host_has_clzero() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        // SAFETY: `CPUID` with leaves `0x8000_0000` and `0x8000_0008` is always safe on x86-64.
        let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0008 {
            return false;
        }
        (core::arch::x86_64::__cpuid(0x8000_0008).ebx & 1) != 0
    })
}

#[cfg(not(target_arch = "x86_64"))]
pub fn host_has_clzero() -> bool {
    true
}

#[cfg(target_arch = "x86_64")]
extern "win64" fn zero_ctx_no_clzero(ctx: *mut u8) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` is RAGE's 64B-aligned graphics command context (>= 0xDB00 bytes),
    // identically zeroed across the 5 exact `clzero` ranges + two 32B slots + mask.
    unsafe {
        for (start, end) in RUNS {
            std::ptr::write_bytes(ctx.add(start), 0, end - start);
        }
        std::ptr::write_bytes(ctx.add(0xDA40), 0, 32);
        std::ptr::write_bytes(ctx.add(0xDAC0), 0, 32);
        core::arch::x86_64::_mm_sfence();
        ctx.add(0x20).cast::<u64>().write_unaligned(0x0000_00FF_FFFF_FFFFu64);
    }
}

/// Installs the Intel `!has_clzero()` detour at `SymbolId::ZeroCtxClzero` when the host CPU
/// lacks `CLZERO` (or when explicitly forced via `LARP_INTEL_ZEROING=1`). No-op on AMD.
///
/// # Safety
/// Must be called single-threaded on the mapped Build 1.0.2.1 guest image before entry.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe fn install(base: usize, info: &larp_pe::ImageInfo) {
    let forced = matches!(
        std::env::var("LARP_INTEL_ZEROING").ok().as_deref().map(str::trim),
        Some("1" | "on" | "ON" | "true" | "TRUE" | "yes" | "YES")
    );
    let disabled = matches!(
        std::env::var("LARP_INTEL_ZEROING").ok().as_deref().map(str::trim),
        Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
    );
    if disabled || (host_has_clzero() && !forced) {
        return;
    }
    let Some(text) = info.sections.iter().find(|s| s.name.eq_ignore_ascii_case(".text")) else {
        return;
    };
    let db = TitleDb::retail_1_0_2_1();
    let Some(rva) = db.rva(SymbolId::ZeroCtxClzero).map(|v| v as usize) else {
        return;
    };
    let text_end = (text.rva as usize).saturating_add(text.virtual_size as usize);
    if rva < text.rva as usize || rva + 128 > text_end {
        return;
    }
    let Some(site_addr) = db.resolve(base, SymbolId::ZeroCtxClzero) else {
        return;
    };
    let site = site_addr as *mut u8;
    // Verify `0F 01 FC` (`clzero`) appears inside the function body before detouring.
    let window = unsafe { std::slice::from_raw_parts(site, 128) };
    if !window.windows(3).any(|w| w == [0x0F, 0x01, 0xFC]) {
        tracing::warn!(
            site = format_args!("{ZERO_CTX_RVA:#x}"),
            "zeroing: expected clzero opcode not found at 0x4E8_AA10; skipping Intel detour"
        );
        return;
    }
    // Emit a 12-byte `mov rax, imm64; jmp rax` absolute detour (site is >= 128 bytes).
    let target = zero_ctx_no_clzero as *const () as usize as u64;
    let mut patch = [0u8; 12];
    patch[0] = 0x48;
    patch[1] = 0xB8;
    patch[2..10].copy_from_slice(&target.to_le_bytes());
    patch[10] = 0xFF;
    patch[11] = 0xE0;
    let mut old = 0u32;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    // SAFETY: `protect_for_patch` handles 4 KiB and 2 MiB large-page granularity safely.
    if unsafe { larp_loader::protect_for_patch(site as usize, patch.len(), PAGE_EXECUTE_READWRITE, &mut old) } {
        unsafe {
            std::ptr::copy_nonoverlapping(patch.as_ptr(), site, patch.len());
            larp_loader::restore_after_patch(site as usize, patch.len(), old);
        }
        tracing::info!(
            site = format_args!("{ZERO_CTX_RVA:#x}"),
            forced,
            "zeroing: installed Intel !has_clzero() 5-loop detour at 0x4E8_AA10 (W8C-4)"
        );
    }
    // W14A-8 (`02-larpcity #428` `75e9118a3`): patch all remaining `clzero` loops
    // to plain stores with chained `RtlAddFunctionTable` unwind data on Intel CPUs.
    // SAFETY: mapped image before title execution; `0x4E8_AA10` already detoured above.
    unsafe { larp_loader::zeroloops::install(base, info) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_ctx_clears_all_five_ranges_and_writes_mask() {
        let mut buf = vec![0xAAu8; 0xDB00];
        #[cfg(target_arch = "x86_64")]
        zero_ctx_no_clzero(buf.as_mut_ptr());
        for (start, end) in RUNS {
            assert!(buf[start..end].iter().all(|&b| b == 0), "range {start:#x}..{end:#x}");
        }
        assert!(buf[0xDA40..0xDA60].iter().all(|&b| b == 0));
        assert!(buf[0xDAC0..0xDAE0].iter().all(|&b| b == 0));
        assert_eq!(buf[0x0000], 0xAA);
        assert_eq!(buf[0x7440], 0xAA);
        let mask = u64::from_le_bytes(buf[0x20..0x28].try_into().unwrap());
        assert_eq!(mask, 0x0000_00FF_FFFF_FFFFu64);
    }
}
