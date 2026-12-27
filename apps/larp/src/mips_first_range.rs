//! Entry-0 range guard for the title's texture mip job add-entry routine
//! (`02-larpcity da3ec4ed7 #1402`, GPL-3.0-or-later, `W22A-3(d)`).
//!
//! For contiguous mip classes, the title subtracts the end of entry `idx - 1`
//! from entry `idx`'s end even when `idx == 0`, reading `0xFFFF_FFFF` entries
//! (8 GiB) past the class table. When `r14d == 0`, this stub skips the
//! subtraction cleanly so the registers and flags match the non-contiguous path.

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use larp_loader::larp_titledb::w22_b2::{
    MIPS_ADD_ENTRY_RVA, MIPS_FIRST_RANGE_CODE, MIPS_FIRST_RANGE_RVA,
};

/// Replacement for `MIPS_FIRST_RANGE_CODE` called from the patched site; the
/// return address sits between `rsp` and the title's local flag (now `+0x36`).
const GUARDED: [u8; 23] = [
    0x80, 0x7C, 0x24, 0x36, 0x00, // cmp byte [rsp+36h], 0
    0x74, 0x0F, // je out
    0x45, 0x85, 0xF6, // test r14d, r14d
    0x74, 0x0A, // jz out
    0x45, 0x8D, 0x46, 0xFF, // lea r8d, [r14-1]
    0x66, 0x47, 0x2B, 0x4C, 0x47, 0x18, // sub r9w, [r15+r8*2+18h]
    0xC3, // out: ret
];

const PAST: usize = 0x400;

/// Returns whether `site..site + len` sits cleanly on instruction boundaries
/// inside `code` with no direct branch landing strictly inside it.
fn whole(code: &[u8], site: usize, len: usize) -> bool {
    let (mut starts, mut ends) = (false, false);
    for i in Decoder::with_ip(64, code, 0, DecoderOptions::NONE).iter() {
        starts |= i.ip() == site as u64;
        ends |= i.ip() == (site + len) as u64;
        let jumps = matches!(
            i.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        );
        if jumps && (site as u64 + 1..(site + len) as u64).contains(&i.near_branch_target()) {
            return false;
        }
    }
    starts && ends
}

/// Installs the entry-0 range guard when `code` bytes and instruction boundaries
/// match retail `1.0.2.1` inside `size` bytes at `base`.
///
/// # Safety
/// The image of `size` bytes is mapped at `base` and no title thread runs yet.
pub(super) unsafe fn install(base: usize, size: usize) {
    const WITHOUT: &str = "a texture asked for whole may fault on its first mip level";
    let from_entry = MIPS_FIRST_RANGE_RVA.saturating_sub(MIPS_ADD_ENTRY_RVA);
    let need = from_entry + MIPS_FIRST_RANGE_CODE.len() + PAST;
    if MIPS_ADD_ENTRY_RVA.checked_add(need).is_none_or(|end| end > size) {
        tracing::warn!("mips: first_range site lies outside mapped image: {WITHOUT}");
        return;
    }
    // SAFETY: range verified inside mapped image above.
    let code = unsafe { std::slice::from_raw_parts((base + MIPS_ADD_ENTRY_RVA) as *const u8, need) };
    if !whole(code, from_entry, MIPS_FIRST_RANGE_CODE.len()) {
        tracing::warn!(
            rva = format_args!("{MIPS_FIRST_RANGE_RVA:#x}"),
            "mips: first_range instructions do not match retail boundaries: {WITHOUT}"
        );
        return;
    }
    // SAFETY: whole instructions with no interior branch targets; `call_stub`
    // re-checks `MIPS_FIRST_RANGE_CODE` verbatim before patching.
    match unsafe {
        larp_loader::call_stub(
            base + MIPS_FIRST_RANGE_RVA,
            &MIPS_FIRST_RANGE_CODE,
            &GUARDED,
        )
    } {
        Ok(()) => tracing::info!(
            rva = format_args!("{MIPS_FIRST_RANGE_RVA:#x}"),
            "mips: guarded entry-0 first-range subtraction (#1402)"
        ),
        Err(e) => tracing::warn!(
            rva = format_args!("{MIPS_FIRST_RANGE_RVA:#x}"),
            "mips: first_range guard not placed: {e}: {WITHOUT}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_accepts_clean_boundaries_and_rejects_mid_instruction_jumps() {
        // nop; cmp byte [rsp+2Eh], 0; je +10; lea r8d,[r14-1]; sub r9w,[r15+r8*2+18h]; ret
        let mut buf = vec![0x90u8];
        buf.extend_from_slice(&MIPS_FIRST_RANGE_CODE);
        buf.push(0xC3);
        assert!(whole(&buf, 1, MIPS_FIRST_RANGE_CODE.len()));
        assert!(!whole(&buf, 2, MIPS_FIRST_RANGE_CODE.len() - 1));
    }
}
