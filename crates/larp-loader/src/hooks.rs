//! Per-build addresses in known title builds.
//!
//! Only per-build offsets live here (nothing of the title
//! itself). Every lookup checks the build's hash first.

use larp_titledb::rvadb::recomp::hooks::{
    FIXUP_CALLER_RVA as FIXUP_CALLER, FIXUP_MISS_TRAP_RVA as FIXUP_MISS_TRAP,
    WATCHDOG_HEARTBEAT_RVA as HEARTBEAT, WATCHDOG_QUIT_RVA as WATCHDOG_QUIT,
    WATCHDOG_TRAP_RVA as WATCHDOG_TRAP,
};
use larp_titledb::rvadb::resolve_rva;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The address of the title's watchdog heartbeat (`title+0x71b6338`, [`HEARTBEAT`])
/// in the image at `base` whose original BLAKE3 is `hash`; `None` for another build.
///
/// Three of the title's functions store a time there as it advances. The watchdog
/// thread looks at it once a second and ends the process when it has not changed
/// for 30 looks in a row, or when a section the title marked as GPU work has been
/// open for 300 s (the loop's first form only). The handler it calls decodes
/// "GPU Loc Sig" and writes 0x4d8bd421 to address 0: the kill the crash reports
/// show. Only the watchdog reads the heartbeat, and only to see whether it
/// changed, so a value written to it from outside counts as the title advancing.
pub fn watchdog_heartbeat(base: usize, hash: &blake3::Hash) -> Option<usize> {
    hash.to_hex()
        .starts_with(BUILD_1_0_2_1)
        .then_some(resolve_rva(base, HEARTBEAT))
}

/// Where the watchdog kills the process (title+0x23cf683):
/// `mov dword ptr [0], 0x4d8bd421`.
const WATCHDOG_TRAP_BYTES: [u8; 11] = [0xc7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xd4, 0x8b, 0x4d];

/// The address of the title's watchdog quit flag (bit 0 of the byte at
/// `title+0x71b6340`, [`WATCHDOG_QUIT`]) in the image at `base` whose original
/// BLAKE3 is `hash`, when the watchdog's trap is where it was found; `None`
/// for another build.
pub fn watchdog_quit_flag(base: usize, hash: &blake3::Hash) -> Option<usize> {
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        return None;
    }
    // SAFETY: inside the mapped image of the build the offsets were read
    // from; code is readable.
    let found = unsafe {
        std::slice::from_raw_parts(
            resolve_rva(base, WATCHDOG_TRAP) as *const u8,
            WATCHDOG_TRAP_BYTES.len(),
        )
    };
    (found == WATCHDOG_TRAP_BYTES).then_some(resolve_rva(base, WATCHDOG_QUIT))
}

/// Retail 1.0.2.1 streamed-resource fixup miss trap (`title+0x4da6315`, `57-larp-more-better`):
/// `int3; xor eax, eax; ret`.
const FIXUP_MISS_TRAP_BYTES: [u8; 4] = [0xcc, 0x31, 0xc0, 0xc3];
const FIXUP_CALLER_BYTES: [u8; 25] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x3a, 0x48, 0x85, 0xff, 0x74, 0x11, 0x48, 0x89, 0xd6, 0x48, 0x89,
    0xfa, 0xe8, 0x17, 0x00, 0x00, 0x00,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FixupSite {
    Found { trap: usize, caller_return: usize },
    OtherBuild,
    Moved,
}

pub(crate) fn fixup_miss_site(base: usize, hash: &blake3::Hash) -> FixupSite {
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        return FixupSite::OtherBuild;
    }
    // SAFETY: inside the mapped 1.0.2.1 image; code pages are readable.
    let (trap, caller) = unsafe {
        (
            std::slice::from_raw_parts(
                resolve_rva(base, FIXUP_MISS_TRAP) as *const u8,
                FIXUP_MISS_TRAP_BYTES.len(),
            ),
            std::slice::from_raw_parts(
                resolve_rva(base, FIXUP_CALLER) as *const u8,
                FIXUP_CALLER_BYTES.len(),
            ),
        )
    };
    fixup_site_from(base, trap, caller)
}

fn fixup_site_from(base: usize, trap: &[u8], caller: &[u8]) -> FixupSite {
    if trap == FIXUP_MISS_TRAP_BYTES && caller == FIXUP_CALLER_BYTES {
        FixupSite::Found {
            trap: resolve_rva(base, FIXUP_MISS_TRAP),
            caller_return: resolve_rva(base, FIXUP_CALLER + FIXUP_CALLER_BYTES.len()),
        }
    } else {
        FixupSite::Moved
    }
}

#[cfg(test)]
mod fixup_site_tests {
    use super::*;
    use larp_titledb::rvadb::RETAIL_1_0_2_1_IMAGE_BASE;
    use larp_titledb::rvadb::recomp::hooks::FIXUP_CALLER_RETURN_RVA;

    #[test]
    fn the_fixup_trap_is_armed_only_where_both_known_byte_runs_are_found() {
        let base = RETAIL_1_0_2_1_IMAGE_BASE;
        assert_eq!(
            fixup_site_from(base, &FIXUP_MISS_TRAP_BYTES, &FIXUP_CALLER_BYTES),
            FixupSite::Found {
                trap: resolve_rva(base, FIXUP_MISS_TRAP),
                caller_return: resolve_rva(base, FIXUP_CALLER_RETURN_RVA),
            }
        );
        let mut wrong_trap = FIXUP_MISS_TRAP_BYTES;
        wrong_trap[0] = 0x90;
        assert_eq!(fixup_site_from(base, &wrong_trap, &FIXUP_CALLER_BYTES), FixupSite::Moved);
        let mut wrong_caller = FIXUP_CALLER_BYTES;
        wrong_caller[0] = 0x90;
        assert_eq!(fixup_site_from(base, &FIXUP_MISS_TRAP_BYTES, &wrong_caller), FixupSite::Moved);
    }
}
