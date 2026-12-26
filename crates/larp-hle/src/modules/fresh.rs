// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `122-pandik` (`WERFESR`, commit `b4a573fe533743d3e8f21dbce0bfaf2c45d7470f`,
// `crates/larp-gpu/src/fresh.rs`, GPL-3.0-or-later).
//! Discard paged-out whole 4 KiB / 64 KiB pages before streaming overwrites
//! them so 16 GB / HDD-pagefile hosts never wait to read stale pagefile bytes
//! back before replacing them.
//!
//! Default ON (`LARP_FRESH_DISCARD=0|off|false|no` disables). Delegates to the
//! single shared implementation in `larp_gpu::pager` (live on `WarmPool` and
//! reused small-slot hand-outs) with zero duplication and NEVER calls
//! `K32EmptyWorkingSet`.

pub use larp_gpu::pager::{fresh_enabled as on, fresh_overwritten as overwritten, fresh_stage0_stats as stage0_stats};

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualUnlock,
    };

    const PAGE: usize = 4096;

    #[test]
    fn fresh_discard_gives_up_paged_out_whole_pages_and_preserves_neighbors() {
        const PAGES: usize = 300;
        let (disc_before, calls_before, _) = stage0_stats();
        // SAFETY: owned allocation freed once before returning.
        unsafe {
            let at = VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!at.is_null());
            at.write_bytes(0x07, PAGES * PAGE);
            // Resident pages must NOT be discarded.
            overwritten(at, PAGES * PAGE);
            let (disc_resident, calls_after_res, _) = stage0_stats();
            if on() {
                assert_eq!(calls_after_res, calls_before + 1);
                assert_eq!(disc_resident, disc_before);
            }
            // Unlocking non-locked pages removes them from the working set.
            VirtualUnlock(at.cast(), PAGES * PAGE);
            overwritten(at.add(10), (PAGES - 1) * PAGE);
            let (disc_after, calls_after, _) = stage0_stats();
            if on() {
                assert!(calls_after >= calls_before + 2);
                assert!(
                    disc_after >= disc_before + (PAGES as u64 - 8),
                    "expected >= {} discarded pages, got {}",
                    PAGES as u64 - 8,
                    disc_after - disc_before
                );
            }
            let all = std::slice::from_raw_parts_mut(at, PAGES * PAGE);
            assert!(all[..PAGE].iter().all(|&b| b == 0x07), "shared head page preserved");
            assert!(
                all[(PAGES - 1) * PAGE..].iter().all(|&b| b == 0x07),
                "shared tail page preserved"
            );
            all[PAGE..(PAGES - 1) * PAGE].fill(0x09);
            assert!(all[PAGE..(PAGES - 1) * PAGE].iter().all(|&b| b == 0x09));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }
}
