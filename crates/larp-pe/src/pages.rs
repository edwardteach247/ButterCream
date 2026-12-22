//! Pure page-granularity planning for manually mapped PE images.
//!
//! Extracted from `larp-loader::windows` so the 2 MiB `MEM_LARGE_PAGES` /
//! 4 KiB manual-map decisions (chunk protections, span alignment, alloc
//! sizing, stub-slab carving, finalize run coalescing) are unit-testable
//! on any host. This crate never touches the OS; `windows.rs` applies the
//! results via `VirtualAlloc`/`VirtualProtect`.
//!
//! All arithmetic is overflow-checked: the previous inline code used
//! `next_multiple_of` (panics on overflow) and `saturating_add` (silently
//! wraps the end), which could produce a `VirtualProtect` range past the
//! mapping. Helpers here return `None` instead.

use crate::SectionInfo;

/// `PAGE_READONLY` (Win32).
pub const PAGE_READONLY: u32 = 0x02;
/// `PAGE_READWRITE` (Win32).
pub const PAGE_READWRITE: u32 = 0x04;
/// `PAGE_EXECUTE_READ` (Win32).
pub const PAGE_EXECUTE_READ: u32 = 0x20;
/// `PAGE_EXECUTE_READWRITE` (Win32).
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;

/// `SCN_MEM_EXECUTE` section characteristic.
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// `SCN_MEM_WRITE` section characteristic.
const SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Windows protection bits only (masks out `PAGE_GUARD` etc.).
fn prot_bits(p: u32) -> u32 {
    p & 0xFF
}

/// `true` when a `MEM_LARGE_PAGES` span already has `RWX` protection and a
/// request for `RWX` or `RW` is therefore already satisfied, even though
/// Windows rejects small-range `VirtualProtect` on large pages.
pub fn large_page_already_writable(current_prot: u32, requested_prot: u32) -> bool {
    prot_bits(current_prot) == PAGE_EXECUTE_READWRITE
        && matches!(
            prot_bits(requested_prot),
            PAGE_EXECUTE_READWRITE | PAGE_READWRITE
        )
}

/// Computes the union Windows page protection for a `[chunk_start ..
/// chunk_end)` RVA range given the PE's section table. Any section
/// overlapping the range contributes its EXECUTE/WRITE bits; a chunk with
/// both becomes `PAGE_EXECUTE_READWRITE` (the safe union — splitting it
/// would require finer granularity than the OS offers for large pages).
///
/// Section extent is `max(virtual_size, file_size)`, matching the loader's
/// mapping behavior. Empty ranges are read-only.
pub fn chunk_protection(sections: &[SectionInfo], chunk_start: u32, chunk_end: u32) -> u32 {
    if chunk_end <= chunk_start {
        return PAGE_READONLY;
    }
    let mut exec = false;
    let mut write = false;
    for s in sections {
        let s_start = s.rva;
        let s_end = s.rva.saturating_add(s.virtual_size.max(s.file_size));
        if s_start < chunk_end && s_end > chunk_start {
            if s.characteristics & SCN_MEM_EXECUTE != 0 {
                exec = true;
            }
            if s.characteristics & SCN_MEM_WRITE != 0 {
                write = true;
            }
        }
    }
    match (exec, write) {
        (true, true) => PAGE_EXECUTE_READWRITE,
        (true, false) => PAGE_EXECUTE_READ,
        (false, true) => PAGE_READWRITE,
        (false, false) => PAGE_READONLY,
    }
}

/// Aligns `[addr, addr + len)` outward to `granularity` (a power of two),
/// as required by `VirtualProtect` on `MEM_LARGE_PAGES` spans. A zero
/// length is treated as one byte, matching the previous inline behavior.
/// Returns `None` for a non-power-of-two granularity or on overflow.
pub fn align_span(addr: usize, len: usize, granularity: usize) -> Option<(usize, usize)> {
    if granularity == 0 || !granularity.is_power_of_two() {
        return None;
    }
    let start = addr & !(granularity - 1);
    let end = addr
        .checked_add(len.max(1))?
        .checked_next_multiple_of(granularity)?;
    Some((start, end - start))
}

/// Sizes a manual image allocation: `size_of_image` rounded up to
/// `granularity`, plus the trailing stub slab. Returns `None` on a bad
/// granularity or overflow (callers must not allocate a wrapped size).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManualAllocPlan {
    pub image_alloc_size: usize,
    pub total_alloc_size: usize,
}

pub fn plan_manual_alloc(
    size_of_image: usize,
    granularity: usize,
    stub_slab_len: usize,
) -> Option<ManualAllocPlan> {
    if granularity == 0 || !granularity.is_power_of_two() {
        return None;
    }
    let image_alloc_size = size_of_image.checked_next_multiple_of(granularity)?;
    let total_alloc_size = image_alloc_size.checked_add(stub_slab_len)?;
    Some(ManualAllocPlan {
        image_alloc_size,
        total_alloc_size,
    })
}

/// Carves `len` bytes, aligned to `align`, from a bump slab starting at
/// `cur` and ending (exclusive) at `end`. `align` is normalized up to at
/// least 16 and to a power of two. Returns `(aligned_addr, next_cur)` or
/// `None` when the request is empty, misaligned beyond `u64` range, or
/// does not fit. Pure form of the CAS loop in `alloc_from_stub_slab`.
pub fn carve_from_slab(cur: usize, end: usize, len: usize, align: usize) -> Option<(usize, usize)> {
    if len == 0 || cur == 0 || cur > end {
        return None;
    }
    if align > 1 << 62 {
        return None;
    }
    let align = align.max(16).next_power_of_two();
    let aligned = cur.checked_add(align - 1)? & !(align - 1);
    let next = aligned.checked_add(len)?;
    if next > end {
        return None;
    }
    Some((aligned, next))
}

/// One coalesced run of consecutive equal-protection granularity chunks
/// for `finalize_large_page_protections`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FinalizeRun {
    pub start_rva: u32,
    pub count: usize,
    pub protection: u32,
}

/// Plans the finalize pass over `[0, image_alloc_size)` in `granularity`
/// chunks, coalescing adjacent chunks with equal protection. Returns an
/// empty vec for a bad granularity. Chunks whose RVA would overflow `u32`
/// end the plan (PE RVAs are `u32`; a larger image cannot be represented).
pub fn plan_finalize_runs(
    sections: &[SectionInfo],
    granularity: usize,
    image_alloc_size: usize,
) -> Vec<FinalizeRun> {
    if granularity == 0
        || !granularity.is_power_of_two()
        || granularity > u32::MAX as usize
        || image_alloc_size == 0
    {
        return Vec::new();
    }
    let n_chunks = image_alloc_size / granularity;
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < n_chunks {
        let start = match (i as u64 * granularity as u64).try_into() {
            Ok(v) => v,
            Err(_) => break,
        };
        let prot = chunk_protection(sections, start, start.saturating_add(granularity as u32));
        let mut run_end = i + 1;
        while run_end < n_chunks {
            let nrva: u32 = match (run_end as u64 * granularity as u64).try_into() {
                Ok(v) => v,
                Err(_) => break,
            };
            if chunk_protection(sections, nrva, nrva.saturating_add(granularity as u32)) != prot {
                break;
            }
            run_end += 1;
        }
        runs.push(FinalizeRun {
            start_rva: start,
            count: run_end - i,
            protection: prot,
        });
        i = run_end;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sec(name: &str, rva: u32, vsize: u32, fsize: u32, chars: u32) -> SectionInfo {
        SectionInfo {
            name: name.into(),
            rva,
            virtual_size: vsize,
            file_offset: 0,
            file_size: fsize,
            characteristics: chars,
        }
    }

    fn sample_sections() -> Vec<SectionInfo> {
        vec![
            sec(".text", 0x1000, 0x3FF_000, 0x3FF_000, 0x6000_0020), // RX
            sec(".rdata", 0x400_000, 0x100_000, 0x100_000, 0x4000_0040), // R
            sec(".data", 0x500_000, 0x200_000, 0x100_000, 0xC000_0040), // RW
        ]
    }

    #[test]
    fn chunk_protection_unions_overlapping_sections_at_2mib_boundaries() {
        let sections = sample_sections();
        assert_eq!(chunk_protection(&sections, 0, 0x200_000), PAGE_EXECUTE_READ);
        assert_eq!(
            chunk_protection(&sections, 0x200_000, 0x400_000),
            PAGE_EXECUTE_READ
        );
        assert_eq!(
            chunk_protection(&sections, 0x400_000, 0x600_000),
            PAGE_READWRITE
        );
        assert_eq!(
            chunk_protection(&sections, 0x800_000, 0xA00_000),
            PAGE_READONLY
        );
        // Empty / inverted ranges are read-only, never a panic.
        assert_eq!(chunk_protection(&sections, 0x1000, 0x1000), PAGE_READONLY);
        assert_eq!(chunk_protection(&sections, 0x2000, 0x1000), PAGE_READONLY);
    }

    #[test]
    fn chunk_protection_uses_max_virtual_and_file_size() {
        // file_size beyond virtual_size still contributes (loader maps it).
        let sections = vec![sec(".data", 0x1000, 0x1000, 0x3000, 0xC000_0040)];
        assert_eq!(chunk_protection(&sections, 0x2000, 0x3000), PAGE_READWRITE);
    }

    #[test]
    fn chunk_protection_exec_plus_write_is_rwx_union() {
        let sections = vec![
            sec(".text", 0x1000, 0x1000, 0x1000, 0x6000_0020),
            sec(".data", 0x1800, 0x1000, 0x1000, 0xC000_0040), // overlaps .text
        ];
        assert_eq!(
            chunk_protection(&sections, 0, 0x2000),
            PAGE_EXECUTE_READWRITE
        );
    }

    #[test]
    fn large_page_writable_fallback_only_accepts_existing_rwx() {
        assert!(large_page_already_writable(
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_READWRITE
        ));
        assert!(large_page_already_writable(
            PAGE_EXECUTE_READWRITE,
            PAGE_READWRITE
        ));
        assert!(!large_page_already_writable(
            PAGE_EXECUTE_READWRITE,
            PAGE_READONLY
        ));
        assert!(!large_page_already_writable(
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE
        ));
        assert!(!large_page_already_writable(PAGE_READONLY, PAGE_READWRITE));
        // Guard bits are masked before comparison.
        assert!(large_page_already_writable(
            PAGE_EXECUTE_READWRITE | 0x100,
            PAGE_READWRITE | 0x100
        ));
    }

    #[test]
    fn align_span_rounds_outward_and_rejects_bad_granularity() {
        assert_eq!(align_span(0x201, 0x10, 0x200_000), Some((0, 0x200_000)));
        assert_eq!(
            align_span(0x200_000, 0x200_000, 0x200_000),
            Some((0x200_000, 0x200_000))
        );
        assert_eq!(align_span(0x1234, 0, 0x1000), Some((0x1000, 0x1000)));
        assert_eq!(align_span(0x1234, 4, 3000), None);
        assert_eq!(align_span(0x1234, 4, 0), None);
        assert_eq!(align_span(usize::MAX - 3, 8, 0x1000), None);
    }

    #[test]
    fn plan_manual_alloc_rounds_and_checks_overflow() {
        let p = plan_manual_alloc(0x1_2345_000, 0x200_000, 0x200_000).unwrap();
        assert_eq!(p.image_alloc_size, 0x1240_0000);
        assert_eq!(p.total_alloc_size, 0x1260_0000);
        assert_eq!(plan_manual_alloc(usize::MAX, 0x200_000, 0x200_000), None);
        assert_eq!(plan_manual_alloc(0x1000, 3000, 0x1000), None);
        assert_eq!(plan_manual_alloc(0x1000, 0x1000, usize::MAX), None);
    }

    #[test]
    fn carve_from_slab_aligns_normalizes_and_bounds_checks() {
        assert_eq!(
            carve_from_slab(0x1001, 0x2000, 0x100, 16),
            Some((0x1010, 0x1110))
        );
        // Non-power-of-two align rounds up to 32.
        assert_eq!(
            carve_from_slab(0x1001, 0x2000, 0x100, 24),
            Some((0x1020, 0x1120))
        );
        assert_eq!(carve_from_slab(0, 0x2000, 0x100, 16), None);
        assert_eq!(carve_from_slab(0x1000, 0x2000, 0, 16), None);
        assert_eq!(carve_from_slab(0x1F00, 0x2000, 0x200, 16), None);
        assert_eq!(carve_from_slab(usize::MAX, usize::MAX, 1, 16), None);
        assert_eq!(carve_from_slab(0x1000, 0x2000, 0x100, 1 << 63), None);
    }

    #[test]
    fn plan_finalize_runs_coalesces_equal_protections() {
        let runs = plan_finalize_runs(&sample_sections(), 0x200_000, 0xA00_000);
        assert_eq!(
            runs,
            vec![
                FinalizeRun {
                    start_rva: 0,
                    count: 2,
                    protection: PAGE_EXECUTE_READ
                },
                FinalizeRun {
                    start_rva: 0x400_000,
                    count: 2,
                    protection: PAGE_READWRITE
                },
                FinalizeRun {
                    start_rva: 0x800_000,
                    count: 1,
                    protection: PAGE_READONLY
                },
            ]
        );
        assert!(plan_finalize_runs(&sample_sections(), 3000, 0xA00_000).is_empty());
        assert!(plan_finalize_runs(&sample_sections(), 0x200_000, 0).is_empty());
        assert!(plan_finalize_runs(&sample_sections(), 0, 0xA00_000).is_empty());
    }
}
