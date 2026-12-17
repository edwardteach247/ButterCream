//! PE32+ `.pdata` (`IMAGE_DIRECTORY_ENTRY_EXCEPTION`) and `UNWIND_INFO` analysis.

use std::collections::HashSet;

use anyhow::{Result, bail};
use larp_pe::{ImageInfo, layout};

/// One x86-64 `RUNTIME_FUNCTION` entry from `.pdata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeFunction {
    pub begin_rva: u32,
    pub end_rva: u32,
    pub unwind_rva: u32,
    /// `true` iff `UNWIND_INFO` is simple (`flags == 0`: no EHANDLER, UHANDLER,
    /// or CHAININFO) and no other entry chains to this function.
    pub simple_unwind: bool,
}

impl RuntimeFunction {
    #[inline]
    pub fn size(self) -> u32 {
        self.end_rva.saturating_sub(self.begin_rva)
    }
}

/// Parses every `RUNTIME_FUNCTION` entry in the PE's `EXCEPTION` directory and
/// marks both `UNW_FLAG_CHAININFO` children AND their referenced parent functions
/// as non-simple (`simple_unwind = false`) so outlined/split cold-block functions
/// are never moved.
pub fn parse_pdata(pe: &[u8], info: &ImageInfo) -> Result<Vec<RuntimeFunction>> {
    let Some(dir_off) = layout::data_directory_offset(pe, layout::dir::EXCEPTION) else {
        bail!("PE has no EXCEPTION data directory");
    };
    let pdata_rva = layout::read_u32(pe, dir_off).unwrap_or(0);
    let pdata_size = layout::read_u32(pe, dir_off + 4).unwrap_or(0);
    if pdata_rva == 0 || pdata_size < 12 {
        bail!("PE has empty EXCEPTION directory");
    }
    let Some(file_off) = info.rva_to_file_offset(pdata_rva) else {
        bail!("EXCEPTION directory at rva {pdata_rva:#x} is not file-backed");
    };
    let start = file_off as usize;
    let len = (pdata_size as usize).min(pe.len().saturating_sub(start));
    let slice = &pe[start..start + (len / 12) * 12];

    let mut funcs = Vec::with_capacity(slice.len() / 12);
    let mut chained_parents: HashSet<u32> = HashSet::new();

    for chunk in slice.chunks_exact(12) {
        let begin_rva = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let end_rva = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let unwind_rva = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if begin_rva == 0 && end_rva == 0 {
            continue;
        }
        if end_rva <= begin_rva {
            continue;
        }
        let simple = inspect_unwind_info(pe, info, unwind_rva, end_rva - begin_rva, &mut chained_parents);
        funcs.push(RuntimeFunction {
            begin_rva,
            end_rva,
            unwind_rva,
            simple_unwind: simple,
        });
    }

    funcs.sort_unstable_by_key(|f| f.begin_rva);

    // Also mark any function that is a parent of a CHAININFO entry or overlaps a neighbor.
    for i in 0..funcs.len() {
        if chained_parents.contains(&funcs[i].begin_rva) {
            funcs[i].simple_unwind = false;
        }
        if i + 1 < funcs.len() && funcs[i].end_rva > funcs[i + 1].begin_rva {
            funcs[i].simple_unwind = false;
            funcs[i + 1].simple_unwind = false;
        }
    }

    Ok(funcs)
}

/// Inspects an x86-64 `UNWIND_INFO` record. Returns `true` only when
/// `version <= 2 && flags == 0` (no exception/termination handler, no chain),
/// the record is DWORD-aligned and fully file-backed, and `SizeOfProlog` fits
/// inside `func_size`. If `UNW_FLAG_CHAININFO` (`0x04`) is set, records the
/// chained parent's `begin_rva` in `chained_parents`.
fn inspect_unwind_info(
    pe: &[u8],
    info: &ImageInfo,
    unwind_rva: u32,
    func_size: u32,
    chained_parents: &mut HashSet<u32>,
) -> bool {
    const UNW_FLAG_CHAININFO: u8 = 0x04;
    if unwind_rva == 0 || (unwind_rva & 1) != 0 {
        return false;
    }
    let Some(off) = info.rva_to_file_offset(unwind_rva).map(|o| o as usize) else {
        return false;
    };
    if off + 4 > pe.len() {
        return false;
    }
    let ver_flags = pe[off];
    let version = ver_flags & 0x07;
    let flags = ver_flags >> 3;
    let size_of_prolog = u32::from(pe[off + 1]);
    let count_of_codes = usize::from(pe[off + 2]);
    let aligned_codes = (count_of_codes + 1) & !1;
    if flags & UNW_FLAG_CHAININFO != 0 {
        let chain_off = off + 4 + aligned_codes * 2;
        if chain_off + 12 <= pe.len()
            && let Some(parent_begin) = layout::read_u32(pe, chain_off)
        {
            chained_parents.insert(parent_begin);
        }
        return false;
    }
    if off + 4 + count_of_codes * 2 > pe.len() {
        return false;
    }
    (unwind_rva & 3) == 0 && size_of_prolog <= func_size && (version == 1 || version == 2) && flags == 0
}

/// Maps an RVA inside `.text` to the index of its containing `RUNTIME_FUNCTION`
/// in a `begin_rva`-sorted slice.
#[inline]
pub fn find_function(funcs: &[RuntimeFunction], rva: u32) -> Option<usize> {
    let idx = funcs.partition_point(|f| f.begin_rva <= rva);
    if idx == 0 {
        return None;
    }
    let f = funcs[idx - 1];
    (rva >= f.begin_rva && rva < f.end_rva).then_some(idx - 1)
}

/// Validates that the PE's raw `EXCEPTION` directory (`.pdata` / `.pdata2`) is
/// strictly sorted by `begin_rva`, non-overlapping, and stays within valid RVA
/// bounds of `info` with file-backed `unwind_rva` pointers. Returns the count
/// of non-zero `RUNTIME_FUNCTION` entries verified.
pub fn validate_pdata_entries(pe: &[u8], info: &ImageInfo) -> Result<usize> {
    let Some(dir_off) = layout::data_directory_offset(pe, layout::dir::EXCEPTION) else {
        bail!("PE has no EXCEPTION data directory");
    };
    let pdata_rva = layout::read_u32(pe, dir_off).unwrap_or(0);
    let pdata_size = layout::read_u32(pe, dir_off + 4).unwrap_or(0);
    if pdata_rva == 0 || pdata_size < 12 || (pdata_size % 12) != 0 {
        bail!("invalid EXCEPTION directory (rva={pdata_rva:#x}, size={pdata_size:#x})");
    }
    if pdata_rva.saturating_add(pdata_size) > info.size_of_image {
        bail!(
            "EXCEPTION directory {pdata_rva:#x}..+{pdata_size:#x} exceeds SizeOfImage {:#x}",
            info.size_of_image
        );
    }
    let Some(file_off) = info.rva_to_file_offset(pdata_rva) else {
        bail!("EXCEPTION directory at rva {pdata_rva:#x} is not file-backed");
    };
    let start = file_off as usize;
    let end = start.saturating_add(pdata_size as usize);
    if end > pe.len() {
        bail!("EXCEPTION directory extends past EOF ({end:#x} > {:#x})", pe.len());
    }

    let mut count = 0usize;
    let mut prev_begin = 0u32;
    let mut prev_end = 0u32;
    for (idx, chunk) in pe[start..end].chunks_exact(12).enumerate() {
        let begin_rva = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let end_rva = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let unwind_rva = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if begin_rva == 0 && end_rva == 0 && unwind_rva == 0 {
            continue;
        }
        if begin_rva < 0x1000 || end_rva <= begin_rva || end_rva > info.size_of_image {
            bail!(
                ".pdata[{idx}] has out-of-bounds range {begin_rva:#x}..{end_rva:#x} (SizeOfImage={:#x})",
                info.size_of_image
            );
        }
        if count > 0 {
            if begin_rva <= prev_begin {
                bail!(
                    ".pdata[{idx}] is not strictly sorted ({begin_rva:#x} <= {prev_begin:#x})"
                );
            }
            if begin_rva < prev_end {
                bail!(
                    ".pdata[{idx}] overlaps previous entry ({begin_rva:#x} < {prev_end:#x})"
                );
            }
        }
        if unwind_rva != 0 && (unwind_rva & 1) == 0 {
            if unwind_rva >= info.size_of_image || info.rva_to_file_offset(unwind_rva).is_none() {
                bail!(
                    ".pdata[{idx}] ({begin_rva:#x}..{end_rva:#x}) has invalid unwind_rva {unwind_rva:#x}"
                );
            }
        }
        prev_begin = begin_rva;
        prev_end = end_rva;
        count += 1;
    }
    Ok(count)
}
