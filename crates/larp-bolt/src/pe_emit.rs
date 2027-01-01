//! PE32+ section appender (`.pdata2` + 2 MiB-aligned `.text.hot`) and `BCBOLT01`
//! provenance footer reader/writer.

use anyhow::{Result, bail};
use larp_pe::{ImageInfo, layout};

/// 48-byte provenance trailer appended at EOF of every BOLT-optimized PE.
/// Ignored by the Windows PE loader; verified by `apps/larp/src/run.rs` so all
/// retail 1.0.2.1 hooks keep matching `original_hash` while mapping the optimized PE.
pub const FOOTER_MAGIC: [u8; 8] = *b"BCBOLT01";
pub const FOOTER_SIZE: usize = 52;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoltProvenance {
    pub source_hash: [u8; 32],
    pub moved_count: u32,
    pub hot_bytes: u32,
    pub hot_section_rva: u32,
}

impl BoltProvenance {
    pub fn to_bytes(self) -> [u8; FOOTER_SIZE] {
        let mut out = [0u8; FOOTER_SIZE];
        out[0..32].copy_from_slice(&self.source_hash);
        out[32..36].copy_from_slice(&self.moved_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.hot_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.hot_section_rva.to_le_bytes());
        out[44..52].copy_from_slice(&FOOTER_MAGIC);
        out
    }

    pub fn from_pe_bytes(pe: &[u8]) -> Option<Self> {
        if pe.len() < FOOTER_SIZE {
            return None;
        }
        let tail = &pe[pe.len() - FOOTER_SIZE..];
        if tail[44..52] != FOOTER_MAGIC {
            return None;
        }
        let mut source_hash = [0u8; 32];
        source_hash.copy_from_slice(&tail[0..32]);
        let moved_count = u32::from_le_bytes(tail[32..36].try_into().ok()?);
        let hot_bytes = u32::from_le_bytes(tail[36..40].try_into().ok()?);
        let hot_section_rva = u32::from_le_bytes(tail[40..44].try_into().ok()?);
        Some(Self {
            source_hash,
            moved_count,
            hot_bytes,
            hot_section_rva,
        })
    }
}

/// Checked counterpart of [`plan_new_section_vas`] that returns an error
/// instead of panicking on `u32` RVA overflow.
pub fn try_plan_new_section_vas(
    info: &ImageInfo,
    section_alignment: u32,
    pdata2_len: u32,
) -> Result<(u32, u32)> {
    let max_va_end = info
        .sections
        .iter()
        .map(|s| s.rva.saturating_add(s.virtual_size.max(s.file_size)))
        .max()
        .unwrap_or(info.size_of_image)
        .max(info.size_of_image);
    let align = section_alignment.max(0x1000);
    let pdata2_va = max_va_end
        .checked_next_multiple_of(align)
        .ok_or_else(|| anyhow::anyhow!("overflow aligning .pdata2 VA past {max_va_end:#x}"))?;
    let after_pdata2 = pdata2_va
        .checked_add(pdata2_len)
        .and_then(|v| v.checked_next_multiple_of(align))
        .ok_or_else(|| anyhow::anyhow!("overflow placing .pdata2 ({pdata2_len:#x} bytes)"))?;
    // Align `.texthot` to 2 MiB so `MEM_LARGE_PAGES` maps it onto dedicated pure-RX huge pages!
    let hot_va = after_pdata2
        .checked_next_multiple_of(2 << 20)
        .ok_or_else(|| anyhow::anyhow!("overflow aligning .texthot VA to 2 MiB"))?;
    Ok((pdata2_va, hot_va))
}

/// Computes the virtual addresses of `.pdata2` (section-aligned) and `.text.hot`
/// (`2 MiB`-aligned, placed LAST so it is adjacent to `V3-2.4`'s trailing stub slab).
pub fn plan_new_section_vas(
    info: &ImageInfo,
    section_alignment: u32,
    pdata2_len: u32,
) -> (u32, u32) {
    try_plan_new_section_vas(info, section_alignment, pdata2_len)
        .expect("PE virtual address range overflow planning .pdata2/.texthot")
}

/// Appends `.pdata2` (read-only merged `RUNTIME_FUNCTION` table) and `.text.hot`
/// (2 MiB-aligned pure-RX hot code), updates PE headers (`NumberOfSections`,
/// `SizeOfImage`, `CheckSum`, `DataDirectory[EXCEPTION]`), and writes the trailing
/// `BCBOLT01` provenance footer.
pub fn emit_bolt_pe(
    mut pe: Vec<u8>,
    pdata2_va: u32,
    pdata2_bytes: &[u8],
    hot_va: u32,
    hot_bytes: &[u8],
    provenance: BoltProvenance,
) -> Result<Vec<u8>> {
    let fh = layout::file_header_offset(&pe)
        .ok_or_else(|| anyhow::anyhow!("missing PE file header"))?;
    let opt = layout::optional_header_offset(&pe)
        .ok_or_else(|| anyhow::anyhow!("missing PE optional header"))?;

    let read_u16 = |at: usize| -> Result<u16> {
        pe.get(at..at + 2)
            .and_then(|b| b.try_into().ok())
            .map(u16::from_le_bytes)
            .ok_or_else(|| anyhow::anyhow!("truncated PE header at offset {at:#x}"))
    };
    let num_sections = read_u16(fh + 2)?;
    let size_of_opt = read_u16(fh + 16)? as usize;
    let section_align = layout::read_u32(&pe, opt + 32).unwrap_or(0x1000).max(0x1000);
    let file_align = layout::read_u32(&pe, opt + 36).unwrap_or(0x200).max(0x200);
    let size_of_headers = layout::read_u32(&pe, opt + 60).unwrap_or(0x1000) as usize;

    let pdata2_len_u32 = u32::try_from(pdata2_bytes.len())
        .map_err(|_| anyhow::anyhow!(".pdata2 exceeds 4 GiB"))?;
    let hot_len_u32 = u32::try_from(hot_bytes.len())
        .map_err(|_| anyhow::anyhow!(".texthot exceeds 4 GiB"))?;
    if (hot_va & ((2 << 20) - 1)) != 0 || pdata2_va.saturating_add(pdata2_len_u32) > hot_va {
        bail!(
            "invalid section placement (.pdata2={pdata2_va:#x}+{pdata2_len_u32:#x}, .texthot={hot_va:#x})"
        );
    }

    let sec_table_end = opt
        .checked_add(size_of_opt)
        .and_then(|v| v.checked_add(usize::from(num_sections).checked_mul(40)?))
        .ok_or_else(|| anyhow::anyhow!("section table offset overflows"))?;
    if sec_table_end.checked_add(80).is_none_or(|end| end > size_of_headers) {
        bail!(
            "insufficient PE header slack for 2 new sections (end={sec_table_end:#x}, SizeOfHeaders={size_of_headers:#x})"
        );
    }

    // Pad file to `file_align` before appending `.pdata2`.
    let pdata2_raw_off = align_up_usize(pe.len(), file_align as usize);
    pe.resize(pdata2_raw_off, 0);
    pe.extend_from_slice(pdata2_bytes);
    let pdata2_raw_size = align_up_usize(pdata2_bytes.len(), file_align as usize);
    pe.resize(pdata2_raw_off + pdata2_raw_size, 0);

    // Append `.text.hot` right after `.pdata2`.
    let hot_raw_off = align_up_usize(pe.len(), file_align as usize);
    pe.resize(hot_raw_off, 0);
    pe.extend_from_slice(hot_bytes);
    let hot_raw_size = align_up_usize(hot_bytes.len(), file_align as usize);
    pe.resize(hot_raw_off + hot_raw_size, 0);

    // Write section header 1: `.pdata2` (`IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ`).
    // Extend VirtualSize cleanly up to `hot_va` so sections remain strictly virtually
    // contiguous (required by Windows `MiParseImageSectionHeaders` / `LoadLibraryExW`)
    // while keeping `.texthot` 2 MiB-aligned with zero extra disk padding!
    let pdata2_vsize = hot_va.saturating_sub(pdata2_va).max(pdata2_bytes.len() as u32);
    let mut hdr_pdata2 = [0u8; 40];
    hdr_pdata2[0..7].copy_from_slice(b".pdata2");
    hdr_pdata2[8..12].copy_from_slice(&pdata2_vsize.to_le_bytes());
    hdr_pdata2[12..16].copy_from_slice(&pdata2_va.to_le_bytes());
    hdr_pdata2[16..20].copy_from_slice(&(pdata2_raw_size as u32).to_le_bytes());
    hdr_pdata2[20..24].copy_from_slice(&(pdata2_raw_off as u32).to_le_bytes());
    hdr_pdata2[36..40].copy_from_slice(&0x4000_0040u32.to_le_bytes());
    pe[sec_table_end..sec_table_end + 40].copy_from_slice(&hdr_pdata2);

    // Write section header 2: `.text.hot` (`IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ`).
    // PE section names are max 8 bytes: `b".texthot"` (8 ASCII bytes, NUL-free, standard PE).
    let mut hdr_hot = [0u8; 40];
    hdr_hot[0..8].copy_from_slice(b".texthot");
    hdr_hot[8..12].copy_from_slice(&(hot_bytes.len() as u32).to_le_bytes());
    hdr_hot[12..16].copy_from_slice(&hot_va.to_le_bytes());
    hdr_hot[16..20].copy_from_slice(&(hot_raw_size as u32).to_le_bytes());
    hdr_hot[20..24].copy_from_slice(&(hot_raw_off as u32).to_le_bytes());
    hdr_hot[36..40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    pe[sec_table_end + 40..sec_table_end + 80].copy_from_slice(&hdr_hot);

    // Update NumberOfSections (+2), SizeOfImage, CheckSum (= 0), and EXCEPTION data directory.
    let new_num_sections = num_sections + 2;
    pe[fh + 2..fh + 4].copy_from_slice(&new_num_sections.to_le_bytes());

    let new_size_of_image = hot_va
        .checked_add(hot_len_u32)
        .and_then(|v| v.checked_next_multiple_of(section_align))
        .ok_or_else(|| anyhow::anyhow!("SizeOfImage overflow after appending .texthot"))?;
    pe[opt + 56..opt + 60].copy_from_slice(&new_size_of_image.to_le_bytes());
    pe[opt + layout::OPT_CHECKSUM..opt + layout::OPT_CHECKSUM + 4].copy_from_slice(&0u32.to_le_bytes());

    let exc_dir = layout::data_directory_offset(&pe, layout::dir::EXCEPTION)
        .ok_or_else(|| anyhow::anyhow!("missing EXCEPTION directory"))?;
    pe[exc_dir..exc_dir + 4].copy_from_slice(&pdata2_va.to_le_bytes());
    pe[exc_dir + 4..exc_dir + 8].copy_from_slice(&(pdata2_bytes.len() as u32).to_le_bytes());

    // Append provenance trailer at EOF (outside all PE sections), then compute
    // the standard Win32 PE `OptionalHeader.CheckSum` over the final image (`C-09`).
    pe.extend_from_slice(&provenance.to_bytes());
    let checksum_off = opt + layout::OPT_CHECKSUM;
    let checksum = pe_checksum(&pe, checksum_off);
    pe[checksum_off..checksum_off + 4].copy_from_slice(&checksum.to_le_bytes());
    Ok(pe)
}

/// Computes the standard Win32 PE `OptionalHeader.CheckSum` (equivalent to
/// `CheckSumMappedFile`): 16-bit one's-complement sum over the file with the
/// 4-byte checksum field treated as zero, plus the total file length.
fn pe_checksum(pe: &[u8], checksum_off: usize) -> u32 {
    let mut sum: u64 = 0;
    let mut i = 0;
    while i < pe.len() {
        if i == checksum_off {
            i += 4;
            continue;
        }
        let lo = pe[i] as u64;
        let hi = if i + 1 < pe.len() { pe[i + 1] as u64 } else { 0 };
        sum += lo | (hi << 8);
        sum = (sum & 0xFFFF) + (sum >> 16);
        i += 2;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    (sum as u32).wrapping_add(pe.len() as u32)
}

/// Verifies structural invariants of an emitted BOLT PE32+ image:
/// - `larp-pe` header parsing and `BCBOLT01` provenance footer (plus optional source hash).
/// - `.pdata2` and 2 MiB-aligned pure-RX `.texthot` section headers and contiguous VAs.
/// - `EXCEPTION` directory anchored at `.pdata2`, strictly sorted and within `SizeOfImage`.
/// Returns the verified non-zero `.pdata2` `RUNTIME_FUNCTION` entry count.
pub fn verify_bolt_pe(pe: &[u8], expected_source_hash: Option<&[u8; 32]>) -> Result<usize> {
    let info = ImageInfo::parse(pe)?;
    let prov = BoltProvenance::from_pe_bytes(pe)
        .ok_or_else(|| anyhow::anyhow!("missing BCBOLT01 provenance footer"))?;
    if let Some(expected) = expected_source_hash
        && &prov.source_hash != expected
    {
        bail!("BCBOLT01 source_hash mismatch");
    }
    let opt = layout::optional_header_offset(pe)
        .ok_or_else(|| anyhow::anyhow!("missing PE optional header"))?;
    let section_align = layout::read_u32(pe, opt + 32).unwrap_or(0x1000).max(0x1000);

    let mut prev_rva_end = 0u32;
    for s in &info.sections {
        if s.rva < prev_rva_end {
            bail!(
                "section '{}' at {:#x} overlaps previous section end {prev_rva_end:#x}",
                s.name,
                s.rva
            );
        }
        let span = s.virtual_size.max(s.file_size);
        let end = s
            .rva
            .checked_add(span)
            .ok_or_else(|| anyhow::anyhow!("section '{}' VA overflow", s.name))?;
        if end > info.size_of_image {
            bail!(
                "section '{}' end {end:#x} exceeds SizeOfImage {:#x}",
                s.name,
                info.size_of_image
            );
        }
        if s.file_size > 0
            && (s.file_offset as usize).saturating_add(s.file_size as usize) > pe.len()
        {
            bail!("section '{}' raw bytes extend past EOF", s.name);
        }
        prev_rva_end = end.next_multiple_of(section_align);
    }

    let pdata2 = info
        .sections
        .iter()
        .find(|s| s.name == ".pdata2")
        .ok_or_else(|| anyhow::anyhow!("missing .pdata2 section"))?;
    let hot = info
        .sections
        .iter()
        .find(|s| s.name == ".texthot")
        .ok_or_else(|| anyhow::anyhow!("missing .texthot section"))?;
    if hot.rva != prov.hot_section_rva {
        bail!(
            ".texthot RVA {:#x} != provenance hot_section_rva {:#x}",
            hot.rva,
            prov.hot_section_rva
        );
    }
    if (hot.rva & ((2 << 20) - 1)) != 0 {
        bail!(".texthot RVA {:#x} is not 2 MiB-aligned", hot.rva);
    }
    if hot.characteristics != 0x6000_0020 {
        bail!(
            ".texthot characteristics {:#x} != 0x60000020 (RX)",
            hot.characteristics
        );
    }
    if hot.virtual_size != prov.hot_bytes {
        bail!(
            ".texthot VirtualSize {:#x} != provenance hot_bytes {:#x}",
            hot.virtual_size,
            prov.hot_bytes
        );
    }
    let pdata2_end = pdata2
        .rva
        .saturating_add(pdata2.virtual_size.max(pdata2.file_size))
        .next_multiple_of(section_align);
    if pdata2_end != hot.rva {
        bail!(
            ".pdata2 end {pdata2_end:#x} is not virtually contiguous with .texthot {:#x}",
            hot.rva
        );
    }

    let exc_dir = layout::data_directory_offset(pe, layout::dir::EXCEPTION)
        .ok_or_else(|| anyhow::anyhow!("missing EXCEPTION directory"))?;
    let exc_rva = layout::read_u32(pe, exc_dir).unwrap_or(0);
    let exc_size = layout::read_u32(pe, exc_dir + 4).unwrap_or(0);
    if exc_rva != pdata2.rva || exc_size > pdata2.file_size || exc_size > pdata2.virtual_size {
        bail!(
            "EXCEPTION directory ({exc_rva:#x}+{exc_size:#x}) is not anchored inside .pdata2 ({:#x}, raw={:#x})",
            pdata2.rva,
            pdata2.file_size
        );
    }

    crate::pdata::validate_pdata_entries(pe, &info)
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}
