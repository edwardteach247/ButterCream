//! Offline PE CodeView/PDB metadata reader & inline-frame resolver helper
//! (`W13E-1` / `W13E-2`).
//!
//! Extracts RSDS PDB GUID/age/path from a PE32+ image on disk (no `dbghelp`
//! lock, no live process access) and formats deterministic offline inline-frame
//! resolution hints for `llvm-symbolizer` / `cdb` crash triage.

use std::path::Path;

/// CodeView RSDS debug record embedded in a PE32+ binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsdsInfo {
    /// Formatted uppercase GUID (`XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`).
    pub guid: String,
    /// PDB age counter.
    pub age: u32,
    /// PDB filename or build-machine path recorded by the linker.
    pub pdb_path: String,
}

fn read_u16(bytes: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(off..off.checked_add(2)?)?.try_into().ok()?))
}

fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(off..off.checked_add(4)?)?.try_into().ok()?))
}

fn format_guid(raw: &[u8]) -> Option<String> {
    let d1 = read_u32(raw, 0)?;
    let d2 = read_u16(raw, 4)?;
    let d3 = read_u16(raw, 6)?;
    let d4 = raw.get(8..16)?;
    Some(format!(
        "{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}",
        d4[0], d4[1], d4[2], d4[3], d4[4], d4[5], d4[6], d4[7]
    ))
}

/// Parses an RSDS CodeView blob (`b"RSDS" + guid[16] + age[4] + pdb\0`).
pub fn parse_rsds(blob: &[u8]) -> Option<RsdsInfo> {
    if blob.len() < 25 || &blob[..4] != b"RSDS" {
        return None;
    }
    let guid = format_guid(&blob[4..20])?;
    let age = read_u32(blob, 20)?;
    let path_bytes = blob.get(24..)?;
    let end = path_bytes.iter().position(|&b| b == 0).unwrap_or(path_bytes.len());
    let pdb_path = String::from_utf8_lossy(&path_bytes[..end]).into_owned();
    Some(RsdsInfo {
        guid,
        age,
        pdb_path,
    })
}

/// Reads the RSDS CodeView record from a PE32+ file image, if present.
pub fn read_pe_rsds(bytes: &[u8]) -> Option<RsdsInfo> {
    if bytes.get(0..2)? != b"MZ" {
        return None;
    }
    let pe = read_u32(bytes, 0x3c)? as usize;
    if bytes.get(pe..pe.checked_add(4)?)? != b"PE\0\0" {
        return None;
    }
    let num_sections = usize::from(read_u16(bytes, pe.checked_add(6)?)?);
    let opt_size = usize::from(read_u16(bytes, pe.checked_add(20)?)?);
    let opt = pe.checked_add(24)?;
    // PE32+ magic = 0x20b; Debug Directory is data directory index 6 (offset 112 + 6*8 = 160).
    if read_u16(bytes, opt)? != 0x20b || opt_size < 168 {
        return None;
    }
    let dbg_rva = read_u32(bytes, opt.checked_add(160)?)?;
    let dbg_size = read_u32(bytes, opt.checked_add(164)?)? as usize;
    if dbg_rva == 0 || dbg_size < 28 {
        return None;
    }
    let sec_table = opt.checked_add(opt_size)?;
    let rva_to_off = |rva: u32| -> Option<usize> {
        (0..num_sections).find_map(|i| {
            let s = sec_table.checked_add(i.checked_mul(40)?)?;
            let vsize = read_u32(bytes, s.checked_add(8)?)?;
            let va = read_u32(bytes, s.checked_add(12)?)?;
            let rsize = read_u32(bytes, s.checked_add(16)?)?;
            let raw = read_u32(bytes, s.checked_add(20)?)?;
            let span = va.checked_add(vsize.max(rsize))?;
            (va <= rva && rva < span).then(|| (rva - va) as usize + raw as usize)
        })
    };
    let dir_off = rva_to_off(dbg_rva)?;
    for entry in 0..(dbg_size / 28) {
        let e = dir_off.checked_add(entry.checked_mul(28)?)?;
        // IMAGE_DEBUG_TYPE_CODEVIEW == 2
        if read_u32(bytes, e.checked_add(12)?)? != 2 {
            continue;
        }
        let size = read_u32(bytes, e.checked_add(16)?)? as usize;
        let ptr_raw = read_u32(bytes, e.checked_add(24)?)? as usize;
        if let Some(blob) = bytes.get(ptr_raw..ptr_raw.checked_add(size)?)
            && let Some(info) = parse_rsds(blob)
        {
            return Some(info);
        }
    }
    None
}

/// Formats an offline inline-frame resolution command line for `llvm-symbolizer`.
pub fn format_symbolizer_command(exe_path: &Path, rvas: &[u64]) -> String {
    let mut cmd = format!(
        "llvm-symbolizer --inlines --obj=\"{}\"",
        exe_path.display()
    );
    for rva in rvas {
        cmd.push_str(&format!(" {rva:#x}"));
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rsds_guid_age_and_path() {
        let mut blob = Vec::new();
        blob.extend_from_slice(b"RSDS");
        blob.extend_from_slice(&[
            0x78, 0x56, 0x34, 0x12, // d1 = 12345678
            0x34, 0x12, // d2 = 1234
            0xCD, 0xAB, // d3 = ABCD
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        ]);
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(b"larp.pdb\0");
        let info = parse_rsds(&blob).unwrap();
        assert_eq!(info.guid, "12345678-1234-ABCD-0102-030405060708");
        assert_eq!(info.age, 3);
        assert_eq!(info.pdb_path, "larp.pdb");
        assert!(parse_rsds(b"NB10short").is_none());
    }

    #[test]
    fn formats_offline_inline_symbolizer_command() {
        let cmd = format_symbolizer_command(Path::new("target/release/larp.exe"), &[0x1234, 0x5678]);
        assert!(cmd.contains("--inlines"));
        assert!(cmd.contains("0x1234"));
        assert!(cmd.contains("0x5678"));
    }
}
