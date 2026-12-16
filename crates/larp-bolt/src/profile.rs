//! Multi-format hot-address profile parser for `larp-bolt`.
//!
//! Supports:
//! 1. **AMD uProf CSV (`report.csv`)**: rows like
//!    `"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,...`
//!    (accepts both cycle `%` and raw numeric sample counts).
//! 2. **Simple RVA/VA CSV / TSV**: `0x1450705ff,1234` or `0x50705ff 1234`.
//! 3. **ETW / xperf text**: lines containing `larp-image` + `!0x...` + sample weight.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

/// Aggregated hot-address sample weights keyed by RVA (relative to PE `ImageBase`).
#[derive(Debug, Default, Clone)]
pub struct ProfileData {
    /// `rva -> accumulated weight`
    pub samples: HashMap<u32, f64>,
    pub files_loaded: usize,
    pub rows_matched: usize,
}

impl ProfileData {
    /// Parses a profile file and merges its weights into `self`.
    pub fn load_file(
        &mut self,
        path: &Path,
        image_base: u64,
        text_start: u32,
        text_end: u32,
    ) -> Result<usize> {
        let content =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let added = self.parse_str(&content, image_base, text_start, text_end);
        self.files_loaded += 1;
        Ok(added)
    }

    /// Parses profile text (AMD uProf CSV or simple `addr,weight` lines).
    pub fn parse_str(
        &mut self,
        text: &str,
        image_base: u64,
        text_start: u32,
        text_end: u32,
    ) -> usize {
        let mut matched = 0usize;
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((rva, weight)) =
                parse_uprof_line(line, image_base, text_start, text_end)
                    .or_else(|| parse_simple_line(line, image_base, text_start, text_end))
                && weight > 0.0
            {
                *self.samples.entry(rva).or_insert(0.0) += weight;
                matched += 1;
            }
        }
        self.rows_matched += matched;
        matched
    }
}

/// Converts a parsed address (either full VA near `image_base` or direct RVA)
/// into a `.text` RVA if it falls within `[text_start, text_end)`.
fn addr_to_text_rva(addr: u64, image_base: u64, text_start: u32, text_end: u32) -> Option<u32> {
    let rva = if addr >= image_base {
        addr.checked_sub(image_base)?
    } else {
        addr
    };
    let rva = u32::try_from(rva).ok()?;
    (rva >= text_start && rva < text_end).then_some(rva)
}

/// Parses an AMD uProf CSV row such as:
/// `"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,...`
fn parse_uprof_line(
    line: &str,
    image_base: u64,
    text_start: u32,
    text_end: u32,
) -> Option<(u32, f64)> {
    let bang = line.find("!0x").or_else(|| line.find("!0X"))?;
    let prefix = &line[..bang];
    // Restrict to the title executable (`larp-image` or `game_scarlett_master`),
    // never host `larp.exe` / driver DLL addresses.
    let lower = prefix.to_ascii_lowercase();
    if !lower.contains("larp-image") && !lower.contains("game_scarlett") {
        return None;
    }
    let after = &line[bang + 3..];
    let hex_len = after
        .bytes()
        .take_while(|b| b.is_ascii_hexdigit())
        .count();
    if hex_len == 0 {
        return None;
    }
    let addr = u64::from_str_radix(&after[..hex_len], 16).ok()?;
    let rva = addr_to_text_rva(addr, image_base, text_start, text_end)?;

    // First comma after the function field starts column 2 (`CYCLES_NOT_IN_HALT` / primary event).
    let rest = &after[hex_len..];
    let comma = rest.find(',')?;
    let cols = &rest[comma + 1..];
    let weight = parse_first_weight(cols).unwrap_or(1.0);
    Some((rva, weight))
}

/// Parses simple `0x1450705ff,123.4` or `0x50705ff 123` lines.
fn parse_simple_line(
    line: &str,
    image_base: u64,
    text_start: u32,
    text_end: u32,
) -> Option<(u32, f64)> {
    let clean = line.trim_matches('"');
    let hex_str = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X"))?;
    let hex_len = hex_str
        .bytes()
        .take_while(|b| b.is_ascii_hexdigit())
        .count();
    if hex_len == 0 {
        return None;
    }
    let addr = u64::from_str_radix(&hex_str[..hex_len], 16).ok()?;
    let rva = addr_to_text_rva(addr, image_base, text_start, text_end)?;
    let tail = hex_str[hex_len..].trim_start_matches(['"', ' ', '\t', ',', ';']);
    let weight = if tail.is_empty() {
        1.0
    } else {
        parse_first_weight(tail).unwrap_or(1.0)
    };
    Some((rva, weight))
}

fn parse_first_weight(s: &str) -> Option<f64> {
    let tok = s
        .split([',', ';', '\t', ' '])
        .next()?
        .trim()
        .trim_matches('"')
        .trim_end_matches('%');
    let v: f64 = tok.parse().ok()?;
    (v.is_finite() && v > 0.0).then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_uprof_and_simple_profiles() {
        let csv = r#"
FUNCTION,"CYCLES_NOT_IN_HALT","RETIRED_INST"
"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,5.26
"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.10%,0.04%,4.00
"larp.exe!0x140012340",2.50%,1.00%
0x4da33f0,42.5
"#;
        let mut p = ProfileData::default();
        let n = p.parse_str(csv, 0x1_4000_0000, 0x1000, 0x5F4_0966);
        assert_eq!(n, 3);
        assert!((p.samples[&0x507_05ff] - 0.25).abs() < 1e-9);
        assert!((p.samples[&0x4da_33f0] - 42.5).abs() < 1e-9);
        assert!(!p.samples.contains_key(&0x12340));
    }
}
