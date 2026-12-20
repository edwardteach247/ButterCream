//! Multi-format hot-address and call-edge profile parser for `larp-bolt`.
//!
//! Supports:
//! 1. **AMD uProf CSV (`report.csv`)**: rows like
//!    `"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,...`
//!    (accepts both cycle `%` and raw numeric sample counts).
//! 2. **ETW / `xperf -a profile -detail` & PerfView text/CSV**:
//!    `larp.exe (16708), 12345, 0.42, larp-image-...dll!0x7ff612345000`
//!    (and `module+0x<rva>` offset syntax).
//! 3. **Simple RVA/VA CSV / TSV**: `0x1450705ff,1234` or `0x50705ff 1234`.
//! 4. **LBR / call-edge CSV / text**:
//!    - `0xsrc -> 0xdst, weight` (or `=>`, `:`, whitespace)
//!    - `E,0xsrc,0xdst,weight` / `edge,0xsrc,0xdst,weight`
//!    - `0xsrc,0xdst,weight` (or module-qualified `"larp-image...!0xsrc","larp-image...!0xdst",weight`)
//! 5. **ASLR-rebased runtime VAs**: explicit `--aslr-base` / `--image-base`,
//!    profile metadata lines (`# aslr_base=0x...`, `ImageLoad, ..., larp-image...`),
//!    or 64 KiB-aligned inference when all VAs fall outside canonical `ImageBase`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

/// Minimum VA considered when auto-detecting an ASLR runtime module base.
const MIN_AUTO_BASE: u64 = 0x1000_0000;
/// Windows PE image mapping granularity (64 KiB).
const ASLR_GRANULARITY: u64 = 0x1_0000;

/// Aggregated hot-address sample weights and optional LBR/call-edge weights,
/// all keyed by RVA (relative to PE `ImageBase`).
#[derive(Debug, Default, Clone)]
pub struct ProfileData {
    /// `rva -> accumulated weight`
    pub samples: HashMap<u32, f64>,
    /// `(src_rva, dst_rva) -> accumulated call/branch edge weight`
    pub edges: HashMap<(u32, u32), f64>,
    pub files_loaded: usize,
    pub rows_matched: usize,
    pub edges_matched: usize,
    /// Last explicit or auto-detected runtime module base applied during parsing.
    pub detected_base: Option<u64>,
    /// `true` if `detected_base` was inferred heuristically from minimum VA rather
    /// than specified explicitly via CLI flag or a profile module-base header.
    pub base_inferred: bool,
    /// Optional 16-hex-char BLAKE3 prefix restricting `larp-image-<hash>` / `larp-bolt-<hash>`
    /// rows to the exact target executable (prevents mixing title DLL samples such as
    /// `xboxbvhbuilder.dll` into `game_scarlett_master.exe` RVAs).
    pub expected_module_hash: Option<String>,
}

impl ProfileData {
    /// Restricts `larp-image-<hash16>` / `larp-bolt-<hash16>` module-qualified rows to
    /// the given 16-hex-char BLAKE3 prefix (case-insensitive).
    pub fn set_expected_module_hash(&mut self, prefix: Option<&str>) {
        self.expected_module_hash = prefix
            .map(str::trim)
            .filter(|s| s.len() >= 8)
            .map(|s| s.to_ascii_lowercase());
    }

    /// Parses a profile file using the PE's canonical `image_base` (with automatic
    /// ASLR base detection when headers or rebased VAs are present).
    pub fn load_file(
        &mut self,
        path: &Path,
        image_base: u64,
        text_start: u32,
        text_end: u32,
    ) -> Result<usize> {
        self.load_file_with_base(path, image_base, None, text_start, text_end)
    }

    /// Parses a profile file with an optional explicit ASLR/runtime module base.
    pub fn load_file_with_base(
        &mut self,
        path: &Path,
        image_base: u64,
        aslr_base: Option<u64>,
        text_start: u32,
        text_end: u32,
    ) -> Result<usize> {
        let content =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let added = self.parse_str_with_base(&content, image_base, aslr_base, text_start, text_end);
        self.files_loaded += 1;
        Ok(added)
    }

    /// Parses profile text using the PE's canonical `image_base` (with automatic
    /// ASLR base detection). Returns the number of matched `.text` sample rows.
    pub fn parse_str(
        &mut self,
        text: &str,
        image_base: u64,
        text_start: u32,
        text_end: u32,
    ) -> usize {
        self.parse_str_with_base(text, image_base, None, text_start, text_end)
    }

    /// Parses profile text with an optional explicit ASLR/runtime module base.
    /// Returns the number of matched `.text` sample rows; matched edges are tracked
    /// in `self.edges` and `self.edges_matched`.
    pub fn parse_str_with_base(
        &mut self,
        text: &str,
        image_base: u64,
        aslr_base: Option<u64>,
        text_start: u32,
        text_end: u32,
    ) -> usize {
        let mut rows: Vec<ParsedRow> = Vec::new();
        let mut header_base: Option<u64> = None;
        let expected_hash = self.expected_module_hash.as_deref();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if aslr_base.is_none() && header_base.is_none() {
                if let Some(b) = extract_explicit_base(line, expected_hash) {
                    header_base = Some(b);
                }
            }
            if line.starts_with('#') {
                continue;
            }
            if let Some(edge) = parse_edge_row(line, expected_hash) {
                rows.push(edge);
            } else if let Some(sample) = parse_sample_row(line, expected_hash) {
                rows.push(sample);
            }
        }

        let (effective_base, inferred) = if let Some(b) = aslr_base {
            (Some(b), false)
        } else if let Some(b) = header_base {
            (Some(b), false)
        } else {
            infer_aslr_base(&rows, image_base, text_start, text_end)
                .map_or((None, false), |b| (Some(b), true))
        };

        if let Some(b) = effective_base {
            self.detected_base = Some(b);
            self.base_inferred = inferred;
        }

        let mut samples_matched = 0usize;
        let mut edges_matched = 0usize;
        for row in rows {
            match row {
                ParsedRow::Sample(addr, weight) => {
                    if let Some(rva) = resolve_raw_addr(
                        addr,
                        image_base,
                        effective_base,
                        aslr_base.is_some(),
                        text_start,
                        text_end,
                    ) {
                        *self.samples.entry(rva).or_insert(0.0) += weight;
                        samples_matched += 1;
                    }
                }
                ParsedRow::Edge(src, dst, weight) => {
                    if let (Some(sr), Some(dr)) = (
                        resolve_raw_addr(
                            src,
                            image_base,
                            effective_base,
                            aslr_base.is_some(),
                            text_start,
                            text_end,
                        ),
                        resolve_raw_addr(
                            dst,
                            image_base,
                            effective_base,
                            aslr_base.is_some(),
                            text_start,
                            text_end,
                        ),
                    ) {
                        *self.edges.entry((sr, dr)).or_insert(0.0) += weight;
                        edges_matched += 1;
                    }
                }
            }
        }
        self.rows_matched += samples_matched;
        self.edges_matched += edges_matched;
        samples_matched
    }
}

/// Parses a hex `u64` accepting optional `0x`/`0X` prefix, whitespace, quotes, and `_`.
pub fn parse_hex_u64(raw: &str) -> Option<u64> {
    let trimmed = raw.trim().trim_matches('"').trim_matches('\'');
    let body = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if body.is_empty() {
        return None;
    }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    if clean.is_empty() || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(&clean, 16).ok()
}

/// Normalizes a raw address (ASLR-rebased VA, canonical `image_base` VA, or direct RVA)
/// into a `.text` RVA inside `[text_start, text_end)`.
pub fn normalize_addr(
    addr: u64,
    image_base: u64,
    aslr_base: Option<u64>,
    text_start: u32,
    text_end: u32,
) -> Option<u32> {
    resolve_raw_addr(
        RawAddr::VaOrRva(addr),
        image_base,
        aslr_base,
        aslr_base.is_some(),
        text_start,
        text_end,
    )
}

#[derive(Debug, Clone, Copy)]
enum RawAddr {
    Rva(u32),
    VaOrRva(u64),
}

#[derive(Debug, Clone, Copy)]
enum ParsedRow {
    Sample(RawAddr, f64),
    Edge(RawAddr, RawAddr, f64),
}

fn resolve_raw_addr(
    raw: RawAddr,
    image_base: u64,
    aslr_base: Option<u64>,
    strict_aslr: bool,
    text_start: u32,
    text_end: u32,
) -> Option<u32> {
    let in_text = |v: u64| -> Option<u32> {
        let rva = u32::try_from(v).ok()?;
        (rva >= text_start && rva < text_end).then_some(rva)
    };
    match raw {
        RawAddr::Rva(rva) => (rva >= text_start && rva < text_end).then_some(rva),
        RawAddr::VaOrRva(addr) => {
            if let Some(base) = aslr_base {
                if let Some(diff) = addr.checked_sub(base) {
                    if let Some(rva) = in_text(diff) {
                        return Some(rva);
                    }
                }
                if !strict_aslr && base != image_base {
                    if let Some(diff) = addr.checked_sub(image_base) {
                        if let Some(rva) = in_text(diff) {
                            return Some(rva);
                        }
                    }
                }
                in_text(addr)
            } else if addr >= image_base {
                in_text(addr - image_base)
            } else {
                in_text(addr)
            }
        }
    }
}

fn extract_module_hash_prefix<'a>(lower_name: &'a str) -> Option<&'a str> {
    for tag in ["larp-image-", "larp-bolt-"] {
        if let Some(pos) = lower_name.find(tag) {
            let after = &lower_name[pos + tag.len()..];
            let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len >= 8 {
                return Some(&after[..hex_len]);
            }
        }
    }
    None
}

fn is_title_module(name: &str, expected_hash: Option<&str>) -> bool {
    let lower = name.to_ascii_lowercase();
    if let Some(found_hash) = extract_module_hash_prefix(&lower) {
        return match expected_hash {
            Some(exp) => found_hash.starts_with(exp) || exp.starts_with(found_hash),
            None => true,
        };
    }
    lower.contains("larp-image") || lower.contains("game_scarlett") || lower.contains("larp-bolt-")
}

/// Extracts an explicit ASLR/runtime module base from a comment, metadata line,
/// or ETW/xperf `ImageLoad` record (e.g. `# aslr_base=0x7ff612340000` or
/// `ImageLoad, larp.exe (1234), 0x7ff612340000, ..., larp-image-....dll`).
fn extract_explicit_base(line: &str, expected_hash: Option<&str>) -> Option<u64> {
    let lower = line.to_ascii_lowercase();
    let keys = [
        "aslr_base",
        "aslr-base",
        "image_base",
        "image-base",
        "module_base",
        "module-base",
        "load_address",
        "load-address",
        "base_address",
        "imagebase",
        "modulebase",
        "loadaddress",
        "base=",
        "base:",
    ];
    for key in keys {
        if let Some(pos) = lower.find(key) {
            let prev_ok = pos == 0
                || !lower.as_bytes()[pos - 1].is_ascii_alphanumeric()
                    && lower.as_bytes()[pos - 1] != b'_';
            if !prev_ok {
                continue;
            }
            let after = line[pos + key.len()..].trim_start_matches([' ', '\t', '=', ':', ',', '"']);
            if let Some(val) = parse_leading_hex(after) {
                if val >= MIN_AUTO_BASE && (val & (ASLR_GRANULARITY - 1)) == 0 {
                    return Some(val);
                }
            }
        }
    }

    // ETW/xperf `ImageLoad` / module summary line mentioning the title module.
    if is_title_module(&lower, expected_hash)
        && !lower.contains("!0x")
        && !lower.contains("+0x")
        && (lower.contains("imageload")
            || lower.contains("image_load")
            || lower.contains("module")
            || lower.starts_with('#'))
    {
        for tok in line.split([',', ';', '\t', ' ']) {
            let t = tok.trim().trim_matches('"');
            if let Some(rest) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                if let Some(val) = parse_leading_hex_digits(rest) {
                    if val >= MIN_AUTO_BASE && (val & (ASLR_GRANULARITY - 1)) == 0 {
                        return Some(val);
                    }
                }
            }
        }
    }
    None
}

/// Infers a 64 KiB-aligned runtime ASLR base when zero rows match canonical
/// `image_base` or raw RVAs and all out-of-range VAs cluster within `.text`.
fn infer_aslr_base(rows: &[ParsedRow], image_base: u64, text_start: u32, text_end: u32) -> Option<u64> {
    let span = u64::from(text_end.saturating_sub(text_start));
    if span == 0 {
        return None;
    }
    let mut min_va = u64::MAX;
    let mut max_va = 0u64;
    let mut visit = |raw: RawAddr| -> bool {
        let RawAddr::VaOrRva(addr) = raw else {
            return true;
        };
        if let Some(diff) = addr.checked_sub(image_base) {
            if diff >= u64::from(text_start) && diff < u64::from(text_end) {
                return true;
            }
        }
        if addr >= u64::from(text_start) && addr < u64::from(text_end) {
            return true;
        }
        if addr >= MIN_AUTO_BASE {
            min_va = min_va.min(addr);
            max_va = max_va.max(addr);
        }
        false
    };
    for &row in rows {
        let matched = match row {
            ParsedRow::Sample(a, _) => visit(a),
            ParsedRow::Edge(a, b, _) => visit(a) || visit(b),
        };
        if matched {
            return None;
        }
    }
    if min_va > max_va || max_va - min_va >= span {
        return None;
    }
    let candidate = min_va.saturating_sub(u64::from(text_start)) & !(ASLR_GRANULARITY - 1);
    if candidate < MIN_AUTO_BASE || candidate == image_base {
        return None;
    }
    let hi_rva = max_va.checked_sub(candidate)?;
    (hi_rva < u64::from(text_end)).then_some(candidate)
}

fn parse_leading_hex(s: &str) -> Option<u64> {
    let body = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    parse_leading_hex_digits(body)
}

fn parse_leading_hex_digits(body: &str) -> Option<u64> {
    let hex_len = body
        .bytes()
        .take_while(|b| b.is_ascii_hexdigit() || *b == b'_')
        .count();
    if hex_len == 0 {
        return None;
    }
    parse_hex_u64(&body[..hex_len])
}

/// Parses either `module!0x<va>`, `module+0x<rva>` (requiring a title module name),
/// or a bare `0x<va_or_rva>` token.
fn parse_addr_token(
    tok: &str,
    require_title_module: bool,
    expected_hash: Option<&str>,
) -> Option<RawAddr> {
    let clean = tok.trim().trim_matches('"').trim_matches('\'');
    let lower = clean.to_ascii_lowercase();
    if let Some(bang) = lower.find("!0x") {
        let module = &clean[..bang];
        if !is_title_module(module, expected_hash) {
            return None;
        }
        let val = parse_hex_u64(&clean[bang + 1..])?;
        return Some(RawAddr::VaOrRva(val));
    }
    if let Some(plus) = lower.find("+0x") {
        let module = &clean[..plus];
        if !is_title_module(module, expected_hash) {
            return None;
        }
        let val = parse_hex_u64(&clean[plus + 1..])?;
        let rva = u32::try_from(val).ok()?;
        return Some(RawAddr::Rva(rva));
    }
    if require_title_module {
        return None;
    }
    if clean.starts_with("0x") || clean.starts_with("0X") {
        let val = parse_hex_u64(clean)?;
        return Some(RawAddr::VaOrRva(val));
    }
    None
}

fn parse_edge_row(line: &str, expected_hash: Option<&str>) -> Option<ParsedRow> {
    // 1. Arrow syntax: `src -> dst, weight` or `src => dst:weight` or `src -> dst weight`.
    let arrow = line.find("->").or_else(|| line.find("=>"));
    if let Some(pos) = arrow {
        let lhs_raw = line[..pos].trim();
        let lhs_clean = strip_edge_prefix(lhs_raw).unwrap_or(lhs_raw);
        let src = parse_addr_token(lhs_clean, false, expected_hash)?;
        let rhs = line[pos + 2..].trim_start();
        let (dst_tok, tail) = split_first_field(rhs);
        let dst = parse_addr_token(dst_tok, false, expected_hash)?;
        let rest = tail.trim_start_matches([' ', '\t', ',', ';', ':']);
        let weight = if rest.is_empty() {
            1.0
        } else {
            parse_first_weight(rest)?
        };
        return (weight > 0.0).then_some(ParsedRow::Edge(src, dst, weight));
    }

    // 2. Explicit prefixed record: `E,0xsrc,0xdst,weight` or `edge 0xsrc 0xdst weight`.
    if let Some(body) = strip_edge_prefix(line) {
        let fields = split_fields(body, 4);
        if fields.len() >= 2 {
            let src = parse_addr_token(fields[0], false, expected_hash)?;
            let dst = parse_addr_token(fields[1], false, expected_hash)?;
            let weight = if fields.len() >= 3 {
                parse_first_weight(fields[2])?
            } else {
                1.0
            };
            return (weight > 0.0).then_some(ParsedRow::Edge(src, dst, weight));
        }
        return None;
    }

    // 3. Multi-column `src,dst,weight` / `src\tdst\tweight` / `src dst weight`.
    let fields = split_fields(line, 4);
    if fields.len() >= 3 {
        let src = parse_addr_token(fields[0], false, expected_hash)?;
        let dst = parse_addr_token(fields[1], false, expected_hash)?;
        let w_tok = fields[2].trim().trim_matches('"');
        if w_tok.starts_with("0x") || w_tok.starts_with("0X") {
            return None;
        }
        let weight = parse_first_weight(w_tok)?;
        return (weight > 0.0).then_some(ParsedRow::Edge(src, dst, weight));
    }
    None
}

fn strip_edge_prefix(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    for prefix in ["edge", "EDGE", "Edge", "E", "e"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if let Some(first) = rest.chars().next() {
                if matches!(first, ',' | '\t' | ' ' | ';') {
                    return Some(rest.trim_start_matches([',', '\t', ' ', ';']));
                }
            }
        }
    }
    None
}

fn split_first_field(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    if let Some(after_q) = trimmed.strip_prefix('"') {
        if let Some(end_q) = after_q.find('"') {
            return (&after_q[..end_q], &after_q[end_q + 1..]);
        }
    }
    if let Some(idx) = trimmed.find([',', ';', ':', '\t', ' ']) {
        (&trimmed[..idx], &trimmed[idx..])
    } else {
        (trimmed, "")
    }
}

fn split_fields(s: &str, max: usize) -> Vec<&str> {
    let mut out = Vec::with_capacity(max);
    let mut rest = s.trim();
    while !rest.is_empty() && out.len() < max {
        if let Some(after_q) = rest.strip_prefix('"') {
            if let Some(end_q) = after_q.find('"') {
                out.push(&after_q[..end_q]);
                rest = after_q[end_q + 1..].trim_start_matches([',', ';', '\t', ' ']);
                continue;
            }
        }
        let sep = rest.find([',', ';', '\t', ' ']);
        match sep {
            Some(i) => {
                out.push(&rest[..i]);
                rest = rest[i + 1..].trim_start_matches([',', ';', '\t', ' ']);
            }
            None => {
                out.push(rest);
                break;
            }
        }
    }
    out
}

fn parse_sample_row(line: &str, expected_hash: Option<&str>) -> Option<ParsedRow> {
    // 1. ETW / xperf CSV: `larp.exe (PID), weight, pct, larp-image-...dll!0x...`
    if let Some((addr, weight)) = parse_xperf_line(line, expected_hash) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    // 2. AMD uProf / PerfView row: `"larp-image-...dll!0x1450705ff",0.15%,...`
    if let Some((addr, weight)) = parse_module_line(line, expected_hash) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    // 3. Simple `0x1450705ff,123.4` or `0x50705ff 123`.
    if let Some((addr, weight)) = parse_simple_line(line) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    None
}

fn parse_xperf_line(line: &str, expected_hash: Option<&str>) -> Option<(RawAddr, f64)> {
    let mut parts = line.splitn(4, ',');
    let proc = parts.next()?.trim().trim_matches('"');
    let weight_s = parts.next()?.trim();
    let _pct_s = parts.next()?;
    let sym = parts.next()?.trim().trim_matches('"');
    if !proc.to_ascii_lowercase().starts_with("larp.exe") {
        return None;
    }
    let addr = parse_addr_token(sym, true, expected_hash)?;
    let weight = parse_first_weight(weight_s)?;
    Some((addr, weight))
}

/// Parses an AMD uProf / PerfView row such as:
/// `"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,...`
/// or `"larp-image-b99f876b74d4a77f.dll+0x50705ff",42`.
fn parse_module_line(line: &str, expected_hash: Option<&str>) -> Option<(RawAddr, f64)> {
    let lower = line.to_ascii_lowercase();
    let sep = lower.find("!0x").or_else(|| lower.find("+0x"))?;
    let is_plus = lower.as_bytes()[sep] == b'+';
    let prefix = &line[..sep];
    if !is_title_module(prefix, expected_hash) {
        return None;
    }
    let after = &line[sep + 3..];
    let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
    if hex_len == 0 {
        return None;
    }
    let val = u64::from_str_radix(&after[..hex_len], 16).ok()?;
    let addr = if is_plus {
        RawAddr::Rva(u32::try_from(val).ok()?)
    } else {
        RawAddr::VaOrRva(val)
    };
    let rest = &after[hex_len..];
    // Explicitly skip rows whose weight column is present and evaluates to `0`
    // (e.g. `0.00%` / `0.0000` in uProf `--cutoff 0` reports) instead of silently
    // promoting them to weight `1.0`!
    let weight = if let Some(comma) = rest.find([',', ';', '\t']) {
        parse_first_weight(&rest[comma + 1..])?
    } else {
        let trimmed = rest.trim_start_matches(['"', '\'', ' ']);
        if trimmed.is_empty() {
            1.0
        } else {
            parse_first_weight(trimmed)?
        }
    };
    Some((addr, weight))
}

/// Parses simple `0x1450705ff,123.4` or `0x50705ff 123` lines.
fn parse_simple_line(line: &str) -> Option<(RawAddr, f64)> {
    let clean = line.trim_matches('"');
    let hex_str = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))?;
    let hex_len = hex_str.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
    if hex_len == 0 {
        return None;
    }
    let addr = u64::from_str_radix(&hex_str[..hex_len], 16).ok()?;
    let after_hex = &hex_str[hex_len..];
    let has_sep = after_hex.contains([',', ';', '\t']);
    let tail = after_hex.trim_start_matches(['"', ' ', '\t', ',', ';']);
    let weight = if tail.is_empty() {
        if has_sep {
            return None;
        }
        1.0
    } else {
        parse_first_weight(tail)?
    };
    Some((RawAddr::VaOrRva(addr), weight))
}

fn parse_first_weight(s: &str) -> Option<f64> {
    let tok = s
        .split([',', ';', '\t', ' '])
        .find(|t| !t.trim().is_empty())?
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
    fn parses_uprof_xperf_and_simple_profiles() {
        let csv = r#"
FUNCTION,"CYCLES_NOT_IN_HALT","RETIRED_INST"
"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.15%,0.05%,5.26
"larp-image-b99f876b74d4a77f.dll!0x1450705ff",0.10%,0.04%,4.00
"larp.exe!0x140012340",2.50%,1.00%
larp.exe (16708), 500, 1.20, larp-image-b99f876b74d4a77f.dll+0x4da33f0
0x4da33f0,42.5
"#;
        let mut p = ProfileData::default();
        let n = p.parse_str(csv, 0x1_4000_0000, 0x1000, 0x5F4_0966);
        assert_eq!(n, 4);
        assert!((p.samples[&0x507_05ff] - 0.25).abs() < 1e-9);
        assert!((p.samples[&0x4da_33f0] - 542.5).abs() < 1e-9);
        assert!(!p.samples.contains_key(&0x12340));
    }

    #[test]
    fn normalizes_aslr_rebased_vas_explicit_header_and_inferred() {
        let aslr = 0x7ff6_a120_0000u64;
        let canonical = 0x1_4000_0000u64;

        // 1. Explicit `--aslr-base` override.
        let mut p1 = ProfileData::default();
        let txt1 = format!(
            "0x{:x},10\n0x{:x},20\n0x3000,5\n",
            aslr + 0x2000,
            aslr + 0x45_0000
        );
        assert_eq!(p1.parse_str_with_base(&txt1, canonical, Some(aslr), 0x1000, 0x5F4_0966), 3);
        assert_eq!(p1.detected_base, Some(aslr));
        assert!(!p1.base_inferred);
        assert_eq!(p1.samples[&0x2000], 10.0);
        assert_eq!(p1.samples[&0x45_0000], 20.0);
        assert_eq!(p1.samples[&0x3000], 5.0);

        // 2. Module base auto-detected from ETW/comment metadata header.
        let mut p2 = ProfileData::default();
        let txt2 = format!(
            "# aslr_base=0x{aslr:x}\n\"larp-image-b99f876b74d4a77f.dll!0x{:x}\",7.5%\n",
            aslr + 0x507_0100
        );
        assert_eq!(p2.parse_str(&txt2, canonical, 0x1000, 0x5F4_0966), 1);
        assert_eq!(p2.detected_base, Some(aslr));
        assert!(!p2.base_inferred);
        assert_eq!(p2.samples[&0x507_0100], 7.5);

        // 3. `ImageLoad` ETW metadata row.
        let mut p3 = ProfileData::default();
        let txt3 = format!(
            "ImageLoad, larp.exe (42), 0x{aslr:x}, 0x0b070000, larp-image-b99f876b74d4a77f.dll\n\
             larp.exe (42), 99, 0.5, larp-image-b99f876b74d4a77f.dll!0x{:x}\n",
            aslr + 0x12_3400
        );
        assert_eq!(p3.parse_str(&txt3, canonical, 0x1000, 0x5F4_0966), 1);
        assert_eq!(p3.detected_base, Some(aslr));
        assert!(!p3.base_inferred);
        assert_eq!(p3.samples[&0x12_3400], 99.0);

        // 4. Heuristic 64 KiB-aligned inference when no header is present.
        let mut p4 = ProfileData::default();
        let txt4 = format!("0x{:x},12\n0x{:x},8\n", aslr + 0x1000, aslr + 0x4200);
        assert_eq!(p4.parse_str(&txt4, canonical, 0x1000, 0x5F4_0966), 2);
        assert_eq!(p4.detected_base, Some(aslr));
        assert!(p4.base_inferred);
        assert_eq!(p4.samples[&0x1000], 12.0);
        assert_eq!(p4.samples[&0x4200], 8.0);
    }

    #[test]
    fn parses_lbr_and_call_edge_formats() {
        let aslr = 0x7ff7_0000_0000u64;
        let text = format!(
            "# base=0x{aslr:x}\n\
             from,to,count\n\
             0x{:x} -> 0x{:x}, 100\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\" => \"larp-image-b99f876b74d4a77f.dll!0x{:x}\":25.5\n\
             E,0x2000,0x3000,40\n\
             0x3000,0x4000,15\n\
             \"ntdll.dll!0x7ff800001000\" -> \"larp-image-b99f876b74d4a77f.dll!0x{:x}\", 999\n",
            aslr + 0x1000,
            aslr + 0x2000,
            aslr + 0x1000,
            aslr + 0x2000,
            aslr + 0x1000
        );
        let mut p = ProfileData::default();
        let samples = p.parse_str(&text, 0x1_4000_0000, 0x1000, 0x10000);
        assert_eq!(samples, 0);
        assert_eq!(p.edges_matched, 4);
        assert!((p.edges[&(0x1000, 0x2000)] - 125.5).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 40.0).abs() < 1e-9);
        assert!((p.edges[&(0x3000, 0x4000)] - 15.0).abs() < 1e-9);
    }

    #[test]
    fn skips_zero_weight_rows_and_filters_other_larp_image_hashes() {
        let csv = r#"
"larp-image-b99f876b74d4a77f.dll!0x140004ba0",0.27%,0.07%
"larp-image-b99f876b74d4a77f.dll!0x140005000",0.00%,0.00%
"larp-image-b99f876b74d4a77f.dll!0x140006000",0.0000,1.0000
"larp-image-cb71456919aada87.dll!0x140007000",9.50%,5.00%
"larp-image-b99f876b74d4a77f.dll!0x140008000"
0x9000,0
0x9010,0.0000
0x9020
0x9030,42
"#;
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let n = p.parse_str(csv, 0x1_4000_0000, 0x1000, 0x5F4_0966);
        assert_eq!(n, 4);
        assert!((p.samples[&0x4ba0] - 0.27).abs() < 1e-9);
        assert!(!p.samples.contains_key(&0x5000), "0.00% row must not become weight 1.0");
        assert!(!p.samples.contains_key(&0x6000), "0.0000 row must not become weight 1.0");
        assert!(!p.samples.contains_key(&0x7000), "foreign title DLL hash must be skipped");
        assert!((p.samples[&0x8000] - 1.0).abs() < 1e-9);
        assert!(!p.samples.contains_key(&0x9000), "explicit 0 weight must be skipped");
        assert!(!p.samples.contains_key(&0x9010), "explicit 0.0000 weight must be skipped");
        assert!((p.samples[&0x9020] - 1.0).abs() < 1e-9);
        assert!((p.samples[&0x9030] - 42.0).abs() < 1e-9);
    }

    #[test]
    fn parse_hex_u64_handles_prefixes_and_underscores() {
        assert_eq!(parse_hex_u64("0x7ff6_a120_0000"), Some(0x7ff6_a120_0000));
        assert_eq!(parse_hex_u64(" 140000000 "), Some(0x1_4000_0000));
        assert_eq!(parse_hex_u64(""), None);
        assert_eq!(parse_hex_u64("0xzz"), None);
    }
}
