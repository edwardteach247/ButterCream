//! Multi-format hot-address and call-edge profile parser for `larp-bolt`.
//!
//! Supports:
//! 1. **AMD uProf CSV (`report.csv`)**: rows like
//!    `"larp-image-b99f876b74d4a77f.dll!0x7ff6150705ff",0.15%,0.05%,...`
//!    (accepts both cycle `%` and raw numeric sample counts).
//! 2. **ETW / `xperf -a profile -detail` & PerfView text/CSV**:
//!    `larp.exe (16708), 12345, 0.42, larp-image-...dll!0x7ff612345000`
//!    (and `module+0x<rva>` offset syntax).
//! 3. **Simple RVA/VA CSV / TSV**: `0x7ff6150705ff,1234` or `0x50705ff 1234`.
//! 4. **LBR / dynamic call-edge / stackwalk formats**:
//!    - `0xsrc -> 0xdst, weight` (or `=>`, `:`, whitespace)
//!    - `E,0xsrc,0xdst,weight` / `edge,0xsrc,0xdst,weight`
//!    - `0xsrc,0xdst,weight` (or module-qualified `"larp-image...!0xsrc","larp-image...!0xdst",weight`)
//!    - **Folded call stacks**: `caller;mid;callee <weight>` (root -> leaf; emits adjacent edges)
//!    - **ETW `xperf -a dumper` `Stack,` rows**: `Stack, ts, tid, leaf, caller, ...` (leaf -> root)
//!    - **ETW `xperf -a stack -butterfly` & stackwalk blocks**: caller/callee `->` continuation chains
//!      and `Stackwalk` / `CallStack` indented frame lists (leaf -> root)
//!    - **AMD uProf call-graph / CSS CSV**: header-driven `CALLER,CALLEE,...,WEIGHT` tables
//!      and `CALL GRAPH` / `CSS` sections with `<-` parent / `->` child sub-rows (or `PARENTS`/`CHILDREN`)
//! 5. **ASLR-rebased runtime VAs**: explicit `--aslr-base` / `--image-base`,
//!    profile metadata lines (`# aslr_base=0x...`, `ImageLoad`/`I-DCStart, ..., larp-image...`),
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
    /// Optional explicit target module basename (e.g. `"larp.exe"` when running
    /// `larp-bolt` against the host executable instead of guest `larp-image-*`).
    /// When `None`, matches guest title modules (`larp-image`, `game_scarlett`, `larp-bolt-`).
    pub target_module: Option<String>,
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

    /// Sets an explicit target module basename (e.g. `"larp.exe"` for host PGO/BOLT
    /// profiles) instead of the default guest title module filter.
    pub fn set_target_module(&mut self, module: Option<&str>) {
        self.target_module = module
            .map(|s| {
                let trimmed = s.trim().trim_matches('"').trim_matches('\'');
                trimmed
                    .rsplit(['\\', '/'])
                    .next()
                    .unwrap_or(trimmed)
                    .to_ascii_lowercase()
            })
            .filter(|s| !s.is_empty());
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
        let target_module = self.target_module.as_deref();
        let mut state = StackParseState::default();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                state.flush_stack_block(&mut rows);
                state.reset_butterfly_chain();
                state.csv_edge_layout = None;
                continue;
            }
            if aslr_base.is_none() && header_base.is_none() {
                if let Some(b) = extract_explicit_base(line, expected_hash, target_module) {
                    header_base = Some(b);
                }
            }
            if line.starts_with('#') {
                continue;
            }
            if state.consume_line(line, raw_line, expected_hash, target_module, &mut rows) {
                continue;
            }
            if parse_folded_stack_line(line, expected_hash, target_module, &mut rows) {
                continue;
            }
            if parse_etw_dumper_stack_line(line, expected_hash, target_module, &mut rows) {
                continue;
            }
            if let Some(edge) = parse_edge_row(line, expected_hash, target_module) {
                rows.push(edge);
            } else if let Some(sample) = parse_sample_row(line, expected_hash, target_module) {
                rows.push(sample);
            }
        }
        state.flush_stack_block(&mut rows);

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

fn is_target_module(
    name: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> bool {
    let lower = name.trim().trim_matches('"').trim_matches('\'').to_ascii_lowercase();
    if let Some(target) = target_module {
        let base = lower
            .rsplit(['\\', '/', ',', ' ', '\t'])
            .next()
            .unwrap_or(lower.as_str())
            .trim_matches(['"', '\'', '(', ')']);
        if base == target {
            return true;
        }
        if let Some(stem) = target.strip_suffix(".exe")
            && base == stem
        {
            return true;
        }
        return false;
    }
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
fn extract_explicit_base(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<u64> {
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

    // ETW/xperf `ImageLoad` / `I-DCStart` / `I-DCEnd` / module summary line mentioning
    // the target module. For comma-delimited records (`ImageLoad, larp.exe (1234), 0xbase,
    // 0xsize, <module_path>[, extra Win11 signature cols]`), skip the event name and
    // `proc (PID)` columns so `ntdll.dll` loaded inside process `larp.exe` is never
    // mistaken for `larp.exe`'s own module base, while tolerating trailing metadata columns.
    let target_matched = if line.contains(',') {
        let cols = split_csv_fields(line);
        let mut found = false;
        for col in cols.iter().skip(2) {
            let trimmed = col.trim();
            if trimmed.ends_with(')') {
                continue;
            }
            if is_target_module(trimmed, expected_hash, target_module) {
                found = true;
                break;
            }
        }
        found
    } else {
        is_target_module(line, expected_hash, target_module)
    };
    if target_matched
        && !lower.contains("!0x")
        && !lower.contains("+0x")
        && (lower.contains("imageload")
            || lower.contains("image_load")
            || lower.contains("i-dcstart")
            || lower.contains("i-dcend")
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

/// Parses either `module!0x<va>`, `module+0x<rva>` (requiring a matching target module name),
/// or a bare `0x<va_or_rva>` token.
fn parse_addr_token(
    tok: &str,
    require_target_module: bool,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<RawAddr> {
    let trimmed = tok.trim().trim_matches('"').trim_matches('\'');
    let lower = trimmed.to_ascii_lowercase();
    // Search `!0x` / `+0x` before splitting on whitespace so Windows paths containing
    // spaces (e.g. `C:\projects\GTAVI CL\...\larp.exe!0x7ff7... (fn+0x4)`) stay intact.
    if let Some(bang) = lower.find("!0x") {
        let module = &trimmed[..bang];
        if !is_target_module(module, expected_hash, target_module) {
            return None;
        }
        let val = parse_leading_hex(&trimmed[bang + 1..])?;
        return Some(RawAddr::VaOrRva(val));
    }
    if let Some(plus) = lower.find("+0x") {
        let module = &trimmed[..plus];
        if !is_target_module(module, expected_hash, target_module) {
            return None;
        }
        let val = parse_leading_hex(&trimmed[plus + 1..])?;
        let rva = u32::try_from(val).ok()?;
        return Some(RawAddr::Rva(rva));
    }
    if require_target_module {
        return None;
    }
    let clean = trimmed
        .split_once(' ')
        .map_or(trimmed, |(head, _)| head.trim_end_matches([',', ';']));
    if clean.starts_with("0x") || clean.starts_with("0X") {
        let val = parse_hex_u64(clean)?;
        return Some(RawAddr::VaOrRva(val));
    }
    None
}

fn split_csv_fields(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i <= bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i == bytes.len() {
            if !out.is_empty() && s.trim_end().ends_with(',') {
                out.push("");
            }
            break;
        }
        if bytes[i] == b'"' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'"' {
                end += 1;
            }
            out.push(&s[start..end]);
            i = (end + 1).min(bytes.len());
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            } else {
                break;
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            out.push(s[start..i].trim());
            if i < bytes.len() {
                i += 1;
            } else {
                break;
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct CsvEdgeLayout {
    caller_col: usize,
    callee_col: usize,
    weight_col: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CssRole {
    Parent,
    Child,
}

#[derive(Debug, Default)]
struct StackParseState {
    // `xperf -a stack -butterfly` state
    in_butterfly_section: bool,
    butterfly_weight: f64,
    butterfly_prev_frame: Option<RawAddr>,
    // Indented `Stackwalk` / `CallStack` frame block (leaf -> caller)
    in_stack_block: bool,
    stack_block_weight: f64,
    stack_block_frames: Vec<Option<RawAddr>>,
    // `AMDuProfCLI` header-driven call-graph CSV & CSS section state
    csv_edge_layout: Option<CsvEdgeLayout>,
    in_uprof_callgraph: bool,
    uprof_current_fn: Option<RawAddr>,
    uprof_role: Option<CssRole>,
    uprof_weight_col: Option<usize>,
}

impl StackParseState {
    fn reset_butterfly_chain(&mut self) {
        self.butterfly_prev_frame = None;
        self.butterfly_weight = 0.0;
    }

    fn flush_stack_block(&mut self, rows: &mut Vec<ParsedRow>) {
        if self.in_stack_block && self.stack_block_weight > 0.0 {
            // ETW stackwalk blocks list leaf -> caller -> root.
            for win in self.stack_block_frames.windows(2) {
                if let (Some(callee), Some(caller)) = (win[0], win[1]) {
                    rows.push(ParsedRow::Edge(caller, callee, self.stack_block_weight));
                }
            }
        }
        self.in_stack_block = false;
        self.stack_block_weight = 0.0;
        self.stack_block_frames.clear();
    }

    fn consume_line(
        &mut self,
        line: &str,
        raw_line: &str,
        expected_hash: Option<&str>,
        target_module: Option<&str>,
        rows: &mut Vec<ParsedRow>,
    ) -> bool {
        let lower = line.to_ascii_lowercase();

        // 1. Collect indented frames belonging to an active `Stackwalk`/`CallStack` block.
        if self.in_stack_block {
            if let Some(frame) = parse_stack_block_frame(line, raw_line, expected_hash, target_module)
            {
                self.stack_block_frames.push(frame);
                return true;
            }
            self.flush_stack_block(rows);
        }

        // 2. Section dividers and headers for `xperf -a stack -butterfly`.
        if line.starts_with("===") || line.starts_with("---") {
            self.reset_butterfly_chain();
            if lower.contains("caller")
                || lower.contains("parent")
                || lower.contains("callee")
                || lower.contains("child")
            {
                self.in_butterfly_section = true;
            } else {
                self.in_butterfly_section = false;
            }
            return true;
        }
        if lower.starts_with("function:") || lower.starts_with("symbol:") {
            self.reset_butterfly_chain();
            return true;
        }
        if matches!(
            lower.trim_end_matches(':'),
            "callers" | "parents" | "callees" | "children"
        ) && !self.in_uprof_callgraph
        {
            self.reset_butterfly_chain();
            self.in_butterfly_section = true;
            return true;
        }

        // 3. Multi-line `Stackwalk` / `CallStack` block header (e.g. `Stackwalk (weight=12):` or `CallStack, 12`).
        if let Some(w) = parse_stack_block_header(line) {
            self.flush_stack_block(rows);
            self.in_stack_block = true;
            self.stack_block_weight = w;
            return true;
        }

        // 4. `xperf -a stack -butterfly` caller/callee path entries and `->` continuations.
        if self.in_butterfly_section {
            if let Some(rest) = line.strip_prefix("->") {
                if let (Some(prev), Some(next), true) = (
                    self.butterfly_prev_frame,
                    parse_addr_token(rest.trim(), true, expected_hash, target_module),
                    self.butterfly_weight > 0.0,
                ) {
                    rows.push(ParsedRow::Edge(prev, next, self.butterfly_weight));
                    self.butterfly_prev_frame = Some(next);
                } else {
                    self.butterfly_prev_frame =
                        parse_addr_token(rest.trim(), true, expected_hash, target_module);
                }
                return true;
            }
            if let Some((w, frame_opt)) =
                parse_butterfly_head_line(line, expected_hash, target_module)
            {
                self.butterfly_weight = w;
                self.butterfly_prev_frame = frame_opt;
                return true;
            }
            if lower.contains("hits") && lower.contains("function") {
                return true;
            }
        }

        // 5. `AMDuProfCLI` top-level section transitions.
        if is_uprof_callgraph_banner(&lower) {
            self.in_uprof_callgraph = true;
            self.uprof_current_fn = None;
            self.uprof_role = None;
            self.csv_edge_layout = None;
            self.uprof_weight_col = None;
            return true;
        }
        if is_uprof_other_section_banner(&lower) {
            self.in_uprof_callgraph = false;
            self.uprof_current_fn = None;
            self.uprof_role = None;
            self.csv_edge_layout = None;
            self.uprof_weight_col = None;
            return true;
        }

        // 6. Header-driven CSV edge table (`CALLER,CALLEE,...,WEIGHT` / `PARENT,CHILD,SAMPLES`).
        if line.contains(',') {
            let cols = split_csv_fields(line);
            if let Some(layout) = detect_csv_edge_layout(&cols) {
                self.csv_edge_layout = Some(layout);
                return true;
            }
            if self.in_uprof_callgraph {
                if let Some(wcol) = detect_uprof_callgraph_weight_col(&cols) {
                    self.uprof_weight_col = wcol;
                    self.uprof_role = None;
                    return true;
                }
            }
            if let Some(layout) = self.csv_edge_layout {
                let is_arrow_or_prefix =
                    line.contains("->") || line.contains("=>") || strip_edge_prefix(line).is_some();
                if !is_arrow_or_prefix && cols.len() >= 3 {
                    if let (Some(ct), Some(dt)) =
                        (cols.get(layout.caller_col), cols.get(layout.callee_col))
                    {
                        let caller = parse_addr_token(ct, false, expected_hash, target_module);
                        let callee = parse_addr_token(dt, false, expected_hash, target_module);
                        let weight = layout
                            .weight_col
                            .and_then(|wi| cols.get(wi))
                            .and_then(|s| parse_first_weight(s))
                            .or_else(|| {
                                cols.iter()
                                    .enumerate()
                                    .filter(|&(idx, _)| {
                                        idx != layout.caller_col && idx != layout.callee_col
                                    })
                                    .find_map(|(_, s)| parse_first_weight(s))
                            });
                        if let (Some(c), Some(d), Some(w)) = (caller, callee, weight) {
                            rows.push(ParsedRow::Edge(c, d, w));
                        }
                        return true;
                    }
                }
            }
        }

        // 7. `AMDuProfCLI` `CALL GRAPH` / `CSS` parent/child sub-rows.
        if self.in_uprof_callgraph {
            if let Some(role) = parse_uprof_role_banner(&lower) {
                self.uprof_role = Some(role);
                return true;
            }
            let cols = if line.contains(',') {
                split_csv_fields(line)
            } else {
                vec![line]
            };
            let first = cols[0].trim();
            let (explicit_role, frame_str) = if let Some(rest) = first.strip_prefix("<-") {
                (Some(CssRole::Parent), rest.trim())
            } else if let Some(rest) = first.strip_prefix("->") {
                (Some(CssRole::Child), rest.trim())
            } else {
                (None, first)
            };

            if let Some(role) = explicit_role {
                if let (Some(cur), Some(other)) = (
                    self.uprof_current_fn,
                    parse_addr_token(frame_str, true, expected_hash, target_module),
                ) {
                    if let Some(w) = pick_uprof_weight(&cols, self.uprof_weight_col) {
                        let edge = match role {
                            CssRole::Parent => ParsedRow::Edge(other, cur, w),
                            CssRole::Child => ParsedRow::Edge(cur, other, w),
                        };
                        rows.push(edge);
                    }
                }
                return true;
            }

            if let Some(role) = self.uprof_role {
                if let (Some(cur), Some(other)) = (
                    self.uprof_current_fn,
                    parse_addr_token(frame_str, true, expected_hash, target_module),
                ) {
                    if let Some(w) = pick_uprof_weight(&cols, self.uprof_weight_col) {
                        let edge = match role {
                            CssRole::Parent => ParsedRow::Edge(other, cur, w),
                            CssRole::Child => ParsedRow::Edge(cur, other, w),
                        };
                        rows.push(edge);
                    }
                }
                return true;
            }

            // Pivot/header function row inside a `CALL GRAPH` section.
            if let Some(addr) = parse_addr_token(frame_str, true, expected_hash, target_module) {
                self.uprof_current_fn = Some(addr);
                self.uprof_role = None;
                if let Some(w) = cols.get(1).and_then(|s| parse_first_weight(s)) {
                    rows.push(ParsedRow::Sample(addr, w));
                }
                return true;
            }
            if frame_str.contains("!0x") || frame_str.contains("+0x") {
                // Foreign module pivot row inside `CALL GRAPH`: clear current_fn so
                // subsequent `<-`/`->` rows never attach to a stale title function.
                self.uprof_current_fn = None;
                self.uprof_role = None;
                return true;
            }
        }

        false
    }
}

fn normalize_uprof_banner(lower: &str) -> &str {
    let trimmed = lower
        .trim()
        .trim_end_matches(',')
        .trim()
        .trim_matches('"')
        .trim()
        .trim_end_matches(':');
    trimmed
        .split_once('(')
        .map_or(trimmed, |(head, _)| head.trim())
}

fn is_uprof_callgraph_banner(lower: &str) -> bool {
    let t = normalize_uprof_banner(lower);
    matches!(
        t,
        "call graph"
            | "callgraph"
            | "call stack"
            | "call stacks"
            | "callstack"
            | "callstack sampling"
            | "css"
            | "css summary"
            | "call graph summary"
    )
}

fn is_uprof_other_section_banner(lower: &str) -> bool {
    let t = normalize_uprof_banner(lower);
    matches!(
        t,
        "hot functions"
            | "function summary"
            | "module summary"
            | "summary"
            | "profile details"
            | "process summary"
            | "thread summary"
            | "event list"
            | "metrics"
    )
}

fn parse_uprof_role_banner(lower: &str) -> Option<CssRole> {
    let t = normalize_uprof_banner(lower);
    if matches!(t, "parents" | "callers" | "parent" | "caller") {
        Some(CssRole::Parent)
    } else if matches!(t, "children" | "callees" | "child" | "callee") {
        Some(CssRole::Child)
    } else {
        None
    }
}

fn detect_uprof_callgraph_weight_col(cols: &[&str]) -> Option<Option<usize>> {
    if cols.len() < 2 {
        return None;
    }
    let c0 = cols[0].trim().to_ascii_lowercase();
    if !matches!(c0.as_str(), "function" | "symbol" | "parent" | "child" | "caller" | "callee") {
        return None;
    }
    let mut best: Option<usize> = None;
    for (idx, col) in cols.iter().enumerate().skip(1) {
        let h = col.trim().to_ascii_lowercase();
        if h.contains("inclusive") || h.contains("total") || h.contains("edge") || h.contains("count") {
            best = Some(idx);
            break;
        }
        if best.is_none() && (h.contains("sample") || h.contains("hit") || h.contains("weight") || h.contains('%')) {
            best = Some(idx);
        }
    }
    Some(best)
}

fn pick_uprof_weight(cols: &[&str], preferred_col: Option<usize>) -> Option<f64> {
    if let Some(wi) = preferred_col {
        if let Some(w) = cols.get(wi).and_then(|s| parse_first_weight(s)) {
            return Some(w);
        }
    }
    cols.iter().skip(1).find_map(|s| parse_first_weight(s))
}

fn detect_csv_edge_layout(cols: &[&str]) -> Option<CsvEdgeLayout> {
    if cols.len() < 3 {
        return None;
    }
    let mut caller_col: Option<usize> = None;
    let mut callee_col: Option<usize> = None;
    let mut weight_col: Option<usize> = None;
    let mut inclusive_col: Option<usize> = None;
    for (idx, raw) in cols.iter().enumerate() {
        let h = raw.trim().to_ascii_lowercase();
        if h.contains("module") {
            continue;
        }
        if caller_col.is_none()
            && matches!(
                h.as_str(),
                "caller" | "caller function" | "parent" | "parent function" | "from" | "src" | "source" | "source function"
            )
        {
            caller_col = Some(idx);
        } else if callee_col.is_none()
            && matches!(
                h.as_str(),
                "callee" | "callee function" | "child" | "child function" | "to" | "dst" | "target" | "target function"
            )
        {
            callee_col = Some(idx);
        } else if inclusive_col.is_none()
            && (h.contains("inclusive") || h.contains("edge") || h.contains("call count"))
        {
            inclusive_col = Some(idx);
        } else if weight_col.is_none()
            && (h.contains("sample") || h.contains("count") || h.contains("hit") || h.contains("weight") || h == "%")
        {
            weight_col = Some(idx);
        }
    }
    match (caller_col, callee_col) {
        (Some(c), Some(d)) if c != d => Some(CsvEdgeLayout {
            caller_col: c,
            callee_col: d,
            weight_col: inclusive_col.or(weight_col),
        }),
        _ => None,
    }
}

fn parse_stack_block_header(line: &str) -> Option<f64> {
    let lower = line.to_ascii_lowercase();
    let is_hdr = lower.starts_with("stackwalk")
        || lower.starts_with("callstack")
        || lower.starts_with("call stack");
    if !is_hdr || lower.contains(';') {
        return None;
    }
    // Avoid matching top-level uProf banners that contain no weight/colon block marker.
    if matches!(lower.trim_end_matches(':'), "call stack" | "callstack" | "call stacks")
        && !line.ends_with(':')
    {
        return None;
    }
    for tok in line.split([' ', '\t', ',', '(', ')', '=', ':']) {
        if let Some(w) = parse_first_weight(tok) {
            return Some(w);
        }
    }
    Some(1.0)
}

fn parse_stack_block_frame(
    line: &str,
    raw_line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<Option<RawAddr>> {
    let indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');
    let mut body = line.trim();
    if let Some(after_hash) = body.strip_prefix('#') {
        let digits = after_hash.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            body = after_hash[digits..].trim_start_matches([' ', '\t', ':', ')']);
        }
    } else if let Some(after_br) = body.strip_prefix('[') {
        if let Some(close) = after_br.find(']') {
            if after_br[..close].bytes().all(|b| b.is_ascii_digit()) {
                body = after_br[close + 1..].trim_start();
            }
        }
    }
    if body.is_empty() {
        return None;
    }
    let first_tok = body.split_whitespace().next()?;
    if let Some(addr) = parse_addr_token(first_tok, false, expected_hash, target_module) {
        return Some(Some(addr));
    }
    if indented && (first_tok.contains('!') || first_tok.contains('+')) {
        // Known non-target frame inside an active stack block: preserve gap so we
        // never fabricate an edge across a foreign module.
        return Some(None);
    }
    None
}

fn parse_butterfly_head_line(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<(f64, Option<RawAddr>)> {
    let mut parts = line.split_whitespace();
    let w_tok = parts.next()?.replace(',', "");
    let weight: f64 = w_tok.parse().ok()?;
    if !(weight.is_finite() && weight > 0.0) {
        return None;
    }
    let second = parts.next()?.trim_end_matches(',');
    let second_clean = second.trim_matches(['(', ')', ',']);
    let frame_tok = if second_clean.ends_with('%') {
        parts.next()?
    } else {
        second
    };
    let frame = parse_addr_token(frame_tok, true, expected_hash, target_module);
    if frame.is_some() || frame_tok.contains("!0x") || frame_tok.contains("+0x") || frame_tok.contains('!') {
        Some((weight, frame))
    } else {
        None
    }
}

/// Parses a folded call-stack line (`caller;mid;callee <weight>`, root -> leaf),
/// emitting adjacent `(caller, callee, weight)` edges for target-image frames.
fn parse_folded_stack_line(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
    rows: &mut Vec<ParsedRow>,
) -> bool {
    let Some((stack_part, weight_str)) = line.rsplit_once(|c: char| c.is_ascii_whitespace()) else {
        return false;
    };
    let stack_trim = stack_part.trim_end();
    if !stack_trim.contains(';') || stack_trim.ends_with(';') || stack_trim.contains(',') {
        return false;
    }
    let w_tok = weight_str.trim();
    if w_tok.starts_with("0x") || w_tok.starts_with("0X") {
        return false;
    }
    let Some(weight) = parse_first_weight(w_tok) else {
        return false;
    };
    let frames: Vec<&str> = stack_trim.split(';').map(str::trim).collect();
    if frames.len() < 2 {
        return false;
    }
    let parsed: Vec<Option<RawAddr>> = frames
        .iter()
        .map(|f| parse_addr_token(f, false, expected_hash, target_module))
        .collect();
    if !parsed.iter().any(|p| p.is_some()) {
        return false;
    }
    for win in parsed.windows(2) {
        if let (Some(caller), Some(callee)) = (win[0], win[1]) {
            rows.push(ParsedRow::Edge(caller, callee, weight));
        }
    }
    true
}

/// Parses an ETW `xperf -a dumper` `Stack,` event row:
/// `Stack, <timestamp>, <tid>, <leaf>, <caller>, ..., <root>` (leaf -> caller order).
fn parse_etw_dumper_stack_line(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
    rows: &mut Vec<ParsedRow>,
) -> bool {
    let lower = line.to_ascii_lowercase();
    if !lower.starts_with("stack,") {
        return false;
    }
    let cols = split_csv_fields(line);
    if cols.len() < 5 {
        return false;
    }
    let parsed: Vec<Option<RawAddr>> = cols[3..]
        .iter()
        .map(|f| parse_addr_token(f, false, expected_hash, target_module))
        .collect();
    for win in parsed.windows(2) {
        if let (Some(callee), Some(caller)) = (win[0], win[1]) {
            rows.push(ParsedRow::Edge(caller, callee, 1.0));
        }
    }
    true
}

fn parse_edge_row(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<ParsedRow> {
    // 1. Arrow syntax: `src -> dst, weight` or `src => dst:weight` or `src -> dst weight`.
    let arrow = line.find("->").or_else(|| line.find("=>"));
    if let Some(pos) = arrow {
        let lhs_raw = line[..pos].trim();
        let lhs_clean = strip_edge_prefix(lhs_raw).unwrap_or(lhs_raw);
        let src = parse_addr_token(lhs_clean, false, expected_hash, target_module)?;
        let rhs = line[pos + 2..].trim_start();
        let (dst_tok, tail) = split_first_field(rhs);
        let dst = parse_addr_token(dst_tok, false, expected_hash, target_module)?;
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
            let src = parse_addr_token(fields[0], false, expected_hash, target_module)?;
            let dst = parse_addr_token(fields[1], false, expected_hash, target_module)?;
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
        let src = parse_addr_token(fields[0], false, expected_hash, target_module)?;
        let dst = parse_addr_token(fields[1], false, expected_hash, target_module)?;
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

fn parse_sample_row(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<ParsedRow> {
    // 1. ETW / xperf CSV: `larp.exe (PID), weight, pct, larp-image-...dll!0x...` (or `larp.exe!0x...`)
    if let Some((addr, weight)) = parse_xperf_line(line, expected_hash, target_module) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    // 2. AMD uProf / PerfView row: `"larp-image-...dll!0x7ff6150705ff",0.15%,...`
    if let Some((addr, weight)) = parse_module_line(line, expected_hash, target_module) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    // 3. Simple `0x7ff6150705ff,123.4` or `0x50705ff 123`.
    if let Some((addr, weight)) = parse_simple_line(line) {
        return (weight > 0.0).then_some(ParsedRow::Sample(addr, weight));
    }
    None
}

fn parse_xperf_line(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<(RawAddr, f64)> {
    let mut parts = line.splitn(4, ',');
    let proc = parts.next()?.trim().trim_matches('"');
    let weight_s = parts.next()?.trim();
    let _pct_s = parts.next()?;
    let sym = parts.next()?.trim().trim_matches('"');
    let proc_lc = proc.to_ascii_lowercase();
    let proc_ok = proc_lc.starts_with("larp.exe")
        || proc_lc.starts_with("larp.bolt.exe")
        || target_module.is_some_and(|tm| proc_lc.starts_with(tm));
    if !proc_ok {
        return None;
    }
    let addr = parse_addr_token(sym, true, expected_hash, target_module)?;
    let weight = parse_first_weight(weight_s)?;
    Some((addr, weight))
}

/// Parses an AMD uProf / PerfView row such as:
/// `"larp-image-b99f876b74d4a77f.dll!0x7ff6150705ff",0.15%,0.05%,...`
/// or `"larp.exe+0x50705ff",42`.
fn parse_module_line(
    line: &str,
    expected_hash: Option<&str>,
    target_module: Option<&str>,
) -> Option<(RawAddr, f64)> {
    let lower = line.to_ascii_lowercase();
    let sep = lower.find("!0x").or_else(|| lower.find("+0x"))?;
    let is_plus = lower.as_bytes()[sep] == b'+';
    let prefix = &line[..sep];
    if !is_target_module(prefix, expected_hash, target_module) {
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

/// Parses simple `0x7ff6150705ff,123.4` or `0x50705ff 123` lines.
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
    use larp_titledb::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE_U64, retail_va_u64};

    #[test]
    fn parses_uprof_xperf_and_simple_profiles() {
        let csv = format!(
            "\n\
             FUNCTION,\"CYCLES_NOT_IN_HALT\",\"RETIRED_INST\"\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",0.15%,0.05%,5.26\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",0.10%,0.04%,4.00\n\
             \"larp.exe!{:#x}\",2.50%,1.00%\n\
             larp.exe (16708), 500, 1.20, larp-image-b99f876b74d4a77f.dll+0x4da33f0\n\
             0x4da33f0,42.5\n",
            retail_va_u64(0x507_05ff),
            retail_va_u64(0x507_05ff),
            retail_va_u64(0x1_2340),
        );
        let mut p = ProfileData::default();
        let n = p.parse_str(&csv, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x5F4_0966);
        assert_eq!(n, 4);
        assert!((p.samples[&0x507_05ff] - 0.25).abs() < 1e-9);
        assert!((p.samples[&0x4da_33f0] - 542.5).abs() < 1e-9);
        assert!(!p.samples.contains_key(&0x12340));
    }

    #[test]
    fn normalizes_aslr_rebased_vas_explicit_header_and_inferred() {
        let aslr = 0x7ff6_a120_0000u64;
        let canonical = RETAIL_1_0_2_1_IMAGE_BASE_U64;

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
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x10000);
        assert_eq!(samples, 0);
        assert_eq!(p.edges_matched, 4);
        assert!((p.edges[&(0x1000, 0x2000)] - 125.5).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 40.0).abs() < 1e-9);
        assert!((p.edges[&(0x3000, 0x4000)] - 15.0).abs() < 1e-9);
    }

    #[test]
    fn skips_zero_weight_rows_and_filters_other_larp_image_hashes() {
        let csv = format!(
            "\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",0.27%,0.07%\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",0.00%,0.00%\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",0.0000,1.0000\n\
             \"larp-image-cb71456919aada87.dll!{:#x}\",9.50%,5.00%\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\"\n\
             0x9000,0\n\
             0x9010,0.0000\n\
             0x9020\n\
             0x9030,42\n",
            retail_va_u64(0x4ba0),
            retail_va_u64(0x5000),
            retail_va_u64(0x6000),
            retail_va_u64(0x7000),
            retail_va_u64(0x8000),
        );
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let n = p.parse_str(&csv, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x5F4_0966);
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
        assert_eq!(parse_hex_u64(" 140000000 "), Some(RETAIL_1_0_2_1_IMAGE_BASE_U64));
        assert_eq!(parse_hex_u64(""), None);
        assert_eq!(parse_hex_u64("0xzz"), None);
    }

    #[test]
    fn parses_folded_call_stacks_and_filters_foreign_modules() {
        let aslr = 0x7ff6_a120_0000u64;
        let text = format!(
            "# aslr_base=0x{aslr:x}\n\
             larp.exe!main;larp-image-b99f876b74d4a77f.dll!0x{:x};larp-image-b99f876b74d4a77f.dll!0x{:x};larp-image-b99f876b74d4a77f.dll!0x{:x} 42\n\
             larp-image-b99f876b74d4a77f.dll+0x1000;ntdll.dll!0x7ff800001000;larp-image-b99f876b74d4a77f.dll+0x3000 99\n\
             larp-image-cb71456919aada87.dll!0x{:x};larp-image-cb71456919aada87.dll!0x{:x} 500\n\
             larp-image-b99f876b74d4a77f.dll+0x2000;larp-image-b99f876b74d4a77f.dll+0x3000\t12.5\n",
            aslr + 0x1000,
            aslr + 0x2000,
            aslr + 0x3000,
            aslr + 0x4000,
            aslr + 0x5000
        );
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x10000);
        assert_eq!(samples, 0);
        assert_eq!(p.edges_matched, 3);
        assert!((p.edges[&(0x1000, 0x2000)] - 42.0).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 54.5).abs() < 1e-9);
        assert!(!p.edges.contains_key(&(0x1000, 0x3000)), "must not bridge across ntdll");
        assert!(!p.edges.contains_key(&(0x4000, 0x5000)), "foreign title hash must be skipped");
    }

    #[test]
    fn parses_xperf_stackwalk_dumper_and_butterfly_blocks() {
        let aslr = 0x7ff6_b000_0000u64;
        let text = format!(
            "I-DCStart, larp.exe (1234), 0x{aslr:x}, 0x0b000000, larp-image-b99f876b74d4a77f.dll\n\
             Stack, 123456, 4120, larp-image-b99f876b74d4a77f.dll!0x{:x}, larp-image-b99f876b74d4a77f.dll!0x{:x}, larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             Stackwalk (weight=15):\n\
               #0 larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
               #1 ntdll.dll!0x7ff800002000\n\
               #2 larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             Stackwalk (weight=20):\n\
               larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
               larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             \n\
             -------------------------------------------------------------------------------\n\
             Function: larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             --- Callers (Parents) ---\n\
               800  8.0%  larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
                          -> larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             --- Callees (Children) ---\n\
               250  2.5%  larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
                          -> larp-image-b99f876b74d4a77f.dll!0x{:x}\n",
            aslr + 0x3000,
            aslr + 0x2000,
            aslr + 0x1000,
            aslr + 0x4000,
            aslr + 0x1000,
            aslr + 0x5000,
            aslr + 0x4000,
            aslr + 0x2000,
            aslr + 0x1000,
            aslr + 0x2000,
            aslr + 0x2000,
            aslr + 0x3000
        );
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x10000);
        assert_eq!(samples, 0);
        assert_eq!(p.detected_base, Some(aslr));
        assert!(!p.base_inferred);
        // Dumper leaf->caller: (0x2000 -> 0x3000, 1) and (0x1000 -> 0x2000, 1).
        // Stackwalk #1 gaps across ntdll (no 0x1000 -> 0x4000 edge).
        // Stackwalk #2 leaf->caller: (0x4000 -> 0x5000, 20).
        // Butterfly callers: (0x1000 -> 0x2000, 800); callees: (0x2000 -> 0x3000, 250).
        assert_eq!(p.edges_matched, 5);
        assert!((p.edges[&(0x1000, 0x2000)] - 801.0).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 251.0).abs() < 1e-9);
        assert!((p.edges[&(0x4000, 0x5000)] - 20.0).abs() < 1e-9);
        assert!(!p.edges.contains_key(&(0x1000, 0x4000)), "must not bridge across ntdll");
    }

    #[test]
    fn parses_uprof_callgraph_and_css_csv_rows() {
        let csv = format!(
            "\n\
             CALL GRAPH\n\
             FUNCTION,SELF SAMPLES,INCLUSIVE SAMPLES,SELF %\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",50,300,15.0%\n\
             \"  <- larp-image-b99f876b74d4a77f.dll!{:#x}\",0,200,10.0%\n\
             \"  -> larp-image-b99f876b74d4a77f.dll!{:#x}\",0,120,6.0%\n\
             \"  -> larp-image-cb71456919aada87.dll!{:#x}\",0,999,50.0%\n\
             \"larp-image-cb71456919aada87.dll!{:#x}\",10,100,1.0%\n\
             \"  -> larp-image-b99f876b74d4a77f.dll!{:#x}\",0,100,1.0%\n\
             \n\
             CALLER,CALLER MODULE,CALLEE,CALLEE MODULE,SELF SAMPLES,INCLUSIVE SAMPLES\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",larp-image,\"larp-image-b99f876b74d4a77f.dll!{:#x}\",larp-image,0,75\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",larp-image,\"ntdll.dll!0x7ff800001000\",ntdll.dll,0,50\n\
             \n\
             HOT FUNCTIONS\n\
             \"larp-image-b99f876b74d4a77f.dll!{:#x}\",12.5%,1.0%\n",
            retail_va_u64(0x2000),
            retail_va_u64(0x1000),
            retail_va_u64(0x3000),
            retail_va_u64(0x4000),
            retail_va_u64(0x9000),
            retail_va_u64(0x5000),
            retail_va_u64(0x1000),
            retail_va_u64(0x2000),
            retail_va_u64(0x3000),
            retail_va_u64(0x6000),
        );
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let samples = p.parse_str(&csv, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x10000);
        // 1 pivot self sample (0x2000 = 50) + 1 HOT FUNCTIONS sample (0x6000 = 12.5).
        assert_eq!(samples, 2);
        assert!((p.samples[&0x2000] - 50.0).abs() < 1e-9);
        assert!((p.samples[&0x6000] - 12.5).abs() < 1e-9);
        // 3 valid edges: (0x1000 -> 0x2000: 200 + 75), (0x2000 -> 0x3000: 120).
        assert_eq!(p.edges_matched, 3);
        assert!((p.edges[&(0x1000, 0x2000)] - 275.0).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 120.0).abs() < 1e-9);
        assert!(!p.edges.contains_key(&(0x2000, 0x4000)), "foreign callee must be skipped");
        assert!(!p.edges.contains_key(&(0x9000, 0x5000)), "foreign pivot must clear current_fn");
    }

    #[test]
    fn parses_annotated_uprof_banners_and_comma_butterfly_rows() {
        let aslr = 0x7ff6_c000_0000u64;
        let text = format!(
            "# aslr_base=0x{aslr:x}\n\
             \"CALL GRAPH (CYCLES_NOT_IN_HALT)\",\n\
             FUNCTION,SELF SAMPLES,INCLUSIVE SAMPLES\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x} (sym)\",10,100\n\
             \"PARENTS (CALLERS)\",\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\",0,85\n\
             \"CHILDREN (CALLEES)\",\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\",0,60\n\
             HOT FUNCTIONS (SELF SAMPLES),\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\",5.0%,1.0%\n\
             \n\
             Function: larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             Callers:\n\
               400, 4.0%, larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
                          -> larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             Stack, 999999, 4100, larp-image-b99f876b74d4a77f.dll!0x{:x} (leaf), larp-image-b99f876b74d4a77f.dll!0x{:x}\n",
            aslr + 0x2000,
            aslr + 0x1000,
            aslr + 0x3000,
            aslr + 0x4000,
            aslr + 0x2000,
            aslr + 0x1000,
            aslr + 0x2000,
            aslr + 0x3000,
            aslr + 0x2000,
        );
        let mut p = ProfileData::default();
        p.set_expected_module_hash(Some("b99f876b74d4a77f"));
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x10000);
        assert_eq!(samples, 2);
        assert!((p.samples[&0x2000] - 10.0).abs() < 1e-9);
        assert!((p.samples[&0x4000] - 5.0).abs() < 1e-9);
        // Edges: uProf (0x1000->0x2000: 85, 0x2000->0x3000: 60) + butterfly (0x1000->0x2000: 400) + dumper (0x2000->0x3000: 1).
        assert_eq!(p.edges_matched, 4);
        assert!((p.edges[&(0x1000, 0x2000)] - 485.0).abs() < 1e-9);
        assert!((p.edges[&(0x2000, 0x3000)] - 61.0).abs() < 1e-9);
    }

    #[test]
    fn parses_host_larp_exe_uprof_and_etw_callgraph_without_foreign_contamination() {
        let host_aslr = 0x7ff7_2000_0000u64;
        let ntdll_aslr = 0x7ff8_9000_0000u64;
        let text = format!(
            "ImageLoad, larp.exe (4242), 0x{ntdll_aslr:x}, 0x00200000, C:\\Windows\\System32\\ntdll.dll\n\
             ImageLoad, larp.exe (4242), 0x{host_aslr:x}, 0x01800000, C:\\ButterCream\\target\\release\\larp.exe\n\
             \"HOT FUNCTIONS\",\n\
             \"larp.exe!0x{:x}\",8.5%,2.0%\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\",25.0%,10.0%\n\
             \"CALL GRAPH (CYCLES_NOT_IN_HALT)\",\n\
             FUNCTION,SELF SAMPLES,INCLUSIVE SAMPLES\n\
             \"larp.exe!0x{:x}\",30,400\n\
             \"  <- larp.exe!0x{:x}\",0,350\n\
             \"  -> larp.exe!0x{:x}\",0,220\n\
             \"  -> ntdll.dll!0x{:x}\",0,999\n\
             HOT FUNCTIONS,\n\
             larp.exe (4242), 120, 1.5, larp.exe!0x{:x}\n\
             Stack, 55555, 100, larp.exe!0x{:x}, larp.exe!0x{:x}, larp-image-b99f876b74d4a77f.dll!0x{:x}\n",
            host_aslr + 0x1010,
            host_aslr + 0x1010,
            host_aslr + 0x1020,
            host_aslr + 0x1010,
            host_aslr + 0x1030,
            ntdll_aslr + 0x2000,
            host_aslr + 0x1030,
            host_aslr + 0x1030,
            host_aslr + 0x1020,
            host_aslr + 0x1010,
        );
        let mut p = ProfileData::default();
        p.set_target_module(Some("C:\\ButterCream\\target\\release\\larp.exe"));
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x20000);
        assert_eq!(
            p.detected_base,
            Some(host_aslr),
            "must detect larp.exe base, not ntdll.dll base"
        );
        assert!(!p.base_inferred);
        assert_eq!(samples, 3);
        assert!((p.samples[&0x1010] - 8.5).abs() < 1e-9);
        assert!((p.samples[&0x1020] - 30.0).abs() < 1e-9);
        assert!((p.samples[&0x1030] - 120.0).abs() < 1e-9);
        assert_eq!(p.edges_matched, 3);
        assert!((p.edges[&(0x1010, 0x1020)] - 350.0).abs() < 1e-9);
        assert!((p.edges[&(0x1020, 0x1030)] - 221.0).abs() < 1e-9);
        assert!(!p.edges.contains_key(&(0x1020, 0x2000)));
    }

    #[test]
    fn parses_paths_with_spaces_i_dcend_trailing_cols_and_bolt_host_xperf() {
        let host_aslr = 0x7ff7_3000_0000u64;
        let ntdll_aslr = 0x7ff8_a000_0000u64;
        let text = format!(
            "I-DCEnd, larp.bolt.exe (77), 0x{ntdll_aslr:x}, 0x00200000, C:\\Windows\\System32\\ntdll.dll, 0, Unchecked\n\
             I-DCEnd, larp.bolt.exe (77), 0x{host_aslr:x}, 0x01800000, C:\\projects\\GTAVI CL\\ButterCream\\target\\release\\larp.bolt.exe, 0, Unchecked\n\
             larp.bolt.exe (77), 88, 1.2, \"C:\\projects\\GTAVI CL\\ButterCream\\target\\release\\larp.bolt.exe!0x{:x} (fn+0x4)\"\n\
             \"C:\\projects\\GTAVI CL\\ButterCream\\target\\release\\larp.bolt.exe!0x{:x}\" -> \"C:\\projects\\GTAVI CL\\ButterCream\\target\\release\\larp.bolt.exe!0x{:x}\", 45\n",
            host_aslr + 0x1010,
            host_aslr + 0x1010,
            host_aslr + 0x1020,
        );
        let mut p = ProfileData::default();
        p.set_target_module(Some("larp.bolt.exe"));
        let samples = p.parse_str(&text, RETAIL_1_0_2_1_IMAGE_BASE_U64, 0x1000, 0x20000);
        assert_eq!(p.detected_base, Some(host_aslr));
        assert!(!p.base_inferred);
        assert_eq!(samples, 1);
        assert!((p.samples[&0x1010] - 88.0).abs() < 1e-9);
        assert_eq!(p.edges_matched, 1);
        assert!((p.edges[&(0x1010, 0x1020)] - 45.0).abs() < 1e-9);
    }
}
