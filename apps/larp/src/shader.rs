//! Survey shader containers: bitcode, console additions and native code.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use larp_game::sgd5;
use larp_shader::gfx10::{self, Instruction};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, ShaderError, native_programs};

/// Files above this size are skipped (read whole into memory for now).
pub(crate) const MAX_FILE: u64 = 2 << 30;

/// A shader container in a file: as is, or packed in an SGD5 record.
pub(crate) enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    /// The container bytes; `None` if a packed record is corrupt.
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    // Exactly the bytes the parser checked: what follows a container is not
    // part of it (nor of its hash).
    let raw = memchr::memmem::find_iter(data, b"DXBC").filter_map(|offset| {
        let size = Container::parse(&data[offset..]).ok()?.size;
        Some(Source::Raw {
            offset,
            data: &data[offset..offset + size],
        })
    });
    out.extend(raw);
    out
}

#[derive(Default)]
struct Totals {
    containers: usize,
    with_dxil_part: usize,
    with_bitcode: usize,
    standard_layout: usize,
    xdat: usize,
    xbop: usize,
    kinds: BTreeMap<String, usize>,
    with_native: usize,
    native_stages: BTreeMap<HwStage, usize>,
    native_errors: BTreeMap<String, usize>,
    decoded: usize,
    instructions: usize,
    unnamed: BTreeMap<String, usize>,
    decode_errors: BTreeMap<&'static str, usize>,
    files_with_shaders: usize,
}

pub fn run(paths: Vec<PathBuf>, verbose: bool, disasm: bool) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let mut t = Totals::default();
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            if entry.metadata().map(|m| m.len()).unwrap_or(0) > MAX_FILE {
                eprintln!("skipping large file {}", path.display());
                continue;
            }
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let mut found_here = 0;
            for source in sources(&data) {
                let Some(bytes) = source.bytes() else {
                    eprintln!("corrupt record {}{}", path.display(), source.label());
                    continue;
                };
                let Ok(container) = Container::parse(&bytes) else {
                    continue;
                };
                found_here += 1;
                t.containers += 1;
                let dxil = container.part(FourCC::DXIL);
                t.with_dxil_part += usize::from(dxil.is_some());
                let program = dxil.and_then(|p| DxilProgram::parse(p.data).ok());
                let mut listing = Vec::new();
                // Independent of the bitcode: titles may strip it.
                let native = match dxil.map(|p| native_programs(p.data)) {
                    Some(Ok(programs)) if !programs.is_empty() => {
                        t.with_native += 1;
                        let mut list = Vec::new();
                        for n in &programs {
                            *t.native_stages.entry(n.stage).or_default() += 1;
                            list.push(format!("{:?} {} B", n.stage, n.code.len()));
                            match gfx10::decode(&n.code) {
                                Ok(insts) => {
                                    t.decoded += 1;
                                    t.instructions += insts.len();
                                    for i in insts.iter().filter(|i| i.name().is_none()) {
                                        let key = format!("{:?} {:#x}", i.encoding, i.opcode);
                                        *t.unnamed.entry(key).or_default() += 1;
                                    }
                                    if disasm {
                                        // What a rule that replaces code is keyed by.
                                        listing.push(format!(
                                            "    code {} B, FNV-1a {:#018x}",
                                            n.code.len(),
                                            larp_shader::emit::code_key(&n.code)
                                        ));
                                        listing
                                            .extend(n.layout.iter().map(|p| format!("    {p:?}")));
                                        listing.extend(n.used.iter().map(|u| format!("    {u:?}")));
                                        listing.extend(
                                            insts.iter().map(|i| format_instruction(i, n.wave64)),
                                        );
                                    }
                                }
                                Err(e) => {
                                    let reason = match e {
                                        ShaderError::Isa { reason, .. } => reason,
                                        _ => "other",
                                    };
                                    *t.decode_errors.entry(reason).or_default() += 1;
                                    list.push(format!("({e})"));
                                }
                            }
                        }
                        format!(", native {}", list.join(" "))
                    }
                    Some(Err(e)) => {
                        *t.native_errors.entry(e.to_string()).or_default() += 1;
                        format!(", native: {e}")
                    }
                    _ => String::new(),
                };
                let line = match &program {
                    Some(p) => {
                        t.with_bitcode += 1;
                        let x = p.xbox_extras();
                        t.standard_layout += usize::from(p.is_standard_layout());
                        t.xdat += usize::from(x.xdat);
                        t.xbop += usize::from(x.xbop);
                        *t.kinds.entry(format!("{:?}", p.kind)).or_default() += 1;
                        format!(
                            "{:?} sm{}.{} bitcode {} B, xdat {}, xbop {}",
                            p.kind,
                            p.shader_model.0,
                            p.shader_model.1,
                            p.bitcode.len(),
                            x.xdat,
                            x.xbop
                        )
                    }
                    None => "no parsable DXIL program".to_owned(),
                } + &native;
                if verbose {
                    println!("{}{}: {line}", path.display(), source.label());
                    for l in &listing {
                        println!("{l}");
                    }
                }
            }
            t.files_with_shaders += usize::from(found_here > 0);
        }
    }
    println!(
        "containers found       {} (in {} files)",
        t.containers, t.files_with_shaders
    );
    println!("  with DXIL part       {}", t.with_dxil_part);
    println!("  with LLVM bitcode    {}", t.with_bitcode);
    println!("  PC-standard layout   {}", t.standard_layout);
    println!("  XDAT prefix          {}", t.xdat);
    println!("  xbop trailer         {}", t.xbop);
    for (k, n) in &t.kinds {
        println!("  {k:<20} {n}");
    }
    println!("  with native code     {}", t.with_native);
    for (stage, n) in &t.native_stages {
        println!("    {:<18} {n}", format!("{stage:?}"));
    }
    for (e, n) in &t.native_errors {
        println!("  native unreadable    {n}: {e}");
    }
    if t.with_native > 0 {
        println!(
            "  decoded programs     {} ({} instructions)",
            t.decoded, t.instructions
        );
        for (e, n) in &t.decode_errors {
            println!("  decode failed        {n}: {e}");
        }
        let mut unnamed: Vec<_> = t.unnamed.iter().collect();
        unnamed.sort_by_key(|&(_, n)| std::cmp::Reverse(*n));
        for (op, n) in unnamed.iter().take(10) {
            println!("  opcode not in table  {op} x{n}");
        }
    }
    if t.containers == 0 {
        println!("(none found: shaders may sit in compressed or encrypted archives)");
    }
    Ok(())
}

fn format_instruction(i: &Instruction, wave64: bool) -> String {
    let words: Vec<_> = i.words.iter().map(|w| format!("{w:08X}")).collect();
    let text = match i.name() {
        Some(_) => i.text(wave64),
        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
    };
    format!("    {:06x}: {:<44} {text}", i.offset, words.join(" "))
}

/// Schema version for `larp shader-abi` output (`PEG-25`).
pub const SHADER_ABI_SCHEMA: u32 = 1;

/// Deterministic shader-cache ABI digest snapshot (zero GPU / zero title I/O).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderAbi {
    pub schema: u32,
    pub build_id: String,
    pub translator_sources: String,
    pub core_sources: usize,
    pub scoped_patches: usize,
    pub rules_tables_digest: String,
    pub pipeline_sources: String,
    pub pipeline_lock_digest: String,
    pub format_version: u32,
    pub scoped_digest: String,
    pub switches_digest: String,
    pub switch_count: usize,
    pub switch_overrides: usize,
    pub shader_opt: u32,
    pub replace_mode: String,
    pub replace_digest: String,
    pub abi_digest: String,
}

fn feed_part(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Computes the deterministic shader-cache ABI digest from explicit inputs.
#[allow(clippy::too_many_arguments)]
pub fn compute_abi(
    build_id: &str,
    translator_sources: &str,
    scoped_digests: &[(&str, [u8; 32])],
    switches: &[&str],
    shader_opt: u32,
    env_vars: &[(String, Vec<u8>)],
    replace_mode: &str,
    replace_entries: &[(String, u64)],
) -> ShaderAbi {
    compute_abi_full(
        build_id,
        translator_sources,
        larp_shader::CORE_SOURCE_FILES,
        larp_shader::PATCH_SCOPED_FILES.len(),
        larp_shader::RULES_TABLES_DIGEST,
        larp_hle::pipeline_sources_digest(),
        larp_hle::pipeline_lock_digest(),
        larp_hle::shader_cache_format_version(),
        scoped_digests,
        switches,
        shader_opt,
        env_vars,
        replace_mode,
        replace_entries,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_abi_full(
    build_id: &str,
    translator_sources: &str,
    core_sources: usize,
    scoped_patches: usize,
    rules_tables_digest: &str,
    pipeline_sources: &str,
    pipeline_lock_digest: &str,
    format_version: u32,
    scoped_digests: &[(&str, [u8; 32])],
    switches: &[&str],
    shader_opt: u32,
    env_vars: &[(String, Vec<u8>)],
    replace_mode: &str,
    replace_entries: &[(String, u64)],
) -> ShaderAbi {
    let mut scoped_hasher = blake3::Hasher::new();
    feed_part(&mut scoped_hasher, b"larp-shader-abi-scoped\0");
    let mut sorted_scoped: Vec<(&str, [u8; 32])> = scoped_digests.to_vec();
    sorted_scoped.sort_by_key(|(name, _)| *name);
    for (name, digest) in &sorted_scoped {
        feed_part(&mut scoped_hasher, name.as_bytes());
        feed_part(&mut scoped_hasher, digest);
    }
    let scoped_digest = scoped_hasher.finalize().to_hex().to_string();

    // Hash only set, non-empty switches (matching `shader_cache::host_profile_hash`
    // and `pipeline::manifest::translation_settings_for`) so registering a new
    // default-OFF switch does not alter `switches_digest` or `abi_digest`.
    let mut active_switches: Vec<(&str, &[u8])> = switches
        .iter()
        .copied()
        .filter(|&name| name != "LARP_HOST_NATIVE16")
        .filter_map(|name| {
            env_vars
                .iter()
                .rev()
                .find(|(k, _)| k == name)
                .filter(|(_, val)| !val.is_empty())
                .map(|(_, val)| (name, val.as_slice()))
        })
        .collect();
    active_switches.sort_by_key(|(name, _)| *name);
    let mut switches_hasher = blake3::Hasher::new();
    feed_part(&mut switches_hasher, b"larp-shader-abi-active-switches-v1\0");
    let switch_overrides = active_switches.len();
    switches_hasher.update(&(switch_overrides as u64).to_le_bytes());
    for (name, val) in active_switches {
        feed_part(&mut switches_hasher, name.as_bytes());
        feed_part(&mut switches_hasher, val);
    }
    let switches_digest = switches_hasher.finalize().to_hex().to_string();

    let replace_digest = compute_replace_digest(replace_mode, replace_entries);

    let mut abi_hasher = blake3::Hasher::new();
    feed_part(&mut abi_hasher, b"larp-shader-abi-v1\0");
    abi_hasher.update(&SHADER_ABI_SCHEMA.to_le_bytes());
    abi_hasher.update(&format_version.to_le_bytes());
    feed_part(&mut abi_hasher, build_id.as_bytes());
    feed_part(&mut abi_hasher, translator_sources.as_bytes());
    feed_part(&mut abi_hasher, scoped_digest.as_bytes());
    feed_part(&mut abi_hasher, switches_digest.as_bytes());
    abi_hasher.update(&shader_opt.to_le_bytes());
    feed_part(&mut abi_hasher, replace_digest.as_bytes());
    let abi_digest = abi_hasher.finalize().to_hex().to_string();

    ShaderAbi {
        schema: SHADER_ABI_SCHEMA,
        build_id: build_id.to_owned(),
        translator_sources: translator_sources.to_owned(),
        core_sources,
        scoped_patches,
        rules_tables_digest: rules_tables_digest.to_owned(),
        pipeline_sources: pipeline_sources.to_owned(),
        pipeline_lock_digest: pipeline_lock_digest.to_owned(),
        format_version,
        scoped_digest,
        switches_digest,
        switch_count: switches.len(),
        switch_overrides,
        shader_opt,
        replace_mode: replace_mode.to_owned(),
        replace_digest,
        abi_digest,
    }
}

fn compute_replace_digest(replace_mode: &str, replace_entries: &[(String, u64)]) -> String {
    let mut replace_hasher = blake3::Hasher::new();
    feed_part(&mut replace_hasher, b"larp-shader-abi-replace\0");
    feed_part(&mut replace_hasher, replace_mode.as_bytes());
    replace_hasher.update(&(replace_entries.len() as u64).to_le_bytes());
    for (name, len) in replace_entries {
        feed_part(&mut replace_hasher, name.as_bytes());
        replace_hasher.update(&len.to_le_bytes());
    }
    replace_hasher.finalize().to_hex().to_string()
}

/// Returns `(replace_mode, replace_digest_hex)` for the active `shader-replace` directory.
pub(crate) fn replace_digest() -> (&'static str, String) {
    let (mode, entries) = collect_replace_metadata();
    (mode, compute_replace_digest(mode, &entries))
}

fn collect_replace_metadata() -> (&'static str, Vec<(String, u64)>) {
    if let Some(raw) = std::env::var_os("LARP_SHADER_REPLACE") {
        let trimmed = raw.to_string_lossy();
        let trimmed = trimmed.trim();
        if matches!(trimmed, "0" | "off" | "none") {
            return ("off", Vec::new());
        }
        return scan_replace_dir(std::path::Path::new(trimmed));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        for candidate in [parent.join("shader-replace"), parent.join("..\\..\\shader-replace")] {
            if candidate.is_dir() {
                return scan_replace_dir(&candidate);
            }
        }
    }
    ("none", Vec::new())
}

fn scan_replace_dir(dir: &std::path::Path) -> (&'static str, Vec<(String, u64)>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return ("none", Vec::new());
    };
    let mut entries = Vec::new();
    for entry in read.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.eq_ignore_ascii_case("README.md") {
            continue;
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        entries.push((name, len));
    }
    entries.sort();
    ("folder", entries)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl ShaderAbi {
    pub fn format_kv(&self) -> String {
        format!(
            "schema={}\nformat_version={}\nbuild_id={}\ntranslator_sources={}\ncore_sources={}\nscoped_patches={}\nrules_tables_digest={}\npipeline_sources={}\npipeline_lock_digest={}\nscoped_digest={}\nswitches_digest={}\nswitch_count={}\nswitch_overrides={}\nshader_opt={:#010x}\nreplace_mode={}\nreplace_digest={}\nabi_digest={}",
            self.schema,
            self.format_version,
            self.build_id,
            self.translator_sources,
            self.core_sources,
            self.scoped_patches,
            self.rules_tables_digest,
            self.pipeline_sources,
            self.pipeline_lock_digest,
            self.scoped_digest,
            self.switches_digest,
            self.switch_count,
            self.switch_overrides,
            self.shader_opt,
            self.replace_mode,
            self.replace_digest,
            self.abi_digest,
        )
    }

    pub fn format_json(&self) -> String {
        format!(
            "{{\"schema\":{},\"format_version\":{},\"build_id\":\"{}\",\"translator_sources\":\"{}\",\"core_sources\":{},\"scoped_patches\":{},\"rules_tables_digest\":\"{}\",\"pipeline_sources\":\"{}\",\"pipeline_lock_digest\":\"{}\",\"scoped_digest\":\"{}\",\"switches_digest\":\"{}\",\"switch_count\":{},\"switch_overrides\":{},\"shader_opt\":\"{:#010x}\",\"replace_mode\":\"{}\",\"replace_digest\":\"{}\",\"abi_digest\":\"{}\"}}",
            self.schema,
            self.format_version,
            json_escape(&self.build_id),
            json_escape(&self.translator_sources),
            self.core_sources,
            self.scoped_patches,
            json_escape(&self.rules_tables_digest),
            json_escape(&self.pipeline_sources),
            json_escape(&self.pipeline_lock_digest),
            json_escape(&self.scoped_digest),
            json_escape(&self.switches_digest),
            self.switch_count,
            self.switch_overrides,
            self.shader_opt,
            json_escape(&self.replace_mode),
            json_escape(&self.replace_digest),
            json_escape(&self.abi_digest),
        )
    }
}

/// Prints the current binary's deterministic shader-cache ABI digest and exits
/// cleanly without touching D3D12, the title executable, or game caches.
pub fn print_abi(json: bool) -> Result<()> {
    let mut env_vars: Vec<(String, Vec<u8>)> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().to_ascii_uppercase(), v.as_encoded_bytes().to_vec()))
        .collect();
    env_vars.sort();
    let (replace_mode, replace_entries) = collect_replace_metadata();
    let abi = compute_abi(
        env!("BC_BUILD_ID"),
        larp_shader::SOURCES,
        larp_shader::SCOPED_DIGESTS,
        larp_shader::SWITCHES,
        larp_shader::emit::shader_opt(),
        &env_vars,
        replace_mode,
        &replace_entries,
    );
    if json {
        println!("{}", abi.format_json());
    } else {
        println!("{}", abi.format_kv());
    }
    Ok(())
}

#[cfg(test)]
mod abi_tests {
    use super::*;

    fn is_hex64(s: &str) -> bool {
        s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    #[test]
    fn shader_abi_digest_is_deterministic_non_empty_hex_and_sensitive() {
        let scoped = [("emit/sites.rs", [0x11u8; 32]), ("emit/join.rs", [0x22u8; 32])];
        let scoped_rev = [("emit/join.rs", [0x22u8; 32]), ("emit/sites.rs", [0x11u8; 32])];
        let a = compute_abi("build-1", "abcd", &scoped, larp_shader::SWITCHES, 0x1fff, &[], "none", &[]);
        let b = compute_abi("build-1", "abcd", &scoped_rev, larp_shader::SWITCHES, 0x1fff, &[], "none", &[]);
        assert_eq!(a, b, "digest must be deterministic regardless of scoped slice ordering");
        assert!(is_hex64(&a.abi_digest));
        assert!(is_hex64(&a.scoped_digest));
        assert!(is_hex64(&a.switches_digest));
        assert!(is_hex64(&a.replace_digest));
        assert!(is_hex64(&a.pipeline_sources));
        assert!(is_hex64(&a.pipeline_lock_digest));
        assert!(is_hex64(&a.rules_tables_digest));
        assert_eq!(a.switch_overrides, 0);

        // Adding an unset switch name must not change switches_digest or abi_digest.
        let with_extra_unset = compute_abi(
            "build-1",
            "abcd",
            &scoped,
            &["LARP_SHADER_OPT", "LARP_HYPOTHETICAL_DEFAULT_OFF"],
            0x1fff,
            &[],
            "none",
            &[],
        );
        let without_extra = compute_abi(
            "build-1",
            "abcd",
            &scoped,
            &["LARP_SHADER_OPT"],
            0x1fff,
            &[],
            "none",
            &[],
        );
        assert_eq!(without_extra.switches_digest, with_extra_unset.switches_digest);
        assert_eq!(without_extra.abi_digest, with_extra_unset.abi_digest);

        let override_var = [(String::from("LARP_SHADER_OPT"), b"1".to_vec())];
        let c = compute_abi("build-1", "abcd", &scoped, larp_shader::SWITCHES, 0x1fff, &override_var, "none", &[]);
        assert_ne!(a.abi_digest, c.abi_digest);
        assert_eq!(c.switch_overrides, 1);

        let rep = [(String::from("deadbeef00112233.compute.dxil"), 4096u64)];
        let d = compute_abi("build-1", "abcd", &scoped, larp_shader::SWITCHES, 0x1fff, &[], "folder", &rep);
        assert_ne!(a.abi_digest, d.abi_digest);
        assert_ne!(a.replace_digest, d.replace_digest);

        let kv = a.format_kv();
        assert!(kv.contains(&format!("abi_digest={}", a.abi_digest)));
        assert!(kv.contains(&format!("core_sources={}", larp_shader::CORE_SOURCE_FILES)));
        assert!(kv.contains(&format!("scoped_patches={}", larp_shader::PATCH_SCOPED_FILES.len())));
        let js = a.format_json();
        assert!(js.starts_with('{') && js.ends_with('}'));
        assert!(js.contains(&format!("\"abi_digest\":\"{}\"", a.abi_digest)));
        assert!(js.contains(&format!("\"core_sources\":{}", larp_shader::CORE_SOURCE_FILES)));
        assert!(js.contains(&format!("\"scoped_patches\":{}", larp_shader::PATCH_SCOPED_FILES.len())));
    }
}
