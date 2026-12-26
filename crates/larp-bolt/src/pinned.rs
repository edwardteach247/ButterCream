//! Pinned-RVA collector so `larp-bolt` NEVER moves any function patched,
//! hooked, detoured, cloned, or byte-verified by ButterCream at load time.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use larp_pe::{ImageInfo, layout};
use walkdir::WalkDir;

use crate::pdata::{RuntimeFunction, find_function};

/// Collects the set of `.pdata` function indices that MUST stay in place at
/// their original `.text` RVAs:
/// - Entry point, all exports, and all TLS callbacks.
/// - Any function containing a PE base relocation inside `.text`.
/// - Any function containing `rage_opt`'s dynamic `±0x4000000` `lock cmpxchg` pattern.
/// - Any function containing a hex literal RVA/VA referenced in ButterCream's
///   Rust hook/recomp/loader/game crates (when `src_root` is provided).
/// - Any explicit RVAs from `extra_pinned`.
pub fn collect_pinned_functions(
    pe: &[u8],
    info: &ImageInfo,
    funcs: &[RuntimeFunction],
    text_rva: u32,
    text_len: u32,
    src_root: Option<&Path>,
    extra_pinned: &[u32],
) -> Result<HashSet<usize>> {
    let text_end = text_rva.saturating_add(text_len);
    let mut pinned_rvas: HashSet<u32> = HashSet::new();

    // 1. Entry point, exports, TLS callbacks.
    if info.entry_rva >= text_rva && info.entry_rva < text_end {
        pinned_rvas.insert(info.entry_rva);
    }
    for exp in &info.exports {
        if let Some(rva) = exp.rva
            && rva >= text_rva
            && rva < text_end
        {
            pinned_rvas.insert(rva);
        }
    }
    if let Some(tls) = &info.tls {
        for &rva in &tls.callback_rvas {
            if rva >= text_rva && rva < text_end {
                pinned_rvas.insert(rva);
            }
        }
    }

    // 2. Any `.reloc` entry inside `.text`, plus any non-`.text` `DIR64` slot
    // targeting a mid-function RVA (jump-table case / resume label).
    for rva in collect_text_relocs(pe, info, text_rva, text_end) {
        pinned_rvas.insert(rva);
    }
    for slot in collect_dir64_text_slots(pe, info, text_rva, text_end) {
        if let Some(idx) = find_function(funcs, slot.target_rva)
            && funcs[idx].begin_rva != slot.target_rva
        {
            pinned_rvas.insert(funcs[idx].begin_rva);
        }
    }

    // 3. `rage_opt` dynamic `±0x4000000` `lock cmpxchg` sites inside `.text`.
    if let Some(text_off) = info.rva_to_file_offset(text_rva).map(|o| o as usize) {
        let len = (text_len as usize).min(pe.len().saturating_sub(text_off));
        let code = &pe[text_off..text_off + len];
        for pat in [[0x00, 0x00, 0x00, 0x04u8], [0x00, 0x00, 0x00, 0xFCu8]] {
            let mut pos = 0usize;
            while pos + 20 <= code.len() {
                if let Some(rel) = memchr::memmem::find(&code[pos..], &pat) {
                    let p = pos + rel;
                    let win = &code[p + 4..(p + 20).min(code.len())];
                    if win.contains(&0xF0) && memchr::memmem::find(win, &[0x0F, 0xB1]).is_some() {
                        pinned_rvas.insert(text_rva + p as u32);
                    }
                    pos = p + 1;
                } else {
                    break;
                }
            }
        }
    }

    // 4. Explicit extra RVAs.
    for &rva in extra_pinned {
        if rva >= text_rva && rva < text_end {
            pinned_rvas.insert(rva);
        }
    }

    // 4b. Built-in `larp-titledb` retail `1.0.2.1` symbols (always pinned when optimizing
    // retail `1.0.2.1`, even if `--scan-src` is omitted; skipped for host `larp.exe` and
    // synthetic PEs whose BLAKE3 digest does not match retail `1.0.2.1`).
    let pe_hash = blake3::hash(pe).to_hex();
    let titledb = larp_titledb::TitleDb::retail_1_0_2_1();
    if titledb.build().matches_hex(&pe_hash) {
        for entry in titledb.entries() {
            if entry.rva >= text_rva && entry.rva < text_end {
                pinned_rvas.insert(entry.rva);
            }
        }
    }

    // 5. Automatic source-tree hex-literal scan across ButterCream hook/game/recomp crates.
    if let Some(root) = src_root {
        scan_source_pinned_rvas(root, info.image_base, text_rva, text_end, &mut pinned_rvas)?;
    }

    let mut pinned_funcs = HashSet::with_capacity(pinned_rvas.len());
    for rva in pinned_rvas {
        if let Some(idx) = find_function(funcs, rva) {
            pinned_funcs.insert(idx);
        }
    }
    Ok(pinned_funcs)
}

/// One `IMAGE_REL_BASED_DIR64` relocation slot outside `.text` whose value
/// points into `.text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dir64Slot {
    pub slot_rva: u32,
    pub target_rva: u32,
    pub in_rdata: bool,
}

/// Collects every non-`.text` `IMAGE_REL_BASED_DIR64` relocation slot pointing
/// into `[text_rva, text_end)`, sorted by `slot_rva`.
pub fn collect_dir64_text_slots(
    pe: &[u8],
    info: &ImageInfo,
    text_rva: u32,
    text_end: u32,
) -> Vec<Dir64Slot> {
    let mut out = Vec::new();
    let Some(dir_off) = layout::data_directory_offset(pe, layout::dir::BASERELOC) else {
        return out;
    };
    let (Some(rva), Some(size)) = (layout::read_u32(pe, dir_off), layout::read_u32(pe, dir_off + 4))
    else {
        return out;
    };
    let Some(start) = info.rva_to_file_offset(rva).filter(|_| size != 0) else {
        return out;
    };
    let rdata_range = info
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".rdata"))
        .map(|s| (s.rva, s.rva.saturating_add(s.virtual_size.min(s.file_size))));

    let (mut at, end) = (start as usize, (start as usize + size as usize).min(pe.len()));
    while at + 8 <= end {
        let (Some(page), Some(blk)) = (layout::read_u32(pe, at), layout::read_u32(pe, at + 4))
        else {
            break;
        };
        let blk = blk as usize;
        if blk < 8 || at + blk > end {
            break;
        }
        for e_off in (at + 8..at + blk).step_by(2) {
            let e = u16::from_le_bytes([pe[e_off], pe[e_off + 1]]);
            if (e >> 12) == 10 {
                // IMAGE_REL_BASED_DIR64
                let slot_rva = page.saturating_add(u32::from(e & 0x0FFF));
                if slot_rva >= text_rva && slot_rva < text_end {
                    continue;
                }
                if let Some(fo) = info.rva_to_file_offset(slot_rva).map(|o| o as usize)
                    && fo + 8 <= pe.len()
                {
                    let ptr_va = u64::from_le_bytes(pe[fo..fo + 8].try_into().unwrap());
                    if let Some(trva) = ptr_va
                        .checked_sub(info.image_base)
                        .and_then(|v| u32::try_from(v).ok())
                        && trva >= text_rva
                        && trva < text_end
                    {
                        let in_rdata = rdata_range
                            .is_some_and(|(rs, re)| slot_rva >= rs && slot_rva.saturating_add(8) <= re);
                        out.push(Dir64Slot {
                            slot_rva,
                            target_rva: trva,
                            in_rdata,
                        });
                    }
                }
            }
        }
        at += blk;
    }
    out.sort_unstable_by_key(|s| s.slot_rva);
    out
}

/// Conservatively identifies `.rdata` `DIR64` slots belonging to switch jump tables.
///
/// Groups contiguous 8-byte `.rdata` `DIR64` runs and marks an entire run as a
/// jump table whenever any slot in the run:
/// - is referenced by a `RIP`-relative load/LEA inside a function containing an
///   indirect branch (`hint_rvas`), or
/// - points strictly inside a `.pdata` function (`begin_rva < target_rva < end_rva`).
pub fn collect_jump_table_slots(
    slots: &[Dir64Slot],
    funcs: &[RuntimeFunction],
    hint_rvas: &HashSet<u32>,
) -> HashSet<u32> {
    let mut jt = HashSet::new();
    let rdata: Vec<Dir64Slot> = slots.iter().copied().filter(|s| s.in_rdata).collect();
    let mut i = 0usize;
    while i < rdata.len() {
        let start = i;
        i += 1;
        while i < rdata.len() && rdata[i].slot_rva == rdata[i - 1].slot_rva.saturating_add(8) {
            i += 1;
        }
        let run = &rdata[start..i];
        let is_jt = run.iter().any(|s| {
            hint_rvas.contains(&s.slot_rva)
                || find_function(funcs, s.target_rva).is_some_and(|fi| funcs[fi].begin_rva != s.target_rva)
        });
        if is_jt {
            for s in run {
                jt.insert(s.slot_rva);
            }
        }
    }
    jt
}

/// Collects `.rdata` RVAs referenced literally in ButterCream's Rust source tree
/// so vtable/pointer slots inspected or patched by hooks are never rewritten.
pub fn collect_pinned_rdata_slots(
    info: &ImageInfo,
    src_root: Option<&Path>,
) -> Result<HashSet<u32>> {
    let mut out = HashSet::new();
    let Some(root) = src_root else {
        return Ok(out);
    };
    let Some(rdata) = info.sections.iter().find(|s| s.name.eq_ignore_ascii_case(".rdata")) else {
        return Ok(out);
    };
    let start = rdata.rva;
    let end = rdata.rva.saturating_add(rdata.virtual_size.min(rdata.file_size));
    scan_source_pinned_rvas(root, info.image_base, start, end, &mut out)?;
    Ok(out)
}

/// Collects every `.text` RVA referenced by an `IMAGE_REL_BASED_DIR64` base
/// relocation in non-`.text` sections (`.rdata` vtables, function-pointer
/// tables, global callbacks). Small functions called primarily via vtables
/// incur an extra `E9` stub hop if moved without rewriting vtables.
pub fn collect_indirect_text_targets(
    pe: &[u8],
    info: &ImageInfo,
    text_rva: u32,
    text_end: u32,
) -> HashSet<u32> {
    collect_dir64_text_slots(pe, info, text_rva, text_end)
        .into_iter()
        .map(|s| s.target_rva)
        .collect()
}

fn collect_text_relocs(pe: &[u8], info: &ImageInfo, text_rva: u32, text_end: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let Some(dir_off) = layout::data_directory_offset(pe, layout::dir::BASERELOC) else {
        return out;
    };
    let (Some(rva), Some(size)) = (layout::read_u32(pe, dir_off), layout::read_u32(pe, dir_off + 4))
    else {
        return out;
    };
    let Some(start) = info.rva_to_file_offset(rva).filter(|_| size != 0) else {
        return out;
    };
    let (mut at, end) = (start as usize, (start as usize + size as usize).min(pe.len()));
    while at + 8 <= end {
        let (Some(page), Some(blk)) = (layout::read_u32(pe, at), layout::read_u32(pe, at + 4))
        else {
            break;
        };
        let blk = blk as usize;
        if blk < 8 || at + blk > end {
            break;
        }
        for e_off in (at + 8..at + blk).step_by(2) {
            let e = u16::from_le_bytes([pe[e_off], pe[e_off + 1]]);
            if (e >> 12) != 0 {
                let target = page.saturating_add(u32::from(e & 0x0FFF));
                if target >= text_rva && target < text_end {
                    out.push(target);
                }
            }
        }
        at += blk;
    }
    out
}

fn scan_source_pinned_rvas(
    root: &Path,
    image_base: u64,
    text_rva: u32,
    text_end: u32,
    out: &mut HashSet<u32>,
) -> Result<()> {
    let subdirs = [
        "apps/larp/src",
        "crates/larp-game/src",
        "crates/larp-recomp/src",
        "crates/larp-loader/src",
        "crates/larp-hle/src",
        "crates/larp-titledb/src",
        "crates/larp-native/src",
    ];
    for rel in subdirs {
        let dir = root.join(rel);
        if !dir.is_dir() {
            continue;
        }
        for entry in WalkDir::new(&dir).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.path().extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(entry.path())
                .with_context(|| format!("scanning {}", entry.path().display()))?;
            extract_hex_rvas(&text, image_base, text_rva, text_end, out);
        }
    }
    Ok(())
}

/// Extracts every `0x...` hex integer literal (ignoring `_` separators) from Rust
/// source and records it if it falls inside `.text` (as RVA or preferred-base VA).
/// Deliberately skips tiny constants (`< 0x2000`) unless they are exact 4+ digit
/// hex literals in `[text_rva, text_end)`, avoiding noise like `0x1000` page sizes.
fn extract_hex_rvas(
    text: &str,
    image_base: u64,
    text_rva: u32,
    text_end: u32,
    out: &mut HashSet<u32>,
) {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if bytes[i] == b'0' && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
            if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
                i += 2;
                continue;
            }
            let mut j = i + 2;
            let mut val: u64 = 0;
            let mut digits = 0usize;
            let mut overflow = false;
            while j < bytes.len() {
                let b = bytes[j];
                if b == b'_' {
                    j += 1;
                    continue;
                }
                let d = match b {
                    b'0'..=b'9' => u64::from(b - b'0'),
                    b'a'..=b'f' => u64::from(b - b'a' + 10),
                    b'A'..=b'F' => u64::from(b - b'A' + 10),
                    _ => break,
                };
                if digits < 16 {
                    val = (val << 4) | d;
                } else {
                    overflow = true;
                }
                digits += 1;
                j += 1;
            }
            if !overflow && digits >= 4 {
                let rva_opt = if val >= image_base {
                    val.checked_sub(image_base).and_then(|v| u32::try_from(v).ok())
                } else if val >= 0x3000 {
                    u32::try_from(val).ok()
                } else {
                    None
                };
                if let Some(rva) = rva_opt
                    && rva >= text_rva
                    && rva < text_end
                {
                    out.insert(rva);
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_titledb::rvadb::RETAIL_1_0_2_1_IMAGE_BASE_U64;

    #[test]
    fn scan_source_pinned_rvas_covers_titledb_and_native_crates() {
        let root = std::env::temp_dir().join(format!("larp-bolt-pinned-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tdb_dir = root.join("crates").join("larp-titledb").join("src").join("rvadb");
        let nat_dir = root.join("crates").join("larp-native").join("src");
        std::fs::create_dir_all(&tdb_dir).unwrap();
        std::fs::create_dir_all(&nat_dir).unwrap();
        std::fs::write(
            tdb_dir.join("apps.rs"),
            "pub const HOOK_A: usize = 0x04DA_4240;\npub const HOOK_B: u32 = 0x0326_1FD0;\n",
        )
        .unwrap();
        std::fs::write(
            nat_dir.join("native_input.rs"),
            "const NATIVE_HOOK_RVA: usize = 0x0125_8AD0;\n",
        )
        .unwrap();

        let mut out = HashSet::new();
        scan_source_pinned_rvas(
            &root,
            RETAIL_1_0_2_1_IMAGE_BASE_U64,
            0x1000,
            0x05F4_0966,
            &mut out,
        )
        .expect("scan_source_pinned_rvas");
        let _ = std::fs::remove_dir_all(&root);

        assert!(out.contains(&0x04DA_4240), "must pin RVAs migrated into crates/larp-titledb/src");
        assert!(out.contains(&0x0326_1FD0), "must pin p78 RVA in crates/larp-titledb/src");
        assert!(out.contains(&0x0125_8AD0), "must pin RVAs inside crates/larp-native/src");
    }
}
