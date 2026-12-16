//! Pinned-RVA collector so `larp-bolt` NEVER moves any function patched,
//! hooked, detoured, cloned, or byte-verified by ButterCreme at load time.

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
/// - Any function containing a hex literal RVA/VA referenced in ButterCreme's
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

    // 2. Any `.reloc` entry inside `.text`.
    for rva in collect_text_relocs(pe, info, text_rva, text_end) {
        pinned_rvas.insert(rva);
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

    // 5. Automatic source-tree hex-literal scan across ButterCreme hook/game/recomp crates.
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
    let mut out = HashSet::new();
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
                        out.insert(trva);
                    }
                }
            }
        }
        at += blk;
    }
    out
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
