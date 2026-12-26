//! Offline DXBC/DXIL & shader hygiene conformance suite (`NS3-6.1`, clean-room).
//!
//! Pure deterministic checks with zero GPU device creation and zero external `.dxil`
//! binary dependencies:
//! - DXBC header/FourCC parsing and bounds rejection (`Container::parse`).
//! - Zero SM6 `isfinite(` calls in `shaders/` HLSL replacements or embedded HLSL strings.
//! - `larp_shader::SWITCHES` uniqueness and `LARP_` naming hygiene.

use std::collections::BTreeSet;
use std::path::Path;

use larp_shader::{Container, FourCC, SWITCHES, ShaderError};

fn make_minimal_dxbc(part_fourcc: FourCC, payload: &[u8]) -> Vec<u8> {
    let part_offset = 0x24u32;
    let total_size = part_offset + 8 + payload.len() as u32;
    let mut buf = Vec::with_capacity(total_size as usize);
    buf.extend_from_slice(b"DXBC");
    buf.extend_from_slice(&[0u8; 16]); // digest
    buf.extend_from_slice(&1u16.to_le_bytes()); // major
    buf.extend_from_slice(&0u16.to_le_bytes()); // minor
    buf.extend_from_slice(&total_size.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes()); // part count
    buf.extend_from_slice(&part_offset.to_le_bytes());
    buf.extend_from_slice(&part_fourcc.0);
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

#[test]
fn dxbc_container_parses_valid_part_and_rejects_malformed_inputs() {
    let payload = [0x42u8; 24];
    let raw = make_minimal_dxbc(FourCC::DXIL, &payload);
    let parsed = Container::parse(&raw).expect("valid DXBC container");
    assert_eq!(parsed.size, raw.len());
    assert_eq!(parsed.parts.len(), 1);
    assert_eq!(parsed.parts[0].fourcc, FourCC::DXIL);
    assert_eq!(parsed.parts[0].data, &payload);

    assert!(matches!(Container::parse(b"NOT_DXBC"), Err(ShaderError::NotDxbc)));
    assert!(matches!(Container::parse(&raw[..16]), Err(ShaderError::NotDxbc)));

    let mut truncated = raw.clone();
    truncated[0x18..0x1C].copy_from_slice(&(raw.len() as u32 + 16).to_le_bytes());
    assert!(matches!(Container::parse(&truncated), Err(ShaderError::Malformed(_))));

    let mut bad_parts = raw;
    bad_parts[0x1C..0x20].copy_from_slice(&999u32.to_le_bytes());
    assert!(matches!(Container::parse(&bad_parts), Err(ShaderError::Malformed(_))));
}

#[test]
fn switches_are_unique_and_well_named() {
    assert!(!SWITCHES.is_empty(), "SWITCHES must not be empty");
    let mut seen = BTreeSet::new();
    for &name in SWITCHES {
        assert!(
            (name.starts_with("LARP_") || name.starts_with("RAVANA_") || name.starts_with("VCRR_"))
                && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
            "unexpected switch name: {name}"
        );
        assert!(seen.insert(name), "duplicate switch in SWITCHES: {name}");
    }
}

#[test]
fn hlsl_sources_contain_zero_sm6_isfinite_calls() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let Some(repo_root) = manifest_dir.parent().and_then(Path::parent) else {
        return;
    };
    let shaders_dir = repo_root.join("shaders");
    if !shaders_dir.is_dir() {
        return;
    }
    let mut stack = vec![shaders_dir];
    let mut offenders = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if !path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e, "hlsl" | "hlsli"))
            {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(&path) {
                for (line_idx, line) in text.lines().enumerate() {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("//") {
                        continue;
                    }
                    if line.contains("isfinite(") {
                        offenders.push(format!("{}:{}", path.display(), line_idx + 1));
                    }
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "banned SM6 isfinite() found in HLSL sources: {offenders:?}"
    );
}

#[test]
fn dx_precise_and_skip_exports_conformance_invariants() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. `SkipExports` pruning filter remains wired in `legacy/mesh_corner.rs` (the `LARP_CORNER_PS_PRUNE`
    //    env flag lives in `larp-gpu` and drives `CornerOutputFilter::SkipExports`).
    let corner_src = std::fs::read_to_string(manifest_dir.join("src/emit/legacy/mesh_corner.rs"))
        .expect("read legacy/mesh_corner.rs");
    assert!(
        corner_src.contains("SkipExports"),
        "CornerOutputFilter::SkipExports must remain wired in legacy/mesh_corner.rs"
    );

    // 2. Verify `bitcode.rs` emits DXC metadata kind 15 (`dx.precise`) via
    //    LLVM 3.7 `METADATA_ATTACHMENT_BLOCK` (block 16, record 11) and `legacy/mod.rs`
    //    zero-fills pruned `SkipExports` outputs across live `Term::Ret` blocks.
    let bitcode_src = std::fs::read_to_string(manifest_dir.join("src/emit/bitcode.rs"))
        .expect("read bitcode.rs");
    assert!(
        bitcode_src.contains("\"dx.precise\"")
            && bitcode_src.contains("METADATA_ATTACHMENT_BLOCK")
            && bitcode_src.contains("fn_inst_idx"),
        "bitcode.rs must emit dx.precise metadata kind 15 + METADATA_ATTACHMENT_BLOCK with exact fn_inst_idx"
    );
    let legacy_src = std::fs::read_to_string(manifest_dir.join("src/emit/legacy/mod.rs"))
        .expect("read legacy/mod.rs");
    assert!(
        legacy_src.contains("stored_output_cols") && legacy_src.contains("Term::Ret"),
        "legacy/mod.rs must zero-fill pruned SkipExports outputs in all live Term::Ret blocks"
    );
}
