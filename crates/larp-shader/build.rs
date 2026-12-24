//! `LARP_SHADER_SOURCES`: the digest of the translator's sources as the
//! shader cache keys on them (`src_hash.rs`, `larp_shader::SOURCES`): the
//! core sources `larp_shader::sources()` names, each without comments, doc
//! comments and `#[cfg(test)]` items (KittyGasm). The list is read from that
//! function in `src/lib.rs`, so the two cannot drift apart. With no
//! `rerun-if-changed` line this runs again whenever a file of the package
//! changes.

#[path = "src_hash.rs"]
mod src_hash;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Scoped source files whose token-normalized digests are published in
/// [`SCOPED_DIGESTS`] and fed only for the shaders they govern (so edits to
/// HDR join do not invalidate SDR shader cache entries; `57-larp-more-better` `W9D+-6`).
const SCOPED_SOURCES: &[&str] = &[
    "emit/hdr_join.rs",
    "emit/join.rs",
    "emit/alike.rs",
    "emit/bitcode/mesh_fold.rs",
    "emit/bitcode/opt/certain_loads.rs",
    "emit/bitcode/opt/hot4k.rs",
    "emit/bitcode/opt/mesh_fold_v2.rs",
    "emit/bitcode/opt/sm120_picks.rs",
    "emit/bitcode/opt/use_recompute.rs",
    "emit/bitcode/opt/use_recompute/measured.rs",
    "emit/bitcode/pairs.rs",
    "emit/bvh_lift.rs",
    "emit/exchanges.rs",
    "emit/intersect.rs",
    "emit/legacy/bary.rs",
    "emit/legacy/mesh_corner.rs",
    "emit/legacy/mesh_expand.rs",
    "emit/legacy/mod.rs",
    "emit/lower/perm.rs",
    "emit/lower/rr_raw.rs",
    "emit/own_bits.rs",
    "emit/rayquery.rs",
    "emit/sites.rs",
];

/// The files `larp_shader::sources()` includes (its `include_str!`s, in
/// order), as paths relative to the package root.
fn core_sources(root: &Path) -> Vec<PathBuf> {
    let lib = std::fs::read_to_string(root.join("src/lib.rs")).expect("larp-shader src/lib.rs");
    let start = lib.find("pub fn sources()").expect("larp_shader::sources() in src/lib.rs");
    let body = &lib[start..];
    let end = body.find("\n}").expect("the end of larp_shader::sources()");
    let files: Vec<PathBuf> = body[..end]
        .split("include_str!(\"")
        .skip(1)
        .map(|rest| {
            let name = &rest[..rest.find('"').expect("a closing quote")];
            Path::new("src").join(name)
        })
        .collect();
    assert!(!files.is_empty(), "larp_shader::sources() names no file");
    files
}

fn collect_rs_sorted(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_sorted(root, &path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
}

fn hex_to_bytes32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex byte");
    }
    out
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let files = core_sources(&root);
    let digest = src_hash::digest(&root, &files).expect("larp-shader sources read");
    println!("cargo:rustc-env=LARP_SHADER_SOURCES={digest}");
    println!("cargo:rustc-env=LARP_SHADER_SOURCE_FILES={}", files.len());

    // Digest all per-hash rule table files under `emit/by_hash/` and `emit/sites/`
    // separately from `LARP_SHADER_SOURCES` so boot-time `created-rules.idx` can
    // invalidate on any table edit without invalidating unaffected shader caches.
    let mut table_files = Vec::new();
    for rel in ["src/emit/by_hash", "src/emit/sites"] {
        collect_rs_sorted(&root, &root.join(rel), &mut table_files);
    }
    table_files.sort();
    let rules_digest = src_hash::digest(&root, &table_files).expect("larp-shader rules tables read");
    println!("cargo:rustc-env=LARP_SHADER_RULES_TABLES_DIGEST={rules_digest}");

    let mut out = String::from("pub const SCOPED_DIGESTS: &[(&str, [u8; 32])] = &[\n");
    for &name in SCOPED_SOURCES {
        let hex = src_hash::digest(&root, &[Path::new("src").join(name)])
            .unwrap_or_else(|e| panic!("scoped source {name} read: {e}"));
        let bytes = hex_to_bytes32(&hex);
        write!(out, "    ({name:?}, [").unwrap();
        for b in bytes {
            write!(out, "{b:#04x},").unwrap();
        }
        out.push_str("]),\n");
    }
    out.push_str("];\n");
    let dest = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("scoped_digests.rs");
    std::fs::write(dest, out).expect("scoped_digests.rs");
}
