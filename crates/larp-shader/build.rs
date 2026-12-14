//! `LARP_SHADER_SOURCES`: the digest of the translator's sources as the
//! shader cache keys on them (`src_hash.rs`, `larp_shader::SOURCES`): the
//! core sources `larp_shader::sources()` names, each without comments, doc
//! comments and `#[cfg(test)]` items (KittyGasm). The list is read from that
//! function in `src/lib.rs`, so the two cannot drift apart. With no
//! `rerun-if-changed` line this runs again whenever a file of the package
//! changes.

#[path = "src_hash.rs"]
mod src_hash;

use std::path::{Path, PathBuf};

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

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let files = core_sources(&root);
    let digest = src_hash::digest(&root, &files).expect("larp-shader sources read");
    println!("cargo:rustc-env=LARP_SHADER_SOURCES={digest}");
    println!("cargo:rustc-env=LARP_SHADER_SOURCE_FILES={}", files.len());
}
