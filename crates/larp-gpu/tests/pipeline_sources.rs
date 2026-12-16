//! Fail-closed coverage check for `LARP_PIPELINE_SOURCES` (`warm-manifest-v2.bin`).
//! Ensures every Rust source file in `crates/larp-gpu/src/pipeline/` and
//! `crates/larp-shader/src/` is recorded in `LARP_PIPELINE_SOURCE_FILES`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn walk_rs(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_rs(&path, root, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let rel = path
                .strip_prefix(root)
                .expect("under workspace root")
                .to_string_lossy()
                .replace('\\', "/");
            out.push(rel);
        }
    }
}

#[test]
fn pipeline_source_closure_covers_pipeline_and_shader_trees() {
    let sources = env!("LARP_PIPELINE_SOURCES");
    let build_cfg = env!("LARP_BUILD_CONFIG");
    let rustc_ver = env!("LARP_RUSTC_VERSION");
    let listed: HashSet<&str> = env!("LARP_PIPELINE_SOURCE_FILES")
        .split(';')
        .filter(|s| !s.is_empty())
        .collect();

    assert_eq!(sources.len(), 64, "LARP_PIPELINE_SOURCES must be a 64-char BLAKE3 hex digest");
    assert!(!build_cfg.is_empty(), "LARP_BUILD_CONFIG must not be empty");
    assert!(!rustc_ver.is_empty(), "LARP_RUSTC_VERSION must not be empty");

    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = here
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let mut expected = Vec::new();
    walk_rs(&here.join("src").join("pipeline"), &root, &mut expected);
    walk_rs(&root.join("crates").join("larp-shader").join("src"), &root, &mut expected);
    expected.push("crates/larp-gpu/src/pipeline.rs".to_owned());
    expected.push("crates/larp-gpu/src/shader_cache.rs".to_owned());
    expected.push("crates/larp-gpu/src/shader_replace.rs".to_owned());

    let missing: Vec<&str> = expected
        .iter()
        .map(String::as_str)
        .filter(|p| !listed.contains(p))
        .collect();
    assert!(
        missing.is_empty(),
        "LARP_PIPELINE_SOURCE_FILES is missing pipeline/shader files: {missing:?}"
    );
}
