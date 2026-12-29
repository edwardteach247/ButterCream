//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod det;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod fold;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;
mod tile_alloc;
pub mod wide_tiles;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use emit::{StoreKind, StoreProvenance, translate_with_stores};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

mod meta;
pub use meta::{
    CORE_SOURCE_FILES, PATCH_SCOPED_FILES, RULES_TABLES_DIGEST, SCOPED_DIGESTS, SOURCES,
    SOURCE_FILES, SWITCHES, scoped_digest,
};

/// The translator's core sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1). Excluded from this global digest:
/// - the per-hash rule tables (`emit/by_hash/*.rs`, `emit/sites/**`), covered
///   by [`RULES_TABLES_DIGEST`] and [`emit::rules_for`];
/// - the patch-scoped and feature-scoped modules in [`PATCH_SCOPED_FILES`] /
///   [`SCOPED_DIGESTS`], each fed solely for the shaders it governs (via
///   [`emit::rules_for`] or `larp-gpu`'s `shader_cache::mix_program_tags` for
///   `emit/postfx.rs`).
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("det.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/abi.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/bary_compact.rs"),
        include_str!("emit/bitcode/bases.rs"),
        include_str!("emit/bitcode/d2.rs"),
        include_str!("emit/bitcode/dag_collapse.rs"),
        include_str!("emit/bitcode/gates.rs"),
        include_str!("emit/bitcode/group.rs"),
        include_str!("emit/bitcode/groups.rs"),
        include_str!("emit/bitcode/joins.rs"),
        include_str!("emit/bitcode/latency.rs"),
        include_str!("emit/bitcode/legacy.rs"),
        include_str!("emit/bitcode/loops.rs"),
        include_str!("emit/bitcode/one_row.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/bitcode/remat.rs"),
        include_str!("emit/bitcode/reuse.rs"),
        include_str!("emit/bitcode/sink.rs"),
        include_str!("emit/bitcode/spec.rs"),
        include_str!("emit/bitcode/uniform_analysis.rs"),
        include_str!("emit/bitcode/uniformity.rs"),
        include_str!("emit/bitcode/opt/bounded_loops.rs"),
        include_str!("emit/bitcode/opt/cbv_remat.rs"),
        include_str!("emit/bitcode/opt/closing_count.rs"),
        include_str!("emit/bitcode/opt/even_meetings.rs"),
        include_str!("emit/bitcode/opt/exchange_trades.rs"),
        include_str!("emit/bitcode/opt/float_fast.rs"),
        include_str!("emit/bitcode/opt/flm3.rs"),
        include_str!("emit/bitcode/opt/flm_bounds.rs"),
        include_str!("emit/bitcode/opt/fpclass.rs"),
        include_str!("emit/bitcode/opt/fuse_cbuffer_rows.rs"),
        include_str!("emit/bitcode/opt/gfx_flow.rs"),
        include_str!("emit/bitcode/opt/guarded.rs"),
        include_str!("emit/bitcode/opt/guarded_facts.rs"),
        include_str!("emit/bitcode/opt/half_lanes.rs"),
        include_str!("emit/bitcode/opt/lanes.rs"),
        include_str!("emit/bitcode/opt/loop_guard_break.rs"),
        include_str!("emit/bitcode/opt/pressure.rs"),
        include_str!("emit/bitcode/opt/revert.rs"),
        include_str!("emit/bitcode/opt/road.rs"),
        include_str!("emit/bitcode/opt/roomy_addresses.rs"),
        include_str!("emit/bitcode/opt/ser_hint.rs"),
        include_str!("emit/bitcode/opt/signs.rs"),
        include_str!("emit/bitcode/opt/t252_hoist.rs"),
        include_str!("emit/bitcode/opt/table_addr.rs"),
        include_str!("emit/bitcode/opt/trial.rs"),
        include_str!("emit/bitcode/opt/two_wave.rs"),
        include_str!("emit/bitcode/opt/values.rs"),
        include_str!("emit/bitcode/opt/wavec_barriers.rs"),
        include_str!("emit/bitcode/opt/widen.rs"),
        include_str!("emit/bitcode/pass.rs"),
        include_str!("emit/bitcode/verify.rs"),
        include_str!("emit/bitcode/weave.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/counted.rs"),
        include_str!("emit/dxc_opt.rs"),
        include_str!("emit/f16native.rs"),
        include_str!("emit/fp16_probe.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/host.rs"),
        include_str!("emit/hpairs.rs"),
        include_str!("emit/interphigh.rs"),
        include_str!("emit/lds.rs"),
        include_str!("emit/levers.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/lower/keep_old.rs"),
        include_str!("emit/lower/tables.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mesh_bounds.rs"),
        include_str!("emit/mesh_link.rs"),
        include_str!("emit/meshcounts.rs"),
        include_str!("emit/meshexact.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/origins.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/replay.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/smh_time_reparam.rs"),
        include_str!("emit/store_provenance.rs"),
        include_str!("emit/store_waits.rs"),
        include_str!("emit/target_ir.rs"),
        include_str!("emit/thirds.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/trailmap_stochastic_round.rs"),
        include_str!("emit/unseen_old.rs"),
        include_str!("emit/validator.rs"),
        include_str!("emit/waterfall.rs"),
        include_str!("emit/wave.rs"),
        include_str!("emit/weathering_stochastic_round.rs"),
        include_str!("emit/windnew_wake_dt.rs"),
        include_str!("fold.rs"),
        include_str!("gfx10/fields.rs"),
        include_str!("gfx10/mod.rs"),
        include_str!("gfx10/opcodes.rs"),
        include_str!("gfx10/sp3.rs"),
        include_str!("gfx10/writes.rs"),
        include_str!("io.rs"),
        include_str!("ir.rs"),
        include_str!("lib.rs"),
        include_str!("native.rs"),
        include_str!("resource.rs"),
        include_str!("spill.rs"),
        include_str!("structure.rs"),
        include_str!("tile_alloc.rs"),
        include_str!("wide_tiles.rs"),
    ]
}

#[cfg(test)]
#[path = "../src_hash.rs"]
mod src_hash;

#[cfg(test)]
mod src_hash_tests {
    use super::src_hash::{canonical, digest};

    fn keyed(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        let start = lib.find("pub fn sources()").unwrap();
        let body = &lib[start..];
        let end = body.find("\n}").unwrap();
        body[..end]
            .split("include_str!(\"")
            .skip(1)
            .map(|rest| std::path::Path::new("src").join(&rest[..rest.find('"').unwrap()]))
            .collect()
    }

    #[test]
    fn the_keyed_files_are_the_core_sources() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = keyed(root);
        assert_eq!(files.len(), super::sources().len());
        for (file, text) in files.iter().zip(super::sources()) {
            let on_disk = std::fs::read_to_string(root.join(file)).unwrap();
            assert_eq!(
                on_disk.replace("\r\n", "\n"),
                text.replace("\r\n", "\n"),
                "{}",
                file.display()
            );
        }
    }

    #[test]
    fn the_key_is_the_digest_of_the_sources_as_they_are() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = keyed(root);
        assert!(files.iter().any(|f| f.ends_with("emit/lower.rs")));
        assert!(files.iter().any(|f| f.ends_with("emit/by_hash.rs")));
        assert!(!files.iter().any(|f| f.to_string_lossy().replace('\\', "/").contains("emit/by_hash/")));
        assert!(!files.iter().any(|f| f.to_string_lossy().replace('\\', "/").contains("emit/sites/")));
        assert_eq!(digest(root, &files).unwrap(), super::SOURCES);

        const MOVED_PATCH_FILES: &[&str] = &[
            "emit/atlas.rs",
            "emit/bitcode/opt/foliage_mesh.rs",
            "emit/bitcode/opt/scene.rs",
            "emit/cascade_tiles.rs",
            "emit/diffuse_guard.rs",
            "emit/lamp_profiles.rs",
            "emit/local_visibility.rs",
            "emit/lower/reflection_color.rs",
            "emit/lower/reflections.rs",
            "emit/postfx.rs",
            "emit/tile_balance.rs",
        ];
        for &patch in MOVED_PATCH_FILES {
            assert!(
                !files.iter().any(|f| f.to_string_lossy().replace('\\', "/") == format!("src/{patch}")),
                "{patch} must be excluded from core sources()"
            );
            assert!(
                super::PATCH_SCOPED_FILES.contains(&patch),
                "{patch} must be listed in PATCH_SCOPED_FILES"
            );
            assert!(
                super::scoped_digest(patch).is_some(),
                "{patch} must publish a digest in SCOPED_DIGESTS"
            );
        }
        assert_eq!(super::CORE_SOURCE_FILES, files.len());
        assert_eq!(super::PATCH_SCOPED_FILES.len(), super::SCOPED_DIGESTS.len());
        assert!(super::scoped_digest("emit/nonexistent.rs").is_none());
    }

    #[test]
    fn editing_a_moved_patch_file_leaves_core_sources_digest_untouched() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = keyed(root);
        let core_before = digest(root, &files).unwrap();
        let patch_path = std::path::Path::new("src/emit/lamp_profiles.rs");
        let original = std::fs::read_to_string(root.join(patch_path)).unwrap();
        let edited = format!("{original}\nconst _EDIT_MARKER: u32 = 1;\n");
        assert_ne!(canonical(&original).unwrap(), canonical(&edited).unwrap());
        // Core sources exclude `emit/lamp_profiles.rs`, so its digest stays frozen.
        assert_eq!(digest(root, &files).unwrap(), core_before);
        assert_eq!(core_before, super::SOURCES);
    }

    const CODE: &str = "pub fn f(a: u32) -> u32 {\n    a + 1\n}\n";

    #[test]
    fn comments_doc_comments_and_layout_do_not_count() {
        let commented = "//! The module.\n\n/// Adds one.\npub fn f(a: u32) -> u32 { // here\n    /* the sum */ a\n        + 1\n}\n";
        assert_eq!(canonical(commented).unwrap(), canonical(CODE).unwrap());
    }

    #[test]
    fn test_only_items_do_not_count() {
        let tested = format!(
            "{CODE}#[cfg(test)]\nmod tests {{\n    #[test]\n    fn t() {{ assert_eq!(super::f(1), 2); }}\n}}\n\
             #[cfg(test)]\nconst N: usize = 3;\nstruct S;\nimpl S {{\n    #[cfg(test)]\n    fn only_in_tests() {{}}\n}}\n"
        );
        let plain = format!("{CODE}struct S;\nimpl S {{}}\n");
        assert_eq!(canonical(&tested).unwrap(), canonical(&plain).unwrap());
    }

    #[test]
    fn code_counts() {
        let base = canonical(CODE).unwrap();
        assert_ne!(canonical("pub fn f(a: u32) -> u32 {\n    a + 2\n}\n").unwrap(), base);
        assert_ne!(canonical("pub fn f(a: u32) -> u32 {\n    a - 1\n}\n").unwrap(), base);
        assert_ne!(canonical("pub fn g(a: u32) -> u32 {\n    a + 1\n}\n").unwrap(), base);
        assert_ne!(
            canonical("fn h(a: &mut u32) { *a += 1; }").unwrap(),
            canonical("fn h(a: &mut u32) { *a -= 1; }").unwrap()
        );
        assert_ne!(
            canonical("const S: &str = \"a\";").unwrap(),
            canonical("const S: &str = \"b\";").unwrap()
        );
        assert_eq!(
            canonical("/// a\nconst S: u8 = 1;").unwrap(),
            canonical("/// b\nconst S: u8 = 1;").unwrap()
        );
    }

    #[test]
    fn other_conditions_than_test_count() {
        let plain = canonical("fn f() {}\n").unwrap();
        assert_ne!(canonical("fn f() {}\n#[cfg(not(test))]\nfn g() {}\n").unwrap(), plain);
        assert_ne!(canonical("fn f() {}\n#[cfg(all(test, windows))]\nfn g() {}\n").unwrap(), plain);
        assert_ne!(canonical("fn f() {}\n#[cfg_attr(test, allow(dead_code))]\nfn g() {}\n").unwrap(), plain);
    }

    #[test]
    fn every_keyed_file_parses() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let files = keyed(root);
        for file in &files {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            assert!(canonical(&text).is_ok(), "{} does not parse", file.display());
        }
        assert!(files.len() > 20, "{} files", files.len());
        assert_eq!(super::SOURCES.len(), 64);
        assert_eq!(super::SOURCE_FILES.parse::<usize>().unwrap(), files.len());
        assert_eq!(super::CORE_SOURCE_FILES, files.len());
    }
}
