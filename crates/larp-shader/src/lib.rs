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

/// The translator's own sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): the
/// BLAKE3 (hex) of the core sources [`sources`] names, each as its tokens
/// without comments, doc comments and `#[cfg(test)]` items (`build.rs`,
/// `src_hash.rs`, which read the list from [`sources`] itself). A rebuild
/// that changed no token of that code keeps them (the fork larp-amd,
/// 4436f8f1); a change to comments, documentation or tests alone does too
/// (KittyGasm).
pub const SOURCES: &str = env!("LARP_SHADER_SOURCES");

/// How many files [`SOURCES`] is the digest of.
pub const SOURCE_FILES: &str = env!("LARP_SHADER_SOURCE_FILES");

/// Digest of all per-hash table files under `emit/by_hash/` and `emit/sites/`,
/// separate from [`SOURCES`] so persistent `rules_for()` sidecar caches stay
/// sound without forcing unrelated shader cache rebuilds.
pub const RULES_TABLES_DIGEST: &str = env!("LARP_SHADER_RULES_TABLES_DIGEST");

include!(concat!(env!("OUT_DIR"), "/scoped_digests.rs"));

/// The translator's own sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1). Every source file of the crate but the data files of the
/// rules by hash (`emit/by_hash/*.rs` and `emit/sites/table.rs`, the
/// tables read by the code of `emit::by_hash` and `emit::sites`): each
/// translation is kept by what of them applies to its program instead
/// ([`emit::rules_for`]).
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("det.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/abi.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/bases.rs"),
        include_str!("emit/bitcode/d2.rs"),
        include_str!("emit/bitcode/gates.rs"),
        include_str!("emit/bitcode/group.rs"),
        include_str!("emit/bitcode/groups.rs"),
        include_str!("emit/bitcode/joins.rs"),
        include_str!("emit/bitcode/latency.rs"),
        include_str!("emit/bitcode/legacy.rs"),
        include_str!("emit/bitcode/loops.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/bitcode/remat.rs"),
        include_str!("emit/bitcode/reuse.rs"),
        include_str!("emit/bitcode/sink.rs"),
        include_str!("emit/bitcode/spec.rs"),
        include_str!("emit/bitcode/uniform_analysis.rs"),
        include_str!("emit/bitcode/uniformity.rs"),
        include_str!("emit/bitcode/opt/bounded_loops.rs"),
        include_str!("emit/bitcode/opt/cbv_remat.rs"),
        include_str!("emit/bitcode/opt/float_fast.rs"),
        include_str!("emit/bitcode/opt/foliage_mesh.rs"),
        include_str!("emit/bitcode/opt/fpclass.rs"),
        include_str!("emit/bitcode/opt/gfx_flow.rs"),
        include_str!("emit/bitcode/opt/guarded.rs"),
        include_str!("emit/bitcode/opt/guarded_facts.rs"),
        include_str!("emit/bitcode/opt/half_lanes.rs"),
        include_str!("emit/bitcode/opt/lanes.rs"),
        include_str!("emit/bitcode/opt/pressure.rs"),
        include_str!("emit/bitcode/opt/revert.rs"),
        include_str!("emit/bitcode/opt/scene.rs"),
        include_str!("emit/bitcode/opt/signs.rs"),
        include_str!("emit/bitcode/opt/table_addr.rs"),
        include_str!("emit/bitcode/opt/trial.rs"),
        include_str!("emit/bitcode/opt/two_wave.rs"),
        include_str!("emit/bitcode/opt/widen.rs"),
        include_str!("emit/bitcode/pass.rs"),
        include_str!("emit/bitcode/verify.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/cascade_tiles.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/counted.rs"),
        include_str!("emit/diffuse_guard.rs"),
        include_str!("emit/dxc_opt.rs"),
        include_str!("emit/f16native.rs"),
        include_str!("emit/fp16_probe.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/host.rs"),
        include_str!("emit/hpairs.rs"),
        include_str!("emit/interphigh.rs"),
        include_str!("emit/lamp_profiles.rs"),
        include_str!("emit/lds.rs"),
        include_str!("emit/levers.rs"),
        include_str!("emit/local_visibility.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/lower/keep_old.rs"),
        include_str!("emit/lower/reflection_color.rs"),
        include_str!("emit/lower/reflections.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mesh_bounds.rs"),
        include_str!("emit/mesh_link.rs"),
        include_str!("emit/meshcounts.rs"),
        include_str!("emit/meshexact.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/origins.rs"),
        include_str!("emit/postfx.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/replay.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/store_provenance.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/tile_balance.rs"),
        include_str!("emit/unseen_old.rs"),
        include_str!("emit/validator.rs"),
        include_str!("emit/waterfall.rs"),
        include_str!("emit/wave.rs"),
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

/// The switches the translation of a shader reads (`LARP_...`): part of
/// what a kept translation was made with. The screen effect options
/// (`LARP_DEPTH_OF_FIELD`, `LARP_VIGNETTE`, `LARP_DARK_EDGES` and their `F10`
/// rows) are not among them: the translator reads none of them, `larp-gpu`'s
/// `shader_cache` takes them from the settings and keys only the programs they change
/// ([`emit::with_postfx_strips`]).
pub const SWITCHES: &[&str] = &[
    "LARP_AMD_NATIVE_FLOAT",
    "LARP_AUTO_BVH_LIFT",
    "LARP_AUTO_LANE_PAIRS",
    "LARP_BOUNDED_LOOPS",
    "LARP_BUFFER_BOUND_CLAMP",
    "LARP_BUNDLE_TABLE_SRVS",
    "LARP_CAP_HANDLE_HOIST",
    "LARP_CASCADE_TILES_U32",
    "LARP_CLAMP_PROVE",
    "LARP_COMPUTE_WAVE32",
    "LARP_DEDUP_DISCARDS",
    "LARP_DEDUP_QUAD_LANES",
    "LARP_DEDUP_WAVE_READS",
    "LARP_DIFFUSE_GUARD",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS",
    "LARP_DIRECT_BUFFERS_SRV",
    "LARP_DIRECT_CBV",
    "LARP_DXC_OPT",
    "LARP_DXC_POST_REMAT",
    "LARP_DXIL_REVERT",
    "LARP_E3_DEMAND_SINK",
    "LARP_E3_MESH_FOLD_DYN",
    "LARP_E3_NATIVE_F16_EXT",
    "LARP_E3_UNIFORM_VIEWID",
    "LARP_EARLY_DEPTH_RECOVER",
    "LARP_EXACT_TWO_WAVE",
    "LARP_EXCHANGE_OPT",
    "LARP_F16_CARRY_FREE",
    "LARP_F16_EXPAND",
    "LARP_F16_NATIVE",
    "LARP_F16_SSA",
    "LARP_FACTOR_TABLE_ADDR",
    "LARP_FAST_MED3",
    "LARP_FLAT_TABLE_ULDC",
    "LARP_FMA_SPLIT",
    "LARP_FMF_ARCP",
    "LARP_GI_ULTRA_PROBES_16X16",
    "LARP_GLASS_RAYS",
    "LARP_GLOBAL_GFX_RS",
    "LARP_GLOBAL_ROOT_SIG",
    "LARP_HALF_PAIRS",
    "LARP_HDR_CLAMP",
    "LARP_HEAP_FIRST_LANE",
    "LARP_HEAP_NONUNIFORM",
    "LARP_HOIST_LOOPS",
    "LARP_HOST_F32TOF16",
    "LARP_HOST_FLOAT",
    "LARP_HOST_NATIVE16",
    "LARP_INDIRECTION_TABLE",
    "LARP_INTERP_HIGH_HALF",
    "LARP_ISA_EXACT",
    "LARP_JOIN_EDGES",
    "LARP_KILLS_GO_ON",
    "LARP_LAMP_PROFILES",
    "LARP_LDS_MEET_ALL",
    "LARP_LDS_OPT",
    "LARP_LDS_WAVE_FENCE",
    "LARP_LIGHTING_GATES",
    "LARP_LOAD_GROUPS",
    "LARP_LOAD_SPEC",
    "LARP_LOCAL_VISIBILITY",
    "LARP_LOCAL_WAVE_BODY",
    "LARP_LOOP_FOLD",
    "LARP_LOOP_LIGHTING_GATES",
    "LARP_LOOP_PREFETCH",
    "LARP_LOOP_REPORT",
    "LARP_LOOP_SHAPE",
    "LARP_LOOP_SHAPE_DEMOTE",
    "LARP_LOOP_SHAPE_OFF",
    "LARP_MAXMIN_PROVE",
    "LARP_MESH_DECL_BOUNDS",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_MESH_EXACT",
    "LARP_MESH_FOLD",
    "LARP_MESH_FOLD_V2",
    "LARP_MESH_GUARD_MERGE",
    "LARP_MOVREL_WATERFALL",
    "LARP_NAN_GUARD",
    "LARP_NATIVE_AMD",
    "LARP_NATIVE_HALF",
    "LARP_NATIVE_NARROW",
    "LARP_NO_LIVE_QUADS",
    "LARP_PACKED_T252",
    "LARP_PINGPONG_EXCHANGE",
    "LARP_PIXEL_WAVE_SKIP",
    "LARP_POSTFX_GRID",
    "LARP_PROFILES_AUTO_BUDGET",
    "LARP_PROMOTED_CBV_BOUNDS",
    "LARP_PROMOTE_SAMPLERS",
    "LARP_PROMOTE_TABLE_UAVS",
    "LARP_PROMO_CBV_ULDC",
    "LARP_PRUNE_UAV_FENCES",
    "LARP_PS_KEEP_WATERFALL",
    "LARP_PS_UNIFORM_SKIP",
    "LARP_QUAD_BRANCHES",
    "LARP_RAW_STORE_I16",
    "LARP_REFLECTION_QUALITY",
    "LARP_REMAT",
    "LARP_REPEATED_TESTS",
    "LARP_RETIRE_PROFILE_PINS",
    "LARP_ROOT_VIEWS",
    "LARP_RQ_HONOR_OPAQUE",
    "LARP_RQ_PROCEED_CAP",
    "LARP_RUST_DXC_OPT",
    "LARP_RUST_FINALIZE",
    "LARP_SAFE_XGATHER",
    "LARP_SAME_LOADS",
    "LARP_SELECTIVE_SKIPS",
    "LARP_SHADER_D2",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_NONUNIFORM_HELPER",
    "LARP_SHADER_OPT",
    "LARP_SHADER_PROFILES",
    "LARP_SHADER_REVERT",
    "LARP_SHADER_SIGNS",
    "LARP_SHADER_SINK_LCA",
    "LARP_SHADER_TUNE_JSON",
    "LARP_SINK",
    "LARP_SKIPPED_SCALARS",
    "LARP_SKIP_GATES",
    "LARP_SMEM_RANGE",
    "LARP_SMEM_VEC",
    "LARP_STRUCTURED_EXITS",
    "LARP_TARGET_SM",
    "LARP_TILE_ALLOC_PATCH",
    "LARP_TILE_BALANCE_CLAMP",
    "LARP_TRIM_GUARDS",
    "LARP_UNIFIED_ABI_PLANNER",
    "LARP_USER_DATA_DENSE",
    "LARP_USER_TABLE_WORDS",
    "LARP_USER_ZERO",
    "LARP_VS_ROOT_PACK",
    "LARP_W32_BARRIER_OPT",
    "LARP_W32_CBV_REMAT",
    "LARP_W32_PRESSURE_HOIST",
    "LARP_W32_PRESSURE_V2",
    "LARP_W4_BYTE_LOOP",
    "LARP_W4_CLIFF",
    "LARP_W4_EARLY_COUNTS",
    "LARP_W6_F16_INTRINSIC",
    "LARP_WATERFALL_OPT",
    "LARP_WAVE32_NATIVE",
    "LARP_WAVE_FAST_SKIP",
    "LARP_WAVE_FOLDED",
    "LARP_WAVE_LOCAL_LDS_FENCE",
    "LARP_WIDEN_32_GROUPS",
    "LARP_WIND_STRICT_FP",
    "RAVANA_LDS_WAVE_FENCE",
    "RAVANA_SKIP_GATES",
    "VCRR_AMD_FAST_FP",
    "VCRR_COHERENT_VIEWS",
];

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
        assert!(files.iter().any(|f| f.ends_with("emit/postfx.rs")));
        assert!(!files.iter().any(|f| f.to_string_lossy().replace('\\', "/").contains("emit/by_hash/")));
        assert_eq!(digest(root, &files).unwrap(), super::SOURCES);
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
    }
}
