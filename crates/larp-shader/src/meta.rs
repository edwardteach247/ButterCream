//! Build-time translator metadata and switch registry.
//!
//! Kept outside `lib.rs` (which is included in `larp_shader::sources()` /
//! `LARP_SHADER_SOURCES`) so adding a metadata digest constant or registering a
//! new default-OFF switch in [`SWITCHES`] does not invalidate every cached
//! shader translation on disk.

/// The translator's own sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): the
/// BLAKE3 (hex) of the core sources [`crate::sources`] names, each as its tokens
/// without comments, doc comments and `#[cfg(test)]` items (`build.rs`,
/// `src_hash.rs`, which read the list from [`crate::sources`] itself). A rebuild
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

/// Looks up the token-normalized BLAKE3 digest of a file listed in [`SCOPED_DIGESTS`].
pub fn scoped_digest(name: &str) -> Option<[u8; 32]> {
    SCOPED_DIGESTS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, d)| *d)
}

/// The switches the translation of a shader reads (`LARP_...`): part of
/// what a kept translation was made with. The screen effect options
/// (`LARP_DEPTH_OF_FIELD`, `LARP_VIGNETTE`, `LARP_DARK_EDGES` and their `F10`
/// rows) are not among them: the translator reads none of them, `larp-gpu`'s
/// `shader_cache` takes them from the settings and keys only the programs they change
/// ([`crate::emit::with_postfx_strips`]).
///
/// Cache keyers (`shader_cache`, `pipeline::manifest`, `precompile`, `shader-abi`)
/// hash only switches that are set and non-empty in the environment, so adding a
/// new default-OFF switch here never invalidates existing caches.
pub const SWITCHES: &[&str] = &[
    "LARP_ALLOW_DXC_FALLBACK",
    "LARP_AMD_CBV_RAW_LOAD",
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
    "LARP_CORNER_OPT",
    "LARP_CT_B5_LOOP_CAP",
    "LARP_DEDUP_DISCARDS",
    "LARP_DEDUP_QUAD_LANES",
    "LARP_DEDUP_WAVE_READS",
    "LARP_DIFFUSE_GUARD",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS",
    "LARP_DIRECT_BUFFERS_SRV",
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_SM66_BINDLESS",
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
    "LARP_FLM3",
    "LARP_FMA_SPLIT",
    "LARP_FMF_ARCP",
    "LARP_FUSE_CBUFFER_ROWS",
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
    "LARP_LOOP_GUARD_BREAK",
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
    "LARP_PLACE_VALUES",
    "LARP_PIXEL_WAVE_SKIP",
    "LARP_POSTFX_GRID",
    "LARP_PROFILES_AUTO_BUDGET",
    "LARP_PROMOTED_CBV_BOUNDS",
    "LARP_PROMOTE_SAMPLERS",
    "LARP_PROMOTE_TABLE_UAVS",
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
    "LARP_SAMPLER_DATA_SRV",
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
    "LARP_SM120_PICKS",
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
    "LARP_USE_RECOMPUTE",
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
    "LARP_WAVEC_BARRIERS",
    "LARP_WAVE_FAST_SKIP",
    "LARP_WAVE_FOLDED",
    "LARP_WAVE_LOCAL_LDS_FENCE",
    "LARP_WAVE_SCANS",
    "LARP_WIDEN_32_GROUPS",
    "LARP_WIND_STRICT_FP",
    "RAVANA_LDS_WAVE_FENCE",
    "RAVANA_SKIP_GATES",
    "VCRR_AMD_FAST_FP",
    "VCRR_COHERENT_VIEWS",
];
