//! Warm pipeline manifest (`warm-manifest-v2.bin`): maps each title pipeline
//! key + per-pipeline `entry_scope` to its on-disk blob name (`super::blobs::name`)
//! so warm starts skip re-translating shaders and re-describing host pipelines
//! for cached PSOs.
//!
//! Ported from `larpcity/larp` (`manifest.rs`, `#5011`, `#5003`, `#5890`, `#5983`)
//! and `12-funk-larp` (`d84cc6ed` source-closure fingerprint), with `RwLock` read
//! concurrency and per-pipeline replacement/rule scoping so non-pipeline rebuilds
//! and single-shader replacement edits keep all unaffected manifest entries warm.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

const FILE: &str = "warm-manifest-v2.bin";
const IDENTITY_FILE_PREFIX: &str = "warm-manifest-v2-";
const IDENTITY_FILE_SUFFIX: &str = ".bin";
const IDENTITY_FILE_HEX_BYTES: usize = 8;
/// Maximum number of per-identity warm manifests retained on disk
/// (including the active run's manifest; `02-larpcity a54a203a3`, `#257`).
/// Raised 16 -> 64 so bisect/flag sweeps never evict the clean baseline or full catalog.
const MAX_MANIFESTS: usize = 64;
/// Byte threshold identifying a full-catalog manifest (`> 20,000` entries),
/// protected from eviction when pruning smaller `used_only`/bisect manifests.
const FULL_MANIFEST_MIN_BYTES: u64 = (HEADER + 20_000 * RECORD) as u64;
const MAGIC: &[u8; 8] = b"BCMAN002";
const SHARD_MAGIC: &[u8; 8] = b"BCMSH001";
const SHARD_PREFIX: &str = "warm-manifest.shard-";
const SHARD_SUFFIX: &str = ".bin";
const VERSION: &[u8] = b"warm-manifest-v2-bc";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
/// 16B pipeline key + 16B per-pipeline entry_scope + 16B on-disk blob name.
const RECORD: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiskSource {
    Identity,
    Legacy,
    None,
    Stale,
    Unreadable,
}

impl DiskSource {
    fn label(self) -> &'static str {
        match self {
            Self::Identity => "this build's",
            Self::Legacy => "legacy",
            Self::None => "none",
            Self::Stale => "another build's, kept alongside the new one",
            Self::Unreadable => "unreadable",
        }
    }
}

struct DiskManifest {
    entries: Entries,
    source: DiskSource,
}

fn empty_disk(source: DiskSource) -> DiskManifest {
    DiskManifest { entries: Entries::new(), source }
}

/// Per-identity manifest path under `dir` using the 64-bit prefix of `identity`
/// (`warm-manifest-v2-<16hex>.bin`). [`decode`] still verifies all [`IDENTITY`]
/// bytes in the file header (`02-larpcity a54a203a3`, `#257`, `ExzoTikStyle`, GPL-3.0-or-later).
fn identity_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    use std::fmt::Write;
    let mut name = String::with_capacity(
        IDENTITY_FILE_PREFIX.len() + IDENTITY_FILE_HEX_BYTES * 2 + IDENTITY_FILE_SUFFIX.len(),
    );
    name.push_str(IDENTITY_FILE_PREFIX);
    for b in &identity[..IDENTITY_FILE_HEX_BYTES] {
        let _ = write!(name, "{b:02x}");
    }
    name.push_str(IDENTITY_FILE_SUFFIX);
    dir.join(name)
}

fn is_identity_manifest_name(name: &str) -> bool {
    let Some(hex) = name
        .strip_prefix(IDENTITY_FILE_PREFIX)
        .and_then(|rest| rest.strip_suffix(IDENTITY_FILE_SUFFIX))
    else {
        return false;
    };
    hex.len() == IDENTITY_FILE_HEX_BYTES * 2
        && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn touch_modified(path: &Path) {
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

fn other_identity_manifest_meta(
    entry: &std::fs::DirEntry,
    own_name: Option<&OsStr>,
) -> Option<std::fs::Metadata> {
    let file_name = entry.file_name();
    if Some(file_name.as_os_str()) == own_name
        || !file_name.to_str().is_some_and(is_identity_manifest_name)
    {
        return None;
    }
    let meta = entry.metadata().ok()?;
    meta.is_file().then_some(meta)
}

fn has_other_identity_manifest(dir: &Path, own: &Path) -> bool {
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return false;
    };
    read.filter_map(Result::ok)
        .any(|entry| other_identity_manifest_meta(&entry, own_name).is_some())
}

fn load_from_dir(dir: &Path, identity: &[u8; IDENTITY]) -> DiskManifest {
    let path = identity_path(dir, identity);
    match std::fs::read(&path) {
        Ok(bytes) => match decode(&bytes, identity) {
            Some(entries) => {
                touch_modified(&path);
                DiskManifest { entries, source: DiskSource::Identity }
            }
            None => empty_disk(DiskSource::Stale),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let legacy = dir.join(FILE);
            match std::fs::read(&legacy) {
                Ok(bytes) => match decode(&bytes, identity) {
                    Some(entries) => DiskManifest { entries, source: DiskSource::Legacy },
                    None => empty_disk(DiskSource::Stale),
                },
                Err(le) if le.kind() == io::ErrorKind::NotFound => {
                    let source = if has_other_identity_manifest(dir, &path) {
                        DiskSource::Stale
                    } else {
                        DiskSource::None
                    };
                    empty_disk(source)
                }
                Err(le) => {
                    tracing::warn!(
                        error = %le,
                        path = %legacy.display(),
                        "pipeline warm manifest: not read, written anew"
                    );
                    empty_disk(DiskSource::Unreadable)
                }
            }
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "pipeline warm manifest: not read, written anew"
            );
            empty_disk(DiskSource::Unreadable)
        }
    }
}

/// Removes the oldest per-identity manifests past `max_kept` (including `own`),
/// evicting small (`used_only`/bisect) manifests before full-catalog manifests.
fn prune_manifests(dir: &Path, own: &Path, max_kept: usize) {
    let keep_others = max_kept.saturating_sub(1);
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    let mut others: Vec<(bool, std::time::SystemTime, OsString, PathBuf)> = read
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let meta = other_identity_manifest_meta(&entry, own_name)?;
            let is_full = meta.len() >= FULL_MANIFEST_MIN_BYTES;
            let modified = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((is_full, modified, entry.file_name(), entry.path()))
        })
        .collect();
    if others.len() <= keep_others {
        return;
    }
    // Keep full-catalog manifests ahead of smaller manifests; newest first within each tier.
    others.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
    for (_, _, _, path) in others.into_iter().skip(keep_others) {
        let _ = std::fs::remove_file(path);
    }
}

/// Runtime-only environment variables that do not affect a pipeline blob's name.
const RUNTIME_ONLY: &[&str] = &[
    "LARP_PRELOAD",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_USED_PSOS",
    "LARP_KEEP_USED_SIBLINGS",
    "LARP_QUAD_PREWARM",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_COMMITTED_RT_PLACED_TEST",
    "LARP_OWNED_SLABS",
    "LARP_VRAM_RESERVE",
    "LARP_POOLHEAP_FIT",
    "LARP_POOLHEAP_NOT_ZEROED",
    "LARP_STREAM_HARD_CAP",
    "LARP_INFLATE_CACHE_MB",
    "LARP_DSTORAGE_ZLIB_CACHE_MB",
    "LARP_DSTORAGE_BOOST",
    "LARP_DSTORAGE_PREFETCH",
    "LARP_DSTORAGE_CHARGE_PLAIN",
    "LARP_DLSS_KEEP_SR",
    "LARP_RR_PREWARM_SR",
    "LARP_RR_FRESH_FRAMES",
    "LARP_APU_MMCSS",
    "LARP_TEXHEAP_BLOCK_MB",
    "LARP_DLSS_VRAM_RESERVE_MB",
    "LARP_RT_POSITIONS_MB",
    "LARP_DRIVER_CACHE_KEEP_WARM",
    "LARP_ECOQOS",
    "LARP_CORES_BG",
    "LARP_BG_ECORES",
    "LARP_MMCSS_RELAY",
    "LARP_PRELOAD_D3D_CACHE_OFF",
    "LARP_HOLD_LARGEST_FIRST",
    "LARP_KEEP_MIN_FREE_MB",
    "LARP_DRIVER_CACHE_AT_MENU",
    "LARP_DRIVER_CACHE_OPEN",
    "LARP_CACHE_PRUNE",
    "LARP_PIPELINE_CACHE_MAX_GB",
    "LARP_SHADER_CACHE_MAX_GB",
    "LARP_PGO_RESET_AFTER_WARM",
    "LARP_LPT_DYNAMIC_POP",
    "LARP_LIGHTING_SPLIT",
    "LARP_LIGHTING_SPLIT_3WAY",
    "LARP_LIGHTING_SPLIT_4WAY",
    "LARP_LIGHTING_3WAY_SYNC",
    "LARP_LIGHTING_BOOST",
    "LARP_LIGHTING_PROF",
    "LARP_P11_SPLIT",
    "LARP_RT_PHASE_BOOST",
    "LARP_PARITY_PHASE",
    "LARP_PSO_CACHE",
    "LARP_CAS_TO_LOCK_ADD",
    "LARP_DIV4_PATCH",
    "LARP_VIPER_COMPAT",
    "LARP_FAST_TANF",
    "LARP_FAST_SCAN_4DA9EC0",
    "LARP_RT_PARALLEL_BUILDS",
    "LARP_BARRIERS_SORTED_RT",
    "LARP_DEEP_BARRIERS",
    "LARP_SYNC_AFTER_COMPUTE",
    "LARP_SYNC_AFTER_COPY",
    "LARP_COMPUTE_CHAIN",
    "LARP_COMPUTE_CHAIN_TEX",
    "LARP_BARRIER_COALESCE",
    "LARP_COPY_BATCH_BARRIERS",
    "LARP_JOIN_SENDS",
    "LARP_JOIN_SENDS_CLOCK",
    "LARP_MDEI",
    "LARP_MDEI_MIN_RUN",
    "LARP_MDEI_DIRECT_MIN_RUN",
    "LARP_MDEI_COMPUTE",
    "LARP_SAFECOPY_AVX512",
    "LARP_SAFECOPY_ALIGNED",
    "LARP_DSTORAGE_PAR_LARGE",
    "LARP_TEXHEAP_PREWARM_RTDS",
    "LARP_PSO_URGENT_FIX",
    "LARP_FSR_SANITIZE",
    "LARP_DLSS_FIREFLY_CLAMP",
    "LARP_AMBIENT_OUTDOOR_PARITY",
    "LARP_RT_BLAS_TPL_LARGE",
    "LARP_LAND_ASYNC_DROP",
    "LARP_TIER_B_OOM_QUARANTINE",
    "LARP_FAST_BUF_SHAPE",
    "LARP_GFX_TABLE_OPT",
    "LARP_RT_BLAS_TPL_ADMIT",
    "LARP_PIPE_HITCH_FIX",
    "LARP_PAGER_PARTIAL_UNMAP",
    "LARP_DSTORAGE_UNINIT_SCRATCH",
    "LARP_DSTORAGE_LARGE_ZLIB_CACHE",
    "LARP_UPLOAD_WARM_FIX",
    "LARP_DUMP_BAD_PSO",
    "LARP_SMART_SPLIT",
    "LARP_VRS_CACHE",
    "LARP_RT_ENHANCED_BARRIERS",
    "LARP_RT_POST_BUILD_SYNC",
    "LARP_RT_LIVE_CHUNKED",
    "LARP_UPLOAD_POOL",
    "LARP_RETIRE_BUCKETS",
    "LARP_HEAP_COPY_COMPACT",
    "LARP_AMBIENT",
    "LARP_AMBIENT_SHADE",
    "LARP_AMBIENT_ONCE",
    "LARP_AMBIENT_FLOOR",
    "LARP_AMBIENT_AIR",
    "LARP_AMBIENT_ALPHA",
    "LARP_AMBIENT_SPECULAR",
    "LARP_AMBIENT_SPECULAR_ALPHA",
    "LARP_AMBIENT_RED_SCRUB",
    "LARP_AMBIENT_CELL_RISE",
    "LARP_AMBIENT_CHROMA_SCRUB",
    "LARP_AMBIENT_CLEAN",
    "LARP_AMBIENT_FILTER",
    "LARP_AMBIENT_MOST",
    "LARP_AMBIENT_PROBE_OUTLIERS",
    "LARP_AMBIENT_SETTLE",
    "LARP_AMBIENT_SPECULAR_BOUND",
    "LARP_MISS_GLASS_DEPTH",
    "LARP_RAYMISS_SKIP",
    "LARP_RT_OFF_FOG",
    "LARP_RT_OFF_SKY_GATHER",
    "LARP_RT_OFF_GLOSS",
    "LARP_MIP_BIAS",
    "LARP_VRAM_BREAKDOWN",
    "LARP_FG_MIDFRAME",
    "LARP_TILES_AFTER_COPIES",
    "LARP_VIEW_AGE",
    "LARP_AMD_REMAP_SYNC",
    "LARP_GAME_LANGUAGE",
    "LARP_STALL_WATCH",
    "LARP_OWNED",
    "LARP_SAFE_MODE",
    "LARP_GANTT_FRAME",
    "LARP_F10_STAGED",
    "LARP_NATIVE_MINIGAME_POINTING",
    "LARP_KEY_QUARANTINE",
    "LARP_UI_MOUSE",
    "LARP_FAST_HEAP_TABLES",
    "LARP_PIPELINE_WORKERS",
    "LARP_WORKER_STACK_MB",
    "LARP_WARM",
    "LARP_WARM_START_S",
    "LARP_WARM_LATER",
    "LARP_WARM_LATER_IN_PLAY",
    "LARP_WARM_MANIFEST",
    "LARP_FAST_PLAY",
    "LARP_LAZY_COMPUTE",
    "LARP_CATALOG_MMAP",
    "LARP_DRIVER_CACHE_TRIM",
    "LARP_DRIVER_CACHE_PRESSURE_MB",
    "LARP_BULK_CORES",
    "LARP_MEM",
    "LARP_MEM_LINES",
    "LARP_LOG",
    "LARP_CARD_TIMES",
    "LARP_CARD_TIMES_SLOW",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_HITCH_MS",
    "LARP_FRAME_TIMES_FILE",
    "LARP_PAD_FILE",
    "LARP_BENCH_AUTO_EXIT",
    "LARP_FRAME_RATE",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    "LARP_SUBRENDER_WORKERS",
    "LARP_CONTROLS",
    "LARP_PROMPTS",
    "LARP_MOUSE_CAMERA",
    "LARP_KEYBOARD_DRIVING",
    "LARP_VEHICLE_AUTO_CENTER",
    "LARP_OPT_FENCE_WAIT",
    "LARP_PIX_MARKERS",
    "LARP_BENCH",
    "LARP_CAPTURE_WORLD",
    "LARP_PERF_OVERLAY",
    "LARP_MEM_MAP",
    "LARP_RESOLUTION",
    "LARP_UPSCALER",
    "LARP_UPSCALER_SCALE",
    "LARP_REFLEX",
    "LARP_FRAME_GENERATOR",
    "LARP_RAY_TRACING",
    "LARP_REFLECTION_RESOLUTION",
    "LARP_MAX_SETTINGS",
    "LARP_ULTRA_HIGH_FPS_TEST",
    "LARP_VRS_DOWNSAMPLE",
    "LARP_PIPELINES_RELEASE",
    "LARP_RT_REHYDRATE_SLIM",
    "LARP_GEOMETRY_CHUNK_MB",
    "LARP_RT_BUILD_QUEUE",
    "LARP_RT_FAST_TRACE",
    "LARP_KEPT_MIPS_MB",
    "LARP_COMPILER_GUARD",
    "LARP_BORDERLESS_SHORT",
    "LARP_DSTORAGE_CRC",
    "LARP_DSTORAGE_HIT_DIRECT",
    "LARP_DSTORAGE_CACHE_CHECK",
    "LARP_VIEW_PASS_CATCHUP",
    "LARP_HAIR_TILE_SHADOWS",
    "LARP_RAIN_FIX",
    "LARP_SCREENFX_VIGNETTE",
    "LARP_SCREENFX_GRAIN",
    "LARP_SCREENFX_FLARES",
    "LARP_UPSCALE_FALLBACK",
    "LARP_GAME_TAA_VIEWS",
    "LARP_RR_SPECULAR",
    "LARP_RR_HOLD",
    "LARP_DLSS_KEEP",
    "LARP_RR_FIXES",
    "LARP_TREE_LOD_SYNC",
    "LARP_EXPOSURE_READ_SYNC",
    "LARP_EXPOSURE_READ_LOG",
    "LARP_MOUSE_THREAD",
    "LARP_PAD_MERGE",
    "LARP_DRAW_SCALE",
    "LARP_CROWD_DENSITY",
    "LARP_TRAFFIC_DENSITY",
    "LARP_FOV",
    "LARP_PLAY_LOG",
    "LARP_SHADER_SPECIALIZE",
    "LARP_SHADER_SPECIALIZE_MAX",
    "LARP_SHADER_SPECIALIZE_VARIANTS",
    "LARP_DIRECT_BUFFERS_HOST",
    "LARP_DIRECT_SRV_ALIGN",
    "LARP_CACHE_KEY_RV",
    "LARP_SAFE_STRICT",
    "LARP_MENU_INPUT_HOLD",
    "LARP_DS_HID",
    "LARP_DS_TOUCHPAD",
    "LARP_DS_BT_HAPTICS_BUFFER",
    "LARP_SWITCH",
    "LARP_SWITCH_IDS",
    "LARP_SMOOTH_STEERING",
    "LARP_KEYBOARD_LAYOUT",
    "LARP_GAMEPAD_HIDE_CURSOR",
    "LARP_SCOPE_ZOOM",
    "LARP_PANEL_STYLE",
    "LARP_PANEL_CORNER",
    "LARP_PANEL_OPACITY",
    "LARP_PANEL_SCALE",
    "LARP_PANEL_COLOR",
    "LARP_OVERLAY_THEME",
    "LARP_NO_ADVISOR",
    "LARP_PANEL_SMALL_DETAIL",
    "LARP_LAUNCHER_SYNC",
    "LARP_RR",
    "LARP_WRONGGPU_SR",
    "LARP_DLSSG",
    "LARP_XESS_UNLOCK",
    "LARP_QUEUE_LOCK",
    "LARP_RT_HOLD_FRAMES",
    "LARP_RT_MINIMIZE_MEMORY",
    "LARP_OLD_POOL",
    "LARP_RESET_ROOM",
    "LARP_KEPT_OVER_DROP",
    "LARP_FG_LOOK",
    "LARP_FG_VSYNC",
    "LARP_MIMALLOC_PURGE_MS",
    "LARP_MIMALLOC_EAGER_COMMIT",
    "LARP_INPUT_HZ",
    "LARP_INFINITE_GPU_SIM",
    "LARP_UNBUILT",
    "LARP_OBJECT_PAGES",
    "LARP_CLEAR_FAST",
    "LARP_VP_CHUNK_KB",
    "LARP_LOCK_HOT_CODE",
    "LARP_PSO_PREBIND",
    "GELLHORN_VIDEO_STAGE",
    "GELLHORN_FG_BESIDE",
    "LARP_UMA",
    "LARP_PIPELINE_BLOBS",
    "LARP_BLOB_PACK",
    "LARP_BLOB_VERIFY",
    "LARP_PIPELINE_LIBRARY",
    "LARP_WAITABLE_SWAPCHAIN",
    "LARP_ASYNC_PRESENT",
    "LARP_DLSS_PRESET",
    "LARP_CLZERO_PTR_LOOP",
    "LARP_THIN_FAR",
    "LARP_LOOSE_WINDOW_KB",
    "LARP_PROACTIVE_WAKE",
    "LARP_GPU_DETILE",
    "LARP_SLOW_SUBMIT_MS",
    "LARP_HIRES_SLEEP",
    "LARP_PACING_TELEMETRY",
    "LARP_MAX_1D_DISPATCH",
    "LARP_WC_DECOMMIT_OWNED",
    "LARP_XMEM_COMMIT_WHOLE",
    "LARP_THROTTLE_NV_COMPILER",
    "LARP_THROTTLE_NV_COMPILER_IDLE",
    "LARP_MIPS_AHEAD",
    "LARP_MIPS_SUB_BUDGET",
    "LARP_MIPS_FRAME_BUDGET",
    "LARP_PIECE_MERGE",
    "LARP_PIECES_DIRECT",
    "LARP_DIRTY_SPANS",
    "LARP_RT_BUILT_CACHE",
    "LARP_BOLT",
    "LARP_BOLT_IMAGE",
    "LARP_MANUAL_MAP_TEST",
    "LARP_LARGE_PAGES",
    "LARP_WORK_QUEUE_THREADS",
    "LARP_CORES_E_SHARE",
    "LARP_DENORMALS",
    "LARP_PASS_ECHO",
    "LARP_FRAME_WAIT_SLEEP",
    "LARP_AHEAD_NARROW_EFFECTS",
    "LARP_FG_COMPUTE",
    "LARP_FG_CAR_FIX",
    "LARP_FG_EDGE_FIX",
    "LARP_FG_CAR_SHADOW",
    "LARP_PROBE_FRAME_WORD",
    // Wave 9A-3 & Wave 9 runtime-only env vars (0% shader cache impact)
    "LARP_FRAME_GENERATION",
    "LARP_HDR",
    "LARP_HDR_PAPER_WHITE",
    "LARP_HDR_MAX_NITS",
    "LARP_HDR_AUTO",
    "LARP_SKIP_INTRO",
    "LARP_SKIP_BINK",
    "LARP_NO_MODS",
    "LARP_COMMIT_PRESSURE",
    "LARP_RAMP_KEEP",
    "LARP_VIEW_KEEP",
    "LARP_RR_REFLECTION_BYPASS",
    "LARP_SL_GIVE_UP",
    "LARP_SL_PRELOAD",
    "LARP_UPLOAD_ARENA_ONE",
    "LARP_WARM_DRIVER_BLOBS",
    "LARP_CACHE_CLEANUP",
    "LARP_UI_HALF",
    "LARP_BACKGROUND_FPS",
    "LARP_ANISOTROPY_ALL",
    "LARP_CULL_WAIT",
    "LARP_IGC_CONCURRENCY",
    "LARP_IGC_MIN_FREE_MB",
    "LARP_FSR_REACTIVE",
    "LARP_FRAME_CAP",
    "LARP_DRIVER_CONCURRENCY",
    "LARP_ALLOCATOR_PER_LIST",
    "LARP_LIST_CUT",
    "LARP_MESH_REST",
    "LARP_MESH_FENCE",
    "LARP_MESH_REST_DIRECT",
    "LARP_IGDEXT",
    "LARP_INTEL_CVV",
    "LARP_TYPED_ATOMIC64",
    "LARP_PLACE_AT_RESET",
    "CLANCY_MESH_WARM",
    "RAVANA_PAGER_EXACT",
    "RAVANA_WINDOWS_APART",
    "RAVANA_PC_HEAP_MB",
    "RAVANA_LEVEL_PACE",
    "RAVANA_LEAVE_SLICES",
    "RAVANA_FILLS_BEHIND_WRITES",
    "RAVANA_FILLS_OVER_TAKES",
    // Round 2 cross-lane zero-cache runtime env vars (W1, W3, W4A, W4B)
    "LARP_SHADOW_CLASSIFIER_EXT",
    "LARP_NATIVE_QUAD",
    "LARP_INTEL_LOW_SCRATCH",
    "LARP_BATTLEMAGE_RT_COPIES",
    "LARP_INTEL_FAMILY",
    "LARP_SPLIT_UNREAD",
    "LARP_DISCARD_ZERO",
    "LARP_S3_FAST_CLEAR",
    "LARP_TWIN_KEEP",
    "LARP_BUDGET_ZERO_AT_CLOSE",
    "LARP_LIST_TYPE_GUARD",
    "LARP_COPY_FIRST_FEED",
    "LARP_OBJECT_DEDUP",
    "LARP_WATER_CLEAR",
    "LARP_WIDE_SMALL",
    "LARP_RESOLVE_UPLOADS",
    "JAXE_RESOLVE_UPLOADS",
    "LARP_POOL_PACK",
    "LARP_UHD_PACK",
    "LARP_POOL_PACKED_APART",
    "LARP_RT_REFIT_LEASE",
    "LARP_RT_LEAF_OPAQUE",
    "LARP_RT_REHYDRATE_COMPACT",
    "LARP_RT_RECORD_SCRATCH",
    "LARP_RT_OMM",
    "LARP_RT_MEGAKERNEL",
    "LARP_PIX",
    "LARP_CAPTURE_FULL",
    "LARP_CAPTURE_FULLRES",
    "LARP_PRESENT_VSYNC",
    "LARP_VSYNC",
    "LARP_JOBPOOL_SCALE",
    "LARP_VEH_FREELIST_GUARD",
    "LARP_VEH_REALLOC_FREE",
    "LARP_WATER_DISTURBER_ORDER",
    "LARP_RECORD_READY",
    "LARP_JOIN_WAKE_PENDING",
    "LARP_MAIN_PRIO",
    "LARP_DS_PARITY",
    "LARP_XMA_RING_BOUNDS",
    "LARP_STORE_FLAGS_CACHE",
    "LARP_NO_LETTERBOX",
    "LARP_FLIGHT_RECORDER",
    "LARP_CS_SPIN_FLOOR",
    "LARP_SHADER_CERT",
    "LARP_SHADER_EPOCH_MANIFEST",
    "LARP_AMD_SKIP_LENS_PREPASS",
    "LARP_STORE_PROVENANCE",
    "LARP_BUG_REPORTS",
    "LARP_SPAWN_SPOT_FILE",
    "LARP_TOUR",
    "LARP_HEADLESS",
    "LARP_RT_SER",
    "LARP_WORK_GRAPHS",
    "LARP_REFLECTION_RATES",
    "LARP_FG_NOTICE",
    "LARP_DXCACHE_WARM",
    "LARP_DXCACHE_READAHEAD",
    // Cycle 7 & BuildWatch Wave 10 zero-cache runtime-only env vars
    "LARP_FAST_BUF_MIRROR",
    "LARP_STAGE_CACHE_WAYS",
    "LARP_SYNC_DECODE",
    "LARP_WAR_NO_ACCESS",
    "LARP_DISCARD_POISON",
    "LARP_DISCARD_CLASSIFY",
    "LARP_DISCARD_WHITELIST",
    "LARP_ASYNC_RESIDENT",
    "LARP_AGS",
    "LARP_FSR_CYBOMAN_PATH",
    "LARP_TITLEFIXES",
    "LARP_PSO_STALL_PRIORITY",
    "LARP_MIP_POOL_PRESSURE",
    "LARP_STAGING_KEEP_S",
    "LARP_AUTO_DETILE_BYTES",
    "LARP_TEARING",
    "LARP_FSR_VERSION",
    "LARP_DSTORAGE_OVERLAPPED",
    "LARP_DSTORAGE_UNBUFFERED",
    "LARP_SCOPED_SENDS",
    "LARP_XMEM_LARGE_PAGES",
    "LARP_RECOMP_BUILD_B",
    "LARP_COALESCE_LISTS",
    "LARP_BARRIER_GRAPH",
    "LARP_VM_BUDGET_MB",
    "LARP_HOST_RAM_FLOOR_MB",
    "LARP_VIEWS_TABLE_TRIM",
    "LARP_D3D_BG_CORES",
    // BuildWatch Wave 11 zero-cache runtime-only env vars (`LARP_FG_VBLANK_PACE` and
    // `LARP_HDR_*` are already covered by `LARP_FG_` / `LARP_HDR_` prefixes below;
    // `LARP_HEAT_HAZE` is now runtime-only via `apps/larp/src/effects.rs` `+0xAA_1290`, `FN2-INP.3`).
    "LARP_HEAT_HAZE",
    "LARP_POOL_ROOM",
    "LARP_VIEW_FINISH_GUARD",
    "LARP_INSTANCE_LIST_GUARD",
    "LARP_MOUSE_TURN_FREE",
    "LARP_EMPTY_CONSTANTS",
    "LARP_LOADED_DETILE",
    "LARP_BUFFER_SEQ_ISOLATE",
    "LARP_OPT_FEED_KEEP_UPLOAD",
    "LARP_FILLED_LEVELS",
    "LARP_DSTORAGE_STORE_ZLIB",
    "LARP_DSTORAGE_ZLIB_CAP_MB",
    "LARP_DSTORAGE_LOW_IO_PRIO",
    "LARP_DSTORAGE_MIP_NORMAL_PRIO",
    "LARP_DSTORAGE_TAIL_SMT",
    "LARP_XMA_PENDING",
    "LARP_OVERLAY_PAD_CHORD",
    "LARP_SDL",
    "LARP_MIXED_INPUT",
    "LARP_TRUEKEYS",
    "LARP_PAD_PARTIAL_TRIGGER",
    "LARP_PREFER_DUALSENSE",
    "LARP_DS_POLICE_RADIO",
    "LARP_DS_SPEAKER_GAIN_DB",
    "LARP_FOV_ZOOM",
    "LARP_ZOOM_SENS",
    "LARP_RT_COPY_DISJOINT",
    "LARP_RT_COMPACT_TITLE_SPILLS",
    "LARP_COPY_SLAB_REUSE",
    "LARP_COPY_SLAB_BUDGET_GATE",
    "LARP_KEEP_COMPUTE",
    "LARP_PSO_IDLE_HYDRATE",
    "LARP_XEFG_UI_MODE",
    "LARP_RR_HIT_DISTANCE",
    "LARP_DLSS_RR_SCALE",
    "LARP_DOF",
    "LARP_IA_DEDUP",
    "LARP_RT_GATHER_BARRIER",
    "LARP_RT_PRIMARY_ISOLATE",
    // Per-shader / runtime sibling-worker flags (`LARP_AMD_REPLACE_EXCLUDE` and
    // `LARP_COMMITTED_GUARD` are scoped via `shader_replace::entry_identity`;
    // `LARP_PHONE_SCREEN` is keyed per-shader via `by_hash::rules_for` -> `entry_scope`,
    // so none should bust the full warm manifest; `LARP_RT_SER` is already listed above).
    "LARP_AMD_REPLACE_EXCLUDE",
    "LARP_COMMITTED_GUARD",
    "LARP_PLACED_UNMAP_EVICT",
    "LARP_PHONE_SCREEN",
    // W11-1B-1 runtime-only host/allocator/submission switches (zero shader/PSO impact).
    "LARP_COMMAND_MEMORY",
    "LARP_BIND_SPARE_TRIM",
    "LARP_CARD_WAIT_BOUND_S",
    "LARP_SEND_AS_PREPARED",
    "LARP_SEND_AS_PREPARED_PARTS",
    "LARP_SENDPREP_PARTS",
    // V5-A6 / V5-A7 verified runtime-only pacing, display, present, submit, encode, HLE, and UI switches.
    "LARP_FRAME_AHEAD",
    "LARP_FRAME_PACING",
    "LARP_EVEN_PACING",
    "LARP_WAITABLE_LATENCY",
    "LARP_DISPLAY_MODE",
    "LARP_NO_TEARING",
    "LARP_PRESENT_QUEUE",
    "LARP_PRESENT_QUEUE_PARTS",
    "LARP_PRESENT_SIZE",
    "LARP_PRESENT_WAIT_MS",
    "LARP_FAST_PRESENT_SUBMIT",
    "LARP_D3D12_DRED",
    "LARP_CARD_CLOCK",
    "LARP_CARD_WAIT",
    "LARP_ANTILAG2",
    "LARP_ANTILAG2_FG",
    "LARP_PIX_CAPTURE_FRAME",
    "LARP_RENDERDOC_CAPTURE_FRAME",
    "LARP_PARALLEL_ENCODE_CHUNK",
    "LARP_PARALLEL_ENCODE_THRESHOLD",
    "LARP_PARALLEL_ENCODE_WEIGHT",
    "LARP_PARALLEL_ENCODE_WORKERS",
    "LARP_AHEAD_SELECTIVE_REBAR",
    "LARP_AHEAD_UNBLOCK_READBACKS",
    "LARP_HEAP_PASS_ASYNC",
    "LARP_HEAP_PASS_PAR",
    "LARP_HEAP_PASS_PREWARM",
    "LARP_D3D_BG_IDLE",
    "LARP_BG_THREAD_STATS",
    "LARP_SLOW_CALL_MS",
    "LARP_MID_HITCH_MS",
    "LARP_SYNC_LOG",
    "LARP_LITE_DIAG",
    "LARP_PHASE_LOG",
    "LARP_PHASE_AWARE_SPIN",
    "LARP_SYSDEP_EXACT_WAKE",
    "LARP_SYSDEP_LINKED_RECHECK",
    "LARP_SYSDEP_RENDER_PARK",
    "LARP_JOB_FUTEX",
    "LARP_RECOMP_CS_SPIN_CAP",
    "LARP_RECOMP_DIRECT_LIST",
    "LARP_RECOMP_TUPDATE_OPT",
    "LARP_DIRECT_TABLE_BRIDGE",
    "LARP_RAGE_REFCOUNT_PATCH",
    "LARP_RECOMP",
    "LARP_SUBMIT_COALESCE",
    "LARP_SUBMIT_COALESCE_ACROSS_SIGNALS",
    "LARP_ASYNC_SUBMIT",
    "LARP_ASYNC_COPY_SUBMIT",
    "LARP_ASYNC_UPLOAD_QUEUE",
    "LARP_STREAM_COPY_QUEUE",
    "LARP_AFTERMATH",
    "LARP_FSR4_INT8",
    "LARP_FSR_RR_VALIDATION",
    "LARP_WRONGGPU_MODEL_M",
    "LARP_DLSSG_UNLOCK",
    "LARP_MFG_UNLOCKER",
    "LARP_XESS_FG",
    "LARP_XESS_FG_UNCAPPED",
    "LARP_SL_BUFFERS",
    "LARP_SLFG_MATRICES",
    "LARP_STREAMLINE_LOG",
    "LARP_STREAMLINE_VERIFY",
    "LARP_MONITOR",
    "LARP_EXPOSURE",
    "LARP_SHARPENING",
    "LARP_SHARPENER",
    "LARP_SHARPEN_MODE",
    "LARP_HUD_PLACEMENT",
    "LARP_HUD_SCALE",
    "LARP_TEXTURE_DETAIL",
    "LARP_GRAPHICS",
    "LARP_FIRST_PERSON",
    "LARP_KEY_ICONS",
    "LARP_LANGUAGE",
    "LARP_EXIT_GAME",
    "LARP_CVV",
    "LARP_DS_BT_HAPTICS_GAIN_DB",
    "LARP_DS_HAPTICS",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_RUMBLE",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_SPEAKER",
    "LARP_DUALSENSE",
    "LARP_MOUSE_SENS",
    "LARP_MOUSE_INVERT_Y",
    "LARP_MOUSE_LINEAR_LOOK",
    "LARP_MOUSE_CAMERA_SENS",
    "LARP_WHEEL_SCROLL_INVERT",
    "LARP_ULTRAWIDE_LETTERBOX",
    "LARP_STRETCH",
    // Raw `LARP_HOST_NATIVE16` is mirrored via resolved `native_f16()` in
    // `translation_settings_for` (matching `shader_cache::host_profile_hash`).
    "LARP_HOST_NATIVE16",
    // Wave D Round 1 zero-cache runtime-only env vars (V5-D1..D5 & BuildWatch W11C++/W12A/W12C).
    "LARP_RECOMP_COLD_LOCKS",
    "LARP_RT_SCENE_GRAPH",
    "LARP_RT_RING_EXACT_UPLOAD",
    "LARP_RENDER_GRAPH_SPLIT",
    "LARP_MDEI_INLINE",
    "LARP_MDEI_PASS_HOIST",
    "LARP_DAG_OVERWRITE_ELIDE",
    "LARP_LINE_DIR",
    "LARP_RETIRE_HOLD_HEAPS",
    "LARP_RETIRE_HOLD",
    "LARP_RECOMP_READBACK",
    "LARP_BCPACK_SCALAR",
    "LARP_DESCRIPTOR_PARK",
    "LARP_XMEM_AWE",
    "LARP_SUBRENDER_WIDE_SLOTS",
    "LARP_DSTORAGE_PRIORITY",
    "LARP_VIEW_PROBE_BOUND",
    "RAVANA_JOIN_WATCH",
    "LARP_JOIN_WATCH",
    "LARP_LIGHTING_A1_SYNC",
    // Wave D Round 2 VD2-2 zero-cache runtime-only env vars (`LARP_AMD_SKIP_LENS_PREPASS`
    // and `LARP_SHADER_EPOCH_MANIFEST` are registered above).
    "LARP_DLSS_HISTORY_KEPT",
    "LARP_DLSS_MASK_COMBINE",
    "JAXE_XESS_FG_UNCAPPED",
    // Wave D Round 2 VD2-1 & VD2-3 zero-cache runtime-only env vars.
    "LARP_AMD_WHOLE_ALLOTMENTS",
    "RAVANA_AMD_WHOLE_ALLOTMENTS",
    "LARP_TEXHEAP_KEEP_EMPTY",
    "CLANCY_TEXHEAP_KEEP_EMPTY",
    "LARP_ALIAS_EVICT",
    "CLANCY_ALIAS_EVICT",
    "LARP_ALIAS_SHARE",
    "LARP_COMMIT_GIVE_BACK",
    "LARP_VRAM_TRIM",
    "LARP_BINK_PILLARBOX",
    "LARP_COMPILE_BANNER_MIN",
    "LARP_CRASH_EXIT_S",
    "LARP_DS_TRIGGER_VIBRATION",
    "LARP_EXPERIMENTAL_VIRTUAL_HUD",
    "LARP_FEED_ON_STALL",
    "LARP_FIRST_PERSON_FOV",
    "LARP_FIRST_PERSON_ON_FOOT",
    "LARP_FIRST_PERSON_VEHICLE",
    "LARP_NULL_GUARDS",
    "LARP_PARACHUTE_GUARD",
    "LARP_RECGUARD",
    "LARP_STALL_FEEDS",
    "LARP_WIDE_BARS",
    "RAVANA_VEHICLE_MENU",
    // V6 Batch 1 runtime-only env vars (`LARP_DAG_OVERWRITE_ELIDE` is listed above).
    "LARP_FRAME_AHEAD_ZERO_GUARD",
    "LARP_RT_TRANSIENT_POOL",
    "LARP_RT_COMPACT_PREBUILT",
    "LARP_WARM_BAD_RETRY",
    "LARP_WARM_BOOST",
    "LARP_DLSS_SANITIZE",
    "LARP_FSR_FG_PROXY",
    "LARP_SL_REFLEX_SLEEP",
    "LARP_REFLEX_MARKERS_ONLY",
    "LARP_XESS_FG_PACING",
    "LARP_SOFT_BLOOM",
    "LARP_SHADOW_RADIX",
    "LARP_FRAME_COMPILER",
    "LARP_GPU_DESC_PATCHER",
    "LARP_GPU_DESC_PATCHER_V2",
    "LARP_GPU_DESC_PATCHER_V2_COALESCE",
    "LARP_GPU_DESC_PATCHER_V2_BYPASS",
    "LARP_RT_MEGA_BINDLESS",
    "LARP_RT_BUILD_INDIRECT",
    "LARP_LINE_EBR",
    "LARP_RT_RETAINED_SOA",
    "LARP_SPSC_SUBMIT",
    "LARP_JIT_PACER",
    "LARP_JIT_PACER_MARGIN_US",
    "LARP_PTLAS",
    // V7 Stroke 1 (V7-A / Wave 14A / 14E / WL) zero-cache runtime-only env vars.
    "LARP_OMM_TIER0_OPAQUE",
    "LARP_RT_STABLE_TOPS",
    "LARP_RT_TLAS_GUARD",
    "LARP_DISCARD_READ_KEEP",
    "LARP_RR_GUIDE_LAYOUT",
    "LARP_MESH_1D_INDIRECT",
    "LARP_FG_PAUSE_IDLE",
    "LARP_FG_PLATFORM_RETRY",
    "LARP_TRY_CREATE_SRV",
    "LARP_HEAP_SMALL_16MB",
    "LARP_ZERO_LOOPS",
    "LARP_VTABLE_GUARD",
    "LARP_PAGER_YIELD",
    "LARP_DSTORAGE_RETRY_UNCACHED",
    "LARP_COMMIT_OOM_RETRY",
    "LARP_SEGMENT_TIGHT",
    "LARP_TITLE_PRIORITY_MAX",
    "LARP_GLASS_UNDER_WATER",
    "LARP_PHONE_EXPOSURE",
    "LARP_HDR_CALIBRATION",
    "LARP_WEATHER_CYCLE",
    "LARP_KEEP_IME",
    "LARP_IME_DETACH",
    "LARP_AIM_SENS",
    "LARP_SDL_THROTTLE",
    "LARP_EXPOSURE_SOFT",
    // V7 Stroke 2 (V7-L1 NoMesh + Wave 14C) runtime-only env vars.
    "LARP_DEPTH_READ_RECONCILE",
    "LARP_XESS_ALLOW_TEARING",
    "LARP_DRIVER_CACHE_RETRIM",
    "LARP_EARLY_COPY_UPLOAD",
    "LARP_AMD_APERTURE_LAND_AHEAD",
    "LARP_SHADOW_CRC_SKIP",
    "LARP_SAFE_LOADS",
    "LARP_SHED_DXIL",
    "LARP_PSO_FAMILY_PREFETCH",
    "LARP_TLS_FEED_LANES",
    "LARP_HEAPFEED_4K_STRIPE",
    "LARP_VIEW_SEQLOCK",
    "LARP_TEX_READY_OPT",
    "LARP_INTRA_LIST_TABLE_REUSE",
    "LARP_V2_BIND_ZERO_ALLOC",
    "LARP_SINGLES_AT_ONCE",
    "LARP_SPARE_NO_DOUBLE_CLEAR",
    "LARP_PRESENT_DEP_WAIT",
    "LARP_LAZY_DEPTH_UAV_TWIN",
    "LARP_RT_OPT_TRIO",
    "LARP_RT_COMPACT_SEGREGATE",
    "LARP_RT_SLIM",
    "LARP_RT_OFF_FREE",
    "LARP_REFLEX_CPU_SLEEP_AUTO",
    "LARP_RT_TILES_4MB",
    "LARP_SLIM_VRAM_RESERVE",
    "LARP_ALIAS_PACK_BEST",
    "LARP_DLSS_NR_SCALE",
    "LARP_XELL_SLEEP",
    "LARP_PSO_FIRST_BIND_LOCK",
    "LARP_FG_SPIN_US",
    "LARP_SLAB_HOLD_PRIORITY",
    "LARP_PAGING_SHED",
    "LARP_ALIAS_HEAP_MAX_MB",
    "LARP_PLACED_DROP_EVICT",
    "LARP_STREAM_KEEP_COMMIT",
    "LARP_CLZERO_SHARED_REGIONS",
    "LARP_CLZERO_REFRESH",
    "LARP_LIGHT_RECORDS",
    "LARP_ANISO_16",
    "LARP_FRAME_BATCH_RECOVERY",
    "LARP_SKIP_UNBUILT_RT",
    "LARP_RT_ORDER_POSITION_COPIES",
    "LARP_RT_MAX_BATCH",
    "LARP_RT_STAGE_POST_BUILD",
    "LARP_RT_FULL_TLAS",
    "LARP_XEFG_GPU_PACER",
    "LARP_FG_BACKEND",
    "LARP_RECOMP_TITLE_JOBS",
    "LARP_DSTORAGE_URGENT_ROADS",
    "LARP_DSTORAGE_DIRECT_PLAIN_MIP",
    "LARP_DSTORAGE_COMMIT_SCALE",
    "LARP_DSTORAGE_RETRY_ADLER",
    "LARP_MIP0_DETILE_ONCE",
    "LARP_OWN_SIZE_GRID",
    "LARP_CONSTANT_HEAP_WATCH",
    "LARP_LEGACY_BARY",
    "LARP_SKIP_SHADOW_MESH",
    "LARP_LEGACY_SKIP_GRASS",
    "LARP_NAN_SCRUB",
    // V7 Stroke 3 (Wave 14C remaining + V7-A6) runtime-only env vars.
    "LARP_RT_DROP_NEUTRAL_BUF",
    "LARP_DLSS_FG_PRECREATE",
    "LARP_WARM_RAM_GATE",
    "LARP_ONEWRITER",
    "LARP_INDIRECT_SINGLE_RECORD",
    "LARP_DESC_HEAP_SHARDS",
    "LARP_PATTERNS_HASH_WIDE",
    "LNX_TEX_BLOCK_MB",
    // V7 Stroke 4 (Wave V7-E1..E6) zero-cache runtime-only env vars.
    "LARP_POD_FRAME_COMPILER",
    "LARP_POD_SKIP_WORKER_COM",
    "LARP_LOCKFREE_QUEUE_RINGS",
    "LARP_RG_CROSS_LIST",
    "LARP_RG_ASYNC_OVERLAP",
    "LARP_DESC_PATCHER_SKIP_CPU_MIRROR",
    "LARP_REBAR_DESC_RING",
    "LARP_P78_RETAINED_SOA",
    "LARP_RENDER_GATED_PACER",
    "LARP_WAITABLE_TEARING",
    "LARP_REFLEX_MIN_QUEUE_TIME",
    "LARP_UNIFIED_WORK_POOL",
    "LARP_CHASE_LEV_POOL",
    "LARP_RECORDER_CAP_LIFT",
    "LARP_GPU_DECOMP",
    "LARP_IORING_V3",
    // V7 Stroke 5 (HA-PF1) zero-cache runtime-only env var.
    "LARP_ENCODE_PLACEMENT",
    // Wave 17 runtime-only switches (`LARP_TITLE_WATCHDOG` listed above;
    // `LARP_AUDIO_MMCSS` has no literal env read and is covered by `LARP_AUDIO_`;
    // `LARP_FRAME_WARP_REACH` has no literal env read; `LARP_FRAME_WARP_MAX_DEG` is active).
    "LARP_SCRIPT_GUARD",
    "LARP_MOUSE_RAW_BATCH",
    "LARP_FRAME_BATCH_POOL",
    "LARP_DSTORAGE_BARRIER_PRIO",
    "LARP_DSTORAGE_SHIELD",
    "LARP_STREAM_SCORE",
    "LARP_DSTORAGE_ZLIB_RECLAIM",
    "LARP_COMPACT_TEXTURES",
    "LARP_CACHE_GC",
    "LARP_CACHE_GC_GRACE_DAYS",
    "LARP_RESIDENCY_IDLE_LOW",
    "LARP_STREAM_SPEED_RULE",
    "LARP_RR_WATER",
    "LARP_FRAME_WARP",
    "LARP_FRAME_WARP_MAX_DEG",
    "LARP_SNAPSHOT_SCATTER",
    "LARP_UW_MAP",
    "LARP_AUDIO_BUFFER_MS",
    "LARP_RR_RAW",
    "LARP_QUARANTINE_CAP",
    "LARP_RR_STANDBY",
    "LARP_DLSS_JITTER_32",
    "LARP_CULL_AREA_FIX",
    "LARP_COLOR_FILTER",
    "LARP_TEXTURE_SHARPNESS",
    "LARP_WALK_SCALE",
    "LARP_PHONE_TOUCH",
    "LARP_PANEL_ADVANCED_INFO",
    "LARP_HEAPFEED_L0_DIRECT",
    "LARP_DIRECT_GRAPHICS_HEAP",
    "LARP_PAGER_DECOMMIT_GPU_ONLY",
    "LARP_PIECES_INTERVAL_DEDUP",
    "LARP_DECOMMIT_GEOMETRY",
    // FullNativeV2 Phase 1–3 runtime-only & verifier flags (zero shader-cache impact).
    "LARP_VIRTUAL_MIPS",
    "LARP_RG_TRANSIENT_ALIAS",
    "LARP_BINK_TIER2",
    "LARP_VERIFY_FLUSH",
    "LARP_RT_SOA_VERIFY",
    "LARP_WATCH_VERIFY",
    "LARP_WATCH_RETIRE",
    "LARP_READBACK_AUDIT",
    "LARP_EXPLICIT_READBACK_RINGS",
    "LARP_STREAM_PREWARM",
    "LARP_ASK_WHY",
    "LARP_KB_THROTTLE_RAMP",
    // A1/A4/B3/B4 unified manifest runtime-only controls (zero shader-codegen impact).
    "LARP_WARM_BG_GFX",
    "LARP_SAMPLER_PROBES",
    "LARP_D3DSCACHE_WARM_TRACK",
    "LARP_ADAPTER",
    "LARP_CRASH_DUMP",
    "LARP_D3D12_DEBUG",
    "LARP_D3D12_GBV",
    "LARP_GPU_TIMING",
    "LARP_HOST_NAME",
    "LARP_DSTORAGE_STAGING_MB",
    "LARP_DSTORAGE_WORKERS",
    "LARP_RAM_BUDGET_MB",
    "LARP_LOW_VRAM",
    "LARP_UMA_MODE",
    "LARP_FAST_PLAY_BASE",
    "LARP_TLS_DIRECT",
    "LARP_MAP_MOUSE",
    "LARP_TRAINER",
    "LARP_DLSS_NR",
    "LARP_SERIES_S_MIP_BIAS_UPSCALER",
    "LARP_PIN_SYMMETRIC",
    "LARP_CARD_STALL_REMOVE",
    "LARP_FRESH_DISCARD",
    "LARP_RECENT_RUNS",
    "LARP_PRECOMPILE_POISON_GUARD",
    "LARP_RT_DIRTY_LIVE_TABLE",
];

const RUNTIME_ONLY_PREFIXES: &[&str] = &[
    "LARP_W4_",
    "LARP_PRELOAD_",
    "LARP_LOG_",
    "LARP_BENCH_",
    "LARP_NATIVE_",
    "LARP_PARITY_",
    "LARP_CAPTURE_",
    "LARP_REFLEX_",
    "LARP_APU_",
    "LARP_DSP_",
    "LARP_AUDIO_",
    "LARP_SKIP_",
    "LARP_FG_",
    "LARP_MODS_",
    "LARP_SAVES_",
    "LARP_DATA_",
    "LARP_HDR_",
    "LARP_FSR_REACTIVE_",
    "LARP_RT_OMM_",
    "LARP_CONTIGUOUS_",
    "LARP_DLSS_NR_",
];

const PLACES: &[&str] = &[
    "LARP_GAME_DIR",
    "LARP_DATA_DIR",
    "LARP_CACHE_DIR",
    "LARP_PIPELINE_CACHE_DIR",
    "LARP_SAVES_DIR",
    "LARP_F10_SYNC_PATH",
    "LARP_CAPTURE",
    "LARP_INPUT_SCRIPT",
    "LARP_CONTROLS_INI",
    "LARP_DLSS_PATH",
    "LARP_FSR_PATH",
    "LARP_FSR4_INT8_PATH",
    "LARP_XESS_PATH",
    "LARP_DITTOSR_PATH",
    "LARP_STREAMLINE_DIR",
    "LARP_SDL_PATH",
    "LARP_MFG_UNLOCKER_DLL",
    "LARP_WRONGGPU_PATH",
    "LARP_DLSSG_HOST_PATH",
    "LARP_IGDEXT_PATH",
    "LARP_AGS_PATH",
    "LARP_AFTERMATH_PATH",
    "LARP_SETTINGS_PATH",
    "LARP_STREAMLINE_PATH",
    "LARP_SKODAR_PATH",
    "LARP_NR",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(raw) = value else { return Mode::On };
    let lowered = raw.to_string_lossy().trim().to_ascii_lowercase();
    match lowered.as_str() {
        "" | "1" | "on" | "true" | "yes" => Mode::On,
        "0" | "off" | "false" | "no" => Mode::Off,
        "verify" => Mode::Verify,
        other => {
            tracing::warn!(value = other, "LARP_WARM_MANIFEST: unrecognized value, using on");
            Mode::On
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    Normal,
    Skip,
    Verify,
}

pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], ([u8; 16], [u8; 16])>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    state: RwLock<State>,
}

struct State {
    entries: Entries,
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
static FLUSHING: Mutex<()> = Mutex::new(());

fn state_read(loaded: &Loaded) -> std::sync::RwLockReadGuard<'_, State> {
    loaded.state.read().unwrap_or_else(|e| e.into_inner())
}

fn state_write(loaded: &Loaded) -> std::sync::RwLockWriteGuard<'_, State> {
    loaded.state.write().unwrap_or_else(|e| e.into_inner())
}

/// Reads the warm manifest for this build (`make::listed` / `make::precompile`).
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    let path = identity_path(dir, &identity);
    let disk = load_from_dir(dir, &identity);
    let entries = disk.entries;
    let source = disk.source;
    let count = entries.len();
    // Migrate non-empty legacy single-file manifests into their per-identity
    // file on next flush without clobbering legacy `warm-manifest-v2.bin`.
    let dirty = source == DiskSource::Legacy && count > 0;
    let loaded = Loaded { mode, path, identity, state: RwLock::new(State { entries, dirty }) };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            source = source.label(),
            ?mode,
            ms,
            "pipeline warm manifest: loaded, cached warm pipelines pass over undescribed"
        );
    } else if source == DiskSource::Stale {
        tracing::info!(
            ?mode,
            ms,
            "pipeline warm manifest: none for this build, driver or settings; other identities' manifests kept, writing a new one"
        );
    } else {
        tracing::debug!(file = source.label(), ?mode, ms, "pipeline warm manifest: no entries");
    }
}

pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

pub(crate) fn has_unsaved() -> bool {
    MANIFEST.get().is_some_and(|loaded| state_read(loaded).dirty)
}

pub(crate) fn expected(key: &str, scope: [u8; 16]) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let &(stored_scope, name) = state_read(loaded).entries.get(&key)?;
    (stored_scope == scope).then(|| to_hex(&name))
}

/// Fast O(1) presence test in the active-fingerprint warm manifest (used by
/// `precompile::ScopeHold::compiled` to avoid decoding `GraphicsState` for
/// records not present in the current build's manifest).
pub(crate) fn contains_key(key: &str) -> bool {
    let Some(loaded) = MANIFEST.get() else {
        return false;
    };
    let Some(key) = hex16(key) else {
        return false;
    };
    state_read(loaded).entries.contains_key(&key)
}

/// Returns sorted, deduplicated 16-byte on-disk blob keys recorded in the loaded
/// warm manifest for `pipeline_keys` (used by `blobs::warm_driver_blobs` in `Early` mode).
pub(super) fn blob_keys_for(pipeline_keys: &std::collections::HashSet<String>) -> Vec<[u8; 16]> {
    let Some(loaded) = MANIFEST.get() else {
        return Vec::new();
    };
    let state = state_read(loaded);
    let mut out = Vec::with_capacity(pipeline_keys.len().min(state.entries.len()));
    for key in pipeline_keys {
        if let Some(raw) = hex16(key)
            && let Some(&(_, blob_name)) = state.entries.get(&raw)
        {
            out.push(blob_name);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns sorted, deduplicated 16-byte on-disk blob keys recorded anywhere in
/// the loaded active build's warm manifest so `LibShardVault` GC never deletes
/// full-catalog shards belonging to the current build.
pub(super) fn all_blob_keys() -> Vec<[u8; 16]> {
    let Some(loaded) = MANIFEST.get() else {
        return Vec::new();
    };
    let state = state_read(loaded);
    let mut out: Vec<[u8; 16]> = state.entries.values().map(|&(_, blob_name)| blob_name).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns whether raw 16-byte `pipeline_key` already has an entry recorded in
/// the loaded warm manifest (used by `make::prewarm_for_hashes` deduplication).
pub(super) fn has_entry(pipeline_key: &[u8; 16]) -> bool {
    let Some(loaded) = MANIFEST.get() else {
        return false;
    };
    state_read(loaded).entries.contains_key(pipeline_key)
}

pub(crate) fn note(key: &str, scope: [u8; 16], name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    if !run_own {
        // Lock-free fast check under shared read lock when already recorded with same scope & blob name.
        if let (Some(k), Some(n)) = (hex16(key), name.as_deref().and_then(hex16))
            && state_read(loaded).entries.get(&k) == Some(&(scope, n))
        {
            return;
        }
    }
    let mut state = state_write(loaded);
    if described_into(&mut state.entries, key, scope, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

fn described_into(
    entries: &mut Entries,
    key: &str,
    scope: [u8; 16],
    name: Option<&str>,
    run_own: bool,
) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, scope, name))
}

fn note_into(entries: &mut Entries, key: &str, scope: [u8; 16], name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, (scope, name)) != Some((scope, name))
}

pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    if !state_read(loaded).entries.contains_key(&key) {
        return;
    }
    let mut state = state_write(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: entry mismatch (LARP_WARM_MANIFEST=verify), replacing"
        );
    }
    false
}

fn save_to_path(
    path: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; 16], [u8; 16])>,
    max_kept: usize,
) -> io::Result<()> {
    let bytes = encode(identity, entries);
    write_whole(path, &bytes)?;
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        prune_manifests(dir, path, max_kept);
    }
    Ok(())
}

pub(crate) fn flush() -> Option<io::Result<usize>> {
    let loaded = MANIFEST.get()?;
    let result = flush_loaded(loaded, MAX_MANIFESTS);
    if !matches!(result, Some(Err(_))) && !state_read(loaded).dirty {
        let _ = crate::cache_gc::startup_drained();
        if crate::cache_gc::ready() {
            super::blobs::schedule_cache_gc(&loaded.path, decode_for_gc, write_whole, |_| {});
        }
    }
    result
}

fn flush_loaded(loaded: &Loaded, max_kept: usize) -> Option<io::Result<usize>> {
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16], [u8; 16])> = {
        let mut state = state_write(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, (s, n))| (*k, *s, *n)).collect()
    };
    let count = entries.len();
    match save_to_path(&loaded.path, &loaded.identity, entries, max_kept) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state_write(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

#[cfg(test)]
fn save_to_dir(
    dir: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; 16], [u8; 16])>,
    max_kept: usize,
) -> io::Result<()> {
    save_to_path(&identity_path(dir, identity), identity, entries, max_kept)
}

fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let mut entries = Entries::new();
    for record in bytes[HEADER..].chunks_exact(RECORD) {
        let key: [u8; 16] = record[0..16].try_into().ok()?;
        let scope: [u8; 16] = record[16..32].try_into().ok()?;
        let name: [u8; 16] = record[32..48].try_into().ok()?;
        entries.insert(key, (scope, name));
    }
    Some(entries)
}

fn decode_for_gc(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<HashMap<[u8; 16], [u8; 16]>> {
    decode(bytes, identity).map(|entries| entries.into_iter().map(|(k, (_, name))| (k, name)).collect())
}

fn encode(identity: &[u8; IDENTITY], mut entries: Vec<([u8; 16], [u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    for (key, scope, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&scope);
        bytes.extend_from_slice(&name);
    }
    bytes
}

fn encode_shard(identity: &[u8; IDENTITY], entries: &[([u8; 16], [u8; 16], [u8; 16])]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(SHARD_MAGIC);
    bytes.extend_from_slice(identity);
    for &(key, scope, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&scope);
        bytes.extend_from_slice(&name);
    }
    bytes
}

fn decode_shard(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Vec<([u8; 16], [u8; 16], [u8; 16])>> {
    if bytes.len() < HEADER || &bytes[..SHARD_MAGIC.len()] != SHARD_MAGIC || bytes[SHARD_MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let body = &bytes[HEADER..];
    if body.len() % RECORD != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() / RECORD);
    for record in body.chunks_exact(RECORD) {
        let key: [u8; 16] = record[0..16].try_into().ok()?;
        let scope: [u8; 16] = record[16..32].try_into().ok()?;
        let name: [u8; 16] = record[32..48].try_into().ok()?;
        out.push((key, scope, name));
    }
    Some(out)
}

/// Writes an atomic offline-precompile warm-manifest shard into `dir` so
/// concurrent worker processes populate `warm-manifest-v2` without clobbering
/// one another. Parent merges shards cleanly via [`merge_shards`].
pub(crate) fn write_shard(
    dir: &Path,
    tag: &str,
    entries: &[([u8; 16], [u8; 16], [u8; 16])],
) -> io::Result<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let Some(identity) = MANIFEST.get().map(|l| l.identity).or_else(|| identity_now(dir)) else {
        return Ok(0);
    };
    let path = dir.join(format!("{SHARD_PREFIX}{tag}{SHARD_SUFFIX}"));
    let bytes = encode_shard(&identity, entries);
    write_whole(&path, &bytes)?;
    Ok(entries.len())
}

/// Merges all `warm-manifest.shard-*.bin` files in `dir` matching the current
/// build/driver/env identity into `warm-manifest-v2-<id>.bin` and removes the
/// consumed shard files. Stale shards from other identities are removed cleanly.
pub(crate) fn merge_shards(dir: &Path) -> io::Result<usize> {
    if parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref()) == Mode::Off {
        return Ok(0);
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let mut shard_paths = Vec::new();
    for entry in rd.flatten() {
        let Ok(name) = entry.file_name().into_string() else { continue };
        if name.starts_with(SHARD_PREFIX) && name.ends_with(SHARD_SUFFIX) {
            shard_paths.push(entry.path());
        }
    }
    if shard_paths.is_empty() {
        return Ok(0);
    }
    let Some(identity) = MANIFEST.get().map(|l| l.identity).or_else(|| identity_now(dir)) else {
        return Ok(0);
    };
    let mut disk = load_from_dir(dir, &identity);
    let mut merged = 0usize;
    let mut dirty = false;
    let mut to_remove = Vec::new();
    for path in shard_paths {
        match std::fs::read(&path) {
            Ok(bytes) => match decode_shard(&bytes, &identity) {
                Some(recs) => {
                    for (k, s, n) in recs {
                        if disk.entries.insert(k, (s, n)) != Some((s, n)) {
                            dirty = true;
                        }
                        merged += 1;
                    }
                    to_remove.push(path);
                }
                None => {
                    // Remove finished shard from a superseded identity/corrupt tail so it cannot linger forever.
                    to_remove.push(path);
                }
            },
            Err(e) => {
                tracing::debug!(error = %e, path = %path.display(), "pipeline warm manifest: shard unreadable");
            }
        }
    }
    if dirty {
        let out: Vec<([u8; 16], [u8; 16], [u8; 16])> =
            disk.entries.iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
        let path = identity_path(dir, &identity);
        save_to_path(&path, &identity, out, MAX_MANIFESTS)?;
        if let Some(loaded) = MANIFEST.get()
            && loaded.identity == identity
        {
            let mut state = state_write(loaded);
            state.entries = disk.entries;
            state.dirty = false;
        }
    }
    for path in to_remove {
        let _ = std::fs::remove_file(&path);
    }
    if merged > 0 {
        tracing::info!(merged, dir = %dir.display(), "pipeline warm manifest: merged offline precompile shards");
    }
    Ok(merged)
}

/// Parses a 32-hex-digit string into raw 16 bytes (exposed for `pipeline::precompile`).
pub(super) fn parse_key16(text: &str) -> Option<[u8; 16]> {
    hex16(text)
}

fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let base = path.file_name().and_then(|n| n.to_str()).unwrap_or(FILE);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{base}.{}.{seq}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| rename_retried(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// AV-safe rename with short exponential backoff (`25/50/100 ms`, `26-mandy 1520c8932`, W9A+-7).
pub(super) fn rename_retried(from: &Path, to: &Path) -> io::Result<()> {
    let delays_ms = [25u64, 50, 100];
    let mut attempt = 0usize;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < delays_ms.len() && is_transient_rename_err(&e) => {
                std::thread::sleep(std::time::Duration::from_millis(delays_ms[attempt]));
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

fn is_transient_rename_err(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

#[derive(Clone)]
struct Parts {
    dir: Vec<u8>,
    sources: [u8; 32],
    translation: [u8; 32],
    diagnostics: bool,
    driver: Option<u32>,
    blackwell: bool,
    sm_6_10: bool,
    dxr12_ser: bool,
    samplers: Vec<u8>,
    modules: [Vec<u8>; 2],
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.sources);
        part(&self.translation);
        part(&[u8::from(self.diagnostics), u8::from(self.sm_6_10), u8::from(self.dxr12_ser)]);
        let mut driver = vec![u8::from(self.driver.is_some())];
        driver.extend_from_slice(&self.driver.unwrap_or(0).to_le_bytes());
        driver.push(u8::from(self.blackwell));
        part(&driver);
        part(&self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// Deterministic build-time fingerprint of the pipeline/shader source closure,
/// build config, and `rustc` version (`crates/larp-gpu/build.rs`), replacing
/// whole-exe hashing so non-pipeline CPU/HLE rebuilds keep warm manifests valid.
fn pipeline_sources_fingerprint() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(env!("LARP_PIPELINE_SOURCES").as_bytes());
    h.update(b"\0");
    h.update(env!("LARP_BUILD_CONFIG").as_bytes());
    h.update(b"\0");
    h.update(env!("LARP_RUSTC_VERSION").as_bytes());
    *h.finalize().as_bytes()
}

fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    // Ensure HDR join settings are latched before hashing any per-entry scopes or settings.
    let _ = crate::hdr::hdr_enabled();
    let host = crate::host::host();
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        sources: pipeline_sources_fingerprint(),
        translation: translation_settings(),
        diagnostics: cfg!(feature = "diagnostics"),
        driver: host.and_then(|h| h.nvidia_driver_version()),
        blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        sm_6_10: crate::shader_replace::triangle_positions_supported(),
        dxr12_ser: crate::shader_replace::dxr12_ser_supported(),
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    Some(parts.identity())
}

/// Mirrors EVERY translation input in `crate::shader_cache::build()` so any
/// compiler/GPU capability/switch change invalidates the manifest cleanly.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::indirection_table_enabled())]);
    hash.update(&larp_shader::emit::target_shader_model().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&float_bits.to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&[u8::from(larp_shader::emit::host_amd())]);
    hash.update(&[u8::from(larp_shader::emit::host_rdna2())]);
    if larp_shader::emit::sites::host_no_rt() {
        hash.update(b"sites_host_no_rt");
    }
    if larp_shader::emit::host_amd() || larp_shader::emit::amd::on() {
        hash.update(b"amd_policy=");
        hash.update(&[larp_shader::emit::amd::host() as u8]);
        hash.update(larp_shader::emit::amd::source().as_bytes());
    }
    hash.update(&[u8::from(larp_shader::emit::host_native_16bit())]);
    if larp_shader::emit::native_f16() {
        hash.update(b"native_f16");
    }
    hash.update(&[u8::from(larp_shader::emit::dxc_opt_active())]);
    if larp_shader::emit::dxc_opt_active()
        && let Some(fp) = larp_shader::emit::dxc_opt_fingerprint()
    {
        hash.update(b"dxc_opt_fp=");
        hash.update(&fp);
    }
    hash.update(&[
        u8::from(larp_shader::emit::hpairs::level() == larp_shader::emit::hpairs::Level::On),
        u8::from(larp_shader::emit::host_native_float()),
    ]);
    if let Some(key) = larp_shader::emit::structured_exits_key() {
        hash.update(b"structured_exits=");
        hash.update(key.as_bytes());
    }
    if larp_shader::emit::ps_keep_waterfall_enabled() {
        hash.update(b"ps_keep_waterfall");
    }
    if larp_shader::emit::scene_opt_enabled() {
        hash.update(b"scene_opt");
    }
    if larp_shader::emit::exchange_pair_enabled() {
        hash.update(b"exchange_pair");
    }
    if let Some(key) = larp_shader::emit::no_live_quads_key() {
        hash.update(b"no_live_quads=");
        hash.update(key.as_bytes());
    }
    if let Some(key) = larp_shader::emit::kills_go_on_key() {
        hash.update(b"kills_go_on=");
        hash.update(key.as_bytes());
    }
    let heap_nu = larp_shader::emit::heap_nonuniform_programs();
    hash.update(&(heap_nu.len() as u64).to_le_bytes());
    for h in heap_nu {
        hash.update(&h.to_le_bytes());
    }
    hash.update(&[
        u8::from(larp_shader::emit::heap_first_lane()),
        u8::from(larp_shader::emit::repeated_tests_enabled()),
        u8::from(larp_shader::emit::join_edges()),
        u8::from(larp_shader::emit::postfx_grid_enabled()),
        // Scoped per-shader via `by_hash::rules_for` (tag 12) -> `entry_scope_for` +
        // `created::emit_rules_stamp`; constant `0u8` keeps existing warm manifests intact.
        0u8,
    ]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    crate::shader_cache::hash_active_switches(&mut hash, false);
    *hash.finalize().as_bytes()
}

fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: terminated string; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: module handle and buffer of length ROOM.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

fn module_bytes(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !PLACES.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| affects_blobs(key))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_decode_and_warm_decision() {
        let id = [0x5Au8; 32];
        let k1 = hex16("0123456789abcdef0123456789abcdef").unwrap();
        let s1 = [0xA5u8; 16];
        let n1 = hex16("fedcba9876543210fedcba9876543210").unwrap();
        let mut bytes = encode(&id, vec![(k1, s1, n1)]);
        bytes.extend_from_slice(&[0xFF; 7]); // torn tail ignored
        let decoded = decode(&bytes, &id).unwrap();
        assert_eq!(decoded.get(&k1), Some(&(s1, n1)));
        assert!(decode(&bytes, &[0x11; 32]).is_none());

        // Per-pipeline entry_scope mismatch must reject stale blob even when key matches.
        let mut entries = Entries::new();
        assert!(described_into(&mut entries, "0123456789abcdef0123456789abcdef", s1, Some("fedcba9876543210fedcba9876543210"), false));
        assert_eq!(entries.get(&k1), Some(&(s1, n1)));
        let s2 = [0x3Cu8; 16];
        assert!(entries.get(&k1).is_some_and(|&(stored, _)| stored != s2));
        assert!(described_into(&mut entries, "0123456789abcdef0123456789abcdef", s2, Some("fedcba9876543210fedcba9876543210"), false));
        assert_eq!(entries.get(&k1), Some(&(s2, n1)));

        assert_eq!(warm_decision(Mode::On, true, true, true), Warm::Skip);
        assert_eq!(warm_decision(Mode::Verify, true, true, true), Warm::Verify);
        assert_eq!(warm_decision(Mode::On, true, true, false), Warm::Normal);
        assert_eq!(warm_decision(Mode::Off, true, true, true), Warm::Normal);
        assert_eq!(warm_decision(Mode::On, false, true, true), Warm::Normal);
    }

    #[test]
    fn runtime_only_and_float_mode_affect_identity_properly() {
        assert!(!affects_blobs(OsStr::new("LARP_WARM")));
        assert!(!affects_blobs(OsStr::new("LARP_CONTROLS")));
        assert!(!affects_blobs(OsStr::new("LARP_SUBRENDER_WORKERS")));
        assert!(!affects_blobs(OsStr::new("LARP_CACHE_DIR")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH")));
        assert!(!affects_blobs(OsStr::new("LARP_CAPTURE_HUDLESS")));
        assert!(!affects_blobs(OsStr::new("LARP_CAPTURE_BURST")));
        assert!(!affects_blobs(OsStr::new("LARP_RESOLUTION")));
        assert!(!affects_blobs(OsStr::new("LARP_UPSCALER_SCALE")));
        assert!(!affects_blobs(OsStr::new("LARP_PERF_OVERLAY")));
        assert!(!affects_blobs(OsStr::new("LARP_OVERLAY_THEME")));
        assert!(!affects_blobs(OsStr::new("LARP_LOOSE_WINDOW_KB")));
        assert!(!affects_blobs(OsStr::new("LARP_PROACTIVE_WAKE")));
        assert!(!affects_blobs(OsStr::new("LARP_GPU_DETILE")));
        assert!(affects_blobs(OsStr::new("LARP_GLOBAL_ROOT_SIG")));
        assert!(affects_blobs(OsStr::new("LARP_DISTANT_RT_SHADOWS")));
        assert!(affects_blobs(OsStr::new("LARP_SHADER_REPLACE")));
        assert!(!affects_blobs(OsStr::new("LARP_HEAT_HAZE")), "LARP_HEAT_HAZE is live via effects.rs (+0xAA_1290), zero shader-cache impact");
        for var in [
            "LARP_SHADOW_CLASSIFIER_EXT",
            "LARP_NATIVE_QUAD",
            "LARP_INTEL_LOW_SCRATCH",
            "LARP_BATTLEMAGE_RT_COPIES",
            "LARP_INTEL_FAMILY",
            "LARP_SPLIT_UNREAD",
            "RAVANA_FILLS_BEHIND_WRITES",
            "RAVANA_FILLS_OVER_TAKES",
            "LARP_DISCARD_ZERO",
            "LARP_S3_FAST_CLEAR",
            "LARP_TWIN_KEEP",
            "LARP_BUDGET_ZERO_AT_CLOSE",
            "LARP_LIST_TYPE_GUARD",
            "LARP_COPY_FIRST_FEED",
            "LARP_OBJECT_DEDUP",
            "LARP_WATER_CLEAR",
            "LARP_WIDE_SMALL",
            "LARP_RESOLVE_UPLOADS",
            "JAXE_RESOLVE_UPLOADS",
            "LARP_POOL_PACK",
            "LARP_RT_REFIT_LEASE",
            "LARP_RT_LEAF_OPAQUE",
            "LARP_RT_REHYDRATE_COMPACT",
            "LARP_RT_RECORD_SCRATCH",
            "LARP_RT_OMM",
            "LARP_RT_MEGAKERNEL",
            "LARP_PIX",
            "LARP_CAPTURE_FULL",
            "LARP_CAPTURE_FULLRES",
            "LARP_PRESENT_VSYNC",
            "LARP_VSYNC",
            "LARP_COMMIT_PRESSURE",
            "LARP_RT_SER",
            "LARP_WORK_GRAPHS",
            "LARP_REFLECTION_RATES",
            "LARP_FG_NOTICE",
            "LARP_FAST_BUF_MIRROR",
            "LARP_STAGE_CACHE_WAYS",
            "LARP_SYNC_DECODE",
            "LARP_WAR_NO_ACCESS",
            "LARP_DISCARD_POISON",
            "LARP_DISCARD_CLASSIFY",
            "LARP_DISCARD_WHITELIST",
            "LARP_ASYNC_RESIDENT",
            "LARP_AGS",
            "LARP_FSR_CYBOMAN_PATH",
            "LARP_TITLEFIXES",
            "LARP_PSO_STALL_PRIORITY",
            "LARP_MIP_POOL_PRESSURE",
            "LARP_STAGING_KEEP_S",
            "LARP_AUTO_DETILE_BYTES",
            "LARP_D3D_BG_CORES",
            "LARP_DSTORAGE_UNBUFFERED",
            "LARP_SCOPED_SENDS",
            "LARP_XMEM_LARGE_PAGES",
            "LARP_RECOMP_BUILD_B",
            "LARP_COALESCE_LISTS",
            "LARP_BARRIER_GRAPH",
            "LARP_VM_BUDGET_MB",
            "LARP_POOL_ROOM",
            "LARP_VIEW_FINISH_GUARD",
            "LARP_INSTANCE_LIST_GUARD",
            "LARP_MOUSE_TURN_FREE",
            "LARP_EMPTY_CONSTANTS",
            "LARP_LOADED_DETILE",
            "LARP_BUFFER_SEQ_ISOLATE",
            "LARP_OPT_FEED_KEEP_UPLOAD",
            "LARP_FILLED_LEVELS",
            "LARP_DSTORAGE_STORE_ZLIB",
            "LARP_DSTORAGE_ZLIB_CAP_MB",
            "LARP_DSTORAGE_LOW_IO_PRIO",
            "LARP_DSTORAGE_MIP_NORMAL_PRIO",
            "LARP_DSTORAGE_TAIL_SMT",
            "LARP_XMA_PENDING",
            "LARP_OVERLAY_PAD_CHORD",
            "LARP_SDL",
            "LARP_MIXED_INPUT",
            "LARP_TRUEKEYS",
            "LARP_PAD_PARTIAL_TRIGGER",
            "LARP_PREFER_DUALSENSE",
            "LARP_DS_POLICE_RADIO",
            "LARP_DS_SPEAKER_GAIN_DB",
            "LARP_FOV_ZOOM",
            "LARP_ZOOM_SENS",
            "LARP_RT_COPY_DISJOINT",
            "LARP_RT_COMPACT_TITLE_SPILLS",
            "LARP_COPY_SLAB_REUSE",
            "LARP_COPY_SLAB_BUDGET_GATE",
            "LARP_KEEP_COMPUTE",
            "LARP_PSO_IDLE_HYDRATE",
            "LARP_XEFG_UI_MODE",
            "LARP_RR_HIT_DISTANCE",
            "LARP_DLSS_RR_SCALE",
            "LARP_DOF",
            "LARP_IA_DEDUP",
            "LARP_RT_GATHER_BARRIER",
            "LARP_RT_PRIMARY_ISOLATE",
            "LARP_AMD_REPLACE_EXCLUDE",
            "LARP_COMMITTED_GUARD",
            "LARP_PLACED_UNMAP_EVICT",
            "LARP_PHONE_SCREEN",
            "LARP_COMMAND_MEMORY",
            "LARP_BIND_SPARE_TRIM",
            "LARP_CARD_WAIT_BOUND_S",
            "LARP_SEND_AS_PREPARED",
            "LARP_SEND_AS_PREPARED_PARTS",
            "LARP_SENDPREP_PARTS",
            "LARP_HOST_NATIVE16",
            "LARP_FG_VBLANK_PACE",
            "LARP_HDR_WHITE_CLIP",
            "LARP_HDR_DITHER",
            "LARP_AMBIENT_RED_SCRUB",
            "LARP_CS_SPIN_FLOOR",
            "LARP_NO_LETTERBOX",
            "LARP_FLIGHT_RECORDER",
            "LARP_FRAME_AHEAD",
            "LARP_FRAME_PACING",
            "LARP_EVEN_PACING",
            "LARP_WAITABLE_LATENCY",
            "LARP_DISPLAY_MODE",
            "LARP_D3D12_DRED",
            "LARP_ANTILAG2",
            "LARP_PARALLEL_ENCODE_WORKERS",
        ] {
            assert!(!affects_blobs(OsStr::new(var)), "{var} must be zero-cache runtime-only");
        }
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
    }

    /// Scans a Rust source file for quoted uppercase env-var-like string literals
    /// (`"LARP_..."`, `"RAVANA_..."`, etc.) in a single O(n) pass.
    fn collect_quoted_env_tokens(bytes: &[u8], out: &mut std::collections::HashSet<String>) {
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let start = i + 1;
                let mut j = start;
                let mut valid = j < bytes.len() && bytes[j].is_ascii_uppercase();
                let mut has_underscore = false;
                while j < bytes.len() && bytes[j] != b'"' {
                    let b = bytes[j];
                    if b == b'_' {
                        has_underscore = true;
                    } else if !b.is_ascii_uppercase() && !b.is_ascii_digit() {
                        valid = false;
                        break;
                    }
                    j += 1;
                }
                if valid && has_underscore && j < bytes.len() && bytes[j] == b'"' && j - start >= 5 {
                    if let Ok(token) = std::str::from_utf8(&bytes[start..j]) {
                        out.insert(token.to_owned());
                    }
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// Scans only explicit `var("...")` / `var_os("...")` calls (used for `manifest.rs`
    /// and `precompile.rs` so mirror constant tables cannot hide phantom entries).
    fn collect_direct_env_reads(text: &str, out: &mut std::collections::HashSet<String>) {
        for needle in ["var(\"", "var_os(\""] {
            let mut rest = text;
            while let Some(pos) = rest.find(needle) {
                rest = &rest[pos + needle.len()..];
                if let Some(end) = rest.find('"') {
                    let token = &rest[..end];
                    if token.len() >= 5
                        && token.contains('_')
                        && token.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                    {
                        out.insert(token.to_owned());
                    }
                }
            }
        }
    }

    fn walk_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n == "target" || n == ".git") {
                    continue;
                }
                walk_rs_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn runtime_only_entries_all_have_live_code_references() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/larp-gpu must live under workspace root");
        let mut files = Vec::new();
        walk_rs_files(&root.join("crates"), &mut files);
        walk_rs_files(&root.join("apps"), &mut files);
        assert!(files.len() > 50, "expected workspace Rust sources under {}", root.display());

        let mut live = std::collections::HashSet::with_capacity(2048);
        for file in files {
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let norm = file.to_string_lossy().replace('\\', "/");
            if norm.ends_with("crates/larp-gpu/src/pipeline/manifest.rs")
                || norm.ends_with("apps/larp/src/precompile.rs")
            {
                collect_direct_env_reads(&text, &mut live);
            } else {
                collect_quoted_env_tokens(text.as_bytes(), &mut live);
            }
        }

        let missing_runtime: Vec<&str> = RUNTIME_ONLY
            .iter()
            .copied()
            .filter(|&k| !live.contains(k))
            .collect();
        assert!(
            missing_runtime.is_empty(),
            "phantom entries in manifest::RUNTIME_ONLY with zero live references: {missing_runtime:?}"
        );

        let missing_places: Vec<&str> = PLACES
            .iter()
            .copied()
            .filter(|&k| !live.contains(k))
            .collect();
        assert!(
            missing_places.is_empty(),
            "phantom entries in manifest::PLACES with zero live references: {missing_places:?}"
        );

        let dead_prefixes: Vec<&str> = RUNTIME_ONLY_PREFIXES
            .iter()
            .copied()
            .filter(|&p| !live.iter().any(|k| k.starts_with(p)))
            .collect();
        assert!(
            dead_prefixes.is_empty(),
            "phantom prefixes in manifest::RUNTIME_ONLY_PREFIXES matching zero live vars: {dead_prefixes:?}"
        );
    }

    #[test]
    fn runtime_only_has_no_duplicates_or_shader_keyed_overlap() {
        let mut seen = std::collections::HashSet::with_capacity(RUNTIME_ONLY.len() + PLACES.len());
        for &key in RUNTIME_ONLY {
            assert!(seen.insert(key), "duplicate key in manifest::RUNTIME_ONLY: {key}");
        }
        for &key in PLACES {
            assert!(
                seen.insert(key),
                "duplicate key in manifest::PLACES or overlap with RUNTIME_ONLY: {key}"
            );
        }
        let mut seen_prefixes = std::collections::HashSet::with_capacity(RUNTIME_ONLY_PREFIXES.len());
        for &prefix in RUNTIME_ONLY_PREFIXES {
            assert!(
                seen_prefixes.insert(prefix),
                "duplicate prefix in manifest::RUNTIME_ONLY_PREFIXES: {prefix}"
            );
        }

        // No exact entry in RUNTIME_ONLY or PLACES may shadow a shader-keyed switch
        // (except `LARP_HOST_NATIVE16`, which is explicitly hashed via resolved
        // `native_f16()` in `translation_settings_for`).
        let switches: std::collections::HashSet<&str> = larp_shader::SWITCHES.iter().copied().collect();
        let bad_overlap: Vec<&str> = RUNTIME_ONLY
            .iter()
            .chain(PLACES.iter())
            .copied()
            .filter(|&k| k != "LARP_HOST_NATIVE16" && switches.contains(k))
            .collect();
        assert!(
            bad_overlap.is_empty(),
            "shader-keyed larp_shader::SWITCHES entries must not appear in RUNTIME_ONLY/PLACES: {bad_overlap:?}"
        );

        // Critical non-SWITCHES shader-keyed vars must remain cache-affecting (`affects_blobs == true`).
        for shader_keyed in [
            "LARP_HOST_FLOAT",
            "LARP_PS_UNIFORM_SKIP",
            "LARP_GLOBAL_ROOT_SIG",
            "LARP_DISTANT_RT_SHADOWS",
            "LARP_SHADER_REPLACE",
            "LARP_SCENE_OPT",
            "LARP_ULTRA_GI_REFLECTIONS",
        ] {
            assert!(
                affects_blobs(OsStr::new(shader_keyed)),
                "shader-keyed env var {shader_keyed} must NOT be excluded from warm manifest identity"
            );
        }
    }

    fn temp_manifest_dir(label: &str) -> PathBuf {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-manifest-{label}-{}-{nonce}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn per_identity_manifests_survive_toggle_lru_prune_and_legacy_fallback() {
        assert!(is_identity_manifest_name("warm-manifest-v2-0123456789abcdef.bin"));
        for bad in [
            FILE,
            "warm-manifest-v2-0123456789ABCDEF.bin",
            "warm-manifest-v2-0123456789abcde.bin",
            "warm-manifest-v2-0123456789abcdef0.bin",
            "warm-manifest-v2-0123456789abcdeg.bin",
            "warm-manifest-v2-0123456789abcdef.bin.1.0.tmp",
        ] {
            assert!(!is_identity_manifest_name(bad), "unexpected match for {bad}");
        }

        let dir = temp_manifest_dir("lru-and-legacy");
        let make_id = |tag: u8| {
            let mut id = [tag; IDENTITY];
            id[31] = tag.wrapping_add(1);
            id
        };
        let (id1, id2, id3, id4) = (make_id(0x10), make_id(0x20), make_id(0x30), make_id(0x40));
        let entry = |t: u8| vec![([t; 16], [t + 1; 16], [t + 2; 16])];

        // Legacy fallback loads without clobbering warm-manifest-v2.bin.
        let legacy_path = dir.join(FILE);
        let legacy_bytes = encode(&id1, entry(1));
        std::fs::write(&legacy_path, &legacy_bytes).unwrap();
        let hit_legacy = load_from_dir(&dir, &id1);
        assert_eq!(hit_legacy.source, DiskSource::Legacy);
        assert_eq!(hit_legacy.entries.get(&[1; 16]), Some(&([2; 16], [3; 16])));

        // Saving id2..id4 writes per-identity files and leaves legacy file untouched.
        save_to_dir(&dir, &id1, entry(1), 3).unwrap();
        save_to_dir(&dir, &id2, entry(2), 3).unwrap();
        save_to_dir(&dir, &id3, entry(3), 3).unwrap();
        assert_eq!(std::fs::read(&legacy_path).unwrap(), legacy_bytes);

        let set_mtime = |id: &[u8; IDENTITY], secs: u64| {
            let t = std::time::SystemTime::now() - std::time::Duration::from_secs(secs);
            std::fs::OpenOptions::new()
                .write(true)
                .open(identity_path(&dir, id))
                .unwrap()
                .set_modified(t)
                .unwrap();
        };
        set_mtime(&id1, 300);
        set_mtime(&id2, 200);
        set_mtime(&id3, 100);
        // Touching id1 on load makes id2 the oldest, so saving id4 prunes id2.
        assert_eq!(load_from_dir(&dir, &id1).source, DiskSource::Identity);
        save_to_dir(&dir, &id4, entry(4), 3).unwrap();
        assert!(!identity_path(&dir, &id2).exists());
        assert!(identity_path(&dir, &id1).is_file());
        assert!(identity_path(&dir, &id3).is_file());
        assert!(identity_path(&dir, &id4).is_file());

        // 64-bit prefix collision rejects full 32-byte header mismatch.
        let mut id_coll = id1;
        id_coll[8] ^= 0xFF;
        assert_eq!(identity_path(&dir, &id_coll), identity_path(&dir, &id1));
        assert_eq!(load_from_dir(&dir, &id_coll).source, DiskSource::Stale);

        // Failed flush leaves dirty = true, zero .tmp leftovers, and does not prune.
        let blocked = dir.join("blocked-dir");
        std::fs::create_dir_all(&blocked).unwrap();
        let mut entries = Entries::new();
        entries.insert([9; 16], ([8; 16], [7; 16]));
        let failing = Loaded {
            mode: Mode::On,
            path: blocked,
            identity: [0x99; IDENTITY],
            state: RwLock::new(State { entries, dirty: true }),
        };
        assert!(flush_loaded(&failing, 2).expect("dirty flush").is_err());
        assert!(state_read(&failing).dirty);
        let has_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!has_tmp, "no .tmp left after write/failure");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_manifest_shards_encode_decode_roundtrip() {
        let id = [0x42u8; IDENTITY];
        let recs = vec![
            ([1u8; 16], [2u8; 16], [3u8; 16]),
            ([4u8; 16], [5u8; 16], [6u8; 16]),
        ];
        let raw = encode_shard(&id, &recs);
        assert_eq!(decode_shard(&raw, &id), Some(recs));
        assert_eq!(decode_shard(&raw, &[0x99u8; IDENTITY]), None);
        assert_eq!(decode_shard(&raw[..raw.len() - 1], &id), None);
    }

    #[test]
    fn prune_manifests_keeps_full_catalog_ahead_of_small_manifests() {
        let dir = std::env::temp_dir().join(format!(
            "larp-manifest-prune-full-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_id = [0x11u8; IDENTITY];
        let full_entries: Vec<_> = (0..20_001u32)
            .map(|i| {
                let mut k = [0u8; 16];
                k[..4].copy_from_slice(&i.to_le_bytes());
                (k, [0x22; 16], [0x33; 16])
            })
            .collect();
        let full_path = identity_path(&dir, &full_id);
        save_to_path(&full_path, &full_id, full_entries, MAX_MANIFESTS).unwrap();

        // Write 3 newer small manifests and prune down to max_kept = 3 (own + 2 others).
        // The older full-catalog manifest must survive ahead of the older small manifest.
        let small1 = identity_path(&dir, &[0x21; IDENTITY]);
        let small2 = identity_path(&dir, &[0x22; IDENTITY]);
        let own = identity_path(&dir, &[0x23; IDENTITY]);
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&small1, &[0x21; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 64).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&small2, &[0x22; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 64).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&own, &[0x23; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 3).unwrap();

        assert!(full_path.exists(), "full-catalog manifest must survive small-manifest churn");
        assert!(small2.exists(), "newest small manifest kept");
        assert!(own.exists(), "own manifest kept");
        assert!(!small1.exists(), "oldest small manifest pruned first");
        assert_eq!(MAX_MANIFESTS, 64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn switching_the_mesh_link_rejects_a_stale_warm_manifest() {
        assert!(!affects_blobs(OsStr::new("LARP_BG_THREAD_STATS")));
        assert!(!RUNTIME_ONLY.contains(&"LARP_MESH_LINK"));
        assert!(affects_blobs(OsStr::new("LARP_MESH_LINK")));
        let identity = |value: Option<&str>| {
            let p = Parts {
                dir: b"test".to_vec(),
                sources: [1u8; 32],
                translation: [2u8; 32],
                diagnostics: false,
                driver: Some(58_000),
                blackwell: false,
                sm_6_10: false,
                dxr12_ser: false,
                samplers: vec![3u8; 32],
                modules: [vec![4u8; 32], vec![5u8; 32]],
                env: blob_env(
                    value
                        .map(|v| (OsString::from("LARP_MESH_LINK"), OsString::from(v)))
                        .into_iter(),
                ),
            };
            p.identity()
        };
        let recs = vec![([1u8; 16], [2u8; 16], [3u8; 16])];
        let linked = encode(&identity(None), recs.clone());
        assert!(decode(&linked, &identity(None)).is_some());
        assert!(decode(&linked, &identity(Some("0"))).is_none());
        let unlinked = encode(&identity(Some("0")), recs);
        assert!(decode(&unlinked, &identity(None)).is_none());
    }

    #[test]
    fn settings_schema_cache_flags_match_manifest() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/larp-gpu must live under workspace root");
        let path = root.join("crates/larp-game/src/settings.rs");
        let src = std::fs::read_to_string(&path).expect("read larp-game/src/settings.rs");
        let start = src
            .find("pub const SETTINGS_SCHEMA: &[SettingDef] = &[")
            .expect("SETTINGS_SCHEMA declaration");
        let rest = &src[start..];
        let end = rest.find("\n];").expect("SETTINGS_SCHEMA closing bracket");
        let body = &rest[..end];

        let mut seen_keys = std::collections::HashSet::new();
        let mut count = 0usize;
        let mut cache_affecting = Vec::new();

        for line in body.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("SettingDef {") {
                continue;
            }
            let field = |name: &str| -> String {
                let needle = format!("{name}: \"");
                let i = trimmed
                    .find(&needle)
                    .unwrap_or_else(|| panic!("missing {name} in: {trimmed}"))
                    + needle.len();
                let j = trimmed[i..]
                    .find('"')
                    .unwrap_or_else(|| panic!("unterminated {name} in: {trimmed}"));
                trimmed[i..i + j].to_owned()
            };
            let key = field("key");
            let env = field("env");
            let affects = if trimmed.contains("affects_shader_cache: true") {
                true
            } else if trimmed.contains("affects_shader_cache: false") {
                false
            } else {
                panic!("missing affects_shader_cache bool in: {trimmed}");
            };
            assert!(
                seen_keys.insert(key.clone()),
                "duplicate key in SETTINGS_SCHEMA: {key}"
            );
            count += 1;
            if affects {
                cache_affecting.push(key.clone());
            }
            if !env.is_empty() {
                assert_eq!(
                    affects,
                    affects_blobs(OsStr::new(&env)),
                    "manifest drift for {key} ({env}): schema affects_shader_cache={affects} vs manifest affects_blobs={}",
                    affects_blobs(OsStr::new(&env))
                );
            }
        }

        assert!(count >= 197, "expected >= 197 SETTINGS_SCHEMA entries, found {count}");
        assert_eq!(
            cache_affecting,
            vec!["distant_rt_shadows".to_owned()]
        );
        for drifted in [
            "panel_advanced_info",
            "upscaler_sharpener",
            "raw_reflections",
            "texture_sharpness",
            "color_filter",
            "phone_touch",
            "advisor",
        ] {
            assert!(seen_keys.contains(drifted), "missing key in SETTINGS_SCHEMA: {drifted}");
        }
        assert!(!affects_blobs(OsStr::new("LARP_NO_ADVISOR")));
    }
}
