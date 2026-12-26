//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;


#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(var)
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"));
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

#[inline(always)]
pub(crate) const fn fast_heap_tables() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_copy_batch() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_view_mirror() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_list_reuse() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_release_held() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_twin_elide() -> bool {
    true
}

#[inline(always)]
pub(crate) const fn opt_skip_empty_lists() -> bool {
    true
}

/// Baked-in ON (NS3-0.6 pruned legacy burn-in switch): sweep-line last-writer
/// compaction & contiguous coalescing for overlapping fed graphics-heap copy batches.
#[inline(always)]
pub(crate) const fn heap_copy_compact() -> bool {
    true
}

/// Default ON (`LARP_RT_LIVE_CHUNKED=0`/`off` disables): 4 MiB bucketed incremental
/// `LiveChunk` BLAS snapshot assembly (`15-larpception`), rebuilding only dirty buckets
/// instead of cloning all ~20k BLAS entries on every BLAS update.
#[inline]
pub(crate) fn rt_live_chunked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_RT_LIVE_CHUNKED", "incremental 4 MiB chunked RT Live BLAS snapshots")
}

/// Default ON (`LARP_RT_COPY_SHARE_POS=0`/`off` disables): copy-on-write sharing of
/// BLAS triangle position ranges on RT clone/compaction copies (`RangeOwner`).
#[inline]
pub(crate) fn rt_copy_share_pos() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_RT_COPY_SHARE_POS", "COW shared positions on RT BLAS copies")
}

/// Default ON (`LARP_RETIRE_BUCKETS=0`/`off` disables): per-submission `BTreeMap`
/// retirement buckets (`Atlas C11` / `Darner #274`), replacing linear scans on `bury()`.
#[inline(always)]
pub(crate) const fn retire_buckets() -> bool {
    true
}

/// Baked-in ON (NS3-0.6 pruned legacy burn-in switch): power-of-two sharded mapped
/// upload buffer pool (`Atlas C60 UploadPool v2`, 64 KiB..32 MiB, 256 MiB hard / 128 MiB soft cap).
#[inline(always)]
pub(crate) const fn upload_pool() -> bool {
    true
}

/// Opt-in (`LARP_MEMORY_EXPERIMENT=1`, default OFF): periodically release
/// cache-only shaders and pipelines idle for >= 120 s.
#[inline]
pub(crate) fn memory_experiment() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_MEMORY_EXPERIMENT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("perf: idle shader/pipeline cache trimming enabled (LARP_MEMORY_EXPERIMENT=1)");
        }
        on
    })
}

/// Whether heavy `#[cfg(feature = "diagnostics")]` invariant-verification sweeps
/// run (`LARP_DIAG_CHECKS=1` / `on` / `true`, default OFF).
///
/// Leaving this off keeps `diag` profiling builds (`Play-ButterCream-MaxFPS-Diag.cmd`,
/// `LARP_CARD_TIMES=1`, `LARP_HITCH_MS=40`) near release speed by skipping
/// per-frame 28+ MB buffer/ring blake3 rehashing, serial 1/16 heap-slot sweeps,
/// and redundant cache-defeating lookups, while preserving all hitch attribution,
/// GPU pass timings, and periodic subsystem stats.
#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn diag_checks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_DIAG_CHECKS").ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        });
        tracing::info!(
            on,
            "diag: heavy soundness/rehash sweeps (LARP_DIAG_CHECKS=1 enables)"
        );
        on
    })
}
