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

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

#[inline]
pub(crate) fn opt_twin_elide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_TWIN_ELIDE",
        "WP-6.5 depth-twin dirty/unused copy elision",
    )
}

#[inline]
pub(crate) fn opt_skip_empty_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_EMPTY_LISTS",
        "elide no-op host command lists at submit",
    )
}

/// Opt-in (`LARP_HEAP_COPY_COMPACT=1`, default OFF): sweep-line last-writer
/// compaction for overlapping fed graphics-heap copy batches.
#[inline]
pub(crate) fn heap_copy_compact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_HEAP_COPY_COMPACT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("perf: graphics heap copy compaction enabled (LARP_HEAP_COPY_COMPACT=1)");
        }
        on
    })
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
/// Leaving this off keeps `diag` profiling builds (`Play-ButterCreme-MaxFPS-Diag.cmd`,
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
