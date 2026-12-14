//! `LARP_COPY_BATCH_BARRIERS` (on by default, `0` turns it off; Atlas package's
//! Loom C56, GPL-3.0-or-later): holds a `Wait::BufferCopyAfter` / `TextureCopyAfter`
//! barrier in Loom's per-list buffer (`super::loom`). When the very next GPU barrier
//! on the list is `Wait::BufferCopyBefore` / `TextureCopyBefore`, the two collapse
//! into a single copy-to-copy (`SYNC_COPY -> SYNC_COPY`) barrier; any other command,
//! title barrier, or list close flushes the held wait first.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, Global, SYNC_COPY};

/// The collapsed copy-to-copy global barrier.
pub(super) const BETWEEN: Global = Global {
    sync: [SYNC_COPY, SYNC_COPY],
    access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST; 2],
};

static HELD: AtomicU64 = AtomicU64::new(0);
static JOINED: AtomicU64 = AtomicU64::new(0);

/// Whether `LARP_COPY_BATCH_BARRIERS` is on (default ON; `=0` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_COPY_BATCH_BARRIERS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "barriers: LARP_COPY_BATCH_BARRIERS (back-to-back layer copy waits collapse to SYNC_COPY->SYNC_COPY; Atlas Loom C56)"
        );
        on
    })
}

#[inline]
pub(super) fn held() {
    HELD.fetch_add(1, Relaxed);
}

#[inline]
pub(super) fn joined() {
    JOINED.fetch_add(1, Relaxed);
}

/// Periodic 30 s telemetry report (invoked by `loom::second`).
pub(super) fn report(frames: f64) {
    if !on() {
        return;
    }
    let f = frames.max(1.0);
    let (held, joined) = (HELD.swap(0, Relaxed) as f64 / f, JOINED.swap(0, Relaxed) as f64 / f);
    if held + joined == 0.0 {
        return;
    }
    tracing::info!(
        "barriers: LARP_COPY_BATCH_BARRIERS per frame over the last 30 s: copy-after held {held:.1}, joined {joined:.1}"
    );
}

#[cfg(test)]
mod tests {
    use super::super::Wait;
    use super::BETWEEN;

    #[test]
    fn joined_barrier_is_within_both_copy_waits() {
        let after = Wait::BufferCopyAfter.global_for(false, false);
        let before = Wait::BufferCopyBefore.global_for(false, false);
        assert_eq!(BETWEEN.sync[0], after.sync[0]);
        assert_eq!(BETWEEN.sync[1], before.sync[1]);
        assert!(BETWEEN.global_takes());
    }
}
