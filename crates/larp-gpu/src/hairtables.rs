//! Snapshot hair colour uploads when recording the copy (`#4932`, `larpcity/larp#3450`).
//!
//! The title fills two small textures from a buffer every frame. Each character
//! references rows whose positions can change as characters come and go. At
//! 30 fps the title can reuse the buffer before submission, so a deferred copy
//! can pair this frame's row indices with next frame's colours.
//!
//! The hair resolve's descriptor table identifies the two textures ([`note_with`]).
//! Subsequent uploads to either texture are read at recording via
//! [`note_copy_texture_region`] / [`read_at_recording`] (coordinator glue in `list.rs`).

use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::descriptor::View;

/// The hair resolve's programs (`CS_ResolveToGBufferTiled_0` to `_7`).
const RESOLVE: [&str; 8] = [
    "1c8165626a581de4",
    "0ccc14877cbec21e",
    "a83a0864ccef9b67",
    "738350c1a01b713a",
    "d240837d597ce9d1",
    "f7fecc64e2b98ed5",
    "0c0380d9ec648626",
    "54bcc8478432ba15",
];

/// Where the resolve's first table (root slot 0) holds their views, in bytes.
pub const VIEWS_AT: [u64; 2] = [31 * 32, 32 * 32];

/// The two textures, as the last resolve named them (`0`: none yet).
///
/// `holds()` stays lock-free on the recording hot path, while `note_with()`
/// and `forget()` synchronize through `lock` + `forgets` so a translator that
/// resolved a view right before `Resource::drop` revoked it can never publish
/// a stale address after `forget()` ran.
struct Tables {
    slots: [AtomicUsize; 2],
    forgets: AtomicU64,
    lock: Mutex<()>,
}

static TABLES: Tables = Tables::new();
static SNAPSHOT_HITS: AtomicU64 = AtomicU64::new(0);

impl Tables {
    const fn new() -> Tables {
        Tables {
            slots: [const { AtomicUsize::new(0) }; 2],
            forgets: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    #[cfg(test)]
    fn note(&self, views: [Option<View>; 2]) {
        self.note_with(|| views.clone());
    }

    /// Resolve views outside our lock (avoiding lock ordering with the
    /// descriptor registry) and publish them only if no resource release
    /// interleaved between lookup and publication.
    fn note_with(&self, mut read_views: impl FnMut() -> [Option<View>; 2]) {
        for _ in 0..2 {
            let before = self.forgets.load(Acquire);
            let views = read_views();
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.forgets.load(Acquire) != before {
                continue;
            }
            for (table, view) in self.slots.iter().zip(views) {
                if let Some(View::Shader(resource, _)) = view {
                    table.store(resource, Release);
                }
            }
            return;
        }
    }

    fn holds(&self, resource: usize) -> bool {
        resource != 0 && self.slots.iter().any(|t| t.load(Relaxed) == resource)
    }

    /// The title released `resource`: a new object at its address is not a
    /// table until a resolve names it.
    fn forget(&self, resource: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.forgets.fetch_add(1, Release);
        for table in &self.slots {
            if table.load(Relaxed) == resource {
                table.store(0, Release);
            }
        }
    }
}

/// Whether the program `hash` is one of the hair resolve's.
pub fn resolves(hash: &str) -> bool {
    RESOLVE.contains(&hash)
}

/// The hair resolve runs with views read by `read_views` at [`VIEWS_AT`].
pub(crate) fn note_with(read_views: impl FnMut() -> [Option<View>; 2]) {
    TABLES.note_with(read_views);
}

/// The title released the object `resource` (`crate::resource::Resource::drop`).
pub(crate) fn forget(resource: usize) {
    if resource != 0 {
        TABLES.forget(resource);
    }
}

/// Only uploads to a known table texture need a snapshot. A destination
/// described by a placed footprint is a buffer.
pub(crate) fn read_at_recording(footprint: bool, resource: usize) -> bool {
    let read = !footprint && TABLES.holds(resource);
    if read {
        SNAPSHOT_HITS.fetch_add(1, Relaxed);
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!("hair tables: snapshotting colour uploads at recording (#4932)");
        });
    }
    read
}

/// Coordinator hook for `list.rs` `CopyTextureRegion` (`!footprint` gate).
/// Returns `true` when the destination matches an active hair-color LUT texture
/// and the source bytes must be snapshotted at recording time.
#[inline]
pub fn note_copy_texture_region(footprint: bool, resource: usize) -> bool {
    read_at_recording(footprint, resource)
}

/// Stage 0 diagnostic counter for hair-color LUT record-time snapshots.
pub fn snapshot_hits() -> u64 {
    SNAPSHOT_HITS.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_textures_the_last_resolve_named_are_tables() {
        let tables = Tables::new();
        assert!(!tables.holds(0) && !tables.holds(0x10));
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        tables.note([None, Some(View::Constant(0x30, 256))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        tables.note([Some(View::Shader(0x40, None)), None]);
        assert!(tables.holds(0x40) && !tables.holds(0x10));
    }

    #[test]
    fn a_released_table_is_forgotten_and_only_it() {
        let tables = Tables::new();
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        tables.forget(0x10);
        assert!(!tables.holds(0x10) && tables.holds(0x20));
        tables.forget(0x30);
        assert!(tables.holds(0x20));
        tables.note([Some(View::Shader(0x10, None)), None]);
        assert!(tables.holds(0x10) && tables.holds(0x20));
    }

    #[test]
    fn only_a_copy_into_a_table_texture_is_read_at_recording() {
        note_with(|| [Some(View::Shader(0x7a10, None)), Some(View::Shader(0x7a20, None))]);
        assert!(note_copy_texture_region(false, 0x7a10) && note_copy_texture_region(false, 0x7a20));
        assert!(!note_copy_texture_region(true, 0x7a10));
        assert!(!note_copy_texture_region(false, 0x7a30) && !note_copy_texture_region(false, 0));
        forget(0x7a10);
        assert!(!note_copy_texture_region(false, 0x7a10) && note_copy_texture_region(false, 0x7a20));
        forget(0x7a20);
    }

    #[test]
    fn the_resolve_is_told_by_its_whole_hash() {
        for hash in RESOLVE {
            assert!(resolves(hash), "{hash}");
        }
        assert!(!resolves("1c81") && !resolves("") && !resolves("9a33a94e28209a2f"));
    }

    #[test]
    fn forget_between_lookup_and_publish_does_not_store_released_resource() {
        let tables = Tables::new();
        let mut live = true;
        let mut calls = 0;
        tables.note_with(|| {
            calls += 1;
            if live {
                live = false;
                tables.forget(0x90);
                [Some(View::Shader(0x90, None)), Some(View::Shader(0xa0, None))]
            } else {
                [None, Some(View::Shader(0xa0, None))]
            }
        });
        assert_eq!(calls, 2);
        assert!(!tables.holds(0x90), "released resource must not be re-published");
        assert!(tables.holds(0xa0), "surviving sibling should still be published");

        tables.note_with(|| {
            tables.forget(0xb0);
            [Some(View::Shader(0xb0, None)), None]
        });
        assert!(!tables.holds(0xb0));
    }
}
