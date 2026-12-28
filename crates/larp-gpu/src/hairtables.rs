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

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::descriptor::View;

/// The three tables: two for strand colours and one for strand widths.
const TABLE_COUNT: usize = 3;
const RESOLVE_MASK: u8 = 0b011;
const WIDTH_MASK: u8 = 0b100;
const ALL_MASK: u8 = 0b111;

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

/// Makes vertices of hair strands using the third (width) table (`124-vodka b6f2bd9`).
const STRAND_WIDTH: &str = "72f552f4553fb5f9";

/// Where root table 0 holds the two colour views and the strand-width view, in bytes.
pub const VIEWS_AT: [u64; TABLE_COUNT] = [31 * 32, 32 * 32, 30 * 32];

thread_local! {
    /// Slot mask set by [`resolves`] so [`note_with`] only updates the slots
    /// owned by the matched shader without modifying `draw.rs`.
    static PENDING_MASK: Cell<u8> = const { Cell::new(0) };
}

/// The three textures, as the last resolve or strand-width shader named them (`0`: none yet).
///
/// `holds()` and steady-state `note_with()` stay lock-free on the hot path, while
/// updating `note_with()` and `forget()` synchronize through `lock` + `forgets` so
/// a translator that resolved a view right before `Resource::drop` revoked it can
/// never publish a stale address after `forget()` ran.
struct Tables {
    slots: [AtomicUsize; TABLE_COUNT],
    forgets: AtomicU64,
    lock: Mutex<()>,
}

static TABLES: Tables = Tables::new();
static SNAPSHOT_HITS: AtomicU64 = AtomicU64::new(0);

impl Tables {
    const fn new() -> Tables {
        Tables {
            slots: [const { AtomicUsize::new(0) }; TABLE_COUNT],
            forgets: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    #[cfg(test)]
    fn note(&self, views: [Option<View>; TABLE_COUNT]) {
        self.note_with_mask(ALL_MASK, || views.clone());
    }

    /// Resolve views outside our lock (avoiding lock ordering with the
    /// descriptor registry) and update only the slots selected by `mask` if no
    /// resource release interleaved between lookup and publication.
    ///
    /// Returns `true` when the steady-state lock-free fast-exit skipped the mutex.
    fn note_with_mask(
        &self,
        mask: u8,
        mut read_views: impl FnMut() -> [Option<View>; TABLE_COUNT],
    ) -> bool {
        if mask == 0 {
            return true;
        }
        for _ in 0..2 {
            let before = self.forgets.load(Acquire);
            let views = read_views();
            let mut resolved = [None; TABLE_COUNT];
            let mut unchanged = true;
            for (i, view) in views.into_iter().enumerate() {
                if (mask & (1 << i)) != 0
                    && let Some(View::Shader(resource, _)) = view
                {
                    resolved[i] = Some(resource);
                    if self.slots[i].load(Acquire) != resource {
                        unchanged = false;
                    }
                }
            }
            // Lock-free steady-state fast-exit: when every selected resolved slot
            // already holds the same resource and no `forget()` interleaved, return
            // without taking the mutex or writing any cacheline.
            if unchanged && self.forgets.load(Acquire) == before {
                return true;
            }
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.forgets.load(Acquire) != before {
                continue;
            }
            for (table, resource) in self.slots.iter().zip(resolved) {
                if let Some(resource) = resource {
                    table.store(resource, Release);
                }
            }
            return false;
        }
        false
    }

    fn holds(&self, resource: usize) -> bool {
        resource != 0 && self.slots.iter().any(|t| t.load(Relaxed) == resource)
    }

    /// The title released `resource`: a new object at its address is not a
    /// table until a resolve or strand-width shader names it.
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

fn mask_for(hash: &str) -> u8 {
    if RESOLVE.contains(&hash) {
        RESOLVE_MASK
    } else if hash == STRAND_WIDTH {
        WIDTH_MASK
    } else {
        0
    }
}

/// Whether the program `hash` reads any of the hair table textures.
pub fn resolves(hash: &str) -> bool {
    let mask = mask_for(hash);
    PENDING_MASK.with(|m| m.set(mask));
    mask != 0
}

/// The hair resolve or strand-width shader runs with views read by `read_views` at [`VIEWS_AT`].
pub(crate) fn note_with(read_views: impl FnMut() -> [Option<View>; TABLE_COUNT]) {
    let mask = PENDING_MASK.with(|m| match m.replace(0) {
        0 => ALL_MASK,
        pending => pending,
    });
    let _ = TABLES.note_with_mask(mask, read_views);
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
        tables.note([
            Some(View::Shader(0x10, None)),
            Some(View::Shader(0x20, None)),
            Some(View::Shader(0x25, None)),
        ]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x25) && !tables.holds(0x30));
        tables.note([None, Some(View::Constant(0x30, 256)), None]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x25) && !tables.holds(0x30));
        tables.note([Some(View::Shader(0x40, None)), None, None]);
        assert!(tables.holds(0x40) && !tables.holds(0x10) && tables.holds(0x25));
    }

    #[test]
    fn a_released_table_is_forgotten_and_only_it() {
        let tables = Tables::new();
        tables.note([
            Some(View::Shader(0x10, None)),
            Some(View::Shader(0x20, None)),
            Some(View::Shader(0x25, None)),
        ]);
        tables.forget(0x10);
        assert!(!tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x25));
        tables.forget(0x25);
        assert!(tables.holds(0x20) && !tables.holds(0x25));
        tables.forget(0x30);
        assert!(tables.holds(0x20));
        tables.note([Some(View::Shader(0x10, None)), None, Some(View::Shader(0x25, None))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x25));
    }

    #[test]
    fn only_a_copy_into_a_table_texture_is_read_at_recording() {
        PENDING_MASK.with(|m| m.set(0));
        note_with(|| [
            Some(View::Shader(0x7a10, None)),
            Some(View::Shader(0x7a20, None)),
            Some(View::Shader(0x7a25, None)),
        ]);
        assert!(
            note_copy_texture_region(false, 0x7a10)
                && note_copy_texture_region(false, 0x7a20)
                && note_copy_texture_region(false, 0x7a25)
        );
        assert!(!note_copy_texture_region(true, 0x7a10));
        assert!(!note_copy_texture_region(false, 0x7a30) && !note_copy_texture_region(false, 0));
        forget(0x7a10);
        assert!(
            !note_copy_texture_region(false, 0x7a10)
                && note_copy_texture_region(false, 0x7a20)
                && note_copy_texture_region(false, 0x7a25)
        );
        forget(0x7a20);
        forget(0x7a25);
    }

    #[test]
    fn the_resolve_is_told_by_its_whole_hash() {
        assert_eq!(VIEWS_AT, [31 * 32, 32 * 32, 30 * 32]);
        for hash in RESOLVE {
            assert!(resolves(hash), "{hash}");
            assert_eq!(mask_for(hash), RESOLVE_MASK, "{hash}");
        }
        assert!(resolves(STRAND_WIDTH));
        assert_eq!(mask_for(STRAND_WIDTH), WIDTH_MASK);
        assert!(!resolves("1c81") && !resolves("") && !resolves("9a33a94e28209a2f"));
        assert!(!resolves("72F552F4553FB5F9"));
    }

    #[test]
    fn all_three_slots_fast_exit_and_forget_aba_guard() {
        let tables = Tables::new();
        // Colour resolve updates slots 0 and 1 without touching slot 2.
        assert!(!tables.note_with_mask(RESOLVE_MASK, || [
            Some(View::Shader(0x10, None)),
            Some(View::Shader(0x20, None)),
            Some(View::Shader(0x99, None)),
        ]));
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x99));

        // Repeat dispatch with identical pointers hits lock-free fast-exit.
        assert!(tables.note_with_mask(RESOLVE_MASK, || [
            Some(View::Shader(0x10, None)),
            Some(View::Shader(0x20, None)),
            Some(View::Shader(0xaa, None)),
        ]));

        // Strand-width shader updates slot 2 (30 * 32) without clobbering slots 0 and 1.
        assert!(!tables.note_with_mask(WIDTH_MASK, || [
            Some(View::Shader(0xbb, None)),
            Some(View::Shader(0xcc, None)),
            Some(View::Shader(0x30, None)),
        ]));
        assert!(tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x30));
        assert!(!tables.holds(0xbb) && !tables.holds(0xcc));

        // Repeat strand-width dispatch hits lock-free fast-exit.
        assert!(tables.note_with_mask(WIDTH_MASK, || [
            None,
            None,
            Some(View::Shader(0x30, None)),
        ]));

        // Verify `resolves` + `note_with` preserves slot ownership via PENDING_MASK.
        assert!(resolves(STRAND_WIDTH));
        assert_eq!(PENDING_MASK.with(Cell::get), WIDTH_MASK);
        assert!(resolves(RESOLVE[0]));
        assert_eq!(PENDING_MASK.with(Cell::get), RESOLVE_MASK);
        assert!(!resolves("not_a_hair_shader"));
        assert_eq!(PENDING_MASK.with(Cell::get), 0);

        // Interleaving forget during slot-2 lookup must not re-publish a released width texture.
        let mut live = true;
        let mut calls = 0;
        tables.note_with_mask(WIDTH_MASK, || {
            calls += 1;
            if live {
                live = false;
                tables.forget(0x70);
                [None, None, Some(View::Shader(0x70, None))]
            } else {
                [None, None, None]
            }
        });
        assert_eq!(calls, 2);
        assert!(!tables.holds(0x70) && tables.holds(0x10) && tables.holds(0x20));
    }

    #[test]
    fn forget_between_lookup_and_publish_does_not_store_released_resource() {
        let tables = Tables::new();
        let mut live = true;
        let mut calls = 0;
        tables.note_with_mask(ALL_MASK, || {
            calls += 1;
            if live {
                live = false;
                tables.forget(0x90);
                [
                    Some(View::Shader(0x90, None)),
                    Some(View::Shader(0xa0, None)),
                    Some(View::Shader(0xa5, None)),
                ]
            } else {
                [None, Some(View::Shader(0xa0, None)), Some(View::Shader(0xa5, None))]
            }
        });
        assert_eq!(calls, 2);
        assert!(!tables.holds(0x90), "released resource must not be re-published");
        assert!(tables.holds(0xa0) && tables.holds(0xa5), "surviving siblings should still be published");

        tables.note_with_mask(ALL_MASK, || {
            tables.forget(0xb0);
            [Some(View::Shader(0xb0, None)), None, None]
        });
        assert!(!tables.holds(0xb0));
    }
}
