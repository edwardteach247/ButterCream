// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! Global CPU-sampler view read-ahead surface (runtime switch retired in
//! `NS3-4.4`; [`mode`] is permanently [`OFF`] while retaining the public API
//! used by `apps/larp::mips` and `apps/larp::run`).

use crate::mips::CpuImage;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const OFF: u8 = 0;
pub const FIRST: u8 = 1;
pub const VERIFY: u8 = 2;

/// Bytes of one texture (every level) read ahead at most.
pub const ONE: u64 = 32 << 20;

/// Permanently disabled (`NS3-4.4`).
#[inline(always)]
pub const fn mode() -> u8 {
    OFF
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Ev {
    /// Read ahead / their bytes / over [`ONE`] / the read gave nothing.
    Ahead,
    AheadBytes,
    Large,
    Failed,
    /// Fills of these views with a loaded texture; given the image; with
    /// none ready or valid.
    Fills,
    Served,
    Nothing,
    Same,
    Different,
}
static C: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub fn count(e: Ev, n: u64) {
    C[e as usize].fetch_add(n, Relaxed);
}

/// No-op summary hook (`LARP_VIEW_KEEP` retired in `NS3-4.4`).
pub fn log_summary() {}

/// The images read ahead, by view: the handle and level 0.
pub struct Store(Mutex<Vec<(usize, u64, CpuImage)>>);

pub static STORE: Store = Store(Mutex::new(Vec::new()));

impl Store {
    pub const fn new() -> Store {
        Store(Mutex::new(Vec::new()))
    }

    pub fn put(&self, view: usize, handle: u64, image: CpuImage) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push((view, handle, image));
    }

    /// View `view`'s image if it is of `handle`; gone from the store either
    /// way (a view is filled once).
    pub fn take(&self, view: usize, handle: u64) -> Option<CpuImage> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let i = all.iter().position(|e| e.0 == view)?;
        let (_, of, image) = all.swap_remove(i);
        (of == handle).then_some(image)
    }
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_is_given_once_and_only_for_its_view_and_handle() {
        let s = Store::new();
        let image = |b: u8| CpuImage {
            bytes: vec![b; 4].into(),
            width: 1,
            height: 1,
            depth: 1,
            row_bytes: 4,
            rows: 1,
        };
        s.put(0, 10, image(1));
        s.put(4, 20, image(2));
        assert!(s.take(1, 10).is_none());
        assert_eq!(&*s.take(4, 20).unwrap().bytes, &[2; 4]);
        assert!(s.take(4, 20).is_none());
        assert!(s.take(0, 11).is_none(), "the global names another texture now");
        assert!(s.take(0, 10).is_none());
    }
}
