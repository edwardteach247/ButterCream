// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.
//! `LARP_VIEW_KEEP=first|verify` (off by default; read once): the plain
//! images of the title's CPU sampler views whose texture is a title global
//! (`apps/larp` `mips.rs` `fill`: title+0xB4670 and title+0x2DEC90). Each
//! view is filled once, at the first job that needs it, and the fill reads
//! the texture back from the card while that job waits (title+0x3D76530,
//! 19 ms inside the G4 join, some 33 s into the bench drive).
//!
//! The globals are set when the title starts its world, long before. Once
//! one names a loaded texture, a thread of the layer's reads its level 0
//! back, and no title thread waits:
//! - `first`: the fill takes that image. Not there yet, or not valid: the
//!   fill reads back as today, counted.
//! - `verify`: the fill reads back as today and the two are compared whole; a
//!   difference is an error line. The fill's own read is used.
//!
//! Valid while the handle is the texture's and no resource object was ever
//! made at it. A texture over [`ONE`] bytes is left alone. The image goes at
//! the fill (the view's own copy lives on, as today).

use crate::mips::CpuImage;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub const OFF: u8 = 0;
pub const FIRST: u8 = 1;
pub const VERIFY: u8 = 2;

/// Bytes of one texture (every level) read ahead at most.
pub const ONE: u64 = 32 << 20;

static MODE: OnceLock<u8> = OnceLock::new();

fn parse_mode(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => OFF,
        Some("first") => FIRST,
        Some("verify") => VERIFY,
        Some(other) => {
            tracing::warn!("view keep (LARP_VIEW_KEEP={other}): not first or verify; off");
            OFF
        }
    }
}

/// The switch, read on first use.
pub fn mode() -> u8 {
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("LARP_VIEW_KEEP").ok().as_deref());
        if mode != OFF {
            tracing::info!(
                "view keep (LARP_VIEW_KEEP={}): the textures of the title's global CPU sampler views read back ahead by a \
                 thread of the layer's (at most {} MB each), {}",
                name(mode),
                ONE >> 20,
                if mode == FIRST {
                    "given at the fill"
                } else {
                    "compared whole with the fill's own read (which is used)"
                }
            );
        }
        mode
    })
}

fn name(mode: u8) -> &'static str {
    match mode {
        FIRST => "first",
        VERIFY => "verify",
        _ => "off",
    }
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

/// Formats the summary line of kept CPU sampler views.
pub fn report_line() -> String {
    let g = |e: Ev| C[e as usize].load(Relaxed);
    format!(
        "view keep (LARP_VIEW_KEEP={}) at exit, the whole run: read ahead {} ({} KB), too large {}, failed {}; fills {}: \
         given the image {}, nothing ready or valid {}; compared equal {}, differing {} (must be zero)",
        name(*MODE.get().unwrap_or(&OFF)),
        g(Ev::Ahead),
        g(Ev::AheadBytes) / 1024,
        g(Ev::Large),
        g(Ev::Failed),
        g(Ev::Fills),
        g(Ev::Served),
        g(Ev::Nothing),
        g(Ev::Same),
        g(Ev::Different),
    )
}

/// Logs the summary line when `LARP_VIEW_KEEP` is enabled.
pub fn log_summary() {
    if *MODE.get().unwrap_or(&OFF) != OFF {
        tracing::info!("{}", report_line());
    }
}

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

    #[test]
    fn parse_mode_handles_off_first_verify_and_unknown() {
        assert_eq!(parse_mode(None), OFF);
        assert_eq!(parse_mode(Some("0")), OFF);
        assert_eq!(parse_mode(Some("first")), FIRST);
        assert_eq!(parse_mode(Some("verify")), VERIFY);
        assert_eq!(parse_mode(Some("bogus")), OFF);
    }
}
