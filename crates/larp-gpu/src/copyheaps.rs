//! Packs medium-small host shadow copies (`48 KiB < len <= 192 KiB`) into
//! shared 256 KiB `DEFAULT` heaps on AMD `<13 GiB` GPUs (JAXE `copyheaps.rs`).
//!
//! On AMD drivers, committed 64 KiB buffers consume 256 KiB allocations each,
//! while packing transient copies into 32 MiB heaps pins whole 32 MiB blocks
//! under mixed lifetimes. 256 KiB shared heaps hold up to four 64 KiB copies
//! and release cleanly as soon as their last copy drops.
//!
//! Active only when [`crate::cardmem::pack_copies`] is true (AMD `<13 GiB`
//! or `LARP_PACK_COPIES=1`); NVIDIA and 16+ GB GPUs keep existing paths
//! untouched.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{ID3D12Heap, ID3D12Resource};

use crate::hostmem::Pool;

/// Heap size: AMD's minimum committed buffer allocation granularity (256 KiB).
pub(crate) const SLAB: u64 = 256 << 10;
/// Largest copy packed (192 KiB); a full 256 KiB copy saves nothing.
pub(crate) const MOST: u64 = SLAB - STEP;
/// D3D12 default resource placement alignment (64 KiB).
const STEP: u64 = 64 << 10;

#[derive(Debug, Default)]
struct Cutter {
    used: u64,
}

impl Cutter {
    fn cut(&mut self, size: u64) -> Option<u64> {
        if size > MOST {
            return None;
        }
        let size = size.max(1).next_multiple_of(STEP);
        let at = self.used;
        if at + size > SLAB {
            return None;
        }
        self.used = at + size;
        Some(at)
    }
}

fn packed(size: u64) -> bool {
    size <= MOST
}
const _: () = assert!(MOST % STEP == 0);

struct Filling {
    heap: ID3D12Heap,
    cutter: Cutter,
}

static FILLING: Mutex<Option<Filling>> = Mutex::new(None);

static PLACED: AtomicU64 = AtomicU64::new(0);
static HEAPS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn place(size: u64) -> Option<(ID3D12Heap, u64)> {
    let old: Option<Filling>;
    let out = {
        let mut filling = FILLING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = filling.as_mut()
            && let Some(offset) = f.cutter.cut(size)
        {
            return Some((f.heap.clone(), offset));
        }
        let heap = crate::host::host()?.buffer_heap(Pool::Copies, SLAB)?;
        crate::host::name(&heap, || "small host copies, a 256 KiB shared heap".to_owned());
        if HEAPS.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                slab = SLAB,
                most = MOST,
                "host copies: copies up to {} KiB packed into shared {} KiB card heaps (AMD <13 GiB or LARP_PACK_COPIES=1)",
                MOST >> 10,
                SLAB >> 10
            );
        }
        let mut cutter = Cutter::default();
        let offset = cutter.cut(size)?;
        old = filling.replace(Filling { heap: heap.clone(), cutter });
        Some((heap, offset))
    };
    // Drop the outgoing heap outside the `FILLING` lock so driver release waits never block peers (#6276).
    drop(old);
    out
}

/// Attempts to place a copy buffer of `size` bytes into a 256 KiB shared heap
/// when [`crate::cardmem::pack_copies`] is enabled and `size <= MOST`.
pub(crate) fn buffer(
    size: u64,
    make: impl FnOnce(&ID3D12Heap, u64) -> Option<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    if !packed(size) || !crate::cardmem::pack_copies() {
        return None;
    }
    let placed = place(size).and_then(|(heap, offset)| make(&heap, offset).filter(|b| hold(b, &heap)));
    match placed {
        Some(_) => PLACED.fetch_add(1, Relaxed),
        None => REFUSED.fetch_add(1, Relaxed),
    };
    placed
}

#[allow(dead_code)]
pub(crate) fn counts() -> [u64; 3] {
    [PLACED.load(Relaxed), HEAPS.load(Relaxed), REFUSED.load(Relaxed)]
}

fn hold(buffer: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {3C7B1E52-9A40-4F0D-8B6E-2D5A91C0F7A3}
    const KEY: windows::core::GUID =
        windows::core::GUID::from_u128(0x3c7b1e52_9a40_4f0d_8b6e_2d5a91c0f7a3);
    // SAFETY: live resource and heap; D3D12 retains `heap` until `buffer` is destroyed.
    match unsafe { buffer.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    error = %e,
                    "host copies: placed copy could not hold its shared heap; falling back (said once)"
                );
            });
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cutter, MOST, SLAB, packed};

    const K64: u64 = 64 << 10;

    #[test]
    fn four_copies_of_64_kib_fill_a_heap_and_fifth_needs_another() {
        let mut c = Cutter::default();
        assert_eq!(c.cut(K64), Some(0));
        assert_eq!(c.cut(K64), Some(K64));
        assert_eq!(c.cut(K64), Some(2 * K64));
        assert_eq!(c.cut(K64), Some(3 * K64));
        assert_eq!(c.cut(K64), None);
    }

    #[test]
    fn copies_align_to_64_kib_and_never_exceed_slab() {
        let mut c = Cutter::default();
        assert_eq!(c.cut(1), Some(0));
        assert_eq!(c.cut(K64 + 1), Some(K64));
        assert_eq!(c.cut(K64), Some(3 * K64));
        assert_eq!(c.cut(1), None);

        let mut c = Cutter::default();
        assert_eq!(c.cut(3 * K64), Some(0));
        assert_eq!(c.cut(2 * K64), None);
        assert_eq!(c.cut(K64), Some(3 * K64));
        assert_eq!(c.cut(K64), None);
    }

    #[test]
    fn only_copies_up_to_most_are_packed_and_overflow_safe() {
        assert!(packed(0));
        assert!(packed(K64));
        assert!(packed(MOST));
        assert!(!packed(MOST + 1));
        assert!(!packed(SLAB));
        for size in [u64::MAX, u64::MAX - K64 + 2, u64::MAX - K64 + 1] {
            assert!(!packed(size));
            assert_eq!(Cutter::default().cut(size), None);
        }
    }
}
