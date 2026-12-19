//! Sub-allocator for small CPU-visible VRAM (`GPU_UPLOAD`) buffers.
//!
//! Adapted from `01-vodka` `82200c5` (`GPL-3.0-or-later`, originally adapted
//! from `larp-more-better` `v0.6.3`). Packs small uploaded and taken buffers
//! (`<= 48 KiB` padded) into shared `4 MiB` `GPU_UPLOAD` resources instead of
//! paying a `64 KiB` committed allocation per buffer (major 8–12 GB VRAM win).
//!
//! Invariants:
//! - `ALIGN = 1536 = LCM(512, 256, 16, 12, 8, 4, 2, 1)`, so every slice base
//!   offset and rounded length simultaneously satisfies CBV 256 B alignment,
//!   `CopyTextureRegion` 512 B placed-footprint alignment, 12 B `R32G32B32`
//!   typed views, and 16 B / 4 B structured/raw views.
//! - Uploaded buffer objects (`PoolKind::Uploaded`) and taken WC buffers
//!   (`PoolKind::Taken`) use separate slab pools so transient lifetimes never
//!   pin each other's `4 MiB` slabs.
//! - Freed slices enter a monotonic fence-gated retire queue until
//!   `crate::host::finished() >= retired_at` before returning to their slab's
//!   coalesced free list. Reused slices are zero-initialized on the CPU
//!   (followed by `_mm_sfence()` on `x86_64` for write-combined memory) before
//!   handover so D3D12's zero-initialized buffer invariant holds identically.
//! - Completely empty `4 MiB` slabs (`live == 0 && retiring == 0`) are removed
//!   under the pool lock and dropped strictly outside it, returning VRAM to
//!   WDDM immediately.
//! - Env toggle: `LARP_DIRECT_SLAB=0` disables (default ON for `<= 12 GiB`
//!   adapters with `cardmem::share_pool()` and `GPU_UPLOAD`; `=1` forces ON on
//!   any GPU for A/B).

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Alignment of every slice base offset and length:
/// `LCM(512, 256, 16, 12, 8, 4, 2, 1) = 1536` bytes.
pub(crate) const ALIGN: u64 = 1536;

/// Size of each backing `GPU_UPLOAD` committed buffer (`4 MiB`, multiple of 64 KiB).
const SLAB_SIZE: u64 = 4 << 20;

/// Largest usable extent inside a slab that is an exact multiple of [`ALIGN`].
const USABLE: u64 = (SLAB_SIZE / ALIGN) * ALIGN;

/// Largest allocation including typed-view tail slack (`48 KiB = 32 * 1536`).
/// Larger buffers already achieve >= 75% efficiency in their own 64 KiB
/// committed allocation and would fragment `4 MiB` slabs.
const MAX_SLICE: u64 = 48 << 10;

/// Typed-view tail slack matching `crates/larp-gpu/src/descriptor/host.rs:6802`.
pub(crate) const VIEW_SLACK: u64 = 4096;

/// Largest title-buffer payload eligible for direct slab packing (`44 KiB`).
pub(crate) const MAX_PAYLOAD: u64 = MAX_SLICE - VIEW_SLACK;

const _: () = assert!(ALIGN % 512 == 0);
const _: () = assert!(ALIGN % 256 == 0);
const _: () = assert!(ALIGN % 16 == 0);
const _: () = assert!(ALIGN % 12 == 0);
const _: () = assert!(SLAB_SIZE % (64 << 10) == 0);
const _: () = assert!(MAX_SLICE % ALIGN == 0);
const _: () = assert!(MAX_SLICE < crate::pager::PAGE as u64);

/// Lifetime-separated pool tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Uploaded,
    Taken,
}

/// Pure free-span tracker for a single slab (coalesces adjacent spans on give).
#[derive(Default)]
struct FreeRuns {
    /// `offset -> len`, strictly disjoint and non-adjacent.
    spans: BTreeMap<u64, u64>,
    bytes: u64,
}

impl FreeRuns {
    fn take(&mut self, len: u64) -> Option<u64> {
        if self.bytes < len {
            return None;
        }
        // Best-fit keeps larger coalesced holes intact for larger <= 48 KiB requests.
        let (&at, &span_len) = self
            .spans
            .iter()
            .filter(|&(_, &n)| n >= len)
            .min_by_key(|&(&off, &n)| (n, off))?;
        self.spans.remove(&at);
        if span_len > len {
            self.spans.insert(at + len, span_len - len);
        }
        self.bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut at: u64, mut len: u64) {
        let added = len;
        if let Some((&prev_at, &prev_len)) = self.spans.range(..at).next_back()
            && prev_at + prev_len == at
        {
            self.spans.remove(&prev_at);
            at = prev_at;
            len += prev_len;
        }
        if let Some(&next_len) = self.spans.get(&(at + len)) {
            self.spans.remove(&(at + len));
            len += next_len;
        }
        self.spans.insert(at, len);
        self.bytes += added;
    }
}

/// Pure slice-lifetime & bump/free-list tracker for one `4 MiB` slab.
#[derive(Default)]
struct SlabRanges {
    /// Bytes past this offset have never been handed out (guaranteed zeroed by D3D12).
    bump: u64,
    free: FreeRuns,
    live: u32,
    retiring: u32,
}

impl SlabRanges {
    /// Returns `(offset, needs_zero)`.
    fn take(&mut self, len: u64) -> Option<(u64, bool)> {
        let slice = if let Some(at) = self.free.take(len) {
            (at, true)
        } else if self.bump + len <= USABLE {
            let at = self.bump;
            self.bump += len;
            (at, false)
        } else {
            return None;
        };
        self.live += 1;
        Some(slice)
    }

    fn retire(&mut self) {
        debug_assert!(self.live > 0);
        self.live -= 1;
        self.retiring += 1;
    }

    /// Returns `true` when the slab is completely empty (`live == 0 && retiring == 0`).
    fn reclaim(&mut self, offset: u64, len: u64) -> bool {
        debug_assert!(self.retiring > 0);
        self.retiring -= 1;
        self.free.give(offset, len);
        self.live == 0 && self.retiring == 0
    }
}

struct Slab {
    buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    ranges: SlabRanges,
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent write-combined
// mapping where each live slice owns a strictly disjoint `[offset..offset + len)`.
unsafe impl Send for Slab {}

struct Retired {
    slab_id: u64,
    offset: u64,
    len: u64,
    retired_at: u64,
}

impl Retired {
    #[inline]
    fn ready(&self, finished: u64) -> bool {
        self.retired_at <= finished
    }
}

struct SlabPool {
    next_id: u64,
    slabs: BTreeMap<u64, Slab>,
    retired: VecDeque<Retired>,
}

impl SlabPool {
    const fn new() -> Self {
        Self {
            next_id: 1,
            slabs: BTreeMap::new(),
            retired: VecDeque::new(),
        }
    }

    /// Drains all fence-completed retired slices back into their slabs and
    /// extracts any completely empty slabs to drop strictly outside the lock.
    fn drain_retired(&mut self, finished: u64, dropped: &mut Vec<Slab>) {
        // Fence numbers are sampled under the same pool lock as push_back, so
        // `retired` is monotonic and we can stop at the first busy entry.
        while self.retired.front().is_some_and(|item| item.ready(finished)) {
            let item = self.retired.pop_front().expect("queued direct slab slice");
            let slab = self.slabs.get_mut(&item.slab_id).expect("retiring direct slab");
            if slab.ranges.reclaim(item.offset, item.len) {
                dropped.push(self.slabs.remove(&item.slab_id).expect("empty direct slab"));
            }
        }
    }

    /// Allocates oldest-first so newer slabs empty and return VRAM first.
    fn try_take(&mut self, alloc_len: u64) -> Option<(u64, u64, ID3D12Resource, *mut u8, u64, bool)> {
        for (&slab_id, slab) in &mut self.slabs {
            if let Some((offset, needs_zero)) = slab.ranges.take(alloc_len) {
                return Some((
                    slab_id,
                    offset,
                    slab.buffer.clone(),
                    slab.data,
                    slab.gpu + offset,
                    needs_zero,
                ));
            }
        }
        None
    }
}

// Lock order: `*_CREATING` -> `UPLOADED`/`TAKEN` (never reversed).
static UPLOADED: Mutex<SlabPool> = Mutex::new(SlabPool::new());
static TAKEN: Mutex<SlabPool> = Mutex::new(SlabPool::new());
static UPLOADED_CREATING: Mutex<()> = Mutex::new(());
static TAKEN_CREATING: Mutex<()> = Mutex::new(());
static UNSUPPORTED: AtomicBool = AtomicBool::new(false);

fn pool_for(kind: PoolKind) -> &'static Mutex<SlabPool> {
    match kind {
        PoolKind::Uploaded => &UPLOADED,
        PoolKind::Taken => &TAKEN,
    }
}

fn creating_for(kind: PoolKind) -> &'static Mutex<()> {
    match kind {
        PoolKind::Uploaded => &UPLOADED_CREATING,
        PoolKind::Taken => &TAKEN_CREATING,
    }
}

/// Last owner retires this slice behind the next submission so a command list
/// still being recorded cannot race reuse.
pub(crate) struct DirectLease {
    kind: PoolKind,
    slab_id: u64,
    offset: u64,
    alloc_len: u64,
}

impl Drop for DirectLease {
    fn drop(&mut self) {
        let mut pool = pool_for(self.kind).lock().unwrap_or_else(|e| e.into_inner());
        let slab = pool.slabs.get_mut(&self.slab_id).expect("live direct slab");
        slab.ranges.retire();
        // A list currently being recorded may not have bumped `started()` yet.
        pool.retired.push_back(Retired {
            slab_id: self.slab_id,
            offset: self.offset,
            len: self.alloc_len,
            retired_at: crate::host::started().saturating_add(1),
        });
    }
}

/// Result of a successful sub-allocation from [`alloc`].
pub(crate) struct DirectAlloc {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) data: *mut u8,
    pub(crate) gpu: u64,
    pub(crate) base_offset: u64,
    pub(crate) alloc_len: u64,
    pub(crate) lease: Arc<DirectLease>,
}

// A staged descriptor can outlive its Shadow; capture the exact lease backing
// the GPU address at descriptor creation time.
thread_local! {
    static VIEW_LEASE: RefCell<Option<Option<Arc<DirectLease>>>> = const { RefCell::new(None) };
}

struct ViewLeaseScope(Option<Option<Arc<DirectLease>>>);

impl Drop for ViewLeaseScope {
    fn drop(&mut self) {
        let _ = VIEW_LEASE.replace(self.0.take());
    }
}

pub(crate) fn capture_view_lease<R>(make: impl FnOnce() -> R) -> (R, Option<Arc<DirectLease>>) {
    if ENABLED.get() == Some(&false) {
        return (make(), None);
    }
    let _scope = ViewLeaseScope(VIEW_LEASE.replace(Some(None)));
    let result = make();
    (result, VIEW_LEASE.take().flatten())
}

pub(crate) fn note_view_lease(lease: &Arc<DirectLease>) {
    VIEW_LEASE.with_borrow_mut(|capture| {
        if let Some(held) = capture {
            if held.as_ref().is_some_and(|prev| Arc::ptr_eq(prev, lease)) {
                return;
            }
            debug_assert!(held.is_none(), "a buffer descriptor refers to one direct slab slice");
            *held = Some(Arc::clone(lease));
        }
    });
}

static ENABLED: OnceLock<bool> = OnceLock::new();

fn parse_direct_slab(val: Option<&str>) -> Option<bool> {
    let v = val?.trim().to_ascii_lowercase();
    match v.as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

fn enabled_for(asked: Option<bool>, dedicated: u64) -> bool {
    // Default ON for 8–12 GiB adapters where 64 KiB committed rounding wastes
    // hundreds of MiB; `LARP_DIRECT_SLAB=0` disables and `=1` forces ON for A/B.
    asked.unwrap_or(dedicated != 0 && dedicated <= (12 << 30))
}

fn enabled(host: &crate::host::Host) -> bool {
    !UNSUPPORTED.load(Ordering::Acquire)
        && *ENABLED.get_or_init(|| {
            let asked = parse_direct_slab(std::env::var("LARP_DIRECT_SLAB").ok().as_deref());
            enabled_for(asked, host.adapter_memory())
        })
}

/// Rounded slice length for a title buffer of `len` bytes, or `None` if it
/// exceeds [`MAX_PAYLOAD`] and should use a standalone buffer.
#[inline]
fn slice_len(len: u64) -> Option<u64> {
    if len > MAX_PAYLOAD {
        return None;
    }
    Some((len + VIEW_SLACK).next_multiple_of(ALIGN))
}

#[inline]
fn eligible_slice(len: u64, readback: bool) -> Option<u64> {
    (!readback).then(|| slice_len(len)).flatten()
}

/// Sub-allocates a zero-initialized CPU-visible VRAM slice for a small title
/// buffer (`len <= MAX_PAYLOAD`, non-readback). Returns `None` if disabled,
/// ineligible, or the host lacks `GPU_UPLOAD` / expanded-BAR CVV support.
pub(crate) fn alloc(kind: PoolKind, len: u64, readback: bool) -> Option<DirectAlloc> {
    let alloc_len = eligible_slice(len, readback)?;
    let host = crate::host::host()?;
    if !enabled(host) || !crate::cardmem::share_pool() {
        return None;
    }
    alloc_slice(host, kind, alloc_len)
}

/// Reclaims fence-completed slices across both pools and drops emptied `4 MiB`
/// slabs outside pool locks. Safe to call periodically (e.g. `trim_uploads`).
pub(crate) fn reclaim() {
    let finished = crate::host::finished();
    let mut dropped = Vec::new();
    for kind in [PoolKind::Uploaded, PoolKind::Taken] {
        let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        pool.drain_retired(finished, &mut dropped);
    }
    drop(dropped);
}

fn alloc_slice(host: &crate::host::Host, kind: PoolKind, alloc_len: u64) -> Option<DirectAlloc> {
    let finished = crate::host::finished();
    let mut dropped = Vec::new();
    let hit = {
        let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        pool.drain_retired(finished, &mut dropped);
        pool.try_take(alloc_len)
    };
    drop(dropped);

    let (slab_id, offset, buffer, slab_data, gpu, needs_zero) = match hit {
        Some(h) => h,
        None => {
            // Single-flight slab creation prevents concurrent threads from
            // double-allocating 4 MiB slabs; device allocation still happens
            // outside the pool mutex so lease drops never block.
            let _creating = creating_for(kind).lock().unwrap_or_else(|e| e.into_inner());
            let retry_hit = {
                let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
                pool.try_take(alloc_len)
            };
            match retry_hit {
                Some(h) => h,
                None => {
                    let Some((buf, data)) = host
                        .card_mapped_buffer_as(crate::hostmem::Pool::Copies, SLAB_SIZE, true)
                        .filter(|(_, p)| !p.is_null())
                    else {
                        UNSUPPORTED.store(true, Ordering::Release);
                        return None;
                    };
                    crate::host::name(&buf, || match kind {
                        PoolKind::Uploaded => "direct slab: uploaded buffer objects (4 MiB)".into(),
                        PoolKind::Taken => "direct slab: taken WC buffers (4 MiB)".into(),
                    });
                    // SAFETY: `buf` is a live committed D3D12 buffer.
                    let base_gpu = unsafe { buf.GetGPUVirtualAddress() };
                    let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
                    let slab_id = pool.next_id;
                    pool.next_id += 1;
                    let ret_buf = buf.clone();
                    pool.slabs.insert(
                        slab_id,
                        Slab {
                            buffer: buf,
                            data,
                            gpu: base_gpu,
                            ranges: SlabRanges {
                                bump: alloc_len,
                                live: 1,
                                ..SlabRanges::default()
                            },
                        },
                    );
                    (slab_id, 0, ret_buf, data, base_gpu, false)
                }
            }
        }
    };

    // SAFETY: `[offset..offset + alloc_len)` is exclusively owned by this lease
    // within the live `4 MiB` slab mapping (`offset + alloc_len <= USABLE < SLAB_SIZE`).
    let ptr = unsafe { slab_data.add(offset as usize) };
    if needs_zero {
        // SAFETY: exclusive write to reused slice before publishing to GPU/caller;
        // `_mm_sfence()` orders write-combined stores before subsequent submission.
        unsafe {
            std::ptr::write_bytes(ptr, 0, alloc_len as usize);
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
        }
    }

    Some(DirectAlloc {
        buffer,
        data: ptr,
        gpu,
        base_offset: offset,
        alloc_len,
        lease: Arc::new(DirectLease {
            kind,
            slab_id,
            offset,
            alloc_len,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_lcm_and_slice_len_cap_invariants() {
        for div in [1u64, 2, 4, 8, 12, 16, 256, 512] {
            assert_eq!(ALIGN % div, 0, "ALIGN={ALIGN} must divide by {div}");
        }
        assert_eq!(USABLE % ALIGN, 0);
        assert!(USABLE <= SLAB_SIZE);
        assert_eq!(MAX_SLICE, 48 << 10);
        assert_eq!(MAX_SLICE % ALIGN, 0);
        assert_eq!(slice_len(0), Some(3 * ALIGN));
        assert_eq!(slice_len(1), Some(3 * ALIGN));
        assert_eq!(slice_len(MAX_PAYLOAD), Some(MAX_SLICE));
        assert_eq!(slice_len(MAX_PAYLOAD + 1), None);
        assert_eq!(eligible_slice(1024, false), Some(slice_len(1024).unwrap()));
        assert_eq!(eligible_slice(1024, true), None);
    }

    #[test]
    fn env_toggle_and_vram_auto_gate() {
        assert_eq!(parse_direct_slab(Some("0")), Some(false));
        assert_eq!(parse_direct_slab(Some("false")), Some(false));
        assert_eq!(parse_direct_slab(Some("OFF")), Some(false));
        assert_eq!(parse_direct_slab(Some("no")), Some(false));
        assert_eq!(parse_direct_slab(Some("1")), Some(true));
        assert_eq!(parse_direct_slab(Some("true")), Some(true));
        assert_eq!(parse_direct_slab(None), None);

        assert!(!enabled_for(Some(false), 8 << 30));
        assert!(enabled_for(Some(true), 24 << 30));
        assert!(!enabled_for(None, 0));
        assert!(enabled_for(None, 8 << 30));
        assert!(enabled_for(None, 12 << 30));
        assert!(!enabled_for(None, 16 << 30));
    }

    #[test]
    fn freelist_coalesces_left_right_both_and_prevents_overlap() {
        let mut free = FreeRuns::default();
        // Place [0, A), [2A, 3A), [4A, 5A).
        free.give(0, ALIGN);
        free.give(2 * ALIGN, ALIGN);
        free.give(4 * ALIGN, ALIGN);
        assert_eq!(free.spans.len(), 3);
        assert_eq!(free.bytes, 3 * ALIGN);

        // Bridge left + right: [A, 2A) merges [0, 3A).
        free.give(ALIGN, ALIGN);
        assert_eq!(free.spans.len(), 2);
        assert_eq!(free.spans.get(&0), Some(&(3 * ALIGN)));

        // Extend right: [3A, 4A) merges all into [0, 5A).
        free.give(3 * ALIGN, ALIGN);
        assert_eq!(free.spans.len(), 1);
        assert_eq!(free.spans.get(&0), Some(&(5 * ALIGN)));
        assert_eq!(free.bytes, 5 * ALIGN);

        // Left-only merge: [5A, 6A) -> [0, 6A).
        free.give(5 * ALIGN, ALIGN);
        assert_eq!(free.spans.len(), 1);
        assert_eq!(free.spans.get(&0), Some(&(6 * ALIGN)));

        // Exact take drains completely.
        assert_eq!(free.take(6 * ALIGN), Some(0));
        assert!(free.spans.is_empty());
        assert_eq!(free.bytes, 0);
    }

    #[test]
    fn fragmentation_best_fit_reuse_and_zero_flag() {
        let mut r = SlabRanges::default();
        let (a, z_a) = r.take(ALIGN).unwrap(); // [0, A)
        let (b, z_b) = r.take(2 * ALIGN).unwrap(); // [A, 3A)
        let (c, z_c) = r.take(ALIGN).unwrap(); // [3A, 4A)
        let (d, z_d) = r.take(4 * ALIGN).unwrap(); // [4A, 8A)
        assert!(!z_a && !z_b && !z_c && !z_d);
        assert_eq!((a, b, c, d), (0, ALIGN, 3 * ALIGN, 4 * ALIGN));

        // Free [0, A) and [4A, 8A) leaving [A, 3A) and [3A, 4A) live.
        r.retire();
        assert!(!r.reclaim(a, ALIGN));
        r.retire();
        assert!(!r.reclaim(d, 4 * ALIGN));

        // Best-fit for 2A picks [4A, 8A) (splitting off [6A, 8A)), NOT [0, A).
        let (e, z_e) = r.take(2 * ALIGN).unwrap();
        assert!(z_e, "reused slice must request CPU zeroing");
        assert_eq!(e, 4 * ALIGN);

        // Best-fit for 1A picks the exact 1A hole at 0 instead of splitting [6A, 8A).
        let (f, z_f) = r.take(ALIGN).unwrap();
        assert!(z_f);
        assert_eq!(f, 0);

        // Request larger than remaining 2A hole bumps virgin frontier cleanly.
        let (g, z_g) = r.take(3 * ALIGN).unwrap();
        assert!(!z_g, "virgin bump slice is already D3D12-zeroed");
        assert_eq!(g, 8 * ALIGN);

        // Reclaim everything -> completely empty.
        for (off, len) in [(b, 2 * ALIGN), (c, ALIGN), (e, 2 * ALIGN), (f, ALIGN)] {
            r.retire();
            assert!(!r.reclaim(off, len));
        }
        r.retire();
        assert!(r.reclaim(g, 3 * ALIGN), "slab must report empty on final reclaim");
        assert_eq!(r.free.bytes, r.bump);
        assert_eq!(r.free.spans.len(), 1);
    }

    #[test]
    fn slab_retirement_respects_fence_and_empty_invariants() {
        let mut r = SlabRanges::default();
        let (a, _) = r.take(3 * ALIGN).unwrap();
        let (b, _) = r.take(3 * ALIGN).unwrap();
        assert_eq!(r.live, 2);
        assert_eq!(r.retiring, 0);

        // Both retired, zero reclaimed -> slab must NOT report empty.
        r.retire();
        r.retire();
        assert_eq!(r.live, 0);
        assert_eq!(r.retiring, 2);

        let q1 = Retired { slab_id: 1, offset: a, len: 3 * ALIGN, retired_at: 10 };
        let q2 = Retired { slab_id: 1, offset: b, len: 3 * ALIGN, retired_at: 12 };
        assert!(!q1.ready(9));
        assert!(q1.ready(10));
        assert!(!q2.ready(10));
        assert!(q2.ready(12));

        assert!(!r.reclaim(q1.offset, q1.len));
        assert_eq!(r.retiring, 1);
        assert!(r.reclaim(q2.offset, q2.len));
        assert_eq!(r.retiring, 0);
    }

    #[test]
    fn view_lease_capture_dedups_and_restores_scope() {
        let l1 = Arc::new(DirectLease {
            kind: PoolKind::Uploaded,
            slab_id: 999,
            offset: 0,
            alloc_len: ALIGN,
        });
        let l1_ptr = Arc::as_ptr(&l1);
        let ((), outer) = capture_view_lease(|| {
            note_view_lease(&l1);
            note_view_lease(&l1); // duplicate same-lease note is a no-op
            let l2 = Arc::new(DirectLease {
                kind: PoolKind::Taken,
                slab_id: 1000,
                offset: 0,
                alloc_len: ALIGN,
            });
            let l2_ptr = Arc::as_ptr(&l2);
            let ((), inner) = capture_view_lease(|| note_view_lease(&l2));
            assert_eq!(inner.as_ref().map(Arc::as_ptr), Some(l2_ptr));
            // Dummy test leases are not registered in global pools; skip Drop lookup.
            std::mem::forget((inner, l2));
        });
        assert_eq!(outer.as_ref().map(Arc::as_ptr), Some(l1_ptr));
        std::mem::forget((outer, l1));
    }
}
