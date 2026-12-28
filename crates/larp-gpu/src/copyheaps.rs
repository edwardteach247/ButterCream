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

//! Heap creation is serialized, but the filling lock is dropped before any
//! call to the host device. Threads waiting for a new heap sleep on its
//! condition variable instead of holding the lock (`02-larpcity #654`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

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

fn wants_for(size: u64, pack_copies: bool) -> bool {
    pack_copies && packed(size)
}

/// Whether `copyheaps` should take a copy buffer of `size` bytes instead of
/// `ownedslab` (`02-larpcity`, `W15C-3`).
pub(crate) fn wants(size: u64) -> bool {
    wants_for(size, crate::cardmem::pack_copies())
}
const _: () = assert!(MOST % STEP == 0);

struct Filling<H> {
    heap: H,
    cutter: Cutter,
}

struct FillingState<H> {
    current: Option<Filling<H>>,
    creating: bool,
}

struct Allocator<H> {
    state: Mutex<FillingState<H>>,
    ready: Condvar,
}

impl<H: Clone> Allocator<H> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(FillingState {
                current: None,
                creating: false,
            }),
            ready: Condvar::new(),
        }
    }

    /// Reserves a place, making one heap at a time and never holding the
    /// filling lock while `make` calls the host device or an old heap drops.
    fn place(&self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64)> {
        if !packed(size) {
            return None;
        }
        let mut make = Some(make);
        loop {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = state.current.as_mut()
                && let Some(offset) = f.cutter.cut(size)
            {
                return Some((f.heap.clone(), offset));
            }
            if state.creating {
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                drop(state);
                continue;
            }
            state.creating = true;
            drop(state);
            let creating = Creating { allocator: self, active: true };
            let make = make.take()?;
            let made = make().and_then(|heap| {
                let mut cutter = Cutter::default();
                let offset = cutter.cut(size)?;
                Some((heap, cutter, offset))
            });
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some((heap, cutter, offset)) = made else {
                creating.finish(&mut state);
                return None;
            };
            let old = state.current.replace(Filling { heap: heap.clone(), cutter });
            creating.finish(&mut state);
            drop(state);
            // Drop the outgoing heap outside `FILLING` so driver release waits never block peers (#6276/#654).
            drop(old);
            return Some((heap, offset));
        }
    }
}

struct Creating<'a, H> {
    allocator: &'a Allocator<H>,
    active: bool,
}

impl<H> Creating<'_, H> {
    fn finish(mut self, state: &mut FillingState<H>) {
        state.creating = false;
        self.active = false;
        self.allocator.ready.notify_all();
    }
}

impl<H> Drop for Creating<'_, H> {
    fn drop(&mut self) {
        if self.active {
            let mut state = self.allocator.state.lock().unwrap_or_else(|e| e.into_inner());
            state.creating = false;
            self.allocator.ready.notify_all();
        }
    }
}

static FILLING: Allocator<ID3D12Heap> = Allocator::new();

static PLACED: AtomicU64 = AtomicU64::new(0);
static HEAPS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static BUDGET_PAUSES: AtomicU64 = AtomicU64::new(0);

/// Maximum pre-allocated 256 KiB shared heaps kept in the background refill
/// queue on AMD `<13 GiB` GPUs (31 buffered + 1 in-flight = 32 heaps / `8 MiB`).
const FRESH_HEAPS: usize = 32;
const BUDGET_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(250);

#[derive(Debug, PartialEq, Eq)]
enum NewHeap<H> {
    Ready(H),
    BudgetPause,
    Fatal,
}

struct FreshHeaps<H> {
    ready: Mutex<std::sync::mpsc::Receiver<H>>,
    /// Signals the producer to exit even while sleeping in `BudgetPause`.
    _live: std::sync::Arc<()>,
}

impl<H> FreshHeaps<H> {
    fn try_pop(&self) -> Option<H> {
        self.ready.try_lock().ok()?.try_recv().ok()
    }
}

/// Returns whether DXGI VRAM headroom covers refilling the full `FRESH_HEAPS`
/// queue (`32 * 256 KiB = 8 MiB`). Before any pause, an unavailable snapshot
/// (`None`) preserves startup creation; after a budget pause, only a strictly
/// positive headroom sample resumes refilling (`37-legend aaf73a0a`).
fn has_heap_budget(last: Option<crate::cardmem::Figures>, paused: bool) -> bool {
    let needed = FRESH_HEAPS as u64 * SLAB;
    match last {
        None => !paused,
        Some(f) => f.budget > 0 && f.budget.saturating_sub(f.used) >= needed,
    }
}

fn fresh_heaps<H: Send + 'static>(
    make: impl FnMut(bool) -> NewHeap<H> + Send + 'static,
) -> Option<FreshHeaps<H>> {
    fresh_heaps_with_delay(make, BUDGET_RETRY_DELAY)
}

fn fresh_heaps_with_delay<H: Send + 'static>(
    mut make: impl FnMut(bool) -> NewHeap<H> + Send + 'static,
    retry_delay: std::time::Duration,
) -> Option<FreshHeaps<H>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(FRESH_HEAPS - 1);
    let live = std::sync::Arc::new(());
    let owner = std::sync::Arc::downgrade(&live);
    std::thread::Builder::new()
        .name("larp-copy-heaps".into())
        .spawn(move || {
            let mut paused = false;
            loop {
                match make(paused) {
                    NewHeap::Ready(heap) => {
                        paused = false;
                        // Off-lock send; on disconnect `heap` drops with no mutex held.
                        if tx.send(heap).is_err() {
                            break;
                        }
                    }
                    NewHeap::BudgetPause => {
                        if !paused && BUDGET_PAUSES.fetch_add(1, Relaxed) == 0 {
                            tracing::info!(
                                heaps = FRESH_HEAPS,
                                slab = SLAB,
                                "host copies: pausing background 256 KiB heap refill at VRAM budget; will resume when positive headroom returns"
                            );
                        }
                        paused = true;
                        std::thread::sleep(retry_delay);
                        if owner.strong_count() == 0 {
                            break;
                        }
                    }
                    NewHeap::Fatal => break,
                }
            }
        })
        .ok()?;
    Some(FreshHeaps { ready: Mutex::new(rx), _live: live })
}

fn make_heap(host: &crate::host::Host) -> Option<ID3D12Heap> {
    let heap = host.buffer_heap(Pool::Copies, SLAB)?;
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
    Some(heap)
}

fn pop_fresh_heap() -> Option<ID3D12Heap> {
    static QUEUE: std::sync::OnceLock<Option<FreshHeaps<ID3D12Heap>>> = std::sync::OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let host = crate::host::host_if_initialized()?;
        if !crate::cardmem::pack_copies() {
            return None;
        }
        fresh_heaps(move |paused| {
            if !has_heap_budget(crate::cardmem::cached_figures(), paused) {
                return NewHeap::BudgetPause;
            }
            make_heap(host).map_or(NewHeap::Fatal, NewHeap::Ready)
        })
    });
    queue.as_ref()?.try_pop()
}

fn place(size: u64) -> Option<(ID3D12Heap, u64)> {
    FILLING.place(size, || pop_fresh_heap().or_else(|| make_heap(crate::host::host()?)))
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
    use super::{Allocator, Cutter, MOST, SLAB, packed, wants_for};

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
        assert!(wants_for(K64, true));
        assert!(wants_for(MOST, true));
        assert!(!wants_for(MOST + 1, true));
        assert!(!wants_for(SLAB, true));
        assert!(!wants_for(K64, false));
        for size in [u64::MAX, u64::MAX - K64 + 2, u64::MAX - K64 + 1] {
            assert!(!packed(size));
            assert_eq!(Cutter::default().cut(size), None);
        }
    }

    #[test]
    fn host_creation_and_old_heap_release_happen_outside_the_lock() {
        use std::sync::{
            Arc, Weak,
            atomic::{AtomicBool, Ordering},
        };

        #[derive(Clone)]
        struct DropProbe {
            allocator: Weak<Allocator<DropProbe>>,
            dropped_while_locked: Arc<AtomicBool>,
        }

        impl Drop for DropProbe {
            fn drop(&mut self) {
                if let Some(allocator) = self.allocator.upgrade()
                    && allocator.state.try_lock().is_err()
                {
                    self.dropped_while_locked.store(true, Ordering::Relaxed);
                }
            }
        }

        let allocator = Arc::new(Allocator::<DropProbe>::new());
        let dropped_while_locked = Arc::new(AtomicBool::new(false));
        let per_heap = (SLAB / K64) as usize;
        for _ in 0..=per_heap {
            let allocator_ref = Arc::clone(&allocator);
            let dropped_ref = Arc::clone(&dropped_while_locked);
            let (heap, _) = allocator
                .place(K64, || {
                    assert!(allocator_ref.state.try_lock().is_ok());
                    Some(DropProbe {
                        allocator: Arc::downgrade(&allocator_ref),
                        dropped_while_locked: dropped_ref,
                    })
                })
                .expect("a 64 KiB copy fits in a fresh heap");
            drop(heap);
        }
        assert!(!dropped_while_locked.load(Ordering::Relaxed));
    }

    #[test]
    fn concurrent_copies_share_exactly_four_slots_per_heap_and_failure_unblocks() {
        use std::sync::{Arc, Barrier, atomic::{AtomicUsize, Ordering}};
        use std::thread;

        const THREADS: usize = 8;
        let per_heap = (SLAB / K64) as usize;
        let allocator = Arc::new(Allocator::<usize>::new());
        let created = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(THREADS));
        let workers = (0..THREADS)
            .map(|_| {
                let allocator = Arc::clone(&allocator);
                let created = Arc::clone(&created);
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    start.wait();
                    allocator
                        .place(K64, || Some(created.fetch_add(1, Ordering::Relaxed)))
                        .expect("a 64 KiB copy fits in a fresh heap")
                })
            })
            .collect::<Vec<_>>();
        let mut places: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        places.sort_unstable();
        let mut expected = Vec::new();
        for heap in 0..(THREADS / per_heap) {
            for slot in 0..per_heap {
                expected.push((heap, slot as u64 * K64));
            }
        }
        assert_eq!(created.load(Ordering::Relaxed), THREADS / per_heap);
        assert_eq!(places, expected);

        assert!(allocator.place(K64, || None).is_none());
        assert!(!allocator.state.lock().unwrap().creating);
        assert!(allocator.place(K64, || Some(99)).is_some());
    }

    #[test]
    fn budget_check_requires_positive_room_to_resume_after_pause() {
        use super::{FRESH_HEAPS, SLAB, has_heap_budget};
        let needed = FRESH_HEAPS as u64 * SLAB;
        let fig = |used, budget| Some(crate::cardmem::Figures { used, budget, system: budget.saturating_mul(2) });
        assert_eq!(FRESH_HEAPS, 32);
        assert!(has_heap_budget(None, false));
        assert!(!has_heap_budget(None, true));
        assert!(!has_heap_budget(fig(0, 0), false));
        assert!(!has_heap_budget(fig(0, 0), true));
        assert!(!has_heap_budget(fig(2, needed + 1), false));
        assert!(!has_heap_budget(fig(2, needed + 1), true));
        assert!(!has_heap_budget(fig(u64::MAX, needed + 1), true));
        assert!(has_heap_budget(fig(0, needed), false));
        assert!(has_heap_budget(fig(1, needed + 1), true));
    }

    #[test]
    fn budget_pause_resumes_on_positive_room_and_preserves_queue() {
        use super::NewHeap::*;
        use std::time::Duration;
        let mut steps = [
            (false, Ready(1)),
            (false, BudgetPause),
            (true, BudgetPause),
            (true, Ready(2)),
            (false, Ready(3)),
            (false, Fatal),
        ]
        .into_iter();
        let heaps = super::fresh_heaps_with_delay(
            move |paused| {
                let (expected, step) = steps.next().expect("extra refill step");
                assert_eq!(paused, expected);
                step
            },
            Duration::from_millis(1),
        )
        .unwrap();
        let rx = heaps.ready.lock().unwrap();
        for expected in [1, 2, 3] {
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(expected));
        }
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Err(std::sync::mpsc::RecvTimeoutError::Disconnected));
    }

    #[test]
    fn budget_pause_exits_when_receiver_drops() {
        use std::sync::mpsc::{RecvTimeoutError, channel};
        use std::time::Duration;
        let (entered, observed) = channel();
        let (release, proceed) = channel();
        let heaps = super::fresh_heaps_with_delay(
            move |_| {
                let _ = entered.send(());
                let _ = proceed.recv();
                super::NewHeap::<()>::BudgetPause
            },
            Duration::from_millis(1),
        )
        .unwrap();
        observed.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(heaps);
        release.send(()).unwrap();
        assert_eq!(observed.recv_timeout(Duration::from_secs(5)), Err(RecvTimeoutError::Disconnected));
    }

    #[test]
    fn fresh_heaps_caps_queue_at_32_and_stops_on_fatal() {
        use std::sync::mpsc::{RecvTimeoutError, TryRecvError, channel};
        use std::time::Duration;
        let (produced_tx, produced_rx) = channel();
        let mut next_id = 0usize;
        let heaps = super::fresh_heaps_with_delay(
            move |_| {
                if next_id >= super::FRESH_HEAPS + 2 {
                    return super::NewHeap::Fatal;
                }
                let id = next_id;
                next_id += 1;
                let _ = produced_tx.send(id);
                super::NewHeap::Ready(id)
            },
            Duration::from_millis(1),
        )
        .unwrap();
        for expected in 0..super::FRESH_HEAPS {
            assert_eq!(produced_rx.recv_timeout(Duration::from_secs(5)), Ok(expected));
        }
        // Queue holds 31 buffered + 1 blocked in producer = 32 max before a pop.
        assert!(matches!(
            produced_rx.recv_timeout(Duration::from_millis(50)),
            Err(RecvTimeoutError::Timeout)
        ));
        for expected in 0..(super::FRESH_HEAPS + 2) {
            let mut got = None;
            for _ in 0..500 {
                if let Some(id) = heaps.try_pop() {
                    got = Some(id);
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(got, Some(expected));
        }
        assert!(matches!(heaps.ready.lock().unwrap().try_recv(), Err(TryRecvError::Empty | TryRecvError::Disconnected)));
        assert_eq!(
            heaps.ready.lock().unwrap().recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Disconnected)
        );
    }
}
