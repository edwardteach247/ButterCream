//! Host views made once per record, for the lists of view slots a draw's
//! tables are read through (`crate::draw`, `table_lists`).
//!
//! The title makes a view once, when it makes the resource, and a draw
//! copies its 32-byte record into the draw's table. None of the making of
//! the record's host view depends on the draw: here a record's host view is
//! made once, in a slot of the staged region of the shader-visible view
//! heap made first ([`use_region`]), and a list names that slot itself.
//! The staged slot holds its host resource. A list takes no hold of the
//! staged views it names: a view that ends waits, its slot and its host
//! resource kept, until every list that could have named it has ended (the
//! order of lists, below).
//!
//! A staged view is the view [`super::host::make`] makes for its record
//! until one of these, which are all there is:
//! - the title releases the resource a table entry's view names
//!   ([`forgot`]): the entry's generation moves;
//! - the host copy a buffer view found by address stops being the answer
//!   for that address ([`changed`]: a title buffer registered or
//!   unregistered there, a taken copy let go, a window made).
//!   A window of memory outside buffers and a texture's host copy are let
//!   go only when nothing holds their host resource, and a staged view
//!   holds it: they do not change under one;
//! - with `crate::texevents` or `crate::formatviews` on, the texture a
//!   placed texture's view shows changes: its entry is made, replaced or
//!   removed at the title's events, or a texture object comes to lie or
//!   lies no more at its address ([`changed`] of the address, by
//!   `crate::texevents` and `crate::resource`).
//!
//! Each is told at its event, and the views it meets answer no more from
//! then on: a bind finds none and makes the view again, in another slot
//! (the old one ends, below, when it is let go). Nothing is checked at a
//! use.
//!
//! **The order of lists.** A draw state that names staged slots is *live*
//! ([`Live`]) from its first bind of tables through lists, with a serial of
//! a count that only grows, until its submission has run or it is reset or
//! dropped (`crate::draw`'s `State`: the title's list, with every host list
//! it was cut into). A staged view ends in one of these ways, which are all
//! there are: a kept view of a table's entry let go or replaced in its
//! entry ([`sweep`], a making); a view kept by address taken out of its map
//! (a change met it, [`sweep`]); a view made at a bind that a change met
//! while it was made (it was never put where another finds it); a set of
//! views of per-frame memory let go by its thread ([`FrameSet`]). Each first
//! makes the view answer no more (the entry's word cleared or replaced and
//! its place in the entry with it, the map's entry removed, the set's slots'
//! owners cleared), and only then reads the count as its stamp and waits
//! ([`retire`]); its slots go back and its host resources are let go when no
//! live list has a serial at or below the stamp. The serial is given and the
//! stamp read under one lock ([`ORDER`]): a list made live after the stamp
//! sees the view answer no more at its first look, and every list that may
//! have looked before is live with a serial at or below the stamp. So what a
//! live list found stands until it ends: a slot it named shows the same
//! view, and the view (its record, its resolved copy or texture) is read
//! through a plain reference, with no lock and no reference count taken for
//! the list ([`take`], [`find`]). A list that stays live holds back every view that
//! ends after it was made live (the report gives the age of the oldest).
//!
//! A view the title made of no resource (its own null views, shown where a
//! pass binds nothing) is staged as the host's null view of its kind.
//!
//! Views not staged, made at a single slot of the list's own: views whose
//! making is refused (they may be made later), and views when no staging
//! slot is free.
//!
//! **Views of resources** (records of a table entry, `super::Views`) are
//! kept in a table by the entry's index: one word answers the generation
//! it was made for and its slot ([`quick`]). A record's entry is locked
//! while its view is made, so it is made once.
//!
//! **Views of placed memory whose end the layer is told** are kept the
//! same way, in a table of their own ([`PLACED_TABLE`]): shader views of
//! placed textures and of mip handles, and views of the buffers of
//! streamed memory (`crate::pieces`: a view the title makes of a buffer
//! object placed in a streamed resource names the object's piece). Their
//! records name the view whole and have no index of `super::Views`; the
//! entry is given at the title's write of the view ([`carry`], [`named`])
//! and its number and generation ride in the record's carried words, which
//! the title's fills and copies take along. A record is not written again
//! when its view's slot changes (a change of what lies at the address, the
//! view let go as idle), so it cannot carry the slot: it carries the entry,
//! whose word gives the slot of the moment. An entry ends when what lies at
//! its address leaves ([`left`]: the registry's entry removed, a mip handle
//! released, `crate::texevents`; a piece released, `crate::pieces`), which
//! is what bounds the table: a title writes views of placed memory without
//! end, and nothing else says when the last record naming one is gone. A
//! view placed at the memory of a texture object ends so only where that
//! memory is released; elsewhere its entry stays, as its texture does
//! (`crate::resource` `PLACED_TEXTURES`). A record whose entry ended names
//! its view by the path below.
//!
//! Other views of placed memory that outlive a frame (placed buffers
//! outside the graphics heap and the pieces' range, whose end nothing
//! tells; a record that carries no entry, or one that ended) are kept in
//! maps by the record's words ([`SHARED`]), and a change finds those it
//! meets by their range ([`RANGED_PLACED`]) and says so on the view. All
//! let a view go that no list used for [`IDLE_FRAMES`] frames ([`sweep`]).
//!
//! **Views of per-frame memory** are not kept so. A placed buffer view
//! whose memory lies in the title's graphics heap (the transient pool and
//! the frame heaps: memory the title hands out anew every frame, with a
//! view made over it by a device call at each use) is made when the title makes it ([`carry`]), by the
//! calling thread, in a staging slot of that thread's set for the frame
//! ([`FrameSet`]); the record carries the slot, the set and the view's
//! place in it, and a bind takes the slot, and the view there
//! ([`Heap::framed`]), while the set has it ([`Heap::owner`]). A record
//! without one (made before the staging region was, or met by a change
//! since) is made by the thread that binds it, in its set, and found again
//! by that thread in that frame only. A set ends when its thread has begun
//! another frame, and its slots wait together as a staged view's does.
//!
//! **Views of bytes of the fed heap** are not made at all: a placed shader
//! view the title describes as raw or structured, whose buffer and bytes
//! lie in the graphics heap fed in the card's memory (`crate::heapfeed`),
//! reads the fed heap's one copy at a place that stands for the run,
//! whatever the title registers or releases (`super::host::fed_bytes` says
//! why). Its record carries the bytes' address and length
//! ([`carried_bytes`]), and a table's list names them by their place in the
//! heap view (`crate::draw`'s `bytes_word`): no slot, no view, nothing to
//! end. Typed and unordered views, views outside the fed heap, and all of
//! them before the fed heap's card buffer is made keep the path above (counted by why,
//! [`ways`]); so does one whose bytes a list cannot name so, and one read
//! by a stage whose program takes its entry as a slot alone, made at a bind.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed,
};
use std::sync::atomic::{Ordering::Release, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::{KIND_SHIFT, MIP, PLACED, Record, View, view_at};
use crate::object::This;

/// Slots a thread takes from the region at a time.
const BLOCK: u32 = 256;
/// Frames after its last use at which a kept view is let go, and how often
/// the submitting thread looks.
const IDLE_FRAMES: u64 = 4;
const SWEEP_FRAMES: u64 = 4;
/// The views of per-frame memory a thread has in one set at most: past it
/// the thread begins another set within the frame (a title that presents
/// nothing for a long time has no frames to end one).
const FRAMED_MOST: usize = 1 << 15;
/// Changes of host copies kept for those that ask what was told since a
/// count ([`met_since`], [`changes_in`]). Sized to absorb large streaming
/// bursts without overflowing into an 85k-slot `heap_pass all=true` rescan;
/// grows dynamically up to [`LOG_CAP`] while unread by `changes_in`.
const LOG: usize = 262_144;
const LOG_CAP: usize = 1_048_576;
static CHANGES_CONSUMED: AtomicU64 = AtomicU64::new(0);
const BUFFER: u32 = 1;

/// On lines of memory of its own (64 bytes each): what recording threads
/// write, kept off the lines of what every one of them reads at each view
/// it names (a write to a line sends it from the other processors' caches).
#[repr(align(64))]
struct Apart<T>(T);

impl<T> std::ops::Deref for Apart<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

struct Heap {
    /// Held for its slots.
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: usize,
    /// The heap's slot of staging slot 0 (the region's first slot in the
    /// shader-visible view heap), and how many staging slots there are.
    base: u32,
    slots: u32,
    /// Slots never handed out start here.
    next: Apart<AtomicU32>,
    /// The heap's table of raw view shifts (`super::host::write_shift`).
    shifts: Option<Arc<super::host::Shifts>>,
    /// Slots given back.
    free: Apart<Mutex<Vec<u32>>>,
    /// Of each staging slot, the serial of the set of views of per-frame
    /// memory ([`FrameSet`]) that has it while the view there stands; 0:
    /// none (a slot of a kept view, a free one, or a view a change met).
    owner: Box<[AtomicU64]>,
    /// Of each staging slot, the view of per-frame memory a set made there
    /// ([`FrameSet::add`], stored before the owner): what a record that
    /// carries the slot is found by while its owner is the record's set.
    /// Null once the slot went back.
    framed: Box<[AtomicPtr<Framed>]>,
    /// Per-staging-slot invalidation generation (always odd & non-zero: initialized
    /// to 1, bumped by `+2` with `Release` at every invalidation site right after
    /// clearing `e.key` / `kept.met` / `heap.owner` and BEFORE `retire()`).
    slot_gen: Box<[AtomicU32]>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

/// The region of the shader-visible view heap made first
/// (`super::host::HostHeap::new`).
static REGION: Apart<OnceLock<Heap>> = Apart(OnceLock::new());

/// Staging slots `base..base + slots` of the
/// shader-visible view heap `heap` (its slot 0 at `cpu`, `step` bytes
/// apart) hold the staged views; its table of raw view shifts is
/// `shifts`. The first view heap made gives them; a later one is told
/// nothing.
pub(crate) fn use_region(
    heap: &ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    base: u32,
    slots: u32,
    shifts: Option<Arc<super::host::Shifts>>,
) {
    let made = REGION.set(Heap {
        _heap: heap.clone(),
        cpu: cpu + base as usize * step as usize,
        step: step as usize,
        next: Apart(AtomicU32::new(0)),
        shifts,
        free: Apart(Mutex::new(Vec::new())),
        base,
        slots,
        owner: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        framed: (0..slots).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(),
        slot_gen: (0..slots).map(|_| AtomicU32::new(1)).collect(),
    });
    if made.is_err() {
        tracing::warn!("staged views: a second shader-visible view heap, the lists of its tables name single slots, not staged views");
    }
}

/// Whether `heap` is the view heap that holds the staged views.
pub(crate) fn region_in(heap: &ID3D12DescriptorHeap) -> bool {
    REGION.get().is_some_and(|r| windows::core::Interface::as_raw(&r._heap) == windows::core::Interface::as_raw(heap))
}

fn heap() -> Option<&'static Heap> {
    REGION.get()
}

#[inline(always)]
fn bump_slot_gen_raw(heap: &Heap, slot: u32) {
    if let Some(g) = heap.slot_gen.get(slot as usize) {
        g.fetch_add(2, Release);
    }
}

#[inline(always)]
fn bump_slot_gen_slot(slot: u32) {
    if let Some(heap) = heap() {
        bump_slot_gen_raw(heap, slot);
    }
}

#[inline(always)]
fn bump_slot_gen_index(index: u32) {
    if let Some(heap) = heap()
        && let Some(slot) = index.checked_sub(heap.base)
    {
        bump_slot_gen_raw(heap, slot);
    }
}

/// Bumps `slot_gen` on invalidation so `KEPT_SLOT` detects slot reuse per-slot.

/// The staging slot heap slot `index` is, numbered from 0 (`crate::draw`'s
/// bits per slot); none outside the region.
#[allow(dead_code)]
pub(crate) fn numbered(index: u32) -> Option<usize> {
    let heap = heap()?;
    index.checked_sub(heap.base).filter(|&n| n < heap.slots).map(|n| n as usize)
}

/// Where staging slot `slot` is.
fn cpu(heap: &Heap, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.cpu + slot as usize * heap.step }
}

/// A host view in a staging slot, with the host resource it shows. Its
/// slot is given back and its resource let go when its kept view is
/// dropped, which only the order of lists does ([`retire`]).
pub(crate) struct Staged {
    slot: u32,
    /// The slot's index in its heap.
    index: u32,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    null_shape: super::host::NullShape,
    resource: Option<ID3D12Resource>,
    /// Diagnostics: what its making noted (`crate::nullviews::last`), for
    /// the stages that read it.
    #[cfg(feature = "diagnostics")]
    why: u8,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Staged {}
// SAFETY: as above.
unsafe impl Sync for Staged {}

/// A retired staged slot and its optional host resource, released on
/// `larp-reaper` only after in-flight GPU submissions have finished reading the
/// slot; its raw-view shift is cleared (and, in `diagnostics` builds, its
/// descriptor is overwritten with a type-matched null view) before returning
/// the slot to `heap.free` and dropping `resource`.
struct RetiredStaged {
    slot: u32,
    index: u32,
    #[cfg(feature = "diagnostics")]
    null_shape: super::host::NullShape,
    resource: Option<ID3D12Resource>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RetiredStaged {}

impl Drop for RetiredStaged {
    fn drop(&mut self) {
        if let Some(heap) = heap() {
            // Private free-listed staging slots are only returned after in-flight
            // GPU submissions land and are ALWAYS overwritten with a fresh
            // `Create*View` before any shader can reference them again — skip
            // redundant driver `Create*View(NULL)` churn on `larp-reaper` in
            // release builds. In `diagnostics` builds, write the null view BEFORE
            // returning `self.slot` to `heap.free` and dropping `self.resource` so
            // `crate::shows` never reports a destroyed resource still residing in
            // an idle free-listed staging slot (`V4-A14b`, regression from `43c988c`).
            #[cfg(feature = "diagnostics")]
            super::host::null_for_shape(self.null_shape, cpu(heap, self.slot));
            super::host::write_shift(heap.shifts.as_deref(), self.index, 0);
            heap.free.lock().unwrap_or_else(|e| e.into_inner()).push(self.slot);
        }
        drop(self.resource.take());
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        crate::host::retire_release(
            0,
            RetiredStaged {
                slot: self.slot,
                index: self.index,
                #[cfg(feature = "diagnostics")]
                null_shape: self.null_shape,
                resource: self.resource.take(),
            },
        );
    }
}

/// The staging slots of the views one thread made of per-frame memory
/// while it had this set (one frame of its views, or [`FRAMED_MOST`]),
/// the views, and the host resources they show, each once. The thread
/// holds its current set (and a change looking through the sets, for the
/// while it looks): when it lets go, the set ends, its slots answering no
/// more, and its slots, views and resources wait together as a staged
/// view does ([`retire`]).
pub(crate) struct FrameSet {
    /// Its number, never 0 and never another set's: what a record that
    /// carries one of its slots names it by.
    serial: u64,
    inner: Mutex<SetInner>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for FrameSet {}
// SAFETY: as above.
unsafe impl Sync for FrameSet {}

#[derive(Default)]
struct SetInner {
    slots: Vec<u32>,
    resources: Vec<ID3D12Resource>,
    /// O(1) dedup for `resources` (replacing O(N) `iter().any(...)` scan on up to 32k views!).
    last_resource_raw: usize,
    resource_ptrs: crate::host::FastSet<usize>,
    /// Its views, by their place in the set (what a record carries).
    framed: Vec<Arc<Framed>>,
}

/// Sets not yet ended, now (the slots they hold are counted from
/// [`OPEN_SETS`] when asked, not at each view made); sets given back after
/// they ended and slots they held, since the start.
static SETS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SERIALS: AtomicU64 = AtomicU64::new(1);
/// The sets not ended: what a change looks through ([`changed`]).
static OPEN_SETS: Mutex<Vec<Weak<FrameSet>>> = Mutex::new(Vec::new());
/// The memory every set's views lie in, since the start: from the lowest
/// start to the highest end. A change outside it looks through no set
/// ([`changed`]).
static FRAMED_FROM: AtomicU64 = AtomicU64::new(u64::MAX);
static FRAMED_TO: AtomicU64 = AtomicU64::new(0);

impl FrameSet {
    fn new() -> Arc<Self> {
        SETS[0].fetch_add(1, Relaxed);
        let set = Arc::new(FrameSet { serial: SERIALS.fetch_add(1, Relaxed), inner: Mutex::default() });
        let mut open = OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner());
        open.retain(|s| s.strong_count() > 0);
        open.push(Arc::downgrade(&set));
        set
    }

    /// The set has `framed`, in its slot, showing `resource`: its place in
    /// the set. The slot is the set's from here on ([`Heap::owner`]), and
    /// the view is found there ([`Heap::framed`], stored first: a bind
    /// that finds the owner finds the view).
    fn add(&self, heap: &Heap, framed: Framed, resource: Option<ID3D12Resource>) -> (Arc<Framed>, u32) {
        use windows::core::Interface;
        let slot = framed.slot;
        // Before it is among the set's views: a change that does not find
        // it there, or that found its memory outside all the sets' views,
        // was told before the making's check ([`Mine::frame`]).
        // (Each only ever moves outward: one that holds the range already
        // is left unwritten, as nearly every view finds it.)
        if framed.range.0 < FRAMED_FROM.load(SeqCst) {
            FRAMED_FROM.fetch_min(framed.range.0, SeqCst);
        }
        if framed.range.1 > FRAMED_TO.load(SeqCst) {
            FRAMED_TO.fetch_max(framed.range.1, SeqCst);
        }
        let framed = Arc::new(framed);
        heap.framed[slot as usize].store(Arc::as_ptr(&framed).cast_mut(), Release);
        heap.owner[slot as usize].store(self.serial, Release);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.slots.push(slot);
        if let Some(resource) = resource {
            let raw = resource.as_raw() as usize;
            if raw != inner.last_resource_raw && inner.resource_ptrs.insert(raw) {
                inner.last_resource_raw = raw;
                inner.resources.push(resource);
            }
        }
        inner.framed.push(framed.clone());
        (framed, inner.framed.len() as u32 - 1)
    }

    /// The slots it has.
    #[cfg(feature = "diagnostics")]
    fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).slots.len()
    }
}

impl Drop for FrameSet {
    /// The set ends: its slots answer no more (their owners cleared), and
    /// only then do they wait, with its views and resources ([`retire`]).
    fn drop(&mut self) {
        let inner = std::mem::take(self.inner.get_mut().unwrap_or_else(|e| e.into_inner()));
        SETS[0].fetch_sub(1, Relaxed);
        // No list can name an empty set (`01-vodka 9ae1b88`). Account for it as
        // usual without queuing one empty record per exited thread behind a live list.
        if inner.slots.is_empty() {
            count(N::EndedSets);
            drop(Ended::Set(inner));
            return;
        }
        if let Some(heap) = heap() {
            for &slot in &inner.slots {
                heap.owner[slot as usize].store(0, Release);
                bump_slot_gen_raw(heap, slot);
            }
        }
        retire(Ended::Set(inner));
    }
}

/// A view of per-frame memory in a slot of a set ([`FrameSet`]).
pub(crate) struct Framed {
    view: View,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    null_shape: super::host::NullShape,
    /// Its staging slot and the slot's index in its heap.
    slot: u32,
    index: u32,
    /// The view's memory: a change told that meets it makes the view again.
    range: (u64, u64),
    /// [`SEQ`] when its making began.
    stamp: u64,
    /// The host copy it reads, resolved at its making after `stamp` was
    /// taken (as [`Kept::resolved`]).
    resolved: Option<Resolved>,
    #[cfg(feature = "diagnostics")]
    why: u8,
}

/// Objects ready for release. Keep the common single-object case inline,
/// avoiding a temporary heap allocation for every immediately retired view.
enum Ready {
    None,
    One(Ended),
    Many(Vec<Ended>),
}

impl Ready {
    /// Reserves the whole releasable prefix before collecting it under `ORDER`.
    /// Zero and one item stay inline.
    fn with_capacity(capacity: usize) -> Self {
        if capacity > 1 {
            Self::Many(Vec::with_capacity(capacity))
        } else {
            Self::None
        }
    }

    fn push(&mut self, ended: Ended) {
        let current = std::mem::replace(self, Self::None);
        *self = match current {
            Self::None => Self::One(ended),
            Self::One(first) => Self::Many(vec![first, ended]),
            Self::Many(mut batch) => {
                batch.push(ended);
                Self::Many(batch)
            }
        };
    }
}

#[cfg(test)]
mod ready_tests {
    use super::{Ended, Order, Ready, SetInner, WAITING_MOST};
    use std::collections::BTreeSet;

    #[test]
    fn one_ready_object_stays_inline() {
        let mut ready = Ready::None;
        ready.push(Ended::Set(SetInner::default()));
        assert!(matches!(ready, Ready::One(_)));
    }

    #[test]
    fn multiple_ready_objects_promote_to_a_batch() {
        let mut ready = Ready::None;
        ready.push(Ended::Set(SetInner::default()));
        ready.push(Ended::Set(SetInner::default()));
        assert!(matches!(ready, Ready::Many(batch) if batch.len() == 2));
    }

    #[test]
    fn preallocated_ready_batch_does_not_grow_while_filling() {
        let count = 4096;
        let mut ready = Ready::with_capacity(count);
        let (pointer, capacity) = match &ready {
            Ready::Many(batch) => (batch.as_ptr(), batch.capacity()),
            _ => panic!("a multi-item reservation is a batch"),
        };

        for _ in 0..count {
            ready.push(Ended::Set(SetInner::default()));
        }

        assert!(
            matches!(ready, Ready::Many(batch) if batch.len() == count && batch.capacity() == capacity && batch.as_ptr() == pointer)
        );
    }

    #[test]
    fn ready_keeps_the_prefix_at_or_after_the_oldest_live_list() {
        let ended = (0..4)
            .map(|stamp| (stamp, Ended::Set(SetInner::default())))
            .collect();
        let mut order = Order {
            serial: 4,
            live: vec![2],
            ended,
        };

        let ready = order.ready();

        assert!(matches!(ready, Ready::Many(batch) if batch.len() == 2));
        assert_eq!(
            order.ended.iter().map(|(stamp, _)| *stamp).collect::<Vec<_>>(),
            [2, 3]
        );
    }

    #[test]
    fn ready_releases_the_whole_65537_item_prefix_with_one_reserved_batch() {
        let count = WAITING_MOST + 1;
        let ended = (0..count)
            .map(|stamp| (stamp as u64, Ended::Set(SetInner::default())))
            .collect();
        let mut order = Order {
            serial: count as u64,
            live: vec![count as u64],
            ended,
        };

        let ready = order.ready();

        assert!(
            matches!(ready, Ready::Many(batch) if batch.len() == count && batch.capacity() >= count)
        );
        assert!(order.ended.is_empty());
    }

    #[test]
    fn order_live_vec_monotonic_push_remove_and_min_match_btreeset() {
        let mut order = Order {
            serial: 0,
            live: Vec::new(),
            ended: std::collections::VecDeque::new(),
        };
        let mut expected = BTreeSet::new();
        assert_eq!(order.live.first().copied(), expected.first().copied());
        assert!(!order.remove_live(1));

        for _ in 0..32 {
            order.serial += 1;
            let s = order.serial;
            order.push_live(s);
            expected.insert(s);
            assert_eq!(order.live.first().copied(), expected.first().copied());
            assert_eq!(order.live.len(), expected.len());
        }

        // Remove front, middle, back, duplicate, and missing serials.
        for &target in &[1u64, 16, 32, 16, 999, 2, 31, 17, 3, 4] {
            assert_eq!(order.remove_live(target), expected.remove(&target));
            assert!(order.live.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(order.live.first().copied(), expected.first().copied());
            assert_eq!(order.live.len(), expected.len());
        }

        // Drain remaining in mixed order and verify refill stays monotonic.
        for target in (5u64..=30).rev() {
            assert_eq!(order.remove_live(target), expected.remove(&target));
            assert_eq!(order.live.first().copied(), expected.first().copied());
        }
        assert!(order.live.is_empty());

        order.serial += 1;
        order.push_live(order.serial);
        expected.insert(order.serial);
        assert_eq!(order.live.first().copied(), expected.first().copied());
    }

    #[test]
    fn closed_lists_nonempty_tracks_mark_forget_abandon_and_batch() {
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, Ordering::Acquire},
        };

        let nonempty = AtomicBool::new(false);
        let lists = Mutex::new(Vec::new());

        // Serial 0 and empty queries leave the guard false.
        super::mark_closed_in(&nonempty, &lists, 0, 10, 1, false);
        assert!(!nonempty.load(Acquire));
        super::forget_closed_in(&nonempty, &lists, 1);
        super::forget_closed_batch_in(&nonempty, &lists, &[1, 2]);
        let dropped = super::prune_expired_closed_in(
            &nonempty,
            &lists,
            true,
            100_000,
            1000,
            true,
            |_| panic!("empty list must not invoke after_prune"),
        );
        assert!(dropped.is_empty());
        assert!(!nonempty.load(Acquire));

        // Insert unpinned + pinned serials and update an existing serial.
        super::mark_closed_in(&nonempty, &lists, 10, 100, 1, false);
        assert!(nonempty.load(Acquire));
        super::mark_closed_in(&nonempty, &lists, 10, 120, 2, false);
        super::mark_closed_in(&nonempty, &lists, 20, 120, 2, true);
        assert_eq!(lists.lock().unwrap().len(), 2);

        // Removing an absent serial keeps nonempty true.
        super::forget_closed_in(&nonempty, &lists, 999);
        assert!(nonempty.load(Acquire));

        // Forgetting serial 10 leaves pinned serial 20 -> nonempty stays true.
        super::forget_closed_in(&nonempty, &lists, 10);
        assert!(nonempty.load(Acquire));
        assert_eq!(lists.lock().unwrap().len(), 1);

        // Full-VRAM expiry keeps pinned serial 20 (below ABANDON_NORMAL_MS warn threshold).
        let dropped = super::prune_expired_closed_in(
            &nonempty,
            &lists,
            true,
            120 + super::ABANDON_FULL_MS,
            2 + super::ABANDON_FULL_FRAMES,
            true,
            |_| panic!("pinned list must not expire"),
        );
        assert!(dropped.is_empty());
        assert!(nonempty.load(Acquire));

        // Batch removal clears last serial and flips nonempty back to false.
        super::forget_closed_batch_in(&nonempty, &lists, &[0, 99, 20]);
        assert!(!nonempty.load(Acquire));
        assert!(lists.lock().unwrap().is_empty());

        // Re-insert and verify expiry clears nonempty back to false.
        super::mark_closed_in(&nonempty, &lists, 30, 200, 10, false);
        assert!(nonempty.load(Acquire));
        let mut saw_after_prune = Vec::new();
        let dropped = super::prune_expired_closed_in(
            &nonempty,
            &lists,
            true,
            200 + super::ABANDON_FULL_MS,
            10 + super::ABANDON_FULL_FRAMES,
            true,
            |serials| saw_after_prune.extend_from_slice(serials),
        );
        assert_eq!(dropped, vec![30]);
        assert_eq!(saw_after_prune, vec![30]);
        assert!(!nonempty.load(Acquire));
    }
}

/// The count of lists made live, the live lists, and what ended and waits
/// for them ([`Live`], [`retire`]; the module notes, "The order of lists").
/// The serial is given and the stamp read under this lock, which is what
/// orders a list made live against a view that ended: whichever took the
/// lock first, the other sees what it did. It is taken once per live list
/// at each end of its life, and once per staged view or set that ends;
/// what is given back is dropped after it is let go.
struct Order {
    /// The last serial given (0: none yet).
    serial: u64,
    /// The serials of the live lists, kept strictly ascending (monotonic push, binary_search remove).
    live: Vec<u64>,
    /// What ended, with its stamp (`serial` when it ended), in the order of
    /// the stamps.
    ended: VecDeque<(u64, Ended)>,
}

static ORDER: Mutex<Order> = Mutex::new(Order { serial: 0, live: Vec::new(), ended: VecDeque::new() });

/// Count of live recording lists and retired staged views waiting on them (`03-gimzzy 70206f3`).
pub(crate) fn held_back() -> (usize, usize) {
    let order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    (order.live.len(), order.ended.len())
}

/// The last list serial handed out (`ORDER`), for `super::keptsweep`.
pub(super) fn order_serial() -> u64 {
    ORDER.lock().unwrap_or_else(|e| e.into_inner()).serial
}

/// Whether every recording list live at or before `stamp` has ended (`super::keptsweep`).
pub(super) fn order_passed(stamp: u64) -> bool {
    ORDER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .live
        .first()
        .is_none_or(|&oldest| oldest > stamp)
}

impl Order {
    /// Appends a newly issued strictly increasing live list serial in O(1).
    #[inline]
    fn push_live(&mut self, serial: u64) {
        debug_assert!(self.live.last().is_none_or(|&last| last < serial));
        self.live.push(serial);
    }

    /// Removes `serial` from the sorted live list vector if present.
    #[inline]
    fn remove_live(&mut self, serial: u64) -> bool {
        if let Ok(idx) = self.live.binary_search(&serial) {
            self.live.remove(idx);
            true
        } else {
            false
        }
    }

    /// What may be given back now: what ended with a stamp below every
    /// live list's serial (no list that could have found it is live).
    fn ready(&mut self) -> Ready {
        let oldest = self.live.first().copied().unwrap_or(u64::MAX);
        // `ended` is stamped in increasing serial order, so ready items are a prefix.
        let ready_count = self.ended.partition_point(|(stamp, _)| *stamp < oldest);
        let mut ready = Ready::with_capacity(ready_count);
        for _ in 0..ready_count {
            let (_, ended) = self
                .ended
                .pop_front()
                .expect("the releasable prefix was counted");
            ready.push(ended);
        }
        ready
    }
}

/// A detached [`TablePage`] awaiting [`Order`] quiescence (after `TableEpoch`
/// quiescence) so any live `QuickHint` entry reference stays valid before free.
struct RetiredTablePage(*mut TablePage);
// SAFETY: `TablePage` contains only `Send + Sync` fields; detached from `Table::pages`
// and uniquely owned once EBR + `ORDER` complete.
unsafe impl Send for RetiredTablePage {}

impl Drop for RetiredTablePage {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `Box::into_raw` and no readers remain.
        unsafe { drop(Box::from_raw(self.0)) };
    }
}

/// What ended and waits ([`retire`]): a kept view (its staged slot and host
/// resource go when it is dropped, [`Staged`]), a set of views of per-frame
/// memory with its slots and resources, or a trimmed [`TablePage`]. Dropped
/// when the last list that may name it has ended: the slots are given back and
/// the resources let go then.
enum Ended {
    Kept(#[allow(dead_code)] Arc<Kept>),
    Set(SetInner),
    Page(#[allow(dead_code)] RetiredTablePage),
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Ended {}

/// Retired per-frame staging slots and host resources, raw-view shift cleared
/// (and, in `diagnostics` builds, nulled with their exact view kind) before
/// returning to `heap.free` on `larp-reaper` after in-flight GPU submissions finish.
struct RetiredSet {
    #[cfg(feature = "diagnostics")]
    entries: Vec<(u32, u32, super::host::NullShape)>,
    #[cfg(not(feature = "diagnostics"))]
    entries: Vec<(u32, u32)>,
    resources: Vec<ID3D12Resource>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RetiredSet {}

impl Drop for RetiredSet {
    fn drop(&mut self) {
        if let Some(heap) = heap()
            && !self.entries.is_empty()
        {
            #[cfg(feature = "diagnostics")]
            {
                for &(slot, index, null_shape) in &self.entries {
                    super::host::null_for_shape(null_shape, cpu(heap, slot));
                    super::host::write_shift(heap.shifts.as_deref(), index, 0);
                }
                heap.free
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(self.entries.drain(..).map(|(slot, _, _)| slot));
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                for &(_, index) in &self.entries {
                    // Lazy overwrite on reuse (see `RetiredStaged`): skip driver
                    // `Create*View(NULL)` on retired per-frame staging slots.
                    super::host::write_shift(heap.shifts.as_deref(), index, 0);
                }
                heap.free
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(self.entries.drain(..).map(|(slot, _)| slot));
            }
        }
        self.resources.clear();
    }
}

impl Drop for Ended {
    fn drop(&mut self) {
        let Ended::Set(inner) = self else { return };
        let SetInner { slots, resources, framed, .. } = std::mem::take(inner);
        SETS[2].fetch_add(1, Relaxed);
        SETS[3].fetch_add(slots.len() as u64, Relaxed);
        if let Some(heap) = heap()
            && !slots.is_empty()
        {
            for &slot in &slots {
                heap.framed[slot as usize].store(std::ptr::null_mut(), Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        let entries: Vec<(u32, u32, super::host::NullShape)> =
            framed.iter().map(|f| (f.slot, f.index, f.null_shape)).collect();
        #[cfg(not(feature = "diagnostics"))]
        let entries: Vec<(u32, u32)> = framed.iter().map(|f| (f.slot, f.index)).collect();
        drop(framed);
        // A running submission may still read these descriptors and resources;
        // null descriptors (in diagnostics) and return slots + resources together on `larp-reaper`.
        if !entries.is_empty() || !resources.is_empty() {
            crate::host::retire_release(0, RetiredSet { entries, resources });
        }
    }
}

/// `ended`, which answers no more to any look begun from now on (the
/// caller made it so before this call: the module notes, "The order of
/// lists"), waits from now on: stamped with the last serial given, it is
/// given back once no live list has a serial at or below the stamp (at
/// once if none has). An `Arc<Kept>` that leaves the last place a look
/// finds it is let go here and nowhere else.
fn retire(ended: Ended) {
    retire_all(std::iter::once(ended));
}

/// [`retire`] of each of `ended`, under one lock.
fn retire_all(ended: impl IntoIterator<Item = Ended>) {
    let ready = {
        let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = order.serial;
        for ended in ended {
            match &ended {
                Ended::Kept(_) => count(N::EndedViews),
                Ended::Set(_) => count(N::EndedSets),
                Ended::Page(_) => {}
            }
            order.ended.push_back((stamp, ended));
        }
        let ready = order.ready();
        // (A list that stays live holds back everything that ends after
        // it: said once.)
        if order.ended.len() > WAITING_MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            let age = order.serial - order.live.first().copied().unwrap_or(order.serial);
            ONCE.call_once(|| {
                tracing::warn!(
                    waiting = order.ended.len(),
                    lists = age,
                    "staged views: ended views and sets wait for a list made live that many lists ago, their slots \
                     are not given back while it is live"
                )
            });
        }
        ready
    };
    let_go(ready);
}

/// Lets go the ended views and sets no live list can find any more: a
/// burst (a sweep's, #889: 65,537 waited at once) on the releasing thread,
/// not on the thread that records or submits.
fn let_go(ready: Ready) {
    match ready {
        Ready::None => {}
        // An `Ended::Set` drops up to 32,768 staged slots + COM handles: always
        // offload it to the background reaper so it never stalls `Land` or recording.
        Ready::One(ended @ (Ended::Set(_) | Ended::Page(_))) => crate::host::reap_now(0, ended),
        Ready::One(ended) => drop(ended),
        Ready::Many(ready)
            if ready.len() >= REAPED_FROM || ready.iter().any(|e| matches!(e, Ended::Set(_) | Ended::Page(_))) =>
        {
            crate::host::reap_now(0, ready);
        }
        Ready::Many(ready) => drop(ready),
    }
}

/// From this many at once the ended are released by the reaper ([`let_go`]).
const REAPED_FROM: usize = 8;

/// Ended views and sets waiting past which [`retire`] says so once.
const WAITING_MOST: usize = 1 << 16;

/// A draw state's place in the order of lists (the module notes, "The
/// order of lists"): its serial while it is live, 0 otherwise. Made live
/// at its first bind of tables through lists ([`Live::begin`], before any
/// look at a staged view), it ends when its submission has run or it is
/// reset or dropped ([`Live::end`]). While it is live, what [`take`] and
/// [`find`] gave it stands: the slots stay with their views, and the
/// views' records may be read.
#[derive(Default)]
pub(crate) struct Live(u64);

impl Live {
    /// Its serial, given now if it is not live: the next of the count, its
    /// place among the live lists taken under the same lock.
    #[inline(always)]
    pub(crate) fn begin(&mut self) -> u64 {
        if self.0 != 0 {
            return self.0;
        }
        self.begin_slow()
    }

    #[cold]
    #[inline(never)]
    fn begin_slow(&mut self) -> u64 {
        let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
        order.serial += 1;
        self.0 = order.serial;
        let serial = self.0;
        order.push_live(serial);
        serial
    }

    /// Its serial, 0 if it is not live.
    pub(crate) fn serial(&self) -> u64 {
        self.0
    }

    /// Detaches and returns this list's serial (`0` if not live) so a batched
    /// lander wakeup can retire many serials under one `ORDER` lock via
    /// [`end_live_batch`].
    #[inline]
    pub(crate) fn take_serial(&mut self) -> u64 {
        std::mem::replace(&mut self.0, 0)
    }

    /// It is live no more: what ended and waited only for it is given back.
    pub(crate) fn end(&mut self) {
        if self.0 == 0 {
            return;
        }
        let ready = {
            let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
            order.remove_live(self.0);
            order.ready()
        };
        self.0 = 0;
        let_go(ready);
    }
}

/// `W23C-2` (`02-larpcity #1365/#1530/#1541`): unsubmitted closed-list retirement
/// thresholds (`10s / 300f` normal, `2s / 30f` when card memory is full).
pub(crate) const ABANDON_NORMAL_MS: u64 = 10_000;
pub(crate) const ABANDON_NORMAL_FRAMES: u64 = 300;
pub(crate) const ABANDON_FULL_MS: u64 = 2_000;
pub(crate) const ABANDON_FULL_FRAMES: u64 = 30;

/// Kill-switch for unsubmitted closed-list retirement (`LARP_GIVE_UP_LISTS=0`).
pub(crate) fn give_up_lists_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_GIVE_UP_LISTS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Separate log-spam caps (`02-larpcity #1541`) so abandoned lists never mask
/// still-live pinned lists holding back VRAM.
static ABANDONED_LISTS_LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PINNED_HOLD_LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const HOLD_LOG_CAP: usize = 16;

/// Metadata tracked for an active serial eligible for `W23C-2` closed-list retirement.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosedListMeta {
    pub(crate) closed_at_ms: u64,
    pub(crate) closed_at_frame: u64,
    /// True when the list recorded RT builds/compacts or upscaler init (`HostList::rely`).
    pub(crate) pinned: bool,
}

/// Pure retirement predicate for a closed unsubmitted list (`W23C-2`, `#1365/#1530`).
#[inline]
pub(crate) const fn should_abandon_closed_list(
    enabled: bool,
    meta: ClosedListMeta,
    now_ms: u64,
    now_frame: u64,
    full_vram: bool,
) -> bool {
    if !enabled || meta.pinned {
        return false;
    }
    let (age_limit, frame_limit) = if full_vram {
        (ABANDON_FULL_MS, ABANDON_FULL_FRAMES)
    } else {
        (ABANDON_NORMAL_MS, ABANDON_NORMAL_FRAMES)
    };
    now_ms.saturating_sub(meta.closed_at_ms) >= age_limit
        && now_frame.saturating_sub(meta.closed_at_frame) >= frame_limit
}

/// Deferred ordering-slot wrapper (`W23C-2`, `#1365`): avoids acquiring an
/// `ORDER` serial on empty/wait-only lists until the first call that touches memory.
#[derive(Default)]
pub(crate) struct DeferredSlot {
    live: Live,
    pinned: bool,
}

impl DeferredSlot {
    #[inline]
    pub(crate) fn begin(&mut self) -> u64 {
        self.touch_memory()
    }

    #[inline]
    pub(crate) fn as_live(&self) -> &Live {
        &self.live
    }

    #[inline]
    pub(crate) fn touch_memory(&mut self) -> u64 {
        self.live.begin()
    }

    #[inline]
    pub(crate) fn pin(&mut self) {
        self.pinned = true;
    }

    #[inline]
    pub(crate) fn serial(&self) -> u64 {
        self.live.serial()
    }

    #[inline]
    pub(crate) fn take_serial(&mut self) -> u64 {
        self.pinned = false;
        self.live.take_serial()
    }

    #[inline]
    pub(crate) fn mark_closed(&mut self, now_ms: u64, now_frame: u64) {
        let serial = self.live.serial();
        if serial == 0 {
            return;
        }
        mark_list_closed(serial, now_ms, now_frame, self.pinned);
    }

    #[inline]
    pub(crate) fn end(&mut self) {
        self.live.end();
        self.pinned = false;
    }
}

static CLOSED_LISTS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static CLOSED_LISTS: Mutex<Vec<(u64, ClosedListMeta)>> = Mutex::new(Vec::new());

fn mark_closed_in(
    nonempty: &AtomicBool,
    lists: &Mutex<Vec<(u64, ClosedListMeta)>>,
    serial: u64,
    now_ms: u64,
    now_frame: u64,
    pinned: bool,
) {
    if serial == 0 {
        return;
    }
    let mut closed = lists.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, meta)) = closed.iter_mut().find(|(s, _)| *s == serial) {
        meta.closed_at_ms = now_ms;
        meta.closed_at_frame = now_frame;
        meta.pinned |= pinned;
    } else {
        let was_empty = closed.is_empty();
        closed.push((
            serial,
            ClosedListMeta {
                closed_at_ms: now_ms,
                closed_at_frame: now_frame,
                pinned,
            },
        ));
        if was_empty {
            nonempty.store(true, Release);
        }
    }
}

fn forget_closed_in(nonempty: &AtomicBool, lists: &Mutex<Vec<(u64, ClosedListMeta)>>, serial: u64) {
    if serial == 0 || !nonempty.load(Acquire) {
        return;
    }
    let mut closed = lists.lock().unwrap_or_else(|e| e.into_inner());
    if !closed.is_empty() {
        closed.retain(|(s, _)| *s != serial);
        if closed.is_empty() {
            nonempty.store(false, Release);
        }
    }
}

fn forget_closed_batch_in(
    nonempty: &AtomicBool,
    lists: &Mutex<Vec<(u64, ClosedListMeta)>>,
    serials: &[u64],
) {
    if serials.is_empty() || !nonempty.load(Acquire) {
        return;
    }
    let mut closed = lists.lock().unwrap_or_else(|e| e.into_inner());
    if !closed.is_empty() {
        closed.retain(|(s, _)| !serials.contains(s));
        if closed.is_empty() {
            nonempty.store(false, Release);
        }
    }
}

fn prune_expired_closed_in(
    nonempty: &AtomicBool,
    lists: &Mutex<Vec<(u64, ClosedListMeta)>>,
    enabled: bool,
    now_ms: u64,
    now_frame: u64,
    full_vram: bool,
    after_prune: impl FnOnce(&[u64]),
) -> Vec<u64> {
    if !nonempty.load(Acquire) {
        return Vec::new();
    }
    let mut closed = lists.lock().unwrap_or_else(|e| e.into_inner());
    if closed.is_empty() {
        return Vec::new();
    }
    let mut drop_serials = Vec::new();
    let mut keep = Vec::with_capacity(closed.len());
    for (serial, meta) in closed.drain(..) {
        if should_abandon_closed_list(enabled, meta, now_ms, now_frame, full_vram) {
            drop_serials.push(serial);
        } else {
            if meta.pinned
                && now_ms.saturating_sub(meta.closed_at_ms) >= ABANDON_NORMAL_MS
                && PINNED_HOLD_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < HOLD_LOG_CAP
            {
                tracing::warn!(
                    serial,
                    age_ms = now_ms.saturating_sub(meta.closed_at_ms),
                    "stage: pinned closed list still holding ordering slot"
                );
            }
            keep.push((serial, meta));
        }
    }
    *closed = keep;
    if closed.is_empty() {
        nonempty.store(false, Release);
    }
    if drop_serials.is_empty() {
        return Vec::new();
    }
    after_prune(&drop_serials);
    drop_serials
}

/// Records that live serial `serial` was closed without yet being submitted (`W23C-2`).
pub(crate) fn mark_list_closed(serial: u64, now_ms: u64, now_frame: u64, pinned: bool) {
    mark_closed_in(&CLOSED_LISTS_NONEMPTY, &CLOSED_LISTS, serial, now_ms, now_frame, pinned);
}

/// Removes a reset/submitted list's serial from `CLOSED_LISTS` without ending `ORDER.live`.
pub(crate) fn forget_closed_list(serial: u64) {
    forget_closed_in(&CLOSED_LISTS_NONEMPTY, &CLOSED_LISTS, serial);
}

/// Retires any expired, unpinned closed lists holding back `ORDER.ended` (`W23C-2`).
/// Returns the abandoned serials so the coordinator (`host.rs`) can mark those
/// title lists for replay-on-submit or drop-and-store.
pub(crate) fn abandon_expired_closed_lists(now_ms: u64, now_frame: u64, full_vram: bool) -> Vec<u64> {
    let enabled = give_up_lists_enabled();
    let mut ready = Ready::None;
    let abandoned = prune_expired_closed_in(
        &CLOSED_LISTS_NONEMPTY,
        &CLOSED_LISTS,
        enabled,
        now_ms,
        now_frame,
        full_vram,
        |drop_serials| {
            let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
            for &serial in drop_serials {
                order.remove_live(serial);
            }
            ready = order.ready();
        },
    );
    if abandoned.is_empty() {
        return abandoned;
    }
    let_go(ready);
    for &serial in &abandoned {
        if ABANDONED_LISTS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < HOLD_LOG_CAP {
            tracing::warn!(
                serial,
                full_vram,
                "stage: abandoned unsubmitted closed list holding freed VRAM (LARP_GIVE_UP_LISTS)"
            );
        }
    }
    abandoned
}

/// Ends a batch of detached [`Live`] serials under a single `ORDER` lock and
/// drops any newly ready staged views outside the lock.
pub(crate) fn end_live_batch(serials: &[u64]) {
    if serials.is_empty() {
        return;
    }
    forget_closed_batch_in(&CLOSED_LISTS_NONEMPTY, &CLOSED_LISTS, serials);
    let ready = {
        let mut order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
        for &serial in serials {
            if serial != 0 {
                order.remove_live(serial);
            }
        }
        order.ready()
    };
    let_go(ready);
}

impl Drop for Live {
    fn drop(&mut self) {
        self.end();
    }
}

/// Changes of the host copies buffer views find by address: a count, and
/// the last [`LOG`] of them, including which changed the gaps between taken buffers.
static SEQ: AtomicU64 = AtomicU64::new(0);
/// Subset of [`SEQ`] counting only buffer-copy changes (`20-tequila e0120c4` /
/// LMB v0.6.1 B7). Placed-texture and mip-handle changes move [`SEQ`] and
/// [`MIP_EPOCH`] alone so pure buffer caches are not flushed by texture streaming.
static BUFFER_SEQ: Apart<AtomicU64> = Apart(AtomicU64::new(0));
/// Strictly isolated mip-handle / placed-texture swap epoch (`W18C-1` / `FN2-GFX.3`).
/// Never incremented by buffer mutations; never bumps [`BUFFER_SEQ`].
static MIP_EPOCH: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static CHANGES: Mutex<VecDeque<Change>> = Mutex::new(VecDeque::new());

struct Change {
    seq: u64,
    range: (u64, u64),
    taken: bool,
}

/// The heap pass watches exact ranges for every event. Only changes to taken
/// memory can also move an adjacent loose window (`W9A-6` / `02-larpcity #6873`).
#[derive(Default)]
pub(crate) struct Changes {
    pub(crate) ranges: Vec<(u64, u64)>,
    pub(crate) taken: Vec<(u64, u64)>,
}

/// The host copy that answers for addresses in `[start, end)` may be
/// another from now on (`crate::shadow`): the staged buffer views there
/// answer no more and are made again at their next use, and the answers
/// the draw states keep (`crate::draw`'s `Memo`) are dropped. Called with
/// the copies' table locked: it takes no lock a making holds while it
/// finds a copy.
pub(crate) fn changed(start: u64, end: u64) {
    record_change(start, end, false, true);
}

/// As [`changed`], when the write-combined heap took or released a buffer
/// (`W9A-6` / `02-larpcity #6873`).
pub(crate) fn taken_changed(start: u64, end: u64) {
    record_change(start, end, true, true);
}

/// A placed texture or mip-handle entry at `address` changed: recorded in the
/// shared [`SEQ`] history and range-invalidated like [`changed`], without
/// advancing [`BUFFER_SEQ`].
pub(crate) fn placed_texture_changed(address: u64) {
    record_change(address, address.saturating_add(1), false, false);
}

/// A placed texture's visible mip set at `address` changed (`57-larp-more-better`
/// / `20-tequila e0120c4`): invalidates staged views and ends named entries at
/// `address` without advancing [`BUFFER_SEQ`].
#[inline(never)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn placed_mip_changed(address: u64) {
    placed_texture_changed(address);
    left(address, address.saturating_add(1));
}

fn record_change(start: u64, end: u64, taken: bool, buffer: bool) {
    if end <= start {
        return;
    }
    {
        let mut log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
        // Under the lock: bump `BUFFER_SEQ` (or `MIP_EPOCH` for texture/mip swaps)
        // before `SEQ` so readers never observe either ahead of the shared sequence.
        if buffer {
            BUFFER_SEQ.fetch_add(1, SeqCst);
        } else {
            MIP_EPOCH.fetch_add(1, SeqCst);
        }
        let seq = SEQ.fetch_add(1, SeqCst) + 1;
        let consumed = CHANGES_CONSUMED.load(Relaxed);
        while log.len() >= LOG_CAP || (log.len() >= LOG && log.front().is_some_and(|c| c.seq <= consumed)) {
            log.pop_front();
        }
        log.push_back(Change { seq, range: (start, end), taken });
    }
    // The kept views whose range it meets: their entries answer no more.
    // (After the count: a making that does not find this here sees it in
    // the log, [`take_kept`].)
    if let Some(ranged) = RANGED.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let guard = TableGuard::enter();
        let (looked, searched) = ranged.meeting(start, end, |i, &generation| {
            if let Some(e) = entry_made(&guard, i) {
                let key = e.key.load(Acquire);
                if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                    bump_slot_gen_index(key as u32);
                    moved_table_now();
                    count(N::Cleared);
                }
            }
        });
        count_n(N::Looked, looked);
        count_n(N::Searched, searched);
    }
    // The same for the entries of placed textures and mip handles.
    if let Some(ranged) = RANGED_ENTRIES.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let guard = TableGuard::enter();
        let (looked, searched) = ranged.meeting(start, end, |i, &generation| {
            if let Some(e) = PLACED_TABLE.made(&guard, i) {
                let key = e.key.load(Acquire);
                if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                    bump_slot_gen_index(key as u32);
                    moved_placed_now();
                    count(N::Cleared);
                }
            }
        });
        count_n(N::LookedPlaced, looked);
        count_n(N::Searched, searched);
    }
    // The views kept by address whose range it meets: said on the view,
    // which answers no more ([`take_placed`] makes it again at its next
    // use), and counted after, as a cleared key is: a list whose word names
    // its slot is taken again at its next bind (`crate::draw`'s `Built`).
    // Once a view: one met already was counted by the change that met it.
    // (After the count, as above. Nothing is dropped here: the index lets
    // go of a view only where its map does.)
    if let Some(ranged) = RANGED_PLACED.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let (looked, searched) = ranged.meeting(start, end, |_, kept| {
            if !kept.met.swap(true, AcqRel) {
                bump_slot_gen_slot(kept.staged.slot);
                moved_shared_now();
                count(N::MetPlaced);
            }
        });
        count_n(N::LookedPlaced, looked);
        count_n(N::Searched, searched);
    }
    // The views of per-frame memory it meets: their slots are their sets'
    // no more. None lies outside the memory the sets' views have lain in.
    // (Read after the count: a view made there meanwhile sees the change
    // in the log, [`FrameSet::add`].)
    if FRAMED_FROM.load(SeqCst) >= end || FRAMED_TO.load(SeqCst) <= start {
        count(N::PastFrames);
        return;
    }
    let Some(heap) = heap() else { return };
    let sets: Vec<Arc<FrameSet>> =
        OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
    for set in sets {
        let inner = set.inner.lock().unwrap_or_else(|e| e.into_inner());
        count_n(N::LookedFramed, inner.framed.len() as u64);
        for f in inner.framed.iter().filter(|f| f.range.0 < end && start < f.range.1) {
            if heap.owner[f.slot as usize].compare_exchange(set.serial, 0, AcqRel, Relaxed).is_ok() {
                bump_slot_gen_raw(heap, f.slot);
                moved_shared_now();
                count(N::Cleared);
            }
        }
    }
}

/// Batched equivalent of calling [`changed(p, p + 1)`] for every point in
/// `points` (used by `texevents::handle_sent_and_slots` on mip-swap bursts):
/// acquires `CHANGES`, `RANGED`, `RANGED_ENTRIES`, `RANGED_PLACED`, and (only
/// if any point lies in `[FRAMED_FROM, FRAMED_TO)`) `OPEN_SETS` at most once
/// for the whole batch instead of `N` times.
#[allow(dead_code)]
pub(crate) fn changed_points(points: &[u64]) {
    changed_points_inner(points, true);
}

/// Batched equivalent of [`placed_texture_changed`] for every point in `points`
/// (used by `texevents::handle_sent_and_slots` on mip-swap bursts): leaves
/// [`BUFFER_SEQ`] untouched while invalidating staged views and advancing [`SEQ`].
pub(crate) fn placed_textures_changed(points: &[u64]) {
    changed_points_inner(points, false);
}

fn changed_points_inner(points: &[u64], buffer: bool) {
    if points.is_empty() {
        return;
    }
    if points.len() == 1 {
        let p = points[0];
        record_change(p, p.saturating_add(1), false, buffer);
        return;
    }
    {
        let mut log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
        for &p in points {
            let end = p.saturating_add(1);
            if end <= p {
                continue;
            }
            if buffer {
                BUFFER_SEQ.fetch_add(1, SeqCst);
            } else {
                MIP_EPOCH.fetch_add(1, SeqCst);
            }
            let seq = SEQ.fetch_add(1, SeqCst) + 1;
            let consumed = CHANGES_CONSUMED.load(Relaxed);
            while log.len() >= LOG_CAP || (log.len() >= LOG && log.front().is_some_and(|c| c.seq <= consumed)) {
                log.pop_front();
            }
            log.push_back(Change { seq, range: (p, end), taken: false });
        }
    }
    if let Some(ranged) = RANGED.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let guard = TableGuard::enter();
        let (mut looked, mut searched) = (0u64, 0u64);
        for &p in points {
            let end = p.saturating_add(1);
            if end <= p {
                continue;
            }
            let (l, s) = ranged.meeting(p, end, |i, &generation| {
                if let Some(e) = entry_made(&guard, i) {
                    let key = e.key.load(Acquire);
                    if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                        bump_slot_gen_index(key as u32);
                        moved_table_now();
                        count(N::Cleared);
                    }
                }
            });
            looked += l;
            searched += s;
        }
        count_n(N::Looked, looked);
        count_n(N::Searched, searched);
    }
    if let Some(ranged) = RANGED_ENTRIES.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let guard = TableGuard::enter();
        let (mut looked, mut searched) = (0u64, 0u64);
        for &p in points {
            let end = p.saturating_add(1);
            if end <= p {
                continue;
            }
            let (l, s) = ranged.meeting(p, end, |i, &generation| {
                if let Some(e) = PLACED_TABLE.made(&guard, i) {
                    let key = e.key.load(Acquire);
                    if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
                        bump_slot_gen_index(key as u32);
                        moved_placed_now();
                        count(N::Cleared);
                    }
                }
            });
            looked += l;
            searched += s;
        }
        count_n(N::LookedPlaced, looked);
        count_n(N::Searched, searched);
    }
    if let Some(ranged) = RANGED_PLACED.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let (mut looked, mut searched) = (0u64, 0u64);
        for &p in points {
            let end = p.saturating_add(1);
            if end <= p {
                continue;
            }
            let (l, s) = ranged.meeting(p, end, |_, kept| {
                if !kept.met.swap(true, AcqRel) {
                    bump_slot_gen_slot(kept.staged.slot);
                    moved_shared_now();
                    count(N::MetPlaced);
                }
            });
            looked += l;
            searched += s;
        }
        count_n(N::LookedPlaced, looked);
        count_n(N::Searched, searched);
    }
    let framed_from = FRAMED_FROM.load(SeqCst);
    let framed_to = FRAMED_TO.load(SeqCst);
    let mut in_framed: Vec<u64> = Vec::new();
    for &p in points {
        let end = p.saturating_add(1);
        if end > p && framed_from < end && framed_to > p {
            in_framed.push(p);
        } else {
            count(N::PastFrames);
        }
    }
    if in_framed.is_empty() {
        return;
    }
    let Some(heap) = heap() else { return };
    let sets: Vec<Arc<FrameSet>> =
        OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
    for set in sets {
        let inner = set.inner.lock().unwrap_or_else(|e| e.into_inner());
        count_n(N::LookedFramed, (inner.framed.len() * in_framed.len()) as u64);
        for f in &inner.framed {
            if in_framed.iter().any(|&p| f.range.0 <= p && p < f.range.1)
                && heap.owner[f.slot as usize].compare_exchange(set.serial, 0, AcqRel, Relaxed).is_ok()
            {
                bump_slot_gen_raw(heap, f.slot);
                moved_shared_now();
                count(N::Cleared);
            }
        }
    }
}

/// Domain bitmask flags for [`moved_domains`] and `draw::Built::stage_domains`.
pub(crate) const DOMAIN_TABLE: u8 = 1 << 0;
pub(crate) const DOMAIN_PLACED: u8 = 1 << 1;
pub(crate) const DOMAIN_SHARED_FRAMED: u8 = 1 << 2;

/// Domain-split invalidation counters (each on its own 64-byte cache line):
/// `PLACED` / `SHARED` churn never invalidates `TABLE` TLS entries or `Built`
/// lists that only touched `TABLE` views.
static MOVED_TABLE: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static MOVED_PLACED: Apart<AtomicU64> = Apart(AtomicU64::new(0));
static MOVED_SHARED: Apart<AtomicU64> = Apart(AtomicU64::new(0));

#[inline(always)]
fn moved_table_now() {
    MOVED_TABLE.fetch_add(1, Release);
}

#[inline(always)]
fn moved_placed_now() {
    MOVED_PLACED.fetch_add(1, Release);
}

#[inline(always)]
fn moved_shared_now() {
    MOVED_SHARED.fetch_add(1, Release);
}

/// Domain-split moved counts `[table, placed, shared_framed]`, loaded with
/// `Acquire` before lookups they stand for.
#[inline(always)]
pub(crate) fn moved_domains() -> [u64; 3] {
    [
        MOVED_TABLE.load(Acquire),
        MOVED_PLACED.load(Acquire),
        MOVED_SHARED.load(Acquire),
    ]
}

/// Aggregate moved count (sum of all 3 domains) for compatibility and diagnostics.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn moved() -> u64 {
    let [t, p, s] = moved_domains();
    t.wrapping_add(p).wrapping_add(s)
}

/// The count of changes told ([`changed`]): an answer of `crate::shadow`'s
/// `find` taken while it was this count is what `find` gives while it still
/// is.
#[inline(always)]
pub(crate) fn seq() -> u64 {
    SEQ.load(SeqCst)
}

/// Whether `LARP_BUFFER_SEQ_ISOLATE` (`raw`, unset: `None`) keeps placed-texture
/// changes out of [`buffer_seq`]: on unless `0`, `off`, `false`, or `no` (any case).
#[cfg(test)]
fn buffer_seq_isolated(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// For pure caches of `crate::shadow`'s `find` answers only (never as a cursor
/// into [`changes_in`] / [`met_since`]): the count of buffer changes
/// ([`BUFFER_SEQ`]), which placed-texture changes do not move; with
/// `LARP_BUFFER_SEQ_ISOLATE=0`, returns [`seq`] as before.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(crate) fn buffer_seq() -> u64 {
    use std::sync::atomic::AtomicU8;
    static ISOLATE: AtomicU8 = AtomicU8::new(0);
    let state = ISOLATE.load(Relaxed);
    let isolated = if state != 0 {
        state == 2
    } else {
        #[cold]
        #[inline(never)]
        fn init() -> bool {
            let on = true;
            ISOLATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
        init()
    };
    if isolated {
        BUFFER_SEQ.load(SeqCst)
    } else {
        seq()
    }
}

/// Strictly isolated placed-texture / mip-handle swap epoch (`W18C-1` / `FN2-GFX.3`).
/// Advances only on texture/mip swaps and never on buffer mutations.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(crate) fn mip_epoch() -> u64 {
    MIP_EPOCH.load(SeqCst)
}

/// Reads `(seq, mip_epoch, buffer_seq)` together for persistent 1:1 bindless slot tagging.
#[inline(always)]
pub(crate) fn seq_and_mip_and_buffer_epochs() -> (u64, u64, u64) {
    (SEQ.load(SeqCst), MIP_EPOCH.load(SeqCst), BUFFER_SEQ.load(SeqCst))
}

/// The changes told with counts in `(after, upto]` as (start, end); `None`
/// if the log no longer has them all. With `upto` a count read before a
/// copy was found ([`seq`]), the changes that copy does not show are those
/// of later counts.
pub(crate) fn changes_in(after: u64, upto: u64) -> Option<Changes> {
    let mut changes = Changes::default();
    if upto <= after {
        CHANGES_CONSUMED.fetch_max(upto, Relaxed);
        return Some(changes);
    }
    let log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    CHANGES_CONSUMED.fetch_max(upto, Relaxed);
    if log.front().is_none_or(|c| c.seq > after + 1) {
        return None;
    }
    for change in log.iter().rev().skip_while(|c| c.seq > upto).take_while(|c| c.seq > after) {
        changes.ranges.push(change.range);
        if change.taken {
            changes.taken.push(change.range);
        }
    }
    Some(changes)
}

/// A buffer view's host copy as `super::host::buffer_copy` resolved it: the
/// copy, and the title range (address, bytes) the view reads there.
pub(crate) type Resolved = (Arc<crate::shadow::Shadow>, u64, u64);

/// A staged view's resolved copy (as [`Resolved`]), with the [`SEQ`] of its
/// making and the range whose changes make it again: what `readable` uses
/// in place of resolving the view again (`crate::draw`). It stands while
/// the view answers: a change that meets the range is told at its event.
pub(crate) type Answer<'a> = ((&'a Arc<crate::shadow::Shadow>, u64, u64), u64, (u64, u64));

/// Whether a change told after `stamp` met `[start, end)`; true too if the
/// log no longer has them all.
pub(crate) fn met_since(stamp: u64, (start, end): (u64, u64)) -> bool {
    let log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    log.front().is_some_and(|c| c.seq > stamp + 1)
        || log.iter().rev().take_while(|c| c.seq > stamp).any(|c| c.range.0 < end && start < c.range.1)
}

/// Hashes a record's two words; and the keys of the per-list maps
/// (`crate::host::FastMap`): pointers, addresses and small numbers, each
/// word mixed once (no SipHash).
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.write_u64(u64::from_ne_bytes(chunk.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.write_u64(tail);
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x ^ (x >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }
    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
}

/// Mutually exclusive hot resolution payload packed directly inside [`Kept`]
/// CL0 (`0..64 B`) so both buffer views and plain sampled `View::Shader`
/// texture views resolve from a single cache line without touching CL1+.
#[repr(C, u8)]
enum KeptFast {
    None,
    Buffer {
        shadow: Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    ShaderTexture {
        #[cfg_attr(feature = "diagnostics", allow(dead_code))]
        copy: Arc<crate::resource::HostTexture>,
        #[cfg_attr(feature = "diagnostics", allow(dead_code))]
        resource: usize,
        #[cfg_attr(feature = "diagnostics", allow(dead_code))]
        placed: bool,
        /// Precomputed `(copy.flags() & RT_DS_UAV) == 0 && copy.rest().is_none()`
        /// (both immutable on `HostTexture`), avoiding cold `HostTexture` field loads
        /// in `draw::readable_staged`. Fits in trailing padding (`size_of == 32`).
        #[cfg_attr(feature = "diagnostics", allow(dead_code))]
        no_write_or_rest: bool,
    },
}

/// A kept view: a record's staged view, the one all threads name.
///
/// Laid out with `#[repr(C, align(64))]` so hot immutable lookup/take/resolve
/// fields — including [`KeptFast`] for both buffer views and plain sampled
/// `View::Shader` texture views — sit strictly in CL0 (`0..64 B`), full
/// `TextureUse::side` sits at the start of CL1 (`64..88 B`) for alias/cast/UAV
/// fallbacks, cold `view`/`staged`/`range` follow, and mutable atomics
/// (`used`/`met`) sit in a separate trailing cache line (`>= 384 B`) away from
/// CL0–CL1 and `Arc`'s refcount header.
#[repr(C, align(64))]
pub(crate) struct Kept {
    // --- CL0 (0..64 B): hot immutable lookup, take, and buffer/texture fast path ---
    /// The record's words (generation above, `i` below).
    key: u64,
    /// Copy of `staged.index` (heap slot index) so `kept_answers` / `Taken::index`
    /// never touch the cold `Staged` drop payload.
    index: u32,
    /// Precomputed fast-skip & texture flags in bits `28..31` (`KEY_FLAGS_MASK`)
    /// written into `Entry::key` when this view is published.
    flags: u32,
    /// Resolved host buffer copy (only populated when `range` is `Some`) or
    /// cloned `Arc<HostTexture>` for non-aliased, non-cast `View::Shader`
    /// textures (same `Arc` already owned by `texture.side.copy`).
    fast: KeptFast,
    /// [`SEQ`] when its making began: every change up to it was there for
    /// the making to see.
    stamp: u64,
    /// Cached `super::host::is_texture_view(&self.view)`.
    is_texture: bool,
    /// Cached `self.texture.is_some()` so `Taken::has_texture` / `resolve` skip CL1 when `None`.
    has_texture: bool,
    _pad0: [u8; 6],

    // --- CL1+ (64..216 B): `TextureUse` (`side` in 64..88 B, cold `placed` in 88..216 B) ---
    /// Of a texture view: what a use of it finds it to be
    /// (`super::host::TextureUse`), found at its making after `stamp` was
    /// taken and after its host view was made. It stands while the view
    /// answers: each event that makes it another (`TextureUse` names them)
    /// makes the view again. It holds the host
    /// copy whose texture `staged` holds already, and no more: a view whose
    /// host side has a twin (an unordered view of a depth texture, whose
    /// host view is of the twin) keeps none, and its uses find it again.
    texture: Option<super::host::TextureUse>,

    // --- Cold immutable / drop-only payload (216..392 B) ---
    view: View,
    staged: Staged,
    /// The addresses whose changes the view is made again for ([`range`]).
    range: Option<(u64, u64)>,

    // --- Trailing mutable atomics (CL6+, isolated from CL0–CL1 and `view`/`staged`) ---
    /// Kept by address: the frame of its last use plus one.
    used: AtomicU64,
    /// Kept by address ([`SHARED`]): a change told since its making met
    /// `range` ([`changed`], which finds the view in [`RANGED_PLACED`]). It
    /// answers no more.
    met: AtomicBool,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    use super::host::{TextureSide, TextureUse};
    assert!(align_of::<Kept>() == 64);
    assert!(size_of::<KeptFast>() == 32);
    assert!(offset_of!(Kept, key) + size_of::<u64>() <= 64);
    assert!(offset_of!(Kept, index) + size_of::<u32>() <= 64);
    assert!(offset_of!(Kept, flags) + size_of::<u32>() <= 64);
    assert!(offset_of!(Kept, fast) + size_of::<KeptFast>() <= 64);
    assert!(offset_of!(Kept, stamp) + size_of::<u64>() <= 64);
    assert!(offset_of!(Kept, is_texture) < 64);
    assert!(offset_of!(Kept, has_texture) < 64);
    assert!(offset_of!(Kept, texture) == 64);
    assert!(size_of::<Option<TextureUse>>() == size_of::<TextureUse>());
    assert!(offset_of!(TextureUse, side) == 0);
    assert!(offset_of!(TextureSide, copy) == 0);
    assert!(offset_of!(Kept, texture) + size_of::<TextureSide>() <= 128);
    assert!(offset_of!(Kept, view) >= 128);
    assert!(offset_of!(Kept, staged) >= 128);
    assert!(offset_of!(Kept, used) >= 384);
    assert!(offset_of!(Kept, met) >= 384);
    assert!(offset_of!(Kept, used) / 64 != offset_of!(Kept, key) / 64);
    assert!(offset_of!(Kept, used) / 64 != offset_of!(Kept, texture) / 64);
    assert!(size_of::<Kept>() <= 448);
};

/// Prefetches the hot read-only cache line (CL0, `0..64 B`) of a [`Kept`] view.
/// Both buffer views and plain sampled `View::Shader` textures resolve strictly
/// from CL0 via [`KeptFast`].
#[inline(always)]
pub(crate) fn prefetch_kept(kept: *const Kept) {
    #[cfg(target_arch = "x86_64")]
    if !kept.is_null() {
        // SAFETY: x86 `prefetcht0` is a non-faulting hint; `Kept` is 64-byte aligned
        // with hot lookup/take/resolve fields packed into CL0 (`0..64 B`).
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(kept.cast::<i8>());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kept;
}

/// The kept views of table entries, by the entry's index, in pages made at
/// their first use.
///
/// Cold per-entry locks (`TablePage::kept`) live in a separate slice so each
/// lock-free `Entry` is exactly 32 bytes (2 per 64 B cache line, eliminating
/// the 25% `view`/`used` cache-line split of 48 B entries).
#[derive(Default)]
#[repr(C, align(32))]
pub(crate) struct Entry {
    /// The record words it answers and its slot: the generation (with
    /// [`TEXTURE`] for what it views) above, the heap slot below; 0 none.
    key: AtomicU64,
    /// Where `kept` is, for a bind to read with no lock ([`kept_answering`]):
    /// stored before the key that names its slot, and cleared or replaced
    /// before the view is let go ([`retire`]); null none. Kept adjacent to `key`.
    view: AtomicPtr<Kept>,
    /// The frame of its last use plus one (written at most once a frame,
    /// [`touch`]); 0: it holds no view.
    used: AtomicU64,
    _pad: u64,
}
const PAGE: usize = 1 << 12;
const PAGE_WORDS: usize = PAGE / 64;
const PAGES: usize = 1 << 10;
/// Frames an all-empty [`TablePage`] stays idle before [`sweep`] trims it
/// (`W6A-20`), shortened under Windows commit pressure (`Tight` or worse).
const TABLE_PAGE_IDLE_FRAMES: u64 = 64;
const TABLE_PAGE_IDLE_PRESSURE_FRAMES: u64 = 8;

#[inline]
const fn table_page_idle_limit(tight_or_worse: bool) -> u64 {
    if tight_or_worse { TABLE_PAGE_IDLE_PRESSURE_FRAMES } else { TABLE_PAGE_IDLE_FRAMES }
}

/// Asymmetric epoch-based reclamation for [`TablePage`] pointers (`W6A-20`):
/// readers enter/exit with a single thread-local store and compiler fence (zero
/// `LOCK` instructions), paired with `FlushProcessWriteBuffers` only in [`sweep`]
/// when a completely empty page is awaiting reclamation.
const TABLE_EPOCH_SLOTS_LEN: usize = 128;
const EPOCH_SLOT_FREE: u64 = 0;
const EPOCH_SLOT_IDLE: u64 = 1;
const EPOCH_SLOT_UNCLAIMED: u16 = u16::MAX;
const EPOCH_SLOT_TORN_DOWN: u16 = u16::MAX - 1;
static TABLE_GLOBAL_EPOCH: AtomicU64 = AtomicU64::new(2);
static TABLE_EPOCH_SLOTS: [Apart<AtomicU64>; TABLE_EPOCH_SLOTS_LEN] =
    [const { Apart(AtomicU64::new(EPOCH_SLOT_FREE)) }; TABLE_EPOCH_SLOTS_LEN];
static TABLE_EPOCH_OVERFLOW: AtomicUsize = AtomicUsize::new(0);

/// Hot-path `Copy` (no-`Drop`) TLS state for [`TableGuard`].
///
/// Keeping `Drop` off the hot `thread_local!` lets `TABLE_EPOCH_FAST.with(...)`
/// compile to a direct `%gs:` read/write instead of inlining `std`'s TLS
/// destructor registration machinery (`destructors::list::register`,
/// `RawVec::grow_one`, `Stderr::write_fmt`) into `list_entry` and `quick_lookup_ctx`.
/// Thread-exit slot release lives in [`TABLE_EPOCH_CLEANUP`], touched once per
/// thread inside [`enter_table_slow`].
#[derive(Clone, Copy)]
struct FastEpochSlot {
    slot: u16,
    depth: u32,
}

struct EpochSlotCleanup {
    slot: std::cell::Cell<u16>,
}

impl Drop for EpochSlotCleanup {
    fn drop(&mut self) {
        let idx = self.slot.get();
        // Mark fast TLS torn down so any `TableGuard` entered later during
        // thread teardown routes through `enter_table_slow` -> overflow.
        let depth = TABLE_EPOCH_FAST.with(|cell| {
            let state = cell.get();
            cell.set(FastEpochSlot {
                slot: EPOCH_SLOT_TORN_DOWN,
                depth: state.depth,
            });
            state.depth
        });
        // Release the slot immediately when no guard is live on this thread's
        // stack; if a guard outlives `TABLE_EPOCH_CLEANUP`, its `Drop` sees
        // `EPOCH_SLOT_TORN_DOWN` and stores `EPOCH_SLOT_FREE` on final unwind.
        if depth == 0 && (idx as usize) < TABLE_EPOCH_SLOTS_LEN {
            TABLE_EPOCH_SLOTS[idx as usize].store(EPOCH_SLOT_FREE, Release);
        }
    }
}

thread_local! {
    static TABLE_EPOCH_FAST: std::cell::Cell<FastEpochSlot> = const {
        std::cell::Cell::new(FastEpochSlot {
            slot: EPOCH_SLOT_UNCLAIMED,
            depth: 0,
        })
    };
    static TABLE_EPOCH_CLEANUP: EpochSlotCleanup = const {
        EpochSlotCleanup {
            slot: std::cell::Cell::new(EPOCH_SLOT_UNCLAIMED),
        }
    };
}

/// Re-entrant reader guard preventing detached [`TablePage`]s from being freed
/// while a thread holds `&TablePage` / `&Entry` borrows.
/// `slot == EPOCH_SLOT_UNCLAIMED` marks an overflow reader (`TABLE_EPOCH_OVERFLOW`).
pub(crate) struct TableGuard {
    slot: u16,
}

#[cold]
#[inline(never)]
fn claim_table_epoch_slot() -> u16 {
    for (s, cell) in TABLE_EPOCH_SLOTS.iter().enumerate() {
        if cell
            .compare_exchange(EPOCH_SLOT_FREE, EPOCH_SLOT_IDLE, AcqRel, Relaxed)
            .is_ok()
        {
            return s as u16;
        }
    }
    EPOCH_SLOT_UNCLAIMED
}

#[cold]
#[inline(never)]
fn enter_table_overflow() -> TableGuard {
    TABLE_EPOCH_OVERFLOW.fetch_add(1, SeqCst);
    TableGuard { slot: EPOCH_SLOT_UNCLAIMED }
}

#[cold]
#[inline(never)]
fn enter_table_slow() -> TableGuard {
    let state = TABLE_EPOCH_FAST.with(std::cell::Cell::get);
    if state.slot == EPOCH_SLOT_TORN_DOWN {
        return enter_table_overflow();
    }
    let idx = TABLE_EPOCH_CLEANUP
        .try_with(|cleanup| {
            let mut idx = cleanup.slot.get();
            if idx == EPOCH_SLOT_UNCLAIMED {
                idx = claim_table_epoch_slot();
                if idx != EPOCH_SLOT_UNCLAIMED {
                    cleanup.slot.set(idx);
                }
            }
            idx
        })
        .unwrap_or(EPOCH_SLOT_UNCLAIMED);
    if (idx as usize) >= TABLE_EPOCH_SLOTS_LEN {
        return enter_table_overflow();
    }
    let epoch = TABLE_GLOBAL_EPOCH.load(Acquire);
    TABLE_EPOCH_SLOTS[idx as usize].store(epoch, Relaxed);
    std::sync::atomic::compiler_fence(SeqCst);
    TABLE_EPOCH_FAST.with(|cell| {
        cell.set(FastEpochSlot { slot: idx, depth: 1 });
    });
    TableGuard { slot: idx }
}

#[cold]
#[inline(never)]
fn drop_table_overflow() {
    TABLE_EPOCH_OVERFLOW.fetch_sub(1, Release);
}

impl TableGuard {
    #[inline(always)]
    pub(crate) fn enter() -> Self {
        let state = TABLE_EPOCH_FAST.with(std::cell::Cell::get);
        let idx = state.slot as usize;
        if idx < TABLE_EPOCH_SLOTS_LEN {
            let depth = state.depth;
            if depth == 0 {
                let epoch = TABLE_GLOBAL_EPOCH.load(Acquire);
                TABLE_EPOCH_SLOTS[idx].store(epoch, Relaxed);
                std::sync::atomic::compiler_fence(SeqCst);
            } else {
                super::count_draw_cpu_opt(super::DrawCpuOpt::TableGuardReentrant);
            }
            TABLE_EPOCH_FAST.with(|cell| {
                cell.set(FastEpochSlot { slot: state.slot, depth: depth + 1 });
            });
            Self { slot: state.slot }
        } else {
            enter_table_slow()
        }
    }

    /// Enters a table-scoped hoisted guard across `stand_build_fresh` so inner
    /// `list_entry` / `quick_lookup_ctx` misses reuse `depth > 0` without
    /// repeating epoch loads, slot stores, or `SeqCst` compiler fences.
    #[inline(always)]
    pub(crate) fn enter_hoisted() -> Self {
        super::count_draw_cpu_opt(super::DrawCpuOpt::TableGuardHoisted);
        Self::enter()
    }
}

impl Drop for TableGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if (self.slot as usize) >= TABLE_EPOCH_SLOTS_LEN {
            drop_table_overflow();
            return;
        }
        let state = TABLE_EPOCH_FAST.with(std::cell::Cell::get);
        let next = state.depth.saturating_sub(1);
        TABLE_EPOCH_FAST.with(|cell| {
            cell.set(FastEpochSlot { slot: state.slot, depth: next });
        });
        if next == 0 {
            let release_val = if state.slot == EPOCH_SLOT_TORN_DOWN {
                EPOCH_SLOT_FREE
            } else {
                EPOCH_SLOT_IDLE
            };
            std::sync::atomic::compiler_fence(SeqCst);
            TABLE_EPOCH_SLOTS[self.slot as usize].store(release_val, Release);
        }
    }
}

/// Flushes store buffers on every core and returns the smallest epoch currently
/// pinned by any [`TableGuard`] (`0` if an overflow reader is active, `u64::MAX`
/// if none). Any page detached with `retire_epoch < min_active` has zero active
/// `TableGuard` readers.
fn flush_and_min_active_table_epoch() -> u64 {
    #[cfg(windows)]
    // SAFETY: drains processor store buffers so every `TableGuard` entered before
    // our `Table::pages[p] = null` store is visible in `TABLE_EPOCH_SLOTS`.
    unsafe {
        windows_sys::Win32::System::Threading::FlushProcessWriteBuffers();
    }
    #[cfg(not(windows))]
    std::sync::atomic::fence(SeqCst);
    if TABLE_EPOCH_OVERFLOW.load(SeqCst) != 0 {
        return 0;
    }
    TABLE_EPOCH_SLOTS
        .iter()
        .map(|s| s.load(Acquire))
        .filter(|&v| v >= 2)
        .min()
        .unwrap_or(u64::MAX)
}

/// One page of [`Table`] entries (inline 128 KiB `[Entry; PAGE]` at offset 0 so
/// lookups skip a second pointer chase) paired with a 512-byte active bitset so
/// [`sweep`] scans only slots that actually hold a kept view (~5% of slots)
/// instead of walking ~127k cold entries every 4 frames on `larp-submit`, a
/// separate cold per-entry `kept` lock array, and idle/detach metadata so empty
/// pages can be trimmed under EBR + [`Order`].
#[repr(C, align(64))]
struct TablePage {
    entries: [Entry; PAGE],
    active: [AtomicU64; PAGE_WORDS],
    /// Each entry's kept view, made and let go under this lock (cold path only).
    kept: Box<[Mutex<Option<Arc<Kept>>>]>,
    /// `frame + 1` when [`sweep`] first observed this page completely empty; `0`
    /// while any entry is active.
    idle_since: AtomicU64,
    /// Set under `Table::write_lock` right after clearing `Table::pages[p]`.
    detached: AtomicBool,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Entry>() == 32);
    assert!(align_of::<Entry>() == 32);
    assert!(offset_of!(TablePage, entries) == 0);
};

impl TablePage {
    /// Allocates directly on the heap so the 128 KiB `entries` array never touches the stack.
    fn new_boxed() -> Box<Self> {
        let kept: Box<[Mutex<Option<Arc<Kept>>>]> = (0..PAGE).map(|_| Mutex::new(None)).collect();
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `entries`, `active`, `idle_since`, and `detached` are composed solely
        // of atomics and `u64` padding, all valid as all-zero bytes; `kept` is initialized
        // via `ptr::write` before converting to `Box<Self>`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Self>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            std::ptr::addr_of_mut!((*ptr).kept).write(kept);
            Box::from_raw(ptr)
        }
    }

    #[inline]
    fn mark_active(&self, n: usize) {
        let word = &self.active[n >> 6];
        let bit = 1u64 << (n & 63);
        if word.load(Relaxed) & bit == 0 {
            word.fetch_or(bit, Release);
        }
        if self.idle_since.load(Relaxed) != 0 {
            self.idle_since.store(0, Release);
        }
    }

    #[inline]
    fn clear_active(&self, n: usize) {
        let word = &self.active[n >> 6];
        let bit = 1u64 << (n & 63);
        word.fetch_and(!bit, Release);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active.iter().all(|w| w.load(Acquire) == 0)
    }
}

struct PendingTablePage {
    page_idx: u32,
    ptr: *mut TablePage,
    retire_epoch: u64,
}
// SAFETY: `TablePage` holds only `Send + Sync` fields; detached from `Table::pages`
// before enqueueing and handed to `RetiredTablePage` only after EBR quiescence.
unsafe impl Send for PendingTablePage {}

/// Entries by index, in pages made at their first use and trimmed when idle
/// (`W6A-20`) through asymmetric EBR + [`Order`] retirement.
struct Table {
    pages: [AtomicPtr<TablePage>; PAGES],
    write_lock: Mutex<()>,
    pending: Mutex<Vec<PendingTablePage>>,
    pending_count: AtomicUsize,
}

impl Table {
    const fn new() -> Self {
        Self {
            pages: [const { AtomicPtr::new(std::ptr::null_mut()) }; PAGES],
            write_lock: Mutex::new(()),
            pending: Mutex::new(Vec::new()),
            pending_count: AtomicUsize::new(0),
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_page(&self, slot: &AtomicPtr<TablePage>) -> *mut TablePage {
        let _w = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let existing = slot.load(Acquire);
        if !existing.is_null() {
            return existing;
        }
        let ptr = Box::into_raw(TablePage::new_boxed());
        slot.store(ptr, Release);
        ptr
    }

    /// Page `p`, if currently allocated.
    #[inline(always)]
    fn page_made<'g>(&'g self, _guard: &'g TableGuard, p: usize) -> Option<&'g TablePage> {
        let ptr = self.pages.get(p)?.load(Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `_guard` pins `TableEpoch` for `'g`, preventing `ptr` from being freed.
            Some(unsafe { &*ptr })
        }
    }

    /// Entry `i` and its owning page, making the page if absent; none past the table.
    fn entry_with_page<'g>(&'g self, _guard: &'g TableGuard, i: u32) -> Option<(&'g TablePage, &'g Entry)> {
        let slot = self.pages.get(i as usize / PAGE)?;
        let mut ptr = slot.load(Acquire);
        if ptr.is_null() {
            ptr = self.alloc_page(slot);
        }
        // SAFETY: `_guard` pins `TableEpoch` for `'g`, preventing `ptr` from being freed.
        let page = unsafe { &*ptr };
        Some((page, &page.entries[(i as usize) & (PAGE - 1)]))
    }

    /// Entry `i`, its page made now if it is not yet; none past the table.
    fn entry<'g>(&'g self, guard: &'g TableGuard, i: u32) -> Option<&'g Entry> {
        self.entry_with_page(guard, i).map(|(_, e)| e)
    }

    /// Entry `i` and its owning page, if its page is made.
    #[inline(always)]
    fn made_with_page<'g>(&'g self, guard: &'g TableGuard, i: u32) -> Option<(&'g TablePage, &'g Entry)> {
        let page = self.page_made(guard, i as usize / PAGE)?;
        Some((page, &page.entries[(i as usize) & (PAGE - 1)]))
    }

    /// Entry `i`, if its page is made.
    #[inline(always)]
    fn made<'g>(&'g self, guard: &'g TableGuard, i: u32) -> Option<&'g Entry> {
        self.made_with_page(guard, i).map(|(_, e)| e)
    }

    #[inline(always)]
    fn has_pending(&self) -> bool {
        self.pending_count.load(Acquire) != 0
    }

    /// Detaches page `p` if it is still empty and has remained idle for at least
    /// `idle_limit` frames. For [`PLACED_TABLE`], caller must hold `NAMED` lock
    /// (preserving `NAMED -> write_lock` order) and verify `page_live(p) == 0`.
    fn try_detach_page(&self, p: usize, now: u64, idle_limit: u64) -> bool {
        let Some(slot) = self.pages.get(p) else {
            return false;
        };
        let _w = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = slot.load(Acquire);
        if ptr.is_null() {
            return false;
        }
        // SAFETY: serialized by `self.write_lock`; `ptr` stays valid until EBR + `ORDER`.
        let page = unsafe { &*ptr };
        let since = page.idle_since.load(Acquire);
        if since == 0 || now.saturating_sub(since) < idle_limit || !page.is_empty() {
            return false;
        }
        slot.store(std::ptr::null_mut(), Release);
        page.detached.store(true, Release);
        let retire_epoch = TABLE_GLOBAL_EPOCH.fetch_add(2, AcqRel);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(PendingTablePage { page_idx: p as u32, ptr, retire_epoch });
        self.pending_count.store(pending.len(), Release);
        true
    }

    /// Moves all detached pages whose `retire_epoch < min_active` into `retired`
    /// as [`Ended::Page`], draining any `Arc<Kept>` a concurrent writer installed
    /// before observing `detached`.
    fn collect_ready(&self, min_active: u64, retired: &mut Vec<Ended>, stale_ranged: &mut Vec<u32>) {
        if !self.has_pending() {
            return;
        }
        let mut ready = Vec::new();
        {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < pending.len() {
                if pending[i].retire_epoch < min_active {
                    ready.push(pending.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            self.pending_count.store(pending.len(), Release);
        }
        for item in ready {
            // SAFETY: no `TableGuard` reader can hold `item.ptr` now; any live
            // `QuickHint` reads only interior-mutable atomics until `Ended::Page`
            // passes `ORDER` and drops `Box::from_raw(item.ptr)`.
            let page = unsafe { &*item.ptr };
            for w in 0..PAGE_WORDS {
                let mut bits = page.active[w].load(Acquire);
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let n = (w << 6) | b;
                    let e = &page.entries[n];
                    let mut held = page.kept[n].lock().unwrap_or_else(|e| e.into_inner());
                    e.key.store(0, Release);
                    e.view.store(std::ptr::null_mut(), Release);
                    if let Some(kept) = held.take() {
                        if kept.range.is_some() {
                            stale_ranged.push(item.page_idx * PAGE as u32 + n as u32);
                        }
                        retired.push(Ended::Kept(kept));
                    }
                }
            }
            retired.push(Ended::Page(RetiredTablePage(item.ptr)));
        }
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        for slot in &mut self.pages {
            let ptr = *slot.get_mut();
            if !ptr.is_null() {
                // SAFETY: exclusive `&mut self` on drop.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
        for item in self.pending.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            // SAFETY: exclusive `&mut self` on drop; `ptr` was detached from `pages`.
            unsafe { drop(Box::from_raw(item.ptr)) };
        }
    }
}

static TABLE: Table = Table::new();
/// The entries of the views of placed memory whose end is told (shader
/// views of placed textures and of mip handles, views of the pieces of
/// streamed buffers), by the number their records carry ([`named`]).
static PLACED_TABLE: Table = Table::new();
/// Out-of-band monotonic generations for [`PLACED_TABLE`] (16 KiB per touched
/// page, never trimmed) so trimming an empty 224 KiB [`TablePage`] and later
/// reusing its entry indices can never reset a generation or cause ABA.
static PLACED_GENS: [OnceLock<Box<[AtomicU32]>>; PAGES] = [const { OnceLock::new() }; PAGES];

fn placed_gen_slot(i: u32) -> Option<&'static AtomicU32> {
    let page = PLACED_GENS
        .get(i as usize / PAGE)?
        .get_or_init(|| (0..PAGE).map(|_| AtomicU32::new(0)).collect());
    page.get(i as usize % PAGE)
}

#[inline(always)]
fn placed_gen_get(i: u32) -> Option<&'static AtomicU32> {
    PLACED_GENS.get(i as usize / PAGE)?.get()?.get(i as usize % PAGE)
}

#[inline(always)]
fn placed_gen_load(i: u32) -> u32 {
    placed_gen_get(i).map_or(0, |g| g.load(Acquire))
}
/// Flag bits in the top 4 bits (`28..31`) of [`Entry::key`]'s high word
/// (generations stay `<= super::GENERATIONS = 0x0FFF_FFFF`, leaving bits
/// `28..31` free), propagated through `TlsSet::packed`, `KEPT_SLOT`, and [`Quick`].
const TEXTURE: u32 = 1 << 31;
const LIST_STEADY_TEX: u32 = 1 << 30;
const FED_HELD_READ: u32 = 1 << 29;
const OF_NOTHING: u32 = 1 << 28;
const KEY_FLAGS_MASK: u32 = TEXTURE | LIST_STEADY_TEX | FED_HELD_READ | OF_NOTHING;
const _: () = assert!(KEY_FLAGS_MASK == 0xF000_0000);
const _: () = assert!(super::GENERATIONS & KEY_FLAGS_MASK == 0);

/// The table's entry `i`, if its page is made.
#[inline(always)]
fn entry_made<'g>(guard: &'g TableGuard, i: u32) -> Option<&'g Entry> {
    TABLE.made(guard, i)
}

/// Frame + 1 of entry `i`'s last staged use (for `LARP_CAP_GUARD` eviction checks).
pub(super) fn entry_used(i: u32) -> u64 {
    let guard = TableGuard::enter();
    entry_made(&guard, i).map_or(0, |e| e.used.load(Relaxed))
}

/// Whether the entry key `key` answers for records of `generation`.
#[inline(always)]
fn answers(key: u64, generation: u32) -> bool {
    key != 0 && (key >> 32) as u32 & !KEY_FLAGS_MASK == generation
}

/// The ranges of the kept views that have one, for [`changed`]: by the
/// view's id (`K`, whose default is its least value) what is kept with it
/// and the range, and by the bit length of the range's size the (start, id)
/// pairs in order, so a change looks in each size only at the starts that
/// can reach it.
struct Ranged<K, T> {
    by_id: HashMap<K, (T, u64, u64), BuildHasherDefault<KeyHasher>>,
    by_start: Vec<BTreeSet<(u64, K)>>,
    /// Bitmask of non-empty size classes `< 64` so [`meeting`] skips empty
    /// classes in one `trailing_zeros` loop instead of scanning all 65 vec slots.
    non_empty_mask: u64,
    /// Conservative address envelope `[min_start, max_end)` (widened on insert,
    /// reset when empty) so disjoint queries (e.g. mip handles vs buffer ranges)
    /// return in O(1) without probing `near`.
    min_start: u64,
    max_end: u64,
    /// Per class, the blocks of 2^class bytes a range of the class touches
    /// (two at most: it is shorter than a block), each with the number of
    /// ranges that touch it. A change that touches none of them meets no
    /// range of the class, and the class's starts are not searched for it:
    /// most changes meet nothing, and a search of every class at each was
    /// what a change cost.
    near: HashMap<(usize, u64), u32, BuildHasherDefault<KeyHasher>>,
}

impl<K, T> Default for Ranged<K, T> {
    fn default() -> Self {
        Ranged {
            by_id: HashMap::default(),
            by_start: Vec::new(),
            non_empty_mask: 0,
            min_start: u64::MAX,
            max_end: 0,
            near: HashMap::default(),
        }
    }
}

impl<K: Copy + Ord + std::hash::Hash + Default, T> Ranged<K, T> {
    /// A range of this class is shorter than 2^class bytes.
    fn class(from: u64, to: u64) -> usize {
        (u64::BITS - to.saturating_sub(from).max(1).leading_zeros()) as usize
    }

    /// The first and the last of `class`'s blocks that `[from, to)` touches.
    fn blocks(class: usize, from: u64, to: u64) -> (u64, u64) {
        let block = |at: u64| at.checked_shr(class as u32).unwrap_or(0);
        (block(from), block(to.saturating_sub(1).max(from)))
    }

    /// What was kept with `id` before, if it had a range.
    fn insert(&mut self, id: K, with: T, from: u64, to: u64) -> Option<T> {
        let was = self.remove(id);
        let class = Self::class(from, to);
        if self.by_start.len() <= class {
            self.by_start.resize_with(class + 1, BTreeSet::new);
        }
        self.by_start[class].insert((from, id));
        if class < 64 {
            self.non_empty_mask |= 1u64 << class;
        }
        self.min_start = self.min_start.min(from);
        self.max_end = self.max_end.max(to);
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            *self.near.entry((class, block)).or_default() += 1;
        }
        self.by_id.insert(id, (with, from, to));
        was
    }

    /// What was kept with `id`, if it had a range.
    fn remove(&mut self, id: K) -> Option<T> {
        let (with, from, to) = self.by_id.remove(&id)?;
        let class = Self::class(from, to);
        self.by_start[class].remove(&(from, id));
        if class < 64 && self.by_start[class].is_empty() {
            self.non_empty_mask &= !(1u64 << class);
        }
        if self.by_id.is_empty() {
            self.min_start = u64::MAX;
            self.max_end = 0;
        }
        let (first, last) = Self::blocks(class, from, to);
        for block in first..=last {
            if let Some(n) = self.near.get_mut(&(class, block)) {
                *n -= 1;
                if *n == 0 {
                    self.near.remove(&(class, block));
                }
            }
        }
        Some(with)
    }

    /// `f` for the ids whose range meets `[start, end)`, with what is kept
    /// with them; the number of ids looked at, and of classes searched.
    fn meeting(&self, start: u64, end: u64, mut f: impl FnMut(K, &T)) -> (u64, u64) {
        /// A change over more of a class's blocks than this is not asked
        /// block by block: the class's starts are searched.
        const FEW: u64 = 4;
        if self.by_id.is_empty() || end <= self.min_start || start >= self.max_end {
            return (0, 0);
        }
        let (mut looked, mut searched) = (0, 0);
        let mut visit_class = |class: usize| {
            let starts = &self.by_start[class];
            if starts.is_empty() {
                return;
            }
            // (A range that meets the change shares an address with it, so
            // a block of the class: one counted in `near`.)
            let (first, last) = Self::blocks(class, start, end);
            if last - first < FEW && (first..=last).all(|block| !self.near.contains_key(&(class, block))) {
                return;
            }
            searched += 1;
            let reach = 1u64.checked_shl(class as u32).map_or(u64::MAX, |b| b - 1);
            for &(_, id) in starts.range((start.saturating_sub(reach), K::default())..(end, K::default())) {
                looked += 1;
                if let Some((with, _, to)) = self.by_id.get(&id)
                    && start < *to
                {
                    f(id, with);
                }
            }
        };
        let mut mask = self.non_empty_mask;
        while mask != 0 {
            let class = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            visit_class(class);
        }
        for class in 64..self.by_start.len() {
            visit_class(class);
        }
        (looked, searched)
    }

    #[cfg(feature = "diagnostics")]
    fn len(&self) -> usize {
        self.by_id.len()
    }
}
/// The table's kept views with a range: by entry index, with the generation
/// the view answers.
static RANGED: std::sync::RwLock<Option<Ranged<u32, u32>>> = std::sync::RwLock::new(None);
/// The same of [`PLACED_TABLE`]'s.
static RANGED_ENTRIES: std::sync::RwLock<Option<Ranged<u32, u32>>> = std::sync::RwLock::new(None);

/// Inline single-entry storage for [`Named::by_place`]: avoids allocating
/// ~100k 1-element `Vec<(u32, u64)>` heap blocks for placed textures/mips.
enum PlaceEntries {
    One((u32, u64)),
    Many(Vec<(u32, u64)>),
}

impl PlaceEntries {
    #[inline]
    fn push(&mut self, item: (u32, u64)) {
        match self {
            Self::One(first) => {
                let prev = *first;
                *self = Self::Many(vec![prev, item]);
            }
            Self::Many(v) => v.push(item),
        }
    }

    #[inline]
    fn for_each(self, mut f: impl FnMut((u32, u64))) {
        match self {
            Self::One(item) => f(item),
            Self::Many(v) => {
                for item in v {
                    f(item);
                }
            }
        }
    }
}

/// Chunk granularity (`2^18 = 256 KiB`) for [`Named::by_chunk`]: turns
/// `by_place` point inserts/removals and all <= 16 MiB range invalidations
/// (`stage::left`) from `O(log N)` B-tree walks (`~51M` PGO blocks) into `O(1)`
/// hash lookups.
const PLACE_CHUNK_SHIFT: u32 = 18;
static PLACE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MIP_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Which records name which entries of [`PLACED_TABLE`].
#[derive(Default)]
struct Named {
    /// By the record's words (generation above, `i` below): the entry and
    /// the generation it was given out at.
    by_record: Map<(u32, u32)>,
    /// Exact-point mip handles (`crate::mips::is_handle(place)`, bit 62 set,
    /// strictly disjoint from title memory addresses): O(1) hash insert/remove
    /// instead of B-tree search/rebalance.
    by_mip: Map<PlaceEntries>,
    /// By title memory address (placed textures and streamed buffer pieces):
    /// O(1) hash map paired with 256 KiB chunk index [`Self::by_chunk`] for
    /// fast exact-point and range removals in [`left`] / [`left_batch`].
    by_place: Map<PlaceEntries>,
    /// 256 KiB chunk (`place >> PLACE_CHUNK_SHIFT`) -> distinct addresses live
    /// in [`Self::by_place`] within that chunk.
    by_chunk: Map<Vec<u64>>,
    free: Vec<u32>,
    /// Entries never given out start here.
    next: u32,
    /// Number of live (not-yet-ended) entries on each [`PLACED_TABLE`] page;
    /// [`sweep`] only trims a `PLACED_TABLE` page when its count is `0`.
    page_live: Vec<u16>,
}

impl Named {
    #[inline]
    fn page_live(&self, p: usize) -> u16 {
        self.page_live.get(p).copied().unwrap_or(0)
    }
}
static NAMED: Mutex<Option<Named>> = Mutex::new(None);

/// The entry of [`PLACED_TABLE`] for the record words `key` of a view of
/// what lies at `place` (a placed texture, a mip handle, a piece of a
/// streamed buffer), given now if the record has none: its number and
/// generation. Called at the title's write of the
/// view; none when the table is full.
fn named(key: u64, place: u64) -> Option<(u32, u32)> {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let named = named.get_or_insert_with(Named::default);
    if let Some(&found) = named.by_record.get(&key) {
        count(N::NamedAgain);
        return Some(found);
    }
    let guard = TableGuard::enter();
    let i = match named.free.pop() {
        Some(i) => i,
        None => {
            let i = named.next;
            PLACED_TABLE.entry(&guard, i)?;
            named.next += 1;
            i
        }
    };
    PLACED_TABLE.entry(&guard, i)?;
    drop(guard);
    // (Moved under this lock alone, here and in [`left`]: 1 at the first.)
    let gen_slot = placed_gen_slot(i)?;
    let generation = gen_slot.load(Acquire).max(1);
    gen_slot.store(generation, Release);
    let p = i as usize / PAGE;
    if named.page_live.len() <= p {
        named.page_live.resize(p + 1, 0);
    }
    named.page_live[p] = named.page_live[p].saturating_add(1);
    named.by_record.insert(key, (i, generation));
    if crate::mips::is_handle(place) {
        match named.by_mip.entry(place) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(PlaceEntries::One((i, key)));
                MIP_COUNT.fetch_add(1, Release);
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                o.get_mut().push((i, key));
            }
        }
    } else {
        match named.by_place.entry(place) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(PlaceEntries::One((i, key)));
                named.by_chunk.entry(place >> PLACE_CHUNK_SHIFT).or_default().push(place);
                PLACE_COUNT.fetch_add(1, Release);
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                o.get_mut().push((i, key));
            }
        }
    }
    count(N::Named);
    Some((i, generation))
}

#[inline]
fn retire_named_entries(by_record: &mut Map<(u32, u32)>, free: &mut Vec<u32>, page_live: &mut [u16], entries: PlaceEntries) {
    let guard = TableGuard::enter();
    entries.for_each(|(i, key)| {
        by_record.remove(&key);
        if let Some(live) = page_live.get_mut(i as usize / PAGE) {
            *live = live.saturating_sub(1);
        }
        // The generation first: a making that stores its view after
        // this looks at it again and clears what it stored
        // ([`take_entry`]).
        if let Some(gen_slot) = placed_gen_get(i) {
            let generation = gen_slot.load(Acquire);
            gen_slot.store(if generation >= super::GENERATIONS { 1 } else { generation + 1 }, Release);
        }
        if let Some(e) = PLACED_TABLE.made(&guard, i) {
            let was = e.key.swap(0, AcqRel);
            if was != 0 {
                bump_slot_gen_index(was as u32);
                moved_placed_now();
            }
        }
        free.push(i);
        count(N::NamedEnded);
    });
}

fn left_one(named: &mut Named, start: u64, end: u64) {
    if start >= end {
        return;
    }
    // Exact-point fast path (mip handles & single-address removals): O(1) hash.
    if end == start.saturating_add(1) {
        if crate::mips::is_handle(start) {
            if let Some(entries) = named.by_mip.remove(&start) {
                MIP_COUNT.fetch_sub(1, Release);
                retire_named_entries(&mut named.by_record, &mut named.free, &mut named.page_live, entries);
            }
        } else if let Some(entries) = named.by_place.remove(&start) {
            PLACE_COUNT.fetch_sub(1, Release);
            let chunk = start >> PLACE_CHUNK_SHIFT;
            if let std::collections::hash_map::Entry::Occupied(mut o) = named.by_chunk.entry(chunk) {
                let v = o.get_mut();
                if let Some(pos) = v.iter().position(|&p| p == start) {
                    v.swap_remove(pos);
                }
                if v.is_empty() {
                    o.remove();
                }
            }
            retire_named_entries(&mut named.by_record, &mut named.free, &mut named.page_live, entries);
        }
        return;
    }
    if crate::mips::is_handle(start) {
        let keys: Vec<u64> = named.by_mip.keys().copied().filter(|&p| p >= start && p < end).collect();
        for p in keys {
            if let Some(entries) = named.by_mip.remove(&p) {
                MIP_COUNT.fetch_sub(1, Release);
                retire_named_entries(&mut named.by_record, &mut named.free, &mut named.page_live, entries);
            }
        }
        return;
    }
    if named.by_place.is_empty() {
        return;
    }
    let c0 = start >> PLACE_CHUNK_SHIFT;
    let c1 = (end - 1) >> PLACE_CHUNK_SHIFT;
    let mut matched: Vec<u64> = Vec::new();
    let drain_chunk = |by_chunk: &mut Map<Vec<u64>>, c: u64, matched: &mut Vec<u64>| {
        if let std::collections::hash_map::Entry::Occupied(mut o) = by_chunk.entry(c) {
            let v = o.get_mut();
            let mut i = 0;
            while i < v.len() {
                let p = v[i];
                if p >= start && p < end {
                    matched.push(p);
                    v.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            if v.is_empty() {
                o.remove();
            }
        }
    };
    if c1.saturating_sub(c0) <= 64 {
        for c in c0..=c1 {
            drain_chunk(&mut named.by_chunk, c, &mut matched);
        }
    } else {
        let chunks: Vec<u64> = named.by_chunk.keys().copied().filter(|&c| c >= c0 && c <= c1).collect();
        for c in chunks {
            drain_chunk(&mut named.by_chunk, c, &mut matched);
        }
    }
    for place in matched {
        if let Some(entries) = named.by_place.remove(&place) {
            PLACE_COUNT.fetch_sub(1, Release);
            retire_named_entries(&mut named.by_record, &mut named.free, &mut named.page_live, entries);
        }
    }
}

/// What lay in `[start, end)` lies there no more (`crate::texevents`: the
/// registry's entries there removed, a mip handle released;
/// `crate::pieces`: a piece released): the entries of [`PLACED_TABLE`]
/// given out for views that begin there end. Their numbers are given
/// out again at another generation, so a record that still carries one
/// finds it ended and names its view by its words ([`take_placed`]). Takes
/// no lock a making holds: the view an entry holds goes at the next
/// [`sweep`], or when the entry's next view is made.
pub(crate) fn left(start: u64, end: u64) {
    if start >= end {
        return;
    }
    if crate::mips::is_handle(start) {
        if MIP_COUNT.load(Acquire) == 0 {
            return;
        }
    } else if PLACE_COUNT.load(Acquire) == 0 {
        return;
    }
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(named) = named.as_mut() else { return };
    left_one(named, start, end);
}

/// Batched [`left`] for `crate::pieces::finish_released`: acquires `NAMED`
/// once for all released pieces instead of locking per item.
pub(crate) fn left_batch(items: &[(u64, u64, u64)]) {
    if items.is_empty() {
        return;
    }
    if PLACE_COUNT.load(Acquire) == 0 && MIP_COUNT.load(Acquire) == 0 {
        return;
    }
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(named) = named.as_mut() else { return };
    for &(start, end, _) in items {
        left_one(named, start, end);
    }
}

/// The kept views of placed memory, in [`SHARDS`] maps by the record's
/// hash. A record's map is locked while its view is made, so it is made
/// once.
const SHARDS: usize = 64;
type Map<T> = HashMap<u64, T, BuildHasherDefault<KeyHasher>>;
#[repr(align(64))]
struct SharedShard(std::sync::RwLock<Option<Map<Arc<Kept>>>>);
static SHARED: [SharedShard; SHARDS] = [const { SharedShard(std::sync::RwLock::new(None)) }; SHARDS];
/// The views of [`SHARED`] with a range: by the record's words, with the
/// view. A view is put here and taken out with its map locked, where it is
/// put into and taken out of the map (the map's lock first, then this one;
/// [`changed`] takes this one alone). A view taken out is let go once this
/// lock is let go, after it ended out of its map ([`retire`]).
static RANGED_PLACED: std::sync::RwLock<Option<Ranged<u64, Arc<Kept>>>> = std::sync::RwLock::new(None);

/// Takes the view kept under record words `key` out of [`RANGED_PLACED`],
/// for the caller to let go. Called with the record's map locked.
fn unranged(key: u64) -> Option<Arc<Kept>> {
    RANGED_PLACED.write().unwrap_or_else(|e| e.into_inner()).as_mut()?.remove(key)
}

/// The map of [`SHARED`] the record `key` is in.
fn shard(key: u64) -> &'static std::sync::RwLock<Option<Map<Arc<Kept>>>> {
    let mut h = KeyHasher::default();
    h.write_u64(key);
    &SHARED[(h.finish() >> 40) as usize % SHARDS].0
}

/// Diagnostics: where the memory `[start, end)` of a placed buffer view
/// lies, by whose lifetime it has in the title: 0 the transient pool (a
/// page is used again only once the GPU passed the submission that
/// released it), 1 elsewhere in the graphics heap (`heap`, its runs: the
/// frame heaps, dead at the flip that selects their buffer again, and the
/// pools and record regions beside them, which stay), 2 anywhere else
/// (buffer objects' memory, streamed data).
#[cfg(feature = "diagnostics")]
fn memory_class(heap: &[(u64, u64)], (start, end): (u64, u64)) -> usize {
    if crate::regions::in_execute_read(start as usize, (end - start) as usize) {
        0
    } else if within(heap, start, end) {
        1
    } else {
        2
    }
}

/// Whether `[start, end)` lies in one of `runs`.
fn within(runs: &[(u64, u64)], start: u64, end: u64) -> bool {
    runs.iter().any(|&(from, to)| start >= from && end <= to)
}

/// What a record's slot is, found with no lookup: its heap slot, fast-skip
/// & texture flags, and invalidation domain.
#[derive(Clone, Copy)]
pub(crate) struct Quick {
    pub(crate) index: u32,
    /// Flag bits in `28..31` (`TEXTURE`, `LIST_STEADY_TEX`, `FED_HELD_READ`, `OF_NOTHING`).
    pub(crate) flags: u32,
    /// Pre-validated `StageLookupCtx::numbered(index)` from `tls_peek_kept_for_raw`,
    /// or `u32::MAX` when absent.
    pub(crate) pre_n: u32,
    pub(crate) texture: bool,
    /// The slot was carried in the record (else the table answered).
    pub(crate) carried: bool,
    /// Stage invalidation domain bit (`DOMAIN_TABLE`, `DOMAIN_PLACED`, or `DOMAIN_SHARED_FRAMED`).
    pub(crate) domain: u8,
}

impl Quick {
    #[inline(always)]
    fn from_flags(index: u32, flags: u32, carried: bool, domain: u8) -> Self {
        let flags = flags & KEY_FLAGS_MASK;
        Self {
            index,
            flags,
            pre_n: u32::MAX,
            texture: flags & TEXTURE != 0,
            carried,
            domain,
        }
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn has_fast_skip(self) -> bool {
        self.flags & (OF_NOTHING | LIST_STEADY_TEX | FED_HELD_READ) != 0
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn of_nothing(self) -> bool {
        self.flags & OF_NOTHING != 0
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn list_steady_tex(self) -> bool {
        self.flags & LIST_STEADY_TEX != 0
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn fed_held_read(self) -> bool {
        self.flags & FED_HELD_READ != 0
    }
}

/// The slot of the view record `r` names, if a kept view of the table
/// answers for it or it carries the slot of a view of per-frame memory
/// whose set still has it: one load each. (A bind whose list named the
/// slot already names it so; the first use in a list asks [`take`].)
pub(crate) fn quick(r: &Record) -> Option<Quick> {
    match r.generation >> KIND_SHIFT {
        0 => {
            if super::bound::placed_active() {
                let guard = super::bound::guard();
                if guard != super::bound::Guard::Off {
                    super::bound::touch(r.i);
                }
                if guard == super::bound::Guard::On
                    && let Some(c) = carried(r)
                {
                    return Some(Quick::from_flags(c.index, 0, true, DOMAIN_SHARED_FRAMED));
                }
            }
            let guard = TableGuard::enter();
            let key = entry_made(&guard, r.i)?.key.load(Acquire);
            let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
            answers(key, r.generation).then_some(Quick::from_flags(key as u32, flags, false, DOMAIN_TABLE))
        }
        PLACED | MIP => {
            if r.generation >> KIND_SHIFT == PLACED
                && let Some(c) = carried(r)
            {
                return Some(Quick::from_flags(c.index, 0, true, DOMAIN_SHARED_FRAMED));
            }
            let (i, generation) = carried_entry(r)?;
            let guard = TableGuard::enter();
            let key = PLACED_TABLE.made(&guard, i)?.key.load(Acquire);
            let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
            answers(key, generation).then_some(Quick::from_flags(key as u32, flags, false, DOMAIN_PLACED))
        }
        _ => None,
    }
}

/// A slot carried in a record ([`carry`]).
struct Carried {
    index: u32,
    slot: u32,
    serial: u64,
    /// Its view's place in the set (below [`FRAMED_MOST`]).
    position: u32,
}

/// Computes the 32-bit non-linear integrity check word for a record's carried payload
/// using 2 parallel 64-bit multiplies (3 cycles latency on Zen 4, always odd & non-zero).
#[inline(always)]
fn carried_check(i: u32, generation: u32, w0: u32, w1: u32, w2: u32, w3: u32) -> u32 {
    let k0 = u64::from(generation) << 32 | u64::from(i);
    let k1 = u64::from(w0) | (u64::from(w1) << 32);
    let k2 = u64::from(w2) | (u64::from(w3) << 32);
    let a = k0.wrapping_add(k2.rotate_left(19)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let b = k1.wrapping_add(k2).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = a ^ b.rotate_left(31);
    ((x ^ (x >> 32)) as u32) | 1
}

/// The words a record carries for a view of per-frame memory: its staging
/// slot, its set's serial (two words), its place in the set, and a check of
/// them all with the record's own.
#[inline]
fn carried_words(r: &Record, c: &Carried) -> [u32; 5] {
    let w0 = c.slot;
    let w1 = c.serial as u32;
    let w2 = (c.serial >> 32) as u32;
    let w3 = c.position;
    [w0, w1, w2, w3, carried_check(r.i, r.generation, w0, w1, w2, w3)]
}

/// The place a record carries for an entry of [`PLACED_TABLE`] in place of
/// a slot: the words before it are the entry's number and its generation.
/// Above a set's places.
const ENTRY: u32 = 0xFFFF_FE00;

/// The words a record carries for entry `i` of [`PLACED_TABLE`] at
/// `generation`, in the form of [`carried_words`].
#[inline]
fn entry_words(r: &Record, i: u32, generation: u32) -> [u32; 5] {
    [i, generation, 0, ENTRY, carried_check(r.i, r.generation, i, generation, 0, ENTRY)]
}

/// The entry of [`PLACED_TABLE`] record `r` carries and its generation, if
/// it carries one.
#[inline]
fn carried_entry(r: &Record) -> Option<(u32, u32)> {
    let [i, generation, hi, position, check] = r.carried;
    if check == 0 || position != ENTRY || hi != 0 {
        return None;
    }
    (carried_check(r.i, r.generation, i, generation, 0, ENTRY) == check).then_some((i, generation))
}

/// The place a record carries for bytes of the fed heap in place of a
/// slot: the words before it are their length and their address.
const BYTES: u32 = 0xFFFF_FD00;

/// V2 Loop 2B (`LARP_STAGE_TLS_CACHE`, default ON; `0`/`off`/`false` disables):
/// 2048-entry SoA thread-local direct-mapped cache covering BOTH `TABLE`
/// (`kind == 0`) AND `PLACED_TABLE` (`kind == PLACED | MIP`, 72% of kept views!)
/// in `quick_or_take` and `read_staged`.
/// - `tags` (16 KiB) + `indices` (8 KiB) stay L1d-hot for repeat sights (`on_quick`
///   misses never load `e.view`, storing `kept = null` until a first-sight needs it).
/// - Invalidated on any `stage::moved()` change (strictly preceding `retire`) and
///   refreshed every 2 frames (`!1`, strictly `< IDLE_FRAMES = 4`) so `sweep()`
///   never falsely evicts live views.
/// - Lock-free `AtomicU8` gate + `UnsafeCell` leaf access (zero `RefCell` overhead).
#[inline(always)]
fn stage_tls_cache_enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static INIT: OnceLock<bool> = OnceLock::new();
        let on = *INIT.get_or_init(|| {
            let on = !std::env::var("LARP_STAGE_TLS_CACHE")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
            tracing::info!(
                on,
                sets = STAGE_TLS_SETS,
                ways = 2,
                shared_sets = STAGE_TLS_SHARED_SETS,
                "stage: 2-way 4096-entry cacheline-aligned TLS cache for TABLE + PLACED_TABLE + SHARED (LARP_STAGE_TLS_CACHE)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// 2048 sets × 2 ways = 4096 entries (covers the ~4.1k live kept views in-world
/// with 2-way conflict immunity); each `TlsSet` is exactly one 64-byte cache line
/// (`2048 * 64 B = 128 KiB`, fitting easily in Zen 4's 1 MiB private L2).
const STAGE_TLS_SETS: usize = 2048;
/// 256 sets × 2 ways = 512 entries (covers the ~195 live `SHARED` views with >2.5×
/// headroom and 2-way conflict immunity; `256 * 64 B = 16 KiB`).
const STAGE_TLS_SHARED_SETS: usize = 256;
/// Refresh every 2 frames (strictly `< IDLE_FRAMES = 4`) so `sweep()` keeps live views warm.
const STAGE_TLS_FRAME_MASK: u64 = !1;

/// Single 64-byte cache line holding both ways of a 2-way set (tag, packed
/// index + 4 flag bits in `28..31`, domain epoch, `kept` pointer, and 1-bit
/// LRU victim index).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct TlsSet {
    tag: [u64; 2],
    packed: [u32; 2],
    epoch: [u32; 2],
    kept: [*const Kept; 2],
    lru: u8,
}

impl TlsSet {
    const EMPTY: Self = Self {
        tag: [0; 2],
        packed: [0; 2],
        epoch: [0; 2],
        kept: [std::ptr::null(); 2],
        lru: 0,
    };
}

/// Single 64-byte cache line holding both ways of a 2-way `SHARED` set.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct SharedSet {
    tag: [u64; 2],
    epoch: [u32; 2],
    kept: [*const Kept; 2],
    lru: u8,
}

impl SharedSet {
    const EMPTY: Self = Self {
        tag: [0; 2],
        epoch: [0; 2],
        kept: [std::ptr::null(); 2],
        lru: 0,
    };
}

/// Loop-invariant context captured once per `State::stand` / `read_entry` batch
/// so per-entry `quick_lookup_ctx` / `finish_take_ctx_ref` / `read_staged_ctx` avoid
/// reloading global atomics (`placed_active`, `stage_tls_cache_enabled`,
/// `moved_domains`, `frame::current`, and `REGION` `OnceLock` base/slots) on
/// every descriptor entry.
///
/// 16-byte-aligned (`64 B`, matching the x86-64 Win64 stack ABI so callers like
/// `draw::State::bind_inner` avoid dynamic `and rsp, -0x40` stack realignment
/// and dedicated `rbx` frame pointers) with a `NonZeroU64` niche in `frame_now`
/// so `Option<StageLookupCtx>` is also 64 bytes.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct StageLookupCtx {
    pub(crate) moved: [u64; 3],
    frame_now: std::num::NonZeroU64,
    /// Pre-resolved, epoch-synced pointer to this thread's heap-allocated
    /// [`StageTlsCache`] (null when TLS cache is disabled). Valid for the
    /// thread's lifetime (`StageTlsBox` never moves or reallocates it), and
    /// `!Send`/`!Sync` prevents crossing threads.
    tls: *mut StageTlsCache,
    heap_base: u32,
    heap_slots: u32,
    pub(crate) placed_active: bool,
}

const _: () = {
    assert!(std::mem::size_of::<StageLookupCtx>() == 64);
    assert!(std::mem::align_of::<StageLookupCtx>() == 16);
    assert!(std::mem::size_of::<Option<StageLookupCtx>>() == 64);
    assert!(std::mem::align_of::<Option<StageLookupCtx>>() == 16);
};

impl StageLookupCtx {
    #[inline(never)]
    pub(crate) fn capture(moved_val: [u64; 3]) -> Self {
        let frame = crate::frame::current();
        let frame_now = std::num::NonZeroU64::new(frame.wrapping_add(1)).unwrap_or(std::num::NonZeroU64::MIN);
        let (tls, heap_base, heap_slots) = if stage_tls_cache_enabled() {
            let bucket = frame & STAGE_TLS_FRAME_MASK;
            let ptr = STAGE_TLS.with(StageTlsBox::get_mut_ptr);
            // SAFETY: `ptr` points to this thread's heap-allocated `StageTlsCache`; leaf access.
            let cache = unsafe { &mut *ptr };
            cache.sync_epoch(moved_val, bucket);
            if cache.heap_slots == 0
                && let Some(h) = REGION.get()
            {
                cache.heap_base = h.base;
                cache.heap_slots = h.slots;
            }
            (ptr, cache.heap_base, cache.heap_slots)
        } else {
            let (base, slots) = match REGION.get() {
                Some(h) => (h.base, h.slots),
                None => (0, 0),
            };
            (std::ptr::null_mut(), base, slots)
        };
        Self {
            moved: moved_val,
            frame_now,
            tls,
            heap_base,
            heap_slots,
            placed_active: super::bound::placed_active(),
        }
    }

    /// Refreshes a previously captured [`StageLookupCtx`] on the same thread
    /// when any domain of `moved_val` advances, avoiding redundant
    /// `STAGE_TLS`/`REGION`/`placed_active` lookups across stages inside a
    /// single `bind_inner()` call.
    #[inline(always)]
    pub(crate) fn refresh_if_moved(&mut self, moved_val: [u64; 3]) {
        if self.moved != moved_val {
            self.moved = moved_val;
            if !self.tls.is_null() {
                let bucket = (self.frame_now.get() - 1) & STAGE_TLS_FRAME_MASK;
                // SAFETY: `self.tls` belongs to the calling thread (`StageLookupCtx` is `!Send`).
                unsafe { (&mut *self.tls).sync_epoch(moved_val, bucket) };
            }
        }
    }

    /// Fast inline equivalent of [`numbered`] using the pre-captured `REGION`
    /// `(base, slots)` (avoids `~55k/f` `OnceLock` loads inside `State::stand`).
    #[inline(always)]
    pub(crate) fn numbered(&self, index: u32) -> Option<usize> {
        index
            .checked_sub(self.heap_base)
            .filter(|&n| n < self.heap_slots)
            .map(|n| n as usize)
    }

    #[inline(always)]
    fn domain_moved_matches(&self, words: u64) -> bool {
        if StageTlsCache::is_table_key(words) {
            MOVED_TABLE.load(Acquire) == self.moved[0]
        } else {
            MOVED_PLACED.load(Acquire) == self.moved[1]
        }
    }

    /// Read-only `STAGE_TLS` peek for lookahead prefetching of a raw transient
    /// descriptor record's `(numbered_slot, quick, kept_ptr)` without mutating
    /// `lru`. Returns `None` for non-staged/constant/bytes/fast-skip entries so
    /// repeat or zero-work entries never pull cold `Kept` lines into L1D, and
    /// validates the exact kind rules used by [`quick_lookup_ctx`] so callers
    /// can reuse the hit directly without re-probing `StageTlsCache`.
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    pub(crate) fn tls_peek_kept_for_raw(&self, w0: u64, w1: u64, w3_lo: u32) -> Option<(usize, Quick, *const Kept)> {
        if self.tls.is_null() || (w0 as u32) != super::VIEW_TAG {
            return None;
        }
        let i = (w0 >> 32) as u32;
        let generation = w1 as u32;
        let kind = generation >> KIND_SHIFT;
        let is_valid_tls_kind =
            (kind == 0 && !self.placed_active && (w3_lo & KEPT_SLOT_MASK) != KEPT_SLOT)
                || ((kind == PLACED || kind == MIP) && w3_lo == ENTRY);
        if !is_valid_tls_kind {
            return None;
        }
        let words = u64::from(generation) << 32 | u64::from(i);
        // SAFETY: `self.tls` belongs to the calling thread (`StageLookupCtx` is `!Send`);
        // read-only lookup does not mutate `lru` or alias any mutable borrow.
        let (index, flags, kept) = unsafe { (&*self.tls).get_synced_readonly(words) }?;
        if kept.is_null() || (flags & (OF_NOTHING | LIST_STEADY_TEX | FED_HELD_READ)) != 0 {
            return None;
        }
        let domain = if kind == 0 { DOMAIN_TABLE } else { DOMAIN_PLACED };
        let n = self.numbered(index)?;
        let mut quick = Quick::from_flags(index, flags, false, domain);
        // `numbered` bounds `n < self.heap_slots <= u32::MAX`, so `n` never collides with `u32::MAX`.
        quick.pre_n = n as u32;
        Some((n, quick, kept))
    }

    #[inline(always)]
    fn tls_get(&self, words: u64) -> Option<(u32, u32, *const Kept)> {
        if self.tls.is_null() {
            return None;
        }
        // SAFETY: `self.tls` points to this thread's synced `StageTlsCache`; leaf method.
        unsafe { (&mut *self.tls).get_synced(words) }
    }

    #[inline(always)]
    fn tls_put_quick(&self, words: u64, index: u32, flags: u32) {
        if !self.tls.is_null() && self.domain_moved_matches(words) {
            // SAFETY: `self.tls` points to this thread's synced `StageTlsCache`; leaf method.
            unsafe { (&mut *self.tls).put_quick_synced(words, index, flags) };
        }
    }

    /// Populates `STAGE_TLS` with a quick-only entry after an early return in
    /// `draw::State::list_entry`, avoiding double TLS writes + double `MOVED_*`
    /// Acquire loads when first-sight reads fall straight into `finish_take_ctx`.
    #[inline(always)]
    pub(crate) fn cache_quick_hint(&self, hint: &QuickHint) {
        match *hint {
            QuickHint::TableEntry { key, words, .. } | QuickHint::PlacedEntry { key, words, .. } => {
                let index = key as u32;
                let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
                self.tls_put_quick(words, index, flags);
            }
            QuickHint::None | QuickHint::Kept(_) => {}
        }
    }

    #[inline(always)]
    fn tls_put_kept(&self, words: u64, index: u32, flags: u32, kept: *const Kept) {
        if !self.tls.is_null() && self.domain_moved_matches(words) {
            // SAFETY: `self.tls` points to this thread's synced `StageTlsCache`; leaf method.
            unsafe { (&mut *self.tls).put_kept_synced(words, index, flags, kept) };
        }
    }

    /// Flushes a [`DeferredTlsPut`] into `STAGE_TLS` after strictly re-checking
    /// `MOVED_TABLE` / `MOVED_PLACED` (`Acquire`) against `self.moved`.
    #[inline(always)]
    pub(crate) fn commit_deferred_tls(&self, deferred: DeferredTlsPut) {
        if self.tls.is_null() {
            return;
        }
        let domain_clean = if StageTlsCache::is_table_key(deferred.words) {
            MOVED_TABLE.load(Acquire) == self.moved[0]
        } else {
            MOVED_PLACED.load(Acquire) == self.moved[1]
        };
        if domain_clean {
            // SAFETY: `self.tls` belongs to the calling thread (`StageLookupCtx` is `!Send`).
            unsafe {
                (&mut *self.tls).put_kept_synced(
                    deferred.words,
                    deferred.index,
                    deferred.flags,
                    deferred.kept.as_ptr().cast_const(),
                );
            }
        }
    }

    #[inline(always)]
    fn tls_get_shared(&self, key: u64) -> Option<*const Kept> {
        if self.tls.is_null() {
            return None;
        }
        // SAFETY: `self.tls` points to this thread's synced `StageTlsCache`; leaf method.
        unsafe { (&mut *self.tls).get_shared_synced(key) }
    }

    #[inline(always)]
    fn tls_put_shared(&self, key: u64, kept: *const Kept) {
        if !self.tls.is_null() && MOVED_SHARED.load(Acquire) == self.moved[2] {
            // SAFETY: `self.tls` points to this thread's synced `StageTlsCache`; leaf method.
            unsafe { (&mut *self.tls).put_shared_synced(key, kept) };
        }
    }
}

/// Flush thread-local Cycle 8 Stage 0 counters every 4,096 calls (zero per-call atomics).
#[cfg(feature = "diagnostics")]
const TLS_STAT_FLUSH_MASK: u32 = 4096 - 1;

#[cfg(feature = "diagnostics")]
static OPT_PUT_KEPT_WRITTEN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static OPT_KEPT_PREFETCH_HOISTED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static OPT_STAT_LOGS: AtomicU64 = AtomicU64::new(0);

/// Trailing cacheline-isolated TLS accumulators so periodic stat updates never
/// dirty either `sets[idx]` or `StageTlsCache`'s read-mostly header line.
#[cfg(feature = "diagnostics")]
#[repr(C, align(64))]
struct TlsOptStats {
    put_kept_written: u32,
    put_kept_calls: u32,
    kept_prefetch_hoisted: u32,
}

struct StageTlsCache {
    moved: [u64; 3],
    frame_bucket: u64,
    table_epoch: u32,
    placed_epoch: u32,
    shared_epoch: u32,
    heap_base: u32,
    heap_slots: u32,
    sets: [TlsSet; STAGE_TLS_SETS],
    shared: [SharedSet; STAGE_TLS_SHARED_SETS],
    #[cfg(feature = "diagnostics")]
    opt_stats: TlsOptStats,
}

impl StageTlsCache {
    /// Allocates a zero-initialized `StageTlsCache` directly on the heap so the
    /// ~144 KiB table never sits on the thread stack or bloats TLS `.tbss`.
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `StageTlsCache` is plain integers and raw pointers; all-zero
        // is a valid initial representation before setting sentinel `moved`/`frame_bucket`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Self>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            (*ptr).moved = [u64::MAX; 3];
            (*ptr).frame_bucket = u64::MAX;
            (*ptr).table_epoch = 0;
            (*ptr).placed_epoch = 0;
            (*ptr).shared_epoch = 0;
            Box::from_raw(ptr)
        }
    }

    #[inline(always)]
    fn is_table_key(words: u64) -> bool {
        (words >> (32 + KIND_SHIFT)) == 0
    }

    #[inline(always)]
    fn epoch_for(&self, words: u64) -> u32 {
        if Self::is_table_key(words) { self.table_epoch } else { self.placed_epoch }
    }

    #[inline(always)]
    fn way_valid(&self, tag: u64, ep: u32) -> bool {
        tag != 0 && ep == self.epoch_for(tag)
    }

    #[inline(always)]
    fn set_idx(words: u64) -> usize {
        // Mix both `i` (low 32) and `generation` (high 32) so TABLE and PLACED_TABLE spread evenly.
        let h = words.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 53) as usize) & (STAGE_TLS_SETS - 1)
    }

    #[inline(always)]
    fn shared_set_idx(words: u64) -> usize {
        let h = words.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 56) as usize) & (STAGE_TLS_SHARED_SETS - 1)
    }

    #[inline(always)]
    fn sync_epoch(&mut self, m: [u64; 3], bucket: u64) {
        if self.moved != m || self.frame_bucket != bucket {
            self.sync_epoch_slow(m, bucket);
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_epoch_slow(&mut self, m: [u64; 3], bucket: u64) {
        let frame_changed = self.frame_bucket != bucket;
        let table_changed = frame_changed || self.moved[0] != m[0];
        let placed_changed = frame_changed || self.moved[1] != m[1];
        let shared_changed = frame_changed || self.moved[2] != m[2];
        self.moved = m;
        self.frame_bucket = bucket;
        let mut clear_sets = false;
        if table_changed {
            self.table_epoch = self.table_epoch.wrapping_add(1);
            if self.table_epoch == 0 {
                self.table_epoch = 1;
                clear_sets = true;
            }
        }
        if placed_changed {
            self.placed_epoch = self.placed_epoch.wrapping_add(1);
            if self.placed_epoch == 0 {
                self.placed_epoch = 1;
                clear_sets = true;
            }
        }
        if clear_sets {
            self.sets.fill(TlsSet::EMPTY);
        }
        if shared_changed {
            self.shared_epoch = self.shared_epoch.wrapping_add(1);
            if self.shared_epoch == 0 {
                self.shared_epoch = 1;
                self.shared.fill(SharedSet::EMPTY);
            }
        }
    }

    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    #[inline(always)]
    fn get_synced_readonly(&self, words: u64) -> Option<(u32, u32, *const Kept)> {
        if words == 0 {
            return None;
        }
        let ep = self.epoch_for(words);
        let s = &self.sets[Self::set_idx(words)];
        let h0 = (s.tag[0] == words) & (s.epoch[0] == ep);
        let h1 = (s.tag[1] == words) & (s.epoch[1] == ep);
        if h0 | h1 {
            let way = usize::from(h1);
            let p = s.packed[way];
            return Some((p & !KEY_FLAGS_MASK, p & KEY_FLAGS_MASK, s.kept[way]));
        }
        None
    }

    #[inline(always)]
    fn get_synced(&mut self, words: u64) -> Option<(u32, u32, *const Kept)> {
        if words == 0 {
            return None;
        }
        let ep = self.epoch_for(words);
        let s = &mut self.sets[Self::set_idx(words)];
        let h0 = (s.tag[0] == words) & (s.epoch[0] == ep);
        let h1 = (s.tag[1] == words) & (s.epoch[1] == ep);
        if h0 | h1 {
            let way = usize::from(h1);
            s.lru = (way ^ 1) as u8;
            let p = s.packed[way];
            return Some((p & !KEY_FLAGS_MASK, p & KEY_FLAGS_MASK, s.kept[way]));
        }
        None
    }

    #[cfg(test)]
    #[inline(always)]
    fn get(&mut self, m: [u64; 3], bucket: u64, words: u64) -> Option<(u32, u32, *const Kept)> {
        if words == 0 {
            return None;
        }
        self.sync_epoch(m, bucket);
        self.get_synced(words)
    }

    #[inline]
    fn put_quick_synced(&mut self, words: u64, index: u32, flags: u32) {
        if words == 0 {
            return;
        }
        debug_assert_eq!(index & KEY_FLAGS_MASK, 0);
        let ep = self.epoch_for(words);
        let packed = (index & !KEY_FLAGS_MASK) | (flags & KEY_FLAGS_MASK);
        let idx = Self::set_idx(words);
        let (t0, e0, t1, e1, lru) = {
            let s = &self.sets[idx];
            (s.tag[0], s.epoch[0], s.tag[1], s.epoch[1], s.lru)
        };
        if t0 == words && e0 == ep {
            let s = &mut self.sets[idx];
            s.packed[0] = packed;
            s.lru = 1;
            return;
        }
        if t1 == words && e1 == ep {
            let s = &mut self.sets[idx];
            s.packed[1] = packed;
            s.lru = 0;
            return;
        }
        // Prefer an invalid/stale way before evicting the LRU way (respecting domain epochs!).
        let way = if !self.way_valid(t0, e0) {
            0
        } else if !self.way_valid(t1, e1) {
            1
        } else {
            (lru & 1) as usize
        };
        let s = &mut self.sets[idx];
        s.tag[way] = words;
        s.packed[way] = packed;
        s.epoch[way] = ep;
        s.kept[way] = std::ptr::null();
        s.lru = (way ^ 1) as u8;
    }

    #[cfg(test)]
    #[inline(always)]
    fn put_quick(&mut self, m: [u64; 3], bucket: u64, words: u64, index: u32, flags: u32) {
        if words == 0 {
            return;
        }
        self.sync_epoch(m, bucket);
        self.put_quick_synced(words, index, flags);
    }

    #[cfg(feature = "diagnostics")]
    #[inline(always)]
    fn record_put_kept_flush(&mut self) {
        let calls = self.opt_stats.put_kept_calls.wrapping_add(1);
        self.opt_stats.put_kept_calls = calls;
        if calls & TLS_STAT_FLUSH_MASK == 0 {
            self.flush_opt_stats();
        }
    }

    #[cfg(feature = "diagnostics")]
    #[inline(always)]
    fn note_kept_prefetch_hoisted(&mut self) {
        let hoisted = self.opt_stats.kept_prefetch_hoisted.wrapping_add(1);
        self.opt_stats.kept_prefetch_hoisted = hoisted;
        if hoisted & TLS_STAT_FLUSH_MASK == 0 {
            self.flush_opt_stats();
        }
    }

    #[cfg(feature = "diagnostics")]
    #[cold]
    #[inline(never)]
    fn flush_opt_stats(&mut self) {
        let d_written = u64::from(std::mem::take(&mut self.opt_stats.put_kept_written));
        let d_hoisted = u64::from(std::mem::take(&mut self.opt_stats.kept_prefetch_hoisted));
        self.opt_stats.put_kept_calls = 0;
        let written = if d_written != 0 {
            OPT_PUT_KEPT_WRITTEN.fetch_add(d_written, Relaxed) + d_written
        } else {
            OPT_PUT_KEPT_WRITTEN.load(Relaxed)
        };
        let hoisted = if d_hoisted != 0 {
            OPT_KEPT_PREFETCH_HOISTED.fetch_add(d_hoisted, Relaxed) + d_hoisted
        } else {
            OPT_KEPT_PREFETCH_HOISTED.load(Relaxed)
        };
        let flushes = OPT_STAT_LOGS.fetch_add(1, Relaxed) + 1;
        if flushes.is_power_of_two() {
            tracing::info!(
                flushes,
                put_kept_written = written,
                kept_prefetch_hoisted = hoisted,
                "stage: c8 put_kept_synced + kept_prefetch_hoisted stats"
            );
        }
    }

    #[inline(never)]
    fn put_kept_synced(&mut self, words: u64, index: u32, flags: u32, kept: *const Kept) {
        if words == 0 {
            return;
        }
        debug_assert_eq!(index & KEY_FLAGS_MASK, 0);
        let ep = self.epoch_for(words);
        let packed = (index & !KEY_FLAGS_MASK) | (flags & KEY_FLAGS_MASK);
        let idx = Self::set_idx(words);
        let (t0, e0, t1, e1, lru) = {
            let s = &self.sets[idx];
            (s.tag[0], s.epoch[0], s.tag[1], s.epoch[1], s.lru)
        };
        let way = if t0 == words && e0 == ep {
            0
        } else if t1 == words && e1 == ep {
            1
        } else if !self.way_valid(t0, e0) {
            0
        } else if !self.way_valid(t1, e1) {
            1
        } else {
            (lru & 1) as usize
        };
        let s = &mut self.sets[idx];
        s.tag[way] = words;
        s.packed[way] = packed;
        s.epoch[way] = ep;
        s.kept[way] = kept;
        s.lru = (way ^ 1) as u8;
        #[cfg(feature = "diagnostics")]
        {
            self.opt_stats.put_kept_written = self.opt_stats.put_kept_written.wrapping_add(1);
            self.record_put_kept_flush();
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn put_kept(&mut self, m: [u64; 3], bucket: u64, words: u64, index: u32, flags: u32, kept: *const Kept) {
        if words == 0 {
            return;
        }
        self.sync_epoch(m, bucket);
        self.put_kept_synced(words, index, flags, kept);
    }

    #[inline(always)]
    fn get_shared_synced(&mut self, key: u64) -> Option<*const Kept> {
        if key == 0 {
            return None;
        }
        let ep = self.shared_epoch;
        let s = &mut self.shared[Self::shared_set_idx(key)];
        let h0 = (s.tag[0] == key) & (s.epoch[0] == ep);
        let h1 = (s.tag[1] == key) & (s.epoch[1] == ep);
        if h0 | h1 {
            let way = usize::from(h1);
            s.lru = (way ^ 1) as u8;
            return Some(s.kept[way]);
        }
        None
    }

    #[inline(always)]
    fn put_shared_synced(&mut self, key: u64, kept: *const Kept) {
        if key == 0 || kept.is_null() {
            return;
        }
        let ep = self.shared_epoch;
        let s = &mut self.shared[Self::shared_set_idx(key)];
        let way = if s.tag[0] == key && s.epoch[0] == ep {
            0
        } else if s.tag[1] == key && s.epoch[1] == ep {
            1
        } else if s.epoch[0] != ep {
            0
        } else if s.epoch[1] != ep {
            1
        } else {
            (s.lru & 1) as usize
        };
        s.tag[way] = key;
        s.epoch[way] = ep;
        s.kept[way] = kept;
        s.lru = (way ^ 1) as u8;
    }

    #[cfg(test)]
    #[inline(always)]
    fn get_shared(&mut self, m: [u64; 3], bucket: u64, key: u64) -> Option<*const Kept> {
        self.sync_epoch(m, bucket);
        self.get_shared_synced(key)
    }

    #[cfg(test)]
    #[inline(always)]
    fn put_shared(&mut self, m: [u64; 3], bucket: u64, key: u64, kept: *const Kept) {
        self.sync_epoch(m, bucket);
        self.put_shared_synced(key, kept);
    }
}

struct StageTlsBox(std::cell::UnsafeCell<*mut StageTlsCache>);

impl StageTlsBox {
    const fn new() -> Self {
        Self(std::cell::UnsafeCell::new(std::ptr::null_mut()))
    }

    #[cold]
    #[inline(never)]
    fn init(&self) -> *mut StageTlsCache {
        let raw = Box::into_raw(StageTlsCache::new_boxed());
        // SAFETY: thread-local cell, only initialized once per thread.
        unsafe { *self.0.get() = raw };
        raw
    }

    #[inline(always)]
    fn get_mut_ptr(&self) -> *mut StageTlsCache {
        // SAFETY: leaf TLS access; no re-entrant calls occur inside `StageTlsCache` methods.
        let mut ptr = unsafe { *self.0.get() };
        if ptr.is_null() {
            ptr = self.init();
        }
        ptr
    }
}

// Intentionally no `Drop` impl: without a TLS destructor, Rust's `const`
// `thread_local!` compiles to a direct `%gs:` read with zero destructor
// registration/state-machine overhead in `StageLookupCtx::capture`. The fixed
// pool of worker threads lives until process exit.
thread_local! {
    static STAGE_TLS: StageTlsBox = const { StageTlsBox::new() };
}

/// Fast inline forwarder for `descriptor::bound::placed_active()` so
/// `draw.rs` `BYTES` paths can query the 1-byte relaxed flag without eagerly
/// initializing a full [`StageLookupCtx`].
#[inline(always)]
pub(crate) fn placed_active() -> bool {
    super::bound::placed_active()
}

/// Lock-free check for V2 Loop 2C (`LARP_COPY_RUN_FAST`): returns `true` when
/// `TABLE[i]` currently has a live staged entry answering `generation`, proving
/// `(i, generation)` has not been forgotten (`forgot()` clears `e.key`).
#[inline]
pub(super) fn table_entry_live(i: u32, generation: u32) -> bool {
    let guard = TableGuard::enter();
    entry_made(&guard, i).is_some_and(|e| answers(e.key.load(Acquire), generation))
}

/// Phase 12B / 16-I: embedded staged slot in the unused 20-byte `carried` area of a
/// 32-byte title CPU descriptor (`kind == 0`, e.g. texture SRV/UAV) when the
/// view is already staged in `TABLE` at `record()` time. Low 4 bits hold
/// `flags >> 28` (`TEXTURE`, `LIST_STEADY_TEX`, `FED_HELD_READ`, `OF_NOTHING`).
/// Validated per-slot via `heap.slot_gen[slot]` so churn in other slots or
/// domains NEVER invalidates it.
const KEPT_SLOT: u32 = 0xFFFF_FC00;
const KEPT_SLOT_MASK: u32 = !0xFu32;

/// Embeds the already-staged host slot for `TABLE[i]` (`generation`) into the
/// 32-byte title CPU descriptor's `carried` words if it currently answers, else `[0; 5]`.
#[inline]
pub(crate) fn carry_kept_view(i: u32, generation: u32) -> [u32; 5] {
    if generation >> KIND_SHIFT != 0 || super::bound::placed_active() {
        return [0; 5];
    }
    let Some(heap) = heap() else {
        return [0; 5];
    };
    let guard = TableGuard::enter();
    let Some(e) = entry_made(&guard, i) else {
        return [0; 5];
    };
    let key = e.key.load(Acquire);
    if !answers(key, generation) {
        return [0; 5];
    }
    let index = key as u32;
    let Some(slot) = index.checked_sub(heap.base).filter(|&s| s < heap.slots) else {
        return [0; 5];
    };
    let slot_gen_val = heap.slot_gen[slot as usize].load(Acquire);
    if slot_gen_val == 0 {
        return [0; 5];
    }
    // Re-check `key` after reading `slot_gen` so a concurrent invalidation that
    // cleared `e.key` and bumped `slot_gen` cannot pair the new `slot_gen` with the old `key`.
    if e.key.load(Acquire) != key {
        return [0; 5];
    }
    let flags_nibble = ((key >> 32) as u32 & KEY_FLAGS_MASK) >> 28;
    let pos = KEPT_SLOT | flags_nibble;
    [index, slot_gen_val, slot, pos, carried_check(i, generation, index, slot_gen_val, slot, pos)]
}

#[inline]
fn carried_kept_ctx(r: &Record) -> Option<Quick> {
    let [index, slot_gen_val, slot, pos, check] = r.carried;
    if check == 0 || (pos & KEPT_SLOT_MASK) != KEPT_SLOT || slot_gen_val == 0 {
        return None;
    }
    if carried_check(r.i, r.generation, index, slot_gen_val, slot, pos) != check {
        return None;
    }
    let heap = heap()?;
    if heap.slot_gen.get(slot as usize)?.load(Acquire) != slot_gen_val {
        return None;
    }
    let flags = (pos & 0xF) << 28;
    Some(Quick::from_flags(index, flags, true, DOMAIN_TABLE))
}

/// Whether `carried` carries a fed-heap byte range (`BYTES`).
#[inline]
pub(crate) fn is_carried_bytes(carried: &[u32; 5]) -> bool {
    carried[3] == BYTES && carried[4] != 0
}

/// Fast check directly on raw 32-byte record words (`[u64; 4]`) before calling
/// `parse_raw_record` (`raw[3] as u32 == carried[3]`, `raw[3] >> 32 == carried[4]`).
#[inline(always)]
pub(crate) fn is_carried_bytes_raw(raw: &[u64; 4]) -> bool {
    raw[3] as u32 == BYTES && (raw[3] >> 32) != 0
}

/// The words a record carries for a view of the `len` bytes at `at` of the
/// fed heap (`super::host::fed_bytes`), in the form of [`carried_words`].
#[inline]
fn bytes_words(r: &Record, at: u64, len: u32) -> [u32; 5] {
    let lo = at as u32;
    let hi = (at >> 32) as u32;
    [len, lo, hi, BYTES, carried_check(r.i, r.generation, len, lo, hi, BYTES)]
}

/// The bytes of the fed heap record `r` carries, their address and length,
/// if it carries any: a list names them by their place in the heap view
/// (`crate::draw`, `larp_shader::emit::BYTES_IN_HEAP`).
#[inline]
pub(crate) fn carried_bytes_with_placed(r: &Record, placed_active: bool) -> Option<(u64, u32)> {
    let [len, lo, hi, position, check] = r.carried;
    if check == 0 || position != BYTES {
        return None;
    }
    if carried_check(r.i, r.generation, len, lo, hi, BYTES) != check {
        return None;
    }
    let at = u64::from(lo) | u64::from(hi) << 32;
    if r.generation >> KIND_SHIFT == 0 && placed_active {
        super::bound::touch(r.i);
    }
    Some((at, len))
}

#[inline]
#[allow(dead_code)]
pub(crate) fn carried_bytes(r: &Record) -> Option<(u64, u32)> {
    carried_bytes_with_placed(r, super::bound::placed_active())
}

/// The slot record `r` carries, if it carries one whose set has it still.
#[inline]
fn carried(r: &Record) -> Option<Carried> {
    let [slot, lo, hi, position, check] = r.carried;
    if check == 0 || position == ENTRY || position == BYTES || (position & KEPT_SLOT_MASK) == KEPT_SLOT {
        return None;
    }
    let serial = u64::from(lo) | u64::from(hi) << 32;
    if serial == 0 || carried_check(r.i, r.generation, slot, lo, hi, position) != check {
        return None;
    }
    let heap = heap()?;
    let index = heap.base.checked_add(slot)?;
    (heap.owner.get(slot as usize)?.load(Acquire) == serial).then_some(Carried {
        index,
        slot,
        serial,
        position,
    })
}

/// Diagnostics: whether heap slot `index` is a slot of the sets' whose set
/// ended and which still waits with its view (its owner cleared by
/// [`FrameSet`]'s drop, its view not yet let go by [`Ended`]'s): it waits
/// until no list live at the end is live ([`retire`]), so a list live
/// since before reads the same view at it.
#[cfg(feature = "diagnostics")]
pub(crate) fn of_ended_set(index: u32) -> bool {
    let Some(heap) = heap() else { return false };
    let Some(slot) = index.checked_sub(heap.base).map(|s| s as usize).filter(|&s| s < heap.owner.len()) else {
        return false;
    };
    heap.owner[slot].load(Acquire) == 0 && !heap.framed[slot].load(Acquire).is_null()
}

/// Where a staged slot was found.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Found {
    /// The kept views of table entries.
    Table,
    /// The record carried it.
    Carried,
    /// The binding thread's own views of per-frame memory, or the kept
    /// views of placed memory.
    Fallback,
}

/// A staged view's slot as a live list takes it ([`take`], [`find`]), and
/// what the view is. It is used within the bind that took it.
/// Aligned to 32 bytes so `Got::Staged(Taken)` fills `0x20..0x40` cleanly inside
/// `#[repr(C, u8)] enum Got` (eliminating the `+0x1b` / `+5 mod 32` tail slice
/// that caused 64B cache-line-split `vmovups`/`vmovdqu` loads in Cycle 7).
#[repr(align(32))]
pub(crate) struct Taken {
    shows: Shows,
    /// Where it was found ([`Found`]); whether it was made now.
    pub(crate) found: Found,
    pub(crate) made: bool,
    /// Stage invalidation domain bit (`DOMAIN_TABLE`, `DOMAIN_PLACED`, or `DOMAIN_SHARED_FRAMED`).
    pub(crate) domain: u8,
}

/// What a taken slot shows: a kept view or a view of per-frame memory by
/// where it lies, with no reference count taken. What a live list took is
/// let go only after the list ends ([`Live`]).
enum Shows {
    Kept(*const Kept),
    Framed(*const Framed),
}

/// The view at `p`, which a live list took ([`Shows`]).
#[inline(always)]
fn live_ref<'a, T>(p: *const T) -> &'a T {
    // SAFETY: what a live list found is let go only after the list ends
    // (the module notes, "The order of lists"), and a [`Taken`] is used
    // within the bind that took it, while its list is live.
    unsafe { &*p }
}

/// Fused classification of a [`Taken`] view returned by [`Taken::resolve`]:
/// inspects `Shows` ONCE without repeating `answer()` + `is_texture()` + `texture()` + `view()`.
pub(crate) enum StagedResolved<'a> {
    Buffer {
        view: &'a View,
        answer: Answer<'a>,
    },
    Texture {
        view: &'a View,
        texture: Option<&'a super::host::TextureUse>,
    },
    Other {
        view: &'a View,
    },
}

/// Compact hot-path classification of a [`Taken`] view for non-diagnostics
/// `draw::readable_staged`: touches only CL0 for buffers and CL0–CL1 for plain
/// sampled `View::Shader` textures (skipping cold `range`, `view`, and `placed`).
#[cfg(not(feature = "diagnostics"))]
pub(crate) enum StagedFast<'a> {
    Buffer {
        shadow: &'a Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    ShaderTexture {
        resource: usize,
        copy: &'a Arc<crate::resource::HostTexture>,
        placed: bool,
        no_write_or_rest: bool,
    },
    Texture {
        view: &'a View,
        texture: Option<&'a super::host::TextureUse>,
    },
    Other {
        view: &'a View,
    },
}

/// Zero-overhead `TwinPlan`-backed slot-remap registry (`NS3-9.2`).
/// Lives outside `Kept` so CL0/CL1 layout and cache footprint remain untouched
/// when no logical twins are active (single predicted-not-taken branch).
/// Enforces `MANY=16` / `ROOM=128 MiB` / `WIDE=16 MiB`, `RAYS`-exclusive depth
/// plane0-only, `late=true` restricted to `1x1x1x1` mip1, and strict off-lock
/// payload drop (`PublishedTwin::drop` NEVER drops a `Twin` under the write lock).
static TWIN_REMAP_ACTIVE: AtomicBool = AtomicBool::new(false);
static TWIN_REGISTRY: std::sync::LazyLock<std::sync::RwLock<TwinRegistry>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(TwinRegistry::new()));

struct SlotTwinPayload(Box<dyn std::any::Any + Send + Sync>);

struct SlotTwinMeta {
    generation: u64,
    twin_heap_slot: u32,
    src_slots: Vec<u32>,
    payload: Option<SlotTwinPayload>,
}

struct RetiredSlotTwin {
    retired_at_fence: u64,
    payload: Option<SlotTwinPayload>,
}

struct TwinRegistry {
    plan: larp_rendergraph::overlap::TwinPlan,
    slot_map: HashMap<u32, u32>,
    by_tex: HashMap<u64, SlotTwinMeta>,
    retired_payloads: Vec<RetiredSlotTwin>,
}

impl TwinRegistry {
    fn new() -> Self {
        Self {
            plan: larp_rendergraph::overlap::TwinPlan::new(),
            slot_map: HashMap::new(),
            by_tex: HashMap::new(),
            retired_payloads: Vec::new(),
        }
    }

    #[inline]
    fn sync_active_flag(&self) {
        TWIN_REMAP_ACTIVE.store(!self.slot_map.is_empty(), Release);
    }

    fn insert_slot_capped(&mut self, src_slot: u32, twin_slot: u32) -> bool {
        if !self.slot_map.values().any(|&dst| dst == twin_slot) {
            let mut distinct = [0u32; larp_rendergraph::overlap::TWIN_MAX_COUNT];
            let mut count = 0usize;
            for (&k, &dst) in &self.slot_map {
                if k == src_slot {
                    continue;
                }
                if !distinct[..count].contains(&dst) {
                    if count >= larp_rendergraph::overlap::TWIN_MAX_COUNT {
                        return false;
                    }
                    distinct[count] = dst;
                    count += 1;
                }
            }
            if count >= larp_rendergraph::overlap::TWIN_MAX_COUNT {
                return false;
            }
        }
        self.slot_map.insert(src_slot, twin_slot);
        true
    }

    fn remove_meta_locked(&mut self, tex_id: u64, expected_gen: Option<u64>) -> Option<SlotTwinPayload> {
        if let Some(want_gen) = expected_gen
            && !self.by_tex.get(&tex_id).is_some_and(|m| m.generation == want_gen)
        {
            return None;
        }
        let meta = self.by_tex.remove(&tex_id)?;
        for s in meta.src_slots {
            if self.slot_map.get(&s).copied() == Some(meta.twin_heap_slot) {
                self.slot_map.remove(&s);
            }
        }
        self.sync_active_flag();
        meta.payload
    }
}

/// RAII handle owning a published `TwinPlan` descriptor-slot registration.
/// Dropping `PublishedTwin` unpublishes its slot remaps and retires the `TwinPlan`
/// entry under `TWIN_REGISTRY.write()`, releases the write lock, and ONLY THEN
/// drops any attached `Twin` payload strictly off-lock.
pub(crate) struct PublishedTwin {
    tex_id: u64,
    generation: u64,
}

impl Drop for PublishedTwin {
    fn drop(&mut self) {
        let dropped_payload = {
            let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
            let payload = reg.remove_meta_locked(self.tex_id, Some(self.generation));
            if payload.is_some() {
                let _ = reg.plan.retire_after_fence(self.tex_id, 0);
                let _ = reg.plan.drain_completed(0);
            }
            payload
        };
        drop(dropped_payload);
    }
}

/// Registers a `TwinPlan`-validated descriptor remap (`src_slots -> twin_heap_slot`)
/// carrying an arbitrary `Send + Sync` payload (e.g. `ID3D12Resource`).
/// Enforces `MANY=16`, `ROOM=128 MiB`, `WIDE=16 MiB`, `RAYS`-exclusive depth
/// plane0-only, and `late=true` `1x1x1x1` mip1. Never drops a rejected or unused
/// payload while holding the registry write lock.
pub(crate) fn register_twin_remap_with_payload<T: std::any::Any + Send + Sync + 'static>(
    spec: larp_rendergraph::overlap::TwinSpec,
    src_slots: &[u32],
    twin_heap_slot: u32,
    payload: T,
) -> Result<(larp_rendergraph::overlap::TwinEntry, PublishedTwin), larp_rendergraph::overlap::TwinRejectReason> {
    let boxed = SlotTwinPayload(Box::new(payload));
    let outcome = {
        let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
        match reg.plan.register(spec) {
            Ok(entry) => {
                let unused_payload = if let Some(meta) = reg.by_tex.get_mut(&spec.tex_id) {
                    meta.generation = entry.generation;
                    meta.twin_heap_slot = twin_heap_slot;
                    for &s in src_slots {
                        if !meta.src_slots.contains(&s) {
                            meta.src_slots.push(s);
                        }
                    }
                    // Keep the existing live GPU payload intact when attaching a second reader.
                    if meta.payload.is_some() {
                        Some(boxed)
                    } else {
                        meta.payload = Some(boxed);
                        None
                    }
                } else {
                    reg.by_tex.insert(
                        spec.tex_id,
                        SlotTwinMeta {
                            generation: entry.generation,
                            twin_heap_slot,
                            src_slots: src_slots.to_vec(),
                            payload: Some(boxed),
                        },
                    );
                    None
                };
                for &s in src_slots {
                    let _ = reg.insert_slot_capped(s, twin_heap_slot);
                }
                reg.sync_active_flag();
                Ok((entry, unused_payload))
            }
            Err(reason) => Err((reason, boxed)),
        }
    };
    match outcome {
        Ok((entry, unused_payload)) => {
            drop(unused_payload);
            Ok((
                entry,
                PublishedTwin {
                    tex_id: spec.tex_id,
                    generation: entry.generation,
                },
            ))
        }
        Err((reason, rejected_payload)) => {
            drop(rejected_payload);
            Err(reason)
        }
    }
}

/// Immediately unpublishes `tex_id`'s slot remaps and parks its payload until
/// `drain_retired_twin_remaps(completed_fence)` reaches `retired_at_fence` (dropping
/// strictly off-lock).
pub(crate) fn retire_twin_remap_after_fence(
    tex_id: u64,
    retired_at_fence: u64,
) -> Option<larp_rendergraph::overlap::RetiredTwin> {
    let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    let payload = reg.remove_meta_locked(tex_id, None);
    let retired = reg.plan.retire_after_fence(tex_id, retired_at_fence);
    if payload.is_some() {
        reg.retired_payloads.push(RetiredSlotTwin {
            retired_at_fence,
            payload,
        });
    }
    reg.sync_active_flag();
    retired
}

/// Unpublishes all active twin slot remaps and parks every payload behind
/// `retired_at_fence` without dropping any payload under the write lock.
pub(crate) fn retire_all_twin_remaps_after_fence(retired_at_fence: u64) -> usize {
    let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.slot_map.clear();
    let metas: Vec<SlotTwinMeta> = reg.by_tex.drain().map(|(_, m)| m).collect();
    for meta in metas {
        if meta.payload.is_some() {
            reg.retired_payloads.push(RetiredSlotTwin {
                retired_at_fence,
                payload: meta.payload,
            });
        }
    }
    reg.plan.clear_blacklist();
    let count = reg.plan.retire_all_after_fence(retired_at_fence);
    reg.sync_active_flag();
    count
}

/// Extracts and drops all retired twin payloads whose fence has completed
/// (`retired_at_fence <= completed_fence`) strictly outside the registry write lock.
pub(crate) fn drain_retired_twin_remaps(completed_fence: u64) -> usize {
    let ready_payloads = {
        let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
        let _ = reg.plan.drain_completed(completed_fence);
        let mut ready = Vec::new();
        let mut i = 0usize;
        while i < reg.retired_payloads.len() {
            if reg.retired_payloads[i].retired_at_fence <= completed_fence {
                if let Some(p) = reg.retired_payloads.swap_remove(i).payload {
                    ready.push(p);
                }
            } else {
                i += 1;
            }
        }
        ready
    };
    let count = ready_payloads.len();
    drop(ready_payloads);
    count
}

/// Extracts and drops all retired twin payloads after a full GPU idle drain,
/// strictly outside the registry write lock.
pub(crate) fn drain_all_retired_twin_remaps_after_idle() -> usize {
    let ready_payloads = {
        let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
        let _ = reg.plan.drain_completed(u64::MAX);
        reg.retired_payloads
            .drain(..)
            .filter_map(|r| r.payload)
            .collect::<Vec<_>>()
    };
    let count = ready_payloads.len();
    drop(ready_payloads);
    count
}

/// Registers or updates a batch of logical `TwinPlan` heap-slot remaps under one
/// write lock (capped at `TWIN_MAX_COUNT = 16` distinct target twin slots).
pub(crate) fn apply_twin_slot_remaps(pairs: &[(u32, u32)]) {
    if pairs.is_empty() {
        return;
    }
    let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    for &(src_slot, twin_slot) in pairs {
        let _ = reg.insert_slot_capped(src_slot, twin_slot);
    }
    reg.sync_active_flag();
}

/// Registers or updates a logical `TwinPlan` heap-slot remap (`src_slot -> twin_slot`),
/// capped at `TWIN_MAX_COUNT = 16` distinct target twin slots.
#[cfg(test)]
pub(crate) fn set_twin_slot_remap(src_slot: u32, twin_slot: u32) {
    apply_twin_slot_remaps(&[(src_slot, twin_slot)]);
}

/// Removes any logical `TwinPlan` remap targeting `twin_slot`, restoring the live slot
/// without retiring live `PublishedTwin` GPU resources.
pub(crate) fn clear_twin_slot_remaps_matching(twin_slot: u32) {
    if !TWIN_REMAP_ACTIVE.load(Acquire) {
        return;
    }
    let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.slot_map.retain(|_, &mut dst| dst != twin_slot);
    reg.sync_active_flag();
}

/// Clears all active logical `TwinPlan` slot remaps (camera cut / teardown) without
/// prematurely dropping live `PublishedTwin` GPU resources.
pub(crate) fn clear_all_twin_slot_remaps() {
    if !TWIN_REMAP_ACTIVE.load(Acquire) {
        return;
    }
    let mut reg = TWIN_REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    reg.slot_map.clear();
    reg.sync_active_flag();
}

#[inline(always)]
pub(crate) fn remap_twin_slot(index: u32) -> u32 {
    if !TWIN_REMAP_ACTIVE.load(Relaxed) {
        return index;
    }
    remap_twin_slot_slow(index)
}

#[cold]
#[inline(never)]
fn remap_twin_slot_slow(index: u32) -> u32 {
    TWIN_REGISTRY
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .slot_map
        .get(&index)
        .copied()
        .unwrap_or(index)
}

impl Taken {
    fn kept(kept: &Arc<Kept>, found: Found, made: bool, domain: u8) -> Self {
        Taken { shows: Shows::Kept(Arc::as_ptr(kept)), found, made, domain }
    }

    fn framed(framed: *const Framed, found: Found, made: bool) -> Self {
        Taken { shows: Shows::Framed(framed), found, made, domain: DOMAIN_SHARED_FRAMED }
    }

    /// Single-branch fused resolution for `draw::readable`: replaces separate
    /// `answer()`, `is_texture()`, `texture()`, and `view()` calls (and removes
    /// `Option::zip` overhead). Checks `k.texture` BEFORE `k.is_texture` so
    /// `View::Unordered` texture UAVs (`is_texture == false`, `texture == Some`)
    /// resolve to `StagedResolved::Texture` instead of falling back to `Other`.
    #[inline(always)]
    pub(crate) fn resolve(&self) -> StagedResolved<'_> {
        match &self.shows {
            Shows::Kept(k) => {
                let k: &Kept = live_ref(*k);
                if let (KeptFast::Buffer { shadow, address, len }, Some(range)) = (&k.fast, k.range) {
                    return StagedResolved::Buffer {
                        view: &k.view,
                        answer: ((shadow, *address, *len), k.stamp, range),
                    };
                }
                if k.has_texture
                    && let Some(tex) = k.texture.as_ref()
                {
                    return StagedResolved::Texture {
                        view: &k.view,
                        texture: Some(tex),
                    };
                }
                if k.is_texture {
                    return StagedResolved::Texture {
                        view: &k.view,
                        texture: None,
                    };
                }
                StagedResolved::Other { view: &k.view }
            }
            Shows::Framed(f) => {
                let f: &Framed = live_ref(*f);
                if let Some((copy, at, len)) = &f.resolved {
                    StagedResolved::Buffer {
                        view: &f.view,
                        answer: ((copy, *at, *len), f.stamp, f.range),
                    }
                } else {
                    StagedResolved::Other { view: &f.view }
                }
            }
        }
    }

    /// Fast non-diagnostics resolution for `draw::readable_staged`: avoids loading
    /// cold `k.range` on buffers and avoids loading cold `k.view` / `kept.placed`
    /// on non-aliased, non-cast sampled `View::Shader` textures.
    #[cfg(not(feature = "diagnostics"))]
    #[inline(always)]
    pub(crate) fn resolve_fast(&self, is_srv: bool) -> StagedFast<'_> {
        match &self.shows {
            Shows::Kept(k) => {
                let k: &Kept = live_ref(*k);
                match &k.fast {
                    KeptFast::Buffer { shadow, address, len } => {
                        return StagedFast::Buffer { shadow, address: *address, len: *len };
                    }
                    KeptFast::ShaderTexture { copy, resource, placed, no_write_or_rest } if is_srv => {
                        return StagedFast::ShaderTexture {
                            resource: *resource,
                            copy,
                            placed: *placed,
                            no_write_or_rest: *no_write_or_rest,
                        };
                    }
                    _ => {}
                }
                if k.has_texture
                    && let Some(tex) = k.texture.as_ref()
                {
                    return StagedFast::Texture { view: &k.view, texture: Some(tex) };
                }
                if k.is_texture {
                    return StagedFast::Texture { view: &k.view, texture: None };
                }
                StagedFast::Other { view: &k.view }
            }
            Shows::Framed(f) => {
                let f: &Framed = live_ref(*f);
                if let Some((shadow, address, len)) = &f.resolved {
                    StagedFast::Buffer { shadow, address: *address, len: *len }
                } else {
                    StagedFast::Other { view: &f.view }
                }
            }
        }
    }

    /// Prefetches the underlying `Shadow` or `HostTexture` CL0 pointer carried by
    /// `KeptFast` (or CL1 `Kept::texture` for non-fast placed/aliased textures) so
    /// `draw::readable_staged` overlaps its L3/DRAM fetch with `Seen` checks and call setup.
    #[cfg(not(feature = "diagnostics"))]
    #[inline(always)]
    pub(crate) fn prefetch_target(&self) {
        if let Shows::Kept(k) = self.shows {
            prefetch_kept_target(live_ref(k));
        }
    }

    /// The slot's index in the shader-visible view heap, which a list
    /// names.
    #[inline(always)]
    pub(crate) fn index(&self) -> u32 {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).index,
            Shows::Framed(f) => live_ref(*f).index,
        }
    }

    /// Logical heap-slot index after applying any active `TwinPlan` remap (`NS3-9.2`).
    /// Keeps [`Self::index`] invariant for raw cache `debug_assert_eq!` checks while
    /// adding zero cache misses on `Kept` CL0/CL1 when `TwinPlan` is empty.
    #[inline(always)]
    pub(crate) fn logical_index(&self) -> u32 {
        remap_twin_slot(self.index())
    }

    #[inline(always)]
    pub(crate) fn view(&self) -> &View {
        match &self.shows {
            Shows::Kept(k) => &live_ref(*k).view,
            Shows::Framed(f) => &live_ref(*f).view,
        }
    }

    /// Its resolved copy, if it has one.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn answer(&self) -> Option<Answer<'_>> {
        fn r((copy, at, len): &Resolved) -> (&Arc<crate::shadow::Shadow>, u64, u64) {
            (copy, *at, *len)
        }
        match &self.shows {
            Shows::Kept(k) => {
                let k: &Kept = live_ref(*k);
                match (&k.fast, k.range) {
                    (KeptFast::Buffer { shadow, address, len }, Some(range)) => {
                        Some(((shadow, *address, *len), k.stamp, range))
                    }
                    _ => None,
                }
            }
            Shows::Framed(f) => {
                let f: &Framed = live_ref(*f);
                f.resolved.as_ref().map(|c| (r(c), f.stamp, f.range))
            }
        }
    }

    /// Of a texture view, what a use of it finds it to be, if its making
    /// kept that ([`Kept::texture`]).
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn texture(&self) -> Option<&super::host::TextureUse> {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).texture.as_ref(),
            Shows::Framed(_) => None,
        }
    }

    /// Cached `is_texture_view(self.view())` computed once when the `Kept` view
    /// was created (`Framed` views are strictly per-frame buffers).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn is_texture(&self) -> bool {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).is_texture,
            Shows::Framed(_) => false,
        }
    }

    /// Whether this view is any texture view (including `View::Unordered`
    /// texture UAVs where `k.is_texture` is false but `k.texture` is `Some`).
    #[inline(always)]
    pub(crate) fn has_texture(&self) -> bool {
        match &self.shows {
            Shows::Kept(k) => {
                let k = live_ref(*k);
                k.is_texture || k.has_texture
            }
            Shows::Framed(_) => false,
        }
    }

    /// Diagnostics: what the making of the view noted
    /// (`crate::nullviews::last`; 0: nothing).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn why(&self) -> u8 {
        match &self.shows {
            Shows::Kept(k) => live_ref(*k).staged.why,
            Shows::Framed(f) => live_ref(*f).why,
        }
    }
}

/// What a record's entry of a table's list is.
/// `#[repr(C, u8)]` places the tag at `0x00` and the 32B-aligned payload union
/// (`Taken` or `View`) at `0x20`, keeping size at 160 B with every boundary on
/// a 32-byte alignment (no `+5 mod 32` unaligned loads across 64B cache lines).
#[repr(C, u8)]
pub(crate) enum Got {
    /// A staged view.
    Staged(Taken),
    /// A view to make at a single slot of the list's (no staging slot).
    Direct(View),
    /// A view the host refused: a null view of its kind at a single slot.
    Refused(View),
    /// No view: the null slot.
    Gone,
    /// A view the list makes itself: a constant buffer view (its memory is
    /// the draw's own), or a sampler.
    Other(View),
}

/// The entry of a table's list for record `r` (no constant buffer view:
/// those are the draw's): its staged view, found or made now, for the list
/// `live`, which is live ([`Live::begin`]): what it gives stands until that
/// list ends. Nothing is taken for the list: no lock of what is found, no
/// reference count.
pub(crate) fn take(r: &Record, live: &Live) -> Got {
    debug_assert!(live.serial() != 0, "a staged view taken for a list not live");
    match r.generation >> KIND_SHIFT {
        0 => {
            if super::bound::placed_active() {
                use super::bound::{C, Guard, add, guard};
                let g = guard();
                if g != Guard::Off {
                    super::bound::touch(r.i);
                    if let Some(c) = carried(r)
                        && let Some(taken) = take_carried(&c)
                    {
                        if g == Guard::On {
                            add(C::GuardServed);
                            return Got::Staged(taken);
                        }
                        add(C::GuardChecked);
                        if view_at(r.i, r.generation).as_ref() != Some(taken.view()) {
                            add(C::GuardDiffer);
                        }
                    }
                    if g == Guard::Verify {
                        let (marked, in_grave) = super::bound::marked(r.i);
                        if marked == r.generation {
                            if in_grave {
                                add(C::BoundWouldRecover);
                            } else {
                                add(C::BoundUsed);
                            }
                        }
                    }
                }
                let got = take_kept(r.i, r.generation);
                if g == Guard::On && matches!(got, Got::Gone) && super::bound::marked(r.i).0 != 0 {
                    add(C::BoundUsed);
                }
                return got;
            }
            take_kept(r.i, r.generation)
        }
        PLACED => {
            if let Some(c) = carried(r)
                && let Some(taken) = take_carried(&c)
            {
                return Got::Staged(taken);
            }
            let got = take_entry(r, true);
            if matches!(got, Got::Gone) && super::is_ring_named(r.i, r.generation) {
                super::setnames::note_expired();
            }
            got
        }
        MIP => take_entry(r, true),
        _ => Got::Gone,
    }
}

/// (`LARP_VIEW_SHAPES`) Whether `view`, a placed buffer view, lies in the
/// title's graphics heap (per-frame memory).
pub(super) fn per_frame(view: &View) -> bool {
    let Some((start, end)) = range(view) else { return false };
    with_mine(|m| {
        m.refresh_heap();
        within(&m.heap, start, end)
    })
}

/// Result of a fused [`read_staged`] lookup for `draw::State::read_entry`.
pub(crate) enum ReadStaged<R> {
    /// Entry matched `word` and `is_ready` confirmed nothing is owed; carries `(result, texture)`.
    Ready(R, bool),
    /// Entry matched `word` and needs `readable()` on the resolved `Taken` view.
    Found(Taken),
    /// Entry did not match `word` or had no staged view; caller falls back to `view_from_record`.
    Miss,
}

/// Fused `quick` + `find` for `draw::State::read_entry` using a pre-captured
/// [`StageLookupCtx`]: computes `carried_check` and indexes `TABLE`/`PLACED_TABLE`
/// ONCE without reloading global atomics per entry.
#[inline]
pub(crate) fn read_staged_ctx<R>(
    r: &Record,
    word: u32,
    live: &Live,
    ctx: &StageLookupCtx,
    is_ready: impl FnOnce(bool) -> Option<R>,
) -> ReadStaged<R> {
    debug_assert!(live.serial() != 0, "a staged view read for a list not live");
    match r.generation >> KIND_SHIFT {
        0 => {
            if ctx.placed_active {
                if let Some(q) = quick(r)
                    && q.index == word
                {
                    if let Some(ready) = is_ready(q.texture) {
                        return ReadStaged::Ready(ready, q.texture);
                    }
                    if let Some(taken) = find(r, live)
                        && taken.index() == word
                    {
                        return ReadStaged::Found(taken);
                    }
                }
                return ReadStaged::Miss;
            }
            if let Some(q) = carried_kept_ctx(r) {
                if q.index != word {
                    return ReadStaged::Miss;
                }
                if let Some(ready) = is_ready(q.texture) {
                    return ReadStaged::Ready(ready, q.texture);
                }
                let guard = TableGuard::enter();
                if let Some(e) = entry_made(&guard, r.i) {
                    let key = e.key.load(Acquire);
                    if answers(key, r.generation)
                        && key as u32 == word
                        && let Some(kept) = kept_answering(e, key, r.generation, None)
                    {
                        return ReadStaged::Found(Taken {
                            shows: Shows::Kept(kept),
                            found: Found::Table,
                            made: false,
                            domain: DOMAIN_TABLE,
                        });
                    }
                }
                return ReadStaged::Miss;
            }
            let words = u64::from(r.generation) << 32 | u64::from(r.i);
            let mut is_ready = Some(is_ready);
            if let Some((hit_index, hit_flags, kept)) = ctx.tls_get(words) {
                if hit_index != word {
                    return ReadStaged::Miss;
                }
                let hit_texture = hit_flags & TEXTURE != 0;
                if let Some(ready) = is_ready.take().and_then(|f| f(hit_texture)) {
                    return ReadStaged::Ready(ready, hit_texture);
                }
                if !kept.is_null() {
                    return ReadStaged::Found(Taken {
                        shows: Shows::Kept(kept),
                        found: Found::Table,
                        made: false,
                        domain: DOMAIN_TABLE,
                    });
                }
            }
            let guard = TableGuard::enter();
            let Some(e) = entry_made(&guard, r.i) else {
                return ReadStaged::Miss;
            };
            let key = e.key.load(Acquire);
            if !answers(key, r.generation) || key as u32 != word {
                return ReadStaged::Miss;
            }
            let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
            let texture = flags & TEXTURE != 0;
            if let Some(ready) = is_ready.take().and_then(|f| f(texture)) {
                // Avoid dereferencing cold `Kept` L3 cache lines on repeat-sight misses.
                ctx.tls_put_quick(words, word, flags);
                return ReadStaged::Ready(ready, texture);
            }
            let Some(kept) = kept_answering(e, key, r.generation, None) else {
                return ReadStaged::Miss;
            };
            ctx.tls_put_kept(words, word, flags, kept);
            ReadStaged::Found(Taken {
                shows: Shows::Kept(kept),
                found: Found::Table,
                made: false,
                domain: DOMAIN_TABLE,
            })
        }
        PLACED => {
            // Check `ENTRY` (~72% of placed views) before `carried(r)` (VODKA `abd2817`).
            if r.carried[3] == ENTRY {
                return read_staged_placed_entry_ctx(r, word, ctx, is_ready);
            }
            if let Some(c) = carried(r) {
                if c.index != word {
                    return ReadStaged::Miss;
                }
                if let Some(ready) = is_ready(false) {
                    return ReadStaged::Ready(ready, false);
                }
                return match take_carried(&c) {
                    Some(taken) if taken.index() == word => ReadStaged::Found(taken),
                    _ => ReadStaged::Miss,
                };
            }
            // `r.carried[3] == ENTRY` was already handled above, so `read_staged_placed_entry_ctx`
            // would immediately return `ReadStaged::Miss`.
            ReadStaged::Miss
        }
        MIP => read_staged_placed_entry_ctx(r, word, ctx, is_ready),
        _ => ReadStaged::Miss,
    }
}

#[inline]
fn read_staged_placed_entry_ctx<R>(
    r: &Record,
    word: u32,
    ctx: &StageLookupCtx,
    is_ready: impl FnOnce(bool) -> Option<R>,
) -> ReadStaged<R> {
    if r.carried[3] != ENTRY {
        return ReadStaged::Miss;
    }
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    let mut is_ready = Some(is_ready);
    if let Some((hit_index, hit_flags, kept)) = ctx.tls_get(words) {
        if hit_index != word {
            return ReadStaged::Miss;
        }
        let hit_texture = hit_flags & TEXTURE != 0;
        if let Some(ready) = is_ready.take().and_then(|f| f(hit_texture)) {
            return ReadStaged::Ready(ready, hit_texture);
        }
        if !kept.is_null() {
            return ReadStaged::Found(Taken {
                shows: Shows::Kept(kept),
                found: Found::Table,
                made: false,
                domain: DOMAIN_PLACED,
            });
        }
    }
    let Some((i, generation)) = carried_entry(r) else {
        return ReadStaged::Miss;
    };
    let guard = TableGuard::enter();
    let Some(e) = PLACED_TABLE.made(&guard, i) else {
        return ReadStaged::Miss;
    };
    let key = e.key.load(Acquire);
    if !answers(key, generation) || key as u32 != word {
        return ReadStaged::Miss;
    }
    let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
    let texture = flags & TEXTURE != 0;
    if let Some(ready) = is_ready.take().and_then(|f| f(texture)) {
        // Avoid dereferencing cold `Kept` L3 cache lines on repeat-sight misses.
        ctx.tls_put_quick(words, word, flags);
        return ReadStaged::Ready(ready, texture);
    }
    if let Some(kept) = kept_answering(e, key, generation, Some(words)) {
        touch(&e.used, ctx.frame_now.get());
        ctx.tls_put_kept(words, word, flags, kept);
        return ReadStaged::Found(Taken {
            shows: Shows::Kept(kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_PLACED,
        });
    }
    if placed_gen_load(i) != generation {
        drop(guard);
        count(N::NamedGone);
        if let Got::Staged(taken) = take_placed_ctx(r.i, r.generation, false, Some(ctx))
            && taken.index() == word
        {
            return ReadStaged::Found(taken);
        }
    }
    ReadStaged::Miss
}

/// Carry-over handle from [`quick_lookup_ctx`] to [`finish_take_ctx_ref`] so
/// first-sight reads resolve `kept_answering` directly from the already-fetched
/// `&'static Entry` + `key` without re-decoding `carried_entry`, re-walking
/// `TABLE`/`PLACED_TABLE`, or jumping into `#[cold] finish_take_ctx_slow`.
#[derive(Clone, Copy)]
pub(crate) enum QuickHint {
    None,
    Kept(*const Kept),
    TableEntry {
        entry: &'static Entry,
        kept: *const Kept,
        key: u64,
        words: u64,
    },
    PlacedEntry {
        entry: &'static Entry,
        kept: *const Kept,
        key: u64,
        generation: u32,
        words: u64,
    },
}

const _: () = {
    assert!(std::mem::size_of::<QuickHint>() <= 48);
    assert!(std::mem::align_of::<QuickHint>() == 8);
};

/// Result of inline [`quick_lookup_ctx`] for `draw::State::list_entry` (replaces
/// the `on_quick` closure, eliminating out-of-line closure instantiations).
pub(crate) enum QuickLookup {
    /// Staged slot + flags resolved inline; [`QuickHint`] carries either the
    /// TLS-cached `Kept` pointer or the already-resolved `TABLE`/`PLACED_TABLE`
    /// entry so `finish_take_ctx_ref` skips a second lookup.
    Hit(Quick, QuickHint),
    /// Entry not in quick tables or TLS; caller falls back to [`finish_take_ctx_ref`].
    Miss,
}

/// Fast inline slot lookup for `draw::State::list_entry`: resolves `r` once via
/// `KEPT_SLOT` / `STAGE_TLS` / `TABLE` / `PLACED_TABLE` / `carried` with zero
/// closure calls so `list_entry` can check fast-skip flags and `Seen` inline.
#[inline]
pub(crate) fn quick_lookup_ctx(r: &Record, ctx: &StageLookupCtx) -> QuickLookup {
    match r.generation >> KIND_SHIFT {
        0 => {
            if ctx.placed_active {
                return match quick(r) {
                    Some(q) => QuickLookup::Hit(q, QuickHint::None),
                    None => QuickLookup::Miss,
                };
            }
            if let Some(q) = carried_kept_ctx(r) {
                return QuickLookup::Hit(q, QuickHint::None);
            }
            let words = u64::from(r.generation) << 32 | u64::from(r.i);
            if let Some((hit_index, hit_flags, kept)) = ctx.tls_get(words) {
                let hint = if kept.is_null() { QuickHint::None } else { QuickHint::Kept(kept) };
                return QuickLookup::Hit(Quick::from_flags(hit_index, hit_flags, false, DOMAIN_TABLE), hint);
            }
            let guard = TableGuard::enter();
            if let Some(e) = entry_made(&guard, r.i) {
                let key = e.key.load(Acquire);
                let kept = e.view.load(Acquire).cast_const();
                if answers(key, r.generation) {
                    prefetch_kept(kept);
                    let index = key as u32;
                    let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
                    // SAFETY: callers of `quick_lookup_ctx` hold an active `Live` list;
                    // `TablePage` is only freed via `Ended::Page` after `TableEpoch` and
                    // `ORDER` quiescence, and `Entry` holds only interior-mutable fields.
                    let entry: &'static Entry = unsafe { &*std::ptr::from_ref(e) };
                    return QuickLookup::Hit(
                        Quick::from_flags(index, flags, false, DOMAIN_TABLE),
                        QuickHint::TableEntry { entry, kept, key, words },
                    );
                }
            }
            QuickLookup::Miss
        }
        PLACED => {
            if r.carried[3] == ENTRY {
                return quick_lookup_placed_entry_ctx(r, ctx);
            }
            if let Some(c) = carried(r) {
                return QuickLookup::Hit(
                    Quick::from_flags(c.index, 0, true, DOMAIN_SHARED_FRAMED),
                    QuickHint::None,
                );
            }
            QuickLookup::Miss
        }
        MIP => quick_lookup_placed_entry_ctx(r, ctx),
        _ => QuickLookup::Miss,
    }
}

#[inline(always)]
fn quick_lookup_placed_entry_ctx(r: &Record, ctx: &StageLookupCtx) -> QuickLookup {
    if r.carried[3] != ENTRY {
        return QuickLookup::Miss;
    }
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    if let Some((hit_index, hit_flags, kept)) = ctx.tls_get(words) {
        let hint = if kept.is_null() { QuickHint::None } else { QuickHint::Kept(kept) };
        return QuickLookup::Hit(Quick::from_flags(hit_index, hit_flags, false, DOMAIN_PLACED), hint);
    }
    let Some((i, generation)) = carried_entry(r) else {
        return QuickLookup::Miss;
    };
    let guard = TableGuard::enter();
    let Some(e) = PLACED_TABLE.made(&guard, i) else {
        return QuickLookup::Miss;
    };
    let key = e.key.load(Acquire);
    let kept = e.view.load(Acquire).cast_const();
    if answers(key, generation) {
        prefetch_kept(kept);
        let index = key as u32;
        let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
        // SAFETY: callers of `quick_lookup_ctx` hold an active `Live` list;
        // `TablePage` is only freed via `Ended::Page` after `TableEpoch` and
        // `ORDER` quiescence, and `Entry` holds only interior-mutable fields.
        let entry: &'static Entry = unsafe { &*std::ptr::from_ref(e) };
        return QuickLookup::Hit(
            Quick::from_flags(index, flags, false, DOMAIN_PLACED),
            QuickHint::PlacedEntry { entry, kept, key, generation, words },
        );
    }
    QuickLookup::Miss
}

/// Finishes resolving a staged view when [`quick_lookup_ctx`] missed or when
/// `draw::State::list_entry` needs `readable()` on a first-sight / owed hit.
#[inline]
#[allow(dead_code)]
pub(crate) fn finish_take_ctx(r: &Record, live: &Live, ctx: &StageLookupCtx, hint: &QuickHint) -> Got {
    finish_take_ctx_ref(r, live, ctx, hint)
}

/// Prefetches the target `Shadow` / `HostTexture` CL0 pointed to by `k.fast`,
/// or `Kept` CL1 (`Kept::texture` at offset 64) for non-fast placed/aliased textures.
#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn prefetch_kept_target(k: &Kept) {
    #[cfg(target_arch = "x86_64")]
    {
        let ptr: *const u8 = match &k.fast {
            KeptFast::Buffer { shadow, .. } => Arc::as_ptr(shadow).cast(),
            KeptFast::ShaderTexture { copy, .. } => Arc::as_ptr(copy).cast(),
            KeptFast::None => {
                if k.has_texture {
                    // SAFETY: `Kept` is >= 128 bytes; `prefetcht0` is a non-faulting hint.
                    unsafe {
                        core::arch::x86_64::_mm_prefetch(
                            std::ptr::from_ref(k).cast::<i8>().add(64),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                return;
            }
        };
        // SAFETY: `prefetcht0` is an architectural hint that never faults.
        unsafe { core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = k;
}

/// Pending `put_kept_synced` deferred from [`finish_take_ctx_ref_defer`] until
/// after `draw::State::list_entry_finish_take` finishes `Seen` checks and
/// `readable_staged`, so the 144 KiB TLS cache does not evict hot `Seen` or
/// target lines before they are consumed.
/// Uses `NonNull<Kept>` so `Option<DeferredTlsPut>` niche-packs to 24 B (align 8).
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub(crate) struct DeferredTlsPut {
    words: u64,
    kept: std::ptr::NonNull<Kept>,
    index: u32,
    flags: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<TlsSet>() == 64);
    assert!(std::mem::align_of::<TlsSet>() == 64);
    assert!(std::mem::size_of::<SharedSet>() == 64);
    assert!(std::mem::align_of::<SharedSet>() == 64);
    assert!(std::mem::size_of::<Taken>() == 32);
    assert!(std::mem::align_of::<Taken>() == 32);
    assert!(std::mem::size_of::<Got>() == 160);
    assert!(std::mem::align_of::<Got>() == 32);
    assert!(std::mem::size_of::<DeferredTlsPut>() == 24);
    assert!(std::mem::align_of::<DeferredTlsPut>() == 8);
    assert!(std::mem::size_of::<Option<DeferredTlsPut>>() == 24);
};

/// By-reference entry point of [`finish_take_ctx`] so callers holding `&StageLookupCtx`
/// and `&QuickHint` avoid copying 64B/32B structs on the fast path, and
/// merges `TableEntry` / `PlacedEntry` into one shared path without a 4-way jump table.
#[inline(always)]
pub(crate) fn finish_take_ctx_ref(r: &Record, live: &Live, ctx: &StageLookupCtx, hint: &QuickHint) -> Got {
    let (got, deferred) = finish_take_ctx_ref_defer(r, live, ctx, hint);
    if let Some(d) = deferred {
        ctx.commit_deferred_tls(d);
    }
    got
}

/// Variant of [`finish_take_ctx_ref`] that hoists `QuickHint::Kept` target
/// prefetch and returns any matched `TableEntry`/`PlacedEntry` TLS update as a
/// [`DeferredTlsPut`] for callers to commit after `Seen`/`readable_staged`.
#[inline(always)]
pub(crate) fn finish_take_ctx_ref_defer(
    r: &Record,
    live: &Live,
    ctx: &StageLookupCtx,
    hint: &QuickHint,
) -> (Got, Option<DeferredTlsPut>) {
    let mut cold = std::mem::MaybeUninit::<Got>::uninit();
    let (staged, deferred) = finish_take_staged_or_cold(r, live, ctx, hint, &mut cold);
    match staged {
        Some(taken) => (Got::Staged(taken), deferred),
        // SAFETY: `finish_take_staged_or_cold` initializes `cold` whenever it returns `None`.
        None => (unsafe { cold.assume_init() }, None),
    }
}

/// Builds a [`Taken`] directly from a validated non-null `QuickHint::Kept`
/// pointer and hoists its `Shadow` / `HostTexture` / `Kept::texture` prefetch
/// on non-diagnostics builds (counting hoisted takes under `diagnostics`).
#[inline(always)]
pub(crate) fn take_kept_hint_fast(kept: *const Kept, domain: u8, ctx: &StageLookupCtx) -> Taken {
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = ctx;
        prefetch_kept_target(live_ref(kept));
    }
    #[cfg(feature = "diagnostics")]
    if !ctx.tls.is_null() {
        // SAFETY: `ctx.tls` belongs to the calling thread (`StageLookupCtx` is `!Send`).
        unsafe { (&mut *ctx.tls).note_kept_prefetch_hoisted() };
    }
    Taken {
        shows: Shows::Kept(kept),
        found: Found::Table,
        made: false,
        domain,
    }
}

/// Fast-path staged lookup for [`QuickHint::Kept`] and verified
/// [`QuickHint::TableEntry`]/[`QuickHint::PlacedEntry`] hints without
/// allocating a 160 B [`Got`] buffer on the caller's stack.
#[inline(always)]
pub(crate) fn finish_take_hint_fast(
    r: &Record,
    ctx: &StageLookupCtx,
    hint: &QuickHint,
) -> Option<(Taken, Option<DeferredTlsPut>)> {
    if let QuickHint::Kept(kept) = *hint {
        let domain = if r.generation >> KIND_SHIFT == 0 { DOMAIN_TABLE } else { DOMAIN_PLACED };
        return Some((take_kept_hint_fast(kept, domain, ctx), None));
    }
    let entry_hint = match *hint {
        QuickHint::TableEntry { entry, kept, key, words } => Some((entry, kept, key, r.generation, words, false)),
        QuickHint::PlacedEntry { entry, kept, key, generation, words } => Some((entry, kept, key, generation, words, true)),
        QuickHint::None | QuickHint::Kept(_) => None,
    };
    if let Some((entry, kept, key, expected_gen, words, is_placed)) = entry_hint {
        // `quick_lookup_ctx` already verified `answers(key, expected_gen)` on this snapshot `key`.
        debug_assert!(answers(key, expected_gen));
        let index = key as u32;
        if !kept.is_null() {
            let k = live_ref(kept);
            let matches = k.index == index
                && if is_placed {
                    k.key == words
                } else {
                    (k.key >> 32) as u32 == expected_gen
                };
            if matches {
                // Issue the `Shadow` / `HostTexture` / `Kept::texture` prefetch BEFORE
                // `touch` and `Seen`/`readable_staged` so its L3/DRAM fetch overlaps.
                #[cfg(not(feature = "diagnostics"))]
                prefetch_kept_target(k);
                let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
                touch(&entry.used, ctx.frame_now.get());
                let deferred = if !ctx.tls.is_null() {
                    // SAFETY: checked `!kept.is_null()` above; `commit_deferred_tls`
                    // converts `NonNull::as_ptr()` back to `*const Kept` (read-only).
                    Some(DeferredTlsPut {
                        words,
                        kept: unsafe { std::ptr::NonNull::new_unchecked(kept.cast_mut()) },
                        index,
                        flags,
                    })
                } else {
                    None
                };
                return Some((
                    Taken {
                        shows: Shows::Kept(kept),
                        found: Found::Table,
                        made: false,
                        domain: if is_placed { DOMAIN_PLACED } else { DOMAIN_TABLE },
                    },
                    deferred,
                ));
            }
        }
    }
    None
}

/// Hot-split variant of [`finish_take_ctx_ref_defer`] that avoids constructing
/// or copying the 160 B / align-32 [`Got`] enum on the dominant `Staged` path
/// (and avoids returning a 160 B `sret` across [`finish_take_ctx_slow`]).
///
/// Returns `(Some(taken), deferred)` without writing `cold_out` when staged;
/// returns `(None, None)` only after initializing `cold_out` with a non-`Staged`
/// [`Got`] variant.
#[inline]
pub(crate) fn finish_take_staged_or_cold(
    r: &Record,
    live: &Live,
    ctx: &StageLookupCtx,
    hint: &QuickHint,
    cold_out: &mut std::mem::MaybeUninit<Got>,
) -> (Option<Taken>, Option<DeferredTlsPut>) {
    debug_assert!(live.serial() != 0, "a staged view taken for a list not live");
    if let Some((taken, deferred)) = finish_take_hint_fast(r, ctx, hint) {
        return (Some(taken), deferred);
    }
    let mut taken_out = std::mem::MaybeUninit::<Taken>::uninit();
    if finish_take_ctx_slow(r, live, ctx, &mut taken_out, cold_out) {
        // SAFETY: `finish_take_ctx_slow` initializes `taken_out` whenever it returns `true`.
        (Some(unsafe { taken_out.assume_init() }), None)
    } else {
        (None, None)
    }
}

/// Slow path for [`finish_take_staged_or_cold`] and `draw::State::list_entry`:
/// returns `true` after writing `taken_out` for `Got::Staged`, or `false` after
/// writing `cold_out` for any non-`Staged` [`Got`] variant (avoiding a 160 B
/// `sret` return buffer).
#[cold]
#[inline(never)]
pub(crate) fn finish_take_ctx_slow(
    r: &Record,
    live: &Live,
    ctx: &StageLookupCtx,
    taken_out: &mut std::mem::MaybeUninit<Taken>,
    cold_out: &mut std::mem::MaybeUninit<Got>,
) -> bool {
    debug_assert!(live.serial() != 0, "a staged view taken for a list not live");
    let got = finish_take_ctx_slow_inner(r, live, ctx);
    match got {
        Got::Staged(taken) => {
            taken_out.write(taken);
            true
        }
        other => {
            cold_out.write(other);
            false
        }
    }
}

#[cold]
#[inline(never)]
fn finish_take_ctx_slow_inner(r: &Record, live: &Live, ctx: &StageLookupCtx) -> Got {
    match r.generation >> KIND_SHIFT {
        0 => {
            if ctx.placed_active {
                return take(r, live);
            }
            let words = u64::from(r.generation) << 32 | u64::from(r.i);
            {
                let guard = TableGuard::enter();
                if let Some(e) = entry_made(&guard, r.i) {
                    let key = e.key.load(Acquire);
                    if answers(key, r.generation)
                        && let Some(kept) = kept_answering(e, key, r.generation, None)
                    {
                        let index = key as u32;
                        let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
                        touch(&e.used, ctx.frame_now.get());
                        ctx.tls_put_kept(words, index, flags, kept);
                        return Got::Staged(Taken {
                            shows: Shows::Kept(kept),
                            found: Found::Table,
                            made: false,
                            domain: DOMAIN_TABLE,
                        });
                    }
                }
            }
            take_kept(r.i, r.generation)
        }
        PLACED => {
            let got = if r.carried[3] == ENTRY {
                finish_take_placed_entry_ctx(r, ctx)
            } else if let Some(c) = carried(r) {
                if let Some(taken) = take_carried(&c) {
                    return Got::Staged(taken);
                }
                take_placed_ctx(r.i, r.generation, true, Some(ctx))
            } else {
                take_placed_ctx(r.i, r.generation, true, Some(ctx))
            };
            if matches!(got, Got::Gone) && super::is_ring_named(r.i, r.generation) {
                super::setnames::note_expired();
            }
            got
        }
        MIP => finish_take_placed_entry_ctx(r, ctx),
        _ => Got::Gone,
    }
}

fn finish_take_placed_entry_ctx(r: &Record, ctx: &StageLookupCtx) -> Got {
    if r.carried[3] != ENTRY {
        return take_placed_ctx(r.i, r.generation, true, Some(ctx));
    }
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    let Some((i, generation)) = carried_entry(r) else {
        return take_placed_ctx(r.i, r.generation, true, Some(ctx));
    };
    let guard = TableGuard::enter();
    let Some((page, e)) = PLACED_TABLE.made_with_page(&guard, i) else {
        drop(guard);
        return take_placed_ctx(r.i, r.generation, true, Some(ctx));
    };
    let key = e.key.load(Acquire);
    if answers(key, generation)
        && let Some(kept) = kept_answering(e, key, generation, Some(words))
    {
        let index = key as u32;
        let flags = (key >> 32) as u32 & KEY_FLAGS_MASK;
        touch(&e.used, ctx.frame_now.get());
        ctx.tls_put_kept(words, index, flags, kept);
        return Got::Staged(Taken {
            shows: Shows::Kept(kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_PLACED,
        });
    }
    take_entry_slow(r, i, generation, page, e, words)
}

/// The staged view record `r` names, if there is one now; none made. For
/// the list `live`, as [`take`].
pub(crate) fn find(r: &Record, live: &Live) -> Option<Taken> {
    debug_assert!(live.serial() != 0, "a staged view found for a list not live");
    match r.generation >> KIND_SHIFT {
        0 => {
            if super::bound::placed_active() {
                let g = super::bound::guard();
                if g != super::bound::Guard::Off {
                    super::bound::touch(r.i);
                }
                if g == super::bound::Guard::On
                    && let Some(taken) = carried(r).and_then(|c| take_carried(&c))
                {
                    return Some(taken);
                }
            }
            let guard = TableGuard::enter();
            let e = entry_made(&guard, r.i)?;
            let kept = kept_answering(e, e.key.load(Acquire), r.generation, None)?;
            Some(Taken { shows: Shows::Kept(kept), found: Found::Table, made: false, domain: DOMAIN_TABLE })
        }
        PLACED => match carried(r).and_then(|c| take_carried(&c)) {
            Some(taken) => Some(taken),
            None => match take_entry(r, false) {
                Got::Staged(taken) => Some(taken),
                _ => None,
            },
        },
        MIP => match take_entry(r, false) {
            Got::Staged(taken) => Some(taken),
            _ => None,
        },
        _ => None,
    }
}

/// The view of per-frame memory in carried slot `c` of a record, whose
/// set had it at [`carried`]'s look. That look was a live list's: the slot
/// and the view there stay until the list ends ([`Live`]), so the view
/// found by the slot ([`Heap::framed`], stored before the owner) is the
/// set's.
fn take_carried(c: &Carried) -> Option<Taken> {
    let heap = heap()?;
    let framed = heap.framed.get(c.slot as usize)?.load(Acquire).cast_const();
    (!framed.is_null() && live_ref(framed).slot == c.slot).then(|| Taken::framed(framed, Found::Carried, false))
}

/// The frame number a use is noted at.
fn now() -> u64 {
    crate::frame::current() + 1
}

/// A use at frame `now` noted in `used`: written only if it is another
/// frame's, so a view's word is written once a frame, not at every use.
#[inline(always)]
fn touch(used: &AtomicU64, now: u64) {
    if used.load(Relaxed) < now {
        used.store(now, Relaxed);
    }
}

/// Whether kept view `k` is the one an entry whose key is `key` answers
/// with for records of `generation` (`words`: of an entry of
/// [`PLACED_TABLE`], the record's words, whose view it must be).
#[inline(always)]
fn kept_answers(k: &Kept, key: u64, generation: u32, words: Option<u64>) -> bool {
    answers(key, generation)
        && k.index == key as u32
        && match words {
            Some(words) => k.key == words,
            None => (k.key >> 32) as u32 == generation,
        }
}

/// The kept view entry `e` answers with, its key being `key`, as
/// [`kept_answers`]: read from the entry's place for it ([`Entry::view`])
/// with no lock. For a live list's look ([`take`], [`find`]): a view whose
/// place it read is let go only after it ends.
#[inline(always)]
fn kept_answering(e: &Entry, key: u64, generation: u32, words: Option<u64>) -> Option<*const Kept> {
    if !answers(key, generation) {
        return None;
    }
    let kept = e.view.load(Acquire).cast_const();
    (!kept.is_null() && kept_answers(live_ref(kept), key, generation, words)).then_some(kept)
}

/// Puts `kept`, made under entry `e`'s lock (`held`), in the entry under
/// key `new`: its place first, then the key, so a bind that reads the key
/// finds the place. The view it replaces, if any: it answers no more once
/// this returns, and the caller retires it ([`retire`]).
fn put_kept(
    e: &Entry,
    held: &mut Option<Arc<Kept>>,
    kept: &Arc<Kept>,
    new: u64,
    now: u64,
    is_placed: bool,
) -> Option<Arc<Kept>> {
    let old = held.replace(kept.clone());
    e.view.store(Arc::as_ptr(kept).cast_mut(), Release);
    e.used.store(now, Relaxed);
    let was = e.key.swap(new, AcqRel);
    if was != 0 && was != new {
        bump_slot_gen_index(was as u32);
        if is_placed {
            moved_placed_now();
        } else {
            moved_table_now();
        }
    }
    old
}

/// The kept view of table entry `i` at `generation`, found or made now.
fn take_kept(i: u32, generation: u32) -> Got {
    let now = now();
    let n = i as usize % PAGE;
    loop {
        let guard = TableGuard::enter();
        let Some((page, e)) = TABLE.entry_with_page(&guard, i) else {
            // Past the table: made at a single slot of the list's.
            return match view_at(i, generation) {
                Some(view) if is_other(&view) => Got::Other(view),
                Some(view) => {
                    count(N::Direct);
                    Got::Direct(view)
                }
                None => Got::Gone,
            };
        };
        if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, None) {
            touch(&e.used, now);
            return Got::Staged(Taken {
                shows: Shows::Kept(kept),
                found: Found::Table,
                made: false,
                domain: DOMAIN_TABLE,
            });
        }
        // Made here, under the entry's lock (once, whoever asks meanwhile).
        let mut held = page.kept[n].lock().unwrap_or_else(|e| e.into_inner());
        if page.detached.load(Acquire) {
            continue;
        }
        let key = e.key.load(Acquire);
        if let Some(kept) = held.as_ref().filter(|k| kept_answers(k, key, generation, None)) {
            touch(&e.used, now);
            return Got::Staged(Taken::kept(kept, Found::Table, false, DOMAIN_TABLE));
        }
        let Some(view) = view_at(i, generation) else {
            count(N::Gone);
            return Got::Gone;
        };
        if is_other(&view) {
            return Got::Other(view);
        }
        let kept = match make_kept(view, u64::from(generation) << 32 | u64::from(i)) {
            Ok(kept) => kept,
            Err(got) => return got,
        };
        let new = u64::from(generation | kept.flags) << 32 | u64::from(kept.staged.index);
        let needs_ranged = kept.range.is_some() || held.as_ref().is_some_and(|o| o.range.is_some());
        let old = if needs_ranged {
            let mut ranged = RANGED.write().unwrap_or_else(|e| e.into_inner());
            let ranged = ranged.get_or_insert_with(Ranged::default);
            // A change told while it was made (after the stamp) that meets it:
            // this bind uses it, no other finds it, and it ends now, counted as
            // moved (`MOVED_TABLE`: the list that takes its word is taken again at
            // its next bind). (A change told after this look finds it in
            // `ranged` and clears the key.)
            if kept.range.is_some_and(|range| SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, range)) {
                bump_slot_gen_slot(kept.staged.slot);
                moved_table_now();
                count(N::MetWhileMade);
                retire(Ended::Kept(kept.clone()));
                return Got::Staged(Taken::kept(&kept, Found::Table, true, DOMAIN_TABLE));
            }
            match kept.range {
                Some((start, end)) => ranged.insert(i, generation, start, end),
                None => ranged.remove(i),
            };
            let old = put_kept(e, &mut held, &kept, new, now, false);
            page.mark_active(n);
            old
        } else {
            // Non-ranged view replacing non-ranged (or empty) entry: skip the global
            // `RANGED.write()` lock completely!
            let old = put_kept(e, &mut held, &kept, new, now, false);
            page.mark_active(n);
            old
        };
        drop(held);
        if let Some(old) = old {
            retire(Ended::Kept(old));
        }
        // Its resource released while it was made (`forgot` found its key
        // not yet there): forgotten here.
        if view_at(i, generation).is_none() && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok() {
            bump_slot_gen_slot(kept.staged.slot);
            moved_table_now();
        }
        return Got::Staged(Taken::kept(&kept, Found::Table, true, DOMAIN_TABLE));
    }
}

/// The staged view of placed record `r`, which carries no slot of a view of
/// per-frame memory: the kept view of the entry it carries
/// ([`PLACED_TABLE`]), found, or with `make` made now, as [`take_kept`]
/// does a table entry's; by the record's words ([`take_placed`]) if it
/// carries no entry or one that ended.
fn take_entry(r: &Record, make: bool) -> Got {
    let Some((i, generation)) = carried_entry(r) else {
        return take_placed(r.i, r.generation, make);
    };
    let guard = TableGuard::enter();
    let Some((page, e)) = PLACED_TABLE.made_with_page(&guard, i) else {
        drop(guard);
        return take_placed(r.i, r.generation, make);
    };
    let words = u64::from(r.generation) << 32 | u64::from(r.i);
    if let Some(kept) = kept_answering(e, e.key.load(Acquire), generation, Some(words)) {
        touch(&e.used, now());
        return Got::Staged(Taken {
            shows: Shows::Kept(kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_PLACED,
        });
    }
    if !make {
        // Lock-free fast path for `stage::find`: if the entry moved on to a
        // newer generation, fall through to `take_placed`; otherwise it has no
        // staged view yet.
        if placed_gen_load(i) != generation {
            drop(guard);
            count(N::NamedGone);
            return take_placed(r.i, r.generation, false);
        }
        return Got::Gone;
    }
    take_entry_slow(r, i, generation, page, e, words)
}

#[cold]
fn take_entry_slow(r: &Record, i: u32, generation: u32, page: &TablePage, e: &Entry, words: u64) -> Got {
    let now = now();
    let n = i as usize % PAGE;
    // Made here, under the entry's lock (once, whoever asks meanwhile).
    let mut held = page.kept[n].lock().unwrap_or_else(|e| e.into_inner());
    let key = e.key.load(Acquire);
    if let Some(kept) = held.as_ref().filter(|k| kept_answers(k, key, generation, Some(words))) {
        touch(&e.used, now);
        return Got::Staged(Taken::kept(kept, Found::Table, false, DOMAIN_PLACED));
    }
    // The entry ended since the record was written ([`left`], or its page was
    // detached once all entries on it ended): the record names its view by its words.
    if page.detached.load(Acquire) || placed_gen_load(i) != generation {
        drop(held);
        count(N::NamedGone);
        return take_placed(r.i, r.generation, true);
    }
    let Some(view) = view_at(r.i, r.generation) else {
        count(N::Gone);
        return Got::Gone;
    };
    let kept = match make_kept(view, words) {
        Ok(kept) => kept,
        Err(got) => return got,
    };
    let new = u64::from(generation | kept.flags) << 32 | u64::from(kept.staged.index);
    let needs_ranged = kept.range.is_some() || held.as_ref().is_some_and(|o| o.range.is_some());
    let old = if needs_ranged {
        let mut ranged = RANGED_ENTRIES.write().unwrap_or_else(|e| e.into_inner());
        let ranged = ranged.get_or_insert_with(Ranged::default);
        // A change told while it was made (after the stamp) that meets it:
        // this bind uses it, no other finds it, and it ends now, counted as
        // moved (`MOVED_PLACED`: the list that takes its word is taken again at
        // its next bind). (A change told after this look finds it in
        // `ranged` and clears the key.)
        if kept.range.is_some_and(|range| SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, range)) {
            bump_slot_gen_slot(kept.staged.slot);
            moved_placed_now();
            count(N::MetWhileMade);
            retire(Ended::Kept(kept.clone()));
            return Got::Staged(Taken::kept(&kept, Found::Table, true, DOMAIN_PLACED));
        }
        match kept.range {
            Some((start, end)) => ranged.insert(i, generation, start, end),
            None => ranged.remove(i),
        };
        let old = put_kept(e, &mut held, &kept, new, now, true);
        page.mark_active(n);
        old
    } else {
        // Non-ranged view replacing non-ranged (or empty) entry: skip the global
        // `RANGED_ENTRIES.write()` lock completely!
        let old = put_kept(e, &mut held, &kept, new, now, true);
        page.mark_active(n);
        old
    };
    drop(held);
    if let Some(old) = old {
        retire(Ended::Kept(old));
    }
    // The entry ended while its view was made ([`left`] found its key not
    // yet there): forgotten here.
    if placed_gen_load(i) != generation && e.key.compare_exchange(new, 0, AcqRel, Relaxed).is_ok() {
        bump_slot_gen_slot(kept.staged.slot);
        moved_placed_now();
    }
    Got::Staged(Taken::kept(&kept, Found::Table, true, DOMAIN_PLACED))
}

/// Whether `view` is one the list makes itself ([`Got::Other`]).
fn is_other(view: &View) -> bool {
    matches!(view, View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_))
}

/// Lock-free conservative bounding interval `[min, max)` of `regions::graphics_heap()`,
/// updated whenever `Mine::refresh_heap` observes a new `regions::told()` generation.
/// Lets `take_placed` skip locking `MINE` completely for placed textures & buffers outside
/// the per-frame graphics heap.
static HEAP_BOUNDS_TOLD: AtomicU64 = AtomicU64::new(0);
static HEAP_BOUNDS_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static HEAP_BOUNDS_MAX: AtomicU64 = AtomicU64::new(0);

#[inline]
fn address_may_be_in_graphics_heap(address: u64) -> bool {
    let told = crate::regions::told();
    if told != HEAP_BOUNDS_TOLD.load(Acquire) {
        return true;
    }
    let min = HEAP_BOUNDS_MIN.load(Relaxed);
    let max = HEAP_BOUNDS_MAX.load(Relaxed);
    address >= min && address < max
}

/// The staged view of placed record `i`, `generation` that carries no slot
/// (or one its set has no more): of per-frame memory, the binding thread's
/// own view in its set, else a kept view of placed memory; found, or with
/// `make` made now.
fn take_placed(i: u32, generation: u32, make: bool) -> Got {
    take_placed_ctx(i, generation, make, None)
}

fn take_placed_ctx(i: u32, generation: u32, make: bool, ctx: Option<&StageLookupCtx>) -> Got {
    let key = u64::from(generation) << 32 | u64::from(i);
    if let Some(c) = ctx
        && let Some(kept) = c.tls_get_shared(key)
    {
        return Got::Staged(Taken {
            shows: Shows::Kept(kept),
            found: Found::Fallback,
            made: false,
            domain: DOMAIN_SHARED_FRAMED,
        });
    }
    // MIP records have no placed address, and placed textures/buffers outside
    // the per-frame graphics heap cannot match `m.heap`: skip locking `MINE`
    // and checking `m.begin_frame()` completely.
    if let Some(address) = super::placed_address(i, generation)
        && address_may_be_in_graphics_heap(address)
    {
        let framed = with_mine(|m| {
            m.refresh_heap();
            if !within(&m.heap, address, address + 1) {
                return None;
            }
            m.begin_frame();
            let heap = heap()?;
            if let Some(f) = m.fallback.get(&key)
                && heap.owner[f.slot as usize].load(Acquire) == m.set.serial
            {
                count(N::FallbackFound);
                return Some(Got::Staged(Taken::framed(Arc::as_ptr(f), Found::Fallback, false)));
            }
            if !make {
                return Some(Got::Gone);
            }
            // Made again in another slot if a change met it (the old one stays
            // its set's until the set goes).
            let view = view_at(i, generation)?;
            let range = range(&view).filter(|r| within(&m.heap, r.0, r.1))?;
            if !matches!(&view, View::Placed(_, resource, _) if resource[0] == BUFFER) {
                return None;
            }
            Some(match m.frame(heap, view, range) {
                Ok((framed, _)) => {
                    count(N::FallbackMade);
                    let taken = Taken::framed(Arc::as_ptr(&framed), Found::Fallback, true);
                    m.fallback.insert(key, framed);
                    Got::Staged(taken)
                }
                Err(got) => got,
            })
        });
        if let Some(got) = framed {
            return got;
        }
    }
    // (A placed texture, or a view that runs past the heap: kept across
    // frames, by address.)
    let now = now();
    let lock = shard(key);
    {
        let shared = lock.read().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = shared.as_ref().and_then(|m| m.get(&key))
            && !found.met.load(Acquire)
        {
            touch(&found.used, now);
            if let Some(c) = ctx {
                c.tls_put_shared(key, Arc::as_ptr(found));
            }
            return Got::Staged(Taken::kept(found, Found::Fallback, false, DOMAIN_SHARED_FRAMED));
        }
    }
    let mut shared = lock.write().unwrap_or_else(|e| e.into_inner());
    let shared = shared.get_or_insert_with(Map::default);
    if let Some(found) = shared.get(&key) {
        // (A change that met its range said so on it, [`changed`].)
        if !found.met.load(Acquire) {
            touch(&found.used, now);
            return Got::Staged(Taken::kept(found, Found::Fallback, false, DOMAIN_SHARED_FRAMED));
        }
        // Out of its map and its index, it ends.
        let stale = shared.remove(&key);
        let ranged = unranged(key);
        if let Some(stale) = stale {
            retire(Ended::Kept(stale));
        }
        drop(ranged);
        count(N::Stale);
    }
    if !make {
        return Got::Gone;
    }
    let Some(view) = view_at(i, generation) else {
        count(N::Gone);
        return Got::Gone;
    };
    match make_kept(view, key) {
        Ok(kept) => {
            if let Some((start, end)) = kept.range {
                let mut ranged = RANGED_PLACED.write().unwrap_or_else(|e| e.into_inner());
                // A change told while it was made (after the stamp) that
                // meets it: this bind uses it, no other finds it, and it
                // ends now, counted as moved (`MOVED_SHARED`: the list that takes
                // its word is taken again at its next bind). (A change told
                // after this look finds it in `ranged` and says so on it.)
                if SEQ.load(SeqCst) != kept.stamp && met_since(kept.stamp, (start, end)) {
                    bump_slot_gen_slot(kept.staged.slot);
                    moved_shared_now();
                    count(N::MetWhileMade);
                    retire(Ended::Kept(kept.clone()));
                    return Got::Staged(Taken::kept(&kept, Found::Fallback, true, DOMAIN_SHARED_FRAMED));
                }
                // (One left in the index under the record's words is in no
                // map: no look finds it.)
                let was = ranged.get_or_insert_with(Ranged::default).insert(key, kept.clone(), start, end);
                drop(ranged);
                if let Some(was) = was {
                    bump_slot_gen_slot(was.staged.slot);
                    retire(Ended::Kept(was));
                }
            }
            kept.used.store(now, Relaxed);
            // (None is there: the map was found without one, under its lock.)
            if let Some(was) = shared.insert(key, kept.clone()) {
                bump_slot_gen_slot(was.staged.slot);
                retire(Ended::Kept(was));
            }
            Got::Staged(Taken::kept(&kept, Found::Fallback, true, DOMAIN_SHARED_FRAMED))
        }
        Err(got) => got,
    }
}

/// Makes `view`'s host view in a staging slot, as a kept view of record
/// words `key`; what the list's entry is instead if it cannot.
fn make_kept(view: View, key: u64) -> Result<Arc<Kept>, Got> {
    let Some(heap) = heap() else {
        count(N::Direct);
        return Err(Got::Direct(view));
    };
    let Some(slot) = with_mine(|m| m.slot(heap)) else {
        count(N::Direct);
        return Err(Got::Direct(view));
    };
    let at = cpu(heap, slot);
    // Before the making: a change it does not see comes after.
    let stamp = SEQ.load(SeqCst);
    let null = of_nothing(&view);
    #[cfg(feature = "diagnostics")]
    {
        crate::nullviews::clear();
        crate::nullviews::path(crate::nullviews::PATH_LIST);
    }
    // With the bytes its raw view begins early by, for the slot's entry in
    // the heap's table of shifts, PLUS the already-resolved shadow (killing the
    // duplicate `shadow::find()` lookup in `buffer_copy_by`!).
    let (resource, pre_resolved) = match super::host::make_with_resolved(&view, at) {
        Some((resource, shift, pre_resolved)) => {
            super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
            #[cfg(feature = "diagnostics")]
            if let Some(resource) = &resource {
                crate::host::shown_after_let_go(resource, heap.base + slot, "a staged view");
            }
            (resource, pre_resolved)
        }
        // The title's own null view: the host's null view of its kind,
        // staged like any other.
        None if null => {
            super::host::null_for(&view, at);
            super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, 0);
            (None, None)
        }
        None => {
            with_mine(|m| m.slots.push(slot));
            count(N::Refused + refused_kind(&view));
            return Err(Got::Refused(view));
        }
    };
    let range = range(&view);
    let placed = matches!(view, View::Placed(..));
    let buffer = range.is_some() && !matches!(&view, View::Placed(false, resource, _) if resource[0] != BUFFER);
    if null {
        count(N::Nulls);
    } else {
        count(N::Made + usize::from(placed) * 2 + usize::from(!buffer));
    }
    #[cfg(feature = "diagnostics")]
    if let Some(range) = range
        && placed
        && buffer
        && !null
    {
        let class = with_mine(|m| memory_class(&m.heap, range));
        count(N::PlacedClass + class);
    }
    // Reuse the shadow resolved inside `make_with_resolved` (zero second `shadow::find()`!),
    // falling back to `buffer_copy_by` only if `pre_resolved` was `None`.
    let resolved = match range {
        Some((start, end)) if buffer => pre_resolved
            .or_else(|| super::host::buffer_copy_by(&view))
            .filter(|(_, (at, len))| *at >= start && at.saturating_add((*len).max(1)) <= end)
            .map(|((copy, at, len), _)| (copy.shared(), at, len)),
        _ => None,
    };
    // Of a texture view, what a use of it finds it to be, as `readable`
    // would find it now (after `stamp`, and after its host view made its
    // host copy): kept if it holds no host resource but the one the view's
    // own holds.
    let shows = resource.as_ref().map(windows::core::Interface::as_raw);
    let texture = if buffer || null { None } else { super::host::texture_use(&view) };
    let texture = texture.filter(|t| {
        t.side.twin.is_none()
            && t.side.copy.as_ref().is_none_or(|c| Some(windows::core::Interface::as_raw(&c.texture)) == shows)
    });
    let is_texture = super::host::is_texture_view(&view);
    let is_buffer = super::host::view_is_buffer(&view, resource.as_ref());
    let null_shape = super::host::NullShape::of(&view, is_buffer);
    #[cfg(feature = "diagnostics")]
    let why = crate::nullviews::last();
    #[cfg(not(feature = "diagnostics"))]
    let why: u8 = 0;
    let mut flags = 0u32;
    if is_texture {
        flags |= TEXTURE;
    }
    if why == 0 {
        if null {
            flags |= OF_NOTHING;
        }
        if matches!(&view, View::Placed(false, r, _) if r[0] != BUFFER)
            && texture
                .as_ref()
                .is_some_and(|t| t.placed.is_none() && t.side.copy.is_none() && !t.side.alias)
        {
            flags |= LIST_STEADY_TEX;
        }
        if resolved
            .as_ref()
            .is_some_and(|(c, ..)| c.fed() && c.only_held() && !c.uploaded())
        {
            flags |= FED_HELD_READ;
        }
    }
    let staged = Staged {
        slot,
        index: heap.base + slot,
        null_shape,
        resource,
        #[cfg(feature = "diagnostics")]
        why,
    };
    let has_texture = texture.is_some();
    let fast = if let Some((shadow, address, len)) = resolved {
        debug_assert!(range.is_some());
        KeptFast::Buffer { shadow, address, len }
    } else if let Some(tex) = texture.as_ref()
        && !tex.side.alias
        && !tex.side.cast
        && let Some(copy) = tex.side.copy.as_ref()
        && let View::Shader(resource, _) = tex.placed.as_ref().unwrap_or(&view)
    {
        const RT_DS_UAV: u32 = 0x1 | 0x2 | 0x8;
        let no_write_or_rest = (copy.flags() & RT_DS_UAV) == 0 && copy.rest().is_none();
        KeptFast::ShaderTexture {
            copy: Arc::clone(copy),
            resource: *resource,
            placed: tex.placed.is_some(),
            no_write_or_rest,
        }
    } else {
        KeptFast::None
    };
    Ok(Arc::new(Kept {
        key,
        index: staged.index,
        flags,
        fast,
        stamp,
        is_texture,
        has_texture,
        _pad0: [0; 6],
        texture,
        view,
        staged,
        range,
        used: AtomicU64::new(0),
        met: AtomicBool::new(false),
    }))
}

/// At the title's making of `view`, a placed view whose record words are
/// `i`, `generation`: a view of per-frame memory (a placed buffer view
/// whose memory lies in the graphics heap) is made now, by the calling
/// thread, in a slot of its set, unless it reads bytes of the fed heap,
/// of which none is made ([`bytes_words`]); the words its record carries
/// for either ([`super::Record::carried`]). A
/// shader view of a placed texture or of a mip handle, and a view of a
/// piece of a streamed buffer (`crate::pieces`), is given its entry of
/// [`PLACED_TABLE`], and its record carries that ([`named`]; its host view
/// is made at its first use). Zero words for any other view, or one not
/// made (no staging region yet, no slot free, refused).
/// Fused fast path of [`carry`] for placed buffer SRVs (`unordered == false`,
/// `resource[0] == BUFFER`): resolves fed-heap byte views directly from
/// `(resource, desc)` without constructing `View::Placed` or running `range()`,
/// and returns `(carried_words, precomputed_stride_and_kind)` so the caller's
/// host-slot mirror avoids re-parsing the descriptor.
#[inline(always)]
fn carry_placed_buffer_srv_classify(
    i: u32,
    generation: u32,
    fed: impl FnOnce() -> Result<(u64, u32, u32), super::host::NotFed>,
) -> Result<([u32; 5], Option<u32>), (u32, Way)> {
    let kind = generation >> KIND_SHIFT;
    let guard = if kind == PLACED {
        super::bound::Guard::On
    } else if kind == 0 {
        let g = super::bound::guard();
        if g == super::bound::Guard::Off {
            return Ok(([0; 5], None));
        }
        g
    } else {
        return Ok(([0; 5], None));
    };
    let way = match fed() {
        Ok((at, len, stride_val)) => {
            if !crate::pieces::holds(at, 1) {
                if kind == PLACED || guard == super::bound::Guard::On {
                    ways::add(Way::Bytes);
                    if kind == 0 {
                        super::bound::add(super::bound::C::GuardBytes);
                    }
                    return Ok((bytes_words(&Record { i, generation, carried: [0; 5] }, at, len), Some(stride_val)));
                }
                super::bound::add(super::bound::C::GuardBytesWould);
                return Ok(([0; 5], Some(stride_val)));
            }
            // Pieces address inside fed range (rare): handle directly below.
            Way::Outside
        }
        Err(super::host::NotFed::Typed) => Way::Typed,
        Err(super::host::NotFed::Outside) => Way::Outside,
    };
    Err((kind, way))
}

#[inline]
pub(crate) fn carry_placed_buffer_srv(
    words24: &[u32; 24],
    address: u64,
    i: u32,
    generation: u32,
) -> ([u32; 5], Option<u32>) {
    match carry_placed_buffer_srv_classify(i, generation, || {
        super::host::fed_bytes_with_stride_words(words24, address)
    }) {
        Ok(res) => res,
        Err((kind, way)) => carry_placed_buffer_srv_non_fed(words24, address, i, generation, kind, way),
    }
}

/// Like [`carry_placed_buffer_srv`], accepting the 6 standard-buffer packed
/// scalars directly from registers on `create_placed_srv`'s hot path so `lanes`
/// never spills to the stack and the cold non-fed fallback reconstructs `words24`
/// without volatile re-reads of `(rp, dp)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn carry_placed_buffer_srv_std(
    align: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
    address: u64,
    i: u32,
    generation: u32,
) -> ([u32; 5], Option<u32>) {
    let format = (rf_fmt >> 32) as u32;
    let num_elements = num_elements_stride as u32;
    let stride = (num_elements_stride >> 32) as u32;
    let flags = (mp_df >> 32) as u32 as i32;
    match carry_placed_buffer_srv_classify(i, generation, || {
        super::host::fed_bytes_with_stride_inner(format, stride, flags, first_element, num_elements, address, width)
    }) {
        Ok(res) => res,
        Err((kind, way)) => carry_placed_buffer_srv_non_fed_std(
            align,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
            address,
            i,
            generation,
            kind,
            way,
        ),
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn carry_placed_buffer_srv_non_fed_std(
    align: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
    address: u64,
    i: u32,
    generation: u32,
    kind: u32,
    way: Way,
) -> ([u32; 5], Option<u32>) {
    let lanes = super::std_buf_srv_lanes_from_packed(
        align,
        width,
        first_element,
        num_elements_stride,
        rf_fmt,
        mp_df,
    );
    carry_placed_buffer_srv_non_fed_lanes(&lanes, address, i, generation, kind, way)
}

/// Like [`carry_placed_buffer_srv`], reusing already-loaded `lanes` on cold
/// non-standard buffer fallbacks so `(rp, dp)` are never re-read.
#[inline(always)]
pub(super) fn carry_placed_buffer_srv_lanes(
    lanes: &[u64; 12],
    address: u64,
    i: u32,
    generation: u32,
) -> ([u32; 5], Option<u32>) {
    let width = lanes[2];
    let format = lanes[7] as u32;
    let first_element = lanes[9];
    let num_elements = lanes[10] as u32;
    let stride = (lanes[10] >> 32) as u32;
    let flags = (lanes[11] as u32) as i32;
    match carry_placed_buffer_srv_classify(i, generation, || {
        super::host::fed_bytes_with_stride_inner(format, stride, flags, first_element, num_elements, address, width)
    }) {
        Ok(res) => res,
        Err((kind, way)) => carry_placed_buffer_srv_non_fed_lanes(lanes, address, i, generation, kind, way),
    }
}

#[cold]
#[inline(never)]
fn carry_placed_buffer_srv_non_fed_lanes(
    lanes: &[u64; 12],
    address: u64,
    i: u32,
    generation: u32,
    kind: u32,
    way: Way,
) -> ([u32; 5], Option<u32>) {
    let words24 = super::lanes_to_words24(lanes);
    carry_placed_buffer_srv_non_fed(&words24, address, i, generation, kind, way)
}

#[cold]
#[inline(never)]
fn carry_placed_buffer_srv_non_fed(
    words24: &[u32; 24],
    address: u64,
    i: u32,
    generation: u32,
    kind: u32,
    way: Way,
) -> ([u32; 5], Option<u32>) {
    let len = u64::from(words24[4]) | (u64::from(words24[5]) << 32);
    let range = (address, address.saturating_add(len.max(1)));
    if crate::pieces::holds(range.0, 1) {
        if kind == 0 {
            return ([0; 5], None);
        }
        count(N::NamedPieces);
        let r = Record { i, generation, carried: [0; 5] };
        let carried = match named(u64::from(generation) << 32 | u64::from(i), range.0) {
            Some((entry, at)) => entry_words(&r, entry, at),
            None => [0; 5],
        };
        return (carried, None);
    }
    ways::add(way);
    let Some(heap) = heap() else { return ([0; 5], None) };
    let words = with_mine(|m| {
        m.refresh_heap();
        if !within(&m.heap, range.0, range.1) {
            return None;
        }
        m.begin_frame();
        let view = super::placed_srv_view_from_words(words24, address);
        let Ok((framed, position)) = m.frame(heap, view, range) else {
            return None;
        };
        count(N::Carried);
        #[cfg(feature = "diagnostics")]
        count(N::CarriedClass + memory_class(&m.heap, range));
        let r = Record { i, generation, carried: [0; 5] };
        Some(carried_words(
            &r,
            &Carried { index: framed.index, slot: framed.slot, serial: m.set.serial, position },
        ))
    });
    let carried = match words {
        Some(words) => {
            if kind == 0 {
                super::bound::add(super::bound::C::GuardFramed);
            }
            words
        }
        None => [0; 5],
    };
    (carried, None)
}

pub(crate) fn carry(view: &View, i: u32, generation: u32) -> [u32; 5] {
    let View::Placed(unordered, resource, desc) = view else { return [0; 5] };
    let entry = |place: u64| {
        let r = Record { i, generation, carried: [0; 5] };
        match named(u64::from(generation) << 32 | u64::from(i), place) {
            Some((entry, at)) => entry_words(&r, entry, at),
            None => [0; 5],
        }
    };
    if resource[0] != BUFFER {
        let kind = generation >> KIND_SHIFT;
        return match range(view).filter(|_| !*unordered && (kind == PLACED || kind == MIP)) {
            Some((place, _)) => entry(place),
            None => [0; 5],
        };
    }
    let kind = generation >> KIND_SHIFT;
    let guard = if kind == PLACED {
        super::bound::Guard::On
    } else if kind == 0 {
        let g = super::bound::guard();
        if g == super::bound::Guard::Off {
            return [0; 5];
        }
        g
    } else {
        return [0; 5];
    };
    let Some(range) = range(view) else { return [0; 5] };
    // A view of a piece: the piece's release ends it (`crate::pieces`).
    if crate::pieces::holds(range.0, 1) {
        if kind == 0 {
            return [0; 5];
        }
        count(N::NamedPieces);
        return entry(range.0);
    }
    // A view of bytes of the fed heap: the record carries where they lie,
    // and no view of them is made here.
    let way = if *unordered {
        Way::Unordered
    } else {
        match super::host::fed_bytes(resource, desc) {
            Ok((at, len)) if kind == PLACED || guard == super::bound::Guard::On => {
                ways::add(Way::Bytes);
                if kind == 0 {
                    super::bound::add(super::bound::C::GuardBytes);
                }
                return bytes_words(&Record { i, generation, carried: [0; 5] }, at, len);
            }
            Ok(_) => {
                super::bound::add(super::bound::C::GuardBytesWould);
                return [0; 5];
            }
            Err(super::host::NotFed::Typed) => Way::Typed,
            Err(super::host::NotFed::Outside) => Way::Outside,
        }
    };
    ways::add(way);
    let Some(heap) = heap() else { return [0; 5] };
    let words = with_mine(|m| {
        m.refresh_heap();
        if !within(&m.heap, range.0, range.1) {
            return None;
        }
        m.begin_frame();
        let Ok((framed, position)) = m.frame(heap, view.clone(), range) else {
            return None;
        };
        count(N::Carried);
        #[cfg(feature = "diagnostics")]
        count(N::CarriedClass + memory_class(&m.heap, range));
        let r = Record { i, generation, carried: [0; 5] };
        Some(carried_words(
            &r,
            &Carried { index: framed.index, slot: framed.slot, serial: m.set.serial, position },
        ))
    });
    match words {
        Some(words) => {
            if kind == 0 {
                super::bound::add(super::bound::C::GuardFramed);
            }
            words
        }
        None => [0; 5],
    }
}

/// A thread's own: the staging slots it took and has not used, its set of
/// views of per-frame memory, and the views it made at a bind in that set.
struct Mine {
    slots: Vec<u32>,
    set: Arc<FrameSet>,
    /// The frame it began `set` in.
    framed_in: u64,
    /// The views of per-frame memory it made at a bind since it began
    /// `set`, by record words.
    fallback: Map<Arc<Framed>>,
    /// The views it made in `set`.
    made: usize,
    /// The graphics heap's runs (`crate::regions::graphics_heap`), as of
    /// `heap_told` reservations told.
    heap: Vec<(u64, u64)>,
    heap_told: u64,
}

impl Drop for Mine {
    fn drop(&mut self) {
        // Only unused slots return immediately. The set's own Drop retires
        // its views after this free-list guard is gone.
        if !self.slots.is_empty()
            && let Some(heap) = heap()
        {
            heap.free
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .append(&mut self.slots);
        }
    }
}

static MINES: Mutex<Vec<Weak<Mutex<Mine>>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Mutex<Mine>> = {
        let mine = Arc::new(Mutex::new(Mine {
            slots: Vec::new(),
            set: FrameSet::new(),
            framed_in: 0,
            fallback: Map::default(),
            made: 0,
            heap: Vec::new(),
            heap_told: u64::MAX,
        }));
        MINES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&mine));
        mine
    };
}

/// `f` with the calling thread's own locked (by that thread, and by the
/// submitting thread's sweep, which only tries).
fn with_mine<R>(f: impl FnOnce(&mut Mine) -> R) -> R {
    MINE.with(|m| f(&mut m.lock().unwrap_or_else(|e| e.into_inner())))
}

impl Mine {
    /// Before a view of per-frame memory is made or looked for: another set
    /// at a new frame, and the graphics heap's runs as told.
    #[inline]
    fn refresh_heap(&mut self) {
        let told = crate::regions::told();
        if told != self.heap_told {
            self.heap_told = told;
            self.heap = crate::regions::graphics_heap();
            let mut min = u64::MAX;
            let mut max = 0u64;
            for &(s, e) in &self.heap {
                if s < min {
                    min = s;
                }
                if e > max {
                    max = e;
                }
            }
            HEAP_BOUNDS_MIN.store(min, Relaxed);
            HEAP_BOUNDS_MAX.store(max, Relaxed);
            HEAP_BOUNDS_TOLD.store(told, Release);
        }
    }

    #[inline]
    fn begin_frame(&mut self) {
        let frame = crate::frame::current();
        if frame != self.framed_in || self.made >= FRAMED_MOST {
            self.next_set(frame);
        }
    }

    /// Ends the thread's set of views of per-frame memory and begins
    /// another: the old set ends when the thread lets go of it (its slots
    /// wait for the lists that may name them, [`retire`]), and a record that
    /// carries none of the new set's is made again in it.
    fn next_set(&mut self, frame: u64) {
        self.framed_in = frame;
        if self.made == 0 {
            return;
        }
        self.made = 0;
        self.fallback.clear();
        self.set = FrameSet::new();
        count(N::Sets);
    }

    /// Makes `view`, a placed buffer view of per-frame memory `range`, in a
    /// slot of the thread's set: it and its place in the set; what the
    /// list's entry is instead if it cannot.
    fn frame(&mut self, heap: &Heap, view: View, range: (u64, u64)) -> Result<(Arc<Framed>, u32), Got> {
        let Some(slot) = self.slot(heap) else {
            count(N::Direct);
            return Err(Got::Direct(view));
        };
        // Before the making: a change it does not see comes after.
        let stamp = SEQ.load(SeqCst);
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let Some((resource, shift, pre_resolved)) = super::host::make_with_resolved(&view, cpu(heap, slot)) else {
            self.slots.push(slot);
            count(N::Refused + refused_kind(&view));
            return Err(Got::Refused(view));
        };
        super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, heap.base + slot, "a staged view");
        }
        // Reuse shadow resolved in `make_with_resolved` (zero duplicate `shadow::find()`!).
        let resolved = pre_resolved
            .or_else(|| super::host::buffer_copy_by(&view))
            .filter(|(_, (at, len))| *at >= range.0 && at.saturating_add((*len).max(1)) <= range.1)
            .map(|((copy, at, len), _)| (copy.shared(), at, len));
        let is_buffer = super::host::view_is_buffer(&view, resource.as_ref());
        let null_shape = super::host::NullShape::of(&view, is_buffer);
        let framed = Framed {
            view,
            null_shape,
            slot,
            index: heap.base + slot,
            range,
            stamp,
            resolved,
            #[cfg(feature = "diagnostics")]
            why: crate::nullviews::last(),
        };
        let (framed, position) = self.set.add(heap, framed, resource);
        self.made += 1;
        // A change told while it was made that meets it: its slot is not
        // its set's. (A change told after this look finds it in its set.)
        if SEQ.load(SeqCst) != stamp && met_since(stamp, range) {
            if heap.owner[slot as usize].compare_exchange(self.set.serial, 0, AcqRel, Relaxed).is_ok() {
                bump_slot_gen_raw(heap, slot);
                moved_shared_now();
            }
            count(N::MetWhileMade);
        }
        Ok((framed, position))
    }

    /// A staging slot: one of the thread's, or of a block newly taken.
    fn slot(&mut self, heap: &Heap) -> Option<u32> {
        if let Some(slot) = self.slots.pop() {
            return Some(slot);
        }
        {
            let mut free = heap.free.lock().unwrap_or_else(|e| e.into_inner());
            let n = free.len().min(BLOCK as usize);
            let at = free.len() - n;
            self.slots.extend(free.drain(at..));
        }
        if self.slots.is_empty() {
            let first = heap.next.fetch_add(BLOCK, Relaxed);
            if first.checked_add(BLOCK).is_none_or(|end| end > heap.slots) {
                heap.next.fetch_sub(BLOCK, Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        slots = heap.slots,
                        "staged views: the staged region is full; views are made at single slots of their lists"
                    )
                });
                return None;
            }
            self.slots.extend(first..first + BLOCK);
        }
        self.slots.pop()
    }
}

/// Clears entry `e`'s published key if it still answers `generation`.
fn clear_released_key(e: &Entry, generation: u32) {
    let key = e.key.load(Acquire);
    if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
        bump_slot_gen_index(key as u32);
        moved_table_now();
        count(N::Cleared);
    }
}

/// The title released a resource whose views were table entries
/// (`super::forget`): entry `i`'s view of `generation` answers no more.
/// Called with the view table locked; returns whether entry `i`'s page
/// exists so the caller can retire any kept view after dropping `VIEWS`.
pub(crate) fn forgot(i: u32, generation: u32) -> bool {
    count(N::Releases);
    let guard = TableGuard::enter();
    let Some(e) = entry_made(&guard, i) else {
        return false;
    };
    clear_released_key(e, generation);
    true
}

/// Retires table entry `i`'s kept view for `generation` after `VIEWS` has
/// been dropped. Rechecks `held`'s generation under `e.kept` so a reused
/// slot of a newer generation is preserved, and clears any key published
/// between `VIEWS` unlock and `e.kept` acquisition before clearing `e.view`.
fn forgot_in(
    table: &Table,
    ranged: &std::sync::RwLock<Option<Ranged<u32, u32>>>,
    i: u32,
    generation: u32,
) -> Option<Ended> {
    let guard = TableGuard::enter();
    let (page, e) = table.made_with_page(&guard, i)?;
    let n = i as usize % PAGE;
    let mut held = page.kept[n].lock().unwrap_or_else(|e| e.into_inner());
    if ((held.as_ref()?.key >> 32) as u32 & !KEY_FLAGS_MASK) != generation {
        return None;
    }
    clear_released_key(e, generation);
    e.used.store(0, Relaxed);
    // Its key cleared, then its place: it answers no more, and ends.
    e.view.store(std::ptr::null_mut(), Release);
    page.clear_active(n);
    let kept = held.take()?;
    if kept.range.is_some()
        && let Some(ranged) = ranged.write().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        ranged.remove(i);
    }
    Some(Ended::Kept(kept))
}

/// Retires any kept views for `(entry, generation)` pairs collected while
/// `VIEWS` was held, batching them through [`retire_all`] once `VIEWS` has
/// been dropped.
pub(crate) fn retire_released(entries: &[(u32, u32)]) {
    if entries.is_empty() {
        return;
    }
    let retired: Vec<Ended> = entries
        .iter()
        .filter_map(|&(i, generation)| forgot_in(&TABLE, &RANGED, i, generation))
        .collect();
    if !retired.is_empty() {
        retire_all(retired);
    }
}

/// Whether `view` is one the title made of no resource: a null view of its
/// own. It keeps one for each kind of view a shader declares (shader and
/// unordered views of 1D, 2D, cube or 2D array, and 3D textures and of
/// buffers), and its tables show them where a pass binds nothing.
#[inline(always)]
pub(crate) fn of_nothing(view: &View) -> bool {
    matches!(view, View::Shader(0, _) | View::Unordered(0, ..))
}

/// What a view whose making was refused views, for the report: a shader
/// view of a texture (0) or of a buffer (1), an unordered view of a texture
/// (2) or of a buffer (3), a placed buffer view (4), a placed texture view
/// (5).
fn refused_kind(view: &View) -> usize {
    let buffer = |r: &usize| usize::from(crate::resource::buffer_bytes(*r as This).is_some());
    match view {
        View::Shader(r, _) => buffer(r),
        View::Unordered(r, ..) => 2 + buffer(r),
        View::Placed(_, resource, _) if resource[0] == BUFFER => 4,
        _ => 5,
    }
}

/// The addresses whose changes ([`changed`]) `view` is made again for: the
/// title memory a buffer view's host copy is found by; the address of a
/// placed texture (for the title's texture events, and for
/// `crate::formatviews`: a view in another format there is a view of the
/// texture the host writes there, while one does); none for another view
/// of a texture.
fn range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(1)))
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(len.max(1))))
        }
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            let (data, len) = crate::resource::buffer_bytes(*r as This)?;
            Some((data as u64, (data as u64).saturating_add(len.max(1))))
        }
        _ => None,
    }
}

/// Every [`SWEEP_FRAMES`] frames: lets go of the kept views no list used
/// for [`IDLE_FRAMES`] frames and of those that answer no more, and ends
/// the sets of threads that make views no more. Called before a submission
/// starts, by the thread that submits.
pub(crate) fn sweep() {
    crate::listgate::frame();
    static SWEPT: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = SWEPT.load(Relaxed);
    if frame < last + SWEEP_FRAMES || SWEPT.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let now = frame + 1;
    let idle_limit =
        table_page_idle_limit(crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Tight);
    let mut retired: Vec<Ended> = Vec::new();
    for (table, ranged, let_go, is_placed) in [
        (&TABLE, &RANGED, N::LetGo, false),
        (&PLACED_TABLE, &RANGED_ENTRIES, N::LetGoPlaced, true),
    ] {
        let mut to_unindex: Vec<u32> = Vec::new();
        let mut trim_candidates: Vec<usize> = Vec::new();
        let mut any_moved = false;
        let mut gone_count = 0u64;
        {
            let guard = TableGuard::enter();
            for p in 0..PAGES {
                let Some(page) = table.page_made(&guard, p) else { continue };
                let mut any_active = false;
                for w in 0..PAGE_WORDS {
                    let mut bits = page.active[w].load(Acquire);
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let n = (w << 6) | b;
                        let e = &page.entries[n];
                        let used = e.used.load(Relaxed);
                        if used == 0 {
                            if let Ok(_held) = page.kept[n].try_lock()
                                && e.used.load(Relaxed) == 0
                                && e.key.load(Acquire) == 0
                            {
                                page.clear_active(n);
                            } else {
                                any_active = true;
                            }
                            continue;
                        }
                        let key = e.key.load(Acquire);
                        if key != 0
                            && (used + IDLE_FRAMES >= now || e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_err())
                        {
                            any_active = true;
                            continue;
                        }
                        if key != 0 {
                            bump_slot_gen_index(key as u32);
                            any_moved = true;
                        }
                        // (Busy: a making; looked at again next time.)
                        let Ok(mut held) = page.kept[n].try_lock() else {
                            any_active = true;
                            continue;
                        };
                        if e.key.load(Acquire) != 0 {
                            any_active = true;
                            continue;
                        }
                        e.used.store(0, Relaxed);
                        // Its key cleared, then its place: it answers no more, and
                        // ends.
                        e.view.store(std::ptr::null_mut(), Release);
                        page.clear_active(n);
                        if let Some(kept) = held.take() {
                            gone_count += 1;
                            retired.push(Ended::Kept(kept));
                        }
                        to_unindex.push((p * PAGE + n) as u32);
                    }
                }
                if any_active {
                    if page.idle_since.load(Relaxed) != 0 {
                        page.idle_since.store(0, Relaxed);
                    }
                } else {
                    let since = page.idle_since.load(Relaxed);
                    if since == 0 {
                        page.idle_since.store(now, Relaxed);
                    } else if now.saturating_sub(since) >= idle_limit {
                        trim_candidates.push(p);
                    }
                }
            }
        }
        if !trim_candidates.is_empty() {
            if is_placed {
                // Acquire `NAMED` before `table.write_lock`, matching `named()` lock order.
                if let Ok(named) = NAMED.try_lock() {
                    for p in trim_candidates {
                        if named.as_ref().is_none_or(|n| n.page_live(p) == 0)
                            && table.try_detach_page(p, now, idle_limit)
                        {
                            any_moved = true;
                        }
                    }
                }
            } else {
                for p in trim_candidates {
                    if table.try_detach_page(p, now, idle_limit) {
                        any_moved = true;
                    }
                }
            }
        }
        if any_moved {
            if is_placed {
                moved_placed_now();
            } else {
                moved_table_now();
            }
        }
        if gone_count > 0 {
            count_n(let_go, gone_count);
        }
        if !to_unindex.is_empty()
            && let Some(ranged) = ranged.write().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            for idx in to_unindex {
                ranged.remove(idx);
            }
        }
    }
    if TABLE.has_pending() || PLACED_TABLE.has_pending() {
        let min_active = flush_and_min_active_table_epoch();
        for (table, ranged) in [(&TABLE, &RANGED), (&PLACED_TABLE, &RANGED_ENTRIES)] {
            if !table.has_pending() {
                continue;
            }
            let mut stale_ranged: Vec<u32> = Vec::new();
            table.collect_ready(min_active, &mut retired, &mut stale_ranged);
            if !stale_ranged.is_empty()
                && let Some(ranged) = ranged.write().unwrap_or_else(|e| e.into_inner()).as_mut()
            {
                let guard = TableGuard::enter();
                for idx in stale_ranged {
                    if table.made(&guard, idx).is_none() {
                        ranged.remove(idx);
                    }
                }
            }
        }
    }
    let mut any_shared_moved = false;
    for shared in &SHARED {
        // Fast read-only pre-check avoids exclusive write locks on shards with no idle entries.
        let has_idle = {
            let rd = shared.0.read().unwrap_or_else(|e| e.into_inner());
            rd.as_ref().is_some_and(|m| m.values().any(|v| v.used.load(Relaxed) + IDLE_FRAMES < now))
        };
        if !has_idle {
            continue;
        }
        // (Retired and let go after the locks.)
        let mut unindexed: Vec<Arc<Kept>> = Vec::new();
        if let Some(shared) = shared.0.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let idle: Vec<u64> = shared
                .iter()
                .filter(|(_, view)| view.used.load(Relaxed) + IDLE_FRAMES < now)
                .map(|(key, _)| *key)
                .collect();
            if !idle.is_empty() {
                any_shared_moved = true;
                let mut gone: Vec<Arc<Kept>> = Vec::with_capacity(idle.len());
                gone.extend(idle.iter().filter_map(|key| shared.remove(key)));
                for view in &gone {
                    bump_slot_gen_slot(view.staged.slot);
                }
                if gone.iter().any(|view| view.range.is_some())
                    && let Some(ranged) = RANGED_PLACED.write().unwrap_or_else(|e| e.into_inner()).as_mut()
                {
                    unindexed.extend(gone.iter().filter(|view| view.range.is_some()).filter_map(|view| ranged.remove(view.key)));
                }
                count_n(N::LetGoPlaced, gone.len() as u64);
                retired.extend(gone.into_iter().map(Ended::Kept));
            }
        }
        drop(unindexed);
    }
    if any_shared_moved {
        // Invalidate `STAGE_TLS` shared cache before retiring any `SHARED` entries.
        moved_shared_now();
    }
    if !retired.is_empty() {
        retire_all(retired);
    }
    // Threads that make views of per-frame memory no more: their sets end.
    // Release the registry before locking a mine or dropping its last strong
    // reference: a worker can exit while the sweep holds that reference.
    let mines = {
        let mut registry = MINES.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(registry.len());
        registry.retain(|entry| {
            if let Some(mine) = entry.upgrade() {
                live.push(mine);
                true
            } else {
                false
            }
        });
        live
    };
    for mine in mines {
        let Ok(mut mine) = mine.try_lock() else { continue };
        if frame >= mine.framed_in + 4 * SWEEP_FRAMES {
            mine.next_set(frame);
        }
    }
    super::bound::tick();
}

/// What [`carry`] made of a placed buffer view named whole in its record,
/// at the title's call: bytes of the fed heap, or why not.
#[derive(Clone, Copy)]
pub(crate) enum Way {
    /// Bytes of the fed heap: the record carries their place and no view
    /// is made.
    Bytes,
    /// Made as a view: typed; unordered access; its buffer or bytes not
    /// wholly in the fed heap (outside the graphics heap, or no heap fed).
    Typed,
    Unordered,
    Outside,
}

/// The counts of [`Way`]. The title's recording threads make tens of
/// thousands of these views a frame: each thread counts for itself and adds
/// to the totals [`ways::TOGETHER`] at a time (a report is short of what
/// threads still hold), and only where a report is printed (a diagnostics
/// build, or with the card's time, `crate::cardzones::times`), as
/// `crate::tablefill` counts.
pub(crate) mod ways {
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Way;

    const N: usize = Way::Outside as usize + 1;
    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

    struct Local {
        counts: [Cell<u64>; N],
        adds: Cell<u32>,
    }

    thread_local! {
        static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; N], adds: Cell::new(0) } };
    }

    /// A thread's counts go to the totals after this many.
    pub(crate) const TOGETHER: u32 = 256;

    #[cold]
    #[inline(never)]
    fn add_slow(way: Way) {
        LOCAL.with(|l| {
            let c = &l.counts[way as usize];
            c.set(c.get() + 1);
            l.adds.set(l.adds.get() + 1);
            if l.adds.get() == TOGETHER {
                l.adds.set(0);
                for (total, mine) in TOTAL.iter().zip(&l.counts) {
                    match mine.replace(0) {
                        0 => {}
                        v => {
                            total.fetch_add(v, Relaxed);
                        }
                    }
                }
            }
        });
    }

    #[inline(always)]
    pub(crate) fn add(way: Way) {
        if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
            return;
        }
        add_slow(way);
    }

    /// The counts since the last call with `seen`, per frame, as text.
    fn text(seen: &Mutex<[u64; N]>, frames: f64) -> String {
        let v: [f64; N] = {
            let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
            std::array::from_fn(|i| {
                let now = TOTAL[i].load(Relaxed);
                let n = now.wrapping_sub(seen[i]);
                seen[i] = now;
                n as f64 / frames.max(1.0)
            })
        };
        let at = |w: Way| v[w as usize];
        format!(
            "{:.0} of bytes of the fed heap, no view made (their records carry the bytes' place); made as views: {:.0} \
             typed, {:.0} unordered, {:.0} outside the fed heap",
            at(Way::Bytes),
            at(Way::Typed),
            at(Way::Unordered),
            at(Way::Outside),
        )
    }

    /// The diagnostics report's line.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn line(frames: f64) {
        static SEEN: Mutex<[u64; N]> = Mutex::new([0; N]);
        tracing::debug!("  placed buffer views at the title's making per frame: {}", text(&SEEN, frames));
    }

    /// Behind the report of the card's time (`LARP_CARD_TIMES`): the
    /// counts since the last report, `frames` being the frames of that time.
    pub(crate) fn report(frames: f64) {
        static SEEN: Mutex<[u64; N]> = Mutex::new([0; N]);
        tracing::info!(
            "placed buffer views at the title's making (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
            text(&SEEN, frames)
        );
    }
}

/// Counts for the report (diagnostics builds; nothing otherwise).
#[derive(Clone, Copy)]
#[allow(dead_code)]
enum N {
    /// Kept views made: table entries' buffer views, their texture views,
    /// placed buffer views, placed texture views (kept by address); the
    /// title's null views.
    Made = 0,
    Nulls = 4,
    /// Not staged: no staging slot free; the view's making refused, by
    /// what it views ([`refused_kind`]).
    Direct = 5,
    Refused = 6,
    /// The record names no view (any more); a kept view of placed memory
    /// found at a use with a change having met it.
    Gone = 12,
    Stale = 13,
    /// Changes and releases told; views they cleared; views met by a
    /// change while they were made.
    Releases = 14,
    Cleared = 15,
    MetWhileMade = 16,
    /// Let go by the sweep: kept views of the table, of placed memory.
    LetGo = 17,
    LetGoPlaced = 18,
    /// Views of per-frame memory: made at the title's making, its record
    /// carrying the slot; found and made at a bind (none carried); sets
    /// begun.
    Carried = 19,
    FallbackFound = 20,
    FallbackMade = 21,
    Sets = 22,
    /// Placed buffer views made, by [`memory_class`]: kept, carried.
    PlacedClass = 23,
    CarriedClass = 26,
    /// What the changes told looked at: kept views of the table with a
    /// range, views of per-frame memory; changes outside the memory of
    /// every view of per-frame memory; views kept by address and entries
    /// of placed textures with a range; the size classes of the range
    /// indexes searched (a class none of
    /// whose blocks a change touches is not).
    Looked = 29,
    LookedFramed = 30,
    PastFrames = 31,
    LookedPlaced = 32,
    Searched = 33,
    /// Entries of [`PLACED_TABLE`]: given at a view's write, a write of a
    /// record that had one, ended at their texture's leaving; binds of a
    /// record whose entry had ended.
    Named = 34,
    NamedAgain = 35,
    NamedEnded = 36,
    NamedGone = 37,
    /// Of those given or written again: views of pieces of streamed
    /// buffers.
    NamedPieces = 38,
    /// Ended and waiting for the lists that may name them ([`retire`]):
    /// kept views, sets of views of per-frame memory.
    EndedViews = 39,
    EndedSets = 40,
    /// Views kept by address a change met at its event ([`changed`]): each
    /// moved [`MOVED`].
    MetPlaced = 41,
    End = 42,
}

#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; N::End as usize] = [const { AtomicU64::new(0) }; N::End as usize];

fn count(n: impl Into<usize>) {
    count_n(n, 1);
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_n(n: impl Into<usize>, by: u64) {
    #[cfg(feature = "diagnostics")]
    COUNTS[n.into()].fetch_add(by, Relaxed);
}

impl From<N> for usize {
    fn from(n: N) -> usize {
        n as usize
    }
}

impl std::ops::Add<usize> for N {
    type Output = usize;
    fn add(self, k: usize) -> usize {
        self as usize + k
    }
}

/// The report's lines (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    super::host::shifts_line(frames);
    super::shapes_line(frames);
    super::records_line(frames);
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let per = |n: usize| c[n] as f64 / frames;
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let changes = SEQ.load(Relaxed);
    let changes = changes - SEEN.swap(changes, Relaxed);
    let (mut kept, mut kept_named) = (0, 0);
    {
        let guard = TableGuard::enter();
        for p in 0..PAGES {
            if let Some(page) = TABLE.page_made(&guard, p) {
                kept += page.entries.iter().filter(|e| e.key.load(Relaxed) != 0).count();
            }
            if let Some(page) = PLACED_TABLE.page_made(&guard, p) {
                kept_named += page.entries.iter().filter(|e| e.key.load(Relaxed) != 0).count();
            }
        }
    }
    let named = NAMED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |n| n.by_record.len());
    tracing::debug!(
        "  entries of views of placed memory whose end is told (placed textures, mip handles, pieces of streamed \
         buffers) per frame: {:.1} given at a view's write and {:.1} writes of a record that had one ({:.1} of both \
         views of pieces), {:.1} ended at the leaving of what they view, {:.1} binds of a record whose entry had \
         ended (named by its words); now {named} entries, {kept_named} with a kept view",
        per(N::Named.into()),
        per(N::NamedAgain.into()),
        per(N::NamedPieces.into()),
        per(N::NamedEnded.into()),
        per(N::NamedGone.into()),
    );
    // The views kept by address, by what they view and where: these are
    // the ones a bind still searches for ([`take_placed`]).
    {
        let mut views: Vec<(bool, bool, Option<u64>, [bool; 3])> = Vec::new();
        let mut in_pieces = 0u32;
        for shared in &SHARED {
            if let Some(shared) = shared.0.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
                views.extend(shared.values().map(|k| {
                    let texture = super::host::is_texture_view(&k.view);
                    let unordered = matches!(k.view, View::Placed(true, ..));
                    let copy = match &k.fast {
                        KeptFast::Buffer { shadow, .. } => Some([shadow.window(), shadow.owned(), shadow.fed()]),
                        _ => None,
                    };
                    (texture, unordered, k.range.map(|r| r.0), copy.unwrap_or([false; 3]))
                }));
            }
        }
        let [mut textures, mut unordered, mut in_buffer, mut window, mut owned, mut fed, mut unresolved] = [0u32; 7];
        for (texture, is_unordered, at, [is_window, is_owned, is_fed]) in &views {
            textures += u32::from(*texture);
            unordered += u32::from(*is_unordered);
            in_buffer += u32::from(at.is_some_and(|at| crate::shadow::extent(at).is_some()));
            in_pieces += u32::from(at.is_some_and(|at| crate::pieces::holds(at, 1)));
            window += u32::from(*is_window);
            owned += u32::from(*is_owned);
            fed += u32::from(*is_fed);
            unresolved += u32::from(!(*is_window || *is_owned || *is_fed) && !*texture);
        }
        tracing::debug!(
            "  views kept by address now (a bind searches for each): {} in all, {textures} of textures, {unordered} \
             unordered; {in_buffer} begin inside a title buffer registered at its address, {in_pieces} in the range of \
             the streamed buffers' pieces; by their host copy: \
             {window} a window of memory outside buffers, {owned} a buffer the GPU owns, {fed} the fed heap's, \
             {unresolved} of buffers with another copy or none resolved",
            views.len()
        );
    }
    let ranged = RANGED.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, Ranged::len);
    let ranged_placed = RANGED_PLACED.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, Ranged::len);
    let placed: usize =
        SHARED.iter().map(|m| m.0.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashMap::len)).sum();
    let (taken, back, slots) = heap().map_or((0, 0, 0), |h| {
        (h.next.load(Relaxed), h.free.lock().unwrap_or_else(|e| e.into_inner()).len(), h.slots)
    });
    let refused: u64 = c[N::Refused as usize..N::Refused as usize + 6].iter().sum();
    tracing::debug!(
        "  staged views per frame: {:.0} kept views made (table entries' buffer views {:.0} and texture views {:.0}, \
         placed buffer views {:.0} and placed texture views {:.0} kept by address, the title's null views {:.0}), {:.0} \
         made at a single slot (no staging slot), {:.0} refused by their making (shader views of textures {:.0} and of \
         buffers {:.0}, unordered views of textures {:.0} and of buffers {:.0}, placed buffer views {:.0}, placed \
         texture views {:.0}), {:.0} records naming no view; {:.1} changes and {:.1} releases of resources with views \
         told ({:.1} of the changes outside the memory of all views of per-frame memory; the changes searched {:.1} size \
         classes of the kept views' ranges and looked at {:.1} \
         kept views of table entries, {:.1} kept by address and {:.1} views of per-frame memory), {:.1} staged views \
         they cleared at the event and {:.1} kept by address they met at the event, {:.1} met by one while made, {:.1} \
         kept by address found met at a use; let go {:.1} \
         kept views of table entries and {:.1} kept by address (idle {IDLE_FRAMES} frames, or cleared); now {kept} kept \
         views of table entries ({ranged} with a range), {placed} kept by address ({ranged_placed} with a range), {taken} of \
         {slots} staging slots handed out ({back} given back)",
        per(N::Made + 0) + per(N::Made + 1) + per(N::Made + 2) + per(N::Made + 3) + per(N::Nulls.into()),
        per(N::Made + 0),
        per(N::Made + 1),
        per(N::Made + 2),
        per(N::Made + 3),
        per(N::Nulls.into()),
        per(N::Direct.into()),
        refused as f64 / frames,
        per(N::Refused + 0),
        per(N::Refused + 1),
        per(N::Refused + 2),
        per(N::Refused + 3),
        per(N::Refused + 4),
        per(N::Refused + 5),
        per(N::Gone.into()),
        changes as f64 / frames,
        per(N::Releases.into()),
        per(N::PastFrames.into()),
        per(N::Searched.into()),
        per(N::Looked.into()),
        per(N::LookedPlaced.into()),
        per(N::LookedFramed.into()),
        per(N::Cleared.into()),
        per(N::MetPlaced.into()),
        per(N::MetWhileMade.into()),
        per(N::Stale.into()),
        per(N::LetGo.into()),
        per(N::LetGoPlaced.into()),
    );
    let [alive, _, given_back, given] = SETS.each_ref().map(|n| n.load(Relaxed));
    let held: usize = {
        let open: Vec<Arc<FrameSet>> =
            OPEN_SETS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
        open.iter().map(|set| set.len()).sum()
    };
    tracing::debug!(
        "  views of per-frame memory per frame (placed buffer views in the title's graphics heap, in a slot of a \
         thread's set for the frame): {:.0} made at the title's making of the view, its record carrying the slot (in \
         the transient pool {:.0}, elsewhere in the graphics heap {:.0}); {:.0} made at a bind (no slot carried, or one \
         a change met) and {:.0} found again so; placed buffer views kept by address, by where their memory lies: \
         transient pool {:.0}, elsewhere in the graphics heap {:.0}, anywhere else {:.0}; {:.1} sets begun; now \
         {alive} sets not ended with {held} slots; since the start {given_back} sets given back with {given} slots",
        per(N::Carried.into()),
        per(N::CarriedClass + 0),
        per(N::CarriedClass + 1),
        per(N::FallbackMade.into()),
        per(N::FallbackFound.into()),
        per(N::PlacedClass + 0),
        per(N::PlacedClass + 1),
        per(N::PlacedClass + 2),
        per(N::Sets.into()),
    );
    let (waiting, live, oldest, serial) = {
        let order = ORDER.lock().unwrap_or_else(|e| e.into_inner());
        (order.ended.len(), order.live.len(), order.live.first().copied(), order.serial)
    };
    let oldest = oldest.map_or_else(|| "none".to_owned(), |first| format!("made live {} lists ago", serial - first));
    static SERIAL_SEEN: AtomicU64 = AtomicU64::new(0);
    let made_live = serial - SERIAL_SEEN.swap(serial, Relaxed);
    tracing::debug!(
        "  the order of lists (staged views are given back only when no list that may name them is live) per frame: \
         {:.0} lists made live, {:.0} kept views and {:.1} sets of views of per-frame memory ended; now {waiting} \
         wait, {live} lists are live, the oldest {oldest}",
        made_live as f64 / frames,
        per(N::EndedViews.into()),
        per(N::EndedSets.into()),
    );
    ways::line(frames);
}

#[cfg(test)]
mod ranged_tests {
    use super::Ranged;

    #[test]
    fn ranged_mask_and_envelope_match_all_overlaps() {
        let mut r: Ranged<u32, u32> = Ranged::default();
        assert_eq!(r.meeting(0, 100, |_, _| panic!("empty")).0, 0);

        r.insert(1, 10, 0x1000, 0x1040);
        r.insert(2, 20, 0x2000, 0x3000);
        r.insert(3, 30, 0x10_0000, 0x10_0001);
        assert_eq!(r.min_start, 0x1000);
        assert_eq!(r.max_end, 0x10_0001);
        assert_ne!(r.non_empty_mask, 0);

        // Disjoint outside envelope returns immediately with zero work.
        assert_eq!(r.meeting(0, 0x1000, |_, _| panic!("before min")), (0, 0));
        assert_eq!(r.meeting(0x10_0001, 0x20_0000, |_, _| panic!("after max")), (0, 0));

        // Exact hits inside envelope.
        let mut hits = Vec::new();
        r.meeting(0x1020, 0x1021, |k, &v| hits.push((k, v)));
        assert_eq!(hits, vec![(1, 10)]);

        hits.clear();
        r.meeting(0x10_0000, 0x10_0001, |k, &v| hits.push((k, v)));
        assert_eq!(hits, vec![(3, 30)]);

        // Removal clears class bit and resets envelope once empty.
        assert_eq!(r.remove(1), Some(10));
        assert_eq!(r.remove(2), Some(20));
        assert_eq!(r.remove(3), Some(30));
        assert_eq!(r.non_empty_mask, 0);
        assert_eq!(r.min_start, u64::MAX);
        assert_eq!(r.max_end, 0);
    }

    #[test]
    fn stage_tls_cache_invalidates_per_domain_and_frame_bucket() {
        use super::{
            FED_HELD_READ, KIND_SHIFT, Kept, LIST_STEADY_TEX, MIP, OF_NOTHING, PLACED, StageTlsCache, TEXTURE,
        };
        let mut cache = StageTlsCache::new_boxed();
        let dummy_table = 0x1000usize as *const Kept;
        let dummy_placed = 0x2000usize as *const Kept;
        let dummy_alt = 0x3000usize as *const Kept;
        let table_words = (7u64 << 32) | 42u64;
        let placed_words = (u64::from((PLACED << KIND_SHIFT) | 3) << 32) | 99u64;
        let mip_words = (u64::from((MIP << KIND_SHIFT) | 5) << 32) | 123u64;
        let m0 = [10u64, 20, 30];

        // `put_quick` populates index + all 4 flag bits without requiring `kept` (`null`), then `put_kept` upgrades it.
        let tflags = TEXTURE | OF_NOTHING;
        cache.put_quick(m0, 0, table_words, 1234, tflags);
        let (qidx, qflags, qkept) = cache.get(m0, 0, table_words).expect("quick hit");
        assert_eq!(qidx, 1234);
        assert_eq!(qflags, tflags);
        assert!(qkept.is_null());

        cache.put_kept(m0, 0, table_words, 1234, tflags, dummy_table);
        let (kidx, kflags, kkept) = cache.get(m0, 0, table_words).expect("upgraded kept hit");
        assert_eq!(kidx, 1234);
        assert_eq!(kflags, tflags);
        assert_eq!(kkept, dummy_table);

        // Repeat `put_quick` on an existing entry preserves its `kept` pointer.
        cache.put_quick(m0, 0, table_words, 1234, tflags);
        assert_eq!(cache.get(m0, 0, table_words).expect("preserved kept").2, dummy_table);

        // `PLACED`, `MIP`, and `SHARED` coexist cleanly with `TABLE` keys and preserve all 4 flag bits.
        cache.put_kept(m0, 0, placed_words, 5678, FED_HELD_READ, dummy_placed);
        cache.put_quick(m0, 0, mip_words, 9101, TEXTURE | LIST_STEADY_TEX);
        cache.put_shared(m0, 0, placed_words, dummy_placed);
        let (pidx, pflags, pkept) = cache.get(m0, 0, placed_words).expect("PLACED hit");
        assert_eq!(pidx, 5678);
        assert_eq!(pflags, FED_HELD_READ);
        assert_eq!(pkept, dummy_placed);
        let (midx, mflags, mkept) = cache.get(m0, 0, mip_words).expect("MIP quick hit");
        assert_eq!(midx, 9101);
        assert_eq!(mflags, TEXTURE | LIST_STEADY_TEX);
        assert!(mkept.is_null());
        assert_eq!(cache.get_shared(m0, 0, placed_words), Some(dummy_placed));

        // Domain isolation: bumping `PLACED` invalidates PLACED/MIP ONLY; TABLE and SHARED survive!
        let m_placed = [10, 21, 30];
        assert!(cache.get(m_placed, 0, table_words).is_some(), "PLACED churn must NOT wipe TABLE TLS");
        assert_eq!(cache.get_shared(m_placed, 0, placed_words), Some(dummy_placed), "PLACED churn must NOT wipe SHARED TLS");
        assert!(cache.get(m_placed, 0, placed_words).is_none(), "PLACED bump invalidates PLACED");
        assert!(cache.get(m_placed, 0, mip_words).is_none(), "PLACED bump invalidates MIP");

        // Re-populate PLACED; bumping `SHARED` invalidates SHARED ONLY; TABLE and PLACED survive!
        cache.put_kept(m_placed, 0, placed_words, 5678, FED_HELD_READ, dummy_placed);
        let m_shared = [10, 21, 31];
        assert!(cache.get(m_shared, 0, table_words).is_some(), "SHARED churn must NOT wipe TABLE TLS");
        assert!(cache.get(m_shared, 0, placed_words).is_some(), "SHARED churn must NOT wipe PLACED TLS");
        assert_eq!(cache.get_shared(m_shared, 0, placed_words), None, "SHARED bump invalidates SHARED");

        // Re-populate SHARED; bumping `TABLE` invalidates TABLE ONLY; PLACED and SHARED survive!
        cache.put_shared(m_shared, 0, placed_words, dummy_placed);
        let m_table = [11, 21, 31];
        assert!(cache.get(m_table, 0, table_words).is_none(), "TABLE bump invalidates TABLE");
        assert!(cache.get(m_table, 0, placed_words).is_some(), "TABLE churn must NOT wipe PLACED TLS");
        assert_eq!(cache.get_shared(m_table, 0, placed_words), Some(dummy_placed), "TABLE churn must NOT wipe SHARED TLS");

        // 2-way set-associative conflict immunity & LRU eviction within TABLE domain.
        cache.put_kept(m_table, 0, table_words, 1234, tflags, dummy_table);
        let target_set = StageTlsCache::set_idx(table_words);
        let mut same_set = Vec::new();
        for k in 1u64..100_000 {
            let w = (1u64 << 32) | k;
            if w != table_words && StageTlsCache::set_idx(w) == target_set {
                same_set.push(w);
                if same_set.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(same_set.len(), 2);
        cache.put_kept(m_table, 0, same_set[0], 2222, 0, dummy_alt);
        assert!(cache.get(m_table, 0, table_words).is_some(), "way 0 survives 1 colliding key");
        assert!(cache.get(m_table, 0, same_set[0]).is_some(), "way 1 coexists with way 0");
        let _ = cache.get(m_table, 0, table_words);
        cache.put_quick(m_table, 0, same_set[1], 3333, TEXTURE);
        assert!(cache.get(m_table, 0, table_words).is_some(), "MRU way survives 3rd colliding key");
        assert!(cache.get(m_table, 0, same_set[1]).is_some(), "newly inserted 3rd colliding key hits");
        assert!(cache.get(m_table, 0, same_set[0]).is_none(), "LRU way was evicted");

        assert!(cache.get(m_table, 0, (8u64 << 32) | 42u64).is_none(), "generation mismatch must miss");
        // 2-frame bucket advance invalidates all 3 domains.
        assert!(cache.get(m_table, 2, table_words).is_none(), "2-frame bucket advance invalidates TABLE");
        assert!(cache.get(m_table, 2, placed_words).is_none(), "2-frame bucket advance invalidates PLACED");
        assert_eq!(cache.get_shared(m_table, 2, placed_words), None, "2-frame bucket advance invalidates SHARED");

        // Epoch u32 wraparound clears sets and shared cache cleanly without aliasing stale entries.
        cache.put_kept(m_table, 2, table_words, 1234, tflags, dummy_table);
        cache.put_shared(m_table, 2, placed_words, dummy_placed);
        cache.table_epoch = u32::MAX;
        cache.shared_epoch = u32::MAX;
        let m_wrap = [12, 21, 32];
        assert!(cache.get(m_wrap, 2, table_words).is_none(), "u32 table_epoch wrap must clear sets");
        assert_eq!(cache.get_shared(m_wrap, 2, placed_words), None, "u32 shared_epoch wrap must clear shared");
        assert_eq!(cache.table_epoch, 1);
        assert_eq!(cache.shared_epoch, 1);
    }

    #[test]
    fn carried_check_is_nonzero_bit_sensitive_and_nonlinear() {
        use super::carried_check;
        let zero = carried_check(0, 0, 0, 0, 0, 0);
        assert_ne!(zero, 0);
        assert_eq!(zero & 1, 1);

        let base = carried_check(17, 42, 0x1234_5678, 0x9ABC_DEF0, 0x55AA_33CC, 0xFFFF_FC03);
        assert_eq!(base & 1, 1);
        // Flipping any single bit across all 6 words must change the digest.
        for bit in 0..32u32 {
            let m = 1u32 << bit;
            assert_ne!(carried_check(17 ^ m, 42, 0x1234_5678, 0x9ABC_DEF0, 0x55AA_33CC, 0xFFFF_FC03), base);
            assert_ne!(carried_check(17, 42 ^ m, 0x1234_5678, 0x9ABC_DEF0, 0x55AA_33CC, 0xFFFF_FC03), base);
            assert_ne!(carried_check(17, 42, 0x1234_5678 ^ m, 0x9ABC_DEF0, 0x55AA_33CC, 0xFFFF_FC03), base);
            assert_ne!(carried_check(17, 42, 0x1234_5678, 0x9ABC_DEF0 ^ m, 0x55AA_33CC, 0xFFFF_FC03), base);
            assert_ne!(carried_check(17, 42, 0x1234_5678, 0x9ABC_DEF0, 0x55AA_33CC ^ m, 0xFFFF_FC03), base);
            assert_ne!(carried_check(17, 42, 0x1234_5678, 0x9ABC_DEF0, 0x55AA_33CC, 0xFFFF_FC03 ^ m), base);
        }
        // Non-linearity check: f(a) ^ f(b) ^ f(0) != f(a ^ b).
        let fa = carried_check(1, 0, 0x100, 0, 0, 0);
        let fb = carried_check(2, 0, 0x200, 0, 0, 0);
        let fab = carried_check(3, 0, 0x300, 0, 0, 0);
        assert_ne!(fa ^ fb ^ zero, fab);
    }

    #[test]
    fn domain_moved_and_slot_gen_stay_isolated_and_odd() {
        use super::{moved, moved_domains, moved_placed_now, moved_shared_now, moved_table_now};
        use std::sync::atomic::{AtomicU32, Ordering};

        // Per-slot generation starts at 1, increments by +2, stays odd and non-zero across u32 wrap.
        let slot_gen = AtomicU32::new(1);
        assert_eq!(slot_gen.fetch_add(2, Ordering::Release), 1);
        assert_eq!(slot_gen.load(Ordering::Acquire), 3);
        slot_gen.store(u32::MAX, Ordering::Release);
        let prev = slot_gen.fetch_add(2, Ordering::Release);
        assert_eq!(prev, u32::MAX);
        assert_eq!(slot_gen.load(Ordering::Acquire), 1);

        // Domain-split MOVED counters advance independently while `moved()` reflects their sum.
        let before = moved_domains();
        moved_table_now();
        let after_t = moved_domains();
        assert!(after_t[0] > before[0]);
        assert_eq!(after_t[1], before[1]);
        assert_eq!(after_t[2], before[2]);

        moved_placed_now();
        let after_p = moved_domains();
        assert_eq!(after_p[0], after_t[0]);
        assert!(after_p[1] > after_t[1]);
        assert_eq!(after_p[2], after_t[2]);

        moved_shared_now();
        let after_s = moved_domains();
        assert_eq!(after_s[0], after_p[0]);
        assert_eq!(after_s[1], after_p[1]);
        assert!(after_s[2] > after_p[2]);
        assert_eq!(moved(), after_s[0].wrapping_add(after_s[1]).wrapping_add(after_s[2]));
    }

    #[test]
    fn taken_resolve_and_has_texture_include_unordered_textures() {
        use super::{DOMAIN_TABLE, Found, Kept, KeptFast, Shows, Staged, StagedResolved, Taken, View};
        use crate::descriptor::host::{NullShape, TextureSide, TextureUse};
        use std::mem::ManuallyDrop;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        let make = |view: View, is_texture: bool, has_tex_use: bool| {
            let texture = has_tex_use.then(|| TextureUse {
                placed: None,
                side: TextureSide::default(),
            });
            ManuallyDrop::new(Kept {
                key: 1,
                index: 1007,
                flags: 0,
                fast: KeptFast::None,
                stamp: 0,
                is_texture,
                has_texture: has_tex_use,
                _pad0: [0; 6],
                texture,
                view,
                staged: Staged {
                    slot: 7,
                    index: 1007,
                    null_shape: NullShape::TexSrv2D,
                    resource: None,
                    #[cfg(feature = "diagnostics")]
                    why: 0,
                },
                range: None,
                used: AtomicU64::new(0),
                met: AtomicBool::new(false),
            })
        };

        // View::Unordered texture UAV: `is_texture == false` (SRV-only), `texture == Some`.
        // Must resolve as `StagedResolved::Texture { texture: Some(_) }` and report `has_texture() == true`.
        let uav_tex = make(View::Unordered(0x1234, 0, None), false, true);
        let taken_uav = Taken {
            shows: Shows::Kept(&*uav_tex as *const Kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_TABLE,
        };
        assert!(!taken_uav.is_texture());
        assert!(taken_uav.has_texture());
        assert!(matches!(
            taken_uav.resolve(),
            StagedResolved::Texture { texture: Some(_), .. }
        ));

        // SRV texture without cached TextureUse (`is_texture == true`, `texture == None`).
        let srv_tex = make(View::Shader(0x5678, None), true, false);
        let taken_srv = Taken {
            shows: Shows::Kept(&*srv_tex as *const Kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_TABLE,
        };
        assert!(taken_srv.has_texture());
        assert!(matches!(
            taken_srv.resolve(),
            StagedResolved::Texture { texture: None, .. }
        ));

        // Non-texture entry without resolved buffer falls into `StagedResolved::Other`.
        let other = make(View::Unordered(0, 0, None), false, false);
        let taken_other = Taken {
            shows: Shows::Kept(&*other as *const Kept),
            found: Found::Table,
            made: false,
            domain: DOMAIN_TABLE,
        };
        assert!(!taken_other.has_texture());
        assert!(matches!(taken_other.resolve(), StagedResolved::Other { .. }));
    }

    #[test]
    fn kept_layout_and_touch_monotonic_and_frame_now() {
        use super::{Entry, Kept, KeptFast, StageLookupCtx, now, touch};
        use crate::descriptor::host::{TextureSide, TextureUse};
        use std::mem::{align_of, offset_of, size_of};
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        assert_eq!(align_of::<Kept>(), 64);
        assert_eq!(size_of::<KeptFast>(), 32);
        assert!(offset_of!(Kept, key) + size_of::<u64>() <= 64);
        assert!(offset_of!(Kept, index) + size_of::<u32>() <= 64);
        assert!(offset_of!(Kept, fast) + size_of::<KeptFast>() <= 64);
        assert!(offset_of!(Kept, stamp) + size_of::<u64>() <= 64);
        assert_eq!(offset_of!(Kept, texture), 64);
        assert_eq!(size_of::<Option<TextureUse>>(), size_of::<TextureUse>());
        assert_eq!(offset_of!(TextureUse, side), 0);
        assert_eq!(offset_of!(TextureSide, copy), 0);
        assert!(offset_of!(Kept, texture) + size_of::<TextureSide>() <= 128);
        assert!(offset_of!(Kept, view) >= 128);
        assert!(offset_of!(Kept, used) >= 384);
        assert!(offset_of!(Kept, met) >= 384);
        assert_ne!(offset_of!(Kept, used) / 64, offset_of!(Kept, key) / 64);
        assert_ne!(offset_of!(Kept, used) / 64, offset_of!(Kept, texture) / 64);
        assert!(size_of::<Kept>() <= 448);
        assert_eq!(size_of::<Entry>(), 32);
        assert_eq!(align_of::<Entry>(), 32);
        assert_eq!(offset_of!(Entry, key), 0);
        assert_eq!(offset_of!(Entry, view), 8);
        assert_eq!(offset_of!(Entry, used), 16);

        // `touch` advances monotonically and never rewinds to an older overlapping frame.
        let used = AtomicU64::new(0);
        touch(&used, 5);
        assert_eq!(used.load(Relaxed), 5);
        touch(&used, 4);
        assert_eq!(used.load(Relaxed), 5);
        touch(&used, 5);
        assert_eq!(used.load(Relaxed), 5);
        touch(&used, 9);
        assert_eq!(used.load(Relaxed), 9);

        // `StageLookupCtx::frame_now` matches `now()` (`frame + 1`, never 0)
        // and `Option<StageLookupCtx>` stays 64 bytes with 16-byte ABI alignment.
        assert_eq!(size_of::<StageLookupCtx>(), 64);
        assert_eq!(align_of::<StageLookupCtx>(), 16);
        assert_eq!(size_of::<Option<StageLookupCtx>>(), 64);
        let ctx = StageLookupCtx::capture([0; 3]);
        assert!(ctx.frame_now.get() >= 1);
        assert_eq!(ctx.frame_now.get(), now());
    }

    #[test]
    fn place_entries_and_table_page_bitset_round_trip() {
        use super::{PlaceEntries, TablePage};
        use std::sync::atomic::Ordering::Acquire;

        let mut pe = PlaceEntries::One((1, 0x11));
        pe.push((2, 0x22));
        let mut out = Vec::new();
        pe.for_each(|x| out.push(x));
        assert_eq!(out, vec![(1, 0x11), (2, 0x22)]);

        let page = TablePage::new_boxed();
        page.mark_active(0);
        page.mark_active(63);
        page.mark_active(64);
        page.mark_active(4095);
        assert_eq!(page.active[0].load(Acquire), 1 | (1u64 << 63));
        assert_eq!(page.active[1].load(Acquire), 1);
        assert_eq!(page.active[63].load(Acquire), 1u64 << 63);
        page.clear_active(63);
        assert_eq!(page.active[0].load(Acquire), 1);
    }

    #[test]
    fn named_by_place_chunk_index_handles_exact_small_and_large_ranges() {
        use super::{Named, PLACE_CHUNK_SHIFT, PLACE_COUNT, PlaceEntries, left_one};
        use std::sync::atomic::Ordering::Acquire;

        let mut n = Named::default();
        let before_count = PLACE_COUNT.load(Acquire);
        let add_place = |n: &mut Named, place: u64, entry: (u32, u64)| {
            n.by_record.insert(entry.1, (entry.0, 1));
            match n.by_place.entry(place) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(PlaceEntries::One(entry));
                    n.by_chunk.entry(place >> PLACE_CHUNK_SHIFT).or_default().push(place);
                    PLACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    o.get_mut().push(entry);
                }
            }
        };

        let p0 = 0x1_0000_1000u64;
        let p1 = 0x1_0004_2000u64; // next 256 KiB chunk
        let p2 = 0x1_0008_3000u64;
        let p3 = 0x1_0800_4000u64; // >16 MiB away (triggers large-range chunk scan)
        let p4 = 0x2_0000_5000u64; // survives
        add_place(&mut n, p0, (0, 0xA0));
        add_place(&mut n, p0, (1, 0xA1)); // second entry at same address
        add_place(&mut n, p1, (2, 0xA2));
        add_place(&mut n, p2, (3, 0xA3));
        add_place(&mut n, p3, (4, 0xA4));
        add_place(&mut n, p4, (5, 0xA5));
        assert_eq!(n.by_place.len(), 5);

        // Exact-point removal retires both entries at p0 and cleans its chunk.
        left_one(&mut n, p0, p0 + 1);
        assert!(!n.by_place.contains_key(&p0));
        assert!(!n.by_record.contains_key(&0xA0));
        assert!(!n.by_record.contains_key(&0xA1));
        assert!(!n.by_chunk.contains_key(&(p0 >> PLACE_CHUNK_SHIFT)));

        // Small range removal (<= 64 chunks): removes p1 only.
        left_one(&mut n, p1 - 0x1000, p1 + 0x1000);
        assert!(!n.by_place.contains_key(&p1));
        assert!(n.by_place.contains_key(&p2));

        // Large range removal (> 64 chunks = > 16 MiB): removes p2 and p3, leaves p4.
        left_one(&mut n, 0x1_0000_0000, 0x1_1000_0000);
        assert!(!n.by_place.contains_key(&p2));
        assert!(!n.by_place.contains_key(&p3));
        assert!(n.by_place.contains_key(&p4));
        assert_eq!(n.by_place.len(), 1);

        // Clean up p4 so global `PLACE_COUNT` returns to its starting value.
        left_one(&mut n, p4, p4 + 1);
        assert!(n.by_place.is_empty());
        assert!(n.by_chunk.is_empty());
        assert_eq!(PLACE_COUNT.load(Acquire), before_count);
    }

    static TABLE_EPOCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn table_page_trim_respects_idle_window_pressure_and_epoch_pin() {
        use super::{
            Ended, TABLE_PAGE_IDLE_FRAMES, TABLE_PAGE_IDLE_PRESSURE_FRAMES, Table, TableGuard,
            flush_and_min_active_table_epoch, table_page_idle_limit,
        };
        use std::sync::atomic::Ordering::{Acquire, Release};

        let _serial = TABLE_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(table_page_idle_limit(false), TABLE_PAGE_IDLE_FRAMES);
        assert_eq!(table_page_idle_limit(true), TABLE_PAGE_IDLE_PRESSURE_FRAMES);

        let table = Table::new();
        let g1 = TableGuard::enter();
        {
            let (page, _) = table.entry_with_page(&g1, 0).expect("page 0 allocated");
            page.mark_active(0);
            page.idle_since.store(100, Release);
            // Active page is never detached.
            assert!(!table.try_detach_page(0, 100 + TABLE_PAGE_IDLE_FRAMES, TABLE_PAGE_IDLE_FRAMES));
            page.clear_active(0);
            page.idle_since.store(100, Release);
            // Below normal idle threshold: stays attached.
            assert!(!table.try_detach_page(0, 100 + TABLE_PAGE_IDLE_FRAMES - 1, TABLE_PAGE_IDLE_FRAMES));
            // At commit-pressure threshold: detaches cleanly.
            assert!(table.try_detach_page(0, 100 + TABLE_PAGE_IDLE_PRESSURE_FRAMES, TABLE_PAGE_IDLE_PRESSURE_FRAMES));
            assert!(page.detached.load(Acquire));
        }
        assert!(table.page_made(&g1, 0).is_none());
        assert!(table.has_pending());

        // While `g1` is pinned, the detached page must remain pending (no UAF).
        let mut retired = Vec::new();
        let mut stale = Vec::new();
        let min_while_pinned = flush_and_min_active_table_epoch();
        table.collect_ready(min_while_pinned, &mut retired, &mut stale);
        assert!(retired.is_empty());
        assert!(table.has_pending());

        // Once `g1` drops, the detached page moves to `retired` and frees cleanly.
        drop(g1);
        for _ in 0..1000 {
            let min_after = flush_and_min_active_table_epoch();
            table.collect_ready(min_after, &mut retired, &mut stale);
            if !table.has_pending() {
                break;
            }
            std::thread::yield_now();
        }
        assert!(!table.has_pending());
        assert_eq!(retired.len(), 1);
        assert!(matches!(retired[0], Ended::Page(_)));
        assert!(stale.is_empty());
        drop(retired);

        // Re-allocation succeeds on a trimmed page slot.
        let g2 = TableGuard::enter();
        assert!(table.page_made(&g2, 0).is_none());
        assert!(table.entry(&g2, 0).is_some());
        assert!(table.page_made(&g2, 0).is_some());
    }

    #[test]
    fn placed_generations_persist_across_table_page_trim_and_concurrent_readers() {
        use super::{
            Named, PAGE, PAGES, PlaceEntries, Table, TableGuard, flush_and_min_active_table_epoch, placed_gen_load,
            placed_gen_slot, retire_named_entries,
        };
        use std::sync::{Arc, Barrier, atomic::{AtomicBool, Ordering::{Acquire, Relaxed, Release}}};

        let _serial = TABLE_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let p = PAGES - 1;
        let idx = (p * PAGE + 7) as u32;
        placed_gen_slot(idx).expect("gen slot").store(42, Release);

        let table = Arc::new(Table::new());
        {
            let g = TableGuard::enter();
            let (page, _) = table.entry_with_page(&g, idx).expect("high page allocated");
            page.idle_since.store(1, Release);
        }
        assert!(table.try_detach_page(p, 10, 8));
        let mut retired = Vec::new();
        let mut stale = Vec::new();
        for _ in 0..1024 {
            let min = flush_and_min_active_table_epoch();
            table.collect_ready(min, &mut retired, &mut stale);
            if !table.has_pending() {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(retired.len(), 1);
        drop(retired);
        // Re-allocating after trim preserves monotonic generation (no ABA reset).
        {
            let g = TableGuard::enter();
            assert!(table.entry(&g, idx).is_some());
        }
        assert_eq!(placed_gen_load(idx), 42);

        // `Named::page_live` decrements without underflow when entries retire.
        let mut named = Named::default();
        named.page_live.resize(p + 1, 0);
        named.page_live[p] = 1;
        named.by_record.insert(0xDEAD_BEEF, (idx, 42));
        retire_named_entries(&mut named.by_record, &mut named.free, &mut named.page_live, PlaceEntries::One((idx, 0xDEAD_BEEF)));
        assert_eq!(named.page_live(p), 0);
        assert_eq!(placed_gen_load(idx), 43);

        // Concurrent readers and nested re-entrant `TableGuard`s under repeated trim.
        let stop = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(4));
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let table = Arc::clone(&table);
                let stop = Arc::clone(&stop);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    while !stop.load(Relaxed) {
                        let g1 = TableGuard::enter();
                        let _g2 = TableGuard::enter();
                        if let Some(e) = table.made(&g1, 3) {
                            let _ = e.key.load(Acquire);
                        }
                    }
                })
            })
            .collect();
        barrier.wait();
        let mut retired = Vec::new();
        let mut stale = Vec::new();
        for iter in 1..=32u64 {
            {
                let g = TableGuard::enter();
                if let Some((page, e)) = table.entry_with_page(&g, 3) {
                    let _ = e.key.load(Acquire);
                    page.idle_since.store(iter, Release);
                }
            }
            let _ = table.try_detach_page(0, iter + 10, 8);
            let min = flush_and_min_active_table_epoch();
            table.collect_ready(min, &mut retired, &mut stale);
            retired.clear();
            stale.clear();
        }
        stop.store(true, Relaxed);
        for r in readers {
            r.join().unwrap();
        }
    }

    #[test]
    fn placed_texture_changes_stay_out_of_buffer_seq_and_parse_flag() {
        use super::*;
        let counts = || {
            let _log = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
            (SEQ.load(SeqCst), MIP_EPOCH.load(SeqCst), BUFFER_SEQ.load(SeqCst))
        };
        let addr = 0xFA00_0000_0000_0100_u64;
        let (seq_before, mip_before, buf_before) = counts();
        placed_texture_changed(addr);
        placed_textures_changed(&[addr + 0x10, addr + 0x20]);
        let (seq_after, mip_after, buf_after) = counts();
        assert_eq!(seq_after - seq_before, 3);
        assert_eq!(mip_after - mip_before, 3);
        assert_eq!(buf_after, buf_before);
        assert!(met_since(seq_before, (addr, addr + 1)));
        if let Some(ch) = changes_in(seq_before, seq_after) {
            assert!(ch.ranges.contains(&(addr, addr + 1)));
            assert!(ch.ranges.contains(&(addr + 0x10, addr + 0x11)));
        }
        changed(addr, addr + 1);
        let (seq_last, mip_last, buf_last) = counts();
        assert_eq!(seq_last, seq_after + 1);
        assert_eq!(mip_last, mip_after, "buffer mutations must never bump MIP_EPOCH");
        assert_eq!(buf_last, buf_after + 1);

        assert!(buffer_seq_isolated(None));
        for on in ["1", "on", "true", "", "yes"] {
            assert!(buffer_seq_isolated(Some(on)), "{on}");
        }
        for off in ["0", " off ", "OFF", "False", "no"] {
            assert!(!buffer_seq_isolated(Some(off)), "{off}");
        }
        assert!(buffer_seq() <= seq());
        assert!(mip_epoch() <= seq());

        let mip_addr = 0xFA00_0000_0001_0000_u64;
        let key = 0x5A5A_0000_0000_0001_u64;
        if let Some((i, generation)) = named(key, mip_addr) {
            let (before_mip, before_mip_ep, buf_before_mip) = counts();
            placed_mip_changed(mip_addr);
            let guard = TableGuard::enter();
            if let Some(entry) = PLACED_TABLE.made(&guard, i) {
                assert!(!answers(entry.key.load(Acquire), generation));
            }
            assert!(NAMED.lock().unwrap().as_ref().unwrap().by_record.get(&key).is_none());
            let (after_mip, after_mip_ep, buf_after_mip) = counts();
            assert_eq!(after_mip, before_mip + 1);
            assert_eq!(after_mip_ep, before_mip_ep + 1);
            assert_eq!(buf_after_mip, buf_before_mip);
        }
    }

    #[test]
    fn table_guard_fast_tls_reentrant_and_releases_slot_on_thread_exit() {
        use super::{
            EPOCH_SLOT_FREE, EPOCH_SLOT_IDLE, TABLE_EPOCH_SLOTS, TABLE_EPOCH_SLOTS_LEN, TableGuard,
        };
        use std::sync::atomic::Ordering::Acquire;

        let _serial = TABLE_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = std::thread::spawn(|| {
            let g1 = TableGuard::enter();
            let idx = g1.slot as usize;
            assert!(idx < TABLE_EPOCH_SLOTS_LEN);
            assert!(TABLE_EPOCH_SLOTS[idx].load(Acquire) >= 2);
            {
                let g2 = TableGuard::enter();
                assert_eq!(g2.slot, g1.slot);
                assert!(TABLE_EPOCH_SLOTS[idx].load(Acquire) >= 2);
            }
            // Inner drop must keep slot pinned while outer guard is still live.
            assert!(TABLE_EPOCH_SLOTS[idx].load(Acquire) >= 2);
            drop(g1);
            assert_eq!(TABLE_EPOCH_SLOTS[idx].load(Acquire), EPOCH_SLOT_IDLE);
            idx
        })
        .join()
        .expect("worker thread");

        // Thread exit must run `EpochSlotCleanup::drop` and return slot to `EPOCH_SLOT_FREE`.
        assert_eq!(TABLE_EPOCH_SLOTS[slot].load(Acquire), EPOCH_SLOT_FREE);
    }

    #[test]
    fn table_guard_hoisted_reentrant_counts_and_unpins_on_outer_drop() {
        use super::{
            EPOCH_SLOT_IDLE, TABLE_EPOCH_FAST, TABLE_EPOCH_SLOTS, TABLE_EPOCH_SLOTS_LEN, TableGuard,
        };
        use std::sync::atomic::Ordering::Acquire;

        let _serial = TABLE_EPOCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let g_outer = TableGuard::enter_hoisted();
        let idx = g_outer.slot as usize;
        assert!(idx < TABLE_EPOCH_SLOTS_LEN);
        assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 1);
        let pinned_epoch = TABLE_EPOCH_SLOTS[idx].load(Acquire);
        assert!(pinned_epoch >= 2);
        {
            let g_mid = TableGuard::enter();
            assert_eq!(g_mid.slot, g_outer.slot);
            assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 2);
            {
                let g_in = TableGuard::enter();
                assert_eq!(g_in.slot, g_outer.slot);
                assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 3);
            }
            assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 2);
            assert_eq!(TABLE_EPOCH_SLOTS[idx].load(Acquire), pinned_epoch);
        }
        assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 1);
        assert_eq!(TABLE_EPOCH_SLOTS[idx].load(Acquire), pinned_epoch);
        drop(g_outer);
        assert_eq!(TABLE_EPOCH_FAST.with(std::cell::Cell::get).depth, 0);
        assert_eq!(TABLE_EPOCH_SLOTS[idx].load(Acquire), EPOCH_SLOT_IDLE);
    }

    #[test]
    fn put_kept_synced_reuses_way_preserves_lru_and_updates_on_delta() {
        use super::{Kept, OF_NOTHING, StageTlsCache, TEXTURE};

        let mut cache = StageTlsCache::new_boxed();
        let k1 = 0x1000usize as *const Kept;
        let k2 = 0x2000usize as *const Kept;
        let k_alt = 0x3000usize as *const Kept;
        let k_third = 0x4000usize as *const Kept;
        let m0 = [10u64, 20, 30];
        let w = (7u64 << 32) | 42u64;
        let idx = StageTlsCache::set_idx(w);
        let mut same_set = Vec::new();
        for n in 1u64..100_000 {
            let cand = (1u64 << 32) | n;
            if cand != w && StageTlsCache::set_idx(cand) == idx {
                same_set.push(cand);
                if same_set.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(same_set.len(), 2);

        // Initial insert writes way 0 (MRU => lru victim = 1).
        cache.put_kept(m0, 0, w, 128, TEXTURE, k1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 1);
        assert_eq!(cache.sets[idx].lru, 1);

        // Colliding key fills way 1 (MRU => lru victim = 0), making `w` LRU.
        cache.put_kept(m0, 0, same_set[0], 256, 0, k_alt);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 2);
        assert_eq!(cache.sets[idx].lru, 0);

        // Re-inserting existing `w` updates way 0 in place (no duplicate way) and flips MRU.
        cache.put_kept(m0, 0, w, 128, TEXTURE, k1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 3);
        assert_eq!(cache.sets[idx].lru, 1);
        assert_eq!(cache.sets[idx].tag[0], w);
        assert_eq!(cache.sets[idx].tag[1], same_set[0]);

        // 3rd colliding key must evict `same_set[0]` (LRU way 1), keeping `w` (MRU way 0).
        cache.put_kept(m0, 0, same_set[1], 512, 0, k_third);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 4);
        assert!(cache.get(m0, 0, w).is_some(), "MRU way survives eviction");
        assert!(cache.get(m0, 0, same_set[1]).is_some(), "new way inserted");
        assert!(cache.get(m0, 0, same_set[0]).is_none(), "LRU way evicted");

        // Changing `packed` (flags or index) updates the entry cleanly.
        cache.put_kept(m0, 0, w, 128, TEXTURE | OF_NOTHING, k1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 5);
        assert_eq!(cache.get(m0, 0, w), Some((128, TEXTURE | OF_NOTHING, k1)));

        cache.put_kept(m0, 0, w, 192, TEXTURE | OF_NOTHING, k1);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 6);
        assert_eq!(cache.get(m0, 0, w), Some((192, TEXTURE | OF_NOTHING, k1)));

        // Changing `kept` updates the entry (including null -> non-null upgrade).
        cache.put_kept(m0, 0, w, 192, TEXTURE | OF_NOTHING, k2);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 7);
        assert_eq!(cache.get(m0, 0, w), Some((192, TEXTURE | OF_NOTHING, k2)));

        // Domain epoch bump invalidates the old way and re-inserts cleanly.
        let m_bumped = [11u64, 20, 30];
        cache.put_kept(m_bumped, 0, w, 192, TEXTURE | OF_NOTHING, k2);
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.put_kept_written, 8);
        assert_eq!(cache.get(m_bumped, 0, w), Some((192, TEXTURE | OF_NOTHING, k2)));

        // Flush resets TLS accumulators without panicking.
        #[cfg(feature = "diagnostics")]
        {
            cache.flush_opt_stats();
            assert_eq!(cache.opt_stats.put_kept_written, 0);
            assert_eq!(cache.opt_stats.put_kept_calls, 0);
        }
    }

    #[test]
    fn finish_take_ctx_ref_kept_hint_and_deferred_tls_commit() {
        use super::{
            DOMAIN_PLACED, DOMAIN_TABLE, DeferredTlsPut, Found, KIND_SHIFT, Kept, KeptFast, Live,
            MOVED_PLACED, MOVED_TABLE, PLACED, QuickHint, Record, Staged, StageLookupCtx,
            StageTlsCache, TEXTURE, View, finish_take_ctx_ref_defer,
        };
        use crate::descriptor::host::NullShape;
        use std::mem::ManuallyDrop;
        use std::num::NonZeroU64;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Acquire};

        let make_kept = |key: u64, index: u32| {
            ManuallyDrop::new(Kept {
                key,
                index,
                flags: 0,
                fast: KeptFast::None,
                stamp: 0,
                is_texture: false,
                has_texture: false,
                _pad0: [0; 6],
                texture: None,
                view: View::Constant(0x1000, 16),
                staged: Staged {
                    slot: 1,
                    index,
                    null_shape: NullShape::Cbv,
                    resource: None,
                    #[cfg(feature = "diagnostics")]
                    why: 0,
                },
                range: None,
                used: AtomicU64::new(0),
                met: AtomicBool::new(false),
            })
        };

        let mut cache = StageTlsCache::new_boxed();
        let moved = [MOVED_TABLE.load(Acquire), MOVED_PLACED.load(Acquire), super::MOVED_SHARED.load(Acquire)];
        cache.sync_epoch(moved, 0);
        let ctx = StageLookupCtx {
            moved,
            frame_now: NonZeroU64::new(1).unwrap(),
            tls: std::ptr::from_mut(&mut *cache),
            heap_base: 0,
            heap_slots: 0,
            placed_active: false,
        };
        let live = Live(1);

        let k_table = make_kept((3u64 << 32) | 11, 256);
        let r_table = Record { i: 11, generation: 3, carried: [0; 5] };
        let (got_t, def_t) = finish_take_ctx_ref_defer(
            &r_table,
            &live,
            &ctx,
            &QuickHint::Kept(&*k_table),
        );
        assert!(def_t.is_none());
        match got_t {
            super::Got::Staged(t) => {
                assert!(t.found == Found::Table);
                assert!(!t.made);
                assert_eq!(t.domain, DOMAIN_TABLE);
                assert_eq!(t.index(), 256);
            }
            _ => panic!("expected Got::Staged for TABLE QuickHint::Kept"),
        }

        let placed_gen = (PLACED << KIND_SHIFT) | 5;
        let k_placed = make_kept((u64::from(placed_gen) << 32) | 22, 512);
        let r_placed = Record { i: 22, generation: placed_gen, carried: [0; 5] };
        let (got_p, def_p) = finish_take_ctx_ref_defer(
            &r_placed,
            &live,
            &ctx,
            &QuickHint::Kept(&*k_placed),
        );
        assert!(def_p.is_none());
        match got_p {
            super::Got::Staged(t) => {
                assert!(t.found == Found::Table);
                assert!(!t.made);
                assert_eq!(t.domain, DOMAIN_PLACED);
                assert_eq!(t.index(), 512);
            }
            _ => panic!("expected Got::Staged for PLACED QuickHint::Kept"),
        }
        #[cfg(feature = "diagnostics")]
        assert_eq!(cache.opt_stats.kept_prefetch_hoisted, 2);

        // `commit_deferred_tls` writes when `MOVED_*` matches and strictly refuses when stale.
        let w_table = (3u64 << 32) | 11;
        ctx.commit_deferred_tls(DeferredTlsPut {
            words: w_table,
            kept: std::ptr::NonNull::from(&*k_table),
            index: 256,
            flags: TEXTURE,
        });
        assert_eq!(cache.get(moved, 0, w_table), Some((256, TEXTURE, std::ptr::from_ref(&*k_table))));

        let stale_ctx = StageLookupCtx {
            moved: [moved[0].wrapping_add(1), moved[1].wrapping_add(1), moved[2]],
            ..ctx
        };
        let w_placed = (u64::from(placed_gen) << 32) | 22;
        stale_ctx.commit_deferred_tls(DeferredTlsPut {
            words: w_placed,
            kept: std::ptr::NonNull::from(&*k_placed),
            index: 512,
            flags: 0,
        });
        assert!(cache.get(moved, 0, w_placed).is_none(), "stale MOVED_PLACED must block TLS write");
    }

    #[test]
    fn finish_take_staged_or_cold_splits_hot_and_cold_paths() {
        use super::{
            DOMAIN_PLACED, DOMAIN_TABLE, Entry, Got, KIND_SHIFT, Kept, KeptFast, Live,
            MOVED_PLACED, MOVED_TABLE, PLACED, QuickHint, Record, Staged, StageLookupCtx,
            StageTlsCache, TEXTURE, View, finish_take_ctx_ref_defer, finish_take_staged_or_cold,
        };
        use crate::descriptor::host::NullShape;
        use std::mem::{ManuallyDrop, MaybeUninit};
        use std::num::NonZeroU64;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Acquire};

        let make_kept = |key: u64, index: u32| {
            ManuallyDrop::new(Kept {
                key,
                index,
                flags: 0,
                fast: KeptFast::None,
                stamp: 0,
                is_texture: false,
                has_texture: false,
                _pad0: [0; 6],
                texture: None,
                view: View::Constant(0x2000, 32),
                staged: Staged {
                    slot: 2,
                    index,
                    null_shape: NullShape::Cbv,
                    resource: None,
                    #[cfg(feature = "diagnostics")]
                    why: 0,
                },
                range: None,
                used: AtomicU64::new(0),
                met: AtomicBool::new(false),
            })
        };

        let mut cache = StageTlsCache::new_boxed();
        let moved = [MOVED_TABLE.load(Acquire), MOVED_PLACED.load(Acquire), super::MOVED_SHARED.load(Acquire)];
        cache.sync_epoch(moved, 0);
        let ctx = StageLookupCtx {
            moved,
            frame_now: NonZeroU64::new(7).unwrap(),
            tls: std::ptr::from_mut(&mut *cache),
            heap_base: 0,
            heap_slots: 0,
            placed_active: false,
        };
        let live = Live(1);

        // Hot `TableEntry` arm writes zero bytes into `cold_out` and returns `(Some(taken), Some(deferred))`.
        let w_table = (4u64 << 32) | 17;
        let k_table = make_kept(w_table, 333);
        let e_key_t = (u64::from(4u32 | TEXTURE) << 32) | 333;
        let entry_t: &'static Entry = Box::leak(Box::new(Entry {
            key: AtomicU64::new(e_key_t),
            view: std::sync::atomic::AtomicPtr::new(std::ptr::from_ref(&*k_table).cast_mut()),
            used: AtomicU64::new(0),
            _pad: 0,
        }));
        let r_table = Record { i: 17, generation: 4, carried: [0; 5] };
        let mut cold_t = MaybeUninit::<Got>::new(Got::Other(View::Constant(0xDEAD, 0xBEEF)));
        let (staged_t, def_t) = finish_take_staged_or_cold(
            &r_table,
            &live,
            &ctx,
            &QuickHint::TableEntry {
                entry: entry_t,
                kept: std::ptr::from_ref(&*k_table),
                key: e_key_t,
                words: w_table,
            },
            &mut cold_t,
        );
        let taken_t = staged_t.expect("expected Staged hit for TableEntry");
        assert_eq!(taken_t.domain, DOMAIN_TABLE);
        assert_eq!(taken_t.index(), 333);
        assert_eq!(entry_t.used.load(Acquire), 7);
        // `cold_out` must remain completely untouched on the hot Staged path.
        assert!(matches!(unsafe { cold_t.assume_init() }, Got::Other(View::Constant(0xDEAD, 0xBEEF))));
        let d_t = def_t.expect("expected DeferredTlsPut for TableEntry");
        ctx.commit_deferred_tls(d_t);
        assert_eq!(cache.get(moved, 0, w_table), Some((333, TEXTURE, std::ptr::from_ref(&*k_table))));

        // Hot `PlacedEntry` arm also skips `cold_out` and populates TLS on deferred commit.
        // Note: `PLACED_TABLE` entry generation (`9`) omits the `KIND_SHIFT` (`PLACED=2`) tag
        // carried in `Record::generation` / `Kept::key`.
        let placed_entry_gen = 9u32;
        let placed_gen = (PLACED << KIND_SHIFT) | placed_entry_gen;
        let w_placed = (u64::from(placed_gen) << 32) | 29;
        let k_placed = make_kept(w_placed, 444);
        let e_key_p = (u64::from(placed_entry_gen) << 32) | 444;
        let entry_p: &'static Entry = Box::leak(Box::new(Entry {
            key: AtomicU64::new(e_key_p),
            view: std::sync::atomic::AtomicPtr::new(std::ptr::from_ref(&*k_placed).cast_mut()),
            used: AtomicU64::new(0),
            _pad: 0,
        }));
        let r_placed = Record { i: 29, generation: placed_gen, carried: [0; 5] };
        let mut cold_p = MaybeUninit::<Got>::new(Got::Other(View::Constant(0xCAFE, 0xBABE)));
        let (staged_p, def_p) = finish_take_staged_or_cold(
            &r_placed,
            &live,
            &ctx,
            &QuickHint::PlacedEntry {
                entry: entry_p,
                kept: std::ptr::from_ref(&*k_placed),
                key: e_key_p,
                generation: placed_entry_gen,
                words: w_placed,
            },
            &mut cold_p,
        );
        let taken_p = staged_p.expect("expected Staged hit for PlacedEntry");
        assert_eq!(taken_p.domain, DOMAIN_PLACED);
        assert_eq!(taken_p.index(), 444);
        assert_eq!(entry_p.used.load(Acquire), 7);
        assert!(matches!(unsafe { cold_p.assume_init() }, Got::Other(View::Constant(0xCAFE, 0xBABE))));
        let d_p = def_p.expect("expected DeferredTlsPut for PlacedEntry");
        ctx.commit_deferred_tls(d_p);
        assert_eq!(cache.get(moved, 0, w_placed), Some((444, 0, std::ptr::from_ref(&*k_placed))));

        // Cold non-`Staged` arm (kind `1` is neither `0`, `PLACED=2`, nor `MIP=3`) initializes
        // `cold_out` to `Got::Gone`, matching `finish_take_ctx_ref_defer`.
        let r_gone = Record { i: 99, generation: 1 << KIND_SHIFT, carried: [0; 5] };
        let mut cold_g = MaybeUninit::<Got>::uninit();
        let (staged_g, def_g) =
            finish_take_staged_or_cold(&r_gone, &live, &ctx, &QuickHint::None, &mut cold_g);
        assert!(staged_g.is_none());
        assert!(def_g.is_none());
        assert!(matches!(unsafe { cold_g.assume_init() }, Got::Gone));

        let (ref_got, ref_def) = finish_take_ctx_ref_defer(&r_gone, &live, &ctx, &QuickHint::None);
        assert!(ref_def.is_none());
        assert!(matches!(ref_got, Got::Gone));
    }

    #[test]
    fn closed_list_retirement_honors_normal_full_and_pinned_guards() {
        let meta = super::ClosedListMeta {
            closed_at_ms: 1_000,
            closed_at_frame: 100,
            pinned: false,
        };
        assert!(!super::should_abandon_closed_list(true, meta, 10_999, 400, false));
        assert!(!super::should_abandon_closed_list(true, meta, 11_000, 399, false));
        assert!(super::should_abandon_closed_list(true, meta, 11_000, 400, false));
        // Full VRAM drops to 2s / 30f.
        assert!(!super::should_abandon_closed_list(true, meta, 2_999, 130, true));
        assert!(super::should_abandon_closed_list(true, meta, 3_000, 130, true));
        // Kill-switch or pinned RT/upscaler list never retires.
        assert!(!super::should_abandon_closed_list(false, meta, 99_999, 99_999, true));
        let pinned = super::ClosedListMeta { pinned: true, ..meta };
        assert!(!super::should_abandon_closed_list(true, pinned, 99_999, 99_999, true));
    }

    #[test]
    fn twin_slot_remap_hook_zero_cost_when_empty_and_restores_cleanly() {
        let _guard = TWIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = super::retire_all_twin_remaps_after_fence(0);
        let _ = super::drain_all_retired_twin_remaps_after_idle();
        super::clear_all_twin_slot_remaps();
        assert!(!super::TWIN_REMAP_ACTIVE.load(super::Acquire));
        assert_eq!(super::remap_twin_slot(42), 42);

        super::set_twin_slot_remap(42, 900);
        super::set_twin_slot_remap(43, 900);
        super::set_twin_slot_remap(44, 901);
        assert!(super::TWIN_REMAP_ACTIVE.load(super::Acquire));
        assert_eq!(super::remap_twin_slot(42), 900);
        assert_eq!(super::remap_twin_slot(43), 900);
        assert_eq!(super::remap_twin_slot(44), 901);
        assert_eq!(super::remap_twin_slot(99), 99);

        super::clear_twin_slot_remaps_matching(900);
        assert_eq!(super::remap_twin_slot(42), 42);
        assert_eq!(super::remap_twin_slot(43), 43);
        assert_eq!(super::remap_twin_slot(44), 901);
        assert!(super::TWIN_REMAP_ACTIVE.load(super::Acquire));

        super::clear_all_twin_slot_remaps();
        assert_eq!(super::remap_twin_slot(44), 44);
        assert!(!super::TWIN_REMAP_ACTIVE.load(super::Acquire));
    }

    static TWIN_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn twin_plan_registry_enforces_caps_plane0_late_and_off_lock_published_drop() {
        use larp_rendergraph::overlap::{
            RAYS_READER_ID, TWIN_MAX_COUNT, TWIN_MAX_SINGLE_BYTES, TWIN_ROOM_BYTES,
            TwinRejectReason, TwinSpec,
        };
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

        let _guard = TWIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = super::retire_all_twin_remaps_after_fence(0);
        let _ = super::drain_all_retired_twin_remaps_after_idle();

        struct DropProbe {
            dropped: Arc<AtomicBool>,
            saw_lock_free: Arc<AtomicBool>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.saw_lock_free
                    .store(super::TWIN_REGISTRY.try_write().is_ok(), Relaxed);
                self.dropped.store(true, Relaxed);
            }
        }
        let mk_probe = || {
            let dropped = Arc::new(AtomicBool::new(false));
            let saw_lock_free = Arc::new(AtomicBool::new(false));
            (DropProbe { dropped: dropped.clone(), saw_lock_free: saw_lock_free.clone() }, dropped, saw_lock_free)
        };
        let depth_spec = |tex_id: u64, bytes: u64, prog: u64| TwinSpec {
            tex_id,
            byte_size: bytes,
            width: 1280,
            height: 720,
            depth_or_array: 1,
            mip_levels: 1,
            sample_count: 1,
            is_buffer: false,
            is_depth: true,
            total_planes: 2,
            late: false,
            reader_program: prog,
        };

        // WIDE > 16 MiB rejected and rejected payload dropped strictly off-lock.
        let (p_rej, d_rej, f_rej) = mk_probe();
        assert_eq!(
            super::register_twin_remap_with_payload(
                depth_spec(1, TWIN_MAX_SINGLE_BYTES + 1, RAYS_READER_ID),
                &[10],
                500,
                p_rej
            )
            .err(),
            Some(TwinRejectReason::ExceedsSingleSizeCap)
        );
        assert!(d_rej.load(Relaxed) && f_rej.load(Relaxed));

        // late=true non-1x1x1x1 rejected; 1x1x1x1 mip1 accepted.
        let (p_late_bad, d_late_bad, f_late_bad) = mk_probe();
        let bad_late = TwinSpec {
            width: 2,
            height: 1,
            depth_or_array: 1,
            mip_levels: 1,
            late: true,
            is_depth: false,
            total_planes: 1,
            ..depth_spec(2, 256, 0x77)
        };
        assert_eq!(
            super::register_twin_remap_with_payload(bad_late, &[11], 501, p_late_bad).err(),
            Some(TwinRejectReason::LateNotSingleTexel)
        );
        assert!(d_late_bad.load(Relaxed) && f_late_bad.load(Relaxed));

        let (p_late_ok, d_late_ok, f_late_ok) = mk_probe();
        let ok_late = TwinSpec { width: 1, ..bad_late };
        let (late_entry, late_pub) =
            super::register_twin_remap_with_payload(ok_late, &[12], 502, p_late_ok).unwrap();
        assert!(late_entry.late);
        assert_eq!(super::remap_twin_slot(12), 502);
        drop(late_pub);
        assert!(d_late_ok.load(Relaxed) && f_late_ok.load(Relaxed));
        assert_eq!(super::remap_twin_slot(12), 12);

        // RAYS-exclusive depth target copies plane0 only; adding another reader widens planes.
        let (p_ray, d_ray, f_ray) = mk_probe();
        let (e_ray, pub_ray) =
            super::register_twin_remap_with_payload(depth_spec(10, 4 << 20, RAYS_READER_ID), &[20], 600, p_ray)
                .unwrap();
        assert!(e_ray.rays_exclusive && e_ray.depth_plane0_only && e_ray.planes_to_copy == 1);
        let (p_extra, d_extra, f_extra) = mk_probe();
        let (e_wide, pub_wide) =
            super::register_twin_remap_with_payload(depth_spec(10, 4 << 20, 0x999), &[21], 600, p_extra)
                .unwrap();
        assert!(!e_wide.rays_exclusive && !e_wide.depth_plane0_only && e_wide.planes_to_copy == 2);
        assert!(d_extra.load(Relaxed) && f_extra.load(Relaxed));
        assert!(!d_ray.load(Relaxed)); // original live GPU payload kept intact!
        assert_eq!(super::remap_twin_slot(20), 600);
        assert_eq!(super::remap_twin_slot(21), 600);
        // Stale gen handle is a safe no-op; current handle unpublishes & drops off-lock.
        drop(pub_ray);
        assert!(!d_ray.load(Relaxed));
        assert_eq!(super::remap_twin_slot(20), 600);
        drop(pub_wide);
        assert!(d_ray.load(Relaxed) && f_ray.load(Relaxed));
        assert_eq!(super::remap_twin_slot(20), 20);
        assert_eq!(super::remap_twin_slot(21), 21);

        // ROOM = 128 MiB cap (8 x 16 MiB fits, 9th rejected).
        let mut pubs = Vec::new();
        for i in 0..(TWIN_ROOM_BYTES / TWIN_MAX_SINGLE_BYTES) {
            let (p, _, _) = mk_probe();
            let (_, h) = super::register_twin_remap_with_payload(
                depth_spec(100 + i, TWIN_MAX_SINGLE_BYTES, RAYS_READER_ID),
                &[100 + i as u32],
                700 + i as u32,
                p,
            )
            .unwrap();
            pubs.push(h);
        }
        let (p_room, d_room, f_room) = mk_probe();
        assert_eq!(
            super::register_twin_remap_with_payload(
                depth_spec(200, 4096, RAYS_READER_ID),
                &[200],
                800,
                p_room
            )
            .err(),
            Some(TwinRejectReason::ExceedsRoomBudget)
        );
        assert!(d_room.load(Relaxed) && f_room.load(Relaxed));
        drop(pubs);

        // MANY = 16 count cap + fence-gated off-lock retirement.
        let mut pubs16 = Vec::new();
        let mut dropped16 = Vec::new();
        let mut lock_free16 = Vec::new();
        for i in 0..TWIN_MAX_COUNT as u64 {
            let (p, d, f) = mk_probe();
            let (_, h) = super::register_twin_remap_with_payload(
                depth_spec(300 + i, 4096, RAYS_READER_ID),
                &[300 + i as u32],
                900 + i as u32,
                p,
            )
            .unwrap();
            pubs16.push(h);
            dropped16.push(d);
            lock_free16.push(f);
        }
        let (p_cnt, d_cnt, f_cnt) = mk_probe();
        assert_eq!(
            super::register_twin_remap_with_payload(
                depth_spec(400, 4096, RAYS_READER_ID),
                &[400],
                950,
                p_cnt
            )
            .err(),
            Some(TwinRejectReason::ExceedsCountCap)
        );
        assert!(d_cnt.load(Relaxed) && f_cnt.load(Relaxed));

        // Direct cap guard ignores a 17th distinct target slot.
        super::set_twin_slot_remap(500, 999);
        assert_eq!(super::remap_twin_slot(500), 500);

        // Retire tex 300 at fence 42: unpublishes immediately, waits for drain_retired_twin_remaps(42).
        assert!(super::retire_twin_remap_after_fence(300, 42).is_some());
        assert_eq!(super::remap_twin_slot(300), 300);
        assert!(!dropped16[0].load(Relaxed));
        assert_eq!(super::drain_retired_twin_remaps(41), 0);
        assert!(!dropped16[0].load(Relaxed));
        assert_eq!(super::drain_retired_twin_remaps(42), 1);
        assert!(dropped16[0].load(Relaxed) && lock_free16[0].load(Relaxed));

        // Retire remaining 15 behind fence 99 and drain after idle off-lock.
        assert_eq!(super::retire_all_twin_remaps_after_fence(99), TWIN_MAX_COUNT - 1);
        drop(pubs16);
        assert_eq!(super::drain_all_retired_twin_remaps_after_idle(), TWIN_MAX_COUNT - 1);
        for i in 0..TWIN_MAX_COUNT {
            assert!(dropped16[i].load(Relaxed) && lock_free16[i].load(Relaxed));
        }
        assert!(!super::TWIN_REMAP_ACTIVE.load(super::Acquire));
    }
}
