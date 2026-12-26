//! Buffer objects of the write-combined and coherent heaps that the CPU
//! writes and the GPU only reads ("uploaded").
//!
//! **The class**, decided at `gbuf_create_resource` (RVA 0x0006_DC20 /
//! `rvadb::gpu::GBUF_CREATE_RESOURCE_RVA`, `crate::wcheap`): the creation allocated the object's memory, all of it
//! lies in the write-combined heap or in a reservation labelled GPU
//! coherent (`crate::regions`), it has no GPU-write bind (0x80, 0x104,
//! 0x108; a member of a ring made inside `crate::wcheap::object_rings_making`'s
//! functions is judged without its copy-destination bit) and no "the CPU
//! reads this" mark (bit 2 of the GPU's kind).
//! Whether the API makes a resource for it does not enter. A creation on
//! borrowed memory (its memory field set by the caller) starting in one of
//! the two heaps is a candidate by the same rule and two more: the API made
//! no resource for it inside the creation, and no registered buffer or
//! object holds a byte of it (an alias over a live owner); registered at
//! the return, its release is seen at `gbuf_release` (RVA 0x04FA_FDB0 / `rvadb::gpu::GBUF_RELEASE_RVA`), which
//! names it (`gbuf_release_parts` is passed only memory a buffer owned).
//!
//! **What is done with it.** The object is registered once
//! (`crate::shadow`): by the API's creation inside the title's call when
//! there is one, else at the call's return with count x stride. Its host
//! copy is made at its first use (a bind, view or copy that finds it by
//! address), in the card's memory, shaped as the copy of memory the GPU
//! owns, and title memory's bytes go up to it ahead of the next
//! submission; the whole object goes up again at each close of a write
//! lock on it (`tex_unlock` at entry, mode other than read), seen opened or
//! not. Nothing asks the write watch, refreshes, snapshots, compares or
//! writes back for it. Its range is not the GPU's: title memory stays the
//! truth, for the title and for the layer's own readers of it. A list
//! that reads it while a write lock on it is open is noted
//! (`crate::host::HostList::note_open_use`), and the object's bytes as
//! they are then go up ahead of that list's submission. A table's entry of
//! its copy is asked at the list's first take of it and again after any
//! write lock on an object opens ([`opened`]): a read under an open lock
//! follows an ask made while that lock was open. Its release
//! (`gbuf_release_parts` at entry) takes its entry out however it was
//! registered; lists and waiting uploads keep its copy.
//!
//! **Leaving the class** ([`Leave`]): a read lock on it, shader writes a
//! list declares on its copy, a copy of the title's into it, a write of the
//! layer's into its title memory. The object is mirrored from then on: its
//! entry gets a mirrored copy at the next lookup (`crate::shadow::lookup`).
//! What the operation that found it wrote into the uploaded copy is in
//! neither title memory nor that mirrored copy.
//!
//! **Counts** ([`report`], diagnostics builds): objects alive and the card's
//! memory their copies hold, creations by heap, candidates left out by
//! reason, uploads, objects that left by reason (each said once per reason
//! and creation chain), the miss count (asks in the two heaps that find no
//! registered object, by who asked and what the address is), the open-lock
//! count (lists that used an object while a write lock on it was open, and
//! of them those submitted with it still open) and, in diagnostics builds,
//! the check: a hash of each object's
//! title bytes at each event, taken again where no write lock is open; a
//! difference is a write with no event.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock, Weak};

/// Every creation seen in the two heaps and the misses named by them.
#[cfg(feature = "diagnostics")]
pub(crate) mod seen;
/// The open-lock diagnostic of the two rings locked across the render frame.
#[cfg(feature = "diagnostics")]
pub(crate) mod rings;

/// The heap an object of the class lies in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Heap {
    WcHeap = 0,
    Coherent = 1,
}

/// Why a candidate (a creation that allocated its memory, or one on
/// borrowed memory in the two heaps) is not in the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Out {
    /// A GPU-write bind (0x80, 0x104, 0x108).
    GpuWrite = 0,
    /// Marked "the CPU reads this" (a readback ring).
    Readback = 1,
    /// Memory outside the two heaps, or partly outside.
    Elsewhere = 2,
    /// Borrowed memory another registered buffer or object holds (an
    /// alias: the bytes are that one's, its events say when they change).
    Over = 3,
    /// Borrowed memory the API made a resource for inside the creation
    /// (registered as a mirrored buffer, as before).
    Api = 4,
    /// A readback object (`crate::copyback::readbacks`): the readback mark
    /// and a GPU-write bind, the GPU's from its creation.
    ReadbackObject = 5,
}

const OUTS: usize = 6;

#[cfg(feature = "diagnostics")]
const OUT_WORDS: [&str; OUTS] = [
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
];

/// Why an object left the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Leave {
    /// A read lock on it (the CPU reads GPU output there).
    ReadLock = 1,
    /// A list declares shader writes to its copy.
    ShaderWrites = 2,
    /// A copy of the title's (buffer copy, read back) names it as the
    /// destination, or a bottom-of-pipe write lands in it.
    CopyDest = 3,
    /// A write of the layer's into its title memory (a copy-back of a
    /// mirrored copy over it, a title copy done in title memory).
    LayerWrite = 4,
}

const LEAVES: usize = 4;

#[cfg(feature = "diagnostics")]
const LEAVE_WORDS: [&str; LEAVES] = [
    "a read lock",
    "shader writes declared",
    "a copy's destination",
    "a write of the layer's",
];

const SHADOW_NONE: u8 = 0;
const SHADOW_CACHED: u8 = 1;
const SHADOW_INVALIDATED: u8 = 2;

/// Fast-path result of [`Object::cached_shadow_fast`] avoiding the global
/// `BUFFERS.read()` lock on `object_written` / `object_written_at_submit`.
pub(crate) enum CachedShadow {
    /// No uploaded `Shadow` has been published for this object yet.
    BeforeUse,
    /// Live uploaded `Shadow` upgraded from the object's non-owning `Weak`.
    Hit(Arc<crate::shadow::Shadow>),
    /// Cache invalidated or weak expired: fall back to `BUFFERS.read()`.
    Lookup,
}

/// A buffer object of the class (or one that left it).
pub(crate) struct Object {
    pub(crate) start: usize,
    pub(crate) len: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    mem_flags: u16,
    heap: Heap,
    /// 0 while in the class, else the [`Leave`] it left by.
    left: AtomicU8,
    /// Direct uploaded-shadow cache state: `0 = None`, `1 = Cached`, `2 = Invalidated`.
    shadow_state: AtomicU8,
    /// Non-owning link to this object's uploaded `Shadow` (zero `Arc` cycle since
    /// `Shadow::uploaded` holds `Option<Arc<Object>>`).
    cached_shadow: Mutex<Option<Weak<crate::shadow::Shadow>>>,
    /// Opt-in dirty-span sub-range tracker (`LARP_DIRTY_SPANS=1`, `Mangrove 5765dd7`).
    dirty_spans: Option<Mutex<crate::dirtyspans::DirtySpans>>,
    open: AtomicU32,
    /// Write-lock closes whose upload is currently in flight (`close_begins`..`close_ends`).
    closing: AtomicU32,
    /// Lock openings, closes and uploads so far (the check's generation).
    events: AtomicU64,
    /// Registered by the API's creation inside the title's call.
    by_api: bool,
    /// Its memory is the caller's (the creation's memory field), not
    /// allocated by the creation: its release is seen at `gbuf_release`,
    /// which names it, not at `gbuf_release_parts`.
    borrowed: bool,
    /// Its copy was made (its first use).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    used: AtomicBool,
    /// The title's frames above the creation.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
    /// The check's hash of its title bytes and the events it was taken at;
    /// `None` inside when its bytes could not be read.
    #[cfg(feature = "diagnostics")]
    check: std::sync::Mutex<Option<(u64, Option<u64>)>>,
}

impl Drop for Object {
    fn drop(&mut self) {
        let open = *self.open.get_mut() as usize;
        if open > 0 {
            let _ = OPEN_NOW.fetch_update(Relaxed, Relaxed, |cur| Some(cur.saturating_sub(open)));
        }
    }
}

impl Object {
    /// A new object over `[start, start + len)` of `heap`, with the
    /// creator's bind and mem_flags; `by_api`: the API's creation inside
    /// the title's call registers it; `borrowed`: its memory is the
    /// caller's.
    pub(crate) fn new(
        start: usize,
        len: usize,
        bind: u16,
        mem_flags: u16,
        heap: Heap,
        by_api: bool,
        borrowed: bool,
    ) -> Arc<Object> {
        Arc::new(Object {
            start,
            len,
            bind,
            mem_flags,
            heap,
            left: AtomicU8::new(0),
            shadow_state: AtomicU8::new(SHADOW_NONE),
            cached_shadow: Mutex::new(None),
            dirty_spans: crate::dirtyspans::on().then(|| Mutex::new(crate::dirtyspans::DirtySpans::new())),
            open: AtomicU32::new(0),
            closing: AtomicU32::new(0),
            events: AtomicU64::new(0),
            by_api,
            borrowed,
            used: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            chain: crate::writers::title_chain(),
            #[cfg(feature = "diagnostics")]
            check: std::sync::Mutex::new(None),
        })
    }

    /// Whether it is in the class still.
    #[inline]
    pub(crate) fn in_class(&self) -> bool {
        self.left.load(Ordering::Acquire) == 0
    }

    /// Caches a non-owning `Weak` reference to this object's uploaded `Shadow`
    /// once committed under `BUFFERS.write()`. Ignored once invalidated or out
    /// of class so state `2` is sticky.
    pub(crate) fn set_cached_shadow(&self, weak: Weak<crate::shadow::Shadow>) {
        if self.shadow_state.load(Ordering::Acquire) == SHADOW_INVALIDATED || !self.in_class() {
            return;
        }
        let mut slot = self.cached_shadow.lock().unwrap_or_else(|e| e.into_inner());
        if self.shadow_state.load(Ordering::Acquire) == SHADOW_INVALIDATED || !self.in_class() {
            return;
        }
        *slot = Some(weak);
        self.shadow_state.store(SHADOW_CACHED, Ordering::Release);
    }

    /// Permanently invalidates the direct shadow cache (when the object leaves
    /// the class, is unregistered, or its `BUFFERS` entry is replaced/moved).
    pub(crate) fn invalidate_cached_shadow(&self) {
        self.shadow_state.store(SHADOW_INVALIDATED, Ordering::Release);
        let old = {
            let mut slot = self.cached_shadow.lock().unwrap_or_else(|e| e.into_inner());
            self.shadow_state.store(SHADOW_INVALIDATED, Ordering::Release);
            slot.take()
        };
        drop(old);
    }

    /// Fast lookup of this object's uploaded `Shadow` without taking the global
    /// `BUFFERS.read()` lock.
    #[inline]
    pub(crate) fn cached_shadow_fast(&self) -> CachedShadow {
        match self.shadow_state.load(Ordering::Acquire) {
            SHADOW_NONE => CachedShadow::BeforeUse,
            SHADOW_CACHED => {
                let upgraded = {
                    let slot = self.cached_shadow.lock().unwrap_or_else(|e| e.into_inner());
                    if self.shadow_state.load(Ordering::Acquire) != SHADOW_CACHED {
                        None
                    } else {
                        slot.as_ref().and_then(Weak::upgrade)
                    }
                };
                match upgraded {
                    Some(shadow) => CachedShadow::Hit(shadow),
                    None => CachedShadow::Lookup,
                }
            }
            _ => CachedShadow::Lookup,
        }
    }

    /// Opt-in (`LARP_DIRTY_SPANS=1`): records a sub-range write `[offset, offset+len)`.
    #[allow(dead_code)]
    pub(crate) fn note_dirty_span(&self, offset: usize, len: usize) {
        if let Some(ds) = &self.dirty_spans {
            ds.lock().unwrap_or_else(|e| e.into_inner()).record(offset, len, self.len);
        }
    }

    /// Opt-in (`LARP_DIRTY_SPANS=1`): drains accumulated dirty spans since the last upload.
    #[allow(dead_code)]
    pub(crate) fn take_dirty_spans(&self) -> Option<crate::dirtyspans::DirtyResult> {
        self.dirty_spans
            .as_ref()
            .map(|ds| ds.lock().unwrap_or_else(|e| e.into_inner()).take())
    }

    /// Whether a write lock on it is open now.
    pub(crate) fn lock_open(&self) -> bool {
        self.open.load(Relaxed) > 0
    }

    /// Whether every write lock on this object has closed AND its close upload
    /// has already been queued (`open == 0 && closing == 0`, SeqCst). Adapted from
    /// `larp-dilih` `c39a5354` (`host/opensend.rs`): allows `Host::submit` to skip
    /// redundant whole-buffer re-uploads when the close already queued fresher bytes.
    #[inline]
    pub(crate) fn close_queued(&self) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        self.open.load(SeqCst) == 0 && self.closing.load(SeqCst) == 0
    }

    /// It leaves the class for `why` (the first reason only): counted, said
    /// once per reason and creation chain, and the staged views over it are
    /// made again at their next use (`crate::descriptor::stage`), whose
    /// lookup gives them its mirrored copy.
    pub(crate) fn leave(&self, why: Leave) {
        if self.left.compare_exchange(0, why as u8, Ordering::AcqRel, Relaxed).is_err() {
            return;
        }
        self.invalidate_cached_shadow();
        crate::watch::contract_unregister(self.start, self.start.saturating_add(self.len), true);
        add(LEFT + why as usize - 1, 1);
        crate::descriptor::stage::changed(self.start as u64, (self.start + self.len) as u64);
        #[cfg(feature = "diagnostics")]
        {
            static SAID: std::sync::Mutex<Vec<(u8, [u64; crate::writers::DEPTH])>> = std::sync::Mutex::new(Vec::new());
            let first = {
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                let key = (why as u8, self.chain);
                let first = !said.contains(&key);
                if first {
                    said.push(key);
                }
                first
            };
            if first {
                tracing::warn!(
                    address = format_args!("{:#x}", self.start),
                    size = self.len,
                    bind = format_args!("{:#x}", self.bind),
                    mem_flags = format_args!("{:#x}", self.mem_flags),
                    heap = ?self.heap,
                    used = self.used.load(Relaxed),
                    created_by = crate::writers::chain_text(&self.chain),
                    "buffer objects: an object left the class ({}), mirrored from now on (said once per reason and \
                     creation chain; counted)",
                    LEAVE_WORDS[why as usize - 1]
                );
            }
        }
    }

    /// Diagnostics: why it left the class, in words (`None`: in it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn left_words(&self) -> Option<&'static str> {
        let why = self.left.load(Relaxed);
        (why != 0).then(|| LEAVE_WORDS[why as usize - 1])
    }

    /// Diagnostics: the title's frames above its creation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn chain(&self) -> [u64; crate::writers::DEPTH] {
        self.chain
    }

    /// Its copy is made: the first use. Ensures its engine watch contract is
    /// registered even if first use happens inside `gbuf_create_resource` before
    /// `bufobj::created` runs on return (`FN2-MEM.4`).
    pub(crate) fn first_use(&self) {
        self.used.store(true, Relaxed);
        if self.in_class() && self.len > 0 {
            let _ = crate::watch::contract_ensure_registered(
                self.start,
                self.start.saturating_add(self.len),
                true,
                false,
            );
        }
    }
}

/// Lock-free 16,384-bit (2 KiB) 64 KiB page occupancy bitmap for registered
/// buffer objects: rejects non-overlapping `at`, `holding`, `meets`,
/// `leave_over`, `allocated_over`, and `released*` queries without taking
/// `OBJECTS` read/write locks. Maintained with exact per-bit refcounts under
/// `OBJECTS.write()` so removal never produces false negatives.
const OBJ_PAGE_SHIFT: usize = 16;
const OBJ_PAGE_BITS: usize = 16_384;
const OBJ_PAGE_WORDS: usize = OBJ_PAGE_BITS / 64;
const OBJ_PAGE_MAX_CHECK: usize = 64;
static OBJ_PAGES: [AtomicU64; OBJ_PAGE_WORDS] = [const { AtomicU64::new(0) }; OBJ_PAGE_WORDS];

#[inline(always)]
fn obj_page_bit(page: usize) -> usize {
    ((page as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize
}

#[inline(always)]
fn obj_page_may_contain(addr: usize) -> bool {
    let bit = obj_page_bit(addr >> OBJ_PAGE_SHIFT);
    (OBJ_PAGES[bit >> 6].load(std::sync::atomic::Ordering::Acquire) & (1u64 << (bit & 63))) != 0
}

#[inline(always)]
fn obj_range_may_contain(start: usize, end: usize) -> bool {
    if end <= start {
        return false;
    }
    let first = start >> OBJ_PAGE_SHIFT;
    let last = (end - 1) >> OBJ_PAGE_SHIFT;
    if last.saturating_sub(first) >= OBJ_PAGE_MAX_CHECK {
        return true;
    }
    for p in first..=last {
        let bit = obj_page_bit(p);
        if (OBJ_PAGES[bit >> 6].load(std::sync::atomic::Ordering::Acquire) & (1u64 << (bit & 63))) != 0 {
            return true;
        }
    }
    false
}

struct ObjRegistry {
    map: BTreeMap<usize, Arc<Object>>,
    by_start: Option<crate::host::FastMap<usize, Arc<Object>>>,
    page_counts: Vec<u16>,
}

impl ObjRegistry {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            by_start: None,
            page_counts: Vec::new(),
        }
    }

    fn note_pages_add(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        if self.page_counts.is_empty() {
            self.page_counts.resize(OBJ_PAGE_BITS, 0);
        }
        let first = start >> OBJ_PAGE_SHIFT;
        let last = start.saturating_add(len).saturating_sub(1) >> OBJ_PAGE_SHIFT;
        for p in first..=last {
            let bit = obj_page_bit(p);
            let prev = self.page_counts[bit];
            self.page_counts[bit] = prev.saturating_add(1);
            if prev == 0 {
                OBJ_PAGES[bit >> 6].fetch_or(1u64 << (bit & 63), std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn note_pages_sub(&mut self, start: usize, len: usize) {
        if len == 0 || self.page_counts.is_empty() {
            return;
        }
        let first = start >> OBJ_PAGE_SHIFT;
        let last = start.saturating_add(len).saturating_sub(1) >> OBJ_PAGE_SHIFT;
        for p in first..=last {
            let bit = obj_page_bit(p);
            let prev = self.page_counts[bit];
            if prev == u16::MAX {
                continue;
            }
            let next = prev.saturating_sub(1);
            self.page_counts[bit] = next;
            if next == 0 {
                OBJ_PAGES[bit >> 6].fetch_and(!(1u64 << (bit & 63)), std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn insert(&mut self, object: Arc<Object>) {
        let start = object.start;
        let len = object.len;
        // Set occupancy bits BEFORE exposing in `map`/`by_start` so lock-free
        // readers never observe a false negative.
        self.note_pages_add(start, len);
        let prev = self.map.insert(start, object.clone());
        self.by_start
            .get_or_insert_with(crate::host::FastMap::default)
            .insert(start, object);
        if let Some(old) = prev {
            self.note_pages_sub(old.start, old.len);
        }
    }

    fn remove(&mut self, start: usize) -> Option<Arc<Object>> {
        let old = self.map.remove(&start)?;
        if let Some(by_start) = self.by_start.as_mut() {
            by_start.remove(&start);
        }
        self.note_pages_sub(old.start, old.len);
        Some(old)
    }
}

/// The objects by start; they do not overlap.
static OBJECTS: RwLock<ObjRegistry> = RwLock::new(ObjRegistry::new());
/// Whether any object was registered (asked first by the hot paths).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, ObjRegistry> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, ObjRegistry> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether any object was registered.
#[inline]
pub(crate) fn any() -> bool {
    ANY.load(Relaxed)
}

/// Another title buffer is registered over `[start, start + len)`, which
/// an object of the class's entry covers: two entries answer for its bytes
/// (counted, must be 0; said once).
pub(crate) fn registered_over(start: usize, len: usize) {
    if EVER[OVERLAID].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            "buffer objects: another buffer was registered over an object of the class, whose copy is not its own \
             (said once; counted)"
        );
    }
}

/// The objects of `map` sharing a byte with `[at, end)`.
fn meeting(map: &BTreeMap<usize, Arc<Object>>, at: usize, end: usize) -> impl Iterator<Item = &Arc<Object>> {
    map.range(..end).rev().take_while(move |(_, o)| o.start + o.len > at).map(|(_, o)| o)
}

/// The class's rule for a creation that allocated `[start, start + len)`
/// with these bind flags and mem_flags: the heap it lies in, or why it is
/// left out.
pub(crate) fn decide(bind: u16, mem_flags: u16, start: usize, len: usize) -> Result<Heap, Out> {
    if bind & 0x80 != 0 || bind == 0x104 || bind == 0x108 {
        return Err(Out::GpuWrite);
    }
    if (mem_flags >> 3) & 2 != 0 {
        return Err(Out::Readback);
    }
    if crate::regions::in_wc_heap(start, len) {
        Ok(Heap::WcHeap)
    } else if crate::regions::in_coherent(start, len) {
        Ok(Heap::Coherent)
    } else {
        Err(Out::Elsewhere)
    }
}

/// A candidate of the class was left out for `why` (counted).
pub(crate) fn left_out(why: Out) {
    add(OUT + why as usize, 1);
}

/// The title's creation of `object` returned true: it is in the registry
/// from now on, in place of any other object over its bytes (one whose
/// release was not seen: counted, must be 0), which are returned for the
/// caller to let their entries go. The check takes its first hash.
pub(crate) fn created(object: &Arc<Object>) -> Vec<Arc<Object>> {
    let stale: Vec<Arc<Object>> = {
        let mut reg = objects_mut();
        let over: Vec<usize> = meeting(&reg.map, object.start, object.start + object.len)
            .filter(|o| !Arc::ptr_eq(o, object))
            .map(|o| o.start)
            .collect();
        let stale: Vec<Arc<Object>> = over.into_iter().filter_map(|s| reg.remove(s)).collect();
        reg.insert(object.clone());
        ANY.store(true, std::sync::atomic::Ordering::Release);
        stale
    };
    for gone in &stale {
        crate::watch::contract_unregister(gone.start, gone.start.saturating_add(gone.len), false);
        crate::memory::unregister_slab(gone.start as u64);
    }
    crate::watch::contract_register(object.start, object.start.saturating_add(object.len), true);
    if object.len >= (256 << 10) {
        crate::memory::register_slab(object.start as u64, object.len as u64);
    }
    add(CREATED + object.heap as usize, 1);
    add(CREATED_BYTES + object.heap as usize, object.len as u64);
    add(if object.by_api { BY_API } else { AT_RETURN }, 1);
    add(STALE, stale.len() as u64);
    // (An object used inside its creation keeps the hash of what went up.)
    #[cfg(feature = "diagnostics")]
    if !object.used.load(Relaxed) {
        check::now(object);
    }
    stale
}

/// Another creation that allocated `[start, start + len)` and is not of the
/// class: objects still registered over it (releases not seen) are taken
/// out (counted with [`created`]'s) and returned.
pub(crate) fn allocated_over(start: usize, len: usize) -> Vec<Arc<Object>> {
    if !ANY.load(Relaxed) || len == 0 || !obj_range_may_contain(start, start.saturating_add(len)) {
        return Vec::new();
    }
    let mut reg = objects_mut();
    let over: Vec<usize> = meeting(&reg.map, start, start + len).map(|o| o.start).collect();
    if over.is_empty() {
        return Vec::new();
    }
    let stale: Vec<Arc<Object>> = over.into_iter().filter_map(|s| reg.remove(s)).collect();
    for gone in &stale {
        crate::watch::contract_unregister(gone.start, gone.start.saturating_add(gone.len), false);
        crate::memory::unregister_slab(gone.start as u64);
    }
    add(STALE, stale.len() as u64);
    stale
}

/// Whether a registered object, in the class or not, shares a byte with
/// `[start, start + len)`.
pub(crate) fn meets(start: usize, len: usize) -> bool {
    if !ANY.load(Relaxed) {
        return false;
    }
    let end = start.saturating_add(len.max(1));
    if !obj_range_may_contain(start, end) {
        return false;
    }
    meeting(&objects().map, start, end).next().is_some()
}

/// The title's creation of `object` on borrowed memory returned true: it is
/// in the registry from now on, unless another object holds a byte of its
/// memory (false: nothing is let go, the memory has a live owner). The
/// check takes its first hash.
pub(crate) fn created_borrowed(object: &Arc<Object>) -> bool {
    {
        let mut reg = objects_mut();
        if meeting(&reg.map, object.start, object.start + object.len).next().is_some() {
            return false;
        }
        reg.insert(object.clone());
        ANY.store(true, std::sync::atomic::Ordering::Release);
    }
    crate::watch::contract_register(object.start, object.start.saturating_add(object.len), true);
    if object.len >= (256 << 10) {
        crate::memory::register_slab(object.start as u64, object.len as u64);
    }
    add(BORROWED_IN + object.heap as usize, 1);
    add(BORROWED_IN_BYTES + object.heap as usize, object.len as u64);
    #[cfg(feature = "diagnostics")]
    check::now(object);
    true
}

/// A creation on borrowed memory in the two heaps was left out for `why`
/// (counted).
pub(crate) fn borrowed_out(why: Out) {
    add(BORROWED_OUT + why as usize, 1);
}

/// The release of the object at `start` (`gbuf_release_parts`, memory the
/// buffer owned): out of the registry (returned). An object on borrowed
/// memory there stays (its own release is [`released_borrowed`]).
pub(crate) fn released(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) || !obj_page_may_contain(start) {
        return None;
    }
    let mut reg = objects_mut();
    if reg.by_start.as_ref().and_then(|m| m.get(&start)).is_none_or(|o| o.borrowed) {
        return None;
    }
    let gone = reg.remove(start)?;
    drop(reg);
    crate::watch::contract_unregister(gone.start, gone.start.saturating_add(gone.len), false);
    crate::memory::unregister_slab(gone.start as u64);
    add(RELEASED, 1);
    Some(gone)
}

/// The release of a buffer on borrowed memory at `start` (`gbuf_release`):
/// the object on borrowed memory there, if any, out of the registry
/// (returned).
pub(crate) fn released_borrowed(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) || !obj_page_may_contain(start) {
        return None;
    }
    let mut reg = objects_mut();
    if !reg.by_start.as_ref().and_then(|m| m.get(&start)).is_some_and(|o| o.borrowed) {
        return None;
    }
    let gone = reg.remove(start)?;
    drop(reg);
    crate::watch::contract_unregister(gone.start, gone.start.saturating_add(gone.len), false);
    crate::memory::unregister_slab(gone.start as u64);
    add(BORROWED_RELEASED, 1);
    Some(gone)
}

/// The object at `start`, in the class or not.
#[inline]
pub(crate) fn at(start: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) || !obj_page_may_contain(start) {
        return None;
    }
    objects().by_start.as_ref()?.get(&start).cloned()
}

/// The object holding `address`, in the class or not.
#[inline]
pub(crate) fn holding(address: usize) -> Option<Arc<Object>> {
    if !ANY.load(Relaxed) || !obj_page_may_contain(address) {
        return None;
    }
    let reg = objects();
    if let Some(o) = reg.by_start.as_ref().and_then(|m| m.get(&address)) {
        return Some(o.clone());
    }
    reg.map
        .range(..=address)
        .next_back()
        .map(|(_, o)| o)
        .filter(|o| address < o.start + o.len)
        .cloned()
}

/// Whether all of `[at, at + len)` lies in one object of the class.
pub(crate) fn in_one(at: usize, len: usize) -> bool {
    holding(at).is_some_and(|o| o.in_class() && at + len.max(1) <= o.start + o.len)
}

/// The objects of the class sharing a byte with `[at, at + len)` leave it
/// for `why`.
pub(crate) fn leave_over(at: usize, len: usize, why: Leave) {
    if !ANY.load(Relaxed) || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    if !obj_range_may_contain(at, end) {
        return;
    }
    let mut first: Option<Arc<Object>> = None;
    let mut rest: Vec<Arc<Object>> = Vec::new();
    {
        let reg = objects();
        for o in meeting(&reg.map, at, end) {
            if o.in_class() {
                if first.is_none() {
                    first = Some(o.clone());
                } else {
                    rest.push(o.clone());
                }
            }
        }
    }
    if let Some(o) = first {
        o.leave(why);
        for o in rest {
            o.leave(why);
        }
    }
}

/// The layer is about to write title memory `[at, at + len)` (a copy-back,
/// a title copy carried out in title memory): the objects of the class
/// there leave it.
#[inline]
pub(crate) fn layer_writes(at: usize, len: usize) {
    if ANY.load(Relaxed) {
        leave_over(at, len, Leave::LayerWrite);
    }
}

/// A list of the title's names `[at, at + len)` as a copy's destination,
/// or a bottom-of-pipe write lands there: the objects of the class there
/// leave it before the copy is recorded, so the copy finds their mirrored
/// copies.
#[inline]
pub(crate) fn destination(at: usize, len: usize) {
    if ANY.load(Relaxed) {
        leave_over(at, len, Leave::CopyDest);
    }
}

/// W8A-8 (`03-gimzzy efeb417c`): `LARP_BUFOBJ_WRITE_EARLY` (default ON; `0` disables):
/// makes uploaded buffer objects leave the class BEFORE a writable UAV or root-UAV lookup
/// so that dispatch writes to the mirrored copy instead of losing writes on the uploaded copy.
pub(crate) fn write_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_BUFOBJ_WRITE_EARLY").is_none_or(|v| v != "0")
    })
}

#[inline]
pub(crate) fn shader_writable(at: usize, len: usize) {
    if len == 0 || !ANY.load(Relaxed) || !write_early() {
        return;
    }
    leave_over(at, len, Leave::ShaderWrites);
}

/// Evicts uploaded buffer objects overlapping `[address, address + len)` before
/// binding a writable UAV (`W14A-5`, `02-larpcity #370` `b1b80864a`).
/// Leaving at dispatch time would strand the first shader stores in the uploaded copy.
#[inline]
pub(crate) fn shader_writes(address: u64, len: u64) {
    if let Ok(at) = usize::try_from(address) {
        shader_writable(at, usize::try_from(len).unwrap_or(usize::MAX));
    }
}

#[cfg(test)]
/// Removes the test buffer object from the registry on drop (`02-larpcity #370`).
pub(crate) struct TestUploaded(usize);

#[cfg(test)]
impl TestUploaded {
    /// Registers a disjoint borrowed allocation for the lifetime of the guard.
    pub(crate) fn register(start: usize, len: usize) -> Self {
        let object = Object::new(start, len, 0, 0, Heap::Coherent, false, true);
        assert!(created_borrowed(&object), "test allocation already registered");
        Self(start)
    }
}

#[cfg(test)]
impl Drop for TestUploaded {
    fn drop(&mut self) {
        let _ = released_borrowed(self.0);
    }
}

/// Write locks opened on objects so far, counted after the object's own
/// count ([`opened`]).
static OPENED: AtomicU64 = AtomicU64::new(0);
/// Write locks currently open across all buffer objects (lock-free fast path
/// so `HostList::heap_pass_refresh` skips scanning ~2,600 uploaded objects
/// when zero write locks are open).
static OPEN_NOW: AtomicUsize = AtomicUsize::new(0);

/// Whether any buffer object currently has an open write lock.
#[inline]
pub(crate) fn any_open_lock() -> bool {
    OPEN_NOW.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// A write lock (any mode but read) was opened on `object` (`tex_lock`
/// returned true).
pub(crate) fn lock_opened(object: &Object) {
    crate::watch::contract_lock_open(object.start, object.start.saturating_add(object.len));
    object.open.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    OPEN_NOW.fetch_add(1, std::sync::atomic::Ordering::Release);
    OPENED.fetch_add(1, std::sync::atomic::Ordering::Release);
    object.events.fetch_add(1, Relaxed);
    add(LOCKS, 1);
}

/// Write locks opened on objects so far. Read before an object's
/// [`Object::lock_open`]: that shows every lock this count includes. While
/// it stands, no lock on any object opened, so one open now was open since
/// the count was read: a list's ask of an object's copy since then saw it
/// open and noted the use (`crate::host::HostList::note_open_use`). This
/// is how a table's entry of an object's copy is asked once per list and
/// again only after a lock opens (`crate::draw`'s `Seen`).
#[inline(always)]
pub(crate) fn opened() -> u64 {
    OPENED.load(std::sync::atomic::Ordering::Acquire)
}

/// A close of a write lock on `object` begins (before [`lock_closing`]); paired
/// with [`close_ends`] once its upload is queued so [`Object::close_queued`] never
/// skips an in-flight close upload.
#[inline]
pub(crate) fn close_begins(object: &Object) {
    object.closing.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// The close started by [`close_begins`] has finished queueing its upload.
#[inline]
pub(crate) fn close_ends(object: &Object) {
    object.closing.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
}

/// A write lock on `object` closes (`tex_unlock` at entry): whether one
/// was seen open.
pub(crate) fn lock_closing(object: &Object) -> bool {
    let seen = object
        .open
        .fetch_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |n| n.checked_sub(1),
        )
        .is_ok();
    if seen {
        let _ = OPEN_NOW.fetch_update(
            std::sync::atomic::Ordering::Release,
            Relaxed,
            |cur| Some(cur.saturating_sub(1)),
        );
    }
    object.events.fetch_add(1, Relaxed);
    let end = object.start.saturating_add(object.len);
    crate::watch::contract_lock_close(object.start, end, object.start, end);
    if !seen {
        add(CLOSES_UNSEEN, 1);
    }
    seen
}

/// What a close of a write lock did with the object's bytes.
#[derive(Clone, Copy)]
pub(crate) enum Closed {
    /// They went up to its copy.
    Sent,
    /// No copy yet: its first use reads title memory.
    BeforeUse,
}

/// A close of a write lock on `object` was handled.
pub(crate) fn closed(object: &Object, how: Closed) {
    match how {
        Closed::Sent => {}
        Closed::BeforeUse => {
            add(CLOSES_BEFORE_USE, 1);
            #[cfg(feature = "diagnostics")]
            check::now(object);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// Why an object's bytes went up.
#[derive(Clone, Copy)]
pub(crate) enum Sent {
    /// Its first use.
    First,
    /// A write lock closed.
    Close,
}

/// `object`'s bytes, `bytes` (read from title memory now), go up to its
/// copy for `why` (counted; the check takes their hash).
pub(crate) fn sent(object: &Object, why: Sent, bytes: &[u8]) {
    let (n, b) = match why {
        Sent::First => (FIRST_USES, FIRST_BYTES),
        Sent::Close => (CLOSES, CLOSE_BYTES),
    };
    add(n, 1);
    add(b, bytes.len() as u64);
    #[cfg(feature = "diagnostics")]
    check::sent(object, bytes);
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// A list of a program that stores by address declared every copy in the
/// by-address directory written, and one is an object's (`crate::memory`):
/// not acted on, counted.
pub(crate) fn directory_declared() {
    add(DIRECTORY, 1);
}

/// An upload of `object` at a submission is an event of its bytes (the
/// check's generation moves with it).
pub(crate) fn lock_event(object: &Object) {
    object.events.fetch_add(1, Relaxed);
}

/// An object's bytes went up at the submission of a list that used it
/// under an open write lock (counted).
pub(crate) fn sent_at_submission(bytes: u64) {
    add(AT_SUBMIT, 1);
    add(AT_SUBMIT_BYTES, bytes);
}

/// An upload of an object's bytes found no upload memory (counted).
pub(crate) fn no_upload() {
    add(NO_UPLOAD, 1);
}

/// An upload arena was made (`crate::shadow`'s upload memory), or an
/// upload over an arena's piece got a buffer of its own (counted).
pub(crate) fn upload_memory(arena: bool, bytes: u64) {
    if arena {
        add(ARENAS, 1);
        add(ARENA_BYTES, bytes);
    } else {
        add(OWN_UPLOADS, 1);
        add(OWN_UPLOAD_BYTES, bytes);
    }
}

// ----- Counts -----

const CREATED: usize = 0;
const CREATED_BYTES: usize = CREATED + 2;
const BY_API: usize = CREATED_BYTES + 2;
const AT_RETURN: usize = BY_API + 1;
const OUT: usize = AT_RETURN + 1;
const RELEASED: usize = OUT + OUTS;
const STALE: usize = RELEASED + 1;
const FIRST_USES: usize = STALE + 1;
const FIRST_BYTES: usize = FIRST_USES + 1;
const CLOSES: usize = FIRST_BYTES + 1;
const CLOSE_BYTES: usize = CLOSES + 1;
const CLOSES_BEFORE_USE: usize = CLOSE_BYTES + 1;
const CLOSES_UNSEEN: usize = CLOSES_BEFORE_USE + 1;
const LOCKS: usize = CLOSES_UNSEEN + 1;
const LEFT: usize = LOCKS + 1;
const USES_OPEN: usize = LEFT + LEAVES;
const SUBMITTED_OPEN: usize = USES_OPEN + 1;
/// By [`Miss`] ([`MISSES`]).
const MISS: usize = SUBMITTED_OPEN + 1;
const NO_UPLOAD: usize = MISS + MISSES;
const ARENAS: usize = NO_UPLOAD + 1;
const ARENA_BYTES: usize = ARENAS + 1;
const OWN_UPLOADS: usize = ARENA_BYTES + 1;
const OWN_UPLOAD_BYTES: usize = OWN_UPLOADS + 1;
const CHECKS: usize = OWN_UPLOAD_BYTES + 1;
const CHECK_BYTES: usize = CHECKS + 1;
const CHANGED: usize = CHECK_BYTES + 1;
const UNREADABLE: usize = CHANGED + 1;
const OVERLAID: usize = UNREADABLE + 1;
const DIRECTORY: usize = OVERLAID + 1;
const AT_SUBMIT: usize = DIRECTORY + 1;
const AT_SUBMIT_BYTES: usize = AT_SUBMIT + 1;
/// Creations on borrowed memory in the two heaps: in the class by heap
/// (count, bytes), left out by [`Out`], objects of them released.
const BORROWED_IN: usize = AT_SUBMIT_BYTES + 1;
const BORROWED_IN_BYTES: usize = BORROWED_IN + 2;
const BORROWED_OUT: usize = BORROWED_IN_BYTES + 2;
const BORROWED_RELEASED: usize = BORROWED_OUT + OUTS;
const N: usize = BORROWED_RELEASED + 1;

/// Since the start.
static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
fn add(what: usize, n: u64) {
    EVER[what].fetch_add(n, Relaxed);
}

// ----- The miss count -----

/// What an address the miss count found is.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Miss {
    /// Begun inside a registered buffer and ending beyond it.
    Crossing = 0,
    /// Nothing known.
    Unknown = 1,
}

const MISSES: usize = 2;

#[cfg(feature = "diagnostics")]
const MISS_WORDS: [&str; MISSES] = ["begun inside a registered buffer and ending beyond it", "nothing known"];

/// The misses since the start by who asked and what the address was.
#[cfg(feature = "diagnostics")]
static MISSED: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, [u64; MISSES])>> =
    std::sync::Mutex::new(Vec::new());

/// Whether `[address, address + len)` is an ask the miss count takes: the
/// address in one of the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn counts_miss(address: usize) -> bool {
    crate::regions::in_wc_heap(address, 0) || crate::regions::in_coherent(address, 0)
}

/// An ask for `[address, address + len)` made at `who` found no registered
/// object; `what` the address is. Counted; the first of each pair said
/// with its address.
#[cfg(feature = "diagnostics")]
pub(crate) fn missed(address: usize, len: usize, who: &'static std::panic::Location<'static>, what: Miss) {
    add(MISS + what as usize, 1);
    seen::missed(address, address.saturating_add(len.max(1)));
    let first = {
        let mut by = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, who)) {
            Some(e) => {
                e.1[what as usize] += 1;
                e.1[what as usize] == 1
            }
            None => {
                let mut n = [0; MISSES];
                n[what as usize] = 1;
                by.push((who, n));
                true
            }
        }
    };
    if first {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            len,
            asked_at = %who,
            reservation = crate::regions::describe(crate::regions::base_of(address)),
            "buffer objects: an ask in the two heaps found no registered object ({}; said once per asker and kind; \
             counted)",
            MISS_WORDS[what as usize]
        );
    }
}

// ----- The open-lock count -----

/// The objects used under an open lock, by start: (bytes, bind, lists that
/// used it recorded while a write lock on it was open, of them submitted
/// with it still open, its creation chain).
#[cfg(feature = "diagnostics")]
static OPEN_USES: std::sync::Mutex<BTreeMap<usize, (usize, u16, u64, u64, [u64; crate::writers::DEPTH])>> =
    std::sync::Mutex::new(BTreeMap::new());

/// A list used `object` while a write lock on it was open (once per list
/// and object: `crate::host::HostList::note_open_use`).
#[cfg(feature = "diagnostics")]
pub(crate) fn used_open(object: &Object) {
    add(USES_OPEN, 1);
    let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry(object.start).or_insert((object.len, object.bind, 0, 0, object.chain));
    e.2 += 1;
}

/// A list that used `objects` under open locks is being submitted: those
/// whose lock is open still are counted (must be 0).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitting(objects: Vec<Arc<Object>>) {
    for o in objects.iter().filter(|o| o.lock_open() && o.in_class()) {
        add(SUBMITTED_OPEN, 1);
        let first = {
            let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
            let e = map.entry(o.start).or_insert((o.len, o.bind, 0, 0, o.chain));
            e.3 += 1;
            e.3 == 1
        };
        if first {
            tracing::debug!(
                address = format_args!("{:#x}", o.start),
                size = o.len,
                bind = format_args!("{:#x}", o.bind),
                created_by = crate::writers::chain_text(&o.chain),
                "buffer objects: a list that uses an object was submitted while a write lock on it was open (said once \
                 per object; counted)"
            );
        }
    }
}

// ----- The check -----

/// Diagnostics builds: whether each object's title bytes change only at its events: each is hashed at its
/// creation, its uploads and the closes before its first use, and up to 16 MiB a frame hashed again where no
/// write lock is open; a difference is a write with no event.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};

    use super::{CHANGED, CHECK_BYTES, CHECKS, Object, UNREADABLE, add, objects};

    /// Title bytes hashed again per frame, at most.
    const PER_FRAME: usize = 16 << 20;


    pub(crate) fn hash(bytes: &[u8]) -> u64 {
        let h = blake3::hash(bytes);
        let mut first = [0u8; 8];
        first.copy_from_slice(&h.as_bytes()[..8]);
        u64::from_le_bytes(first)
    }

    /// The hash of `object`'s title bytes now; `None` if a page of them
    /// cannot be read.
    fn read(object: &Object) -> Option<u64> {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            s.clear();
            s.resize(object.len, 0);
            crate::finals::reading(crate::finals::Reader::Check);
            if !crate::host::read_title(object.start as *const u8, &mut s) {
                return None;
            }
            add(CHECK_BYTES, object.len as u64);
            Some(hash(&s))
        })
    }

    /// `object`'s title bytes are as its last event left them: hashed now.
    pub(crate) fn now(object: &Object) {
        if !crate::perf_flags::diag_checks() {
            return;
        }
        let events = object.events.load(Relaxed);
        let sum = read(object);
        if sum.is_none() {
            add(UNREADABLE, 1);
        }
        *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, sum));
    }

    /// `bytes`, read from `object`'s title memory just now, went up.
    pub(crate) fn sent(object: &Object, bytes: &[u8]) {
        if !crate::perf_flags::diag_checks() {
            return;
        }
        let events = object.events.load(Relaxed);
        *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, Some(hash(bytes))));
    }

    /// Where the sweep goes on from, and the frame it last ran in.
    static CURSOR: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

    /// Once a frame (called at each submission): up to [`PER_FRAME`] bytes
    /// of objects with no write lock open hashed again, in address order
    /// from where the last sweep stopped, and held against the hash of
    /// their last event. A lock opened or an event made while hashing
    /// leaves the object unjudged.
    pub(crate) fn sweep() {
        if !crate::perf_flags::diag_checks() {
            return;
        }
        let frame = crate::frame::current();
        let from = {
            let mut c = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
            if c.1 == frame {
                return;
            }
            c.1 = frame;
            c.0
        };
        // The ring members the GPU owns in the write-combined heap, by the
        // same rule.
        crate::wcheap::check::sweep();
        let mut todo: Vec<Arc<Object>> = Vec::new();
        let mut bytes = 0usize;
        let mut next = 0usize;
        {
            let reg = objects();
            let map = &reg.map;
            for (&start, o) in map.range(from..).chain(map.range(..from)) {
                if bytes >= PER_FRAME {
                    next = start;
                    break;
                }
                if !o.in_class() || o.lock_open() {
                    continue;
                }
                bytes += o.len;
                todo.push(o.clone());
            }
        }
        CURSOR.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
        for o in todo {
            let before = o.events.load(Relaxed);
            let Some((at, Some(kept))) = *o.check.lock().unwrap_or_else(|e| e.into_inner()) else {
                continue;
            };
            if at != before || o.lock_open() {
                continue;
            }
            let now = read(&o);
            add(CHECKS, 1);
            // The lock state read again after hashing.
            if o.events.load(Relaxed) != before || o.lock_open() || !o.in_class() {
                continue;
            }
            match now {
                Some(now) if now != kept => changed(&o),
                _ => {}
            }
        }
    }

    /// `object`'s title bytes changed with no event: counted, said once
    /// per creation chain.
    fn changed(object: &Object) {
        add(CHANGED, 1);
        static SAID: Mutex<Vec<[u64; crate::writers::DEPTH]>> = Mutex::new(Vec::new());
        let first = {
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            let first = !said.contains(&object.chain);
            if first {
                said.push(object.chain);
            }
            first
        };
        // Taken again: what it holds now is the next judge.
        now(object);
        if first {
            tracing::warn!(
                address = format_args!("{:#x}", object.start),
                size = object.len,
                bind = format_args!("{:#x}", object.bind),
                mem_flags = format_args!("{:#x}", object.mem_flags),
                heap = ?object.heap,
                created_by = crate::writers::chain_text(&object.chain),
                "buffer objects: an object's title bytes changed with no event of the title's (a write with no lock; \
                 said once per creation chain; counted)"
            );
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::wcheap::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::Mutex;
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    let (alive, alive_bytes, left, left_bytes, used) = {
        let reg = objects();
        let mut v = (0u64, 0u64, 0u64, 0u64, 0u64);
        for o in reg.map.values() {
            if o.in_class() {
                v.0 += 1;
                v.1 += o.len as u64;
                v.4 += u64::from(o.used.load(Relaxed));
            } else {
                v.2 += 1;
                v.3 += o.len as u64;
            }
        }
        v
    };
    let [copies, copy_bytes] = crate::shadow::uploaded_copies();
    tracing::debug!(
        "  buffer objects: now {alive} in the class ({:.1} MB), {used} of them used, {copies} \
         copies holding {:.1} MB of the card's memory (each on 64 KiB); {left} registered that left the class ({:.1} \
         MB); per frame created in the write-combined heap {:.1} ({:.2} MB), in the coherent heap {:.1} ({:.2} MB); \
         registered by the API's creation {:.1}, at the creation's return {:.1}; candidates left out: a GPU-write bind \
         {:.1}, the readback mark {:.1}, memory elsewhere {:.1}, readback objects (the GPU's) {:.1}; released {:.1}; since \
         the start {} objects let go at a creation over them (release not seen; expected 0), {} other buffers registered over an object (expected 0)",
        alive_bytes as f64 / 1e6,
        copy_bytes as f64 / 1e6,
        left_bytes as f64 / 1e6,
        per(CREATED + Heap::WcHeap as usize),
        mb(CREATED_BYTES + Heap::WcHeap as usize),
        per(CREATED + Heap::Coherent as usize),
        mb(CREATED_BYTES + Heap::Coherent as usize),
        per(BY_API),
        per(AT_RETURN),
        per(OUT + Out::GpuWrite as usize),
        per(OUT + Out::Readback as usize),
        per(OUT + Out::Elsewhere as usize),
        per(OUT + Out::ReadbackObject as usize),
        per(RELEASED),
        ever[STALE],
        ever[OVERLAID],
    );
    let (borrowed, borrowed_bytes) = {
        let reg = objects();
        reg.map.values().filter(|o| o.borrowed).fold((0u64, 0u64), |(n, b), o| (n + 1, b + o.len as u64))
    };
    let outs: Vec<String> = (0..OUTS)
        .map(|i| format!("{} {:.2} ({} since the start)", OUT_WORDS[i], per(BORROWED_OUT + i), ever[BORROWED_OUT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects on borrowed memory (a creation's memory field set by its caller, in the two heaps): now \
         {borrowed} registered ({:.3} MB); per frame in the class in the write-combined heap {:.2} ({:.3} MB), in the \
         coherent heap {:.2} ({:.3} MB), since the start {}; left out: {}; released {:.2} ({} since the start)",
        borrowed_bytes as f64 / 1e6,
        per(BORROWED_IN + Heap::WcHeap as usize),
        mb(BORROWED_IN_BYTES + Heap::WcHeap as usize),
        per(BORROWED_IN + Heap::Coherent as usize),
        mb(BORROWED_IN_BYTES + Heap::Coherent as usize),
        ever[BORROWED_IN] + ever[BORROWED_IN + 1],
        outs.join(", "),
        per(BORROWED_RELEASED),
        ever[BORROWED_RELEASED],
    );
    tracing::debug!(
        "  buffer objects per frame, uploads from title memory: first uses {:.1} ({:.2} MB), at a write lock's close \
         {:.1} ({:.2} MB); closes before the first use (nothing sent) {:.1}; write locks opened {:.1}, closes with no \
         lock seen open {:.1}; uploads with no upload memory {:.1}; upload arenas made {:.2} ({:.2} MB), uploads with \
         a buffer of their own {:.2} ({:.2} MB); since the start {} first uses, {} closes sent up; sent at the \
         submission of a list that used the object under an open lock {:.1} ({:.2} MB)",
        per(FIRST_USES),
        mb(FIRST_BYTES),
        per(CLOSES),
        mb(CLOSE_BYTES),
        per(CLOSES_BEFORE_USE),
        per(LOCKS),
        per(CLOSES_UNSEEN),
        per(NO_UPLOAD),
        per(ARENAS),
        mb(ARENA_BYTES),
        per(OWN_UPLOADS),
        mb(OWN_UPLOAD_BYTES),
        ever[FIRST_USES],
        ever[CLOSES],
        per(AT_SUBMIT),
        mb(AT_SUBMIT_BYTES),
    );
    let leaves: Vec<String> = (0..LEAVES)
        .map(|i| format!("{} {:.2} ({} since the start)", LEAVE_WORDS[i], per(LEFT + i), ever[LEFT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects that left the class, per frame by reason (expected 0): {}; objects' copies \
         in the by-address directory when a program that stores by address was recorded (not taken as a write) {:.1} \
         ({} since the start)",
        leaves.join(", "),
        per(DIRECTORY),
        ever[DIRECTORY],
    );
    let misses: Vec<String> = (0..MISSES)
        .map(|i| format!("{} {:.1} ({} since the start)", MISS_WORDS[i], per(MISS + i), ever[MISS + i]))
        .collect();
    let by: Vec<String> = {
        let missed = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&'static std::panic::Location<'static>, [u64; MISSES])> = missed.clone();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
        rows.iter()
            .take(12)
            .map(|(at, n)| format!("{at} {}/{}", n[0], n[1]))
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the miss count (asks in the two heaps that found no registered object) per frame: {}; by who \
         asked since the start (crossing/unknown): {}",
        misses.join(", "),
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
    );
    seen::report();
    let objects: Vec<String> = {
        let map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(usize, &(usize, u16, u64, u64, [u64; crate::writers::DEPTH]))> =
            map.iter().map(|(&s, v)| (s, v)).collect();
        rows.sort_by_key(|r| std::cmp::Reverse((r.1.3, r.1.2)));
        rows.iter()
            .take(10)
            .map(|(s, v)| {
                format!(
                    "{s:#x} {} bytes bind {:#x}: {} lists, {} submitted open, created by {}",
                    v.0,
                    v.1,
                    v.2,
                    v.3,
                    crate::writers::chain_text(&v.4)
                )
            })
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the open-lock count: lists recorded using an object while a write lock on it was open, per \
         frame {:.2}, since the start {}; of them submitted with it still open since the start {} (their objects go up at that submission); by \
         object: {}",
        per(USES_OPEN),
        ever[USES_OPEN],
        ever[SUBMITTED_OPEN],
        if objects.is_empty() { "none".to_owned() } else { objects.join("; ") },
    );
    rings::report();
    tracing::debug!(
        "  buffer objects checked per frame: {:.0} objects hashed again ({:.1} MB \
         read for hashes in all); since the start {} objects whose title bytes changed with no event (expected 0), \
         {} hashes not taken (bytes not readable)",
        per(CHECKS),
        mb(CHECK_BYTES),
        ever[CHANGED],
        ever[UNREADABLE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_writes_leave_only_overlapping_objects() {
        // Use a dedicated high synthetic address block disjoint from live allocations.
        let start = usize::MAX - 4096;
        let guards = [0usize, 64, 128, 192].map(|off| TestUploaded::register(start + off, 64));
        assert!(guards.iter().all(|g| in_one(g.0, 64)));

        // Zero-length write evicts nothing.
        shader_writes((start + 65) as u64, 0);
        assert!(guards.iter().all(|g| in_one(g.0, 64)));

        // Span crossing objects 1 and 2 evicts only objects 1 and 2.
        shader_writes((start + 64) as u64, 65);
        assert!(in_one(guards[0].0, 64));
        assert!(!in_one(guards[1].0, 64));
        assert!(!in_one(guards[2].0, 64));
        assert!(in_one(guards[3].0, 64));
        assert_eq!(at(guards[1].0).unwrap().left.load(Relaxed), Leave::ShaderWrites as u8);
        assert_eq!(at(guards[2].0).unwrap().left.load(Relaxed), Leave::ShaderWrites as u8);

        // Trailing 1-byte overlap evicts object 3 while leaving object 0 untouched.
        shader_writes((start + 255) as u64, 8);
        assert!(!in_one(guards[3].0, 64));
        assert!(in_one(guards[0].0, 64));

        drop(guards);
        assert!(at(start).is_none());
    }

    #[test]
    fn object_lifecycle_drives_watch_contract_and_leave_unregisters() {
        let start = 0x7000_5000_0000usize;
        let len = 256 << 10;
        let end = start + len;
        let obj = Object::new(start, len, 0, 0, Heap::Coherent, false, false);
        assert!(created(&obj).is_empty());
        assert!(crate::watch::contract_is_covered_for_test(start, end));

        lock_opened(&obj);
        let _ = lock_closing(&obj);
        assert!(crate::watch::contract_is_covered_for_test(start, end));

        obj.leave(Leave::CopyDest);
        assert!(!crate::watch::contract_is_covered_for_test(start, end));

        let gone = released(start);
        assert!(gone.is_some());
        crate::watch::contract_unregister(start, end, false);
        crate::memory::unregister_slab(start as u64);
    }

    #[test]
    fn first_use_ensures_watch_contract_before_created_returns() {
        let start = 0x7000_6000_0000usize;
        let len = 128 << 10;
        let end = start + len;
        let obj = Object::new(start, len, 0, 0, Heap::WcHeap, true, false);
        assert!(!crate::watch::contract_is_covered_for_test(start, end));
        obj.first_use();
        assert!(crate::watch::contract_is_covered_for_test(start, end));
        crate::watch::contract_unregister(start, end, false);
        assert!(!crate::watch::contract_is_covered_for_test(start, end));
    }
}
