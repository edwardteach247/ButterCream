// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! Streamed mip levels held on the card only, under handles.
//!
//! The title's mip streaming kept the address of a range of its memory in a
//! texture's memory field (+0x18) and in a job entry, read the levels' bytes
//! into that range and made its views at the address. Its functions that did
//! so are replaced whole (`apps/larp` `mips.rs`) and ask this module for a
//! handle where they asked the pager for a range: the levels' bytes pass
//! through a buffer of this module's for the time of their read, are detiled
//! into upload memory and copied into a host texture, and the title's views
//! of the texture are host views of the handle's texture.
//!
//! A mip handle is one range of the title's: a level set the title loads whole
//! into a range of its own ([`Kind::Whole`]: one handle per load), or a
//! texture's in-place memory from its first in-place residency to its
//! release ([`Kind::InPlace`]: the handle stays while the level set changes
//! under it, [`set_levels`]). A piece of a range is named by its offset from
//! the value the title's memory field held for the range; nothing is added
//! to a handle.
//!
//! Every function here may be called on any thread and takes no lock of the
//! title's; none calls into the title. The title's mip functions call them
//! on the stream tick's thread under `g_tex_mip_lock`, the view writers on
//! whatever thread makes or views a texture.
//!
//! **Handles.** Bit 62 ([`HANDLE`]), a generation of 16 bits and an index of
//! 24 bits (bits 24-39 and 0-23); the bits between are 0, as a view's
//! record carries the 40 below them where a placed view has its address
//! (`crate::descriptor` `MIP`). An index goes back to the end of a queue at
//! its handle's release and its generation moves on (never to 0), so a
//! handle used after its release names no record (counted), and generation
//! 0 names none ever: a value of another shape is recorded so.
//!
//! **Changes.** A handle's level set changes only through a change: the
//! hand-out's (the levels from `first`), or one [`set_levels`] opens. Each
//! has a host texture of its own (`crate::texevents::Hosted`, made by the
//! first that needs it) of the levels from its first on, and the new levels
//! (those the handle did not hold before it: all of a hand-out's). A read
//! of the change ([`read_into`]) gets a buffer of the read's size; when all
//! its bytes have landed, the levels of the change whose bytes lie whole in
//! it (by the class layout's offsets, slice after slice) are detiled into
//! upload memory and their uploads into the change's texture queued, on the
//! thread that landed the last bytes. A change is complete when it was
//! [`issued`] and all its buffers are detiled, and the changes of a handle
//! complete in the order they were opened (the first waits for none; a
//! later one for the one before): at completion the levels it keeps are
//! copied on the card from the texture the handle shows (the one before
//! it), its texture becomes the handle's (the registry's entry at the
//! handle, `crate::texevents::handle_shows`), and the slots showing the
//! handle are made again at the next drain, after its copies.
//!
//! A texture per change, where the console mapped pages into one range: a
//! host texture whose levels come and go in place would be a reserved
//! (tiled) one, which Direct3D 12 guarantees at this layer's floor only for
//! a single 2D texture (an array or cube with a full chain needs tier 4, a
//! volume tier 3; vkd3d-proton refuses the same). One path serves every
//! kind. The bytes are detiled on the CPU: detiling on the card would save
//! the CPU's second pass over them, not the buffer.
//!
//! **Completion.** A buffer's bytes land in pieces (a read is cut into
//! requests that finish on several workers in any order): each request
//! that names memory in a buffer says so when it ends ([`landed`], with the
//! bytes of its destination), and the buffer is complete when every byte of
//! it has landed. A byte two requests bring (requests that overlap, or one
//! said twice) counts once, and is said: the sizes said adding up to the
//! buffer's is no completion, as bytes no request has written yet would be
//! detiled. The storage queue writes a request's status entry after that
//! call, so a change is complete, and its copies queued, before the title's
//! poll can see its reads done.
//!
//! **Order.** The uploads, card copies and exchanges are one list in the
//! order they were queued (`Host::texture_send`, ahead of the submission's
//! lists): a change's uploads come before its completion, which comes after
//! the completion of the change before it, so a card copy follows its
//! source's uploads. Until the drain that sends a new texture's copies, a
//! making of a slot showing the handle finds the texture before it
//! (`crate::texevents::handle_shows`), whose copies are ahead of every list
//! sent since; a slot made again is held on its old texture until the
//! new one's copies run before every list that can read it
//! (`crate::texevents::hold`).
//!
//! **Locks.** One lock over the handles and their buffers, taken before the
//! registry's and the upload queue's, never under either. The detiling runs
//! with no lock; what it made is queued under the handles' lock, with the
//! completion that may follow.
//!
//! **Release.** The record goes, and the entry with it
//! (`crate::texevents::handle_released`): the slots showing its texture keep
//! it until their lists have finished (`crate::texevents::linger`), and the
//! texture is retired when no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle are kept until
//! their bytes have landed, and dropped then.
//!
//! A buffer's memory is not dropped with the buffer: what holds it is the
//! buffer (until every byte has landed) and each storage request that names
//! memory in it, from the request's enqueue, where its destination is asked
//! ([`destination`], a [`Hold`]), to its end ([`landed`], or the request
//! dropped unrun). It is freed with the last of them, so a request still to
//! start or still writing never writes memory that is gone, whatever the
//! bytes said landed; and while a request holds it no other buffer is made
//! at its address, so a request's end names its own buffer.
//!
//! **Kept textures.** A mip handle's texture is named by its content
//! ([`Name`]): the hash of its mip file's path (the file record's +36), the
//! texinfo's index in that file, and the first title level it holds; what
//! names the bytes of a level set for the whole run.
//! Not the file's index or the texinfo's address (reused
//! after an unregister), not the texture's key alone (two files may hold
//! it). The name has no kind: a level's texels on the card are the same
//! whichever read brought them, whole or in place, shifted or not (the
//! host texture of a description and first level is one shape,
//! `crate::texevents::handle_shape`; the kind and `shifted` change only
//! where the read's bytes lie, which the detiling undoes). That is a
//! premise, checked by `LARP_KEPT_CHECK` ([`kept_check`]).
//!
//! The store ([`Store`], under the handles' lock) indexes every complete
//! such texture on the card by its name, with its users: the handles that
//! show it and the open changes that took it. A texture enters it when a
//! change that made it completes with every piece of its levels in it (its
//! own reads and the card copies of the levels it keeps, from a texture
//! that was whole too); one of a name whose texture a handle shows already
//! is shown, not indexed, and retired as before. A texture whose users are
//! gone is kept (the kept side): where it was retired before, at its
//! handle's release and when a completed change puts another texture in
//! its place. One the host never made is not kept; one the title's CPU
//! reads (`cpu_read`) is never named. Loaded handles have no name.
//!
//! Where a change is opened ([`hand_out`], [`set_levels`]) the store is
//! asked for the name at the change's first level. Found (shown, or kept:
//! the kept one goes back to the shown side), the change takes that
//! texture as a user: no buffer, no read, no detiling, no upload, no card
//! copy, and it is complete when it is [`issued`] (in its turn among the
//! handle's changes, as a drop in place is). The front end asks
//! ([`wants_reads`]) and makes no storage read for such a change; the
//! job's stamp, lists and the pool's count stay the title's. Not found, the
//! change is as before.
//!
//! The order that makes a found texture safe to show: a texture is in the
//! store only once the change that made it completed, and that change
//! queued every op that writes the texture (its uploads, the card copies
//! into it) before its own exchange, under the queue's lock; nothing writes
//! a texture after that. The found change's exchange is queued after them,
//! so the drain sends the texture's copies (if they are still queued: a
//! texture shown, or kept, before its first drain) ahead of the exchange
//! and of the slots it makes again; the texture's `sent` is its first
//! drain's, kept (`crate::texevents::Hosted::set_sent`), so a slot made
//! to show a texture drained long ago is not held, and one drained in the
//! same submission is held until that submission's lists are behind it, as
//! any new texture. A texture shown by two handles is two registry entries
//! of one `Hosted` (`crate::texevents::handle_shows`): the `Arc` is the
//! card resource and its drain state, shared; what is per entry (its
//! slots, their holds and lingers) is the registry's, by handle.
//!
//! **The limit.** The kept textures are a cache of the card's budget
//! (`crate::cardmem`): they may hold what the target leaves. While the
//! card's use is far under the target nothing is dropped, and the host
//! textures' heaps grow as they fill (`crate::texheap`). Near it they stop
//! growing, and the kept side is dropped least recently kept first until
//! the heaps' free space is the budget's reserve and what the use is past
//! the target less the reserve: `free >= use + reserve - target`, so that
//! what is in use and not free space fits under the target with the
//! reserve, which the next textures take. With the use past the target
//! from other pools that asks for more free space than the reserve, down
//! to nothing kept: a heap all of whose textures went is given back to the
//! system by the allocator. The measure is the heaps' free space and not
//! the system's figure alone, because a dropped texture's piece goes back
//! to its heap and the heap stays while a texture is in it: the memory in
//! use does not fall at once, and dropping while it is above a limit
//! emptied the store (in a driven run with a limit of 15 GB, 3.4 GB of kept
//! textures went in six seconds with the use unchanged, and nothing was
//! kept after). Looked
//! at once a frame, where a texture is kept or a submission is sent
//! ([`submission`]); the bytes dropped count as free until their textures
//! can have gone. Nothing a user holds is dropped. The title's pool count never holds a kept texture: the release
//! counts as before.
//!
//! **Loaded handles.** A third kind beside the two above: a loaded
//! texture's (one whose place constructor is `tex_init_loaded_q`, replaced
//! whole in the front end), from its place to its release. Its bytes come
//! with its resource's physical chunk, read into the arena before the place,
//! so the handle is handed out with them ([`hand_out_loaded`]): they are
//! detiled there, on the placing thread, by the full layout of the
//! description, its upload queued with the handle's exchange, and the handle
//! is complete at once and never changes its level set (the mip handles'
//! calls refuse it, counted). Its views are the handle's as for the other
//! kinds. Its texture rests in the shader-read and copy-source states
//! (`crate::texevents::Hosted::for_loaded`): a view and a copy out of it
//! both read it there with no move.
//!
//! The handle lives while the texture's memory field or a resource object
//! of the layer's names it: the field by the front end's word
//! ([`field_names`]: once `tex_create_d3d_resource` returned, and at the
//! replaced `tex_release`), an object from its making at the handle
//! ([`object_asked`], `crate::resource` `at_handle`: its texture is the
//! handle's, which a list moves for a use its resting state does not hold
//! and back before it closes, `HostList::own_use`) to its last Release
//! ([`object_gone`]). One that nothing names when the field is first said
//! is released there, counted.
//!
//! A CPU reader's image of a level ([`level_image`]) is made when it
//! asks, since which textures are read is known only then: from the
//! upload memory while the upload has not gone to the queue, else by a copy
//! on the card into a read-back buffer that the asking thread waits for. A
//! texture with an object is refused there (said): its state between lists
//! is the title's lists' to change.
//!
//! The arena pages that hold nothing but loaded textures' bytes are given
//! up at the end of the place ([`placed_pages`], `crate::streamed::placed`):
//! the ranges handed out on the placing thread are noted until then.
//!
//! **Premises.** What the design takes from the title and could be wrong is
//! counted and said once per kind in every build, with the counts in the
//! periodic line ([`line`]): a handle not known, or used after its release;
//! a view or object of another description than the handle's; bytes
//! landing past a buffer, at a handle, or twice in a buffer (requests that
//! overlap); a buffer never completed (a view naming levels whose
//! reads have not landed, a release with reads still to land, a read that
//! failed); a level's place in the layout disagreeing with a read's or a
//! loaded texture's bytes or size; a read with no change open; a handle of
//! one kind used as the other; an object at a loaded handle in a layout
//! that writes, or mapped; a texture view or object in a resource's chunk
//! of the streaming arena;
//! a CPU reader's texture with an object; a level not read back; pages the
//! system would not take back; of the kept textures: a mip texture with no
//! name; a name found with another description than the change's (the name
//! does not name one texture); a read made for a change answered from the
//! store; levels detiled again that differ from what filled the found
//! texture (`LARP_KEPT_CHECK`); no budget reported for the card.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::texevents::{Hosted, Shape};

pub use crate::rampkeep;
pub use crate::viewkeep;

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle (of this module's making or not: [`view`] and the others count one
/// they do not know).
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Bits of a handle's index, and of its generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
/// The bits of a handle a view's record carries (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// The bits a view's record carries for `value` (a handle where a view's
/// address was): a value of another shape is recorded with generation 0,
/// which no handle has.
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// The handle a view's record names by [`to_record`]'s bits.
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | bits & RECORD_MASK
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// RVA 0x04EC_C6C6 / `rvadb::gpu::DESC_REWRITE_TEXTURE_SRV_MIP_SHIFT_RVA`), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
    /// Title mip-slot index & level count for `LARP_KEPT_ORDER` priority eviction.
    pub slot: Option<TitleSlot>,
}

/// Title's mip slot (`g_tex_mip_slots[index]`) and total level entries for the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleSlot {
    pub index: u16,
    pub entries: u32,
}

mod keptagain;
mod keptorder;
mod maintenance;

pub use keptorder::order_signals;

/// Tiered, `dirty_len`-zeroed mip read-buffer recycler (`Cycle 18 C18-3`).
///
/// Replaces the legacy fixed 4 x 4 MiB VRAM-pressure-gated pool
/// for `mips::Memory`:
/// - Five size tiers (`256 KiB`, `1 MiB`, `4 MiB`, `8 MiB`, `16 MiB`) cover
///   both concurrent streaming bursts (>4 in-flight reads) and >4 MiB mip
///   reads without falling back to per-read `VirtualAlloc`/`VirtualFree`.
/// - Tracks exact `dirty_len = Memory::len` on recycle so both the background
///   `larp-mips-zero` worker and inline burst reuse zero only `&mut buf[..dirty_len]`
///   instead of unconditionally `memset`ing a full 4 MiB slab.
/// - Reuses already-committed `dirty` slabs on burst misses (avoiding OS zero
///   page faults and `VirtualFree` churn) while staying strictly bounded by
///   host RAM / commit-headroom pressure (`48 MiB` calm, `8 MiB` tight, `0` critical)
///   and decoupling discrete GPUs from VRAM budget pressure.
/// - Offloads large-block frees (`VirtualFree` for `>= 512 KiB` slabs) and
///   calm post-miss spare refills onto `larp-mips-zero` strictly outside locks
///   (`WL-A09`, `09-darner 241408ad`), falling back to synchronous drain/free
///   when RAM/commit is tight, deferred frees exceed `64 MiB`, the worker is
///   unavailable, or during process shutdown.
mod read_slabs {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    pub(super) const BUCKET_CAPS: [usize; 5] = [
        256 << 10,
        1 << 20,
        4 << 20,
        8 << 20,
        16 << 20,
    ];
    const BUCKET_MAX_SLOTS: [usize; 5] = [16, 12, 8, 4, 2];
    const CALM_MAX_BYTES: usize = 48 << 20;
    const TIGHT_MAX_BYTES: usize = 8 << 20;
    const MAX_DEFERRED_FREE_BYTES: usize = 64 << 20;
    const CALM_IDLE_MS: u64 = 15_000;
    const TIGHT_IDLE_MS: u64 = 2_000;
    const PRESSURE_POLL: Duration = Duration::from_secs(1);
    const TIGHT_AVAIL_RAM: u64 = 2 << 30;
    const CRITICAL_AVAIL_RAM: u64 = 1 << 30;
    const TIGHT_COMMIT_HEADROOM: u64 = 2 << 30;
    const CRITICAL_COMMIT_HEADROOM: u64 = 1 << 30;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Policy {
        pub(super) max_bytes: usize,
        pub(super) idle_ms: u64,
    }

    impl Policy {
        pub(super) const FIXED: Self = Self { max_bytes: CALM_MAX_BYTES, idle_ms: u64::MAX };
        pub(super) const CALM: Self = Self { max_bytes: CALM_MAX_BYTES, idle_ms: CALM_IDLE_MS };
        pub(super) const TIGHT: Self = Self { max_bytes: TIGHT_MAX_BYTES, idle_ms: TIGHT_IDLE_MS };
        pub(super) const CRITICAL: Self = Self { max_bytes: 0, idle_ms: 0 };
    }

    #[inline]
    pub(super) fn bucket_for_len(len: usize) -> Option<usize> {
        BUCKET_CAPS.iter().position(|&cap| len <= cap)
    }

    #[inline]
    pub(super) fn bucket_for_cap(cap: usize) -> Option<usize> {
        BUCKET_CAPS.iter().position(|&c| c == cap)
    }

    fn parse_enabled(raw: Option<&str>) -> bool {
        !matches!(
            raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    }

    fn pressure_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            parse_enabled(std::env::var("LARP_READ_BUFFER_PRESSURE").ok().as_deref())
        })
    }

    pub(super) fn policy_for(
        avail_ram: Option<u64>,
        commit: Option<(u64, u64)>,
        uma_vram: Option<(u64, u64, u64)>,
    ) -> Policy {
        let commit_headroom = commit.map(|(used, limit)| limit.saturating_sub(used));
        if avail_ram.is_some_and(|a| a < CRITICAL_AVAIL_RAM)
            || commit_headroom.is_some_and(|h| h < CRITICAL_COMMIT_HEADROOM)
        {
            return Policy::CRITICAL;
        }
        if let Some((used, target, reserve)) = uma_vram {
            if used >= target {
                return Policy::CRITICAL;
            }
            if used.saturating_add(reserve) >= target {
                return Policy::TIGHT;
            }
        }
        if avail_ram.is_some_and(|a| a < TIGHT_AVAIL_RAM)
            || commit_headroom.is_some_and(|h| h < TIGHT_COMMIT_HEADROOM)
        {
            return Policy::TIGHT;
        }
        Policy::CALM
    }

    fn current_policy() -> Policy {
        if !pressure_enabled() {
            return Policy::FIXED;
        }
        let avail = crate::host::available_physical_ram();
        let commit = crate::host::system_commit();
        let uma_vram = if crate::host::uma_opt() {
            crate::cardmem::cached_figures()
                .filter(|f| f.budget != 0)
                .map(|f| (f.used, f.target(), f.reserve()))
        } else {
            None
        };
        policy_for(avail, commit, uma_vram)
    }

    fn pool_ms() -> u64 {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    pub(super) struct DirtySlab {
        pub(super) buf: Box<[u8]>,
        pub(super) dirty_len: usize,
        pub(super) returned_ms: u64,
    }

    #[inline]
    pub(super) const fn should_free_synchronously(
        policy_max_bytes: usize,
        shutting_down: bool,
        worker_alive: bool,
        deferred_free_bytes: usize,
        incoming_bytes: usize,
    ) -> bool {
        policy_max_bytes < CALM_MAX_BYTES
            || shutting_down
            || !worker_alive
            || deferred_free_bytes.saturating_add(incoming_bytes) > MAX_DEFERRED_FREE_BYTES
    }

    pub(super) struct PoolState {
        pub(super) ready: [VecDeque<(Box<[u8]>, u64)>; 5],
        pub(super) dirty: [VecDeque<DirtySlab>; 5],
        pub(super) to_free: Vec<Box<[u8]>>,
        pub(super) idle_bytes: usize,
        pub(super) deferred_free_bytes: usize,
        pub(super) max_bytes: usize,
        pub(super) refill_mask: u8,
        pub(super) shutting_down: bool,
        pub(super) worker_alive: bool,
    }

    impl PoolState {
        pub(super) fn new() -> Self {
            Self {
                ready: std::array::from_fn(|_| VecDeque::new()),
                dirty: std::array::from_fn(|_| VecDeque::new()),
                to_free: Vec::new(),
                idle_bytes: 0,
                deferred_free_bytes: 0,
                max_bytes: CALM_MAX_BYTES,
                refill_mask: 0,
                shutting_down: false,
                worker_alive: false,
            }
        }

        fn evict_one_oldest(&mut self, dropped: &mut Vec<Box<[u8]>>) -> bool {
            // Prefer evicting oldest idle `ready` slab first (already clean, least recently used),
            // then oldest `dirty` slab across all buckets.
            let mut best_ready: Option<(usize, u64)> = None;
            for (b, q) in self.ready.iter().enumerate() {
                if let Some(&(_, ts)) = q.front()
                    && best_ready.is_none_or(|(_, best_ts)| ts < best_ts)
                {
                    best_ready = Some((b, ts));
                }
            }
            if let Some((b, _)) = best_ready
                && let Some((buf, _)) = self.ready[b].pop_front()
            {
                self.idle_bytes = self.idle_bytes.saturating_sub(buf.len());
                dropped.push(buf);
                return true;
            }
            let mut best_dirty: Option<(usize, u64)> = None;
            for (b, q) in self.dirty.iter().enumerate() {
                if let Some(front) = q.front()
                    && best_dirty.is_none_or(|(_, best_ts)| front.returned_ms < best_ts)
                {
                    best_dirty = Some((b, front.returned_ms));
                }
            }
            if let Some((b, _)) = best_dirty
                && let Some(slab) = self.dirty[b].pop_front()
            {
                self.idle_bytes = self.idle_bytes.saturating_sub(slab.buf.len());
                dropped.push(slab.buf);
                return true;
            }
            false
        }

        pub(super) fn relax(&mut self, now_ms: u64, policy: Policy, dropped: &mut Vec<Box<[u8]>>) {
            self.max_bytes = policy.max_bytes;
            if policy.idle_ms != u64::MAX {
                for b in 0..BUCKET_CAPS.len() {
                    while let Some(&(_, ts)) = self.ready[b].front() {
                        if now_ms.saturating_sub(ts) < policy.idle_ms {
                            break;
                        }
                        if let Some((buf, _)) = self.ready[b].pop_front() {
                            self.idle_bytes = self.idle_bytes.saturating_sub(buf.len());
                            dropped.push(buf);
                        }
                    }
                    while let Some(front) = self.dirty[b].front() {
                        if now_ms.saturating_sub(front.returned_ms) < policy.idle_ms {
                            break;
                        }
                        if let Some(slab) = self.dirty[b].pop_front() {
                            self.idle_bytes = self.idle_bytes.saturating_sub(slab.buf.len());
                            dropped.push(slab.buf);
                        }
                    }
                }
            }
            while self.idle_bytes > self.max_bytes {
                if !self.evict_one_oldest(dropped) {
                    break;
                }
            }
            if self.shutting_down || policy.max_bytes < CALM_MAX_BYTES {
                self.refill_mask = 0;
                if !self.to_free.is_empty() {
                    dropped.append(&mut self.to_free);
                    self.deferred_free_bytes = 0;
                }
            }
        }

        pub(super) fn queue_frees(
            &mut self,
            dropped: Vec<Box<[u8]>>,
            policy_max_bytes: usize,
        ) -> (usize, Vec<Box<[u8]>>) {
            let mut sync_drop = Vec::new();
            let mut queued = 0usize;
            if self.shutting_down || policy_max_bytes < CALM_MAX_BYTES {
                self.refill_mask = 0;
                if !self.to_free.is_empty() {
                    sync_drop.append(&mut self.to_free);
                    self.deferred_free_bytes = 0;
                }
            }
            for buf in dropped {
                let len = buf.len();
                if should_free_synchronously(
                    policy_max_bytes,
                    self.shutting_down,
                    self.worker_alive,
                    self.deferred_free_bytes,
                    len,
                ) {
                    sync_drop.push(buf);
                } else {
                    self.deferred_free_bytes = self.deferred_free_bytes.saturating_add(len);
                    self.to_free.push(buf);
                    queued += 1;
                }
            }
            (queued, sync_drop)
        }

        pub(super) fn take_deferred_frees(&mut self) -> Vec<Box<[u8]>> {
            self.deferred_free_bytes = 0;
            std::mem::take(&mut self.to_free)
        }

        pub(super) fn request_refill(&mut self, b: usize, policy_max_bytes: usize) -> bool {
            if b >= BUCKET_CAPS.len()
                || self.shutting_down
                || !self.worker_alive
                || policy_max_bytes < CALM_MAX_BYTES
                || !self.ready[b].is_empty()
                || !self.dirty[b].is_empty()
            {
                return false;
            }
            let bit = 1u8 << b;
            if (self.refill_mask & bit) != 0
                || self.idle_bytes.saturating_add(BUCKET_CAPS[b]) > policy_max_bytes
            {
                return false;
            }
            self.refill_mask |= bit;
            true
        }

        pub(super) fn take_refill_bucket(&mut self, policy_max_bytes: usize) -> Option<usize> {
            if self.shutting_down || policy_max_bytes < CALM_MAX_BYTES {
                self.refill_mask = 0;
                return None;
            }
            for b in (0..BUCKET_CAPS.len()).rev() {
                let bit = 1u8 << b;
                if (self.refill_mask & bit) == 0 {
                    continue;
                }
                self.refill_mask &= !bit;
                if self.ready[b].is_empty()
                    && self.dirty[b].is_empty()
                    && self.idle_bytes.saturating_add(BUCKET_CAPS[b]) <= policy_max_bytes
                {
                    return Some(b);
                }
            }
            None
        }

        pub(super) fn begin_shutdown(&mut self) -> Vec<Box<[u8]>> {
            self.shutting_down = true;
            self.worker_alive = false;
            self.refill_mask = 0;
            let mut out = self.take_deferred_frees();
            for b in 0..BUCKET_CAPS.len() {
                while let Some((buf, _)) = self.ready[b].pop_front() {
                    out.push(buf);
                }
                while let Some(slab) = self.dirty[b].pop_front() {
                    out.push(slab.buf);
                }
            }
            self.idle_bytes = 0;
            out
        }

        pub(super) fn push_dirty(
            &mut self,
            b: usize,
            buf: Box<[u8]>,
            dirty_len: usize,
            now_ms: u64,
            dropped: &mut Vec<Box<[u8]>>,
        ) -> bool {
            let cap = buf.len();
            if self.max_bytes == 0 || cap > self.max_bytes {
                dropped.push(buf);
                return false;
            }
            if self.ready[b].len() + self.dirty[b].len() >= BUCKET_MAX_SLOTS[b] {
                if let Some((old, _)) = self.ready[b].pop_front() {
                    self.idle_bytes = self.idle_bytes.saturating_sub(old.len());
                    dropped.push(old);
                } else if let Some(old) = self.dirty[b].pop_front() {
                    self.idle_bytes = self.idle_bytes.saturating_sub(old.buf.len());
                    dropped.push(old.buf);
                }
            }
            while self.idle_bytes.saturating_add(cap) > self.max_bytes {
                if !self.evict_one_oldest(dropped) {
                    dropped.push(buf);
                    return false;
                }
            }
            self.dirty[b].push_back(DirtySlab {
                buf,
                dirty_len: dirty_len.min(cap),
                returned_ms: now_ms,
            });
            self.idle_bytes += cap;
            true
        }

        pub(super) fn store_ready(
            &mut self,
            b: usize,
            buf: Box<[u8]>,
            now_ms: u64,
            dropped: &mut Vec<Box<[u8]>>,
        ) {
            let cap = buf.len();
            if self.max_bytes == 0 || cap > self.max_bytes {
                dropped.push(buf);
                return;
            }
            if self.ready[b].len() + self.dirty[b].len() >= BUCKET_MAX_SLOTS[b] {
                if let Some((old, _)) = self.ready[b].pop_front() {
                    self.idle_bytes = self.idle_bytes.saturating_sub(old.len());
                    dropped.push(old);
                } else {
                    dropped.push(buf);
                    return;
                }
            }
            while self.idle_bytes.saturating_add(cap) > self.max_bytes {
                if !self.evict_one_oldest(dropped) {
                    dropped.push(buf);
                    return;
                }
            }
            self.ready[b].push_back((buf, now_ms));
            self.idle_bytes += cap;
        }

        pub(super) fn pop_for_acquire(&mut self, b: usize) -> Option<(Box<[u8]>, usize)> {
            // LIFO from `ready[b]` keeps the warmest L3/TLB pages hot.
            if let Some((buf, _)) = self.ready[b].pop_back() {
                self.idle_bytes = self.idle_bytes.saturating_sub(buf.len());
                return Some((buf, 0));
            }
            // Burst fallback: pop an already-committed `dirty` slab from the same
            // bucket and zero only its `dirty_len` prefix inline instead of
            // VirtualAlloc + OS zero-fault + VirtualFree.
            if let Some(slab) = self.dirty[b].pop_back() {
                self.idle_bytes = self.idle_bytes.saturating_sub(slab.buf.len());
                return Some((slab.buf, slab.dirty_len));
            }
            None
        }

        fn pop_dirty_for_zeroer(&mut self) -> Option<(usize, DirtySlab)> {
            // Drain larger buckets first so high-value slabs become ready fastest.
            for b in (0..BUCKET_CAPS.len()).rev() {
                if let Some(slab) = self.dirty[b].pop_front() {
                    self.idle_bytes = self.idle_bytes.saturating_sub(slab.buf.len());
                    return Some((b, slab));
                }
            }
            None
        }
    }

    enum WorkerAction {
        Free(Vec<Box<[u8]>>, Vec<Box<[u8]>>),
        Zero(usize, DirtySlab),
        Refill(usize),
        Shutdown(Vec<Box<[u8]>>),
    }

    struct Pool {
        state: Mutex<PoolState>,
        wake_zeroer: Condvar,
        shutting_down: AtomicBool,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let p = Pool {
                state: Mutex::new(PoolState::new()),
                wake_zeroer: Condvar::new(),
                shutting_down: AtomicBool::new(false),
                worker: Mutex::new(None),
            };
            p.state.lock().unwrap_or_else(|e| e.into_inner()).worker_alive = true;
            match std::thread::Builder::new()
                .name("larp-mips-zero".into())
                .spawn(zeroer_loop)
            {
                Ok(handle) => {
                    *p.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
                    unsafe extern "C" {
                        fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
                    }
                    extern "C" fn shutdown_read_slabs_at_exit() {
                        shutdown();
                    }
                    // SAFETY: idempotent exit cleanup draining queued slabs and joining worker.
                    unsafe {
                        let _ = atexit(shutdown_read_slabs_at_exit);
                    }
                }
                Err(_) => {
                    p.state.lock().unwrap_or_else(|e| e.into_inner()).worker_alive = false;
                }
            }
            p
        })
    }

    fn shutdown() {
        let p = pool();
        p.shutting_down.store(true, Ordering::Release);
        let dropped = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            st.begin_shutdown()
        };
        p.wake_zeroer.notify_all();
        drop(dropped);
        let handle = p.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    fn zeroer_loop() {
        // W22A-17 (42-yotikz 2759c07): stay THREAD_PRIORITY_NORMAL while holding
        // `p.state` mutex / driver calls / VirtualAlloc / VirtualFree; drop to
        // BELOW_NORMAL strictly around lock-free CPU zero-fill stretches.
        #[cfg(windows)]
        struct BelowNormalGuard;
        #[cfg(windows)]
        impl BelowNormalGuard {
            fn enter() -> Self {
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                Self
            }
        }
        #[cfg(windows)]
        impl Drop for BelowNormalGuard {
            fn drop(&mut self) {
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
                    };
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
                }
            }
        }
        let p = pool();
        loop {
            if p.shutting_down.load(Ordering::Acquire) {
                let out = {
                    let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.begin_shutdown()
                };
                drop(out);
                return;
            }
            let policy = current_policy();
            let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
            let action = {
                let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.shutting_down {
                    WorkerAction::Shutdown(st.begin_shutdown())
                } else {
                    let mut dropped = Vec::new();
                    st.relax(now, policy, &mut dropped);
                    let frees = st.take_deferred_frees();
                    if !frees.is_empty() || !dropped.is_empty() {
                        WorkerAction::Free(frees, dropped)
                    } else if let Some((b, slab)) = st.pop_dirty_for_zeroer() {
                        WorkerAction::Zero(b, slab)
                    } else if let Some(b) = st.take_refill_bucket(policy.max_bytes) {
                        WorkerAction::Refill(b)
                    } else if pressure_enabled() && st.idle_bytes > 0 {
                        drop(p.wake_zeroer.wait_timeout(st, PRESSURE_POLL));
                        continue;
                    } else {
                        drop(p.wake_zeroer.wait(st));
                        continue;
                    }
                }
            };
            match action {
                WorkerAction::Shutdown(out) => {
                    drop(out);
                    return;
                }
                WorkerAction::Free(frees, dropped) => {
                    // Free evicted and deferred slabs strictly outside `p.state`.
                    drop(frees);
                    drop(dropped);
                }
                WorkerAction::Zero(b, mut slab) => {
                    if slab.dirty_len > 0 {
                        #[cfg(windows)]
                        let _prio = BelowNormalGuard::enter();
                        let n = slab.dirty_len.min(slab.buf.len());
                        slab.buf[..n].fill(0);
                    }
                    if p.shutting_down.load(Ordering::Acquire) {
                        drop(slab);
                        continue;
                    }
                    let policy = current_policy();
                    let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
                    let mut dropped = Vec::new();
                    {
                        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.shutting_down {
                            dropped.push(slab.buf);
                        } else {
                            st.relax(now, policy, &mut dropped);
                            st.store_ready(b, slab.buf, now, &mut dropped);
                        }
                    }
                    drop(dropped);
                }
                WorkerAction::Refill(b) => {
                    // Allocate OS-zeroed slab strictly outside `p.state` at NORMAL priority.
                    let buf = vec![0u8; BUCKET_CAPS[b]].into_boxed_slice();
                    if p.shutting_down.load(Ordering::Acquire) {
                        drop(buf);
                        continue;
                    }
                    let policy = current_policy();
                    let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
                    let mut dropped = Vec::new();
                    {
                        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.shutting_down {
                            dropped.push(buf);
                        } else {
                            st.relax(now, policy, &mut dropped);
                            if st.ready[b].is_empty() && st.dirty[b].is_empty() {
                                st.store_ready(b, buf, now, &mut dropped);
                            } else {
                                dropped.push(buf);
                            }
                        }
                    }
                    drop(dropped);
                }
            }
        }
    }

    /// Acquires a zeroed buffer of at least `len` bytes. Returns `(ptr, logical_len, backing_cap)`.
    /// Every byte in `[0..backing_cap]` is guaranteed zero on return.
    pub(super) fn acquire(len: usize) -> (*mut u8, usize, usize) {
        if let Some(b) = bucket_for_len(len) {
            let cap = BUCKET_CAPS[b];
            let p = pool();
            let (hit, notify_refill) = {
                let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                let hit = st.pop_for_acquire(b);
                let max_bytes = st.max_bytes;
                let notify = hit.is_none() && st.request_refill(b, max_bytes);
                (hit, notify)
            };
            if let Some((mut buf, dirty_len)) = hit {
                if dirty_len > 0 {
                    let n = dirty_len.min(buf.len());
                    buf[..n].fill(0);
                }
                let backing_cap = buf.len();
                let ptr = Box::into_raw(buf).cast::<u8>();
                return (ptr, len, backing_cap);
            }
            if notify_refill {
                p.wake_zeroer.notify_one();
            }
            let policy = current_policy();
            let alloc_len = if policy.max_bytes >= cap { cap } else { len };
            let buf = vec![0u8; alloc_len].into_boxed_slice();
            let ptr = Box::into_raw(buf).cast::<u8>();
            return (ptr, len, alloc_len);
        }
        let buf = vec![0u8; len].into_boxed_slice();
        let ptr = Box::into_raw(buf).cast::<u8>();
        (ptr, len, len)
    }

    /// Releases a buffer returned by [`acquire`]. `dirty_len` is the logical length
    /// exposed to callers (`[dirty_len..cap]` is guaranteed untouched and still zero).
    /// Under calm RAM/commit, evicted and oversized slabs free off-thread on
    /// `larp-mips-zero`; under tight/critical RAM, backpressure, dead worker, or
    /// shutdown they drop synchronously strictly outside `p.state`.
    ///
    /// # Safety
    /// `ptr` and `cap` must match a live allocation from [`acquire`] and be released once.
    pub(super) unsafe fn release(ptr: *mut u8, dirty_len: usize, cap: usize) {
        // SAFETY: reconstructs the exact `Box<[u8]>` leaked by `acquire`.
        let buf = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, cap)) };
        let p = pool();
        if p.shutting_down.load(Ordering::Acquire) {
            drop(buf);
            return;
        }
        let policy = current_policy();
        let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
        let mut dropped = Vec::new();
        let (queued_dirty, queued_frees, sync_drop) = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            st.relax(now, policy, &mut dropped);
            let queued_dirty = if let Some(b) = bucket_for_cap(cap) {
                st.push_dirty(b, buf, dirty_len, now, &mut dropped)
            } else {
                dropped.push(buf);
                false
            };
            let (queued_frees, sync_drop) = st.queue_frees(dropped, policy.max_bytes);
            (queued_dirty, queued_frees, sync_drop)
        };
        if queued_dirty || queued_frees > 0 {
            p.wake_zeroer.notify_one();
        }
        // Fallback/backpressure drops execute here, strictly outside `p.state`.
        drop(sync_drop);
    }
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// Layouts have at most 16 mip levels. Keep a mask of completed title
/// levels per slice, with up to four slices inline. A volume uses slice 0.
#[derive(Clone, Debug)]
enum PieceMasks {
    Inline { masks: [u16; 4], len: u8 },
    Heap(Vec<u16>),
}

impl PieceMasks {
    const fn new() -> Self {
        Self::Inline { masks: [0; 4], len: 0 }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        *self = Self::new();
    }

    fn resize(&mut self, new_len: usize, value: u16) {
        match self {
            Self::Inline { masks, len } => {
                let cur = usize::from(*len);
                if new_len <= 4 {
                    if new_len > cur {
                        masks[cur..new_len].fill(value);
                    }
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&masks[..cur]);
                    v.resize(new_len, value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.resize(new_len, value),
        }
    }
}

impl std::ops::Deref for PieceMasks {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        match self {
            Self::Inline { masks, len } => &masks[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl std::ops::DerefMut for PieceMasks {
    fn deref_mut(&mut self) -> &mut [u16] {
        match self {
            Self::Inline { masks, len } => &mut masks[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

fn mark_pieces(done: &mut PieceMasks, pieces: impl IntoIterator<Item = (u32, u32)>) {
    for (level, slice) in pieces {
        let Some(bit) = 1u16.checked_shl(level) else {
            continue;
        };
        let slice = slice as usize;
        if slice >= done.len() {
            done.resize(slice + 1, 0);
        }
        done[slice] |= bit;
    }
}

/// The title can request a range extending past the layout. In particular,
/// an exclusive end of 16 must include the top bit without wrapping to 0.
fn level_mask((start, end): (u32, u32)) -> u16 {
    let from = |level| u16::MAX.checked_shl(level).unwrap_or(0);
    from(start) & !from(end)
}

fn missing_in_range(done: &[u16], levels: (u32, u32), slices: u32) -> usize {
    let mask = level_mask(levels);
    let expected = levels.1.saturating_sub(levels.0) as usize * slices as usize;
    let present: usize = done
        .iter()
        .take(slices as usize)
        .map(|bits| (bits & mask).count_ones() as usize)
        .sum();
    expected - present
}

fn done_has_any_in_range(done: &[u16], levels: (u32, u32), slices: u32) -> bool {
    let mask = level_mask(levels);
    done.iter().take(slices as usize).any(|bits| bits & mask != 0)
}

fn missing_coords(new: (u32, u32), mips: u32, slices: u32, done: &[u16]) -> Vec<(u32, u32)> {
    let end = new.1.min(mips);
    let mut coords = Vec::new();
    for level in new.0..end {
        let Some(bit) = 1u16.checked_shl(level) else {
            continue;
        };
        for slice in 0..slices {
            if done.get(slice as usize).copied().unwrap_or(0) & bit == 0 {
                coords.push((level, slice));
            }
        }
    }
    coords
}

fn missing_pieces(shape: &Shape, new: (u32, u32), done: &[u16]) -> usize {
    let layout = shape.layout();
    let volume = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if volume { 1 } else { layout.slices };
    missing_in_range(done, (new.0, new.1.min(layout.desc.mips)), slices)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MissingAction {
    None,
    SkipNoNewPieces,
    ZeroMissing,
}

#[inline]
fn missing_action(missing: usize, has_done_in_new: bool) -> MissingAction {
    if missing == 0 {
        MissingAction::None
    } else if !has_done_in_new {
        MissingAction::SkipNoNewPieces
    } else {
        MissingAction::ZeroMissing
    }
}

/// Builds a single `Op::Upload` zero-filling only the unwritten `(level, slice)`
/// subresources of `c.new` in a `CREATE_NOT_ZEROED` texture (`Err(())` if upload
/// memory cannot be allocated so callers fail closed instead of exposing stale VRAM).
fn zero_missing_upload(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    done: &[u16],
) -> Result<Option<Op>, ()> {
    let layout = shape.layout();
    let volume = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if volume { 1 } else { layout.slices };
    let coords = missing_coords(new, layout.desc.mips, slices, done);
    if coords.is_empty() {
        return Ok(None);
    }
    let desc = hosted.desc();
    let mut parts = Vec::with_capacity(coords.len());
    let mut largest = 0u64;
    for (level, slice) in coords {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            continue;
        };
        let Some((f, _, _, bytes)) = footprint(desc, sub) else {
            return Err(());
        };
        if bytes == 0 || bytes > isize::MAX as u64 {
            return Err(());
        }
        largest = largest.max(bytes);
        parts.push((sub, f));
    }
    if parts.is_empty() {
        return Ok(None);
    }
    let Some((buffer, at, data)) = crate::texevents::upload_memory(largest) else {
        return Err(());
    };
    if !at.is_multiple_of(PLACEMENT) || at.checked_add(largest).is_none_or(|end| end > buffer.capacity_bytes()) {
        return Err(());
    }
    // SAFETY: private mapped upload cut covering `largest` bytes, shared read-only by disjoint subresource copies.
    unsafe { std::ptr::write_bytes(data, 0, largest as usize) };
    let copies = parts
        .into_iter()
        .map(|(sub, mut f)| {
            f.Offset = at;
            (sub, f)
        })
        .collect();
    Ok(Some(Op::Upload { into: hosted.clone(), buffer, copies }))
}

/// A failed growth can leave the shown texture coarser than the target.
/// A partial first upload can lack pieces even at the expected base.
/// Only a complete, unshifted 2D read can supply extra levels here.
/// A queued predecessor can still fail while we detile, so [`record_pieces`]
/// keeps the original delta until every replacement piece is present.
fn read_levels(r: &Record, c: &Change, shape: &Shape, offset: u64, len: usize) -> (u32, u32) {
    let layout = shape.layout();
    if offset == 0
        && len as u64 >= layout.size
        && r.range.kind == Kind::InPlace
        && !r.range.shifted
        && !c.found
        && c.new.0 < c.new.1
        && c.new.1 < layout.desc.mips
        && matches!(
            layout.desc.dimension,
            larp_formats::texture::Dimension::Tex2d | larp_formats::texture::Dimension::Tex3d
        )
        && (!r.shown_whole
            || r.shown.as_ref().is_none_or(|(base, ..)| *base > c.new.1)
            || r.changes.front().is_some_and(|front| front.id != c.id))
    {
        return (c.first, layout.desc.mips);
    }
    c.new
}

fn record_pieces(c: &mut Change, new: (u32, u32), slices: u32, pieces: Vec<(u32, u32)>) {
    // Only a slice belonging to this layout can grow the masks or
    // satisfy the requested-level test at publication.
    mark_pieces(&mut c.done, pieces.into_iter().filter(|&(_, slice)| slice < slices));
    if new.1 > c.new.1 && missing_in_range(&c.done, new, slices) == 0 {
        c.new = new;
    }
}

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
struct Change {
    /// Its number in the handle's changes.
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop).
    new: (u32, u32),
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    /// Its buffers not yet landed and detiled.
    open: u32,
    issued: bool,
    /// One mask per slice, with a bit set for each detiled mip level.
    done: PieceMasks,
    /// The name of its texture, if the handle's content has one.
    name: Option<Name>,
    /// Found in the store or reused persistent virtual handle.
    found: bool,
    found_hashes: Option<Arc<Hashes>>,
    /// True if `VirtualTex::ensure_resident` failed on this mip-in (must not lower clamp).
    virtual_map_failed: bool,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    hashes: Hashes,
}

/// A handle's record.
struct Record {
    range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); whether it holds every
    /// piece of its levels; with [`kept_check`], its pieces' hashes.
    shown_name: Option<Name>,
    shown_whole: bool,
    shown_hashes: Option<Arc<Hashes>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// With `range.cpu_read`: level 0's slices detiled so far, and the
    /// image once they all are.
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    /// Loaded handles' own (`hand_out_loaded`); none for a mip handle.
    loaded: Option<Box<Loading>>,
    /// Persistent `CreateReservedResource` virtual streamed mip texture (`FN2-MEM.1`):
    /// `(full_shape, virtual_hosted)`.
    virtual_state: Option<(Arc<Shape>, Arc<Hosted>)>,
}

/// A transient buffer: the destination of one read of a handle.
struct Buffer {
    handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    check: Option<Box<Check>>,
}

/// A transient buffer's bytes, freed with the last reference to them: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
struct Memory {
    at: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    /// `len` zeroed bytes, popped from the tiered `dirty_len`-zeroed off-thread
    /// recycler (`read_slabs`) when `len <= 16 MiB`.
    fn zeroed(len: usize) -> Arc<Memory> {
        let (at, len, cap) = read_slabs::acquire(len);
        Arc::new(Memory { at, len, cap })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `zeroed`'s allocation, live while `self` is; the caller's.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: buffer acquired from `read_slabs::acquire`, released only here.
        unsafe { read_slabs::release(self.at, self.len, self.cap) };
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
struct Check {
    name: Name,
    key: [u32; 14],
    kind: Kind,
    shifted: bool,
    first: u32,
    new: (u32, u32),
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
struct Slot {
    generation: u16,
    record: Option<Box<Record>>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    /// By the address of their bytes.
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
    /// Freed handle records drained outside `MIPS` lock into `larp-reaper` so
    /// dropping `Arc<Hosted>` / `Unsent` upload COM handles never stalls `MIPS`.
    evicted_records: Vec<Box<Record>>,
    /// Released mip handles notified to `texevents::handle_released` immediately
    /// after releasing `MIPS` lock, avoiding nested `MIPS -> REGISTRY` contention.
    released_handles: Vec<u64>,
    /// Newly opened/copied `Arc<Hosted>` handles queued to `texevents::prewarm_texture`
    /// immediately after releasing `MIPS` lock, breaking `MIPS -> PREWARM` lock nesting.
    prewarm_hosted: Vec<Arc<Hosted>>,
    /// Resident `Hosted` textures currently painted by `crate::texture_override`,
    /// keyed by `Arc::as_ptr(&hosted) as usize`:
    /// `(weak_hosted, content, paint_ptr, optional_original_backup)`.
    overridden: crate::host::FastMap<usize, (std::sync::Weak<Hosted>, Content, usize, Option<Arc<Hosted>>)>,
    /// Virtual streamed mip ops awaiting `sparse::flush_texture_tile_ops(host)`
    /// before being pushed into `OPS`: `(handle, hosted, required_first, op)`.
    pending_virtual_ops: Vec<(u64, Arc<Hosted>, u32, Op)>,
}

/// Lock-free shadow of `!Mips::pending_virtual_ops.is_empty()`.
static VIRTUAL_OPS_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Stage 0 counters for persistent virtual streamed mip textures (`NS3-2.2`).
static VIRTUAL_ACTIVE_HANDLES: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_MIP_UPDATES: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_STORE_HITS: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_STORE_MISSES: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_SHELL_LRU_HITS: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_LOD_AGNOSTIC_HITS: AtomicU64 = AtomicU64::new(0);
static SHELLS_WITH_TILES: AtomicU64 = AtomicU64::new(0);
static WHOLE_TEX_SWAPS: AtomicU64 = AtomicU64::new(0);
static MIP_COPY_BYTES_ELIDED: AtomicU64 = AtomicU64::new(0);

/// Fast lock-free check so periodic override pruning skips `MIPS` when no
/// overridden textures are tracked (`04-jaxe 6a57cb3`).
static HAS_OVERRIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Removes dead `Weak<Hosted>` entries from `Mips::overridden` and drops their
/// original backup `Arc<Hosted>`s outside `MIPS` lock (COM releases can enter
/// the driver). Returns the number of dead entries removed.
pub(crate) fn prune_override_backups() -> usize {
    if !HAS_OVERRIDDEN.load(Ordering::Acquire) {
        return 0;
    }
    let mut dropped = Vec::new();
    let mut removed = 0usize;
    {
        let mut g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_mut() else {
            HAS_OVERRIDDEN.store(false, Ordering::Release);
            return 0;
        };
        m.overridden.retain(|_, (weak, _, _, backup)| {
            if weak.strong_count() > 0 {
                return true;
            }
            removed += 1;
            if let Some(orig) = backup.take() {
                dropped.push(orig);
            }
            false
        });
        if m.overridden.is_empty() {
            HAS_OVERRIDDEN.store(false, Ordering::Release);
        }
    }
    // Drop backup `Arc<Hosted>`s outside `MIPS` lock.
    drop(dropped);
    removed
}

#[inline]
fn is_paintable_2d(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1
        && d.SampleDesc.Count <= 1
}

/// Builds an `Op::Upload` painting every mip level of `hosted` with `paint`.
/// Runs outside `MIPS` mutex so BC1–BC7 encoding never contends with streaming.
fn paint_hosted_upload(hosted: &Arc<Hosted>, paint: &crate::texture_override::Paint) -> Option<Op> {
    let desc = hosted.desc();
    if !is_paintable_2d(desc) {
        return None;
    }
    let mips = u32::from(desc.MipLevels).max(1);
    let mut parts = Vec::with_capacity(mips as usize);
    let mut total = 0u64;
    for mip in 0..mips {
        let (mut f, rows, row_bytes, n) = footprint(desc, mip)?;
        total = total.next_multiple_of(PLACEMENT);
        f.Offset = total;
        total += n;
        parts.push((mip, f, rows, row_bytes));
    }
    if parts.is_empty() {
        return None;
    }
    let (buffer, at, data) = crate::texevents::upload_memory(total)?;
    let mut copies = Vec::with_capacity(parts.len());
    for (mip, mut f, rows, row_bytes) in parts {
        // SAFETY: `upload_memory(total)` returned a writable mapping covering every footprint.
        unsafe {
            crate::texture_override::fill(
                data,
                f.Offset,
                f.Footprint.RowPitch,
                f.Footprint.Width,
                f.Footprint.Height,
                rows,
                f.Footprint.Depth,
                row_bytes,
                f.Footprint.Format,
                paint,
            );
        }
        f.Offset += at;
        copies.push((mip, f));
    }
    Some(Op::Upload { into: hosted.clone(), buffer, copies })
}

fn override_repaint_impl(paints: &[(Content, crate::texture_override::Paint)], only_new: bool) -> usize {
    if paints.is_empty() {
        return 0;
    }
    let wanted: crate::host::FastMap<(u32, u32), &crate::texture_override::Paint> = paints
        .iter()
        .map(|(c, p)| ((c.path, c.index), p))
        .collect();
    // Collect `(hosted, content, paint, optional_backup_spec)` under `MIPS` lock.
    let (targets, dropped_backups): (
        Vec<(Arc<Hosted>, Content, crate::texture_override::Paint, Option<([u32; 14], u32)>)>,
        Vec<Arc<Hosted>>,
    ) = with_mips(|m| {
        let mut dropped = Vec::new();
        m.overridden.retain(|_, (w, _, _, backup)| {
            if w.strong_count() > 0 {
                return true;
            }
            if let Some(orig) = backup.take() {
                dropped.push(orig);
            }
            false
        });
        if m.overridden.is_empty() {
            HAS_OVERRIDDEN.store(false, Ordering::Release);
        }
        let mut seen = crate::host::FastSet::default();
        let mut out = Vec::new();
        let mut consider = |hosted: &Arc<Hosted>, content: Content, key: [u32; 14], first: u32| {
            let Some(&paint) = wanted.get(&(content.path, content.index)) else {
                return;
            };
            if !is_paintable_2d(hosted.desc()) {
                return;
            }
            let ptr = Arc::as_ptr(hosted) as usize;
            if !seen.insert(ptr) {
                return;
            }
            let paint_ptr = Arc::as_ptr(paint) as usize;
            let existing = m.overridden.get(&ptr).filter(|(w, ..)| w.strong_count() > 0);
            if only_new && existing.is_some_and(|(_, _, prev_paint, _)| *prev_paint == paint_ptr) {
                return;
            }
            let need_backup = existing.is_none();
            out.push((
                hosted.clone(),
                content,
                paint.clone(),
                need_backup.then_some((key, first)),
            ));
        };
        for (name, stored) in &m.store.by_name {
            consider(
                &stored.hosted,
                Content { path: name.path, index: name.index },
                stored.key,
                name.first,
            );
        }
        for slot in &m.slots {
            if let Some(r) = slot.record.as_deref()
                && let (Some(content), Some((first, _, hosted))) = (r.range.content, r.shown.as_ref())
            {
                consider(hosted, content, r.key, *first);
            }
        }
        (out, dropped)
    });
    drop(dropped_backups);
    if targets.is_empty() {
        return 0;
    }
    let mut ops = Vec::with_capacity(targets.len() * 2);
    let mut painted_meta = Vec::with_capacity(targets.len());
    for (hosted, content, paint, backup_spec) in targets {
        let Some(upload) = paint_hosted_upload(&hosted, &paint) else {
            continue;
        };
        let backup = backup_spec.and_then(|(key, first)| {
            let shape = crate::texevents::handle_shape(&key, first)?;
            let copy = Hosted::for_handle(&shape)?;
            let mips = u32::from(hosted.desc().MipLevels).min(u32::from(copy.desc().MipLevels));
            if mips > 0 {
                ops.push(Op::Copy {
                    from: hosted.clone(),
                    into: copy.clone(),
                    subresources: (0..mips).map(|m| (m, m)).collect(),
                    compact: false,
                });
                Some(copy)
            } else {
                None
            }
        });
        ops.push(upload);
        let ptr = Arc::as_ptr(&hosted) as usize;
        let paint_ptr = Arc::as_ptr(&paint) as usize;
        painted_meta.push((ptr, Arc::downgrade(&hosted), content, paint_ptr, backup));
    }
    let count = painted_meta.len();
    if !ops.is_empty() {
        with_mips(|m| {
            queue(ops);
            for (ptr, weak, content, paint_ptr, backup) in painted_meta {
                m.overridden
                    .entry(ptr)
                    .and_modify(|entry| {
                        entry.0 = weak.clone();
                        entry.1 = content;
                        entry.2 = paint_ptr;
                        if entry.3.is_none() {
                            entry.3 = backup.clone();
                        }
                    })
                    .or_insert((weak, content, paint_ptr, backup));
            }
            if !m.overridden.is_empty() {
                HAS_OVERRIDDEN.store(true, Ordering::Release);
            }
        });
    }
    count
}

fn override_repaint_many(paints: &[(Content, crate::texture_override::Paint)]) -> usize {
    override_repaint_impl(paints, false)
}

fn override_repaint_new(paints: &[(Content, crate::texture_override::Paint)]) -> usize {
    override_repaint_impl(paints, true)
}

fn override_restore_many(contents: &[Content]) -> usize {
    if contents.is_empty() {
        return 0;
    }
    let clearing: crate::host::FastSet<(u32, u32)> = contents
        .iter()
        .map(|c| (c.path, c.index))
        .collect();
    let (restored, dropped_backups) = with_mips(|m| {
        let mut ops = Vec::new();
        let mut restored = 0usize;
        let mut drop_kept = Vec::new();
        let mut dropped = Vec::new();
        m.overridden.retain(|_, (weak, content, _, backup)| {
            let Some(hosted) = weak.upgrade() else {
                if let Some(orig) = backup.take() {
                    dropped.push(orig);
                }
                return false;
            };
            if !clearing.contains(&(content.path, content.index)) {
                return true;
            }
            if let Some(orig) = backup.take() {
                let mips = u32::from(hosted.desc().MipLevels).min(u32::from(orig.desc().MipLevels));
                if mips > 0 {
                    ops.push(Op::Copy {
                        from: orig,
                        into: hosted,
                        subresources: (0..mips).map(|mip| (mip, mip)).collect(),
                        compact: false,
                    });
                    restored += 1;
                } else {
                    dropped.push(orig);
                }
            }
            false
        });
        if m.overridden.is_empty() {
            HAS_OVERRIDDEN.store(false, Ordering::Release);
        }
        for (&name, stored) in &m.store.by_name {
            if clearing.contains(&(name.path, name.index)) && stored.users == 0 {
                drop_kept.push(name);
            }
        }
        for name in drop_kept {
            if let Some(stored) = m.store.by_name.remove(&name) {
                notify_pooled_release(&stored.hosted);
                let _ = m.store.remove_kept(stored.since, stored.protected_seg);
                m.store.kept_bytes = m.store.kept_bytes.saturating_sub(stored.bytes);
                KEPT_BYTES.store(m.store.kept_bytes, Relaxed);
                KEPT_COUNT.store(m.store.kept_len() as u64, Relaxed);
                m.store.evicted.push(stored);
            }
        }
        if !ops.is_empty() {
            queue(ops);
        }
        (restored, dropped)
    });
    drop(dropped_backups);
    restored
}

fn override_listed(min: u32, max: u32) -> Vec<(Content, u32, u32, i32)> {
    with_mips(|m| {
        let mut best: crate::host::FastMap<(u32, u32), (u32, u32, i32)> = crate::host::FastMap::default();
        let mut consider = |content: Content, hosted: &Hosted| {
            let d = hosted.desc();
            if !is_paintable_2d(d) {
                return;
            }
            let w = d.Width as u32;
            let h = d.Height;
            let side = w.max(h);
            if side < min || side > max {
                return;
            }
            let fmt = d.Format.0;
            best.entry((content.path, content.index))
                .and_modify(|cur| {
                    if side > cur.0.max(cur.1) {
                        *cur = (w, h, fmt);
                    }
                })
                .or_insert((w, h, fmt));
        };
        for (name, stored) in &m.store.by_name {
            consider(Content { path: name.path, index: name.index }, &stored.hosted);
        }
        for slot in &m.slots {
            if let Some(r) = slot.record.as_deref()
                && let (Some(content), Some((_, _, hosted))) = (r.range.content, r.shown.as_ref())
            {
                consider(content, hosted);
            }
        }
        best.into_iter()
            .map(|((path, index), (w, h, fmt))| (Content { path, index }, w, h, fmt))
            .collect()
    })
}

fn register_override_hooks() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| {
        crate::texture_override::register_mips_hooks(crate::texture_override::MipsHooks {
            repaint_many: override_repaint_many,
            repaint_new: override_repaint_new,
            restore_many: override_restore_many,
            listed: override_listed,
        });
    });
}

#[inline(always)]
const fn kept_over_drop_on() -> bool {
    true
}

#[inline(always)]
const fn reset_room_on() -> bool {
    true
}

#[inline]
fn room_to_make(used: u64, room: u64, target: u64, kept: u64) -> u64 {
    used.saturating_add(room).saturating_sub(target).min(kept)
}

/// Pre-evicts kept mips right before a title frame reset (`03-gimzzy 70206f3`,
/// `LARP_RESET_ROOM`) so rebuilding render targets + alias pool does not spike
/// over WDDM VRAM budget and OOM.
pub(crate) fn frame_reset() {
    if !reset_room_on() {
        return;
    }
    let Some(f) = crate::cardmem::figures() else {
        return;
    };
    let now = crate::hostmem::now();
    let room = now.card_bytes(crate::hostmem::Pool::AliasPool)
        .saturating_add(now.card_bytes(crate::hostmem::Pool::Textures));
    if room == 0 {
        return;
    }
    let frame = crate::frame::current();
    let freed = with_mips(|m| {
        let need = room_to_make(f.used, room, f.target(), m.store.kept_bytes);
        if need == 0 {
            return 0;
        }
        m.store.drop_for(need, frame, crate::cardmem::KeptDrop::Target)
    });
    if freed > 0 {
        tracing::info!(
            freed_mb = freed >> 20,
            used_mb = f.used >> 20,
            target_mb = f.target() >> 20,
            "streamed mips: pre-evicted kept textures ahead of frame reset (LARP_RESET_ROOM)"
        );
    }
}

static MIPS: Mutex<Option<Mips>> = Mutex::new(None);
/// Number of live handle slots inside [`MIPS`], updated under `MIPS.lock()`
/// (`Release`) so read-only queries can skip locking when zero handles exist
/// (`Acquire`, ref `02-larpcity ce0be9f63` / `67-moist-larp ffcb4c49`).
static LIVE_HANDLES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Outcome of handing one texture to speculative mip-ahead / prewarm workers
/// (`02-larpcity ef27e67d3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadEnqueue {
    Queued,
    Settled,
    CriticalPressure,
}

/// Reason a queued speculative mip-ahead / prewarm job was skipped instead of
/// making its texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AheadSkip {
    CriticalPressure,
    Dropped,
    Settled,
}

struct AheadSkipCounters {
    critical_enqueue: AtomicU64,
    critical_worker: AtomicU64,
    dropped: AtomicU64,
    settled: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AheadSkips {
    critical_enqueue: u64,
    critical_worker: u64,
    dropped: u64,
    settled: u64,
}

impl AheadSkips {
    fn critical_total(self) -> u64 {
        self.critical_enqueue.saturating_add(self.critical_worker)
    }

    fn any(self) -> bool {
        self.critical_enqueue > 0
            || self.critical_worker > 0
            || self.dropped > 0
            || self.settled > 0
    }
}

impl AheadSkipCounters {
    const fn new() -> Self {
        Self {
            critical_enqueue: AtomicU64::new(0),
            critical_worker: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            settled: AtomicU64::new(0),
        }
    }

    fn record_enqueue_critical(&self) {
        self.critical_enqueue.fetch_add(1, Relaxed);
    }

    fn record_worker_skip(&self, skip: AheadSkip) {
        match skip {
            AheadSkip::CriticalPressure => self.critical_worker.fetch_add(1, Relaxed),
            AheadSkip::Dropped => self.dropped.fetch_add(1, Relaxed),
            AheadSkip::Settled => self.settled.fetch_add(1, Relaxed),
        };
    }

    fn take(&self) -> AheadSkips {
        AheadSkips {
            critical_enqueue: self.critical_enqueue.swap(0, Relaxed),
            critical_worker: self.critical_worker.swap(0, Relaxed),
            dropped: self.dropped.swap(0, Relaxed),
            settled: self.settled.swap(0, Relaxed),
        }
    }
}

static AHEAD_SKIPS: AheadSkipCounters = AheadSkipCounters::new();

#[inline]
fn ahead_allowed_under(pressure: crate::commit_pressure::CommitPressure) -> bool {
    pressure != crate::commit_pressure::CommitPressure::Critical
}

fn decide_ahead_enqueue(settled: bool, pressure: crate::commit_pressure::CommitPressure) -> AheadEnqueue {
    if settled {
        AheadEnqueue::Settled
    } else if !ahead_allowed_under(pressure) {
        AheadEnqueue::CriticalPressure
    } else {
        AheadEnqueue::Queued
    }
}

fn filter_prewarm_batch<T>(
    items: Vec<T>,
    pressure: crate::commit_pressure::CommitPressure,
    is_settled: impl Fn(&T) -> bool,
    is_stale: impl Fn(&T) -> bool,
    skips: &AheadSkipCounters,
) -> Vec<T> {
    if !ahead_allowed_under(pressure) {
        for _ in &items {
            skips.record_worker_skip(AheadSkip::CriticalPressure);
        }
        return Vec::new();
    }
    let mut keep = Vec::with_capacity(items.len());
    for item in items {
        if is_stale(&item) {
            skips.record_worker_skip(AheadSkip::Dropped);
        } else if is_settled(&item) {
            skips.record_worker_skip(AheadSkip::Settled);
        } else {
            keep.push(item);
        }
    }
    keep
}

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    register_override_hooks();
    let (res, evicted, evicted_hosted, evicted_records, evicted_resources, released_handles, prewarm_hosted) = {
        let mut g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(Mips::default);
        let res = f(m);
        let evicted = if m.store.evicted.is_empty() { Vec::new() } else { std::mem::take(&mut m.store.evicted) };
        let evicted_hosted = if m.store.evicted_hosted.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut m.store.evicted_hosted)
        };
        let evicted_records = if m.evicted_records.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut m.evicted_records)
        };
        let evicted_resources = if m.store.evicted_resources.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut m.store.evicted_resources)
        };
        let released_handles = if m.released_handles.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut m.released_handles)
        };
        let prewarm_hosted = if m.prewarm_hosted.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut m.prewarm_hosted)
        };
        (res, evicted, evicted_hosted, evicted_records, evicted_resources, released_handles, prewarm_hosted)
    };
    if !prewarm_hosted.is_empty() {
        let filtered = filter_prewarm_batch(
            prewarm_hosted,
            crate::commit_pressure::current(),
            |h| h.settled() || h.made().is_some(),
            |h| Arc::strong_count(h) <= 1,
            &AHEAD_SKIPS,
        );
        if !filtered.is_empty() {
            crate::texevents::prewarm_textures(filtered);
        }
    }
    for handle in released_handles {
        crate::texevents::handle_released(handle);
    }
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() || !evicted_hosted.is_empty() || !evicted_records.is_empty() {
        crate::host::reap_now(0, (evicted, evicted_hosted, evicted_records));
    }
    res
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
static BUFFERS: AtomicU64 = AtomicU64::new(0);

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`.
    Upload { into: Arc<Hosted>, buffer: Arc<crate::host::PooledUpload>, copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> },
    /// Raw tiled levels packed in upload memory for GPU compute detiling (`crate::gpu_detile`)
    /// into a transient VRAM staging buffer followed by `CopyTextureRegion` into `into`.
    GpuDetile { into: Arc<Hosted>, batch: crate::gpu_detile::Batch },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    /// When `compact` is `true` (Phase 1 two-phase compaction copy), `Host`
    /// stamps `into.set_sent(number)` once every subresource copy is recorded
    /// so Phase 2 can publish `into` only after `finished() >= sent`.
    Copy { from: Arc<Hosted>, into: Arc<Hosted>, subresources: Vec<(u32, u32)>, compact: bool },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Op {}

static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());
/// Lock-free shadow of `!OPS.is_empty()` for `has_pending()` and encoder wakeups.
static OPS_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Registered wake callback for the background `larp-mips-encode` thread (`17A-2`).
static ENCODER_WAKE: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
/// Lock-free flag set whenever any urgent `Op::Shows` may reside in `OPS`
/// (`object_asked` -> `mark_urgent` or pushing an already-urgent `Shows`),
/// allowing `take_paced()` to skip the O(N) reverse `rposition` scan in O(1)
/// during normal streaming bursts.
static HAS_URGENT_OPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Monotonic counter incremented whenever an urgent op is queued or marked so
/// `larp-mips-encode` wakes immediately for urgent work without bypassing its
/// per-frame budget pause on normal streaming pushes.
static URGENT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn mark_urgent_pending() {
    HAS_URGENT_OPS.store(true, Ordering::Release);
    URGENT_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
pub(crate) fn urgent_epoch() -> u64 {
    URGENT_EPOCH.load(Ordering::Acquire)
}

/// Registers the wake callback invoked whenever new mip ops are pushed to `OPS`.
pub(crate) fn register_encoder_wake(f: fn()) {
    let _ = ENCODER_WAKE.set(f);
    if has_pending() {
        f();
    }
}

/// Lock-free check for whether `OPS` currently has queued mip work waiting.
#[inline]
pub(crate) fn has_pending() -> bool {
    OPS_PENDING.load(Ordering::Acquire)
}

#[inline]
fn wake_encoder() {
    if let Some(&f) = ENCODER_WAKE.get() {
        f();
    }
}

/// `LARP_MIPS_AHEAD` (default ON; `0`/`off`/`false`/`no` disables): hands unsettled
/// `Weak<Hosted>` textures to the bounded [`crate::work_queue`] worker pool as soon
/// as mip ops enqueue (`02-larpcity #6457`/`#6797`, `Mangrove 5765dd7`) so host
/// `ID3D12Resource` creation overlaps with recording before `take_paced()` drains.
#[inline(always)]
const fn mips_ahead_enabled() -> bool {
    true
}

fn queue(ops: impl IntoIterator<Item = Op>) {
    let ahead_on = mips_ahead_enabled();
    let mut ahead: Vec<std::sync::Weak<Hosted>> = Vec::new();
    let pushed = {
        let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
        let start = queued.len();
        queued.extend(ops);
        for op in &queued[start..] {
            if matches!(op, Op::Shows { hosted, .. } if hosted.is_urgent()) {
                mark_urgent_pending();
            }
            if ahead_on {
                let mut note = |h: &Arc<Hosted>| {
                    if h.not_made_yet() {
                        ahead.push(Arc::downgrade(h));
                    }
                };
                match op {
                    Op::Copy { from, into, .. } => {
                        note(into);
                        note(from);
                    }
                    Op::Upload { into, .. } | Op::GpuDetile { into, .. } => note(into),
                    Op::Shows { hosted, .. } => note(hosted),
                }
            }
        }
        let added = queued.len() > start;
        if added {
            OPS_PENDING.store(true, Ordering::Release);
        }
        added
    };
    if ahead.len() >= 4 {
        let _ = crate::work_queue::try_push(move || {
            for w in ahead {
                if let Some(h) = w.upgrade() {
                    h.make_early();
                }
            }
        });
    }
    if pushed {
        wake_encoder();
    }
}

/// Max queued mip ops drained per submission during active gameplay.
const MIPS_SUB_BUDGET: usize = 256;

/// Max queued mip ops drained per frame during active gameplay.
/// Spreads 1,200–2,000-op streaming bursts smoothly across 2–4 frames instead
/// of stalling one frame with 16 ms CPU `TextureSend` + 40 ms GPU DMA.
const MIPS_FRAME_BUDGET: usize = 512;

/// Backlog safety ceiling above which pacing drains excess ops so memory
/// cannot accumulate unboundedly during continuous fast streaming.
const MIPS_BACKLOG_CEILING: usize = 8192;

/// Pure FIFO prefix selector for [`take_paced`]. Preserves strict FIFO order,
/// aligns cuts to `Op::Shows` transaction boundaries when possible, never
/// delays urgent object-backed handles (`last_urgent_end`), and drains excess
/// past `MIPS_BACKLOG_CEILING`.
fn choose_paced_cut(
    len: usize,
    is_shows: impl Fn(usize) -> bool,
    last_urgent_end: usize,
    sent_this_frame: usize,
    sub_budget: usize,
    frame_budget: usize,
) -> usize {
    if len == 0 {
        return 0;
    }
    if sub_budget == 0 {
        return len;
    }
    let rem_frame = if frame_budget == 0 {
        len
    } else {
        frame_budget.saturating_sub(sent_this_frame)
    };
    let mut want = rem_frame.min(sub_budget).max(last_urgent_end);
    if len > MIPS_BACKLOG_CEILING {
        want = want.max(len - MIPS_BACKLOG_CEILING);
    }
    if want == 0 {
        return 0;
    }
    if want >= len {
        return len;
    }
    // Extend slightly to finish an in-progress handle's `Op::Shows` so its
    // uploads/copies and registry swap land in the same submission.
    let limit = (want + 64).min(len);
    for idx in want..limit {
        if is_shows(idx - 1) {
            return idx;
        }
    }
    want
}

/// Shrinks a paced cut so packed `Op::GpuDetile` batches in one submission stay
/// within `pack_budget` bytes (`pool_budget / 2`: `32 MiB` on `< 20 GiB`, `64 MiB`
/// on `>= 20 GiB`) instead of coalescing past `POOL_BUDGET_*` into a 72–76 MiB
/// allocation that `return_scratch` immediately rejects and reaps. Always keeps
/// the first `Op::GpuDetile` (and any non-detile prefix) so streaming never stalls.
fn cap_cut_for_gpu_detile(
    cut: usize,
    detile_bytes_at: impl Fn(usize) -> u64,
    pack_budget: u64,
) -> usize {
    if cut == 0 || pack_budget == 0 {
        return cut;
    }
    let mut sum = 0u64;
    let mut saw_detile = false;
    for i in 0..cut {
        let bytes = detile_bytes_at(i);
        if bytes == 0 {
            continue;
        }
        let aligned = sum.next_multiple_of(crate::gpu_detile::SCRATCH_ALIGN);
        let next = aligned.saturating_add(bytes);
        if saw_detile && next > pack_budget {
            return i;
        }
        sum = next;
        saw_detile = true;
    }
    cut
}

static LAST_PACED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PACED_FRAME_OPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// What waits for the submission about to start, in order (unbounded).
/// Large bursts (`>= 64` unmade textures) dispatch up to 3 helper threads
/// (`LarpCity #5698` via `VODKA v0.6.2`) from the back while the drain walks front-to-back.
#[allow(dead_code)]
pub(crate) fn take() -> Vec<Op> {
    let ops = {
        let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
        HAS_URGENT_OPS.store(false, Ordering::Release);
        OPS_PENDING.store(false, Ordering::Release);
        std::mem::take(&mut *queued)
    };
    prepare_burst(&ops);
    ops
}

const BURST_MIN: usize = 64;

fn burst_workers(cpus: usize) -> usize {
    (cpus / 2).saturating_sub(1).min(3)
}

/// Pre-creates unmade host textures from the back of a large (`>= 64`) mip drain
/// batch on up to 3 helper threads while the drain records front-to-back (`#5698`).
pub(crate) fn prepare_burst(ops: &[Op]) {
    if ops.len() < BURST_MIN {
        return;
    }
    let mut seen = crate::host::FastSet::default();
    let mut pending = Vec::new();
    let mut note = |h: &Arc<Hosted>| {
        if h.made().is_none() && !h.unmade() && seen.insert(Arc::as_ptr(h) as usize) {
            pending.push(h.clone());
        }
    };
    for op in ops.iter().rev() {
        match op {
            Op::Copy { from, into, .. } => {
                note(into);
                note(from);
            }
            Op::Upload { into, .. } => note(into),
            Op::GpuDetile { into, .. } => note(into),
            Op::Shows { hosted, .. } => note(hosted),
        }
    }
    if pending.len() < BURST_MIN {
        return;
    }
    static HELPERS: std::sync::OnceLock<Vec<std::sync::mpsc::SyncSender<Vec<Arc<Hosted>>>>> =
        std::sync::OnceLock::new();
    let helpers = HELPERS.get_or_init(|| {
        let cpus = crate::cpus::usable();
        (0..burst_workers(cpus))
            .filter_map(|i| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Arc<Hosted>>>(1);
                std::thread::Builder::new()
                    .name(format!("larp-mips-burst-{i}"))
                    .spawn(move || {
                        while let Ok(batch) = rx.recv() {
                            for h in batch {
                                let _ = h.texture(crate::texevents::Maker::Drain);
                            }
                        }
                    })
                    .ok()?;
                Some(tx)
            })
            .collect()
    });
    if helpers.is_empty() {
        return;
    }
    let share = pending.len().div_ceil(helpers.len() + 1);
    for (helper, chunk) in helpers.iter().zip(pending.chunks(share)) {
        let _ = helper.try_send(chunk.to_vec());
    }
}

/// Pure reverse transitive-closure selector for urgent mip ops (`NS3-2.2` / `5060ti-lead` fix):
/// given `ops` remaining past the paced front prefix, selects ONLY urgent `Op::Shows`
/// entries plus their transitive `(from -> into)` and same-handle dependency ops so a
/// single urgent texture at the tail of a 3,800-op streaming burst never bypasses
/// `sub_budget=256 / frame_budget=512` and triggers a 100 ms single-frame drain stall.
#[derive(Clone, Copy, Debug)]
enum OpShape {
    Shows { handle: u64, hosted: usize, urgent: bool },
    Copy { from: usize, into: usize },
    Write { into: usize },
}

fn select_urgent_closure_mask(shapes: &[OpShape]) -> (Vec<bool>, usize) {
    let mut selected = vec![false; shapes.len()];
    let mut count = 0usize;
    let mut needed_ptrs = crate::host::FastSet::default();
    let mut needed_handles = crate::host::FastSet::default();
    for (idx, shape) in shapes.iter().enumerate().rev() {
        match *shape {
            OpShape::Shows { handle, hosted, urgent } => {
                if urgent || needed_ptrs.contains(&hosted) || needed_handles.contains(&handle) {
                    selected[idx] = true;
                    count += 1;
                    needed_ptrs.insert(hosted);
                    needed_handles.insert(handle);
                }
            }
            OpShape::Copy { from, into } => {
                if needed_ptrs.contains(&into) {
                    selected[idx] = true;
                    count += 1;
                    needed_ptrs.insert(from);
                }
            }
            OpShape::Write { into } => {
                if needed_ptrs.contains(&into) {
                    selected[idx] = true;
                    count += 1;
                }
            }
        }
    }
    (selected, count)
}

#[inline]
fn op_shape(op: &Op) -> OpShape {
    match op {
        Op::Shows { handle, hosted } => OpShape::Shows {
            handle: *handle,
            hosted: Arc::as_ptr(hosted) as usize,
            urgent: hosted.is_urgent(),
        },
        Op::Copy { from, into, .. } => OpShape::Copy {
            from: Arc::as_ptr(from) as usize,
            into: Arc::as_ptr(into) as usize,
        },
        Op::Upload { into, .. } | Op::GpuDetile { into, .. } => OpShape::Write {
            into: Arc::as_ptr(into) as usize,
        },
    }
}

/// Paced FIFO drain of queued mip ops for [`Host::mips_send`]: unbounded during
/// boot/world-load (`world_frames_drawn() < 10`) and for loaded handles; smooths
/// huge mid-gameplay streaming bursts across multiple frames to prevent
/// 50–85 ms `TextureSend`/`CardWait` 0.1% low hitches.
pub(crate) fn take_paced() -> Vec<Op> {
    take_paced_inner(false).unwrap_or_default()
}

/// Non-blocking variant of [`take_paced`] for async-encoded `Host::mips_send`
/// (`!sync_only`): returns `None` immediately when `OPS` is held (e.g. by
/// `mips::exchange` waiting on `texevents::REGISTRY`), preserving
/// `OPS_PENDING` / `HAS_URGENT_OPS` so `larp-mips-encode` or the next
/// submission drains in strict FIFO order without stalling `larp-submit`.
pub(crate) fn try_take_paced() -> Option<Vec<Op>> {
    take_paced_inner(true)
}

fn take_paced_inner(non_blocking: bool) -> Option<Vec<Op>> {
    let mut queued = if non_blocking {
        match OPS.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        }
    } else {
        OPS.lock().unwrap_or_else(|e| e.into_inner())
    };
    if crate::hitch::world_frames_drawn() < 10 {
        let cut = cap_cut_for_gpu_detile(
            queued.len(),
            |i| match &queued[i] {
                Op::GpuDetile { batch, .. } => batch.dst_total,
                _ => 0,
            },
            crate::gpu_detile::scratch_pack_budget_bytes(),
        );
        let ops = if cut >= queued.len() {
            HAS_URGENT_OPS.store(false, Ordering::Release);
            OPS_PENDING.store(false, Ordering::Release);
            std::mem::take(&mut *queued)
        } else {
            OPS_PENDING.store(true, Ordering::Release);
            queued.drain(..cut).collect()
        };
        drop(queued);
        prepare_burst(&ops);
        return Some(ops);
    }
    let frame = crate::frame::current();
    if LAST_PACED_FRAME.swap(frame, Relaxed) != frame {
        PACED_FRAME_OPS.store(0, Relaxed);
    }
    let sent = PACED_FRAME_OPS.load(Relaxed);
    if queued.is_empty() {
        OPS_PENDING.store(false, Ordering::Release);
        return Some(Vec::new());
    }
    let had_urgent = HAS_URGENT_OPS.swap(false, Ordering::AcqRel);
    let cut = choose_paced_cut(
        queued.len(),
        |i| matches!(queued[i], Op::Shows { .. } | Op::Copy { compact: true, .. }),
        0,
        sent,
        MIPS_SUB_BUDGET,
        MIPS_FRAME_BUDGET,
    );
    let cut = cap_cut_for_gpu_detile(
        cut,
        |i| match &queued[i] {
            Op::GpuDetile { batch, .. } => batch.dst_total,
            _ => 0,
        },
        crate::gpu_detile::scratch_pack_budget_bytes(),
    );
    let mut out = if cut >= queued.len() {
        std::mem::take(&mut *queued)
    } else if cut > 0 {
        queued.drain(..cut).collect()
    } else {
        Vec::new()
    };
    // If urgent ops sit past the paced prefix, extract ONLY the urgent `Op::Shows`
    // and their transitive `(from -> into)` / same-handle closure in strict FIFO
    // order while keeping all unrelated non-urgent streaming ops paced (`NS3-2.2`).
    if had_urgent && !queued.is_empty() {
        let shapes: Vec<OpShape> = queued.iter().map(op_shape).collect();
        let (mask, urgent_count) = select_urgent_closure_mask(&shapes);
        if urgent_count > 0 {
            out.reserve(urgent_count);
            let old = std::mem::take(&mut *queued);
            let mut rest = Vec::with_capacity(old.len().saturating_sub(urgent_count));
            for (op, take_it) in old.into_iter().zip(mask) {
                if take_it {
                    out.push(op);
                } else {
                    rest.push(op);
                }
            }
            *queued = rest;
        }
    }
    OPS_PENDING.store(!queued.is_empty(), Ordering::Release);
    drop(queued);
    if out.is_empty() {
        return Some(out);
    }
    PACED_FRAME_OPS.fetch_add(out.len(), Relaxed);
    prepare_burst(&out);
    Some(out)
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

/// [`record`], in the handles' slots alone (beside the store).
fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_deref_mut().ok_or(STALE)
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own. `precomputed_shape` avoids looking up `SHAPES` under `MIPS.lock()`.
fn open_change(
    store: &mut Store,
    prewarm: &mut Vec<Arc<Hosted>>,
    pending_vops: &[(u64, Arc<Hosted>, u32, Op)],
    r: &mut Record,
    first: u32,
    mut new: (u32, u32),
    precomputed_shape: Option<Option<Arc<Shape>>>,
) {
    let mut virtual_map_failed = false;
    let base_name = r
        .range
        .content
        .filter(|_| !r.range.cpu_read)
        .map(|c| Name { path: c.path, index: c.index, first });
    let (shape, hosted, found, found_hashes) = if let Some((full_shape, vhosted)) = r.virtual_state.clone() {
        let mut ok = true;
        if let Some(vtex) = vhosted.virtual_tex() {
            ok = vtex.ensure_resident(first);
            if !ok {
                crate::sparse::note_virtual_fallback_ineligible();
            }
        }
        virtual_map_failed = !ok;
        (Some(full_shape), Some(vhosted), false, None)
    } else {
        let shape = precomputed_shape.unwrap_or_else(|| crate::texevents::handle_shape(&r.key, first));
        let try_virtual = r.shown.is_none()
            && r.changes.is_empty()
            && r.range.kind == Kind::InPlace
            && !r.range.cpu_read
            && !r.range.shifted
            && crate::sparse::virtual_mips_enabled();
        let full_shape = if try_virtual {
            crate::texevents::handle_shape(&r.key, 0)
        } else {
            None
        };
        let allow_virtual_reuse = try_virtual && full_shape.as_ref().is_some_and(|fs| fs.levels().0 == 0);
        let hit = match (&shape, base_name) {
            (Some(_), Some(name)) => store.find_for_open(name, &r.key, r.range.texinfo, allow_virtual_reuse, pending_vops),
            _ => StoreHit::Miss,
        };
        match hit {
            StoreHit::Virtual(vhosted, hashes, lod_agnostic) => {
                let fs = full_shape.expect("allow_virtual_reuse requires full_shape");
                if lod_agnostic {
                    vhosted.virtual_mip_out(first, first);
                    if let Some(vtex) = vhosted.virtual_tex() {
                        vtex.arm_unmap_after(first, crate::host::started().saturating_add(1));
                    }
                    VIRTUAL_LOD_AGNOSTIC_HITS.fetch_add(1, Relaxed);
                }
                VIRTUAL_SHELL_LRU_HITS.fetch_add(1, Relaxed);
                r.virtual_state = Some((fs.clone(), vhosted.clone()));
                VIRTUAL_ACTIVE_HANDLES.fetch_add(1, Relaxed);
                VIRTUAL_STORE_HITS.fetch_add(1, Relaxed);
                (Some(fs), Some(vhosted), true, hashes)
            }
            StoreHit::VirtualShellDelta { hosted: vhosted, hashes, prev_lod, tiles_reclaimed } => {
                let fs = full_shape.expect("allow_virtual_reuse requires full_shape");
                let fs_mips = fs.layout().desc.mips;
                let mut ok = true;
                if let Some(vtex) = vhosted.virtual_tex() {
                    ok = vtex.ensure_resident(first);
                    if !ok {
                        crate::sparse::note_virtual_fallback_ineligible();
                    }
                }
                virtual_map_failed = !ok;
                let coarse_intact = !tiles_reclaimed
                    && prev_lod < fs_mips
                    && first < prev_lod
                    && vhosted.virtual_tex().is_some_and(|vt| vt.all_standard_held(prev_lod));
                if coarse_intact {
                    new = (first, prev_lod);
                    if let Some(bn) = base_name {
                        let prev_name = Name { first: prev_lod, ..bn };
                        let entered = store.enter(prev_name, r.key, &vhosted, hashes.clone(), r.range.slot);
                        r.shown_name = entered.then_some(prev_name);
                    }
                    r.shown = Some((prev_lod, fs.clone(), vhosted.clone()));
                    r.shown_whole = true;
                    r.shown_hashes = hashes.clone();
                }
                VIRTUAL_SHELL_LRU_HITS.fetch_add(1, Relaxed);
                VIRTUAL_LOD_AGNOSTIC_HITS.fetch_add(1, Relaxed);
                r.virtual_state = Some((fs.clone(), vhosted.clone()));
                VIRTUAL_ACTIVE_HANDLES.fetch_add(1, Relaxed);
                (Some(fs), Some(vhosted), false, hashes)
            }
            StoreHit::Placed(hosted, hashes) => (shape, Some(hosted), true, hashes),
            StoreHit::Miss => {
                let virtual_made = if try_virtual {
                    match &full_shape {
                        Some(fs) if fs.levels().0 == 0 => {
                            if let Some(host_desc) = crate::resource::placed_host_desc(fs.desc()) {
                                match crate::sparse::VirtualTex::try_new(&host_desc, first) {
                                    crate::sparse::VirtualCreate::Created(vtex) => {
                                        if base_name.is_some() {
                                            VIRTUAL_STORE_MISSES.fetch_add(1, Relaxed);
                                        }
                                        let vhosted = Hosted::for_virtual_handle(fs, vtex, first);
                                        r.virtual_state = Some((fs.clone(), vhosted.clone()));
                                        VIRTUAL_ACTIVE_HANDLES.fetch_add(1, Relaxed);
                                        Some((fs.clone(), vhosted))
                                    }
                                    crate::sparse::VirtualCreate::SkippedSmall => None,
                                    crate::sparse::VirtualCreate::Fallback => {
                                        crate::sparse::note_virtual_fallback_ineligible();
                                        None
                                    }
                                }
                            } else {
                                crate::sparse::note_virtual_fallback_ineligible();
                                None
                            }
                        }
                        _ => {
                            crate::sparse::note_virtual_fallback_ineligible();
                            None
                        }
                    }
                } else {
                    if r.shown.is_none() && r.changes.is_empty() && r.range.kind == Kind::InPlace {
                        crate::sparse::note_virtual_fallback_ineligible();
                    }
                    None
                };
                if let Some((fs, vhosted)) = virtual_made {
                    (Some(fs), Some(vhosted), false, None)
                } else {
                    let h = shape.as_deref().and_then(Hosted::for_handle);
                    if let Some(hosted) = &h {
                        match decide_ahead_enqueue(hosted.settled(), crate::commit_pressure::current()) {
                            AheadEnqueue::Queued => {
                                prewarm.push(hosted.clone());
                                crate::texheap::make::ahead(hosted);
                            }
                            AheadEnqueue::CriticalPressure => {
                                AHEAD_SKIPS.record_enqueue_critical();
                            }
                            AheadEnqueue::Settled => {}
                        }
                    }
                    (shape, h, false, None)
                }
            }
        }
    };
    let name = base_name;
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: PieceMasks::new(),
        name,
        found,
        found_hashes,
        virtual_map_failed,
        hashes: Hashes::new(),
    });
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    add(if range.kind == Kind::Whole { HANDED_WHOLE } else { HANDED_IN_PLACE }, 1);
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept"));
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
        virtual_state: None,
    };
    let shape = crate::texevents::handle_shape(&record.key, range.first);
    let mips = shape.as_deref().map_or(0, |s| s.layout().desc.mips);
    let precomputed_shape = Some(shape);
    with_mips(|m| {
        open_change(
            &mut m.store,
            &mut m.prewarm_hosted,
            &m.pending_virtual_ops,
            &mut record,
            range.first,
            (range.first, mips.max(range.first)),
            precomputed_shape,
        );
        insert(m, record)
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot { generation: 1, record: None });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use: a handle of no record is handed out".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(Box::new(record));
    // Release: pairs with Acquire in `reads_pending` so published handles see > 0.
    LIVE_HANDLES.fetch_add(1, std::sync::atomic::Ordering::Release);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else { return };
    let Some(slot) = m.slots.get_mut(index as usize) else { return };
    if let Some(old_record) = slot.record.take() {
        if old_record.virtual_state.is_some() {
            VIRTUAL_ACTIVE_HANDLES.fetch_sub(1, Relaxed);
        }
        notify_unstored_release(&old_record);
        m.evicted_records.push(old_record);
        LIVE_HANDLES.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    m.released_handles.push(handle);
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is complete. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// complete in the order they were opened.
/// Returns the level range to open on `set_levels(first)` (`W20A-11b`): widens
/// to the full mip tail when `!shown_whole` or a mip gap separates `before` from `shown`.
#[inline]
fn open_change_range(first: u32, before: u32, mips: u32, shown_base: Option<u32>, shown_whole: bool) -> (u32, u32) {
    let gap = !shown_whole || shown_base.is_none_or(|base| base > before);
    if gap && mips > before {
        (first, mips.max(first))
    } else {
        (first, before.max(first))
    }
}

pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("set_levels({handle:#x}, {first})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        let before = r.target;
        let full_mips = crate::texevents::handle_shape(&r.key, first)
            .as_deref()
            .map_or(before, |s| s.layout().desc.mips);
        let new = open_change_range(
            first,
            before,
            full_mips,
            r.shown.as_ref().map(|(base, ..)| *base),
            r.shown_whole,
        );
        add(if first < before { GROWN } else { SHRUNK }, 1);
        open_change(
            &mut m.store,
            &mut m.prewarm_hosted,
            &m.pending_virtual_ops,
            r,
            first,
            new,
            None,
        );
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    // Allocate and zero-fill outside `MIPS` mutex so multi-MB page faults never
    // block other streaming threads or the submit thread's `mips_send`.
    let memory = Memory::zeroed(len as usize);
    let at = memory.at;
    with_mips(|m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes")
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store")
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"));
                        None
                    }
                }
            }
        };
        m.buffers.insert(
            at as usize,
            Buffer { handle, change, offset, memory, landed: BTreeMap::new(), covered: 0, failed: false, check },
        );
        BUFFERS.fetch_add(1, Relaxed);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]): the change is complete when they have all landed, at
/// once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("issued({handle:#x})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => return premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open")),
        }
        let pending_vops = &mut m.pending_virtual_ops;
        advance(&mut m.store, &mut m.prewarm_hosted, pending_vops, handle, r);
    });
}

/// Whether a read into the handle is still to land (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    if LIVE_HANDLES.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let pending = match mip_record(m, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if pending {
            premise(UNLANDED, || format!("handle {handle:#x} released with reads still to land (dropped as they land)"));
        }
        add(RELEASED, 1);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        free(m, handle);
    });
}

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = larp_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips(|m| match record(m, handle) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})")
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::Placed(false, *resource, *desc));
    }
}


/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`larp_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("a read names {at:#x}+{len:#x}: a handle, as its destination"));
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m.buffers.range(..=at).next_back().filter(|&(&a, b)| a + b.memory.len > at);
        let after = m.buffers.range(at..end).next().filter(|&(&a, _)| a > at);
        match (before, after) {
            (Some((&a, b)), None) if end <= a + b.memory.len => {
                Some(Destination::Buffer(Hold { memory: b.memory.clone(), from: at - a, len }))
            }
            (None, None) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer"));
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: Vec<(usize, usize)> =
        landed.range(..=to).rev().take_while(|&(_, &end)| end >= from).map(|(&s, &e)| (s, e)).collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

/// A storage request into `into` ended, `ok` or failed (`larp_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change {
            id: u64,
            shape: Arc<Shape>,
            hosted: Arc<Hosted>,
            new: (u32, u32),
            cpu: bool,
            image: Image,
            origin: (Kind, bool),
            content: Option<Content>,
        },
        Check(Box<Check>, Image),
    }
    type Image = Option<([u32; 14], u32)>;
    let mut orphan_buf: Option<Buffer> = None;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had")
            });
            return None;
        };
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it")
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || format!("a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"));
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                orphan_buf = Some(b);
                return None;
            }
            let image = (check.shifted && check.first > 0).then_some((check.key, check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else {
            orphan_buf = Some(b);
            return None;
        };
        let Some(id) = b.change else {
            orphan_buf = Some(b);
            return None;
        };
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let Some(c_ref) = r.changes.iter().find(|c| c.id == id) else {
            orphan_buf = Some(b);
            return None;
        };
        if let (Some(shape), Some(hosted), false) = (c_ref.shape.clone(), c_ref.hosted.clone(), b.failed) {
            let new = read_levels(r, c_ref, &shape, b.offset, b.memory.len);
            let image = (r.range.shifted && c_ref.first > 0).then_some((r.key, c_ref.first));
            let content = r.range.content;
            return Some((b, Work::Change { id, shape, hosted, new, cpu, image, origin, content }));
        }
        // (Nothing to detile: the change goes on without it.)
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else {
            orphan_buf = Some(b);
            return None;
        };
        c.open -= 1;
        let pending_vops = &mut m.pending_virtual_ops;
        advance(&mut m.store, &mut m.prewarm_hosted, pending_vops, handle, r);
        orphan_buf = Some(b);
        None
    });
    // Ensure any removed read buffer drops strictly outside `MIPS` lock.
    drop(orphan_buf);
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| match image {
        Some((key, first)) => match shifted_layout(&key, first) {
            Some(layout) => Some((layout, first)),
            None => {
                premise(PLACE, || {
                    format!(
                        "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                         {first}: its read is detiled by the full one"
                    )
                });
                None
            }
        },
        None => None,
    };
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let hitch_started = crate::hitch::enabled().then(std::time::Instant::now);
    let (id, d, shape, new, origin, painted) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(&check.shape, &check.hosted, check.new, b.offset, bytes, false, image.as_ref(), DETILED_BYTES, true, false, None);
            // (Its upload is not queued: the found texture stays as it is.)
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change { id, shape, hosted, new, cpu, image, origin, content } => {
            // Ensure the host texture is placed on this background IO thread before
            // queuing `Op::Upload`, keeping D3D12MA CreatePlacedResource/CreateHeap
            // off the critical submit thread in `Host::mips_send`.
            if !hosted.is_virtual() {
                let _ = hosted.texture(crate::texevents::Maker::Thread);
            }
            let image = shifted_image(image);
            let paint = if crate::texture_override::has_overrides() {
                content.and_then(crate::texture_override::paint_for)
            } else {
                None
            };
            let painted = paint.as_ref().zip(content).map(|(p, c)| {
                (Arc::as_ptr(&hosted) as usize, Arc::downgrade(&hosted), c, Arc::as_ptr(p) as usize)
            });
            let d = detile(&shape, &hosted, new, b.offset, bytes, cpu, image.as_ref(), DETILED_BYTES, kept_check(), true, paint.as_ref());
            (id, d, shape, new, origin, painted)
        }
    };
    if let Some(started) = hitch_started {
        crate::hitch::record_dstorage_phase(
            crate::hitch::DstoragePhase::MipsLanded,
            started.elapsed().as_micros() as u64,
        );
    }
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    with_mips(|m| {
        if let Some((ptr, weak, content, paint_ptr)) = painted {
            m.overridden
                .entry(ptr)
                .and_modify(|e| {
                    e.0 = weak.clone();
                    e.1 = content;
                    e.2 = paint_ptr;
                })
                .or_insert((weak, content, paint_ptr, None));
            HAS_OVERRIDDEN.store(true, Ordering::Release);
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        // Queued under the handles' lock, before a completion it allows.
        // Virtual streamed mip textures stage uploads until `sparse::flush_texture_tile_ops`
        // submits `UpdateTileMappings(map)` on `GRAPHICS`.
        if let Some(upload) = d.upload {
            let is_virtual = r.virtual_state.is_some();
            if is_virtual {
                if let Some((_, vhosted)) = r.virtual_state.clone() {
                    if let Some(vt) = vhosted.virtual_tex() {
                        vt.begin_pending_op();
                    }
                    m.pending_virtual_ops.push((handle, vhosted, new.0, upload));
                    VIRTUAL_OPS_PENDING.store(true, Ordering::Release);
                }
            } else {
                queue([upload]);
            }
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else { return };
        let layout = shape.layout();
        let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
        record_pieces(c, new, slices, d.done);
        c.hashes.extend(d.hashes.into_iter().map(|(piece, hash)| (piece, (hash, origin.0, origin.1))));
        c.open -= 1;
        let pending_vops = &mut m.pending_virtual_ops;
        advance(&mut m.store, &mut m.prewarm_hosted, pending_vops, handle, r);
    });
}

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
struct Detiled {
    upload: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    base: *const u8,
    /// The pieces detiled, (level, slice).
    done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
unsafe fn piece_hash(data: *const u8, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// RVA 0x04EC_C6C6 / `rvadb::gpu::DESC_REWRITE_TEXTURE_SRV_MIP_SHIFT_RVA`: the width and the height shifted right by `first`, `first`
/// levels fewer).
fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// Cache key for thread-local `GetCopyableFootprints` memoization (`03-gimzzy 331359d`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct FootprintKey {
    dimension: i32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: i32,
    sample_count: u32,
    sample_quality: u32,
    layout: i32,
    flags: i32,
    sub: u32,
}

impl FootprintKey {
    #[inline]
    fn from_desc(d: &D3D12_RESOURCE_DESC, sub: u32) -> Self {
        Self {
            dimension: d.Dimension.0,
            width: d.Width,
            height: d.Height,
            depth_or_array: d.DepthOrArraySize,
            mip_levels: d.MipLevels,
            format: d.Format.0,
            sample_count: d.SampleDesc.Count,
            sample_quality: d.SampleDesc.Quality,
            layout: d.Layout.0,
            flags: d.Flags.0,
            sub,
        }
    }
}

type FootprintResult = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64);

const FOOTPRINT_TLS_SLOTS: usize = 32;

struct FootprintCache {
    entries: Vec<(FootprintKey, FootprintResult)>,
    next: usize,
}

impl FootprintCache {
    const fn new() -> Self {
        Self { entries: Vec::new(), next: 0 }
    }

    #[inline]
    fn get(&self, key: FootprintKey) -> Option<FootprintResult> {
        self.entries.iter().find(|(k, _)| *k == key).map(|&(_, v)| v)
    }

    #[inline]
    fn put(&mut self, key: FootprintKey, val: FootprintResult) {
        if self.entries.len() < FOOTPRINT_TLS_SLOTS {
            self.entries.push((key, val));
        } else {
            let slot = self.next % FOOTPRINT_TLS_SLOTS;
            self.entries[slot] = (key, val);
            self.next = self.next.wrapping_add(1);
        }
    }
}

thread_local! {
    /// 32-entry per-thread cache of `GetCopyableFootprints` results (`03-gimzzy 331359d`).
    static FOOTPRINT_PLANS: std::cell::RefCell<FootprintCache> =
        const { std::cell::RefCell::new(FootprintCache::new()) };
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<FootprintResult> {
    let key = FootprintKey::from_desc(d, sub);
    if let Some(hit) = FOOTPRINT_PLANS.with(|c| c.borrow().get(key)) {
        return Some(hit);
    }
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    if bytes != u64::MAX && bytes > 0 {
        let out = (footprint, rows, row_bytes, bytes);
        FOOTPRINT_PLANS.with(|c| c.borrow_mut().put(key, out));
        Some(out)
    } else {
        None
    }
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
/// A CPU reader needs tight element rows (block rows for BC). Detile once
/// into cached memory, then stream the same rows into the upload footprint.
/// The existing CPU image represents one plane only; volumes and incompatible
/// footprints fall back to the regular detile path.
#[inline(always)]
const fn mip0_detile_once_enabled() -> bool {
    true
}

fn cpu_mip0(
    layout: &larp_formats::texture::Layout,
    tiled: &[u8],
    part: &crate::texture::Part,
    row_bytes: u64,
    upload: &mut [std::mem::MaybeUninit<u8>],
) -> Option<Vec<u8>> {
    let m = layout.mips.first()?;
    let f = part.footprint.Footprint;
    let pitch = f.RowPitch as usize;
    let row = (m.width as usize).checked_mul(layout.desc.element_bytes as usize)?;
    let rows = m.height as usize;
    if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d
        || layout.desc.samples != 1
        || f.Depth != 1
        || part.rows != m.height
        || rows == 0
        || row == 0
        || row_bytes != row as u64
        || pitch < row
    {
        return None;
    }
    // GetCopyableFootprints need not include padding after the last row.
    let span = (rows - 1).checked_mul(pitch)?.checked_add(row)?;
    let dst = upload.get_mut(..span)?;
    let len = row.checked_mul(rows)?;
    let mut image = vec![0u8; len];
    layout.detile(tiled, 0, part.slice, &mut image, row, len).ok()?;
    if pitch == row {
        // SAFETY: `image` is disjoint from `upload` and `dst.len() == len == image.len()`.
        unsafe { std::ptr::copy_nonoverlapping(image.as_ptr(), dst.as_mut_ptr().cast::<u8>(), len) };
    } else {
        for (out, src) in dst.chunks_mut(pitch).zip(image.chunks_exact(row)) {
            // SAFETY: `image` is disjoint from `upload` and each `out` chunk has length `>= row`.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast::<u8>(), row) };
        }
    }
    Some(image)
}

#[allow(clippy::too_many_arguments)]
fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
    allow_gpu: bool,
    override_paint: Option<&crate::texture_override::Paint>,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        total = total.next_multiple_of(PLACEMENT);
        f.Offset = total;
        total += n;
        parts.push((level, slice, sub, f, rows, row_bytes, n));
    }
    if parts.is_empty() {
        return d;
    }
    let paint_2d = override_paint.filter(|_| {
        layout.desc.dimension == larp_formats::texture::Dimension::Tex2d
            && slices == 1
            && layout.desc.samples == 1
            && !cpu
            && !hashes
    });
    if paint_2d.is_none() && allow_gpu && crate::gpu_detile::eligible(layout, total, bytes.len(), cpu, hashes) {
        let (pat_y_off, pat_z_off, tiled_base) = crate::gpu_detile::pattern_header(layout);
        let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
        let mut jobs = Vec::with_capacity(parts.len());
        let mut copies = Vec::with_capacity(parts.len());
        let mut done = Vec::with_capacity(parts.len());
        let mut counted = 0u64;
        let mut all_ok = true;
        'gpu_slices: for slice in slices {
            let relocated_layout;
            let (r, in_layout) = if whole {
                (layout, slice)
            } else {
                relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
                (&relocated_layout, 0)
            };
            for &(level, s, sub, f, rows, _, _) in parts.iter().filter(|p| p.1 == slice) {
                let Some(job) = crate::gpu_detile::build_job(
                    r,
                    level - shift,
                    in_layout,
                    bytes.len(),
                    &f,
                    rows,
                    pat_y_off,
                    pat_z_off,
                    tiled_base,
                ) else {
                    all_ok = false;
                    break 'gpu_slices;
                };
                jobs.push(job);
                copies.push((sub, f));
                done.push((level, s));
                counted += u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth);
            }
        }
        if all_ok && !jobs.is_empty() {
            let (pack_len, batch_table) = crate::gpu_detile::pack_layout_for_jobs(tiled_base, bytes.len(), &jobs);
            let Some((buffer, at, data)) = crate::texevents::upload_memory(pack_len) else {
                add(NO_UPLOAD, 1);
                return d;
            };
            // SAFETY: `upload_memory(pack_len)` returned at least `pack_len` writable bytes.
            unsafe {
                crate::gpu_detile::write_upload_pack(layout, bytes, data);
                if let Some((jobs_base, _)) = batch_table {
                    crate::gpu_detile::write_batch_jobs(&jobs, data, jobs_base);
                }
            }
            d.done = done;
            add(count, counted);
            d.upload = Some(Op::GpuDetile {
                into: hosted.clone(),
                batch: crate::gpu_detile::Batch {
                    src_buffer: buffer,
                    src_offset: at,
                    dst_total: total,
                    batch_table,
                    jobs,
                    copies,
                },
            });
            return d;
        }
    }
    let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(parts.len());
    if let Some(paint) = paint_2d {
        for &(level, slice, sub, mut f, rows, row_bytes, _) in &parts {
            // SAFETY: `upload_memory(total)` covers every planned footprint.
            unsafe {
                crate::texture_override::fill(
                    data,
                    f.Offset,
                    f.Footprint.RowPitch,
                    f.Footprint.Width,
                    f.Footprint.Height,
                    rows,
                    f.Footprint.Depth,
                    row_bytes,
                    f.Footprint.Format,
                    paint,
                );
            }
            d.done.push((level, slice));
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            f.Offset += at;
            copies.push((sub, f));
        }
        if !copies.is_empty() {
            d.upload = Some(Op::Upload { into: hosted.clone(), buffer, copies });
            d.base = data.wrapping_sub(at as usize).cast_const();
        }
        return d;
    }
    let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    for slice in slices {
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        // Whole reads already use the full layout. Borrow it instead of
        // cloning its mip metadata once per array/cube slice.
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
            (&relocated_layout, 0)
        };
        let these: Vec<&(u32, u32, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> =
            parts.iter().filter(|p| p.1 == slice).collect();
        let mut cpu_image = None;
        let mut detile_parts = Vec::with_capacity(these.len());
        let detile_once = mip0_detile_once_enabled();
        for &&(level, _, _, footprint, rows, row_bytes, n) in &these {
            let part = crate::texture::Part { mip: level - shift, slice: in_layout, footprint, rows };
            if detile_once && cpu && level == 0 && shift == 0 {
                // SAFETY: `upload_memory(total)` reserves `n` disjoint bytes at `footprint.Offset`.
                let upload = unsafe {
                    std::slice::from_raw_parts_mut(data.add(footprint.Offset as usize).cast(), n as usize)
                };
                cpu_image = cpu_mip0(r, bytes, &part, row_bytes, upload);
                if cpu_image.is_some() {
                    continue;
                }
            }
            detile_parts.push(part);
        }
        if !detile_parts.is_empty() && !crate::texture::detile_into(r, bytes, data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &&(level, slice, sub, f, rows, row_bytes, _) in &these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            let mut f = f;
            f.Offset += at;
            copies.push((sub, f));
        }
        // Publish the single-pass CPU image only after all other levels of the slice succeed.
        if let Some(image) = cpu_image {
            d.cpu.push((slice, image));
        } else if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload { into: hosted.clone(), buffer, copies });
        d.base = data.wrapping_sub(at as usize).cast_const();
    }
    d
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

/// Completes `r`'s changes that are complete, oldest first: each only once
/// the one before it is.
fn advance(
    store: &mut Store,
    prewarm: &mut Vec<Arc<Hosted>>,
    pending_vops: &mut Vec<(u64, Arc<Hosted>, u32, Op)>,
    handle: u64,
    r: &mut Record,
) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, prewarm, pending_vops, handle, r, c);
    }
}

/// The change `c` of `handle` is complete: the levels it keeps are copied on
/// the card from the texture the handle shows into its own, which the
/// handle shows from now on, and the drain makes the slots showing the
/// handle again after those copies. Its texture enters the store if it
/// holds every piece of its levels; the texture shown before is let go
/// ([`Store::release`]). A change found in the store shows its texture with
/// no copy (module comment, "Kept textures": the order).
/// `LARP_WHOLE_LEVELS_STAY=0` (or `off`/`false`/`no`) lets a streaming mip
/// change with missing pieces replace a complete texture, as before; on by
/// default (`ravana 9606f6d8`, GPL-3.0-or-later).
fn whole_levels_stay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_whole_levels_stay(std::env::var("LARP_WHOLE_LEVELS_STAY").ok().as_deref()))
}

fn parse_whole_levels_stay(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[inline]
fn stays_back(whole: bool, shown_whole: bool, stay_enabled: bool) -> bool {
    !whole && shown_whole && stay_enabled
}

fn complete(
    store: &mut Store,
    prewarm: &mut Vec<Arc<Hosted>>,
    pending_vops: &mut Vec<(u64, Arc<Hosted>, u32, Op)>,
    handle: u64,
    r: &mut Record,
    c: Change,
) {
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    // Persistent virtual streamed mip handle (`FN2-MEM.1`): ZERO whole-texture
    // allocation, ZERO GPU-to-GPU kept-mip copy, integrated with `mips::Store`
    // via exclusive ownership (`users == 0` checkout + rekey on mip changes).
    if hosted.is_virtual() {
        if c.found {
            if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
                if let Some(name) = c.name {
                    store.release(name, &hosted);
                }
                return;
            }
            debug_assert!(!pending_vops.iter().any(|(h, ..)| *h == handle));
            exchange(handle, r, c.first, shape.clone(), hosted.clone(), Vec::new());
            release_shown(store, r);
            if let Some((_, _, prev)) = r.shown.replace((c.first, shape, hosted)) {
                store.evicted_hosted.push(prev);
            }
            (r.shown_name, r.shown_whole, r.shown_hashes) = (c.name, true, c.found_hashes);
            return;
        }
        let layout = shape.layout();
        let missing = missing_pieces(&shape, c.new, &c.done);
        if missing > 0 {
            premise(PLACE, || {
                format!(
                    "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                     whole: not uploaded",
                    c.new.0, c.new.1
                )
            });
        }
        if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
            return;
        }
        let mut hashes = c.hashes;
        let kept: Vec<u32> = (c.first..layout.desc.mips).filter(|l| !(c.new.0..c.new.1).contains(l)).collect();
        if r.shown.is_some() && !kept.is_empty() {
            let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
            let mut elided = 0u64;
            for &level in &kept {
                for slice in 0..slices {
                    if let Some(sub) = subresource(&shape, &hosted, level, slice) {
                        elided += footprint(hosted.desc(), sub).map_or(0, |f| f.3);
                    }
                    if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                        hashes.insert((level, slice), h);
                    }
                }
            }
            if elided > 0 {
                MIP_COPY_BYTES_ELIDED.fetch_add(elided, Relaxed);
            }
        }
        let prev_first = r.shown.as_ref().map(|(f, ..)| *f).or_else(|| hosted.virtual_min_lod());
        let safe_first = match prev_first {
            Some(prev) if c.first < prev => {
                // Mip-in: keep `min_lod` at `prev` until map + upload retire before readers,
                // then ramp `ResourceMinLODClamp` smoothly from `prev` to `c.first` over 250 ms.
                if missing == 0 && !c.virtual_map_failed {
                    hosted.prepare_virtual_mip_in(c.first);
                    mip_fade_begin(handle, &r.key, layout.desc.mips, prev, c.first, &hosted);
                    VIRTUAL_MIP_UPDATES.fetch_add(1, Relaxed);
                    c.first
                } else {
                    add(KEPT_BACK, 1);
                    prev
                }
            }
            Some(prev) if c.first > prev => {
                // Mip-out: raise `ResourceMinLODClamp` / `min_lod` immediately; unmap after GPU retirement.
                mip_fade_cancel(handle);
                hosted.set_fade_min_lod(0.0);
                let keep_from = r.changes.iter().map(|ch| ch.first).fold(c.first, u32::min);
                hosted.virtual_mip_out(c.first, keep_from);
                VIRTUAL_MIP_UPDATES.fetch_add(1, Relaxed);
                c.first
            }
            Some(prev) => prev,
            None => c.first,
        };
        let whole = match r.shown.as_ref().map(|(f, ..)| *f) {
            None => missing == 0 && !c.virtual_map_failed,
            Some(prev) if c.first < prev => missing == 0 && !c.virtual_map_failed && r.shown_whole,
            Some(_) => r.shown_whole,
        };
        let has_staged = pending_vops.iter().any(|(h, ..)| *h == handle);
        if has_staged {
            crate::texevents::handle_shows(handle, r.key, safe_first, shape.clone(), hosted.clone());
            if let Some(vt) = hosted.virtual_tex() {
                vt.begin_pending_op();
            }
            pending_vops.push((handle, hosted.clone(), safe_first, Op::Shows { handle, hosted: hosted.clone() }));
            VIRTUAL_OPS_PENDING.store(true, Ordering::Release);
            add(EXCHANGED, 1);
        } else {
            exchange(handle, r, safe_first, shape.clone(), hosted.clone(), Vec::new());
        }
        let hashes = kept_check().then(|| Arc::new(hashes));
        let target_name = c.name.map(|n| Name { first: safe_first, ..n });
        let indexed = update_virtual_store(
            store,
            r.shown_name,
            target_name,
            whole,
            r.key,
            &hosted,
            hashes.clone(),
            r.range.slot,
        );
        r.shown = Some((safe_first, shape, hosted));
        (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
        return;
    }
    if c.found {
        let Some(name) = c.name else { return };
        // The texture it shows already: the change's hold is let go.
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            store.release(name, &hosted);
            return;
        }
        exchange(handle, r, c.first, shape.clone(), hosted.clone(), Vec::new());
        release_shown(store, r);
        if let Some((_, _, prev)) = r.shown.replace((c.first, shape, hosted)) {
            store.evicted_hosted.push(prev);
        }
        (r.shown_name, r.shown_whole, r.shown_hashes) = (Some(name), true, c.found_hashes);
        return;
    }
    let layout = shape.layout();
    let missing = missing_pieces(&shape, c.new, &c.done);
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
        return;
    }
    // Whether it will hold every piece of its levels, and their hashes.
    let mut whole = missing == 0;
    let mut hashes = c.hashes;
    let mut ops = Vec::new();
    let mut card_copies = 0u64;
    #[cfg(feature = "diagnostics")]
    let mut card_bytes = 0u64;
    let mut prewarm_hosted: Option<Arc<Hosted>> = None;
    let kept: Vec<u32> = (c.first..layout.desc.mips).filter(|l| !(c.new.0..c.new.1).contains(l)).collect();
    if !kept.is_empty() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let mut subresources = Vec::new();
                let mut lacking = 0;
                #[cfg(feature = "diagnostics")]
                let mut bytes = 0u64;
                let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
                for &level in &kept {
                    for slice in 0..slices {
                        match (subresource(old_shape, old, level, slice), subresource(&shape, &hosted, level, slice)) {
                            (Some(from), Some(to)) => {
                                subresources.push((from, to));
                                #[cfg(feature = "diagnostics")]
                                {
                                    bytes += footprint(hosted.desc(), to).map_or(0, |f| f.3);
                                }
                                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                                    hashes.insert((level, slice), h);
                                }
                            }
                            _ => lacking += 1,
                        }
                    }
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || format!("handle {handle:#x}: {lacking} pieces of the levels it keeps are not in its texture"));
                }
                card_copies = subresources.len() as u64;
                #[cfg(feature = "diagnostics")]
                {
                    card_bytes = bytes;
                }
                if !subresources.is_empty() {
                    if hosted.made().is_none() {
                        prewarm_hosted = Some(hosted.clone());
                    }
                    ops.push(Op::Copy { from: old.clone(), into: hosted.clone(), subresources, compact: false });
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    format!("handle {handle:#x} keeps levels {kept:?} it never held (its first change brought none): not uploaded")
                });
            }
        }
    }
    if stays_back(whole, r.shown_whole, whole_levels_stay()) {
        add(KEPT_BACK, 1);
        return;
    }
    let volume = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if volume { 1 } else { layout.slices };
    let has_done_in_new = done_has_any_in_range(&c.done, (c.new.0, c.new.1.min(layout.desc.mips)), slices);
    match missing_action(missing, has_done_in_new) {
        MissingAction::None => {}
        MissingAction::SkipNoNewPieces => {
            add(KEPT_BACK, 1);
            return;
        }
        MissingAction::ZeroMissing => match zero_missing_upload(&shape, &hosted, c.new, &c.done) {
            Ok(Some(op)) => ops.push(op),
            Ok(None) => {}
            Err(()) => {
                add(KEPT_BACK, 1);
                return;
            }
        },
    }
    if let Some(h) = prewarm_hosted {
        prewarm.push(h);
    }
    if card_copies > 0 {
        add(CARD_COPIES, card_copies);
        #[cfg(feature = "diagnostics")]
        add(CARD_BYTES, card_bytes);
        if r.shown.is_some() {
            WHOLE_TEX_SWAPS.fetch_add(1, Relaxed);
        }
    }
    if let Some((prev, ..)) = r.shown.as_ref() {
        if c.first < *prev {
            mip_fade_begin(handle, &r.key, layout.desc.mips, *prev, c.first, &hosted);
        } else if c.first > *prev {
            mip_fade_cancel(handle);
            hosted.set_fade_min_lod(0.0);
        }
    }
    exchange(handle, r, c.first, shape.clone(), hosted.clone(), ops);
    let hashes = kept_check().then(|| Arc::new(hashes));
    let indexed = match c.name {
        Some(name) if whole => store.enter(name, r.key, &hosted, hashes.clone(), r.range.slot).then_some(name),
        _ => None,
    };
    release_shown(store, r);
    if let Some((_, _, prev)) = r.shown.replace((c.first, shape, hosted)) {
        store.evicted_hosted.push(prev);
    }
    (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
}

/// Smooth `250 ms` `ResourceMinLODClamp` mip-in fade state (`W37-A19`,
/// adapted from LarpSandwich Native by MochaMishu via `20-tequila 6c821b9a`,
/// `GPL-3.0-or-later`). Uses `Weak<Hosted>` so fades never pin evicted VRAM.
const MIP_FADE_DURATION: std::time::Duration = std::time::Duration::from_millis(250);
const MIP_FADE_WAIT_CAP: std::time::Duration = std::time::Duration::from_secs(2);
const MIP_FADE_MOST: usize = 512;
const MIP_FADE_EPS: f32 = 1.0 / 256.0;

#[derive(Clone, Copy, Debug, PartialEq)]
struct MipFadeWay {
    from: f32,
    to: u32,
    began: std::time::Instant,
    started_at: std::time::Instant,
}

impl MipFadeWay {
    fn at(self, now: std::time::Instant) -> Option<f32> {
        let elapsed = now.saturating_duration_since(self.began);
        (elapsed < MIP_FADE_DURATION).then(|| {
            self.from
                + (self.to as f32 - self.from)
                    * (elapsed.as_secs_f32() / MIP_FADE_DURATION.as_secs_f32())
        })
    }

    fn begin(
        prev: u32,
        existing: Option<Self>,
        to: u32,
        now: std::time::Instant,
    ) -> Option<Self> {
        let from = existing.map_or(prev as f32, |w| w.at(now).unwrap_or(w.to as f32));
        ((from - to as f32).abs() >= MIP_FADE_EPS).then(|| {
            existing
                .filter(|w| w.to == to)
                .unwrap_or(Self { from, to, began: now, started_at: now })
        })
    }

    fn step_virtual_ready(&mut self, virtual_min_lod: Option<u32>, now: std::time::Instant) -> bool {
        if virtual_min_lod.is_some_and(|v| v > self.to) {
            if now.saturating_duration_since(self.started_at) >= MIP_FADE_WAIT_CAP {
                return false;
            }
            self.began = now;
        }
        true
    }
}

struct MipFadeEntry {
    way: MipFadeWay,
    hosted: std::sync::Weak<Hosted>,
    last_lod: f32,
}

struct MipFadeTable {
    active: std::collections::HashMap<u64, MipFadeEntry>,
    last_frame: u64,
    has_frame: bool,
}

impl MipFadeTable {
    fn new() -> Self {
        Self { active: std::collections::HashMap::new(), last_frame: 0, has_frame: false }
    }

    fn begin(
        &mut self,
        handle: u64,
        hosted: &Arc<Hosted>,
        prev: u32,
        target: u32,
        now: std::time::Instant,
    ) -> Option<f32> {
        let existing_way = self.active.get(&handle).map(|e| e.way);
        if !self.active.contains_key(&handle) && self.active.len() >= MIP_FADE_MOST {
            return None;
        }
        let way = MipFadeWay::begin(prev, existing_way, target, now)?;
        let start = way.at(now)?;
        let weak = Arc::downgrade(hosted);
        if let Some(old) = self.active.get(&handle)
            && !std::sync::Weak::ptr_eq(&old.hosted, &weak)
            && let Some(old_h) = old.hosted.upgrade()
        {
            old_h.set_fade_min_lod(0.0);
        }
        hosted.set_fade_min_lod(start);
        self.active.insert(handle, MipFadeEntry { way, hosted: weak, last_lod: start });
        Some(start)
    }

    fn cancel(&mut self, handle: u64) -> bool {
        let Some(old) = self.active.remove(&handle) else { return false };
        if let Some(h) = old.hosted.upgrade() {
            h.set_fade_min_lod(0.0);
        }
        true
    }

    fn tick(&mut self, frame: u64, now: std::time::Instant) -> Vec<u64> {
        if self.active.is_empty() || (self.has_frame && self.last_frame == frame) {
            return Vec::new();
        }
        self.has_frame = true;
        self.last_frame = frame;
        let mut changed = Vec::new();
        let mut remove = Vec::new();
        for (&handle, entry) in &mut self.active {
            let Some(hosted) = entry.hosted.upgrade() else {
                remove.push(handle);
                continue;
            };
            if !entry.way.step_virtual_ready(hosted.virtual_min_lod(), now) {
                hosted.set_fade_min_lod(0.0);
                changed.push(handle);
                remove.push(handle);
                continue;
            }
            match entry.way.at(now) {
                Some(lod) => {
                    if (lod - entry.last_lod).abs() >= MIP_FADE_EPS {
                        hosted.set_fade_min_lod(lod);
                        entry.last_lod = lod;
                        changed.push(handle);
                    }
                }
                None => {
                    hosted.set_fade_min_lod(0.0);
                    changed.push(handle);
                    remove.push(handle);
                }
            }
        }
        for handle in remove {
            self.active.remove(&handle);
        }
        changed
    }
}

static MIP_FADES: Mutex<Option<MipFadeTable>> = Mutex::new(None);
static MIP_FADE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn mip_fade_eligible(key: &[u32; 14], mips: u32, prev: u32, target: u32) -> bool {
    let format = key[8];
    matches!(format, 70..=84 | 94..=99)
        && target < prev
        && mips.saturating_sub(1).saturating_sub(target) >= 3
}

fn mip_fade_begin(
    handle: u64,
    key: &[u32; 14],
    mips: u32,
    prev: u32,
    target: u32,
    hosted: &Arc<Hosted>,
) {
    if !mip_fade_eligible(key, mips, prev, target) {
        return;
    }
    let mut g = MIP_FADES.lock().unwrap_or_else(|e| e.into_inner());
    let table = g.get_or_insert_with(MipFadeTable::new);
    if table.begin(handle, hosted, prev, target, std::time::Instant::now()).is_some() {
        MIP_FADE_ACTIVE.store(true, Ordering::Release);
    }
}

fn mip_fade_cancel(handle: u64) {
    if !MIP_FADE_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut g = MIP_FADES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(table) = g.as_mut() {
        let _ = table.cancel(handle);
        MIP_FADE_ACTIVE.store(!table.active.is_empty(), Ordering::Release);
    }
}

fn mip_fade_tick(frame: u64) {
    if !MIP_FADE_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let changed = {
        let Ok(mut g) = MIP_FADES.try_lock() else { return };
        let Some(table) = g.as_mut() else {
            MIP_FADE_ACTIVE.store(false, Ordering::Release);
            return;
        };
        let changed = table.tick(frame, std::time::Instant::now());
        MIP_FADE_ACTIVE.store(!table.active.is_empty(), Ordering::Release);
        changed
    };
    for handle in changed {
        crate::texevents::notify_handle_lod_fade(handle);
    }
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handle_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
fn exchange(handle: u64, r: &Record, first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>, mut ops: Vec<Op>) {
    let urgent = hosted.is_urgent();
    ops.push(Op::Shows { handle, hosted: hosted.clone() });
    add(EXCHANGED, 1);
    {
        let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
        crate::texevents::handle_shows(handle, r.key, first, shape, hosted);
        queued.extend(ops);
        if urgent {
            mark_urgent_pending();
        }
        OPS_PENDING.store(true, Ordering::Release);
    }
    wake_encoder();
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Frames after a drop when its bytes are taken to be free space of the
/// heaps by the allocator's own count: the slots that showed the texture keep it for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
const GOING_FRAMES: u64 = 3;

/// A texture of the store.
struct Stored {
    hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept_probation`] or [`Store::kept_protected`], of `bytes`.
    users: u32,
    since: u64,
    bytes: u64,
    /// True while indexed in [`Store::kept_protected`]; false in probation or while shown.
    protected_seg: bool,
    /// With [`kept_check`]: its pieces' hashes.
    hashes: Option<Arc<Hashes>>,
    /// Title's mip slot for `LARP_KEPT_ORDER`.
    slot: Option<TitleSlot>,
}

/// Once-per-second over-budget thin-texture-heap occupancy drainer (`02-larpcity e20f8f16f`).
const THIN_SWEEP_MS: u64 = 1_000;
const THIN_WHOLE_HEAP_MILLI: u64 = 1_000;

#[derive(Default)]
struct ThinHeapSweep {
    last_sparse: crate::texheap::SparseCache,
    next_ms: u64,
    checked_tick: Option<u64>,
}

impl ThinHeapSweep {
    fn due(&mut self, card: crate::cardmem::Figures, now: impl FnOnce() -> u64) -> Option<u64> {
        if card.budget == 0 || card.used <= card.budget {
            return None;
        }
        let now = now();
        if now < self.next_ms {
            return None;
        }
        self.next_ms = now.saturating_add(THIN_SWEEP_MS);
        Some(card.used - card.budget)
    }
}

#[derive(Clone, Copy)]
struct KeptHeapPiece {
    since: u64,
    protected_seg: bool,
    heap: u64,
    bytes: u64,
}

#[derive(Default)]
struct KeptHeapGroup {
    bytes: u64,
    entries: Vec<(u64, bool)>,
}

/// Selects the least-occupied non-target heaps whose entire live occupancy is
/// covered by kept (`users == 0`) mip entries, marks each selected heap draining,
/// and invokes `evict` for its kept entries until `need` bytes of whole blocks
/// are slated to free (`02-larpcity e20f8f16f`). Returns count of rejected drains.
fn select_thin_heaps(
    blocks: impl IntoIterator<Item = crate::texheap::DrainBlock>,
    kept: impl IntoIterator<Item = KeptHeapPiece>,
    need: u64,
    mut drain: impl FnMut(crate::texheap::DrainBlock) -> bool,
    mut evict: impl FnMut(u64, bool),
) -> u64 {
    if need == 0 {
        return 0;
    }
    let mut rejected = 0u64;
    let mut groups = std::collections::HashMap::<u64, KeptHeapGroup>::new();
    for KeptHeapPiece { since, protected_seg, heap, bytes } in kept {
        let g = groups.entry(heap).or_default();
        g.bytes = g.bytes.saturating_add(bytes);
        g.entries.push((since, protected_seg));
    }
    let mut candidates: Vec<_> = blocks
        .into_iter()
        .filter(|b| b.taken > 0 && groups.get(&b.heap).is_some_and(|g| g.bytes == b.taken))
        .collect();
    candidates.sort_unstable_by_key(|b| (b.taken, b.pool, b.heap));
    let mut left = need;
    for block in candidates {
        if !drain(block) {
            rejected += 1;
            continue;
        }
        for &(since, protected_seg) in &groups[&block.heap].entries {
            evict(since, protected_seg);
        }
        left = left.saturating_sub(block.block_size.max(block.taken));
        if left == 0 {
            break;
        }
    }
    rejected
}

/// `true` iff `Store` holds the final strong reference to `hosted` so removing
/// it from `by_name` actually retires the texture (unlike `rel_over`, where
/// `r.shown` and `texevents::REGISTRY` still hold live refs on 100% of calls).
#[inline]
fn is_sole_store_owner(hosted: &Arc<Hosted>) -> bool {
    Arc::strong_count(hosted) == 1
}

/// Tile-backed byte size for `VirtualTex`, or placed byte size for normal `Hosted` textures.
#[inline]
fn stored_hosted_bytes(hosted: &Hosted) -> Option<u64> {
    if let Some(vtex) = hosted.virtual_tex() {
        Some(vtex.held_bytes())
    } else {
        hosted.bytes()
    }
}

#[inline]
fn virtual_shell_key(path: u32, index: u32, key: &[u32; 14]) -> larp_vram::VirtualShellKey {
    let base_w = u64::from(key[4]) | (u64::from(key[5]) << 32);
    let base_h = key[6];
    let format = key[8];
    larp_vram::VirtualShellKey::new(path, index, format, base_w, base_h)
}

#[inline]
fn reclaim_virtual_shell_tiles(hosted: &Hosted) -> bool {
    if let Some(vtex) = hosted.virtual_tex() {
        if vtex.has_pending_op() {
            return false;
        }
        let clamp_lod = vtex.num_standard_mips();
        hosted.set_fade_min_lod(0.0);
        hosted.virtual_mip_out(clamp_lod, clamp_lod);
        vtex.arm_unmap_after(clamp_lod, crate::host::started().saturating_add(1));
        return true;
    }
    false
}

/// Zero-VRAM `VirtualTex` `ReservedResource` shell parked in [`Store::shells`] (`NS3-2.2`).
struct StoredShell {
    hosted: Arc<Hosted>,
    key: [u32; 14],
    since: u64,
    last_first: u32,
    tiles_reclaimed: bool,
    hashes: Option<Arc<Hashes>>,
    slot: Option<TitleSlot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VirtualReuseCheck {
    NotVirtual,
    /// Exact `min_lod` match with intact resident standard mips (`found = true`).
    ReuseExact,
    /// Coarser LOD requested with intact resident mips (`found = true`, clamp raised in-place).
    ReuseLodOut,
    /// Finer LOD requested or tiles reclaimed under pressure (`found = false`, upload delta mips).
    ReuseLodIn,
    Reject,
}

/// Pure LOD-agnostic admission gate for reusing a cached `VirtualTex` shell (`NS3-2.2`).
/// Enforces exclusive ownership (`users == 0`), valid `min_lod`, and zero in-flight staged ops.
#[allow(clippy::too_many_arguments)]
#[inline]
fn virtual_store_reuse_gate(
    is_virtual: bool,
    allow_virtual_reuse: bool,
    users: u32,
    min_lod: Option<u32>,
    wanted_first: u32,
    all_standard_held: bool,
    tiles_reclaimed: bool,
    has_pending_vop: bool,
) -> VirtualReuseCheck {
    if !is_virtual {
        return VirtualReuseCheck::NotVirtual;
    }
    if !allow_virtual_reuse || users != 0 || has_pending_vop {
        return VirtualReuseCheck::Reject;
    }
    let Some(prev_lod) = min_lod else {
        return VirtualReuseCheck::Reject;
    };
    if !tiles_reclaimed && all_standard_held {
        if prev_lod == wanted_first {
            VirtualReuseCheck::ReuseExact
        } else if prev_lod < wanted_first {
            VirtualReuseCheck::ReuseLodOut
        } else {
            VirtualReuseCheck::ReuseLodIn
        }
    } else {
        VirtualReuseCheck::ReuseLodIn
    }
}

enum StoreHit {
    Miss,
    Placed(Arc<Hosted>, Option<Arc<Hashes>>),
    /// Exact match or LOD-out reuse (`lod_agnostic = true` raises `min_lod` in-place).
    Virtual(Arc<Hosted>, Option<Arc<Hashes>>, bool),
    /// LOD-in or post-reclaim shell reuse (upload only missing delta mips).
    VirtualShellDelta {
        hosted: Arc<Hosted>,
        hashes: Option<Arc<Hashes>>,
        prev_lod: u32,
        tiles_reclaimed: bool,
    },
}

/// Keeps a `VirtualTex`'s `mips::Store` registration aligned with its live `safe_first`
/// without ever leaving a ghost `users == 0` kept alias at the old mip key.
#[allow(clippy::too_many_arguments)]
fn update_virtual_store(
    store: &mut Store,
    old_name: Option<Name>,
    target_name: Option<Name>,
    whole: bool,
    key: [u32; 14],
    hosted: &Arc<Hosted>,
    hashes: Option<Arc<Hashes>>,
    slot: Option<TitleSlot>,
) -> Option<Name> {
    match (old_name, target_name) {
        (None, Some(new)) if whole => store.enter(new, key, hosted, hashes, slot).then_some(new),
        (None, _) => None,
        (Some(old), Some(new)) if old == new && whole => {
            if let Some(s) = store.by_name.get_mut(&old)
                && Arc::ptr_eq(&s.hosted, hosted)
            {
                s.hashes = hashes;
                Some(old)
            } else {
                None
            }
        }
        (Some(old), Some(new)) if whole => {
            store.rekey_virtual(old, new, key, hosted, hashes, slot).then_some(new)
        }
        (Some(old), _) => {
            store.remove_virtual_user(old, hosted);
            None
        }
    }
}

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
struct Store {
    by_name: crate::host::FastMap<Name, Stored>,
    /// Phase 18A true two-segment SLRU: probation entries evicted first in O(1)
    /// without rotating protected entries on every `Store::release()` (eliminates
    /// 16.45M `pass_over` / 516.5M `BTreeMap::insert` blocks under `MIPS.lock()`).
    kept_probation: BTreeMap<u64, Name>,
    /// Protected SLRU segment (`LARP_KEPT_AGAIN=1`), only tapped after
    /// `kept_probation` is exhausted or when entries expire / exceed the 3/4 cap.
    kept_protected: BTreeMap<u64, Name>,
    /// Reusable scratch buffer for `keptorder::victims_into` (zero per-trim allocs).
    victims_buf: Vec<(u8, u8, u64)>,
    tick: u64,
    kept_bytes: u64,
    /// Bytes dropped that the system may count still: submissions started
    /// and the frame at the drop, the bytes.
    going: VecDeque<(u64, u64, u64)>,
    /// The frame of the last look at the card's memory ([`Store::trim`]).
    looked: Option<u64>,
    /// Monotonic `cardmem::look_count()` at the last trim (`02-larpcity #100`),
    /// closing same-frame loading-screen trim blind spots when `frame` stalls.
    card_look: u64,
    /// Hysteresis latch for high-RAM (`>= 30 GiB` RAM & `>= 13 GiB` VRAM) 10% kept-mip expansion.
    high_ram_expanded: bool,
    /// The kept-side ceiling at that look (zero without a budget).
    limit: u64,
    /// Whether the card was over its soft budget target at the last look (`52-larp-on-arc 65eebacb`).
    over_target: bool,
    /// Whether the card actually exceeded the hard DXGI budget (`used > budget`);
    /// when false, a [`KEPT_SOFT_FLOOR`] LRU shock absorber stays warm.
    over_budget: bool,
    /// Evicted entries drained outside `MIPS` lock into the off-thread COM reaper
    /// so `ID3D12Resource::Release()` / D3D12MA pool locks never stall `Host::submit`.
    evicted: Vec<Stored>,
    /// Evicted `Arc<Hosted>` handles from replaced `Record::shown` fields,
    /// drained outside `MIPS` lock into `larp-reaper`.
    evicted_hosted: Vec<Arc<Hosted>>,
    /// Budget-evicted parked `ID3D12Resource` handles from `texheap::make::evict_for_budget`,
    /// drained outside `MIPS` lock via `host::retire_release`.
    evicted_resources: Vec<ID3D12Resource>,
    /// SLRU/2Q protection for recently dropped textures that were asked for again quickly.
    again: keptagain::Guard,
    /// Once-per-second over-budget thin-texture-heap occupancy drainer (`02-larpcity e20f8f16f`).
    thin_sweep: ThinHeapSweep,
    /// Immortal zero-VRAM LRU of released `VirtualTex` `ReservedResource` shells,
    /// keyed LOD-agnostically by `(path, index, format, base_w, base_h)` and excluded
    /// from `kept_bytes` eviction under `over_budget` (`NS3-2.2`).
    shells: crate::host::FastMap<larp_vram::VirtualShellKey, StoredShell>,
    shell_order: BTreeMap<u64, larp_vram::VirtualShellKey>,
    shell_tick: u64,
    shells_with_tiles: usize,
}

impl Store {
    #[inline]
    fn kept_len(&self) -> usize {
        self.kept_probation.len() + self.kept_protected.len()
    }

    #[inline]
    fn kept_is_empty(&self) -> bool {
        self.kept_probation.is_empty() && self.kept_protected.is_empty()
    }

    #[inline]
    fn remove_kept(&mut self, since: u64, protected_seg: bool) -> Option<Name> {
        if protected_seg {
            self.kept_protected.remove(&since)
        } else {
            self.kept_probation.remove(&since)
        }
    }

    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    #[cfg(test)]
    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        match self.find_with(name, key, texinfo, |_users, _hosted| VirtualReuseCheck::NotVirtual) {
            StoreHit::Placed(h, hashes) | StoreHit::Virtual(h, hashes, _) => Some((h, hashes)),
            StoreHit::VirtualShellDelta { .. } | StoreHit::Miss => None,
        }
    }

    fn find_for_open(
        &mut self,
        name: Name,
        key: &[u32; 14],
        texinfo: usize,
        allow_virtual_reuse: bool,
        pending_vops: &[(u64, Arc<Hosted>, u32, Op)],
    ) -> StoreHit {
        self.find_for_open_with(
            name,
            key,
            texinfo,
            allow_virtual_reuse,
            |h| h.is_virtual(),
            |h| h.virtual_min_lod(),
            |h, first| h.virtual_tex().is_some_and(|vt| vt.all_standard_held(first)),
            |h| pending_vops.iter().any(|(_, ph, _, _)| Arc::ptr_eq(ph, h)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_for_open_with(
        &mut self,
        name: Name,
        key: &[u32; 14],
        texinfo: usize,
        allow_virtual_reuse: bool,
        is_virtual_fn: impl Fn(&Hosted) -> bool,
        min_lod_of: impl Fn(&Hosted) -> Option<u32>,
        all_held_at: impl Fn(&Hosted, u32) -> bool,
        has_pending_vop: impl Fn(&Arc<Hosted>) -> bool,
    ) -> StoreHit {
        let kept_total = self.kept_len();
        if let Some(s) = self.by_name.get_mut(&name) {
            if s.key != *key {
                let other = s.key;
                premise(KEPT_OTHER_DESC, || {
                    format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
                });
                add(NOT_FOUND, 1);
                return StoreHit::Miss;
            }
            if s.hosted.unmade() {
                add(NOT_FOUND, 1);
                return StoreHit::Miss;
            }
            if is_virtual_fn(&s.hosted) {
                // Active virtual handle (`users > 0`) cannot be aliased.
                if s.users > 0 || !allow_virtual_reuse {
                    add(NOT_FOUND, 1);
                    return StoreHit::Miss;
                }
            } else {
                if s.users == 0 {
                    let since = s.since;
                    let prot = s.protected_seg;
                    let bytes = s.bytes;
                    s.protected_seg = false;
                    s.users = 1;
                    let out = (s.hosted.clone(), s.hashes.clone());
                    self.remove_kept(since, prot);
                    self.kept_bytes = self.kept_bytes.saturating_sub(bytes);
                    KEPT_BYTES.store(self.kept_bytes, Relaxed);
                    KEPT_COUNT.store(self.kept_len() as u64, Relaxed);
                    if keptagain::on() {
                        self.again.found((name.path, name.index, name.first), keptagain::now_ms());
                    }
                    add(FROM_KEPT, 1);
                    return StoreHit::Placed(out.0, out.1);
                }
                add(FROM_SHOWN, 1);
                s.users += 1;
                return StoreHit::Placed(s.hosted.clone(), s.hashes.clone());
            }
        }
        if allow_virtual_reuse {
            let sk = virtual_shell_key(name.path, name.index, key);
            if let Some(sh) = self.shells.get(&sk)
                && sh.key == *key
                && !sh.hosted.unmade()
            {
                let min_lod = min_lod_of(&sh.hosted).or(Some(sh.last_first));
                let all_held = !sh.tiles_reclaimed && all_held_at(&sh.hosted, name.first);
                let has_pending = has_pending_vop(&sh.hosted);
                let gate = virtual_store_reuse_gate(
                    true,
                    true,
                    0,
                    min_lod,
                    name.first,
                    all_held,
                    sh.tiles_reclaimed,
                    has_pending,
                );
                if gate != VirtualReuseCheck::Reject {
                    let Some(sh) = self.shells.remove(&sk) else {
                        return StoreHit::Miss;
                    };
                    self.shell_order.remove(&sh.since);
                    if !sh.tiles_reclaimed {
                        self.shells_with_tiles = self.shells_with_tiles.saturating_sub(1);
                        SHELLS_WITH_TILES.store(self.shells_with_tiles as u64, Relaxed);
                    }
                    let prev_lod = min_lod.unwrap_or(sh.last_first);
                    return match gate {
                        VirtualReuseCheck::ReuseExact | VirtualReuseCheck::ReuseLodOut => {
                            let lod_agnostic = gate == VirtualReuseCheck::ReuseLodOut;
                            self.by_name.insert(
                                name,
                                Stored {
                                    hosted: sh.hosted.clone(),
                                    key: sh.key,
                                    users: 1,
                                    since: 0,
                                    bytes: 0,
                                    protected_seg: false,
                                    hashes: sh.hashes.clone(),
                                    slot: sh.slot,
                                },
                            );
                            if keptagain::on() {
                                self.again.found((name.path, name.index, name.first), keptagain::now_ms());
                            }
                            add(FROM_KEPT, 1);
                            StoreHit::Virtual(sh.hosted, sh.hashes, lod_agnostic)
                        }
                        VirtualReuseCheck::ReuseLodIn => StoreHit::VirtualShellDelta {
                            hosted: sh.hosted,
                            hashes: sh.hashes,
                            prev_lod,
                            tiles_reclaimed: sh.tiles_reclaimed,
                        },
                        VirtualReuseCheck::NotVirtual | VirtualReuseCheck::Reject => unreachable!(),
                    };
                }
            }
        }
        if keptagain::on() {
            self.again.asked((name.path, name.index, name.first), keptagain::now_ms(), keptagain::limit(kept_total));
        }
        add(NOT_FOUND, 1);
        StoreHit::Miss
    }

    #[cfg(test)]
    fn find_with<F>(&mut self, name: Name, key: &[u32; 14], texinfo: usize, check_virtual: F) -> StoreHit
    where
        F: FnOnce(u32, &Arc<Hosted>) -> VirtualReuseCheck,
    {
        let kept_total = self.kept_len();
        let Some(s) = self.by_name.get_mut(&name) else {
            if keptagain::on() {
                self.again.asked((name.path, name.index, name.first), keptagain::now_ms(), keptagain::limit(kept_total));
            }
            add(NOT_FOUND, 1);
            return StoreHit::Miss;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
            });
            add(NOT_FOUND, 1);
            return StoreHit::Miss;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            return StoreHit::Miss;
        }
        let vcheck = check_virtual(s.users, &s.hosted);
        if vcheck == VirtualReuseCheck::Reject {
            add(NOT_FOUND, 1);
            return StoreHit::Miss;
        }
        let is_virtual_hit = matches!(vcheck, VirtualReuseCheck::ReuseExact | VirtualReuseCheck::ReuseLodOut);
        if s.users == 0 {
            let since = s.since;
            let prot = s.protected_seg;
            let bytes = s.bytes;
            s.protected_seg = false;
            s.users = 1;
            let out = (s.hosted.clone(), s.hashes.clone());
            self.remove_kept(since, prot);
            self.kept_bytes = self.kept_bytes.saturating_sub(bytes);
            KEPT_BYTES.store(self.kept_bytes, Relaxed);
            KEPT_COUNT.store(self.kept_len() as u64, Relaxed);
            if keptagain::on() {
                self.again.found((name.path, name.index, name.first), keptagain::now_ms());
            }
            add(FROM_KEPT, 1);
            return if is_virtual_hit {
                StoreHit::Virtual(out.0, out.1, vcheck == VirtualReuseCheck::ReuseLodOut)
            } else {
                StoreHit::Placed(out.0, out.1)
            };
        }
        add(FROM_SHOWN, 1);
        s.users += 1;
        StoreHit::Placed(s.hosted.clone(), s.hashes.clone())
    }

    /// Removes a live virtual handle's current store key (`users == 1`) without
    /// parking a ghost `users == 0` kept alias behind it.
    fn remove_virtual_user(&mut self, name: Name, hosted: &Arc<Hosted>) {
        if self
            .by_name
            .get(&name)
            .is_some_and(|s| Arc::ptr_eq(&s.hosted, hosted))
        {
            self.by_name.remove(&name);
        }
    }

    /// Moves a live virtual handle's store entry from `old_name` to `new_name`
    /// while preserving `users == 1` (zero ghost kept alias at `old_name`).
    /// Returns `false` if `new_name` is already occupied by another live user.
    fn rekey_virtual(
        &mut self,
        old_name: Name,
        new_name: Name,
        key: [u32; 14],
        hosted: &Arc<Hosted>,
        hashes: Option<Arc<Hashes>>,
        slot: Option<TitleSlot>,
    ) -> bool {
        self.remove_virtual_user(old_name, hosted);
        self.enter(new_name, key, hosted, hashes, slot)
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    fn enter(
        &mut self,
        name: Name,
        key: [u32; 14],
        hosted: &Arc<Hosted>,
        hashes: Option<Arc<Hashes>>,
        slot: Option<TitleSlot>,
    ) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            let since = s.since;
            let prot = s.protected_seg;
            let bytes = s.bytes;
            self.remove_kept(since, prot);
            self.kept_bytes = self.kept_bytes.saturating_sub(bytes);
            KEPT_BYTES.store(self.kept_bytes, Relaxed);
            KEPT_COUNT.store(self.kept_len() as u64, Relaxed);
            add(SUPERSEDED, 1);
        }
        if let Some(old) = self.by_name.insert(
            name,
            Stored { hosted: hosted.clone(), key, users: 1, since: 0, bytes: 0, protected_seg: false, hashes, slot },
        ) {
            notify_pooled_release(&old.hosted);
            self.evicted.push(old);
        }
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        self.release_with_bytes(name, hosted, stored_hosted_bytes(hosted));
    }

    fn release_with_bytes(&mut self, name: Name, hosted: &Arc<Hosted>, bytes: Option<u64>) {
        self.release_with_bytes_mode(
            name,
            hosted,
            bytes,
            hosted.is_virtual(),
            reclaim_virtual_shell_tiles,
        );
    }

    fn park_virtual_shell(&mut self, name: Name, old: Stored, reclaim: impl FnOnce(&Hosted) -> bool) {
        let sk = virtual_shell_key(name.path, name.index, &old.key);
        if let Some(prev) = self.shells.remove(&sk) {
            self.shell_order.remove(&prev.since);
            if !prev.tiles_reclaimed {
                self.shells_with_tiles = self.shells_with_tiles.saturating_sub(1);
            }
            self.evicted.push(Stored {
                hosted: prev.hosted,
                key: prev.key,
                users: 0,
                since: prev.since,
                bytes: 0,
                protected_seg: false,
                hashes: prev.hashes,
                slot: prev.slot,
            });
        }
        let pressure = self.limit == 0 || self.over_budget;
        let reclaimed = pressure && reclaim(&old.hosted);
        self.shell_tick += 1;
        let since = self.shell_tick;
        self.shell_order.insert(since, sk);
        self.shells.insert(
            sk,
            StoredShell {
                hosted: old.hosted,
                key: old.key,
                since,
                last_first: name.first,
                tiles_reclaimed: reclaimed,
                hashes: old.hashes,
                slot: old.slot,
            },
        );
        if !reclaimed {
            self.shells_with_tiles += 1;
        }
        while self.shell_order.len() > larp_vram::VIRTUAL_SHELL_LRU_CAP {
            let Some((_, oldest_sk)) = self.shell_order.pop_first() else { break };
            if let Some(ev) = self.shells.remove(&oldest_sk) {
                if !ev.tiles_reclaimed {
                    self.shells_with_tiles = self.shells_with_tiles.saturating_sub(1);
                }
                self.evicted.push(Stored {
                    hosted: ev.hosted,
                    key: ev.key,
                    users: 0,
                    since: ev.since,
                    bytes: 0,
                    protected_seg: false,
                    hashes: ev.hashes,
                    slot: ev.slot,
                });
            }
        }
        SHELLS_WITH_TILES.store(self.shells_with_tiles as u64, Relaxed);
    }

    fn reclaim_all_shell_tiles_with(&mut self, mut reclaim: impl FnMut(&Hosted) -> bool) {
        if self.shells_with_tiles == 0 {
            return;
        }
        for sh in self.shells.values_mut() {
            if !sh.tiles_reclaimed && reclaim(&sh.hosted) {
                sh.tiles_reclaimed = true;
                self.shells_with_tiles = self.shells_with_tiles.saturating_sub(1);
            }
        }
        SHELLS_WITH_TILES.store(self.shells_with_tiles as u64, Relaxed);
    }

    fn release_with_bytes_mode(
        &mut self,
        name: Name,
        hosted: &Arc<Hosted>,
        bytes: Option<u64>,
        is_virtual: bool,
        reclaim: impl FnOnce(&Hosted) -> bool,
    ) {
        let Some(s) = self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.hosted, hosted)) else { return };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        if is_virtual {
            if let Some(old) = self.by_name.remove(&name) {
                self.park_virtual_shell(name, old, reclaim);
                self.trim();
            }
            return;
        }
        let Some(bytes) = bytes else {
            if let Some(old) = self.by_name.remove(&name) {
                notify_pooled_release(&old.hosted);
                self.evicted.push(old);
            }
            return;
        };
        let frame = crate::frame::current();
        if self.looked == Some(frame) && (self.limit == 0 || self.over_budget) {
            if let Some(old) = self.by_name.remove(&name) {
                notify_pooled_release(&old.hosted);
                if is_sole_store_owner(&old.hosted) {
                    self.going.push_back((crate::host::started(), frame, bytes));
                }
                self.evicted.push(old);
                add(DROPPED, 1);
                add(DROPPED_BYTES, bytes);
            }
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        let prot = keptagain::on()
            && self.again.is_protected_live((name.path, name.index, name.first), keptagain::now_ms);
        (s.since, s.bytes, s.protected_seg) = (tick, bytes, prot);
        if prot {
            self.kept_protected.insert(tick, name);
        } else {
            self.kept_probation.insert(tick, name);
        }
        self.kept_bytes += bytes;
        KEPT_BYTES.store(self.kept_bytes, Relaxed);
        KEPT_COUNT.store(self.kept_len() as u64, Relaxed);
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, nothing
    /// is kept. The card is queried once a frame. The ceiling is enforced
    /// at every keep because a frame can release tens of textures.
    fn trim(&mut self) {
        if self.kept_is_empty() && self.shells_with_tiles == 0 {
            return;
        }
        let frame = crate::frame::current();
        let look_now = crate::cardmem::look_count();
        if self.looked == Some(frame) && self.card_look == look_now {
            self.trim_to_limit(frame);
            return;
        }
        self.looked = Some(frame);
        self.card_look = look_now;
        LAST_TRIM_FRAME.store(frame, Relaxed);
        let finished = crate::host::finished();
        self.going.retain(|&(started, at, _)| finished < started || frame < at + GOING_FRAMES);
        let Some(f) = crate::cardmem::cached_figures().filter(|f| f.budget != 0) else {
            premise(KEPT_NO_BUDGET, || "the system reports no budget for the card's memory: nothing is kept".into());
            self.limit = 0;
            self.over_target = false;
            self.over_budget = false;
            self.trim_to_limit(frame);
            return;
        };
        let settling = crate::cardmem::settling();
        let total_ram = crate::host::total_physical_ram().unwrap_or(0);
        let avail_ram = crate::host::available_physical_ram().unwrap_or(0);
        let commit_room = crate::commit_pressure::last_headroom_bytes();
        self.high_ram_expanded = high_ram_unlock_step(
            self.high_ram_expanded,
            f.target(),
            total_ram,
            avail_ram,
            commit_room,
        );
        let raw_limit = kept_limit_with_ram(f.target(), f.used, settling, kept_cap(), self.high_ram_expanded);
        self.limit = apply_commit_pressure_limit(raw_limit, crate::commit_pressure::current());
        self.over_budget = f.over_budget();
        self.trim_to_limit(frame);
        let going: u64 = self.going.iter().map(|g| g.2).sum();
        let room_asked = crate::cardmem::take_room_asked();
        let movedoff_extra = crate::movedoff::extra_free_bytes();
        // W23C-3 (ref `42-yotikz 0eab4e1`): on < 10 GiB cards, cap small target
        // overshoots to `f.reserve()` via `free_wanted()`; fold steady-state
        // `movedoff::extra_free_bytes()` (`0..=1 GiB`, NOT capped at 512 MiB).
        let asked = trim_asked_for(f, room_asked, movedoff_extra);
        self.over_target = asked > 0;
        if asked == 0 {
            return;
        }
        // Over hard DXGI budget (`02-larpcity e20f8f16f`): first try to empty
        // whole kept-only thin texture heaps before generic LRU drops so freed
        // bytes consolidate into whole releasable blocks.
        if f.over_budget() {
            let _ = self.drain_thin_heaps(frame, f);
        }
        // Retain a small 24 MiB LRU shock absorber while between soft `target()`
        // and hard `budget` (`52-larp-on-arc 65eebacb`) to prevent 8 GB eviction
        // storms; drops to `0` once `over_budget` or `self.limit == 0`.
        let floor = kept_soft_floor(self.limit, self.over_budget);
        // `LARP_KEPT_OVER_DROP` (`03-gimzzy 70206f3`): when VRAM exceeds target,
        // proactively drop up to 64 MiB/frame of kept mips above `floor`.
        const OVER_STEP: u64 = 64 << 20;
        let over = f.used.saturating_sub(f.target());
        if over > 0 && kept_over_drop_on() && self.kept_bytes > floor {
            let step = over.min(OVER_STEP).min(self.kept_bytes - floor);
            self.drop_for(step, frame, crate::cardmem::KeptDrop::Target);
        }
        // Prefer `texheap::sweep_bytes()` (credits D3D12MA pending returns under
        // the pool lock so pieces awaiting GPU retirement are not double-charged).
        let Some([heaps, taken]) = crate::texheap::sweep_bytes().or_else(crate::texheap::bytes) else { return };
        let mut free = heaps.saturating_sub(taken) + going;
        // `LARP_TEX_MAKE=recycle`: evict parked recyclable textures above the tiny
        // `<= 128 KiB` floor in one batch before dropping kept textures; COM retirement
        // happens after `MIPS.lock()` drops. True OOM reclaim drains to `0`.
        if free < asked {
            let (freed, resources) = crate::texheap::make::evict_for_budget_above_floor(
                asked - free,
                crate::texheap::make::tiny_floor_bytes(),
            );
            if freed > 0 {
                self.going.push_back((crate::host::started(), frame, freed));
                free += freed;
                self.evicted_resources.extend(resources);
            }
        }
        if free < asked && self.kept_bytes > floor {
            let need = (asked - free).min(self.kept_bytes - floor);
            self.drop_for(need, frame, crate::cardmem::KeptDrop::Target);
        }
    }

    /// Drops kept-only thin texture heaps once per second while over budget
    /// (`02-larpcity e20f8f16f`). Evicted entries are pushed into `self.evicted`
    /// so COM release and retirement run strictly after unlocking `MIPS`.
    fn drain_thin_heaps(&mut self, frame: u64, card: crate::cardmem::Figures) -> u64 {
        if self.kept_is_empty() {
            return 0;
        }
        let Some(over) = self.thin_sweep.due(card, crate::host::now_ms) else {
            return 0;
        };
        let Some((draining, changed)) = self.thin_sweep.last_sparse.refresh(THIN_WHOLE_HEAP_MILLI) else {
            return 0;
        };
        let need = over.saturating_sub(draining);
        if need == 0 {
            self.thin_sweep.checked_tick = None;
            return 0;
        }
        if !changed && self.thin_sweep.checked_tick == Some(self.tick) {
            return 0;
        }
        self.thin_sweep.checked_tick = Some(self.tick);
        let kept = self
            .kept_probation
            .iter()
            .map(|(&since, name)| (since, false, name))
            .chain(self.kept_protected.iter().map(|(&since, name)| (since, true, name)))
            .filter_map(|(since, protected_seg, name)| {
                let entry = self.by_name.get(name)?;
                let heap = entry.hosted.heap();
                (heap != 0 && entry.users == 0).then_some(KeptHeapPiece {
                    since,
                    protected_seg,
                    heap,
                    bytes: entry.bytes,
                })
            });
        let mut selected = Vec::new();
        let _rejected = select_thin_heaps(
            self.thin_sweep.last_sparse.blocks(),
            kept,
            need,
            crate::texheap::drain_block,
            |since, protected_seg| selected.push((since, protected_seg)),
        );
        let protect = keptagain::on();
        let now = if protect { keptagain::now_ms() } else { 0 };
        selected
            .into_iter()
            .filter_map(|(since, protected_seg)| {
                self.drop_at_seg(since, protected_seg, frame, protect, now, crate::cardmem::KeptDrop::Target)
            })
            .sum()
    }

    fn trim_to_limit(&mut self, frame: u64) {
        if self.limit == 0 || self.over_budget {
            // Immortal shell LRU (`NS3-2.2`): under `over_budget`, reclaim only
            // physical `64 KiB` tiles and raise `ResourceMinLODClamp` — never destroy shells.
            self.reclaim_all_shell_tiles_with(reclaim_virtual_shell_tiles);
        }
        if self.limit == 0 {
            while self.drop_oldest(frame, crate::cardmem::KeptDrop::Ceiling).is_some() {}
        } else if self.kept_bytes > self.limit {
            self.drop_for(self.kept_bytes - self.limit, frame, crate::cardmem::KeptDrop::Ceiling);
        }
    }

    /// Demotes at most `MAX_DEMOTE` oldest entries from `kept_protected` back into
    /// `kept_probation` when the protected segment exceeds its 3/4 cap or contains
    /// TTL-expired entries. Preserves original `since` so eviction order stays oldest-first.
    fn demote_protected_bounded(&mut self, now: u64) {
        const MAX_DEMOTE: usize = 32;
        if self.kept_protected.is_empty() {
            return;
        }
        let cap = keptagain::limit(self.kept_len());
        let check_expiry = self.again.has_expired(now);
        if self.kept_protected.len() <= cap && !check_expiry {
            return;
        }
        for _ in 0..MAX_DEMOTE {
            let over_cap = self.kept_protected.len() > cap;
            let Some((&_since, &name)) = self.kept_protected.first_key_value() else { break };
            let still_live = !over_cap
                && self.again.is_protected_live((name.path, name.index, name.first), || now);
            if still_live {
                break;
            }
            let Some((since, name)) = self.kept_protected.pop_first() else { break };
            if let Some(s) = self.by_name.get_mut(&name) {
                s.protected_seg = false;
            }
            self.kept_probation.insert(since, name);
        }
    }

    /// Drops kept textures until `need` bytes are freed: evicts from `kept_probation`
    /// first (in `LARP_KEPT_ORDER` priority order, falling back to FIFO) and only
    /// taps `kept_protected` once probation is empty — zero O(N²) `pass_over` churn.
    fn drop_for(&mut self, need: u64, frame: u64, why: crate::cardmem::KeptDrop) -> u64 {
        let mut freed = 0u64;
        let protect = keptagain::on();
        let now = if protect { keptagain::now_ms() } else { 0 };
        if protect {
            self.demote_protected_bounded(now);
        }
        let order_base = keptorder::use_base();

        // Segment 1: Probation (unprotected) entries first.
        if !self.kept_probation.is_empty() {
            if let Some(base) = order_base {
                let mut order = std::mem::take(&mut self.victims_buf);
                let by_name = &self.by_name;
                keptorder::victims_into(
                    base,
                    self.kept_probation.iter().filter_map(|(&since, name)| {
                        by_name.get(name).map(|s| (since, s.bytes, s.slot, name.first))
                    }),
                    need,
                    &mut order,
                );
                for &(_, _, since) in &order {
                    if freed >= need {
                        break;
                    }
                    if let Some(bytes) = self.drop_at_seg(since, false, frame, protect, now, why) {
                        freed += bytes;
                    }
                }
                self.victims_buf = order;
            }
            while freed < need {
                let Some((_, name)) = self.kept_probation.pop_first() else { break };
                let Some(bytes) = self.drop_removed(name, frame, protect, now, why) else { break };
                freed += bytes;
            }
        }

        // Segment 2: Protected entries only if probation could not satisfy `need`.
        if freed < need && !self.kept_protected.is_empty() {
            let rem = need - freed;
            if let Some(base) = order_base {
                let mut order = std::mem::take(&mut self.victims_buf);
                let by_name = &self.by_name;
                keptorder::victims_into(
                    base,
                    self.kept_protected.iter().filter_map(|(&since, name)| {
                        by_name.get(name).map(|s| (since, s.bytes, s.slot, name.first))
                    }),
                    rem,
                    &mut order,
                );
                for &(_, _, since) in &order {
                    if freed >= need {
                        break;
                    }
                    if let Some(bytes) = self.drop_at_seg(since, true, frame, protect, now, why) {
                        freed += bytes;
                    }
                }
                self.victims_buf = order;
            }
            while freed < need {
                let Some((_, name)) = self.kept_protected.pop_first() else { break };
                let Some(bytes) = self.drop_removed(name, frame, protect, now, why) else { break };
                freed += bytes;
            }
        }
        freed
    }

    fn drop_at_seg(
        &mut self,
        since: u64,
        protected_seg: bool,
        frame: u64,
        record_again: bool,
        now: u64,
        why: crate::cardmem::KeptDrop,
    ) -> Option<u64> {
        let name = self.remove_kept(since, protected_seg)?;
        self.drop_removed(name, frame, record_again, now, why)
    }

    fn drop_removed(
        &mut self,
        name: Name,
        frame: u64,
        record_again: bool,
        now: u64,
        why: crate::cardmem::KeptDrop,
    ) -> Option<u64> {
        KEPT_COUNT.store(self.kept_len() as u64, Relaxed);
        let s = self.by_name.remove(&name)?;
        notify_pooled_release(&s.hosted);
        let bytes = s.bytes;
        self.kept_bytes = self.kept_bytes.saturating_sub(bytes);
        KEPT_BYTES.store(self.kept_bytes, Relaxed);
        if record_again {
            self.again.dropped((name.path, name.index, name.first), now);
        }
        if is_sole_store_owner(&s.hosted) {
            self.going.push_back((crate::host::started(), frame, bytes));
        }
        self.evicted.push(s);
        add(DROPPED, 1);
        add(DROPPED_BYTES, bytes);
        crate::cardmem::kept_dropped(why, bytes);
        Some(bytes)
    }

    /// Drops kept textures matching `which` across both SLRU segments (`#5691` compaction).
    fn drop_where(&mut self, frame: u64, which: impl Fn(&Stored) -> bool) -> u64 {
        let protect = keptagain::on();
        let now = if protect { keptagain::now_ms() } else { 0 };
        let mut picked: Vec<(u64, bool)> = Vec::new();
        for (&since, name) in &self.kept_probation {
            if self.by_name.get(name).is_some_and(&which) {
                picked.push((since, false));
            }
        }
        for (&since, name) in &self.kept_protected {
            if self.by_name.get(name).is_some_and(&which) {
                picked.push((since, true));
            }
        }
        let mut dropped = 0u64;
        for (since, protected_seg) in picked {
            if self
                .drop_at_seg(since, protected_seg, frame, protect, now, crate::cardmem::KeptDrop::Target)
                .is_some()
            {
                dropped += 1;
            }
        }
        dropped
    }

    /// The least recently kept texture leaves the store (counted): its
    /// bytes, none with nothing kept. Drains probation before protected.
    fn drop_oldest(&mut self, frame: u64, why: crate::cardmem::KeptDrop) -> Option<u64> {
        let (_, name) = self.kept_probation.pop_first().or_else(|| self.kept_protected.pop_first())?;
        let protect = keptagain::on();
        let now = if protect { keptagain::now_ms() } else { 0 };
        self.drop_removed(name, frame, protect, now, why)
    }
}

/// Small LRU shock absorber retained while VRAM is between soft `target()` and
/// hard `budget` (`52-larp-on-arc 65eebacb`) so panning/mip cycling on 8 GB GPUs
/// does not trigger destroy+reupload eviction storms. Drops to `0` past `budget`.
const KEPT_SOFT_FLOOR: u64 = 24 << 20;

#[inline]
fn kept_soft_floor(limit: u64, over_budget: bool) -> u64 {
    if over_budget { 0 } else { limit.min(KEPT_SOFT_FLOOR) }
}

/// Headroom-adaptive kept-mip ceiling (`LARP_KEPT_MIPS_MB` / `LARP_KEPT_MAX_MB` /
/// F10 Texture Cache Cap takes precedence).
///
/// When unset:
/// - Tight / 1440p VRAM (`headroom <= 2 GiB` on 10–12 GB GPUs, `<= 512 MiB` on <9 GB GPUs,
///   or `<= 1 GiB` on >=16 GB GPUs, or post-burst `settling`): holds the conservative VRAM-tiered floor
///   (`192..320 MiB` on 10–12 GB, `128..512 MiB` on <9 GB, `target / 24` up to `1 GiB`
///   on >=16 GB) so light 1440p scenes never mint extra fragmented 32 MiB D3D12MA blocks
///   that remain pinned when later dense scenes push VRAM toward the WDDM cliff.
/// - Deep headroom (`headroom > 2 GiB` on 12 GB GPUs, e.g. UltraHighFPS / MaxFPS ~5.5–6.5 GB
///   used vs 10.2 GB target): expands smoothly above the floor up to `640 MiB` on 12 GB GPUs
///   (`1 GiB` on >=16 GB, `512 MiB` on <9 GB), eliminating tens of thousands of kept-mip
///   evictions & `create_tex` re-uploads without bloating peak 1440p VRAM.
/// Hysteresis state machine for unlocking up to `10%` of target VRAM (capped at `2048 MiB`)
/// on `>= 13 GiB` target VRAM & `>= 30 GiB` total RAM (`02-larpcity #100`), with 8/6 GiB
/// available RAM and 512/256 MiB commit headroom hysteresis. Never expands 8-12 GB GPUs!
fn high_ram_unlock_step(
    was: bool,
    target_vram: u64,
    total_ram: u64,
    avail_ram: u64,
    commit_room: Option<u64>,
) -> bool {
    const HIGH_VRAM_TARGET: u64 = 13 << 30;
    const HIGH_TOTAL_RAM: u64 = 30 << 30;
    const ENTER_AVAIL_RAM: u64 = 8 << 30;
    const LEAVE_AVAIL_RAM: u64 = 6 << 30;
    const ENTER_COMMIT: u64 = 512 << 20;
    const LEAVE_COMMIT: u64 = 256 << 20;
    if target_vram < HIGH_VRAM_TARGET || total_ram < HIGH_TOTAL_RAM {
        return false;
    }
    if was {
        avail_ram >= LEAVE_AVAIL_RAM && commit_room.is_none_or(|c| c >= LEAVE_COMMIT)
    } else {
        avail_ram >= ENTER_AVAIL_RAM && commit_room.is_none_or(|c| c >= ENTER_COMMIT)
    }
}

/// Applies Windows commit-pressure level (`02-larpcity #123`) to the kept-mip ceiling:
/// `Normal` unchanged, `Tight` halved, `Critical` zeroed.
#[inline]
fn apply_commit_pressure_limit(limit: u64, pressure: crate::commit_pressure::CommitPressure) -> u64 {
    match pressure {
        crate::commit_pressure::CommitPressure::Normal => limit,
        crate::commit_pressure::CommitPressure::Tight => {
            if limit == u64::MAX { 512 << 20 } else { limit / 2 }
        }
        crate::commit_pressure::CommitPressure::Critical => 0,
    }
}

/// Immediately enforces a raised Windows commit-pressure level from the progress thread
/// (`02-larpcity #123`), taking `MIPS` lock briefly and retiring evicted textures outside it.
pub(crate) fn trim_kept(level: crate::commit_pressure::CommitPressure) {
    if KEPT_COUNT.load(Relaxed) == 0 && SHELLS_WITH_TILES.load(Relaxed) == 0 {
        return;
    }
    let (evicted, evicted_resources) = {
        let mut g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_mut() else { return };
        let frame = crate::frame::current();
        m.store.limit = apply_commit_pressure_limit(m.store.limit, level);
        m.store.trim_to_limit(frame);
        (std::mem::take(&mut m.store.evicted), std::mem::take(&mut m.store.evicted_resources))
    };
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
}

/// Non-blocking / deadlock-safe variant of [`trim_kept`] used by proactive
/// `cardmem::trim` and synchronous `E_OUTOFMEMORY` emergency reclaim so callers
/// that may already hold `MIPS` or contend on it never block or deadlock.
pub(crate) fn trim_kept_try(level: crate::commit_pressure::CommitPressure) {
    if KEPT_COUNT.load(Relaxed) == 0 && SHELLS_WITH_TILES.load(Relaxed) == 0 {
        return;
    }
    let (evicted, evicted_resources) = {
        let Ok(mut g) = MIPS.try_lock() else { return };
        let Some(m) = g.as_mut() else { return };
        let frame = crate::frame::current();
        m.store.limit = apply_commit_pressure_limit(m.store.limit, level);
        m.store.trim_to_limit(frame);
        (std::mem::take(&mut m.store.evicted), std::mem::take(&mut m.store.evicted_resources))
    };
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
}

#[cfg(test)]
fn kept_limit(target: u64, used: u64, settling: bool, cap: Option<u64>) -> u64 {
    kept_limit_with_ram(target, used, settling, cap, false)
}

fn kept_limit_with_ram(
    target: u64,
    used: u64,
    settling: bool,
    cap: Option<u64>,
    high_ram_expanded: bool,
) -> u64 {
    const MID_VRAM_TARGET: u64 = 9 << 30;
    const HIGH_VRAM_TARGET: u64 = 13 << 30;
    cap.unwrap_or_else(|| {
        let base = if target >= HIGH_VRAM_TARGET {
            if high_ram_expanded && !settling {
                (target / 10).clamp(128 << 20, 2048 << 20)
            } else {
                (target / 24).clamp(128 << 20, 1 << 30)
            }
        } else if target >= MID_VRAM_TARGET {
            (target / 32).clamp(192 << 20, 320 << 20)
        } else {
            (target / 24).clamp(128 << 20, 512 << 20)
        };
        let min_headroom = if target >= MID_VRAM_TARGET && target < HIGH_VRAM_TARGET {
            2 << 30
        } else if target < MID_VRAM_TARGET {
            512 << 20
        } else {
            1 << 30
        };
        let headroom = target.saturating_sub(used);
        if settling || headroom <= min_headroom {
            return base;
        }
        let max_expanded = if target >= HIGH_VRAM_TARGET {
            if high_ram_expanded { 2048 << 20 } else { 1 << 30 }
        } else if target >= MID_VRAM_TARGET {
            640 << 20
        } else {
            512 << 20
        };
        let surplus = headroom - min_headroom;
        let expanded = base.saturating_add(surplus / 3).min(max_expanded);
        base.max(expanded)
    })
}

const CAP_AUTO: u64 = u64::MAX - 1;
const CAP_UNLIMITED: u64 = u64::MAX;
static ASKED_KEPT_CAP: AtomicU64 = AtomicU64::new(CAP_AUTO);

/// Live F10 Texture Cache Cap override: `None` = auto, `Some(u64::MAX)` = no cap,
/// `Some(mb)` = explicit MiB limit. Explicit env var still takes precedence.
pub fn set_kept_mips_cap(mb: Option<u64>) {
    let encoded = match mb {
        None => CAP_AUTO,
        Some(u64::MAX) => CAP_UNLIMITED,
        Some(v) => v.min(1 << 20) << 20,
    };
    ASKED_KEPT_CAP.store(encoded, Relaxed);
}

/// Effective auto kept-mip cap for UMA & small discrete GPUs (`38-neon-tequila a7a6b1f/1fcbf04`).
fn effective_kept_cap_for(is_uma: bool, uma_auto: bool, dedicated: u64, os_total: u64) -> Option<u64> {
    if is_uma {
        let total_uma = dedicated.saturating_add(os_total);
        if dedicated >= (14 << 30) {
            Some(2048 << 20)
        } else if uma_auto && total_uma >= (28 << 30) {
            Some(1536 << 20)
        } else if total_uma > 0 && total_uma < (14 << 30) {
            Some(128 << 20)
        } else if total_uma > 0 && total_uma < (20 << 30) {
            Some(256 << 20)
        } else {
            Some(512 << 20)
        }
    } else if dedicated > 0 && dedicated < (5 << 30) {
        Some(128 << 20)
    } else if dedicated > 0 && dedicated < (7 << 30) {
        Some(256 << 20)
    } else {
        None
    }
}

/// `LARP_KEPT_MIPS_MB=<n>` (or alias `LARP_KEPT_MAX_MB`), or live F10 override.
fn kept_cap() -> Option<u64> {
    static ENV_CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let env_cap = *ENV_CAP.get_or_init(|| {
        let raw = std::env::var("LARP_KEPT_MIPS_MB")
            .ok()
            .or_else(|| std::env::var("LARP_KEPT_MAX_MB").ok());
        let cap = parse_kept_cap(raw.as_deref());
        if let Some(bytes) = cap {
            if bytes == u64::MAX {
                tracing::info!("kept mip levels: no cap (LARP_KEPT_MIPS_MB)");
            } else {
                tracing::info!(mb = bytes >> 20, "kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB)");
            }
        }
        cap
    });
    if env_cap.is_some() {
        return env_cap;
    }
    match ASKED_KEPT_CAP.load(Relaxed) {
        CAP_AUTO => {
            let is_uma = crate::host::uma_opt() || crate::host::is_uma_if_ready();
            let dedicated = crate::host::host().map_or(0, |h| h.adapter_memory());
            let os_total = crate::host::total_physical_ram().unwrap_or(0);
            effective_kept_cap_for(is_uma, crate::cardmem::uma_mode(), dedicated, os_total)
        }
        CAP_UNLIMITED => Some(u64::MAX),
        bytes => Some(bytes),
    }
}

fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let s = value?.trim();
    if s.eq_ignore_ascii_case("none")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no cap")
        || s.eq_ignore_ascii_case("unlimited")
    {
        return Some(u64::MAX);
    }
    let mb: u64 = s.parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

#[cfg(test)]
mod kept_cap_tests {
    use super::{kept_limit, parse_kept_cap};

    #[test]
    fn the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits() {
        // Tight VRAM (used near target): holds conservative VRAM-tiered floor.
        assert_eq!(kept_limit(0, 0, false, None), 128 << 20);
        assert_eq!(kept_limit(7680 << 20, 7400 << 20, false, None), 320 << 20);
        assert_eq!(kept_limit(10 << 30, (10 << 30) - (256 << 20), false, None), 320 << 20);
        assert_eq!(kept_limit(13 << 30, (13 << 30) - (256 << 20), false, None), (13u64 << 30) / 24);
        assert_eq!(kept_limit(24 << 30, (24 << 30) - (256 << 20), false, None), 1 << 30);
        // Tight / 1440p VRAM on 12 GB card (used = 8.5 GiB -> headroom 1.5 GiB <= 2 GiB): holds 320 MiB floor.
        assert_eq!(kept_limit(10 << 30, (8 << 30) + (512 << 20), false, None), 320 << 20);
        // Deep headroom on 12 GB card (UltraHighFPS ~5 GiB / 10 GiB -> surplus 3 GiB): caps at 640 MiB.
        assert_eq!(kept_limit(10 << 30, 5 << 30, false, None), 640 << 20);
        // Post-burst settling holds the tight floor even with headroom.
        assert_eq!(kept_limit(10 << 30, 5 << 30, true, None), 320 << 20);
        // 8 GB GPU (`target = 6.4 GiB`, `headroom = 700 MiB`, `!settling`): expands above `base`
        // (`target / 24`) instead of collapsing to the tight floor, while `settling` and
        // `headroom = 400 MiB` (`<= 512 MiB`) still fall back to `base`.
        let t8 = 6554u64 << 20;
        let base8 = t8 / 24;
        let expanded8 = kept_limit(t8, t8 - (700 << 20), false, None);
        assert_eq!(expanded8, base8 + ((188 << 20) / 3));
        assert!(expanded8 > base8 && expanded8 <= (512 << 20));
        assert_eq!(kept_limit(t8, t8 - (700 << 20), true, None), base8);
        assert_eq!(kept_limit(t8, t8 - (400 << 20), false, None), base8);
        // Explicit user/F10 cap overrides everything.
        assert_eq!(kept_limit(13 << 30, 0, false, Some(u64::MAX)), u64::MAX);
        assert_eq!(kept_limit(7680 << 20, 0, false, Some(0)), 0);
        assert_eq!(kept_limit(7680 << 20, 0, false, Some(1024 << 20)), 1024 << 20);

        // W9A-10 (`#100`): >= 13 GiB VRAM & >= 30 GiB RAM unlocks up to 10% (cap 2048 MiB)
        // with 8/6 GiB RAM & 512/256 MiB commit hysteresis, while preserving 8-12 GB floor!
        use super::{apply_commit_pressure_limit, high_ram_unlock_step, kept_limit_with_ram};
        use crate::commit_pressure::CommitPressure;
        assert!(high_ram_unlock_step(false, 14 << 30, 32 << 30, 10 << 30, Some(1 << 30)));
        assert!(!high_ram_unlock_step(false, 12 << 30, 32 << 30, 10 << 30, Some(1 << 30)));
        assert!(!high_ram_unlock_step(false, 14 << 30, 16 << 30, 10 << 30, Some(1 << 30)));
        assert!(high_ram_unlock_step(true, 14 << 30, 32 << 30, 7 << 30, Some(300 << 20)));
        assert!(!high_ram_unlock_step(true, 14 << 30, 32 << 30, 5 << 30, Some(300 << 20)));
        assert_eq!(kept_limit_with_ram(24 << 30, 12 << 30, false, None, true), 2048 << 20);
        assert_eq!(kept_limit_with_ram(10 << 30, (8 << 30) + (512 << 20), false, None, true), 320 << 20);
        assert_eq!(apply_commit_pressure_limit(640 << 20, CommitPressure::Normal), 640 << 20);
        assert_eq!(apply_commit_pressure_limit(640 << 20, CommitPressure::Tight), 320 << 20);
        assert_eq!(apply_commit_pressure_limit(640 << 20, CommitPressure::Critical), 0);
    }

    #[test]
    fn the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap() {
        assert_eq!(parse_kept_cap(None), None);
        assert_eq!(parse_kept_cap(Some("")), None);
        assert_eq!(parse_kept_cap(Some("lots")), None);
        assert_eq!(parse_kept_cap(Some("-1")), None);
        assert_eq!(parse_kept_cap(Some(" 512 ")), Some(512 << 20));
        assert_eq!(parse_kept_cap(Some("0")), Some(0));
        assert_eq!(parse_kept_cap(Some("unlimited")), Some(u64::MAX));
        // Never overflows.
        assert_eq!(parse_kept_cap(Some("18446744073709551615")), Some(1 << 40));
    }

    #[test]
    fn two_segment_slru_evicts_probation_before_protected_and_drains_cleanly() {
        use super::{Name, Store, Stored};
        use crate::texevents::Hosted;

        let mut store = Store::default();
        let make_name = |i: u32| Name { path: 0x100 + i, index: i, first: 0 };
        let insert_kept = |store: &mut Store, name: Name, bytes: u64, prot: bool| {
            store.tick += 1;
            let tick = store.tick;
            store.by_name.insert(
                name,
                Stored {
                    hosted: Hosted::dummy_for_test(),
                    key: [0; 14],
                    users: 0,
                    since: tick,
                    bytes,
                    protected_seg: prot,
                    hashes: None,
                    slot: None,
                },
            );
            if prot {
                store.kept_protected.insert(tick, name);
            } else {
                store.kept_probation.insert(tick, name);
            }
            store.kept_bytes += bytes;
        };

        // Insert oldest entries into protected, newer entries into probation.
        let p0 = make_name(0);
        let p1 = make_name(1);
        let u0 = make_name(2);
        let u1 = make_name(3);
        insert_kept(&mut store, p0, 1024, true);
        insert_kept(&mut store, p1, 1024, true);
        insert_kept(&mut store, u0, 1024, false);
        insert_kept(&mut store, u1, 1024, false);
        // Protect p0 and p1 in guard so bounded demote sees them as live.
        let now = super::keptagain::now_ms();
        store.again.dropped((p0.path, p0.index, p0.first), now);
        store.again.asked((p0.path, p0.index, p0.first), now, 10);
        store.again.dropped((p1.path, p1.index, p1.first), now);
        store.again.asked((p1.path, p1.index, p1.first), now, 10);

        // Request 1024 bytes: MUST evict probation u0 without touching protected p0/p1.
        let freed = store.drop_for(1024, 1, crate::cardmem::KeptDrop::Target);
        assert_eq!(freed, 1024);
        assert!(!store.by_name.contains_key(&u0));
        assert!(store.by_name.contains_key(&p0));
        assert!(store.by_name.contains_key(&p1));
        assert_eq!(store.kept_probation.len(), 1);
        assert_eq!(store.kept_protected.len(), 2);

        // Request 2048 bytes: drains remaining probation u1, then falls back to oldest protected p0.
        let freed2 = store.drop_for(2048, 2, crate::cardmem::KeptDrop::Ceiling);
        assert_eq!(freed2, 2048);
        assert!(!store.by_name.contains_key(&u1));
        assert!(!store.by_name.contains_key(&p0));
        assert!(store.by_name.contains_key(&p1));
        assert_eq!(store.kept_len(), 1);
        assert_eq!(store.kept_bytes, 1024);

        // drop_oldest drains remaining protected entry cleanly.
        assert_eq!(store.drop_oldest(3, crate::cardmem::KeptDrop::Target), Some(1024));
        assert!(store.kept_is_empty());
        assert_eq!(store.kept_bytes, 0);
        assert_eq!(store.drop_oldest(3, crate::cardmem::KeptDrop::Target), None);
    }

    #[test]
    fn two_segment_slru_find_and_enter_remove_from_correct_segment() {
        use super::{Name, Store, Stored};
        use crate::texevents::Hosted;

        let mut store = Store::default();
        let n_prot = Name { path: 1, index: 1, first: 0 };
        let n_prob = Name { path: 2, index: 2, first: 0 };
        let h1 = Hosted::dummy_for_test();
        let h2 = Hosted::dummy_for_test();
        store.tick = 1;
        store.by_name.insert(
            n_prot,
            Stored {
                hosted: h1.clone(),
                key: [0; 14],
                users: 0,
                since: 1,
                bytes: 512,
                protected_seg: true,
                hashes: None,
                slot: None,
            },
        );
        store.kept_protected.insert(1, n_prot);
        store.tick = 2;
        store.by_name.insert(
            n_prob,
            Stored {
                hosted: h2.clone(),
                key: [0; 14],
                users: 0,
                since: 2,
                bytes: 256,
                protected_seg: false,
                hashes: None,
                slot: None,
            },
        );
        store.kept_probation.insert(2, n_prob);
        store.kept_bytes = 768;

        // find() on protected entry removes it from kept_protected.
        assert!(store.find(n_prot, &[0; 14], 0).is_some());
        assert!(store.kept_protected.is_empty());
        assert_eq!(store.kept_probation.len(), 1);
        assert_eq!(store.kept_bytes, 256);

        // enter() superseding probation entry removes it from kept_probation.
        let h3 = Hosted::dummy_for_test();
        assert!(store.enter(n_prob, [0; 14], &h3, None, None));
        assert!(store.kept_is_empty());
        assert_eq!(store.kept_bytes, 0);
    }

    #[test]
    fn virtual_store_exclusive_checkout_rekey_and_eviction() {
        use super::{
            Name, Store, StoreHit, VirtualReuseCheck, update_virtual_store,
            virtual_store_reuse_gate,
        };
        use crate::texevents::Hosted;
        use std::sync::Arc;

        let mut store = Store::default();
        let key = [7u32; 14];
        let n3 = Name { path: 42, index: 9, first: 3 };
        let n1 = Name { path: 42, index: 9, first: 1 };
        let h = Hosted::dummy_for_test();
        let tile_bytes = 512u64 << 10;

        // Seed a non-zero kept budget so Store::release_with_bytes parks the entry instead of
        // immediately trimming under unit-test lack of DXGI cardmem figures.
        store.looked = Some(crate::frame::current());
        store.card_look = crate::cardmem::look_count();
        store.limit = 16 << 20;
        store.over_budget = false;

        // Initial enter + release parks the virtual texture in Store using its tile bytes.
        assert!(store.enter(n3, key, &h, None, None));
        store.release_with_bytes(n3, &h, Some(tile_bytes));
        assert_eq!(store.kept_len(), 1);
        assert_eq!(store.kept_bytes, tile_bytes);

        // Gate rejects non-exclusive, unheld standard mips (falls back to LodIn delta), pending vops, or disabled reuse.
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(3), 3, true, false, false),
            VirtualReuseCheck::ReuseExact
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(2), 3, true, false, false),
            VirtualReuseCheck::ReuseLodOut
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(3), 1, true, false, false),
            VirtualReuseCheck::ReuseLodIn
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(3), 3, false, false, false),
            VirtualReuseCheck::ReuseLodIn
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(3), 3, false, true, false),
            VirtualReuseCheck::ReuseLodIn
        );
        assert_eq!(
            virtual_store_reuse_gate(true, false, 0, Some(3), 3, true, false, false),
            VirtualReuseCheck::Reject
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 1, Some(3), 3, true, false, false),
            VirtualReuseCheck::Reject
        );
        assert_eq!(
            virtual_store_reuse_gate(true, true, 0, Some(3), 3, true, false, true),
            VirtualReuseCheck::Reject
        );
        assert_eq!(
            virtual_store_reuse_gate(false, false, 1, None, 3, false, false, true),
            VirtualReuseCheck::NotVirtual
        );

        // Exclusive checkout hits Store (`StoreHit::Virtual`), removes kept bytes, sets users = 1.
        let hit = store.find_with(n3, &key, 0, |users, _| {
            virtual_store_reuse_gate(true, true, users, Some(3), 3, true, false, false)
        });
        assert!(matches!(hit, StoreHit::Virtual(ref got, None, false) if Arc::ptr_eq(got, &h)));
        assert_eq!(store.kept_len(), 0);
        assert_eq!(store.kept_bytes, 0);
        assert_eq!(store.by_name[&n3].users, 1);

        // Second concurrent handle cannot alias the live virtual texture.
        let alias = store.find_with(n3, &key, 0, |users, _| {
            virtual_store_reuse_gate(true, true, users, Some(3), 3, true, false, false)
        });
        assert!(matches!(alias, StoreHit::Miss));

        // Mip-in rekey (n3 -> n1) leaves zero ghost kept alias at n3 and keeps users == 1 at n1.
        let indexed = update_virtual_store(&mut store, Some(n3), Some(n1), true, key, &h, None, None);
        assert_eq!(indexed, Some(n1));
        assert!(!store.by_name.contains_key(&n3));
        assert_eq!(store.by_name[&n1].users, 1);

        // Rekeying onto an already-live name drops old key without colliding with live owner.
        let h_other = Hosted::dummy_for_test();
        assert!(store.enter(n3, key, &h_other, None, None));
        let conflict = update_virtual_store(&mut store, Some(n1), Some(n3), true, key, &h, None, None);
        assert_eq!(conflict, None);
        assert!(!store.by_name.contains_key(&n1));
        assert!(Arc::ptr_eq(&store.by_name[&n3].hosted, &h_other));
        assert_eq!(store.by_name[&n3].users, 1);

        // Re-enter h at n1, park via release_with_bytes, then evict once cleanly via drop_for.
        assert_eq!(
            update_virtual_store(&mut store, None, Some(n1), true, key, &h, None, None),
            Some(n1)
        );
        store.looked = Some(crate::frame::current());
        store.card_look = crate::cardmem::look_count();
        store.limit = 16 << 20;
        store.over_budget = false;
        store.release_with_bytes(n1, &h, Some(tile_bytes));
        assert_eq!(store.kept_bytes, tile_bytes);
        let before_evicted = store.evicted.len();
        let freed = store.drop_for(tile_bytes, 1, crate::cardmem::KeptDrop::Target);
        assert_eq!(freed, tile_bytes);
        assert_eq!(store.kept_bytes, 0);
        assert!(!store.by_name.contains_key(&n1));
        assert_eq!(store.evicted.len(), before_evicted + 1);
        assert!(Arc::ptr_eq(&store.evicted[before_evicted].hosted, &h));
    }

    #[test]
    fn store_going_credits_only_sole_owner_on_rel_over_and_drop_rem() {
        use super::{Name, Store, is_sole_store_owner};
        use crate::texevents::Hosted;
        use std::sync::Arc;

        let key = [11u32; 14];
        let bytes = 4u64 << 20;
        let frame = crate::frame::current();
        let look = crate::cardmem::look_count();

        // 1. rel_over with an external `Arc<Hosted>` (e.g. `texevents::REGISTRY` / `r.shown`)
        // must NOT credit `store.going` with bytes that remain pinned live.
        let mut store = Store::default();
        store.looked = Some(frame);
        store.card_look = look;
        store.limit = 0;
        store.over_budget = true;
        let n_shared = Name { path: 1, index: 1, first: 0 };
        let h_shared = Hosted::dummy_for_test();
        assert!(store.enter(n_shared, key, &h_shared, None, None));
        assert!(!is_sole_store_owner(&store.by_name[&n_shared].hosted));
        store.release_with_bytes_mode(n_shared, &h_shared, Some(bytes), false, |_| true);
        assert!(!store.by_name.contains_key(&n_shared));
        assert!(store.going.is_empty(), "rel_over with external ref must not inflate going");

        // 2. rel_over where `Store` holds the sole strong ref MUST credit `store.going`.
        let n_sole = Name { path: 1, index: 2, first: 0 };
        let h_sole = Hosted::dummy_for_test();
        assert!(store.enter(n_sole, key, &h_sole, None, None));
        let h_sole_ref = Arc::clone(&h_sole);
        drop(h_sole);
        assert!(!is_sole_store_owner(&store.by_name[&n_sole].hosted));
        drop(h_sole_ref);
        // Simulate a release invoked while `Store` owns the sole remaining Arc:
        // we verify via the helper + `drop_removed` directly after dropping external handle.
        let mut store2 = Store::default();
        store2.looked = Some(frame);
        store2.card_look = look;
        store2.limit = 16 << 20;
        store2.over_budget = false;
        let h_drop = Hosted::dummy_for_test();
        let n_drop = Name { path: 1, index: 3, first: 0 };
        assert!(store2.enter(n_drop, key, &h_drop, None, None));
        store2.release_with_bytes_mode(n_drop, &h_drop, Some(bytes), false, |_| true);
        assert_eq!(store2.kept_bytes, bytes);
        drop(h_drop);
        assert!(is_sole_store_owner(&store2.by_name[&n_drop].hosted));
        assert_eq!(store2.drop_for(bytes, frame, crate::cardmem::KeptDrop::Target), bytes);
        assert_eq!(store2.going.len(), 1);
        assert_eq!(store2.going[0].2, bytes);

        // 3. drop_removed with an external `Arc<Hosted>` must NOT credit `store.going`.
        let mut store3 = Store::default();
        store3.looked = Some(frame);
        store3.card_look = look;
        store3.limit = 16 << 20;
        store3.over_budget = false;
        let h_ext = Hosted::dummy_for_test();
        let n_ext = Name { path: 1, index: 4, first: 0 };
        assert!(store3.enter(n_ext, key, &h_ext, None, None));
        store3.release_with_bytes_mode(n_ext, &h_ext, Some(bytes), false, |_| true);
        assert_eq!(store3.drop_for(bytes, frame, crate::cardmem::KeptDrop::Target), bytes);
        assert!(store3.going.is_empty(), "drop_rem with external ref must not inflate going");
    }

    #[test]
    fn virtual_shell_immortal_lru_and_lod_agnostic_reuse() {
        use super::{Name, Store, StoreHit, virtual_shell_key};
        use crate::texevents::Hosted;
        use std::sync::Arc;

        let mut store = Store::default();
        let mut key = [0u32; 14];
        key[4] = 2048; // base_w
        key[6] = 2048; // base_h
        key[8] = 98; // DXGI_FORMAT_BC7_UNORM
        let n3 = Name { path: 100, index: 7, first: 3 };
        let n4 = Name { path: 100, index: 7, first: 4 };
        let n1 = Name { path: 100, index: 7, first: 1 };
        let sk = virtual_shell_key(100, 7, &key);
        let h = Hosted::dummy_for_test();

        // Park under `over_budget = true` and `limit = 0`: shell stays immortal and only tiles reclaim.
        store.looked = Some(crate::frame::current());
        store.card_look = crate::cardmem::look_count();
        store.limit = 0;
        store.over_budget = true;
        let mut reclaimed = 0usize;
        assert!(store.enter(n3, key, &h, None, None));
        store.release_with_bytes_mode(n3, &h, Some(512 << 10), true, |_| { reclaimed += 1; true });
        assert_eq!(reclaimed, 1);
        assert_eq!(store.kept_bytes, 0);
        assert_eq!(store.kept_len(), 0);
        assert!(store.evicted.is_empty());
        assert_eq!(store.shells.len(), 1);
        assert_eq!(store.shells_with_tiles, 0);
        assert!(store.shells[&sk].tiles_reclaimed);

        // LOD-agnostic checkout of reclaimed shell yields `VirtualShellDelta` with `tiles_reclaimed = true`.
        let hit = store.find_for_open_with(
            n1,
            &key,
            0,
            true,
            |_| true,
            |_| Some(5),
            |_, _| false,
            |_| false,
        );
        assert!(matches!(
            hit,
            StoreHit::VirtualShellDelta { ref hosted, prev_lod: 5, tiles_reclaimed: true, .. }
                if Arc::ptr_eq(hosted, &h)
        ));
        assert!(store.shells.is_empty());

        // Park with healthy budget (`tiles_reclaimed = false`), then trigger `trim_to_limit(limit=0)`.
        store.limit = 16 << 20;
        store.over_budget = false;
        assert!(store.enter(n3, key, &h, None, None));
        store.release_with_bytes_mode(n3, &h, Some(512 << 10), true, |_| { reclaimed += 1; true });
        assert_eq!(reclaimed, 1);
        assert_eq!(store.shells_with_tiles, 1);
        assert!(!store.shells[&sk].tiles_reclaimed);
        let mut trim_reclaimed = 0usize;
        store.limit = 0;
        store.over_budget = true;
        store.reclaim_all_shell_tiles_with(|_| false);
        assert_eq!(store.shells_with_tiles, 1);
        assert!(!store.shells[&sk].tiles_reclaimed);
        store.reclaim_all_shell_tiles_with(|_| { trim_reclaimed += 1; true });
        assert_eq!(trim_reclaimed, 1);
        assert_eq!(store.shells.len(), 1);
        assert_eq!(store.shells_with_tiles, 0);
        assert!(store.evicted.is_empty());

        // Check out intact shell at coarser LOD (`3 -> 4`): `StoreHit::Virtual(_, _, true)` (ReuseLodOut).
        let _ = store.shells.remove(&sk);
        store.shell_order.clear();
        store.limit = 16 << 20;
        store.over_budget = false;
        assert!(store.enter(n3, key, &h, None, None));
        store.release_with_bytes_mode(n3, &h, Some(512 << 10), true, |_| true);
        let out_hit = store.find_for_open_with(
            n4,
            &key,
            0,
            true,
            |_| true,
            |_| Some(3),
            |_, _| true,
            |_| false,
        );
        assert!(matches!(out_hit, StoreHit::Virtual(ref got, None, true) if Arc::ptr_eq(got, &h)));
        assert_eq!(store.by_name[&n4].users, 1);

        // Concurrent live handle at `n4` rejects aliasing.
        let alias = store.find_for_open_with(
            n4,
            &key,
            0,
            true,
            |_| true,
            |_| Some(4),
            |_, _| true,
            |_| false,
        );
        assert!(matches!(alias, StoreHit::Miss));

        // Release `n4` and verify cap eviction at `VIRTUAL_SHELL_LRU_CAP = 4,096`.
        store.release_with_bytes_mode(n4, &h, Some(512 << 10), true, |_| true);
        for i in 1..=larp_vram::VIRTUAL_SHELL_LRU_CAP {
            let ni = Name { path: 100, index: i as u32 + 10, first: 3 };
            let hi = Hosted::dummy_for_test();
            assert!(store.enter(ni, key, &hi, None, None));
            store.release_with_bytes_mode(ni, &hi, Some(64 << 10), true, |_| true);
        }
        assert_eq!(store.shells.len(), larp_vram::VIRTUAL_SHELL_LRU_CAP);
        assert_eq!(store.evicted.len(), 1);
        assert!(Arc::ptr_eq(&store.evicted[0].hosted, &h));
    }
}
/// The bytes of the kept textures (`crate::hostmem`'s line).
/// Lock-free atomic shadow so `cardmem::log_driver_reserve` (called inside
/// `VirtualTex::new` -> `heaps::take` -> `cardmem::may_grow` while `MIPS` is
/// already held by `mips::hand_out`) never self-deadlocks on the `MIPS` mutex.
pub(crate) fn kept_bytes() -> u64 {
    KEPT_BYTES.load(Relaxed)
}

/// Lock-free shadows of `Store::kept_bytes` and `Store::kept.len()`.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
static KEPT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_TRIM_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Per-phase microsecond breakdown for `submission()`, populated only when
/// `crate::hitch::enabled()` is true (zero timing calls otherwise).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SubmissionTimings {
    pub(crate) fig_us: u64,
    pub(crate) park_us: u64,
    pub(crate) compact_us: u64,
    pub(crate) compact_usage_us: u64,
    pub(crate) compact_sparse_us: u64,
    pub(crate) compact_choose_us: u64,
    pub(crate) compact_place_us: u64,
    pub(crate) compact_publish_us: u64,
    pub(crate) store_us: u64,
}

/// The store's look at the card's memory once a submission
/// (`Host::mips_send`). Skips locking `MIPS` when this frame's DXGI budget
/// check has already run, and uses non-blocking `try_lock` so the critical
/// submit thread never stalls behind background `dstorage` workers.
/// Flushes pending virtual-texture tile maps (strictly before uploads enter `OPS`),
/// unmaps retired fine-mip tiles, and drains ready staged ops per handle in FIFO order.
/// Cumulative and max microseconds spent inside `flush_virtual_mips_on_submit`
/// (`NS3-2.2` / `6700xt-lead` instrumentation for `larp-submit` stalls).
static VIRTUAL_SUBMIT_FLUSH_US: AtomicU64 = AtomicU64::new(0);
static VIRTUAL_SUBMIT_FLUSH_MAX_US: AtomicU64 = AtomicU64::new(0);

fn flush_virtual_mips_on_submit() {
    let Some(host) = crate::host::host_if_initialized() else { return };
    if !crate::sparse::virtual_ops_pending() && !VIRTUAL_OPS_PENDING.load(Ordering::Acquire) {
        return;
    }
    let t0 = std::time::Instant::now();
    if crate::sparse::virtual_ops_pending() {
        // Defer live `mip_out` tile unmaps to end-of-frame (`sparse::flush_texture_tile_ops`
        // called from `sparse::send`), preventing mid-frame `larp-submit` stalls (`NS3-2.2`).
        crate::sparse::flush_texture_tile_maps_only(host);
    }
    if !VIRTUAL_OPS_PENDING.load(Ordering::Acquire) {
        let us = t0.elapsed().as_micros() as u64;
        VIRTUAL_SUBMIT_FLUSH_US.fetch_add(us, Relaxed);
        VIRTUAL_SUBMIT_FLUSH_MAX_US.fetch_max(us, Relaxed);
        if us >= 10_000 {
            tracing::warn!(
                virtual_mips_submit_flush_ms = us as f64 / 1000.0,
                "virtual_mips: slow flush_texture_tile_ops on larp-submit (>=10 ms)"
            );
        }
        return;
    }
    let Ok(mut g) = MIPS.try_lock() else { return };
    let Some(m) = g.as_mut() else {
        VIRTUAL_OPS_PENDING.store(false, Ordering::Release);
        return;
    };
    let mut ready = Vec::new();
    let mut deferred = Vec::new();
    let mut blocked_handles = crate::host::FastSet::default();
    for (handle, hosted, req_first, op) in std::mem::take(&mut m.pending_virtual_ops) {
        if blocked_handles.contains(&handle) {
            deferred.push((handle, hosted, req_first, op));
            continue;
        }
        let mapped = hosted
            .virtual_tex()
            .is_some_and(|vt| vt.range_mapped(req_first));
        if mapped {
            if let Some(vt) = hosted.virtual_tex() {
                vt.end_pending_op();
            }
            ready.push(op);
        } else {
            blocked_handles.insert(handle);
            deferred.push((handle, hosted, req_first, op));
        }
    }
    let still_pending = !deferred.is_empty();
    m.pending_virtual_ops = deferred;
    VIRTUAL_OPS_PENDING.store(still_pending, Ordering::Release);
    drop(g);
    if !ready.is_empty() {
        queue(ready);
    }
    let us = t0.elapsed().as_micros() as u64;
    VIRTUAL_SUBMIT_FLUSH_US.fetch_add(us, Relaxed);
    VIRTUAL_SUBMIT_FLUSH_MAX_US.fetch_max(us, Relaxed);
    if us >= 10_000 {
        tracing::warn!(
            virtual_mips_submit_flush_ms = us as f64 / 1000.0,
            "virtual_mips: slow flush_virtual_mips_on_submit on larp-submit (>=10 ms)"
        );
    }
}

fn log_virtual_mips() {
    let on = crate::sparse::virtual_mips_enabled();
    let active_handles = VIRTUAL_ACTIVE_HANDLES.load(Relaxed);
    let virtual_mip_updates = VIRTUAL_MIP_UPDATES.load(Relaxed);
    let virtual_store_hits = VIRTUAL_STORE_HITS.load(Relaxed);
    let virtual_store_misses = VIRTUAL_STORE_MISSES.load(Relaxed);
    let virtual_shell_lru_hits = VIRTUAL_SHELL_LRU_HITS.load(Relaxed);
    let virtual_lod_agnostic_hits = VIRTUAL_LOD_AGNOSTIC_HITS.load(Relaxed);
    let whole_tex_swaps = WHOLE_TEX_SWAPS.load(Relaxed);
    let c = crate::sparse::virtual_tex_counters();
    let mip_copy_bytes_elided = MIP_COPY_BYTES_ELIDED.load(Relaxed);
    tracing::info!(
        "virtual_mips: on={on} virtual_mips_tier={} active_handles={active_handles} \
         virtual_mip_updates={virtual_mip_updates} virtual_store_hits={virtual_store_hits} \
         virtual_shell_lru_hits={virtual_shell_lru_hits} \
         virtual_lod_agnostic_hits={virtual_lod_agnostic_hits} \
         virtual_store_misses={virtual_store_misses} virtual_skipped_small={} \
         whole_tex_swaps={whole_tex_swaps} tile_map_calls={} tile_map_batches={} \
         tiles_mapped={} tiles_unmapped={} fine_tile_heaps_reclaimed={} \
         base_tiles_live={} base_tiles_free={} fine_tiles_live={} fine_tiles_free={} \
         submit_flush_ms={:.1} submit_flush_max_ms={:.1} \
         mip_copy_bytes_elided={mip_copy_bytes_elided} fallback_ineligible={}",
        c.virtual_mips_tier,
        c.skipped_small,
        c.tile_map_calls,
        c.tile_map_batches,
        c.tiles_mapped,
        c.tiles_unmapped,
        c.fine_tile_heaps_reclaimed,
        c.base_tiles_live,
        c.base_tiles_free,
        c.fine_tiles_live,
        c.fine_tiles_free,
        VIRTUAL_SUBMIT_FLUSH_US.load(Relaxed) as f64 / 1000.0,
        VIRTUAL_SUBMIT_FLUSH_MAX_US.load(Relaxed) as f64 / 1000.0,
        c.fallback_ineligible
    );
}

fn maybe_log_virtual_mips() {
    static LAST_US: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_us();
    let prev = LAST_US.load(Relaxed);
    if now.saturating_sub(prev) < 5_000_000 {
        return;
    }
    if LAST_US
        .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        log_virtual_mips();
    }
}

pub(crate) fn submission() -> Option<SubmissionTimings> {
    if crate::sparse::virtual_ops_pending() || VIRTUAL_OPS_PENDING.load(Ordering::Acquire) {
        flush_virtual_mips_on_submit();
    }
    maybe_log_virtual_mips();
    if COMPACT_IN_FLIGHT.load(Ordering::Acquire) != 0 {
        let _ = drain_completed_compact_swaps();
    }
    let frame = crate::frame::current();
    mip_fade_tick(frame);
    static LAST_VRAM_TRIM_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    let trim_park = LAST_VRAM_TRIM_FRAME.load(Relaxed) != frame;
    let trim_kept = KEPT_COUNT.load(Relaxed) != 0 && LAST_TRIM_FRAME.load(Relaxed) != frame;
    if !trim_park && !trim_kept {
        return None;
    }
    let hitch_on = crate::hitch::enabled();
    let mut timings = SubmissionTimings::default();
    let t0 = hitch_on.then(std::time::Instant::now);
    // Refresh DXGI budget snapshot outside `MIPS.lock()` so `Store::trim()` never
    // acquires `cardmem::LOOK` or calls `QueryVideoMemoryInfo` while holding `MIPS`.
    let _ = crate::cardmem::figures();
    let t_fig = hitch_on.then(std::time::Instant::now);
    if let (Some(a), Some(b)) = (t0, t_fig) {
        timings.fig_us = b.duration_since(a).as_micros() as u64;
    }
    let mut t_mark = t_fig;
    if trim_park {
        LAST_VRAM_TRIM_FRAME.store(frame, Relaxed);
        crate::texheap::make::trim_for_vram();
        let t_park = hitch_on.then(std::time::Instant::now);
        if let (Some(a), Some(b)) = (t_mark, t_park) {
            timings.park_us = b.duration_since(a).as_micros() as u64;
        }
        t_mark = t_park;
        if compact_enabled() {
            check_compaction(hitch_on.then_some(&mut timings));
        }
        let t_compact = hitch_on.then(std::time::Instant::now);
        if let (Some(a), Some(b)) = (t_mark, t_compact) {
            timings.compact_us = b.duration_since(a).as_micros() as u64;
        }
        t_mark = t_compact;
    }
    if !trim_kept {
        return hitch_on.then_some(timings);
    }
    let Ok(mut g) = MIPS.try_lock() else {
        return hitch_on.then_some(timings);
    };
    let (evicted, evicted_resources) = {
        let m = g.get_or_insert_with(Mips::default);
        m.store.trim();
        (std::mem::take(&mut m.store.evicted), std::mem::take(&mut m.store.evicted_resources))
    };
    drop(g);
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
    if let Some(a) = t_mark {
        timings.store_us = a.elapsed().as_micros() as u64;
    }
    hitch_on.then_some(timings)
}

/// Computes the free space `Store::trim` asks streamed-texture heaps to hold.
///
/// - On `< 10 GiB` cards (`W23C-3`, ref `42-yotikz 0eab4e1`), caps small target
///   overshoots to `f.reserve()` via `free_wanted()` so dropping kept textures
///   does not trigger 300–1000 tex/s eviction/re-read thrashing.
/// - Folds steady-state `movedoff::extra_free_bytes()` (`0..=1 GiB`) via
///   `.max(movedoff_extra)` so full unshown-texture headroom holds across frames
///   until the `10 min` calm relaxation (not capped at `MAX_ROOM_ASKED = 512 MiB`)
///   without double-counting the one-shot `ask_room(movedoff_trim)` step-up push.
#[inline]
fn trim_asked_for(f: crate::cardmem::Figures, room_asked: u64, movedoff_extra: u64) -> u64 {
    let base = if f.budget < crate::cardmem::LOW_VRAM_UNDER {
        f.free_wanted(f.reserve())
    } else {
        f.used.saturating_add(f.reserve()).saturating_sub(f.target())
    };
    base.saturating_add(room_asked.max(movedoff_extra))
}

static SPILL_TRIM_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Periodic / spill-guard trim hook (`57-larp-more-better af6892c`): trims kept
/// mip textures when VRAM approaches or exceeds the card budget target or when
/// `movedoff` holds steady-state unshown-texture headroom. Must be invoked
/// **outside** `MIPS` lock; refreshes DXGI budget figures first and retires
/// evicted resources after releasing `MIPS`.
pub(crate) fn trim_if_needed() {
    if KEPT_COUNT.load(Relaxed) == 0 && SHELLS_WITH_TILES.load(Relaxed) == 0 {
        return;
    }
    let extra_free = crate::movedoff::extra_free_bytes();
    let tight = crate::cardmem::figures()
        .is_some_and(|f| f.used.saturating_add(f.reserve()) >= f.target() || extra_free > 0);
    if !tight {
        return;
    }
    let (evicted, evicted_resources) = {
        let mut g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_mut() else { return };
        if !m.store.kept_is_empty() || m.store.shells_with_tiles > 0 {
            m.store.trim();
        }
        (std::mem::take(&mut m.store.evicted), std::mem::take(&mut m.store.evicted_resources))
    };
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
}

/// Records a deferred `WddmSpillGuard` trim request without acquiring `MIPS`
/// (safe to invoke from `cardmem` even while `MIPS` is held on this thread).
pub(crate) fn request_spill_trim() {
    SPILL_TRIM_PENDING.store(true, Ordering::Release);
}

/// Runs `trim_all` (e.g. `cardmem::trim_spill`) outside `MIPS` when a spill trim
/// was queued via [`request_spill_trim`]. Returns whether `trim_all` ran.
pub(crate) fn drain_spill_trim(trim_all: impl FnOnce()) -> bool {
    if !SPILL_TRIM_PENDING.load(Ordering::Relaxed) {
        return false;
    }
    if !SPILL_TRIM_PENDING.swap(false, Ordering::AcqRel) {
        return false;
    }
    trim_all();
    true
}

// ---------------------------------------------------------------------------
// Streamed-texture heap compaction (`LarpCity PR #5691` via `VODKA v0.6.0`).
// Relocates settled textures out of <=50%-full pool heaps into denser existing
// heaps (`NEVER_ALLOCATE`) when within 256 MiB of VRAM target with 2–3+ blocks
// of stranded free space. Bit-for-bit GPU copy, zero visual change.
// `LARP_COMPACT_TEXTURES=0` disables; `=always` skips pressure gate.

const COMPACT_HEAPS: usize = 64;
const SPARSE_MILLI: u64 = 500;
const SPARSE_MILLI_ULTRA_LOW: u64 = 700;

#[inline]
const fn sparse_milli_for(ultra_low_vram: bool) -> u64 {
    if ultra_low_vram { SPARSE_MILLI_ULTRA_LOW } else { SPARSE_MILLI }
}

#[inline]
fn notify_pooled_release(hosted: &Hosted) {
    if hosted.heap() != 0 {
        crate::texheap::notify_pooled_release_bytes(hosted.bytes().unwrap_or(0));
    }
}

#[inline]
fn notify_unstored_release(r: &Record) {
    if r.shown_name.is_none()
        && let Some((_, _, hosted)) = &r.shown
    {
        notify_pooled_release(hosted);
    }
}

#[inline]
fn release_shown(store: &mut Store, r: &Record) {
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    } else {
        notify_unstored_release(r);
    }
}
#[cfg(test)]
const COMPACT_NEAR: u64 = 256 << 20;

static COMPACTED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn compact_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_compact_mode(std::env::var("LARP_COMPACT_TEXTURES").ok().as_deref()))
}

fn parse_compact_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => 0,
        Some(v) if v.eq_ignore_ascii_case("always") => 2,
        Some(v) if v.eq_ignore_ascii_case("sync") => 3,
        _ => 1,
    }
}

#[inline]
const fn should_compact_textures(on_wine: bool, mode: u8) -> bool {
    !on_wine && mode != 0
}

fn compact_enabled() -> bool {
    should_compact_textures(crate::host::on_wine(), compact_mode())
}

#[cfg(test)]
mod wine_compact_tests {
    use super::should_compact_textures;

    #[test]
    fn wine_skips_texture_heap_compaction_while_windows_preserves_mode() {
        assert!(!should_compact_textures(true, 1));
        assert!(!should_compact_textures(true, 2));
        assert!(!should_compact_textures(true, 3));
        assert!(should_compact_textures(false, 1));
        assert!(!should_compact_textures(false, 0));
    }
}

fn single_plane_subresources(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PLANES: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_P010,
        DXGI_FORMAT_P016,
        DXGI_FORMAT_420_OPAQUE,
        DXGI_FORMAT_NV11,
    ];
    if PLANES.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
        return None;
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    Some(u32::from(desc.MipLevels) * slices)
}

#[cfg(test)]
fn compaction_pressure(figures: Option<(u64, u64)>, always: bool) -> Option<bool> {
    match figures {
        Some((used, target)) if target != 0 && (always || used > target.saturating_sub(COMPACT_NEAR)) => Some(used > target),
        _ if always => Some(false),
        _ => None,
    }
}

/// CPU time cap spent placing relocated textures unlocked in one compaction pass (`26-mandy 2a6434426`).
const COMPACT_TIME: std::time::Duration = std::time::Duration::from_millis(1);
/// `RAVANA_LEAVE_SLICES` (`46-ravana`): tightened to 1 ms normal / 2 ms past-budget
/// leave-room slice caps so `larp-submit` stays crisp on fragmented 8 GB heaps.
const LEAVE_SLICE_NORMAL: std::time::Duration = std::time::Duration::from_millis(1);
const LEAVE_SLICE_OVER: std::time::Duration = std::time::Duration::from_millis(2);
static LEAVE_LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// Whether bounded leave-room compaction slices (`RAVANA_LEAVE_SLICES`, default ON) are active.
#[inline(always)]
pub(crate) const fn leave_slices_enabled() -> bool {
    true
}

/// CPU time budget for one compaction / leave-room slice (`RAVANA_LEAVE_SLICES`:
/// `1 ms` when approaching VRAM target, `2 ms` when past target; falls back to
/// `1 ms` `COMPACT_TIME` if `RAVANA_LEAVE_SLICES=0`).
pub(crate) fn leave_slice_budget(past_budget: bool, enabled: bool) -> std::time::Duration {
    if !enabled {
        COMPACT_TIME
    } else if past_budget {
        LEAVE_SLICE_OVER
    } else {
        LEAVE_SLICE_NORMAL
    }
}

/// Longest recorded leave-room compaction slice in microseconds (for diagnostics).
#[allow(dead_code)]
pub(crate) fn leave_longest() -> std::time::Duration {
    std::time::Duration::from_micros(LEAVE_LONGEST_US.load(Relaxed))
}

/// Maximum frames a single refused texture can be cooled down under exponential backoff.
const REFUSAL_MAX_FRAMES: u64 = 512;
/// How long an expired texture's refusal streak is remembered before pruning.
const REFUSAL_STREAK_TTL_FRAMES: u64 = 512;

#[inline]
const fn escalated_refusal_wait(base_wait: u64, streak: u8) -> u64 {
    if base_wait == 0 {
        return 0;
    }
    let raw_shift = streak.saturating_sub(1);
    let shift = if raw_shift > 5 { 5 } else { raw_shift };
    let scaled = base_wait.saturating_mul(1u64 << shift);
    if scaled > REFUSAL_MAX_FRAMES {
        REFUSAL_MAX_FRAMES
    } else {
        scaled
    }
}

/// Tracks textures refused during relocation with optional per-texture exponential
/// cooldown escalation (`LARP_TEXHEAP_REFUSE_BACKOFF`, default ON; `0` keeps flat `16f`/`8f`).
#[derive(Default)]
struct Refusals {
    entries: crate::host::FastMap<usize, (u64, u8)>,
    oom: CompactOomBackoff,
}

impl Refusals {
    fn is_cooled(&self, key: usize, frame: u64) -> bool {
        self.entries.get(&key).is_some_and(|&(until, _)| frame < until)
            || self.oom.is_cooling(key, std::time::Instant::now())
    }

    fn record_oom(&mut self, key: usize, now: std::time::Instant) {
        self.oom.drain_due(now);
        self.oom.schedule(key, now);
    }

    fn record_kind(&mut self, key: usize, frame: u64, kind: maintenance::RefusalKind) {
        self.record_kind_with_backoff(
            key,
            frame,
            kind,
            crate::texheap::refuse_backoff_enabled(),
        );
    }

    fn record_kind_with_backoff(
        &mut self,
        key: usize,
        frame: u64,
        kind: maintenance::RefusalKind,
        escalate: bool,
    ) {
        let base_wait = kind.retry_after();
        if base_wait == 0 {
            return;
        }
        let streak = if escalate {
            let prev = self.entries.get(&key).map_or(0, |&(_, s)| s);
            prev.saturating_add(1).min(6)
        } else {
            1
        };
        let wait = if escalate {
            escalated_refusal_wait(base_wait, streak)
        } else {
            base_wait
        };
        self.entries.insert(key, (frame.saturating_add(wait), streak));
        if self.entries.len() > 256 {
            self.entries
                .retain(|_, &mut (until, _)| frame < until.saturating_add(REFUSAL_STREAK_TTL_FRAMES));
            if self.entries.len() > 512 {
                self.entries.retain(|_, &mut (until, _)| frame < until);
            }
        }
    }

    fn remove(&mut self, key: usize) {
        self.entries.remove(&key);
        self.oom.remove(key);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.oom.clear();
    }
}

static COMPACT_REFUSALS: Mutex<Option<Refusals>> = Mutex::new(None);
static PENDING_CLEAR_REFUSALS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PENDING_PASS_MOVED: AtomicU64 = AtomicU64::new(0);
static PENDING_PASS_MOVED_BYTES: AtomicU64 = AtomicU64::new(0);
static PENDING_PASS_REFUSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn clear_compact_refusals() {
    if let Ok(mut guard) = COMPACT_REFUSALS.try_lock() {
        PENDING_CLEAR_REFUSALS.store(false, Relaxed);
        if let Some(rf) = guard.as_mut() {
            rf.clear();
        }
    } else {
        PENDING_CLEAR_REFUSALS.store(true, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn take_pending_compact_outcome() -> (u64, u64, u32) {
    let moved = PENDING_PASS_MOVED.swap(0, std::sync::atomic::Ordering::AcqRel);
    let bytes = PENDING_PASS_MOVED_BYTES.swap(0, std::sync::atomic::Ordering::AcqRel);
    let refused = PENDING_PASS_REFUSED.swap(0, std::sync::atomic::Ordering::AcqRel);
    (moved, bytes, refused)
}

struct CompactCandidate {
    rank: usize,
    bytes: u64,
    hosted: Arc<Hosted>,
    name: Option<Name>,
    handles: Vec<u64>,
}

struct PlacedMove {
    old: Arc<Hosted>,
    new: Arc<Hosted>,
    name: Option<Name>,
    handles: Vec<u64>,
    subresources: u32,
    size: u64,
}

/// Default concurrent `COPY_STREAM` submissions before coalescing (`09-darner`
/// `FLYING = 3`); `LARP_COPY_STREAM_MAX_FLYING=0` disables the cap.
pub(crate) const DEFAULT_COPY_STREAM_MAX_FLYING: usize = 3;

static COPY_STREAM_FLYING_WAITS: AtomicU64 = AtomicU64::new(0);

fn parse_copy_stream_max_flying(raw: Option<&str>) -> usize {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_COPY_STREAM_MAX_FLYING,
        Some(v) => v.parse::<usize>().unwrap_or(DEFAULT_COPY_STREAM_MAX_FLYING),
    }
}

/// Configured `LARP_COPY_STREAM_MAX_FLYING` limit (default `3`, `0` = uncapped).
pub(crate) fn copy_stream_max_flying() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let raw = std::env::var("LARP_COPY_STREAM_MAX_FLYING").ok();
        let cap = parse_copy_stream_max_flying(raw.as_deref());
        tracing::info!(
            max_flying = cap,
            "copy_stream: flight cap initialized (LARP_COPY_STREAM_MAX_FLYING)"
        );
        cap
    })
}

/// Cumulative count of `COPY_STREAM` submissions paced by `LARP_COPY_STREAM_MAX_FLYING`.
#[inline]
pub(crate) fn copy_stream_flying_waits() -> u64 {
    COPY_STREAM_FLYING_WAITS.load(Relaxed)
}

#[inline]
pub(crate) fn note_copy_stream_flying_wait() {
    COPY_STREAM_FLYING_WAITS.fetch_add(1, Relaxed);
}

/// Bounded flight tracker pacing concurrent `COPY_STREAM` submissions (`FN2-MEM.2`).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CopyStreamFlightCap {
    max_flying: usize,
    in_flight: usize,
}

#[cfg(test)]
impl CopyStreamFlightCap {
    #[inline]
    pub(crate) const fn new(max_flying: usize) -> Self {
        Self { max_flying, in_flight: 0 }
    }

    #[inline]
    pub(crate) const fn can_submit(&self) -> bool {
        self.max_flying == 0 || self.in_flight < self.max_flying
    }

    #[inline]
    pub(crate) fn try_submit(&mut self) -> bool {
        if self.can_submit() {
            self.in_flight = self.in_flight.saturating_add(1);
            true
        } else {
            note_copy_stream_flying_wait();
            false
        }
    }

    #[inline]
    pub(crate) fn landed(&mut self, count: usize) {
        self.in_flight = self.in_flight.saturating_sub(count);
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) const fn in_flight(&self) -> usize {
        self.in_flight
    }
}

/// Wall-clock retry backoff after a legacy non-virtual compaction relocation OOM (`121-cointosser`).
const COMPACT_OOM_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Default)]
struct CompactOomBackoff {
    queued: std::collections::VecDeque<(std::time::Instant, usize)>,
    until: crate::host::FastMap<usize, std::time::Instant>,
}

impl CompactOomBackoff {
    fn schedule(&mut self, key: usize, now: std::time::Instant) {
        let ready_at = now + COMPACT_OOM_RETRY_BACKOFF;
        self.until.insert(key, ready_at);
        self.queued.push_back((ready_at, key));
    }

    fn drain_due(&mut self, now: std::time::Instant) {
        while let Some(&(ready_at, key)) = self.queued.front() {
            if ready_at > now {
                break;
            }
            self.queued.pop_front();
            if self.until.get(&key).is_some_and(|&u| u <= now) {
                self.until.remove(&key);
            }
        }
    }

    fn is_cooling(&self, key: usize, now: std::time::Instant) -> bool {
        self.until.get(&key).is_some_and(|&u| now < u)
    }

    fn remove(&mut self, key: usize) {
        self.until.remove(&key);
    }

    fn clear(&mut self) {
        self.queued.clear();
        self.until.clear();
    }
}

/// Generation-safe `t.made` state for legacy non-virtual fallback compaction
/// (`121-cointosser` `files_card.rs:1587-1623`): `!copied` moves update `made`
/// immediately, and older move completions never overwrite a newer placement.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FallbackMadeTracker<T: Copy> {
    made: T,
    generation: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<T: Copy> FallbackMadeTracker<T> {
    const fn new(made: T) -> Self {
        Self { made, generation: 0 }
    }

    /// Applies a move; returns the move generation. When `!copied`, updates
    /// `self.made` immediately so subsequent fills land on the new placement.
    fn begin_move(&mut self, new_made: T, copied: bool) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        if !copied {
            self.made = new_made;
        }
        self.generation
    }

    /// Completes a previously started move; ignores stale completions from an
    /// earlier move after a newer move already replaced it.
    fn complete_move(&mut self, move_gen: u64, new_made: T) -> bool {
        if move_gen == self.generation {
            self.made = new_made;
            true
        } else {
            false
        }
    }
}

/// Phase 1->2 in-flight compaction swap waiting for its GPU `Op::Copy`
/// submission (`placed.new.sent_submission()`) to finish (`finished >= sent`)
/// before swapping `r.shown`, `m.store.by_name`, and `texevents::Registry`.
struct PendingCompactSwap {
    placed: PlacedMove,
    staged_frame: u64,
    copied: bool,
}

static PENDING_COMPACT_SWAPS: Mutex<Vec<PendingCompactSwap>> = Mutex::new(Vec::new());
/// Lock-free count of entries in `PENDING_COMPACT_SWAPS` for O(1) fast paths.
static COMPACT_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Stage 0 two-phase compaction telemetry: `[staged, published, stale_or_expired]`.
static COMPACT_TWO_PHASE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Frames before an unsent Phase 1 compaction copy (e.g., skipped on validation
/// or device loss) expires safely without leaking `p.new`.
const COMPACT_STALE_FRAMES: u64 = 120;

#[inline]
pub(super) fn in_flight_compact_keys() -> crate::host::FastSet<usize> {
    if COMPACT_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        return crate::host::FastSet::default();
    }
    let guard = PENDING_COMPACT_SWAPS.lock().unwrap_or_else(|e| e.into_inner());
    guard.iter().map(|s| Arc::as_ptr(&s.placed.old) as usize).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactSwapDisposition {
    Ready,
    Expired,
    Pending,
}

#[inline]
fn classify_pending_compact_swap(
    sent: u64,
    finished: u64,
    staged_frame: u64,
    current_frame: u64,
) -> CompactSwapDisposition {
    if sent != 0 && finished >= sent {
        CompactSwapDisposition::Ready
    } else if sent == 0 && current_frame.saturating_sub(staged_frame) >= COMPACT_STALE_FRAMES {
        CompactSwapDisposition::Expired
    } else {
        CompactSwapDisposition::Pending
    }
}

/// CPU cap for scanning `m.slots` inside `choose()` while holding `MIPS`.
const CHOOSE_TIME_NORMAL: std::time::Duration = std::time::Duration::from_micros(500);
const CHOOSE_TIME_OVER: std::time::Duration = std::time::Duration::from_millis(1);
static CHOOSE_CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Returns remaining `place_moves` budget after `block_usage + sparse + choose`.
/// Normal proactive passes skip `place_moves` once `pre_elapsed >= time_cap`;
/// `card_over` passes retain a `Duration::ZERO` budget for one bounded attempt.
#[inline]
fn compaction_place_budget(
    time_cap: std::time::Duration,
    pre_elapsed: std::time::Duration,
    card_over: bool,
) -> Option<std::time::Duration> {
    let remaining = time_cap.saturating_sub(pre_elapsed);
    if !remaining.is_zero() {
        Some(remaining)
    } else if card_over {
        Some(std::time::Duration::ZERO)
    } else {
        None
    }
}

fn check_compaction(mut timings: Option<&mut SubmissionTimings>) {
    static GATE: std::sync::LazyLock<Mutex<crate::texheap::CompactionGate>> =
        std::sync::LazyLock::new(Default::default);
    let snap = crate::cardmem::figures().filter(|f| f.budget != 0);
    crate::texheap::trim_reserve(snap.map(|f| f.target().saturating_sub(f.used)));
    let figures = snap.map(|f| (f.used, f.target()));
    let budget = snap.map_or(0, |f| f.budget);
    let ultra_low_vram = crate::texheap::is_ultra_low_vram_budget(budget);
    // Phase 2: promote any compaction copies whose GPU submission has completed
    // (`finished() >= copy_sub`) before staging new Phase 1 copies or starting a pass.
    let published_two_phase = drain_completed_compact_swaps();
    let (ready_stale, ready_staged) = if COMPACT_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        maintenance::drain_ready()
    } else {
        (Vec::new(), 0)
    };
    let in_flight_now = COMPACT_IN_FLIGHT.load(Ordering::Acquire) != 0;
    let frame = crate::frame::current();
    let mode = compact_mode();
    let recovery_armed = crate::texheap::eviction_recovery_pending();
    let card_over = if mode == 2 {
        figures.is_some_and(|(used, target)| used > target)
    } else if let Some(over) = crate::texheap::compaction_pressure_for(figures, budget) {
        over
    } else if recovery_armed {
        false
    } else {
        drop(ready_stale);
        return;
    };
    let Ok(mut gate) = GATE.try_lock() else {
        drop(ready_stale);
        return;
    };
    gate.set_ultra_low_vram(ultra_low_vram);
    if gate.notify_budget_recovered(budget) {
        crate::texheap::set_compact_refusal_streak(0);
        clear_compact_refusals();
    }
    let backoff_on = crate::texheap::refuse_backoff_enabled();
    if crate::texheap::take_compact_oom_reset() {
        gate.notify_oom();
        crate::texheap::set_compact_refusal_streak(0);
        clear_compact_refusals();
    } else if crate::texheap::take_significant_pooled_freed(crate::texheap::block_size()) {
        gate.notify_significant_free();
        crate::texheap::set_compact_refusal_streak(0);
        clear_compact_refusals();
    }
    if !maintenance::has_ready() && !in_flight_now {
        let (p_moved, p_bytes, p_refused) = take_pending_compact_outcome();
        let moved_total = p_moved.max(published_two_phase as u64);
        if moved_total > 0 || p_refused > 0 {
            if backoff_on {
                let prev_streak = gate.refusal_streak();
                gate.scanned_with_refusals(
                    frame,
                    crate::host::started(),
                    moved_total as usize,
                    p_bytes,
                    p_refused,
                    true,
                );
                crate::texheap::set_compact_refusal_streak(gate.refusal_streak());
                if prev_streak > 0 && gate.refusal_streak() == 0 {
                    clear_compact_refusals();
                }
            } else if moved_total > 0 {
                gate.scanned(frame, crate::host::started(), moved_total as usize);
            }
        }
    } else if published_two_phase > 0 {
        gate.scanned(frame, crate::host::started(), published_two_phase);
    }
    drop(ready_stale);
    if crate::texheap::take_pooled_freed() {
        gate.notify_freed();
    }
    // Keep compaction copies paced behind `LARP_COPY_STREAM_MAX_FLYING` (at most
    // one compaction slice in flight at a time) so transient VRAM overhead stays bounded.
    if in_flight_now || ready_staged > 0 {
        if in_flight_now && copy_stream_max_flying() > 0 {
            note_copy_stream_flying_wait();
        }
        return;
    }
    let recovery_pass = crate::texheap::take_eviction_recovery_pending();
    let finished = crate::host::finished();
    let mut severe_frag_override = false;
    if !recovery_pass && !gate.ready(frame, finished, card_over) {
        if gate.refusal_streak() == 0 && gate.last_flight_done(finished) {
            if let Some([_, pooled, all, taken_all]) = crate::texheap::block_usage() {
                let taken = taken_all.saturating_sub(all.saturating_sub(pooled));
                let occupied = crate::texheap::compaction_occupied_bytes(
                    pooled,
                    taken,
                    crate::texheap::empty_spare_bytes(),
                );
                if crate::texheap::severe_fragmentation_for(occupied, taken) {
                    let count = crate::texheap::note_severe_frag_override();
                    if count == 1 {
                        tracing::info!(
                            free_mib = occupied.saturating_sub(taken) >> 20,
                            occupied_mib = occupied >> 20,
                            "mips: severe-fragmentation compaction override active (NS3-9.4 / b08df173)"
                        );
                    }
                    severe_frag_override = true;
                }
            }
        }
        if !severe_frag_override {
            if backoff_on && gate.refusal_streak() > 0 && frame < gate.retry_at() {
                crate::texheap::record_compact_backoff_skip(
                    gate.refusal_streak(),
                    gate.retry_at().saturating_sub(frame),
                );
            }
            return;
        }
    }
    let pass_started = std::time::Instant::now();
    let t0 = timings.as_ref().map(|_| pass_started);
    let Some([blocks, pooled, all, taken_all]) = crate::texheap::block_usage() else { return };
    if gate.note_block_count(blocks) {
        gate.notify_heap_freed();
        crate::texheap::set_compact_refusal_streak(0);
        clear_compact_refusals();
    }
    let t_usage = timings.as_ref().map(|_| std::time::Instant::now());
    if let (Some(tm), Some(a), Some(b)) = (timings.as_deref_mut(), t0, t_usage) {
        tm.compact_usage_us = b.duration_since(a).as_micros() as u64;
    }
    let taken = taken_all.saturating_sub(all.saturating_sub(pooled));
    let occupied = crate::texheap::compaction_occupied_bytes(pooled, taken, crate::texheap::empty_spare_bytes());
    if !recovery_pass
        && !crate::texheap::compaction_wanted_for(
            occupied,
            taken,
            crate::texheap::block_size(),
            card_over,
            ultra_low_vram,
        )
    {
        return;
    }
    let t_sparse_start = timings.as_ref().map(|_| std::time::Instant::now());
    let sparse_milli = if recovery_pass { 999 } else { sparse_milli_for(ultra_low_vram) };
    let sparse_cap = if recovery_pass { 1 } else { COMPACT_HEAPS };
    let Some((sparse, free)) = crate::texheap::sparse(sparse_milli, sparse_cap) else { return };
    let t_sparse_end = timings.as_ref().map(|_| std::time::Instant::now());
    if let (Some(tm), Some(a), Some(b)) = (timings.as_deref_mut(), t_sparse_start, t_sparse_end) {
        tm.compact_sparse_us = b.duration_since(a).as_micros() as u64;
    }
    let flight = crate::host::started();
    if sparse.is_empty() || free == 0 {
        gate.scanned(frame, flight, 0);
        return;
    }
    let (_, most_textures, _) = crate::texheap::compact_limits(card_over);
    let choose_cap = if card_over { CHOOSE_TIME_OVER } else { CHOOSE_TIME_NORMAL };
    let full_cap = if ultra_low_vram && card_over && leave_slices_enabled() {
        std::time::Duration::from_millis(4)
    } else {
        leave_slice_budget(card_over, leave_slices_enabled())
    };
    // Eviction recovery never falls back synchronously onto the render thread.
    if recovery_pass && mode == 3 {
        return;
    }
    // Default (`mode == 1` or `2`): offload `choose` + `place_moves` onto the
    // `BELOW_NORMAL` `larp-mip-compaction` worker and keep publish inline in `mips_send`.
    // `LARP_COMPACT_TEXTURES=sync` (`mode == 3`) restores inline placement.
    if mode != 3 {
        if maintenance::has_ready() {
            return;
        }
        if maintenance::submit(sparse.clone(), free, frame, card_over, most_textures, choose_cap, full_cap) {
            return;
        }
    }
    let Some(host) = crate::host::host() else { return };
    let t_choose_start = timings.as_ref().map(|_| std::time::Instant::now());

    // Step 1 (`choose`, locked): drop sparse kept textures and choose movable groups, skipping refusals.
    let in_flight = in_flight_compact_keys();
    let (candidates, evicted, evicted_resources) = {
        let Ok(mut guard) = MIPS.try_lock() else { return };
        let Some(m) = guard.as_mut() else { return };
        let refusals = COMPACT_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let mut cursor = CHOOSE_CURSOR.load(Relaxed);
        let candidates = choose(m, &sparse, frame, refusals.as_ref(), &in_flight, most_textures, choose_cap, &mut cursor);
        CHOOSE_CURSOR.store(cursor, Relaxed);
        (
            candidates,
            std::mem::take(&mut m.store.evicted),
            std::mem::take(&mut m.store.evicted_resources),
        )
    };
    if !evicted_resources.is_empty() {
        crate::host::retire_release(0, evicted_resources);
    }
    if !evicted.is_empty() {
        crate::host::reap_now(0, evicted);
    }
    let t_choose_end = timings.as_ref().map(|_| std::time::Instant::now());
    if let (Some(tm), Some(a), Some(b)) = (timings.as_deref_mut(), t_choose_start, t_choose_end) {
        tm.compact_choose_us = b.duration_since(a).as_micros() as u64;
    }
    if candidates.is_empty() {
        gate.scanned(frame, flight, 0);
        return;
    }

    // Step 2 (`place_moves`, UNLOCKED, bounded by remaining `RAVANA_LEAVE_SLICES` 1ms/2ms budget):
    // relocate via D3D12MA without holding `MIPS`.
    let Some(time_cap) = compaction_place_budget(full_cap, pass_started.elapsed(), card_over) else {
        gate.scanned(frame, flight, 0);
        return;
    };
    let slice_started = std::time::Instant::now();
    let placed = place_moves_with_free(host, candidates, frame, time_cap, card_over, free);
    let place_elapsed = slice_started.elapsed();
    LEAVE_LONGEST_US.fetch_max(place_elapsed.as_micros() as u64, Relaxed);
    if let Some(tm) = timings.as_deref_mut() {
        tm.compact_place_us = place_elapsed.as_micros() as u64;
    }
    if placed.is_empty() {
        let (p_moved, p_bytes, p_refused) = take_pending_compact_outcome();
        if backoff_on && p_refused > 0 {
            gate.scanned_with_refusals(frame, flight, p_moved as usize, p_bytes, p_refused, true);
            crate::texheap::set_compact_refusal_streak(gate.refusal_streak());
        } else {
            gate.scanned(frame, flight, p_moved as usize);
        }
        return;
    }

    // Step 3 (`stage_compact_copies`, re-locked non-blocking): stage Phase 1 GPU copies
    // while keeping `p.old` live; Phase 2 (`drain_completed_compact_swaps`) publishes
    // `p.new` once `finished() >= copy_sub` so no transient slot ever sees an uncopied texture.
    let t_pub_start = timings.as_ref().map(|_| std::time::Instant::now());
    let (stale, staged) = stage_compact_copies(placed);
    if staged == 0 {
        let (p_moved, p_bytes, p_refused) = take_pending_compact_outcome();
        if backoff_on {
            let prev_streak = gate.refusal_streak();
            gate.scanned_with_refusals(
                frame,
                flight,
                p_moved as usize,
                p_bytes,
                p_refused,
                true,
            );
            crate::texheap::set_compact_refusal_streak(gate.refusal_streak());
            if prev_streak > 0 && gate.refusal_streak() == 0 {
                clear_compact_refusals();
            }
        } else {
            gate.scanned(frame, flight, p_moved as usize);
        }
    }
    drop(stale);
    if let (Some(tm), Some(a)) = (timings.as_deref_mut(), t_pub_start) {
        tm.compact_publish_us = a.elapsed().as_micros() as u64;
    }
}

fn choose(
    m: &mut Mips,
    sparse: &[u64],
    frame: u64,
    refusals: Option<&Refusals>,
    in_flight: &crate::host::FastSet<usize>,
    max_candidates: usize,
    time_cap: std::time::Duration,
    cursor: &mut usize,
) -> Vec<CompactCandidate> {
    let rank = |heap: u64| if heap == 0 { None } else { sparse.iter().position(|&h| h == heap) };
    let dropped = m.store.drop_where(frame, |s| rank(s.hosted.heap()).is_some());
    COMPACTED[2].fetch_add(dropped, Relaxed);

    let len = m.slots.len();
    if len == 0 {
        *cursor = 0;
        return Vec::new();
    }
    let start = *cursor % len;
    let scan_cap = max_candidates.saturating_mul(2).max(16);
    let started = std::time::Instant::now();
    let mut groups: crate::host::FastMap<*const Hosted, CompactCandidate> = crate::host::FastMap::default();
    let mut blocked: crate::host::FastSet<*const Hosted> = crate::host::FastSet::default();
    let mut next_cursor = 0usize;
    for offset in 0..len {
        if offset != 0
            && (offset & 511) == 0
            && (groups.len() >= scan_cap || started.elapsed() >= time_cap)
        {
            next_cursor = (start + offset) % len;
            break;
        }
        let index = (start + offset) % len;
        let slot = &m.slots[index];
        let Some(r) = slot.record.as_ref() else { continue };
        let Some((_, _, hosted)) = r.shown.as_ref() else { continue };
        let Some(at) = rank(hosted.heap()) else { continue };
        let key = Arc::as_ptr(hosted);
        if in_flight.contains(&(key as usize))
            || refusals.is_some_and(|rf| rf.is_cooled(key as usize, frame))
        {
            blocked.insert(key);
            continue;
        }
        let movable = r.changes.is_empty()
            && hosted.settled()
            && r.loaded.as_ref().is_none_or(|l| l.objects == 0 && l.unsent.is_none() && l.sent);
        if !movable {
            blocked.insert(key);
            continue;
        }
        let handle = handle_of(index as u32, slot.generation);
        let entry = groups.entry(key).or_insert_with(|| CompactCandidate {
            rank: at,
            bytes: hosted.bytes().unwrap_or(0),
            hosted: hosted.clone(),
            name: r.shown_name,
            handles: Vec::new(),
        });
        // Reject groups whose handles disagree on `shown_name` (`26-mandy 2a6434426`).
        if entry.name != r.shown_name {
            blocked.insert(key);
            continue;
        }
        entry.handles.push(handle);
    }
    *cursor = next_cursor;
    let mut order: Vec<CompactCandidate> = groups
        .into_iter()
        .filter(|(key, g)| {
            !blocked.contains(key)
                && match g.name {
                    Some(name) => m
                        .store
                        .by_name
                        .get(&name)
                        .is_some_and(|s| Arc::ptr_eq(&s.hosted, &g.hosted) && s.users as usize == g.handles.len()),
                    None => g.handles.len() == 1,
                }
        })
        .map(|(_, g)| g)
        .collect();
    order.sort_by_key(|g| (g.rank, std::cmp::Reverse(g.bytes), g.handles.first().copied().unwrap_or(0)));
    order
}

/// Pure intra-pass oversize skip helper (`5060-lead` 4K-on-8GB finding): once a
/// `NoFit` refusal proves no denser hole can hold `bytes`, skip subsequent
/// `>= ceiling` candidates in the same pass without burning `most_refused = 8`
/// or escalating `COMPACT_REFUSAL_STREAK` to `512` frames.
#[inline]
const fn compact_should_skip_oversize(bytes: u64, no_fit_ceiling: u64) -> bool {
    bytes > 0 && no_fit_ceiling != u64::MAX && bytes >= no_fit_ceiling
}

fn place_moves_with_free(
    host: &crate::host::Host,
    candidates: Vec<CompactCandidate>,
    frame: u64,
    time_cap: std::time::Duration,
    card_over: bool,
    sparse_free: u64,
) -> Vec<PlacedMove> {
    let started = std::time::Instant::now();
    let mut placed = Vec::new();
    let mut newly_refused = Vec::new();
    let mut oom_refused = Vec::new();
    let (most_bytes, most_textures, most_refused) = crate::texheap::compact_limits(card_over);
    let (mut bytes, mut refused) = (0u64, 0u32);
    let mut no_fit_ceiling = u64::MAX;
    for g in candidates {
        let attempts = placed.len() + refused as usize;
        let stop_for_time = if time_cap.is_zero() {
            attempts > 0
        } else {
            started.elapsed() >= time_cap
        };
        if placed.len() >= most_textures
            || bytes >= most_bytes
            || refused >= most_refused
            || stop_for_time
        {
            break;
        }
        if compact_should_skip_oversize(g.bytes, no_fit_ceiling) {
            continue;
        }
        let Some(old) = g.hosted.made() else { continue };
        // Query real `GetDesc()` on the made texture so `MipLevels == 0` copies its full chain.
        let desc = unsafe { old.GetDesc() };
        let Some(count) = single_plane_subresources(&desc) else { continue };
        let Some((texture, size)) = crate::texheap::relocate(host, old) else {
            let was_oom = crate::texheap::take_last_relocate_oom();
            refused += 1;
            COMPACTED[3].fetch_add(1, Relaxed);
            let key = Arc::as_ptr(&g.hosted) as usize;
            if was_oom {
                oom_refused.push(key);
            } else {
                let kind = maintenance::classify_refusal(g.bytes, sparse_free, crate::heaps::device_lost());
                if kind == maintenance::RefusalKind::NoFit && g.bytes > 0 {
                    no_fit_ceiling = no_fit_ceiling.min(g.bytes);
                }
                newly_refused.push((key, kind));
            }
            continue;
        };
        if bytes.saturating_add(size) > most_bytes && !placed.is_empty() {
            drop(texture);
            newly_refused.push((Arc::as_ptr(&g.hosted) as usize, maintenance::RefusalKind::Rejected));
            continue;
        }
        let new = g.hosted.moved(texture, size);
        bytes = bytes.saturating_add(size);
        placed.push(PlacedMove {
            old: g.hosted,
            new,
            name: g.name,
            handles: g.handles,
            subresources: count,
            size,
        });
    }
    if refused > 0 {
        PENDING_PASS_REFUSED.fetch_add(refused, Relaxed);
    }
    if !newly_refused.is_empty()
        || !oom_refused.is_empty()
        || PENDING_CLEAR_REFUSALS.load(std::sync::atomic::Ordering::Acquire)
    {
        let mut guard = COMPACT_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let rf = guard.get_or_insert_with(Refusals::default);
        if PENDING_CLEAR_REFUSALS.swap(false, std::sync::atomic::Ordering::AcqRel) {
            rf.clear();
        }
        for (key, kind) in newly_refused {
            rf.record_kind(key, frame, kind);
        }
        if !oom_refused.is_empty() {
            let now = std::time::Instant::now();
            for key in oom_refused {
                rf.record_oom(key, now);
            }
        }
    }
    placed
}

fn placed_move_still_ok(m: &mut Mips, p: &PlacedMove) -> bool {
    p.handles.iter().all(|&handle| {
        record_in(&mut m.slots, handle).ok().is_some_and(|r| {
            r.changes.is_empty()
                && r.shown_name == p.name
                && r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &p.old))
                && r.loaded.as_ref().is_none_or(|l| l.objects == 0 && l.unsent.is_none() && l.sent)
        })
    }) && match p.name {
        Some(name) => m
            .store
            .by_name
            .get(&name)
            .is_some_and(|s| Arc::ptr_eq(&s.hosted, &p.old) && s.users as usize == p.handles.len()),
        None => p.handles.len() == 1,
    }
}

/// Phase 1 of two-phase compaction publish: verifies each placement under
/// `MIPS.try_lock()`, leaves `r.shown` / `m.store.by_name` / `texevents::Registry`
/// pointing at `p.old`, and enqueues ONLY `Op::Copy { compact: true }`.
/// Phase 2 ([`drain_completed_compact_swaps`]) swaps the registry once
/// `finished() >= copy_sub`, preventing 1-frame black dropouts on fresh/staged
/// descriptor slots (`SHOWED_NOTHING` hitting `Hold::Keep`).
fn stage_compact_copies(placed: Vec<PlacedMove>) -> (Vec<Arc<Hosted>>, usize) {
    if placed.is_empty() {
        return (Vec::new(), 0);
    }
    let mut in_flight = in_flight_compact_keys();
    let mut stale = Vec::new();
    let mut retire_old = Vec::new();
    let mut copy_ops = Vec::new();
    let mut to_stage = Vec::new();
    let frame = crate::frame::current();
    {
        let Ok(mut guard) = MIPS.try_lock() else {
            return (placed.into_iter().map(|p| p.new).collect(), 0);
        };
        let Some(m) = guard.as_mut() else {
            return (placed.into_iter().map(|p| p.new).collect(), 0);
        };
        for p in placed {
            let old_key = Arc::as_ptr(&p.old) as usize;
            if in_flight.contains(&old_key) || !placed_move_still_ok(m, &p) {
                stale.push(p.new);
                continue;
            }
            let copied = p.subresources > 0;
            if !copied {
                // Legacy non-virtual `!copied` fallback move (`121-cointosser` `t.made` rule):
                // swap `r.shown` / `m.store.by_name` immediately so subsequent uploads fill
                // the newest placement without waiting for an empty copy list.
                for &handle in &p.handles {
                    let Ok(r) = record_in(&mut m.slots, handle) else { continue };
                    let Some((first, shape, _)) = r.shown.clone() else { continue };
                    exchange(handle, r, first, shape.clone(), p.new.clone(), Vec::new());
                    r.shown = Some((first, shape, p.new.clone()));
                }
                if let Some(s) = p.name.and_then(|name| m.store.by_name.get_mut(&name))
                    && Arc::ptr_eq(&s.hosted, &p.old)
                {
                    s.hosted = p.new;
                }
                retire_old.push(p.old);
                continue;
            }
            in_flight.insert(old_key);
            copy_ops.push(Op::Copy {
                from: p.old.clone(),
                into: p.new.clone(),
                subresources: (0..p.subresources).map(|i| (i, i)).collect(),
                compact: true,
            });
            to_stage.push(PendingCompactSwap { placed: p, staged_frame: frame, copied });
        }
    }
    if !retire_old.is_empty() {
        crate::host::reap_now(0, retire_old);
    }
    let staged = to_stage.len();
    if !stale.is_empty() {
        COMPACT_TWO_PHASE[2].fetch_add(stale.len() as u64, Relaxed);
    }
    if staged > 0 {
        {
            let mut pending = PENDING_COMPACT_SWAPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.extend(to_stage);
            COMPACT_IN_FLIGHT.store(pending.len(), Ordering::Release);
        }
        COMPACT_TWO_PHASE[0].fetch_add(staged as u64, Relaxed);
        queue(copy_ops);
    }
    (stale, staged)
}

/// Phase 2 of two-phase compaction publish: drains entries whose Phase 1 GPU
/// copy submission has completed (`sent != 0 && finished() >= sent`), re-verifies
/// `placed_move_still_ok`, and swaps `r.shown`, `m.store.by_name`, and
/// `texevents::Registry` via `exchange(..., Vec::new())`.
/// Because `p.new.copied_before_any_reader()` is already `true`, every staged
/// and persistent slot flips immediately without `Hold::Keep` black dropouts.
fn drain_completed_compact_swaps() -> usize {
    if COMPACT_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let finished = crate::host::finished();
    let frame = crate::frame::current();
    let (ready_to_swap, expired) = {
        let Ok(mut pending) = PENDING_COMPACT_SWAPS.try_lock() else {
            return 0;
        };
        if pending.is_empty() {
            COMPACT_IN_FLIGHT.store(0, Ordering::Release);
            return 0;
        }
        let mut ready = Vec::new();
        let mut expired = Vec::new();
        let mut keep = Vec::with_capacity(pending.len());
        for entry in pending.drain(..) {
            if !entry.copied {
                ready.push(entry);
                continue;
            }
            match classify_pending_compact_swap(
                entry.placed.new.sent_submission(),
                finished,
                entry.staged_frame,
                frame,
            ) {
                CompactSwapDisposition::Ready => ready.push(entry),
                CompactSwapDisposition::Expired => expired.push(entry),
                CompactSwapDisposition::Pending => keep.push(entry),
            }
        }
        *pending = keep;
        COMPACT_IN_FLIGHT.store(pending.len(), Ordering::Release);
        (ready, expired)
    };
    if !expired.is_empty() {
        COMPACT_TWO_PHASE[2].fetch_add(expired.len() as u64, Relaxed);
        crate::host::reap_now(0, expired);
    }
    if ready_to_swap.is_empty() {
        return 0;
    }
    let mut stale: Vec<Arc<Hosted>> = Vec::new();
    let mut retire_old: Vec<Arc<Hosted>> = Vec::new();
    let mut moved_keys: Vec<usize> = Vec::new();
    let (mut moved, mut bytes) = (0u64, 0u64);
    {
        let Ok(mut guard) = MIPS.try_lock() else {
            // Do not discard completed GPU copies on transient `MIPS` lock contention;
            // re-queue for immediate promotion on the next submission.
            let mut pending = PENDING_COMPACT_SWAPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.extend(ready_to_swap);
            COMPACT_IN_FLIGHT.store(pending.len(), Ordering::Release);
            return 0;
        };
        let Some(m) = guard.as_mut() else {
            drop(guard);
            crate::host::reap_now(0, ready_to_swap);
            return 0;
        };
        for PendingCompactSwap { placed: p, .. } in ready_to_swap {
            if !placed_move_still_ok(m, &p) {
                stale.push(p.new);
                continue;
            }
            for &handle in &p.handles {
                let Ok(r) = record_in(&mut m.slots, handle) else { continue };
                let Some((first, shape, _)) = r.shown.clone() else { continue };
                exchange(handle, r, first, shape.clone(), p.new.clone(), Vec::new());
                r.shown = Some((first, shape, p.new.clone()));
            }
            if let Some(s) = p.name.and_then(|name| m.store.by_name.get_mut(&name))
                && Arc::ptr_eq(&s.hosted, &p.old)
            {
                s.hosted = p.new;
            }
            moved_keys.push(Arc::as_ptr(&p.old) as usize);
            retire_old.push(p.old);
            moved += 1;
            bytes = bytes.saturating_add(p.size);
        }
    }
    if !moved_keys.is_empty()
        && let Ok(mut rf_guard) = COMPACT_REFUSALS.try_lock()
        && let Some(rf) = rf_guard.as_mut()
    {
        for key in moved_keys {
            rf.remove(key);
        }
    }
    if moved > 0 {
        COMPACTED[0].fetch_add(moved, Relaxed);
        COMPACTED[1].fetch_add(bytes, Relaxed);
        COMPACT_TWO_PHASE[1].fetch_add(moved, Relaxed);
        PENDING_PASS_MOVED.fetch_add(moved, Relaxed);
        PENDING_PASS_MOVED_BYTES.fetch_add(bytes, Relaxed);
    }
    if !stale.is_empty() {
        COMPACT_TWO_PHASE[2].fetch_add(stale.len() as u64, Relaxed);
    }
    if !stale.is_empty() || !retire_old.is_empty() {
        crate::host::reap_now(0, (stale, retire_old));
    }
    moved as usize
}

/// Since start: `[textures_moved, bytes_moved, kept_dropped_from_sparse, moves_refused]`.
pub(crate) fn compacted() -> [u64; 4] {
    std::array::from_fn(|i| COMPACTED[i].load(Relaxed))
}

/// Since start: two-phase compaction counters `[staged, published, stale_or_expired]`.
pub(crate) fn compact_two_phase_stats() -> [u64; 3] {
    std::array::from_fn(|i| COMPACT_TWO_PHASE[i].load(Relaxed))
}

#[cfg(test)]
mod compaction_and_burst_tests {
    use super::{COMPACT_NEAR, burst_workers, compaction_pressure, parse_compact_mode};

    #[test]
    fn burst_workers_leave_capacity_for_gameplay_and_the_drain() {
        assert_eq!(burst_workers(1), 0);
        assert_eq!(burst_workers(2), 0);
        assert_eq!(burst_workers(4), 1);
        assert_eq!(burst_workers(6), 2);
        assert_eq!(burst_workers(12), 3);
        assert_eq!(burst_workers(64), 3);
    }

    #[test]
    fn heap_scans_require_pressure_or_an_explicit_override() {
        let target = 8u64 << 30;
        assert_eq!(compaction_pressure(None, false), None);
        assert_eq!(compaction_pressure(None, true), Some(false));
        assert_eq!(compaction_pressure(Some((target - COMPACT_NEAR, target)), false), None);
        assert_eq!(compaction_pressure(Some((target - COMPACT_NEAR + 1, target)), false), Some(false));
        assert_eq!(compaction_pressure(Some((target + 1, target)), false), Some(true));
        assert_eq!(compaction_pressure(Some((0, 1 << 20)), false), None);
    }

    #[test]
    fn per_texture_refusals_escalate_exponentially_and_reset_cleanly() {
        use super::{Refusals, maintenance::RefusalKind};

        let mut rf = Refusals::default();
        let mut f = 10u64;
        // NoFit escalates: 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 512.
        for wait in [16u64, 32, 64, 128, 256, 512, 512] {
            rf.record_kind_with_backoff(1, f, RefusalKind::NoFit, true);
            assert!(rf.is_cooled(1, f + wait - 1));
            assert!(!rf.is_cooled(1, f + wait));
            f += wait;
        }
        // Rejected escalates: 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 256.
        let mut g = 10u64;
        for wait in [8u64, 16, 32, 64, 128, 256, 256] {
            rf.record_kind_with_backoff(2, g, RefusalKind::Rejected, true);
            assert!(rf.is_cooled(2, g + wait - 1));
            assert!(!rf.is_cooled(2, g + wait));
            g += wait;
        }
        // Driver stays 0.
        rf.record_kind_with_backoff(3, 10, RefusalKind::Driver, true);
        assert!(!rf.is_cooled(3, 10));

        // Kill-switch off keeps flat 16 / 8 cooldowns.
        let mut flat = Refusals::default();
        for _ in 0..3 {
            flat.record_kind_with_backoff(1, 100, RefusalKind::NoFit, false);
            assert!(flat.is_cooled(1, 115));
            assert!(!flat.is_cooled(1, 116));
            flat.record_kind_with_backoff(2, 100, RefusalKind::Rejected, false);
            assert!(flat.is_cooled(2, 107));
            assert!(!flat.is_cooled(2, 108));
        }

        // Remove clears a relocated texture's streak (prevents ABA reuse poisoning).
        rf.remove(1);
        rf.record_kind_with_backoff(1, 2000, RefusalKind::NoFit, true);
        assert!(rf.is_cooled(1, 2015));
        assert!(!rf.is_cooled(1, 2016));

        // Clear resets all entries immediately (OOM / heap freed / significant free).
        rf.clear();
        assert!(!rf.is_cooled(1, 2000));
        assert!(!rf.is_cooled(2, g));

        // Pruning past 256 entries preserves active streaks and drops expired TTL entries.
        for k in 100..400usize {
            rf.record_kind_with_backoff(k, 100, RefusalKind::NoFit, true);
        }
        // All expired well past TTL at frame 1000.
        rf.record_kind_with_backoff(999, 1000, RefusalKind::NoFit, true);
        assert_eq!(rf.entries.len(), 1);
    }

    #[test]
    fn two_phase_compact_swap_waits_for_gpu_copy_completion_and_expires_unsent() {
        use super::{COMPACT_STALE_FRAMES, CompactSwapDisposition, classify_pending_compact_swap};

        // Unsent copy stays pending until `COMPACT_STALE_FRAMES` elapse.
        assert_eq!(classify_pending_compact_swap(0, 500, 100, 100), CompactSwapDisposition::Pending);
        assert_eq!(
            classify_pending_compact_swap(0, 500, 100, 100 + COMPACT_STALE_FRAMES - 1),
            CompactSwapDisposition::Pending
        );
        assert_eq!(
            classify_pending_compact_swap(0, 500, 100, 100 + COMPACT_STALE_FRAMES),
            CompactSwapDisposition::Expired
        );

        // Sent copy MUST NOT publish while `finished < sent` (even at `finished + 1 == sent`!).
        assert_eq!(classify_pending_compact_swap(500, 498, 100, 101), CompactSwapDisposition::Pending);
        assert_eq!(classify_pending_compact_swap(500, 499, 100, 101), CompactSwapDisposition::Pending);

        // Once GPU finishes the copy submission (`finished >= sent`), Phase 2 promotes immediately.
        assert_eq!(classify_pending_compact_swap(500, 500, 100, 102), CompactSwapDisposition::Ready);
        assert_eq!(classify_pending_compact_swap(500, 505, 100, 105), CompactSwapDisposition::Ready);
        // Even past `COMPACT_STALE_FRAMES`, a sent copy whose GPU submission is still finishing stays Pending (never drops).
        assert_eq!(
            classify_pending_compact_swap(500, 499, 100, 100 + COMPACT_STALE_FRAMES + 10),
            CompactSwapDisposition::Pending
        );
    }

    #[test]
    fn compaction_is_on_by_default_and_can_be_switched() {
        assert_eq!(parse_compact_mode(None), 1);
        assert_eq!(parse_compact_mode(Some("")), 1);
        assert_eq!(parse_compact_mode(Some(" 0 ")), 0);
        assert_eq!(parse_compact_mode(Some("OFF")), 0);
        assert_eq!(parse_compact_mode(Some("always")), 2);
        assert_eq!(parse_compact_mode(Some("sync")), 3);
    }

    #[test]
    fn sparse_milli_scales_on_ultra_low_vram() {
        assert_eq!(super::sparse_milli_for(false), 500);
        assert_eq!(super::sparse_milli_for(true), 700);
    }

    #[test]
    fn compaction_place_budget_respects_pre_pass_elapsed() {
        use std::time::Duration;
        use super::compaction_place_budget;

        let cap = Duration::from_millis(1);
        assert_eq!(
            compaction_place_budget(cap, Duration::from_micros(400), false),
            Some(Duration::from_micros(600))
        );
        // Normal proactive passes skip `place_moves` once pre-pass work already spent the slice.
        assert_eq!(compaction_place_budget(cap, cap, false), None);
        assert_eq!(compaction_place_budget(cap, Duration::from_millis(3), false), None);
        // Over-budget passes keep `Duration::ZERO` so one bounded attempt can still progress.
        assert_eq!(
            compaction_place_budget(Duration::from_millis(2), Duration::from_millis(3), true),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn copy_stream_flight_cap_defaults_to_three_and_paces_waits() {
        assert_eq!(super::parse_copy_stream_max_flying(None), 3);
        assert_eq!(super::parse_copy_stream_max_flying(Some("")), 3);
        assert_eq!(super::parse_copy_stream_max_flying(Some("0")), 0);
        assert_eq!(super::parse_copy_stream_max_flying(Some("5")), 5);
        assert_eq!(super::parse_copy_stream_max_flying(Some("bad")), 3);

        let before = super::copy_stream_flying_waits();
        let mut cap = super::CopyStreamFlightCap::new(3);
        assert!(cap.try_submit());
        assert!(cap.try_submit());
        assert!(cap.try_submit());
        assert!(!cap.try_submit());
        assert_eq!(super::copy_stream_flying_waits(), before + 1);
        cap.landed(1);
        assert!(cap.try_submit());

        let mut uncapped = super::CopyStreamFlightCap::new(0);
        for _ in 0..8 {
            assert!(uncapped.try_submit());
        }
    }

    #[test]
    fn compact_oom_backoff_waits_ten_seconds_and_tracker_handles_uncopied_double_moves() {
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let mut oom = super::CompactOomBackoff::default();
        oom.schedule(0x1234, t0);
        assert!(oom.is_cooling(0x1234, t0 + Duration::from_secs(9)));
        oom.drain_due(t0 + Duration::from_secs(9));
        assert!(oom.is_cooling(0x1234, t0 + Duration::from_secs(9)));
        oom.drain_due(t0 + Duration::from_secs(10));
        assert!(!oom.is_cooling(0x1234, t0 + Duration::from_secs(10)));

        // Legacy `!copied` move updates `made` immediately; double-move ignores stale first landing.
        let mut tracker = super::FallbackMadeTracker::new(10u32);
        let g1 = tracker.begin_move(20, false);
        assert_eq!(tracker.made, 20);
        let g2 = tracker.begin_move(30, true);
        assert_eq!(tracker.made, 20);
        assert!(!tracker.complete_move(g1, 20));
        assert_eq!(tracker.made, 20);
        assert!(tracker.complete_move(g2, 30));
        assert_eq!(tracker.made, 30);
    }
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_KEPT_CHECK").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
const DIFFERENCES_SAID: u64 = 8;
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) = check.expected.as_ref().and_then(|e| e.get(&(level, slice))) else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}

/// Small loaded textures (colour ramps, heightmaps, wind LUTs `<= 64 KiB` at level 0)
/// keep a CPU copy of level 0 (up to `8 MiB` total across all loaded handles) so
/// `level_image(handle, 0)` never forces a synchronous `Host::read_now()` GPU stall.
const LOADED_CPU_LEVEL0_MAX_BYTES: usize = 64 * 1024;
const LOADED_CPU_LEVEL0_BUDGET: usize = 8 * 1024 * 1024;
static LOADED_CPU_LEVEL0_USED: AtomicUsize = AtomicUsize::new(0);

struct CachedLevel0(CpuImage);

impl Drop for CachedLevel0 {
    fn drop(&mut self) {
        LOADED_CPU_LEVEL0_USED.fetch_sub(self.0.bytes.len(), Ordering::Relaxed);
    }
}

/// A loaded handle's own part of its record.
struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    field: bool,
    told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    objects: u32,
    /// Whether a resource object was ever created at this handle (`LARP_RAMP_KEEP` / `LARP_VIEW_KEEP`).
    had_object: bool,
    /// Optional detiled colour-ramp level 0 image (`LARP_RAMP_KEEP`).
    ramp: Option<crate::rampkeep::Ramp>,
    /// Original bytes, including tile padding that no GPU readback can supply.
    /// Discarded when a resource object can start changing the texture.
    row_prefix: Option<Arc<[u8]>>,
    /// Cached tight level-0 image for small loaded textures (`<= 64 KiB`) so
    /// [`level_image`] never blocks on synchronous `Host::read_now()`.
    cpu_level0: Option<CachedLevel0>,
    /// Its upload while the drain has not sent it ([`sent`]): where
    /// [`level_image`] reads its levels; and whether the drain has sent its
    /// upload and exchange (its texture is in its resting state from then).
    unsent: Option<Unsent>,
    sent: bool,
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
struct Unsent {
    /// Keeps the memory mapped and out of `UPLOAD_POOL` (`#4448`: cloned outside `MIPS` lock for `level_image`).
    buffer: Arc<crate::host::PooledUpload>,
    /// The mapping's start: the footprints' offsets are from there.
    base: *const u8,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: the mapping of a live upload buffer the card only reads; it is
// read under the handles' lock.
unsafe impl Send for Unsent {}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A handle for loaded texture `l`, its texture complete at once: the bytes
/// at `l.memory` are detiled here, on the calling thread, into upload
/// memory by the full layout of `l.desc` (the levels and places the texture
/// events take for the description, `crate::texevents::handle_shape`), and
/// their upload is queued for the next submission's drain; the handle shows
/// that texture from now on, and its level set never changes. The texture
/// rests in the shader-read and copy-source states
/// (`crate::texevents::Hosted::for_loaded`). Its range is noted for this
/// thread's place ([`placed_pages`]). Never 0.
pub(crate) static VIEWS_BEFORE_COPY: AtomicU64 = AtomicU64::new(0);
pub(crate) static UNLANDED_VIEWS: AtomicU64 = AtomicU64::new(0);

pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = larp_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0)
        .then(|| Arc::from(&bytes[..prefix_len]))
        .or_else(|| {
            let desc = &shape.as_deref()?.layout().desc;
            rows_start((desc.width, desc.height), bytes)
        });
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
        slot: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        virtual_state: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            had_object: false,
            ramp: None,
            row_prefix,
            cpu_level0: None,
            unsent: None,
            sent: false,
        })),
    };
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            if ahead_allowed_under(crate::commit_pressure::current()) {
                // Pre-create the placed host texture asynchronously on `larp-textures`
                // in parallel with CPU detiling so `Host::mips_send` finds it ready.
                crate::texevents::prewarm_texture(hosted.clone());
            } else {
                AHEAD_SKIPS.record_enqueue_critical();
            }
            let mips = shape.layout().desc.mips;
            let d = detile(shape, hosted, (0, mips), 0, bytes, false, None, LOADED_BYTES, false, false, None);
            let layout = shape.layout();
            let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
            let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
            if d.misplaced || missing > 0 {
                premise(PLACE, || {
                    format!(
                        "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                         where the layout puts them (size {:#x}): not uploaded",
                        l.size, layout.size
                    )
                });
            }
            if let Some(Op::Upload { buffer, copies, .. }) = &d.upload
                && let Some(loading) = record.loaded.as_mut()
            {
                // Retain tight level-0 bytes for small loaded textures (ramps/LUTs/heightmaps)
                // while already detiled in RAM so `level_image(..., 0)` avoids sync GPU readbacks.
                if let Some(mut lvl0) = plan(shape, hosted, 0) {
                    let tight_len = lvl0.parts.len()
                        .saturating_mul(lvl0.rows as usize)
                        .saturating_mul(lvl0.row_bytes as usize);
                    if tight_len > 0
                        && tight_len <= LOADED_CPU_LEVEL0_MAX_BYTES
                        && LOADED_CPU_LEVEL0_USED.load(Ordering::Relaxed).saturating_add(tight_len)
                            <= LOADED_CPU_LEVEL0_BUDGET
                        && upload_footprints(&mut lvl0.parts, copies).is_ok()
                    {
                        // SAFETY: `d.base` is valid while `d.upload` holds `buffer`.
                        let tight_bytes = unsafe { tight(d.base, &lvl0.parts, lvl0.rows, lvl0.row_bytes) };
                        let img = lvl0.image(tight_bytes);
                        LOADED_CPU_LEVEL0_USED.fetch_add(img.bytes.len(), Ordering::Relaxed);
                        loading.cpu_level0 = Some(CachedLevel0(img));
                    }
                }
                loading.unsent = Some(Unsent { buffer: buffer.clone(), base: d.base, copies: copies.clone() });
            }
            ops.extend(d.upload);
            ops.push(Op::Shows { handle: 0, hosted: hosted.clone() });
            record.shown = Some((0, shape.clone(), hosted.clone()));
        }
        _ => premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        }),
    }
    let handle = with_mips(|m| insert(m, record));
    if handle != HANDLE {
        // The handle has not been returned to the title yet, so no other thread
        // can reference or release it; publish its registry entry and ops under
        // `OPS.lock()` outside `MIPS.lock()` so `REGISTRY` never stalls `MIPS`.
        if let (Some(shape), Some(hosted)) = (&shape, &hosted)
            && let Some(Op::Shows { handle: h, .. }) = ops.last_mut()
        {
            *h = handle;
            let urgent = hosted.is_urgent();
            {
                let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
                crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone());
                queued.extend(ops);
                if urgent {
                    mark_urgent_pending();
                }
                OPS_PENDING.store(true, Ordering::Release);
            }
            wake_encoder();
        }
        NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    }
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// `LARP_RAMP_KEEP` ([`rampkeep`]): level 0 of loaded handle `handle` as a
/// plain image for the colour ramp, from `placed` (the whole placement, read
/// right after [`hand_out_loaded`], before any resource object can be asked
/// for); `format` is the title's format byte. Another format is only noted.
pub fn keep_ramp(handle: u64, format: u8, placed: &[u8]) {
    keep_ramp_in(crate::rampkeep::mode(), handle, format, placed);
}

/// [`keep_ramp`] with the switch at `mode`.
pub fn keep_ramp_in(mode: u8, handle: u64, format: u8, placed: &[u8]) {
    use crate::rampkeep::{Ev, Kept, Not, Ramp};
    if mode == crate::rampkeep::OFF {
        return;
    }
    let (ramp, kept) = if format != crate::rampkeep::FORMAT {
        (Ramp::OtherFormat, None)
    } else {
        let began = std::time::Instant::now();
        let key = with_mips(|m| record(m, handle).ok().map(|r| r.key));
        let shape = key.and_then(|key| crate::texevents::handle_shape(&key, 0));
        let image = shape
            .ok_or(Not::Shape)
            .and_then(|s| crate::rampkeep::level0(s.layout(), placed));
        let image = match image {
            Ok(image) => image,
            Err(Not::Large) => return crate::rampkeep::count(Ev::Large, 1),
            Err(Not::Shape) => return crate::rampkeep::count(Ev::Shape, 1),
        };
        crate::rampkeep::count(Ev::DetileUs, began.elapsed().as_micros() as u64);
        let len = image.bytes.len();
        let Some(kept) = Kept::new(image) else {
            return crate::rampkeep::count(Ev::OverMost, 1);
        };
        (Ramp::Image(kept), Some(len))
    };
    let set = with_mips(|m| {
        let Ok(r) = record(m, handle) else { return false };
        let Some(l) = r.loaded.as_mut().filter(|l| !l.had_object) else { return false };
        l.ramp = Some(ramp);
        true
    });
    if set && let Some(len) = kept {
        crate::rampkeep::count(crate::rampkeep::class(len), 1);
        crate::rampkeep::count(Ev::KeptBytes, len as u64);
    }
}

/// What [`keep_ramp`] has for loaded handle `handle`.
pub fn kept_ramp(handle: u64) -> crate::rampkeep::Answer {
    use crate::rampkeep::{Answer, Ramp};
    with_mips(|m| {
        match record(m, handle)
            .ok()
            .and_then(|r| r.loaded.as_ref())
            .and_then(|l| l.ramp.as_ref())
        {
            None => Answer::Nothing,
            Some(Ramp::OtherFormat) => Answer::OtherFormat,
            Some(Ramp::Image(k)) => Answer::Image(k.image()),
        }
    })
}

/// Whether a resource object was ever made at loaded handle `handle` (its
/// kept level-0 bytes are then not valid any more).
pub fn had_object(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.as_ref().is_some_and(|l| l.had_object)))
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The answer to an object asked for at a handle (`crate::resource`
/// `create_at_address`, device method 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object, as before.
    Mip,
    /// A loaded handle: an object whose texture is this one, in this
    /// resting state (a host resource state), pinning `Hosted` alive until
    /// `HostTexture` itself drops so `texheap::make::park` sees `refs == 1`.
    Loaded(ID3D12Resource, u32, std::sync::Arc<crate::texevents::Hosted>),
    /// Refused (said).
    Refused,
}

/// An object of description `words` in initial layout `layout` (the title's
/// barrier layout) asked for at `handle`. At a loaded handle the object
/// names the handle from here until [`object_gone`] (also when its texture
/// cannot be made: then it is gone here).
pub(crate) fn object_asked(handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                add(OBJECTS_ASKED, 1);
                premise(kind, || format!("a resource object asked for at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            add(OBJECTS_ASKED, 1);
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        // The description's layout word (11) names how the memory at the
        // address is tiled. The title leaves it 0 where the place named
        // one, in the place's own tracked path (`tex_create_d3d_resource`,
        // its description made with no swizzle allowed, RVA 0x0193_E066 / `rvadb::gpu::TEX_CREATE_D3D_RESOURCE_NOSWIZZLE_RVA`) and in
        // the promotion of a placed texture
        // (`tex_ensure_d3d_resource_at_address` RVA 0x056F_7FC0 / `rvadb::gpu::TEX_ENSURE_D3D_RESOURCE_AT_ADDRESS_RVA`): the object is
        // of the same texels, which the handle's texture holds detiled, so
        // a 0 there is the handle's own.
        let mut asked = crate::resource::placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {:x?}: refused",
                    r.key
                )
            });
            return Err(AtHandle::Refused);
        }
        // The layouts that write: render target, unordered access, depth
        // write, copy and resolve destination, and the queue-specific
        // unordered access and copy destination ones.
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) in layout {layout}, \
                     which writes"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, which has no texture: refused"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
            l.had_object = true;
            if matches!(l.ramp, Some(crate::rampkeep::Ramp::Image(_))) {
                l.ramp = None;
                crate::rampkeep::count(crate::rampkeep::Ev::DroppedObject, 1);
            }
        }
        hosted.mark_urgent();
        mark_urgent_pending();
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(answer) => return answer,
    };
    if has_pending() {
        wake_encoder();
    }
    // Made outside the handles' lock (the object names the handle already,
    // so it lives meanwhile).
    match hosted.texture(crate::texevents::Maker::Slot) {
        Some(texture) => {
            // The reference acquired above pins the record. Invalidate before
            // publishing the object, even if it starts in a read-only layout.
            with_mips(|m| {
                if let Ok(r) = record(m, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.row_prefix = None;
                    l.cpu_level0 = None;
                }
            });
            add(OBJECTS_MADE, 1);
            let rest = hosted.rest().0 as u32;
            AtHandle::Loaded(texture.clone(), rest, hosted)
        }
        None => {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, whose texture the host did not make: refused"));
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

/// The layer's object at loaded handle `handle` is gone (the title's last
/// Release landed, or the object was refused): it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return;
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The title mapped the layer's object at loaded handle `handle`: it is
/// given the handle, which faults where it is used as an address.
pub(crate) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("the resource object at loaded handle {handle:#x} was mapped: given the handle"));
}

/// A texture view (`view`) or object of the title's, of description `desc`,
/// at `address` in the streaming arena. A resource's texture there is a
/// loaded texture, at its handle; the title's kind-3 external allocations
/// are in the arena too and hold textures of their own at their address
/// (the video planes, the composed sets, the render targets made in them),
/// which no place
/// covers. So the premise is broken by a texture in a resource's physical
/// chunk: one already placed (a streamed final range,
/// `crate::streamed::placed`), or one this thread's place is making, which
/// is known only at its end ([`placed_arena_textures`]): the texture is
/// noted for this thread until then.
pub(crate) fn arena_texture(address: u64, view: bool, desc: &[u32; 14]) {
    if crate::finals::in_class(crate::finals::Class::Streamed, address as usize) {
        in_chunk(address, view, desc);
        return;
    }
    ARENA_NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() == ARENA_NOTED {
            n.pop_front();
        }
        n.push_back((address, view, *desc));
    });
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's physical chunks): the arena textures noted on this thread
/// since its last place that lie in one of them break the premise; the
/// notes go, whatever they were.
pub(crate) fn placed_arena_textures(chunks: &[(usize, usize)]) {
    let notes = ARENA_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    for (address, view, desc) in notes {
        let at = address as usize;
        if chunks.iter().any(|&(c, n)| at >= c && at - c < n) {
            in_chunk(address, view, &desc);
        }
    }
}

/// A texture of the title's in a resource's chunk ([`arena_texture`]).
/// Beside the premise's count, each kind and description is said the first
/// time it is seen, so a run names what the title makes there (the first
/// [`ARENA_SAID`] of them).
fn in_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let kind = if view { "view" } else { "object" };
    premise(ARENA, || format!("a texture {kind} at {address:#x}, in a resource's chunk, of description {desc:x?}"));
    let mut seen = ARENA_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < ARENA_SAID && seen.insert((view, *desc)) {
        tracing::debug!(
            "mip handles: a texture {kind} in a resource's chunk of a description not seen there before \
             (number {} of at most {ARENA_SAID} said): at {address:#x}, description {desc:x?}",
            seen.len()
        );
    }
}

/// How many distinct textures in a resource's chunk [`in_chunk`] says.
const ARENA_SAID: usize = 64;
static ARENA_SEEN: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// The arena textures a thread notes at most until its next place ends:
/// the oldest go first (a thread that never places, a view writer, holds
/// no more).
const ARENA_NOTED: usize = 256;

thread_local! {
    /// The arena textures not in a placed chunk made on this thread since
    /// its last place ended ([`arena_texture`]): address, view, description.
    static ARENA_NOTES: std::cell::RefCell<VecDeque<(u64, bool, [u32; 14])>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

/// Batched mip-handle sent marking for `Host::mips_send`: takes `MIPS` lock once for all
/// `handles` and offloads any dropped `Unsent` upload buffers to `larp-reaper`.
/// Loaded handles' levels are read on the card from here on ([`level_image`]),
/// and their upload memory goes.
pub(crate) fn sent_many(handles: &[u64]) {
    if handles.is_empty() {
        return;
    }
    let unsent: Vec<Unsent> = with_mips(|m| {
        let mut out = Vec::new();
        for &handle in handles {
            if let Ok(r) = record(m, handle)
                && let Some(l) = r.loaded.as_mut()
            {
                l.sent = true;
                if let Some(u) = l.unsent.take() {
                    out.push(u);
                }
            }
        }
        out
    });
    // Called off the submit thread via `reap_now`; drop `unsent` directly outside `MIPS`.
    drop(unsent);
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory while the drain has not sent its upload; else copied on
/// the card into a read-back buffer by a list of the layer's own on the
/// graphics queue, behind the upload, with a fence of its own, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let _zone = larp_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Cached(CpuImage),
        Upload(Arc<crate::host::PooledUpload>, *const u8, Plan),
        Card(Arc<Hosted>, Plan),
    }
    let got = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_ref() else {
            premise(OTHER_KIND, || format!("level_image({handle:#x}, {level}) of a mip handle"));
            return None;
        };
        if l.objects > 0 {
            premise(READ_OBJECT, || {
                format!("level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object")
            });
            return None;
        }
        if level == 0
            && let Some(cached) = l.cpu_level0.as_ref()
        {
            return Some(Got::Cached(cached.0.clone()));
        }
        let Some((_, shape, hosted)) = r.shown.clone() else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it has no texture"));
            return None;
        };
        let Some(mut plan) = plan(&shape, &hosted, level) else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it does not hold it"));
            return None;
        };
        match &l.unsent {
            Some(u) => {
                if let Err(sub) = upload_footprints(&mut plan.parts, &u.copies) {
                    premise(NOT_READ, || {
                        format!("level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled")
                    });
                    return None;
                }
                // Clone buffer handle and release `MIPS` lock before copying upload bytes (`#4448`).
                Some(Got::Upload(u.buffer.clone(), u.base, plan))
            }
            None if l.sent => Some(Got::Card(hosted, plan)),
            None => {
                premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it had no upload memory"));
                None
            }
        }
    })?;
    let (hosted, plan) = match got {
        Got::Cached(img) => {
            add(IMAGES_UPLOAD, 1);
            return Some(img);
        }
        Got::Upload(buffer, base, plan) => {
            // SAFETY: cloned `buffer` keeps the persistent upload mapping alive even if
            // the handle is sent or released; footprints name an immutable upload cut.
            // Uses AVX2 `MOVNTDQA` streaming loads (`W8C-4` `#6555`) for 8–13× faster WC reads!
            let bytes = unsafe { tight_upload(base, &plan.parts, plan.rows, plan.row_bytes) };
            drop(buffer);
            add(IMAGES_UPLOAD, 1);
            return Some(plan.image(bytes));
        }
        Got::Card(hosted, plan) => (hosted, plan),
    };
    let began = std::time::Instant::now();
    let read = crate::host::host().zip(hosted.made()).and_then(|(host, texture)| {
        host.read_now(texture, &plan.parts, plan.total, |bytes| {
            // SAFETY: `read_now` waited for this plan's copies. Only the
            // initialized row bytes of each footprint are read, never padding.
            unsafe { tight(bytes.as_ptr().cast(), &plan.parts, plan.rows, plan.row_bytes) }
        })
    });
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} could not be read back from the card"));
        return None;
    };
    add(IMAGES_CARD, 1);
    Some(plan.image(bytes))
}

/// Row-table byte length read directly from a 1-row-high loaded texture's
/// start (`W22C-4(b)`, `119-tempo a2392e2`).
#[inline]
pub fn rows_bytes(width: u32) -> usize {
    let k = width & 7;
    4 * (width >> (8 - k)) as usize * (0x100u32 >> k) as usize
}

/// Captures the row-table prefix for a 1-row-high loaded texture at placement
/// so later CPU reads skip synchronous 6–10 ms GPU readback stalls.
#[inline]
fn rows_start((width, height): (u32, u32), bytes: &[u8]) -> Option<Arc<[u8]>> {
    let len = rows_bytes(width);
    if height != 1 || len == 0 {
        return None;
    }
    bytes.get(..len).map(Arc::from)
}

/// Share the original row prefix if it covers the request (or the entire
/// placement, for a short texture). A resource object permanently invalidates
/// this snapshot even after its last Release. Readers keep their own reference.
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        let loaded = r.loaded.as_ref()?;
        if loaded.objects != 0 || loaded.had_object {
            return None;
        }
        let bytes = loaded.row_prefix.as_ref()?;
        (bytes.len() >= len.min(r.range.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller), for title code that
/// reads a texture's memory itself, with no layout object (`apps/larp`
/// `mips.rs` `rows_from_memory`): serves cached 1-row-high / `row_prefix`
/// bytes first (`W22C-4(b)`, `119-tempo a2392e2`), else rebuilds from
/// [`level_image`].
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = larp_tracy::zone!("mips: a loaded texture's memory rebuilt");
    if let Some(kept) = placed_row_prefix(handle, len) {
        return Some(kept.get(..len.min(kept.len()))?.to_vec());
    }
    let layout = with_mips(|m| match record(m, handle) {
        Ok(r) if r.loaded.is_some() => r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone()),
        _ => None,
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || format!("the memory of loaded handle {handle:#x} asked for: it has no texture"));
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d { i.bytes.get(..) } else { i.bytes.get(slice as usize * slice_bytes..) };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!("the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})")
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
struct Plan {
    parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    total: u64,
    rows: u32,
    row_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
}

impl Plan {
    fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
/// Reuses the 32-entry TLS offset-0 `GetCopyableFootprints` cache and patches
/// each slice's `Offset` (`04-jaxe 519df9f`, `MrEikka`, GPL-3.0-or-later).
fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let (mut f, r, rb, bytes) = footprint(d, sub)?;
        total = total.next_multiple_of(PLACEMENT);
        f.Offset = total;
        rows = r;
        row_bytes = rb;
        total = total.checked_add(bytes)?;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

/// Substitute the detiler's offsets and pitches without changing slice order (`#4448`).
fn upload_footprints(
    parts: &mut [(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
) -> Result<(), u32> {
    for (sub, footprint) in parts {
        *footprint = copies.iter().find(|c| c.0 == *sub).ok_or(*sub)?.1;
    }
    Ok(())
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
/// Like [`tight`], but optimized for Write-Combined (WC) D3D12 `UPLOAD` heap mappings
/// using AVX2 `MOVNTDQA` (`_mm256_stream_load_si256`, `W8C-4` `#6555`) — 8–13× faster
/// than cached `memcpy` reads from WC memory!
///
/// # Safety
/// `base` holds every footprint and remains readable for the duration of the call.
unsafe fn tight_upload(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    {
        if row_bytes >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { tight_upload_avx2(base, parts, rows, row_bytes) };
        }
    }
    unsafe { tight(base, parts, rows, row_bytes) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tight_upload_avx2(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    use std::arch::x86_64::{__m256i, _mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let total: usize = parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum();
    let mut out = vec![0u8; total];
    let mut dst_off = 0usize;
    // Ensure all prior WC stores to the upload heap are globally visible before streaming loads.
    _mm_mfence();
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        for row in 0..f.Footprint.Depth as usize * rows {
            let src = unsafe { base.add(f.Offset as usize + row * pitch) };
            let dst = unsafe { out.as_mut_ptr().add(dst_off) };
            let misalign = (src as usize) & 31;
            let head = if misalign == 0 { 0 } else { (32 - misalign).min(row_bytes) };
            if head > 0 {
                unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
            }
            let mut off = head;
            while off + 32 <= row_bytes {
                // SAFETY: `src.add(off)` is strictly 32-byte aligned inside WC upload mapping.
                let v = unsafe { _mm256_stream_load_si256(src.add(off).cast::<__m256i>()) };
                unsafe { _mm256_storeu_si256(dst.add(off).cast::<__m256i>(), v) };
                off += 32;
            }
            if off < row_bytes {
                unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), row_bytes - off) };
            }
            dst_off += row_bytes;
        }
    }
    out
}

unsafe fn tight(base: *const u8, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum());
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        let count = f.Footprint.Depth as usize * rows;
        let (count, bytes) = if pitch == row_bytes && count != 0 { (1, count * row_bytes) } else { (count, row_bytes) };
        for row in 0..count {
            // SAFETY: the caller holds the footprint. With no row padding its rows are contiguous.
            let from = unsafe { std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let noted: usize = merged.iter().map(|&(a, b)| b - a).sum();
    let pages: Vec<(usize, usize)> = merged
        .into_iter()
        .filter_map(|(a, b)| {
            let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
            (a < b).then_some((a, b))
        })
        .collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    add(SHARED_BYTES, (noted - given) as u64);
    pages
}

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
const UNKNOWN: usize = 0;
const STALE: usize = 1;
const OTHER_DESC: usize = 2;
const OUTSIDE: usize = 3;
const UNLANDED: usize = 4;
const PLACE: usize = 5;
const NO_CHANGE: usize = 6;
const OTHER_KIND: usize = 7;
const LAYOUT: usize = 8;
const MAPPED: usize = 9;
const ARENA: usize = 10;
const READ_OBJECT: usize = 11;
const NOT_READ: usize = 12;
const NOT_GIVEN: usize = 13;
const KEPT_UNNAMED: usize = 14;
const KEPT_OTHER_DESC: usize = 15;
const KEPT_READ: usize = 16;
const KEPT_DIFFERENT: usize = 17;
const KEPT_NO_BUDGET: usize = 18;
const PREMISES: usize = 19;
const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

// Per-frame counts (diagnostics builds).
const HANDED_WHOLE: usize = 0;
const HANDED_IN_PLACE: usize = 1;
const GROWN: usize = 2;
const SHRUNK: usize = 3;
const RELEASED: usize = 4;
const READS: usize = 5;
const READ_BYTES: usize = 6;
const DETILED_BYTES: usize = 7;
const CARD_COPIES: usize = 8;
#[cfg(feature = "diagnostics")]
const CARD_BYTES: usize = 9;
const VIEWS: usize = 10;
const VIEWS_DEVICE: usize = 11;
const EXCHANGED: usize = 12;
const SLOTS_REMADE: usize = 13;
const OBJECTS_ASKED: usize = 14;
const NO_UPLOAD: usize = 15;
const NOT_DETILED: usize = 16;
const LOADED_HANDED: usize = 17;
const LOADED_RELEASED: usize = 18;
const LOADED_BYTES: usize = 19;
const UNNAMED: usize = 20;
const OBJECTS_MADE: usize = 21;
const IMAGES_UPLOAD: usize = 22;
const IMAGES_CARD: usize = 23;
const WAIT_US: usize = 24;
const DISCARDED_BYTES: usize = 25;
const RESET_BYTES: usize = 26;
const SHARED_BYTES: usize = 27;
const OUTSIDE_ARENA: usize = 28;
const OUTSIDE_BYTES: usize = 29;
const NOTES_UNUSED: usize = 30;
const FROM_SHOWN: usize = 31;
const FROM_KEPT: usize = 32;
const NOT_FOUND: usize = 33;
const READS_SAVED: usize = 34;
const READ_BYTES_SAVED: usize = 35;
const KEPT_ENTERED: usize = 36;
const DROPPED: usize = 37;
const DROPPED_BYTES: usize = 38;
const SUPERSEDED: usize = 39;
const NOT_INDEXED: usize = 40;
const CHECK_COMPARED: usize = 41;
const CHECK_DIFFERENT: usize = 42;
const CHECK_UNCOMPARED: usize = 43;
const KEPT_BACK: usize = 44;
const COUNTS: usize = 45;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame; in every build the
/// premises found wrong since the start, when one of the counts moved since
/// the line last said them.
pub(crate) fn line(frames: f64) {
    let views_before_copy = VIEWS_BEFORE_COPY.swap(0, Relaxed);
    let unlanded_views = UNLANDED_VIEWS.swap(0, Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let (live, buffers) = with_mips(|m| (m.slots.iter().filter(|s| s.record.is_some()).count(), m.buffers.len()));
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, kept back (incomplete) {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[KEPT_BACK],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled at the place {:.2} MB; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        let (kept, kept_bytes, stored) = with_mips(|m| (m.store.kept_len(), m.store.kept_bytes, m.store.by_name.len()));
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                let heaps = crate::texheap::bytes().map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        (f.used + f.reserve()).saturating_sub(f.target()) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                stored - kept,
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    let ahead_skips = AHEAD_SKIPS.take();
    if ahead_skips.any() {
        tracing::info!(
            critical = ahead_skips.critical_total(),
            critical_enqueue = ahead_skips.critical_enqueue,
            critical_worker = ahead_skips.critical_worker,
            dropped = ahead_skips.dropped,
            settled = ahead_skips.settled,
            "mip handles: skipped speculative mip-ahead jobs under pressure or staleness"
        );
    }
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!(
            "mip handles: premises found wrong since the start (each said once): {}; \
             views_before_copy={views_before_copy} unlanded_views={unlanded_views}",
            all.join("; ")
        );
    } else if unlanded_views != 0 {
        tracing::info!("mip handles: views_before_copy={views_before_copy} unlanded_views={unlanded_views}");
    }
    log_virtual_mips();
}

/// `RAVANA_LEVEL_PACE` (`46-ravana db8b66a5`): frame-interval-driven level
/// streaming job scaler. Smoothly steps down background mip-job concurrency
/// in quarters (`4` -> `3` -> `2` -> `1`) when frame intervals rise past
/// `22 ms`, and recovers back toward `4` when frame intervals stay fast
/// (`<= 14 ms`). Default ON; disable with `RAVANA_LEVEL_PACE=0`.
pub mod level_pace {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::time::{Duration, Instant};

    /// Full pace: 4/4 quarters (100% of title job allowance).
    pub const FULL: u32 = 4;
    /// Slowest pace: 1/4 quarter (25%, always >= 1 job when `count > 0`).
    pub const MIN: u32 = 1;

    const SLOW_FRAME: Duration = Duration::from_millis(22);
    const FAST_FRAME: Duration = Duration::from_millis(14);
    const STEP_DOWN_COOLDOWN: Duration = Duration::from_millis(250);
    const STEP_UP_HOLD: Duration = Duration::from_millis(1500);

    static QUARTERS: AtomicU32 = AtomicU32::new(FULL);
    static LAST_STEP_MS: AtomicU64 = AtomicU64::new(0);
    static FAST_SINCE_MS: AtomicU64 = AtomicU64::new(0);
    static ORIGIN: OnceLock<Instant> = OnceLock::new();

    #[cfg(test)]
    fn parse_enabled(raw: Option<&str>) -> bool {
        !matches!(
            raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    }

    #[inline(always)]
    pub const fn enabled() -> bool {
        true
    }

    /// Initializes the monotonic origin for [`frame`].
    pub fn start() {
        let _ = ORIGIN.get_or_init(Instant::now);
    }

    /// Current pacing multiplier in quarters (`1..=4`).
    #[inline]
    pub fn quarters() -> u32 {
        if !enabled() {
            return FULL;
        }
        QUARTERS.load(Relaxed).clamp(MIN, FULL)
    }

    /// Pure state transition for [`frame`], testable without globals.
    pub(crate) fn step(
        quarters: u32,
        now_ms: u64,
        last_step_ms: u64,
        fast_since_ms: u64,
        interval: Duration,
    ) -> (u32, u64, u64) {
        let q = quarters.clamp(MIN, FULL);
        if interval >= SLOW_FRAME {
            if q > MIN && now_ms.saturating_sub(last_step_ms) >= STEP_DOWN_COOLDOWN.as_millis() as u64 {
                (q - 1, now_ms, 0)
            } else {
                (q, last_step_ms, 0)
            }
        } else if interval <= FAST_FRAME {
            if q >= FULL {
                (FULL, last_step_ms, 0)
            } else if fast_since_ms == 0 {
                (q, last_step_ms, now_ms.max(1))
            } else if now_ms.saturating_sub(fast_since_ms) >= STEP_UP_HOLD.as_millis() as u64 {
                (q + 1, now_ms, 0)
            } else {
                (q, last_step_ms, fast_since_ms)
            }
        } else {
            // Neutral band (14 ms .. 22 ms): hold current pace and reset recovery timer.
            (q, last_step_ms, 0)
        }
    }

    /// Records a presented frame timestamp and interval to update [`quarters`].
    pub fn frame(at: Instant, interval: Duration) {
        if !enabled() {
            return;
        }
        let origin = *ORIGIN.get_or_init(|| at);
        let now_ms = at.saturating_duration_since(origin).as_millis() as u64;
        let q = QUARTERS.load(Relaxed);
        let last_step = LAST_STEP_MS.load(Relaxed);
        let fast_since = FAST_SINCE_MS.load(Relaxed);
        let (next_q, next_step, next_fast) = step(q, now_ms, last_step, fast_since, interval);
        QUARTERS.store(next_q, Relaxed);
        LAST_STEP_MS.store(next_step, Relaxed);
        FAST_SINCE_MS.store(next_fast, Relaxed);
    }

    /// Scales a mip-job batch `count` by `quarters / 4`, keeping at least 1 when `count > 0`.
    #[inline]
    pub fn scaled(count: usize, quarters: u32) -> usize {
        if count == 0 {
            return 0;
        }
        let q = quarters.clamp(MIN, FULL) as usize;
        ((count * q).div_ceil(FULL as usize)).max(1)
    }

    /// Scales `count` using the active [`quarters`] pace.
    #[inline]
    pub fn scaled_now(count: usize) -> usize {
        scaled(count, quarters())
    }
}

#[cfg(test)]
mod paced_tests {
    use super::{
        MIPS_BACKLOG_CEILING, OpShape, choose_paced_cut, leave_slice_budget, level_pace,
        select_urgent_closure_mask,
    };
    use std::time::Duration;

    #[test]
    fn urgent_closure_extracts_only_urgent_dependencies_not_entire_backlog() {
        // 500 unrelated non-urgent Upload+Shows pairs followed by 1 urgent chain:
        // Upload(old=1000) -> Shows(handle=7, old=1000) -> Copy(1000 -> new=2000) -> Upload(2000) -> Shows(handle=7, new=2000, urgent=true)
        let mut shapes = Vec::new();
        for i in 1usize..=500 {
            shapes.push(OpShape::Write { into: i });
            shapes.push(OpShape::Shows { handle: 100 + i as u64, hosted: i, urgent: false });
        }
        let u0 = shapes.len();
        shapes.push(OpShape::Write { into: 1000 });
        // Insert an unrelated op in the middle of the urgent chain to verify selectivity.
        shapes.push(OpShape::Write { into: 9999 });
        let u1 = shapes.len();
        shapes.push(OpShape::Shows { handle: 7, hosted: 1000, urgent: false });
        let u2 = shapes.len();
        shapes.push(OpShape::Copy { from: 1000, into: 2000 });
        let u3 = shapes.len();
        shapes.push(OpShape::Write { into: 2000 });
        let u4 = shapes.len();
        shapes.push(OpShape::Shows { handle: 7, hosted: 2000, urgent: true });

        let (mask, count) = select_urgent_closure_mask(&shapes);
        assert_eq!(count, 5, "only the 5 ops in the urgent transitive closure should be extracted");
        for (i, &taken) in mask.iter().enumerate() {
            let expected = i == u0 || i == u1 || i == u2 || i == u3 || i == u4;
            assert_eq!(taken, expected, "unexpected selection at index {i}");
        }
    }

    #[test]
    fn choose_paced_cut_aligns_shows_respects_frame_budget_and_bypasses_loaded() {
        // Empty queue returns 0.
        assert_eq!(choose_paced_cut(0, |_| false, 0, 0, 256, 512), 0);
        // Pacing disabled (`sub_budget == 0`) drains everything.
        assert_eq!(choose_paced_cut(1500, |_| false, 0, 512, 0, 512), 1500);
        // Under budget drains all.
        assert_eq!(choose_paced_cut(120, |i| i % 2 == 1, 0, 0, 256, 512), 120);
        // Burst cuts at `Op::Shows` boundary (odd indices are `Shows`, so cut is even).
        // `want = 256`, `is_shows(255) == true` -> exact cut 256.
        assert_eq!(choose_paced_cut(1800, |i| i % 2 == 1, 0, 0, 256, 512), 256);
        // If `is_shows(255) == false` and `is_shows(256) == true`, advances to 257.
        assert_eq!(choose_paced_cut(1800, |i| i % 3 == 2, 0, 0, 256, 512), 258);
        // Frame budget exhausted defers non-urgent ops to next frame.
        assert_eq!(choose_paced_cut(1000, |i| i % 2 == 1, 0, 512, 256, 512), 0);
        // Urgent object-backed handle at index 9 (`last_urgent_end = 10`) bypasses frame cap immediately.
        assert_eq!(choose_paced_cut(1000, |i| i % 2 == 1, 10, 512, 256, 512), 10);
        // 4,500-op streaming burst stays paced under the 8192 safety ceiling.
        assert_eq!(choose_paced_cut(4500, |i| i % 2 == 1, 0, 0, 256, 512), 256);
        // Backlog past safety ceiling drains excess even when frame budget is full.
        assert_eq!(
            choose_paced_cut(MIPS_BACKLOG_CEILING + 300, |i| i % 2 == 1, 0, 512, 256, 512),
            300
        );
    }

    #[test]
    fn cap_cut_for_gpu_detile_keeps_batches_within_pack_budget() {
        let mib = 1024 * 1024u64;
        // [20M, Shows, 20M, Shows] with 32M budget cuts cleanly right before second 20M op.
        let sizes = [20 * mib, 0, 20 * mib, 0];
        assert_eq!(super::cap_cut_for_gpu_detile(4, |i| sizes[i], 32 * mib), 2);
        // [48M, Shows] exceeds 32M alone, so first op still advances without stalling.
        let single_big = [48 * mib, 0];
        assert_eq!(super::cap_cut_for_gpu_detile(2, |i| single_big[i], 32 * mib), 2);
        // Two 16M ops plus trailing Shows fit together inside 32M (exact boundary).
        let exact = [16 * mib, 0, 16 * mib, 0];
        assert_eq!(super::cap_cut_for_gpu_detile(4, |i| exact[i], 32 * mib), 4);
        // 512-byte SCRATCH_ALIGN padding pushes 16M + 16M + 1B past 32M.
        let padded = [16 * mib - 1, 16 * mib + 1];
        assert_eq!(super::cap_cut_for_gpu_detile(2, |i| padded[i], 32 * mib), 1);
        // Disabled / zero cut passthrough.
        assert_eq!(super::cap_cut_for_gpu_detile(0, |_| 64 * mib, 32 * mib), 0);
        assert_eq!(super::cap_cut_for_gpu_detile(4, |_| 64 * mib, 0), 4);
    }

    #[test]
    fn try_take_paced_returns_none_immediately_when_ops_locked() {
        use super::{OPS, OPS_PENDING, try_take_paced};
        use std::sync::atomic::Ordering;
        let prev_pending = OPS_PENDING.swap(true, Ordering::AcqRel);
        let guard = OPS.lock().unwrap_or_else(|e| e.into_inner());
        let start = std::time::Instant::now();
        let got = std::thread::spawn(try_take_paced).join().unwrap();
        let elapsed = start.elapsed();
        assert!(got.is_none(), "expected None when OPS mutex is held");
        assert!(
            elapsed < Duration::from_millis(50),
            "try_take_paced should not block on OPS (took {elapsed:?})"
        );
        assert!(
            OPS_PENDING.load(Ordering::Acquire),
            "OPS_PENDING must remain set when try_take_paced returns None"
        );
        drop(guard);
        let drained = try_take_paced();
        assert!(drained.is_some());
        assert!(!OPS_PENDING.load(Ordering::Acquire));
        OPS_PENDING.store(prev_pending, Ordering::Release);
    }

    #[test]
    fn ravana_level_pace_and_leave_slices_step_cleanly() {
        assert_eq!(leave_slice_budget(false, false), Duration::from_millis(1));
        assert_eq!(leave_slice_budget(true, false), Duration::from_millis(1));
        assert_eq!(leave_slice_budget(false, true), Duration::from_millis(1));
        assert_eq!(leave_slice_budget(true, true), Duration::from_millis(2));

        // Level pace steps down on slow frames after 250ms cooldown, recovers after 1500ms of fast frames.
        let (q, step, fast) = level_pace::step(4, 300, 0, 0, Duration::from_millis(25));
        assert_eq!((q, step, fast), (3, 300, 0));
        // Cooldown prevents instant double drop.
        let (q, step, fast) = level_pace::step(q, 400, step, fast, Duration::from_millis(30));
        assert_eq!((q, step, fast), (3, 300, 0));
        // After cooldown, steps down again to 2.
        let (q, step, fast) = level_pace::step(q, 600, step, fast, Duration::from_millis(30));
        assert_eq!((q, step, fast), (2, 600, 0));
        // Fast frame starts recovery timer, holds until 1500ms elapsed.
        let (q, step, fast) = level_pace::step(q, 1000, step, fast, Duration::from_millis(10));
        assert_eq!((q, fast), (2, 1000));
        let (q, _, _) = level_pace::step(q, 2600, step, fast, Duration::from_millis(10));
        assert_eq!(q, 3);
        // Scaling always returns >= 1 for positive counts.
        assert_eq!(level_pace::scaled(0, 1), 0);
        assert_eq!(level_pace::scaled(1, 1), 1);
        assert_eq!(level_pace::scaled(8, 2), 4);
        assert_eq!(level_pace::scaled(8, 4), 8);
    }

    #[test]
    fn footprint_tls_cache_inserts_and_evicts_round_robin() {
        use super::{FOOTPRINT_TLS_SLOTS, FootprintCache, FootprintKey};
        use windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT;

        let mut cache = FootprintCache::new();
        let mk = |w: u64| FootprintKey {
            dimension: 3,
            width: w,
            height: 64,
            depth_or_array: 1,
            mip_levels: 1,
            format: 71,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
            sub: 0,
        };
        for i in 0..(FOOTPRINT_TLS_SLOTS as u64 + 4) {
            cache.put(mk(i), (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 16, 256, i + 1));
        }
        assert_eq!(cache.entries.len(), FOOTPRINT_TLS_SLOTS);
        assert!(cache.get(mk(0)).is_none(), "oldest slot overwritten round-robin");
        assert_eq!(cache.get(mk(FOOTPRINT_TLS_SLOTS as u64 + 3)).map(|v| v.3), Some(FOOTPRINT_TLS_SLOTS as u64 + 4));
    }

    #[test]
    fn packed_rows_keep_depth_planes_and_skip_padding_between_rows() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT};

        let footprint = |offset, pitch, depth| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: depth, ..Default::default() },
        };
        let parts = [(2, footprint(1, 2, 2)), (6, footprint(10, 3, 1))];
        let mapped = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 10, 0, 11, 12];
        // SAFETY: the two footprints occupy bytes 1..9 and 10..15 in mapped.
        let image = unsafe { super::tight(mapped.as_ptr(), &parts, 2, 2) };
        assert_eq!(image, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    #[test]
    fn spill_trim_request_drains_once_outside_lock() {
        super::SPILL_TRIM_PENDING.store(false, std::sync::atomic::Ordering::Release);
        let mut ran = 0usize;
        assert!(!super::drain_spill_trim(|| ran += 1));
        assert_eq!(ran, 0);
        super::request_spill_trim();
        super::request_spill_trim();
        assert!(super::drain_spill_trim(|| ran += 1));
        assert_eq!(ran, 1);
        assert!(!super::drain_spill_trim(|| ran += 1));
    }

    #[test]
    fn prune_override_backups_drops_dead_weak_entries() {
        use std::sync::Arc;
        use crate::texevents::Hosted;

        let live = Hosted::dummy_for_test();
        let backup = Hosted::dummy_for_test();
        let backup_weak = Arc::downgrade(&backup);
        let key = Arc::as_ptr(&live) as usize;
        super::with_mips(|m| {
            m.overridden.insert(key, (Arc::downgrade(&live), super::Content { path: 1, index: 2 }, 3, Some(backup)));
            super::HAS_OVERRIDDEN.store(true, std::sync::atomic::Ordering::Release);
        });
        assert_eq!(super::prune_override_backups(), 0);
        assert!(backup_weak.upgrade().is_some());
        drop(live);
        assert_eq!(super::prune_override_backups(), 1);
        assert!(backup_weak.upgrade().is_none());
        assert_eq!(super::prune_override_backups(), 0);
    }

    #[test]
    fn read_slabs_tiered_dirty_len_reuse_and_pressure_eviction() {
        use super::read_slabs::{BUCKET_CAPS, Policy, PoolState, bucket_for_cap, bucket_for_len, policy_for};

        assert_eq!(bucket_for_len(64 << 10), Some(0));
        assert_eq!(bucket_for_len(256 << 10), Some(0));
        assert_eq!(bucket_for_len((256 << 10) + 1), Some(1));
        assert_eq!(bucket_for_len(4 << 20), Some(2));
        assert_eq!(bucket_for_len(5 << 20), Some(3));
        assert_eq!(bucket_for_len(12 << 20), Some(4));
        assert_eq!(bucket_for_len((16 << 20) + 1), None);
        for (i, &cap) in BUCKET_CAPS.iter().enumerate() {
            assert_eq!(bucket_for_cap(cap), Some(i));
        }
        assert_eq!(bucket_for_cap(12345), None);

        const GB: u64 = 1 << 30;
        const MB: u64 = 1 << 20;
        assert_eq!(policy_for(Some(8 * GB), Some((10 * GB, 32 * GB)), None), Policy::CALM);
        assert_eq!(policy_for(Some(1500 * MB), Some((10 * GB, 32 * GB)), None), Policy::TIGHT);
        assert_eq!(policy_for(Some(512 * MB), Some((10 * GB, 32 * GB)), None), Policy::CRITICAL);
        assert_eq!(policy_for(Some(8 * GB), Some((31 * GB + 512 * MB, 32 * GB)), None), Policy::CRITICAL);
        assert_eq!(policy_for(Some(8 * GB), Some((10 * GB, 32 * GB)), Some((7500 * MB, 8000 * MB, 600 * MB))), Policy::TIGHT);
        assert_eq!(policy_for(Some(8 * GB), Some((10 * GB, 32 * GB)), Some((8100 * MB, 8000 * MB, 600 * MB))), Policy::CRITICAL);

        // Burst reuse of dirty slab returns exact dirty_len and skips VirtualFree.
        let mut st = PoolState::new();
        let mut dropped = Vec::new();
        let mut buf = vec![0u8; BUCKET_CAPS[0]].into_boxed_slice();
        buf[..1024].fill(0xAB);
        assert!(st.push_dirty(0, buf, 1024, 100, &mut dropped));
        assert_eq!(st.idle_bytes, BUCKET_CAPS[0]);
        assert!(dropped.is_empty());
        let (reused, dirty_len) = st.pop_for_acquire(0).expect("dirty burst reuse");
        assert_eq!(dirty_len, 1024);
        assert_eq!(st.idle_bytes, 0);
        assert!(reused[1024..].iter().all(|&b| b == 0));

        // Ready slabs are preferred LIFO, and pressure/idle relax evicts cleanly.
        st.store_ready(0, vec![0u8; BUCKET_CAPS[0]].into_boxed_slice(), 100, &mut dropped);
        st.store_ready(1, vec![0u8; BUCKET_CAPS[1]].into_boxed_slice(), 200, &mut dropped);
        assert_eq!(st.idle_bytes, BUCKET_CAPS[0] + BUCKET_CAPS[1]);
        st.relax(15_150, Policy::CALM, &mut dropped);
        assert_eq!(dropped.len(), 1);
        assert_eq!(st.idle_bytes, BUCKET_CAPS[1]);
        dropped.clear();
        st.relax(15_150, Policy::CRITICAL, &mut dropped);
        assert_eq!(dropped.len(), 1);
        assert_eq!(st.idle_bytes, 0);
    }

    #[test]
    fn read_slabs_acquire_release_zeroes_only_dirty_prefix_and_preserves_zero_invariant() {
        use super::read_slabs;
        let len = 4096usize;
        let (p1, l1, c1) = read_slabs::acquire(len);
        assert_eq!(l1, len);
        assert!(c1 >= len);
        // SAFETY: `p1` owns `c1` bytes from `read_slabs::acquire`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(p1, l1);
            assert!(s.iter().all(|&b| b == 0));
            s.fill(0x5A);
            read_slabs::release(p1, l1, c1);
        }
        let (p2, l2, c2) = read_slabs::acquire(len * 2);
        assert_eq!(l2, len * 2);
        // SAFETY: `p2` owns `c2` bytes from `read_slabs::acquire`.
        unsafe {
            let s = std::slice::from_raw_parts(p2, l2);
            assert!(s.iter().all(|&b| b == 0), "recycled buffer must be zeroed across full requested len");
            read_slabs::release(p2, l2, c2);
        }
    }

    #[test]
    fn thin_heap_sweep_throttles_1s_and_selects_thinnest_kept_only_heaps() {
        use super::{KeptHeapPiece, ThinHeapSweep, select_thin_heaps};
        use crate::cardmem::Figures;
        use crate::texheap::DrainBlock;
        const MIB: u64 = 1 << 20;

        let mut sweep = ThinHeapSweep::default();
        let ok = Figures { budget: 8 << 30, system: 8 << 30, used: 8 << 30 };
        assert_eq!(sweep.due(ok, || panic!("at budget must not sweep")), None);
        let over = Figures { budget: 8 << 30, system: 8 << 30, used: (8 << 30) + MIB };
        assert_eq!(sweep.due(over, || 500), Some(MIB));
        assert_eq!(sweep.due(over, || 1_499), None);
        assert_eq!(sweep.due(over, || 1_500), Some(MIB));

        let blk = 32 * MIB;
        let blocks = [
            DrainBlock { pool: 0, heap: 1, taken: 20 * MIB, block_size: blk },
            DrainBlock { pool: 3, heap: 2, taken: 4 * MIB, block_size: blk },
            DrainBlock { pool: 0, heap: 3, taken: MIB, block_size: blk }, // partially live -> excluded
            DrainBlock { pool: 1, heap: 4, taken: 6 * MIB, block_size: blk },
        ];
        let kept = [
            KeptHeapPiece { since: 10, protected_seg: false, heap: 1, bytes: 20 * MIB },
            KeptHeapPiece { since: 11, protected_seg: false, heap: 2, bytes: MIB },
            KeptHeapPiece { since: 12, protected_seg: false, heap: 3, bytes: MIB / 2 },
            KeptHeapPiece { since: 13, protected_seg: true, heap: 4, bytes: 6 * MIB },
            KeptHeapPiece { since: 14, protected_seg: false, heap: 2, bytes: 3 * MIB },
        ];
        // Need 1 block -> picks thinnest kept-only heap (heap 2: 4 MiB = entries 11 & 14).
        let mut selected = Vec::new();
        let rejected = select_thin_heaps(blocks, kept, blk, |_| true, |s, p| selected.push((s, p)));
        assert_eq!(rejected, 0);
        assert_eq!(selected, vec![(11, false), (14, false)]);

        // Need >1 block -> picks heap 2 then heap 4 (6 MiB = protected entry 13).
        selected.clear();
        let rejected = select_thin_heaps(blocks, kept, blk + 1, |_| true, |s, p| selected.push((s, p)));
        assert_eq!(rejected, 0);
        assert_eq!(selected, vec![(11, false), (14, false), (13, true)]);

        // Rejected drain on heap 2 falls through to heap 4 and counts 1 refusal.
        selected.clear();
        let rejected = select_thin_heaps(blocks, kept, blk, |b| b.heap != 2, |s, p| selected.push((s, p)));
        assert_eq!(rejected, 1);
        assert_eq!(selected, vec![(13, true)]);
    }

    #[test]
    fn kept_soft_floor_and_critical_commit_ahead_skip_guards() {
        use super::{
            AheadEnqueue, AheadSkipCounters, KEPT_SOFT_FLOOR, ahead_allowed_under,
            decide_ahead_enqueue, filter_prewarm_batch, kept_soft_floor,
        };
        use crate::commit_pressure::CommitPressure;

        assert_eq!(kept_soft_floor(64 << 20, false), KEPT_SOFT_FLOOR);
        assert_eq!(kept_soft_floor(8 << 20, false), 8 << 20);
        assert_eq!(kept_soft_floor(0, false), 0);
        assert_eq!(kept_soft_floor(64 << 20, true), 0);

        assert!(ahead_allowed_under(CommitPressure::Normal));
        assert!(ahead_allowed_under(CommitPressure::Tight));
        assert!(!ahead_allowed_under(CommitPressure::Critical));

        assert_eq!(decide_ahead_enqueue(false, CommitPressure::Normal), AheadEnqueue::Queued);
        assert_eq!(decide_ahead_enqueue(false, CommitPressure::Tight), AheadEnqueue::Queued);
        assert_eq!(decide_ahead_enqueue(false, CommitPressure::Critical), AheadEnqueue::CriticalPressure);
        assert_eq!(decide_ahead_enqueue(true, CommitPressure::Critical), AheadEnqueue::Settled);

        // Batch filter cancels all under Critical and filters stale/settled under Normal.
        let counters = AheadSkipCounters::new();
        let crit = filter_prewarm_batch(vec![1u32, 2, 3], CommitPressure::Critical, |_| false, |_| false, &counters);
        assert!(crit.is_empty());
        let norm = filter_prewarm_batch(
            vec![10u32, 20, 30],
            CommitPressure::Normal,
            |&x| x == 20,
            |&x| x == 10,
            &counters,
        );
        assert_eq!(norm, vec![30]);
        let snap = counters.take();
        assert_eq!(snap.critical_worker, 3);
        assert_eq!(snap.dropped, 1);
        assert_eq!(snap.settled, 1);
        assert!(snap.any());
        assert!(!counters.take().any());
    }

    #[test]
    fn completion_masks_count_each_requested_piece_once() {
        use super::{PieceMasks, level_mask, mark_pieces, missing_in_range};
        use std::collections::BTreeSet;

        let mut done = PieceMasks::new();
        let mut reference = BTreeSet::new();
        // Cross the inline 4-slice limit with a gap, then fill holes out of order.
        for batch in [
            &[(15, 3), (15, 3), (0, 0), (1, 2)][..],
            &[(0, 5), (15, 5), (1, 5), (7, 0)],
            &[(0, 4), (15, 1), (15, 2), (15, 0), (15, 4)],
        ] {
            mark_pieces(&mut done, batch.iter().copied());
            reference.extend(batch.iter().copied());
            for slices in [1, 4, 5, 6, 7] {
                for levels in [(0, 16), (15, 16), (1, 7), (0, 1), (7, 7), (16, 20), (5, 3)] {
                    let missing = (levels.0..levels.1)
                        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
                        .filter(|piece| !reference.contains(piece))
                        .count();
                    assert_eq!(missing_in_range(&done, levels, slices), missing);
                }
            }
        }
        assert_eq!(missing_in_range(&done, (15, 16), 6), 0);
        assert_eq!(level_mask((15, u32::MAX)), 1 << 15);
        assert_eq!(level_mask((16, u32::MAX)), 0);

        // Verify 2048-slice spill and invalid level guard without resizing for out-of-range slices.
        done.clear();
        assert!(done.is_empty());
        const SLICES: u32 = 2048;
        mark_pieces(&mut done, [(16, 0), (u32::MAX, 0)]);
        assert!(done.is_empty());
        let pieces = (0..SLICES).rev().flat_map(|s| [(0, s), (1, s), (0, s)]);
        mark_pieces(&mut done, pieces.filter(|&p| p != (1, 64)));
        assert_eq!(done.len(), SLICES as usize);
        assert_eq!(missing_in_range(&done, (0, 2), SLICES), 1);
        mark_pieces(&mut done, [(1, 64)]);
        assert_eq!(missing_in_range(&done, (0, 2), SLICES), 0);
        assert_eq!(
            missing_in_range(&done, (0, u32::MAX), SLICES),
            (u32::MAX as usize - 2) * SLICES as usize
        );
    }

    #[test]
    fn full_read_repairs_an_incomplete_initial_texture_at_the_expected_base() {
        use super::{Change, Hashes, Kind, PieceMasks, Range, Record, missing_pieces, read_levels, record_pieces};
        use std::collections::{BTreeMap, VecDeque};

        for slices in [1u32, 2] {
            let key = [3, 0, 0, 0, 64, 0, 64, (7 << 16) | slices, 28, 1, 0, 1, 0, 0];
            let Some(shape) = crate::texevents::handle_shape(&key, 0) else { return };
            let layout = shape.layout();
            let levels = layout.desc.mips;
            let bytes = layout.size as usize;
            let delta = (1, 3);
            let mut r = Record {
                range: Range {
                    kind: Kind::InPlace,
                    texinfo: 0,
                    class: 0,
                    desc: key,
                    first: 1,
                    size: layout.size,
                    cpu_read: false,
                    shifted: false,
                    content: None,
                    slot: None,
                },
                key,
                shown: None,
                shown_name: None,
                shown_whole: false,
                shown_hashes: None,
                target: 1,
                changes: VecDeque::from([Change {
                    id: 1,
                    first: 1,
                    new: delta,
                    shape: Some(shape.clone()),
                    hosted: None,
                    open: 1,
                    issued: true,
                    done: PieceMasks::new(),
                    name: None,
                    found: false,
                    found_hashes: None,
                    virtual_map_failed: false,
                    hashes: Hashes::new(),
                }]),
                next_change: 2,
                cpu_slices: BTreeMap::new(),
                cpu_image: None,
                loaded: None,
                virtual_state: None,
            };

            // Partial read never widens.
            assert_eq!(read_levels(&r, &r.changes[0], &shape, 0, bytes - 1), delta);
            // Complete unshifted 2D read widens while `!r.shown_whole`.
            let widened = read_levels(&r, &r.changes[0], &shape, 0, bytes);
            assert_eq!(widened, (1, levels));
            // Whole shown texture at matching base does not widen.
            r.shown = Some((delta.1, shape.clone(), crate::texevents::Hosted::dummy_for_test()));
            r.shown_whole = true;
            assert_eq!(read_levels(&r, &r.changes[0], &shape, 0, bytes), delta);
            // Incomplete shown texture at matching base DOES widen (#4020).
            r.shown_whole = false;
            assert_eq!(read_levels(&r, &r.changes[0], &shape, 0, bytes), (1, levels));
            assert_eq!(super::open_change_range(0, 2, 5, Some(2), false), (0, 5));
            assert_eq!(super::open_change_range(0, 2, 5, Some(4), true), (0, 5));
            assert_eq!(super::open_change_range(0, 2, 5, Some(2), true), (0, 2));
            // Whole shown texture coarser than delta.1 still widens.
            r.shown = Some((delta.1 + 1, shape.clone(), crate::texevents::Hosted::dummy_for_test()));
            r.shown_whole = true;
            assert_eq!(read_levels(&r, &r.changes[0], &shape, 0, bytes), (1, levels));
            r.shown = None;
            r.shown_whole = false;

            // `record_pieces` keeps `c.new` at `delta` until the last piece lands.
            let mut pieces: Vec<_> = (widened.0..widened.1)
                .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
                .collect();
            let last = pieces.pop().unwrap();
            let c = &mut r.changes[0];
            record_pieces(c, widened, slices, pieces);
            assert_eq!(c.new, delta);
            assert_eq!(missing_pieces(&shape, widened, &c.done), 1);
            record_pieces(c, widened, slices, vec![last]);
            assert_eq!(c.new, widened);
            assert_eq!(missing_pieces(&shape, widened, &c.done), 0);
        }
    }

    #[test]
    fn missing_subresource_plan_skips_empty_first_load_zeros_partial_and_keeps_complete_partial_mip_untouched() {
        use super::{MissingAction, PieceMasks, done_has_any_in_range, mark_pieces, missing_action, missing_coords, missing_in_range, stays_back};

        // Case 1: Intentional partial-mip first load (new = 2..5, all pieces of 2..5 landed).
        let mut partial_ok = PieceMasks::new();
        mark_pieces(&mut partial_ok, (2..5).flat_map(|l| (0..2).map(move |s| (l, s))));
        assert_eq!(missing_in_range(&partial_ok, (2, 5), 2), 0);
        assert!(done_has_any_in_range(&partial_ok, (2, 5), 2));
        assert!(missing_coords((2, 5), 8, 2, &partial_ok).is_empty());
        assert_eq!(missing_action(0, true), MissingAction::None);

        // Case 2: Zero landed pieces in `c.new` skips publishing unwritten CREATE_NOT_ZEROED VRAM
        // (whether first load or update over an incomplete `shown` texture).
        let empty = PieceMasks::new();
        let miss_all = missing_in_range(&empty, (0, 3), 2);
        assert_eq!(miss_all, 6);
        assert!(!done_has_any_in_range(&empty, (0, 3), 2));
        assert_eq!(missing_action(miss_all, false), MissingAction::SkipNoNewPieces);

        // Case 3: Incomplete first load (or `!shown_whole` update) zeros only the exact missing `(level, slice)` pairs.
        let mut partial_miss = PieceMasks::new();
        mark_pieces(&mut partial_miss, [(0, 0), (1, 1), (2, 0)]);
        let miss = missing_coords((0, 3), 5, 2, &partial_miss);
        assert_eq!(miss, vec![(0, 1), (1, 0), (2, 1)]);
        assert_eq!(missing_in_range(&partial_miss, (0, 3), 2), 3);
        assert!(done_has_any_in_range(&partial_miss, (0, 3), 2));
        assert!(!stays_back(false, false, true));
        assert_eq!(missing_action(miss.len(), true), MissingAction::ZeroMissing);

        // Case 4: `new.1 > mips` clamps cleanly to `mips`.
        assert_eq!(missing_coords((1, 10), 3, 1, &empty), vec![(1, 0), (2, 0)]);
    }

    #[test]
    fn cpu_mip0_detiles_once_for_tight_and_padded_rows_and_rejects_incompatible() {
        use super::{cpu_mip0, place, relocated};
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use std::mem::MaybeUninit;
        use windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT;

        let mk_layout = |block, element_bytes, dimension| {
            Layout::new(&Desc {
                dimension,
                width: 67,
                height: 19,
                depth: 3,
                mips: 2,
                element_bytes,
                block,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap()
        };
        let mk_part = |slice, rows, pitch| {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            footprint.Footprint.RowPitch = pitch;
            footprint.Footprint.Depth = 1;
            crate::texture::Part { mip: 0, slice, footprint, rows }
        };

        for (block, element_bytes) in [(1, 4), (4, 8), (4, 16)] {
            let layout = mk_layout(block, element_bytes, Dimension::Tex2d);
            let m = layout.mips[0];
            let row = (m.width * element_bytes) as usize;
            let len = row * m.height as usize;
            let image: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut tiled = vec![0; layout.size as usize];
            layout.tile(&mut tiled, 0, 2, &image, row, len).unwrap();
            let (start, end) = place(&layout, 0, 2);
            let moved = relocated(&layout, 2, start, end - start, &[(0, 2)], 0);
            let bytes = &tiled[start as usize..end as usize];
            for (r, src, slice) in [(&layout, tiled.as_slice(), 2), (&moved, bytes, 0)] {
                for pitch in [row, row.next_multiple_of(256)] {
                    let span = pitch * (m.height as usize - 1) + row;
                    let mut upload = vec![MaybeUninit::new(0xcd); span + 1];
                    let p = mk_part(slice, m.height, pitch as u32);
                    let cpu = cpu_mip0(r, src, &p, row as u64, &mut upload[..span]).unwrap();
                    assert_eq!(cpu, image);
                    for (i, byte) in upload.into_iter().enumerate() {
                        let expected = if i < span && i % pitch < row {
                            image[i / pitch * row + i % pitch]
                        } else {
                            0xcd
                        };
                        // SAFETY: every byte started initialized, including padding.
                        assert_eq!(unsafe { byte.assume_init() }, expected);
                    }
                }
            }
        }

        let r = mk_layout(1, 4, Dimension::Tex2d);
        let volume = mk_layout(1, 4, Dimension::Tex3d);
        let tiled = vec![0; r.size.max(volume.size) as usize];
        let mut upload = vec![MaybeUninit::new(0xcd); 512 * 19];
        let mut p = mk_part(0, 19, 512);
        assert!(cpu_mip0(&r, &[], &p, 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &p, 267, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &p, 268, &mut upload[..512 * 18 + 267]).is_none());
        assert!(cpu_mip0(&volume, &tiled, &p, 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &mk_part(0, 19, 267), 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &mk_part(0, 18, 512), 268, &mut upload).is_none());
        p.footprint.Footprint.Depth = 2;
        assert!(cpu_mip0(&r, &tiled, &p, 268, &mut upload).is_none());
        // SAFETY: the entire upload was initialized above.
        assert!(upload.iter().all(|b| unsafe { b.assume_init() } == 0xcd));
    }

    #[test]
    fn one_row_loaded_texture_caches_row_prefix_bytes() {
        assert_eq!(super::rows_bytes(2048), 8 * 256 * 4);
        assert_eq!(super::rows_bytes(129), 128 * 4);
        let data: Vec<u8> = (0..(super::rows_bytes(2048) as u32)).map(|i| i as u8).collect();
        assert_eq!(super::rows_start((2048, 1), &data).unwrap().len(), super::rows_bytes(2048));
        assert!(super::rows_start((2048, 2), &data).is_none());
        assert!(super::rows_start((2048, 1), &data[..16]).is_none());
        // Intra-pass `NoFit` ceiling skips >= refused size while trying smaller textures.
        assert!(!super::compact_should_skip_oversize(4 << 20, u64::MAX));
        assert!(super::compact_should_skip_oversize(4 << 20, 4 << 20));
        assert!(super::compact_should_skip_oversize(8 << 20, 4 << 20));
        assert!(!super::compact_should_skip_oversize(2 << 20, 4 << 20));
    }

    #[test]
    fn trim_asked_for_preserves_full_movedoff_extra_free_above_512_mib_cap() {
        use crate::cardmem::Figures;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // `< 10 GiB` card (8 GiB): caps small overshoot to `f.reserve()`, yet preserves full
        // `1 GiB` steady-state `movedoff::extra_free_bytes()` (not capped at `MAX_ROOM_ASKED = 512 MiB`).
        let f8 = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        let target8 = f8.target();
        let reserve8 = f8.reserve();
        let f8_small_over = Figures { used: target8 + 64 * MIB, ..f8 };
        let base8 = f8_small_over.free_wanted(reserve8);
        assert_eq!(base8, reserve8);
        assert_eq!(super::trim_asked_for(f8_small_over, 0, 0), base8);
        assert_eq!(super::trim_asked_for(f8_small_over, 0, 1 * GIB), base8 + 1 * GIB);
        // Step-up frame (`movedoff_trim = 256 MiB` pushed to `ROOM_ASKED`, `extra_free = 768 MiB`)
        // does not double-count the `256 MiB` step.
        assert_eq!(super::trim_asked_for(f8_small_over, 256 * MIB, 768 * MIB), base8 + 768 * MIB);
        // Larger one-shot `room_asked` from other pools still wins over a smaller `movedoff_extra`.
        assert_eq!(super::trim_asked_for(f8_small_over, 512 * MIB, 256 * MIB), base8 + 512 * MIB);
        // Under target with active `movedoff_extra`: holds full `1 GiB` across frames until 10 min calm relax.
        let f8_under = Figures { used: 6 * GIB, ..f8 };
        assert_eq!(super::trim_asked_for(f8_under, 0, 1 * GIB), 1 * GIB);

        // `>= 10 GiB` card (12 GiB): adds full `1 GiB` onto `(used + reserve - target)` without overflow.
        let f12 = Figures { budget: 12 * GIB, system: 12 * GIB, used: 11 * GIB };
        let base12 = f12.used.saturating_add(f12.reserve()).saturating_sub(f12.target());
        assert_eq!(super::trim_asked_for(f12, 0, 1 * GIB), base12 + 1 * GIB);
        let f_max = Figures { budget: u64::MAX, system: u64::MAX, used: u64::MAX };
        assert_eq!(super::trim_asked_for(f_max, u64::MAX, 1 * GIB), u64::MAX);
    }

    #[test]
    fn read_slabs_wl_a09_off_thread_frees_refill_and_sync_fallbacks() {
        use super::read_slabs::{BUCKET_CAPS, Policy, PoolState, should_free_synchronously};

        const MIB: usize = 1 << 20;
        let cap16 = BUCKET_CAPS[4];
        assert_eq!(cap16, 16 * MIB);

        // Calm + alive + under 64 MiB defers off-thread; tight/critical/shutdown/dead/backpressure go sync.
        assert!(!should_free_synchronously(Policy::CALM.max_bytes, false, true, 0, cap16));
        assert!(!should_free_synchronously(Policy::CALM.max_bytes, false, true, 48 * MIB, cap16));
        assert!(should_free_synchronously(Policy::CALM.max_bytes, false, true, 48 * MIB + 1, cap16));
        assert!(should_free_synchronously(Policy::TIGHT.max_bytes, false, true, 0, cap16));
        assert!(should_free_synchronously(Policy::CRITICAL.max_bytes, false, true, 0, cap16));
        assert!(should_free_synchronously(Policy::CALM.max_bytes, true, true, 0, cap16));
        assert!(should_free_synchronously(Policy::CALM.max_bytes, false, false, 0, cap16));

        let mut st = PoolState::new();
        st.worker_alive = true;
        // Up to 4x 16 MiB (64 MiB) defer off-thread; 5th spills synchronously as backpressure.
        let batch: Vec<Box<[u8]>> = (0..5).map(|_| vec![0u8; cap16].into_boxed_slice()).collect();
        let (queued, sync_drop) = st.queue_frees(batch, Policy::CALM.max_bytes);
        assert_eq!(queued, 4);
        assert_eq!(sync_drop.len(), 1);
        assert_eq!(st.deferred_free_bytes, 64 * MIB);
        let taken = st.take_deferred_frees();
        assert_eq!(taken.len(), 4);
        assert_eq!(st.deferred_free_bytes, 0);

        // Refill marks largest missing bucket once under calm policy only.
        assert!(st.request_refill(4, Policy::CALM.max_bytes));
        assert!(!st.request_refill(4, Policy::CALM.max_bytes));
        assert!(st.request_refill(2, Policy::CALM.max_bytes));
        assert_eq!(st.take_refill_bucket(Policy::CALM.max_bytes), Some(4));
        assert_eq!(st.take_refill_bucket(Policy::CALM.max_bytes), Some(2));
        assert_eq!(st.take_refill_bucket(Policy::CALM.max_bytes), None);
        assert!(!st.request_refill(4, Policy::TIGHT.max_bytes));

        // Transitioning to TIGHT drains previously queued deferred frees synchronously and clears refill.
        assert!(st.request_refill(3, Policy::CALM.max_bytes));
        let (q2, s2) = st.queue_frees(vec![vec![0u8; cap16].into_boxed_slice()], Policy::CALM.max_bytes);
        assert_eq!((q2, s2.len()), (1, 0));
        let mut dropped = Vec::new();
        st.relax(0, Policy::TIGHT, &mut dropped);
        assert_eq!(dropped.len(), 1);
        assert_eq!(st.deferred_free_bytes, 0);
        assert_eq!(st.refill_mask, 0);

        // Shutdown drains cached + deferred slabs and forces subsequent frees synchronous.
        st.max_bytes = Policy::CALM.max_bytes;
        dropped.clear();
        st.store_ready(1, vec![0u8; BUCKET_CAPS[1]].into_boxed_slice(), 0, &mut dropped);
        let (q3, _) = st.queue_frees(vec![vec![0u8; cap16].into_boxed_slice()], Policy::CALM.max_bytes);
        assert_eq!(q3, 1);
        assert!(st.request_refill(4, Policy::CALM.max_bytes));
        let drained = st.begin_shutdown();
        assert_eq!(drained.len(), 2);
        assert!(st.shutting_down && !st.worker_alive);
        assert_eq!((st.idle_bytes, st.deferred_free_bytes, st.refill_mask), (0, 0, 0));
        let (q4, s4) = st.queue_frees(vec![vec![0u8; cap16].into_boxed_slice()], Policy::CALM.max_bytes);
        assert_eq!((q4, s4.len()), (0, 1));
    }
}

#[cfg(test)]
mod mip_fade_tests {
    use super::{
        MIP_FADE_DURATION, MIP_FADE_MOST, MIP_FADE_WAIT_CAP, MipFadeTable, MipFadeWay,
        mip_fade_eligible,
    };
    use crate::texevents::Hosted;
    use std::time::{Duration, Instant};

    #[test]
    fn fade_ramps_linearly_over_250ms_and_handles_reversal() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let way = MipFadeWay::begin(4, None, 1, t0).unwrap();
        assert_eq!(way.at(at(0)), Some(4.0));
        assert_eq!(way.at(at(125)), Some(2.5));
        assert!(way.at(at(249)).is_some());
        assert_eq!(way.at(at(250)), None);
        assert_eq!(MipFadeWay::begin(2, None, 2, t0), None);
        // Same target does not restart the timer.
        assert_eq!(MipFadeWay::begin(1, Some(way), 1, at(125)), Some(way));
        // Reversal starts from current interpolated level.
        let rev = MipFadeWay::begin(1, Some(way), 3, at(125)).unwrap();
        assert_eq!(rev.at(at(125)), Some(2.5));
        assert_eq!(rev.at(at(250)), Some(2.75));
        assert_eq!(rev.at(at(375)), None);
        assert_eq!(MIP_FADE_DURATION, Duration::from_millis(250));
    }

    #[test]
    fn fade_table_converges_respects_cap_and_holds_until_virtual_ready() {
        let mut bc_key = [0u32; 14];
        bc_key[8] = 71; // BC1
        assert!(mip_fade_eligible(&bc_key, 10, 4, 1));
        assert!(!mip_fade_eligible(&bc_key, 10, 1, 4));
        assert!(!mip_fade_eligible(&bc_key, 3, 2, 0));
        let mut non_bc = bc_key;
        non_bc[8] = 28; // R8G8B8A8_UNORM
        assert!(!mip_fade_eligible(&non_bc, 10, 4, 1));

        let t0 = Instant::now();
        let h = Hosted::dummy_for_test();
        let mut table = MipFadeTable::new();
        assert_eq!(table.begin(1, &h, 4, 1, t0), Some(4.0));
        assert_eq!(h.fade_min_lod(), 4.0);
        assert_eq!(table.tick(10, t0 + Duration::from_millis(125)), vec![1]);
        assert_eq!(h.fade_min_lod(), 2.5);
        // Same frame does not step twice.
        assert!(table.tick(10, t0 + Duration::from_millis(200)).is_empty());
        assert_eq!(h.fade_min_lod(), 2.5);
        assert_eq!(table.tick(11, t0 + Duration::from_millis(250)), vec![1]);
        assert_eq!(h.fade_min_lod(), 0.0);
        assert!(table.active.is_empty());

        // Virtual wait holds `began` until ready, then expires safely past wait cap.
        let mut vw = MipFadeWay::begin(4, None, 1, t0).unwrap();
        assert!(vw.step_virtual_ready(Some(4), t0 + Duration::from_millis(100)));
        assert_eq!(vw.began, t0 + Duration::from_millis(100));
        assert!(!vw.step_virtual_ready(Some(4), t0 + MIP_FADE_WAIT_CAP));

        // Bounded at MIP_FADE_MOST entries.
        let dummy = Hosted::dummy_for_test();
        for i in 0..MIP_FADE_MOST as u64 {
            assert!(table.begin(100 + i, &dummy, 4, 1, t0).is_some());
        }
        assert!(table.begin(9999, &dummy, 4, 1, t0).is_none());
        // Dropping strong refs lets expired Weak entries clean out cleanly.
        drop(dummy);
        table.tick(12, t0 + Duration::from_millis(10));
        assert!(table.active.is_empty());
    }
}
