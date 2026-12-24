//! Streamed resources' physical chunks: written once by the loader, final
//! from their placement to their release. The mechanism is
//! `crate::finals` (class [`Class::Streamed`]); this module holds what the
//! pager says.
//!
//! **What the title says.** Every streamed resource is placed by its
//! store's place function on the streaming thread, and every place
//! function ends with `xmem_pager_writeback_ranges_if_unaliased_q(map)`
//! (0x1450F75C0, its 31 callers): the walk of the map's physical chunks
//! that writes their cache lines back on the console when the pager's two
//! windows are one. No place function writes a physical chunk, and no code
//! of the title's was found that writes one afterwards. A chunk goes back
//! to the pager through `xmem_stream_free_single_chunk_q(address, size,
//! is_physical)` (0x144F8EB60), or, below 0x801 bytes (a chunk of the tiny
//! slab, whose 4 KiB block goes back through that function only when it
//! empties) and for a map with a page count, through
//! `xmem_resource_map_release_q` (0x144F8EA40), which walks the map's
//! chunks. A freed range can be handed out again at once, also to owners
//! that write it and are never placed (external allocations of the request
//! pool, whose tiny chunks come from the same slab).
//!
//! **What is done with it.** The front end detours the three functions
//! (`larp_game::hooks`, per build) and tells this module of each placed
//! physical chunk ([`placed`]) and each released one ([`released`]). A
//! placed chunk's range is final with a new generation; a placement over a
//! final range replaces it (the tiny slab handing a range to another
//! resource), a release ends it, and so does a write of the layer's own
//! (a buffer placed in a chunk keeps its file's bind flags, so the GPU may
//! write one). The pages of a placed chunk that hold only loaded textures'
//! bytes, which are on the card under their handles from the place on,
//! have their content given up ([`placed`]). The pieces of the buffers whose memory lies
//! in a chunk are released by the allocator, when the memory comes back to
//! it (`crate::pager`, `crate::pieces`).
//!
//! **Where the GPU reads a chunk.** A buffer placed in a chunk is read at
//! its piece's address (`crate::pieces`), not in the chunk. The map names a
//! chunk by its address in the pager's CPU window (window A); the title's
//! remaining conversions move an address `x` with `A <= x < A + size` to
//! `x - A + B` in the GPU window (window B), reading
//! `xmem_pager_cpu_window_A` (0x149E1DAC0), `xmem_pager_window_size`
//! (0x149E1DAC8) and `xmem_pager_gpu_window_B` (0x149E1DAD0); the arena is
//! published as both windows (`crate::pager`). The registry holds ranges at
//! the addresses the GPU is given ([`Windows::bound`]), for an arena
//! address that reaches the card with no piece; host copies are keyed by
//! the address bound.
//!
//! Diagnostics builds count it in the frame lines ([`report`]);
//! `LARP_STREAMED_FINAL_CHECK=1` checks the title's statement
//! (`crate::finals`).

use std::sync::{
    Mutex,
    atomic::{
        AtomicU64, AtomicUsize,
        Ordering::{self, Relaxed},
        fence,
    },
};

use crate::finals::{Class, Ended};

/// The pager's windows, as the title's globals hold them at a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// Window A's base (`xmem_pager_cpu_window_A`).
    pub cpu: usize,
    /// The bytes of each window (`xmem_pager_window_size`).
    pub size: usize,
    /// Window B's base (`xmem_pager_gpu_window_B`).
    pub gpu: usize,
}

impl Windows {
    /// The address the GPU is given for title address `at`: moved from
    /// window A to window B, as `gctx_set_root_srv` does; else itself.
    pub(crate) fn bound(&self, at: usize) -> usize {
        if at >= self.cpu && at - self.cpu < self.size { at - self.cpu + self.gpu } else { at }
    }
}

/// Tear-free synchronized slot for [`Windows`]: hot-path readers use an
/// Acquire/Release seqlock without taking locks, while rare window changes
/// serialize under `write_lock`.
struct WindowSlot {
    /// Even when stable; odd while `cpu`, `size`, and `gpu` are updated.
    seq: AtomicU64,
    cpu: AtomicUsize,
    size: AtomicUsize,
    gpu: AtomicUsize,
    write_lock: Mutex<()>,
}

impl WindowSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            cpu: AtomicUsize::new(0),
            size: AtomicUsize::new(0),
            gpu: AtomicUsize::new(0),
            write_lock: Mutex::new(()),
        }
    }

    fn snapshot(&self) -> Windows {
        loop {
            let seq1 = self.seq.load(Ordering::Acquire);
            if seq1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let cpu = self.cpu.load(Relaxed);
            let size = self.size.load(Relaxed);
            let gpu = self.gpu.load(Relaxed);
            fence(Ordering::Acquire);
            let seq2 = self.seq.load(Relaxed);
            if seq1 == seq2 {
                return Windows { cpu, size, gpu };
            }
            std::hint::spin_loop();
        }
    }

    fn windows(&self) -> Option<Windows> {
        let w = self.snapshot();
        (w.size != 0).then_some(w)
    }

    fn alias(&self, at: usize) -> Option<usize> {
        let w = self.windows()?;
        let bound = w.bound(at);
        (bound != at).then_some(bound)
    }

    fn note(&self, w: Windows) -> bool {
        if self.snapshot() == w {
            return false;
        }
        let _guard = self.write_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = Windows {
            cpu: self.cpu.load(Relaxed),
            size: self.size.load(Relaxed),
            gpu: self.gpu.load(Relaxed),
        };
        if cur == w {
            return false;
        }
        let seq = self.seq.load(Relaxed);
        debug_assert_eq!(seq & 1, 0);
        self.seq.store(seq.wrapping_add(1), Relaxed);
        fence(Ordering::Release);
        self.cpu.store(w.cpu, Relaxed);
        self.size.store(w.size, Relaxed);
        self.gpu.store(w.gpu, Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
        true
    }
}

/// The windows last told ([`placed`], [`released`]): our own writes into
/// window A are found in the registry through them.
static WINDOWS: WindowSlot = WindowSlot::new();

fn note_windows(w: Windows) {
    if !WINDOWS.note(w) {
        return;
    }
    tracing::debug!(
        cpu = format_args!("{:#x}", w.cpu),
        gpu = format_args!("{:#x}", w.gpu),
        size = format_args!("{:#x}", w.size),
        "streamed chunks: the pager's windows (a chunk's range is kept at its window-B address, which the GPU is given)"
    );
}

/// The window-B address of title address `at` if it lies in window A (a
/// write of ours there meets a chunk's final range at that address).
pub(crate) fn alias(at: usize) -> Option<usize> {
    WINDOWS.alias(at)
}

/// Always-compiled relaxed cumulative counters for `crate::memman` telemetry.
/// Note (`C9-1`): `streamed.rs` NEVER blind-decommits live non-texture geometry
/// (`61.8%` of `no_pages` chunks are active geometry `pieces`); these counters
/// are strictly observational.
static PLACED_BYTES: AtomicU64 = AtomicU64::new(0);
static RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
static GIVEN_UP_BYTES: AtomicU64 = AtomicU64::new(0);

/// Approximate currently live streamed-chunk bytes for `crate::memman` telemetry
/// (exact active `Class::Streamed` final bytes in `diagnostics` builds; saturating
/// upper-bound delta in release builds because tiny-slab placements may replace
/// prior ranges without calling [`released`]). Never used to trigger decommit of
/// live geometry chunks.
#[inline]
pub(crate) fn telemetry_bytes() -> u64 {
    #[cfg(feature = "diagnostics")]
    {
        crate::finals::counts::now(Class::Streamed).1
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        PLACED_BYTES
            .load(Relaxed)
            .saturating_sub(RELEASED_BYTES.load(Relaxed))
            .saturating_sub(GIVEN_UP_BYTES.load(Relaxed))
    }
}

/// Cumulative `(placed_bytes, released_bytes, given_up_bytes)` telemetry totals.
#[allow(dead_code)]
#[inline]
pub(crate) fn telemetry_totals() -> (u64, u64, u64) {
    (
        PLACED_BYTES.load(Relaxed),
        RELEASED_BYTES.load(Relaxed),
        GIVEN_UP_BYTES.load(Relaxed),
    )
}

/// Diagnostics: placements and releases told.
#[cfg(feature = "diagnostics")]
static TOLD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics (`V4-B4`): cumulative rejection-reason and placement-shape
/// counters for [`placed`] / [`give_up`] / `pager::enqueue_soft_decommit` so
/// `streamed::report` separates non-texture / partial placements from
/// soft-decommit rejections. Compiled out completely in release builds.
///
/// Note: [`placed`] fires for *every* streamed resource (`xmem_pager_writeback_ranges_if_unaliased_q`),
/// while `crate::mips::placed_pages` returns only whole 4 KiB pages covered by
/// loaded textures (`tex_init_loaded_q`). Mip-streamed textures bypass the pager
/// arena altogether, and non-texture physical chunks (e.g. streamed geometry
/// `pieces`, RT BVHs, physics, audio) plus tiny-slab chunks (`< 0x801`) shared
/// with unplaced external allocations must never be soft-decommitted here.
#[cfg(any(feature = "diagnostics", test))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Default)]
struct GiveUpStats {
    placed_with_chunks: AtomicU64,
    placed_chunk_bytes: AtomicU64,
    placed_no_pages: AtomicU64,
    placed_no_pages_bytes: AtomicU64,
    no_pages_sub_4k_count: AtomicU64,
    no_pages_sub_4k_bytes: AtomicU64,
    no_pages_unaligned_4k_count: AtomicU64,
    no_pages_unaligned_4k_bytes: AtomicU64,
    no_pages_outside_arena_count: AtomicU64,
    no_pages_outside_arena_bytes: AtomicU64,
    no_pages_sub_64k_count: AtomicU64,
    no_pages_sub_64k_bytes: AtomicU64,
    no_pages_ge_64k_count: AtomicU64,
    no_pages_ge_64k_bytes: AtomicU64,
    mixed_chunk_count: AtomicU64,
    mixed_chunk_bytes: AtomicU64,
    mixed_chunk_given_bytes: AtomicU64,
    soft_ranges: AtomicU64,
    soft_candidate_bytes: AtomicU64,
    soft_queued_ranges: AtomicU64,
    soft_queued_bytes: AtomicU64,
    rej_too_small_ranges: AtomicU64,
    rej_too_small_bytes: AtomicU64,
    rej_unaligned_ranges: AtomicU64,
    rej_unaligned_bytes: AtomicU64,
    rej_no_arena_ranges: AtomicU64,
    rej_no_arena_bytes: AtomicU64,
    rej_outside_arena_ranges: AtomicU64,
    rej_outside_arena_bytes: AtomicU64,
    rej_already_or_uninit_ranges: AtomicU64,
    rej_already_or_uninit_bytes: AtomicU64,
    fallback_disabled_ranges: AtomicU64,
    fallback_disabled_bytes: AtomicU64,
    fallback_discard_skipped_calls: AtomicU64,
    fallback_discard_skipped_bytes: AtomicU64,
    fallback_discard_refused_bytes: AtomicU64,
}

#[cfg(any(feature = "diagnostics", test))]
impl GiveUpStats {
    const fn new() -> Self {
        Self {
            placed_with_chunks: AtomicU64::new(0),
            placed_chunk_bytes: AtomicU64::new(0),
            placed_no_pages: AtomicU64::new(0),
            placed_no_pages_bytes: AtomicU64::new(0),
            no_pages_sub_4k_count: AtomicU64::new(0),
            no_pages_sub_4k_bytes: AtomicU64::new(0),
            no_pages_unaligned_4k_count: AtomicU64::new(0),
            no_pages_unaligned_4k_bytes: AtomicU64::new(0),
            no_pages_outside_arena_count: AtomicU64::new(0),
            no_pages_outside_arena_bytes: AtomicU64::new(0),
            no_pages_sub_64k_count: AtomicU64::new(0),
            no_pages_sub_64k_bytes: AtomicU64::new(0),
            no_pages_ge_64k_count: AtomicU64::new(0),
            no_pages_ge_64k_bytes: AtomicU64::new(0),
            mixed_chunk_count: AtomicU64::new(0),
            mixed_chunk_bytes: AtomicU64::new(0),
            mixed_chunk_given_bytes: AtomicU64::new(0),
            soft_ranges: AtomicU64::new(0),
            soft_candidate_bytes: AtomicU64::new(0),
            soft_queued_ranges: AtomicU64::new(0),
            soft_queued_bytes: AtomicU64::new(0),
            rej_too_small_ranges: AtomicU64::new(0),
            rej_too_small_bytes: AtomicU64::new(0),
            rej_unaligned_ranges: AtomicU64::new(0),
            rej_unaligned_bytes: AtomicU64::new(0),
            rej_no_arena_ranges: AtomicU64::new(0),
            rej_no_arena_bytes: AtomicU64::new(0),
            rej_outside_arena_ranges: AtomicU64::new(0),
            rej_outside_arena_bytes: AtomicU64::new(0),
            rej_already_or_uninit_ranges: AtomicU64::new(0),
            rej_already_or_uninit_bytes: AtomicU64::new(0),
            fallback_disabled_ranges: AtomicU64::new(0),
            fallback_disabled_bytes: AtomicU64::new(0),
            fallback_discard_skipped_calls: AtomicU64::new(0),
            fallback_discard_skipped_bytes: AtomicU64::new(0),
            fallback_discard_refused_bytes: AtomicU64::new(0),
        }
    }

    fn record_placement(&self, chunks: &[(usize, usize)], given: &[(usize, usize)], arena: (usize, usize)) {
        const PAGE: usize = 4096;
        const BLOCK: u64 = 64 << 10;
        if chunks.is_empty() {
            return;
        }
        let total_bytes: u64 = chunks.iter().fold(0u64, |acc, &(_, size)| acc.saturating_add(size as u64));
        self.placed_with_chunks.fetch_add(1, Relaxed);
        self.placed_chunk_bytes.fetch_add(total_bytes, Relaxed);
        if !given.is_empty() {
            let given_bytes: u64 =
                given.iter().fold(0u64, |acc, &(a, b)| acc.saturating_add(b.saturating_sub(a) as u64));
            if given_bytes < total_bytes {
                self.mixed_chunk_count.fetch_add(1, Relaxed);
                self.mixed_chunk_bytes.fetch_add(total_bytes, Relaxed);
                self.mixed_chunk_given_bytes.fetch_add(given_bytes, Relaxed);
            }
            return;
        }
        self.placed_no_pages.fetch_add(1, Relaxed);
        self.placed_no_pages_bytes.fetch_add(total_bytes, Relaxed);
        let (arena_base, arena_len) = arena;
        let arena_end = arena_base.saturating_add(arena_len);
        let arena_s4 = arena_base.checked_next_multiple_of(PAGE).unwrap_or(usize::MAX);
        let arena_e4 = arena_end & !(PAGE - 1);
        let has_arena = arena_len > 0 && arena_s4 < arena_e4;
        let mut any_ge_4k = false;
        let mut any_whole_4k = false;
        let mut any_in_arena = false;
        for &(at, size) in chunks {
            if size >= PAGE {
                any_ge_4k = true;
            }
            if let Some(raw_end) = at.checked_add(size)
                && let Some(s4) = at.checked_next_multiple_of(PAGE)
            {
                let e4 = raw_end & !(PAGE - 1);
                if s4 < e4 {
                    any_whole_4k = true;
                    if has_arena && s4.max(arena_s4) < e4.min(arena_e4) {
                        any_in_arena = true;
                        break;
                    }
                }
            }
        }
        if !any_ge_4k {
            self.no_pages_sub_4k_count.fetch_add(1, Relaxed);
            self.no_pages_sub_4k_bytes.fetch_add(total_bytes, Relaxed);
        } else if !any_whole_4k {
            self.no_pages_unaligned_4k_count.fetch_add(1, Relaxed);
            self.no_pages_unaligned_4k_bytes.fetch_add(total_bytes, Relaxed);
        } else if !any_in_arena {
            self.no_pages_outside_arena_count.fetch_add(1, Relaxed);
            self.no_pages_outside_arena_bytes.fetch_add(total_bytes, Relaxed);
        } else if total_bytes < BLOCK {
            self.no_pages_sub_64k_count.fetch_add(1, Relaxed);
            self.no_pages_sub_64k_bytes.fetch_add(total_bytes, Relaxed);
        } else {
            self.no_pages_ge_64k_count.fetch_add(1, Relaxed);
            self.no_pages_ge_64k_bytes.fetch_add(total_bytes, Relaxed);
        }
    }

    fn record_soft_result(&self, at: usize, len: usize, queued: u64, arena: (usize, usize)) {
        const PAGE: usize = 4096;
        let len_u64 = len as u64;
        self.soft_ranges.fetch_add(1, Relaxed);
        self.soft_candidate_bytes.fetch_add(len_u64, Relaxed);
        if queued > 0 {
            self.soft_queued_ranges.fetch_add(1, Relaxed);
            self.soft_queued_bytes.fetch_add(queued, Relaxed);
        }
        if queued >= len_u64 {
            return;
        }
        if len < PAGE {
            self.rej_too_small_ranges.fetch_add(1, Relaxed);
            self.rej_too_small_bytes.fetch_add(len_u64, Relaxed);
            return;
        }
        let Some(raw_end) = at.checked_add(len) else {
            self.rej_unaligned_ranges.fetch_add(1, Relaxed);
            self.rej_unaligned_bytes.fetch_add(len_u64, Relaxed);
            return;
        };
        let Some(start) = at.checked_next_multiple_of(PAGE) else {
            self.rej_unaligned_ranges.fetch_add(1, Relaxed);
            self.rej_unaligned_bytes.fetch_add(len_u64, Relaxed);
            return;
        };
        let end = raw_end & !(PAGE - 1);
        if start >= end {
            self.rej_unaligned_ranges.fetch_add(1, Relaxed);
            self.rej_unaligned_bytes.fetch_add(len_u64, Relaxed);
            return;
        }
        let aligned_len = (end - start) as u64;
        let edge_slack = len_u64 - aligned_len;
        if edge_slack > 0 {
            self.rej_unaligned_bytes.fetch_add(edge_slack, Relaxed);
        }
        if queued >= aligned_len {
            return;
        }
        let (arena_base, arena_len) = arena;
        if arena_len == 0 {
            self.rej_no_arena_ranges.fetch_add(1, Relaxed);
            self.rej_no_arena_bytes.fetch_add(aligned_len - queued, Relaxed);
            return;
        }
        let arena_end = arena_base.saturating_add(arena_len);
        if start < arena_base || end > arena_end {
            self.rej_outside_arena_ranges.fetch_add(1, Relaxed);
            self.rej_outside_arena_bytes.fetch_add(aligned_len - queued, Relaxed);
            return;
        }
        // Inside the arena and 4 KiB-aligned, yet `enqueue_soft_decommit` queued fewer
        // bytes: either the 4 KiB sub-page bits were already set or `SOFT_META` is unset.
        self.rej_already_or_uninit_ranges.fetch_add(1, Relaxed);
        self.rej_already_or_uninit_bytes.fetch_add(aligned_len - queued, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
static GIVE_UP: GiveUpStats = GiveUpStats::new();

/// The title placed a resource whose physical chunks are `chunks`
/// (address in window A as its map names it, bytes): each is final from
/// now on, with a new generation, in place of any final range it overlaps.
/// Called by the front end's detour of
/// `xmem_pager_writeback_ranges_if_unaliased_q`, on the thread whose place
/// constructors ran.
///
/// **The loaded textures' pages.** The place's loaded textures were handed
/// out with their bytes, detiled into upload memory then
/// (`crate::mips::hand_out_loaded`), and noted for this thread. Here the
/// 4 KiB pages that lie wholly inside those of this place's chunks
/// (`crate::mips::placed_pages`) have their content given up to the system
/// with the range left committed ([`give_up`]). Nothing reads such a page
/// after the place: its bytes are textures', whose views and objects are
/// the handles' (a view or an object in a resource's chunk is counted,
/// `crate::mips`); the write watch counts only writes; a final range is
/// read only by a host copy that passes over it (and by the check, at such
/// a copy); a piece's system copy (`crate::pieces`) is a buffer's, and the
/// page holds no buffer's byte. A later hand-out of the range writes it as
/// ever.
pub fn placed(windows: Windows, chunks: &[(usize, usize)]) {
    let _zone = larp_tracy::zone_fine!("streamed: chunks placed");
    note_windows(windows);
    #[cfg(feature = "diagnostics")]
    TOLD[0].fetch_add(1, Relaxed);
    let chunks: std::borrow::Cow<'_, [(usize, usize)]> =
        if chunks.iter().all(|&(title, size)| title != 0 && size != 0) {
            std::borrow::Cow::Borrowed(chunks)
        } else {
            std::borrow::Cow::Owned(chunks.iter().copied().filter(|&(title, size)| title != 0 && size != 0).collect())
        };
    let placed_total: u64 = chunks.iter().fold(0u64, |acc, &(_, size)| acc.saturating_add(size as u64));
    if placed_total > 0 {
        PLACED_BYTES.fetch_add(placed_total, Relaxed);
    }
    // In window A, where the title's memory is.
    let given = crate::mips::placed_pages(&chunks);
    #[cfg(feature = "diagnostics")]
    if !chunks.is_empty() {
        let arena = if given.is_empty() { crate::pager::arena_range() } else { (0, 0) };
        GIVE_UP.record_placement(&chunks, &given, arena);
    }
    crate::mips::placed_arena_textures(&chunks);
    for &(title, size) in chunks.iter() {
        let start = windows.bound(title);
        let Some(end) = start.checked_add(size) else { continue };
        crate::finals::make(Class::Streamed, start, end, title, "a placement");
    }
    give_up(&given);
    if crate::pager::decommit_gpu_only_enabled() {
        for &(title, size) in chunks.iter() {
            if size >= crate::pager::PAGE {
                let queued = crate::pager::try_decommit_gpu_only_pages(title, size);
                if queued > 0 {
                    GIVEN_UP_BYTES.fetch_add(queued, Relaxed);
                }
            }
        }
    }
}

/// The content of `pages` (title memory, committed; sorted, apart) goes back
/// to the system, the range left committed: `DiscardVirtualMemory`, which
/// on Windows takes the pages out of the process's working set at once;
/// where it refuses, `VirtualAlloc` with `MEM_RESET` (under Wine both come
/// to `madvise(MADV_DONTNEED)` on the range: the memory goes back at once
/// and a later read finds zeros). What each did is counted
/// (`crate::mips::given_up`).
/// Whether to call synchronous `DiscardVirtualMemory` on placed texture chunks
/// (`LARP_DISCARD_TEX_PAGES=1|0|auto`). Auto-disabled when available physical
/// RAM exceeds 8 GiB, eliminating up to 23.8 ms cross-core kernel PFN/VAD +
/// TLB shootdown IPI stalls on 32–64 GB PCs while preserving memory reclamation
/// on RAM-constrained machines.
fn discard_tex_pages_now() -> bool {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| {
        let m = match std::env::var("LARP_DISCARD_TEX_PAGES")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "on" | "true" | "yes") => 1,
            Some("0" | "off" | "false" | "no") => 0,
            _ => 2, // auto: skip when available physical RAM > 8 GiB
        };
        tracing::info!(
            mode = match m { 0 => "off", 1 => "on", _ => "auto(>24GiB skip)" },
            "streamed: DiscardVirtualMemory policy (LARP_DISCARD_TEX_PAGES)"
        );
        m
    }) {
        0 => false,
        1 => true,
        _ => {
            // Wave B.5 (Wall V2-22): Actively reclaim 2–3.5 GB of uploaded
            // texture working set on 16–32 GB hosts (only auto-skip on 64 GB+
            // rigs with > 24 GiB completely free RAM).
            const TWENTY_FOUR_GIB: u64 = 24 * 1024 * 1024 * 1024;
            crate::memman::budget_hint() == crate::memman::BUDGET_SOFT
                || crate::host::available_physical_ram().is_none_or(|avail| avail <= TWENTY_FOUR_GIB)
        }
    }
}

fn give_up(pages: &[(usize, usize)]) {
    use windows_sys::Win32::System::Memory::{DiscardVirtualMemory, MEM_RESET, PAGE_NOACCESS, VirtualAlloc};
    if pages.is_empty() {
        return;
    }
    let _zone = larp_tracy::zone!("streamed: loaded textures' pages given up");
    // `V3-4.5`: Prefer off-thread `VirtualFree(MEM_DECOMMIT)` on `larp-vm-reaper`
    // (reclaims Private Commit AND Working Set on ALL RAM tiers; zero title-thread
    // PFN/VAD stall; `LARP_DECOMMIT_UPLOADED=0` falls back to `DiscardVirtualMemory`).
    if crate::pager::decommit_uploaded_enabled() {
        let mut decommitted = 0u64;
        let mut i = 0usize;
        while i < pages.len() {
            let a = pages[i].0;
            let mut b = pages[i].1;
            i += 1;
            while i < pages.len() && pages[i].0 == b {
                b = pages[i].1;
                i += 1;
            }
            let len = b - a;
            let queued = crate::pager::enqueue_soft_decommit(a, len);
            #[cfg(feature = "diagnostics")]
            {
                let arena = if queued < len as u64 { crate::pager::arena_range() } else { (0, 0) };
                GIVE_UP.record_soft_result(a, len, queued, arena);
            }
            decommitted += queued;
        }
        if decommitted > 0 {
            GIVEN_UP_BYTES.fetch_add(decommitted, Relaxed);
            crate::mips::given_up(decommitted, 0, 0);
        }
        return;
    }
    #[cfg(feature = "diagnostics")]
    let fallback_bytes: u64 = {
        let total: u64 = pages.iter().map(|&(a, b)| (b - a) as u64).sum();
        GIVE_UP.fallback_disabled_ranges.fetch_add(pages.len() as u64, Relaxed);
        GIVE_UP.fallback_disabled_bytes.fetch_add(total, Relaxed);
        total
    };
    if !discard_tex_pages_now() {
        #[cfg(feature = "diagnostics")]
        {
            GIVE_UP.fallback_discard_skipped_calls.fetch_add(1, Relaxed);
            GIVE_UP.fallback_discard_skipped_bytes.fetch_add(fallback_bytes, Relaxed);
        }
        return;
    }
    let (mut discarded, mut reset, mut refused) = (0u64, 0u64, 0u64);
    // Coalesce contiguous `(a, b)` ranges into minimal `DiscardVirtualMemory`
    // syscalls to cut kernel PFN/VAD lock acquisitions & TLB shootdowns!
    let mut i = 0usize;
    while i < pages.len() {
        let a = pages[i].0;
        let mut b = pages[i].1;
        i += 1;
        while i < pages.len() && pages[i].0 == b {
            b = pages[i].1;
            i += 1;
        }
        let len = b - a;
        // SAFETY: committed pages of a chunk the title just placed that
        // hold only loaded textures' bytes, which are on the card now and
        // which nothing reads here again (above).
        let done = unsafe { DiscardVirtualMemory(a as *mut _, len) } == 0;
        if done {
            discarded += len as u64;
            continue;
        }
        // SAFETY: as above; the protection is ignored for a reset.
        let done = !unsafe { VirtualAlloc(a as *const _, len, MEM_RESET, PAGE_NOACCESS) }.is_null();
        if done {
            reset += len as u64;
        } else {
            refused += len as u64;
        }
    }
    #[cfg(feature = "diagnostics")]
    if refused > 0 {
        GIVE_UP.fallback_discard_refused_bytes.fetch_add(refused, Relaxed);
    }
    if discarded + reset > 0 {
        GIVEN_UP_BYTES.fetch_add(discarded + reset, Relaxed);
    }
    crate::mips::given_up(discarded, reset, refused);
}

/// The title finished writing the vertices of a vertex-buffer editor copy
/// whose vertex buffer is `len` bytes at `memory` (0 if the owner has no
/// copy): its bytes go up into the buffer's piece (`crate::pieces`). Called
/// by the front end's detours of the three fill functions, after each
/// returns.
pub fn filled(windows: Windows, memory: usize, len: usize) {
    let _zone = larp_tracy::zone_fine!("streamed: filled");
    if memory == 0 || len == 0 {
        return;
    }
    note_windows(windows);
    crate::pieces::filled(memory, len);
}

/// Which of the title's releases a [`released`] is.
#[derive(Clone, Copy, Debug)]
pub enum Release {
    /// `xmem_stream_free_single_chunk_q` of a physical chunk.
    Chunk,
    /// A physical chunk of a map `xmem_resource_map_release_q` releases
    /// other than through that function.
    InMap,
}

/// The title gives the physical chunk at `title` (window A), `size` bytes,
/// back to the pager: what is final there stops being so. Called before
/// the title's function runs, so before the range can be handed out again.
pub fn released(windows: Windows, title: usize, size: usize, how: Release) {
    let _zone = larp_tracy::zone_fine!("streamed: released");
    // Textures the title placed there leave `crate::texevents`.
    crate::texevents::released(windows.bound(title), size.max(1));
    note_windows(windows);
    #[cfg(feature = "diagnostics")]
    TOLD[1].fetch_add(1, Relaxed);
    if size > 0 {
        RELEASED_BYTES.fetch_add(size as u64, Relaxed);
    }
    let start = windows.bound(title);
    crate::finals::end(
        start,
        start.saturating_add(size.max(1)),
        match how {
            Release::Chunk => Ended::Released,
            Release::InMap => Ended::ReleasedInMap,
        },
    );
}

/// The frame lines (diagnostics; `crate::finals::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use crate::finals::Reader;
    use crate::finals::counts::*;
    let c = take(Class::Streamed);
    let told: [u64; 2] = std::array::from_fn(|i| TOLD[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (now, now_bytes) = now(Class::Streamed);
    tracing::debug!(
        "  streamed chunks: now {} final ranges, {:.1} MB; per frame {:.1} placements of \
         {:.1} chunks ({:.2} MB), {:.1} releases; ranges ended by: a placement over them {:.1}, a release {:.1}, a \
         release in a map (tiny chunks, maps going back whole) {:.1}, a copy-back of shader writes {:.2}, another write \
         of ours {:.2}; {:.2} remaps of the runtime's over final ranges (nothing ended); since the start {} ranges \
         ended by copy-backs (final ranges the GPU wrote)",
        now,
        now_bytes as f64 / 1e6,
        told[0] as f64 / frames,
        per(MADE),
        mb(MADE_BYTES),
        told[1] as f64 / frames,
        per(ENDED + Ended::Replaced as usize),
        per(ENDED + Ended::Released as usize),
        per(ENDED + Ended::ReleasedInMap as usize),
        per(ENDED + Ended::CopiedBack as usize),
        per(ENDED + Ended::Written as usize),
        per(REMAPS),
        ever(Class::Streamed, EVER_COPIED_BACK),
    );
    tracing::debug!(
        "  streamed chunks per frame, not asked and not copied because final: buffer refreshes {:.0} pieces {:.2} MB \
         ({:.0} refreshes with nothing else to do), root views by size {:.0} pieces {:.2} MB ({:.0} whole); \
         copied once: buffer refreshes {:.0} ({:.2} MB), root views by size {:.0} ({:.2} MB); root views bound with a \
         size: {:.0} inside one final range, {:.1} partly in final ranges, {:.0} in none",
        per(SKIPS),
        mb(SKIP_BYTES),
        per(SKIPPED_WHOLE),
        per(SKIPS + 1),
        mb(SKIP_BYTES + 1),
        per(SKIPPED_WHOLE + 1),
        per(UPLOADS),
        mb(UPLOAD_BYTES),
        per(UPLOADS + 1),
        mb(UPLOAD_BYTES + 1),
        per(VIEWS_INSIDE),
        per(VIEWS_PARTLY),
        per(VIEWS_OUTSIDE),
    );
    let readers = ["other readers", "buffer refreshes", "root views by size"];
    tracing::debug!(
        "  streamed chunks per frame, read from title memory inside final ranges: {}; once per generation {:.2} MB; \
         by the check {:.2} MB",
        readers.iter().enumerate().map(|(i, w)| format!("{w} {:.2} MB", mb(READ_INSIDE + i))).collect::<Vec<_>>().join(", "),
        mb(READ_INSIDE + Reader::Once as usize),
        mb(READ_INSIDE + Reader::Check as usize),
    );
    let g = &GIVE_UP;
    let g_mib = |a: &AtomicU64| a.load(Relaxed) as f64 / (1 << 20) as f64;
    let g_n = |a: &AtomicU64| a.load(Relaxed);
    tracing::debug!(
        "  streamed give_up since start (V4-B4): placements w/ chunks {} ({:.1} MiB), no whole tex pages {} ({:.1} MiB; \
         sub_4k {} / {:.2} MiB, unaligned_4k {} / {:.2} MiB, outside_arena {} / {:.2} MiB, sub_64k {} / {:.2} MiB, \
         ge_64k {} / {:.2} MiB), mixed {} ({:.1}/{:.1} MiB given); \
         soft-decommit candidates {} ranges ({:.1} MiB), queued {} ranges ({:.1} MiB); \
         rejected: too_small {} ({:.2} MiB), unaligned {} ({:.2} MiB), no_arena {} ({:.2} MiB), \
         outside_arena {} ({:.2} MiB), already_soft_or_uninit {} ({:.2} MiB); \
         fallback (LARP_DECOMMIT_UPLOADED=0): {} ranges ({:.1} MiB), discard_skipped {} calls ({:.1} MiB), \
         discard_refused {:.2} MiB",
        g_n(&g.placed_with_chunks),
        g_mib(&g.placed_chunk_bytes),
        g_n(&g.placed_no_pages),
        g_mib(&g.placed_no_pages_bytes),
        g_n(&g.no_pages_sub_4k_count),
        g_mib(&g.no_pages_sub_4k_bytes),
        g_n(&g.no_pages_unaligned_4k_count),
        g_mib(&g.no_pages_unaligned_4k_bytes),
        g_n(&g.no_pages_outside_arena_count),
        g_mib(&g.no_pages_outside_arena_bytes),
        g_n(&g.no_pages_sub_64k_count),
        g_mib(&g.no_pages_sub_64k_bytes),
        g_n(&g.no_pages_ge_64k_count),
        g_mib(&g.no_pages_ge_64k_bytes),
        g_n(&g.mixed_chunk_count),
        g_mib(&g.mixed_chunk_given_bytes),
        g_mib(&g.mixed_chunk_bytes),
        g_n(&g.soft_ranges),
        g_mib(&g.soft_candidate_bytes),
        g_n(&g.soft_queued_ranges),
        g_mib(&g.soft_queued_bytes),
        g_n(&g.rej_too_small_ranges),
        g_mib(&g.rej_too_small_bytes),
        g_n(&g.rej_unaligned_ranges),
        g_mib(&g.rej_unaligned_bytes),
        g_n(&g.rej_no_arena_ranges),
        g_mib(&g.rej_no_arena_bytes),
        g_n(&g.rej_outside_arena_ranges),
        g_mib(&g.rej_outside_arena_bytes),
        g_n(&g.rej_already_or_uninit_ranges),
        g_mib(&g.rej_already_or_uninit_bytes),
        g_n(&g.fallback_disabled_ranges),
        g_mib(&g.fallback_disabled_bytes),
        g_n(&g.fallback_discard_skipped_calls),
        g_mib(&g.fallback_discard_skipped_bytes),
        g_mib(&g.fallback_discard_refused_bytes),
    );
    if crate::finals::check::on(Class::Streamed) {
        tracing::debug!(
            "  streamed chunks checked (LARP_STREAMED_FINAL_CHECK) per frame: {:.0} ranges checksummed again \
             ({:.1} MB read for checksums in all); since the start {} ranges whose title bytes changed while final \
             (expected 0), {} whose bytes could not be read at their first copy (not checked)",
            per(CHECKS),
            mb(CHECK_BYTES),
            ever(Class::Streamed, EVER_CHANGED),
            ever(Class::Streamed, EVER_UNREADABLE),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier, atomic::AtomicBool};

    use super::*;

    #[test]
    fn window_slot_initial_publish_dedup_alias_and_clear() {
        let slot = WindowSlot::new();
        assert_eq!(slot.windows(), None);
        assert_eq!(slot.alias(0x1000_0000), None);
        assert!(!slot.note(Windows { cpu: 0, size: 0, gpu: 0 }));
        assert_eq!(slot.seq.load(Ordering::Relaxed), 0);

        let w = Windows { cpu: 0x1000_0000, size: 0x10_0000, gpu: 0x8000_0000 };
        assert!(slot.note(w));
        assert!(!slot.note(w));
        assert_eq!(slot.seq.load(Ordering::Relaxed), 2);
        assert_eq!(slot.windows(), Some(w));
        assert_eq!(slot.alias(0x1000_0000), Some(0x8000_0000));
        assert_eq!(slot.alias(0x100f_ffff), Some(0x800f_ffff));
        assert_eq!(slot.alias(0x1010_0000), None);

        assert!(slot.note(Windows { cpu: 0x2000_0000, size: 0, gpu: 0x3000_0000 }));
        assert_eq!(slot.windows(), None);
    }

    #[test]
    fn window_slot_concurrent_updates_never_tear() {
        let valid = [
            Windows { cpu: 0x1_0000_0000, size: 0x1000_0000, gpu: 0x2_0000_0000 },
            Windows { cpu: 0x3_0000_0000, size: 0x2000_0000, gpu: 0x4_0000_0000 },
            Windows { cpu: 0x5_0000_0000, size: 0x3000_0000, gpu: 0x6_0000_0000 },
            Windows { cpu: 0x7_0000_0000, size: 0, gpu: 0x8_0000_0000 },
        ];
        let slot = Arc::new(WindowSlot::new());
        let stop = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(4));

        let readers: Vec<_> = (0..2)
            .map(|_| {
                let slot = Arc::clone(&slot);
                let stop = Arc::clone(&stop);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    while !stop.load(Ordering::Relaxed) {
                        if let Some(got) = slot.windows() {
                            assert!(got.size != 0);
                            assert!(valid[..3].contains(&got), "observed torn windows snapshot: {got:?}");
                        }
                    }
                })
            })
            .collect();

        let writers: Vec<_> = (0..2)
            .map(|tid| {
                let slot = Arc::clone(&slot);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for i in 0..2_000 {
                        slot.note(valid[(i + tid * 2) % valid.len()]);
                    }
                })
            })
            .collect();

        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
    }

    #[test]
    fn give_up_stats_classifies_soft_decommit_rejections() {
        let s = GiveUpStats::new();
        let arena = (0x1_0000_0000usize, 0x100_0000usize);
        // Full accept.
        s.record_soft_result(arena.0, 8192, 8192, arena);
        // Too small (< 4096).
        s.record_soft_result(arena.0, 2048, 0, arena);
        // Unaligned crossing a boundary with no whole interior 4 KiB page.
        s.record_soft_result(arena.0 + 100, 4096, 0, arena);
        // Unaligned with 1 whole interior 4 KiB page queued + 1024 B slack.
        s.record_soft_result(arena.0 + 3584, 5120, 4096, arena);
        // No arena published yet.
        s.record_soft_result(arena.0, 4096, 0, (0, 0));
        // Outside arena.
        s.record_soft_result(arena.0 + arena.1, 4096, 0, arena);
        // Inside arena and aligned, partial queue (1 page already soft-decommitted).
        s.record_soft_result(arena.0 + 0x10000, 8192, 4096, arena);

        assert_eq!(s.soft_ranges.load(Relaxed), 7);
        assert_eq!(s.soft_queued_ranges.load(Relaxed), 3);
        assert_eq!(s.soft_queued_bytes.load(Relaxed), 8192 + 4096 + 4096);
        assert_eq!(s.rej_too_small_ranges.load(Relaxed), 1);
        assert_eq!(s.rej_too_small_bytes.load(Relaxed), 2048);
        assert_eq!(s.rej_unaligned_ranges.load(Relaxed), 1);
        assert_eq!(s.rej_unaligned_bytes.load(Relaxed), 4096 + 1024);
        assert_eq!(s.rej_no_arena_ranges.load(Relaxed), 1);
        assert_eq!(s.rej_no_arena_bytes.load(Relaxed), 4096);
        assert_eq!(s.rej_outside_arena_ranges.load(Relaxed), 1);
        assert_eq!(s.rej_outside_arena_bytes.load(Relaxed), 4096);
        assert_eq!(s.rej_already_or_uninit_ranges.load(Relaxed), 1);
        assert_eq!(s.rej_already_or_uninit_bytes.load(Relaxed), 4096);
    }

    #[test]
    fn give_up_stats_classifies_no_whole_tex_page_placements_and_mixed_chunks() {
        let s = GiveUpStats::new();
        let arena = (0x2_0000_0000usize, 0x100_0000usize);
        // Empty chunks ignored.
        s.record_placement(&[], &[], arena);
        // All chunks < 4 KiB (tiny-slab / sub-page).
        s.record_placement(&[(arena.0, 1024), (arena.0 + 2048, 512)], &[], arena);
        // Chunk >= 4 KiB but unaligned edges leave zero whole interior 4 KiB pages.
        s.record_placement(&[(arena.0 + 512, 4096)], &[], arena);
        // Whole 4 KiB page, outside arena (and when arena is unpublished).
        s.record_placement(&[(arena.0 + arena.1, 8192)], &[], arena);
        s.record_placement(&[(arena.0, 8192)], &[], (0, 0));
        // Whole 4 KiB page inside arena, total < 64 KiB (small-page slot chunk).
        s.record_placement(&[(arena.0, 16_384)], &[], arena);
        // Whole 4 KiB page inside arena, total >= 64 KiB (e.g. geometry piece / BVH buddy block).
        s.record_placement(&[(arena.0, 128_000)], &[], arena);
        // Mixed placement: 4 KiB given out of 12 KiB chunk (unaligned slack or non-texture data).
        s.record_placement(&[(arena.0, 12_288)], &[(arena.0, arena.0 + 4096)], (0, 0));
        // Fully covered placement: NOT counted as mixed.
        s.record_placement(&[(arena.0, 8192)], &[(arena.0, arena.0 + 8192)], (0, 0));

        assert_eq!(s.placed_with_chunks.load(Relaxed), 8);
        assert_eq!(s.placed_no_pages.load(Relaxed), 6);
        assert_eq!(s.placed_no_pages_bytes.load(Relaxed), 1536 + 4096 + 8192 + 8192 + 16_384 + 128_000);
        assert_eq!(s.no_pages_sub_4k_count.load(Relaxed), 1);
        assert_eq!(s.no_pages_sub_4k_bytes.load(Relaxed), 1536);
        assert_eq!(s.no_pages_unaligned_4k_count.load(Relaxed), 1);
        assert_eq!(s.no_pages_unaligned_4k_bytes.load(Relaxed), 4096);
        assert_eq!(s.no_pages_outside_arena_count.load(Relaxed), 2);
        assert_eq!(s.no_pages_outside_arena_bytes.load(Relaxed), 16_384);
        assert_eq!(s.no_pages_sub_64k_count.load(Relaxed), 1);
        assert_eq!(s.no_pages_sub_64k_bytes.load(Relaxed), 16_384);
        assert_eq!(s.no_pages_ge_64k_count.load(Relaxed), 1);
        assert_eq!(s.no_pages_ge_64k_bytes.load(Relaxed), 128_000);
        assert_eq!(s.mixed_chunk_count.load(Relaxed), 1);
        assert_eq!(s.mixed_chunk_bytes.load(Relaxed), 12_288);
        assert_eq!(s.mixed_chunk_given_bytes.load(Relaxed), 4096);
    }
}
