//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`written`]): a table's count of writes is
//! what a list built from it stands under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{self, Relaxed},
};
use std::sync::{Mutex, OnceLock};

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`entries`] is its index in the table with
/// the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address and
    /// its layout (0: none).
    static NOTE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs. A transient layout with either
/// set would be read in the wrong words by the title's own fill: counted,
/// and the first said.
#[inline]
pub fn filled(table: u64, layout: u64) {
    add(N::Fills, 1);
    NOTE.with(|cell| cell.set((table, layout)));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
#[inline]
pub(crate) fn noted(table: u64) -> Option<u64> {
    NOTE.with(|cell| {
        let (at, layout) = cell.get();
        if at == table && layout != 0 {
            cell.set((0, 0));
            Some(layout)
        } else {
            None
        }
    })
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
#[inline]
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

#[cold]
fn warn_past_size(layout: u64, k: u32, count: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            layout = format_args!("{layout:#x}"),
            k,
            count,
            "descriptor tables: a layout names an entry past the table's size; left out (said once)"
        )
    });
}

#[cold]
fn odd_layout_warn(layout: u64) {
    add(N::OddLayouts, 1);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            layout = format_args!("{layout:#x}"),
            "descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill does not read \
             (said once; counted)"
        )
    });
}

fn read_layout(layout: u64, persistent: bool, out: &mut Vec<u32>) -> u32 {
    // SAFETY: a layout the title's fill or table object names, title data
    // that lives as long as the program or the object using it (header is 24 bytes).
    let header = unsafe { (layout as *const [u8; 16]).read_unaligned() };
    if !persistent && (header[10] | header[12]) != 0 {
        odd_layout_warn(layout);
    }
    let count = u32::from(u16::from_le_bytes([header[8], header[9]]));
    let runs = if persistent {
        [
            (SRV, u32::from(header[10]) + u32::from(header[11])),
            (UAV, u32::from(header[12]) + u32::from(header[13])),
            (CBV, u32::from(header[15])),
        ]
    } else {
        [
            (SRV, u32::from(header[11])),
            (UAV, u32::from(header[13])),
            (CBV, u32::from(header[15])),
        ]
    };
    let total = (runs[0].1 + runs[1].1 + runs[2].1) as usize;
    out.reserve(total);
    let mut at = (layout + 24) as *const u32;
    for (class, n) in runs {
        let class_bits = class << CLASS_SHIFT;
        for _ in 0..n {
            // SAFETY: as above, the layout's words.
            let word = unsafe { at.read_unaligned() };
            at = unsafe { at.add(1) };
            let k = (word >> 16) & 0x3FF;
            if k >= count {
                warn_past_size(layout, k, count);
                continue;
            }
            out.push(k | class_bits);
        }
    }
    count
}

/// Thread-local 2-way set-associative cache (`512 sets x 2 ways = 1024` slots)
/// of parsed transient `rage_desc_table_layout` headers & entry lists, backed by
/// `UnsafeCell` (zero `RefCell` borrow flag RMW), 1-byte LRU tracking per set
/// (no 48-byte struct swaps), and inline `[u32; 8]` storage (zero heap chase
/// for small layouts).
const LAYOUT_CACHE_SETS: usize = 512;
const INLINE_LAYOUT_ENTRIES: usize = 8;

#[repr(C)]
#[derive(Default)]
struct CachedLayout {
    layout: u64,
    hdr: u64,
    count: u32,
    /// Number of valid entries: `<= INLINE_LAYOUT_ENTRIES` live in `inline[..len]`,
    /// otherwise in `spill[..len]` (`spill.len() == len`).
    len: u32,
    inline: [u32; INLINE_LAYOUT_ENTRIES],
    spill: Vec<u32>,
}

#[derive(Default)]
struct LayoutSet {
    ways: [CachedLayout; 2],
    mru: u8,
}

thread_local! {
    static LAYOUT_CACHE: std::cell::UnsafeCell<Option<Box<[LayoutSet]>>> =
        const { std::cell::UnsafeCell::new(None) };
}

#[cold]
#[inline(never)]
fn init_layout_cache(cache: &mut Option<Box<[LayoutSet]>>) -> &mut [LayoutSet] {
    let sets: Vec<LayoutSet> = (0..LAYOUT_CACHE_SETS).map(|_| LayoutSet::default()).collect();
    cache.insert(sets.into_boxed_slice())
}

#[inline]
fn read_layout_into_slot(layout: u64, slot: &mut CachedLayout) -> u32 {
    // SAFETY: a layout the title's fill names, title data that lives as long as
    // the program or the object using it (header is 24 bytes).
    let header = unsafe { (layout as *const [u8; 16]).read_unaligned() };
    if (header[10] | header[12]) != 0 {
        odd_layout_warn(layout);
    }
    let count = u32::from(u16::from_le_bytes([header[8], header[9]]));
    let runs = [
        (SRV, u32::from(header[11])),
        (UAV, u32::from(header[13])),
        (CBV, u32::from(header[15])),
    ];
    let total = (runs[0].1 + runs[1].1 + runs[2].1) as usize;
    let mut at = (layout + 24) as *const u32;
    if total <= INLINE_LAYOUT_ENTRIES {
        let mut len = 0usize;
        for (class, n) in runs {
            let class_bits = class << CLASS_SHIFT;
            for _ in 0..n {
                // SAFETY: as above, the layout's words.
                let word = unsafe { at.read_unaligned() };
                at = unsafe { at.add(1) };
                let k = (word >> 16) & 0x3FF;
                if k >= count {
                    warn_past_size(layout, k, count);
                    continue;
                }
                // SAFETY: `len < total <= INLINE_LAYOUT_ENTRIES`.
                unsafe { *slot.inline.get_unchecked_mut(len) = k | class_bits };
                len += 1;
            }
        }
        slot.len = len as u32;
        return count;
    }
    slot.spill.clear();
    slot.spill.reserve(total);
    for (class, n) in runs {
        let class_bits = class << CLASS_SHIFT;
        for _ in 0..n {
            // SAFETY: as above, the layout's words.
            let word = unsafe { at.read_unaligned() };
            at = unsafe { at.add(1) };
            let k = (word >> 16) & 0x3FF;
            if k >= count {
                warn_past_size(layout, k, count);
                continue;
            }
            slot.spill.push(k | class_bits);
        }
    }
    let len = slot.spill.len();
    if len <= INLINE_LAYOUT_ENTRIES {
        slot.inline[..len].copy_from_slice(&slot.spill);
    }
    slot.len = len as u32;
    count
}

/// Reads the 8-byte layout header word `(count, srv_counts, uav_counts, cbv_count)`
/// at `layout + 8` (`0` if `layout == 0`).
#[inline]
pub(crate) fn layout_header(layout: u64) -> u64 {
    if layout == 0 {
        return 0;
    }
    // SAFETY: a layout the title's fill just read, title data (header is 24 bytes).
    unsafe { ((layout + 8) as *const u64).read_unaligned() }
}

/// Fast header-checked shape match for `State::stand`'s transient carry path
/// (`built.layout == layout`): avoids walking all layout entry words on every
/// fill of an immutable static `rage_desc_table_layout`. Diagnostics builds
/// cross-check against `matches_transient` and warn once if a title ever
/// mutates layout entries in place without changing its header.
#[inline]
pub(crate) fn matches_transient_fast(layout: u64, expected_hdr: u64, expected_count: u32, existing: &[u32]) -> bool {
    if layout == 0 {
        return false;
    }
    if expected_hdr != 0 && layout_header(layout) == expected_hdr {
        #[cfg(feature = "diagnostics")]
        if !matches_transient(layout, expected_count, existing) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{layout:#x}"),
                    "descriptor tables: transient layout entries changed with identical header (falling back)"
                );
            });
            return false;
        }
        return true;
    }
    matches_transient(layout, expected_count, existing)
}

/// Fast in-place shape check for transient carry builds (`from_before`): returns
/// `true` iff `layout` still has slot count `expected_count` and exact same
/// `(index, class)` entries as `existing`, avoiding clearing/re-populating `entries`.
#[cold]
#[inline(never)]
pub(crate) fn matches_transient(layout: u64, expected_count: u32, existing: &[u32]) -> bool {
    const SHAPE: u32 = INDEX | (3 << CLASS_SHIFT);
    if layout == 0 {
        return false;
    }
    // SAFETY: a layout the title's fill just read, title data.
    let header = unsafe { (layout as *const [u8; 16]).read_unaligned() };
    let count = u32::from(u16::from_le_bytes([header[8], header[9]]));
    if count != expected_count {
        return false;
    }
    let runs = [
        (SRV << CLASS_SHIFT, u32::from(header[11])),
        (UAV << CLASS_SHIFT, u32::from(header[13])),
        (CBV << CLASS_SHIFT, u32::from(header[15])),
    ];
    let total = (runs[0].1 + runs[1].1 + runs[2].1) as usize;
    if total != existing.len() {
        return false;
    }
    let mut at = (layout + 24) as *const u32;
    let existing = &existing[..total];
    let mut idx = 0usize;
    for (class_bits, n) in runs {
        let end = idx + n as usize;
        for &e in &existing[idx..end] {
            // SAFETY: as above, the layout's words (`runs` sums to `total`).
            let word = unsafe { at.read_unaligned() };
            at = unsafe { at.add(1) };
            let k = (word >> 16) & 0x3FF;
            if k >= count || ((e ^ (k | class_bits)) & SHAPE) != 0 {
                return false;
            }
        }
        idx = end;
    }
    true
}

#[cold]
#[inline(never)]
fn reserve_u32_cold(dst: &mut Vec<u32>, extra: usize) {
    dst.reserve(extra);
}

/// Outlined medium/large copy helper for `extend_u32_fast` (`n > 24`):
/// handles `25..=128` words with an ascending AVX2 loop (zero CRT `memcpy` /
/// `MoveSmall4` calls) and falls back to `copy_nonoverlapping` above 512 bytes.
#[inline(never)]
#[allow(unused_mut)]
unsafe fn copy_u32_gt24(mut src: *const u32, mut dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges.
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n > 128 {
                std::ptr::copy_nonoverlapping(src, dst, n);
                return;
            }
            let mut rem = n;
            while rem >= 32 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm256_loadu_si256(src.add(16).cast());
                let d = _mm256_loadu_si256(src.add(24).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(16).cast(), c);
                _mm256_storeu_si256(dst.add(24).cast(), d);
                src = src.add(32);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                src = src.add(16);
                dst = dst.add(16);
            }
            if (rem & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (rem & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_loadu_si128(src.cast()));
                src = src.add(4);
                dst = dst.add(4);
            }
            if (rem & 2) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (rem & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            std::ptr::copy_nonoverlapping(src, dst, n);
        }
    }
}

/// Inline copy for `u32` spans (`n <= 24` inline, `25..=128` outlined AVX2),
/// eliminating CRT `memcpy` / `larp.exe!MoveSmall4` calls on hot `Vec<u32>`
/// appends (`tablefill::entries` was the #1 caller at 23.61% of ETW hits).
#[inline(always)]
unsafe fn copy_u32_vec_fast(src: *const u32, dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges.
    unsafe {
        if n <= 3 {
            if n == 1 {
                *dst = *src;
            } else if n == 2 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
            } else if n == 3 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                *dst.add(2) = *src.add(2);
            }
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n <= 7 {
                let a = _mm_loadu_si128(src.cast());
                let b = _mm_loadu_si128(src.add(n - 4).cast());
                _mm_storeu_si128(dst.cast(), a);
                _mm_storeu_si128(dst.add(n - 4).cast(), b);
                return;
            }
            if n == 8 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                return;
            }
            if n <= 12 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm_loadu_si128(src.add(n - 4).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm_storeu_si128(dst.add(n - 4).cast(), b);
                return;
            }
            if n <= 16 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(n - 8).cast(), b);
                return;
            }
            if n <= 24 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(n - 8).cast(), c);
                return;
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            if n <= 24 {
                let mut i = 0;
                while i + 2 <= n {
                    dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read_unaligned());
                    i += 2;
                }
                if i < n {
                    dst.add(i).write(src.add(i).read());
                }
                return;
            }
        }
        copy_u32_gt24(src, dst, n);
    }
}

/// Fast-path `Vec<u32>::extend_from_slice` for warm reused scratch buffers:
/// keeps the capacity check + inline SIMD copy hot (zero `MoveSmall4` calls
/// for `n <= 128`) and outlines `Vec::reserve` as `#[cold]`.
#[inline(always)]
pub(crate) fn extend_u32_fast(dst: &mut Vec<u32>, src: &[u32]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let len = dst.len();
    if dst.capacity() - len < n {
        reserve_u32_cold(dst, n);
    }
    // SAFETY: `dst` has capacity for at least `len + n` elements, `src` is valid
    // for `n` `u32`s and does not alias `dst`'s uninitialized tail.
    unsafe {
        copy_u32_vec_fast(src.as_ptr(), dst.as_mut_ptr().add(len), n);
        dst.set_len(len + n);
    }
}

#[inline(always)]
fn copy_cached_entries(out: &mut Vec<u32>, slot: &CachedLayout) {
    let len = slot.len as usize;
    if len <= INLINE_LAYOUT_ENTRIES {
        // SAFETY: `read_layout_into_slot` guarantees `len <= INLINE_LAYOUT_ENTRIES`
        // entries are initialized in `slot.inline`.
        let src = unsafe { slot.inline.get_unchecked(..len) };
        extend_u32_fast(out, src);
    } else {
        extend_u32_fast(out, &slot.spill);
    }
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read from its layout now. None for no description or
/// no layout. An entry at or past the table's size is left out (said once).
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    match described {
        Described::None => None,
        Described::Transient(layout) => {
            if layout == 0 {
                return None;
            }
            let hdr = layout_header(layout);
            let set_idx = ((layout.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize) & (LAYOUT_CACHE_SETS - 1);
            LAYOUT_CACHE.with(|cell| {
                // SAFETY: non-reentrant leaf TLS access (`read_layout_into_slot` never calls `entries`).
                let cache = unsafe { &mut *cell.get() };
                let sets: &mut [LayoutSet] = match cache {
                    Some(sets) => sets,
                    None => init_layout_cache(cache),
                };
                // SAFETY: `init_layout_cache` allocates exactly `LAYOUT_CACHE_SETS` (power of 2) sets.
                let set = unsafe { sets.get_unchecked_mut(set_idx) };
                if set.ways[0].layout == layout && set.ways[0].hdr == hdr {
                    if set.mru != 0 {
                        set.mru = 0;
                    }
                    copy_cached_entries(out, &set.ways[0]);
                    return Some(set.ways[0].count);
                }
                if set.ways[1].layout == layout && set.ways[1].hdr == hdr {
                    set.mru = 1;
                    copy_cached_entries(out, &set.ways[1]);
                    return Some(set.ways[1].count);
                }
                let victim = usize::from(set.mru ^ 1);
                set.mru = victim as u8;
                let slot = &mut set.ways[victim];
                let count = read_layout_into_slot(layout, slot);
                slot.layout = layout;
                slot.hdr = hdr;
                slot.count = count;
                copy_cached_entries(out, slot);
                Some(count)
            })
        }
        Described::Persistent(i) => {
            let parsed = persistent()?.parsed.get(i as usize)?.as_ref()?;
            extend_u32_fast(out, &parsed.entries);
            Some(parsed.count)
        }
    }
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// Pre-parsed layout of a persistent table (immutable for the run).
struct ParsedLayout {
    count: u32,
    entries: Box<[u32]>,
}

/// Direct 4 KiB-page lookup table over `[low, high)` for O(1) rejection & direct
/// table dispatch on descriptor writes (capped at 512 MiB span = 256 KiB max):
/// - `PAGE_EMPTY` (`u16::MAX`): no persistent table overlaps this 4 KiB page.
/// - `< PAGE_MULTI` (`0x8000`): unique index into `Persistent::tables`.
/// - `>= PAGE_MULTI`: multiple tables touch this page; low 15 bits hold the lowest
///   table index in `Persistent::tables` that overlaps this page.
const PERSISTENT_PAGE_SHIFT: u64 = 12; // 4 KiB = 128 descriptors
const PERSISTENT_BITMAP_MAX_SPAN: u64 = 512 << 20;
const PAGE_EMPTY: u16 = u16::MAX;
const PAGE_MULTI: u16 = 0x8000;
const PAGE_INDEX_MASK: u16 = 0x7FFF;

/// The persistent tables, by address, and by its index in the title's
/// array each one's pre-parsed layout and count of writes.
struct Persistent {
    tables: Vec<Table>,
    parsed: Box<[Option<ParsedLayout>]>,
    writes: Box<[AtomicU64]>,
    page_table: Box<[u16]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// Index the given persistent descriptor `tables` alongside per-index pre-parsed layouts.
    fn from_tables(mut tables: Vec<Table>, parsed: Box<[Option<ParsedLayout>]>) -> Self {
        tables.sort_by_key(|t| t.start);
        let (low, high) =
            (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
        let writes = (0..parsed.len()).map(|_| AtomicU64::new(0)).collect();
        let span = high.saturating_sub(low);
        let page_table = if span > 0 && span <= PERSISTENT_BITMAP_MAX_SPAN && tables.len() < PAGE_MULTI as usize {
            let pages = ((span - 1) >> PERSISTENT_PAGE_SHIFT) as usize + 1;
            let mut pt = vec![PAGE_EMPTY; pages];
            for (ti, t) in tables.iter().enumerate() {
                if t.end > t.start {
                    let p0 = ((t.start - low) >> PERSISTENT_PAGE_SHIFT) as usize;
                    let p1 = ((t.end - 1 - low) >> PERSISTENT_PAGE_SHIFT) as usize;
                    let ti16 = ti as u16;
                    for slot in &mut pt[p0..=p1] {
                        if *slot == PAGE_EMPTY {
                            *slot = ti16;
                        } else {
                            // `tables` is sorted by `start`, so the existing index is already the minimum.
                            *slot |= PAGE_MULTI;
                        }
                    }
                }
            }
            pt.into_boxed_slice()
        } else {
            Box::new([])
        };
        Self { tables, parsed, writes, page_table, low, high }
    }

    /// The index of the table that begins at `table`.
    #[inline]
    fn at(&self, table: u64) -> Option<u32> {
        if table < self.low || table >= self.high {
            return None;
        }
        if !self.page_table.is_empty() {
            let entry = self.page_table[((table - self.low) >> PERSISTENT_PAGE_SHIFT) as usize];
            if entry == PAGE_EMPTY {
                return None;
            }
            if (entry & PAGE_MULTI) == 0 {
                let t = &self.tables[entry as usize];
                return (t.start == table).then_some(t.index);
            }
            let start_idx = (entry & PAGE_INDEX_MASK) as usize;
            for t in &self.tables[start_idx..] {
                if t.start == table {
                    return Some(t.index);
                }
                if t.start > table {
                    return None;
                }
            }
            return None;
        }
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }

    /// The count of writes into persistent table `i` so far.
    #[inline]
    fn writes(&self, i: u32) -> u64 {
        self.writes.get(i as usize).map_or(0, |w| w.load(Ordering::Acquire))
    }

    /// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
    /// persistent table it meets has its count of writes moved.
    #[inline]
    fn written(&self, dst: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if end <= self.low || dst >= self.high {
            return;
        }
        if !self.page_table.is_empty() {
            let p0 = ((dst.max(self.low) - self.low) >> PERSISTENT_PAGE_SHIFT) as usize;
            let p1 = ((end.min(self.high) - 1 - self.low) >> PERSISTENT_PAGE_SHIFT) as usize;
            if p0 == p1 {
                let entry = self.page_table[p0];
                if entry == PAGE_EMPTY {
                    return;
                }
                if (entry & PAGE_MULTI) == 0 {
                    let t = &self.tables[entry as usize];
                    if t.start < end && t.end > dst {
                        self.writes[t.index as usize].fetch_add(1, Ordering::Release);
                    }
                    return;
                }
                let from = (entry & PAGE_INDEX_MASK) as usize;
                for t in &self.tables[from..] {
                    if t.start >= end {
                        break;
                    }
                    if t.end > dst {
                        self.writes[t.index as usize].fetch_add(1, Ordering::Release);
                    }
                }
                return;
            }
            let mut from = usize::MAX;
            for &entry in &self.page_table[p0..=p1] {
                if entry != PAGE_EMPTY {
                    from = (entry & PAGE_INDEX_MASK) as usize;
                    break;
                }
            }
            if from == usize::MAX {
                return;
            }
            for t in &self.tables[from..] {
                if t.start >= end {
                    break;
                }
                if t.end > dst {
                    self.writes[t.index as usize].fetch_add(1, Ordering::Release);
                }
            }
            return;
        }
        // Fallback when span > 512 MiB or >= 32k tables.
        let from = self.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
        for t in self.tables[from..].iter().take_while(|t| t.start < end) {
            if t.end > dst {
                // Release pairs with `Acquire` in `writes` so table readers
                // observe descriptor writes committed before the bump.
                self.writes[t.index as usize].fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Whether the view descriptor at `handle` lies inside any persistent table.
    #[inline]
    fn contains(&self, handle: u64) -> bool {
        if handle < self.low || handle >= self.high {
            return false;
        }
        if !self.page_table.is_empty() {
            let entry = self.page_table[((handle - self.low) >> PERSISTENT_PAGE_SHIFT) as usize];
            if entry == PAGE_EMPTY {
                return false;
            }
            if (entry & PAGE_MULTI) == 0 {
                let t = &self.tables[entry as usize];
                return handle >= t.start && handle < t.end;
            }
            let from = (entry & PAGE_INDEX_MASK) as usize;
            for t in &self.tables[from..] {
                if t.start > handle {
                    return false;
                }
                if handle < t.end {
                    return true;
                }
            }
            return false;
        }
        let after = self.tables.partition_point(|t| t.start <= handle);
        after != 0 && handle < self.tables[after - 1].end
    }

    /// Whether the byte range `[dst, dst + len)` overlaps any persistent table.
    #[inline]
    fn overlaps(&self, dst: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = dst.saturating_add(len);
        if end <= self.low || dst >= self.high {
            return false;
        }
        if !self.page_table.is_empty() {
            let p0 = ((dst.max(self.low) - self.low) >> PERSISTENT_PAGE_SHIFT) as usize;
            let p1 = ((end.min(self.high) - 1 - self.low) >> PERSISTENT_PAGE_SHIFT) as usize;
            if p0 == p1 {
                let entry = self.page_table[p0];
                if entry == PAGE_EMPTY {
                    return false;
                }
                if (entry & PAGE_MULTI) == 0 {
                    let t = &self.tables[entry as usize];
                    return t.start < end && t.end > dst;
                }
                let from = (entry & PAGE_INDEX_MASK) as usize;
                for t in &self.tables[from..] {
                    if t.start >= end {
                        return false;
                    }
                    if t.end > dst {
                        return true;
                    }
                }
                return false;
            }
            let mut from = usize::MAX;
            for &entry in &self.page_table[p0..=p1] {
                if entry != PAGE_EMPTY {
                    from = (entry & PAGE_INDEX_MASK) as usize;
                    break;
                }
            }
            if from == usize::MAX {
                return false;
            }
            for t in &self.tables[from..] {
                if t.start >= end {
                    return false;
                }
                if t.end > dst {
                    return true;
                }
            }
            return false;
        }
        let from = self.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
        self.tables[from..].iter().take_while(|t| t.start < end).any(|t| t.end > dst)
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
#[inline]
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    persistent_init()
}

#[cold]
#[inline(never)]
fn persistent_init() -> Option<&'static Persistent> {
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut parsed: Vec<Option<ParsedLayout>> = (0..count).map(|_| None).collect();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        let mut entries = Vec::new();
        let slots = read_layout(layout, true, &mut entries);
        parsed[i] = Some(ParsedLayout { count: slots, entries: entries.into_boxed_slice() });
        tables.push(Table {
            start,
            end: start.saturating_add(32u64.saturating_mul(u64::from(slots))),
            index: i as u32,
        });
    }
    let p = PERSISTENT.get_or_init(|| Persistent::from_tables(tables, parsed.into_boxed_slice()));
    tracing::debug!(
        tables = p.tables.len(),
        "descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x}",
        p.low,
        p.high
    );
    Some(p)
}

/// The count of writes into persistent table `i` so far.
#[inline]
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().map_or(0, |p| p.writes(i))
}

/// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
/// persistent table it meets has its count of writes moved.
#[inline]
pub(crate) fn written(dst: u64, len: u64) {
    if let Some(p) = PERSISTENT.get() {
        p.written(dst, len);
    }
}

/// Whether the view descriptor at `handle` lies in a persistent table. Its own
/// host slot is then read by nothing when direct SM 6.6 bindless tracking is
/// off: table entries are read through staged slots found from the title's
/// records (`crate::draw::State::list_entry`), and heap-indexed programs pick
/// among the title's single views.
#[inline]
pub(crate) fn persistent_slot(handle: u64) -> bool {
    PERSISTENT.get().is_some_and(|p| p.contains(handle))
}

/// Whether the descriptor byte range `[dst, dst + len)` overlaps any
/// persistent table, letting `crate::descriptor::copy_run` reject
/// non-persistent copies in O(1).
#[inline]
pub(crate) fn persistent_overlaps(dst: u64, len: u64) -> bool {
    PERSISTENT.get().is_some_and(|p| p.overlaps(dst, len))
}

/// Records `skipped` host descriptor mirror writes skipped for persistent
/// table slots (`crate::descriptor::copy_run`), logging first-hit and
/// power-of-two milestones for Stage 0 visibility without per-frame spam.
#[inline]
pub(crate) fn note_persistent_mirror_skip(skipped: u64) {
    if skipped == 0 {
        return;
    }
    let prev = TOTAL[N::PersistentMirrorSkips as usize].fetch_add(skipped, Relaxed);
    let now = prev.wrapping_add(skipped);
    if prev == 0 || prev.leading_zeros() != now.leading_zeros() {
        log_persistent_mirror_skips(now);
    }
}

#[cold]
#[inline(never)]
fn log_persistent_mirror_skips(persistent_mirror_skips: u64) {
    tracing::info!(
        persistent_mirror_skips,
        "descriptor tables: persistent slot mirror writes skipped"
    );
}

/// What is counted of tables' lists, since the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Fills noted ([`filled`]).
    Fills,
    /// Lists built, of transient and of persistent tables, and the entries
    /// in them.
    BuiltTransient,
    BuiltPersistent,
    Entries,
    /// Of those entries, the ones named by their bytes' place in the heap
    /// view (`crate::draw`'s `bytes_word`); and the views made of such
    /// bytes at a bind, for a stage whose program takes the entry's word as
    /// a slot alone, and those of them for a program that takes every entry
    /// of the table so (a replacement shader, a table reached at a place
    /// the code computes).
    Bytes,
    ByteViews,
    ByteViewsEvery,
    /// Binds that found their table's list standing with nothing owed by
    /// the entries their stage reads, and of them those with no entry of
    /// the list owed (no entry read).
    Found,
    Skipped,
    /// Binds that made entries their stage reads readable, and those
    /// entries.
    Worked,
    WorkedEntries,
    /// Standing lists whose entries were taken again (a record's staged
    /// slot may have moved), whose entries' work became owed again (the
    /// host list's bits of buffer views or of texture views emptied), and
    /// whose entries of buffer objects' copies' work did (a write lock on
    /// an object opened).
    Retaken,
    Emptied,
    Opened,
    /// Lists copied forward into the scratch chunk a bind reads.
    Copied,
    /// Transient lists built from the list of the fill before at their
    /// root slot (`crate::draw`'s `State::stand`): those lists, the entries
    /// they carried from it, and the lists that kept its place (no word
    /// changed).
    Carries,
    Carried,
    CarriesInPlace,
    /// Diagnostics builds' check: carried entries
    /// whose word was found again as a build finds it, and those found
    /// another.
    #[cfg(feature = "diagnostics")]
    CarryCompared,
    #[cfg(feature = "diagnostics")]
    CarryDifferent,
    /// Of the carried words a build finds another for, not counted
    /// different: a slot of a set of views of per-frame memory that ended
    /// (the list's word shows the same view until the list ends).
    #[cfg(feature = "diagnostics")]
    CarrySetEnded,
    /// Root arguments at a bind (`crate::draw`'s `Sent`): tables, views and
    /// blocks of constants sent to the host list, and those not sent as the
    /// list had them.
    RootTables,
    RootTablesSame,
    RootViews,
    RootViewsSame,
    RootConstants,
    RootConstantsSame,
    /// Draws and dispatches dropped for a table nothing described.
    Dropped,
    /// Fills whose layout has +10 or +12 set.
    OddLayouts,
    /// Host descriptor mirror writes skipped for persistent table slots (`S-08`).
    PersistentMirrorSkips,
}

const COUNTS: usize = N::PersistentMirrorSkips as usize + 1;

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet in [`TOTAL`], and how many were added since
/// they last went there.
struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 256;

/// Counts `by` of `n`. The recording threads count at every bind of every
/// table, so each counts for itself and adds to the total [`TOGETHER`] at a
/// time (a report is short of what its threads still hold: under that many
/// additions each); and only where a report is printed (a diagnostics
/// build, or with the card's time). What is rare and says a premise is
/// wrong is counted at once, always.
#[inline(always)]
pub(crate) fn add(n: N, by: u64) {
    if matches!(n, N::Dropped | N::OddLayouts | N::PersistentMirrorSkips) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    add_local(n, by);
}

#[cold]
#[inline(never)]
fn add_local(n: N, by: u64) {
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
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

/// The counts since the last call with `seen`, per frame.
fn since(seen: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|i| {
        let now = TOTAL[i].load(Relaxed);
        let n = now.wrapping_sub(seen[i]);
        seen[i] = now;
        n as f64 / frames
    })
}

/// The counts as a report's text.
fn text(v: &[f64; COUNTS]) -> String {
    let at = |n: N| v[n as usize];
    format!(
        "{:.0} fills noted; lists built {:.0} of transient tables, {:.0} of persistent ones ({:.0} entries, {:.0} of \
         them views named by their bytes' place in the heap view; {:.1} views made of such bytes for a stage whose program \
         takes the entry as a slot alone, {:.1} of them for a program that takes every entry of the table so); binds of a standing list: {:.0} with nothing owed by the entries their stage reads ({:.0} of them with no entry of the \
         list owed: none read), {:.0} that made {:.0} entries readable; {:.0} standing lists taken again (a staged slot \
         may have moved), {:.0} with their entries' work owed again (bits emptied), {:.0} with their buffer objects' \
         entries' work owed again (a write lock on an object opened); {:.1} lists copied forward into a bind's scratch \
         chunk; {:.1} draws or dispatches dropped for a table nothing described; {:.1} fills whose layout has +10 or +12 \
         set; {:.0} transient lists built from the list of the fill before at their root slot, {:.0} entries carried \
         from it, {:.0} of those lists in its place (no word changed); root arguments at a bind, sent and not sent as \
         the host list had them: tables {:.0} and {:.0}, views {:.0} and {:.0}, blocks of constants {:.0} and {:.0}, \
         {:.0} persistent mirror writes skipped{}",
        at(N::Fills),
        at(N::BuiltTransient),
        at(N::BuiltPersistent),
        at(N::Entries),
        at(N::Bytes),
        at(N::ByteViews),
        at(N::ByteViewsEvery),
        at(N::Found),
        at(N::Skipped),
        at(N::Worked),
        at(N::WorkedEntries),
        at(N::Retaken),
        at(N::Emptied),
        at(N::Opened),
        at(N::Copied),
        at(N::Dropped),
        at(N::OddLayouts),
        at(N::Carries),
        at(N::Carried),
        at(N::CarriesInPlace),
        at(N::RootTables),
        at(N::RootTablesSame),
        at(N::RootViews),
        at(N::RootViewsSame),
        at(N::RootConstants),
        at(N::RootConstantsSame),
        at(N::PersistentMirrorSkips),
        carry_check_text(v),
    )
}

/// The check's counts, for [`text`].
fn carry_check_text(_v: &[f64; COUNTS]) -> String {
    #[cfg(feature = "diagnostics")]
    return format!(
        "; check: {:.0} carried words compared with the word a build finds, {:.3} different, {:.3} more a slot of \
         an ended set of views of per-frame memory",
        _v[N::CarryCompared as usize],
        _v[N::CarryDifferent as usize],
        _v[N::CarrySetEnded as usize],
    );
    #[cfg(not(feature = "diagnostics"))]
    String::new()
}

/// The diagnostics report's line (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::debug!("  descriptor tables from the title's fills per frame: {}", text(&since(&SEEN, frames)));
}

/// Behind the report of the card's time (`LARP_CARD_TIMES`): the counts
/// since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&since(&SEEN, frames))
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_layout_cache_and_fast_header_match_raw_parser() {
        // Synthetic rage_desc_table_layout: 24-byte header + 3 entry words (1 SRV @ 2, 1 UAV @ 5, 1 CBV @ 7).
        let mut buf = [0u32; 9];
        // Bytes 8..16 -> buf[2], buf[3]:
        // count = 16 at bytes 8..10; header[11]=1 (SRV), header[13]=1 (UAV), header[15]=1 (CBV).
        let mut hdr = [0u8; 8];
        hdr[0..2].copy_from_slice(&16u16.to_le_bytes());
        hdr[3] = 1; // byte 11: SRV count
        hdr[5] = 1; // byte 13: UAV count
        hdr[7] = 1; // byte 15: CBV count
        buf[2] = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        buf[3] = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        // Entry words from offset 24 -> buf[6..9]: slot index at bits 16..26.
        buf[6] = 2u32 << 16;
        buf[7] = 5u32 << 16;
        buf[8] = 7u32 << 16;

        let ptr = buf.as_ptr() as u64;
        let hdr_u64 = layout_header(ptr);
        assert_ne!(hdr_u64, 0);

        let mut e1 = Vec::new();
        assert_eq!(entries(Described::Transient(ptr), &mut e1), Some(16));
        assert_eq!(e1, vec![2 | (SRV << CLASS_SHIFT), 5 | (UAV << CLASS_SHIFT), 7 | (CBV << CLASS_SHIFT)]);
        // Second call hits LAYOUT_CACHE and returns identical entries.
        let mut e2 = Vec::new();
        assert_eq!(entries(Described::Transient(ptr), &mut e2), Some(16));
        assert_eq!(e2, e1);
        assert!(matches_transient_fast(ptr, hdr_u64, 16, &e1));

        // Mutating header count invalidates fast match and cache cleanly.
        hdr[0..2].copy_from_slice(&20u16.to_le_bytes());
        buf[2] = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let ptr2 = buf.as_ptr() as u64;
        assert!(!matches_transient_fast(ptr2, hdr_u64, 16, &e1));
        let mut e3 = Vec::new();
        assert_eq!(entries(Described::Transient(ptr2), &mut e3), Some(20));
        assert_eq!(e3, e1);
    }

    #[test]
    fn extend_u32_fast_matches_extend_from_slice_for_all_sizes() {
        let src: Vec<u32> = (0..200u32).map(|i| i.wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A).collect();
        for n in 0..=200 {
            let mut got = vec![0xDEAD_BEEF, 0xCAFE_BABE];
            let mut exp = got.clone();
            extend_u32_fast(&mut got, &src[..n]);
            exp.extend_from_slice(&src[..n]);
            assert_eq!(got, exp, "fresh grow mismatch for n={n}");

            // Warm capacity reuse (exact and over-provisioned).
            let mut warm = Vec::with_capacity(n + 5);
            warm.extend_from_slice(&[11, 22, 33]);
            let mut exp_warm = warm.clone();
            extend_u32_fast(&mut warm, &src[..n]);
            exp_warm.extend_from_slice(&src[..n]);
            assert_eq!(warm, exp_warm, "warm reuse mismatch for n={n}");
        }
    }

    #[test]
    fn entries_inline_spill_eviction_and_oob_match_read_layout() {
        fn make_layout(count: u16, n_srv: usize, n_uav: usize, n_cbv: usize, seed: u32) -> Vec<u32> {
            let total = n_srv + n_uav + n_cbv;
            let mut buf = vec![0u32; 6 + total];
            let mut hdr = [0u8; 8];
            hdr[0..2].copy_from_slice(&count.to_le_bytes());
            hdr[3] = n_srv as u8;
            hdr[5] = n_uav as u8;
            hdr[7] = n_cbv as u8;
            buf[2] = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            buf[3] = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
            for i in 0..total {
                let k = (seed.wrapping_add(i as u32 * 3)) % u32::from(count.max(1));
                buf[6 + i] = k << 16;
            }
            buf
        }

        assert_eq!(entries(Described::None, &mut Vec::new()), None);
        assert_eq!(entries(Described::Transient(0), &mut Vec::new()), None);

        // Edge counts spanning inline (0..=8), spill (9..=160), and AVX2/scalar thresholds.
        for &(ns, nu, nc) in &[
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (1, 1, 1),
            (2, 1, 1),
            (3, 2, 2),
            (4, 2, 2),
            (4, 3, 2),
            (6, 4, 2),
            (8, 4, 4),
            (10, 8, 6),
            (12, 8, 5),
            (16, 8, 8),
            (20, 8, 5),
            (32, 16, 16),
            (64, 32, 32),
            (64, 33, 32),
            (80, 40, 40),
        ] {
            let buf = make_layout(200, ns, nu, nc, (ns * 7 + nu * 13 + nc) as u32);
            let ptr = buf.as_ptr() as u64;
            let mut expected = Vec::new();
            let exp_count = read_layout(ptr, false, &mut expected);
            let mut first = Vec::new();
            let mut second = vec![0xFFFF_FFFF];
            assert_eq!(entries(Described::Transient(ptr), &mut first), Some(exp_count));
            assert_eq!(first, expected, "miss mismatch ({ns},{nu},{nc})");
            assert_eq!(entries(Described::Transient(ptr), &mut second), Some(exp_count));
            assert_eq!(&second[1..], expected.as_slice(), "hit mismatch ({ns},{nu},{nc})");
        }

        // Filtered OOB entries (`total > INLINE_LAYOUT_ENTRIES` shrinking to `<= INLINE_LAYOUT_ENTRIES`).
        let mut oob = make_layout(4, 4, 3, 3, 1);
        for i in 0..6 {
            oob[6 + i] = 10u32 << 16; // k >= count (4), dropped
        }
        let oob_ptr = oob.as_ptr() as u64;
        let mut exp_oob = Vec::new();
        read_layout(oob_ptr, false, &mut exp_oob);
        assert!(exp_oob.len() <= INLINE_LAYOUT_ENTRIES);
        let mut got_oob_miss = Vec::new();
        let mut got_oob_hit = Vec::new();
        assert_eq!(entries(Described::Transient(oob_ptr), &mut got_oob_miss), Some(4));
        assert_eq!(entries(Described::Transient(oob_ptr), &mut got_oob_hit), Some(4));
        assert_eq!(got_oob_miss, exp_oob);
        assert_eq!(got_oob_hit, exp_oob);

        // Find 3 distinct layout addresses that collide on the exact same cache set to exercise
        // way-0 hit, way-1 hit (LRU flip without struct swap), and inline <-> spill eviction.
        let set_of = |addr: u64| ((addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize) & (LAYOUT_CACHE_SETS - 1);
        let pool: Vec<Vec<u32>> = (0..4096)
            .map(|i| {
                let (ns, nu, nc) = match i % 3 {
                    0 => (2, 1, 1),   // inline (4)
                    1 => (10, 4, 2),  // spill (16)
                    _ => (1, 1, 1),   // inline (3)
                };
                make_layout(64, ns, nu, nc, i as u32)
            })
            .collect();
        let mut by_set: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
        let mut trio = None;
        for (i, b) in pool.iter().enumerate() {
            let s = set_of(b.as_ptr() as u64);
            let list = by_set.entry(s).or_default();
            list.push(i);
            if list.len() == 3 {
                trio = Some([list[0], list[1], list[2]]);
                break;
            }
        }
        let [ia, ib, ic] = trio.expect("pigeonhole guarantees 3 colliding addresses in 4096 allocs");
        for idx in [ia, ib, ia, ib, ic, ia, ib, ic] {
            let ptr = pool[idx].as_ptr() as u64;
            let mut exp = Vec::new();
            let ec = read_layout(ptr, false, &mut exp);
            let mut got = Vec::new();
            assert_eq!(entries(Described::Transient(ptr), &mut got), Some(ec));
            assert_eq!(got, exp, "collision sequence mismatch idx={idx}");
        }
    }

    #[test]
    fn persistent_slot_and_overlaps_cover_page_table_and_fallback() {
        let empty = Persistent::from_tables(Vec::new(), Box::new([]));
        assert!(!empty.contains(0x1000));
        assert!(!empty.overlaps(0x1000, 32));

        // Page 0: table 0 spans into page 1; table 1 overlaps table 0 in page 1 (`PAGE_MULTI`).
        // Page 2: empty gap.
        // Page 3: table 2 is disjoint; table 3 shares page 3 (`PAGE_MULTI`).
        let origin = 0x10_0000u64;
        let tables = vec![
            Table { start: origin + 0x1000, end: origin + 0x1080, index: 2 },
            Table { start: origin + 0x0000, end: origin + 0x1200, index: 0 },
            Table { start: origin + 0x3000, end: origin + 0x3040, index: 1 },
            Table { start: origin + 0x3200, end: origin + 0x3280, index: 3 },
        ];
        let parsed = vec![None, None, None, None].into_boxed_slice();
        let p = Persistent::from_tables(tables, parsed);
        assert!(!p.page_table.is_empty());

        assert!(!p.contains(origin - 32));
        assert!(p.contains(origin));
        assert!(p.contains(origin + 0x0FFF));
        assert!(p.contains(origin + 0x1000)); // covered by both table 0 and table 2
        assert!(p.contains(origin + 0x11FF));
        assert!(!p.contains(origin + 0x1200)); // exclusive end
        assert!(!p.contains(origin + 0x2000)); // empty gap page
        assert!(p.contains(origin + 0x3000));
        assert!(!p.contains(origin + 0x3040));
        assert!(!p.contains(origin + 0x3100)); // intra-page gap between table 1 and table 3
        assert!(p.contains(origin + 0x3200));
        assert!(!p.contains(origin + 0x3280));

        assert!(!p.overlaps(origin, 0));
        assert!(!p.overlaps(origin - 64, 64));
        assert!(p.overlaps(origin - 32, 64));
        assert!(!p.overlaps(origin + 0x1200, 0x1E00));
        assert!(p.overlaps(origin + 0x1200, 0x1E01));
        assert!(!p.overlaps(origin + 0x3100, 0x100));
        assert!(p.overlaps(origin + 0x3100, 0x101));
        assert!(!p.overlaps(origin + 0x3280, 64));

        // `written` continues bumping write generations for overlapping persistent tables.
        p.written(origin + 0x1000, 32);
        assert_eq!(p.writes(0), 1);
        assert_eq!(p.writes(2), 1);
        assert_eq!(p.writes(1), 0);
        assert_eq!(p.writes(3), 0);

        // Fallback path (`span > PERSISTENT_BITMAP_MAX_SPAN`, empty `page_table`).
        let far = origin + PERSISTENT_BITMAP_MAX_SPAN + 0x1000;
        let fb_tables = vec![
            Table { start: origin, end: origin + 0x40, index: 0 },
            Table { start: far, end: far + 0x80, index: 1 },
        ];
        let fb = Persistent::from_tables(fb_tables, vec![None, None].into_boxed_slice());
        assert!(fb.page_table.is_empty());
        assert!(fb.contains(origin));
        assert!(fb.contains(origin + 0x3F));
        assert!(!fb.contains(origin + 0x40));
        assert!(!fb.contains(origin + 0x10_0000));
        assert!(fb.contains(far + 0x20));
        assert!(!fb.contains(far + 0x80));
        assert!(!fb.overlaps(origin + 0x40, 0x1000));
        assert!(fb.overlaps(far - 32, 64));
        fb.written(far, 32);
        assert_eq!(fb.writes(1), 1);

        // Stage 0 counter + report formatting.
        let before = TOTAL[N::PersistentMirrorSkips as usize].load(Relaxed);
        note_persistent_mirror_skip(0);
        note_persistent_mirror_skip(5);
        let after = TOTAL[N::PersistentMirrorSkips as usize].load(Relaxed);
        assert!(after >= before + 5);
        let mut counts = [0.0f64; COUNTS];
        counts[N::PersistentMirrorSkips as usize] = 42.0;
        assert!(text(&counts).contains("42 persistent mirror writes skipped"));
    }
}
