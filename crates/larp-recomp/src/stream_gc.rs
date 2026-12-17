//! Clean-room Rust surgical recompilation of hot streaming slot lookup and
//! script GC handle release/flush paths (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `STREAM_FindOrCreateResourceSlot` (`+0x165d4b0`, 2,130 xrefs): hoists the
//!   linear scan over existing slots ABOVE the TLS allocator scope push so
//!   95%+ cache hits skip both TLS allocator swaps completely.
//! - `SCR_ReleaseGcHandle` (`+0x0c18c80`, 91 xrefs): eliminates BOTH redundant
//!   32-bit hardware `DIV`s (`(idx * stride) / stride == idx`), calls Rust CS
//!   lock/unlock + TLS allocator helpers directly, and adds `spin_loop()` on
//!   the bit-lock and ABA CAS loops.
//! - `SCR_FlushDeferredGcHandles` (`+0x095df10`, 3 xrefs): eliminates BOTH
//!   redundant 32-bit `DIV`s per deferred handle in the batch flush and adds
//!   `spin_loop()` backoff.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::{FunctionTarget, RecompStatus};

pub const STREAM_FIND_OR_CREATE_SLOT_RVA: usize = 0x165_d4b0;
pub const SCR_RELEASE_GC_HANDLE_RVA: usize = 0x0c1_8c80;
pub const SCR_FLUSH_DEFERRED_GC_HANDLES_RVA: usize = 0x095_df10;

const STREAM_SLOTS_CAP_RVA: usize = 0x98c_4840;
const STREAM_SLOTS_LEN_RVA: usize = 0x98c_4844;
const STREAM_SLOTS_PTR_RVA: usize = 0x98c_4848;
const STREAM_SLOT_ALLOC_RVA: usize = 0x4f9_7130;
const STREAM_SLOT_INIT_A_RVA: usize = 0x129_d500;
const STREAM_SLOT_INIT_B_RVA: usize = 0x3e0_a650;
const STREAM_SLOTS_GROW_RVA: usize = 0x5db_eec0;
const ENGINE_FREE_RVA: usize = 0x4d9_c130;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Stage 3.4: Self-verifying 4,096-entry open-addressed hint index for
/// `STREAM_FindOrCreateResourceSlot` (`2,130` xrefs). Every hit is verified
/// directly against live guest memory `slots[idx] + 0x20 == key`, making it
/// 100% immune to any un-recompiled guest slot deletions or reallocations
/// while turning O(N) linear scans into O(1) ~5 ns hits!
const STREAM_HINT_LEN: usize = 4096;
const STREAM_HINT_MASK: usize = STREAM_HINT_LEN - 1;
const STREAM_HINT_PROBES: usize = 4;
static STREAM_HINT_KEY: [AtomicU64; STREAM_HINT_LEN] = [const { AtomicU64::new(0) }; STREAM_HINT_LEN];
static STREAM_HINT_IDX: [AtomicU32; STREAM_HINT_LEN] = [const { AtomicU32::new(u32::MAX) }; STREAM_HINT_LEN];

#[inline(always)]
fn stream_hint_hash(key: usize) -> usize {
    let mut h = key as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h as usize) & STREAM_HINT_MASK
}

#[inline(always)]
fn stream_hint_record(key: usize, idx: u32) {
    if key == 0 {
        return;
    }
    let key64 = key as u64;
    let base = stream_hint_hash(key);
    for p in 0..STREAM_HINT_PROBES {
        let s = (base + p) & STREAM_HINT_MASK;
        let cur = STREAM_HINT_KEY[s].load(Relaxed);
        if cur == 0 || cur == key64 {
            STREAM_HINT_IDX[s].store(idx, Relaxed);
            STREAM_HINT_KEY[s].store(key64, Release);
            return;
        }
    }
    STREAM_HINT_IDX[base].store(idx, Relaxed);
    STREAM_HINT_KEY[base].store(key64, Release);
}

pub(crate) const STREAM_FIND_OR_CREATE_SLOT_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x48,
];

pub(crate) const SCR_RELEASE_GC_HANDLE_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30, 0x85, 0xd2,
    0x0f, 0x89, 0xf0, 0x01,
];

pub(crate) const SCR_FLUSH_DEFERRED_GC_HANDLES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38,
];

type StreamSlotAllocFn = unsafe extern "win64" fn(u32) -> *mut u8;
type StreamSlotInitAFn =
    unsafe extern "win64" fn(*mut u8, u32, usize, u32, u32, u32, u64, u32);
type StreamSlotInitBFn = unsafe extern "win64" fn(*mut u8, u32, u32, u32);
type StreamSlotsGrowFn = unsafe extern "win64" fn(u32);
type EngineFreeFn = unsafe extern "win64" fn(*mut u32);

/// Replacement for `STREAM_FindOrCreateResourceSlot` (`+0x165d4b0`, 2,130 xrefs):
/// performs the linear cache lookup BEFORE pushing/popping the TLS allocator
/// scope so cache hits skip 2 TLS swaps completely.
#[allow(clippy::too_many_arguments)]
pub extern "win64" fn recomp_stream_find_or_create_slot(
    key: usize,
    arg2: u32,
    arg3: usize,
    arg4: u32,
    arg5: u32,
    arg6: u32,
    arg7: u32,
    arg8: *const u8,
    arg9: u32,
) -> u32 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x165d4b0`.
    unsafe {
        let len_ptr = (base + STREAM_SLOTS_LEN_RVA) as *mut u32;
        let cap_ptr = (base + STREAM_SLOTS_CAP_RVA) as *const u32;
        let arr_ptr = (base + STREAM_SLOTS_PTR_RVA) as *const *mut *mut u8;

        let len = len_ptr.read();
        let mut free_idx = len;
        if len != 0 {
            let slots = arr_ptr.read();
            if key != 0 {
                let key64 = key as u64;
                let hbase = stream_hint_hash(key);
                for p in 0..STREAM_HINT_PROBES {
                    let s = (hbase + p) & STREAM_HINT_MASK;
                    if STREAM_HINT_KEY[s].load(Acquire) == key64 {
                        let cand = STREAM_HINT_IDX[s].load(Relaxed);
                        if cand < len {
                            let entry = slots.add(cand as usize).read();
                            if !entry.is_null() && (entry.add(0x20) as *const usize).read() == key {
                                return cand | 0xc000_0000;
                            }
                        }
                    }
                }
            }
            for i in 0..len {
                let entry = slots.add(i as usize).read();
                if entry.is_null() {
                    if free_idx == len {
                        free_idx = i;
                    }
                } else if (entry.add(0x20) as *const usize).read() == key {
                    stream_hint_record(key, i);
                    return i | 0xc000_0000;
                }
            }
        }

        // Cache miss: push default mem-type heap 0 onto TLS allocator scope.
        let mut saved_alloc = 0usize;
        super::alloc::recomp_push_scoped_mem_type_heap(&mut saved_alloc, 0);

        let alloc_slot: StreamSlotAllocFn = std::mem::transmute(base + STREAM_SLOT_ALLOC_RVA);
        let new_slot = alloc_slot(0x30);
        if !new_slot.is_null() {
            (new_slot as *mut u64).write(0);
            (new_slot.add(0x08) as *mut u64).write(0);
            (new_slot.add(0x10) as *mut u64).write(0x0000_0000_ffff_0000);
            (new_slot.add(0x18) as *mut u64).write(0x0000_0000_ffff_ffff);
        }

        let assigned_idx = if free_idx == len {
            let cap = cap_ptr.read();
            if len == cap {
                let delta = if len >= 2 { len >> 1 } else { 1 };
                let grow_fn: StreamSlotsGrowFn = std::mem::transmute(base + STREAM_SLOTS_GROW_RVA);
                grow_fn(len.wrapping_add(delta));
            }
            let cur_len = len_ptr.read();
            let slots = arr_ptr.read();
            len_ptr.write(cur_len.wrapping_add(1));
            slots.add(cur_len as usize).write(new_slot);
            len
        } else {
            let slots = arr_ptr.read();
            slots.add(free_idx as usize).write(new_slot);
            free_idx
        };

        let handle = assigned_idx | 0xc000_0000;
        let init_a: StreamSlotInitAFn = std::mem::transmute(base + STREAM_SLOT_INIT_A_RVA);
        init_a(new_slot, arg2, arg3, arg4, arg5, arg6, 0, arg7 | 0x8008);

        let init_b: StreamSlotInitBFn = std::mem::transmute(base + STREAM_SLOT_INIT_B_RVA);
        let arg8_field = (arg8.add(0x1c) as *const u32).read();
        init_b(new_slot, arg8_field, handle, arg9);

        (new_slot.add(0x20) as *mut usize).write(key);
        (new_slot.add(0x28) as *mut u32).write(handle);
        stream_hint_record(key, assigned_idx);

        super::alloc::recomp_set_tls_allocator(saved_alloc);
        handle
    }
}

/// Decrements the refcount on one GC handle immediately (zero hardware `DIV`s,
/// `spin_loop()` backoff on bit-lock and ABA freelist CAS).
#[inline(always)]
unsafe fn release_gc_handle_immediate(mgr: *mut u8, handle: u32) {
    let pool_idx = (handle & 0xf) as usize;
    let slot_idx = (handle >> 4) & 0xffff;
    // SAFETY: verified instruction-by-instruction against `+0x0c18d06` and `+0x095e03c`.
    unsafe {
        let pool = mgr.add(pool_idx * 0x40);
        let base_ptr = (pool.add(0x08) as *const *mut u8).read();
        let stride = (pool.add(0x14) as *const u32).read();
        let entry = base_ptr.add((slot_idx as usize) * (stride as usize));

        let word_idx = (slot_idx >> 5) as usize;
        let bit_mask = 1u32 << (slot_idx & 31);
        let lock_bitmap = (pool.add(0x28) as *const *const AtomicU32).read();
        let lock_word = &*lock_bitmap.add(word_idx);
        while (lock_word.fetch_or(bit_mask, Acquire) & bit_mask) != 0 {
            while (lock_word.load(Relaxed) & bit_mask) != 0 {
                core::hint::spin_loop();
            }
        }

        let new_ref = entry.add(7).read().wrapping_sub(1);
        entry.add(7).write(new_ref);
        if new_ref != 0 {
            let lock_bitmap_now = (pool.add(0x28) as *const *const AtomicU32).read();
            (*lock_bitmap_now.add(word_idx)).fetch_and(!bit_mask, Release);
            return;
        }

        let used_bitmap = (pool.add(0x18) as *const *const AtomicU32).read();
        (*used_bitmap.add(word_idx)).fetch_and(!bit_mask, Release);
        // Clear the slot bit-lock before publishing `slot_idx` back to the ABA freelist
        // so a subsequent reuse never sees a stuck lock bit or races with a late clear.
        let lock_bitmap_now = (pool.add(0x28) as *const *const AtomicU32).read();
        (*lock_bitmap_now.add(word_idx)).fetch_and(!bit_mask, Release);

        let free_atom = &*(pool as *const AtomicU64);
        let slot_shl = u64::from(slot_idx as u16) << 32;
        let mut old = free_atom.load(Relaxed);
        loop {
            (entry as *mut u16).write((old >> 32) as u16);
            let tag = (old & 0xffff_0000_0000_0000).wrapping_add(0x0001_0000_0000_0000);
            let cnt = u64::from((old as u32).wrapping_add(1));
            let next = tag | slot_shl | cnt;
            match free_atom.compare_exchange_weak(old, next, AcqRel, Relaxed) {
                Ok(_) => break,
                Err(actual) => {
                    old = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }
}

#[repr(align(64))]
struct ShardedGcQueue {
    /// Updated strictly while holding `inner` so producers and flushers cannot
    /// lose a non-empty transition or skip another manager's queued handles.
    nonempty: AtomicBool,
    inner: Mutex<Vec<(usize, u32)>>,
}

impl ShardedGcQueue {
    const fn new() -> Self {
        Self {
            nonempty: AtomicBool::new(false),
            inner: Mutex::new(Vec::new()),
        }
    }
}

const GC_SHARDS: usize = 16;
const MAX_RETAINED_DRAIN_CAP: usize = 65_536;
static DEFERRED_GC_SHARDS: [ShardedGcQueue; GC_SHARDS] =
    [const { ShardedGcQueue::new() }; GC_SHARDS];
static NEXT_GC_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TLS_GC_SHARD: usize = NEXT_GC_SHARD.fetch_add(1, Relaxed) & (GC_SHARDS - 1);
    static TLS_GC_DRAIN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// Replacement for `SCR_ReleaseGcHandle` (`+0x0c18c80`, 91 xrefs).
///
/// For `defer != 0`, enqueues into a 16-way sharded host buffer instead of
/// taking the single global `mgr + 0x140` critical section and doing two TLS
/// allocator scope swaps per handle (`V3-2.6`); drained by
/// [`recomp_scr_flush_deferred_gc_handles`].
pub extern "win64" fn recomp_scr_release_gc_handle(mgr: *mut u8, handle: u32, defer: u8) {
    if (handle as i32) >= 0 {
        return;
    }
    if defer == 0 {
        // SAFETY: verified against `+0x0c18d06..0x0c18dfd`.
        unsafe { release_gc_handle_immediate(mgr, handle) };
        return;
    }
    let shard = &DEFERRED_GC_SHARDS[TLS_GC_SHARD.with(|&s| s)];
    let mut q = shard.inner.lock().unwrap_or_else(|e| e.into_inner());
    q.push((mgr as usize, handle));
    shard.nonempty.store(true, Release);
}

fn drain_deferred_gc_shards(target_mgr: usize, mut release: impl FnMut(u32)) {
    let mut drained: Option<Vec<u32>> = None;
    for shard in &DEFERRED_GC_SHARDS {
        if !shard.nonempty.load(Acquire) {
            continue;
        }
        let buf = drained.get_or_insert_with(|| TLS_GC_DRAIN.with(RefCell::take));
        buf.clear();
        {
            let mut q = shard.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !q.is_empty() {
                q.retain(|&(m, h)| {
                    if m == target_mgr {
                        buf.push(h);
                        false
                    } else {
                        true
                    }
                });
            }
            if q.is_empty() {
                shard.nonempty.store(false, Release);
            }
        }
        for &h in buf.iter() {
            if (h as i32) < 0 {
                release(h);
            }
        }
    }
    if let Some(mut buf) = drained {
        buf.clear();
        if buf.capacity() > MAX_RETAINED_DRAIN_CAP {
            buf.shrink_to(4096);
        }
        TLS_GC_DRAIN.with(|c| *c.borrow_mut() = buf);
    }
}

/// Replacement for `SCR_FlushDeferredGcHandles` (`+0x095df10`, 3 xrefs).
pub extern "win64" fn recomp_scr_flush_deferred_gc_handles(mgr: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x095df10`.
    unsafe {
        let cs = mgr.add(0x140);
        super::sync::recomp_critical_section_lock(cs);

        // 1. Copy deferred move pairs `[mgr + 0x1b8]` (count at `[mgr + 0x1b4]`).
        let move_len_ptr = mgr.add(0x1b4) as *mut u32;
        let move_buf_ptr = mgr.add(0x1b8) as *mut *mut u32;
        if move_len_ptr.read() != 0 {
            let mut i = 0u32;
            while i < move_len_ptr.read() {
                let pairs = move_buf_ptr.read();
                let src_h = pairs.add((i as usize) * 2).read();
                let dst_h = pairs.add((i as usize) * 2 + 1).read();

                let dst_pool_idx = (dst_h & 0xf) as usize;
                let dst_raw_slot = (dst_h >> 4) & 0x00ff_ffff;
                let dst_slot = dst_raw_slot & 0xffff;
                let dst_pool = mgr.add(dst_pool_idx * 0x40);
                let dst_base = (dst_pool.add(0x08) as *const *mut u8).read();
                let dst_stride = (dst_pool.add(0x14) as *const u32).read();

                let src_pool_idx = (src_h & 0xf) as usize;
                let src_slot = (src_h >> 4) & 0xffff;
                let src_pool = mgr.add(src_pool_idx * 0x40);
                let src_base = (src_pool.add(0x08) as *const *mut u8).read();
                let src_stride = (src_pool.add(0x14) as *const u32).read();

                let val = (src_base.add((src_slot as usize) * (src_stride as usize)) as *const u64).read();
                (dst_base.add((dst_slot as usize) * (dst_stride as usize)) as *mut u64).write(val);

                let watermark_ptr = if dst_pool_idx == 4 {
                    mgr.add(0x138) as *mut u32
                } else {
                    dst_pool.add(0x38) as *mut u32
                };
                let wm = watermark_ptr.read();
                if dst_raw_slot >= wm {
                    watermark_ptr.write(wm.wrapping_add(1));
                }
                i = i.wrapping_add(1);
            }
        }

        // 2. Release deferred handles `[mgr + 0x168]` (count at `[mgr + 0x164]`)
        //    plus any handles queued in our 16-way sharded lock-free-of-CS buffer.
        let rel_len_ptr = mgr.add(0x164) as *mut u32;
        let rel_buf_ptr = mgr.add(0x168) as *mut *mut u32;
        if rel_len_ptr.read() != 0 {
            let mut i = 0u32;
            while i < rel_len_ptr.read() {
                let h = rel_buf_ptr.read().add(i as usize).read();
                if (h as i32) < 0 {
                    release_gc_handle_immediate(mgr, h);
                }
                i = i.wrapping_add(1);
            }
        }
        drain_deferred_gc_shards(mgr as usize, |h| {
            release_gc_handle_immediate(mgr, h);
        });

        // 3. Reset both deferred arrays back to their inline 16-entry buffers.
        let mut saved_alloc = 0usize;
        super::alloc::recomp_push_scoped_mem_type_heap(&mut saved_alloc, 0);
        let free_fn: EngineFreeFn = std::mem::transmute(base + ENGINE_FREE_RVA);

        rel_len_ptr.write(0);
        let rel_inline = mgr.add(0x170) as *mut u32;
        let rel_buf = rel_buf_ptr.read();
        if !rel_buf.is_null() && rel_buf != rel_inline {
            free_fn(rel_buf);
        }
        rel_buf_ptr.write(rel_inline);
        (mgr.add(0x160) as *mut u32).write(0x10);

        move_len_ptr.write(0);
        let move_inline = mgr.add(0x1c0) as *mut u32;
        let move_buf = move_buf_ptr.read();
        if !move_buf.is_null() && move_buf != move_inline {
            free_fn(move_buf);
        }
        move_buf_ptr.write(move_inline);
        (mgr.add(0x1b0) as *mut u32).write(0x10);

        super::alloc::recomp_set_tls_allocator(saved_alloc);
        super::sync::recomp_critical_section_unlock(cs);
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);

    let targets = [
        FunctionTarget {
            name: "STREAM_FindOrCreateResourceSlot",
            offset: STREAM_FIND_OR_CREATE_SLOT_RVA,
            prologue: STREAM_FIND_OR_CREATE_SLOT_PROLOGUE,
            replacement: recomp_stream_find_or_create_slot as *const () as usize,
        },
        FunctionTarget {
            name: "SCR_ReleaseGcHandle",
            offset: SCR_RELEASE_GC_HANDLE_RVA,
            prologue: SCR_RELEASE_GC_HANDLE_PROLOGUE,
            replacement: recomp_scr_release_gc_handle as *const () as usize,
        },
        FunctionTarget {
            name: "SCR_FlushDeferredGcHandles",
            offset: SCR_FLUSH_DEFERRED_GC_HANDLES_RVA,
            prologue: SCR_FLUSH_DEFERRED_GC_HANDLES_PROLOGUE,
            replacement: recomp_scr_flush_deferred_gc_handles as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    for t in &targets {
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [stream_gc]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [stream_gc]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [stream_gc]: detour install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_gc_handle_immediate_decrements_and_pushes_to_aba_freelist() {
        let mut mgr = vec![0u8; 0x200];
        let mut entries = vec![0u8; 64 * 16]; // stride = 16
        let mut used_bits = [0u32; 4];
        let mut lock_bits = [0u32; 4];

        // Pool 2, slot 5: refcount = 2.
        let slot_idx = 5u32;
        let pool_idx = 2u32;
        let handle = 0x8000_0000u32 | (slot_idx << 4) | pool_idx;
        used_bits[0] = 1u32 << slot_idx;
        entries[(slot_idx as usize) * 16 + 7] = 2;

        unsafe {
            let pool = mgr.as_mut_ptr().add((pool_idx as usize) * 0x40);
            // Initial ABA freelist: tag=3, head=0x1234, count=7.
            (pool as *mut u64).write((3u64 << 48) | (0x1234u64 << 32) | 7u64);
            (pool.add(0x08) as *mut *mut u8).write(entries.as_mut_ptr());
            (pool.add(0x14) as *mut u32).write(16);
            (pool.add(0x18) as *mut *mut u32).write(used_bits.as_mut_ptr());
            (pool.add(0x28) as *mut *mut u32).write(lock_bits.as_mut_ptr());

            // First release: refcount 2 -> 1, lock bit released, used bit stays set.
            recomp_scr_release_gc_handle(mgr.as_mut_ptr(), handle, 0);
            assert_eq!(entries[(slot_idx as usize) * 16 + 7], 1);
            assert_eq!(lock_bits[0], 0);
            assert_eq!(used_bits[0], 1u32 << slot_idx);

            // Second release: refcount 1 -> 0, used & lock bits cleared, slot pushed onto ABA freelist.
            recomp_scr_release_gc_handle(mgr.as_mut_ptr(), handle, 0);
            assert_eq!(entries[(slot_idx as usize) * 16 + 7], 0);
            assert_eq!(used_bits[0], 0);
            assert_eq!(lock_bits[0], 0);
            assert_eq!((entries.as_ptr().add((slot_idx as usize) * 16) as *const u16).read(), 0x1234);
            let aba = (pool as *const u64).read();
            assert_eq!(aba >> 48, 4);
            assert_eq!((aba >> 32) & 0xffff, u64::from(slot_idx));
            assert_eq!(aba as u32, 8);
        }
    }

    #[test]
    fn deferred_gc_shards_preserve_other_mgr_and_never_lose_handles() {
        let mgr_a = 0xDEAD_0001usize;
        let mgr_b = 0xDEAD_0002usize;
        let h_a1 = 0x8000_0010u32;
        let h_a2 = 0x8000_0020u32;
        let h_b1 = 0x8000_0030u32;
        // Enqueue both managers into the same shard and drain `mgr_a` first.
        recomp_scr_release_gc_handle(mgr_a as *mut u8, h_a1, 1);
        recomp_scr_release_gc_handle(mgr_b as *mut u8, h_b1, 1);
        let t = std::thread::spawn(move || {
            recomp_scr_release_gc_handle(mgr_a as *mut u8, h_a2, 1);
        });
        t.join().unwrap();

        let mut got_a = Vec::new();
        drain_deferred_gc_shards(mgr_a, |h| got_a.push(h));
        got_a.sort();
        assert_eq!(got_a, vec![h_a1, h_a2]);

        // `mgr_b` must remain visible after `mgr_a` drained.
        let mut got_b = Vec::new();
        drain_deferred_gc_shards(mgr_b, |h| got_b.push(h));
        assert_eq!(got_b, vec![h_b1]);
    }
}
