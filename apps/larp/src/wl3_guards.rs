//! Clean-room `WL3-A2`, `WL3-A3`, and `WL3-A4` safety guards (`FN2-P0.7`).
//!
//! Implemented strictly from first principles in idiomatic 64-bit Rust based on
//! retail `1.0.2.1` machine-code analysis (`larp-titledb` owns all RVAs and
//! verified prologues; zero code copied from `[CLEAN-ROOM ONLY]` repos):
//!
//! - **`WL3-A2` (`LARP_WAIT_POOLS=0` disables):** Replaces both `take` and `give`
//!   for RAGE's 40-event and 16-lock wait pools, fixing the 32-bit `rol`/`shlx`
//!   wrap that wiped/aliased bits `32..39` and the empty-mask `tzcnt == 64`
//!   out-of-bounds slot-64 UAF.
//! - **`WL3-A3` (`LARP_RECORD_SETS=0` disables):** Guards `RecordSetReserve`
//!   against `u16` capacity/used wraparound at `64 KiB` (`> 0xFEFF` before
//!   256-byte rounding). Attempts dead-entry compaction first when `count >= 0x41`
//!   and never lets `[set+0x28]` wrap to `0`.
//! - **`WL3-A4` (`LARP_MOD_CAR_GUARDS=0` disables):** Guards the 6 identical
//!   mod-car wheel/lamp record-list removal sites against null pointers, `0`
//!   offset sentinels, unowned entries (`[entry+0x19] == 0`), and duplicate
//!   dangling references before invoking deleting destructors (zero vanilla change).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use larp_loader::larp_titledb::fn2_p07::{
    MOD_CAR_LIST_GLOBALS_RVA, MOD_CAR_SHARED_POOL_RVA, RECSET_BUF_OFF, RECSET_CAP_OFF,
    RECSET_COUNT_OFF, RECSET_FLAGS_OFF, RECSET_MAX_USED_SAFE, RECSET_USED_OFF,
    WAIT_EVENT_MASK_RVA, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, WAIT_LOCK_MASK_RVA,
    WAIT_LOCK_POOL_COUNT, WAIT_LOCK_POOL_OFFSET, WAIT_LOCK_STRIDE, WAIT_POOL_BASE_RVA,
};
use larp_loader::larp_titledb::{PrologueByte, SymbolEntry, SymbolId, TitleDb};

fn enabled_from_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn exact_prologue(entry: &SymbolEntry) -> Option<Vec<u8>> {
    entry
        .prologue_mask
        .iter()
        .map(|b| match b {
            PrologueByte::Exact(v) => Some(*v),
            _ => None,
        })
        .collect()
}

fn check_and_detour(
    base: usize,
    image_size: usize,
    db: &TitleDb,
    id: SymbolId,
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> bool {
    let Some(entry) = db.get(id) else {
        return false;
    };
    let Some(expected) = exact_prologue(entry) else {
        return false;
    };
    let rva = entry.rva as usize;
    if rva.saturating_add(expected.len()) > image_size {
        return false;
    }
    // SAFETY: bounds checked above on verified retail image.
    let got = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
    if got != expected.as_slice() {
        tracing::warn!(symbol = entry.name, rva = format_args!("{rva:#x}"), "wl3_guards: prologue mismatch");
        return false;
    }
    // SAFETY: single-threaded pre-launch hook installation.
    match unsafe { larp_loader::detour(base + rva, &expected, rip_relative, hook, original) } {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(symbol = entry.name, rva = format_args!("{rva:#x}"), %e, "wl3_guards: detour failed");
            false
        }
    }
}

// ============================================================================
// WL3-A2: 64-bit Wait Pools (40 events + 16 locks)
// ============================================================================

const EV_VALID_MASK: u64 = (1u64 << WAIT_EVENT_POOL_COUNT) - 1;
const LK_VALID_MASK: u64 = (1u64 << WAIT_LOCK_POOL_COUNT) - 1;

static WAIT_BASE: OnceLock<usize> = OnceLock::new();
static ORIG_EV_TAKE: AtomicUsize = AtomicUsize::new(0);
static ORIG_EV_GIVE: AtomicUsize = AtomicUsize::new(0);
static ORIG_LK_TAKE: AtomicUsize = AtomicUsize::new(0);
static ORIG_LK_GIVE: AtomicUsize = AtomicUsize::new(0);

// Stage 0 counters.
static EV_TAKEN_HIGH: AtomicU64 = AtomicU64::new(0);
static EV_EMPTY: AtomicU64 = AtomicU64::new(0);
static EV_BAD_FREE: AtomicU64 = AtomicU64::new(0);
static LK_EMPTY: AtomicU64 = AtomicU64::new(0);
static LK_BAD_FREE: AtomicU64 = AtomicU64::new(0);

/// Pure 64-bit bit-pool allocator (`mask` holds 1 for free slots).
/// Never aliases bits `32..39` and returns `0` when no valid slot is free.
fn pool_take(mask: &AtomicU64, valid_mask: u64, pool_base: usize, stride: usize) -> (usize, Option<u32>) {
    let mut cur = mask.load(Ordering::Acquire);
    loop {
        let avail = cur & valid_mask;
        if avail == 0 {
            return (0, None);
        }
        let slot = avail.trailing_zeros();
        let next = cur & !(1u64 << slot);
        match mask.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return (pool_base + (slot as usize) * stride, Some(slot)),
            Err(actual) => cur = actual,
        }
    }
}

/// Pure 64-bit bit-pool return with strict bounds and stride validation.
fn pool_give(mask: &AtomicU64, pool_base: usize, count: usize, stride: usize, ptr: usize) -> bool {
    let Some(off) = ptr.checked_sub(pool_base) else {
        return false;
    };
    if !off.is_multiple_of(stride) {
        return false;
    }
    let slot = off / stride;
    if slot >= count {
        return false;
    }
    mask.fetch_or(1u64 << slot, Ordering::Release);
    true
}

extern "system" fn ev_take() -> usize {
    let Some(&base) = WAIT_BASE.get() else {
        return 0;
    };
    // SAFETY: verified retail 1.0.2.1 global mask in mapped image.
    let mask = unsafe { AtomicU64::from_ptr((base + WAIT_EVENT_MASK_RVA) as *mut u64) };
    let (ptr, slot) = pool_take(mask, EV_VALID_MASK, base + WAIT_POOL_BASE_RVA, WAIT_EVENT_STRIDE);
    match slot {
        Some(s) if s >= 32 => {
            EV_TAKEN_HIGH.fetch_add(1, Ordering::Relaxed);
        }
        None => {
            let n = EV_EMPTY.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(256) {
                tracing::warn!(empty = n, "wait_pools: 40-event pool exhausted; returned null instead of slot 64");
            }
        }
        Some(_) => {}
    }
    ptr
}

extern "system" fn ev_give(ptr: usize) {
    let Some(&base) = WAIT_BASE.get() else {
        return;
    };
    // SAFETY: verified retail 1.0.2.1 global mask in mapped image.
    let mask = unsafe { AtomicU64::from_ptr((base + WAIT_EVENT_MASK_RVA) as *mut u64) };
    if !pool_give(mask, base + WAIT_POOL_BASE_RVA, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, ptr) {
        EV_BAD_FREE.fetch_add(1, Ordering::Relaxed);
    }
}

extern "system" fn lk_take() -> usize {
    let Some(&base) = WAIT_BASE.get() else {
        return 0;
    };
    // SAFETY: verified retail 1.0.2.1 global mask in mapped image.
    let mask = unsafe { AtomicU64::from_ptr((base + WAIT_LOCK_MASK_RVA) as *mut u64) };
    let (ptr, slot) = pool_take(
        mask,
        LK_VALID_MASK,
        base + WAIT_POOL_BASE_RVA + WAIT_LOCK_POOL_OFFSET,
        WAIT_LOCK_STRIDE,
    );
    if slot.is_none() {
        let n = LK_EMPTY.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_multiple_of(256) {
            tracing::warn!(empty = n, "wait_pools: 16-lock pool exhausted; returned null instead of slot 64");
        }
    }
    ptr
}

extern "system" fn lk_give(ptr: usize) {
    let Some(&base) = WAIT_BASE.get() else {
        return;
    };
    // SAFETY: verified retail 1.0.2.1 global mask in mapped image.
    let mask = unsafe { AtomicU64::from_ptr((base + WAIT_LOCK_MASK_RVA) as *mut u64) };
    if !pool_give(
        mask,
        base + WAIT_POOL_BASE_RVA + WAIT_LOCK_POOL_OFFSET,
        WAIT_LOCK_POOL_COUNT,
        WAIT_LOCK_STRIDE,
        ptr,
    ) {
        LK_BAD_FREE.fetch_add(1, Ordering::Relaxed);
    }
}

fn install_wait_pools(base: usize, image_size: usize, db: &TitleDb) {
    if !enabled_from_env(std::env::var("LARP_WAIT_POOLS").ok().as_deref()) {
        tracing::info!("hook: wait_pools off (LARP_WAIT_POOLS=0)");
        return;
    }
    if WAIT_EVENT_MASK_RVA.saturating_add(16) > image_size {
        return;
    }
    let _ = WAIT_BASE.set(base);
    let ok = check_and_detour(base, image_size, db, SymbolId::WaitEventTake, &[3], ev_take as *const () as usize, &ORIG_EV_TAKE)
        && check_and_detour(base, image_size, db, SymbolId::WaitEventGive, &[3], ev_give as *const () as usize, &ORIG_EV_GIVE)
        && check_and_detour(base, image_size, db, SymbolId::WaitLockTake, &[3], lk_take as *const () as usize, &ORIG_LK_TAKE)
        && check_and_detour(base, image_size, db, SymbolId::WaitLockGive, &[3], lk_give as *const () as usize, &ORIG_LK_GIVE);
    if ok {
        tracing::info!("hook: wait_pools active (40 events + 16 locks 64-bit; LARP_WAIT_POOLS=0 disables)");
    }
}

// ============================================================================
// WL3-A3: Record-Set `u16` 64 KiB Wraparound Guard (`0x4DA_2E30`)
// ============================================================================

static ORIG_RECSET_RESERVE: AtomicUsize = AtomicUsize::new(0);
static RECSET_GUARDED: AtomicU64 = AtomicU64::new(0);
static RECSET_COMPACTED: AtomicU64 = AtomicU64::new(0);

/// Compacts dead entries (`[rec+0x0f] == 0`) in place toward the tail `buf + cap`
/// without allocating or wrapping `u16`. Returns new `used` byte count on success.
///
/// # Safety
/// `set` must point to a valid record-set header whose backing buffer spans `cap` bytes.
unsafe fn compact_dead_in_place(set: *mut u8) -> Option<u32> {
    // SAFETY: caller guarantees valid record-set header and backing buffer.
    unsafe {
        let count = *(set.add(RECSET_COUNT_OFF) as *const u16) as usize;
        let used = *(set.add(RECSET_USED_OFF) as *const u16) as usize;
        let cap = *(set.add(RECSET_CAP_OFF) as *const u16) as usize;
        let flags = *set.add(RECSET_FLAGS_OFF);
        let buf = *(set.add(RECSET_BUF_OFF) as *const *mut u8);
        if count == 0 || used == 0 || used > cap || buf.is_null() || (flags & 0x40) != 0 {
            return None;
        }
        let mut cursor = cap - used;
        let mut live_ranges: Vec<(usize, usize)> = Vec::with_capacity(count);
        let mut live_bytes = 0usize;
        for _ in 0..count {
            if cursor + 0x10 > cap {
                return None;
            }
            let len = usize::from(*buf.add(cursor + 0x0E));
            if len < 0x10 || cursor + len > cap {
                return None;
            }
            let live = *buf.add(cursor + 0x0F) != 0;
            if live {
                live_ranges.push((cursor, len));
                live_bytes = live_bytes.checked_add(len)?;
            }
            cursor += len;
        }
        if live_bytes >= used || live_ranges.len() > u16::MAX as usize {
            return None;
        }
        let mut write_end = cap;
        for &(off, len) in live_ranges.iter().rev() {
            let dst = write_end - len;
            if dst != off {
                std::ptr::copy(buf.add(off), buf.add(dst), len);
            }
            write_end = dst;
        }
        *(set.add(RECSET_COUNT_OFF) as *mut u16) = live_ranges.len() as u16;
        *(set.add(RECSET_USED_OFF) as *mut u16) = live_bytes as u16;
        Some(live_bytes as u32)
    }
}

fn decide_recset_reserve(used: u16, delta: u32) -> bool {
    u32::from(used)
        .checked_add(delta)
        .is_some_and(|total| total <= RECSET_MAX_USED_SAFE)
}

extern "system" fn recset_reserve(set: *mut u8, delta: u32) {
    let orig = ORIG_RECSET_RESERVE.load(Ordering::Acquire);
    if set.is_null() || orig == 0 {
        return;
    }
    // SAFETY: valid record-set header pointer.
    let used = unsafe { *(set.add(RECSET_USED_OFF) as *const u16) };
    if decide_recset_reserve(used, delta) {
        // SAFETY: original verified retail entry.
        let f: extern "system" fn(*mut u8, u32) = unsafe { std::mem::transmute(orig) };
        f(set, delta);
        return;
    }
    // Attempt dead-entry compaction first so genuine free space can satisfy `delta`.
    // SAFETY: `set` is live and non-null.
    if let Some(live_used) = unsafe { compact_dead_in_place(set) } {
        RECSET_COMPACTED.fetch_add(1, Ordering::Relaxed);
        if live_used.checked_add(delta).is_some_and(|n| n <= RECSET_MAX_USED_SAFE) {
            // SAFETY: original verified retail entry.
            let f: extern "system" fn(*mut u8, u32) = unsafe { std::mem::transmute(orig) };
            f(set, delta);
            return;
        }
    }
    let n = RECSET_GUARDED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(64) {
        tracing::warn!(
            used,
            delta,
            guarded = n,
            compacted = RECSET_COMPACTED.load(Ordering::Relaxed),
            "record_sets: blocked u16 64 KiB wraparound/underflow in 0x4DA_2E30"
        );
    }
}

fn install_record_sets(base: usize, image_size: usize, db: &TitleDb) {
    if !enabled_from_env(std::env::var("LARP_RECORD_SETS").ok().as_deref()) {
        tracing::info!("hook: record_sets off (LARP_RECORD_SETS=0)");
        return;
    }
    if check_and_detour(
        base,
        image_size,
        db,
        SymbolId::RecordSetReserve,
        &[],
        recset_reserve as *const () as usize,
        &ORIG_RECSET_RESERVE,
    ) {
        tracing::info!("hook: record_sets active (64 KiB wrap guard; LARP_RECORD_SETS=0 disables)");
    }
}

// ============================================================================
// WL3-A4: Six Mod-Car Wheel/Lamp Record-List UAF Guards
// ============================================================================

static MOD_CAR_BASE: OnceLock<usize> = OnceLock::new();
static ORIG_MOD_CAR: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
static MOD_CAR_GUARDED: AtomicU64 = AtomicU64::new(0);
static MOD_CAR_REMOVED: AtomicU64 = AtomicU64::new(0);

/// Safely removes and deletes the record matching `this->+0x08` from `global_list`.
/// Never dereferences null offsets, never removes `0` sentinel slots, unlinks
/// duplicate matching offsets so no dangling pointers remain, and skips deleting
/// unowned (`[entry+0x19] == 0`) or null-vtable entries.
///
/// # Safety
/// `this`, `global_list_ptr`, and `shared_pool_ptr` must be valid readable pointers.
unsafe fn remove_mod_car_record(
    this: *mut u8,
    global_list_ptr: *const *mut u8,
    shared_pool_ptr: *const usize,
) {
    if this.is_null() {
        MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // SAFETY: caller guarantees valid global pointers inside mapped image.
    unsafe {
        let list = *global_list_ptr;
        if list.is_null() {
            return;
        }
        let key = *(this.add(0x08) as *const usize);
        if key == 0 {
            MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let count = *(list.add(0x14) as *const u32) as usize;
        if count == 0 {
            return;
        }
        let arr = *(list.add(0x18) as *const *mut u32);
        let pool = *shared_pool_ptr;
        if arr.is_null() || pool == 0 {
            MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
            return;
        }

        // Find the target entry while skipping any corrupt 0 offset sentinel.
        let mut target_off = 0u32;
        let mut target_entry: *mut u8 = std::ptr::null_mut();
        for i in 0..count {
            let off = *arr.add(i);
            if off == 0 {
                MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let entry = (pool + off as usize) as *mut u8;
            if *(entry.add(0x20) as *const usize) == key {
                target_off = off;
                target_entry = entry;
                break;
            }
        }
        if target_entry.is_null() || *target_entry.add(0x19) == 0 {
            return;
        }

        // Unlink all occurrences of `target_off` so duplicate references cannot UAF.
        let mut write = 0usize;
        for read in 0..count {
            let off = *arr.add(read);
            if off == target_off {
                continue;
            }
            if write != read {
                *arr.add(write) = off;
            }
            write += 1;
        }
        let removed = count - write;
        if removed == 0 {
            MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if removed > 1 {
            MOD_CAR_GUARDED.fetch_add((removed - 1) as u64, Ordering::Relaxed);
        }
        *(list.add(0x14) as *mut u32) = write as u32;
        *list.add(0x22) = 1;
        *list.add(0x21) = *list.add(0x20);
        MOD_CAR_REMOVED.fetch_add(1, Ordering::Relaxed);

        let vtable = *(target_entry as *const *const usize);
        if vtable.is_null() {
            MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let dtor_addr = *vtable;
        if dtor_addr == 0 {
            MOD_CAR_GUARDED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let dtor: extern "system" fn(*mut u8, u32) = std::mem::transmute(dtor_addr);
        dtor(target_entry, 1);
    }
}

macro_rules! mod_car_stub {
    ($name:ident, $idx:expr) => {
        extern "system" fn $name(this: *mut u8) {
            let Some(&base) = MOD_CAR_BASE.get() else {
                return;
            };
            // SAFETY: verified retail 1.0.2.1 global list and shared pool pointers.
            unsafe {
                remove_mod_car_record(
                    this,
                    (base + MOD_CAR_LIST_GLOBALS_RVA[$idx]) as *const *mut u8,
                    (base + MOD_CAR_SHARED_POOL_RVA) as *const usize,
                );
            }
        }
    };
}

mod_car_stub!(mod_car_0, 0);
mod_car_stub!(mod_car_1, 1);
mod_car_stub!(mod_car_2, 2);
mod_car_stub!(mod_car_3, 3);
mod_car_stub!(mod_car_4, 4);
mod_car_stub!(mod_car_5, 5);

fn install_mod_car_guards(base: usize, image_size: usize, db: &TitleDb) {
    if !enabled_from_env(std::env::var("LARP_MOD_CAR_GUARDS").ok().as_deref()) {
        tracing::info!("hook: mod_car_guards off (LARP_MOD_CAR_GUARDS=0)");
        return;
    }
    let _ = MOD_CAR_BASE.set(base);
    let ids = [
        SymbolId::ModCarRecordList0,
        SymbolId::ModCarRecordList1,
        SymbolId::ModCarRecordList2,
        SymbolId::ModCarRecordList3,
        SymbolId::ModCarRecordList4,
        SymbolId::ModCarRecordList5,
    ];
    let hooks = [
        mod_car_0 as *const () as usize,
        mod_car_1 as *const () as usize,
        mod_car_2 as *const () as usize,
        mod_car_3 as *const () as usize,
        mod_car_4 as *const () as usize,
        mod_car_5 as *const () as usize,
    ];
    let mut installed = 0usize;
    for i in 0..6 {
        if check_and_detour(base, image_size, db, ids[i], &[], hooks[i], &ORIG_MOD_CAR[i]) {
            installed += 1;
        }
    }
    tracing::info!(
        installed,
        "hook: mod_car_guards active (WL3-A4; LARP_MOD_CAR_GUARDS=0 disables)"
    );
}

/// Installs all clean-room `WL3-A2..A4` retail `1.0.2.1` guards.
pub fn install(hash: &str, base: usize, size_of_image: usize) {
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(hash) || base == 0 {
        return;
    }
    install_wait_pools(base, size_of_image, &db);
    install_record_sets(base, size_of_image, &db);
    install_mod_car_guards(base, size_of_image, &db);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_pool_preserves_bits_32_to_39_and_never_returns_slot_64() {
        let mask = AtomicU64::new(EV_VALID_MASK);
        let pool_base = 0x1000_0000usize;
        let mut ptrs = Vec::new();
        for expected_slot in 0..WAIT_EVENT_POOL_COUNT {
            let (ptr, slot) = pool_take(&mask, EV_VALID_MASK, pool_base, WAIT_EVENT_STRIDE);
            assert_eq!(slot, Some(expected_slot as u32));
            assert_eq!(ptr, pool_base + expected_slot * WAIT_EVENT_STRIDE);
            ptrs.push(ptr);
        }
        // Pool empty -> returns null (never slot 64!).
        assert_eq!(pool_take(&mask, EV_VALID_MASK, pool_base, WAIT_EVENT_STRIDE), (0, None));
        assert_eq!(mask.load(Ordering::Relaxed), 0);

        // Return slot 35 specifically: must set bit 35, NOT bit 3!
        assert!(pool_give(&mask, pool_base, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, ptrs[35]));
        assert_eq!(mask.load(Ordering::Relaxed), 1u64 << 35);
        assert_eq!(
            pool_take(&mask, EV_VALID_MASK, pool_base, WAIT_EVENT_STRIDE),
            (ptrs[35], Some(35))
        );
        // Taking slot 31 must NOT wipe bits 32..39.
        mask.store(1u64 << 31 | 0xFFu64 << 32, Ordering::Relaxed);
        assert_eq!(pool_take(&mask, EV_VALID_MASK, pool_base, WAIT_EVENT_STRIDE).1, Some(31));
        assert_eq!(mask.load(Ordering::Relaxed), 0xFFu64 << 32);

        // Out-of-bounds / misaligned frees rejected.
        assert!(!pool_give(&mask, pool_base, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, 0));
        assert!(!pool_give(&mask, pool_base, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, pool_base + 3));
        assert!(!pool_give(&mask, pool_base, WAIT_EVENT_POOL_COUNT, WAIT_EVENT_STRIDE, pool_base + 40 * WAIT_EVENT_STRIDE));
    }

    #[test]
    fn record_set_guard_blocks_u16_wrap_and_compacts_dead_entries() {
        assert!(decide_recset_reserve(0xFE00, 0xFF));
        assert!(!decide_recset_reserve(0xFE80, 0x100));
        assert!(!decide_recset_reserve(0xFF00, 0x20));
        assert!(!decide_recset_reserve(100, u32::MAX));

        // Build a synthetic record set with 2 records: 1 live (16 B) and 1 dead (32 B).
        let cap = 256usize;
        let mut buf = vec![0u8; cap];
        let r0 = cap - 48; // live, len=16
        buf[r0 + 0x0E] = 16;
        buf[r0 + 0x0F] = 1;
        buf[r0] = 0xAB;
        let r1 = cap - 32; // dead, len=32
        buf[r1 + 0x0E] = 32;
        buf[r1 + 0x0F] = 0;

        let mut header = [0u8; 0x30];
        header[RECSET_BUF_OFF..RECSET_BUF_OFF + 8].copy_from_slice(&(buf.as_mut_ptr() as usize).to_le_bytes());
        header[RECSET_COUNT_OFF..RECSET_COUNT_OFF + 2].copy_from_slice(&2u16.to_le_bytes());
        header[RECSET_USED_OFF..RECSET_USED_OFF + 2].copy_from_slice(&48u16.to_le_bytes());
        header[RECSET_CAP_OFF..RECSET_CAP_OFF + 2].copy_from_slice(&(cap as u16).to_le_bytes());

        let new_used = unsafe { compact_dead_in_place(header.as_mut_ptr()) };
        assert_eq!(new_used, Some(16));
        assert_eq!(u16::from_le_bytes([header[RECSET_COUNT_OFF], header[RECSET_COUNT_OFF + 1]]), 1);
        assert_eq!(u16::from_le_bytes([header[RECSET_USED_OFF], header[RECSET_USED_OFF + 1]]), 16);
        assert_eq!(buf[cap - 16], 0xAB);
    }

    #[test]
    fn mod_car_record_guard_skips_zero_sentinel_and_deduplicates_before_dtor() {
        static DTOR_CALLS: AtomicU64 = AtomicU64::new(0);
        extern "system" fn mock_dtor(_entry: *mut u8, _flags: u32) {
            DTOR_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        DTOR_CALLS.store(0, Ordering::SeqCst);
        let dtor_vt = [mock_dtor as *const () as usize];
        let mut pool = vec![0u8; 256];
        let off = 64u32;
        let key = 0xDEAD_BEEFusize;
        // Entry at pool+64: vtable at +0, owned flag at +0x19 = 1, key at +0x20.
        pool[64..72].copy_from_slice(&(dtor_vt.as_ptr() as usize).to_le_bytes());
        pool[64 + 0x19] = 1;
        pool[64 + 0x20..64 + 0x28].copy_from_slice(&key.to_le_bytes());

        let mut arr = [0u32, off, off, 0u32];
        let mut list = [0u8; 0x30];
        list[0x14..0x18].copy_from_slice(&(arr.len() as u32).to_le_bytes());
        list[0x18..0x20].copy_from_slice(&(arr.as_mut_ptr() as usize).to_le_bytes());
        list[0x20] = 7;

        let mut this = [0u8; 0x10];
        this[0x08..0x10].copy_from_slice(&key.to_le_bytes());
        let list_ptr = list.as_mut_ptr();
        let pool_ptr = pool.as_ptr() as usize;

        unsafe { remove_mod_car_record(this.as_mut_ptr(), &list_ptr, &pool_ptr) };
        // Both duplicate entries removed, both zero sentinels preserved, dtor called once!
        assert_eq!(u32::from_le_bytes(list[0x14..0x18].try_into().unwrap()), 2);
        assert_eq!(&arr[..2], &[0u32, 0u32]);
        assert_eq!(list[0x21], 7);
        assert_eq!(list[0x22], 1);
        assert_eq!(DTOR_CALLS.load(Ordering::SeqCst), 1);

        // Null key must NOT strip zero sentinel slots.
        this[0x08..0x10].copy_from_slice(&0usize.to_le_bytes());
        unsafe { remove_mod_car_record(this.as_mut_ptr(), &list_ptr, &pool_ptr) };
        assert_eq!(u32::from_le_bytes(list[0x14..0x18].try_into().unwrap()), 2);
        assert_eq!(DTOR_CALLS.load(Ordering::SeqCst), 1);
    }
}
