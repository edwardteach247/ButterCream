//! Visibility instance-list overflow guard (`FN2-P0.7`, default-ON).
//!
//! Guards both retail `1.0.2.1` append entry points into the title's fixed
//! visible-object arrays:
//! - `InstanceListAdd` (`0x025E_6310`): single record append (`47,500` capacity).
//! - `InstanceListAddBatch` (`0x04F2_AAD0`): visibility-job batch append (up to
//!   `320` records) plus the `5,500`-slot batch table.
//!
//! Default-ON (`LARP_INSTANCE_LIST_GUARD=0|off|false|no` disables).
//! RVAs and prologue masks come strictly from `larp_titledb`.
//!
//! Adapted from `09-darner` `apps/darner/src/instance_list.rs` (`GPL-3.0-or-later`),
//! originally from VODKA by skuza (`PR #96` by `grosterr`, on `PR #3217` by
//! `sanleesam` for issue `#2700` by `0-afk620`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::SeqCst};
use std::time::Instant;

use larp_loader::larp_titledb::fn2_p07::{
    INSTANCE_LIST_BATCH_STRIDE, INSTANCE_LIST_BATCHES_RVA, INSTANCE_LIST_BATCHES_USED_RVA,
    INSTANCE_LIST_NEXT_RVA, INSTANCE_LIST_RECORD_STRIDE, INSTANCE_LIST_RECORDS_RVA,
    INSTANCE_LIST_SCAN_NEXT_AT,
};
use larp_loader::larp_titledb::{PrologueByte, SymbolEntry, SymbolId, TitleDb};

/// Minimum interval between overflow warning lines.
const LINE_EVERY_MS: u64 = 30_000;

#[derive(Clone, Copy)]
struct Table {
    add_rva: usize,
    add_batch_rva: usize,
    records_rva: usize,
    next_rva: usize,
    batches_rva: usize,
    batches_used_rva: usize,
    scan_next_at: usize,
}

impl Table {
    const fn retail(add_rva: usize, add_batch_rva: usize) -> Self {
        Self {
            add_rva,
            add_batch_rva,
            records_rva: INSTANCE_LIST_RECORDS_RVA,
            next_rva: INSTANCE_LIST_NEXT_RVA,
            batches_rva: INSTANCE_LIST_BATCHES_RVA,
            batches_used_rva: INSTANCE_LIST_BATCHES_USED_RVA,
            scan_next_at: INSTANCE_LIST_SCAN_NEXT_AT,
        }
    }

    #[inline]
    const fn most_records(&self) -> usize {
        (self.next_rva - self.records_rva) / INSTANCE_LIST_RECORD_STRIDE
    }

    #[inline]
    const fn most_batches(&self) -> usize {
        (self.batches_used_rva - self.batches_rva) / INSTANCE_LIST_BATCH_STRIDE
    }

    fn checked(self, base: usize, size: usize) -> Option<Self> {
        let image_end = base.checked_add(size)?;
        let add = base.checked_add(self.add_rva)?;
        let add_batch = base.checked_add(self.add_batch_rva)?;
        let records = base.checked_add(self.records_rva)?;
        let next = base.checked_add(self.next_rva)?;
        let batches = base.checked_add(self.batches_rva)?;
        let batches_used = base.checked_add(self.batches_used_rva)?;
        if base == 0
            || add >= image_end
            || add_batch >= image_end
            || next.checked_add(size_of::<usize>())? > image_end
            || batches_used.checked_add(size_of::<u32>())? > image_end
            || !records.is_multiple_of(align_of::<usize>())
            || !next.is_multiple_of(align_of::<AtomicUsize>())
            || !batches_used.is_multiple_of(align_of::<AtomicU32>())
            || next <= records
            || !(next - records).is_multiple_of(INSTANCE_LIST_RECORD_STRIDE)
            || batches_used <= batches
            || !(batches_used - batches).is_multiple_of(INSTANCE_LIST_BATCH_STRIDE)
        {
            return None;
        }
        Some(self)
    }
}

static TABLE: OnceLock<(Table, usize)> = OnceLock::new();
static ADD: AtomicUsize = AtomicUsize::new(0);
static ADD_BATCH: AtomicUsize = AtomicUsize::new(0);
static RECORDS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static BATCHES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

// Stage 0 telemetry counters.
static ADD_CALLS: AtomicU64 = AtomicU64::new(0);
static BATCH_CALLS: AtomicU64 = AtomicU64::new(0);
static BATCH_CLAMPS: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static LAST_LINE: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stats {
    pub add_calls: u64,
    pub batch_calls: u64,
    pub batch_clamps: u64,
    pub left_out: u64,
}

#[allow(dead_code)]
pub(crate) fn stats() -> Stats {
    Stats {
        add_calls: ADD_CALLS.load(Relaxed),
        batch_calls: BATCH_CALLS.load(Relaxed),
        batch_clamps: BATCH_CLAMPS.load(Relaxed),
        left_out: LEFT_OUT.load(Relaxed),
    }
}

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

/// Lock-free atomic reservation of `places` slots in a fixed-capacity list.
/// A caller increments `under_way` before reading `used()`, ensuring whichever
/// concurrent thread reads last observes every other in-flight reservation.
struct Claim<'a> {
    under_way: &'a AtomicUsize,
    places: usize,
}

impl<'a> Claim<'a> {
    fn take(
        under_way: &'a AtomicUsize,
        most: usize,
        wanted: usize,
        used: impl Fn() -> usize,
    ) -> Option<Self> {
        let mut places = wanted;
        while places != 0 {
            let others = under_way.fetch_add(places, SeqCst);
            let claim = Self { under_way, places };
            let free = most.saturating_sub(used().saturating_add(others));
            if free >= places {
                return Some(claim);
            }
            drop(claim);
            places = free;
        }
        None
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.under_way.fetch_sub(self.places, SeqCst);
    }
}

/// Returns how many records currently occupy the list given its `next` pointer.
/// Any misaligned or out-of-range pointer (already corrupted) counts as full.
fn records_used(t: &Table, base: usize, next: usize) -> usize {
    match next.checked_sub(base + t.records_rva) {
        Some(bytes) if bytes.is_multiple_of(INSTANCE_LIST_RECORD_STRIDE) => {
            bytes / INSTANCE_LIST_RECORD_STRIDE
        }
        _ => t.most_records(),
    }
}

fn claim_records(t: &Table, base: usize, wanted: usize) -> Option<Claim<'static>> {
    Claim::take(&RECORDS_IN_FLIGHT, t.most_records(), wanted, || {
        // SAFETY: verified retail image, aligned mapped atomic word.
        let next = unsafe { AtomicUsize::from_ptr((base + t.next_rva) as *mut usize) }.load(SeqCst);
        records_used(t, base, next)
    })
}

fn claim_batch(t: &Table, base: usize) -> Option<Claim<'static>> {
    Claim::take(&BATCHES_IN_FLIGHT, t.most_batches(), 1, || {
        // SAFETY: verified retail image, aligned mapped atomic dword.
        unsafe { AtomicU32::from_ptr((base + t.batches_used_rva) as *mut u32) }.load(SeqCst)
            as usize
    })
}

fn record_left_out(records: usize) {
    let total = LEFT_OUT.fetch_add(records as u64, Relaxed) + records as u64;
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LAST_LINE.load(Relaxed);
    if (last == 0 || now >= last.saturating_add(LINE_EVERY_MS))
        && LAST_LINE.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
    {
        tracing::warn!(
            left_out = total,
            add_calls = ADD_CALLS.load(Relaxed),
            batch_calls = BATCH_CALLS.load(Relaxed),
            batch_clamps = BATCH_CLAMPS.load(Relaxed),
            "instance_list_guard: visible-object list full; excess records dropped"
        );
    }
}

extern "system" fn add(object: usize) -> usize {
    let Some((t, base)) = TABLE.get() else {
        return 0;
    };
    ADD_CALLS.fetch_add(1, Relaxed);
    let Some(_claim) = claim_records(t, *base, 1) else {
        record_left_out(1);
        return 0;
    };
    let trampoline = ADD.load(Acquire);
    if trampoline == 0 {
        return 0;
    }
    // SAFETY: displaced original entry stored before hook installation.
    let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(trampoline) };
    original(object)
}

extern "system" fn add_batch(job: *const usize, batch: *mut u32) -> usize {
    let trampoline = ADD_BATCH.load(Acquire);
    if trampoline == 0 {
        return 0;
    }
    // SAFETY: displaced original entry stored before hook installation.
    let original: extern "system" fn(*const usize, *mut u32) -> usize =
        unsafe { std::mem::transmute(trampoline) };
    let Some((t, base)) = TABLE.get() else {
        return original(job, batch);
    };
    if job.is_null() || batch.is_null() {
        return original(job, batch);
    }
    BATCH_CALLS.fetch_add(1, Relaxed);
    // SAFETY: caller passes a live visibility job and stack batch descriptor (`[cap, count]`).
    let (scan_ptr, found) = unsafe { (*job, *batch.add(1)) };
    if scan_ptr == 0 || found == 0 {
        return original(job, batch);
    }
    // SAFETY: `scan_ptr + scan_next_at` holds the target list's `next` pointer address.
    let next_at = unsafe { *((scan_ptr + t.scan_next_at) as *const usize) };
    if next_at != base + t.next_rva {
        return original(job, batch);
    }
    let claims = claim_batch(t, *base)
        .and_then(|batch_claim| Some((batch_claim, claim_records(t, *base, found as usize)?)));
    let kept = claims
        .as_ref()
        .map_or(0, |(_, rec_claim)| rec_claim.places as u32);
    if kept < found {
        BATCH_CLAMPS.fetch_add(1, Relaxed);
        record_left_out((found - kept) as usize);
        // SAFETY: batch belongs to this visibility job call frame; clamping count to `kept`
        // prevents writing past the 47,500-record array or 5,500-slot batch table.
        unsafe { *batch.add(1) = kept };
    }
    original(job, batch)
}

/// Installs the default-ON visibility instance-list `add` + `add_batch` guard
/// (`LARP_INSTANCE_LIST_GUARD=0|off|false|no` disables).
pub fn install(hash: &str, base: usize, size_of_image: usize) {
    let env = std::env::var("LARP_INSTANCE_LIST_GUARD").ok();
    if !enabled_from_env(env.as_deref()) {
        tracing::info!("hook: instance list guard off (LARP_INSTANCE_LIST_GUARD=0)");
        return;
    }
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(hash) {
        return;
    }
    let (Some(add_sym), Some(batch_sym)) = (
        db.get(SymbolId::InstanceListAdd),
        db.get(SymbolId::InstanceListAddBatch),
    ) else {
        return;
    };
    let (Some(add_entry), Some(batch_entry)) = (exact_prologue(add_sym), exact_prologue(batch_sym))
    else {
        return;
    };
    let Some(table) = Table::retail(add_sym.rva as usize, batch_sym.rva as usize).checked(base, size_of_image)
    else {
        tracing::warn!("hook: instance list guard skipped (invalid image layout)");
        return;
    };
    for (entry, expected) in [(add_sym, add_entry.as_slice()), (batch_sym, batch_entry.as_slice())] {
        // SAFETY: bounds checked above on the hash-verified title image.
        let got = unsafe { std::slice::from_raw_parts((base + entry.rva as usize) as *const u8, expected.len()) };
        if got != expected {
            tracing::warn!(
                symbol = entry.name,
                rva = format_args!("{:#x}", entry.rva),
                "hook: instance list guard not placed (prologue mismatch)"
            );
            return;
        }
    }
    let _ = TABLE.set((table, base));
    for (rva, expected, hook, orig) in [
        (table.add_rva, add_entry.as_slice(), add as *const () as usize, &ADD),
        (
            table.add_batch_rva,
            batch_entry.as_slice(),
            add_batch as *const () as usize,
            &ADD_BATCH,
        ),
    ] {
        // SAFETY: verified whole-instruction prologues with zero RIP-relative operands,
        // called single-threaded before title execution begins.
        if let Err(e) = unsafe { larp_loader::detour(base + rva, expected, &[], hook, orig) } {
            tracing::warn!(rva = format_args!("{:#x}", rva), %e, "hook: instance list guard detour failed");
            return;
        }
    }
    tracing::info!(
        records = table.most_records(),
        batches = table.most_batches(),
        "hook: instance_list_guard active (default-ON; LARP_INSTANCE_LIST_GUARD=0 disables)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn retail_table() -> Table {
        let db = TitleDb::retail_1_0_2_1();
        Table::retail(
            db.get(SymbolId::InstanceListAdd).unwrap().rva as usize,
            db.get(SymbolId::InstanceListAddBatch).unwrap().rva as usize,
        )
    }

    #[test]
    fn env_parser_is_default_on_with_zero_kill_switch() {
        assert!(enabled_from_env(None));
        assert!(enabled_from_env(Some("1")));
        assert!(!enabled_from_env(Some("0")));
        assert!(!enabled_from_env(Some("off")));
        assert!(!enabled_from_env(Some("FALSE")));
        assert!(!enabled_from_env(Some("no")));
    }

    #[test]
    fn corrupted_next_pointer_counts_as_full() {
        let t = retail_table();
        const BASE: usize = 0x7FFD_1EA4_0000;
        let first = BASE + t.records_rva;
        assert_eq!(records_used(&t, BASE, first), 0);
        assert_eq!(records_used(&t, BASE, first + 96), 3);
        assert_eq!(records_used(&t, BASE, BASE + t.next_rva), 47_500);
        for bad in [0, 0x2_6728_2200, first - 32, first + 1, BASE + t.next_rva + 32, usize::MAX] {
            assert!(records_used(&t, BASE, bad) >= 47_500, "{bad:#x}");
        }
    }

    #[test]
    fn atomic_claim_clamps_to_room_and_releases_on_drop() {
        let under_way = AtomicUsize::new(0);
        let take = |wanted, used| Claim::take(&under_way, 100, wanted, move || used);
        assert_eq!(take(20, 80).map(|c| c.places), Some(20));
        assert_eq!(take(20, 81).map(|c| c.places), Some(19));
        assert!(take(20, 100).is_none());
        let c1 = take(20, 70).unwrap();
        let c2 = take(20, 70).unwrap();
        assert_eq!((c1.places, c2.places), (20, 10));
        assert!(take(1, 70).is_none());
        drop((c1, c2));
        assert_eq!(under_way.load(Relaxed), 0);
    }

    #[cfg(windows)]
    #[test]
    fn detoured_add_and_add_batch_clamp_under_concurrency() {
        static TEST_BASE: AtomicUsize = AtomicUsize::new(0);

        fn word(rva: usize) -> &'static AtomicUsize {
            // SAFETY: allocated below for the duration of the test process.
            unsafe { AtomicUsize::from_ptr((TEST_BASE.load(Relaxed) + rva) as *mut usize) }
        }

        extern "system" fn mock_one(object: usize) -> usize {
            let t = retail_table();
            let at = word(t.next_rva).fetch_add(INSTANCE_LIST_RECORD_STRIDE, SeqCst);
            // SAFETY: bounded by the guard or tail room.
            unsafe { (at as *mut usize).write(object) };
            at
        }

        extern "system" fn mock_batch(job: *const usize, batch: *const u32) -> usize {
            let t = retail_table();
            // SAFETY: test job and batch pointers.
            unsafe {
                let found = *batch.add(1) as usize;
                let next = *((*job + t.scan_next_at) as *const usize);
                if found != 0 {
                    let at = AtomicUsize::from_ptr(next as *mut usize)
                        .fetch_add(found * INSTANCE_LIST_RECORD_STRIDE, SeqCst);
                    for i in 0..found {
                        ((at + i * INSTANCE_LIST_RECORD_STRIDE) as *mut usize).write(0xCAFE);
                    }
                    word(t.batches_used_rva).fetch_add(1, SeqCst);
                }
                found
            }
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *const u8, bytes: usize, kind: u32, protect: u32) -> *mut u8;
        }

        let t = retail_table();
        let db = TitleDb::retail_1_0_2_1();
        let add_entry = exact_prologue(db.get(SymbolId::InstanceListAdd).unwrap()).unwrap();
        let batch_entry = exact_prologue(db.get(SymbolId::InstanceListAddBatch).unwrap()).unwrap();
        let total = t.next_rva + 0x1_0000;
        // SAFETY: isolated test reservation.
        let base = unsafe { VirtualAlloc(std::ptr::null(), total, 0x2000, 4) } as usize;
        assert_ne!(base, 0);
        // SAFETY: commit list pages + code pages for both functions.
        unsafe {
            assert!(!VirtualAlloc((base + t.batches_rva) as *const u8, t.next_rva + 0x8000 - t.batches_rva, 0x1000, 4).is_null());
            for (rva, entry, undo, to) in [
                (t.add_rva, add_entry.as_slice(), &[][..], mock_one as *const () as usize),
                (t.add_batch_rva, batch_entry.as_slice(), &[0x48, 0x83, 0xC4, 0x20][..], mock_batch as *const () as usize),
            ] {
                let code = [entry, undo, &[0x5B, 0x5F, 0x5E, 0x48, 0xB8], &to.to_le_bytes(), &[0xFF, 0xE0]].concat();
                let at = VirtualAlloc((base + rva) as *const u8, 64, 0x1000, 0x40);
                assert!(!at.is_null());
                std::ptr::copy_nonoverlapping(code.as_ptr(), (base + rva) as *mut u8, code.len());
            }
        }
        TEST_BASE.store(base, Relaxed);
        install(db.build().blake3_hex, base, total);

        // SAFETY: both test entries share retail ABIs.
        let (add_fn, batch_fn) = unsafe {
            (
                std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(base + t.add_rva),
                std::mem::transmute::<usize, extern "system" fn(*const usize, *mut u32) -> usize>(base + t.add_batch_rva),
            )
        };
        let next = word(t.next_rva);
        let used = word(t.batches_used_rva);
        let fill = |recs: usize, batches: usize| {
            next.store(base + t.records_rva + recs * INSTANCE_LIST_RECORD_STRIDE, SeqCst);
            used.store(batches, SeqCst);
        };
        let mut scan = vec![0usize; t.scan_next_at / 8 + 1];
        scan[t.scan_next_at / 8] = base + t.next_rva;
        let scan_ptr = scan.as_ptr() as usize;
        let end = base + t.next_rva;

        fill(t.most_records() - 1, 0);
        add_fn(1);
        assert_eq!(next.load(SeqCst), end);
        add_fn(2);
        assert_eq!(next.load(SeqCst), end);

        fill(t.most_records() - 300, 0);
        let mut b = [320u32, 320u32];
        assert_eq!(batch_fn(&scan_ptr, b.as_mut_ptr()), 300);
        assert_eq!((b[1], next.load(SeqCst)), (300, end));
        let mut b2 = [320u32, 320u32];
        assert_eq!(batch_fn(&scan_ptr, b2.as_mut_ptr()), 0);
        assert_eq!((b2[1], used.load(SeqCst)), (0, 1));

        // 5,500 batch-table cap.
        fill(0, t.most_batches());
        let mut b3 = [320u32, 320u32];
        assert_eq!(batch_fn(&scan_ptr, b3.as_mut_ptr()), 0);
        assert_eq!(used.load(SeqCst), t.most_batches());

        // 8-thread stress clamp.
        fill(0, 0);
        std::thread::scope(|s| {
            for tid in 0..8 {
                s.spawn(move || {
                    for n in 0..110 {
                        let mut batch = [320u32, 1 + (n * 37 + tid) % 320];
                        batch_fn(&scan_ptr, batch.as_mut_ptr());
                        add_fn(7);
                    }
                });
            }
        });
        assert!((base + t.records_rva..=end).contains(&next.load(SeqCst)));
        while {
            let mut batch = [320u32, 320u32];
            batch_fn(&scan_ptr, batch.as_mut_ptr()) != 0
        } {}
        assert_eq!(next.load(SeqCst), end);
        assert_eq!((RECORDS_IN_FLIGHT.load(SeqCst), BATCHES_IN_FLIGHT.load(SeqCst)), (0, 0));
    }
}
