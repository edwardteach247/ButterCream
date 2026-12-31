//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`larp-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! A system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use crate::stall::NotedLock;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

const FOUND_RETAIN: usize = 16_384;
const FOUND_MAX: usize = AHEAD_MAX * (PAGE / KERNEL_PAGE);
const FOUND_STALE_ASKS: u32 = 256;

/// Per-block (64 KiB) epoch table (or `LARP_EPOCH_SHIFT` up to 30).
/// Incremented for only the block(s) touched whenever a guarded block is
/// opened, remapped, written through a journal update, or aliased.
const REGION_BUCKETS: usize = 1 << 20; // 64 GiB of 64 KiB blocks before two share a bucket
static REGION_EPOCHS: [AtomicU64; REGION_BUCKETS] =
    [const { AtomicU64::new(1) }; REGION_BUCKETS];

#[inline]
fn region_shift() -> usize {
    static SHIFT: OnceLock<usize> = OnceLock::new();
    *SHIFT.get_or_init(|| {
        std::env::var("LARP_EPOCH_SHIFT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(16, |s| s.clamp(16, 30))
    })
}

#[inline]
fn bump_region_epochs(start: usize, end: usize) {
    if start >= end {
        return;
    }
    let shift = region_shift();
    let first = start >> shift;
    let last = (end - 1) >> shift;
    let count = last - first + 1;
    if count >= REGION_BUCKETS {
        for slot in &REGION_EPOCHS {
            slot.fetch_add(1, Ordering::Release);
        }
    } else {
        for r in first..=last {
            REGION_EPOCHS[r & (REGION_BUCKETS - 1)].fetch_add(1, Ordering::Release);
        }
    }
}

/// Hash of the per-block write/remap epochs across `[start, end)`.
#[inline]
pub(crate) fn region_epoch(start: usize, end: usize) -> u64 {
    if start >= end {
        return 0;
    }
    let shift = region_shift();
    let first = start >> shift;
    let last = (end - 1) >> shift;
    let count = last - first + 1;
    let mut hash = 0u64;
    if count >= REGION_BUCKETS {
        for slot in &REGION_EPOCHS {
            hash = hash
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(slot.load(Ordering::Acquire));
        }
    } else {
        for r in first..=last {
            hash = hash
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(REGION_EPOCHS[r & (REGION_BUCKETS - 1)].load(Ordering::Acquire));
        }
    }
    hash
}

/// Monotonic asking counter; 0 means "never".
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Always-on Stage 0 counters for `FN2-MEM.4` (relaxed increments).
static WATCH_SYSCALLS: AtomicU64 = AtomicU64::new(0);
static WATCH_SYSCALLS_ASK_RUN: AtomicU64 = AtomicU64::new(0);
static WATCH_SYSCALLS_WRITES_FRESH: AtomicU64 = AtomicU64::new(0);
static WATCH_SYSCALLS_WRITES_MARKED: AtomicU64 = AtomicU64::new(0);
static WATCH_SYSCALLS_VERIFY: AtomicU64 = AtomicU64::new(0);
static VEH_WRITE_TRAPS: AtomicU64 = AtomicU64::new(0);
static WATCH_CONTRACT_SKIPS: AtomicU64 = AtomicU64::new(0);
static WCHEAP_SCRATCH_CONTRACT_SKIPS: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_CONTRACT_SKIPS: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_UNCONTRACTED: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_UNCONTRACTED_TAKEN: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_UNCONTRACTED_BUFOBJ_IN: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_UNCONTRACTED_BUFOBJ_LEFT: AtomicU64 = AtomicU64::new(0);
static WRITES_FRESH_UNCONTRACTED_OTHER: AtomicU64 = AtomicU64::new(0);
static TAKEN_AUTO_REGISTERED: AtomicU64 = AtomicU64::new(0);
static WATCH_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static WATCH_LAST_LOG_FRAME: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    pub(crate) static WATCH_RETIRE_HERE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(crate) static WATCH_VERIFY_HERE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Burn-in kill-switch for deterministic engine-contract ownership (`LARP_WATCH_RETIRE=0` disables; default ON).
#[inline]
pub(crate) fn watch_retire() -> bool {
    #[cfg(test)]
    if let Some(v) = WATCH_RETIRE_HERE.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_WATCH_RETIRE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Debug verifier (`LARP_WATCH_VERIFY=1`) that runs `GetWriteWatch` alongside
/// the engine-contract path and logs any unannounced dirty span into `askwhy`.
#[inline]
pub(crate) fn watch_verify() -> bool {
    #[cfg(test)]
    if let Some(v) = WATCH_VERIFY_HERE.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_WATCH_VERIFY")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

fn register_stage0_exit_log() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" {
            fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
        }
        extern "C" fn log_at_exit() {
            log_stage0();
        }
        // SAFETY: registers an idempotent atomic-only exit log callback.
        unsafe {
            let _ = atexit(log_at_exit);
        }
    });
}

fn log_stage0() {
    let ws = WATCH_SYSCALLS.load(Ordering::Relaxed);
    let ar = WATCH_SYSCALLS_ASK_RUN.load(Ordering::Relaxed);
    let wf = WATCH_SYSCALLS_WRITES_FRESH.load(Ordering::Relaxed);
    let wm = WATCH_SYSCALLS_WRITES_MARKED.load(Ordering::Relaxed);
    let vs = WATCH_SYSCALLS_VERIFY.load(Ordering::Relaxed);
    let vt = VEH_WRITE_TRAPS.load(Ordering::Relaxed);
    let cs = WATCH_CONTRACT_SKIPS.load(Ordering::Relaxed);
    let scs = WCHEAP_SCRATCH_CONTRACT_SKIPS.load(Ordering::Relaxed);
    let wf_cs = WRITES_FRESH_CONTRACT_SKIPS.load(Ordering::Relaxed);
    let wf_unc = WRITES_FRESH_UNCONTRACTED.load(Ordering::Relaxed);
    let wf_unc_t = WRITES_FRESH_UNCONTRACTED_TAKEN.load(Ordering::Relaxed);
    let wf_unc_bi = WRITES_FRESH_UNCONTRACTED_BUFOBJ_IN.load(Ordering::Relaxed);
    let wf_unc_bl = WRITES_FRESH_UNCONTRACTED_BUFOBJ_LEFT.load(Ordering::Relaxed);
    let wf_unc_o = WRITES_FRESH_UNCONTRACTED_OTHER.load(Ordering::Relaxed);
    let tar = TAKEN_AUTO_REGISTERED.load(Ordering::Relaxed);
    let vm = WATCH_VERIFY_MISMATCHES.load(Ordering::Relaxed);
    let wr = watch_retire();
    let wv = watch_verify();
    let ca = crate::wcheap::contract_all_enabled();
    tracing::info!(
        "fn2_mem4_watch: watch_syscalls={ws} ask_run={ar} writes_fresh={wf} writes_marked={wm} verify_syscalls={vs} veh_write_traps={vt} watch_contract_skips={cs} wcheap_scratch_contract_skips={scs} writes_fresh_contract_skips={wf_cs} writes_fresh_uncontracted={wf_unc} (taken={wf_unc_t} bufobj_in={wf_unc_bi} bufobj_left={wf_unc_bl} other={wf_unc_o}) taken_auto_registered={tar} watch_verify_mismatches={vm} watch_retire={wr} watch_verify={wv} wcheap_contract_all={ca}"
    );
}

#[inline]
fn maybe_log_stage0() {
    let frame = crate::frame::current();
    let last = WATCH_LAST_LOG_FRAME.load(Ordering::Relaxed);
    if frame >= last.saturating_add(300)
        && WATCH_LAST_LOG_FRAME
            .compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        log_stage0();
    }
}

#[cfg(test)]
pub(crate) fn stage0_counters() -> (u64, u64, u64, u64) {
    (
        WATCH_SYSCALLS.load(Ordering::Relaxed),
        VEH_WRITE_TRAPS.load(Ordering::Relaxed),
        WATCH_CONTRACT_SKIPS.load(Ordering::Relaxed),
        WATCH_VERIFY_MISMATCHES.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn stage0_breakdown() -> (u64, u64, u64, u64, u64) {
    (
        WATCH_SYSCALLS_ASK_RUN.load(Ordering::Relaxed),
        WATCH_SYSCALLS_WRITES_FRESH.load(Ordering::Relaxed),
        WATCH_SYSCALLS_WRITES_MARKED.load(Ordering::Relaxed),
        WATCH_SYSCALLS_VERIFY.load(Ordering::Relaxed),
        WCHEAP_SCRATCH_CONTRACT_SKIPS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn stage0_writes_fresh_breakdown() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        WRITES_FRESH_CONTRACT_SKIPS.load(Ordering::Relaxed),
        WRITES_FRESH_UNCONTRACTED.load(Ordering::Relaxed),
        WRITES_FRESH_UNCONTRACTED_TAKEN.load(Ordering::Relaxed),
        WRITES_FRESH_UNCONTRACTED_BUFOBJ_IN.load(Ordering::Relaxed),
        WRITES_FRESH_UNCONTRACTED_BUFOBJ_LEFT.load(Ordering::Relaxed),
        WRITES_FRESH_UNCONTRACTED_OTHER.load(Ordering::Relaxed),
        TAKEN_AUTO_REGISTERED.load(Ordering::Relaxed),
    )
}

// ----- Engine-contract registry (FN2-MEM.4) -----
//
// Ranges governed deterministically by `wcheap` (`gbuf_create_resource`,
// `gbuf_ring_lock_write`, `tex_lock`, `tex_unlock`, `gbuf_release_parts`) and
// `bufobj` (`Object`/`Leave`). Lock discipline: `CONTRACTS` is strictly a leaf
// lock; callers drop it before touching `JOURNALS`, `SUB_JOURNALS`, `WRITE_WATCH_LOCKS`,
// or `askwhy`.

const CONTRACT_SMALL_MAX: usize = 1 << 20;
const CONTRACT_OPEN_RANGES_CAP: usize = 64;

struct ContractEntry {
    end: usize,
    is_scratch: bool,
    open_locks: u32,
    open_ranges: Vec<(usize, usize)>,
    open_overflow: bool,
}

struct ContractTable {
    by_start: BTreeMap<usize, ContractEntry>,
    large: BTreeSet<usize>,
    /// Pages announced dirty by engine-contract events since the last
    /// `LARP_WATCH_VERIFY=1` kernel check.
    verify_announced: BTreeSet<usize>,
}

static CONTRACTS: RwLock<ContractTable> = RwLock::new(ContractTable {
    by_start: BTreeMap::new(),
    large: BTreeSet::new(),
    verify_announced: BTreeSet::new(),
});
static CONTRACTS_ACTIVE: AtomicBool = AtomicBool::new(false);
static CONTRACTS_MIN_START: AtomicUsize = AtomicUsize::new(usize::MAX);
static CONTRACTS_MAX_END: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
fn contracts_may_overlap(start: usize, end: usize) -> bool {
    if !CONTRACTS_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let min_s = CONTRACTS_MIN_START.load(Ordering::Relaxed);
    let max_e = CONTRACTS_MAX_END.load(Ordering::Relaxed);
    end > min_s && start < max_e
}

fn contract_has_overlap(table: &ContractTable, start: usize, end: usize) -> bool {
    for &s in &table.large {
        if s >= end {
            break;
        }
        if let Some(e) = table.by_start.get(&s)
            && e.end > start
        {
            return true;
        }
    }
    let lo = start.saturating_sub(CONTRACT_SMALL_MAX);
    for (&s, e) in table.by_start.range(lo..end) {
        if e.end > start && e.end.saturating_sub(s) <= CONTRACT_SMALL_MAX {
            return true;
        }
    }
    false
}

struct OverlapKeys {
    inline: [usize; 8],
    inline_len: usize,
    spill: Vec<usize>,
}

impl OverlapKeys {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [0; 8],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, key: usize) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = key;
            self.inline_len += 1;
        } else {
            self.spill.push(key);
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .copied()
            .chain(self.spill.iter().copied())
    }
}

fn contract_overlapping_keys(table: &ContractTable, start: usize, end: usize) -> OverlapKeys {
    let mut keys = OverlapKeys::new();
    for &s in &table.large {
        if s >= end {
            break;
        }
        if let Some(e) = table.by_start.get(&s)
            && e.end > start
        {
            keys.push(s);
        }
    }
    let lo = start.saturating_sub(CONTRACT_SMALL_MAX);
    for (&s, e) in table.by_start.range(lo..end) {
        if e.end > start && e.end.saturating_sub(s) <= CONTRACT_SMALL_MAX {
            keys.push(s);
        }
    }
    keys
}

/// Returns `Some((has_open_lock, any_scratch, clamped_open_ranges))` iff `[start, end)` is
/// wholly covered by registered engine-contract entries.
fn contract_covers_and_open(
    table: &ContractTable,
    start: usize,
    end: usize,
) -> Option<(bool, bool, Vec<(usize, usize)>)> {
    if start >= end {
        return Some((false, false, Vec::new()));
    }
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    let mut open_ranges = Vec::new();
    let mut any_open = false;
    let mut any_scratch = false;

    let mut visit = |s: usize, e: &ContractEntry| {
        if e.end <= start || s >= end {
            return;
        }
        spans.push((s, e.end, e.open_locks > 0));
        any_scratch |= e.is_scratch;
        if e.open_locks > 0 {
            any_open = true;
            if e.open_overflow || e.open_ranges.is_empty() {
                open_ranges.push((s.max(start), e.end.min(end)));
            } else {
                for &(oa, ob) in &e.open_ranges {
                    if ob > start && oa < end {
                        open_ranges.push((oa.max(start), ob.min(end)));
                    }
                }
            }
        }
    };

    for &s in &table.large {
        if s >= end {
            break;
        }
        if let Some(e) = table.by_start.get(&s) {
            visit(s, e);
        }
    }
    let lo = start.saturating_sub(CONTRACT_SMALL_MAX);
    for (&s, e) in table.by_start.range(lo..end) {
        if e.end.saturating_sub(s) <= CONTRACT_SMALL_MAX {
            visit(s, e);
        }
    }
    if spans.is_empty() {
        return None;
    }
    if spans.len() == 1 {
        let (s, e, _) = spans[0];
        return (s <= start && e >= end).then_some((any_open, any_scratch, open_ranges));
    }
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    let mut covered_until = start;
    for (s, e, _) in spans {
        if s > covered_until {
            return None;
        }
        covered_until = covered_until.max(e);
    }
    (covered_until >= end).then_some((any_open, any_scratch, open_ranges))
}

fn contract_covered(start: usize, end: usize) -> bool {
    if start >= end || !CONTRACTS_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let table = CONTRACTS.read().unwrap_or_else(|e| e.into_inner());
    contract_covers_and_open(&table, start, end).is_some()
}

#[cfg(test)]
pub(crate) fn contract_is_covered_for_test(start: usize, end: usize) -> bool {
    contract_covered(start, end)
}

/// Registers `[start, end)` as deterministically governed by engine hooks.
/// When `initial_data` is true, records the initial dirty pages into the
/// journal BEFORE publishing the contract entry so readers never miss them.
pub(crate) fn contract_register(start: usize, end: usize, initial_data: bool) {
    contract_register_inner(start, end, initial_data, false);
}

/// Registers a non-ring/non-`initial_data` `wcheap` scratch buffer under
/// `LARP_WCHEAP_CONTRACT_ALL=1` so Stage 0 counts `wcheap_scratch_contract_skips`
/// separately from immutable/ring contracts (`FN2-MEM.4`).
pub(crate) fn contract_register_scratch(start: usize, end: usize, initial_data: bool) {
    contract_register_inner(start, end, initial_data, true);
}

/// Registers `[start, end)` iff it is not already wholly covered by `CONTRACTS`,
/// preserving existing `open_locks` and `open_ranges` (`FN2-MEM.4`).
pub(crate) fn contract_ensure_registered(
    start: usize,
    end: usize,
    initial_data: bool,
    is_scratch: bool,
) -> bool {
    if start == 0 || start >= end {
        return false;
    }
    if contract_covered(start, end) {
        return false;
    }
    contract_register_inner(start, end, initial_data, is_scratch);
    true
}

fn contract_register_inner(start: usize, end: usize, initial_data: bool, is_scratch: bool) {
    if start == 0 || start >= end {
        return;
    }
    register_stage0_exit_log();
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if initial_data {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        journal_record_range(first, last, now);
    }
    let verify = initial_data && watch_verify();
    let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = table.by_start.remove(&start)
        && old.end.saturating_sub(start) > CONTRACT_SMALL_MAX
    {
        table.large.remove(&start);
    }
    if end.saturating_sub(start) > CONTRACT_SMALL_MAX {
        table.large.insert(start);
    }
    table.by_start.insert(
        start,
        ContractEntry {
            end,
            is_scratch,
            open_locks: 0,
            open_ranges: Vec::new(),
            open_overflow: false,
        },
    );
    if verify {
        table.verify_announced.extend(first..last);
    }
    CONTRACTS_MIN_START.fetch_min(start, Ordering::Relaxed);
    CONTRACTS_MAX_END.fetch_max(end, Ordering::Relaxed);
    CONTRACTS_ACTIVE.store(true, Ordering::Release);
}

/// Unregisters the contract entry at `start` (matching `end` so a stale release
/// never drops a newer allocation at the same address).
pub(crate) fn contract_unregister(start: usize, end: usize, mark_dirty: bool) {
    if start == 0 || start >= end || !CONTRACTS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if mark_dirty {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        journal_record_range(start / PAGE, end.div_ceil(PAGE), now);
    }
    let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
    if table.by_start.get(&start).is_some_and(|e| e.end == end) {
        table.by_start.remove(&start);
        table.large.remove(&start);
        if table.by_start.is_empty() {
            table.verify_announced.clear();
            CONTRACTS_ACTIVE.store(false, Ordering::Release);
            CONTRACTS_MIN_START.store(usize::MAX, Ordering::Relaxed);
            CONTRACTS_MAX_END.store(0, Ordering::Relaxed);
        }
    }
}

/// Unregisters the contract entry starting at `start` (for `gbuf_release_parts`,
/// which passes only the base pointer).
pub(crate) fn contract_unregister_at(start: usize, mark_dirty: bool) {
    if start == 0 || !CONTRACTS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let end = {
        let table = CONTRACTS.read().unwrap_or_else(|e| e.into_inner());
        table.by_start.get(&start).map(|e| e.end)
    };
    let Some(end) = end else { return };
    if mark_dirty {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        journal_record_range(start / PAGE, end.div_ceil(PAGE), now);
    }
    let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
    table.by_start.remove(&start);
    table.large.remove(&start);
    if table.by_start.is_empty() {
        table.verify_announced.clear();
        CONTRACTS_ACTIVE.store(false, Ordering::Release);
        CONTRACTS_MIN_START.store(usize::MAX, Ordering::Relaxed);
        CONTRACTS_MAX_END.store(0, Ordering::Relaxed);
    }
}

/// Announces that a CPU write lock opened over `[lock_start, lock_end)`.
pub(crate) fn contract_lock_open(lock_start: usize, lock_end: usize) {
    if lock_start == 0 || lock_start >= lock_end || !contracts_may_overlap(lock_start, lock_end) {
        return;
    }
    let has_overlap = {
        let table = CONTRACTS.read().unwrap_or_else(|e| e.into_inner());
        contract_has_overlap(&table, lock_start, lock_end)
    };
    if !has_overlap {
        return;
    }
    let (first, last) = (lock_start / PAGE, lock_end.div_ceil(PAGE));
    let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    journal_record_range(first, last, now);
    let verify = watch_verify();
    let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
    let keys = contract_overlapping_keys(&table, lock_start, lock_end);
    for s in keys.iter() {
        if let Some(e) = table.by_start.get_mut(&s) {
            e.open_locks = e.open_locks.saturating_add(1);
            let clamped = (lock_start.max(s), lock_end.min(e.end));
            if !e.open_overflow && e.open_ranges.len() < CONTRACT_OPEN_RANGES_CAP {
                e.open_ranges.push(clamped);
            } else {
                e.open_overflow = true;
            }
        }
    }
    if verify {
        table.verify_announced.extend(first..last);
    }
}

/// Announces that a CPU write lock over `[lock_start, lock_end)` closed with
/// written bytes `[dirty_start, dirty_end)`. Dirty pages are published to the
/// journal BEFORE `open_locks` drops.
pub(crate) fn contract_lock_close(
    lock_start: usize,
    lock_end: usize,
    dirty_start: usize,
    dirty_end: usize,
) {
    if lock_start == 0 || lock_start >= lock_end || !contracts_may_overlap(lock_start, lock_end) {
        return;
    }
    let has_overlap = {
        let table = CONTRACTS.read().unwrap_or_else(|e| e.into_inner());
        contract_has_overlap(&table, lock_start, lock_end)
    };
    if !has_overlap {
        return;
    }
    let dirty_pages = (dirty_start < dirty_end).then(|| (dirty_start / PAGE, dirty_end.div_ceil(PAGE)));
    if let Some((first, last)) = dirty_pages {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        journal_record_range(first, last, now);
    }
    let verify = watch_verify();
    let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
    let keys = contract_overlapping_keys(&table, lock_start, lock_end);
    for s in keys.iter() {
        if let Some(e) = table.by_start.get_mut(&s) {
            e.open_locks = e.open_locks.saturating_sub(1);
            let clamped = (lock_start.max(s), lock_end.min(e.end));
            if let Some(idx) = e.open_ranges.iter().position(|&r| r == clamped) {
                e.open_ranges.swap_remove(idx);
            }
            if e.open_locks == 0 {
                e.open_ranges.clear();
                e.open_overflow = false;
            }
        }
    }
    if verify
        && let Some((first, last)) = dirty_pages
    {
        table.verify_announced.extend(first..last);
    }
}

fn page_in_ranges(page: usize, ranges: &[(usize, usize)]) -> bool {
    let p_start = page * PAGE;
    let p_end = (page + 1) * PAGE;
    ranges.iter().any(|&(a, b)| p_start < b && p_end > a)
}

fn contract_verify_kernel_pages(
    first: usize,
    last: usize,
    open_ranges: &[(usize, usize)],
    kpages: &[(usize, u16)],
) {
    let mut mismatches = Vec::new();
    {
        let mut table = CONTRACTS.write().unwrap_or_else(|e| e.into_inner());
        for &(page, _) in kpages {
            if !page_in_ranges(page, open_ranges) && !table.verify_announced.remove(&page) {
                mismatches.push(page);
            }
        }
        if !table.verify_announced.is_empty() {
            let clear: Vec<usize> = table
                .verify_announced
                .range(first..last)
                .copied()
                .filter(|&p| !page_in_ranges(p, open_ranges))
                .collect();
            for p in clear {
                table.verify_announced.remove(&p);
            }
        }
    }
    if !mismatches.is_empty() {
        WATCH_VERIFY_MISMATCHES.fetch_add(mismatches.len() as u64, Ordering::Relaxed);
        for p in mismatches {
            crate::askwhy::note_watch_mismatch(p * PAGE, PAGE);
        }
    }
}

/// Serves `[start, end)` deterministically from the engine-contract registry
/// when wholly covered and `watch_retire()` is ON. Under `LARP_WATCH_VERIFY=1`,
/// also runs `GetWriteWatch` to expose any unannounced dirty page in `askwhy`.
fn contract_try_query(
    start: usize,
    end: usize,
    first: usize,
    last: usize,
    site: u8,
    marks: Option<&mut Vec<(usize, u64)>>,
) -> Option<(u64, Vec<(usize, u64)>, bool)> {
    if !watch_retire() || !CONTRACTS_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let (has_open, any_scratch, open_ranges) = {
        let table = CONTRACTS.read().unwrap_or_else(|e| e.into_inner());
        contract_covers_and_open(&table, start, end)?
    };
    let mut marks = marks;
    if watch_verify() {
        let _ = site;
        let ww = lock_write_watch(first * PAGE, last * PAGE);
        if let Some(kpages) = query_write_watch_locked(first, last, 3) {
            contract_verify_kernel_pages(first, last, &open_ranges, &kpages);
            let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
            let out = if kpages.is_empty() && open_ranges.is_empty() {
                journal_read_range_marked(first, last, marks.as_mut().map(|m| &mut **m))
            } else {
                for &(a, b) in &open_ranges {
                    journal_record_range(a / PAGE, b.div_ceil(PAGE), now);
                }
                journal_record_and_read_marked(
                    &kpages,
                    now,
                    first,
                    last,
                    true,
                    marks.as_mut().map(|m| &mut **m),
                )
            };
            drop(ww);
            maybe_log_stage0();
            return Some((now, out, false));
        }
        drop(ww);
    }
    if !open_ranges.is_empty() {
        let open_now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        for &(a, b) in &open_ranges {
            journal_record_range(a / PAGE, b.div_ceil(PAGE), open_now);
        }
    }
    let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    let out = journal_read_range_marked(first, last, marks);
    WATCH_CONTRACT_SKIPS.fetch_add(1, Ordering::Relaxed);
    if any_scratch {
        WCHEAP_SCRATCH_CONTRACT_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    if site == 2 {
        WRITES_FRESH_CONTRACT_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    maybe_log_stage0();
    Some((now, out, !has_open))
}

/// Cache-line-aligned wrapper eliminating false sharing across striped lock/journal arrays (Wave C.3).
#[repr(align(64))]
struct CacheAligned<T>(T);

impl<T> std::ops::Deref for CacheAligned<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Serializes `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` with recording its
/// cleared pages into [`JOURNALS`] so concurrent askers cannot miss a reset,
/// striped by 64 MiB address stripe so disjoint allocations run in parallel.
const WW_STRIPE_SHIFT: usize = 26;
const WW_SHARDS: usize = 64;
const JOURNAL_PAGE_STRIPE_SHIFT: usize = WW_STRIPE_SHIFT - 16; // 1024 * 64 KiB = 64 MiB
const JOURNAL_SHARDS: usize = WW_SHARDS;
static WRITE_WATCH_LOCKS: [CacheAligned<Mutex<()>>; WW_SHARDS] =
    [const { CacheAligned(Mutex::new(())) }; WW_SHARDS];
static JOURNALS: [NotedLock<RwLock<crate::shadow::cold_skip::Written>>; JOURNAL_SHARDS] =
    [const { NotedLock::new(RwLock::new(crate::shadow::cold_skip::Written::new())) }; JOURNAL_SHARDS];
/// With `LARP_DIRTY_4K`: `(last_ask, prev_ask, mask_4k)` per 64 KiB page for
/// writes reported by `GetWriteWatch`, sharded identically to [`JOURNALS`].
static SUB_JOURNALS: [CacheAligned<RwLock<BTreeMap<usize, (u64, u64, u16)>>>; JOURNAL_SHARDS] =
    [const { CacheAligned(RwLock::new(BTreeMap::new())) }; JOURNAL_SHARDS];
/// In-flight guarded write notes between `guard()` releasing `GUARDS` and
/// `journal_record_and_read_marked()` updating `JOURNALS`, per journal shard.
static PENDING_JOURNAL_NOTES: [CacheAligned<AtomicUsize>; JOURNAL_SHARDS] =
    [const { CacheAligned(AtomicUsize::new(0)) }; JOURNAL_SHARDS];

/// Whether refreshes of stale write-watched pages copy only the 4 KiB sub-pages
/// reported by `GetWriteWatch` (`LARP_DIRTY_4K=0` disables; on by default).
pub(crate) fn dirty4k() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("LARP_DIRTY_4K").as_deref(), Ok("0")))
}

/// Returns `(page, last_ask, prev_ask, mask_4k)` entries in page order for
/// `[start, end)` when `LARP_DIRTY_4K` is enabled.
pub(crate) fn subpages(start: usize, end: usize) -> Vec<(usize, u64, u64, u16)> {
    if !dirty4k() || start >= end {
        return Vec::new();
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    if s0 == s1 {
        let sub = SUB_JOURNALS[journal_shard(first)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        return sub
            .range(first..last)
            .map(|(&p, &(a, b, m))| (p, a, b, m))
            .collect();
    }
    let mut out = Vec::new();
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let sub = SUB_JOURNALS[stripe & (JOURNAL_SHARDS - 1)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        out.extend(sub.range(lo..hi).map(|(&p, &(a, b, m))| (p, a, b, m)));
    }
    out
}

#[inline]
fn journal_shard(page: usize) -> usize {
    (page >> JOURNAL_PAGE_STRIPE_SHIFT) & (JOURNAL_SHARDS - 1)
}

fn journal_shard_read(shard: usize) -> std::sync::RwLockReadGuard<'static, crate::shadow::cold_skip::Written> {
    let lock = &JOURNALS[shard];
    let g = match lock.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _noted = crate::stall::doing(crate::stall::Doing::JournalLock, shard as u64);
            let g = lock.read().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(us, Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[3].fetch_add(1, Ordering::Relaxed);
            }
            g
        }
    };
    lock.took();
    g
}

fn journal_shard_write(shard: usize) -> std::sync::RwLockWriteGuard<'static, crate::shadow::cold_skip::Written> {
    let lock = &JOURNALS[shard];
    let g = match lock.try_write() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _noted = crate::stall::doing(crate::stall::Doing::JournalLock, shard as u64);
            let g = lock.write().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(us, Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[3].fetch_add(1, Ordering::Relaxed);
            }
            g
        }
    };
    lock.took();
    g
}

#[cfg(test)]
fn journal_read_range(first: usize, last: usize) -> Vec<(usize, u64)> {
    journal_read_range_marked(first, last, None)
}

fn journal_read_range_marked(
    first: usize,
    last: usize,
    mut marks: Option<&mut Vec<(usize, u64)>>,
) -> Vec<(usize, u64)> {
    if first >= last {
        return Vec::new();
    }
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    let mut out = Vec::new();
    if s0 == s1 {
        let j = journal_shard_read(journal_shard(first));
        j.extend_noted(first, last, marks, &mut out);
        return out;
    }
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let j = journal_shard_read(stripe & (JOURNAL_SHARDS - 1));
        j.extend_noted(lo, hi, marks.as_deref_mut(), &mut out);
    }
    out
}

#[cfg(test)]
fn journal_record_and_read(
    pages: &[(usize, u16)],
    now: u64,
    first: usize,
    last: usize,
    kernel_sub: bool,
) -> Vec<(usize, u64)> {
    journal_record_and_read_marked(pages, now, first, last, kernel_sub, None)
}

fn record_sub_entry(
    sub: &mut BTreeMap<usize, (u64, u64, u16)>,
    page: usize,
    now: u64,
    before: u64,
    mask: u16,
) {
    if before == now {
        if let Some(entry) = sub.get_mut(&page)
            && entry.0 == now
        {
            entry.2 |= mask;
        }
    } else {
        sub.insert(page, (now, before, mask));
    }
}

/// Promotes or resets sub-page tracking on non-kernel whole-page writes so a
/// dirty byte can never be skipped by a stale 4 KiB bitmask.
fn promote_sub_whole(
    sub: &mut BTreeMap<usize, (u64, u64, u16)>,
    page: usize,
    now: u64,
    before: u64,
) {
    if let Some(entry) = sub.get_mut(&page) {
        let prev = if entry.0 == now { entry.1 } else { before };
        *entry = (now, prev, u16::MAX);
    }
}

fn journal_record_and_read_marked(
    pages: &[(usize, u16)],
    now: u64,
    first: usize,
    last: usize,
    kernel_sub: bool,
    marks: Option<&mut Vec<(usize, u64)>>,
) -> Vec<(usize, u64)> {
    let d4k = dirty4k();
    let track_sub = kernel_sub && d4k;
    let clear_sub = !kernel_sub && d4k;
    if pages.is_empty() {
        return if first < last {
            journal_read_range_marked(first, last, marks)
        } else {
            Vec::new()
        };
    }
    let single = if first < last {
        let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
        let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
        (s0 == s1 && pages.iter().all(|&(p, _)| (p >> JOURNAL_PAGE_STRIPE_SHIFT) == s0)).then_some(s0)
    } else {
        let s0 = pages[0].0 >> JOURNAL_PAGE_STRIPE_SHIFT;
        pages
            .iter()
            .all(|&(p, _)| (p >> JOURNAL_PAGE_STRIPE_SHIFT) == s0)
            .then_some(s0)
    };
    if let Some(s0) = single {
        let shard = s0 & (JOURNAL_SHARDS - 1);
        let mut prevs: Vec<(usize, u64, u16)> = Vec::new();
        let mut out = Vec::new();
        {
            let mut j = journal_shard_write(shard);
            for &(page, mask) in pages {
                let before = j.insert(page, now).unwrap_or(0);
                if before != now {
                    bump_region_epochs(page * PAGE, (page + 1) * PAGE);
                }
                if d4k {
                    prevs.push((page, before, mask));
                }
            }
            if first < last {
                j.extend_noted(first, last, marks, &mut out);
            }
        }
        if track_sub && !prevs.is_empty() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            for (page, before, mask) in prevs {
                record_sub_entry(&mut sub, page, now, before, mask);
            }
        } else if clear_sub && !prevs.is_empty() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            for (page, before, _) in prevs {
                promote_sub_whole(&mut sub, page, now, before);
            }
        }
        return out;
    }
    let mut i = 0;
    while i < pages.len() {
        let stripe = pages[i].0 >> JOURNAL_PAGE_STRIPE_SHIFT;
        let shard = stripe & (JOURNAL_SHARDS - 1);
        let mut prevs: Vec<(usize, u64, u16)> = Vec::new();
        {
            let mut j = journal_shard_write(shard);
            while i < pages.len() && (pages[i].0 >> JOURNAL_PAGE_STRIPE_SHIFT) == stripe {
                let (page, mask) = pages[i];
                let before = j.insert(page, now).unwrap_or(0);
                if before != now {
                    bump_region_epochs(page * PAGE, (page + 1) * PAGE);
                }
                if d4k {
                    prevs.push((page, before, mask));
                }
                i += 1;
            }
        }
        if track_sub && !prevs.is_empty() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            for (page, before, mask) in prevs {
                record_sub_entry(&mut sub, page, now, before, mask);
            }
        } else if clear_sub && !prevs.is_empty() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            for (page, before, _) in prevs {
                promote_sub_whole(&mut sub, page, now, before);
            }
        }
    }
    if first < last {
        journal_read_range_marked(first, last, marks)
    } else {
        Vec::new()
    }
}

fn journal_record_range(first: usize, last: usize, now: u64) {
    if first >= last {
        return;
    }
    let clear_sub = dirty4k();
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let shard = stripe & (JOURNAL_SHARDS - 1);
        let mut prevs: Vec<(usize, u64)> = Vec::new();
        {
            let mut j = journal_shard_write(shard);
            for page in lo..hi {
                let before = j.insert(page, now).unwrap_or(0);
                if clear_sub {
                    prevs.push((page, before));
                }
            }
        }
        bump_region_epochs(lo.saturating_mul(PAGE), hi.saturating_mul(PAGE));
        if clear_sub && !prevs.is_empty() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            for (page, before) in prevs {
                promote_sub_whole(&mut sub, page, now, before);
            }
        }
    }
}

#[cfg(test)]
fn journal_clear_range(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let shard = stripe & (JOURNAL_SHARDS - 1);
        {
            let mut j = journal_shard_write(shard);
            j.clear_range(lo, hi);
        }
        if dirty4k() {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<usize> = sub.range(lo..hi).map(|(&p, _)| p).collect();
            for p in keys {
                sub.remove(&p);
            }
        }
    }
}

#[allow(dead_code)]
enum WwGuard {
    One(std::sync::MutexGuard<'static, ()>),
    Many(Vec<std::sync::MutexGuard<'static, ()>>),
}

fn ww_shard_indices(start: usize, end: usize) -> Vec<usize> {
    if start >= end {
        return vec![(start >> WW_STRIPE_SHIFT) & (WW_SHARDS - 1)];
    }
    let first = start >> WW_STRIPE_SHIFT;
    let last = (end - 1) >> WW_STRIPE_SHIFT;
    if last - first + 1 >= WW_SHARDS {
        return (0..WW_SHARDS).collect();
    }
    let mut shards: Vec<usize> = (first..=last).map(|s| s & (WW_SHARDS - 1)).collect();
    shards.sort_unstable();
    shards.dedup();
    shards
}

fn lock_write_watch(start: usize, end: usize) -> WwGuard {
    if start >= end {
        let shard = (start >> WW_STRIPE_SHIFT) & (WW_SHARDS - 1);
        return WwGuard::One(WRITE_WATCH_LOCKS[shard].lock().unwrap_or_else(|e| e.into_inner()));
    }
    let first = start >> WW_STRIPE_SHIFT;
    let last = (end - 1) >> WW_STRIPE_SHIFT;
    if first == last {
        let shard = first & (WW_SHARDS - 1);
        return WwGuard::One(WRITE_WATCH_LOCKS[shard].lock().unwrap_or_else(|e| e.into_inner()));
    }
    let guards = ww_shard_indices(start, end)
        .into_iter()
        .map(|shard| WRITE_WATCH_LOCKS[shard].lock().unwrap_or_else(|e| e.into_inner()))
        .collect();
    WwGuard::Many(guards)
}

struct Ahead {
    /// Sorted, non-overlapping `(first_page, last_page)` intervals asked ahead.
    ranges: Vec<(usize, usize)>,
    /// The asking standing for `ranges`.
    asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ranges` stays, until [`ask_once_end`].
    kept: bool,
}

static AHEAD: RwLock<Ahead> = RwLock::new(Ahead {
    ranges: Vec::new(),
    asked: 0,
    kept: false,
});

/// Mirrors `Ahead::ranges` non-empty so callers skip `AHEAD` when inactive.
static AHEAD_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Mirrors `Ahead::kept` so callers can skip redundant `ask_ahead` /
/// `ask_ahead_done` work without acquiring `GUARDS` or `AHEAD`.
static KEPT: AtomicBool = AtomicBool::new(false);

/// Whether a submission-wide `ask_once` is currently active.
pub(crate) fn kept() -> bool {
    KEPT.load(Ordering::Acquire)
}

fn merge_page_intervals(intervals: &mut Vec<(usize, usize)>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_unstable_by_key(|&(a, b)| (a, b));
    let mut write = 0;
    for i in 1..intervals.len() {
        let (first, last) = intervals[i];
        if first <= intervals[write].1 {
            intervals[write].1 = intervals[write].1.max(last);
        } else {
            write += 1;
            intervals[write] = (first, last);
        }
    }
    intervals.truncate(write + 1);
}

#[inline]
fn ahead_contains(ranges: &[(usize, usize)], first: usize, last: usize) -> bool {
    let idx = ranges.partition_point(|&(a, _)| a <= first);
    idx > 0 && ranges[idx - 1].1 >= last
}

fn trim_found(found: &mut Vec<usize>, stale: &mut u32) {
    if found.capacity() > FOUND_RETAIN {
        *stale += 1;
        if *stale >= FOUND_STALE_ASKS {
            found.truncate(FOUND_RETAIN);
            found.shrink_to(FOUND_RETAIN);
            *stale = 0;
        }
    } else {
        *stale = 0;
    }
    if found.len() > FOUND_MAX {
        found.truncate(FOUND_RETAIN);
        found.shrink_to(FOUND_RETAIN);
    }
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in one run). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if ranges.is_empty() || kept() {
        return;
    }
    let _zone = larp_tracy::zone!("write watch: ask ahead");
    let covered = ask_ahead_ranges(ranges, false);
    if covered.is_empty() {
        return;
    }
    let final_now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    let mut ahead = AHEAD.write().unwrap_or_else(|e| e.into_inner());
    if ahead.kept {
        return;
    }
    ahead.ranges = covered;
    ahead.asked = final_now;
    AHEAD_ACTIVE.store(!ahead.ranges.is_empty(), Ordering::Release);
    #[cfg(feature = "diagnostics")]
    calls::covering(&ahead.ranges, ranges);
}

fn ask_ahead_ranges(ranges: &[(usize, usize)], allow_singletons: bool) -> Vec<(usize, usize)> {
    // Fast lock-free exit before reading contract tables or `GUARDS` (`37-legend df80c298`).
    if ranges.is_empty() || (!allow_singletons && ranges.len() < 2) {
        return Vec::new();
    }
    let retire_contracts = watch_retire() && !watch_verify() && CONTRACTS_ACTIVE.load(Ordering::Acquire);
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !(retire_contracts && contract_covered(r.0, r.1)))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    // No range left to classify: skip `known_view` so an empty lookahead never
    // waits on `GUARDS` while a writer holds it (`37-legend df80c298`).
    if pieces.is_empty() || (!allow_singletons && pieces.len() < 2) {
        return Vec::new();
    }
    // Known views would fail the asking of every run they are in: left to
    // `writes`, which guards them.
    {
        let before = pieces.len();
        pieces.retain(|p| !known_view(p.0 * PAGE));
        for _ in pieces.len()..before {
            crate::vmcalls::spared();
        }
    }
    if pieces.is_empty() || (!allow_singletons && pieces.len() < 2) {
        return Vec::new();
    }
    pieces.sort_unstable();
    let mut covered = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        if k - i >= 2 {
            ask_run(&pieces[i..k], &mut covered);
        }
        i = k;
    }
    merge_page_intervals(&mut covered);
    if allow_singletons {
        // A failed batch can leave uncovered ranges when it splits down
        // to individual pieces. Ask about those once for the submission.
        for (first, last) in pieces {
            if !ahead_contains(&covered, first, last) && ask_kernel(first, last) {
                covered.push((first, last));
                merge_page_intervals(&mut covered);
            }
        }
    }
    covered
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in one run the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    if us >= 1000 {
        SLOW[0].fetch_add(1, Ordering::Relaxed);
        SLOW[1].fetch_add(us, Ordering::Relaxed);
    }
    SLOW[2].fetch_max(us, Ordering::Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept() || !AHEAD_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut ahead = AHEAD.write().unwrap_or_else(|e| e.into_inner());
    if !ahead.kept {
        ahead.ranges.clear();
        AHEAD_ACTIVE.store(false, Ordering::Release);
    }
}

/// Asks once at the beginning of a submission, for
/// every range its lists refresh: asks about `ranges` as [`ask_ahead`]
/// does, and lets that asking stand until [`ask_once_end`].
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
/// Active `ask_once` queries currently resetting WriteWatch pages before
/// publishing `AHEAD`, plus monotonic start counter so [`writes_fresh`] never
/// mistakes a concurrently reset kernel WriteWatch for a fresh clean span
/// (`17-revive` `1e63a6f`, GPL-3.0).
static ONCE_IN_FLIGHT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static ONCE_STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    let _zone = larp_tracy::zone!("write watch: one asking");
    ask_once_end();
    ONCE_STARTED.fetch_add(1, Ordering::AcqRel);
    ONCE_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
    let covered = ask_ahead_ranges(ranges, true);
    let final_now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    let mut ahead = AHEAD.write().unwrap_or_else(|e| e.into_inner());
    ahead.ranges = covered;
    ahead.asked = final_now;
    ahead.kept = !ahead.ranges.is_empty();
    KEPT.store(ahead.kept, Ordering::Release);
    AHEAD_ACTIVE.store(ahead.kept, Ordering::Release);
    ONCE_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    #[cfg(feature = "diagnostics")]
    calls::covering(&ahead.ranges, ranges);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !kept() && !AHEAD_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut ahead = AHEAD.write().unwrap_or_else(|e| e.into_inner());
    ahead.kept = false;
    KEPT.store(false, Ordering::Release);
    AHEAD_ACTIVE.store(false, Ordering::Release);
    ahead.ranges.clear();
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !kept() || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    // Keep manual write notes ordered with kernel resets on the same pages.
    // As in `writes_marked`, these stripes precede any AHEAD lock.
    let _ww = lock_write_watch(at, end);
    let mut ahead = AHEAD.write().unwrap_or_else(|e| e.into_inner());
    if !ahead.kept {
        return;
    }
    let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    ahead.asked = now;
    journal_record_range(at / PAGE, end.div_ceil(PAGE), now);
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(pieces: &[(usize, usize)], covered: &mut Vec<(usize, usize)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(first, last) {
        covered.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, covered);
    ask_run(b, covered);
}

/// Runs `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` for page range `[first, last)`
/// while caller holds `lock_write_watch(first * PAGE, last * PAGE)`.
fn query_write_watch_locked(
    first: usize,
    last: usize,
    site: u8,
) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    if first >= last {
        return Some(Vec::new());
    }
    let needed = (last - first) * (PAGE / KERNEL_PAGE);
    if needed == 0 {
        return Some(Vec::new());
    }
    thread_local! {
        static FOUND: std::cell::RefCell<(Vec<usize>, u32)> =
            const { std::cell::RefCell::new((Vec::new(), 0)) };
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let max_pages = last - first;
    let (failed, pages) = FOUND.with(|cell| {
        let (found, stale) = &mut *cell.borrow_mut();
        if found.len() < needed {
            found.resize(needed, 0);
            *stale = 0;
        }
        let mut count = needed;
        let mut granularity = 0u32;
        WATCH_SYSCALLS.fetch_add(1, Ordering::Relaxed);
        match site {
            0 => { WATCH_SYSCALLS_ASK_RUN.fetch_add(1, Ordering::Relaxed); }
            1 => { WATCH_SYSCALLS_WRITES_MARKED.fetch_add(1, Ordering::Relaxed); }
            2 => { WATCH_SYSCALLS_WRITES_FRESH.fetch_add(1, Ordering::Relaxed); }
            3 => { WATCH_SYSCALLS_VERIFY.fetch_add(1, Ordering::Relaxed); }
            _ => {}
        }
        // SAFETY: `found` holds at least `count` entries.
        let failed = crate::vmcalls::timed(
            || unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    (first * PAGE) as *const _,
                    (last - first) * PAGE,
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            },
            |r| if *r == 0 { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
        ) != 0;
        #[cfg(feature = "diagnostics")]
        calls::note(site.min(1), first, last, failed);
        #[cfg(not(feature = "diagnostics"))]
        let _ = site;
        if failed {
            trim_found(found, stale);
            return (true, Vec::new());
        }
        let gran = granularity as usize;
        let mut dedup: Vec<(usize, u16)> = Vec::with_capacity(count.min(max_pages));
        for &at in &found[..count] {
            let page = at / PAGE;
            let bit = if gran >= PAGE {
                u16::MAX
            } else {
                1u16 << ((at % PAGE) / KERNEL_PAGE)
            };
            match dedup.last_mut() {
                Some((prev_page, mask)) if *prev_page == page => *mask |= bit,
                _ => dedup.push((page, bit)),
            }
        }
        trim_found(found, stale);
        (false, dedup)
    });
    if failed {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let us = started.elapsed().as_micros() as u64;
        add(C::Watches, 1);
        add(C::WatchUs, us);
        slow(us);
    }
    maybe_log_stage0();
    Some(pages)
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal. Returns false if the range is not write-watched
/// memory of one reservation.
fn ask_kernel(first: usize, last: usize) -> bool {
    let _zone = larp_tracy::zone!("write watch: GetWriteWatch over the asked run");
    let ww = lock_write_watch(first * PAGE, last * PAGE);
    let Some(pages) = query_write_watch_locked(first, last, 0) else {
        return false;
    };
    if !pages.is_empty() {
        // Assign the timestamp with the stripes held, in reset order.
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = journal_record_and_read_marked(&pages, now, 0, 0, true, None);
    }
    drop(ww);
    true
}

/// Zero-allocation fast check for clean write-watched spans covered by
/// [`ask_once`]: returns `Some(current_region_epoch)` iff `[start, end)` is
/// covered by `AHEAD` and either its region epoch still matches `clean_epoch`
/// or no `JOURNALS` entry in `[first, last)` is newer than `last_asked`.
pub(crate) fn clean_ahead_or_journal(
    start: usize,
    end: usize,
    last_asked: u64,
    clean_epoch: Option<u64>,
) -> Option<u64> {
    if !AHEAD_ACTIVE.load(Ordering::Acquire) || start >= end {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if first >= last {
        return None;
    }
    let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
    if !ahead_contains(&ahead.ranges, first, last) {
        return None;
    }
    drop(ahead);
    let ep = region_epoch(start, end);
    if clean_epoch == Some(ep) {
        return Some(ep);
    }
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let j = journal_shard_read(stripe & (JOURNAL_SHARDS - 1));
        if j.range(lo..hi).any(|(_, &w)| w > last_asked) {
            return None;
        }
    }
    Some(ep)
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    if !AHEAD_ACTIVE.load(Ordering::Acquire) || start >= end {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if first >= last {
        return None;
    }
    let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
    if ahead_contains(&ahead.ranges, first, last) {
        let asked = ahead.asked;
        drop(ahead);
        return Some((asked, journal_read_range_marked(first, last, None)));
    }
    None
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is neither write-watched nor
/// view memory, which is guarded.
pub(crate) fn writes(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_marked(start, end, true, None)
}

/// Write-watched-only variant of [`writes`] that also reports whether the
/// result came directly from a fresh kernel `GetWriteWatch` query with no
/// active `ask_ahead`/`ask_once` coverage and no concurrent `ask_once`
/// resetting pages (`17-revive` `1e63a6f`, GPL-3.0).
pub(crate) fn writes_fresh(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>, bool)> {
    if start >= end {
        return Some((ASKED.load(Ordering::Acquire), Vec::new(), true));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if let Some(ans) = contract_try_query(start, end, first, last, 2, None) {
        return Some(ans);
    }
    let len = end - start;
    // Under `LARP_WCHEAP_CONTRACT_ALL=1`, lazily register live `bufobj` and
    // `taken` (`taken_ring` direct shadow) ranges that missed creation-time
    // registration (`wcheap::created` skips `!taken`, and `bufobj::first_use`
    // can fire before `gbuf_create_resource` returns). `wcheap::locked` /
    // `unlocking` already call `contract_lock_open` / `contract_lock_close`, and
    // `LARP_WATCH_VERIFY=1` continues shadow-checking every query via `GetWriteWatch`.
    if watch_retire() && crate::wcheap::contract_all_enabled() {
        let registered = if crate::bufobj::in_one(start, len) {
            contract_ensure_registered(start, end, true, false)
        } else if crate::regions::in_taken(start, len) {
            let added = contract_ensure_registered(start, end, true, true);
            if added {
                TAKEN_AUTO_REGISTERED.fetch_add(1, Ordering::Relaxed);
            }
            added
        } else {
            false
        };
        if registered
            && let Some(ans) = contract_try_query(start, end, first, last, 2, None)
        {
            return Some(ans);
        }
    }
    WRITES_FRESH_UNCONTRACTED.fetch_add(1, Ordering::Relaxed);
    if crate::regions::in_taken(start, len) {
        WRITES_FRESH_UNCONTRACTED_TAKEN.fetch_add(1, Ordering::Relaxed);
    } else if let Some(obj) = crate::bufobj::holding(start) {
        if obj.in_class() {
            WRITES_FRESH_UNCONTRACTED_BUFOBJ_IN.fetch_add(1, Ordering::Relaxed);
        } else {
            WRITES_FRESH_UNCONTRACTED_BUFOBJ_LEFT.fetch_add(1, Ordering::Relaxed);
        }
    } else {
        WRITES_FRESH_UNCONTRACTED_OTHER.fetch_add(1, Ordering::Relaxed);
    }
    let once_before = ONCE_STARTED.load(Ordering::Acquire);
    let in_flight_before = ONCE_IN_FLIGHT.load(Ordering::Acquire) != 0;
    if AHEAD_ACTIVE.load(Ordering::Acquire) && first < last {
        let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
        if ahead_contains(&ahead.ranges, first, last) {
            let asked = ahead.asked;
            drop(ahead);
            return Some((asked, journal_read_range_marked(first, last, None), false));
        }
    }
    if known_view(first * PAGE) {
        return None;
    }
    let ww = lock_write_watch(first * PAGE, last * PAGE);
    if AHEAD_ACTIVE.load(Ordering::Acquire) && first < last {
        let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
        if ahead_contains(&ahead.ranges, first, last) {
            let asked = ahead.asked;
            drop(ahead);
            drop(ww);
            return Some((asked, journal_read_range_marked(first, last, None), false));
        }
    }
    let pages = query_write_watch_locked(first, last, 2)?;
    let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    let out = if pages.is_empty() {
        journal_read_range_marked(first, last, None)
    } else {
        journal_record_and_read_marked(&pages, now, first, last, true, None)
    };
    let fresh = !in_flight_before
        && ONCE_IN_FLIGHT.load(Ordering::Acquire) == 0
        && ONCE_STARTED.load(Ordering::Acquire) == once_before;
    drop(ww);
    Some((now, out, fresh))
}

/// [`writes`] that also records per-2 MiB chunk marks into `marks` under the
/// same journal shard lock (`LARP_COLD_SKIP`, `crate::shadow::cold_skip`).
pub(crate) fn writes_marked(
    start: usize,
    end: usize,
    guarded: bool,
    marks: Option<&mut Vec<(usize, u64)>>,
) -> Option<(u64, Vec<(usize, u64)>)> {
    let _zone = larp_tracy::zone_fine!("write watch: writes in a range");
    if start >= end {
        return Some((ASKED.load(Ordering::Acquire), Vec::new()));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut marks = marks;
    if let Some((now, out, _)) = contract_try_query(
        start,
        end,
        first,
        last,
        1,
        marks.as_mut().map(|m| &mut **m),
    ) {
        return Some((now, out));
    }
    let (bfirst, blast) = (first * PAGE / BLOCK, (last * PAGE).div_ceil(BLOCK));
    // Lock-free fast path for known clean published guarded view spans.
    if guarded && light_refresh() && PUBLISHED.all(bfirst, blast) {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        return Some((now, journal_read_range_marked(first, last, marks)));
    }
    // Fast read-only path: when asked ahead for the submission, parallel
    // refresh threads share the journal without serializing on write-watch locks.
    if AHEAD_ACTIVE.load(Ordering::Acquire) && first < last {
        let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
        if ahead_contains(&ahead.ranges, first, last) {
            let asked = ahead.asked;
            drop(ahead);
            return Some((asked, journal_read_range_marked(first, last, marks)));
        }
    }
    // A known view: the kernel asking would fail.
    if guarded && known_view(first * PAGE) {
        crate::vmcalls::spared();
        return writes_guarded_marked(start, end, marks);
    }
    let ww = lock_write_watch(first * PAGE, last * PAGE);
    if AHEAD_ACTIVE.load(Ordering::Acquire) && first < last {
        let ahead = AHEAD.read().unwrap_or_else(|e| e.into_inner());
        if ahead_contains(&ahead.ranges, first, last) {
            let asked = ahead.asked;
            drop(ahead);
            drop(ww);
            return Some((asked, journal_read_range_marked(first, last, marks)));
        }
    }
    let Some(pages) = query_write_watch_locked(first, last, 1) else {
        drop(ww);
        if !guarded {
            return None;
        }
        return writes_guarded_marked(start, end, marks);
    };
    #[cfg(feature = "diagnostics")]
    calls::covered(first, last, start, end);
    let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
    if pages.is_empty() {
        drop(ww);
        return Some((now, journal_read_range_marked(first, last, marks)));
    }
    let out = journal_record_and_read_marked(&pages, now, first, last, true, marks);
    drop(ww);
    Some((now, out))
}

/// Zero-allocation fast check for clean guarded spans: returns
/// `Some(current_region_epoch)` iff `[start, end)` is completely published
/// clean under `GUARDS` and either its region epoch still matches `clean_epoch`
/// or no `JOURNALS` entry in `[first, last)` is newer than `last_asked`.
pub(crate) fn clean_guarded_or_journal(
    start: usize,
    end: usize,
    last_asked: u64,
    clean_epoch: Option<u64>,
) -> Option<u64> {
    if start >= end || !light_refresh() {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let (bfirst, blast) = (first * PAGE / BLOCK, (last * PAGE).div_ceil(BLOCK));
    if !PUBLISHED.all(bfirst, blast) {
        return None;
    }
    let ep = region_epoch(start, end);
    if clean_epoch == Some(ep) {
        return Some(ep);
    }
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    for stripe in s0..=s1 {
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        let j = journal_shard_read(stripe & (JOURNAL_SHARDS - 1));
        if j.range(lo..hi).any(|(_, &w)| w > last_asked) {
            return None;
        }
    }
    Some(ep)
}

/// [`writes`] for memory already known to be guarded `MEM_MAPPED` view
/// memory: skips the `GetWriteWatch` syscall (which always fails on views).
pub(crate) fn writes_guarded_marked(
    start: usize,
    end: usize,
    marks: Option<&mut Vec<(usize, u64)>>,
) -> Option<(u64, Vec<(usize, u64)>)> {
    if start >= end {
        return Some((ASKED.load(Ordering::Acquire), Vec::new()));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut marks = marks;
    if let Some((now, out, _)) = contract_try_query(
        start,
        end,
        first,
        last,
        1,
        marks.as_mut().map(|m| &mut **m),
    ) {
        return Some((now, out));
    }
    let (bfirst, blast) = (first * PAGE / BLOCK, (last * PAGE).div_ceil(BLOCK));
    if light_refresh() && PUBLISHED.all(bfirst, blast) {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        return Some((now, journal_read_range_marked(first, last, marks)));
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let (guarded, pending_note) = guard(first * PAGE, last * PAGE)?;
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let guard_us = started.elapsed().as_micros() as u64;
        add(C::GuardUs, guard_us);
        add(C::Watches, 1);
        add(C::WatchUs, guard_us);
    }
    let (now, out) = if guarded.is_empty() {
        drop(pending_note);
        wait_pending_journal_notes(first, last);
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        let out = journal_read_range_marked(first, last, marks);
        (now, out)
    } else {
        let now = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        let whole: Vec<(usize, u16)> = guarded.into_iter().map(|p| (p, u16::MAX)).collect();
        let _ = journal_record_and_read_marked(&whole, now, 0, 0, false, None);
        drop(pending_note);
        wait_pending_journal_notes(first, last);
        let out = journal_read_range_marked(first, last, marks);
        (now, out)
    };
    publish_clean(bfirst, blast);
    Some((now, out))
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Blocks per [`BLOCK_LOCKS`] stripe (`16 * 64 KiB = 1 MiB`), and stripes
/// protecting off-lock `VirtualProtect` calls.
const STRIPE_BLOCKS: usize = 16;
const BLOCK_STRIPES: usize = 64;
static BLOCK_LOCKS: [Mutex<()>; BLOCK_STRIPES] = [const { Mutex::new(()) }; BLOCK_STRIPES];
/// Number of off-lock `VirtualProtect(PAGE_READWRITE)` calls in flight per stripe.
static OFF_LOCK_OPEN: [AtomicUsize; BLOCK_STRIPES] = [const { AtomicUsize::new(0) }; BLOCK_STRIPES];
/// Incremented whenever [`views_mapped`] runs so off-lock arming re-checks for new aliases.
static VIEW_EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
fn block_stripe(block: usize) -> usize {
    (block / STRIPE_BLOCKS) & (BLOCK_STRIPES - 1)
}

/// Waits until all off-lock `VirtualProtect(PAGE_READWRITE)` calls in flight
/// on stripes overlapping `[from, to)` blocks have finished.
fn wait_off_lock_open_range(from: usize, to: usize) {
    if from >= to {
        return;
    }
    let s0 = from / STRIPE_BLOCKS;
    let s1 = (to - 1) / STRIPE_BLOCKS;
    if s1 - s0 + 1 >= BLOCK_STRIPES {
        for slot in &OFF_LOCK_OPEN {
            while slot.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
        }
        return;
    }
    for s in s0..=s1 {
        let slot = &OFF_LOCK_OPEN[s & (BLOCK_STRIPES - 1)];
        while slot.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

#[allow(dead_code)]
enum BlockStripeGuard {
    One(std::sync::MutexGuard<'static, ()>),
    Many(Vec<std::sync::MutexGuard<'static, ()>>),
}

fn lock_block_stripes(start: usize, end: usize) -> BlockStripeGuard {
    if start >= end {
        return BlockStripeGuard::Many(Vec::new());
    }
    let b0 = start / BLOCK;
    let b1 = (end - 1) / BLOCK;
    let s0 = b0 / STRIPE_BLOCKS;
    let s1 = b1 / STRIPE_BLOCKS;
    if s0 == s1 {
        let stripe = s0 & (BLOCK_STRIPES - 1);
        return BlockStripeGuard::One(BLOCK_LOCKS[stripe].lock().unwrap_or_else(|e| e.into_inner()));
    }
    if s1 - s0 + 1 >= BLOCK_STRIPES {
        return BlockStripeGuard::Many(
            BLOCK_LOCKS
                .iter()
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
                .collect(),
        );
    }
    let mut stripes: Vec<usize> = (s0..=s1).map(|s| s & (BLOCK_STRIPES - 1)).collect();
    stripes.sort_unstable();
    stripes.dedup();
    BlockStripeGuard::Many(
        stripes
            .into_iter()
            .map(|s| BLOCK_LOCKS[s].lock().unwrap_or_else(|e| e.into_inner()))
            .collect(),
    )
}

fn lock_block_stripe_list(stripes: &mut Vec<usize>) -> Vec<std::sync::MutexGuard<'static, ()>> {
    stripes.sort_unstable();
    stripes.dedup();
    stripes
        .iter()
        .map(|&s| BLOCK_LOCKS[s].lock().unwrap_or_else(|e| e.into_inner()))
        .collect()
}

const PAGE_LEAF_BITS: usize = 14;
const PAGE_LEAF_PAGES: usize = 1 << PAGE_LEAF_BITS;
const PAGE_LEAF_WORDS: usize = PAGE_LEAF_PAGES / 64;
const PAGE_MID_BITS: usize = 9;
const PAGE_MID_FANOUT: usize = 1 << PAGE_MID_BITS;
const PAGE_TOP_BITS: usize = 9;
const PAGE_TOP_FANOUT: usize = 1 << PAGE_TOP_BITS;
const PAGE_RADIX_LIMIT: usize = 1usize << (PAGE_TOP_BITS + PAGE_MID_BITS + PAGE_LEAF_BITS);

struct PageLeaf {
    words: [u64; PAGE_LEAF_WORDS],
    count: u16,
}

impl PageLeaf {
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `PageLeaf` is valid as all-zero bytes (`[u64; 256]` + `u16`).
        let ptr = unsafe { std::alloc::alloc_zeroed(layout).cast::<Self>() };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated with `layout` and zero-initialized.
        unsafe { Box::from_raw(ptr) }
    }
}

struct PageMid {
    leaves: Box<[Option<Box<PageLeaf>>; PAGE_MID_FANOUT]>,
    non_empty: u16,
}

impl PageMid {
    fn new_boxed() -> Box<Self> {
        let leaves: Box<[Option<Box<PageLeaf>>; PAGE_MID_FANOUT]> = (0..PAGE_MID_FANOUT)
            .map(|_| None)
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("PageMid fanout");
        Box::new(Self { leaves, non_empty: 0 })
    }
}

/// 3-level 9/9/14-bit sparse radix bitmap for 64 KiB guard blocks (`01-vodka 24c529a`).
/// Each 2 KiB leaf covers 1 GiB of VA (`16,384` blocks); O(1) lookup/insert/remove
/// with zero B-tree pointer chasing. Single-block `remove` retains leaves to avoid
/// VEH fault allocator churn; `remove_range` reclaims empty leaves/mids on unmap.
struct PageBits {
    top: Vec<Option<Box<PageMid>>>,
    count: usize,
    overflow: BTreeSet<usize>,
}

impl PageBits {
    const fn new() -> Self {
        Self { top: Vec::new(), count: 0, overflow: BTreeSet::new() }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    fn indices(block: usize) -> (usize, usize, usize, u64) {
        let top = (block >> (PAGE_MID_BITS + PAGE_LEAF_BITS)) & (PAGE_TOP_FANOUT - 1);
        let mid = (block >> PAGE_LEAF_BITS) & (PAGE_MID_FANOUT - 1);
        let word = (block >> 6) & (PAGE_LEAF_WORDS - 1);
        let bit = 1u64 << (block & 63);
        (top, mid, word, bit)
    }

    #[inline]
    fn contains(&self, block: &usize) -> bool {
        let b = *block;
        if b >= PAGE_RADIX_LIMIT {
            return self.overflow.contains(&b);
        }
        let (t, m, w, bit) = Self::indices(b);
        self.top
            .get(t)
            .and_then(|o| o.as_deref())
            .and_then(|mid| mid.leaves[m].as_deref())
            .is_some_and(|leaf| leaf.words[w] & bit != 0)
    }

    #[inline]
    fn insert(&mut self, block: usize) -> bool {
        if block >= PAGE_RADIX_LIMIT {
            let added = self.overflow.insert(block);
            self.count += usize::from(added);
            return added;
        }
        let (t, m, w, bit) = Self::indices(block);
        if self.top.len() <= t {
            self.top.resize_with(t + 1, || None);
        }
        let mid = self.top[t].get_or_insert_with(PageMid::new_boxed);
        let leaf = mid.leaves[m].get_or_insert_with(|| {
            mid.non_empty += 1;
            PageLeaf::new_boxed()
        });
        let slot = &mut leaf.words[w];
        if *slot & bit != 0 {
            return false;
        }
        *slot |= bit;
        leaf.count += 1;
        self.count += 1;
        true
    }

    #[inline]
    fn remove(&mut self, block: &usize) -> bool {
        let b = *block;
        if b >= PAGE_RADIX_LIMIT {
            let removed = self.overflow.remove(&b);
            self.count -= usize::from(removed);
            return removed;
        }
        let (t, m, w, bit) = Self::indices(b);
        let Some(mid) = self.top.get_mut(t).and_then(|o| o.as_deref_mut()) else {
            return false;
        };
        let Some(leaf) = mid.leaves[m].as_deref_mut() else {
            return false;
        };
        let slot = &mut leaf.words[w];
        if *slot & bit == 0 {
            return false;
        }
        *slot &= !bit;
        leaf.count -= 1;
        self.count -= 1;
        true
    }

    fn insert_range(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let radix_end = last.min(PAGE_RADIX_LIMIT);
        let mut cur = first;
        while cur < radix_end {
            let (t, m, w, _) = Self::indices(cur);
            if self.top.len() <= t {
                self.top.resize_with(t + 1, || None);
            }
            let mid = self.top[t].get_or_insert_with(PageMid::new_boxed);
            let leaf = mid.leaves[m].get_or_insert_with(|| {
                mid.non_empty += 1;
                PageLeaf::new_boxed()
            });
            let leaf_base = cur & !(PAGE_LEAF_PAGES - 1);
            let leaf_end = (leaf_base + PAGE_LEAF_PAGES).min(radix_end);
            let mut wi = w;
            let mut bit_cur = cur;
            while bit_cur < leaf_end {
                let w_start = leaf_base + (wi << 6);
                let lo = bit_cur - w_start;
                let hi = (leaf_end - w_start).min(64);
                let mask = (!0u64 << lo) & if hi < 64 { (1u64 << hi) - 1 } else { !0u64 };
                let prev = leaf.words[wi];
                let added = (mask & !prev).count_ones() as usize;
                if added != 0 {
                    leaf.words[wi] = prev | mask;
                    leaf.count += added as u16;
                    self.count += added;
                }
                bit_cur = w_start + hi;
                wi += 1;
            }
            cur = leaf_end;
        }
        for b in cur..last {
            if self.overflow.insert(b) {
                self.count += 1;
            }
        }
    }

    fn remove_range(&mut self, first: usize, last: usize) {
        if first >= last || self.count == 0 {
            return;
        }
        let radix_end = last.min(PAGE_RADIX_LIMIT);
        let mut cur = first;
        while cur < radix_end {
            let t = cur >> (PAGE_MID_BITS + PAGE_LEAF_BITS);
            let top_end = ((t + 1) << (PAGE_MID_BITS + PAGE_LEAF_BITS)).min(radix_end);
            let Some(mid_slot) = self.top.get_mut(t) else {
                cur = top_end;
                continue;
            };
            let Some(mid) = mid_slot.as_deref_mut() else {
                cur = top_end;
                continue;
            };
            while cur < top_end {
                let m = (cur >> PAGE_LEAF_BITS) & (PAGE_MID_FANOUT - 1);
                let leaf_base = cur & !(PAGE_LEAF_PAGES - 1);
                let leaf_end = (leaf_base + PAGE_LEAF_PAGES).min(top_end);
                if let Some(leaf) = mid.leaves[m].as_deref_mut() {
                    if leaf.count != 0 {
                        let mut wi = (cur >> 6) & (PAGE_LEAF_WORDS - 1);
                        let mut bit_cur = cur;
                        while bit_cur < leaf_end {
                            let w_start = leaf_base + (wi << 6);
                            let lo = bit_cur - w_start;
                            let hi = (leaf_end - w_start).min(64);
                            let mask = (!0u64 << lo) & if hi < 64 { (1u64 << hi) - 1 } else { !0u64 };
                            let prev = leaf.words[wi];
                            let removed = (prev & mask).count_ones() as usize;
                            if removed != 0 {
                                leaf.words[wi] = prev & !mask;
                                leaf.count -= removed as u16;
                                self.count -= removed;
                            }
                            bit_cur = w_start + hi;
                            wi += 1;
                        }
                    }
                    if leaf.count == 0 {
                        mid.leaves[m] = None;
                        mid.non_empty -= 1;
                    }
                }
                cur = leaf_end;
            }
            if mid.non_empty == 0 {
                *mid_slot = None;
            }
        }
        if cur < last && !self.overflow.is_empty() {
            let gone: Vec<usize> = self.overflow.range(cur..last).copied().collect();
            for b in gone {
                if self.overflow.remove(&b) {
                    self.count -= 1;
                }
            }
        }
    }

    fn any_in(&self, first: usize, last: usize) -> bool {
        if first >= last || self.count == 0 {
            return false;
        }
        let radix_end = last.min(PAGE_RADIX_LIMIT);
        let mut cur = first;
        while cur < radix_end {
            let t = cur >> (PAGE_MID_BITS + PAGE_LEAF_BITS);
            let top_end = ((t + 1) << (PAGE_MID_BITS + PAGE_LEAF_BITS)).min(radix_end);
            let Some(mid) = self.top.get(t).and_then(|o| o.as_deref()) else {
                cur = top_end;
                continue;
            };
            while cur < top_end {
                let m = (cur >> PAGE_LEAF_BITS) & (PAGE_MID_FANOUT - 1);
                let leaf_base = cur & !(PAGE_LEAF_PAGES - 1);
                let leaf_end = (leaf_base + PAGE_LEAF_PAGES).min(top_end);
                if let Some(leaf) = mid.leaves[m].as_deref()
                    && leaf.count != 0
                {
                    let mut wi = (cur >> 6) & (PAGE_LEAF_WORDS - 1);
                    let mut bit_cur = cur;
                    while bit_cur < leaf_end {
                        let w_start = leaf_base + (wi << 6);
                        let lo = bit_cur - w_start;
                        let hi = (leaf_end - w_start).min(64);
                        let mask = (!0u64 << lo) & if hi < 64 { (1u64 << hi) - 1 } else { !0u64 };
                        if leaf.words[wi] & mask != 0 {
                            return true;
                        }
                        bit_cur = w_start + hi;
                        wi += 1;
                    }
                }
                cur = leaf_end;
            }
        }
        cur < last && self.overflow.range(cur..last).next().is_some()
    }

    fn all_in(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        if self.count < last - first {
            return false;
        }
        let radix_end = last.min(PAGE_RADIX_LIMIT);
        let mut cur = first;
        while cur < radix_end {
            let t = cur >> (PAGE_MID_BITS + PAGE_LEAF_BITS);
            let top_end = ((t + 1) << (PAGE_MID_BITS + PAGE_LEAF_BITS)).min(radix_end);
            let Some(mid) = self.top.get(t).and_then(|o| o.as_deref()) else {
                return false;
            };
            while cur < top_end {
                let m = (cur >> PAGE_LEAF_BITS) & (PAGE_MID_FANOUT - 1);
                let leaf_base = cur & !(PAGE_LEAF_PAGES - 1);
                let leaf_end = (leaf_base + PAGE_LEAF_PAGES).min(top_end);
                let Some(leaf) = mid.leaves[m].as_deref() else {
                    return false;
                };
                if usize::from(leaf.count) < leaf_end - cur {
                    return false;
                }
                let mut wi = (cur >> 6) & (PAGE_LEAF_WORDS - 1);
                let mut bit_cur = cur;
                while bit_cur < leaf_end {
                    let w_start = leaf_base + (wi << 6);
                    let lo = bit_cur - w_start;
                    let hi = (leaf_end - w_start).min(64);
                    let mask = (!0u64 << lo) & if hi < 64 { (1u64 << hi) - 1 } else { !0u64 };
                    if (leaf.words[wi] & mask) != mask {
                        return false;
                    }
                    bit_cur = w_start + hi;
                    wi += 1;
                }
                cur = leaf_end;
            }
        }
        for b in cur..last {
            if !self.overflow.contains(&b) {
                return false;
            }
        }
        true
    }

    fn range(&self, r: std::ops::Range<usize>) -> PageBitsIter<'_> {
        let overflow = if r.end > PAGE_RADIX_LIMIT && !self.overflow.is_empty() {
            Some(self.overflow.range(r.start.max(PAGE_RADIX_LIMIT)..r.end))
        } else {
            None
        };
        PageBitsIter {
            bits: self,
            cur: r.start,
            radix_end: r.end.min(PAGE_RADIX_LIMIT),
            word: 0,
            word_base: 0,
            overflow,
        }
    }

    #[cfg(test)]
    fn iter(&self) -> PageBitsIter<'_> {
        let max_radix = self.top.len() << (PAGE_MID_BITS + PAGE_LEAF_BITS);
        let overflow = (!self.overflow.is_empty()).then(|| self.overflow.range(..));
        PageBitsIter {
            bits: self,
            cur: 0,
            radix_end: max_radix.min(PAGE_RADIX_LIMIT),
            word: 0,
            word_base: 0,
            overflow,
        }
    }
}

impl PartialEq for PageBits {
    fn eq(&self, other: &Self) -> bool {
        if self.count != other.count || self.overflow != other.overflow {
            return false;
        }
        let max_t = self.top.len().max(other.top.len());
        for t in 0..max_t {
            let a = self.top.get(t).and_then(|o| o.as_deref());
            let b = other.top.get(t).and_then(|o| o.as_deref());
            match (a, b) {
                (None, None) => {}
                (Some(m), None) | (None, Some(m)) => {
                    if m.leaves.iter().any(|l| l.as_deref().is_some_and(|l| l.count != 0)) {
                        return false;
                    }
                }
                (Some(ma), Some(mb)) => {
                    for m in 0..PAGE_MID_FANOUT {
                        match (ma.leaves[m].as_deref(), mb.leaves[m].as_deref()) {
                            (None, None) => {}
                            (Some(l), None) | (None, Some(l)) => {
                                if l.count != 0 {
                                    return false;
                                }
                            }
                            (Some(la), Some(lb)) => {
                                if la.count != lb.count || la.words != lb.words {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

impl Eq for PageBits {}

impl std::fmt::Debug for PageBits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PageBits(count={})", self.count)
    }
}

struct PageBitsIter<'a> {
    bits: &'a PageBits,
    cur: usize,
    radix_end: usize,
    word: u64,
    word_base: usize,
    overflow: Option<std::collections::btree_set::Range<'a, usize>>,
}

impl Iterator for PageBitsIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            if self.word != 0 {
                let tz = self.word.trailing_zeros() as usize;
                self.word &= self.word - 1;
                return Some(self.word_base + tz);
            }
            if self.cur >= self.radix_end {
                return self.overflow.as_mut().and_then(|it| it.next().copied());
            }
            let t = self.cur >> (PAGE_MID_BITS + PAGE_LEAF_BITS);
            let Some(mid) = self.bits.top.get(t).and_then(|o| o.as_deref()) else {
                self.cur = ((t + 1) << (PAGE_MID_BITS + PAGE_LEAF_BITS)).min(self.radix_end);
                continue;
            };
            let m = (self.cur >> PAGE_LEAF_BITS) & (PAGE_MID_FANOUT - 1);
            let leaf_base = self.cur & !(PAGE_LEAF_PAGES - 1);
            let leaf_end = (leaf_base + PAGE_LEAF_PAGES).min(self.radix_end);
            let Some(leaf) = mid.leaves[m].as_deref() else {
                self.cur = leaf_end;
                continue;
            };
            if leaf.count == 0 {
                self.cur = leaf_end;
                continue;
            }
            let mut wi = (self.cur >> 6) & (PAGE_LEAF_WORDS - 1);
            while self.cur < leaf_end {
                let w_start = leaf_base + (wi << 6);
                let lo = self.cur - w_start;
                let hi = (leaf_end - w_start).min(64);
                let mask = (!0u64 << lo) & if hi < 64 { (1u64 << hi) - 1 } else { !0u64 };
                let bits = leaf.words[wi] & mask;
                self.cur = w_start + hi;
                wi += 1;
                if bits != 0 {
                    self.word_base = w_start;
                    self.word = bits;
                    break;
                }
            }
        }
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: PageBits,
    /// Of those, the ones not written since a copy took them.
    clean: PageBits,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: PageBits,
    /// Disjoint `[lo, hi)` block intervals already covered by guards; cleared
    /// on remap by [`unguarded`].
    covered: BTreeMap<usize, usize>,
    /// Blocks in `covered` that are open/dirty (not in `clean` and not in `absent`),
    /// so covered fast paths walk only dirty blocks.
    dirty: PageBits,
    /// Incremented whenever [`unguarded`] invalidates covered ranges.
    remap_epoch: u64,
    /// Other addresses of guarded blocks' bytes, made read-only with them:
    /// alias block → the guarded blocks whose bytes it shows. The title
    /// maps some physical pages twice and writes them through the other
    /// address (Bink decodes its video planes 0x600000000 below the
    /// textures the GPU samples); guarding only the texture's address saw
    /// none of those writes, and the planes changed only at the hash every
    /// eighth frame (three decode slots shown in turn, two of them stale).
    alias: BTreeMap<usize, BTreeSet<usize>>,
    /// Guarded block → its alias blocks (the reverse of `alias`).
    alias_of: BTreeMap<usize, BTreeSet<usize>>,
    /// Blocks found to be view memory by a guarding,
    /// kept until the runtime maps or unmaps them ([`title_memory_remapped`]).
    views: BTreeSet<usize>,
    /// When each guarded block was last made read-only, kept only with
    /// [`hot`] on: a write fault soon after makes the block hot.
    guarded_at: BTreeMap<usize, std::time::Instant>,
    /// Hot blocks → until when they rest unguarded ([`hot`]).
    hot: BTreeMap<usize, std::time::Instant>,
}

impl Guards {
    /// Whether every block in `[first, last)` lies within a covered interval.
    fn is_covered(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        self.covered
            .range(..=first)
            .next_back()
            .is_some_and(|(_, &hi)| hi >= last)
    }

    /// Records `[first, last)` in `covered`, coalescing overlapping or adjacent intervals.
    fn mark_covered(&mut self, first: usize, last: usize) {
        use std::ops::Bound::{Excluded, Included};
        if first >= last {
            return;
        }
        let mut lo = first;
        let mut hi = last;
        let mut to_remove = Vec::new();
        if let Some((&k, &v)) = self.covered.range(..=first).next_back()
            && v >= first
        {
            lo = k;
            hi = hi.max(v);
            to_remove.push(k);
        }
        for (&k, &v) in self.covered.range((Excluded(first), Included(last))) {
            hi = hi.max(v);
            to_remove.push(k);
        }
        for k in to_remove {
            self.covered.remove(&k);
        }
        self.covered.insert(lo, hi);
    }

    /// Subtracts `[first, last)` from `covered` and clears `dirty` entries in that span.
    fn uncover(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        self.dirty.remove_range(first, last);
        let mut to_remove = Vec::new();
        let mut to_insert = Vec::new();
        if let Some((&k, &v)) = self.covered.range(..first).next_back()
            && v > first
        {
            to_remove.push(k);
            to_insert.push((k, first));
            if v > last {
                to_insert.push((last, v));
            }
        }
        for (&k, &v) in self.covered.range(first..last) {
            to_remove.push(k);
            if v > last {
                to_insert.push((last, v));
            }
        }
        for k in to_remove {
            self.covered.remove(&k);
        }
        for (k, v) in to_insert {
            self.covered.insert(k, v);
        }
    }
}

/// How long a block the title writes again soon after it was guarded is
/// left open (`LARP_GUARD_HOT=<ms>`; 20 ms default outside unit tests, `0`: off).
/// Ported from the Darner fork (`DARNER_GUARD_HOT`,
/// commit de5c6f678): a write fault that opens a block within that time of
/// its guarding makes it rest that long unguarded. Meanwhile every
/// guarding of a range holding it reports it written (it is not clean), so
/// its copy takes it at every refresh: no write is missed, with no fault and
/// no change of protection. Under Wine both cost far more than on Windows
/// (a fault is a signal, and each protection change waits for Wine's one
/// lock over the address space); the prologue's streaming makes thousands a
/// second. Measured there (RTX 5070 Ti, Proton): frames over 70 ms 331 ->
/// 286 with 20 ms, the frame rate after it unchanged; 50 ms cut as many
/// but cost 1.4 fps.
fn hot() -> Option<std::time::Duration> {
    static HOT: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *HOT.get_or_init(|| {
        let given = std::env::var("LARP_GUARD_HOT").ok().and_then(|v| v.trim().parse::<f64>().ok());
        let ms = match given {
            Some(ms) => ms,
            None if cfg!(test) => 0.0,
            None => 20.0,
        };
        let keep = (ms > 0.0 && ms.is_finite()).then(|| std::time::Duration::from_secs_f64(ms.min(10_000.0) / 1000.0));
        tracing::info!(ms = keep.map_or(0.0, |d| d.as_secs_f64() * 1000.0), "guards: hot blocks rest unguarded");
        keep
    })
}

static GUARDS: NotedLock<RwLock<Guards>> = NotedLock::new(RwLock::new(Guards {
    protected: PageBits::new(),
    clean: PageBits::new(),
    absent: PageBits::new(),
    covered: BTreeMap::new(),
    dirty: PageBits::new(),
    remap_epoch: 0,
    alias: BTreeMap::new(),
    alias_of: BTreeMap::new(),
    views: BTreeSet::new(),
    guarded_at: BTreeMap::new(),
    hot: BTreeMap::new(),
}));

const BITS_WORDS: usize = 1 << 10;
const BITS_PIECES: usize = 1 << 15;
type BitsPiece = [AtomicU64; BITS_WORDS];

struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; BITS_PIECES]);

impl Bits {
    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; BITS_PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let index = word / BITS_WORDS;
        if index >= BITS_PIECES {
            return None;
        }
        let ptr = self.0[index].load(Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: once published in `self.0[index]`, pieces stay allocated for process lifetime.
        Some(unsafe { &*ptr })
    }

    fn set(&self, block: usize) {
        let word = block / 64;
        let index = word / BITS_WORDS;
        if index >= BITS_PIECES {
            return;
        }
        if self.0[index].load(Ordering::Acquire).is_null() {
            let made = Box::into_raw(Box::new([const { AtomicU64::new(0) }; BITS_WORDS]));
            if self.0[index]
                .compare_exchange(std::ptr::null_mut(), made, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                // SAFETY: `made` was just allocated here and never published.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_or(1u64 << (block % 64), Ordering::SeqCst);
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_and(!(1u64 << (block % 64)), Ordering::SeqCst);
        }
    }

    fn clear_range(&self, first: usize, last: usize) {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            if let Some(piece) = self.piece(word) {
                piece[word % BITS_WORDS].fetch_and(!mask, Ordering::SeqCst);
            }
            block = until;
        }
    }

    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % BITS_WORDS].load(Ordering::SeqCst) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// Lock-free bitmap of 64 KiB blocks that are clean under [`GUARDS`] and have
/// all prior writes recorded in [`JOURNALS`].
static PUBLISHED: Bits = Bits::new();

/// Lock-free check that every 64 KiB block overlapping `[start, end)` is
/// currently clean/published under [`GUARDS`] and has the exact same
/// [`REGION_EPOCHS`] digest as `saved_epoch`.
#[inline]
pub(crate) fn range_unchanged(start: usize, end: usize, saved_epoch: u64) -> bool {
    if start >= end {
        return true;
    }
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    if !PUBLISHED.all(first, last) {
        return false;
    }
    if region_epoch(start, end) != saved_epoch {
        return false;
    }
    PUBLISHED.all(first, last)
}

/// Captures `(region_epoch)` for `[start, end)` iff every overlapping 64 KiB
/// block is currently published under [`GUARDS`].
#[inline]
pub(crate) fn published_range_epoch(start: usize, end: usize) -> Option<u64> {
    if start >= end {
        return Some(0);
    }
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    if !PUBLISHED.all(first, last) {
        return None;
    }
    let epoch = region_epoch(start, end);
    PUBLISHED.all(first, last).then_some(epoch)
}

#[cfg(test)]
thread_local! {
    pub(crate) static LIGHT_REFRESH_HERE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn light_refresh() -> bool {
    #[cfg(test)]
    if let Some(enabled) = LIGHT_REFRESH_HERE.get() {
        return enabled;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("LARP_LIGHT_REFRESH").as_deref(), Ok("0")))
}

struct PendingNote(Vec<usize>);

impl PendingNote {
    fn acquire_for_blocks(written: &[usize], to_arm: &[usize]) -> Option<Self> {
        if written.is_empty() && to_arm.is_empty() {
            return None;
        }
        let shards: Vec<usize> = written
            .iter()
            .chain(to_arm.iter())
            .map(|&b| journal_shard(b * BLOCK / PAGE))
            .collect();
        Self::from_shards(shards)
    }

    fn acquire_for_pages(pages: &[usize]) -> Option<Self> {
        if pages.is_empty() {
            return None;
        }
        let shards: Vec<usize> = pages.iter().map(|&p| journal_shard(p)).collect();
        Self::from_shards(shards)
    }

    fn from_shards(mut shards: Vec<usize>) -> Option<Self> {
        if shards.is_empty() {
            return None;
        }
        shards.sort_unstable();
        shards.dedup();
        for &shard in &shards {
            PENDING_JOURNAL_NOTES[shard].fetch_add(1, Ordering::SeqCst);
        }
        Some(Self(shards))
    }
}

impl Drop for PendingNote {
    fn drop(&mut self) {
        for &shard in &self.0 {
            PENDING_JOURNAL_NOTES[shard].fetch_sub(1, Ordering::SeqCst);
        }
    }
}

fn pending_journal_notes_zero(first_page: usize, last_page: usize) -> bool {
    if first_page >= last_page {
        return true;
    }
    let s0 = first_page >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last_page - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    if s1 - s0 + 1 >= JOURNAL_SHARDS {
        return PENDING_JOURNAL_NOTES
            .iter()
            .all(|n| n.load(Ordering::SeqCst) == 0);
    }
    (s0..=s1).all(|s| PENDING_JOURNAL_NOTES[s & (JOURNAL_SHARDS - 1)].load(Ordering::SeqCst) == 0)
}

fn wait_pending_journal_notes(first_page: usize, last_page: usize) {
    while !pending_journal_notes_zero(first_page, last_page) {
        std::hint::spin_loop();
    }
}

fn publish_clean(first: usize, last: usize) {
    if !light_refresh() || first >= last {
        return;
    }
    let g = guards_read();
    if !g.is_covered(first, last)
        || g.dirty.any_in(first, last)
        || g.absent.any_in(first, last)
    {
        return;
    }
    if !pending_journal_notes_zero(first * BLOCK / PAGE, last * BLOCK / PAGE) {
        return;
    }
    let mut block = first;
    while block < last {
        let chunk_end = ((block / 64 + 1) * 64).min(last);
        if PUBLISHED.all(block, chunk_end) {
            block = chunk_end;
            continue;
        }
        for b in block..chunk_end {
            if g.clean.contains(&b) {
                PUBLISHED.set(b);
            }
        }
        block = chunk_end;
    }
}

// The other addresses of a guarded block's bytes. The title shows some
// physical pages at more than one address and writes them through one the
// copy did not take (see [`Guards::alias`]); the runtime's own writes into
// physical pages are told at every address they show at (`larp-hle`
// xmem `written`), so only the title's threads' writes are in question.
// Every other address of a guarded block is made read-only too, and a
// write through one faults and marks the block written
// ([`protect_aliases`]): one more protection change per alias when the
// block is guarded, and per alias when it is written.

/// A page shown at more addresses than this is guarded at the address a
/// copy took alone (the fork larp-amd's bound, c6dc4d8c:
/// the title shows one page wherever it has nothing, at thousands of
/// addresses, and guarding all of them would be thousands of protection
/// changes for a page nothing writes).
pub(crate) const MANY_VIEWS: usize = 64;

/// Diagnostics, since the start: blocks found to have other views when
/// they were guarded (those views were made read-only), guarded blocks
/// noted written because a view of their bytes was mapped
/// ([`views_mapped`]), and pages left to one view because they have more
/// than [`MANY_VIEWS`].
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether block `block` is known view memory: memory found to be a view
/// stays known as one until the runtime changes its mapping.
///
/// Physical-page views cannot be write-watched, so every asking of the
/// kernel about one fails, and a failing asking costs as much as one that
/// answers: under Wine it waits for the lock over the process's memory map,
/// which the title's changes of mapping hold (about a millisecond each in
/// the world, `crate::vmcalls`). A texture in view memory was asked about
/// twice before its guards were looked at (`texture.rs`: `writes(.., false)`
/// then `writes(.., true)`), at every submission that samples it; a
/// submission's one asking split runs holding a view in halves until they
/// failed alone. So a range whose first block is a known view
/// goes straight to the guards (or is answered "not write-watched"), and is
/// left out of the askings ahead; nothing else changes: the guards decide
/// what was written, as they did after the failing askings.
///
/// What is known: blocks a guarding took as a view (by the guards' own
/// notes, or `is_view`), and blocks the guards hold read-only or absent.
/// What forgets: [`title_memory_remapped`] over the block. If a block known
/// as a view became write-watched memory without the runtime telling us, it
/// is guarded instead of watched: writes by the title's threads still fault
/// and are noted, and the kernel's are opened by [`kernel_write_begins`].
fn known_view(at: usize) -> bool {
    let block = at / BLOCK;
    if light_refresh() && PUBLISHED.all(block, block + 1) {
        return true;
    }
    let g = guards_read();
    g.is_covered(block, block + 1)
        || g.views.contains(&block)
        || g.protected.contains(&block)
        || g.absent.contains(&block)
}

fn guards_read() -> std::sync::RwLockReadGuard<'static, Guards> {
    let g = match GUARDS.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _wait_zone = larp_tracy::zone!("lock wait: GUARDS read");
            let _noted = crate::stall::doing(crate::stall::Doing::GuardsLock, 0);
            let g = GUARDS.read().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[0].fetch_add(us, Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[2].fetch_add(1, Ordering::Relaxed);
            }
            g
        }
    };
    GUARDS.took();
    g
}

/// Fast lock-free summary of whether `GUARDS` has any entries in `protected`
/// or `alias` (updated under `GuardsMut::drop` before releasing `GUARDS`), and
/// whether any thread is arming `PAGE_READONLY` off-lock in
/// [`arm_stripes_off_lock`]. When both are empty/zero, `write_begins` and
/// `views_mapped` can skip `lock_block_stripes` and `GUARDS.write()`.
static GUARDS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static GUARDS_ARMING: AtomicUsize = AtomicUsize::new(0);

struct GuardsMut(std::sync::RwLockWriteGuard<'static, Guards>);

impl std::ops::Deref for GuardsMut {
    type Target = Guards;
    #[inline]
    fn deref(&self) -> &Guards {
        &self.0
    }
}

impl std::ops::DerefMut for GuardsMut {
    #[inline]
    fn deref_mut(&mut self) -> &mut Guards {
        &mut self.0
    }
}

impl Drop for GuardsMut {
    #[inline]
    fn drop(&mut self) {
        GUARDS_NONEMPTY.store(
            !self.0.protected.is_empty() || !self.0.alias.is_empty(),
            Ordering::SeqCst,
        );
    }
}

struct ArmingGuard;

impl ArmingGuard {
    #[inline]
    fn enter() -> Self {
        GUARDS_ARMING.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for ArmingGuard {
    #[inline]
    fn drop(&mut self) {
        GUARDS_ARMING.fetch_sub(1, Ordering::SeqCst);
    }
}

#[inline]
fn guards_may_exist() -> bool {
    GUARDS_NONEMPTY.load(Ordering::SeqCst) || GUARDS_ARMING.load(Ordering::SeqCst) != 0
}

fn guards_mut() -> GuardsMut {
    let g = match GUARDS.try_write() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let _wait_zone = larp_tracy::zone!("lock wait: GUARDS write");
            let _noted = crate::stall::doing(crate::stall::Doing::GuardsLock, 0);
            let g = GUARDS.write().unwrap_or_else(|e| e.into_inner());
            let us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[0].fetch_add(us, Ordering::Relaxed);
            if us >= 100 {
                LOCK_WAITS[2].fetch_add(1, Ordering::Relaxed);
            }
            g
        }
    };
    GUARDS.took();
    GuardsMut(g)
}

/// Diagnostics, since the last frame-rate line: the time threads waited
/// for the guards' lock and the journal's (microseconds), and the waits of
/// 100 us or more.
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// For [`crate::stall`]: who last took the guards' lock and the journal's
/// (latest shard by coarse timestamp, zero shared cache-line writes on hot path).
pub(crate) fn lock_takers() -> [(u64, u64); 2] {
    let journal = JOURNALS
        .iter()
        .map(NotedLock::taker)
        .max_by_key(|&(thread, at)| (at, thread))
        .unwrap_or((0, 0));
    [GUARDS.taker(), journal]
}

/// For [`crate::stall`]: whether the guards' lock and the journal's are
/// held now, and what can be seen without waiting (reads in place and
/// changes of mapping).
pub(crate) fn locks_state() -> (bool, bool, String) {
    let mut text = String::new();
    let guards_held = matches!(GUARDS.try_write(), Err(std::sync::TryLockError::WouldBlock));
    let journal_held = JOURNALS
        .iter()
        .any(|j| matches!(j.try_write(), Err(std::sync::TryLockError::WouldBlock)));
    match SPANS.try_lock() {
        Ok(s) => {
            text += &format!(
                "reads in place {} (first {:x?}), changes of mapping {:x?}, threads waiting {}",
                s.reads.len(),
                s.reads.iter().take(6).collect::<Vec<_>>(),
                s.changes.iter().take(6).collect::<Vec<_>>(),
                s.waiting
            );
        }
        Err(_) => text += "the spans' lock held",
    }
    (guards_held, journal_held, text)
}


/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them, plus an in-flight journal note guard.
/// `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<(Vec<usize>, Option<PendingNote>)> {
    let _zone = larp_tracy::zone_fine!("guards: guard a range");
    let first = start / BLOCK;
    {
        let g = guards_read();
        if g.is_covered(first, end.div_ceil(BLOCK))
            && !g.dirty.any_in(first, end.div_ceil(BLOCK))
            && !g.absent.any_in(first, end.div_ceil(BLOCK))
        {
            return Some((Vec::new(), None));
        }
    }
    let known = {
        let g = guards_read();
        g.is_covered(first, first + 1)
            || g.protected.contains(&first)
            || g.absent.contains(&first)
            || g.views.contains(&first)
    };
    if !known && !is_view(start, end) {
        return None;
    }
    {
        let mut g = guards_mut();
        if !g.views.contains(&first) {
            g.views.extend(first..end.div_ceil(BLOCK));
        }
    }
    Some(guard_view(start, end))
}

/// [`guard`] for memory known to be a view.
fn guard_view(start: usize, end: usize) -> (Vec<usize>, Option<PendingNote>) {
    let _zone = larp_tracy::zone_fine!("guards: guard a view");
    install();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Shared read-lock fast path: covered spans with no dirty/absent blocks
    // complete without exclusive lock contention or heap allocation.
    {
        let g = guards_read();
        if g.is_covered(first, last)
            && !g.dirty.any_in(first, last)
            && !g.absent.any_in(first, last)
        {
            return (Vec::new(), None);
        }
    }
    let mut g = guards_mut();
    if g.is_covered(first, last) {
        // Re-check any absent blocks in case ordinary allocations committed there.
        if !g.absent.is_empty() {
            let mut newly_committed = Vec::new();
            let mut uncommitted_until = first;
            for block in g.absent.range(first..last) {
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                }
                if block >= uncommitted_until {
                    newly_committed.push(block);
                }
            }
            for block in newly_committed {
                g.absent.remove(&block);
                g.dirty.insert(block);
            }
        }
        thread_local! {
            static DIRTY_SCRATCH: std::cell::RefCell<Vec<usize>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut written_blocks = Vec::new();
        let mut to_arm = Vec::new();
        DIRTY_SCRATCH.with(|cell| {
            let mut dirty = cell.borrow_mut();
            dirty.clear();
            dirty.extend(g.dirty.range(first..last));
            for &block in dirty.iter() {
                if g.absent.contains(&block) || g.clean.contains(&block) {
                    g.dirty.remove(&block);
                } else if g.protected.contains(&block) {
                    // Written through the runtime, still read-only.
                    g.clean.insert(block);
                    g.dirty.remove(&block);
                    written_blocks.push(block);
                    protect_aliases(&mut g, block, block + 1);
                } else if !g.hot.is_empty() && still_hot(&mut g, block) {
                    written_blocks.push(block);
                    bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
                } else {
                    to_arm.push(block);
                }
            }
        });
        if written_blocks.is_empty() && to_arm.is_empty() {
            return (Vec::new(), None);
        }
        let pending = PendingNote::acquire_for_blocks(&written_blocks, &to_arm);
        let mut written: Vec<usize> = written_blocks
            .into_iter()
            .flat_map(|b| b * BLOCK / PAGE..(b + 1) * BLOCK / PAGE)
            .collect();
        if !to_arm.is_empty() {
            arm_blocks(g, to_arm, &mut written);
        }
        return (written, pending);
    }

    // First-time slow path: establish clean/protected/absent/dirty status for [first, last).
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    let clean: Vec<usize> = g.clean.range(first..last).collect();
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(&block);
            }
        }
        if is_clean {
            next_clean += 1;
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                g.clean.insert(block);
                g.dirty.remove(&block);
                protect_aliases(&mut g, block, block + 1);
            } else if !g.hot.is_empty() && still_hot(&mut g, block) {
                g.dirty.insert(block);
                bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(&mut g, from, block);
        }
    }
    g.mark_covered(first, last);
    let pending = PendingNote::acquire_for_pages(&written);
    drop(g);
    (written, pending)
}

fn arm_blocks(
    mut g: GuardsMut,
    to_arm: Vec<usize>,
    written: &mut Vec<usize>,
) {
    let mut single_runs: Vec<(usize, usize)> = Vec::new();
    let mut aliased_blocks: Vec<usize> = Vec::new();
    for block in to_arm {
        let is_aliased = g.alias.contains_key(&block)
            || g.alias_of.contains_key(&block)
            || !crate::titleviews::aliases_of_block(block * BLOCK).is_empty();
        if is_aliased {
            aliased_blocks.push(block);
        } else {
            match single_runs.last_mut() {
                Some((_, r_to))
                    if *r_to == block && block_stripe(*r_to - 1) == block_stripe(block) =>
                {
                    *r_to = block + 1;
                }
                _ => single_runs.push((block, block + 1)),
            }
        }
    }
    for b in aliased_blocks {
        protect(&mut g, b, b + 1);
        if !g.absent.contains(&b) {
            written.extend(b * BLOCK / PAGE..(b + 1) * BLOCK / PAGE);
        }
    }
    if !single_runs.is_empty() {
        let epoch = g.remap_epoch;
        let snap_view = VIEW_EPOCH.load(Ordering::Acquire);
        drop(g);
        arm_stripes_off_lock(&single_runs, epoch, snap_view, written);
    }
}

/// Re-arms unaliased dirty block runs `[r_from, r_to)` per [`BLOCK_LOCKS`]
/// stripe with `GUARDS` unlocked across `VirtualProtect`.
fn arm_stripes_off_lock(
    runs: &[(usize, usize)],
    epoch: u64,
    snap_view: u64,
    written: &mut Vec<usize>,
) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let now = hot().map(|_| std::time::Instant::now());
    for &(r_from, r_to) in runs {
        let stripe_idx = block_stripe(r_from);
        let _stripe = BLOCK_LOCKS[stripe_idx]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Mark arming BEFORE `VirtualProtect(..., PAGE_READONLY)` and hold
        // until AFTER `guards_mut()` updates `GUARDS_NONEMPTY` on drop.
        let _arming = ArmingGuard::enter();
        let mut protected_blocks = Vec::new();
        let mut absent_blocks = Vec::new();
        let mut failed_blocks = Vec::new();
        let ok = set_blocks(r_from, r_to, PAGE_READONLY);
        if ok {
            protected_blocks.extend(r_from..r_to);
        } else {
            for b in r_from..r_to {
                if set_block(b, PAGE_READONLY) {
                    protected_blocks.push(b);
                } else if b < uncommitted_end(b) {
                    absent_blocks.push(b);
                } else {
                    failed_blocks.push(b);
                }
            }
        }
        let mut to_undo = Vec::new();
        {
            let mut g = guards_mut();
            let valid_epoch =
                g.remap_epoch == epoch && VIEW_EPOCH.load(Ordering::Acquire) == snap_view;
            for b in absent_blocks {
                if valid_epoch && g.is_covered(b, b + 1) && g.dirty.contains(&b) {
                    g.absent.insert(b);
                    g.dirty.remove(&b);
                    PUBLISHED.clear(b);
                }
            }
            for b in failed_blocks {
                written.extend(b * BLOCK / PAGE..(b + 1) * BLOCK / PAGE);
            }
            for b in protected_blocks {
                if valid_epoch
                    && g.is_covered(b, b + 1)
                    && g.dirty.contains(&b)
                    && !g.clean.contains(&b)
                    && !g.absent.contains(&b)
                    && !g.protected.contains(&b)
                {
                    g.protected.insert(b);
                    g.clean.insert(b);
                    g.dirty.remove(&b);
                    if let Some(now) = now {
                        g.guarded_at.insert(b, now);
                    }
                    written.extend(b * BLOCK / PAGE..(b + 1) * BLOCK / PAGE);
                } else {
                    written.extend(b * BLOCK / PAGE..(b + 1) * BLOCK / PAGE);
                    if !g.protected.contains(&b) && !g.alias.contains_key(&b) {
                        bump_region_epochs(b * BLOCK, (b + 1) * BLOCK);
                        to_undo.push(b);
                    }
                }
            }
            if !to_undo.is_empty() {
                OFF_LOCK_OPEN[stripe_idx].fetch_add(1, Ordering::SeqCst);
            }
        }
        if !to_undo.is_empty() {
            for b in to_undo {
                set_block(b, PAGE_READWRITE);
            }
            OFF_LOCK_OPEN[stripe_idx].fetch_sub(1, Ordering::Release);
        }
    }
}

/// Whether `block` rests unguarded ([`hot`]) now; a rest that ended is
/// forgotten.
fn still_hot(g: &mut Guards, block: usize) -> bool {
    match g.hot.get(&block) {
        Some(&until) if std::time::Instant::now() < until => true,
        Some(_) => {
            g.hot.remove(&block);
            false
        }
        None => false,
    }
}

/// A title write fault opened `block` ([`install`]'s handler): if it was
/// guarded less than [`hot`]'s time ago, it rests unguarded that long.
fn faulted(g: &mut Guards, block: usize) {
    let Some(keep) = hot() else { return };
    if let Some(at) = g.guarded_at.remove(&block) {
        let now = std::time::Instant::now();
        if now.duration_since(at) < keep {
            g.hot.insert(block, now + keep);
        }
    }
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (one run: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = crate::vmcalls::timed(
            || unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) },
            |_| crate::vmcalls::Vm::Query,
        );
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours).
        if info.State == MEM_COMMIT {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// What a piece of a run to guard is, as the system tells it. In order: of
/// two that share a block, the later one here names the block.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Piece {
    /// Nothing committed there. [`protect_run`] notes it absent.
    Hole,
    /// A mapped view: ours to guard.
    View,
    /// Committed and no view: other memory's (a thread's stack, a heap).
    Other,
}

/// What a region with this state and type is to the guards.
fn piece_of(state: u32, kind: u32) -> Piece {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED};
    if state != MEM_COMMIT {
        Piece::Hole
    } else if kind == MEM_MAPPED {
        Piece::View
    } else {
        Piece::Other
    }
}

/// Blocks `[from, to)` in runs of one kind, in order, from the system's
/// `regions` there (first byte, end, kind). Regions end on 4 KiB pages and
/// blocks are 64 KiB: a block two regions share is the kind that is later
/// in [`Piece`], so a block with any page of other memory in it is not
/// touched. Blocks no region names are holes.
fn block_runs(from: usize, to: usize, regions: &[(usize, usize, Piece)]) -> Vec<(usize, usize, Piece)> {
    let mut kinds = vec![Piece::Hole; to.saturating_sub(from)];
    for &(start, end, kind) in regions {
        let (a, b) = ((start / BLOCK).max(from), end.div_ceil(BLOCK).min(to));
        for block in a..b {
            kinds[block - from] = kinds[block - from].max(kind);
        }
    }
    let mut out: Vec<(usize, usize, Piece)> = Vec::new();
    for (i, &kind) in kinds.iter().enumerate() {
        match out.last_mut() {
            Some(last) if last.2 == kind => last.1 = from + i + 1,
            _ => out.push((from + i, from + i + 1, kind)),
        }
    }
    out
}

/// Blocks `[from, to)` in runs of one kind ([`block_runs`]): one question
/// to the system for each of its regions there. Where it gives no answer
/// the rest counts as other memory: left alone.
fn pieces(from: usize, to: usize) -> Vec<(usize, usize, Piece)> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut regions: Vec<(usize, usize, Piece)> = Vec::new();
    let (mut at, end) = (from * BLOCK, to * BLOCK);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = crate::vmcalls::timed(
            || unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) },
            |_| crate::vmcalls::Vm::Query,
        );
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= at {
            regions.push((at, end, Piece::Other));
            break;
        }
        regions.push((at, next, piece_of(info.State, info.Type)));
        at = next;
    }
    block_runs(from, to, &regions)
}

/// [`protect_run_verified`] for the blocks of `[from, to)` that are a view or a
/// hole; committed memory that is no view is left as it is.
fn protect_views(g: &mut Guards, from: usize, to: usize) {
    for (a, b, kind) in pieces(from, to) {
        if kind == Piece::Other {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    "write watch: {:#x}..{:#x} is committed and no view, left unguarded (in a run to guard {:#x}..{:#x}; said 4 times)",
                    a * BLOCK,
                    b * BLOCK,
                    from * BLOCK,
                    to * BLOCK,
                );
            }
            continue;
        }
        protect_run_verified(g, a, b, true);
    }
}

/// How [`protect_run`] guards `[from, to)` without ever marking non-view
/// process memory (such as `larp.exe`'s own heap or thread stacks) `PAGE_READONLY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProtectPlan {
    /// Range lies wholly inside live `titleviews` mappings with no alias
    /// intersections: direct `VirtualProtect` cannot hit non-view memory.
    Direct,
    /// On Wine, straddling outside `titleviews`, or intersecting a `titleviews`
    /// alias: classify every 64 KiB block via `VirtualQuery` and skip `Piece::Other`.
    CheckViews,
}

#[inline]
fn protect_plan(on_wine: bool, shown_in_titleviews: bool, intersects_alias: bool) -> ProtectPlan {
    if on_wine || !shown_in_titleviews || intersects_alias {
        ProtectPlan::CheckViews
    } else {
        ProtectPlan::Direct
    }
}

/// Returns `(fully_shown, intersects_alias)` for block range `[from, to)` under
/// the existing `GUARDS -> titleviews::VIEWS` lock order.
/// Uses `fewer_than = usize::MAX` so even `MANY_VIEWS` blocks trigger verification.
fn titleview_range_state(from: usize, to: usize) -> (bool, bool) {
    let Some(at) = from.checked_mul(BLOCK) else {
        return (false, true);
    };
    let Some(len) = to.checked_sub(from).and_then(|n| n.checked_mul(BLOCK)) else {
        return (false, true);
    };
    if len == 0 {
        return (true, false);
    }
    let shown = crate::titleviews::shown(at, len);
    if !shown {
        return (false, false);
    }
    let mut intersects_alias = false;
    crate::titleviews::aliases_of_range(at, len, usize::MAX, |_| {
        intersects_alias = true;
    });
    (true, intersects_alias)
}

/// True when the entire 64 KiB block `[block * BLOCK, (block + 1) * BLOCK)` is
/// committed `MEM_MAPPED` view memory (never private heap or thread stack).
#[inline]
fn is_mapped_view_block(block: usize) -> bool {
    matches!(pieces(block, block + 1).as_slice(), [(a, b, Piece::View)] if *a == block && *b == block + 1)
}

/// Makes blocks `[from, to)` read-only ([`protect_run`]). Under Wine the
/// system is asked first what is there ([`protect_views`]): an address the
/// title gave back can be another allocation's by the time its range is
/// guarded again (a thread's stack was seen there), and a read-only stack
/// ends the process at the thread's next push. On native Windows,
/// [`protect_run`] also gates on `titleviews` coverage and alias intersection
/// so a watch straddling a view boundary can never mark `larp.exe`'s own heap
/// `PAGE_READONLY` and deadlock the Windows heap lock with VEH (`WL-S03`).
fn protect(g: &mut Guards, from: usize, to: usize) {
    if crate::host::on_wine() {
        protect_views(g, from, to);
    } else {
        protect_run(g, from, to);
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean.
/// On native Windows, routes through [`protect_views`] whenever `[from, to)` is
/// not wholly inside live `titleviews` mappings or intersects any `titleviews`
/// alias (`WL-S03`); skips redundant per-block alias scanning on verified
/// unaliased ranges.
fn protect_run(g: &mut Guards, from: usize, to: usize) {
    if from >= to {
        return;
    }
    let on_wine = crate::host::on_wine();
    let (shown, intersects_alias) = if on_wine {
        (false, false)
    } else {
        titleview_range_state(from, to)
    };
    match protect_plan(on_wine, shown, intersects_alias) {
        ProtectPlan::CheckViews => protect_views(g, from, to),
        ProtectPlan::Direct => protect_run_verified(g, from, to, false),
    }
}

/// Inner worker for [`protect_run`] / [`protect_views`] after view-safety
/// verification; leaves out any blocks that fail, and notes uncommitted blocks
/// absent.
fn protect_run_verified(g: &mut Guards, from: usize, to: usize, check_aliases: bool) {
    let _zone = larp_tracy::zone!("guards: protect blocks");
    // Mark non-empty before `VirtualProtect` so concurrent `write_begins` /
    // `views_mapped` cannot bypass `guards_mut()` while protection is armed.
    GUARDS_NONEMPTY.store(true, Ordering::SeqCst);
    wait_off_lock_open_range(from, to);
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    let set = |from: usize, to: usize| set_blocks(from, to, PAGE_READONLY);
    let now = hot().map(|_| std::time::Instant::now());
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_range(from, to);
        g.clean.insert_range(from, to);
        g.dirty.remove_range(from, to);
        if let Some(now) = now {
            g.guarded_at.extend((from..to).map(|b| (b, now)));
        }
    };
    if set(from, to) {
        note(g, from, to);
    } else {
        for block in from..to {
            if set(block, block + 1) {
                note(g, block, block + 1);
            } else if block < uncommitted_end(block) {
                g.absent.insert(block);
                g.dirty.remove(&block);
                PUBLISHED.clear(block);
            } else {
                g.dirty.insert(block);
                PUBLISHED.clear(block);
            }
        }
    }
    if check_aliases {
        protect_aliases(g, from, to);
    }
}

/// The runtime mapped a view at `[at, at + len)` of bytes that other views
/// show (`crate::titleviews::title_memory_view`): it is read-write, so a guarded
/// block at another address of the same bytes can be written through it
/// unseen. Such blocks are noted written (no protection changes: they stay
/// read-only, and their next check reports them and guards the new view).
pub(crate) fn views_mapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    VIEW_EPOCH.fetch_add(1, Ordering::SeqCst);
    if !guards_may_exist() {
        return;
    }
    // The guards' lock, then the views' (the order `protect_aliases`
    // takes them in). With no block noted clean there is none to note
    // written: a frame reset maps some 28,000 views, of 5 to 33 or more
    // blocks each, whose aliases are not looked up then.
    let mut g = guards_mut();
    if g.clean.is_empty() {
        return;
    }
    crate::titleviews::aliases_of_range(at, len, MANY_VIEWS, |a| {
        let block = a / BLOCK;
        if g.protected.contains(&block) && g.clean.remove(&block) {
            PUBLISHED.clear(block);
            g.dirty.insert(block);
            bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
            ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Whether every block of `[at, at + len)` is one we made read-only
/// ourselves ([`protect`]: a `VirtualProtect` to `PAGE_READONLY` that
/// succeeded, so all its pages were committed, and no guard page or other
/// protection of the title's is left on them) and that has not been
/// remapped since: [`title_memory_remapped`] takes a block off before the
/// runtime changes its mapping, under a [`title_memory_remapping`] that a
/// caller holding [`title_memory_reading_now`] over the range excludes.
/// Opening a block ([`open_into`]) takes it off before making it
/// read-write. So while the caller holds that reading, the bytes can be
/// read in place with no fault and no side effect (`crate::safecopy`).
///
/// What it assumes, as the guards do: the title changes the protection of
/// view memory only through the runtime (no protection call of the title's
/// on a guarded block: one would already break the guards).
///
/// Not if the guards' lock is held (by this thread, or another): the
/// caller reads through the kernel.
///
/// 0 if it is; else why not: 1 the guards'
/// lock is held, 2 some block is view memory the guards know but not
/// read-only by us now (open for writing, absent, an alias), 3 some block
/// is memory the guards do not keep (write-watched heaps, windows outside
/// title memory, anything else).
pub(crate) fn read_only_why(at: usize, len: usize) -> u8 {
    if len == 0 {
        return 3;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let g = match GUARDS.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return 1,
    };
    if g.protected.all_in(first, last) {
        return 0;
    }
    let known = |b: &usize| {
        g.protected.contains(b)
            || g.absent.contains(b)
            || g.views.contains(b)
            || g.is_covered(*b, *b + 1)
            || g.alias.contains_key(b)
            || g.alias_of.contains_key(b)
    };
    if (first..last).all(|b| known(&b)) { 2 } else { 3 }
}

/// Sets one block's protection; true if it was set.
fn set_block(block: usize, protection: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    crate::vmcalls::timed(
        || unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protection, &mut old) },
        |_| crate::vmcalls::Vm::Protect,
    ) != 0
}

/// Makes the other addresses of the guarded blocks among `[from, to)`
/// read-only too (see [`Guards::alias`]), so that a write through any of
/// them faults and marks the block written.
fn protect_aliases(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    for block in from..to {
        if !g.protected.contains(&block) {
            continue;
        }
        let aliases = crate::titleviews::aliases_of_block(block * BLOCK);
        if aliases.len() >= MANY_VIEWS {
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        if !aliases.is_empty() && !g.alias_of.contains_key(&block) {
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for alias in aliases {
            let a = alias / BLOCK;
            // Read-only already: guarded itself, or an alias of another.
            let read_only = g.protected.contains(&a) || g.alias.contains_key(&a);
            if !read_only {
                if !is_mapped_view_block(a) {
                    continue;
                }
                wait_off_lock_open_range(a, a + 1);
                if !set_block(a, PAGE_READONLY) {
                    continue;
                }
                PUBLISHED.clear(a);
            }
            g.alias.entry(a).or_default().insert(block);
            g.alias_of.entry(block).or_default().insert(a);
        }
    }
}

/// Forgets the alias links of guarded block `block`, giving write access
/// back to aliases that guard nothing else (and are not guarded blocks).
/// The number of aliases whose protection changed.
fn release_aliases(g: &mut Guards, block: usize) -> usize {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let mut opened = 0;
    for a in g.alias_of.remove(&block).unwrap_or_default() {
        let Some(shown) = g.alias.get_mut(&a) else { continue };
        shown.remove(&block);
        if shown.is_empty() {
            g.alias.remove(&a);
            if !g.protected.contains(&a) {
                PUBLISHED.clear(a);
                opened += usize::from(set_block(a, PAGE_READWRITE));
            }
        }
    }
    opened
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = crate::vmcalls::timed(
        || unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) },
        |_| crate::vmcalls::Vm::Query,
    );
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    if start >= end || (g.protected.is_empty() && g.alias.is_empty()) {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Zero-allocation fast path for single-block writes (every VEH fault in
    // `on_write` and single-piece `writing`/`our_write`) when no aliases exist.
    if first + 1 == last && g.alias.is_empty() {
        if g.protected.remove(&first) {
            PUBLISHED.clear(first);
            g.clean.remove(&first);
            g.dirty.insert(first);
            bump_region_epochs(first * BLOCK, (first + 1) * BLOCK);
            set_block(first, windows_sys::Win32::System::Memory::PAGE_READWRITE);
            return true;
        }
        return false;
    }
    let mut to_open = Vec::new();
    let opened = open_into(g, start, end, &mut to_open);
    open_blocks(to_open);
    opened
}

/// Before our writes into title memory at `ranges` (address, length), all
/// their guarded blocks are given write access back together, one
/// protection change per run of adjoining blocks across all of them; the
/// `writing` of each that follows then finds nothing to open.
///
/// What shaders wrote goes back by 64 KiB piece (927 pieces a frame in
/// one run); opened piece by piece, each protection change waited for the lock
/// over the process's memory map that the title's changes of mapping hold
/// under Wine (`crate::vmcalls`). What it costs: a piece opened ahead whose
/// bytes turn out to need no write counts as written at its copy's next
/// refresh, which then copies it once more.
pub(crate) fn opening(ranges: impl Iterator<Item = (usize, usize)>) {
    // What shaders wrote goes back there: not final any longer
    // (`crate::finals`).
    let ranges: Vec<(usize, usize)> = ranges.collect();
    for &(at, len) in &ranges {
        crate::finals::written(at, len, true);
    }
    let ranges = ranges.into_iter();
    // The byte ranges whose guarded blocks are opened.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut stripes: Vec<usize> = Vec::new();
    for (at, len) in ranges {
        let end = at.saturating_add(len);
        if at < end {
            let s0 = (at / BLOCK) / STRIPE_BLOCKS;
            let s1 = ((end - 1) / BLOCK) / STRIPE_BLOCKS;
            if s1 - s0 + 1 >= BLOCK_STRIPES {
                stripes.extend(0..BLOCK_STRIPES);
            } else {
                stripes.extend((s0..=s1).map(|s| s & (BLOCK_STRIPES - 1)));
            }
        }
        spans.push((at, end));
    }
    let _stripes = lock_block_stripe_list(&mut stripes);
    let mut g = guards_mut();
    // Every opening under one hold (a block taken off the guards here is
    // read-only until `open_blocks` below, and a write to it meanwhile must
    // find the lock held).
    let mut to_open = Vec::new();
    for (a, b) in spans {
        open_into(&mut g, a, b, &mut to_open);
    }
    open_blocks(to_open);
}

/// [`open`]'s notes; the blocks to give write access back to are put in
/// `to_open` if `later`, else opened here one by one.
fn open_into(g: &mut Guards, start: usize, end: usize, to_open: &mut Vec<usize>) -> bool {
    if start >= end || (g.protected.is_empty() && g.alias.is_empty()) {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Single-block fast path (e.g. 64 KiB pieces in `opening`) when `first` is
    // not itself an alias: avoids allocating `blocks` and `shown` `Vec`s.
    if first + 1 == last && (g.alias.is_empty() || !g.alias.contains_key(&first)) {
        if g.protected.remove(&first) {
            PUBLISHED.clear(first);
            g.clean.remove(&first);
            g.dirty.insert(first);
            bump_region_epochs(first * BLOCK, (first + 1) * BLOCK);
            to_open.push(first);
            let _ = release_aliases(g, first);
            return true;
        }
        return false;
    }
    let range = first..last;
    let blocks: Vec<usize> = g.protected.range(range.clone()).collect();
    // Aliases in the range: the guarded blocks whose bytes they show are
    // written as well.
    let shown: Vec<usize> = if g.alias.is_empty() {
        Vec::new()
    } else {
        g.alias.range(range).flat_map(|(_, s)| s.iter().copied()).collect()
    };
    let mut opened = false;
    for block in blocks.into_iter().chain(shown) {
        if g.protected.remove(&block) {
            PUBLISHED.clear(block);
            g.clean.remove(&block);
            g.dirty.insert(block);
            bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
            // A block we made read-only.
            to_open.push(block);
            opened = true;
        }
        // Written: its aliases need no guard until it is guarded again.
        // Leaving them guarded for a write of ours at the block's own
        // address made the relay's protection changes fewer (one run: about
        // 7,000 a frame to 2,000-2,900) but their time did not fall: the
        // calls it saved were the cheap ones.
        opened |= release_aliases(g, block) > 0;
    }
    opened
}

/// Opens the guarded blocks of `[start, end)` in `write_begins`, releasing
/// `GUARDS` before `VirtualProtect` when no aliases exist (caller holds all
/// overlapping `BLOCK_LOCKS` stripes).
fn open_off_lock(mut g: GuardsMut, start: usize, end: usize) {
    const _: () = assert!(BLOCK_STRIPES == 64);
    if start >= end || (g.protected.is_empty() && g.alias.is_empty()) {
        return;
    }
    if !g.alias.is_empty() {
        open(&mut g, start, end);
        return;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first + 1 == last {
        if g.protected.remove(&first) {
            PUBLISHED.clear(first);
            g.clean.remove(&first);
            g.dirty.insert(first);
            let stripe_idx = block_stripe(first);
            OFF_LOCK_OPEN[stripe_idx].fetch_add(1, Ordering::SeqCst);
            drop(g);
            let _ = set_block(first, windows_sys::Win32::System::Memory::PAGE_READWRITE);
            bump_region_epochs(first * BLOCK, (first + 1) * BLOCK);
            OFF_LOCK_OPEN[stripe_idx].fetch_sub(1, Ordering::Release);
        }
        return;
    }
    let to_open: Vec<usize> = g.protected.range(first..last).collect();
    if to_open.is_empty() {
        return;
    }
    let mut stripe_mask = 0u64;
    for &block in &to_open {
        g.protected.remove(&block);
        PUBLISHED.clear(block);
        g.clean.remove(&block);
        g.dirty.insert(block);
        stripe_mask |= 1u64 << block_stripe(block);
    }
    let mut m = stripe_mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        OFF_LOCK_OPEN[s].fetch_add(1, Ordering::SeqCst);
    }
    drop(g);
    open_blocks_slice(&to_open);
    for &block in &to_open {
        bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
    }
    let mut m = stripe_mask;
    while m != 0 {
        let s = m.trailing_zeros() as usize;
        m &= m - 1;
        OFF_LOCK_OPEN[s].fetch_sub(1, Ordering::Release);
    }
}

/// Gives write access back to `to_open` (blocks [`open_into`] took off the
/// guards), one protection change per run of adjoining blocks.
fn open_blocks(mut to_open: Vec<usize>) {
    if !to_open.is_empty() {
        to_open.sort_unstable();
        to_open.dedup();
        open_blocks_slice(&to_open);
    }
}

/// Same as [`open_blocks`] for an already strictly-ascending slice of blocks.
fn open_blocks_slice(to_open: &[usize]) {
    let _zone = larp_tracy::zone!("guards: open blocks");
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let mut i = 0;
    while i < to_open.len() {
        let mut k = i + 1;
        while k < to_open.len() && to_open[k] == to_open[k - 1] + 1 {
            k += 1;
        }
        // One call for the run; block by block if it spans views and
        // fails (as `protect` does when it guards).
        if !set_blocks(to_open[i], to_open[k - 1] + 1, PAGE_READWRITE) {
            for &block in &to_open[i..k] {
                set_block(block, PAGE_READWRITE);
            }
        }
        i = k;
    }
}

/// Maximum blocks (64 KiB each) passed to a single `VirtualProtect` call
/// (settled at 256 KiB = 4 blocks; retired `LARP_VP_CHUNK_KB`).
/// Keeps individual calls below Windows 11 24H2's large-range TLB-shootdown cliff.
const VP_CHUNK_BLOCKS: usize = (256 * 1024) / BLOCK;

/// Sets blocks `[from, to)`'s protection in `<= VP_CHUNK_BLOCKS` chunks; true if every chunk succeeded.
fn set_blocks(from: usize, to: usize, protection: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let chunk = VP_CHUNK_BLOCKS;
    let mut cur = from;
    while cur < to {
        let end = cur.saturating_add(chunk).min(to);
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        let ok = crate::vmcalls::timed(
            || unsafe { VirtualProtect((cur * BLOCK) as *const _, (end - cur) * BLOCK, protection, &mut old) },
            |_| crate::vmcalls::Vm::Protect,
        ) != 0;
        if !ok {
            return false;
        }
        cur = end;
    }
    true
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks
/// ([`write_begins`]). The consumers are told ([`write_told`]) when what it
/// returns is dropped, so it is held until the bytes are in, whole or in
/// part.
#[must_use]
pub(crate) fn writing(at: usize, len: usize) -> Writing {
    write_begins(at, len);
    Writing(at, len)
}

/// Our write into title memory that [`writing`] or [`our_write`] opened:
/// dropped once the bytes are in.
pub(crate) struct Writing(usize, usize);

impl Drop for Writing {
    fn drop(&mut self) {
        write_told(self.0, self.1);
    }
}

/// What has to come before a write of ours into title memory `[at, at +
/// len)`: what is final there stops being so, and its guarded blocks are
/// opened. It tells no consumer of the bytes: [`write_told`] does, once they are
/// in.
fn write_begins(at: usize, len: usize) {
    // Not final any longer (`crate::finals`): the guards see this write.
    crate::finals::written(at, len, false);
    // The length is the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    if guards_may_exist() {
        let _stripes = lock_block_stripes(at, end);
        let g = guards_mut();
        open_off_lock(g, at, end);
    }
    #[cfg(feature = "diagnostics")]
    unobserve(at, end);
}

#[cfg(test)]
static WRITE_TOLD_HOOK: Mutex<Option<Box<dyn FnMut(usize, usize) + Send>>> = Mutex::new(None);

/// A write of ours into title memory `[at, at + len)` is done (after
/// [`write_begins`] or [`our_write`]): the consumers that take the bytes at
/// their own pace are told. Each reads title memory when it acts, so told
/// before the bytes are in, one that acts meanwhile takes them half written
/// and nothing tells it again.
fn write_told(at: usize, len: usize) {
    #[cfg(test)]
    if let Some(hook) = WRITE_TOLD_HOOK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        hook(at, len);
    }
    // Textures of the title's events (`crate::texevents`) there: counted, and
    // uploaded again.
    crate::texevents::ours(at, len);
    // In the heap fed in the card's memory: the bytes go up to it too (`#6653`).
    crate::heapfeed::layer_wrote(at, len);
}

/// [`writing`] and then our own write `write` into title memory `[at, at +
/// len)` (`crate::host::write_mapped` of what shaders wrote), with the
/// guards' lock held from the opening until the bytes are in. `write` may
/// store only runs of the range (`crate::shadow`'s merge of what the card
/// changed): the range is what is told and opened, once.
///
/// Between the two another thread's guarding ([`guard`]: a refresh, the
/// submission's asking) could find the blocks just opened, report them
/// written, and make them read-only again, before our bytes went in.
/// Under Wine the write (a read of our own process into the title page,
/// which checks the page is writable first) then failed, piece by piece,
/// and what the shaders wrote never reached title memory; on Windows the
/// kernel's write goes through a read-only page and no guard sees it, so
/// the copies that took the block before it keep the old bytes. Either
/// way for good: the block stays clean.
pub(crate) fn our_write<R>(at: usize, len: usize, write: impl FnOnce() -> R) -> R {
    // What shaders wrote, put back: not final any longer
    // (`crate::finals`; a title copy done here was told so already).
    crate::finals::written(at, len, true);
    // Buffer objects of `crate::bufobj`'s class there leave it.
    crate::bufobj::layer_writes(at, len);
    let end = at.saturating_add(len);
    // Consumers that read title memory asynchronously (`crate::texevents`,
    // `crate::heapfeed`): told on drop AFTER the inner block releases `GUARDS`
    // and block stripes, on both normal return and unwind (`write()` is not
    // transactional, so partial writes must still be reported; `02-larpcity 57493b7c5`,
    // `#207`, `ExzoTikStyle`, GPL-3.0-or-later).
    let _told = Writing(at, len);
    let r = {
        let _stripes = lock_block_stripes(at, end);
        let mut g = guards_mut();
        open(&mut g, at, end);
        #[cfg(feature = "diagnostics")]
        unobserve(at, end);
        write()
    };
    drop(_told);
    r
}

/// Before the runtime writes title memory `[at, at + len)` (a file read into
/// it, a storage read and its decode into the destination): the guarded
/// blocks are opened and nothing is told yet. [`kernel_wrote`] follows when
/// the bytes are in.
pub fn kernel_write_begins(at: usize, len: usize) {
    crate::wcdemand::ensure_committed(at, len);
    write_begins(at, len);
}

/// After [`kernel_write_begins`]: the runtime's write into title memory
/// `[at, at + len)` is done, whole or in part.
pub fn kernel_wrote(at: usize, len: usize) {
    write_told(at, len);
}

// Reads of title memory in place and changes of its mapping keep apart
// where their bytes meet.
//
// The runtime does not change a mapping in one step. To unmap one page of
// a view it unmaps the whole view and maps what stays again
// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
// call commits it (`map`, then `commit`). For that moment pages the title
// never gave up are "reserved, never committed", and a thread reading
// them in place takes an access violation: two runs, in a read of
// a texture's memory that had asked whether it was all mapped and been
// told yes. Asking cannot help; not changing the mapping while such a read
// is under way does.
//
// Only where their bytes meet, not whatever memory each touches: with one
// lock over all of title memory each read in place waited for every
// change of mapping anywhere, and each change for the read under way.
// While the world streams in the title changes mappings 650-1,100 times a
// frame, many a page at a time (`XMemMapPhysicalPagesScatter` maps each
// page on its own). With the one lock the refreshes waited 203 ms of an 801
// ms frame for title memory to hold still; holding only the bytes touched,
// 0 ms of a 486 ms frame (medians, a pair of runs).

/// Reads of title memory in place under way, and changes of its mapping,
/// by the bytes they touch.
struct Spans {
    /// To tell them apart.
    next: u64,
    /// Reads under way: number, start and end.
    reads: Vec<(u64, usize, usize)>,
    /// Changes: number, start, end, and whether under way (else waiting for
    /// the reads over its bytes to end; no read begins over them meanwhile,
    /// so that one read after another cannot keep a change waiting).
    changes: Vec<(u64, usize, usize, bool)>,
    /// Threads waiting on [`SPANS_LEFT`].
    waiting: usize,
}

static SPANS: Mutex<Spans> = Mutex::new(Spans {
    next: 0,
    reads: Vec::new(),
    changes: Vec::new(),
    waiting: 0,
});

/// Told when a read or a change ends while a thread waits.
static SPANS_LEFT: std::sync::Condvar = std::sync::Condvar::new();

/// W15C-4 (`86-aetos` `619f7d7` / `vodka#3431`): 64-slot cache-line-isolated
/// lock-free reading slots so `title_memory_reading` / `title_memory_reading_now`
/// bypass the global `SPANS` mutex whenever no remap is active.
const READ_SLOT_COUNT: usize = 64;
const SLOT_FREE: u64 = 0;
const SLOT_BUSY: u64 = 1;
const SLOT_ACTIVE: u64 = 2;

#[repr(C, align(128))]
struct ReadSlot {
    state: std::sync::atomic::AtomicU64,
    start: std::sync::atomic::AtomicUsize,
    end: std::sync::atomic::AtomicUsize,
}

static READ_SLOTS: [ReadSlot; READ_SLOT_COUNT] = [const {
    ReadSlot {
        state: std::sync::atomic::AtomicU64::new(SLOT_FREE),
        start: std::sync::atomic::AtomicUsize::new(0),
        end: std::sync::atomic::AtomicUsize::new(0),
    }
}; READ_SLOT_COUNT];
static READ_SLOT_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ACTIVE_CHANGES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static CHANGES_WAITING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

thread_local! {
    static MY_READ_SLOT: std::cell::Cell<usize> = std::cell::Cell::new(
        READ_SLOT_HINT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & (READ_SLOT_COUNT - 1)
    );
}

#[inline]
fn try_acquire_read_slot(at: usize, end: usize) -> Option<u8> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
    if ACTIVE_CHANGES.load(Acquire) != 0 {
        return None;
    }
    let home = MY_READ_SLOT.get();
    let mut picked = None;
    for step in 0..4 {
        let idx = (home + step) & (READ_SLOT_COUNT - 1);
        let slot = &READ_SLOTS[idx];
        if slot.state.load(Relaxed) == SLOT_FREE
            && slot
                .state
                .compare_exchange(SLOT_FREE, SLOT_BUSY, Acquire, Relaxed)
                .is_ok()
        {
            picked = Some(idx);
            break;
        }
    }
    let idx = picked?;
    let slot = &READ_SLOTS[idx];
    slot.start.store(at, Relaxed);
    slot.end.store(end, Relaxed);
    slot.state.store(SLOT_ACTIVE, Release);
    std::sync::atomic::fence(SeqCst);
    // Double-check after publishing so a racing `title_memory_remapping` either
    // sees our active slot or forces us onto the slow mutex path.
    if ACTIVE_CHANGES.load(SeqCst) != 0 {
        slot.state.store(SLOT_FREE, Release);
        if CHANGES_WAITING.load(Acquire) != 0 {
            let _s = spans();
            SPANS_LEFT.notify_all();
        }
        return None;
    }
    Some(idx as u8)
}

#[inline]
fn any_slot_meets(at: usize, end: usize) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    for slot in &READ_SLOTS {
        let st = slot.state.load(Acquire);
        if st == SLOT_ACTIVE {
            let s = slot.start.load(Relaxed);
            let e = slot.end.load(Relaxed);
            if meet(s, e, at, end) {
                return true;
            }
        } else if st == SLOT_BUSY {
            // A reader is mid-publish; wait conservatively for it to settle.
            return true;
        }
    }
    false
}

#[inline]
fn release_read_slot(idx: u8) {
    use std::sync::atomic::Ordering::{Acquire, Release, SeqCst};
    READ_SLOTS[idx as usize].state.store(SLOT_FREE, Release);
    std::sync::atomic::fence(SeqCst);
    if CHANGES_WAITING.load(Acquire) != 0 {
        let _s = spans();
        SPANS_LEFT.notify_all();
    }
}

fn spans() -> std::sync::MutexGuard<'static, Spans> {
    SPANS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until a read or a change ends (`what`: a read waiting, or a
/// change, at `at`, for [`crate::stall`]).
fn spans_wait(
    mut s: std::sync::MutexGuard<'static, Spans>,
    what: crate::stall::Doing,
    at: usize,
) -> std::sync::MutexGuard<'static, Spans> {
    let _noted = crate::stall::doing(what, at as u64);
    s.waiting += 1;
    let mut s = SPANS_LEFT.wait(s).unwrap_or_else(|e| e.into_inner());
    s.waiting -= 1;
    s
}

/// Whether `[a, b)` and `[c, d)` share a byte.
fn meet(a: usize, b: usize, c: usize, d: usize) -> bool {
    a < d && c < b
}

impl Spans {
    fn read(&mut self, at: usize, end: usize) -> Span {
        self.next += 1;
        self.reads.push((self.next, at, end));
        Span(self.next, false)
    }
}

/// A read's or a change's place in [`SPANS`] (its number, and whether a
/// change), given up when dropped.
struct Span(u64, bool);

impl Drop for Span {
    fn drop(&mut self) {
        let mut s = spans();
        if self.1 {
            s.changes.retain(|c| c.0 != self.0);
        } else if let Some(i) = s.reads.iter().position(|r| r.0 == self.0) {
            s.reads.swap_remove(i);
        }
        if s.waiting > 0 {
            SPANS_LEFT.notify_all();
        }
    }
}

/// Since the last frame-rate line: changes of title memory's mapping, the
/// microseconds they waited for reads in place, and those they were under
/// way.
pub(crate) static REMAPS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the last frame-rate line: views of title memory mapped and the
/// pages they show, views taken away and their pages, of those the views
/// taken away for a part of them only (the rest mapped again) and the
/// pages mapped again; then the faults of title threads in such a view's
/// gap, waited out and run again, and those that found the change ended
/// and the address mapped again ([`install_gap`]); then the views that
/// ended where the next page was of another section, where it was not at
/// the next place of the same section, and the pages mapped one by one
/// for lying over placeholders that could not be joined; then the views
/// taken away to be mapped again as part of a longer one.
pub(crate) static VIEW_CALLS: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
/// The lowest and the end of the highest address a change of mapping ever
/// held: a fault outside is not a gap's.
static CHANGED: [std::sync::atomic::AtomicUsize; 2] =
    [std::sync::atomic::AtomicUsize::new(usize::MAX), std::sync::atomic::AtomicUsize::new(0)];

/// Why a view of title memory ended short of the pages asked for
/// ([`title_memory_view_short`]).
#[derive(Clone, Copy)]
pub enum ViewShort {
    /// The next page is of another section (another allocation).
    Section,
    /// The next page is of the same section, not at the next place.
    Place,
    /// The pages lie over placeholders that could not be joined: mapped
    /// one by one.
    Placeholders,
    /// Not short: a neighbouring view was taken away and mapped again as
    /// part of this one.
    Joined,
}

/// A view of title memory ended short `n` times (or pages) for `why`.
pub fn title_memory_view_short(why: ViewShort, n: usize) {
    let i = match why {
        ViewShort::Section => 8,
        ViewShort::Place => 9,
        ViewShort::Placeholders => 10,
        ViewShort::Joined => 11,
    };
    VIEW_CALLS[i].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
}
/// The runtime's views of title memory alive now.
pub(crate) static VIEWS_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The runtime mapped (`map`) or took away a view of `pages` pages of
/// title memory, and `alive` views are mapped now.
pub fn title_memory_view_call(map: bool, pages: usize, alive: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let i = if map { 0 } else { 2 };
    VIEW_CALLS[i].fetch_add(1, Relaxed);
    VIEW_CALLS[i + 1].fetch_add(pages as u64, Relaxed);
    VIEWS_ALIVE.store(alive as u64, Relaxed);
}

/// The runtime took a view away for a part of it only and maps `again`
/// pages of it again where they were.
pub fn title_memory_view_cut(again: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    VIEW_CALLS[4].fetch_add(1, Relaxed);
    VIEW_CALLS[5].fetch_add(again as u64, Relaxed);
}

thread_local! {
    /// The changes of mapping this thread has under way or waits to make.
    static CHANGING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Windows cannot cut a mapped view: to change one page of a view of
/// several, the runtime takes the whole view away and maps the rest again
/// where it was, and for that moment the rest is not mapped either. On
/// the console those pages never stop being mapped. A thread that touches
/// one of them in the gap faults; this handler waits until the change over
/// the address has ended and has the instruction run again. The change may
/// have ended before the handler looks (the fault takes its time to get
/// here; one run died of a read whose page was mapped again by then):
/// an address inside what changes ever held that can be read, or written,
/// now is run again too. Anything else is not ours and goes on to the
/// next handler.
fn install_gap() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_gap(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // (The thread that makes a change touches none of its bytes.)
        if CHANGING.get() != 0 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        use std::sync::atomic::Ordering::Relaxed;
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        const READ: usize = 0;
        const WRITE: usize = 1;
        if (what != READ && what != WRITE) || at < CHANGED[0].load(Relaxed) || at >= CHANGED[1].load(Relaxed) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let held = |s: &Spans| s.changes.iter().any(|c| c.1 <= at && at < c.2);
        let mut s = spans();
        if held(&s) {
            while held(&s) {
                s = spans_wait(s, crate::stall::Doing::Handler, at);
            }
            drop(s);
            VIEW_CALLS[6].fetch_add(1, Relaxed);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Looked at under the spans' lock: no change begins meanwhile.
        let again = accessible(at, what == WRITE);
        drop(s);
        if again {
            VIEW_CALLS[7].fetch_add(1, Relaxed);
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only reads the spans and waits on them.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_gap));
    });
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    _held: Span,
    since: std::time::Instant,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        REMAPS[2].fetch_add(self.since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        ACTIVE_CHANGES.fetch_sub(1, std::sync::atomic::Ordering::Release);
        CHANGING.set(CHANGING.get().saturating_sub(1));
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory `[at, at + len)`: until what it returns is dropped, no read of
/// those bytes in place is under way and none begins
/// ([`title_memory_reading`]). Taken around the whole change, the unmapping
/// and the mapping again, over all the bytes whose mapping it changes.
///
/// The caller (`larp_hle` `XMemMapPhysicalPages`) holds its mapping table
/// across this wait, so one change waiting for a reader holds up every
/// other mapping call; the time spent here shows as "ms of them waiting for
/// reads in place" in the mapping line of the frame report. The comment at
/// the call has the steps that lift it.
pub fn title_memory_remapping(at: usize, len: usize) -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::amdgen::remap_sync_active()
        && let Some(host) = crate::host::host()
    {
        host.wait_copies_idle();
    }
    install_gap();
    CHANGED[0].fetch_min(at, Relaxed);
    CHANGED[1].fetch_max(at.saturating_add(len), Relaxed);
    CHANGING.set(CHANGING.get() + 1);
    let started = std::time::Instant::now();
    ACTIVE_CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let held = {
        let end = at.saturating_add(len);
        let mut s = spans();
        s.next += 1;
        let id = s.next;
        s.changes.push((id, at, end, false));
        let mut waited = false;
        while s.reads.iter().any(|r| meet(r.1, r.2, at, end))
            || s.changes.iter().any(|c| c.3 && meet(c.1, c.2, at, end))
            || any_slot_meets(at, end)
        {
            if !waited {
                CHANGES_WAITING.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                waited = true;
            }
            // Re-check under the lock after incrementing `CHANGES_WAITING` so a
            // concurrent slot drop cannot miss our notification.
            if !s.reads.iter().any(|r| meet(r.1, r.2, at, end))
                && !s.changes.iter().any(|c| c.3 && meet(c.1, c.2, at, end))
                && !any_slot_meets(at, end)
            {
                break;
            }
            s = spans_wait(s, crate::stall::Doing::ChangeWait, at);
        }
        if waited {
            CHANGES_WAITING.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
        if let Some(c) = s.changes.iter_mut().find(|c| c.0 == id) {
            c.3 = true;
        }
        Span(id, true)
    };
    REMAPS[0].fetch_add(1, Relaxed);
    REMAPS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Remapping {
        _held: held,
        since: std::time::Instant::now(),
    }
}

enum ReadingInner {
    Slot(u8),
    Span(#[allow(dead_code)] Span),
}

impl Drop for ReadingInner {
    fn drop(&mut self) {
        if let Self::Slot(idx) = *self {
            release_read_slot(idx);
        }
    }
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] ReadingInner);

/// For reading title memory `[at, at + len)` in place: until what it
/// returns is dropped, the runtime changes no mapping of those bytes, so
/// memory found mapped stays mapped. Not to be taken twice by one thread,
/// nor held across anything that maps title memory.
pub fn title_memory_reading(at: usize, len: usize) -> Reading {
    let end = at.saturating_add(len);
    if let Some(idx) = try_acquire_read_slot(at, end) {
        return Reading(ReadingInner::Slot(idx));
    }
    let mut s = spans();
    while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        s = spans_wait(s, crate::stall::Doing::ReadingWait, at);
    }
    Reading(ReadingInner::Span(s.read(at, end)))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping of those bytes (or waits to), for a caller
/// that has another way to read and would rather not wait.
pub fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    let end = at.saturating_add(len);
    if let Some(idx) = try_acquire_read_slot(at, end) {
        return Some(Reading(ReadingInner::Slot(idx)));
    }
    let mut s = spans();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        return None;
    }
    Some(Reading(ReadingInner::Span(s.read(at, end))))
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
/// Prunes unmapped/remapped page entries from `JOURNALS` and `SUB_JOURNALS`
/// so long play sessions do not leak unbounded journal memory across VA reuse.
fn prune_journals(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first = at >> 16;
    let last = at.saturating_add(len).saturating_add(0xffff) >> 16;
    if first >= last {
        return;
    }
    let s0 = first >> JOURNAL_PAGE_STRIPE_SHIFT;
    let s1 = (last - 1) >> JOURNAL_PAGE_STRIPE_SHIFT;
    let track_sub = dirty4k();
    for stripe in s0..=s1 {
        let shard = stripe & (JOURNAL_SHARDS - 1);
        let lo = first.max(stripe << JOURNAL_PAGE_STRIPE_SHIFT);
        let hi = last.min((stripe + 1) << JOURNAL_PAGE_STRIPE_SHIFT);
        journal_shard_write(shard).clear_range(lo, hi);
        if track_sub {
            let mut sub = SUB_JOURNALS[shard].write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<usize> = sub.range(lo..hi).map(|(&p, _)| p).collect();
            for p in keys {
                sub.remove(&p);
            }
        }
    }
}

pub fn title_memory_remapped(at: usize, len: usize) {
    crate::finals::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    let _counted = crate::vmcalls::remapped(len);
    unguarded(at, len);
    prune_journals(at, len);
}

/// The runtime takes the view over title memory `[at, at + len)` away and
/// maps the same pages again at the same addresses, as a part of another
/// view (Windows cannot cut a mapped view or make one longer: to change a
/// page beside these the runtime takes their view away whole). What the
/// bytes show does not change, for the title or for the card: no placed
/// texture arrives or goes. Only the protection is the new view's, read-write: the
/// guards there are given up, and the views the runtime told us of are
/// forgotten until it tells them again. Called before the view goes.
pub fn title_memory_view_again(at: usize, len: usize) {
    unguarded(at, len);
}

/// The view over title memory `[at, at + len)` has just been taken away and
/// replaced by a placeholder. A refresh racing between the pre-unmap notice and
/// `UnmapViewOfFile2` can have re-guarded it; forgetting guards again here
/// ensures a newly mapped read-write view never inherits a stale guard record.
/// Do not call after the next view is mapped.
pub fn title_memory_unmapped(at: usize, len: usize) {
    forget_guards(at, len, Shown::Nothing);
}

/// [`title_memory_remapped`] for new contents that are already mapped, before
/// `title_memory_view` announces them. Any block guarded by a racing refresh
/// gets `PAGE_READWRITE` restored under lock before its guard note is cleared
/// so the title never faults on a read-only block with no note.
pub fn title_memory_mapped(at: usize, len: usize) {
    crate::finals::remapped(at, len);
    #[cfg(feature = "diagnostics")]
    let _counted = crate::vmcalls::remapped(len);
    forget_guards(at, len, Shown::NewView);
    prune_journals(at, len);
}

/// The OS refused to unmap `[at, at + len)` after its guards were dropped:
/// restore `PAGE_READWRITE` under the guards lock before clearing metadata so
/// the surviving view cannot remain read-only without a guard record.
pub fn title_memory_view_stays(at: usize, len: usize) {
    forget_guards(at, len, Shown::OldView);
}

/// Guards `[at, at + len)` as a refresh would, returning written pages.
#[doc(hidden)]
pub fn title_memory_refreshed(at: usize, len: usize) -> Option<Vec<usize>> {
    guard(at, at.saturating_add(len)).map(|(pages, _note)| pages)
}

/// [`title_memory_remapped`] and [`title_memory_view_again`]: the views
/// told of `[at, at + len)` are forgotten and its guards given up.
fn unguarded(at: usize, len: usize) {
    forget_guards(at, len, Shown::Nothing);
}

/// What a range shows when its guards are forgotten, determining whether page
/// protections must be restored to `PAGE_READWRITE` before clearing metadata.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shown {
    /// Nothing, or a view about to go: protections go with it.
    Nothing,
    /// A view mapped read-write, possibly guarded by a racing refresh.
    NewView,
    /// The old view stayed mapped after a failed unmap; restore write access.
    OldView,
}

/// Gives up the guards of `[at, at + len)` under `BLOCK_LOCKS -> GUARDS`.
fn forget_guards(at: usize, len: usize, shown: Shown) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
    let range = first..last;
    let _stripes = lock_block_stripes(at, end);
    let mut g = guards_mut();
    // Restore write access BEFORE dropping guard notes, under `BLOCK_LOCKS -> GUARDS`,
    // so no block can be left read-only without a guard record.
    match shown {
        Shown::Nothing => {
            crate::titleviews::views_gone(at, len);
        }
        Shown::NewView => {
            if first + 1 == last {
                if g.protected.contains(&first) {
                    let _ = set_block(first, PAGE_READWRITE);
                }
            } else if !g.protected.is_empty() {
                let blocks: Vec<usize> = g.protected.range(range.clone()).collect();
                for block in blocks {
                    let _ = set_block(block, PAGE_READWRITE);
                }
            }
            crate::titleviews::views_gone(at, len);
        }
        Shown::OldView => {
            let mut old = 0u32;
            // SAFETY: surviving view of title memory whose unmap failed; only protection changes.
            unsafe {
                VirtualProtect(
                    (first * BLOCK) as *const _,
                    (last - first) * BLOCK,
                    PAGE_READWRITE,
                    &mut old,
                );
            }
        }
    }
    PUBLISHED.clear_range(first, last);
    bump_region_epochs(at, end);
    g.uncover(first, last);
    g.remap_epoch = g.remap_epoch.wrapping_add(1);
    VIEW_EPOCH.fetch_add(1, Ordering::Release);
    // Other bytes now, with their own protection.
    #[cfg(feature = "diagnostics")]
    if crate::writers::observing() {
        OBSERVED.lock().unwrap_or_else(|e| e.into_inner()).retain(|block, _| !range.contains(block));
    }
    // Single-block fast path (common for `XMemMapPhysicalPagesScatter`
    // single-page remaps): zero `Vec` allocations under `GUARDS`.
    if first + 1 == last {
        g.absent.remove(&first);
        g.views.remove(&first);
        if !g.hot.is_empty() {
            g.hot.remove(&first);
        }
        if !g.guarded_at.is_empty() {
            g.guarded_at.remove(&first);
        }
        if g.protected.remove(&first) {
            g.clean.remove(&first);
            let _opened = release_aliases(&mut g, first);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
        if !g.alias.is_empty()
            && let Some(shown) = g.alias.remove(&first)
        {
            for block in shown {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&first);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
        return;
    }
    if !g.absent.is_empty() {
        g.absent.remove_range(first, last);
    }
    if !g.views.is_empty() {
        let views: Vec<usize> = g.views.range(range.clone()).copied().collect();
        for block in views {
            g.views.remove(&block);
        }
    }
    if !g.hot.is_empty() || !g.guarded_at.is_empty() {
        let gone: Vec<usize> = g.hot.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.hot.remove(&block);
        }
        let gone: Vec<usize> = g.guarded_at.range(range.clone()).map(|(&b, _)| b).collect();
        for block in gone {
            g.guarded_at.remove(&block);
        }
    }
    if !g.protected.is_empty() {
        let blocks: Vec<usize> = g.protected.range(range.clone()).collect();
        g.protected.remove_range(first, last);
        g.clean.remove_range(first, last);
        for block in blocks {
            // Its aliases elsewhere still show the old pages, read-only by us.
            let _opened = release_aliases(&mut g, block);
            #[cfg(feature = "diagnostics")]
            crate::vmcalls::aliases_released(_opened);
        }
    }
    // Aliases mapped anew here are read-write and show other bytes now.
    if !g.alias.is_empty() {
        let aliases: Vec<usize> = g.alias.range(range).map(|(&a, _)| a).collect();
        for a in aliases {
            for block in g.alias.remove(&a).unwrap_or_default() {
                if let Some(set) = g.alias_of.get_mut(&block) {
                    set.remove(&a);
                    if set.is_empty() {
                        g.alias_of.remove(&block);
                    }
                }
            }
        }
    }
}

/// Whether [`install`] has registered the write-fault vectored handler.
static HANDLER_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Opens a single unaliased guarded `block`, releasing `GUARDS` before calling
/// `VirtualProtect` while caller holds `BLOCK_LOCKS[stripe_idx]`.
fn open_unaliased_block(
    mut g: GuardsMut,
    block: usize,
    stripe_idx: usize,
) {
    PUBLISHED.clear(block);
    g.clean.remove(&block);
    g.dirty.insert(block);
    faulted(&mut g, block);
    OFF_LOCK_OPEN[stripe_idx].fetch_add(1, Ordering::SeqCst);
    drop(g);
    let _ = set_block(block, windows_sys::Win32::System::Memory::PAGE_READWRITE);
    bump_region_epochs(block * BLOCK, (block + 1) * BLOCK);
    OFF_LOCK_OPEN[stripe_idx].fetch_sub(1, Ordering::Release);
}

/// Opens a guarded block at `at` (or returns `true` if another thread already
/// made it read-write). Returns `(handled, guard_fault, observed_fault)`.
fn try_open_guarded_inner(at: usize) -> (bool, bool, bool) {
    let block = at / BLOCK;
    let stripe_idx = block_stripe(block);
    // Preserve `BLOCK_LOCKS -> GUARDS` across re-check, VirtualProtect, and writable().
    let _stripe = BLOCK_LOCKS[stripe_idx]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    #[allow(unused_mut)]
    let mut observed_any = false;
    for _ in 0..2 {
        let mut g = guards_mut();
        #[cfg(feature = "diagnostics")]
        {
            observed_any |= unobserve(at, at + 1);
        }
        let is_aliased = g.alias.contains_key(&block) || g.alias_of.contains_key(&block);
        if is_aliased {
            if open(&mut g, at, at + 1) {
                faulted(&mut g, block);
                return (true, true, observed_any);
            }
            drop(g);
            if observed_any {
                return (true, false, true);
            }
            if writable(at) {
                return (true, false, false);
            }
            return (false, false, false);
        }
        if g.protected.remove(&block) {
            open_unaliased_block(g, block, stripe_idx);
            return (true, true, observed_any);
        }
        drop(g);
        if observed_any {
            return (true, false, true);
        }
        if writable(at) {
            return (true, false, false);
        }
    }
    (false, false, false)
}

#[cfg(test)]
pub(crate) fn try_open_guarded(at: usize) -> bool {
    let (handled, guard_fault, _) = try_open_guarded_inner(at);
    #[cfg(feature = "diagnostics")]
    if guard_fault {
        crate::copystat::add(crate::copystat::C::GuardFaults, 1);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = guard_fault;
    handled
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let _noted = crate::stall::doing(crate::stall::Doing::Handler, at as u64);
        VEH_WRITE_TRAPS.fetch_add(1, Ordering::Relaxed);
        let (handled, guard_fault, observed_fault) = try_open_guarded_inner(at);
        #[cfg(feature = "diagnostics")]
        {
            if guard_fault {
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                *FAULTED.lock().unwrap_or_else(|e| e.into_inner()).entry(at / BLOCK).or_insert(0) += 1;
            }
            if guard_fault || observed_fault {
                // SAFETY: the system passes the faulting thread's context.
                crate::writers::fault(unsafe { (*info).ContextRecord }, at);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (guard_fault, observed_fault);
        if handled {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
        HANDLER_INSTALLED.store(true, Ordering::Release);
    });
}

/// Diagnostics, with `crate::writers::observing`: blocks of write-watched
/// memory made read-only after a refresh took them, with the protection
/// they had, only so that the first write to each is a fault whose writer
/// can be named. Nothing a copy holds depends on them.
#[cfg(feature = "diagnostics")]
static OBSERVED: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());

/// A refresh asked about title memory `[start, end)`: with
/// `crate::writers::observing`, its blocks that are not view memory (which
/// has its guards) are made read-only until their next write.
///
/// A write the kernel makes for the title into such a block fails, as into
/// a guarded one; the runtime's own are announced ([`writing`]), and one
/// that races a refresh on another thread can still find the block
/// read-only again.
#[cfg(feature = "diagnostics")]
pub(crate) fn observe(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if !crate::writers::observing() || start >= end {
        return;
    }
    let g = guards_read();
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    for block in start / BLOCK..end.div_ceil(BLOCK) {
        if g.protected.contains(&block) || g.absent.contains(&block) || g.views.contains(&block) || observed.contains_key(&block) {
            continue;
        }
        wait_off_lock_open_range(block, block + 1);
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } == 0 {
            continue;
        }
        if old == PAGE_READWRITE {
            observed.insert(block, old);
        } else {
            // Not plain read-write memory: as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        }
    }
}

/// Gives the blocks of `[start, end)` made read-only by [`observe`] their
/// protection back; whether any was.
#[cfg(feature = "diagnostics")]
fn unobserve(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    if !crate::writers::observing() {
        return false;
    }
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    let blocks: Vec<(usize, u32)> = observed.range(start / BLOCK..end.div_ceil(BLOCK)).map(|(&b, &p)| (b, p)).collect();
    for &(block, protection) in &blocks {
        observed.remove(&block);
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protection, &mut old) };
    }
    !blocks.is_empty()
}

/// Diagnostics: guard faults taken per block since the start.
#[cfg(feature = "diagnostics")]
static FAULTED: Mutex<std::collections::BTreeMap<usize, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// Whether `at` is committed memory that can be read now, or written with
/// `write` (read-only memory is another handler's: a guard's).
fn accessible(at: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE,
        VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    let can = match info.Protect {
        PAGE_READWRITE | PAGE_EXECUTE_READWRITE => true,
        PAGE_READONLY | PAGE_EXECUTE_READ => !write,
        _ => false,
    };
    n != 0 && info.State == MEM_COMMIT && can
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Diagnostics: every call of the kernel's write watch by the page range it
/// asked about, so the calls a report counts are named: each range by the
/// host copies' spans asked in it and the creation each lies in.
#[cfg(feature = "diagnostics")]
pub(crate) mod calls {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::Mutex;

    use super::PAGE;

    /// (site, first page, last page, failed) -> calls since the last report.
    static CALLS: Mutex<Option<HashMap<(u8, usize, usize, bool), u64>>> = Mutex::new(None);

    /// (first page, last page) -> the spans `(start, end)` of the host
    /// copies asked about in that range since the last report (at most
    /// [`SPANS`]), and whether others were left out.
    type Covered = HashMap<(usize, usize), (BTreeSet<(usize, usize)>, bool)>;
    static COVERED: Mutex<Option<Covered>> = Mutex::new(None);

    /// The spans kept per range.
    const SPANS: usize = 4;

    pub(super) fn note(site: u8, first: usize, last: usize, failed: bool) {
        let mut map = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        *map.get_or_insert_with(HashMap::new).entry((site, first, last, failed)).or_insert(0) += 1;
    }

    /// A host copy's span `[start, end)` was asked about in the kernel call
    /// over pages `[first, last)`.
    pub(super) fn covered(first: usize, last: usize, start: usize, end: usize) {
        let mut map = COVERED.lock().unwrap_or_else(|e| e.into_inner());
        let (spans, more) = map.get_or_insert_with(HashMap::new).entry((first, last)).or_default();
        if spans.len() < SPANS || spans.contains(&(start, end)) {
            spans.insert((start, end));
        } else {
            *more = true;
        }
    }

    /// The spans `ranges` of an asking ahead, each under the page range of
    /// `ahead` (the kernel calls that asking made) that holds it.
    pub(super) fn covering(ahead: &[(usize, usize)], ranges: &[(usize, usize)]) {
        for &(start, end) in ranges {
            if start >= end {
                continue;
            }
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if let Some(&(a, b)) = ahead.iter().find(|&&(a, b)| a <= first && last <= b) {
                covered(a, b, start, end);
            }
        }
    }

    /// A span in words: its start and size, and the creation it lies in
    /// (`crate::bufobj::seen`: start, size, flags, what became of it, its
    /// creator), or none.
    fn span_words(start: usize, end: usize) -> String {
        let at = format!("{start:#x}+{:#x}", end - start);
        match crate::bufobj::seen::holding(start) {
            Some(d) if d.start == start && d.len == end - start => format!("{at}, the creation of {}", d.words()),
            Some(d) => format!("{at}, in the creation of {}", d.words()),
            None => format!("{at}, in no creation"),
        }
    }

    /// The ranges asked most since the last report, with where they lie and
    /// the copies asked about in them.
    pub(crate) fn report(frames: f64) {
        let Some(map) = CALLS.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
        let covered = COVERED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let total: u64 = map.values().sum();
        let mut rows: Vec<_> = map.into_iter().collect();
        rows.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        let distinct = rows.len();
        let words: Vec<String> = rows
            .iter()
            .take(16)
            .map(|&((site, first, last, failed), n)| {
                let (start, len) = (first * PAGE, (last - first) * PAGE);
                let copies = match covered.get(&(first, last)) {
                    Some((spans, more)) if !spans.is_empty() => format!(
                        "copies {}{}",
                        spans.iter().map(|&(a, b)| span_words(a, b)).collect::<Vec<_>>().join(" | "),
                        if *more { " | and others" } else { "" },
                    ),
                    _ => "no copy named".to_owned(),
                };
                format!(
                    "{:.2} a frame {start:#x}+{len:#x} {} ({}{}; {copies})",
                    n as f64 / frames,
                    if site == 0 { "in the submission's one asking" } else { "by a refresh alone" },
                    crate::regions::describe(crate::regions::base_of(start)),
                    if failed { ", refused by the kernel" } else { "" },
                )
            })
            .collect();
        tracing::debug!(
            "  write watch calls by the range asked, per frame {:.1} over {distinct} distinct ranges; the most asked: {}",
            total as f64 / frames,
            words.join("; "),
        );
    }
}

#[cfg(test)]
mod watch_tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
    };

    /// Serializes tests that touch `AHEAD` state or install/exercise `MEM_MAPPED` views.
    static WATCH_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct MappedView {
        mapping: windows_sys::Win32::Foundation::HANDLE,
        base: usize,
        len: usize,
    }

    impl MappedView {
        fn new(blocks: usize) -> Self {
            let len = blocks * BLOCK;
            // SAFETY: creates an anonymous page-file-backed section and maps a read-write view.
            unsafe {
                let mapping = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    len as u32,
                    std::ptr::null(),
                );
                assert!(!mapping.is_null(), "CreateFileMappingW failed");
                let view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, len);
                assert!(!view.Value.is_null(), "MapViewOfFile failed");
                Self {
                    mapping,
                    base: view.Value as usize,
                    len,
                }
            }
        }
    }

    impl Drop for MappedView {
        fn drop(&mut self) {
            unguarded(self.base, self.len);
            let first = self.base / PAGE;
            let last = (self.base + self.len).div_ceil(PAGE);
            journal_clear_range(first, last);
            // SAFETY: handle and view came from CreateFileMappingW / MapViewOfFile.
            unsafe {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.base as *mut _,
                });
                CloseHandle(self.mapping);
            }
        }
    }

    #[test]
    fn journal_striping_records_and_reads_across_64mib_boundary() {
        let base_page = 0x20_0000usize;
        let boundary = ((base_page >> JOURNAL_PAGE_STRIPE_SHIFT) + 1) << JOURNAL_PAGE_STRIPE_SHIFT;
        let first = boundary - 2;
        let last = boundary + 3;
        journal_clear_range(first, last);
        let pages = [(first, 0x0001u16), (boundary - 1, 0x0010), (boundary, 0x0100), (last - 1, 0x8000)];
        let read = journal_record_and_read(&pages, 77, first, last, true);
        assert_eq!(
            read,
            vec![(first, 77), (boundary - 1, 77), (boundary, 77), (last - 1, 77)]
        );
        let read2 = journal_read_range(first, last);
        assert_eq!(read2, read);
        journal_clear_range(first, last);
    }

    #[test]
    fn subpages_accumulate_and_conservatively_promote_on_whole_page_write() {
        let first = 0x30_0000usize;
        let last = first + 2;
        journal_clear_range(first, last);
        assert!(dirty4k());

        let _ = journal_record_and_read(&[(first, 0x0002)], 10, first, last, true);
        // Same asking ORs sub-page bits instead of clobbering.
        let _ = journal_record_and_read(&[(first, 0x0040)], 10, first, last, true);
        let subs = subpages(first * PAGE, last * PAGE);
        assert_eq!(subs, vec![(first, 10, 0, 0x0042)]);

        // New asking sets prev_ask = 10 and resets mask to newly reported bits.
        let _ = journal_record_and_read(&[(first, 0x0008)], 11, first, last, true);
        let subs = subpages(first * PAGE, last * PAGE);
        assert_eq!(subs, vec![(first, 11, 10, 0x0008)]);

        // Non-kernel write must conservatively promote mask to u16::MAX (`0xFFFF`).
        journal_record_range(first, last, 12);
        let subs = subpages(first * PAGE, last * PAGE);
        assert_eq!(subs, vec![(first, 12, 11, u16::MAX)]);

        // Non-kernel `kernel_sub = false` record on second page also promotes existing entry to 0xFFFF.
        let _ = journal_record_and_read(&[(first + 1, 0x0001)], 13, first, last, true);
        let _ = journal_record_and_read(&[(first + 1, 0x0004)], 14, first, last, false);
        let subs = subpages(first * PAGE, last * PAGE);
        assert_eq!(
            subs,
            vec![(first, 12, 11, u16::MAX), (first + 1, 14, 13, u16::MAX)]
        );
        journal_clear_range(first, last);
    }

    #[test]
    fn ahead_partition_point_and_clean_ahead_or_journal() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let first = 0x40_0000usize;
        let last = first + 4;
        journal_clear_range(first, last);

        let mut intervals = vec![(first + 2, first + 4), (first, first + 2), (first + 10, first + 12)];
        merge_page_intervals(&mut intervals);
        assert_eq!(intervals, vec![(first, first + 4), (first + 10, first + 12)]);
        assert!(ahead_contains(&intervals, first, first + 4));
        assert!(ahead_contains(&intervals, first + 10, first + 12));
        assert!(!ahead_contains(&intervals, first, first + 5));
        assert!(!ahead_contains(&intervals, first + 4, first + 11));

        let prev = {
            let mut a = AHEAD.write().unwrap_or_else(|e| e.into_inner());
            let old = (
                std::mem::replace(&mut a.ranges, intervals),
                a.asked,
                a.kept,
                AHEAD_ACTIVE.load(Ordering::Acquire),
            );
            a.asked = 50;
            a.kept = false;
            AHEAD_ACTIVE.store(true, Ordering::Release);
            old
        };

        let _ = journal_record_and_read(&[(first + 1, 0x0001)], 40, first, last, true);
        let ep = clean_ahead_or_journal(first * PAGE, last * PAGE, 45, None)
            .expect("no write newer than 45 should hit fast path");
        assert_eq!(
            clean_ahead_or_journal(first * PAGE, last * PAGE, 45, Some(ep)),
            Some(ep)
        );
        // Unrelated page bump leaves [first, last) epoch intact.
        assert!(clean_ahead_or_journal(first * PAGE, last * PAGE, 45, Some(ep)).is_some());
        // Write inside [first, last) newer than 45 invalidates both epoch and clean check.
        let _ = journal_record_and_read(&[(first + 2, 0x0001)], 46, first, last, true);
        assert!(clean_ahead_or_journal(first * PAGE, last * PAGE, 45, Some(ep)).is_none());

        {
            let mut a = AHEAD.write().unwrap_or_else(|e| e.into_inner());
            a.ranges = prev.0;
            a.asked = prev.1;
            a.kept = prev.2;
            AHEAD_ACTIVE.store(prev.3, Ordering::Release);
        }
        journal_clear_range(first, last);
    }

    #[test]
    fn clean_guarded_and_concurrent_veh_unaliased_writes_do_not_race() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        LIGHT_REFRESH_HERE.set(Some(true));
        let view = MappedView::new(3);
        let start = view.base;
        let end = start + view.len;

        // First refresh discovers MEM_MAPPED view, guards all 3 blocks, and publishes them.
        let (ask1, w1) = writes_guarded_marked(start, end, None).expect("MEM_MAPPED view");
        assert_eq!(w1.len(), 3);
        assert!(PUBLISHED.all(start / BLOCK, end / BLOCK));
        let ep = clean_guarded_or_journal(start, end, ask1, None)
            .expect("clean guarded range must satisfy clean_guarded_or_journal");
        assert_eq!(
            clean_guarded_or_journal(start, end, ask1, Some(ep)),
            Some(ep)
        );

        // Hammer concurrent VEH faults across 8 threads hitting the EXACT SAME 64 KiB block (block 0)
        // plus block 2 across multiple rounds. Every fault must succeed cleanly under BLOCK_LOCKS!
        for round in 0..8usize {
            let barrier = Arc::new(Barrier::new(8));
            let mut handles = Vec::with_capacity(8);
            for tid in 0..8usize {
                let b = Arc::clone(&barrier);
                let addr0 = start + (tid * 64);
                let addr2 = start + 2 * BLOCK + (tid * 64);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    // SAFETY: writes into mapped RW/guarded view handled by our installed VEH.
                    unsafe {
                        std::ptr::write_volatile(addr0 as *mut u64, (round as u64) << 16 | tid as u64);
                        std::ptr::write_volatile(addr2 as *mut u64, (round as u64) << 16 | tid as u64);
                    }
                    assert!(writable(addr0));
                    assert!(writable(addr2));
                }));
            }
            for h in handles {
                h.join().expect("VEH thread panicked or faulted unhandled");
            }

            assert!(clean_guarded_or_journal(start, end, ask1, Some(ep)).is_none());
            let (ask_round, w_round) = writes_guarded_marked(start, end, None).expect("view");
            let pages: Vec<usize> = w_round.into_iter().filter(|&(_, a)| a == ask_round).map(|(p, _)| p).collect();
            assert_eq!(pages, vec![start / PAGE, start / PAGE + 2]);
            assert!(PUBLISHED.all(start / BLOCK, end / BLOCK));
        }

        // Also test simultaneous direct `try_open_guarded` calls on the same block.
        let fault_addr = start + BLOCK + 128;
        unsafe {
            // Trigger block 1 back to PAGE_READWRITE, then ensure clean & re-protected first:
            std::ptr::write_volatile(fault_addr as *mut u8, 1);
        }
        let _ = writes_guarded_marked(start, end, None).expect("view");
        let barrier = Arc::new(Barrier::new(6));
        let mut handles = Vec::with_capacity(6);
        for _ in 0..6 {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                assert!(try_open_guarded(fault_addr));
                assert!(writable(fault_addr));
            }));
        }
        for h in handles {
            h.join().expect("concurrent try_open_guarded failed");
        }

        LIGHT_REFRESH_HERE.set(None);
    }

    #[test]
    fn arm_stripes_off_lock_does_not_undo_already_protected_or_aliased_block() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        LIGHT_REFRESH_HERE.set(Some(true));
        let view = MappedView::new(2);
        let b0 = view.base / BLOCK;
        let b1 = b0 + 1;
        let p0 = view.base / PAGE;

        let _ = writes_guarded_marked(view.base, view.base + view.len, None).expect("MEM_MAPPED view");
        assert!(!writable(view.base) && accessible(view.base, false));
        assert!(!writable(b1 * BLOCK) && accessible(b1 * BLOCK, false));

        let (epoch, snap_view) = {
            let g = guards_read();
            assert!(g.protected.contains(&b0) && g.clean.contains(&b0));
            (g.remap_epoch, VIEW_EPOCH.load(Ordering::Acquire))
        };

        // Simulate a concurrent/duplicate arm_stripes_off_lock on already-protected block b0:
        // must enter the `else` branch without pushing b0 to `to_undo` or reverting to PAGE_READWRITE.
        let mut written = Vec::new();
        arm_stripes_off_lock(&[(b0, b0 + 1)], epoch, snap_view, &mut written);
        assert_eq!(written, vec![p0]);
        assert!(!writable(view.base) && accessible(view.base, false));
        assert!(PUBLISHED.all(b0, b0 + 1));
        {
            let g = guards_read();
            assert!(g.protected.contains(&b0));
            assert!(g.clean.contains(&b0));
        }

        // Also verify an aliased block in `g.alias` is never reverted to PAGE_READWRITE.
        {
            let mut g = guards_mut();
            g.protected.remove(&b1);
            g.clean.remove(&b1);
            g.dirty.remove(&b1);
            g.alias.entry(b1).or_default().insert(b0);
            g.alias_of.entry(b0).or_default().insert(b1);
        }
        written.clear();
        arm_stripes_off_lock(&[(b1, b1 + 1)], epoch, snap_view, &mut written);
        assert_eq!(written, vec![b1 * BLOCK / PAGE]);
        assert!(!writable(b1 * BLOCK) && accessible(b1 * BLOCK, false));
        {
            let mut g = guards_mut();
            g.alias.remove(&b1);
            if let Some(set) = g.alias_of.get_mut(&b0) {
                set.remove(&b1);
                if set.is_empty() {
                    g.alias_of.remove(&b0);
                }
            }
            g.protected.insert(b1);
            g.clean.insert(b1);
        }

        // Verify stale epoch on an unguarded, unaliased block DOES restore PAGE_READWRITE.
        assert!(try_open_guarded(view.base));
        assert!(writable(view.base));
        written.clear();
        arm_stripes_off_lock(&[(b0, b0 + 1)], epoch.wrapping_sub(1), snap_view, &mut written);
        assert!(writable(view.base));

        // Concurrent arm_stripes_off_lock race across multiple threads must leave protected blocks read-only.
        for _ in 0..8 {
            assert!(try_open_guarded(view.base) || writable(view.base));
            {
                let mut g = guards_mut();
                g.protected.remove(&b0);
                g.clean.remove(&b0);
                g.dirty.insert(b0);
            }
            let (ep, sv) = (guards_read().remap_epoch, VIEW_EPOCH.load(Ordering::Acquire));
            let barrier = Arc::new(Barrier::new(4));
            let mut handles = Vec::with_capacity(4);
            for _ in 0..4 {
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    let mut w = Vec::new();
                    arm_stripes_off_lock(&[(b0, b0 + 1)], ep, sv, &mut w);
                }));
            }
            for h in handles {
                h.join().expect("concurrent arm_stripes_off_lock thread panicked");
            }
            assert!(!writable(view.base) && accessible(view.base, false));
            let g = guards_read();
            assert!(g.protected.contains(&b0) && g.clean.contains(&b0));
        }

        LIGHT_REFRESH_HERE.set(None);
    }

    #[test]
    fn writes_guarded_marked_waits_for_pending_journal_notes() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        LIGHT_REFRESH_HERE.set(Some(false));
        let view = MappedView::new(2);
        let b0 = view.base / BLOCK;
        let b1 = b0 + 1;
        let p0 = view.base / PAGE;
        let p1 = p0 + 1;
        let end = view.base + view.len;

        // Establish initial guarded clean state on [b0, b1+1).
        let _ = writes_guarded_marked(view.base, end, None).expect("MEM_MAPPED view");

        // Case 1: guarded.is_empty() branch must wait for overlapping PendingNote before reading JOURNALS.
        let note = PendingNote::acquire_for_pages(&[p0]).expect("pending note");
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started_t = Arc::clone(&started);
        let done_t = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            LIGHT_REFRESH_HERE.set(Some(false));
            started_t.store(true, Ordering::Release);
            let res = writes_guarded_marked(view.base, view.base + BLOCK, None).expect("view");
            done_t.store(true, Ordering::Release);
            LIGHT_REFRESH_HERE.set(None);
            res
        });

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !done.load(Ordering::Acquire),
            "writes_guarded_marked returned stale JOURNALS while PendingNote was active"
        );

        let write_ask1 = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = journal_record_and_read_marked(&[(p0, u16::MAX)], write_ask1, 0, 0, false, None);
        drop(note);

        let (ask_after1, out1) = handle.join().expect("worker panicked");
        assert!(done.load(Ordering::Acquire));
        assert!(ask_after1 > write_ask1);
        assert!(out1.contains(&(p0, write_ask1)));

        // Case 2: non-empty guarded branch drops its own PendingNote before waiting for peer PendingNote
        // (no self-deadlock) and reads both its own and the peer's journal entries.
        assert!(try_open_guarded(b1 * BLOCK));
        let note2 = PendingNote::acquire_for_pages(&[p0]).expect("pending note 2");
        let started2 = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done2 = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started2_t = Arc::clone(&started2);
        let done2_t = Arc::clone(&done2);
        let handle2 = std::thread::spawn(move || {
            LIGHT_REFRESH_HERE.set(Some(false));
            started2_t.store(true, Ordering::Release);
            let res = writes_guarded_marked(view.base, end, None).expect("view");
            done2_t.store(true, Ordering::Release);
            LIGHT_REFRESH_HERE.set(None);
            res
        });

        while !started2.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !done2.load(Ordering::Acquire),
            "non-empty guarded branch returned before overlapping PendingNote drained"
        );

        let write_ask2 = ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = journal_record_and_read_marked(&[(p0, u16::MAX)], write_ask2, 0, 0, false, None);
        drop(note2);

        let (ask_after2, out2) = handle2.join().expect("worker 2 panicked");
        assert!(done2.load(Ordering::Acquire));
        assert!(out2.contains(&(p0, write_ask2)));
        assert!(out2.contains(&(p1, ask_after2)));

        LIGHT_REFRESH_HERE.set(None);
    }

    #[test]
    fn wait_off_lock_open_range_drains_active_stripes() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let block = 100usize;
        let stripe = block_stripe(block);
        let other_block = block + STRIPE_BLOCKS;

        // Unrelated stripe returns immediately even while `stripe` is active.
        OFF_LOCK_OPEN[stripe].fetch_add(1, Ordering::SeqCst);
        wait_off_lock_open_range(other_block, other_block + 1);

        // Overlapping wait_off_lock_open_range blocks until OFF_LOCK_OPEN[stripe] drains to 0.
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let drained = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started_t = Arc::clone(&started);
        let drained_t = Arc::clone(&drained);
        let h1 = std::thread::spawn(move || {
            started_t.store(true, Ordering::Release);
            wait_off_lock_open_range(block, block + 1);
            drained_t.store(true, Ordering::Release);
        });
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!drained.load(Ordering::Acquire));
        OFF_LOCK_OPEN[stripe].fetch_sub(1, Ordering::Release);
        h1.join().expect("drain thread panicked");
        assert!(drained.load(Ordering::Acquire));

        // Wide range (>= BLOCK_STRIPES stripes) drains all slots including the last stripe.
        let wide_stripe = BLOCK_STRIPES - 1;
        OFF_LOCK_OPEN[wide_stripe].fetch_add(1, Ordering::SeqCst);
        let drained_wide = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let drained_wide_t = Arc::clone(&drained_wide);
        let h_wide = std::thread::spawn(move || {
            wait_off_lock_open_range(0, BLOCK_STRIPES * STRIPE_BLOCKS + 1);
            drained_wide_t.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!drained_wide.load(Ordering::Acquire));
        OFF_LOCK_OPEN[wide_stripe].fetch_sub(1, Ordering::Release);
        h_wide.join().expect("wide drain thread panicked");
        assert!(drained_wide.load(Ordering::Acquire));

        // End-to-end: protect() must wait for active OFF_LOCK_OPEN before VirtualProtect(PAGE_READONLY).
        let view = MappedView::new(1);
        let vb = view.base / BLOCK;
        let vs = block_stripe(vb);
        OFF_LOCK_OPEN[vs].fetch_add(1, Ordering::SeqCst);
        let p_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let p_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let p_started_t = Arc::clone(&p_started);
        let p_done_t = Arc::clone(&p_done);
        let h_prot = std::thread::spawn(move || {
            p_started_t.store(true, Ordering::Release);
            let mut g = guards_mut();
            protect(&mut g, vb, vb + 1);
            p_done_t.store(true, Ordering::Release);
        });
        while !p_started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !p_done.load(Ordering::Acquire),
            "protect() did not drain OFF_LOCK_OPEN before protecting"
        );
        let _ = set_block(vb, PAGE_READWRITE);
        OFF_LOCK_OPEN[vs].fetch_sub(1, Ordering::Release);
        h_prot.join().expect("protect thread panicked");
        assert!(p_done.load(Ordering::Acquire));
        assert!(!writable(view.base) && accessible(view.base, false));
    }

    #[test]
    fn only_committed_memory_that_is_no_view_is_other_memory() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE};
        assert_eq!(piece_of(MEM_COMMIT, MEM_MAPPED), Piece::View);
        assert_eq!(piece_of(MEM_COMMIT, MEM_PRIVATE), Piece::Other);
        assert_eq!(piece_of(MEM_RESERVE, MEM_MAPPED), Piece::Hole);
        assert_eq!(piece_of(MEM_RESERVE, MEM_PRIVATE), Piece::Hole);
        assert_eq!(piece_of(MEM_FREE, 0), Piece::Hole);
    }

    #[test]
    fn a_block_with_a_page_of_other_memory_in_it_is_other_memory() {
        let b = BLOCK;
        let regions = [(10 * b, 12 * b, Piece::View), (12 * b, 14 * b, Piece::Other), (14 * b, 16 * b, Piece::View)];
        assert_eq!(block_runs(10, 16, &regions), [(10, 12, Piece::View), (12, 14, Piece::Other), (14, 16, Piece::View)]);
        let regions = [(10 * b, 11 * b + 4096, Piece::View), (11 * b + 4096, 13 * b, Piece::Other)];
        assert_eq!(block_runs(10, 13, &regions), [(10, 11, Piece::View), (11, 13, Piece::Other)]);
        let regions = [(10 * b, 10 * b + 4096, Piece::Hole), (10 * b + 4096, 11 * b, Piece::View)];
        assert_eq!(block_runs(10, 12, &regions), [(10, 11, Piece::View), (11, 12, Piece::Hole)]);
        assert_eq!(block_runs(10, 12, &[(0, 100 * b, Piece::View)]), [(10, 12, Piece::View)]);
        assert_eq!(block_runs(10, 10, &[]), []);
    }

    #[test]
    fn a_run_from_a_view_into_other_memory_guards_the_view_alone() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        let half = 4 * BLOCK;
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: memory of this test's own, given back below.
        unsafe {
            let mapping =
                CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, half as u32, std::ptr::null());
            assert!(!mapping.is_null());
            let mut placed = None;
            for _ in 0..64 {
                let base = VirtualAlloc(std::ptr::null(), 2 * half, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(base, 0);
                VirtualFree(base as *mut _, 0, MEM_RELEASE);
                let view = MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, half, base as *const _);
                if view.Value.is_null() {
                    continue;
                }
                let other = VirtualAlloc((base + half) as *const _, half, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                if other.is_null() {
                    UnmapViewOfFile(view);
                    continue;
                }
                placed = Some(base);
                break;
            }
            let base = placed.expect("a view with an allocation right behind it");
            let first = base / BLOCK;
            assert_eq!(pieces(first, first + 8), [(first, first + 4, Piece::View), (first + 4, first + 8, Piece::Other)]);

            let mut g = Guards {
                protected: PageBits::new(),
                clean: PageBits::new(),
                absent: PageBits::new(),
                covered: BTreeMap::new(),
                dirty: PageBits::new(),
                remap_epoch: 0,
                alias: BTreeMap::new(),
                alias_of: BTreeMap::new(),
                views: BTreeSet::new(),
                guarded_at: BTreeMap::new(),
                hot: BTreeMap::new(),
            };
            protect_views(&mut g, first, first + 8);
            assert_eq!(g.protected.iter().collect::<Vec<_>>(), (first..first + 4).collect::<Vec<_>>());
            assert_eq!(g.clean, g.protected);
            assert!(g.absent.is_empty());
            assert_eq!(protection(base), PAGE_READONLY);
            assert_eq!(protection(base + half), PAGE_READWRITE);
            ((base + half) as *mut u8).write_volatile(1);

            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ });
            VirtualFree((base + half) as *mut _, 0, MEM_RELEASE);
            CloseHandle(mapping);
        }
    }

    #[test]
    fn page_bits_matches_btreeset_across_edges() {
        let mut pb = PageBits::new();
        let mut ref_set = BTreeSet::new();
        let spans = [
            (0usize, 5usize),
            (63, 130),
            (PAGE_LEAF_PAGES - 3, PAGE_LEAF_PAGES + 70),
            (PAGE_LEAF_PAGES * PAGE_MID_FANOUT - 2, PAGE_LEAF_PAGES * PAGE_MID_FANOUT + 3),
            (0x1_0000_0000 >> 16, (0x1_0000_0000 >> 16) + 257),
        ];
        for (a, b) in spans {
            pb.insert_range(a, b);
            ref_set.extend(a..b);
            assert!(pb.all_in(a, b));
            assert!(pb.any_in(a, b));
            assert!(!pb.all_in(a, b + 1));
        }
        assert_eq!(pb.iter().collect::<Vec<_>>(), ref_set.iter().copied().collect::<Vec<_>>());
        // Single-bit remove (VEH path) + range remove (unmap leaf reclaim).
        assert!(pb.remove(&64));
        ref_set.remove(&64);
        assert!(!pb.contains(&64));
        assert!(!pb.all_in(63, 130));
        pb.remove_range(PAGE_LEAF_PAGES - 1, PAGE_LEAF_PAGES + 65);
        for b in (PAGE_LEAF_PAGES - 1)..(PAGE_LEAF_PAGES + 65) {
            ref_set.remove(&b);
        }
        assert_eq!(pb.iter().collect::<Vec<_>>(), ref_set.iter().copied().collect::<Vec<_>>());
        assert_eq!(
            pb.range(60..135).collect::<Vec<_>>(),
            ref_set.range(60..135).copied().collect::<Vec<_>>()
        );
        // Clear everything and verify empty.
        for (a, b) in spans {
            pb.remove_range(a, b);
        }
        assert!(pb.is_empty());
        assert!(pb.iter().next().is_none());
    }

    #[test]
    fn our_write_notifies_after_guards_release_on_return_and_unwind() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        struct HookReset;
        impl Drop for HookReset {
            fn drop(&mut self) {
                *WRITE_TOLD_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, usize, bool)>::new()));
        let events_hook = std::sync::Arc::clone(&events);
        *WRITE_TOLD_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(move |at, len| {
            // Re-acquiring `guards_mut()` inside `write_told` proves `GUARDS` and
            // stripes were already released before notifications run.
            let _g = guards_mut();
            events_hook.lock().unwrap_or_else(|e| e.into_inner()).push((at, len, true));
        }));
        let _reset = HookReset;

        let mut buf = [0x11u8; 64];
        let at = buf.as_ptr() as usize;
        let ret = our_write(at, buf.len(), || {
            assert!(events.lock().unwrap().is_empty(), "must not notify mid-write");
            buf.fill(0xAA);
            42u32
        });
        assert_eq!(ret, 42);
        assert_eq!(*events.lock().unwrap(), vec![(at, 64, true)]);

        events.lock().unwrap().clear();
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            our_write(at, buf.len(), || {
                buf[..32].fill(0xBB);
                panic!("partial write unwind");
            });
        }));
        assert!(panic_res.is_err());
        assert_eq!(&buf[..32], &[0xBB; 32]);
        assert_eq!(&buf[32..], &[0xAA; 32]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![(at, 64, true)],
            "partial write unwind must still notify consumers once with zero locks held"
        );
    }

    #[test]
    fn lockfree_read_slots_block_overlapping_remap_and_allow_disjoint() {
        let region_start = 0x5000_0000usize;
        let r = title_memory_reading(region_start, 0x1000);
        assert!(matches!(r.0, ReadingInner::Slot(_)), "expected lock-free slot fast path");
        assert!(title_memory_reading_now(region_start + 0x2000, 0x1000).is_some());

        // Spawn a writer remapping an overlapping range: it must block until `r` drops.
        let entered = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (entered_w, done_w) = (entered.clone(), done.clone());
        let h = std::thread::spawn(move || {
            entered_w.store(true, std::sync::atomic::Ordering::Release);
            let _remap = title_memory_remapping(region_start + 0x800, 0x1000);
            done_w.store(true, std::sync::atomic::Ordering::Release);
        });
        while !entered.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert!(!done.load(std::sync::atomic::Ordering::Acquire), "remap must wait for active read slot");
        drop(r);
        h.join().unwrap();
        assert!(done.load(std::sync::atomic::Ordering::Acquire));
    }

    struct ContractGuard {
        start: usize,
        end: usize,
    }

    impl Drop for ContractGuard {
        fn drop(&mut self) {
            contract_unregister(self.start, self.end, false);
            journal_clear_range(self.start / PAGE, self.end.div_ceil(PAGE));
        }
    }

    struct WriteWatchAlloc {
        base: usize,
        len: usize,
    }

    impl WriteWatchAlloc {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            const MEM_WRITE_WATCH: u32 = 0x0020_0000;
            let len = pages * PAGE;
            // SAFETY: allocates a private write-watched buffer owned by this test.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null(), "VirtualAlloc(MEM_WRITE_WATCH) failed");
            Self { base: ptr as usize, len }
        }
    }

    impl Drop for WriteWatchAlloc {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: releases the allocation from `WriteWatchAlloc::new`.
            unsafe {
                VirtualFree(self.base as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    #[test]
    fn engine_contract_skips_write_watch_syscalls_and_veh_traps() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = WriteWatchAlloc::new(4);
        let (start, end) = (alloc.base, alloc.base + alloc.len);
        let _cg = ContractGuard { start, end };
        WATCH_RETIRE_HERE.set(Some(true));
        WATCH_VERIFY_HERE.set(Some(false));

        contract_register(start, end, false);
        let (ws0, vt0, cs0, vm0) = stage0_counters();
        let (ask1, dirty1) = writes_marked(start, end, true, None).expect("contract query");
        assert!(dirty1.is_empty());
        let (ws1, vt1, cs1, vm1) = stage0_counters();
        assert_eq!(ws1, ws0, "contract path must issue 0 GetWriteWatch syscalls");
        assert_eq!(vt1, vt0, "contract path must trigger 0 VEH write traps");
        assert_eq!(cs1, cs0 + 1, "watch_contract_skips must increment");
        assert_eq!(vm1, vm0);

        // Lock open/close on page 1 announces exact dirty span without syscalls.
        let p1_start = start + PAGE;
        let p1_end = p1_start + PAGE;
        contract_lock_open(p1_start, p1_end);
        // SAFETY: writable allocation owned by this test.
        unsafe { (p1_start as *mut u8).write_volatile(0x5A) };
        contract_lock_close(p1_start, p1_end, p1_start, p1_end);

        let (ask2, dirty2) = writes_marked(start, end, true, None).expect("contract query after lock");
        assert!(ask2 > ask1);
        assert_eq!(dirty2.len(), 1);
        assert_eq!(dirty2[0].0, p1_start / PAGE);
        assert!(dirty2[0].1 > ask1);

        // Open lock serves locked pages dirty immediately.
        contract_lock_open(start, start + PAGE);
        let (_ask3, dirty3, fresh3) = writes_fresh(start, end).expect("fresh under open lock");
        assert!(!fresh3);
        assert!(dirty3.iter().any(|&(p, _)| p == start / PAGE));
        contract_lock_close(start, start + PAGE, start, start + PAGE);

        // Guarded view query over contract range skips guard()/VEH too.
        let (_ask4, _dirty4) = writes_guarded_marked(start, end, None).expect("guarded contract query");
        let (ws2, vt2, cs2, _) = stage0_counters();
        assert_eq!(ws2, ws0);
        assert_eq!(vt2, vt0);
        assert!(cs2 >= cs0 + 4);

        // `LARP_WATCH_RETIRE=0` kill-switch falls back to GetWriteWatch.
        WATCH_RETIRE_HERE.set(Some(false));
        let _ = writes_marked(start, end, false, None).expect("kill-switch fallback");
        let (ws3, _, cs3, _) = stage0_counters();
        assert!(ws3 > ws2, "kill-switch must invoke GetWriteWatch");
        assert_eq!(cs3, cs2);

        WATCH_RETIRE_HERE.set(None);
        WATCH_VERIFY_HERE.set(None);
    }

    #[test]
    fn unknown_range_falls_back_to_getwritewatch() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = WriteWatchAlloc::new(2);
        let (start, end) = (alloc.base, alloc.base + alloc.len);
        WATCH_RETIRE_HERE.set(Some(true));
        WATCH_VERIFY_HERE.set(Some(false));

        // Partial overlap must NOT claim contract coverage (fail-safe fallback).
        contract_register(start, start + PAGE, false);
        let _cg = ContractGuard { start, end: start + PAGE };
        let (ws0, _, cs0, _) = stage0_counters();
        // SAFETY: writable allocation owned by this test.
        unsafe { ((start + PAGE) as *mut u8).write_volatile(0x33) };
        let (_, dirty) = writes_marked(start, end, false, None).expect("partial fallback");
        let (ws1, _, cs1, _) = stage0_counters();
        assert!(ws1 > ws0, "unregistered/partial range must fall back to GetWriteWatch");
        assert_eq!(cs1, cs0);
        assert!(dirty.iter().any(|&(p, _)| p == (start + PAGE) / PAGE));

        journal_clear_range(start / PAGE, end.div_ceil(PAGE));
        WATCH_RETIRE_HERE.set(None);
        WATCH_VERIFY_HERE.set(None);
    }

    #[test]
    fn watch_verify_exposes_unannounced_dirty_page_in_askwhy() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = WriteWatchAlloc::new(2);
        let (start, end) = (alloc.base, alloc.base + alloc.len);
        let _cg = ContractGuard { start, end };
        WATCH_RETIRE_HERE.set(Some(true));
        WATCH_VERIFY_HERE.set(Some(true));
        contract_register(start, end, false);

        // Announced write on page 0 -> 0 mismatches.
        let (_, _, _, vm0) = stage0_counters();
        let (aw0, _) = crate::askwhy::fn2_mem4_totals();
        contract_lock_open(start, start + PAGE);
        // SAFETY: writable allocation owned by this test.
        unsafe { (start as *mut u8).write_volatile(0x11) };
        contract_lock_close(start, start + PAGE, start, start + PAGE);
        let _ = writes_marked(start, end, false, None).expect("verify announced");
        let (_, _, _, vm1) = stage0_counters();
        assert_eq!(vm1, vm0, "announced lock/close must not trigger mismatch");

        // Unannounced write on page 1 -> caught and forwarded to `askwhy`.
        let unannounced = start + PAGE;
        // SAFETY: writable allocation owned by this test.
        unsafe { (unannounced as *mut u8).write_volatile(0x77) };
        let _ = writes_marked(start, end, false, None).expect("verify unannounced");
        let (ws2, _, _, vm2) = stage0_counters();
        let (aw1, _) = crate::askwhy::fn2_mem4_totals();
        assert!(ws2 > 0, "LARP_WATCH_VERIFY=1 must run GetWriteWatch");
        assert!(vm2 > vm1, "unannounced write must increment watch_verify_mismatches");
        assert!(aw1 > aw0, "askwhy must record mismatch");
        assert!(
            crate::askwhy::watch_mismatch_hits_for_page(unannounced) > 0,
            "askwhy must capture exact offending page"
        );

        WATCH_RETIRE_HERE.set(None);
        WATCH_VERIFY_HERE.set(None);
    }

    #[test]
    fn veh_write_traps_counter_increments_on_guarded_view_write() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let view = MappedView::new(1);
        let _ = guard_view(view.base, view.base + view.len);
        let (_, vt0, _, _) = stage0_counters();
        // SAFETY: writing to a guarded anonymous view fires `on_write` VEH and restores RW.
        unsafe { (view.base as *mut u8).write_volatile(0x42) };
        let (_, vt1, _, _) = stage0_counters();
        assert!(vt1 > vt0, "on_write VEH must increment veh_write_traps");
    }

    #[test]
    fn scratch_contract_and_syscall_breakdown_counters() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = WriteWatchAlloc::new(2);
        let (start, end) = (alloc.base, alloc.base + alloc.len);
        WATCH_RETIRE_HERE.set(Some(true));
        WATCH_VERIFY_HERE.set(Some(false));

        let (ar0, wf0, wm0, vs0, scs0) = stage0_breakdown();
        let (_, _, cs0, _) = stage0_counters();
        let _ = writes_marked(start, end, false, None).expect("uncontracted writes_marked");
        let _ = writes_fresh(start, end).expect("uncontracted writes_fresh");
        let (ar1, wf1, wm1, vs1, scs1) = stage0_breakdown();
        assert_eq!(ar1, ar0);
        assert_eq!(wm1, wm0 + 1, "writes_marked must bump writes_marked breakdown");
        assert_eq!(wf1, wf0 + 1, "writes_fresh must bump writes_fresh breakdown");
        assert_eq!(vs1, vs0);
        assert_eq!(scs1, scs0);

        contract_register_scratch(start, end, true);
        let _cg = ContractGuard { start, end };
        let _ = writes_marked(start, end, true, None).expect("scratch contract query");
        let (_, _, cs1, _) = stage0_counters();
        let (_, _, _, _, scs2) = stage0_breakdown();
        assert_eq!(cs1, cs0 + 1, "scratch skip must bump watch_contract_skips");
        assert_eq!(scs2, scs1 + 1, "scratch skip must bump wcheap_scratch_contract_skips");

        WATCH_VERIFY_HERE.set(Some(true));
        let _ = writes_marked(start, end, false, None).expect("verify query");
        let (_, _, _, vs2, _) = stage0_breakdown();
        assert_eq!(vs2, vs1 + 1, "verify must bump verify_syscalls breakdown");

        journal_clear_range(start / PAGE, end.div_ceil(PAGE));
        WATCH_RETIRE_HERE.set(None);
        WATCH_VERIFY_HERE.set(None);
    }

    #[test]
    fn writes_fresh_contract_all_closes_taken_and_bufobj_and_keeps_verify() {
        let _serial = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let alloc = WriteWatchAlloc::new(2);
        let (start, end) = (alloc.base, alloc.base + alloc.len);
        let len = end - start;
        WATCH_RETIRE_HERE.set(Some(true));
        WATCH_VERIFY_HERE.set(Some(false));
        crate::wcheap::CONTRACT_ALL_HERE.set(Some(true));

        // Uncontracted non-taken, non-bufobj range records `other` breakdown.
        let (cs0, unc0, _, _, _, oth0, tar0) = stage0_writes_fresh_breakdown();
        let _ = writes_fresh(start, end).expect("uncontracted other");
        let (cs1, unc1, _, _, _, oth1, _) = stage0_writes_fresh_breakdown();
        assert_eq!(cs1, cs0);
        assert_eq!(unc1, unc0 + 1);
        assert_eq!(oth1, oth0 + 1);

        // Mark range as `taken` (simulating `taken_ring`) -> auto-registered under
        // `LARP_WCHEAP_CONTRACT_ALL=1`, zero `writes_fresh` syscalls!
        assert!(crate::regions::take(start, len));
        let (ar0, wf0, _, vs0, _) = stage0_breakdown();
        let (ask1, dirty1, fresh1) = writes_fresh(start, end).expect("taken auto-contract");
        assert!(fresh1);
        assert!(dirty1.iter().any(|&(p, a)| p == start / PAGE && a <= ask1));
        let (ar1, wf1, _, vs1, _) = stage0_breakdown();
        let (cs2, unc2, _, _, _, _, tar1) = stage0_writes_fresh_breakdown();
        assert_eq!(ar1, ar0);
        assert_eq!(wf1, wf0, "contracted taken range must issue 0 writes_fresh GetWriteWatch syscalls");
        assert_eq!(vs1, vs0);
        assert_eq!(cs2, cs1 + 1);
        assert_eq!(unc2, unc1);
        assert_eq!(tar1, tar0 + 1);

        // Verify mode still catches unannounced writes on auto-registered `taken` range.
        WATCH_VERIFY_HERE.set(Some(true));
        let (_, _, _, vm0) = stage0_counters();
        // SAFETY: writable allocation owned by this test.
        unsafe { (start as *mut u8).write_volatile(0x99) };
        let _ = writes_fresh(start, end).expect("first verify clears initial announced");
        unsafe { ((start + PAGE) as *mut u8).write_volatile(0x88) };
        let _ = writes_fresh(start, end).expect("second verify catches unannounced");
        let (_, _, _, vm1) = stage0_counters();
        let (_, wf2, _, vs2, _) = stage0_breakdown();
        assert_eq!(wf2, wf0, "verify path must still count under verify_syscalls, not writes_fresh");
        assert!(vs2 >= vs0 + 2);
        assert!(vm1 > vm0, "LARP_WATCH_VERIFY=1 must catch unannounced writes on taken contracts");

        let _ = crate::regions::untake(start);
        contract_unregister(start, end, false);
        journal_clear_range(start / PAGE, end.div_ceil(PAGE));
        crate::wcheap::CONTRACT_ALL_HERE.set(None);
        WATCH_RETIRE_HERE.set(None);
        WATCH_VERIFY_HERE.set(None);
    }

    #[test]
    fn empty_lookahead_does_not_wait_for_unrelated_view_writes() {
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Hold `GUARDS` exclusively until we know whether the reader finished.
        // On regression, release before joining so the test fails instead of deadlocking.
        let hold = guards_mut();
        let (done, result) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            ask_ahead(&[]);
            ask_ahead(&[(PAGE, PAGE), (PAGE + 1, PAGE)]);
            ask_ahead(&[(PAGE, PAGE + 1)]);
            assert!(ask_ahead_ranges(&[], true).is_empty());
            assert!(ask_ahead_ranges(&[(PAGE, PAGE), (PAGE + 1, PAGE)], true).is_empty());
            assert!(ask_ahead_ranges(&[(PAGE, PAGE + 1)], false).is_empty());
            done.send(()).unwrap();
        });
        let completed = result.recv_timeout(std::time::Duration::from_secs(2));
        drop(hold);
        reader.join().unwrap();
        completed.expect("empty/singleton lookahead must not block on GUARDS");
    }

    #[test]
    fn protect_plan_guards_native_windows_straddle_and_alias() {
        assert_eq!(protect_plan(true, true, false), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(true, false, false), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(true, true, true), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(false, false, false), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(false, false, true), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(false, true, true), ProtectPlan::CheckViews);
        assert_eq!(protect_plan(false, true, false), ProtectPlan::Direct);
    }

    #[test]
    fn protect_run_native_windows_with_titleview_alias_leaves_private_memory_writable() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_READONLY,
            PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualProtect,
            VirtualQuery,
        };
        let _guard = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let half = 4 * BLOCK;
        let protection = |at: usize| {
            // SAFETY: plain data filled in by VirtualQuery.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: valid out pointer.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let set_rw = |at: usize, len: usize| {
            let mut old = 0u32;
            // SAFETY: test-owned mapped view memory.
            unsafe { VirtualProtect(at as *const _, len, PAGE_READWRITE, &mut old) };
        };
        let empty_guards = || Guards {
            protected: PageBits::new(),
            clean: PageBits::new(),
            absent: PageBits::new(),
            covered: BTreeMap::new(),
            dirty: PageBits::new(),
            remap_epoch: 0,
            alias: BTreeMap::new(),
            alias_of: BTreeMap::new(),
            views: BTreeSet::new(),
            guarded_at: BTreeMap::new(),
            hot: BTreeMap::new(),
        };
        // SAFETY: all mappings and allocations belong exclusively to this test and are released below.
        unsafe {
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                half as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());
            let mut placed = None;
            for _ in 0..64 {
                let base = VirtualAlloc(std::ptr::null(), 2 * half, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(base, 0);
                VirtualFree(base as *mut _, 0, MEM_RELEASE);
                let view = MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, half, base as *const _);
                if view.Value.is_null() {
                    continue;
                }
                let other = VirtualAlloc((base + half) as *const _, half, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                if other.is_null() {
                    UnmapViewOfFile(view);
                    continue;
                }
                placed = Some(base);
                break;
            }
            let base = placed.expect("a view with adjacent private memory");
            let alias_view = MapViewOfFileEx(mapping, FILE_MAP_ALL_ACCESS, 0, 0, half, std::ptr::null());
            assert!(!alias_view.Value.is_null());
            let alias_base = alias_view.Value as usize;
            let section_key = usize::MAX - 0x503;

            crate::titleviews::title_memory_view(base, half, section_key, 0);
            crate::titleviews::title_memory_view(alias_base, half, section_key, 0);

            let first = base / BLOCK;
            assert_eq!(titleview_range_state(first, first + 8), (false, false));
            assert_eq!(titleview_range_state(first, first + 4), (true, true));

            // Straddling watch over [view | private heap] must protect only view + alias.
            let mut g = empty_guards();
            protect_run(&mut g, first, first + 8);
            assert_eq!(g.protected.iter().collect::<Vec<_>>(), (first..first + 4).collect::<Vec<_>>());
            assert_eq!(g.clean, g.protected);
            assert_eq!(protection(base), PAGE_READONLY);
            assert_eq!(protection(alias_base), PAGE_READONLY);
            assert_eq!(protection(base + half), PAGE_READWRITE);
            ((base + half) as *mut u8).write_volatile(0x5A);

            // Restore and verify pure alias-intersecting range also checks views and tracks aliases.
            set_rw(base, half);
            set_rw(alias_base, half);
            let mut g2 = empty_guards();
            protect_run(&mut g2, first, first + 4);
            assert_eq!(g2.protected.iter().collect::<Vec<_>>(), (first..first + 4).collect::<Vec<_>>());
            assert_eq!(protection(base), PAGE_READONLY);
            assert_eq!(protection(alias_base), PAGE_READONLY);

            set_rw(base, half);
            set_rw(alias_base, half);
            crate::titleviews::views_gone(base, half);
            crate::titleviews::views_gone(alias_base, half);
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ });
            UnmapViewOfFile(alias_view);
            VirtualFree((base + half) as *mut _, 0, MEM_RELEASE);
            CloseHandle(mapping);
        }
    }
}
