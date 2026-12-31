//! `V3-4.1`: Virtualized Bindless `IndirectionTable` (`4.75 MiB` `GPU_UPLOAD` /
//! `NVAPI CVV` or `UPLOAD` fallback, 16-shard ABA-safe lock-free physical slot
//! freelist + GPU frame quarantine) AND Unified `32 MiB` `SlotTableRing`
//! (`4 × 8 MiB` quadrants for `SLOT_TABLES`, eliminating per-list `Scratch`
//! chunk churn & MDEI `FALLBACK_TABLE` breaks).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

const LIVE_MILESTONES: [u32; 3] = [250_000, 400_000, 550_000];
static LIVE_MILESTONE_MASK: AtomicU8 = AtomicU8::new(0);
static ALLOC_BY_WRITE: AtomicU64 = AtomicU64::new(0);
static ALLOC_BY_DRAW: AtomicU64 = AtomicU64::new(0);
static ALLOC_BY_OTHER: AtomicU64 = AtomicU64::new(0);
static ALLOC_PERSISTENT_MIRROR: AtomicU64 = AtomicU64::new(0);
static ALLOC_DIRECT_TABLES: AtomicU64 = AtomicU64::new(0);
static ALLOC_TABLE_PLAN_INDEXED: AtomicU64 = AtomicU64::new(0);
static ALLOC_MAKE_FROM_WITH: AtomicU64 = AtomicU64::new(0);
static ALLOC_APPLY_RESOLVED: AtomicU64 = AtomicU64::new(0);
static ALLOC_DISCARDED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// `0` = none, `1` = `State::direct_tables` (`plan.table_used`),
    /// `2` = `State::direct_tables` (`table_plan.indexed`).
    static DIRECT_TABLE_SCOPE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// RAII thread-local tag attributing `fresh_phys` allocations inside
/// `State::direct_tables` for the one-shot `250k / 400k / 550k` live-slot log.
pub(crate) struct DirectTableAllocScope(u8);

impl DirectTableAllocScope {
    #[inline(always)]
    pub(crate) fn enter(indexed: bool) -> Self {
        let prev = DIRECT_TABLE_SCOPE.with(|c| c.replace(if indexed { 2 } else { 1 }));
        Self(prev)
    }
}

impl Drop for DirectTableAllocScope {
    #[inline(always)]
    fn drop(&mut self) {
        DIRECT_TABLE_SCOPE.with(|c| c.set(self.0));
    }
}

/// Records caller attribution for a `fresh_phys == true` allocation from
/// `HostHeap::make_from_with` (`BNT-105` saturation diagnostics).
#[inline(always)]
pub(crate) fn note_make_from_fresh_phys(
    is_write: bool,
    is_draw: bool,
    is_persistent_slot: bool,
) {
    ALLOC_MAKE_FROM_WITH.fetch_add(1, Ordering::Relaxed);
    if is_write {
        ALLOC_BY_WRITE.fetch_add(1, Ordering::Relaxed);
    } else if is_draw {
        ALLOC_BY_DRAW.fetch_add(1, Ordering::Relaxed);
    } else {
        ALLOC_BY_OTHER.fetch_add(1, Ordering::Relaxed);
    }
    if is_persistent_slot {
        ALLOC_PERSISTENT_MIRROR.fetch_add(1, Ordering::Relaxed);
    }
    let scope = DIRECT_TABLE_SCOPE.with(|c| c.get());
    if scope != 0 {
        ALLOC_DIRECT_TABLES.fetch_add(1, Ordering::Relaxed);
        if scope == 2 {
            ALLOC_TABLE_PLAN_INDEXED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records caller attribution for a `fresh_phys == true` allocation from
/// `HostHeap::apply_resolved` (`BNT-105` saturation diagnostics).
#[inline(always)]
pub(crate) fn note_apply_resolved_fresh_phys(is_persistent_slot: bool) {
    ALLOC_APPLY_RESOLVED.fetch_add(1, Ordering::Relaxed);
    if is_persistent_slot {
        ALLOC_PERSISTENT_MIRROR.fetch_add(1, Ordering::Relaxed);
    }
}

#[cold]
#[inline(never)]
fn log_live_milestone_cold(live: u32, phys_cap: u32, quarantined: u32) {
    for (idx, &threshold) in LIVE_MILESTONES.iter().enumerate() {
        if live < threshold {
            break;
        }
        let bit = 1u8 << idx;
        if (LIVE_MILESTONE_MASK.fetch_or(bit, Ordering::Relaxed) & bit) == 0 {
            tracing::warn!(
                milestone = threshold,
                live,
                phys_cap,
                quarantined,
                by_write = ALLOC_BY_WRITE.load(Ordering::Relaxed),
                by_draw = ALLOC_BY_DRAW.load(Ordering::Relaxed),
                by_other = ALLOC_BY_OTHER.load(Ordering::Relaxed),
                persistent_mirror = ALLOC_PERSISTENT_MIRROR.load(Ordering::Relaxed),
                direct_tables = ALLOC_DIRECT_TABLES.load(Ordering::Relaxed),
                table_plan_indexed = ALLOC_TABLE_PLAN_INDEXED.load(Ordering::Relaxed),
                make_from_with = ALLOC_MAKE_FROM_WITH.load(Ordering::Relaxed),
                apply_resolved = ALLOC_APPLY_RESOLVED.load(Ordering::Relaxed),
                discarded = ALLOC_DISCARDED.load(Ordering::Relaxed),
                "views: IndirectionTable live_phys milestone breakdown (BNT-105)"
            );
        }
    }
}

/// Maximum virtual title view slots supported by the `4.75 MiB`
/// `IndirectionTable` (`1,245,184 × 4 B = 4,980,736 B`; strictly `<= SLOT_STRIDES_COUNT`).
pub(crate) const VIRTUAL_VIEWS_MAX: u32 = 1_245_184;

/// Sentinel for an unmapped virtual or physical slot in CPU shadow tables.
pub(crate) const UNMAPPED: u32 = u32::MAX;

/// Empty sentinel for the 16-shard lock-free Treiber freelist.
const FREE_EMPTY: u32 = u32::MAX;

/// Number of cache-line-padded freelist shards (`virt & 15`).
const FREELIST_SHARDS: usize = 16;

/// Number of leaf mutex stripes guarding `(virt_to_phys[virt], WC data[virt])`
/// updates so deferred Phase-1 `title_null` writes never clobber a concurrent
/// `publish(virt, new_phys)`.
const ENTRY_LOCK_STRIPES: usize = 64;

/// GPU frame quarantine horizon per phase (`BNT-105` H2b), matching
/// `larp-bindless`'s `SINGLE_VIEW_QUARANTINE_FRAMES` (`6`):
/// - Phase 1 (`pending_unmap`): keeps WC `data[virt] == phys` live for 6 frames
///   after `retire()` so no in-flight wave observes an unfenced `title_null` write.
/// - Phase 2 (`reclaim`): keeps `phys`'s D3D12 descriptor and COM ref alive for
///   6 frames after Phase-1 writes `title_null` so any wave that read `data[virt]`
///   right before the unmap completes before `phys` is nulled/reused.
pub(crate) const INDIRECTION_QUARANTINE_FRAMES: u64 = 6;

struct QuarantineState {
    pending_unmap: VecDeque<(u32, u32, u64)>,
    reclaim: VecDeque<(u32, u64)>,
}

impl QuarantineState {
    const fn new() -> Self {
        Self {
            pending_unmap: VecDeque::new(),
            reclaim: VecDeque::new(),
        }
    }

    #[inline(always)]
    fn front_frame(&self) -> u64 {
        let unmap = self.pending_unmap.front().map_or(u64::MAX, |&(_, _, f)| f);
        let reclaim = self.reclaim.front().map_or(u64::MAX, |&(_, f)| f);
        unmap.min(reclaim)
    }

    #[inline]
    fn push_unmap(&mut self, virt: u32, phys: u32, frame: u64) {
        if self.pending_unmap.back().is_none_or(|&(_, _, last)| frame >= last) {
            self.pending_unmap.push_back((virt, phys, frame));
        } else {
            let idx = self.pending_unmap.partition_point(|&(_, _, f)| f <= frame);
            self.pending_unmap.insert(idx, (virt, phys, frame));
        }
    }

    #[inline]
    fn push_reclaim(&mut self, phys: u32, frame: u64) {
        if self.reclaim.back().is_none_or(|&(_, last)| frame >= last) {
            self.reclaim.push_back((phys, frame));
        } else {
            let idx = self.reclaim.partition_point(|&(_, f)| f <= frame);
            self.reclaim.insert(idx, (phys, frame));
        }
    }
}

/// Parses `LARP_INDIRECTION_TABLE` env only (`0`/`off`/`false`/`no` requests
/// disabling; default ON since Wave C `V4-C3`).
#[inline]
fn parse_indirection_table_env(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        let v = v.trim();
        v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Env-only `LARP_INDIRECTION_TABLE` switch (safe before `D3D12CreateDevice`,
/// zero dependency on `grc_flush` or `hostcaps` to avoid circular init).
#[inline(always)]
pub(crate) fn indirection_table_env_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            parse_indirection_table_env(std::env::var("LARP_INDIRECTION_TABLE").ok().as_deref())
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Pure lockstep predicate preventing half-bypass `0x887A0006` TDRs and silent
/// virtual-slot truncation (`BNT-061`, `NS3-3.3`).
/// `LARP_INDIRECTION_TABLE=0` may disable [`IndirectionTable`] ONLY when
/// [`crate::grc_flush::direct_sm66_native_predicate`] holds on SM 6.6 + Binding
/// Tier 3 hardware AND the host view heap is uncapped (`capped_heap == Some(false)`).
/// Returns `None` while SM 6.6 capability or heap cap is unknown (`None`) and all
/// static gates are armed so callers fail closed (`true`) without prematurely
/// latching `false`.
#[inline(always)]
pub(crate) const fn eval_indirection_table_for_heap(
    env_enabled: bool,
    boot_native: bool,
    direct_env: bool,
    dense_env: bool,
    shader_direct: bool,
    sm66_known: Option<bool>,
    capped_heap: Option<bool>,
) -> Option<bool> {
    if matches!(capped_heap, Some(true)) {
        return Some(true);
    }
    if env_enabled || !(boot_native && direct_env && dense_env && shader_direct) {
        return Some(true);
    }
    match (sm66_known, capped_heap) {
        (Some(false), _) => Some(true),
        (Some(true), Some(false)) => Some(false),
        _ => None,
    }
}

/// Legacy 6-arg lockstep wrapper assuming an uncapped heap (`capped_heap = Some(false)`).
#[cfg(test)]
#[inline(always)]
pub(crate) const fn eval_indirection_table_enabled(
    env_enabled: bool,
    boot_native: bool,
    direct_env: bool,
    dense_env: bool,
    shader_direct: bool,
    sm66_known: Option<bool>,
) -> Option<bool> {
    eval_indirection_table_for_heap(
        env_enabled,
        boot_native,
        direct_env,
        dense_env,
        shader_direct,
        sm66_known,
        Some(false),
    )
}

/// `LARP_INDIRECTION_TABLE` (default ON since Wave C `V4-C3`; set `0`/`off` to
/// disable ONLY when paired with full SM 6.6 direct bindless + native
/// `grcContext::Flush` on SM 6.6 + Binding Tier 3 hardware). Eliminates the
/// 474,562 truncated NVIDIA slots above `PORTABLE_VIEWS` while saving ~354 MiB
/// VRAM and ~568 MB private commit, and prevents half-bypass `0x887A0006` TDRs (`BNT-061`).
#[inline(always)]
pub(crate) fn indirection_table_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn resolve() -> Option<bool> {
        let env_enabled = indirection_table_env_enabled();
        if env_enabled {
            static LOG_DEFAULT: std::sync::Once = std::sync::Once::new();
            LOG_DEFAULT.call_once(|| {
                tracing::info!(
                    virtual_max = VIRTUAL_VIEWS_MAX,
                    "views: 4.75 MiB IndirectionTable enabled (default ON; LARP_INDIRECTION_TABLE=0 disables only with paired SM 6.6 native bypass)"
                );
            });
            return Some(true);
        }
        let boot_native = matches!(
            crate::grc_flush::boot_flush_mode(),
            crate::grc_flush::FlushMode::Native
        );
        let direct_env = crate::grc_flush::direct_manifest::direct_sm66_bindless_env_enabled();
        let dense_env = crate::grc_flush::direct_manifest::user_data_dense_env_enabled();
        let shader_direct = larp_shader::emit::direct_sm66_bindless();
        let sm66_known = crate::grc_flush::direct_manifest::sm66_capability_known();
        let title_limit = larp_shader::emit::view_title_limit();
        let capped_heap = (title_limit != 0).then_some(title_limit < VIRTUAL_VIEWS_MAX);
        let resolved = eval_indirection_table_for_heap(
            env_enabled,
            boot_native,
            direct_env,
            dense_env,
            shader_direct,
            sm66_known,
            capped_heap,
        );
        if let Some(on) = resolved {
            static LOG_ONCE: std::sync::Once = std::sync::Once::new();
            LOG_ONCE.call_once(|| {
                if on {
                    tracing::warn!(
                        virtual_max = VIRTUAL_VIEWS_MAX,
                        title_limit,
                        capped_heap = ?capped_heap,
                        boot_native,
                        direct_env,
                        dense_env,
                        shader_direct,
                        sm66_capable = ?sm66_known,
                        "views: overriding LARP_INDIRECTION_TABLE=0 back ON (capped heap or paired SM 6.6 native bypass inactive; prevents truncation/half-bypass TDR)"
                    );
                } else {
                    tracing::info!(
                        title_limit,
                        capped_heap = ?capped_heap,
                        boot_native,
                        direct_env,
                        dense_env,
                        shader_direct,
                        sm66_capable = ?sm66_known,
                        "views: IndirectionTable disabled for paired uncapped SM 6.6 native bypass"
                    );
                }
            });
        }
        resolved
    }
    match resolve() {
        Some(on) => {
            // Keep the process-global latch clean under `#[cfg(test)]` where
            // `TEST_DIRECT_SM66_BINDLESS` is a per-thread override.
            #[cfg(not(test))]
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
        // Fail closed (keep indirection ON) while SM 6.6 capability is unknown,
        // without latching `STATE` so device init can still disable it cleanly.
        None => true,
    }
}

#[repr(align(64))]
struct FreelistShard {
    /// Packed `(aba_gen << 32) | head_phys` (`FREE_EMPTY` when empty).
    head: AtomicU64,
}

impl FreelistShard {
    const fn new() -> Self {
        Self {
            head: AtomicU64::new(FREE_EMPTY as u64),
        }
    }
}

/// Classifies the backing heap allocated for [`IndirectionTable`].
#[inline]
fn backing_heap_name(card_mapped_ok: bool, gpu_upload_supported: bool) -> &'static str {
    if card_mapped_ok {
        if gpu_upload_supported {
            "GPU_UPLOAD"
        } else {
            "NVAPI CVV"
        }
    } else {
        "UPLOAD (system-RAM fallback)"
    }
}

/// Lock-free virtual-to-physical bindless descriptor indirection table backed
/// by a `4.75 MiB` buffer (`GPU_UPLOAD` / `NVAPI CVV`, or `UPLOAD` system-RAM
/// fallback when CPU-visible VRAM is unavailable).
pub(crate) struct IndirectionTable {
    /// Backing GPU buffer (`None` only in headless unit-test mocks).
    buffer: Option<ID3D12Resource>,
    #[allow(dead_code)] // Wave 5 Option A root-SRV GPU VA accessor
    gpu: u64,
    /// Persistent write-combined (or mock) pointer to `virtual_count` `u32` slots.
    data: *mut u32,
    /// Owned backing store in unit-test mock mode (`None` in live GPU mode).
    #[cfg(test)]
    _mock_store: Option<Box<[u32]>>,
    virtual_count: u32,
    phys_cap: u32,
    title_null: u32,
    /// Authoritative CPU shadow `virt -> phys` (`UNMAPPED` when unmapped).
    virt_to_phys: Box<[AtomicU32]>,
    /// Reverse CPU shadow `phys -> virt` (`UNMAPPED` when free/quarantined).
    phys_to_virt: Box<[AtomicU32]>,
    /// Wait-free cold bump allocator `0..phys_cap` before freelist activates.
    phys_next: AtomicU32,
    /// 16-shard ABA-safe tagged Treiber freelist of retired physical slots.
    shards: [FreelistShard; FREELIST_SHARDS],
    /// Intrusive next-free links indexed by physical slot (`0..phys_cap`).
    next_free: Box<[AtomicU32]>,
    /// Leaf locks serializing `(virt_to_phys[virt], data[virt])` updates across
    /// `publish`, `retire`, and deferred Phase-1 `title_null` unmaps.
    /// Never held while acquiring `quarantine` or any external lock.
    entry_locks: [Mutex<()>; ENTRY_LOCK_STRIPES],
    /// Mandatory 2-phase GPU frame quarantine:
    /// - Phase 1 (`pending_unmap`): keeps `data[virt] == phys` until
    ///   `landed_frame >= retire_call_frame + INDIRECTION_QUARANTINE_FRAMES`.
    /// - Phase 2 (`reclaim`): keeps `phys` live until
    ///   `landed_frame >= unmap_call_frame + INDIRECTION_QUARANTINE_FRAMES`.
    quarantine: Mutex<QuarantineState>,
    quarantine_len: AtomicU32,
    /// Minimum `unmap_frame` / `reclaim_frame` across both quarantine queues
    /// (`u64::MAX` when empty) for lock-free skip checks on `drain_quarantine*`.
    quarantine_front_frame: AtomicU64,
    live_phys: AtomicU32,
    overflows: AtomicU64,
}

// SAFETY: `ID3D12Resource` is free-threaded; `data` points to a persistently
// mapped buffer valid for the lifetime of `IndirectionTable` where each dword
// `data[virt]` is written atomically/volatile under leaf lock
// `entry_locks[virt & 63]` and read concurrently by GPU waves; all CPU shadows
// are atomic or mutex-guarded.
unsafe impl Send for IndirectionTable {}
unsafe impl Sync for IndirectionTable {}

impl IndirectionTable {
    /// Creates a live GPU-backed `IndirectionTable` initialized to `title_null`.
    pub(crate) fn new(
        host: &crate::host::Host,
        virtual_count: u32,
        phys_cap: u32,
        title_null: u32,
    ) -> Option<Self> {
        let virtual_count = virtual_count.min(VIRTUAL_VIEWS_MAX);
        if virtual_count == 0 || phys_cap == 0 {
            return None;
        }
        // Allocate `virtual_count + 1` dwords (`V3-5.1` Gotcha 1): index `virtual_count`
        // is a permanent `title_null` sentinel so OOB shader `UMin(index, VIRTUAL_VIEWS_MAX)`
        // always resolves to `title_null` and NEVER falls back to physical slot 0.
        let bytes = u64::from(virtual_count + 1) * 4;
        let gpu_upload = host.gpu_upload_supported();
        let (card_mapped_ok, (buffer, raw_ptr)) =
            match host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes) {
                Some(made) => (true, made),
                None => (false, host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?),
            };
        let backing = backing_heap_name(card_mapped_ok, gpu_upload);
        tracing::info!(
            backing,
            virtual_count,
            phys_cap,
            bytes,
            "views: IndirectionTable allocated"
        );
        // SAFETY: `raw_ptr` spans `virtual_count + 1` `u32` elements; `buffer` is live.
        let gpu = unsafe {
            let dst = raw_ptr.cast::<u32>();
            for i in 0..=virtual_count as usize {
                dst.add(i).write(title_null);
            }
            buffer.GetGPUVirtualAddress()
        };
        crate::host::name(&buffer, || format!("bindless IndirectionTable ({virtual_count} -> {phys_cap})"));
        Some(Self {
            buffer: Some(buffer),
            gpu,
            data: raw_ptr.cast::<u32>(),
            #[cfg(test)]
            _mock_store: None,
            virtual_count,
            phys_cap,
            title_null,
            virt_to_phys: (0..virtual_count as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_to_virt: (0..phys_cap as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_next: AtomicU32::new(0),
            shards: [const { FreelistShard::new() }; FREELIST_SHARDS],
            next_free: (0..phys_cap as usize).map(|_| AtomicU32::new(FREE_EMPTY)).collect(),
            entry_locks: [const { Mutex::new(()) }; ENTRY_LOCK_STRIPES],
            quarantine: Mutex::new(QuarantineState::new()),
            quarantine_len: AtomicU32::new(0),
            quarantine_front_frame: AtomicU64::new(u64::MAX),
            live_phys: AtomicU32::new(0),
            overflows: AtomicU64::new(0),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_mock(virtual_count: u32, phys_cap: u32, title_null: u32) -> Self {
        let mut store: Box<[u32]> = vec![title_null; (virtual_count + 1) as usize].into_boxed_slice();
        let data = store.as_mut_ptr();
        Self {
            buffer: None,
            gpu: 0,
            data,
            _mock_store: Some(store),
            virtual_count,
            phys_cap,
            title_null,
            virt_to_phys: (0..virtual_count as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_to_virt: (0..phys_cap as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_next: AtomicU32::new(0),
            shards: [const { FreelistShard::new() }; FREELIST_SHARDS],
            next_free: (0..phys_cap as usize).map(|_| AtomicU32::new(FREE_EMPTY)).collect(),
            entry_locks: [const { Mutex::new(()) }; ENTRY_LOCK_STRIPES],
            quarantine: Mutex::new(QuarantineState::new()),
            quarantine_len: AtomicU32::new(0),
            quarantine_front_frame: AtomicU64::new(u64::MAX),
            live_phys: AtomicU32::new(0),
            overflows: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn buffer(&self) -> Option<&ID3D12Resource> {
        self.buffer.as_ref()
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn gpu(&self) -> u64 {
        self.gpu
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn title_null(&self) -> u32 {
        self.title_null
    }

    #[inline(always)]
    pub(crate) fn byte_width(&self) -> u64 {
        u64::from(self.virtual_count + 1) * 4
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn virtual_count(&self) -> u32 {
        self.virtual_count
    }

    #[inline(always)]
    pub(crate) fn phys_cap(&self) -> u32 {
        self.phys_cap
    }

    /// Lock-free approximate count of immediately allocatable physical slots
    /// (cold bump headroom + freelist slots; quarantined slots remain counted
    /// in `live_phys` until reclaimed).
    #[inline(always)]
    pub(crate) fn free_phys_slots(&self) -> u32 {
        self.phys_cap.saturating_sub(self.live_phys.load(Ordering::Relaxed))
    }

    /// Lock-free count of currently quarantined physical slots.
    #[inline(always)]
    pub(crate) fn quarantine_len(&self) -> u32 {
        self.quarantine_len.load(Ordering::Acquire)
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn live_phys(&self) -> u32 {
        self.live_phys.load(Ordering::Relaxed)
    }

    /// Prefetches `virt_to_phys[virt]` into L1D ahead of a subsequent
    /// [`Self::lookup`] call. Non-faulting hint; zero OOB pointer arithmetic.
    #[inline(always)]
    pub(crate) fn prefetch_lookup(&self, virt: u32) {
        #[cfg(target_arch = "x86_64")]
        if let Some(slot) = self.virt_to_phys.get(virt as usize) {
            // SAFETY: `_mm_prefetch` is a non-faulting hint and `slot` is an
            // in-bounds reference returned by `slice::get`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    std::ptr::from_ref(slot).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = virt;
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, virt: u32) -> Option<u32> {
        let p = self.virt_to_phys.get(virt as usize)?.load(Ordering::Acquire);
        (p != UNMAPPED).then_some(p)
    }

    #[inline(always)]
    pub(crate) fn reverse(&self, phys: u32) -> Option<u32> {
        let v = self.phys_to_virt.get(phys as usize)?.load(Ordering::Acquire);
        (v != UNMAPPED).then_some(v)
    }

    /// Lock-free check for whether at least one quarantined slot can be reclaimed at `landed_frame`.
    #[inline(always)]
    pub(crate) fn has_drainable_quarantine(&self, landed_frame: u64) -> bool {
        self.quarantine_len.load(Ordering::Acquire) != 0
            && landed_frame >= self.quarantine_front_frame.load(Ordering::Acquire)
    }

    /// Returns the existing physical slot for `virt` or allocates a fresh one
    /// (cold bump first, then 16-shard ABA-safe lock-free Treiber pop).
    /// Does NOT publish `IndirectionTable[virt]` yet: callers MUST finish
    /// writing the D3D12 descriptor, shift, stride, and `kept` ref first, then
    /// call [`Self::publish`] so GPU waves never see a half-initialized slot!
    #[cfg(test)]
    pub(crate) fn alloc_phys(&self, virt: u32) -> Option<(u32, bool)> {
        self.try_alloc_phys(virt, true)
    }

    /// Same as [`Self::alloc_phys`], letting callers suppress the saturation
    /// warning before attempting an on-saturation quarantine drain retry.
    pub(crate) fn try_alloc_phys(&self, virt: u32, warn_on_empty: bool) -> Option<(u32, bool)> {
        if virt >= self.virtual_count {
            return None;
        }
        let existing = self.virt_to_phys[virt as usize].load(Ordering::Acquire);
        if existing != UNMAPPED {
            return Some((existing, false));
        }
        // Wait-free cold bump while physical heap has never-used slots.
        let mut next = self.phys_next.load(Ordering::Relaxed);
        while next < self.phys_cap {
            match self.phys_next.compare_exchange_weak(
                next,
                next + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(phys) => {
                    let live = self.live_phys.fetch_add(1, Ordering::Relaxed) + 1;
                    if live >= LIVE_MILESTONES[0]
                        && LIVE_MILESTONE_MASK.load(Ordering::Relaxed) != 0b111
                    {
                        log_live_milestone_cold(
                            live,
                            self.phys_cap,
                            self.quarantine_len.load(Ordering::Relaxed),
                        );
                    }
                    return Some((phys, true));
                }
                Err(actual) => next = actual,
            }
        }
        // Pop from preferred shard `virt & 15`, stealing across remaining shards.
        let start = (virt as usize) & (FREELIST_SHARDS - 1);
        for probe in 0..FREELIST_SHARDS {
            let shard = &self.shards[(start + probe) & (FREELIST_SHARDS - 1)];
            if let Some(phys) = self.pop_shard(shard) {
                let live = self.live_phys.fetch_add(1, Ordering::Relaxed) + 1;
                if live >= LIVE_MILESTONES[0]
                    && LIVE_MILESTONE_MASK.load(Ordering::Relaxed) != 0b111
                {
                    log_live_milestone_cold(
                        live,
                        self.phys_cap,
                        self.quarantine_len.load(Ordering::Relaxed),
                    );
                }
                return Some((phys, true));
            }
        }
        if warn_on_empty {
            let n = self.overflows.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() {
                tracing::warn!(
                    virt,
                    phys_cap = self.phys_cap,
                    live = self.live_phys.load(Ordering::Relaxed),
                    quarantined = self.quarantine_len.load(Ordering::Relaxed),
                    overflows = n,
                    "views: IndirectionTable physical heap saturated; slot left mapped to title_null"
                );
            }
        }
        None
    }

    /// Returns an unpublished physical slot straight to the 16-shard freelist
    /// with zero quarantine delay (`BNT-105` saturation fix).
    ///
    /// # Invariant
    /// Callers MUST only invoke this for a `fresh_phys == true` slot returned by
    /// [`Self::try_alloc_phys`] for which [`Self::publish`] was NOT called (so
    /// no GPU wave, `virt_to_phys`, or `phys_to_virt` ever observed `phys`).
    #[inline]
    pub(crate) fn discard_unpublished(&self, phys: u32) {
        debug_assert!(phys < self.phys_cap);
        debug_assert_eq!(self.phys_to_virt[phys as usize].load(Ordering::Acquire), UNMAPPED);
        ALLOC_DISCARDED.fetch_add(1, Ordering::Relaxed);
        self.live_phys.fetch_sub(1, Ordering::Relaxed);
        self.push_shard(&self.shards[(phys as usize) & (FREELIST_SHARDS - 1)], phys);
    }

    /// Publishes `IndirectionTable[virt] = phys` AFTER the physical descriptor,
    /// stride, shift, and `kept` reference are fully initialized.
    #[inline]
    pub(crate) fn publish(&self, virt: u32, phys: u32) {
        debug_assert!(virt < self.virtual_count && phys < self.phys_cap);
        self.phys_to_virt[phys as usize].store(virt, Ordering::Release);
        let _entry = self.entry_locks[(virt as usize) & (ENTRY_LOCK_STRIPES - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.virt_to_phys[virt as usize].store(phys, Ordering::Release);
        // SAFETY: `virt < virtual_count`, write-combined/mapped single dword write.
        unsafe { self.data.add(virt as usize).write_volatile(phys) };
    }

    /// Unmaps `virt` from the CPU shadow immediately and enters Phase-1 GPU
    /// frame quarantine (`cur_frame + INDIRECTION_QUARANTINE_FRAMES`) without
    /// overwriting WC `data[virt]` with `title_null` while in-flight GPU waves
    /// may still read `virt` (`BNT-105` H2b).
    ///
    /// Once Phase-1 matures, [`Self::drain_quarantine_capped_batch_at`] writes
    /// `title_null` under leaf lock `entry_locks[virt & 63]` (only if `virt` is
    /// still `UNMAPPED`) and promotes `phys` into Phase-2 quarantine for another
    /// `INDIRECTION_QUARANTINE_FRAMES` frames before nulling/reusing `phys`.
    pub(crate) fn retire(&self, virt: u32, cur_frame: u64) -> Option<u32> {
        let slot = self.virt_to_phys.get(virt as usize)?;
        let phys = {
            let _entry = self.entry_locks[(virt as usize) & (ENTRY_LOCK_STRIPES - 1)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slot.swap(UNMAPPED, Ordering::AcqRel)
        };
        if phys == UNMAPPED {
            return None;
        }
        self.phys_to_virt[phys as usize].store(UNMAPPED, Ordering::Release);
        let unmap_frame = cur_frame.saturating_add(INDIRECTION_QUARANTINE_FRAMES);
        let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
        q.push_unmap(virt, phys, unmap_frame);
        // Publish front frame BEFORE incrementing `quarantine_len` (Release)
        // so `has_drainable_quarantine` / `drain_quarantine_capped_batch_at`
        // never see `len > 0` with a stale `u64::MAX` front frame.
        self.quarantine_front_frame
            .store(q.front_frame(), Ordering::Release);
        self.quarantine_len.fetch_add(1, Ordering::Release);
        Some(phys)
    }

    /// Drains matured Phase-1/Phase-2 quarantine entries (test convenience).
    #[cfg(test)]
    pub(crate) fn drain_quarantine_at(
        &self,
        landed_frame: u64,
        cur_frame: u64,
        on_reclaim: impl FnMut(u32),
    ) -> u32 {
        self.drain_quarantine_capped_at(landed_frame, cur_frame, usize::MAX, on_reclaim)
    }

    /// Bounded variant of [`Self::drain_quarantine_at`] (test convenience).
    #[cfg(test)]
    pub(crate) fn drain_quarantine_capped_at(
        &self,
        landed_frame: u64,
        cur_frame: u64,
        max_reclaim: usize,
        mut on_reclaim: impl FnMut(u32),
    ) -> u32 {
        self.drain_quarantine_capped_batch_at(landed_frame, cur_frame, max_reclaim, |batch| {
            for &phys in batch {
                on_reclaim(phys);
            }
        })
    }

    /// Two-phase batched quarantine drain (`BNT-105` H2b):
    /// 1. Promotes up to `max_reclaim` matured Phase-1 entries (`unmap_frame <= landed_frame`),
    ///    writing `title_null` to WC `data[virt]` under `entry_locks[virt & 63]` iff
    ///    `virt_to_phys[virt]` is still `UNMAPPED`, then enqueues `phys` for Phase-2
    ///    until `max(cur_frame, landed_frame) + INDIRECTION_QUARANTINE_FRAMES`.
    /// 2. Reclaims up to `max_reclaim` matured Phase-2 entries (`reclaim_frame <= landed_frame`),
    ///    invoking `on_batch` before pushing physical slots back onto the freelist.
    pub(crate) fn drain_quarantine_capped_batch_at(
        &self,
        landed_frame: u64,
        cur_frame: u64,
        max_reclaim: usize,
        mut on_batch: impl FnMut(&[u32]),
    ) -> u32 {
        if max_reclaim == 0 || !self.has_drainable_quarantine(landed_frame) {
            return 0;
        }
        thread_local! {
            static UNMAP_SCRATCH: std::cell::RefCell<Vec<(u32, u32)>> =
                const { std::cell::RefCell::new(Vec::new()) };
            static READY_SCRATCH: std::cell::RefCell<Vec<u32>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut to_unmap = UNMAP_SCRATCH.with(|c| {
            c.try_borrow_mut()
                .map(|mut v| std::mem::take(&mut *v))
                .unwrap_or_default()
        });
        let mut ready = READY_SCRATCH.with(|c| {
            c.try_borrow_mut()
                .map(|mut v| std::mem::take(&mut *v))
                .unwrap_or_default()
        });
        to_unmap.clear();
        ready.clear();

        let reclaim_frame = cur_frame
            .max(landed_frame)
            .saturating_add(INDIRECTION_QUARANTINE_FRAMES);
        {
            let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
            while to_unmap.len() < max_reclaim
                && let Some(&(_, _, unmap_frame)) = q.pending_unmap.front()
            {
                if landed_frame < unmap_frame {
                    break;
                }
                if let Some((virt, phys, _)) = q.pending_unmap.pop_front() {
                    to_unmap.push((virt, phys));
                }
            }
            if to_unmap.is_empty() {
                while ready.len() < max_reclaim
                    && let Some(&(_, due)) = q.reclaim.front()
                {
                    if landed_frame < due {
                        break;
                    }
                    if let Some((phys, _)) = q.reclaim.pop_front() {
                        ready.push(phys);
                    }
                }
                self.quarantine_front_frame
                    .store(q.front_frame(), Ordering::Release);
                if !ready.is_empty() {
                    self.quarantine_len
                        .fetch_sub(ready.len() as u32, Ordering::Release);
                }
            }
        }

        if !to_unmap.is_empty() {
            // Phase 1 -> Phase 2: write `title_null` to WC memory strictly outside
            // `self.quarantine` under leaf lock `entry_locks[virt & 63]` so concurrent
            // `publish(virt, new_phys)` is never clobbered.
            for &(virt, _) in &to_unmap {
                let _entry = self.entry_locks[(virt as usize) & (ENTRY_LOCK_STRIPES - 1)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if self.virt_to_phys[virt as usize].load(Ordering::Acquire) == UNMAPPED {
                    // SAFETY: `virt < virtual_count`; Phase-1 fence has landed and
                    // `virt` remains unmapped under `entry_locks`.
                    unsafe { self.data.add(virt as usize).write_volatile(self.title_null) };
                }
            }
            let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
            for &(_, phys) in &to_unmap {
                q.push_reclaim(phys, reclaim_frame);
            }
            while ready.len() < max_reclaim
                && let Some(&(_, due)) = q.reclaim.front()
            {
                if landed_frame < due {
                    break;
                }
                if let Some((phys, _)) = q.reclaim.pop_front() {
                    ready.push(phys);
                }
            }
            self.quarantine_front_frame
                .store(q.front_frame(), Ordering::Release);
            if !ready.is_empty() {
                self.quarantine_len
                    .fetch_sub(ready.len() as u32, Ordering::Release);
            }
        }

        to_unmap.clear();
        if to_unmap.capacity() > 16_384 {
            to_unmap.shrink_to(2048);
        }
        let _ = UNMAP_SCRATCH.try_with(|c| {
            if let Ok(mut slot) = c.try_borrow_mut()
                && slot.capacity() < to_unmap.capacity()
            {
                *slot = to_unmap;
            }
        });

        let count = ready.len() as u32;
        if !ready.is_empty() {
            on_batch(&ready);
            for phys in ready.drain(..) {
                self.live_phys.fetch_sub(1, Ordering::Relaxed);
                self.push_shard(&self.shards[(phys as usize) & (FREELIST_SHARDS - 1)], phys);
            }
        }
        if ready.capacity() > 16_384 {
            ready.shrink_to(2048);
        }
        let _ = READY_SCRATCH.try_with(|c| {
            if let Ok(mut slot) = c.try_borrow_mut()
                && slot.capacity() < ready.capacity()
            {
                *slot = ready;
            }
        });
        count
    }

    #[inline]
    fn pop_shard(&self, shard: &FreelistShard) -> Option<u32> {
        let mut cur = shard.head.load(Ordering::Acquire);
        loop {
            let head = cur as u32;
            if head == FREE_EMPTY {
                return None;
            }
            let next = self.next_free[head as usize].load(Ordering::Acquire);
            let aba_gen = (cur >> 32).wrapping_add(1);
            let desired = (aba_gen << 32) | u64::from(next);
            match shard.head.compare_exchange_weak(
                cur,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.next_free[head as usize].store(FREE_EMPTY, Ordering::Relaxed);
                    return Some(head);
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn push_shard(&self, shard: &FreelistShard, phys: u32) {
        let mut cur = shard.head.load(Ordering::Acquire);
        loop {
            let head = cur as u32;
            self.next_free[phys as usize].store(head, Ordering::Release);
            let aba_gen = (cur >> 32).wrapping_add(1);
            let desired = (aba_gen << 32) | u64::from(phys);
            match shard.head.compare_exchange_weak(
                cur,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn read_gpu_entry(&self, virt: u32) -> u32 {
        // SAFETY: `virt < virtual_count` inside test mock buffer.
        unsafe { self.data.add(virt as usize).read_volatile() }
    }
}

// ============================================================================
// Unified Persistent 32 MiB `SLOT_TABLES` Ring (`V3-4.1` + `V3-4.2(d)`)
// ============================================================================

/// Total capacity of the unified persistent `SLOT_TABLES` ring (`32 MiB` = `4 × 8 MiB`).
/// Strictly satisfies `p.offset * 8 < 2^28` (`lower.rs:16614`) for every byte offset!
pub(crate) const SLOT_TABLE_RING_BYTES: u64 = 32 << 20;
const SLOT_RING_QUADRANTS: usize = 4;

/// `LARP_SLOT_TABLE_RING` (default ON; `=0` disables and falls back to per-list `Scratch`).
#[inline(always)]
pub(crate) fn slot_table_ring_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !std::env::var("LARP_SLOT_TABLE_RING").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(
                on,
                mb = SLOT_TABLE_RING_BYTES >> 20,
                "views: unified persistent 32 MiB SLOT_TABLES ring (LARP_SLOT_TABLE_RING)"
            );
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Per-thread bump chunk carved from `SlotTableRing` (`V4-A6`) so recorders and
/// encode workers amortize the global `RingGuard::cursor` CAS while leaving
/// ample headroom inside each 8 MiB quadrant (`14 × 64 KiB = 896 KiB`).
const TLS_RING_CHUNK_BYTES: u64 = 64 << 10;

static NEXT_RING_GUARD_ID: AtomicU64 = AtomicU64::new(1);

#[repr(align(64))]
struct AlignedU64(AtomicU64);

/// Read-mostly epoch & identity metadata isolated on its own cache line away
/// from the hot `cursor` and per-quadrant retirement fences.
#[repr(align(64))]
struct RingMeta {
    id: AtomicU64,
    /// Monotonic quadrant index (`cursor / quad_size`), updated on quadrant exit.
    quad_epoch: AtomicU64,
    /// Explicit epoch tag bumped on forced invalidation / reset.
    reset_epoch: AtomicU64,
}

#[derive(Clone, Copy)]
struct TlsRingChunk {
    ring_id: u64,
    quad_abs: u64,
    reset_epoch: u64,
    frame: u64,
    pos: u64,
    end: u64,
}

impl TlsRingChunk {
    const fn empty() -> Self {
        Self { ring_id: 0, quad_abs: 0, reset_epoch: 0, frame: 0, pos: 0, end: 0 }
    }
}

thread_local! {
    static TLS_RING_CHUNK: std::cell::Cell<TlsRingChunk> = const { std::cell::Cell::new(TlsRingChunk::empty()) };
}

#[repr(C, align(64))]
struct RingGuard {
    cursor: AlignedU64,
    meta: RingMeta,
    quad_retire_frame: [AlignedU64; SLOT_RING_QUADRANTS],
}

const _: () = {
    assert!(std::mem::size_of::<AlignedU64>() >= 64);
    assert!(std::mem::offset_of!(RingGuard, meta) - std::mem::offset_of!(RingGuard, cursor) >= 64);
    assert!(std::mem::offset_of!(RingGuard, quad_retire_frame) - std::mem::offset_of!(RingGuard, meta) >= 64);
};

impl RingGuard {
    const fn new() -> Self {
        Self {
            cursor: AlignedU64(AtomicU64::new(0)),
            meta: RingMeta {
                id: AtomicU64::new(0),
                quad_epoch: AtomicU64::new(0),
                reset_epoch: AtomicU64::new(0),
            },
            quad_retire_frame: [const { AlignedU64(AtomicU64::new(0)) }; SLOT_RING_QUADRANTS],
        }
    }

    #[inline(always)]
    fn guard_id(&self) -> u64 {
        let id = self.meta.id.load(Ordering::Relaxed);
        if id != 0 {
            return id;
        }
        #[cold]
        #[inline(never)]
        fn init_id(slot: &AtomicU64) -> u64 {
            let fresh = NEXT_RING_GUARD_ID.fetch_add(1, Ordering::Relaxed);
            match slot.compare_exchange(0, fresh, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => fresh,
                Err(existing) => existing,
            }
        }
        init_id(&self.meta.id)
    }

    #[allow(dead_code)]
    #[inline]
    fn bump_epoch(&self) {
        self.meta.reset_epoch.fetch_add(1, Ordering::Release);
    }

    #[inline(always)]
    fn current_quad_abs(&self, cap: u64) -> u64 {
        let quad_size = cap / SLOT_RING_QUADRANTS as u64;
        self.cursor.0.load(Ordering::Relaxed) / quad_size
    }

    /// Per-thread 64 KiB bump-chunk allocator backed by [`Self::alloc_with`].
    /// Invalidates cached chunks automatically on quadrant rollover, frame
    /// advance, explicit [`Self::bump_epoch`], or switching ring instances.
    /// Requests `>= chunk_bytes` (e.g. `draw.rs`'s 64 KiB `State::table_slab`)
    /// bypass TLS directly so a partially used chunk is never discarded.
    #[inline]
    fn alloc_tls(
        &self,
        cap: u64,
        size: u64,
        align: u64,
        cur_frame: u64,
        landed_frame: u64,
    ) -> Option<(u64, u64)> {
        debug_assert!(align.is_power_of_two());
        let quad_size = cap / SLOT_RING_QUADRANTS as u64;
        if size == 0 || size > quad_size / 2 {
            return None;
        }
        let chunk_bytes = TLS_RING_CHUNK_BYTES.min(quad_size / 2);
        if size >= chunk_bytes || align > chunk_bytes {
            return self.alloc_with(cap, size, align, cur_frame, landed_frame);
        }
        let ring_id = self.guard_id();
        let quad_epoch = self.meta.quad_epoch.load(Ordering::Acquire);
        let reset_epoch = self.meta.reset_epoch.load(Ordering::Acquire);
        let mask = align - 1;
        TLS_RING_CHUNK.with(|cell| {
            let mut chunk = cell.get();
            if chunk.ring_id == ring_id
                && chunk.quad_abs == quad_epoch
                && chunk.reset_epoch == reset_epoch
                && chunk.frame == cur_frame
            {
                let aligned = (chunk.pos + mask) & !mask;
                if aligned.checked_add(size).is_some_and(|next| next <= chunk.end) {
                    chunk.pos = aligned + size;
                    cell.set(chunk);
                    return Some((aligned, chunk.quad_abs));
                }
            }
            let chunk_align = align.max(16);
            if let Some((base, quad_abs)) =
                self.alloc_with(cap, chunk_bytes, chunk_align, cur_frame, landed_frame)
            {
                // Stamp `reset_epoch` captured *before* `alloc_with` so a concurrent
                // `bump_epoch()` forces the next call to discard this chunk.
                cell.set(TlsRingChunk {
                    ring_id,
                    quad_abs,
                    reset_epoch,
                    frame: cur_frame,
                    pos: base + size,
                    end: base + chunk_bytes,
                });
                return Some((base, quad_abs));
            }
            // Near a blocked quadrant wrap where a full chunk cannot fit, fall back
            // to an exact allocation without spuriously failing.
            self.alloc_with(cap, size, align, cur_frame, landed_frame)
        })
    }

    /// Lock-free aligned sub-allocation returning `(byte_offset, quad_abs)`.
    #[inline]
    fn alloc_with(
        &self,
        cap: u64,
        size: u64,
        align: u64,
        cur_frame: u64,
        landed_frame: u64,
    ) -> Option<(u64, u64)> {
        debug_assert!(align.is_power_of_two());
        let quad_size = cap / SLOT_RING_QUADRANTS as u64;
        if size == 0 || size > quad_size / 2 {
            return None;
        }
        let mask = align - 1;
        let mut pos = self.cursor.0.load(Ordering::Relaxed);
        loop {
            let cur_quad_abs = pos / quad_size;
            let cur_quad = (cur_quad_abs as usize) & (SLOT_RING_QUADRANTS - 1);
            let cur_off = pos % cap;
            let quad_end = (cur_quad as u64 + 1) * quad_size;
            let aligned = (cur_off + mask) & !mask;
            let (start, target_quad, target_quad_abs, next_pos) = if aligned + size <= quad_end {
                let delta = (aligned - cur_off) + size;
                (aligned, cur_quad, cur_quad_abs, pos + delta)
            } else {
                let next_quad = (cur_quad + 1) & (SLOT_RING_QUADRANTS - 1);
                let next_quad_start = next_quad as u64 * quad_size;
                let next_abs_quad = cur_quad_abs + 1;
                let next_abs = next_abs_quad * quad_size + size;
                (next_quad_start, next_quad, next_abs_quad, next_abs)
            };
            // Check target quadrant's GPU fence whenever handing out byte 0 of a quadrant.
            if start == target_quad as u64 * quad_size {
                let retire = self.quad_retire_frame[target_quad].0.load(Ordering::Acquire);
                if retire != 0 && landed_frame < retire {
                    return None;
                }
            }
            let next_quad_abs = next_pos / quad_size;
            let exited_cur_quad = next_quad_abs > cur_quad_abs;
            match self.cursor.0.compare_exchange_weak(
                pos,
                next_pos,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if exited_cur_quad {
                        self.quad_retire_frame[cur_quad]
                            .0
                            .fetch_max(cur_frame.saturating_add(1), Ordering::Release);
                        self.meta.quad_epoch.fetch_max(next_quad_abs, Ordering::Release);
                    }
                    return Some((start, target_quad_abs));
                }
                Err(actual) => pos = actual,
            }
        }
    }
}

struct SlotTableRing {
    buffer: ID3D12Resource,
    chunk_raw: usize,
    gpu: u64,
    data: *mut u8,
    cap: u64,
    guard: RingGuard,
}

// SAFETY: `ID3D12Resource` is free-threaded; `data` is a persistent write-combined
// CPU mapping handing out disjoint 16-byte-aligned slabs guarded by GPU landed-frame
// quadrant fences.
unsafe impl Send for SlotTableRing {}
unsafe impl Sync for SlotTableRing {}

static SLOT_TABLE_RING: OnceLock<Option<SlotTableRing>> = OnceLock::new();
static SLOT_TABLE_RING_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn slot_table_ring() -> Option<&'static SlotTableRing> {
    if !slot_table_ring_enabled() {
        return None;
    }
    SLOT_TABLE_RING
        .get_or_init(|| {
            let host = crate::host::host()?;
            let gpu_upload = host.gpu_upload_supported();
            let (card_mapped_ok, (buffer, data)) =
                match host.card_mapped_buffer(crate::hostmem::Pool::Bind, SLOT_TABLE_RING_BYTES) {
                    Some(made) => (true, made),
                    None => (false, host.upload_buffer(crate::hostmem::Pool::Bind, SLOT_TABLE_RING_BYTES)?),
                };
            let backing = backing_heap_name(card_mapped_ok, gpu_upload);
            tracing::info!(
                backing,
                mb = SLOT_TABLE_RING_BYTES >> 20,
                "views: SLOT_TABLES ring allocated"
            );
            // SAFETY: live resource.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let chunk_raw = buffer.as_raw() as usize;
            crate::host::name(&buffer, || format!("unified SLOT_TABLES ring (32 MiB, {backing})"));
            SLOT_TABLE_RING_CHUNK.store(chunk_raw, Ordering::Release);
            Some(SlotTableRing {
                buffer,
                chunk_raw,
                gpu,
                data,
                cap: SLOT_TABLE_RING_BYTES,
                guard: RingGuard::new(),
            })
        })
        .as_ref()
}

/// Returns the permanent `ID3D12Resource`, raw chunk identity, GPU base VA, and
/// byte width of the unified 32 MiB `SLOT_TABLES` ring.
#[inline]
pub(crate) fn slot_table_ring_resource() -> Option<(&'static ID3D12Resource, usize, u64, u64)> {
    let r = slot_table_ring()?;
    Some((&r.buffer, r.chunk_raw, r.gpu, r.cap))
}

/// Fast lock-free raw chunk pointer (`0` if uninitialized or disabled).
#[inline(always)]
pub(crate) fn slot_table_ring_chunk() -> usize {
    SLOT_TABLE_RING_CHUNK.load(Ordering::Acquire)
}

/// Fast lock-free current monotonic quadrant index of the unified `SLOT_TABLES` ring.
#[inline(always)]
pub(crate) fn slot_table_ring_current_quad() -> u64 {
    SLOT_TABLE_RING
        .get()
        .and_then(Option::as_ref)
        .map_or(0, |r| r.guard.current_quad_abs(r.cap))
}

/// Extends `quad_abs`'s GPU retirement fence to `frame::current() + 1` so an
/// older quadrant (`cur_quad - quad_abs <= 1`) can be reused zero-copy across
/// command list resets without wrap-around overwrite while this frame is in flight.
/// Returns `true` iff `quad_abs` is still safe (`cur_quad - quad_abs <= 1` AFTER
/// publishing the bumped retire frame).
#[cfg(not(feature = "diagnostics"))]
#[inline]
pub(crate) fn slot_table_ring_touch_quad(quad_abs: u64) -> bool {
    let Some(r) = SLOT_TABLE_RING.get().and_then(Option::as_ref) else {
        return false;
    };
    let cur = r.guard.current_quad_abs(r.cap);
    if cur == quad_abs {
        // Active quadrant has not exited yet; it will stamp `>= cur_frame + 1` on exit.
        return true;
    }
    if cur.saturating_sub(quad_abs) > 1 {
        return false;
    }
    let idx = (quad_abs as usize) & (SLOT_RING_QUADRANTS - 1);
    let retire = crate::frame::current().saturating_add(1);
    r.guard.quad_retire_frame[idx].0.fetch_max(retire, Ordering::SeqCst);
    // Re-verify cursor did not wrap past `quad_abs + 2` concurrently.
    let quad_size = r.cap / SLOT_RING_QUADRANTS as u64;
    let cur_after = r.guard.cursor.0.load(Ordering::SeqCst) / quad_size;
    cur_after.saturating_sub(quad_abs) <= 1
}

/// Lock-free aligned slab allocation from the unified 32 MiB `SLOT_TABLES` ring.
/// Returns `(chunk_raw, byte_offset, cpu_ptr, quad_abs)`.
#[inline]
pub(crate) fn slot_table_ring_alloc(bytes: u64, align: u64) -> Option<(usize, u64, *mut u8, u64)> {
    let r = slot_table_ring()?;
    let (offset, quad_abs) = r.guard.alloc_tls(
        r.cap,
        bytes,
        align,
        crate::frame::current(),
        crate::host::last_landed_frame(),
    )?;
    // SAFETY: `offset + bytes <= r.cap` inside the persistently mapped ring.
    let ptr = unsafe { r.data.add(offset as usize) };
    Some((r.chunk_raw, offset, ptr, quad_abs))
}

// ============================================================================
// FN2-GFX.3 / FN2-ARC.2: Persistent 1:1 SM 6.6 Bindless Heap Slot Table
// (Pure table implementation extracted into `crates/larp-bindless`.)
// ============================================================================

pub use larp_bindless::{BorrowTracker, ShardedPersistentBindlessTable};

/// Global lock-free-read, 64-shard persistent 1:1 SM 6.6 bindless index bridge
/// shared by `grc_flush` and `descriptor` (zero per-draw global mutex contention).
#[inline]
pub fn persistent_bindless_table() -> &'static ShardedPersistentBindlessTable {
    static TABLE: OnceLock<ShardedPersistentBindlessTable> = OnceLock::new();
    TABLE.get_or_init(ShardedPersistentBindlessTable::new)
}

/// Global 120-frame scratch-slot borrow cooldown tracker (`CoinTosser` `places.rs`).
#[inline]
pub fn persistent_borrow_tracker() -> &'static BorrowTracker {
    static BORROWS: OnceLock<BorrowTracker> = OnceLock::new();
    BORROWS.get_or_init(|| BorrowTracker::new(VIRTUAL_VIEWS_MAX))
}

/// Returns `true` when Step B direct SM 6.6 bindless + native `grcContext::Flush`
/// is live with warm/cold `DirectBindingManifest`s so direct-manifest draws bypass
/// legacy `IndirectionTable` / `SLOT_TABLES` descriptor translation overhead.
#[inline(always)]
pub(crate) fn direct_bindless_bypass_ready() -> bool {
    crate::grc_flush::direct_manifest_fast_path_active()
}

/// Lock-free Stage 0 count of live persistent 1:1 SM 6.6 bindless slots.
#[inline(always)]
pub fn persistent_bindless_slot_count() -> u64 {
    persistent_bindless_table().slot_count_u64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Arc;

    #[test]
    fn indirection_remaps_above_phys_cap_and_lazy_stays_null() {
        let tbl = IndirectionTable::new_mock(1_245_184, 64, 770_622);
        // Unmapped virtual slots read `title_null` with zero physical slots consumed.
        assert_eq!(tbl.read_gpu_entry(0), 770_622);
        assert_eq!(tbl.read_gpu_entry(1_245_183), 770_622);
        assert_eq!(tbl.live_phys(), 0);
        assert_eq!(tbl.lookup(1_100_000), None);

        // Allocate virtual slots far above physical cap `64`.
        for k in 0..64u32 {
            let virt = 1_000_000 + k * 7;
            let (phys, fresh) = tbl.alloc_phys(virt).expect("phys slot");
            assert!(fresh);
            assert!(phys < 64);
            // Not yet published until `publish()` runs!
            assert_eq!(tbl.read_gpu_entry(virt), 770_622);
            tbl.publish(virt, phys);
            assert_eq!(tbl.read_gpu_entry(virt), phys);
            assert_eq!(tbl.lookup(virt), Some(phys));
            assert_eq!(tbl.reverse(phys), Some(virt));
            // Re-allocating the same virtual slot returns the same physical slot.
            assert_eq!(tbl.alloc_phys(virt), Some((phys, false)));
        }
        assert_eq!(tbl.live_phys(), 64);
        // Physical heap full -> clean `None`, virtual slot stays `title_null`.
        assert_eq!(tbl.alloc_phys(1_245_183), None);
        assert_eq!(tbl.read_gpu_entry(1_245_183), 770_622);
    }

    #[test]
    fn indirection_quarantine_prevents_uaf_until_frame_lands() {
        let tbl = IndirectionTable::new_mock(256, 2, 770_622);
        let (p0, _) = tbl.alloc_phys(10).unwrap();
        tbl.publish(10, p0);
        let (p1, _) = tbl.alloc_phys(200).unwrap();
        tbl.publish(200, p1);
        assert_eq!(tbl.alloc_phys(201), None);

        // Retire virtual slot 10 at frame 5 -> CPU shadow unmaps immediately,
        // while WC `data[10]` MUST keep `p0` until Phase-1 (`5 + 6 = 11`) lands!
        assert_eq!(tbl.retire(10, 5), Some(p0));
        assert_eq!(tbl.read_gpu_entry(10), p0);
        assert_eq!(tbl.lookup(10), None);
        assert_eq!(tbl.reverse(p0), None);

        let mut reclaimed = Vec::new();
        assert_eq!(tbl.drain_quarantine_at(10, 11, |p| reclaimed.push(p)), 0);
        assert_eq!(tbl.read_gpu_entry(10), p0);
        assert!(reclaimed.is_empty());
        assert_eq!(tbl.alloc_phys(201), None);

        // Once frame 11 lands (cur_frame = 12), Phase-1 writes `title_null` to
        // WC `data[10]` and promotes `p0` into Phase-2 until frame `12 + 6 = 18`.
        assert_eq!(tbl.drain_quarantine_at(11, 12, |p| reclaimed.push(p)), 0);
        assert_eq!(tbl.read_gpu_entry(10), 770_622);
        assert!(reclaimed.is_empty());
        assert_eq!(tbl.alloc_phys(201), None);
        assert_eq!(tbl.drain_quarantine_at(17, 17, |p| reclaimed.push(p)), 0);
        assert!(reclaimed.is_empty());
        assert_eq!(tbl.alloc_phys(201), None);

        // Once Phase-2 frame 18 lands, `p0` is reclaimed and reused for virtual slot 201!
        assert_eq!(tbl.drain_quarantine_at(18, 18, |p| reclaimed.push(p)), 1);
        assert_eq!(reclaimed, vec![p0]);
        let (reused, fresh) = tbl.alloc_phys(201).unwrap();
        assert!(fresh);
        assert_eq!(reused, p0);
        tbl.publish(201, reused);
        assert_eq!(tbl.read_gpu_entry(201), p0);
    }

    #[test]
    fn indirection_republish_before_unmap_does_not_clobber_new_entry() {
        let tbl = IndirectionTable::new_mock(256, 4, 770_622);
        let (p0, _) = tbl.alloc_phys(10).unwrap();
        tbl.publish(10, p0);
        assert_eq!(tbl.retire(10, 5), Some(p0));

        // Republish virtual slot 10 to a fresh physical slot before Phase-1 matures.
        let (p1, fresh) = tbl.alloc_phys(10).unwrap();
        assert!(fresh);
        assert_ne!(p1, p0);
        tbl.publish(10, p1);
        assert_eq!(tbl.read_gpu_entry(10), p1);

        // When Phase-1 matures for `p0`, it MUST NOT overwrite `data[10]` with `title_null`.
        let mut reclaimed = Vec::new();
        assert_eq!(tbl.drain_quarantine_at(11, 12, |p| reclaimed.push(p)), 0);
        assert_eq!(tbl.lookup(10), Some(p1));
        assert_eq!(tbl.read_gpu_entry(10), p1);
        assert!(reclaimed.is_empty());

        // Phase-2 reclaims only `p0`, leaving `p1` live.
        assert_eq!(tbl.drain_quarantine_at(18, 18, |p| reclaimed.push(p)), 1);
        assert_eq!(reclaimed, vec![p0]);
        assert_eq!(tbl.lookup(10), Some(p1));
        assert_eq!(tbl.read_gpu_entry(10), p1);
    }

    #[test]
    fn indirection_discard_unpublished_reuses_slot_without_quarantine_or_leak() {
        let tbl = IndirectionTable::new_mock(256, 2, 770_622);
        let (p0, fresh0) = tbl.alloc_phys(10).unwrap();
        assert!(fresh0);
        assert_eq!(tbl.live_phys(), 1);
        assert_eq!(tbl.read_gpu_entry(10), 770_622);

        // Discarding an unpublished slot immediately frees it with zero quarantine
        // and leaves `data[10]` at `title_null`.
        tbl.discard_unpublished(p0);
        assert_eq!(tbl.live_phys(), 0);
        assert_eq!(tbl.quarantine_len(), 0);
        assert_eq!(tbl.lookup(10), None);
        assert_eq!(tbl.read_gpu_entry(10), 770_622);

        // Both physical slots remain allocatable with no leak.
        let (p1, fresh1) = tbl.alloc_phys(20).unwrap();
        let (p2, fresh2) = tbl.alloc_phys(21).unwrap();
        assert!(fresh1 && fresh2 && p1 != p2);
        assert_eq!(tbl.live_phys(), 2);
        assert_eq!(tbl.alloc_phys(22), None);
    }

    #[test]
    fn drain_quarantine_capped_batch_reclaims_in_order_and_respects_cap() {
        let tbl = IndirectionTable::new_mock(64, 4, 999);
        let mut slots = Vec::new();
        for v in 0..4u32 {
            let (p, fresh) = tbl.alloc_phys(v).unwrap();
            assert!(fresh);
            tbl.publish(v, p);
            slots.push(p);
            assert_eq!(tbl.retire(v, 10 + u64::from(v)), Some(p));
        }
        let mut batches = Vec::new();
        // Frame 17 lands Phase-1 for slots 0 & 1 (unmap_frame 16 and 17); cap=1 promotes only slot 0.
        let n0 = tbl.drain_quarantine_capped_batch_at(17, 18, 1, |b| batches.push(b.to_vec()));
        assert_eq!(n0, 0);
        assert_eq!(tbl.read_gpu_entry(0), 999);
        assert_eq!(tbl.read_gpu_entry(1), slots[1]);
        assert!(tbl.has_drainable_quarantine(17));
        // Promoting the rest at frame 19 unmaps slots 1..=3 into Phase-2 (due frame 26).
        let n0b = tbl.drain_quarantine_capped_batch_at(19, 20, 8, |b| batches.push(b.to_vec()));
        assert_eq!(n0b, 0);
        assert_eq!(tbl.read_gpu_entry(1), 999);
        assert_eq!(tbl.read_gpu_entry(2), 999);
        assert_eq!(tbl.read_gpu_entry(3), 999);
        assert!(batches.is_empty());
        assert!(!tbl.has_drainable_quarantine(23));
        // Frame 24 lands slot 0 (reclaim_frame 18+6=24), then frame 26 lands slots 1..=3.
        let n1 = tbl.drain_quarantine_capped_batch_at(24, 24, 1, |b| batches.push(b.to_vec()));
        assert_eq!(n1, 1);
        assert_eq!(batches, vec![vec![slots[0]]]);
        assert!(!tbl.has_drainable_quarantine(25));
        let n2 = tbl.drain_quarantine_capped_batch_at(26, 26, 8, |b| batches.push(b.to_vec()));
        assert_eq!(n2, 3);
        assert_eq!(batches[1], vec![slots[1], slots[2], slots[3]]);
        assert_eq!(tbl.quarantine_len(), 0);
        assert!(!tbl.has_drainable_quarantine(100));
    }

    #[test]
    fn persistent_bindless_bridge_is_sharded_lock_free_with_all_four_invariants() {
        use larp_bindless::BindlessHeapKind;
        let tbl = persistent_bindless_table();
        let addr = 0xDEAD_0001_0000_u64;
        let view_a = 0xBEEF_0000_0001_u64;
        let view_b = 0xBEEF_0000_0002_u64;
        let s1 = tbl
            .get_or_assign_for_object(view_a, BindlessHeapKind::Resource, 500_001, addr, 1, 10)
            .expect("assign slot 500_001");
        assert_eq!(tbl.lookup_slot(view_a), Some(500_001));
        assert_eq!(tbl.lookup_slot_checked(view_a, s1.generation), Some(500_001));
        assert!(persistent_bindless_slot_count() >= 1);

        // Quarantined release holds slot for 6 frames before reuse.
        // Flush any stale quarantined slots left by earlier unit tests before frame 1_000.
        let _ = tbl.reclaim_quarantined(999);
        let _ = tbl
            .release_quarantined(view_a, 1_000)
            .expect("release quarantined");
        assert_eq!(tbl.lookup_slot(view_a), None);
        assert!(
            tbl.get_or_assign_for_object(view_b, BindlessHeapKind::Resource, 500_001, addr, 2, 11)
                .is_none()
        );
        assert_eq!(tbl.reclaim_quarantined(1_005), 0);
        let _ = tbl.reclaim_quarantined(1_006);
        let s2 = tbl
            .get_or_assign_for_object(view_b, BindlessHeapKind::Resource, 500_001, addr, 2, 11)
            .expect("reclaimed slot 500_001 reusable after 6 frames");
        assert_ne!(s2.generation, s1.generation);
        let (fb, used_fb) = tbl.resolve_or_null_rt(view_b, s1.generation, addr, 4);
        assert!(used_fb);
        assert!(tbl.null_rt_slots().is_fallback_slot(fb));
        let _ = tbl.release(view_b);

        // Borrow tracker enforces 120-frame cooldown on the global tracker.
        let bt = persistent_borrow_tracker();
        let h1 = larp_bindless::hash_descriptor_words(&[1, 2, 3, 4]);
        let h2 = larp_bindless::hash_descriptor_words(&[5, 6, 7, 8]);
        assert!(bt.on_lender_written(900_000, h1).is_empty());
        assert_eq!(bt.try_borrow(900_001, 900_000, h1), Some(true));
        assert_eq!(bt.on_lender_written(900_000, h2), vec![900_001]);
        bt.own(900_001);
        assert_eq!(bt.try_borrow(900_001, 900_000, h2), None);
    }

    #[test]
    fn indirection_quarantine_drains_and_reuses_all_without_saturation() {
        let tbl = IndirectionTable::new_mock(256, 32, 770_622);
        // Fill the physical heap completely and retire every slot at frame 10.
        for v in 0..32u32 {
            let (phys, fresh) = tbl.alloc_phys(v).unwrap();
            assert!(fresh);
            tbl.publish(v, phys);
        }
        assert_eq!(tbl.live_phys(), 32);
        assert_eq!(tbl.try_alloc_phys(100, false), None);

        for v in 0..32u32 {
            assert!(tbl.retire(v, 10).is_some());
        }
        assert!(!tbl.has_drainable_quarantine(15));
        assert_eq!(tbl.drain_quarantine_capped_at(15, 16, 8, |_| {}), 0);
        assert_eq!(tbl.try_alloc_phys(100, false), None);

        // Phase-1 matures at frame `10 + 6 = 16`, unmapping WC entries in capped batches.
        assert!(tbl.has_drainable_quarantine(16));
        assert_eq!(tbl.free_phys_slots(), 0);
        assert_eq!(tbl.quarantine_len(), 32);
        for _step in 0..4 {
            assert_eq!(tbl.drain_quarantine_capped_at(16, 17, 8, |_| {}), 0);
        }
        for v in 0..32u32 {
            assert_eq!(tbl.read_gpu_entry(v), 770_622);
        }
        assert!(!tbl.has_drainable_quarantine(22));
        assert_eq!(tbl.quarantine_len(), 32);

        // Phase-2 matures at frame `17 + 6 = 23`; capped drains reclaim all 32 slots cleanly.
        assert!(tbl.has_drainable_quarantine(23));
        let mut reclaimed = HashSet::new();
        for step in 0..4 {
            let n = tbl.drain_quarantine_capped_at(23, 23, 8, |p| {
                assert!(reclaimed.insert(p), "double-reclaimed physical slot {p}");
            });
            assert_eq!(n, 8);
            let done = (step + 1) * 8;
            assert_eq!(tbl.free_phys_slots(), done);
            assert_eq!(tbl.quarantine_len(), 32 - done);
            assert_eq!(tbl.has_drainable_quarantine(23), done < 32);
        }
        assert_eq!(reclaimed.len(), 32);
        assert!(!tbl.has_drainable_quarantine(23));
        assert_eq!(tbl.quarantine_len.load(Ordering::Acquire), 0);
        assert_eq!(tbl.quarantine_front_frame.load(Ordering::Acquire), u64::MAX);
        assert_eq!(tbl.live_phys(), 0);

        // Every quarantined slot is reusable for new virtual slots with zero saturation.
        let mut reused = HashSet::new();
        for v in 100..132u32 {
            let (phys, fresh) = tbl.try_alloc_phys(v, false).expect("no saturation after drain");
            assert!(fresh);
            assert!(reused.insert(phys), "duplicate reused physical slot {phys}");
            tbl.publish(v, phys);
            assert_eq!(tbl.read_gpu_entry(v), phys);
        }
        assert_eq!(reused.len(), 32);
    }

    #[test]
    fn indirection_16_shard_freelist_concurrent_stress() {
        let tbl = Arc::new(IndirectionTable::new_mock(4096, 512, 770_622));
        let mut handles = Vec::new();
        for tid in 0..8u32 {
            let t = Arc::clone(&tbl);
            handles.push(std::thread::spawn(move || {
                for round in 0..250u32 {
                    let base = tid * 64;
                    let mut owned = Vec::with_capacity(16);
                    for j in 0..16u32 {
                        let virt = base + j;
                        if let Some((phys, _)) = t.alloc_phys(virt) {
                            t.publish(virt, phys);
                            owned.push((virt, phys));
                        }
                    }
                    for (virt, phys) in owned {
                        assert_eq!(t.lookup(virt), Some(phys));
                        assert_eq!(t.retire(virt, u64::from(round)), Some(phys));
                    }
                    t.drain_quarantine_at(u64::from(round) + 1, u64::from(round) + 1, |_| {});
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        tbl.drain_quarantine_at(u64::MAX, u64::MAX, |_| {});
        tbl.drain_quarantine_at(u64::MAX, u64::MAX, |_| {});
        assert_eq!(tbl.live_phys(), 0);

        // Verify all 512 physical slots can be freshly allocated with zero duplicates.
        let mut seen = HashSet::new();
        for v in 0..512u32 {
            let (p, _) = tbl.alloc_phys(v).expect("no lost physical slots");
            assert!(seen.insert(p), "duplicate physical slot {p}");
        }
        assert_eq!(seen.len(), 512);
    }

    #[test]
    fn indirection_sentinel_slot_maps_oob_to_title_null() {
        let tbl = IndirectionTable::new_mock(4096, 512, 770_622);
        // Sentinel lives at virtual index `virtual_count` (`4096`), so GPU shader clamp
        // `UMin(virt, VIRTUAL_VIEWS_MAX)` reads `title_null` instead of physical slot 0.
        assert_eq!(tbl.byte_width(), (4096 + 1) * 4);
        assert!(tbl.buffer().is_none());
        assert_eq!(tbl.gpu(), 0);
        assert_eq!(tbl.title_null(), 770_622);
        let sentinel = unsafe { *tbl.data.add(4096) };
        assert_eq!(sentinel, 770_622);
        let slot0 = unsafe { *tbl.data.add(0) };
        assert_eq!(slot0, 770_622);
    }

    #[test]
    fn slot_ring_guard_enforces_quadrant_fences_and_alignment() {
        let g = RingGuard::new();
        let cap = 4 * 4096; // 4 quadrants × 4 KiB
        // Fill quadrants 0, 1, 2, 3 at frames 10..13 (with landed = 9).
        let (o0, q0) = g.alloc_with(cap, 2048, 16, 10, 9).unwrap();
        assert_eq!((o0, q0), (0, 0));
        let (o1, q1) = g.alloc_with(cap, 2048, 16, 10, 9).unwrap();
        assert_eq!((o1, q1), (2048, 0));
        // Next alloc rolls into quadrant 1 -> stamps quad 0 retire = 11.
        let (o2, q2) = g.alloc_with(cap, 2048, 16, 10, 9).unwrap();
        assert_eq!((o2, q2), (4096, 1));
        assert_eq!(g.current_quad_abs(cap), 1);
        let (_, q3) = g.alloc_with(cap, 2048, 16, 11, 9).unwrap();
        assert_eq!(q3, 1);
        let (_, q4) = g.alloc_with(cap, 2048, 16, 11, 9).unwrap();
        assert_eq!(q4, 2);
        let (_, q5) = g.alloc_with(cap, 2048, 16, 11, 9).unwrap();
        assert_eq!(q5, 2);
        let (_, q6) = g.alloc_with(cap, 2048, 16, 12, 9).unwrap();
        assert_eq!(q6, 3);
        let (_, q7) = g.alloc_with(cap, 2048, 16, 12, 9).unwrap();
        assert_eq!(q7, 3);
        // Wrapping back to quadrant 0 while landed=10 < retire=11 must fail cleanly!
        assert!(g.alloc_with(cap, 2048, 16, 13, 10).is_none());
        // Once landed=11 >= retire=11, quadrant 0 opens at quad_abs=4!
        let (o8, q8) = g.alloc_with(cap, 2048, 16, 13, 11).unwrap();
        assert_eq!((o8, q8), (0, 4));
    }

    #[test]
    fn slot_ring_tls_chunk_carving_concurrent_and_epoch_rollover() {
        let cap = 4 * (1 << 20); // 4 × 1 MiB quadrants -> 64 KiB TLS chunks
        let g = Arc::new(RingGuard::new());
        let threads = 8usize;
        let per_thread = 64usize;
        let alloc_size = 512u64;
        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let g = Arc::clone(&g);
                std::thread::spawn(move || {
                    let align = [16u64, 32, 64, 128][tid & 3];
                    let mut spans = Vec::with_capacity(per_thread);
                    for _ in 0..per_thread {
                        let (off, quad) = g.alloc_tls(cap, alloc_size, align, 1, 0).expect("tls alloc");
                        assert_eq!(off & (align - 1), 0, "misaligned offset {off} for align {align}");
                        assert_eq!(quad, 0);
                        assert!(off + alloc_size <= cap);
                        spans.push((off, off + alloc_size));
                    }
                    spans
                })
            })
            .collect();
        let mut all: Vec<(u64, u64)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_unstable();
        for w in all.windows(2) {
            assert!(w[0].1 <= w[1].0, "overlapping TLS ring spans: {:?} vs {:?}", w[0], w[1]);
        }
        // Each thread carved exactly one 64 KiB chunk (32 KiB used < 64 KiB).
        assert_eq!(g.cursor.0.load(Ordering::Acquire), (threads as u64) * TLS_RING_CHUNK_BYTES);

        // Single-thread chunk reuse within the same frame/epoch does not move `cursor`.
        let (a0, q0) = g.alloc_tls(cap, 256, 16, 1, 0).unwrap();
        let after_first = g.cursor.0.load(Ordering::Acquire);
        let (a1, q1) = g.alloc_tls(cap, 256, 16, 1, 0).unwrap();
        assert_eq!((a1, q1), (a0 + 256, q0));
        assert_eq!(g.cursor.0.load(Ordering::Acquire), after_first);

        // Frame advance invalidates the cached TLS chunk and carves a fresh 64 KiB chunk.
        let (b0, _) = g.alloc_tls(cap, 256, 16, 2, 1).unwrap();
        assert_eq!(b0, after_first);
        let after_frame = g.cursor.0.load(Ordering::Acquire);
        assert_eq!(after_frame, after_first + TLS_RING_CHUNK_BYTES);

        // Explicit epoch rollover invalidates the cached TLS chunk within the same frame.
        g.bump_epoch();
        let (c0, _) = g.alloc_tls(cap, 256, 16, 2, 1).unwrap();
        assert_eq!(c0, after_frame);
        let after_epoch = g.cursor.0.load(Ordering::Acquire);
        assert_eq!(after_epoch, after_frame + TLS_RING_CHUNK_BYTES);

        // Quadrant rollover by another allocation invalidates stale quad-0 TLS chunk.
        while g.current_quad_abs(cap) == 0 {
            let _ = g.alloc_with(cap, TLS_RING_CHUNK_BYTES * 4, 16, 2, 1).unwrap();
        }
        let (_, q_next) = g.alloc_tls(cap, 256, 16, 2, 1).unwrap();
        assert_eq!(q_next, 1);

        // Requests >= 64 KiB bypass TLS without discarding the cached chunk's tail.
        let before_big = g.cursor.0.load(Ordering::Acquire);
        let (big, q_big) = g.alloc_tls(cap, TLS_RING_CHUNK_BYTES, 16, 2, 1).unwrap();
        assert_eq!((big, q_big), (before_big, 1));
        assert_eq!(g.cursor.0.load(Ordering::Acquire), before_big + TLS_RING_CHUNK_BYTES);
        let (tail, q_tail) = g.alloc_tls(cap, 256, 16, 2, 1).unwrap();
        assert_eq!(q_tail, 1);
        assert!(tail < big, "64 KiB bypass must preserve existing TLS chunk tail");
        assert_eq!(g.cursor.0.load(Ordering::Acquire), before_big + TLS_RING_CHUNK_BYTES);
    }

    #[test]
    fn backing_heap_name_distinguishes_gpu_upload_cvv_and_upload_fallback() {
        assert_eq!(backing_heap_name(true, true), "GPU_UPLOAD");
        assert_eq!(backing_heap_name(true, false), "NVAPI CVV");
        assert_eq!(backing_heap_name(false, true), "UPLOAD (system-RAM fallback)");
        assert_eq!(backing_heap_name(false, false), "UPLOAD (system-RAM fallback)");
    }

    #[test]
    fn indirection_gate_blocks_half_bypass_and_allows_paired_sm66_native() {
        assert!(parse_indirection_table_env(None));
        assert!(parse_indirection_table_env(Some("1")));
        assert!(!parse_indirection_table_env(Some("0")));
        assert!(!parse_indirection_table_env(Some(" OFF ")));
        assert!(!parse_indirection_table_env(Some("false")));
        assert!(!parse_indirection_table_env(Some("No")));

        // (a) `LARP_VERIFY_FLUSH=1` (`boot_native=false`) + `LARP_INDIRECTION_TABLE=0`
        // + `LARP_DIRECT_SM66_BINDLESS=1` forces `indirection_enabled = true`.
        assert_eq!(
            eval_indirection_table_enabled(false, false, true, true, true, Some(true)),
            Some(true)
        );
        assert_eq!(
            eval_indirection_table_enabled(false, false, true, true, true, None),
            Some(true)
        );
        // Any missing paired SM 6.6 gate keeps indirection ON.
        assert_eq!(
            eval_indirection_table_enabled(false, true, false, true, true, Some(true)),
            Some(true)
        );
        assert_eq!(
            eval_indirection_table_enabled(false, true, true, false, true, Some(true)),
            Some(true)
        );
        assert_eq!(
            eval_indirection_table_enabled(false, true, true, true, false, Some(true)),
            Some(true)
        );
        assert_eq!(
            eval_indirection_table_enabled(true, true, true, true, true, Some(true)),
            Some(true)
        );
        // Unknown SM 6.6 capability with all static gates armed stays undecided (`None`).
        assert_eq!(
            eval_indirection_table_enabled(false, true, true, true, true, None),
            None
        );
        // (b) `FlushMode::Native` + all SM 6.6 flags + `sm66_capable=true` allows disabling.
        assert_eq!(
            eval_indirection_table_enabled(false, true, true, true, true, Some(true)),
            Some(false)
        );
        // (c) `sm66_capable=false` forces `indirection_enabled = true`.
        assert_eq!(
            eval_indirection_table_enabled(false, true, true, true, true, Some(false)),
            Some(true)
        );
        // (d) Capped heaps (`770,622 < 1,245,184`) keep `IndirectionTable` ON even when
        // SM 6.6 + all flags are armed; unknown heap cap stays undecided (`None`).
        assert_eq!(
            eval_indirection_table_for_heap(false, true, true, true, true, Some(true), Some(true)),
            Some(true)
        );
        assert_eq!(
            eval_indirection_table_for_heap(false, true, true, true, true, Some(true), None),
            None
        );
        assert_eq!(
            eval_indirection_table_for_heap(false, true, true, true, true, Some(true), Some(false)),
            Some(false)
        );
    }
}
