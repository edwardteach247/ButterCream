//! `V3-4.1`: Virtualized Bindless `IndirectionTable` (`4.75 MiB` ReBAR `GPU_UPLOAD`,
//! 16-shard ABA-safe lock-free physical slot freelist + GPU frame quarantine) AND
//! Unified `32 MiB` ReBAR `SlotTableRing` (`4 × 8 MiB` quadrants for `SLOT_TABLES`,
//! eliminating per-list `Scratch` chunk churn & MDEI `FALLBACK_TABLE` breaks).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

/// Maximum virtual title view slots supported by the `4.75 MiB` ReBAR
/// `IndirectionTable` (`1,245,184 × 4 B = 4,980,736 B`; strictly `<= SLOT_STRIDES_COUNT`).
pub(crate) const VIRTUAL_VIEWS_MAX: u32 = 1_245_184;

/// Sentinel for an unmapped virtual or physical slot in CPU shadow tables.
pub(crate) const UNMAPPED: u32 = u32::MAX;

/// Empty sentinel for the 16-shard lock-free Treiber freelist.
const FREE_EMPTY: u32 = u32::MAX;

/// Number of cache-line-padded freelist shards (`virt & 15`).
const FREELIST_SHARDS: usize = 16;

/// `LARP_INDIRECTION_TABLE` (default ON since Wave C `V4-C3`; set `0`/`off` to
/// fall back to direct `ResourceDescriptorHeap[virt]` indexing). Eliminates the
/// 474,562 truncated NVIDIA slots above `PORTABLE_VIEWS` while saving ~354 MiB
/// VRAM and ~568 MB private commit.
#[inline(always)]
pub(crate) fn indirection_table_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = !std::env::var("LARP_INDIRECTION_TABLE").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            if on {
                tracing::info!(
                    virtual_max = VIRTUAL_VIEWS_MAX,
                    "views: 4.75 MiB ReBAR IndirectionTable enabled (default ON; LARP_INDIRECTION_TABLE=0 disables)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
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

/// Lock-free virtual-to-physical bindless descriptor indirection table backed
/// by a `4.75 MiB` ReBAR `GPU_UPLOAD` buffer (`IndirectionTable[virt] = phys`).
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
    uav_capable: bool,
    /// When `true` (only while `LARP_DESC_PATCHER_SKIP_CPU_MIRROR=1`,
    /// `uav_capable == true`, and the GPU patcher is active and healthy),
    /// `publish`/`retire` skip per-slot CPU `write_volatile` writes into `data`
    /// and let `patcher.hlsl` perform coalesced GPU scatter writes.
    skip_cpu_mirror: AtomicBool,
    /// Set on `MirrorDirtyRing` overflow, heap reset/recreation, or patcher
    /// staging failure; cleared only after an atomic full-sync upload completes.
    needs_full_sync: AtomicBool,
    /// Exclusive upper bound of virtual slots ever published/retired (`<= virtual_count`),
    /// bounding overflow full-sync recovery to the active slot prefix.
    dirty_high_water: AtomicU32,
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
    /// Mandatory GPU frame quarantine: `(phys, retire_frame)` cannot enter the
    /// freelist until `host::last_landed_frame() >= retire_frame`.
    quarantine: Mutex<VecDeque<(u32, u64)>>,
    quarantine_len: AtomicU32,
    /// `retire_frame` of the front quarantine entry (`u64::MAX` when empty) for
    /// lock-free skip checks on `drain_quarantine*` and saturation retries.
    quarantine_front_frame: AtomicU64,
    live_phys: AtomicU32,
    overflows: AtomicU64,
}

// SAFETY: `ID3D12Resource` is free-threaded; `data` points to a persistently
// mapped buffer valid for the lifetime of `IndirectionTable` where each dword
// `data[virt]` is written atomically/volatile under `made_locks[virt & 63]`
// and read concurrently by GPU waves; all CPU shadows are atomic or mutex-guarded.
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
        let patcher_v2 = super::mirror::gpu_desc_patcher_v2_enabled();
        let want_uav = super::mirror::gpu_desc_patcher_enabled()
            && (super::mirror::desc_patcher_skip_cpu_mirror_enabled() || patcher_v2);
        let ((buffer, raw_ptr), uav_capable) =
            match host.card_mapped_buffer_as(crate::hostmem::Pool::Bind, bytes, want_uav) {
                Some(made) => (made, want_uav),
                None if want_uav => {
                    if patcher_v2 {
                        super::mirror::patcher::note_v2_fallback();
                        tracing::info!(
                            "views: IndirectionTable ReBAR UAV unavailable for patcher_v2; falling back to non-UAV buffer"
                        );
                    }
                    match host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes) {
                        Some(made) => (made, false),
                        None => (host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?, false),
                    }
                }
                None => (host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?, false),
            };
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
            uav_capable,
            skip_cpu_mirror: AtomicBool::new(false),
            needs_full_sync: AtomicBool::new(false),
            dirty_high_water: AtomicU32::new(0),
            virt_to_phys: (0..virtual_count as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_to_virt: (0..phys_cap as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_next: AtomicU32::new(0),
            shards: [const { FreelistShard::new() }; FREELIST_SHARDS],
            next_free: (0..phys_cap as usize).map(|_| AtomicU32::new(FREE_EMPTY)).collect(),
            quarantine: Mutex::new(VecDeque::new()),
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
            uav_capable: false,
            skip_cpu_mirror: AtomicBool::new(false),
            needs_full_sync: AtomicBool::new(false),
            dirty_high_water: AtomicU32::new(0),
            virt_to_phys: (0..virtual_count as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_to_virt: (0..phys_cap as usize).map(|_| AtomicU32::new(UNMAPPED)).collect(),
            phys_next: AtomicU32::new(0),
            shards: [const { FreelistShard::new() }; FREELIST_SHARDS],
            next_free: (0..phys_cap as usize).map(|_| AtomicU32::new(FREE_EMPTY)).collect(),
            quarantine: Mutex::new(VecDeque::new()),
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

    #[inline(always)]
    pub(crate) fn title_null(&self) -> u32 {
        self.title_null
    }

    #[inline(always)]
    pub(crate) fn is_uav_capable(&self) -> bool {
        self.uav_capable
    }

    /// Enables skipping redundant CPU `write_volatile` writes into `data` when
    /// backed by a UAV-capable GPU buffer. Returns `true` iff enabled.
    #[inline]
    pub(crate) fn enable_skip_cpu_mirror(&self) -> bool {
        if !self.uav_capable {
            return false;
        }
        self.skip_cpu_mirror.store(true, Ordering::Release);
        true
    }

    /// Enables or disables skipping CPU `write_volatile` mirror writes.
    /// Turning on is ignored unless `is_uav_capable()` is true.
    #[inline]
    pub(crate) fn set_skip_cpu_mirror(&self, skip: bool) {
        if skip && !self.uav_capable {
            return;
        }
        self.skip_cpu_mirror.store(skip, Ordering::Release);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn set_skip_cpu_mirror_for_test(&self, skip: bool) {
        self.skip_cpu_mirror.store(skip, Ordering::Release);
    }

    #[inline(always)]
    pub(crate) fn skip_cpu_mirror(&self) -> bool {
        self.skip_cpu_mirror.load(Ordering::Acquire)
    }

    /// Marks this table as requiring an atomic full-sync upload before the next draw
    /// (e.g. after `MirrorDirtyRing` overflow, heap reset/recreation, or encode failure).
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn request_full_sync(&self) {
        self.needs_full_sync.store(true, Ordering::Release);
    }

    #[inline(always)]
    pub(crate) fn needs_full_sync(&self) -> bool {
        self.needs_full_sync.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub(crate) fn take_full_sync(&self) -> bool {
        self.needs_full_sync.swap(false, Ordering::AcqRel)
    }

    /// Exclusive upper bound of virtual slots ever published or retired (`<= virtual_count`).
    #[inline(always)]
    pub(crate) fn active_sync_count(&self) -> u32 {
        self.dirty_high_water
            .load(Ordering::Acquire)
            .min(self.virtual_count)
    }

    /// Copies the authoritative CPU shadow `virt_to_phys[0..count]` into `dst`,
    /// mapping `UNMAPPED` to `title_null` and re-asserting the permanent sentinel
    /// at index `virtual_count` when `dst` covers it.
    pub(crate) fn fill_full_sync_slice(&self, dst: &mut [u32], count: u32) {
        let n = (count.min(self.virtual_count) as usize).min(dst.len());
        for (i, out) in dst.iter_mut().take(n).enumerate() {
            let p = self.virt_to_phys[i].load(Ordering::Acquire);
            *out = if p == UNMAPPED { self.title_null } else { p };
        }
        if dst.len() > self.virtual_count as usize {
            dst[self.virtual_count as usize] = self.title_null;
        }
    }

    /// Synchronous fallback full-sync directly into `self.data` (also used in
    /// headless unit tests when GPU `CopyBufferRegion` staging is unavailable).
    /// Returns the number of active virtual slots synchronized.
    pub(crate) fn full_sync_to_mapped(&self) -> u32 {
        let n = self.active_sync_count();
        for i in 0..n as usize {
            let p = self.virt_to_phys[i].load(Ordering::Acquire);
            let val = if p == UNMAPPED { self.title_null } else { p };
            // SAFETY: `i < n <= virtual_count`, single aligned dword write.
            unsafe { self.data.add(i).write_volatile(val) };
        }
        // SAFETY: `data` holds `virtual_count + 1` dwords; keep sentinel pinned to `title_null`.
        unsafe {
            self.data
                .add(self.virtual_count as usize)
                .write_volatile(self.title_null)
        };
        n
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
                    self.live_phys.fetch_add(1, Ordering::Relaxed);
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
                self.live_phys.fetch_add(1, Ordering::Relaxed);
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

    /// Publishes `IndirectionTable[virt] = phys` AFTER the physical descriptor,
    /// stride, shift, and `kept` reference are fully initialized.
    #[inline]
    pub(crate) fn publish(&self, virt: u32, phys: u32) {
        debug_assert!(virt < self.virtual_count && phys < self.phys_cap);
        self.phys_to_virt[phys as usize].store(virt, Ordering::Release);
        self.virt_to_phys[virt as usize].store(phys, Ordering::Release);
        self.dirty_high_water
            .fetch_max(virt.saturating_add(1).min(self.virtual_count), Ordering::Release);
        if !self.skip_cpu_mirror.load(Ordering::Acquire) {
            // SAFETY: `virt < virtual_count`, write-combined/mapped single dword write.
            unsafe { self.data.add(virt as usize).write_volatile(phys) };
        } else {
            super::mirror::patcher::note_cpu_write_skipped();
        }
    }

    /// Unmaps `virt` back to `title_null` immediately and places its physical
    /// slot into the GPU frame quarantine until `cur_frame + 1` has landed.
    pub(crate) fn retire(&self, virt: u32, cur_frame: u64) -> Option<u32> {
        let slot = self.virt_to_phys.get(virt as usize)?;
        let phys = slot.swap(UNMAPPED, Ordering::AcqRel);
        if phys == UNMAPPED {
            return None;
        }
        self.dirty_high_water
            .fetch_max(virt.saturating_add(1).min(self.virtual_count), Ordering::Release);
        if !self.skip_cpu_mirror.load(Ordering::Acquire) {
            // SAFETY: `virt < virtual_count`; point GPU waves at `title_null` immediately.
            unsafe { self.data.add(virt as usize).write_volatile(self.title_null) };
        } else {
            super::mirror::patcher::note_cpu_write_skipped();
        }
        self.phys_to_virt[phys as usize].store(UNMAPPED, Ordering::Release);
        let retire_frame = cur_frame.saturating_add(1);
        let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back((phys, retire_frame));
        if q.len() == 1 {
            // Publish front frame BEFORE incrementing `quarantine_len` (Release)
            // so `has_drainable_quarantine` / `drain_quarantine_capped` never see
            // `len > 0` with a stale `u64::MAX` front frame.
            self.quarantine_front_frame.store(retire_frame, Ordering::Release);
        }
        self.quarantine_len.fetch_add(1, Ordering::Release);
        Some(phys)
    }

    /// Drains all quarantined physical slots whose `retire_frame <= landed_frame`,
    /// invokes `on_reclaim(phys)` to retire COM refs/null descriptors/strides/shifts,
    /// and pushes each reclaimed physical slot onto the 16-shard lock-free freelist.
    #[cfg(test)]
    pub(crate) fn drain_quarantine(&self, landed_frame: u64, on_reclaim: impl FnMut(u32)) -> u32 {
        self.drain_quarantine_capped(landed_frame, usize::MAX, on_reclaim)
    }

    /// Bounded variant of [`Self::drain_quarantine`] so on-saturation callers
    /// (which may hold a `made_locks` stripe) never reclaim a massive post-pause
    /// backlog in one burst.
    pub(crate) fn drain_quarantine_capped(
        &self,
        landed_frame: u64,
        max_reclaim: usize,
        mut on_reclaim: impl FnMut(u32),
    ) -> u32 {
        if max_reclaim == 0 || !self.has_drainable_quarantine(landed_frame) {
            return 0;
        }
        let mut ready = Vec::new();
        {
            let mut q = self.quarantine.lock().unwrap_or_else(|e| e.into_inner());
            while ready.len() < max_reclaim
                && let Some(&(_, retire)) = q.front()
            {
                if landed_frame < retire {
                    break;
                }
                if let Some((phys, _)) = q.pop_front() {
                    ready.push(phys);
                }
            }
            self.quarantine_front_frame
                .store(q.front().map_or(u64::MAX, |&(_, retire)| retire), Ordering::Release);
            if !ready.is_empty() {
                self.quarantine_len.fetch_sub(ready.len() as u32, Ordering::Release);
            }
        }
        let count = ready.len() as u32;
        for phys in ready {
            on_reclaim(phys);
            self.live_phys.fetch_sub(1, Ordering::Relaxed);
            self.push_shard(&self.shards[(phys as usize) & (FREELIST_SHARDS - 1)], phys);
        }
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
// Unified Persistent 32 MiB ReBAR `SLOT_TABLES` Ring (`V3-4.1` + `V3-4.2(d)`)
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
                "views: unified persistent 32 MiB ReBAR SLOT_TABLES ring (LARP_SLOT_TABLE_RING)"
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
            let (buffer, data) = match host.card_mapped_buffer(crate::hostmem::Pool::Bind, SLOT_TABLE_RING_BYTES) {
                Some(made) => made,
                None => host.upload_buffer(crate::hostmem::Pool::Bind, SLOT_TABLE_RING_BYTES)?,
            };
            // SAFETY: live resource.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let chunk_raw = buffer.as_raw() as usize;
            crate::host::name(&buffer, || "unified ReBAR SLOT_TABLES ring (32 MiB)".to_owned());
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
/// byte width of the unified 32 MiB ReBAR `SLOT_TABLES` ring.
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

/// Lock-free aligned slab allocation from the unified 32 MiB ReBAR `SLOT_TABLES` ring.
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
// V7-E3 CPU-Bypass Foundation: `GuestVaToBindlessTable` + `SlotTableBypassEntry`
// ============================================================================

/// Size of a raw ReBAR-staged guest descriptor read by `patcher.hlsl` (`RawDesc32`).
#[allow(dead_code)]
pub(crate) const RAW_DESC_BYTES: usize = 32;
/// Size of a decoded SM 6.6 bypass entry written by `patcher.hlsl` (`SlotTableBypassEntry`).
#[allow(dead_code)]
pub(crate) const BYPASS_ENTRY_BYTES: usize = 16;
/// Mask for canonical 48-bit guest virtual addresses.
pub(crate) const GUEST_VA_MASK_48: u64 = 0x0000_FFFF_FFFF_FFFF;
/// Sentinel indicating no mapped SM 6.6 `ResourceDescriptorHeap[]` slot.
pub(crate) const BYPASS_UNMAPPED_BINDLESS: u32 = u32::MAX;
/// Target steady-state update budget (`<60` updates/frame) for `GuestVaToBindlessTable`.
pub(crate) const GUEST_VA_UPDATE_BUDGET_PER_FRAME: u64 = 60;

pub(crate) const BYPASS_KIND_NULL: u8 = 0;
pub(crate) const BYPASS_KIND_BUFFER: u8 = 1;
#[allow(dead_code)]
pub(crate) const BYPASS_KIND_TEX2D: u8 = 2;
#[allow(dead_code)]
pub(crate) const BYPASS_KIND_TEX3D: u8 = 3;
#[allow(dead_code)]
pub(crate) const BYPASS_KIND_CUBE: u8 = 4;
#[allow(dead_code)]
pub(crate) const BYPASS_KIND_SAMPLER: u8 = 5;

#[inline]
fn parse_patcher_v2_bypass_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[inline]
fn parse_patcher_v2_bypass_gate(v2_on: bool, raw: Option<&str>) -> bool {
    v2_on && parse_patcher_v2_bypass_enabled(raw)
}

/// `LARP_GPU_DESC_PATCHER_V2_BYPASS` (default `0`; active only when BOTH
/// `LARP_GPU_DESC_PATCHER_V2=1` AND `LARP_GPU_DESC_PATCHER_V2_BYPASS=1`).
/// When off, costs one relaxed `AtomicU8` load with zero behavior change.
#[inline(always)]
pub(crate) fn gpu_desc_patcher_v2_bypass_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let raw_env = std::env::var("LARP_GPU_DESC_PATCHER_V2_BYPASS").ok();
            let raw_on = parse_patcher_v2_bypass_enabled(raw_env.as_deref());
            let v2_on = super::mirror::gpu_desc_patcher_v2_enabled();
            let on = parse_patcher_v2_bypass_gate(v2_on, raw_env.as_deref());
            if on {
                tracing::info!(
                    "descriptor: V7-E3 GuestVaToBindlessTable CPU bypass enabled (LARP_GPU_DESC_PATCHER_V2=1, LARP_GPU_DESC_PATCHER_V2_BYPASS=1)"
                );
            } else if raw_on && !v2_on {
                tracing::warn!(
                    "descriptor: LARP_GPU_DESC_PATCHER_V2_BYPASS=1 ignored because LARP_GPU_DESC_PATCHER_V2 is off"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline(always)]
pub(crate) const fn pack_va_hi_kind_fmt(va: u64, kind: u8, raw_fmt: u8) -> u32 {
    let va_hi = ((va >> 32) & 0xFFFF) as u32;
    va_hi | ((kind as u32) << 16) | ((raw_fmt as u32) << 24)
}

/// 32-byte raw ReBAR staging descriptor matching `decode_raw32_bypass_entry` in `patcher.hlsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawDesc32 {
    pub guest_va_lo: u32,
    pub guest_va_hi_and_kind: u32,
    pub meta_or_stride: u32,
    pub bindless_index: u32,
    pub byte_size_lo: u32,
    pub byte_size_hi_and_flags: u32,
    pub dim_xy: u32,
    pub reserved: u32,
}

impl RawDesc32 {
    #[inline(always)]
    pub(crate) const fn null() -> Self {
        Self {
            guest_va_lo: 0,
            guest_va_hi_and_kind: 0,
            meta_or_stride: 0,
            bindless_index: BYPASS_UNMAPPED_BINDLESS,
            byte_size_lo: 0,
            byte_size_hi_and_flags: 0,
            dim_xy: 0,
            reserved: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn new_entry(
        guest_va: u64,
        byte_size: u64,
        bindless_index: u32,
        kind: u8,
        raw_fmt: u8,
        meta_or_stride: u32,
    ) -> Self {
        let masked_va = guest_va & GUEST_VA_MASK_48;
        Self {
            guest_va_lo: masked_va as u32,
            guest_va_hi_and_kind: pack_va_hi_kind_fmt(masked_va, kind, raw_fmt),
            meta_or_stride,
            bindless_index,
            byte_size_lo: byte_size as u32,
            byte_size_hi_and_flags: ((byte_size >> 32) & 0xFFFF) as u32,
            dim_xy: 0,
            reserved: 0,
        }
    }

    /// Mirrors `patcher.hlsl::decode_raw32_bypass_entry` bit-for-bit.
    #[inline]
    pub(crate) const fn decode_to_bypass_entry(
        &self,
        null_phys_slot: u32,
        override_meta: Option<u32>,
    ) -> SlotTableBypassEntry {
        let va_hi = self.guest_va_hi_and_kind & 0xFFFF;
        let kind = (self.guest_va_hi_and_kind >> 16) & 0xFF;
        let meta = match override_meta {
            Some(m) => m,
            None => self.meta_or_stride,
        };
        if (self.guest_va_lo == 0 && va_hi == 0)
            || kind == 0
            || self.bindless_index == BYPASS_UNMAPPED_BINDLESS
        {
            SlotTableBypassEntry::null(null_phys_slot)
        } else {
            SlotTableBypassEntry {
                guest_va_lo: self.guest_va_lo,
                guest_va_hi_and_kind: self.guest_va_hi_and_kind,
                bindless_index: self.bindless_index,
                meta_or_stride: meta,
            }
        }
    }
}

/// 16-byte SM 6.6 decoded bypass entry matching `patcher.hlsl::dst_table.Store4`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotTableBypassEntry {
    pub guest_va_lo: u32,
    pub guest_va_hi_and_kind: u32,
    pub bindless_index: u32,
    pub meta_or_stride: u32,
}

impl SlotTableBypassEntry {
    #[inline(always)]
    pub(crate) const fn null(null_phys_slot: u32) -> Self {
        Self {
            guest_va_lo: 0,
            guest_va_hi_and_kind: 0,
            bindless_index: null_phys_slot,
            meta_or_stride: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn guest_va(&self) -> u64 {
        (self.guest_va_lo as u64) | (((self.guest_va_hi_and_kind & 0xFFFF) as u64) << 32)
    }

    #[inline(always)]
    pub(crate) const fn kind(&self) -> u8 {
        ((self.guest_va_hi_and_kind >> 16) & 0xFF) as u8
    }

    #[inline(always)]
    pub(crate) const fn raw_fmt(&self) -> u8 {
        ((self.guest_va_hi_and_kind >> 24) & 0xFF) as u8
    }

    #[inline(always)]
    pub(crate) const fn is_null(&self, null_phys_slot: u32) -> bool {
        self.kind() == BYPASS_KIND_NULL || self.bindless_index == null_phys_slot
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) const fn as_dwords(&self) -> [u32; 4] {
        [
            self.guest_va_lo,
            self.guest_va_hi_and_kind,
            self.bindless_index,
            self.meta_or_stride,
        ]
    }
}

const _: () = {
    assert!(std::mem::size_of::<RawDesc32>() == RAW_DESC_BYTES);
    assert!(std::mem::align_of::<RawDesc32>() == 16);
    assert!(std::mem::offset_of!(RawDesc32, guest_va_lo) == 0);
    assert!(std::mem::offset_of!(RawDesc32, guest_va_hi_and_kind) == 4);
    assert!(std::mem::offset_of!(RawDesc32, meta_or_stride) == 8);
    assert!(std::mem::offset_of!(RawDesc32, bindless_index) == 12);
    assert!(std::mem::offset_of!(RawDesc32, byte_size_lo) == 16);

    assert!(std::mem::size_of::<SlotTableBypassEntry>() == BYPASS_ENTRY_BYTES);
    assert!(std::mem::align_of::<SlotTableBypassEntry>() == 16);
    assert!(std::mem::offset_of!(SlotTableBypassEntry, guest_va_lo) == 0);
    assert!(std::mem::offset_of!(SlotTableBypassEntry, guest_va_hi_and_kind) == 4);
    assert!(std::mem::offset_of!(SlotTableBypassEntry, bindless_index) == 8);
    assert!(std::mem::offset_of!(SlotTableBypassEntry, meta_or_stride) == 12);
};

/// Active guest buffer/texture VA range mapped to an SM 6.6 `ResourceDescriptorHeap[]` base index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuestVaRange {
    pub base_va: u64,
    pub size_bytes: u64,
    pub bindless_base: u32,
    pub kind: u8,
    pub raw_fmt: u8,
    pub meta_or_stride: u32,
    pub generation: u64,
    /// Stage invalidation domain bit (`DOMAIN_TABLE`/`DOMAIN_PLACED`; `0` for untagged inserts).
    pub domain: u8,
    /// Exact descriptor identity `(generation << 32) | i` (`0` for untagged VA-only inserts).
    pub record_key: u64,
}

impl GuestVaRange {
    #[inline(always)]
    pub(crate) const fn end_va(&self) -> u64 {
        self.base_va.saturating_add(self.size_bytes)
    }

    #[inline(always)]
    pub(crate) const fn contains(&self, va: u64) -> bool {
        va >= self.base_va && va < self.end_va()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GuestVaBindlessStats {
    pub entry_count: usize,
    pub generation: u64,
    pub updates_this_frame: u64,
    pub total_updates: u64,
    pub total_deduped_noops: u64,
    pub over_budget_frames: u64,
}

/// Sorted, disjoint guest VA range -> SM 6.6 `ResourceDescriptorHeap[]` base index table.
/// Designed for low-churn active heap/pool mappings (`<60` updates/frame) with O(log N) lookup.
pub(crate) struct GuestVaToBindlessTable {
    entries: Vec<GuestVaRange>,
    generation: u64,
    frame_id: u64,
    heap_key: u64,
    moved_domains: [u64; 3],
    updates_this_frame: u64,
    frame_marked_over_budget: bool,
    total_updates: u64,
    total_deduped_noops: u64,
    over_budget_frames: u64,
}

impl Default for GuestVaToBindlessTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestVaToBindlessTable {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
            generation: 0,
            frame_id: 0,
            heap_key: 0,
            moved_domains: [0; 3],
            updates_this_frame: 0,
            frame_marked_over_budget: false,
            total_updates: 0,
            total_deduped_noops: 0,
            over_budget_frames: 0,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub(crate) fn begin_frame(&mut self, frame_id: u64) {
        if frame_id != self.frame_id {
            self.frame_id = frame_id;
            self.updates_this_frame = 0;
            self.frame_marked_over_budget = false;
        }
    }

    /// Synchronizes frame budget, heap identity, and stage invalidation domains.
    /// Clears all entries on shader-visible heap switch and drops only entries
    /// matching any advanced `moved_domains` slot. Monotonic against stale snapshots.
    pub(crate) fn sync_context(
        &mut self,
        frame_id: u64,
        heap_key: u64,
        moved_domains: [u64; 3],
    ) {
        if frame_id > self.frame_id {
            self.begin_frame(frame_id);
        }
        if heap_key != 0 && self.heap_key != heap_key {
            if !self.entries.is_empty() {
                self.entries.clear();
                self.generation = self.generation.saturating_add(1);
            }
            self.heap_key = heap_key;
            self.moved_domains = [
                self.moved_domains[0].max(moved_domains[0]),
                self.moved_domains[1].max(moved_domains[1]),
                self.moved_domains[2].max(moved_domains[2]),
            ];
            return;
        }
        let mut invalidated_mask = 0u8;
        if moved_domains[0] > self.moved_domains[0] {
            invalidated_mask |= super::stage::DOMAIN_TABLE;
            self.moved_domains[0] = moved_domains[0];
        }
        if moved_domains[1] > self.moved_domains[1] {
            invalidated_mask |= super::stage::DOMAIN_PLACED;
            self.moved_domains[1] = moved_domains[1];
        }
        if moved_domains[2] > self.moved_domains[2] {
            invalidated_mask |= super::stage::DOMAIN_SHARED_FRAMED;
            self.moved_domains[2] = moved_domains[2];
        }
        if invalidated_mask != 0 && !self.entries.is_empty() {
            let before = self.entries.len();
            self.entries.retain(|e| (e.domain & invalidated_mask) == 0);
            if self.entries.len() != before {
                self.generation = self.generation.saturating_add(1);
            }
        }
    }

    #[inline]
    fn note_update(&mut self) {
        self.generation = self.generation.saturating_add(1);
        self.updates_this_frame = self.updates_this_frame.saturating_add(1);
        self.total_updates = self.total_updates.saturating_add(1);
        if self.updates_this_frame > GUEST_VA_UPDATE_BUDGET_PER_FRAME
            && !self.frame_marked_over_budget
        {
            self.frame_marked_over_budget = true;
            self.over_budget_frames = self.over_budget_frames.saturating_add(1);
        }
    }

    /// Inserts or updates a disjoint guest VA range. Returns `false` if invalid
    /// (`base_va == 0`, `size_bytes == 0`, `kind == BYPASS_KIND_NULL`) or an exact
    /// duplicate of an existing range (deduped without consuming frame budget).
    #[cfg(test)]
    pub(crate) fn upsert(
        &mut self,
        base_va: u64,
        size_bytes: u64,
        bindless_base: u32,
        kind: u8,
        raw_fmt: u8,
        meta_or_stride: u32,
    ) -> bool {
        let base_va = base_va & GUEST_VA_MASK_48;
        if base_va == 0
            || size_bytes == 0
            || kind == BYPASS_KIND_NULL
            || bindless_base == BYPASS_UNMAPPED_BINDLESS
        {
            return false;
        }
        let end_va = base_va.saturating_add(size_bytes).min(GUEST_VA_MASK_48 + 1);
        let size_bytes = end_va.saturating_sub(base_va);
        if size_bytes == 0 {
            return false;
        }

        // Exact duplicate fast-path avoids burning generation or `<60`/f budget.
        let pos = self.entries.partition_point(|e| e.base_va < base_va);
        if let Some(existing) = self.entries.get(pos)
            && existing.base_va == base_va
            && existing.size_bytes == size_bytes
            && existing.bindless_base == bindless_base
            && existing.kind == kind
            && existing.raw_fmt == raw_fmt
            && existing.meta_or_stride == meta_or_stride
        {
            self.total_deduped_noops = self.total_deduped_noops.saturating_add(1);
            return false;
        }

        // Maintain strict disjoint sorted invariant by evicting any overlapping range.
        self.entries
            .retain(|e| e.end_va() <= base_va || e.base_va >= end_va);
        let insert_pos = self.entries.partition_point(|e| e.base_va < base_va);
        self.note_update();
        self.entries.insert(
            insert_pos,
            GuestVaRange {
                base_va,
                size_bytes,
                bindless_base,
                kind,
                raw_fmt,
                meta_or_stride,
                generation: self.generation,
                domain: 0,
                record_key: 0,
            },
        );
        true
    }

    /// Budgeted, non-thrashing upsert for production `draw.rs` bypass caching.
    /// Strictly enforces `< GUEST_VA_UPDATE_BUDGET_PER_FRAME` (`<= 59` updates/frame),
    /// deduplicates exact matches for free, and refuses to evict distinct overlapping views.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upsert_view_bypass(
        &mut self,
        base_va: u64,
        size_bytes: u64,
        bindless_base: u32,
        kind: u8,
        raw_fmt: u8,
        meta_or_stride: u32,
        domain: u8,
        record_key: u64,
    ) -> bool {
        let base_va = base_va & GUEST_VA_MASK_48;
        if base_va == 0
            || size_bytes == 0
            || kind == BYPASS_KIND_NULL
            || bindless_base == BYPASS_UNMAPPED_BINDLESS
            || domain == 0
            || record_key == 0
        {
            return false;
        }
        let end_va = base_va.saturating_add(size_bytes).min(GUEST_VA_MASK_48 + 1);
        let size_bytes = end_va.saturating_sub(base_va);
        if size_bytes == 0 {
            return false;
        }

        let pos = self.entries.partition_point(|e| e.base_va < base_va);
        if let Some(existing) = self.entries.get(pos)
            && existing.base_va == base_va
            && existing.size_bytes == size_bytes
            && existing.bindless_base == bindless_base
            && existing.kind == kind
            && existing.raw_fmt == raw_fmt
            && existing.meta_or_stride == meta_or_stride
            && existing.domain == domain
            && existing.record_key == record_key
        {
            self.total_deduped_noops = self.total_deduped_noops.saturating_add(1);
            return false;
        }

        // O(log N) overlap check against neighbors so distinct sub-range views never thrash.
        let check_from = pos.saturating_sub(1);
        for e in &self.entries[check_from..] {
            if e.base_va >= end_va {
                break;
            }
            if e.end_va() > base_va && e.record_key != record_key {
                return false;
            }
        }

        // Enforce strictly `< GUEST_VA_UPDATE_BUDGET_PER_FRAME` updates/frame.
        if self.updates_this_frame.saturating_add(1) >= GUEST_VA_UPDATE_BUDGET_PER_FRAME {
            return false;
        }

        self.entries
            .retain(|e| e.end_va() <= base_va || e.base_va >= end_va);
        let insert_pos = self.entries.partition_point(|e| e.base_va < base_va);
        self.note_update();
        self.entries.insert(
            insert_pos,
            GuestVaRange {
                base_va,
                size_bytes,
                bindless_base,
                kind,
                raw_fmt,
                meta_or_stride,
                generation: self.generation,
                domain,
                record_key,
            },
        );
        true
    }

    /// Removes all ranges overlapping `[base_va, base_va + size_bytes)`.
    #[allow(dead_code)]
    pub(crate) fn remove_range(&mut self, base_va: u64, size_bytes: u64) -> usize {
        let base_va = base_va & GUEST_VA_MASK_48;
        if size_bytes == 0 {
            return 0;
        }
        let end_va = base_va.saturating_add(size_bytes);
        let before = self.entries.len();
        self.entries
            .retain(|e| e.end_va() <= base_va || e.base_va >= end_va);
        let removed = before - self.entries.len();
        if removed > 0 {
            self.note_update();
        }
        removed
    }

    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            self.note_update();
        }
    }

    /// O(log N) lookup returning the active range containing `va`, if any.
    #[inline]
    pub(crate) fn lookup_va(&self, va: u64) -> Option<GuestVaRange> {
        let va = va & GUEST_VA_MASK_48;
        if va == 0 {
            return None;
        }
        let idx = self.entries.partition_point(|e| e.base_va <= va);
        let cand = idx.checked_sub(1)?;
        let entry = self.entries[cand];
        entry.contains(va).then_some(entry)
    }

    /// Resolves `va` directly into a 16-byte `SlotTableBypassEntry` (`null_phys_slot` if unmapped).
    #[inline]
    pub(crate) fn resolve_bypass_entry(&self, va: u64, null_phys_slot: u32) -> SlotTableBypassEntry {
        match self.lookup_va(va) {
            Some(r) => SlotTableBypassEntry {
                guest_va_lo: (va & GUEST_VA_MASK_48) as u32,
                guest_va_hi_and_kind: pack_va_hi_kind_fmt(va & GUEST_VA_MASK_48, r.kind, r.raw_fmt),
                bindless_index: r.bindless_base,
                meta_or_stride: r.meta_or_stride,
            },
            None => SlotTableBypassEntry::null(null_phys_slot),
        }
    }

    /// Encodes `va` as a 32-byte `RawDesc32` ready for `patcher.hlsl` (`PATCH_DISPATCH_RAW32_REBAR`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn encode_raw32_for_va(&self, va: u64) -> RawDesc32 {
        match self.lookup_va(va) {
            Some(r) => {
                let masked = va & GUEST_VA_MASK_48;
                let remaining = r.end_va().saturating_sub(masked);
                RawDesc32::new_entry(
                    masked,
                    remaining,
                    r.bindless_base,
                    r.kind,
                    r.raw_fmt,
                    r.meta_or_stride,
                )
            }
            None => RawDesc32::null(),
        }
    }

    /// Looks up an exact `(base_va, record_key)` bypass entry and returns its
    /// `RawDesc32` staging record plus `(domain, raw_fmt, meta_or_stride)`.
    #[inline]
    pub(crate) fn lookup_bypass_raw32(
        &self,
        va: u64,
        record_key: u64,
    ) -> Option<(RawDesc32, u8, u8, u32)> {
        let va = va & GUEST_VA_MASK_48;
        if va == 0 || record_key == 0 {
            return None;
        }
        let r = self.lookup_va(va)?;
        if r.base_va != va || r.record_key != record_key {
            return None;
        }
        let raw = RawDesc32::new_entry(
            va,
            r.size_bytes,
            r.bindless_base,
            r.kind,
            r.raw_fmt,
            r.meta_or_stride,
        );
        Some((raw, r.domain, r.raw_fmt, r.meta_or_stride))
    }

    #[inline]
    pub(crate) fn stats(&self) -> GuestVaBindlessStats {
        GuestVaBindlessStats {
            entry_count: self.entries.len(),
            generation: self.generation,
            updates_this_frame: self.updates_this_frame,
            total_updates: self.total_updates,
            total_deduped_noops: self.total_deduped_noops,
            over_budget_frames: self.over_budget_frames,
        }
    }
}

/// Global lazy-initialized `GuestVaToBindlessTable` shared across descriptor heaps.
#[inline]
pub(crate) fn guest_va_bindless_table() -> &'static Mutex<GuestVaToBindlessTable> {
    static TABLE: OnceLock<Mutex<GuestVaToBindlessTable>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(GuestVaToBindlessTable::new()))
}

static BYPASS_HAS_ENTRIES: AtomicBool = AtomicBool::new(false);
/// Packed `(frame_id << 8) | updates_in_frame`; `u64::MAX` guarantees frame `0` never falsely matches.
static BYPASS_FRAME_BUDGET: AtomicU64 = AtomicU64::new(u64::MAX);
static BYPASS_LAST_HEAP_KEY: AtomicU64 = AtomicU64::new(0);
static BYPASS_LAST_MOVED: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static V2_BYPASS_UPSERTS: AtomicU64 = AtomicU64::new(0);
static V2_BYPASS_HITS: AtomicU64 = AtomicU64::new(0);
static V2_BYPASS_MISSES: AtomicU64 = AtomicU64::new(0);
static V2_BYPASS_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
static V2_BYPASS_LAST_LOGGED_SUM: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub(crate) fn guest_va_bypass_has_entries() -> bool {
    BYPASS_HAS_ENTRIES.load(Ordering::Relaxed)
}

#[inline(always)]
pub(crate) fn note_v2_bypass_hit() {
    V2_BYPASS_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn note_v2_bypass_miss() {
    V2_BYPASS_MISSES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn guest_va_bypass_sync_context(
    frame_id: u64,
    heap_key: u64,
    moved_domains: [u64; 3],
) {
    let packed = BYPASS_FRAME_BUDGET.load(Ordering::Relaxed);
    let last_frame = if packed == u64::MAX { 0 } else { packed >> 8 };
    let needs_sync = frame_id > last_frame
        || (heap_key != 0 && BYPASS_LAST_HEAP_KEY.load(Ordering::Relaxed) != heap_key)
        || moved_domains[0] > BYPASS_LAST_MOVED[0].load(Ordering::Relaxed)
        || moved_domains[1] > BYPASS_LAST_MOVED[1].load(Ordering::Relaxed)
        || moved_domains[2] > BYPASS_LAST_MOVED[2].load(Ordering::Relaxed);
    if !needs_sync {
        return;
    }
    let Ok(mut tbl) = guest_va_bindless_table().try_lock() else {
        return;
    };
    tbl.sync_context(frame_id, heap_key, moved_domains);
    BYPASS_HAS_ENTRIES.store(!tbl.is_empty(), Ordering::Relaxed);
    BYPASS_FRAME_BUDGET.store(
        (tbl.frame_id << 8) | (tbl.updates_this_frame & 0xFF),
        Ordering::Relaxed,
    );
    BYPASS_LAST_HEAP_KEY.store(tbl.heap_key, Ordering::Relaxed);
    for (i, slot) in BYPASS_LAST_MOVED.iter().enumerate() {
        slot.store(tbl.moved_domains[i], Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn guest_va_bypass_try_upsert(
    frame_id: u64,
    heap_key: u64,
    moved_domains: [u64; 3],
    base_va: u64,
    size_bytes: u64,
    bindless_base: u32,
    kind: u8,
    raw_fmt: u8,
    meta_or_stride: u32,
    domain: u8,
    record_key: u64,
) -> bool {
    let packed = BYPASS_FRAME_BUDGET.load(Ordering::Relaxed);
    if packed != u64::MAX
        && (packed >> 8) == frame_id
        && (packed & 0xFF).saturating_add(1) >= GUEST_VA_UPDATE_BUDGET_PER_FRAME
    {
        return false;
    }
    let Ok(mut tbl) = guest_va_bindless_table().try_lock() else {
        return false;
    };
    // Refuse to cache a view captured against an older moved_domains epoch.
    if (0..3).any(|d| moved_domains[d] < tbl.moved_domains[d]) {
        return false;
    }
    tbl.sync_context(frame_id, heap_key, moved_domains);
    let inserted = tbl.upsert_view_bypass(
        base_va,
        size_bytes,
        bindless_base,
        kind,
        raw_fmt,
        meta_or_stride,
        domain,
        record_key,
    );
    BYPASS_HAS_ENTRIES.store(!tbl.is_empty(), Ordering::Relaxed);
    BYPASS_FRAME_BUDGET.store(
        (tbl.frame_id << 8) | (tbl.updates_this_frame & 0xFF),
        Ordering::Relaxed,
    );
    BYPASS_LAST_HEAP_KEY.store(tbl.heap_key, Ordering::Relaxed);
    for (i, slot) in BYPASS_LAST_MOVED.iter().enumerate() {
        slot.store(tbl.moved_domains[i], Ordering::Relaxed);
    }
    if inserted {
        V2_BYPASS_UPSERTS.fetch_add(1, Ordering::Relaxed);
    }
    inserted
}

#[inline]
pub(crate) fn guest_va_bypass_lookup_raw32(
    guest_va: u64,
    record_key: u64,
) -> Option<(RawDesc32, u8, u8, u32)> {
    let tbl = guest_va_bindless_table().try_lock().ok()?;
    tbl.lookup_bypass_raw32(guest_va, record_key)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BypassStatsSnapshot {
    pub v2_bypass_upserts: u64,
    pub v2_bypass_hits: u64,
    pub v2_bypass_misses: u64,
}

#[inline]
pub(crate) fn v2_bypass_stats() -> BypassStatsSnapshot {
    BypassStatsSnapshot {
        v2_bypass_upserts: V2_BYPASS_UPSERTS.load(Ordering::Relaxed),
        v2_bypass_hits: V2_BYPASS_HITS.load(Ordering::Relaxed),
        v2_bypass_misses: V2_BYPASS_MISSES.load(Ordering::Relaxed),
    }
}

fn log_v2_bypass_counters(reason: &'static str) {
    let s = v2_bypass_stats();
    let (table_entries, deduped_noops, over_budget_frames) = guest_va_bindless_table()
        .try_lock()
        .map_or((0, 0, 0), |tbl| {
            let st = tbl.stats();
            (st.entry_count, st.total_deduped_noops, st.over_budget_frames)
        });
    tracing::info!(
        v2_bypass_upserts = s.v2_bypass_upserts,
        v2_bypass_hits = s.v2_bypass_hits,
        v2_bypass_misses = s.v2_bypass_misses,
        table_entries,
        deduped_noops,
        over_budget_frames,
        "V7-E3 guest_va bypass {reason} telemetry"
    );
}

pub(crate) fn maybe_log_v2_bypass_5s(now_ms: u64) {
    let prev_ms = V2_BYPASS_LAST_LOG_MS.load(Ordering::Relaxed);
    if prev_ms == 0 {
        let _ = V2_BYPASS_LAST_LOG_MS.compare_exchange(
            0,
            now_ms.max(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        return;
    }
    if now_ms.saturating_sub(prev_ms) < 5_000 {
        return;
    }
    if V2_BYPASS_LAST_LOG_MS
        .compare_exchange(prev_ms, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let s = v2_bypass_stats();
    let sum = s
        .v2_bypass_upserts
        .saturating_add(s.v2_bypass_hits)
        .saturating_add(s.v2_bypass_misses);
    V2_BYPASS_LAST_LOGGED_SUM.store(sum, Ordering::Relaxed);
    log_v2_bypass_counters("5s");
}

pub(crate) fn log_v2_bypass_shutdown() {
    let s = v2_bypass_stats();
    let sum = s
        .v2_bypass_upserts
        .saturating_add(s.v2_bypass_hits)
        .saturating_add(s.v2_bypass_misses);
    if sum == 0 {
        return;
    }
    let prev = V2_BYPASS_LAST_LOGGED_SUM.load(Ordering::Relaxed);
    if sum <= prev {
        return;
    }
    if V2_BYPASS_LAST_LOGGED_SUM
        .compare_exchange(prev, sum, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        log_v2_bypass_counters("shutdown");
    }
}

// ============================================================================
// FN2-GFX.3: Persistent 1:1 SM 6.6 Bindless Heap Slot Table
// ============================================================================

/// Selects which shader-visible SM 6.6 descriptor heap owns a persistent 1:1 slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindlessHeapKind {
    Resource,
    Sampler,
}

/// Persistent 1:1 binding record pairing a guest view/sampler identity directly
/// with one fixed SM 6.6 descriptor heap index.
///
/// Streamed mip-handle swaps bump `mip_epoch` in place while keeping both
/// `slot_index` and `buffer_seq` strictly unchanged (`W18C-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistentBindlessSlot {
    pub view_key: u64,
    pub slot_index: u32,
    pub heap_kind: BindlessHeapKind,
    pub mip_epoch: u64,
    pub buffer_seq: u64,
}

/// Registry mapping guest view/sampler records 1:1 onto persistent SM 6.6 heap slots.
#[derive(Debug, Default)]
pub struct PersistentBindlessTable {
    by_view: std::collections::HashMap<u64, PersistentBindlessSlot>,
    by_slot: std::collections::HashMap<(BindlessHeapKind, u32), u64>,
}

impl PersistentBindlessTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.by_view.len()
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_view.is_empty()
    }

    #[inline]
    pub fn lookup(&self, view_key: u64) -> Option<PersistentBindlessSlot> {
        self.by_view.get(&view_key).copied()
    }

    /// Assigns `preferred_slot` to `view_key` (or returns its existing 1:1 slot).
    /// Returns `None` if `view_key == 0` or `preferred_slot` is already owned by a
    /// different active `view_key` in the same heap.
    pub fn get_or_assign(
        &mut self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        if let Some(existing) = self.by_view.get(&view_key).copied() {
            return Some(existing);
        }
        if self.by_slot.contains_key(&(heap_kind, preferred_slot)) {
            return None;
        }
        let slot = PersistentBindlessSlot {
            view_key,
            slot_index: preferred_slot,
            heap_kind,
            mip_epoch,
            buffer_seq,
        };
        self.by_view.insert(view_key, slot);
        self.by_slot.insert((heap_kind, preferred_slot), view_key);
        BINDLESS_PERSISTENT_SLOTS.store(self.by_view.len() as u64, Ordering::Relaxed);
        Some(slot)
    }

    /// Advances `mip_epoch` in place for `view_key`, leaving `slot_index` and
    /// `buffer_seq` untouched (`W18C-1`).
    pub fn update_mip_epoch(&mut self, view_key: u64, new_mip_epoch: u64) -> Option<u32> {
        let entry = self.by_view.get_mut(&view_key)?;
        if new_mip_epoch > entry.mip_epoch {
            entry.mip_epoch = new_mip_epoch;
        }
        Some(entry.slot_index)
    }

    /// Releases a persistent 1:1 binding when the title destroys the view/sampler.
    pub fn release(&mut self, view_key: u64) -> Option<PersistentBindlessSlot> {
        let removed = self.by_view.remove(&view_key)?;
        self.by_slot.remove(&(removed.heap_kind, removed.slot_index));
        BINDLESS_PERSISTENT_SLOTS.store(self.by_view.len() as u64, Ordering::Relaxed);
        Some(removed)
    }
}

static BINDLESS_PERSISTENT_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Global persistent 1:1 SM 6.6 bindless index bridge shared by `grc_flush` and `descriptor`.
#[inline]
pub fn persistent_bindless_table() -> &'static Mutex<PersistentBindlessTable> {
    static TABLE: OnceLock<Mutex<PersistentBindlessTable>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(PersistentBindlessTable::new()))
}

/// Lock-free Stage 0 count of live persistent 1:1 SM 6.6 bindless slots.
#[inline(always)]
pub fn persistent_bindless_slot_count() -> u64 {
    BINDLESS_PERSISTENT_SLOTS.load(Ordering::Relaxed)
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

        // Retire virtual slot 10 at frame 5 -> immediately points at `title_null`,
        // but physical slot `p0` is quarantined until frame 6 lands!
        assert_eq!(tbl.retire(10, 5), Some(p0));
        assert_eq!(tbl.read_gpu_entry(10), 770_622);
        assert_eq!(tbl.lookup(10), None);
        assert_eq!(tbl.reverse(p0), None);

        let mut reclaimed = Vec::new();
        assert_eq!(tbl.drain_quarantine(5, |p| reclaimed.push(p)), 0);
        assert!(reclaimed.is_empty());
        assert_eq!(tbl.alloc_phys(201), None);

        // Once frame 6 lands, `p0` is reclaimed and reused for virtual slot 201!
        assert_eq!(tbl.drain_quarantine(6, |p| reclaimed.push(p)), 1);
        assert_eq!(reclaimed, vec![p0]);
        let (reused, fresh) = tbl.alloc_phys(201).unwrap();
        assert!(fresh);
        assert_eq!(reused, p0);
        tbl.publish(201, reused);
        assert_eq!(tbl.read_gpu_entry(201), p0);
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
        assert!(!tbl.has_drainable_quarantine(10));
        assert_eq!(tbl.drain_quarantine_capped(10, 8, |_| {}), 0);
        assert_eq!(tbl.try_alloc_phys(100, false), None);

        // Once landed_frame reaches 11, capped drains reclaim all 32 slots cleanly.
        assert!(tbl.has_drainable_quarantine(11));
        assert_eq!(tbl.free_phys_slots(), 0);
        assert_eq!(tbl.quarantine_len(), 32);
        let mut reclaimed = HashSet::new();
        for step in 0..4 {
            let n = tbl.drain_quarantine_capped(11, 8, |p| {
                assert!(reclaimed.insert(p), "double-reclaimed physical slot {p}");
            });
            assert_eq!(n, 8);
            let done = (step + 1) * 8;
            assert_eq!(tbl.free_phys_slots(), done);
            assert_eq!(tbl.quarantine_len(), 32 - done);
            assert_eq!(tbl.has_drainable_quarantine(11), done < 32);
        }
        assert_eq!(reclaimed.len(), 32);
        assert!(!tbl.has_drainable_quarantine(11));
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
                    t.drain_quarantine(u64::from(round) + 1, |_| {});
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        tbl.drain_quarantine(u64::MAX, |_| {});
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
        assert!(!tbl.is_uav_capable());
        let sentinel = unsafe { *tbl.data.add(4096) };
        assert_eq!(sentinel, 770_622);
        let slot0 = unsafe { *tbl.data.add(0) };
        assert_eq!(slot0, 770_622);
    }

    #[test]
    fn indirection_skip_cpu_mirror_and_full_sync_recovery() {
        let tbl = IndirectionTable::new_mock(256, 32, 770_622);
        // Non-UAV mock ignores `enable_skip_cpu_mirror` in production path.
        assert!(!tbl.enable_skip_cpu_mirror());
        assert!(!tbl.skip_cpu_mirror());

        // Enable skip-CPU-mirror via test hook: `publish`/`retire` update CPU shadows
        // and `dirty_high_water` while leaving the mapped GPU buffer untouched.
        tbl.set_skip_cpu_mirror_for_test(true);
        let (p0, _) = tbl.alloc_phys(5).unwrap();
        let (p1, _) = tbl.alloc_phys(19).unwrap();
        tbl.publish(5, p0);
        tbl.publish(19, p1);
        assert_eq!(tbl.lookup(5), Some(p0));
        assert_eq!(tbl.lookup(19), Some(p1));
        assert_eq!(tbl.read_gpu_entry(5), 770_622);
        assert_eq!(tbl.read_gpu_entry(19), 770_622);
        assert_eq!(tbl.active_sync_count(), 20);

        // Corrupt the mapped buffer at slot 5 & sentinel to prove full sync repairs everything.
        unsafe {
            tbl.data.add(5).write_volatile(999);
            tbl.data.add(256).write_volatile(123);
        }
        tbl.retire(19, 1);
        assert_eq!(tbl.lookup(19), None);
        // `retire` also skipped CPU mirror write while `skip_cpu_mirror` is active.
        assert_eq!(tbl.read_gpu_entry(19), 770_622);

        // Simulate dirty-ring overflow requiring full-sync recovery.
        tbl.request_full_sync();
        assert!(tbl.needs_full_sync());
        assert!(tbl.take_full_sync());
        assert!(!tbl.needs_full_sync());

        let mut staging = vec![0u32; 257];
        tbl.fill_full_sync_slice(&mut staging, tbl.active_sync_count());
        assert_eq!(staging[5], p0);
        assert_eq!(staging[19], 770_622);
        assert_eq!(staging[256], 770_622);

        // Mapped fallback full sync restores slot 5, slot 19, and permanent sentinel.
        let synced = tbl.full_sync_to_mapped();
        assert_eq!(synced, 20);
        assert_eq!(tbl.read_gpu_entry(5), p0);
        assert_eq!(tbl.read_gpu_entry(19), 770_622);
        assert_eq!(unsafe { tbl.data.add(256).read_volatile() }, 770_622);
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
    fn guest_va_to_bindless_table_disjoint_lookup_dedup_and_raw32_roundtrip() {
        let mut tbl = GuestVaToBindlessTable::new();
        tbl.begin_frame(1);

        // Invalid entries rejected without consuming budget.
        assert!(!tbl.upsert(0, 1024, 10, BYPASS_KIND_BUFFER, 0, 16));
        assert!(!tbl.upsert(0x1000, 0, 10, BYPASS_KIND_BUFFER, 0, 16));
        assert!(!tbl.upsert(0x1000, 1024, 10, BYPASS_KIND_NULL, 0, 16));
        assert!(!tbl.upsert(0x1000, 1024, BYPASS_UNMAPPED_BINDLESS, BYPASS_KIND_BUFFER, 0, 16));
        assert_eq!(tbl.stats().total_updates, 0);

        // Insert two disjoint ranges (incl. >48-bit high bits masked cleanly).
        assert!(tbl.upsert(0xFFFF_0001_0000_0000, 0x2000, 100, BYPASS_KIND_BUFFER, 3, 16));
        assert!(tbl.upsert(0x0000_0002_0000_0000, 0x4000, 200, BYPASS_KIND_TEX2D, 7, 0));
        assert_eq!(tbl.len(), 2);
        assert_eq!(tbl.stats().updates_this_frame, 2);

        // Exact duplicate upsert is a no-op and does not burn `<60`/f budget.
        assert!(!tbl.upsert(0x0000_0001_0000_0000, 0x2000, 100, BYPASS_KIND_BUFFER, 3, 16));
        assert_eq!(tbl.stats().total_updates, 2);
        assert_eq!(tbl.stats().total_deduped_noops, 1);

        // O(log N) lookup hits inside range and misses outside.
        let r = tbl.lookup_va(0x0000_0001_0000_1234).unwrap();
        assert_eq!(r.bindless_base, 100);
        assert_eq!(r.kind, BYPASS_KIND_BUFFER);
        assert_eq!(r.raw_fmt, 3);
        assert_eq!(r.meta_or_stride, 16);
        assert!(tbl.lookup_va(0x0000_0001_0000_2000).is_none());

        // RawDesc32 <-> SlotTableBypassEntry round-trip matches HLSL decode rules.
        let raw = tbl.encode_raw32_for_va(0x0000_0001_0000_0100);
        let decoded = raw.decode_to_bypass_entry(770_622, None);
        assert_eq!(decoded.guest_va(), 0x0000_0001_0000_0100);
        assert_eq!(decoded.kind(), BYPASS_KIND_BUFFER);
        assert_eq!(decoded.raw_fmt(), 3);
        assert_eq!(decoded.bindless_index, 100);
        assert_eq!(decoded.meta_or_stride, 16);
        assert!(!decoded.is_null(770_622));

        let decoded_override = raw.decode_to_bypass_entry(770_622, Some(64));
        assert_eq!(decoded_override.meta_or_stride, 64);

        let null_entry = tbl.resolve_bypass_entry(0x0000_0009_0000_0000, 770_622);
        assert!(null_entry.is_null(770_622));
        assert_eq!(null_entry.bindless_index, 770_622);

        // Overlapping upsert evicts prior range to keep strict sorted disjointness.
        assert!(tbl.upsert(0x0000_0001_0000_1000, 0x0000_0001_0000_0000, 300, BYPASS_KIND_BUFFER, 0, 32));
        assert_eq!(tbl.len(), 1);
        assert_eq!(tbl.lookup_va(0x0000_0001_0000_1500).unwrap().bindless_base, 300);

        // Budget tracking counts over-60 update frames once per frame.
        tbl.begin_frame(2);
        for i in 0..61u64 {
            assert!(tbl.upsert(0x10_0000 + i * 0x100, 0x80, 400 + i as u32, BYPASS_KIND_BUFFER, 0, 4));
        }
        assert_eq!(tbl.stats().over_budget_frames, 1);

        assert_eq!(tbl.remove_range(0x10_0000, 0x100), 1);
        assert!(tbl.lookup_va(0x10_0000).is_none());
        tbl.clear();
        assert!(tbl.is_empty());
    }

    #[test]
    fn bypass_gate_budget_cap_overlap_and_domain_invalidation() {
        // Opt-in kill-switch requires BOTH patcher_v2=1 AND bypass=1.
        assert!(!parse_patcher_v2_bypass_gate(false, None));
        assert!(!parse_patcher_v2_bypass_gate(false, Some("1")));
        assert!(!parse_patcher_v2_bypass_gate(true, None));
        assert!(!parse_patcher_v2_bypass_gate(true, Some("0")));
        assert!(!parse_patcher_v2_bypass_gate(true, Some("off")));
        assert!(parse_patcher_v2_bypass_gate(true, Some("1")));
        assert!(parse_patcher_v2_bypass_gate(true, Some("ON")));
        assert!(parse_patcher_v2_bypass_gate(true, Some("true")));
        assert!(parse_patcher_v2_bypass_gate(true, Some("yes")));

        let mut tbl = GuestVaToBindlessTable::new();
        tbl.sync_context(10, 0xAAA, [1, 2, 3]);

        let dom_table = super::super::stage::DOMAIN_TABLE;
        let dom_placed = super::super::stage::DOMAIN_PLACED;

        // Invalid domain / record_key rejected.
        assert!(!tbl.upsert_view_bypass(0x10_0000, 0x1000, 42, BYPASS_KIND_BUFFER, 0, 4, 0, 1));
        assert!(!tbl.upsert_view_bypass(0x10_0000, 0x1000, 42, BYPASS_KIND_BUFFER, 0, 4, dom_placed, 0));

        // Insert table-domain and placed-domain entries.
        assert!(tbl.upsert_view_bypass(0x10_0000, 0x1000, 42, BYPASS_KIND_BUFFER, 41, 4, dom_table, 0x11));
        assert!(tbl.upsert_view_bypass(0x20_0000, 0x2000, 43, BYPASS_KIND_BUFFER, 0, 16, dom_placed, 0x22));

        // Exact duplicate is free and does not consume budget.
        assert!(!tbl.upsert_view_bypass(0x10_0000, 0x1000, 42, BYPASS_KIND_BUFFER, 41, 4, dom_table, 0x11));
        assert_eq!(tbl.stats().total_updates, 2);
        assert_eq!(tbl.stats().total_deduped_noops, 1);

        // Distinct overlapping view does not evict/thrash existing entry.
        assert!(!tbl.upsert_view_bypass(0x10_0800, 0x1000, 99, BYPASS_KIND_BUFFER, 0, 8, dom_table, 0x33));
        assert!(tbl.lookup_bypass_raw32(0x10_0000, 0x11).is_some());
        assert!(tbl.lookup_bypass_raw32(0x10_0800, 0x33).is_none());

        // Exact (va, record_key) mismatch returns None.
        assert!(tbl.lookup_bypass_raw32(0x10_0000, 0x99).is_none());
        assert!(tbl.lookup_bypass_raw32(0x10_0040, 0x11).is_none());
        let (raw32, dom, fmt, meta) = tbl.lookup_bypass_raw32(0x10_0000, 0x11).unwrap();
        assert_eq!((dom, fmt, meta), (dom_table, 41, 4));
        let dec = raw32.decode_to_bypass_entry(770_622, None);
        assert_eq!(dec.guest_va(), 0x10_0000);
        assert_eq!(dec.raw_fmt(), 41);
        assert_eq!(dec.bindless_index, 42);
        assert_eq!(dec.meta_or_stride, 4);

        // Advancing DOMAIN_TABLE invalidates only table-domain entries; stale snapshots do not downgrade.
        tbl.sync_context(10, 0xAAA, [2, 2, 3]);
        assert!(tbl.lookup_bypass_raw32(0x10_0000, 0x11).is_none());
        assert!(tbl.lookup_bypass_raw32(0x20_0000, 0x22).is_some());
        tbl.sync_context(10, 0xAAA, [1, 1, 1]);
        assert!(tbl.lookup_bypass_raw32(0x20_0000, 0x22).is_some());

        // Switching shader-visible heap clears all entries cleanly.
        tbl.sync_context(10, 0xBBB, [2, 2, 3]);
        assert!(tbl.is_empty());

        // Strict `<60` updates/frame cap accepts exactly 59 updates in a frame.
        tbl.sync_context(11, 0xBBB, [2, 2, 3]);
        let mut accepted = 0u64;
        for i in 0..70u64 {
            if tbl.upsert_view_bypass(
                0x40_0000 + i * 0x100,
                0x80,
                500 + i as u32,
                BYPASS_KIND_BUFFER,
                0,
                4,
                dom_placed,
                100 + i,
            ) {
                accepted += 1;
            }
        }
        assert_eq!(accepted, GUEST_VA_UPDATE_BUDGET_PER_FRAME - 1);
        assert_eq!(tbl.stats().over_budget_frames, 0);
    }

    #[test]
    fn persistent_bindless_slots_stay_1to1_and_isolate_mip_epoch() {
        let mut tbl = PersistentBindlessTable::new();
        let r0 = tbl
            .get_or_assign(0x1000, BindlessHeapKind::Resource, 12, 5, 100)
            .unwrap();
        assert_eq!(r0.slot_index, 12);
        // Same slot index in Sampler heap is independent of Resource heap.
        let s0 = tbl
            .get_or_assign(0x2000, BindlessHeapKind::Sampler, 12, 5, 100)
            .unwrap();
        assert_eq!(s0.heap_kind, BindlessHeapKind::Sampler);
        // Collision inside the same heap is rejected cleanly.
        assert!(tbl.get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 6, 100).is_none());
        // Duplicate lookup returns the original 1:1 slot unchanged.
        assert_eq!(
            tbl.get_or_assign(0x1000, BindlessHeapKind::Resource, 99, 7, 101),
            Some(r0)
        );
        // Updating mip_epoch keeps slot_index and buffer_seq untouched (W18C-1).
        assert_eq!(tbl.update_mip_epoch(0x1000, 9), Some(12));
        let updated = tbl.lookup(0x1000).unwrap();
        assert_eq!(updated.slot_index, 12);
        assert_eq!(updated.mip_epoch, 9);
        assert_eq!(updated.buffer_seq, 100);
        // Monotonic guard ignores older epochs.
        assert_eq!(tbl.update_mip_epoch(0x1000, 3), Some(12));
        assert_eq!(tbl.lookup(0x1000).unwrap().mip_epoch, 9);
        // Release frees the slot for clean reuse.
        assert_eq!(tbl.release(0x1000).unwrap().slot_index, 12);
        assert!(tbl.get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 10, 100).is_some());
        assert_eq!(tbl.len(), 2);
    }
}
