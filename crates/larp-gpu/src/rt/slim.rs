//! `LARP_RT_REHYDRATE_SLIM` (auto: `compact` on `<= 10 GiB` VRAM `low_vram()` cards,
//! `off` on `> 10 GiB` cards; explicit `0`/`off`, `compact`, `positions`, or `1`/`on`/`both`):
//! reduces VRAM footprint for host ray-tracing rehydrated bottom-level acceleration structures
//! (ported from `05-larp-dilih`, re-engineered for ButterCream's async-compute `rt::buildq`
//! pipeline with zero blocking waits under `MAP.read()` and zero `Arc` ownership cycles).
//!
//! - `compact`: rehydrated bottom levels that do not carry `ALLOW_UPDATE`/`PERFORM_UPDATE`
//!   are built with `ALLOW_COMPACTION`. Once their build finishes on the GPU (checked
//!   non-blockingly via `Structure::qword_nowait` + `buildq::is_pending_done`) and the
//!   structure has lived [`MIN_AGE`] frames unchanged, a later frame records up to
//!   [`MOST_A_FRAME`] compacting copies (`COPY_MODE_COMPACT`) into smaller slab ranges.
//!   Each `Swap` only updates `MAP` AFTER the GPU finishes the copy submission:
//!   - on `buildq`'s async-compute queue: held on the compute `HostList` (`l.hold(Box::new(swap))`)
//!     and verified via `buildq::is_fence_done` when `buildq::retire()` drops owned holds after
//!     `q.fence.GetCompletedValue() >= done` (or abandoned as `S_UNRUN` if dropped unlaunched);
//!   - inline on the title queue: armed in `l.defer_host(...)` and moved to `crate::host::retire`.
//! - `positions`: skips writing bottom-level triangle position copies whenever no active
//!   replacement shader reads them (`!crate::shader_replace::positions_read()`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

use super::{Lease, PostBuild, Structure, buildq};
use crate::host::HostList;

/// The switch's two parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Slim {
    /// Rehydrated bottom levels compacted once built ([`compact_waiting`]).
    pub(super) compact: bool,
    /// Bottom levels' copies of positions left out while nothing reads them.
    pub(super) positions: bool,
}

/// `LARP_RT_REHYDRATE_SLIM`'s value: unset/empty auto-gates `compact` on `low_vram` (`<= 10 GiB`)
/// cards where saving ~200-980 MB of static BLAS VRAM prevents WDDM thrash — excluding Blackwell
/// and non-RX-6000/7000 AMD (matching [`rehydrate_compact_for`] / [`title_spill_compact_for`],
/// `#4149/#4322`) — and `off` on `> 10 GiB` cards where async compaction adds `+3.35 GB` host WS
/// and mid-tour 32 MiB slab `create_heap` stalls (Bucket 3 VRAM-tier gate); `0` or `off` disables;
/// `1`, `on` or `both` enables both; else the words `compact` and `positions` (joined by `,` or `+`).
fn parse(text: Option<&str>, low_vram: bool) -> Result<Slim, String> {
    let text = text.map(str::trim).unwrap_or_default();
    match text {
        "" => return Ok(if low_vram { Slim { compact: true, positions: false } } else { Slim::default() }),
        "0" | "off" => return Ok(Slim::default()),
        "1" | "on" | "both" => return Ok(Slim { compact: true, positions: true }),
        _ => {}
    }
    let mut slim = Slim::default();
    for word in text.split([',', '+']).map(str::trim) {
        match word {
            "compact" => slim.compact = true,
            "positions" => slim.positions = true,
            _ => return Err(text.to_owned()),
        }
    }
    Ok(slim)
}

/// Whether unset/empty `LARP_RT_REHYDRATE_SLIM` auto-enables `compact`:
/// `low_vram` (`<= 10 GiB`), not Blackwell, and either non-AMD or discrete RX 6000/7000
/// (matching [`rehydrate_compact_for`] and [`title_spill_compact_for`], `#4149/#4322`).
#[inline]
const fn auto_compact_for(
    low_vram: bool,
    is_amd: bool,
    is_rx_6000_7000: bool,
    is_blackwell: bool,
) -> bool {
    low_vram && (!is_amd || is_rx_6000_7000) && !is_blackwell
}

/// The switch, read once after `Host` is initialized so Blackwell/AMD exclusions apply.
pub(super) fn slim() -> Slim {
    static SLIM: OnceLock<Slim> = OnceLock::new();
    if let Some(&s) = SLIM.get() {
        return s;
    }
    let text = std::env::var("LARP_RT_REHYDRATE_SLIM").ok();
    let trimmed = text.as_deref().map(str::trim).unwrap_or_default();
    let low = crate::cardmem::low_vram();
    let Some(host) = crate::host::host_if_initialized() else {
        // Do not latch before `Host` init so early queries cannot bypass Blackwell/AMD guards.
        if trimmed.is_empty() {
            return Slim::default();
        }
        return parse(text.as_deref(), false).unwrap_or_default();
    };
    let is_amd = host.is_amd();
    let is_rx_6000_7000 = is_discrete_rx_6000_or_7000(is_amd, host.device_id(), crate::host::on_wine());
    let is_blackwell = !crate::host::on_wine() && host.is_nvidia_blackwell();
    let auto_compact = auto_compact_for(low, is_amd, is_rx_6000_7000, is_blackwell);
    *SLIM.get_or_init(|| {
        let slim = parse(text.as_deref(), auto_compact).unwrap_or_else(|bad| {
            tracing::warn!("LARP_RT_REHYDRATE_SLIM={bad} is not 0, compact, positions or 1; off");
            Slim::default()
        });
        if slim != Slim::default() {
            tracing::info!(
                compact = slim.compact,
                positions = slim.positions,
                low_vram = low,
                auto_compact,
                is_amd,
                is_rx_6000_7000,
                is_blackwell,
                "LARP_RT_REHYDRATE_SLIM: rehydrated bottom levels compacted once built (compact), copies of positions \
                 left out while no replacement in use reads them (positions)"
            );
        } else if low && trimmed.is_empty() && (is_blackwell || (is_amd && !is_rx_6000_7000)) {
            tracing::info!(
                low_vram = low,
                is_amd,
                is_rx_6000_7000,
                is_blackwell,
                "LARP_RT_REHYDRATE_SLIM: auto compact skipped on excluded GPU (Blackwell/RDNA4/APU, #4149/#4322)"
            );
        }
        if !compact_active_for(slim.compact, rehydrate_compact_enabled()) {
            crate::rrraw::state::note_own_compaction_off();
        }
        slim
    })
}

/// True when either `LARP_RT_REHYDRATE_SLIM=compact` or two-pool
/// `LARP_RT_REHYDRATE_COMPACT` is active (prevents `rt/slim.rs` from poisoning
/// `rrraw` on `> 10 GiB` GPUs where `LARP_RT_REHYDRATE_SLIM` defaults off).
#[inline]
const fn compact_active_for(slim_compact: bool, rehydrate_compact: bool) -> bool {
    slim_compact || rehydrate_compact
}

fn parse_bool_opt(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        _ => None,
    }
}

/// Discrete AMD Radeon RX 6000 (RDNA 2) / RX 7000 (RDNA 3) GPU (`02-larpcity
/// 133d929e3 #1423`, GPL-3.0-or-later). Excludes integrated APUs (Rembrandt,
/// Phoenix, Hawk Point, Strix), RDNA 1, and RDNA 4 (RX 9000, `#4149/#4322`).
fn is_discrete_rx_6000_or_7000(is_amd: bool, device_id: Option<u32>, on_wine: bool) -> bool {
    if !is_amd || on_wine {
        return false;
    }
    let Some(id) = device_id else {
        return false;
    };
    !matches!(id, 0x1681 | 0x15bf | 0x15c8 | 0x1900 | 0x1901)
        && matches!(
            crate::amdgen::generation(id),
            Some(crate::amdgen::AmdGen::Rdna2 | crate::amdgen::AmdGen::Rdna3)
        )
}

/// Resolves whether two-pool rehydrated BLAS compaction (`STAGING_SLABS` -> persistent `SLABS`)
/// is active (`W11A+-6b`, `57-larp-more-better af6892c`; `LARP_RT_COMPACT_PREBUILT` alias from
/// `11-larp-rtx 43a87a62`; `W16A-10`, `01-vodka a38d381` `#4149/#4322`; RX 6000/7000 enabled
/// by `02-larpcity 133d929e3 #1423`): explicit `LARP_RT_COMPACT_PREBUILT` wins, then explicit
/// `LARP_RT_REHYDRATE_COMPACT`, then `LARP_RT_REHYDRATE_SLIM=0|off|false|no` opts out, and
/// otherwise enabled when `dedicated > 0`, not Blackwell, and either non-AMD or discrete
/// RX 6000/7000 (excluding RDNA 1, RDNA 4, APUs, and Wine).
fn rehydrate_compact_for(
    prebuilt_env: Option<&str>,
    compact_env: Option<&str>,
    slim_env: Option<&str>,
    dedicated: u64,
    is_amd: bool,
    is_rx_6000_7000: bool,
    is_blackwell: bool,
) -> bool {
    if let Some(explicit) = parse_bool_opt(prebuilt_env) {
        return explicit;
    }
    if let Some(explicit) = parse_bool_opt(compact_env) {
        return explicit;
    }
    if parse_bool_opt(slim_env) == Some(false) {
        return false;
    }
    dedicated > 0 && (!is_amd || is_rx_6000_7000) && !is_blackwell
}

/// Whether rehydrated BLAS two-pool compaction (`STAGING_SLABS` -> persistent `SLABS`,
/// `W9C-5` / `17-revive 8e77947`, guarded by `W11A+-6b` `57-larp-more-better af6892c`,
/// `W16A-10` `01-vodka a38d381` `#4149/#4322`, and `02-larpcity 133d929e3 #1423`) is active.
/// Does not latch before `Host` is initialized so an early `dedicated == 0` query cannot mask the
/// real adapter.
pub(super) fn rehydrate_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let explicit_prebuilt = std::env::var("LARP_RT_COMPACT_PREBUILT").ok();
    let explicit_compact = std::env::var("LARP_RT_REHYDRATE_COMPACT").ok();
    let explicit_slim = std::env::var("LARP_RT_REHYDRATE_SLIM").ok();
    let Some(host) = crate::host::host_if_initialized() else {
        return rehydrate_compact_for(
            explicit_prebuilt.as_deref(),
            explicit_compact.as_deref(),
            explicit_slim.as_deref(),
            0,
            false,
            false,
            false,
        );
    };
    let dedicated = host.adapter_memory();
    let is_amd = host.is_amd();
    let is_rx_6000_7000 = is_discrete_rx_6000_or_7000(is_amd, host.device_id(), crate::host::on_wine());
    let is_rdna4 = host.is_amd_rdna4();
    let is_blackwell = !crate::host::on_wine() && host.is_nvidia_blackwell();
    *ON.get_or_init(|| {
        let on = rehydrate_compact_for(
            explicit_prebuilt.as_deref(),
            explicit_compact.as_deref(),
            explicit_slim.as_deref(),
            dedicated,
            is_amd,
            is_rx_6000_7000,
            is_blackwell,
        );
        if on && is_rdna4 {
            tracing::warn!(
                "LARP_RT_COMPACT_PREBUILT=1 / LARP_RT_REHYDRATE_COMPACT=1 can cause device loss on RDNA 4 (#4149, #4322)"
            );
        }
        tracing::info!(
            on,
            dedicated_mb = dedicated >> 20,
            is_amd,
            is_rx_6000_7000,
            is_rdna4,
            is_blackwell,
            "rt: two-pool rehydrated BLAS compaction STAGING_SLABS -> SLABS (enabled on non-Blackwell NVIDIA/Intel & discrete RX 6000/7000; disabled on RDNA4/APUs/Blackwell; LARP_RT_COMPACT_PREBUILT / LARP_RT_REHYDRATE_COMPACT=0 disables)"
        );
        on
    })
}

/// Whether static rehydrated BLAS compaction is enabled (either via two-pool
/// `LARP_RT_REHYDRATE_COMPACT` default-ON or `LARP_RT_REHYDRATE_SLIM=compact`).
pub(super) fn compact_active() -> bool {
    compact_active_for(slim().compact, rehydrate_compact_enabled())
}

/// Dedicated VRAM ceiling below which eligible leased non-updatable title BLAS spills
/// auto-compact (`W11C-7g`, `01-vodka 41441a0` A2): default OFF on `>= 12 GiB` per Bucket 3.
const TITLE_SPILL_COMPACT_UNDER: u64 = 12 << 30;

fn title_spill_compact_for(
    env: Option<&str>,
    dedicated: u64,
    is_amd: bool,
    is_rx_6000_7000: bool,
    is_blackwell: bool,
) -> bool {
    if let Some(explicit) = parse_bool_opt(env) {
        return explicit;
    }
    dedicated > 0
        && dedicated < TITLE_SPILL_COMPACT_UNDER
        && (!is_amd || is_rx_6000_7000)
        && !is_blackwell
}

/// Whether eligible leased non-updatable compactable title BLAS spills are queued for
/// compaction (`LARP_RT_COMPACT_TITLE_SPILLS`, `W11C-7g`, `01-vodka 41441a0` A2;
/// Blackwell excluded by `01-vodka a38d381` `#4149/#4322`, discrete RX 6000/7000 enabled
/// by `02-larpcity 133d929e3 #1423`).
/// Default OFF on `>= 12 GiB`, `dedicated == 0`, non-6000/7000 AMD, and Blackwell; does not latch before `Host` is ready.
pub(super) fn title_spill_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let env = std::env::var("LARP_RT_COMPACT_TITLE_SPILLS").ok();
    let Some(host) = crate::host::host_if_initialized() else {
        return title_spill_compact_for(env.as_deref(), 0, false, false, false);
    };
    let dedicated = host.adapter_memory();
    let is_amd = host.is_amd();
    let is_rx_6000_7000 = is_discrete_rx_6000_or_7000(is_amd, host.device_id(), crate::host::on_wine());
    let is_rdna4 = host.is_amd_rdna4();
    let is_blackwell = !crate::host::on_wine() && host.is_nvidia_blackwell();
    *ON.get_or_init(|| {
        let on = title_spill_compact_for(env.as_deref(), dedicated, is_amd, is_rx_6000_7000, is_blackwell);
        if on && is_rdna4 {
            tracing::warn!(
                "LARP_RT_COMPACT_TITLE_SPILLS=1 can cause device loss on RDNA 4 (#4149, #4322)"
            );
        }
        if on {
            tracing::info!(
                dedicated_mb = dedicated >> 20,
                is_amd,
                is_blackwell,
                "rt: compacting eligible leased static title BLAS spills (LARP_RT_COMPACT_TITLE_SPILLS=0 disables)"
            );
        }
        on
    })
}

/// Admission predicate for queuing a non-rehydrate leased title BLAS spill into [`wait_batch`].
#[inline]
pub(super) fn compact_title_spill_eligible(
    rehydrate: bool,
    top: bool,
    updating: bool,
    compactable: bool,
    flags: u32,
    leased_uncached: bool,
    size: u64,
) -> bool {
    !rehydrate
        && !top
        && !updating
        && compactable
        && (flags & 0x1 == 0)
        && leased_uncached
        && size >= REHYDRATE_COMPACT_MIN_BYTES
}

/// Minimum uncompacted size for two-pool staging compaction (`16 KiB`, raised from
/// `4 KiB` in `V4-A14`): sub-16 KiB BLASes save `< 10 KiB` each while consuming a
/// per-epoch `CopyRaytracingAccelerationStructure` slot and delaying larger BLASes
/// (avg `191 KiB` in `3.6.0-after`) queued in `WAITING`.
pub(super) const REHYDRATE_COMPACT_MIN_BYTES: u64 = 16 << 10;

/// Per-submission compaction throttling (`17-revive 8e77947`): calm pacing
/// caps amortized rehydrated BLAS compaction copies at `<= 4 BLASes` and
/// `<= 16 MiB` per submission epoch while guaranteeing forward progress on single
/// oversized BLASes. Under `STAGING_SLABS` backlog or VRAM pressure (`BNT-153`),
/// lifts to `MOST_A_FRAME` (`32`) / `96 MiB` per submission, `8`-frame `MIN_AGE`,
/// and `256`-entry scan window with largest-first ordering. Under high pressure
/// (`STAGING_SLABS >= 512 MiB`, `BNT-153` Tier 2), lifts to `128` copies /
/// `128 MiB`, `2`-frame `MIN_AGE` (still fence-gated via `qword_nowait_at`), and
/// bypasses the `1×/frame` `LOOKED` gate so multi-batch frames drain continuously.
const COMPACT_SUBMISSION_MAX_COUNT: usize = 4;
const COMPACT_SUBMISSION_MAX_BYTES: u64 = 16 << 20;
const COMPACT_BACKLOG_MAX_BYTES: u64 = 96 << 20;
const COMPACT_BACKLOG_MIN_AGE: u64 = 8;
const COMPACT_HIGH_MAX_COUNT: usize = 128;
const COMPACT_HIGH_MAX_BYTES: u64 = 128 << 20;
const COMPACT_HIGH_MIN_AGE: u64 = 2;
const BACKLOG_STAGING_BYTES: u64 = 256 << 20;
const HIGH_PRESSURE_STAGING_BYTES: u64 = 512 << 20;
const BACKLOG_WAITING_LEN: usize = 64;
/// Bounded per-frame dead-entry prune and live-entry scan limits inside `compact_waiting`
/// so large `WAITING` queues never hold `WAITING` or `MAP.read()` across thousands of entries.
const COMPACT_PRUNE_CAP: usize = 256;
const COMPACT_SCAN_CAP: usize = 64;
const COMPACT_BACKLOG_SCAN_CAP: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompactDrainPolicy {
    max_count: usize,
    max_bytes: u64,
    min_age: u64,
    scan_cap: usize,
    backlog: bool,
    bypass_looked: bool,
}

#[inline]
const fn compact_drain_policy(
    staging_bytes: u64,
    waiting_len: usize,
    over_target: bool,
) -> CompactDrainPolicy {
    if staging_bytes >= HIGH_PRESSURE_STAGING_BYTES {
        CompactDrainPolicy {
            max_count: COMPACT_HIGH_MAX_COUNT,
            max_bytes: COMPACT_HIGH_MAX_BYTES,
            min_age: COMPACT_HIGH_MIN_AGE,
            scan_cap: COMPACT_BACKLOG_SCAN_CAP,
            backlog: true,
            bypass_looked: true,
        }
    } else if staging_bytes >= BACKLOG_STAGING_BYTES || waiting_len >= BACKLOG_WAITING_LEN || over_target {
        CompactDrainPolicy {
            max_count: MOST_A_FRAME,
            max_bytes: COMPACT_BACKLOG_MAX_BYTES,
            min_age: COMPACT_BACKLOG_MIN_AGE,
            scan_cap: COMPACT_BACKLOG_SCAN_CAP,
            backlog: true,
            bypass_looked: false,
        }
    } else {
        CompactDrainPolicy {
            max_count: COMPACT_SUBMISSION_MAX_COUNT,
            max_bytes: COMPACT_SUBMISSION_MAX_BYTES,
            min_age: MIN_AGE,
            scan_cap: COMPACT_SCAN_CAP,
            backlog: false,
            bypass_looked: false,
        }
    }
}

/// Orders ready compaction candidates when draining a backlog (`BNT-153`):
/// dedicated uncompacted BLASes (`from_size > slab_own`, which spill into
/// `CreateCommittedResource` above `CardBlas` heap size) go first, largest first,
/// so a few copies reclaim tens of MiB immediately instead of tiny entries.
fn prioritize_largest_first<T>(items: &mut [T], slab_own: u64, size_of_item: impl Fn(&T) -> u64) {
    items.sort_by(|a, b| {
        let sa = size_of_item(a);
        let sb = size_of_item(b);
        (sb > slab_own).cmp(&(sa > slab_own)).then_with(|| sb.cmp(&sa))
    });
}

#[derive(Clone, Copy)]
struct CompactSubmissionBudget {
    epoch: u64,
    count: usize,
    bytes: u64,
}

impl CompactSubmissionBudget {
    const fn new() -> Self {
        Self { epoch: u64::MAX, count: 0, bytes: 0 }
    }

    #[inline]
    fn snapshot(&self, epoch: u64) -> Self {
        if self.epoch != epoch { Self { epoch, count: 0, bytes: 0 } } else { *self }
    }

    #[inline]
    fn count_full_for(&self, max_count: usize) -> bool {
        self.count >= max_count
    }

    #[cfg(test)]
    #[inline]
    fn count_full(&self) -> bool {
        self.count_full_for(COMPACT_SUBMISSION_MAX_COUNT)
    }

    fn try_admit_with(&mut self, epoch: u64, size: u64, max_count: usize, max_bytes: u64) -> bool {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.count = 0;
            self.bytes = 0;
        }
        if self.count >= max_count {
            return false;
        }
        if self.count > 0 && self.bytes.saturating_add(size) > max_bytes {
            return false;
        }
        self.count += 1;
        self.bytes = self.bytes.saturating_add(size);
        true
    }

    #[cfg(test)]
    fn try_admit(&mut self, epoch: u64, size: u64) -> bool {
        self.try_admit_with(epoch, size, COMPACT_SUBMISSION_MAX_COUNT, COMPACT_SUBMISSION_MAX_BYTES)
    }
}

static SUBMISSION_BUDGET: Mutex<CompactSubmissionBudget> = Mutex::new(CompactSubmissionBudget::new());

/// The title's `ALLOW_UPDATE` and `PERFORM_UPDATE` build flags.
const ALLOW_UPDATE: u32 = 0x1;
const PERFORM_UPDATE: u32 = 0x20;

/// Whether a rehydrate's structure (`top`, the title's build `flags`) is built with
/// `ALLOW_COMPACTION` to be compacted later.
pub(super) fn compact_at_build(compact: bool, top: bool, flags: u32) -> bool {
    compact && !top && flags & (ALLOW_UPDATE | PERFORM_UPDATE) == 0
}

/// Frames a rehydrated structure stands unchanged before it is compacted.
const MIN_AGE: u64 = 30;
/// Frames after which a structure whose compacted size the card never wrote stops being waited for.
const GIVE_UP: u64 = 3600;
/// Compaction copies recorded a frame, at most (paced at 32/frame to avoid slab alloc spikes).
const MOST_A_FRAME: usize = 32;
/// Structures waiting, at most; past it the oldest go uncompacted.
const MOST_WAITING: usize = 1 << 16;
/// Priority queue cap for dedicated (`lease.len > slab_own`) BLASes (`BNT-153` Tier 2).
const MOST_WAITING_LARGE: usize = 4096;
/// A compaction must save at least this many bytes and an eighth of the structure's range.
const MIN_SAVED: u64 = 1024;

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Young,
    Unread,
    GiveUp,
    NotWorth,
    Compact(u64),
}

fn verdict_with(age: u64, min_age: u64, size: u64, written: u64) -> Verdict {
    if age < min_age {
        return Verdict::Young;
    }
    if written == 0 {
        return if age > GIVE_UP { Verdict::GiveUp } else { Verdict::Unread };
    }
    let len = written.next_multiple_of(256);
    let saved = size.saturating_sub(len);
    if written > size || saved < MIN_SAVED || saved * 8 < size {
        Verdict::NotWorth
    } else {
        Verdict::Compact(len)
    }
}

#[cfg(test)]
fn verdict(age: u64, size: u64, written: u64) -> Verdict {
    verdict_with(age, MIN_AGE, size, written)
}

struct Waiting {
    name: u64,
    lease: Weak<Lease>,
    post: Weak<PostBuild>,
    slot: u32,
    large: bool,
    at: u64,
}

/// Separate priority (`large`: `lease.len > slab_own`, typically dedicated/committed)
/// and regular FIFO queues protected by one mutex so lock ordering never splits.
struct WaitingQueues {
    large: VecDeque<Waiting>,
    regular: VecDeque<Waiting>,
}

impl WaitingQueues {
    const fn new() -> Self {
        Self { large: VecDeque::new(), regular: VecDeque::new() }
    }

    fn push_waiting(&mut self, w: Waiting) -> Option<Waiting> {
        if w.large {
            self.large.retain(|e| e.name != w.name && e.lease.strong_count() > 0 && e.post.strong_count() > 0);
            self.large.push_back(w);
            if self.large.len() > MOST_WAITING_LARGE { self.large.pop_front() } else { None }
        } else {
            self.regular.push_back(w);
            if self.regular.len() > MOST_WAITING { self.regular.pop_front() } else { None }
        }
    }

    fn publish_lens(&self) {
        WAITING_LEN.store(self.regular.len(), Ordering::Release);
        WAITING_LARGE_LEN.store(self.large.len(), Ordering::Release);
    }
}

/// In build order (so in frame order). Lock order: always acquired AFTER `super::MAP`, never before.
static WAITING: Mutex<WaitingQueues> = Mutex::new(WaitingQueues::new());
/// Lock-free mirrors of `WAITING.{regular,large}.len()` updated under `WAITING`.
static WAITING_LEN: AtomicUsize = AtomicUsize::new(0);
static WAITING_LARGE_LEN: AtomicUsize = AtomicUsize::new(0);
/// Count of `Verdict::Unread` entries observed during the most recent `compact_waiting` scan.
static WAITING_UNREAD: AtomicU64 = AtomicU64::new(0);

/// Read-only `rt_split:` telemetry: `[waiting_regular, waiting_large, last_unread]`.
pub(super) fn waiting_telemetry() -> [u64; 3] {
    [
        WAITING_LEN.load(Ordering::Relaxed) as u64,
        WAITING_LARGE_LEN.load(Ordering::Relaxed) as u64,
        WAITING_UNREAD.load(Ordering::Relaxed),
    ]
}

#[inline]
const fn is_large_waiting(lease_len: u64, slab_own: u64) -> bool {
    lease_len > slab_own
}

/// Pure helper splitting returned `Waiting` entries back into `(large, regular)`
/// queues while sorting each ascending by `at` so `push_front` in `.rev()` keeps
/// `pop_aged_bounded` monotonic.
fn requeue_partitioned(
    large_q: &mut VecDeque<Waiting>,
    regular_q: &mut VecDeque<Waiting>,
    items: Vec<Waiting>,
) {
    let mut back_large = Vec::new();
    let mut back_regular = Vec::new();
    for w in items {
        if w.large {
            back_large.push(w);
        } else {
            back_regular.push(w);
        }
    }
    if back_large.len() > 1 {
        back_large.sort_by_key(|w| w.at);
    }
    if back_regular.len() > 1 {
        back_regular.sort_by_key(|w| w.at);
    }
    for w in back_large.into_iter().rev() {
        large_q.push_front(w);
    }
    for w in back_regular.into_iter().rev() {
        regular_q.push_front(w);
    }
}

/// The frame [`compact_waiting`] last looked at the waiting queue.
static LOOKED: AtomicU64 = AtomicU64::new(u64::MAX);

const S_COMPACTED: usize = 0;
const S_FROM: usize = 1;
const S_TO: usize = 2;
const S_CHANGED: usize = 3;
const S_UNRUN: usize = 4;
const S_UNREAD: usize = 5;
const S_NO_RANGE: usize = 6;
const S_NOT_WORTH: usize = 7;
const S_ENDED: usize = 8;
const S_OVERFLOW: usize = 9;
const S_POSITIONS: usize = 10;
const S_POSITION_BYTES: usize = 11;
const COUNTS: usize = 12;
static S: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static T: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

fn add(at: usize, n: u64) {
    S[at].fetch_add(n, Ordering::Relaxed);
    T[at].fetch_add(n, Ordering::Relaxed);
}

fn same(s: &Structure, lease: &Arc<Lease>, post: &Arc<PostBuild>, slot: u32) -> bool {
    !s.top
        && !s.updatable
        && s.compactable
        && s.lease.as_ref().is_some_and(|l| Arc::ptr_eq(l, lease))
        && s.compacted.as_ref().is_some_and(|c| Arc::ptr_eq(&c.0, post) && c.1 == slot)
        && !lease.cached.load(Ordering::Relaxed)
}

/// Registers a batch of rehydrated bottom-level structures built with `ALLOW_COMPACTION` to be
/// compacted once their builds finish and they have aged [`MIN_AGE`] frames unchanged.
/// Acquires `WAITING` once per batch (and drops any overflowed entries outside the lock).
pub(super) fn wait_batch(items: impl IntoIterator<Item = (u64, Arc<Lease>, (Arc<PostBuild>, u32))>) {
    let mut iter = items.into_iter().peekable();
    if iter.peek().is_none() {
        return;
    }
    let at = crate::frame::current();
    let slab_own = super::slab_size() / 2;
    let mut overflow = 0u64;
    let mut evicted = Vec::new();
    {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        for (name, lease, post) in iter {
            let large = is_large_waiting(lease.len, slab_own);
            if let Some(gone) = q.push_waiting(Waiting {
                name,
                lease: Arc::downgrade(&lease),
                post: Arc::downgrade(&post.0),
                slot: post.1,
                large,
                at,
            }) {
                overflow += 1;
                evicted.push(gone);
            }
        }
        q.publish_lens();
    }
    drop(evicted);
    if overflow > 0 {
        add(S_OVERFLOW, overflow);
    }
}

/// Pops at most `scan_cap` live aged entries and prunes at most `prune_cap` dead aged entries
/// from the front of `q` (which is ordered by insertion frame).
fn pop_aged_bounded<T>(
    q: &mut VecDeque<T>,
    now: u64,
    min_age: u64,
    prune_cap: usize,
    scan_cap: usize,
    frame_of: impl Fn(&T) -> u64,
    is_dead: impl Fn(&T) -> bool,
) -> (Vec<T>, Vec<T>) {
    let mut taken = Vec::new();
    let mut pruned = Vec::new();
    while taken.len() < scan_cap {
        let Some(front) = q.front() else { break };
        if now.saturating_sub(frame_of(front)) < min_age {
            break;
        }
        if is_dead(front) {
            if pruned.len() >= prune_cap {
                break;
            }
            if let Some(dead) = q.pop_front() {
                pruned.push(dead);
            }
        } else if let Some(live) = q.pop_front() {
            taken.push(live);
        }
    }
    (taken, pruned)
}

struct Job {
    name: u64,
    lease: Arc<Lease>,
    post: Arc<PostBuild>,
    slot: u32,
    large: bool,
    at: u64,
    from_gpu: u64,
    from_size: u64,
    written: u64,
    compacted_len: u64,
}

/// Once per frame at RT build recording: compacts up to `COMPACT_SUBMISSION_MAX_COUNT` (capped at
/// [`MOST_A_FRAME`]) waiting rehydrated structures whose compacted size is already available
/// (checked non-blockingly via `Structure::qword_nowait`). Records directly onto `l` (either
/// `buildq`'s async-compute `HostList` when `compute_pending` is `Some`, or the inline graphics
/// `HostList` otherwise). `defer_list` may be `None` when the caller already noted `rt_write` on
/// the title list (e.g. `larp-rt-record` async batches).
pub(super) fn compact_waiting(
    l: &HostList,
    defer_list: Option<&HostList>,
    compute_pending: Option<&Arc<buildq::Pending>>,
) {
    let waiting_len = WAITING_LEN.load(Ordering::Acquire);
    let waiting_large_len = WAITING_LARGE_LEN.load(Ordering::Acquire);
    if waiting_len == 0 && waiting_large_len == 0 {
        return;
    }
    let policy = compact_drain_policy(
        super::STAGING_SLABS_BYTES.load(Ordering::Relaxed),
        waiting_len.saturating_add(waiting_large_len),
        crate::cardmem::over_target(),
    );
    let now = crate::frame::current();
    if !policy.bypass_looked
        && (LOOKED.load(Ordering::Relaxed) == now || LOOKED.swap(now, Ordering::Relaxed) == now)
    {
        return;
    }
    if policy.bypass_looked {
        LOOKED.store(now, Ordering::Relaxed);
    }
    let epoch = crate::host::submissions().0;
    let mut local = SUBMISSION_BUDGET.lock().unwrap_or_else(|e| e.into_inner()).snapshot(epoch);
    if local.count_full_for(policy.max_count) {
        return;
    }
    let (taken, pruned) = {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let is_dead = |w: &Waiting| w.lease.strong_count() == 0 || w.post.strong_count() == 0;
        let (mut taken_large, mut pruned_large) = pop_aged_bounded(
            &mut q.large,
            now,
            policy.min_age,
            COMPACT_PRUNE_CAP,
            policy.scan_cap,
            |w| w.at,
            is_dead,
        );
        let reg_scan = policy.scan_cap.saturating_sub(taken_large.len());
        let reg_prune = COMPACT_PRUNE_CAP.saturating_sub(pruned_large.len());
        if reg_scan > 0 {
            let (taken_reg, pruned_reg) = pop_aged_bounded(
                &mut q.regular,
                now,
                policy.min_age,
                reg_prune,
                reg_scan,
                |w| w.at,
                is_dead,
            );
            taken_large.extend(taken_reg);
            pruned_large.extend(pruned_reg);
        }
        q.publish_lens();
        (taken_large, pruned_large)
    };
    if !pruned.is_empty() {
        add(S_ENDED, pruned.len() as u64);
        drop(pruned);
    }
    if taken.is_empty() {
        return;
    }
    let mut back = Vec::new();
    let mut candidates = Vec::new();
    let mut jobs = Vec::new();
    let mut held = Vec::new();
    let (mut ended, mut unread, mut not_worth, mut scan_unread) = (0u64, 0u64, 0u64, 0u64);
    // Poll the RT build compute fence once outside `MAP.read()` instead of per waiting BLAS.
    let done_fence = super::buildq::completed_value();
    let mut iter = taken.into_iter();
    {
        let m = super::map_read();
        for w in iter.by_ref() {
            let (Some(lease), Some(post)) = (w.lease.upgrade(), w.post.upgrade()) else {
                ended += 1;
                continue;
            };
            let Some(s) = m.as_ref().and_then(|m| m.get(&w.name)).filter(|s| same(s, &lease, &post, w.slot)) else {
                ended += 1;
                held.push(lease);
                continue;
            };
            // Non-blocking read: never stall under `MAP.read()` waiting for an in-flight compute build.
            let written = s.compacted.as_ref().map_or(0, |slot| Structure::qword_nowait_at(slot, done_fence));
            match verdict_with(now.saturating_sub(w.at), policy.min_age, s.size, written) {
                Verdict::Young => back.push(w),
                Verdict::Unread => {
                    scan_unread += 1;
                    back.push(w);
                }
                Verdict::GiveUp => unread += 1,
                Verdict::NotWorth => not_worth += 1,
                Verdict::Compact(compacted_len) => {
                    let job = Job {
                        name: w.name,
                        lease,
                        post,
                        slot: w.slot,
                        large: w.large,
                        at: w.at,
                        from_gpu: s.gpu,
                        from_size: s.size,
                        written,
                        compacted_len,
                    };
                    if policy.backlog {
                        candidates.push(job);
                    } else if !local.try_admit_with(
                        epoch,
                        compacted_len,
                        policy.max_count,
                        policy.max_bytes,
                    ) {
                        back.push(w);
                    } else {
                        jobs.push(job);
                        if local.count_full_for(policy.max_count) {
                            break;
                        }
                    }
                }
            }
        }
    }
    WAITING_UNREAD.store(scan_unread, Ordering::Relaxed);
    drop(held);
    if !candidates.is_empty() {
        prioritize_largest_first(&mut candidates, super::slab_size() / 2, |j| j.from_size);
        for j in candidates {
            if local.try_admit_with(epoch, j.compacted_len, policy.max_count, policy.max_bytes) {
                jobs.push(j);
            } else {
                back.push(Waiting {
                    name: j.name,
                    lease: Arc::downgrade(&j.lease),
                    post: Arc::downgrade(&j.post),
                    slot: j.slot,
                    large: j.large,
                    at: j.at,
                });
            }
        }
    }
    if ended > 0 {
        add(S_ENDED, ended);
    }
    if unread > 0 {
        add(S_UNREAD, unread);
    }
    if not_worth > 0 {
        add(S_NOT_WORTH, not_worth);
    }
    if !jobs.is_empty() {
        let mut admitted = Vec::with_capacity(jobs.len());
        let mut b = SUBMISSION_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        for j in jobs {
            if b.try_admit_with(epoch, j.compacted_len, policy.max_count, policy.max_bytes) {
                admitted.push(j);
            } else {
                back.push(Waiting {
                    name: j.name,
                    lease: Arc::downgrade(&j.lease),
                    post: Arc::downgrade(&j.post),
                    slot: j.slot,
                    large: j.large,
                    at: j.at,
                });
            }
        }
        drop(b);
        jobs = admitted;
    }
    back.extend(iter);
    if !back.is_empty() {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let qs = &mut *q;
        requeue_partitioned(&mut qs.large, &mut qs.regular, back);
        q.publish_lens();
    }
    if jobs.is_empty() {
        return;
    }
    // Always place compacted BLASes into persistent `SLABS` (`staging = false`) so
    // transient `STAGING_SLABS` drain cleanly to 0 and release back to D3D12 (`17-revive`).
    let jobs: Vec<(Job, Arc<Lease>)> = jobs
        .into_iter()
        .filter_map(|j| match Lease::take_in(j.written, false) {
            Some(new) => Some((j, Arc::new(new))),
            None => {
                add(S_NO_RANGE, 1);
                None
            }
        })
        .collect();
    if jobs.is_empty() {
        return;
    }
    // Flush any coalesced pending RT build barriers before recording compaction copies (`17-revive`).
    let settled = crate::barriers::rt_settle(l);
    l.mark_gpu_work();
    l.note_rt_write();
    if compute_pending.is_some()
        && let Some(dl) = defer_list
    {
        dl.note_rt_write();
    } else {
        l.note_gfx_rt_write_if(compute_pending.is_some());
    }
    crate::cardzones::own(l, "layer: ray-tracing rehydrate compactions (LARP_RT_REHYDRATE_SLIM)");
    // Scoped per-resource AS buffer barriers on only the deduplicated source/destination
    // slabs instead of a full-GPU NULL-resource UAV drain (skipped when `rt_settle` just
    // emitted the enhanced global barrier covering `BUILD_RTAS|COPY_RTAS -> COPY_RTAS`).
    if !super::enhanced_barriers() || !settled {
        use windows::core::Interface;
        let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(jobs.len() * 2);
        let mut add_res = |res: &ID3D12Resource| {
            let raw = res.as_raw();
            if !seen.contains(&raw) {
                seen.push(raw);
            }
        };
        for (job, new) in &jobs {
            add_res(&job.lease.resource);
            add_res(&new.resource);
        }
        let barriers: Vec<super::RawBufferBarrier> = seen
            .into_iter()
            .map(|raw| {
                super::RawBufferBarrier::from_raw(
                    raw,
                    [
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    ],
                )
            })
            .collect();
        // SAFETY: an open list (`HostList::list7` is always present); all slab resources live through `keep`/`hold` below.
        unsafe { super::rt_buffer_barriers(l, &barriers) };
    }
    let compute_fence = compute_pending.map(|p| {
        // Background rehydrate compaction copies target brand-new `SLABS` leases that are not
        // published into `MAP` until `Swap::drop` after fence completion — record on the
        // streaming BLAS lane (`V3-6.2`) so earlier per-frame TLAS traces never stall on them.
        buildq::note_writes(p, false, true, false);
        buildq::fence_handle(p)
    });
    for (job, new) in jobs {
        // SAFETY: an open list; both buffers stay alive via `keep`/`hold` until the list retires.
        unsafe {
            l.list7.CopyRaytracingAccelerationStructure(
                new.gpu,
                job.from_gpu,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
        }
        l.keep(&job.lease.resource);
        l.keep(&new.resource);
        l.hold(Box::new(job.lease.clone()));
        l.hold(Box::new(new.clone()));
        IN_FLIGHT.fetch_add(1, Ordering::Relaxed);
        if let Some(fence) = compute_fence.clone() {
            // Held on the async-compute `HostList`: dropped by `buildq::retire()` strictly after
            // GPU fence completion (`is_fence_done(&fence) == true`), or dropped unlaunched if the
            // boundary is discarded (`is_fence_done(&fence) == false` -> `S_UNRUN`).
            l.hold(Box::new(Swap {
                name: job.name,
                old: job.lease,
                post: job.post,
                slot: job.slot,
                from: job.from_size,
                new: Some(new),
                armed: false,
                compute_fence: Some(fence),
            }));
        } else {
            let swap = Mutex::new(Some(Swap {
                name: job.name,
                old: job.lease,
                post: job.post,
                slot: job.slot,
                from: job.from_size,
                new: Some(new),
                armed: false,
                compute_fence: None,
            }));
            l.defer_host(move || {
                if let Some(mut s) = swap.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    s.armed = true;
                    crate::host::retire_as(crate::host::Retiring::RtStructure, 0, s);
                }
            });
        }
    }
}

struct Swap {
    name: u64,
    old: Arc<Lease>,
    post: Arc<PostBuild>,
    slot: u32,
    from: u64,
    new: Option<Arc<Lease>>,
    armed: bool,
    compute_fence: Option<Arc<AtomicU64>>,
}

#[inline]
fn can_land_with(
    has_new: bool,
    armed: bool,
    compute_fence: Option<&Arc<AtomicU64>>,
    is_done: impl FnOnce(&Arc<AtomicU64>) -> bool,
) -> bool {
    if !has_new {
        return false;
    }
    match compute_fence {
        Some(fence) => is_done(fence),
        None => armed,
    }
}

impl Swap {
    /// Returns whether this compaction copy has genuinely completed on the GPU
    /// (async-compute fence reached, or inline list armed & retired) and still
    /// owns both `old` and `new` leases.
    #[inline]
    fn can_land(&self) -> bool {
        can_land_with(
            self.new.is_some(),
            self.armed,
            self.compute_fence.as_ref(),
            |f| buildq::is_fence_done(f),
        )
    }
}

impl Drop for Swap {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
        if !self.can_land() {
            let _ = self.new.take();
            add(S_UNRUN, 1);
            return;
        }
        let Some(new) = self.new.take() else { return };
        let to = new.len;
        let old = {
            let mut m = super::map();
            let Some(s) = m
                .as_mut()
                .and_then(|m| m.get_mut(&self.name))
                .filter(|s| same(s, &self.old, &self.post, self.slot))
            else {
                add(S_CHANGED, 1);
                return;
            };
            s.resource = new.resource.clone();
            s.gpu = new.gpu;
            s.size = to;
            s.compactable = false;
            s.compacted = None;
            s.updated = None;
            let old = s.lease.replace(new);
            super::mark_bottom_dirty(self.name);
            super::BOTTOMS.fetch_add(1, Ordering::Release);
            old
        };
        add(S_COMPACTED, 1);
        add(S_FROM, self.from);
        add(S_TO, to);
        // Later flights may have read the old table while the copy ran; retire the
        // replaced generation's lease behind outstanding submissions outside MAP (#4149/#4322).
        if let Some(old_lease) = old {
            crate::host::retire_as(crate::host::Retiring::RtStructure, old_lease.len, old_lease);
        }
    }
}

pub(super) fn positions_skipped(bytes: u64) {
    add(S_POSITIONS, 1);
    add(S_POSITION_BYTES, bytes);
}

pub(super) fn skip_positions() -> bool {
    slim().positions && !crate::shader_replace::positions_read()
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn text(c: &[u64; COUNTS], slim: Slim, read: bool) -> String {
    let compact = if slim.compact {
        format!(
            "rehydrates compacted {} ({:.1} MB -> {:.1} MB, {:.1} MB saved), not worth it {}, ended or rebuilt before \
             their copy {}, abandoned {} (rebuilt or ended before the swap {}, list not run {}, compacted size never \
             written {}, no range {}, waiting past the cap {})",
            c[S_COMPACTED],
            mb(c[S_FROM]),
            mb(c[S_TO]),
            mb(c[S_FROM].saturating_sub(c[S_TO])),
            c[S_NOT_WORTH],
            c[S_ENDED],
            c[S_CHANGED] + c[S_UNRUN] + c[S_UNREAD] + c[S_NO_RANGE] + c[S_OVERFLOW],
            c[S_CHANGED],
            c[S_UNRUN],
            c[S_UNREAD],
            c[S_NO_RANGE],
            c[S_OVERFLOW],
        )
    } else {
        "compaction off".to_owned()
    };
    let positions = match (slim.positions, read) {
        (false, _) => "copies of positions: written (positions off)".to_owned(),
        (true, true) => "copies of positions: kept (a replacement in use reads them)".to_owned(),
        (true, false) => format!(
            "copies of positions not written {} ({:.1} MB saved)",
            c[S_POSITIONS],
            mb(c[S_POSITION_BYTES])
        ),
    };
    format!("{compact}; {positions}")
}

fn named(slim: Slim) -> &'static str {
    match (slim.compact, slim.positions) {
        (true, true) => "1",
        (true, false) => "compact",
        _ => "positions",
    }
}

/// Called from `host.rs`'s 1-second timer; logs every 5 seconds once RT is initialized and
/// either `LARP_RT_REHYDRATE_SLIM` or `LARP_RT_REHYDRATE_COMPACT` is active.
pub(super) fn second() {
    if super::made().is_none() {
        return;
    }
    let slim = slim();
    let compact = compact_active() || title_spill_compact_enabled();
    if !compact && !slim.positions {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let due = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        match *last {
            Some(at) if now.duration_since(at) < Duration::from_secs(5) => false,
            _ => {
                *last = Some(now);
                true
            }
        }
    };
    if !due {
        return;
    }
    let effective = Slim { compact, positions: slim.positions };
    let c = S.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
    let waiting = WAITING_LEN.load(Ordering::Relaxed);
    let total = |i: usize| T[i].load(Ordering::Relaxed);
    tracing::debug!(
        "LARP_RT_REHYDRATE_SLIM={} in the last 5 s: {}; waiting {waiting}, copies in flight {}; so far {:.1} MB of \
         structures and {:.1} MB of copies of positions saved",
        named(effective),
        text(&c, effective, crate::shader_replace::positions_read()),
        IN_FLIGHT.load(Ordering::Relaxed),
        mb(total(S_FROM).saturating_sub(total(S_TO))),
        mb(total(S_POSITION_BYTES)),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_compact_excludes_blackwell_and_non_6000_7000_amd() {
        let compact_only = Slim { compact: true, positions: false };
        assert!(!auto_compact_for(false, false, false, false));
        assert!(!auto_compact_for(false, true, true, false));
        assert!(auto_compact_for(true, false, false, false));
        assert!(auto_compact_for(true, true, true, false));
        assert!(!auto_compact_for(true, false, false, true)); // 8 GB Blackwell (RTX 5060/5060 Ti)
        assert!(!auto_compact_for(true, true, false, false)); // RDNA 1 / RDNA 4 / APU
        assert_eq!(parse(None, auto_compact_for(true, false, false, true)), Ok(Slim::default()));
        assert_eq!(parse(Some(""), auto_compact_for(true, true, false, false)), Ok(Slim::default()));
        assert_eq!(parse(Some("compact"), auto_compact_for(true, false, false, true)), Ok(compact_only));
        assert_eq!(parse(None, auto_compact_for(true, false, false, false)), Ok(compact_only));
        assert_eq!(parse(None, auto_compact_for(true, true, true, false)), Ok(compact_only));
    }

    #[test]
    fn rehydrate_slim_switch_parses_values() {
        let both = Slim { compact: true, positions: true };
        let compact_only = Slim { compact: true, positions: false };
        assert_eq!(parse(None, true), Ok(compact_only));
        assert_eq!(parse(Some(""), true), Ok(compact_only));
        assert_eq!(parse(None, false), Ok(Slim::default()));
        assert_eq!(parse(Some(""), false), Ok(Slim::default()));
        for off in ["0", "off", " 0 "] {
            assert_eq!(parse(Some(off), true), Ok(Slim::default()), "{off:?}");
            assert_eq!(parse(Some(off), false), Ok(Slim::default()), "{off:?}");
        }
        for on in ["1", "on", "both", "compact,positions", "positions+compact", " compact , positions "] {
            assert_eq!(parse(Some(on), false), Ok(both), "{on:?}");
        }
        assert_eq!(parse(Some("compact"), false), Ok(compact_only));
        assert_eq!(parse(Some("positions"), false), Ok(Slim { compact: false, positions: true }));
        assert_eq!(parse(Some("2"), false), Err("2".to_owned()));
        assert_eq!(parse(Some("compact,shadows"), false), Err("compact,shadows".to_owned()));
    }

    #[test]
    fn rehydrate_compact_allows_discrete_rx_6000_7000_and_excludes_rdna4_apus_and_blackwell() {
        assert!(!rehydrate_compact_for(None, None, None, 0, false, false, false));
        assert!(!rehydrate_compact_for(None, None, None, 0, true, true, false));
        assert!(!rehydrate_compact_for(None, None, None, 16 << 30, true, false, false));
        assert!(rehydrate_compact_for(None, None, None, 12 << 30, true, true, false));
        assert!(!rehydrate_compact_for(None, None, None, 16 << 30, false, false, true));
        assert!(rehydrate_compact_for(None, None, None, 12 << 30, false, false, false));
        assert!(!rehydrate_compact_for(None, None, Some("0"), 12 << 30, false, false, false));
        assert!(!rehydrate_compact_for(None, None, Some("off"), 12 << 30, false, false, false));
        assert!(rehydrate_compact_for(None, None, Some("positions"), 12 << 30, false, false, false));
        assert!(rehydrate_compact_for(None, Some("1"), Some("0"), 0, true, false, true));
        assert!(!rehydrate_compact_for(None, Some("0"), Some("1"), 24 << 30, false, false, false));
        assert!(rehydrate_compact_for(Some("1"), Some("0"), Some("0"), 0, true, false, true));
        assert!(!rehydrate_compact_for(Some("0"), Some("1"), Some("1"), 24 << 30, false, false, false));

        // Discrete RX 6000/7000 (incl. Navi 33 RX 7600M XT 0x73F0) enabled on native Windows.
        for id in [0x73BF, 0x73DF, 0x73FF, 0x73F0, 0x744C, 0x747E, 0x7480] {
            assert!(is_discrete_rx_6000_or_7000(true, Some(id), false), "{id:#x}");
            assert!(!is_discrete_rx_6000_or_7000(true, Some(id), true), "wine {id:#x}");
            assert!(!is_discrete_rx_6000_or_7000(false, Some(id), false), "non-amd {id:#x}");
        }
        // APUs (Rembrandt, Phoenix, Hawk Point, Strix), RDNA 1, and RDNA 4 excluded.
        for id in [0x1681, 0x15BF, 0x15C8, 0x1900, 0x1901, 0x150E, 0x1586, 0x731F, 0x7550] {
            assert!(!is_discrete_rx_6000_or_7000(true, Some(id), false), "{id:#x}");
        }
    }

    #[test]
    fn title_spill_compact_is_low_vram_gated_and_rejects_updatable() {
        assert!(!title_spill_compact_for(None, 0, false, false, false));
        assert!(title_spill_compact_for(None, 8 << 30, false, false, false));
        assert!(title_spill_compact_for(None, 10 << 30, false, false, false));
        assert!(title_spill_compact_for(None, 8 << 30, true, true, false));
        assert!(!title_spill_compact_for(None, 8 << 30, true, false, false));
        assert!(!title_spill_compact_for(None, 8 << 30, false, false, true));
        assert!(!title_spill_compact_for(None, 12 << 30, false, false, false));
        assert!(!title_spill_compact_for(None, 32 << 30, false, false, false));
        assert!(title_spill_compact_for(Some("1"), 32 << 30, true, false, true));
        assert!(!title_spill_compact_for(Some("0"), 8 << 30, false, false, false));

        assert!(compact_title_spill_eligible(false, false, false, true, 0, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(true, false, false, true, 0, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, true, false, true, 0, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, false, true, true, 0, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, false, false, false, 0, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, false, false, true, 0x1, true, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, false, false, true, 0, false, REHYDRATE_COMPACT_MIN_BYTES));
        assert!(!compact_title_spill_eligible(false, false, false, true, 0, true, REHYDRATE_COMPACT_MIN_BYTES - 1));
    }

    #[test]
    fn only_static_bottom_levels_compact_at_build() {
        const PREFER_FAST_TRACE: u32 = 0x4;
        assert!(compact_at_build(true, false, 0));
        assert!(compact_at_build(true, false, PREFER_FAST_TRACE));
        assert!(!compact_at_build(false, false, 0));
        assert!(!compact_at_build(true, true, 0));
        assert!(!compact_at_build(true, false, ALLOW_UPDATE));
        assert!(!compact_at_build(true, false, PERFORM_UPDATE | ALLOW_UPDATE));
        assert!(!compact_at_build(true, false, PERFORM_UPDATE));
    }

    #[test]
    fn slim_verdict_enforces_age_and_savings_thresholds() {
        let size = 64 << 10;
        assert_eq!(verdict(MIN_AGE - 1, size, 20_000), Verdict::Young);
        assert_eq!(verdict(MIN_AGE, size, 0), Verdict::Unread);
        assert_eq!(verdict(GIVE_UP, size, 0), Verdict::Unread);
        assert_eq!(verdict(GIVE_UP + 1, size, 0), Verdict::GiveUp);
        assert_eq!(verdict(MIN_AGE, size, 20_000), Verdict::Compact(20_224));
        assert_eq!(verdict(MIN_AGE, size, size - size / 8), Verdict::Compact(size - size / 8));
        assert_eq!(verdict(MIN_AGE, size, size - size / 8 + 1), Verdict::NotWorth);
        assert_eq!(verdict(MIN_AGE, 2048, 1024), Verdict::Compact(1024));
        assert_eq!(verdict(MIN_AGE, 2048, 1280), Verdict::NotWorth);
        assert_eq!(verdict(MIN_AGE, size, size + 1), Verdict::NotWorth);
        assert_eq!(verdict(MIN_AGE, size, size), Verdict::NotWorth);
    }

    #[test]
    fn slim_line_formats_savings() {
        let mut c = [0u64; COUNTS];
        c[S_COMPACTED] = 3;
        c[S_FROM] = 3 << 20;
        c[S_TO] = 1 << 20;
        c[S_CHANGED] = 1;
        c[S_UNRUN] = 2;
        c[S_POSITIONS] = 4;
        c[S_POSITION_BYTES] = 5 << 19;
        let both = Slim { compact: true, positions: true };
        let t = text(&c, both, false);
        assert!(t.starts_with("rehydrates compacted 3 (3.0 MB -> 1.0 MB, 2.0 MB saved)"), "{t}");
        assert!(t.contains("abandoned 3 (rebuilt or ended before the swap 1, list not run 2,"), "{t}");
        assert!(t.ends_with("copies of positions not written 4 (2.5 MB saved)"), "{t}");
        assert!(text(&c, both, true).ends_with("kept (a replacement in use reads them)"));
        assert_eq!(named(both), "1");
    }

    #[test]
    fn compact_submission_budget_caps_count_and_bytes_with_oversized_progress() {
        let mut b = CompactSubmissionBudget::new();
        // Up to 4 BLASes in one submission epoch (1 MiB each).
        for _ in 0..4 {
            assert!(b.try_admit(10, 1 << 20));
        }
        assert!(!b.try_admit(10, 1 << 20));
        // New submission epoch resets budget; 10 MiB + 8 MiB > 16 MiB rejects 2nd.
        assert!(b.try_admit(11, 10 << 20));
        assert!(!b.try_admit(11, 8 << 20));
        assert!(b.try_admit(11, 6 << 20));
        // Single oversized BLAS (> 16 MiB) still makes forward progress when count == 0.
        assert!(b.try_admit(12, 24 << 20));
        assert!(!b.try_admit(12, 4 << 10));
        // Snapshot resets on new epoch and does not mutate the source budget.
        let mut snap = b.snapshot(13);
        assert!(!snap.count_full());
        for _ in 0..COMPACT_SUBMISSION_MAX_COUNT {
            assert!(snap.try_admit(13, 1 << 20));
        }
        assert!(snap.count_full());
        assert_eq!(b.epoch, 12);
    }

    #[test]
    fn pop_aged_bounded_respects_age_prune_cap_scan_cap_and_fifo() {
        // (id, frame, dead)
        let mut q = VecDeque::from([
            (1u32, 0u64, true),
            (2, 1, false),
            (3, 2, true),
            (4, 3, false),
            (5, 4, false),
            (6, 90, false), // young at now=100, min_age=30
        ]);
        let (taken, pruned) = pop_aged_bounded(&mut q, 100, 30, 2, 2, |e| e.1, |e| e.2);
        assert_eq!(taken.iter().map(|e| e.0).collect::<Vec<_>>(), vec![2, 4]);
        assert_eq!(pruned.iter().map(|e| e.0).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(q.iter().map(|e| e.0).collect::<Vec<_>>(), vec![5, 6]);

        // Second call hits young cutoff and stops before id=6.
        let (taken2, pruned2) = pop_aged_bounded(&mut q, 100, 30, 2, 4, |e| e.1, |e| e.2);
        assert_eq!(taken2.iter().map(|e| e.0).collect::<Vec<_>>(), vec![5]);
        assert!(pruned2.is_empty());
        assert_eq!(q.iter().map(|e| e.0).collect::<Vec<_>>(), vec![6]);

        // Prune cap stops cleanly when the front is packed with dead entries.
        let mut dead_q: VecDeque<(u32, u64, bool)> = (0..10).map(|i| (i, 0, true)).collect();
        let (t3, p3) = pop_aged_bounded(&mut dead_q, 100, 30, 3, 4, |e| e.1, |e| e.2);
        assert!(t3.is_empty());
        assert_eq!(p3.len(), 3);
        assert_eq!(dead_q.len(), 7);
    }

    #[test]
    fn swap_can_land_checks_fence_and_armed_state() {
        let done_fence = Arc::new(AtomicU64::new(42));
        let pending_fence = Arc::new(AtomicU64::new(0));
        let lost_fence = Arc::new(AtomicU64::new(u64::MAX));
        // Without a live D3D12 compute queue, `buildq::is_fence_done` fails closed (`false`).
        assert!(!can_land_with(true, true, Some(&pending_fence), |f| buildq::is_fence_done(f)));
        assert!(!can_land_with(true, true, Some(&lost_fence), |f| buildq::is_fence_done(f)));
        assert!(!can_land_with(true, true, Some(&done_fence), |f| buildq::is_fence_done(f)));

        // Production predicate `can_land_with` under simulated fence completion.
        let fence_done = |completed: u64| {
            move |f: &Arc<AtomicU64>| {
                let v = f.load(Ordering::Acquire);
                v != 0 && v != u64::MAX && completed >= v
            }
        };
        assert!(!can_land_with(false, true, Some(&done_fence), fence_done(42)));
        assert!(!can_land_with(true, false, None, fence_done(42)));
        assert!(can_land_with(true, true, None, fence_done(42)));
        assert!(!can_land_with(true, true, Some(&pending_fence), fence_done(42)));
        assert!(!can_land_with(true, true, Some(&lost_fence), fence_done(42)));
        assert!(!can_land_with(true, false, Some(&done_fence), fence_done(41)));
        assert!(can_land_with(true, false, Some(&done_fence), fence_done(42)));
    }

    #[test]
    fn bnt153_backlog_policy_lifts_limits_and_orders_largest_dedicated_first() {
        let calm = compact_drain_policy(BACKLOG_STAGING_BYTES - 1, BACKLOG_WAITING_LEN - 1, false);
        assert_eq!(
            calm,
            CompactDrainPolicy {
                max_count: COMPACT_SUBMISSION_MAX_COUNT,
                max_bytes: COMPACT_SUBMISSION_MAX_BYTES,
                min_age: MIN_AGE,
                scan_cap: COMPACT_SCAN_CAP,
                backlog: false,
                bypass_looked: false,
            }
        );
        for (staging, waiting, over) in [
            (BACKLOG_STAGING_BYTES, 0, false),
            (HIGH_PRESSURE_STAGING_BYTES - 1, 0, false),
            (0, BACKLOG_WAITING_LEN, false),
            (0, 0, true),
        ] {
            let p = compact_drain_policy(staging, waiting, over);
            assert_eq!(
                p,
                CompactDrainPolicy {
                    max_count: MOST_A_FRAME,
                    max_bytes: COMPACT_BACKLOG_MAX_BYTES,
                    min_age: COMPACT_BACKLOG_MIN_AGE,
                    scan_cap: COMPACT_BACKLOG_SCAN_CAP,
                    backlog: true,
                    bypass_looked: false,
                }
            );
            assert_eq!(verdict_with(COMPACT_BACKLOG_MIN_AGE - 1, p.min_age, 64 << 10, 20_000), Verdict::Young);
            assert_eq!(verdict_with(COMPACT_BACKLOG_MIN_AGE, p.min_age, 64 << 10, 20_000), Verdict::Compact(20_224));
        }
        let high = compact_drain_policy(HIGH_PRESSURE_STAGING_BYTES, 0, false);
        assert_eq!(
            high,
            CompactDrainPolicy {
                max_count: COMPACT_HIGH_MAX_COUNT,
                max_bytes: COMPACT_HIGH_MAX_BYTES,
                min_age: COMPACT_HIGH_MIN_AGE,
                scan_cap: COMPACT_BACKLOG_SCAN_CAP,
                backlog: true,
                bypass_looked: true,
            }
        );
        assert_eq!(verdict_with(COMPACT_HIGH_MIN_AGE - 1, high.min_age, 64 << 10, 20_000), Verdict::Young);
        assert_eq!(verdict_with(COMPACT_HIGH_MIN_AGE, high.min_age, 64 << 10, 20_000), Verdict::Compact(20_224));

        let mut b = CompactSubmissionBudget::new();
        let bp = compact_drain_policy(BACKLOG_STAGING_BYTES, 0, false);
        for _ in 0..MOST_A_FRAME {
            assert!(b.try_admit_with(5, 2 << 20, bp.max_count, bp.max_bytes));
        }
        assert!(!b.try_admit_with(5, 2 << 20, bp.max_count, bp.max_bytes));
        assert!(b.count_full_for(bp.max_count));
        // Byte cap stops at 96 MiB even with count slots remaining.
        assert!(b.try_admit_with(6, 64 << 20, bp.max_count, bp.max_bytes));
        assert!(!b.try_admit_with(6, 40 << 20, bp.max_count, bp.max_bytes));
        assert!(b.try_admit_with(6, 32 << 20, bp.max_count, bp.max_bytes));
        // High-pressure tier admits 128 copies / 128 MiB per epoch.
        for _ in 0..COMPACT_HIGH_MAX_COUNT {
            assert!(b.try_admit_with(7, 1 << 20, high.max_count, high.max_bytes));
        }
        assert!(!b.try_admit_with(7, 1 << 20, high.max_count, high.max_bytes));
        assert!(b.try_admit_with(8, 96 << 20, high.max_count, high.max_bytes));
        assert!(!b.try_admit_with(8, 40 << 20, high.max_count, high.max_bytes));
        assert!(b.try_admit_with(8, 32 << 20, high.max_count, high.max_bytes));

        let mut items: Vec<(&str, u64)> = vec![
            ("tiny", 32 << 10),
            ("slab_edge", 2 << 20),
            ("committed_9m", 9 << 20),
            ("mid_512k", 512 << 10),
            ("committed_24m", 24 << 20),
            ("committed_3m", 3 << 20),
        ];
        prioritize_largest_first(&mut items, 2 << 20, |e| e.1);
        assert_eq!(
            items.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec!["committed_24m", "committed_9m", "committed_3m", "slab_edge", "mid_512k", "tiny"]
        );
    }

    #[test]
    fn bnt153_tier2_large_queue_routes_separately_and_requeues_monotonically() {
        assert!(!is_large_waiting(2 << 20, 2 << 20));
        assert!(is_large_waiting((2 << 20) + 256, 2 << 20));

        let mut qs = WaitingQueues::new();
        let mk = |name: u64, large: bool, at: u64| Waiting {
            name,
            lease: Weak::new(),
            post: Weak::new(),
            slot: 0,
            large,
            at,
        };
        // `push_waiting` drops dead entries in `large` so `MOST_WAITING_LARGE` cannot fill with stale weaks.
        assert!(qs.push_waiting(mk(1, true, 10)).is_none());
        assert!(qs.push_waiting(mk(2, true, 12)).is_none());
        assert_eq!(qs.large.len(), 1);
        assert_eq!(qs.large[0].name, 2);

        // `requeue_partitioned` preserves queue separation and monotonic `at` order.
        let mut lq = VecDeque::from([mk(10, true, 50)]);
        let mut rq = VecDeque::from([mk(20, false, 60)]);
        requeue_partitioned(
            &mut lq,
            &mut rq,
            vec![mk(3, false, 40), mk(4, true, 30), mk(5, false, 15), mk(6, true, 10)],
        );
        assert_eq!(lq.iter().map(|w| (w.name, w.at)).collect::<Vec<_>>(), vec![(6, 10), (4, 30), (10, 50)]);
        assert_eq!(rq.iter().map(|w| (w.name, w.at)).collect::<Vec<_>>(), vec![(5, 15), (3, 40), (20, 60)]);
    }

    #[test]
    fn compact_active_for_matches_both_compaction_paths() {
        assert!(!compact_active_for(false, false));
        assert!(compact_active_for(true, false));
        assert!(compact_active_for(false, true));
        assert!(compact_active_for(true, true));
    }
}
