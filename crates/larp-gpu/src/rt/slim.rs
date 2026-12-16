//! `LARP_RT_REHYDRATE_SLIM` (auto: `compact` on `<= 10 GiB` VRAM `low_vram()` cards,
//! `off` on `> 10 GiB` cards; explicit `0`/`off`, `compact`, `positions`, or `1`/`on`/`both`):
//! reduces VRAM footprint for host ray-tracing rehydrated bottom-level acceleration structures
//! (ported from `05-larp-dilih`, re-engineered for ButterCreme's async-compute `rt::buildq`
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
use std::sync::atomic::{AtomicU64, Ordering};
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
/// cards where saving ~200-980 MB of static BLAS VRAM prevents WDDM thrash, and `off` on
/// `> 10 GiB` cards where async compaction adds `+3.35 GB` host WS and mid-tour 32 MiB slab
/// `create_heap` stalls (Bucket 3 VRAM-tier gate); `0` or `off` disables; `1`, `on` or `both`
/// enables both; else the words `compact` and `positions` (joined by `,` or `+`).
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

/// The switch, read once.
pub(super) fn slim() -> Slim {
    static SLIM: OnceLock<Slim> = OnceLock::new();
    *SLIM.get_or_init(|| {
        let text = std::env::var("LARP_RT_REHYDRATE_SLIM").ok();
        let low = crate::cardmem::low_vram();
        let slim = parse(text.as_deref(), low).unwrap_or_else(|bad| {
            tracing::warn!("LARP_RT_REHYDRATE_SLIM={bad} is not 0, compact, positions or 1; off");
            Slim::default()
        });
        if slim != Slim::default() {
            tracing::info!(
                compact = slim.compact,
                positions = slim.positions,
                low_vram = low,
                "LARP_RT_REHYDRATE_SLIM: rehydrated bottom levels compacted once built (compact), copies of positions \
                 left out while no replacement in use reads them (positions)"
            );
        }
        slim
    })
}

/// Whether rehydrated BLAS two-pool compaction (`STAGING_SLABS` -> persistent `SLABS`,
/// `W9C-5` / `17-revive 8e77947`) is active: enabled by default unless
/// `LARP_RT_REHYDRATE_COMPACT=0` (or `LARP_RT_REHYDRATE_SLIM=0` explicitly opts out).
pub(super) fn rehydrate_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let explicit_compact = std::env::var("LARP_RT_REHYDRATE_COMPACT").ok();
        let on = match explicit_compact.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "off" | "false" | "no") => false,
            Some("1" | "on" | "true" | "yes") => true,
            _ => {
                // Respect explicit `LARP_RT_REHYDRATE_SLIM=0|off` opt-out; otherwise
                // two-pool `STAGING_SLABS -> SLABS` compaction is safe & ON by default.
                !std::env::var("LARP_RT_REHYDRATE_SLIM").is_ok_and(|v| {
                    matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
                })
            }
        };
        tracing::info!(
            on,
            "rt: two-pool rehydrated BLAS compaction STAGING_SLABS -> SLABS (LARP_RT_REHYDRATE_COMPACT=0 disables)"
        );
        on
    })
}

/// Whether static rehydrated BLAS compaction is enabled (either via two-pool
/// `LARP_RT_REHYDRATE_COMPACT` default-ON or `LARP_RT_REHYDRATE_SLIM=compact`).
pub(super) fn compact_active() -> bool {
    slim().compact || rehydrate_compact_enabled()
}

/// Minimum uncompacted size for two-pool staging compaction (`4 KiB`, `17-revive 8e77947`).
pub(super) const REHYDRATE_COMPACT_MIN_BYTES: u64 = 4096;

/// Per-submission compaction throttling (`17-revive 8e77947`): caps amortized
/// rehydrated BLAS compaction copies at `<= 4 BLASes` and `<= 16 MiB` per
/// submission epoch while guaranteeing forward progress on single `> 16 MiB` BLASes.
const COMPACT_SUBMISSION_MAX_COUNT: usize = 4;
const COMPACT_SUBMISSION_MAX_BYTES: u64 = 16 << 20;

struct CompactSubmissionBudget {
    epoch: u64,
    count: usize,
    bytes: u64,
}

impl CompactSubmissionBudget {
    const fn new() -> Self {
        Self { epoch: u64::MAX, count: 0, bytes: 0 }
    }

    fn try_admit(&mut self, epoch: u64, size: u64) -> bool {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.count = 0;
            self.bytes = 0;
        }
        if self.count >= COMPACT_SUBMISSION_MAX_COUNT {
            return false;
        }
        if self.count > 0 && self.bytes.saturating_add(size) > COMPACT_SUBMISSION_MAX_BYTES {
            return false;
        }
        self.count += 1;
        self.bytes = self.bytes.saturating_add(size);
        true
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

fn verdict(age: u64, size: u64, written: u64) -> Verdict {
    if age < MIN_AGE {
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

struct Waiting {
    name: u64,
    lease: Weak<Lease>,
    post: Weak<PostBuild>,
    slot: u32,
    at: u64,
}

/// In build order (so in frame order). Lock order: always acquired AFTER `super::MAP`, never before.
static WAITING: Mutex<VecDeque<Waiting>> = Mutex::new(VecDeque::new());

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
        && s.lease.as_ref().is_some_and(|l| Arc::ptr_eq(l, lease))
        && s.compacted.as_ref().is_some_and(|c| Arc::ptr_eq(&c.0, post) && c.1 == slot)
        && !lease.cached.load(Ordering::Relaxed)
}

/// Registers a rehydrated bottom-level structure built with `ALLOW_COMPACTION` to be compacted
/// once its build finishes and it has aged [`MIN_AGE`] frames unchanged.
/// (May be called under `super::MAP`'s lock: `WAITING` is always taken after `MAP`, never before.)
pub(super) fn wait(name: u64, lease: &Arc<Lease>, post: &(Arc<PostBuild>, u32)) {
    let w = Waiting {
        name,
        lease: Arc::downgrade(lease),
        post: Arc::downgrade(&post.0),
        slot: post.1,
        at: crate::frame::current(),
    };
    let gone = {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(w);
        (q.len() > MOST_WAITING).then(|| q.pop_front()).flatten()
    };
    if gone.is_some() {
        add(S_OVERFLOW, 1);
    }
}

struct Job {
    name: u64,
    lease: Arc<Lease>,
    post: Arc<PostBuild>,
    slot: u32,
    from_gpu: u64,
    from_size: u64,
    written: u64,
}

/// Once per frame at RT build recording: compacts up to [`MOST_A_FRAME`] waiting rehydrated
/// structures whose compacted size is already available (checked non-blockingly via
/// `Structure::qword_nowait`). Records directly onto `l` (either `buildq`'s async-compute
/// `HostList` when `compute_pending` is `Some`, or the inline graphics `HostList` otherwise).
pub(super) fn compact_waiting(
    l: &HostList,
    defer_list: &HostList,
    compute_pending: Option<&Arc<buildq::Pending>>,
) {
    let now = crate::frame::current();
    if LOOKED.swap(now, Ordering::Relaxed) == now {
        return;
    }
    let taken: Vec<Waiting> = {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let n = q.iter().take_while(|w| now.saturating_sub(w.at) >= MIN_AGE).count();
        q.drain(..n).collect()
    };
    if taken.is_empty() {
        return;
    }
    let mut back = Vec::new();
    let mut jobs = Vec::new();
    let mut held = Vec::new();
    {
        let m = super::map_read();
        for w in taken {
            let (Some(lease), Some(post)) = (w.lease.upgrade(), w.post.upgrade()) else {
                add(S_ENDED, 1);
                continue;
            };
            let Some(s) = m.as_ref().and_then(|m| m.get(&w.name)).filter(|s| same(s, &lease, &post, w.slot)) else {
                add(S_ENDED, 1);
                held.push(lease);
                continue;
            };
            if jobs.len() >= MOST_A_FRAME {
                back.push(w);
                continue;
            }
            // Non-blocking read: never stall under `MAP.read()` waiting for an in-flight compute build.
            let written = s.compacted.as_ref().map_or(0, Structure::qword_nowait);
            match verdict(now.saturating_sub(w.at), s.size, written) {
                Verdict::Young | Verdict::Unread => back.push(w),
                Verdict::GiveUp => add(S_UNREAD, 1),
                Verdict::NotWorth => add(S_NOT_WORTH, 1),
                Verdict::Compact(compacted_len) => {
                    let epoch = crate::host::submissions().0;
                    let admitted = SUBMISSION_BUDGET
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .try_admit(epoch, compacted_len);
                    if !admitted {
                        back.push(w);
                        continue;
                    }
                    jobs.push(Job {
                        name: w.name,
                        lease,
                        post,
                        slot: w.slot,
                        from_gpu: s.gpu,
                        from_size: s.size,
                        written,
                    });
                }
            }
        }
    }
    drop(held);
    if !back.is_empty() {
        let mut q = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        for w in back.into_iter().rev() {
            q.push_front(w);
        }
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
    crate::barriers::rt_settle(l);
    l.mark_gpu_work();
    l.note_rt_write();
    if compute_pending.is_some() {
        defer_list.note_rt_write();
    }
    crate::cardzones::own(l, "layer: ray-tracing rehydrate compactions (LARP_RT_REHYDRATE_SLIM)");
    // Scoped per-resource AS buffer barriers on only the deduplicated source/destination
    // slabs instead of a full-GPU NULL-resource UAV drain.
    {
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
        if super::enhanced_barriers() {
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
            // SAFETY: an open list; all slab resources live through `keep`/`hold` below.
            unsafe { super::rt_buffer_barriers(l, &barriers) };
        } else {
            let mut uavs: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(seen.len());
            let mut emitted: Vec<*mut std::ffi::c_void> = Vec::with_capacity(seen.len());
            for (job, new) in &jobs {
                for res in [&job.lease.resource, &new.resource] {
                    let raw = res.as_raw();
                    if !emitted.contains(&raw) {
                        emitted.push(raw);
                        uavs.push(super::uav_barrier_for(res));
                    }
                }
            }
            if !uavs.is_empty() {
                // SAFETY: an open list; sources and destinations live through `keep`/`hold`.
                unsafe { l.list7.ResourceBarrier(&uavs) };
            }
        }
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
                    crate::host::retire(s);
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

impl Drop for Swap {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
        let Some(new) = self.new.take() else { return };
        let completed = match &self.compute_fence {
            Some(fence) => buildq::is_fence_done(fence),
            None => self.armed,
        };
        if !completed {
            add(S_UNRUN, 1);
            return;
        }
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
        drop(old);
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

/// Called from `host.rs`'s 1-second timer; logs every 5 seconds only when `LARP_RT_REHYDRATE_SLIM` is enabled.
pub(super) fn second() {
    let slim = slim();
    if slim == Slim::default() {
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
    let c = S.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
    let waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner()).len();
    let total = |i: usize| T[i].load(Ordering::Relaxed);
    tracing::debug!(
        "LARP_RT_REHYDRATE_SLIM={} in the last 5 s: {}; waiting {waiting}, copies in flight {}; so far {:.1} MB of \
         structures and {:.1} MB of copies of positions saved",
        named(slim),
        text(&c, slim, crate::shader_replace::positions_read()),
        IN_FLIGHT.load(Ordering::Relaxed),
        mb(total(S_FROM).saturating_sub(total(S_TO))),
        mb(total(S_POSITION_BYTES)),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
