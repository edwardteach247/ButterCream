//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept (up to [`HOME_MOST`]
//! reset allocators per kind, unless [`crate::list::keep_command_memory`] is set)
//! for its owning thread's next need. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: for direct lists, copy lists, and compute lists
/// (`LARP_COMPUTE_QUEUE=compute` and `LARP_RT_BUILD_QUEUE=compute`).
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// Maximum reset allocators of one kind retained per thread [`Home`] pool
/// (`02-larpcity 92a9e408`). Excess allocators returned after a startup burst
/// are dropped outside the pool lock unless [`crate::list::keep_command_memory`]
/// exempts the host (e.g. Intel Windows).
const HOME_MOST: usize = 16;

/// Whether a [`Home`] already holding `kept` reset allocators of one kind keeps
/// one more: below [`HOME_MOST`], or always when `keep_all` is set.
#[inline]
fn home_keeps(kept: usize, keep_all: bool) -> bool {
    keep_all || kept < HOME_MOST
}

/// Per-thread LIFO pool of reset allocators by kind (`DIRECT`, `COPY`, `COMPUTE`).
/// Keeping each thread's allocators affine to their owning thread prevents
/// heavy render-thread allocators (which grow to peak command size forever across
/// `Reset()`) from cross-contaminating light worker threads (`#5573`).
struct Home<'a, T> {
    by_kind: Mutex<[Vec<T>; 3]>,
    free_count: &'a AtomicUsize,
}

impl<'a, T> Home<'a, T> {
    fn new(free_count: &'a AtomicUsize) -> Self {
        Self {
            by_kind: Mutex::new([Vec::new(), Vec::new(), Vec::new()]),
            free_count,
        }
    }

    /// Keeps `item` for a later [`Home::pop`] if [`home_keeps`] permits, else
    /// returns it so the caller drops it outside the pool lock.
    fn keep(&self, kind: usize, item: T, keep_all: bool) -> Option<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        if !home_keeps(by_kind[kind].len(), keep_all) {
            return Some(item);
        }
        by_kind[kind].push(item);
        self.free_count.fetch_add(1, Relaxed);
        None
    }

    fn pop(&self, kind: usize) -> Option<T> {
        let item = self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].pop()?;
        self.free_count.fetch_sub(1, Relaxed);
        Some(item)
    }

    fn drain_all(&self) -> Vec<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = Vec::new();
        for kind in by_kind.iter_mut() {
            drained.extend(kind.drain(..));
        }
        if !drained.is_empty() {
            self.free_count.fetch_sub(drained.len(), Relaxed);
        }
        drained
    }

    fn trim_to(&self, keep: usize) -> Vec<T> {
        let Ok(mut by_kind) = self.by_kind.try_lock() else {
            return Vec::new();
        };
        let mut dropped = Vec::new();
        for kind in by_kind.iter_mut() {
            while kind.len() > keep {
                if let Some(item) = kind.pop() {
                    dropped.push(item);
                }
            }
        }
        if !dropped.is_empty() {
            self.free_count.fetch_sub(dropped.len(), Relaxed);
        }
        dropped
    }
}

impl<T> Drop for Home<'_, T> {
    fn drop(&mut self) {
        // A returning lease or background resetter may have upgraded its `Weak`
        // just before thread exit; account for any remaining items when the last
        // `Arc<Home>` drops so `FREE_COUNT` never leaks (`54-opex 276b371` `#3474`).
        let queues = self.by_kind.get_mut().unwrap_or_else(|e| e.into_inner());
        let remaining: usize = queues.iter().map(Vec::len).sum();
        if remaining > 0 {
            self.free_count.fetch_sub(remaining, Relaxed);
        }
    }
}

type AllocatorHome = Home<'static, Arc<Pooled>>;

/// Bit 31 of `Pooled::leases_and_taken`: set while this allocator is held in a
/// thread's [`Taken`] frame cache so new lists may still be opened on it.
/// Bits 0..31 hold the active lease count. Combining both in ONE atomic makes
/// `claim` / `Lease::closed` / `Lease::drop` / `Taken::let_go` 100% lock-free!
const TAKEN_BIT: u32 = 1u32 << 31;

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    home: Weak<AllocatorHome>,
    /// True while a command list is actively open/recording on this allocator.
    recording: AtomicBool,
    /// Packed `(taken << 31) | active_leases` — zero mutexes on open/close/drop!
    leases_and_taken: std::sync::atomic::AtomicU32,
    /// Last frame a list was opened on it (`LARP_RAM_ALLOC_IDLE` and diagnostics/debug).
    last_frame: AtomicU64,
    /// Frame this allocator was created in (`LARP_RAM_ALLOC_RENEW`).
    born: u64,
}

// SAFETY: D3D12 allocators may be used from any thread; every recording use is
// claimed atomically via `recording` CAS (`Acquire`/`Release`) and reset runs
// only once `leases_and_taken` reaches exact 0 (`AcqRel`).
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list (lock-free!).
    #[inline]
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, std::sync::atomic::Ordering::Release);
        }
        // `prev == 1` means `TAKEN_BIT == 0` AND active leases just dropped 1 -> 0:
        // we are the unique last owner and must reset/return it now.
        if self
            .pooled
            .leases_and_taken
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            free(self.pooled.clone());
        }
    }
}

/// Opt-in command-allocator RAM lifecycle (`Mangrove VIr 5765dd7`, default `0` = off):
/// - `LARP_RAM_ALLOC_IDLE=<frames>`: release reset allocators unused for `<frames>` frames.
/// - `LARP_RAM_ALLOC_RENEW=<frames>`: drop allocators older than `<frames>` frames on reset
///   instead of returning them, shedding one-off load high-water marks.
fn frames_of(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0)
}

fn idle_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| frames_of(std::env::var("LARP_RAM_ALLOC_IDLE").ok().as_deref()))
}

fn renew_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| frames_of(std::env::var("LARP_RAM_ALLOC_RENEW").ok().as_deref()))
}

fn goes(now: u64, last: u64, born: u64, idle: u64, renew: u64) -> (bool, bool) {
    (
        idle != 0 && now.saturating_sub(last) >= idle,
        renew != 0 && now.saturating_sub(born) >= renew,
    )
}

/// Allocators released by `LARP_RAM_ALLOC_IDLE` (`[0]`) and `LARP_RAM_ALLOC_RENEW` (`[1]`).
static RAM_GONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Snapshot `[alive, reset_and_free, released_idle, released_renewed]` for RAM reporting.
#[allow(dead_code)]
pub(crate) fn ram_counts() -> [u64; 4] {
    [
        COUNTS[ALIVE].load(Relaxed),
        FREE_COUNT.load(Relaxed) as u64,
        RAM_GONE[0].load(Relaxed),
        RAM_GONE[1].load(Relaxed),
    ]
}

fn release_idle(home: &AllocatorHome, now: u64, idle: u64) {
    let gone: Vec<Arc<Pooled>> = {
        let mut by_kind = home.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut old = Vec::new();
        for q in by_kind.iter_mut() {
            let (out, kept): (Vec<_>, Vec<_>) = q
                .drain(..)
                .partition(|p| goes(now, p.last_frame.load(Relaxed), p.born, idle, 0).0);
            *q = kept;
            old.extend(out);
        }
        old
    };
    if !gone.is_empty() {
        FREE_COUNT.fetch_sub(gone.len(), Relaxed);
        RAM_GONE[0].fetch_add(gone.len() as u64, Relaxed);
        crate::host::reap_now(0, gone);
    }
}

fn release_idle_everywhere() {
    let idle = idle_frames();
    if idle == 0 {
        return;
    }
    let now = crate::queue::presented();
    let homes: Vec<Arc<AllocatorHome>> = {
        let Ok(mut h) = HOMES.try_lock() else { return };
        h.retain(|w| w.strong_count() != 0);
        h.iter().filter_map(Weak::upgrade).collect()
    };
    for home in homes {
        release_idle(&home, now, idle);
    }
}

/// Total reset-and-free allocators currently parked across all live thread homes.
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Registry of live thread homes so `ram_trim_free()` can trim idle pools and
/// prune exited threads.
static HOMES: Mutex<Vec<Weak<AllocatorHome>>> = Mutex::new(Vec::new());

fn register_home(home: &Arc<AllocatorHome>) {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    homes.retain(|w| w.strong_count() > 0);
    homes.push(Arc::downgrade(home));
}

/// Background reset queue for freed command allocators so `ID3D12CommandAllocator::Reset`
/// never stalls `larp-lander` (`Land`), submit-thread `small_list`, or frame-boundary
/// recording threads (`Taken::let_go` / `HostList::open_side`). If the caller's home
/// free pool is empty, `take(kind)` only steals a pending allocator belonging to the
/// SAME thread home (`Weak::ptr_eq`) before creating a new allocator.
struct Resetter {
    pending: Mutex<[Vec<Arc<Pooled>>; 3]>,
    wake: Condvar,
}

static RESETTER: OnceLock<Option<Arc<Resetter>>> = OnceLock::new();

fn resetter() -> Option<&'static Arc<Resetter>> {
    RESETTER
        .get_or_init(|| {
            let state = Arc::new(Resetter {
                pending: Mutex::new([Vec::new(), Vec::new(), Vec::new()]),
                wake: Condvar::new(),
            });
            // Spawn 2 background reset workers (`THREAD_PRIORITY_NORMAL` default, or
            // `THREAD_PRIORITY_BELOW_NORMAL` under `LARP_ALLOC_RESET_BELOW_NORMAL=1`, HA-PF2)
            // so allocator resets from frame flips and `larp-land` batches finish before
            // recording threads ever need to steal or create a new allocator.
            let below_normal = std::env::var("LARP_ALLOC_RESET_BELOW_NORMAL")
                .ok()
                .is_some_and(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "on" | "true" | "yes"
                    )
                });
            if below_normal {
                tracing::info!(
                    "allocators: larp-alloc-reset workers set to THREAD_PRIORITY_BELOW_NORMAL (HA-PF2)"
                );
            }
            let mut spawned = 0usize;
            for idx in 0..2 {
                let bg = Arc::clone(&state);
                let name = if idx == 0 {
                    "larp-alloc-reset-0"
                } else {
                    "larp-alloc-reset-1"
                };
                if std::thread::Builder::new()
                    .name(name.into())
                    .spawn(move || {
                        unsafe {
                            use windows::Win32::System::Threading::{
                                GetCurrentThread, SetThreadPriority,
                                THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
                            };
                            let prio = if below_normal {
                                THREAD_PRIORITY_BELOW_NORMAL
                            } else {
                                THREAD_PRIORITY_NORMAL
                            };
                            let _ = SetThreadPriority(GetCurrentThread(), prio);
                        }
                        loop {
                            let next = {
                                let mut q = bg.pending.lock().unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if let Some(p) = q[DIRECT]
                                        .pop()
                                        .or_else(|| q[COMPUTE].pop())
                                        .or_else(|| q[COPY].pop())
                                    {
                                        break p;
                                    }
                                    q = bg.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                                }
                            };
                            let Some(home) = next.home.upgrade() else {
                                // Owning thread exited: drop allocator directly without resetting.
                                continue;
                            };
                            let renew = renew_frames();
                            if renew != 0 && goes(crate::queue::presented(), 0, next.born, 0, renew).1 {
                                RAM_GONE[1].fetch_add(1, Relaxed);
                                continue;
                            }
                            reset_now(&next);
                            let kind = next.kind;
                            if let Some(over) =
                                home.keep(kind, next, crate::list::keep_command_memory())
                            {
                                COUNTS[DROPPED].fetch_add(1, Relaxed);
                                drop(over);
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }
            if spawned > 0 { Some(state) } else { None }
        })
        .as_ref()
}

fn reset_now(pooled: &Pooled) {
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    // (`W14A-11`, `62-linkoarts f485b8e5a`, GPL-3.0-or-later: retry on `E_OUTOFMEMORY`.)
    if let Err(e) = crate::host::again_on_oom(|| unsafe { pooled.allocator.Reset() }) {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
}

/// Opt-in `LARP_MEM`: trims free reset command allocators down to `keep` per kind
/// across every live thread home (and prunes dead homes).
pub(crate) fn ram_trim_free(keep: usize) -> u64 {
    let live: Vec<Arc<AllocatorHome>> = {
        let Ok(mut homes) = HOMES.try_lock() else { return 0 };
        let mut out = Vec::with_capacity(homes.len());
        homes.retain(|w| match w.upgrade() {
            Some(h) => {
                out.push(h);
                true
            }
            None => false,
        });
        out
    };
    let mut dropped: Vec<Arc<Pooled>> = Vec::new();
    for home in &live {
        dropped.extend(home.trim_to(keep));
    }
    let n = dropped.len() as u64;
    if !dropped.is_empty() {
        crate::host::reap_now(0, dropped);
    }
    n
}

/// Resets an allocator no lease and no thread holds and returns it to its owning
/// thread's home pool (or drops it immediately if the owning thread already exited).
fn free(pooled: Arc<Pooled>) {
    free_batch(vec![pooled]);
}

fn free_batch(mut batch: Vec<Arc<Pooled>>) {
    batch.retain(|p| p.home.strong_count() > 0);
    if batch.is_empty() {
        return;
    }
    if let Some(r) = resetter() {
        let count = batch.len();
        {
            let mut q = r.pending.lock().unwrap_or_else(|e| e.into_inner());
            for pooled in batch {
                let kind = pooled.kind;
                q[kind].push(pooled);
            }
        }
        if count > 1 {
            r.wake.notify_all();
        } else {
            r.wake.notify_one();
        }
        return;
    }
    let renew = renew_frames();
    let now = if renew != 0 { crate::queue::presented() } else { 0 };
    for pooled in batch {
        let Some(home) = pooled.home.upgrade() else {
            continue;
        };
        if renew != 0 && goes(now, now, pooled.born, 0, renew).1 {
            RAM_GONE[1].fetch_add(1, Relaxed);
            continue;
        }
        reset_now(&pooled);
        let kind = pooled.kind;
        if let Some(over) =
            home.keep(kind, pooled, crate::list::keep_command_memory())
        {
            COUNTS[DROPPED].fetch_add(1, Relaxed);
            drop(over);
        }
    }
}

/// Drops a batch of allocator leases from `larp-land` / `list::recycle` and
/// enqueues all newly-idle allocators into `Resetter` under a SINGLE mutex lock.
pub(crate) fn drop_leases_batch(leases: Vec<Lease>) {
    if leases.is_empty() {
        return;
    }
    let mut to_free: Vec<Arc<Pooled>> = Vec::with_capacity(leases.len());
    for mut lease in leases {
        if *lease.recording.get_mut() {
            lease
                .pooled
                .recording
                .store(false, std::sync::atomic::Ordering::Release);
        }
        let freed_now = lease
            .pooled
            .leases_and_taken
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1;
        // Prevent `Lease::drop` from decrementing `leases_and_taken` a second time.
        let pooled = unsafe { std::ptr::read(&lease.pooled) };
        std::mem::forget(lease);
        if freed_now {
            to_free.push(pooled);
        } else {
            drop(pooled);
        }
    }
    if !to_free.is_empty() {
        free_batch(to_free);
    }
}

/// A thread's allocators for the frame, by kind, plus its thread-affine free pool.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
    home: Option<Arc<AllocatorHome>>,
}

impl Taken {
    fn home(&mut self) -> &Arc<AllocatorHome> {
        self.home.get_or_insert_with(|| {
            let h = Arc::new(Home::new(&FREE_COUNT));
            register_home(&h);
            h
        })
    }

    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset in one batch.
    fn let_go(&mut self) {
        let mut to_free = Vec::new();
        for kind in &mut self.by_kind {
            for pooled in kind.drain(..) {
                let prev = pooled
                    .leases_and_taken
                    .fetch_and(!TAKEN_BIT, std::sync::atomic::Ordering::AcqRel);
                if (prev & !TAKEN_BIT) == 0 {
                    to_free.push(pooled);
                }
            }
        }
        if !to_free.is_empty() {
            free_batch(to_free);
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        // Detach home FIRST so any allocators freed by `let_go()` or later
        // landing leases see `strong_count() == 0` and release immediately.
        let home = self.home.take();
        self.let_go();
        if let Some(home) = home {
            let drained = home.drain_all();
            drop(drained);
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken {
            frame: 0,
            by_kind: [Vec::new(), Vec::new(), Vec::new()],
            home: None,
        })
    };
}

/// Whether each opened host list takes its own dedicated command allocator
/// (`LARP_ALLOCATOR_PER_LIST`, `52-larp-on-arc 34bdc9b` / `12712bc`):
/// - `false` on NVIDIA, AMD, Wine, and Intel Alchemist (`0x56xx` — sharing
///   allocators gave +16% to +44% FPS on Arc A750!).
/// - `true` on native Windows Intel Battlemage (`0xE2xx`) and other non-Alchemist
///   Intel GPUs to avoid B580 allocator-growth `DXGI_ERROR_DEVICE_HUNG` faults.
fn per_list_for(env: Option<&str>, intel_native: bool, intel_gen: crate::vendor::IntelGen) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => intel_native && intel_gen != crate::vendor::IntelGen::Alchemist,
    }
}

fn per_list() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = per_list_for(
            std::env::var("LARP_ALLOCATOR_PER_LIST").ok().as_deref(),
            crate::vendor::is_intel_native(),
            crate::vendor::intel_gen(),
        );
        if on {
            tracing::info!(
                "command allocators: one allocator per host list (Intel non-Alchemist default; LARP_ALLOCATOR_PER_LIST=0 to share)"
            );
        }
        on
    })
}

/// Shared Alchemist vs Battlemage default for `LARP_LIST_CUT` (`52-larp-on-arc 2d8404f`):
/// `0` (uncut) on NVIDIA, AMD, Wine, and Intel Alchemist (`0x56xx`); `256` on
/// native Windows Battlemage / other Intel cards unless overridden by `LARP_LIST_CUT`.
#[allow(dead_code)]
pub(crate) fn default_list_cut_for(env: Option<&str>, intel_native: bool, intel_gen: crate::vendor::IntelGen) -> usize {
    if let Some(raw) = env.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(n) = raw.parse::<usize>()
    {
        return n;
    }
    if intel_native && intel_gen != crate::vendor::IntelGen::Alchemist {
        256
    } else {
        0
    }
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    mut with: impl FnMut(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = if per_list() {
        let p = TAKEN
            .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
                let mut taken = taken.borrow_mut();
                let home = Arc::clone(taken.home());
                take(kind, false, Some(&home))
            })
            .unwrap_or_else(|_| take(kind, false, None))?;
        claim(&p, frame);
        p
    } else {
        TAKEN
            .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
                let mut taken = taken.borrow_mut();
                if taken.frame != frame {
                    taken.let_go();
                    taken.frame = frame;
                }
                let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
                match found {
                    Some(p) => Ok(p),
                    None => {
                        let home = Arc::clone(taken.home());
                        let p = take(kind, true, Some(&home))?;
                        claim(&p, frame);
                        taken.by_kind[kind].push(p.clone());
                        Ok(p)
                    }
                }
            })
            .unwrap_or_else(|_| {
                // The thread is ending: one allocator for this list alone (no home).
                let p = take(kind, false, None)?;
                claim(&p, frame);
                Ok(p)
            })?
    };
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        COUNTS[LISTS].fetch_add(1, Relaxed);
    }
    // `W14A-11` (`62-linkoarts f485b8e5a`): retry list Reset/CreateCommandList on `E_OUTOFMEMORY`.
    let made = crate::host::again_on_oom(|| with(&lease.pooled.allocator))?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it (lock-free!).
#[inline]
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled
        .recording
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::Acquire,
            Relaxed,
        )
        .is_err()
    {
        return false;
    }
    pooled.leases_and_taken.fetch_add(1, Relaxed);
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        if pooled.last_frame.swap(frame, Relaxed) != frame {
            COUNTS[USED].fetch_add(1, Relaxed);
        }
    } else if idle_frames() != 0 {
        pooled.last_frame.store(frame, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in `home` or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(
    kind: usize,
    taken: bool,
    home: Option<&Arc<AllocatorHome>>,
) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| {
        h.pop(kind).or_else(|| {
            let home_weak = Arc::downgrade(h);
            let stolen = RESETTER.get().and_then(Option::as_ref).and_then(|r| {
                let mut q = r.pending.lock().unwrap_or_else(|e| e.into_inner());
                let pos = q[kind]
                    .iter()
                    .rposition(|p| Weak::ptr_eq(&p.home, &home_weak))?;
                Some(q[kind].swap_remove(pos))
            })?;
            reset_now(&stolen);
            Some(stolen)
        })
    });
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            let label = match kind {
                COPY => "copy command allocator",
                COMPUTE => "compute command allocator",
                _ => "command allocator",
            };
            crate::made::at(label, 0);
            // SAFETY: plain object creation.
            // (`W14A-11`, `62-linkoarts f485b8e5a`: retry on `E_OUTOFMEMORY`.)
            let allocator: ID3D12CommandAllocator =
                crate::host::again_on_oom(|| unsafe { host.device.CreateCommandAllocator(KINDS[kind]) })?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            let born = crate::queue::presented();
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                recording: AtomicBool::new(false),
                leases_and_taken: std::sync::atomic::AtomicU32::new(0),
                last_frame: AtomicU64::new(born),
                born,
            })
        }
    };
    pooled.leases_and_taken.store(
        if taken { TAKEN_BIT } else { 0 },
        std::sync::atomic::Ordering::Release,
    );
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
#[track_caller]
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    if crate::host::dred_on() {
        let at = std::panic::Location::caller();
        crate::host::dred_name(list, &format!("larp {}:{}", at.file(), at.line()));
    }
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
#[track_caller]
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    let made = open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })?;
    if crate::host::dred_on() {
        let at = std::panic::Location::caller();
        crate::host::dred_name(&made.1, &format!("larp {}:{}", at.file(), at.line()));
    }
    Ok(made)
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    let device = device.cast::<ID3D12Device4>()?;
    // SAFETY: plain object creation.
    // (`W14A-11`, `62-linkoarts f485b8e5a`: retry on `E_OUTOFMEMORY`.)
    crate::host::again_on_oom(|| unsafe {
        device.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE)
    })
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const DROPPED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]), allocators alive, and reset allocators dropped because their
/// thread already kept [`HOME_MOST`] of their kind.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    release_idle_everywhere();
    let [used, reset, lists, skipped, dropped] =
        [USED, RESET, LISTS, SKIPPED, DROPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE_COUNT.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {:.1} reset and dropped as their thread kept {HOME_MOST} of their \
         kind; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        dropped as f64 / frames,
        skipped as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_lifo_and_free_count_accounting() {
        let count = AtomicUsize::new(0);
        let home: Home<'_, u32> = Home::new(&count);
        assert!(home.keep(DIRECT, 1, false).is_none());
        assert!(home.keep(DIRECT, 2, false).is_none());
        assert!(home.keep(COPY, 10, false).is_none());
        assert!(home.keep(COMPUTE, 20, false).is_none());
        assert_eq!(count.load(Relaxed), 4);
        assert_eq!(home.pop(DIRECT), Some(2));
        assert_eq!(home.pop(DIRECT), Some(1));
        assert_eq!(home.pop(DIRECT), None);
        assert_eq!(home.pop(COPY), Some(10));
        assert_eq!(home.pop(COMPUTE), Some(20));
        assert_eq!(count.load(Relaxed), 0);
    }

    #[test]
    fn home_drop_drains_and_unblocks_dead_thread_free() {
        let count = AtomicUsize::new(0);
        let home = Arc::new(Home::<u32>::new(&count));
        let weak = Arc::downgrade(&home);
        assert!(home.keep(DIRECT, 7, false).is_none());
        assert!(home.keep(COMPUTE, 8, false).is_none());
        assert_eq!(count.load(Relaxed), 2);
        let drained = home.drain_all();
        assert_eq!(drained.len(), 2);
        assert_eq!(count.load(Relaxed), 0);
        drop(home);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn dropping_home_after_late_keep_returns_free_count_to_zero() {
        let count = AtomicUsize::new(0);
        let home = Arc::new(Home::<u32>::new(&count));
        let weak = Arc::downgrade(&home);
        assert!(home.keep(DIRECT, 10, false).is_none());
        assert!(home.keep(COPY, 20, false).is_none());
        assert!(home.keep(COMPUTE, 30, false).is_none());
        assert_eq!(count.load(Relaxed), 3);

        // Simulate a background resetter upgrading `Weak` right before thread exit.
        let returning = weak.upgrade().unwrap();
        let _ = home.drain_all();
        assert_eq!(count.load(Relaxed), 0);
        drop(home);
        assert!(returning.keep(DIRECT, 40, false).is_none());
        assert_eq!(count.load(Relaxed), 1);
        drop(returning);
        assert_eq!(count.load(Relaxed), 0);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn home_trim_caps_each_kind() {
        let count = AtomicUsize::new(0);
        let home: Home<'_, u32> = Home::new(&count);
        for i in 0..5 {
            assert!(home.keep(DIRECT, i, false).is_none());
        }
        for i in 0..3 {
            assert!(home.keep(COMPUTE, i, false).is_none());
        }
        assert_eq!(count.load(Relaxed), 8);
        let dropped = home.trim_to(2);
        assert_eq!(dropped.len(), 4);
        assert_eq!(count.load(Relaxed), 4);
    }

    #[test]
    fn packed_leases_and_taken_frees_exactly_once_in_both_orders() {
        use std::sync::atomic::{AtomicU32, Ordering::AcqRel};
        // Order A: lease dropped before `let_go`.
        let word = AtomicU32::new(TAKEN_BIT);
        word.fetch_add(1, Relaxed);
        assert_ne!(word.fetch_sub(1, AcqRel), 1); // taken still set
        assert_eq!(word.fetch_and(!TAKEN_BIT, AcqRel) & !TAKEN_BIT, 0); // freed here!

        // Order B: `let_go` before lease dropped.
        let word2 = AtomicU32::new(TAKEN_BIT);
        word2.fetch_add(1, Relaxed);
        assert_ne!(word2.fetch_and(!TAKEN_BIT, AcqRel) & !TAKEN_BIT, 0); // lease still out
        assert_eq!(word2.fetch_sub(1, AcqRel), 1); // freed here!
    }

    #[test]
    fn idle_and_renew_release_only_when_set() {
        assert_eq!(frames_of(None), 0);
        assert_eq!(frames_of(Some("x")), 0);
        assert_eq!(frames_of(Some("600")), 600);
        assert_eq!(goes(10_000, 0, 0, 0, 0), (false, false));
        assert_eq!(goes(1000, 700, 0, 300, 0), (true, false));
        assert_eq!(goes(1000, 999, 0, 300, 0), (false, false));
        assert_eq!(goes(1000, 1000, 400, 0, 600), (false, true));
        assert_eq!(goes(1000, 1000, 990, 0, 600), (false, false));
    }

    #[test]
    fn intel_alchemist_shares_allocators_and_battlemage_isolates_per_list() {
        use crate::vendor::IntelGen;
        // NVIDIA / AMD / Wine: always false and uncut (0).
        assert!(!per_list_for(None, false, IntelGen::Other));
        assert_eq!(default_list_cut_for(None, false, IntelGen::Other), 0);
        // Intel Alchemist (0x56xx): shared allocators & uncut lists (+16%..+44% on A750).
        assert!(!per_list_for(None, true, IntelGen::Alchemist));
        assert_eq!(default_list_cut_for(None, true, IntelGen::Alchemist), 0);
        // Intel Battlemage (0xE2xx): per-list allocator & 256-unit list cut (B580 fault prevention).
        assert!(per_list_for(None, true, IntelGen::Battlemage));
        assert_eq!(default_list_cut_for(None, true, IntelGen::Battlemage), 256);
        // Explicit overrides always win.
        assert!(!per_list_for(Some("0"), true, IntelGen::Battlemage));
        assert!(per_list_for(Some("1"), false, IntelGen::Other));
        assert_eq!(default_list_cut_for(Some("128"), false, IntelGen::Other), 128);
        assert_eq!(default_list_cut_for(Some("0"), true, IntelGen::Battlemage), 0);
    }

    #[test]
    fn home_caps_per_kind_at_home_most_unless_exempt() {
        assert!(home_keeps(0, false));
        assert!(home_keeps(HOME_MOST - 1, false));
        assert!(!home_keeps(HOME_MOST, false));
        assert!(home_keeps(HOME_MOST + 100, true));

        let count = AtomicUsize::new(0);
        let home: Home<'_, usize> = Home::new(&count);
        for i in 0..HOME_MOST {
            assert!(home.keep(DIRECT, i, false).is_none());
        }
        assert_eq!(home.keep(DIRECT, 1000, false), Some(1000));
        assert_eq!(count.load(Relaxed), HOME_MOST);
        assert!(home.keep(COPY, 2000, false).is_none());
        assert!(home.keep(COMPUTE, 3000, false).is_none());
        assert_eq!(count.load(Relaxed), HOME_MOST + 2);
        assert_eq!(home.pop(DIRECT), Some(HOME_MOST - 1));
        assert!(home.keep(DIRECT, 4000, false).is_none());
        assert_eq!(home.drain_all().len(), HOME_MOST + 2);
        assert_eq!(count.load(Relaxed), 0);

        for i in 0..(HOME_MOST * 3) {
            assert!(home.keep(DIRECT, i, true).is_none());
        }
        assert_eq!(count.load(Relaxed), HOME_MOST * 3);
        drop(home);
        assert_eq!(count.load(Relaxed), 0);
    }
}
