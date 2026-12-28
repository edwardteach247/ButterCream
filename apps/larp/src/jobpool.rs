//! The frame task graph's pool of parallel-for batch contexts
//! (`larp_game::hooks::JobPool`, `45-larp-frontier d4631b0` / `Lumice/warp-linux`
//! / `oneroa/larp-zen3`): scales the pool 4x by default so heavy frames never
//! exhaust batch contexts and hit `int3` at `title+0x8F67E7`.
//!
//! - `LARP_JOBPOOL_SCALE=<n>` (`2..=64`; default `4`; `0`/`1`/`off`/`false`/`no`
//!   leaves the title's count untouched).
//! - `LARP_JOBPOOL_LOG=1` (opt-in; uses the shared timer wheel when unified pool is active).

#[path = "jobpool_look.rs"]
pub mod look;
#[path = "jobpool_timer.rs"]
pub mod timer;

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const ELEMENT_BYTES: u64 = 0x9660;
const MAX_COUNT: u32 = 4096;
const MAX_SCALE: u32 = 64;
const DEFAULT_SCALE: u32 = 4;
const SAMPLE_EVERY: Duration = Duration::from_millis(2);
const LINE_EVERY: Duration = Duration::from_secs(5);

static LOOKUP: AtomicUsize = AtomicUsize::new(0);
static HASH: AtomicU32 = AtomicU32::new(0);
static SCALE: AtomicU32 = AtomicU32::new(1);

fn log_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn parse_scale(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(v) = value.map(str::trim) else {
        return Ok(Some(DEFAULT_SCALE));
    };
    if matches!(v.to_ascii_lowercase().as_str(), "" | "off" | "false" | "no") {
        return Ok(None);
    }
    match v.parse::<u32>() {
        Err(_) => Err(format!(
            "LARP_JOBPOOL_SCALE={v} is not a whole number from 0 to {MAX_SCALE}"
        )),
        Ok(0 | 1) => Ok(None),
        Ok(n) => Ok(Some(n.min(MAX_SCALE))),
    }
}

fn scaled(count: u32, scale: u32) -> u32 {
    count.saturating_mul(scale).min(MAX_COUNT).max(count)
}

fn mib(count: u32) -> f64 {
    (u64::from(count) * ELEMENT_BYTES) as f64 / f64::from(1u32 << 20)
}

#[repr(C)]
struct Node {
    hash: u32,
    value: u32,
    next: *const Node,
}

unsafe fn config_entry(table: *const *const Node, buckets: u32, hash: u32) -> Option<u32> {
    if buckets == 0 || table.is_null() {
        return None;
    }
    // SAFETY: by contract, `table` has `buckets` null-terminated node chains.
    let mut node = unsafe { table.add((hash % buckets) as usize).read() };
    while !node.is_null() {
        // SAFETY: node belongs to the chain.
        let n = unsafe { &*node };
        if n.hash == hash {
            return Some(n.value);
        }
        node = n.next;
    }
    None
}

extern "system" fn size_looked_up(table: usize, buckets: u32, hash: u32, default: u32) -> u32 {
    // SAFETY: the title's lookup, with its own arguments.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 =
        unsafe { std::mem::transmute(LOOKUP.load(Ordering::Acquire)) };
    let count = lookup(table, buckets, hash, default);
    if hash != HASH.load(Ordering::Relaxed) {
        return count;
    }
    // SAFETY: the table the lookup just walked.
    let entry = unsafe { config_entry(table as *const *const Node, buckets, hash) };
    let entry = match entry {
        None => "no entry: the default".to_owned(),
        Some(u32::MAX) => "an entry of -1: the default".to_owned(),
        Some(v) => format!("an entry of {v}"),
    };
    let scale = SCALE.load(Ordering::Relaxed);
    let raw_pool = std::env::var("LARP_FRAME_BATCH_POOL").ok();
    let pool_override = raw_pool
        .as_deref()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|n| (3..=32).contains(n));
    let made = if let Some(size) = pool_override && count != 0 {
        count.max(size)
    } else if scale > 1 {
        scaled(count, scale)
    } else {
        count
    };
    tracing::info!(
        "job pool: the title's config gives the frame task graph's batch contexts (pool {hash:#010x}, title+0x99aad38) \
         {count} ({entry}, default {default}; {:.1} MiB); made with {made} ({:.1} MiB){}",
        mib(count),
        mib(made),
        if let Some(size) = pool_override {
            format!(", LARP_FRAME_BATCH_POOL={size}")
        } else if scale > 1 {
            format!(", LARP_JOBPOOL_SCALE={scale}")
        } else {
            String::new()
        },
    );
    made
}

#[derive(Debug, Clone, Copy)]
struct Places {
    global: usize,
    element_size_at: usize,
    count_at: usize,
    in_use_at: usize,
}

fn read_pool(at: Places) -> Option<[u32; 3]> {
    // SAFETY: the title's global pool pointer.
    let pool = unsafe { (at.global as *const usize).read_volatile() };
    if pool == 0 {
        return None;
    }
    let read = |offset: usize| unsafe { ((pool + offset) as *const u32).read_volatile() };
    Some([read(at.element_size_at), read(at.count_at), read(at.in_use_at)])
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Window {
    count: u32,
    now: u32,
    peak: u32,
    full: u32,
}

impl Window {
    fn sample(&mut self, count: u32, in_use: u32) {
        self.count = count;
        self.now = in_use;
        self.peak = self.peak.max(in_use);
        if count != 0 && in_use >= count {
            self.full += 1;
        }
    }

    fn text(&self) -> String {
        let full = if self.full > 0 {
            format!(
                "; every context taken in {} samples (the title asserts at title+0x8f67e7 when one more is asked for)",
                self.full
            )
        } else {
            String::new()
        };
        format!(
            "job pool: {} of {} batch contexts in use, peak {} in the last 5 s (sampled every 2 ms) (LARP_JOBPOOL_LOG){full}",
            self.now, self.count, self.peak
        )
    }
}

fn sample(at: Places, element_size: u32) {
    let mut window = Window::default();
    let mut seen = false;
    let mut last = Instant::now();
    loop {
        match read_pool(at) {
            Some([size, ..]) if size != element_size => {
                tracing::warn!(
                    "job pool: the pool's element size is {size:#x}, not {element_size:#x}: not the pool the table names; no more lines"
                );
                return;
            }
            Some([_, count, in_use]) => {
                seen = true;
                window.sample(count, in_use);
            }
            None if !seen => std::thread::sleep(Duration::from_millis(50)),
            None => {}
        }
        if last.elapsed() >= LINE_EVERY {
            if seen {
                tracing::info!("{}", window.text());
            }
            window = Window {
                count: window.count,
                ..Window::default()
            };
            last = Instant::now();
        }
        std::thread::sleep(SAMPLE_EVERY);
    }
}

/// Retargets the pool maker's size lookup (default 4x via `LARP_JOBPOOL_SCALE`)
/// and optionally starts the 5 s logger (`LARP_JOBPOOL_LOG=1`). Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    // Opt-in >=12 LP worker spin-look (`LARP_PC_JOB_LOOK`, default OFF; hard-refused <12 LP).
    look::install(blake3_hex, base, larp_hle::cpus::usable());
    let log = log_on(std::env::var("LARP_JOBPOOL_LOG").ok().as_deref());
    let scale = match parse_scale(std::env::var("LARP_JOBPOOL_SCALE").ok().as_deref()) {
        Ok(scale) => scale,
        Err(e) => {
            tracing::warn!("job pool: {e}; the pool is made as the title has it");
            None
        }
    };
    if !log && scale.is_none() {
        return;
    }
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.job_pool) else {
        tracing::warn!("hook: none for this build (job pool): no LARP_JOBPOOL_LOG / LARP_JOBPOOL_SCALE");
        return;
    };
    LOOKUP.store(base + p.lookup, Ordering::Release);
    HASH.store(p.hash, Ordering::Relaxed);
    SCALE.store(scale.unwrap_or(1), Ordering::Relaxed);
    // SAFETY: exact 5-byte `call rel32` site verified by `call_site` before title runs.
    match unsafe {
        larp_loader::call_site(
            base + p.size_lookup.rva,
            &p.size_lookup.bytes,
            size_looked_up as *const () as usize,
        )
    } {
        Ok(()) => tracing::debug!(
            "hook: the job pool's size lookup at title+{:#x} (scale {})",
            p.size_lookup.rva,
            scale.unwrap_or(1)
        ),
        Err(e) => tracing::warn!(
            "hook: the job pool's size lookup at title+{:#x} not placed: {e}; the pool is made as the title has it",
            p.size_lookup.rva
        ),
    }
    install_global_pool_hooks();
    if log {
        let at = Places {
            global: base + p.pool,
            element_size_at: p.element_size_at,
            count_at: p.count_at,
            in_use_at: p.in_use_at,
        };
        let element_size = p.element_size;
        if crate::thread_policy::chase_lev_pool_enabled() {
            let mut window = Window::default();
            let mut seen = false;
            let mut last = Instant::now();
            larp_hle::modules::dstorage::global_pool_note_threads_avoided(1);
            let _ = timer::global().schedule_periodic(
                "larp-jobpool-log",
                SAMPLE_EVERY,
                move || {
                    match read_pool(at) {
                        Some([size, ..]) if size != element_size => {
                            tracing::warn!(
                                "job pool: the pool's element size is {size:#x}, not {element_size:#x}: not the pool the table names; no more lines"
                            );
                            return false;
                        }
                        Some([_, count, in_use]) => {
                            seen = true;
                            window.sample(count, in_use);
                        }
                        None => {}
                    }
                    if last.elapsed() >= LINE_EVERY {
                        if seen {
                            tracing::info!("{}", window.text());
                        }
                        window = Window {
                            count: window.count,
                            ..Window::default()
                        };
                        last = Instant::now();
                    }
                    true
                },
            );
        } else if let Err(e) = std::thread::Builder::new()
            .name("larp jobpool".into())
            .spawn(move || sample(at, element_size))
        {
            tracing::warn!("job pool: no 5 s lines: {e}");
        }
    }
}

/// Installs process-wide `UnifiedWorkPool` (Frame CCD0/P-core + Background CCD1/E-core)
/// and shared `TimerWheel` hooks into `larp-gpu` / `larp-hle` when
/// `LARP_UNIFIED_WORK_POOL=1` or `LARP_CHASE_LEV_POOL=1`. Idempotent and zero-cost
/// when disabled (default `0`).
pub fn install_global_pool_hooks() {
    chase_lev::install_global_hooks();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_is_opt_in_only_for_one() {
        assert!(!log_on(None));
        assert!(log_on(Some("1")));
        assert!(log_on(Some(" 1 ")));
        assert!(!log_on(Some("0")));
        assert!(!log_on(Some("")));
        assert!(!log_on(Some("yes")));
    }

    #[test]
    fn scale_parses() {
        assert_eq!(parse_scale(None), Ok(Some(DEFAULT_SCALE)));
        assert_eq!(DEFAULT_SCALE, 4);
        assert_eq!(parse_scale(Some("")), Ok(None));
        assert_eq!(parse_scale(Some("0")), Ok(None));
        assert_eq!(parse_scale(Some("0 ")), Ok(None));
        assert_eq!(parse_scale(Some("1")), Ok(None));
        assert_eq!(parse_scale(Some("off")), Ok(None));
        assert_eq!(parse_scale(Some("4")), Ok(Some(4)));
        assert_eq!(parse_scale(Some(" 8 ")), Ok(Some(8)));
        assert_eq!(parse_scale(Some("1000")), Ok(Some(MAX_SCALE)));
        assert!(parse_scale(Some("on")).is_err());
        assert!(parse_scale(Some("-2")).is_err());
        assert!(parse_scale(Some("2.5")).is_err());
    }

    #[test]
    fn scaled_is_capped_and_never_fewer() {
        assert_eq!(scaled(1, 4), 4);
        assert_eq!(scaled(64, 4), 256);
        assert_eq!(scaled(2000, 4), MAX_COUNT);
        assert_eq!(scaled(u32::MAX, 64), u32::MAX);
        assert_eq!(scaled(5000, 2), 5000);
        assert!(u64::from(MAX_COUNT) * ELEMENT_BYTES <= u64::from(u32::MAX));
        assert!(MAX_COUNT < 0x1_FFFE);
    }

    #[test]
    fn config_entry_walks_the_chain() {
        let c = Node { hash: 0x2B86_8553, value: 48, next: std::ptr::null() };
        let b = Node { hash: 0x1234_5678, value: u32::MAX, next: &c };
        let a = Node { hash: 7, value: 3, next: &b };
        let mut table = [std::ptr::null::<Node>(); 4];
        table[(0x2B86_8553u32 % 4) as usize] = &a;
        unsafe {
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8553), Some(48));
            assert_eq!(config_entry(table.as_ptr(), 0, 0x2B86_8553), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8557), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 99), None);
        }
    }

    #[test]
    fn window_keeps_the_peak_and_full_samples() {
        let mut w = Window::default();
        w.sample(8, 3);
        w.sample(8, 8);
        w.sample(8, 2);
        assert_eq!(w, Window { count: 8, now: 2, peak: 8, full: 1 });
        assert!(w.text().contains("every context taken in 1 samples"));
    }

    #[test]
    fn read_pool_reads_the_title_object() {
        let mut pool = [0u32; 8];
        pool[2] = 0x9660;
        pool[3] = 64;
        pool[4] = 17;
        let object: usize = pool.as_mut_ptr() as usize;
        let none: usize = 0;
        let at = |global: &usize| Places {
            global: global as *const usize as usize,
            element_size_at: 8,
            count_at: 0xC,
            in_use_at: 0x10,
        };
        assert_eq!(read_pool(at(&object)), Some([0x9660, 64, 17]));
        assert_eq!(read_pool(at(&none)), None);
    }
}

/// Lock-free Chase-Lev work-stealing deque and topology-pinned unified worker
/// pool (`LARP_UNIFIED_WORK_POOL=0|1` or `LARP_CHASE_LEV_POOL=0|1`, default `0`
/// for clean Tier 1 A/B).
///
/// Memory model follows Le et al. (PPoPP 2013), *"Correct and Efficient
/// Work-Stealing for Weak Memory Models"*, storing heap-boxed `*mut T` as
/// `AtomicUsize` words inside power-of-two grow-only ring buffers. Retired
/// rings remain allocated at stable addresses until the deque itself drops, so
/// concurrent stealers never dereference freed storage and non-`Copy` task
/// closures never experience speculative `ptr::read` aliasing UB.
pub mod chase_lev {
    use std::cell::{Cell, UnsafeCell};
    use std::collections::VecDeque;
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering, fence};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::JoinHandle;

    /// Result of a concurrent `steal` attempt on a [`ChaseLevDeque`].
    #[derive(Debug, PartialEq, Eq)]
    pub enum Steal<T> {
        Empty,
        Abort,
        Success(T),
    }

    struct Ring {
        buf: Box<[AtomicUsize]>,
        mask: usize,
    }

    impl Ring {
        fn new(cap: usize) -> Box<Self> {
            debug_assert!(cap.is_power_of_two() && cap >= 2);
            let buf = (0..cap).map(|_| AtomicUsize::new(0)).collect();
            Box::new(Self { buf, mask: cap - 1 })
        }

        #[inline]
        fn cap(&self) -> usize {
            self.buf.len()
        }

        #[inline]
        fn store(&self, index: usize, val: usize) {
            self.buf[index & self.mask].store(val, Ordering::Relaxed);
        }

        #[inline]
        fn load(&self, index: usize) -> usize {
            self.buf[index & self.mask].load(Ordering::Relaxed)
        }
    }

    /// Single-owner LIFO, multi-stealer FIFO lock-free Chase-Lev deque.
    pub struct ChaseLevDeque<T> {
        top: AtomicUsize,
        bottom: AtomicUsize,
        array: AtomicPtr<Ring>,
        /// Owner-only storage for retired ring buffers kept alive until `Drop`
        /// so concurrent stealers never hit use-after-free without epoch GC.
        retired: UnsafeCell<Vec<Box<Ring>>>,
        _marker: PhantomData<T>,
    }

    // SAFETY: `push`/`pop` are logically single-owner (enforced by worker ownership
    // in `UnifiedWorkPool`); `steal` reads atomic ring pointers and word slots and
    // transfers `T` ownership strictly to the winning CAS thread.
    unsafe impl<T: Send> Send for ChaseLevDeque<T> {}
    unsafe impl<T: Send> Sync for ChaseLevDeque<T> {}

    impl<T> ChaseLevDeque<T> {
        /// Creates a deque with power-of-two initial capacity (clamped to `>= 2`).
        pub fn with_capacity(initial_cap: usize) -> Self {
            let cap = initial_cap.max(2).next_power_of_two();
            let ring = Box::into_raw(Ring::new(cap));
            Self {
                top: AtomicUsize::new(0),
                bottom: AtomicUsize::new(0),
                array: AtomicPtr::new(ring),
                retired: UnsafeCell::new(Vec::new()),
                _marker: PhantomData,
            }
        }

        /// # Safety
        /// Must be called only by the single owning thread.
        pub unsafe fn push(&self, value: T) {
            let b = self.bottom.load(Ordering::Relaxed);
            let t = self.top.load(Ordering::Acquire);
            let mut arr = self.array.load(Ordering::Relaxed);
            // SAFETY: owner is the sole writer to `self.array` and `self.retired`.
            let cap = unsafe { (*arr).cap() };
            if b.wrapping_sub(t) as isize >= (cap as isize) - 1 {
                let new_ring = Ring::new(cap.checked_mul(2).expect("chase-lev ring overflow"));
                let mut i = t;
                while i != b {
                    // SAFETY: `arr` stays valid while owned by `self`.
                    new_ring.store(i, unsafe { (*arr).load(i) });
                    i = i.wrapping_add(1);
                }
                let new_ptr = Box::into_raw(new_ring);
                let old_box = unsafe { Box::from_raw(arr) };
                unsafe { (*self.retired.get()).push(old_box) };
                self.array.store(new_ptr, Ordering::Release);
                arr = new_ptr;
            }
            let raw = Box::into_raw(Box::new(value)) as usize;
            // SAFETY: slot `b` is unoccupied and `arr` is valid.
            unsafe { (*arr).store(b, raw) };
            fence(Ordering::Release);
            self.bottom.store(b.wrapping_add(1), Ordering::Relaxed);
        }

        /// # Safety
        /// Must be called only by the single owning thread.
        pub unsafe fn pop(&self) -> Option<T> {
            let b = self.bottom.load(Ordering::Relaxed).wrapping_sub(1);
            let arr = self.array.load(Ordering::Relaxed);
            self.bottom.store(b, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            let t = self.top.load(Ordering::Relaxed);
            let diff = b.wrapping_sub(t) as isize;
            if diff >= 0 {
                // SAFETY: `t <= b`, slot `b` holds an initialized `Box<T>` pointer unless
                // a stealer wins the `top` CAS below when `diff == 0`.
                let raw = unsafe { (*arr).load(b) };
                if diff == 0 {
                    let won = self
                        .top
                        .compare_exchange(
                            t,
                            t.wrapping_add(1),
                            Ordering::SeqCst,
                            Ordering::Relaxed,
                        )
                        .is_ok();
                    self.bottom.store(b.wrapping_add(1), Ordering::Relaxed);
                    if !won {
                        return None;
                    }
                }
                // SAFETY: winning `pop` takes sole ownership of the `Box<T>`.
                Some(*unsafe { Box::from_raw(raw as *mut T) })
            } else {
                self.bottom.store(b.wrapping_add(1), Ordering::Relaxed);
                None
            }
        }

        /// Attempts to steal the oldest task (FIFO). Safe to call concurrently
        /// from any number of stealer threads.
        pub fn steal(&self) -> Steal<T> {
            let t = self.top.load(Ordering::Acquire);
            fence(Ordering::SeqCst);
            let b = self.bottom.load(Ordering::Acquire);
            if (b.wrapping_sub(t) as isize) <= 0 {
                return Steal::Empty;
            }
            let arr = self.array.load(Ordering::Acquire);
            // SAFETY: retired rings stay alive until `ChaseLevDeque::drop`.
            let raw = unsafe { (*arr).load(t) };
            if self
                .top
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                // SAFETY: CAS winner owns the `Box<T>` stored at slot `t`.
                Steal::Success(*unsafe { Box::from_raw(raw as *mut T) })
            } else {
                Steal::Abort
            }
        }

        /// Approximate current queue depth (for diagnostics and tests).
        pub fn len(&self) -> usize {
            let b = self.bottom.load(Ordering::Acquire);
            let t = self.top.load(Ordering::Acquire);
            (b.wrapping_sub(t) as isize).max(0) as usize
        }
    }

    impl<T> Drop for ChaseLevDeque<T> {
        fn drop(&mut self) {
            let mut t = *self.top.get_mut();
            let b = *self.bottom.get_mut();
            let arr = *self.array.get_mut();
            // SAFETY: exclusive `&mut self` access in `Drop`.
            while (b.wrapping_sub(t) as isize) > 0 {
                let raw = unsafe { (*arr).load(t) };
                if raw != 0 {
                    drop(unsafe { Box::from_raw(raw as *mut T) });
                }
                t = t.wrapping_add(1);
            }
            drop(unsafe { Box::from_raw(arr) });
            self.retired.get_mut().clear();
        }
    }

    /// Type-erased one-shot work item executed by [`UnifiedWorkPool`].
    pub type Job = Box<dyn FnOnce() + Send + 'static>;

    struct QueuedJob {
        job: Job,
        /// Captured only for Background-tier jobs so Frame-tier submits stay zero-overhead.
        enqueued_at: Option<std::time::Instant>,
    }

    /// Number of brief `spin_loop()` pause iterations before a worker enters
    /// `wake_lock` and sleeps on the `Condvar` (`~1-2 us` burst-coalescing window).
    const PARK_SPIN_ITERS: u32 = 48;

    /// Cache-line-isolated atomic counter preventing false sharing between
    /// sleeping-worker Dekker checks, injector length probes, and hot stats.
    #[repr(align(64))]
    struct CacheAlignedUsize(AtomicUsize);

    struct Shared {
        deques: Vec<ChaseLevDeque<QueuedJob>>,
        injector: Mutex<VecDeque<QueuedJob>>,
        /// Exact item count in `injector` (mutated only under `injector` mutex),
        /// allowing lock-free emptiness probes during pause-spin and Dekker recheck.
        injector_len: CacheAlignedUsize,
        /// Separate from `injector` so local/external wakeups never contend on
        /// the injector queue lock (max lock depth is strictly 1).
        wake_lock: Mutex<()>,
        wake: Condvar,
        sleeping_workers: CacheAlignedUsize,
        shutdown: AtomicBool,
        steals: AtomicUsize,
        executed: AtomicUsize,
        wake_fast_skipped: AtomicUsize,
        wake_condvar_notifies: AtomicUsize,
        spin_wake_hits: AtomicUsize,
        bg_max_wait_us: std::sync::atomic::AtomicU64,
        cpu_sets_active: AtomicUsize,
        cpu_sets_fallback: AtomicUsize,
        domain_cpu_set_count: AtomicUsize,
    }

    thread_local! {
        /// `(pool_id, worker_idx)` for lock-free nested `submit` into the owning worker's deque.
        static CURRENT_WORKER: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }

    /// Unified topology-pinned Chase-Lev work-stealing runtime.
    pub struct UnifiedWorkPool {
        shared: Arc<Shared>,
        workers: Mutex<Vec<JoinHandle<()>>>,
        worker_count: usize,
        pool_id: usize,
        background: bool,
    }

    impl UnifiedWorkPool {
        /// Creates a pool sized to `worker_count` (bounded by [`crate::thread_policy::unified_worker_cap`]).
        #[allow(dead_code)]
        pub fn new(requested: usize) -> Self {
            Self::new_tier(requested, false)
        }

        /// Creates a topology-pinned pool for either Frame tier (`background = false`,
        /// CCD0/P-core preferred) or Background tier (`background = true`, CCD1/E-core preferred).
        pub fn new_tier(requested: usize, background: bool) -> Self {
            let topo = larp_hle::cpus::this_pc();
            let cap = crate::thread_policy::unified_worker_cap(
                larp_hle::cpus::usable(),
                topo.fast_cores,
            );
            let worker_count = requested.clamp(1, cap);
            Self::spawn_exact(worker_count, true, background)
        }

        #[cfg(test)]
        fn new_for_test(worker_count: usize) -> Self {
            Self::spawn_exact(worker_count.max(1), false, false)
        }

        #[cfg(test)]
        fn new_for_test_tier(worker_count: usize, background: bool) -> Self {
            Self::spawn_exact(worker_count.max(1), false, background)
        }

        fn spawn_exact(worker_count: usize, pin: bool, background: bool) -> Self {
            static NEXT_POOL_ID: AtomicUsize = AtomicUsize::new(1);
            let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
            let deques = (0..worker_count)
                .map(|_| ChaseLevDeque::with_capacity(64))
                .collect();
            let shared = Arc::new(Shared {
                deques,
                injector: Mutex::new(VecDeque::new()),
                injector_len: CacheAlignedUsize(AtomicUsize::new(0)),
                wake_lock: Mutex::new(()),
                wake: Condvar::new(),
                sleeping_workers: CacheAlignedUsize(AtomicUsize::new(0)),
                shutdown: AtomicBool::new(false),
                steals: AtomicUsize::new(0),
                executed: AtomicUsize::new(0),
                wake_fast_skipped: AtomicUsize::new(0),
                wake_condvar_notifies: AtomicUsize::new(0),
                spin_wake_hits: AtomicUsize::new(0),
                bg_max_wait_us: std::sync::atomic::AtomicU64::new(0),
                cpu_sets_active: AtomicUsize::new(0),
                cpu_sets_fallback: AtomicUsize::new(0),
                domain_cpu_set_count: AtomicUsize::new(0),
            });
            let prefix = if background { "larp-cl-bg" } else { "larp-cl-fg" };
            let mut workers = Vec::with_capacity(worker_count);
            for idx in 0..worker_count {
                let s = Arc::clone(&shared);
                let handle = std::thread::Builder::new()
                    .name(format!("{prefix}-{idx}"))
                    .spawn(move || {
                        if pin {
                            let res = crate::thread_policy::pin_current_worker_tier(idx, background);
                            if res.cpu_sets_active {
                                s.cpu_sets_active.fetch_add(1, Ordering::Relaxed);
                                s.domain_cpu_set_count
                                    .store(res.domain_cpu_set_count, Ordering::Relaxed);
                            } else {
                                s.cpu_sets_fallback.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        CURRENT_WORKER.with(|cell| cell.set(Some((pool_id, idx))));
                        worker_loop(&s, idx);
                        CURRENT_WORKER.with(|cell| cell.set(None));
                    })
                    .expect("spawn chase-lev worker");
                workers.push(handle);
            }
            Self {
                shared,
                workers: Mutex::new(workers),
                worker_count,
                pool_id,
                background,
            }
        }

        /// Number of worker threads owned by this pool.
        pub fn worker_count(&self) -> usize {
            self.worker_count
        }

        /// Total tasks successfully stolen across sibling deques.
        pub fn steal_count(&self) -> usize {
            self.shared.steals.load(Ordering::Relaxed)
        }

        /// Total tasks executed by this pool.
        pub fn executed_count(&self) -> usize {
            self.shared.executed.load(Ordering::Relaxed)
        }

        /// Submits where `sleeping_workers == 0` skipped `wake_lock` and `notify_one()`.
        pub fn wake_fast_skipped_count(&self) -> usize {
            self.shared.wake_fast_skipped.load(Ordering::Relaxed)
        }

        /// Submits that observed `sleeping_workers != 0` and called `notify_one()`.
        pub fn wake_condvar_notifies_count(&self) -> usize {
            self.shared.wake_condvar_notifies.load(Ordering::Relaxed)
        }

        /// Pause-spin loops that broke early on arriving work without parking.
        pub fn spin_wake_hits_count(&self) -> usize {
            self.shared.spin_wake_hits.load(Ordering::Relaxed)
        }

        /// Current count of workers parked (or inside the Dekker sleep gate).
        #[cfg(test)]
        fn sleeping_workers(&self) -> usize {
            self.shared.sleeping_workers.0.load(Ordering::Acquire)
        }

        #[inline]
        fn maybe_wake_one(&self) {
            if self.shared.sleeping_workers.0.load(Ordering::SeqCst) != 0 {
                let _w = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.shared.wake.notify_one();
                self.shared.wake_condvar_notifies.fetch_add(1, Ordering::Relaxed);
            } else {
                self.shared.wake_fast_skipped.fetch_add(1, Ordering::Relaxed);
            }
        }

        /// Peak queue wait time in microseconds observed on Background-tier jobs (`0` on Frame tier).
        pub fn max_wait_us(&self) -> u64 {
            self.shared.bg_max_wait_us.load(Ordering::Relaxed)
        }

        /// Workers where `SetThreadSelectedCpuSets` succeeded.
        pub fn cpu_sets_active_count(&self) -> usize {
            self.shared.cpu_sets_active.load(Ordering::Relaxed)
        }

        /// Workers that fell back to default OS placement (priority still applied).
        pub fn cpu_sets_fallback_count(&self) -> usize {
            self.shared.cpu_sets_fallback.load(Ordering::Relaxed)
        }

        /// Size of the multi-LP CPU-set domain assigned to this pool's workers.
        pub fn domain_cpu_set_count(&self) -> usize {
            self.shared.domain_cpu_set_count.load(Ordering::Relaxed)
        }

        /// Submits a task. When called from inside one of this pool's own workers,
        /// pushes lock-free onto the worker's local Chase-Lev deque; external callers
        /// push onto the shared injector and wake one sleeping worker.
        pub fn submit(&self, job: impl FnOnce() + Send + 'static) {
            if self.shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let boxed = QueuedJob {
                job: Box::new(job),
                enqueued_at: self.background.then(std::time::Instant::now),
            };
            let local = CURRENT_WORKER.with(Cell::get);
            if let Some((pid, idx)) = local
                && pid == self.pool_id
                && idx < self.worker_count
            {
                // SAFETY: `CURRENT_WORKER` guarantees only worker `idx` calls `push`.
                unsafe { self.shared.deques[idx].push(boxed) };
                fence(Ordering::SeqCst);
                self.maybe_wake_one();
                return;
            }
            {
                let mut inj = self.shared.injector.lock().unwrap_or_else(|e| e.into_inner());
                inj.push_back(boxed);
                self.shared.injector_len.0.fetch_add(1, Ordering::SeqCst);
            }
            fence(Ordering::SeqCst);
            self.maybe_wake_one();
        }

        /// Signals all workers to finish queued work and exit, joining all handles.
        pub fn shutdown(&self) {
            self.shared.shutdown.store(true, Ordering::SeqCst);
            {
                let _w = self.shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.shared.wake.notify_all();
            }
            let handles: Vec<JoinHandle<()>> = {
                let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *guard)
            };
            for h in handles {
                let _ = h.join();
            }
        }
    }

    impl Drop for UnifiedWorkPool {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    fn steal_from_siblings(shared: &Shared, self_idx: usize) -> Option<QueuedJob> {
        let n = shared.deques.len();
        if n <= 1 {
            return None;
        }
        // Start right after `self_idx` so steals spread evenly across all siblings.
        for offset in 1..n {
            let victim = (self_idx + offset) % n;
            loop {
                match shared.deques[victim].steal() {
                    Steal::Success(job) => {
                        shared.steals.fetch_add(1, Ordering::Relaxed);
                        return Some(job);
                    }
                    Steal::Abort => std::hint::spin_loop(),
                    Steal::Empty => break,
                }
            }
        }
        None
    }

    fn pop_injector(shared: &Shared) -> Option<QueuedJob> {
        if shared.injector_len.0.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut inj = shared.injector.lock().unwrap_or_else(|e| e.into_inner());
        let job = inj.pop_front()?;
        shared.injector_len.0.fetch_sub(1, Ordering::Release);
        Some(job)
    }

    #[inline]
    fn has_any_work_hint(shared: &Shared, idx: usize, order: Ordering) -> bool {
        if shared.injector_len.0.load(order) != 0 {
            return true;
        }
        shared
            .deques
            .iter()
            .enumerate()
            .any(|(j, d)| j != idx && d.len() > 0)
    }

    #[inline]
    fn try_pop_any(shared: &Shared, idx: usize) -> Option<QueuedJob> {
        let mine = &shared.deques[idx];
        // 1. Local LIFO pop (warmest cache line).
        // SAFETY: thread `idx` is the sole owner of `deques[idx]`.
        if let Some(job) = unsafe { mine.pop() } {
            return Some(job);
        }
        // 2. Lock-free FIFO steal from siblings.
        if let Some(job) = steal_from_siblings(shared, idx) {
            return Some(job);
        }
        // 3. Shared injector queue (lock-free empty fast-path via `injector_len`).
        pop_injector(shared)
    }

    #[inline]
    fn run_job(shared: &Shared, queued: QueuedJob) {
        if let Some(enqueued_at) = queued.enqueued_at {
            let wait_us = enqueued_at.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            shared.bg_max_wait_us.fetch_max(wait_us, Ordering::Relaxed);
        }
        // V7-E6a: Do NOT call coarse `backoff_if_translators_awaited()` here —
        // it added a 250 us yield on every unified BG wakeup and doubled up
        // with `dstorage::inflate`'s fine-grained yield.
        (queued.job)();
        shared.executed.fetch_add(1, Ordering::Relaxed);
    }

    fn worker_loop(shared: &Shared, idx: usize) {
        loop {
            if let Some(job) = try_pop_any(shared, idx) {
                run_job(shared, job);
                continue;
            }
            // 4. Brief pause-spin before entering `wake_lock` / `Condvar` so bursty
            //    submits wake a hot worker without OS parking or mutex traffic.
            let mut spun_hit = false;
            for _ in 0..PARK_SPIN_ITERS {
                std::hint::spin_loop();
                if has_any_work_hint(shared, idx, Ordering::Acquire)
                    || shared.shutdown.load(Ordering::Acquire)
                {
                    spun_hit = true;
                    break;
                }
            }
            if spun_hit {
                if shared.shutdown.load(Ordering::Acquire)
                    && !has_any_work_hint(shared, idx, Ordering::SeqCst)
                {
                    break;
                }
                shared.spin_wake_hits.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            // 5. Park cleanly with strict Dekker SeqCst recheck under `wake_lock`:
            //    - Producer: push + fence(SeqCst) + load sleeping_workers(SeqCst) != 0 -> lock wake_lock + notify_one.
            //    - Worker: lock wake_lock + sleeping_workers.fetch_add(1, SeqCst) + fence(SeqCst)
            //      + recheck injector_len/deques/shutdown(SeqCst) -> Condvar::wait(wake_lock)
            //      + sleeping_workers.fetch_sub(1, SeqCst).
            let wake_guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            if has_any_work_hint(shared, idx, Ordering::Acquire) {
                drop(wake_guard);
                continue;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            shared.sleeping_workers.0.fetch_add(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            let any_work = has_any_work_hint(shared, idx, Ordering::SeqCst);
            let shutting_down = shared.shutdown.load(Ordering::SeqCst);
            if any_work || shutting_down {
                shared.sleeping_workers.0.fetch_sub(1, Ordering::SeqCst);
                drop(wake_guard);
                if any_work {
                    continue;
                }
                break;
            }
            let _wake_guard = shared.wake.wait(wake_guard).unwrap_or_else(|e| e.into_inner());
            shared.sleeping_workers.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Pair of topology-pinned worker tiers (Frame CCD0/P-core + Background CCD1/E-core).
    pub struct GlobalPools {
        pub frame: UnifiedWorkPool,
        pub background: UnifiedWorkPool,
    }

    fn init_global_pools() -> &'static GlobalPools {
        static POOLS: OnceLock<GlobalPools> = OnceLock::new();
        POOLS.get_or_init(|| {
            let topo = larp_hle::cpus::this_pc();
            let cap = crate::thread_policy::unified_worker_cap(
                larp_hle::cpus::usable(),
                topo.fast_cores,
            );
            let (frame_w, bg_w) = crate::thread_policy::unified_tier_split(cap);
            tracing::info!(
                pool_workers = frame_w + bg_w,
                frame_workers = frame_w,
                bg_workers = bg_w,
                fast_cores = topo.fast_cores,
                usable = larp_hle::cpus::usable(),
                "jobpool: unified topology-pinned Chase-Lev pools active (LARP_UNIFIED_WORK_POOL / LARP_CHASE_LEV_POOL)"
            );
            GlobalPools {
                frame: UnifiedWorkPool::new_tier(frame_w, false),
                background: UnifiedWorkPool::new_tier(bg_w, true),
            }
        })
    }

    /// Returns the process-wide Frame-tier Chase-Lev pool when
    /// `LARP_UNIFIED_WORK_POOL=1` or `LARP_CHASE_LEV_POOL=1`, or `None` with
    /// zero threads and zero overhead when disabled (default `0`).
    pub fn global_pool() -> Option<&'static UnifiedWorkPool> {
        crate::thread_policy::chase_lev_pool_enabled().then(|| &init_global_pools().frame)
    }

    /// Returns the process-wide Background-tier Chase-Lev pool when enabled.
    pub fn global_bg_pool() -> Option<&'static UnifiedWorkPool> {
        crate::thread_policy::chase_lev_pool_enabled().then(|| &init_global_pools().background)
    }

    fn hook_submit_frame(job: Job) {
        if let Some(p) = global_pool() {
            p.submit(job);
        } else {
            job();
        }
    }

    fn hook_submit_bg(job: Job) {
        if let Some(p) = global_bg_pool() {
            p.submit(job);
        } else {
            job();
        }
    }

    fn hook_schedule_periodic(
        name: &'static str,
        interval: std::time::Duration,
        cb: Box<dyn FnMut() -> bool + Send + 'static>,
    ) {
        let mut cb = cb;
        let _ = super::timer::global().schedule_periodic(name, interval, move || cb());
    }

    fn hook_schedule_once(
        name: &'static str,
        delay: std::time::Duration,
        cb: Box<dyn FnOnce() + Send + 'static>,
    ) {
        let _ = super::timer::global().schedule_once(name, delay, cb);
    }

    fn parse_thread_diag(value: Option<&str>) -> bool {
        value.is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    }

    fn thread_diag_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            cfg!(feature = "diagnostics")
                || parse_thread_diag(std::env::var("LARP_THREAD_DIAG").ok().as_deref())
        })
    }

    fn live_process_thread_count_if(enabled: bool) -> usize {
        if !enabled {
            return 0;
        }
        live_process_thread_count()
    }

    /// Counts live OS threads belonging to the current process via ToolHelp32
    /// without adding extra Cargo features (`kernel32.dll`). Gated behind
    /// `cfg!(feature = "diagnostics")` or `LARP_THREAD_DIAG=1` so release
    /// builds never enumerate all OS threads every 5 seconds.
    fn live_process_thread_count() -> usize {
        #[repr(C)]
        struct ThreadEntry32 {
            dw_size: u32,
            cnt_usage: u32,
            th32_thread_id: u32,
            th32_owner_process_id: u32,
            tp_base_pri: i32,
            tp_delta_pri: i32,
            dw_flags: u32,
        }
        const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
        unsafe extern "system" {
            fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut core::ffi::c_void;
            fn Thread32First(h_snapshot: *mut core::ffi::c_void, lpte: *mut ThreadEntry32) -> i32;
            fn Thread32Next(h_snapshot: *mut core::ffi::c_void, lpte: *mut ThreadEntry32) -> i32;
        }
        // SAFETY: standard ToolHelp snapshot over the current process; handle closed below.
        unsafe {
            let pid = windows_sys::Win32::System::Threading::GetCurrentProcessId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap.is_null() || snap == (-1isize as *mut core::ffi::c_void) {
                return 0;
            }
            let mut entry = ThreadEntry32 {
                dw_size: std::mem::size_of::<ThreadEntry32>() as u32,
                cnt_usage: 0,
                th32_thread_id: 0,
                th32_owner_process_id: 0,
                tp_base_pri: 0,
                tp_delta_pri: 0,
                dw_flags: 0,
            };
            let mut count = 0usize;
            if Thread32First(snap, &mut entry) != 0 {
                loop {
                    if entry.th32_owner_process_id == pid {
                        count += 1;
                    }
                    if Thread32Next(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            let _ = windows_sys::Win32::Foundation::CloseHandle(snap);
            count
        }
    }

    /// Registers the unified Frame/Background Chase-Lev pools and shared timer
    /// wheel with `larp-gpu` and `larp-hle` (default ON; `LARP_UNIFIED_WORK_POOL=0`
    /// disables), folds `xasync::TimerWheel` onto the single shared `jobpool_timer`
    /// thread, emits always-on Stage 0 `cpu_policy:` telemetry, and schedules 5 s
    /// pool telemetry on the shared timer wheel.
    pub fn install_global_hooks() {
        static INSTALLED: OnceLock<()> = OnceLock::new();
        INSTALLED.get_or_init(|| {
            larp_hle::modules::xasync::install_timer_hook(hook_schedule_once);
            let (fg_workers, bg_workers) = if crate::thread_policy::chase_lev_pool_enabled() {
                let pools = init_global_pools();
                larp_hle::modules::dstorage::install_global_pool_hooks(
                    hook_submit_frame,
                    hook_submit_bg,
                    hook_schedule_periodic,
                );
                let pool_workers = pools.frame.worker_count() + pools.background.worker_count();
                tracing::info!(
                    os_threads_avoided = larp_hle::modules::dstorage::global_pool_threads_avoided(),
                    pool_workers,
                    jobs_executed = pools.frame.executed_count() + pools.background.executed_count(),
                    timer_tasks_active = super::timer::global_active_tasks(),
                    "jobpool: unified pool hooks installed"
                );
                let _ = super::timer::global().schedule_periodic(
                    "larp-unified-pool-stats",
                    super::LINE_EVERY,
                    move || {
                        let pools = init_global_pools();
                        let os_threads_avoided =
                            larp_hle::modules::dstorage::global_pool_threads_avoided();
                        let jobs_executed =
                            pools.frame.executed_count() + pools.background.executed_count();
                        let steals = pools.frame.steal_count() + pools.background.steal_count();
                        let timer_tasks_active = super::timer::global_active_tasks();
                        let fg_workers = pools.frame.worker_count();
                        let bg_workers = pools.background.worker_count();
                        let fg_domain_cpu_sets = pools.frame.domain_cpu_set_count();
                        let bg_domain_cpu_sets = pools.background.domain_cpu_set_count();
                        let bcpack_unified_jobs =
                            larp_hle::modules::dstorage::global_pool_bcpack_unified_jobs();
                        let bcpack_parallel_batches =
                            larp_hle::modules::dstorage::global_pool_bcpack_parallel_batches();
                        let detile_slices =
                            larp_hle::modules::dstorage::global_pool_detile_slices();
                        let tex_slices = larp_hle::modules::dstorage::global_pool_tex_slices();
                        let inflate_backoff_yields =
                            larp_hle::modules::dstorage::global_pool_inflate_backoff_yields();
                        let inflate_backoff_skipped =
                            larp_hle::modules::dstorage::global_pool_inflate_backoff_skipped();
                        let bg_max_wait_us = pools.background.max_wait_us();
                        let cpu_sets_active = pools.frame.cpu_sets_active_count()
                            + pools.background.cpu_sets_active_count();
                        let cpu_sets_fallback = pools.frame.cpu_sets_fallback_count()
                            + pools.background.cpu_sets_fallback_count();
                        let (xasync_active, xasync_max, xasync_bg_dispatched) =
                            larp_hle::modules::xasync::pool_stats();
                        let xasync_shared_timers =
                            larp_hle::modules::xasync::shared_timer_scheduled();
                        let recorder_lift = crate::poolfix::lifted_recorder_cap()
                            .unwrap_or_else(larp_hle::cpus::max_recording_threads);
                        let jobpool_wait_mode = super::look::active_wait_mode().as_str();
                        let jobpool_waitonaddress_wakes = super::look::waitonaddress_wakes();
                        let jobpool_spinlook_refused_low_lp =
                            super::look::spinlook_refused_low_lp();
                        let wake_fast_skipped = pools.frame.wake_fast_skipped_count()
                            + pools.background.wake_fast_skipped_count();
                        let wake_condvar_notifies = pools.frame.wake_condvar_notifies_count()
                            + pools.background.wake_condvar_notifies_count();
                        let spin_wake_hits = pools.frame.spin_wake_hits_count()
                            + pools.background.spin_wake_hits_count();
                        let live_os_threads =
                            live_process_thread_count_if(thread_diag_enabled());
                        tracing::info!(
                            live_os_threads,
                            os_threads_avoided,
                            pool_workers,
                            fg_workers,
                            bg_workers,
                            fg_domain_cpu_sets,
                            bg_domain_cpu_sets,
                            cpu_sets_active,
                            cpu_sets_fallback,
                            bcpack_unified_jobs,
                            bcpack_parallel_batches,
                            detile_slices,
                            tex_slices,
                            bg_max_wait_us,
                            inflate_backoff_yields,
                            inflate_backoff_skipped,
                            jobs_executed,
                            frame_executed = pools.frame.executed_count(),
                            bg_executed = pools.background.executed_count(),
                            steals,
                            wake_fast_skipped,
                            wake_condvar_notifies,
                            spin_wake_hits,
                            xasync_active,
                            xasync_max,
                            xasync_bg_dispatched,
                            xasync_shared_timers,
                            recorder_lift,
                            timer_tasks_active,
                            jobpool_wait_mode,
                            jobpool_waitonaddress_wakes,
                            jobpool_spinlook_refused_low_lp,
                            "jobpool: unified work pool telemetry"
                        );
                        true
                    },
                );
                (pools.frame.worker_count(), pools.background.worker_count())
            } else {
                (0, 0)
            };
            let (xasync_active, xasync_max, xasync_bg_dispatched) =
                larp_hle::modules::xasync::pool_stats();
            let recorder_lift = crate::poolfix::lifted_recorder_cap()
                .unwrap_or_else(larp_hle::cpus::max_recording_threads);
            let jobpool_wait_mode = super::look::active_wait_mode().as_str();
            let jobpool_waitonaddress_wakes = super::look::waitonaddress_wakes();
            let jobpool_spinlook_refused_low_lp = super::look::spinlook_refused_low_lp();
            let live_os_threads = live_process_thread_count_if(thread_diag_enabled());
            tracing::info!(
                live_os_threads,
                frame_workers = fg_workers,
                bg_workers,
                xasync_active,
                xasync_max,
                xasync_bg_dispatched,
                recorder_lift,
                jobpool_wait_mode,
                jobpool_waitonaddress_wakes,
                jobpool_spinlook_refused_low_lp,
                "cpu_policy: live_os_threads={live_os_threads} frame_workers={fg_workers} bg_workers={bg_workers} xasync_pool={xasync_active}/{xasync_max} recorder_lift={recorder_lift} jobpool_wait_mode={jobpool_wait_mode} jobpool_waitonaddress_wakes={jobpool_waitonaddress_wakes} jobpool_spinlook_refused_low_lp={jobpool_spinlook_refused_low_lp}"
            );
        });
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        #[test]
        fn deque_lifo_pop_fifo_steal_and_growth() {
            let dq = ChaseLevDeque::with_capacity(4);
            assert_eq!(dq.steal(), Steal::Empty);
            unsafe {
                assert_eq!(dq.pop(), None);
                for i in 0..4096usize {
                    dq.push(i);
                }
            }
            assert_eq!(dq.len(), 4096);
            // Steal returns FIFO from oldest end.
            assert_eq!(dq.steal(), Steal::Success(0));
            assert_eq!(dq.steal(), Steal::Success(1));
            // Pop returns LIFO from newest end.
            unsafe {
                assert_eq!(dq.pop(), Some(4095));
                assert_eq!(dq.pop(), Some(4094));
            }
            let mut seen = vec![0usize; 4096];
            seen[0] = 1;
            seen[1] = 1;
            seen[4094] = 1;
            seen[4095] = 1;
            loop {
                match dq.steal() {
                    Steal::Success(v) => seen[v] += 1,
                    Steal::Abort => continue,
                    Steal::Empty => break,
                }
            }
            assert!(seen.into_iter().all(|c| c == 1));
        }

        #[test]
        fn deque_high_contention_one_producer_eight_stealers() {
            const TOTAL: usize = 8192;
            let dq = Arc::new(ChaseLevDeque::<usize>::with_capacity(8));
            let counts: Arc<Vec<AtomicUsize>> =
                Arc::new((0..TOTAL).map(|_| AtomicUsize::new(0)).collect());
            let done = Arc::new(AtomicBool::new(false));
            let stealers: Vec<_> = (0..8)
                .map(|_| {
                    let dq = Arc::clone(&dq);
                    let counts = Arc::clone(&counts);
                    let done = Arc::clone(&done);
                    std::thread::spawn(move || {
                        let mut taken = 0usize;
                        loop {
                            match dq.steal() {
                                Steal::Success(v) => {
                                    counts[v].fetch_add(1, Ordering::Relaxed);
                                    taken += 1;
                                }
                                Steal::Abort => std::hint::spin_loop(),
                                Steal::Empty => {
                                    if done.load(Ordering::Acquire) {
                                        break;
                                    }
                                    std::thread::yield_now();
                                }
                            }
                        }
                        taken
                    })
                })
                .collect();
            for i in 0..TOTAL {
                // SAFETY: test main thread is the sole producer.
                unsafe { dq.push(i) };
                if i % 5 == 0
                    && let Some(v) = unsafe { dq.pop() }
                {
                    counts[v].fetch_add(1, Ordering::Relaxed);
                }
            }
            done.store(true, Ordering::Release);
            let stolen: usize = stealers.into_iter().map(|h| h.join().unwrap()).sum();
            assert!(stolen > 0, "expected stealers to steal tasks");
            for (idx, c) in counts.iter().enumerate() {
                assert_eq!(c.load(Ordering::Relaxed), 1, "task {idx} executed wrong number of times");
            }
        }

        #[test]
        fn unified_pool_nested_fanout_fairness_and_clean_shutdown() {
            const ROOTS: usize = 64;
            const CHILDREN: usize = 64;
            const TOTAL: usize = ROOTS * CHILDREN;
            let pool = Arc::new(UnifiedWorkPool::new_for_test(8));
            assert_eq!(pool.worker_count(), 8);
            let seen: Arc<Vec<AtomicUsize>> =
                Arc::new((0..TOTAL).map(|_| AtomicUsize::new(0)).collect());
            let completed = Arc::new(AtomicUsize::new(0));
            for r in 0..ROOTS {
                let pool_ref = Arc::clone(&pool);
                let seen = Arc::clone(&seen);
                let completed = Arc::clone(&completed);
                pool.submit(move || {
                    for c in 0..CHILDREN {
                        let id = r * CHILDREN + c;
                        let seen = Arc::clone(&seen);
                        let completed = Arc::clone(&completed);
                        pool_ref.submit(move || {
                            // Deterministic work per child so sibling workers reliably steal in fast-rel.
                            let mut acc = id;
                            for k in 1..512usize {
                                acc = acc.wrapping_mul(31).wrapping_add(k);
                            }
                            if id % 16 == 0 {
                                std::thread::yield_now();
                            }
                            std::hint::black_box(acc);
                            seen[id].fetch_add(1, Ordering::Relaxed);
                            completed.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            }
            let deadline = Instant::now() + Duration::from_secs(10);
            while completed.load(Ordering::Acquire) < TOTAL && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(completed.load(Ordering::Acquire), TOTAL);
            for (id, slot) in seen.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 1, "child {id} ran wrong count");
            }
            assert!(pool.steal_count() > 0, "expected work-stealing across sibling workers");
            pool.shutdown();
            assert_eq!(pool.executed_count(), ROOTS + TOTAL);
        }

        #[test]
        fn unified_pool_respects_topology_caps_and_default_on() {
            assert_eq!(crate::thread_policy::unified_worker_cap(16, 8), 16);
            assert!(crate::thread_policy::unified_worker_cap(64, 8) <= 24);
            assert!(crate::thread_policy::unified_worker_cap(64, 16) <= 36);
            assert!(crate::thread_policy::unified_tier_split(16).1 >= 6);
            assert!(crate::thread_policy::parse_unified_work_pool(None, None));
            assert!(!crate::thread_policy::parse_unified_work_pool(Some("0"), None));
        }

        #[test]
        fn background_tier_skips_coarse_translator_backoff_and_tracks_wait_us() {
            let pool = UnifiedWorkPool::new_for_test_tier(1, true);
            // Warm up the single worker so timing measures job dispatch, not thread spawn.
            let ready = Arc::new(AtomicBool::new(false));
            let ready_job = Arc::clone(&ready);
            pool.submit(move || {
                ready_job.store(true, Ordering::Release);
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !ready.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(ready.load(Ordering::Acquire));

            // With coarse 250 us backoff present, 400 jobs on 1 worker would take >= 100 ms.
            const FAST_JOBS: usize = 400;
            let done = Arc::new(AtomicUsize::new(0));
            let _wait = larp_core::TranslatorWaitGuard::enter();
            let started = Instant::now();
            for _ in 0..FAST_JOBS {
                let d = Arc::clone(&done);
                pool.submit(move || {
                    d.fetch_add(1, Ordering::Relaxed);
                });
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while done.load(Ordering::Acquire) < FAST_JOBS && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let elapsed = started.elapsed();
            drop(_wait);
            assert_eq!(done.load(Ordering::Acquire), FAST_JOBS);
            assert!(
                elapsed < Duration::from_millis(60),
                "expected no coarse 250us translator backoff on unified bg pool, took {elapsed:?}"
            );

            // Confirm `bg_max_wait_us` observes queued wait duration.
            let waited = Arc::new(AtomicBool::new(false));
            let waited_job = Arc::clone(&waited);
            pool.submit(move || std::thread::sleep(Duration::from_millis(5)));
            pool.submit(move || {
                waited_job.store(true, Ordering::Release);
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !waited.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(waited.load(Ordering::Acquire));
            assert!(
                pool.max_wait_us() >= 1_000,
                "expected bg_max_wait_us to capture >=1ms wait, got {}",
                pool.max_wait_us()
            );
            pool.shutdown();
        }

        #[test]
        fn thread_diag_gate_defaults_off_and_skips_snapshot() {
            assert!(!parse_thread_diag(None));
            assert!(!parse_thread_diag(Some("")));
            assert!(!parse_thread_diag(Some("0")));
            assert!(!parse_thread_diag(Some("false")));
            assert!(!parse_thread_diag(Some("no")));
            assert!(!parse_thread_diag(Some("off")));
            assert!(parse_thread_diag(Some("1")));
            assert!(parse_thread_diag(Some(" 1 ")));
            assert!(parse_thread_diag(Some("true")));
            assert!(parse_thread_diag(Some("TRUE")));
            assert!(parse_thread_diag(Some("yes")));
            assert!(parse_thread_diag(Some("on")));
            assert_eq!(live_process_thread_count_if(false), 0);
        }

        #[test]
        fn wake_fast_path_skips_condvar_when_no_workers_sleeping() {
            const BURST: usize = 256;
            let pool = UnifiedWorkPool::new_for_test(1);
            let in_job = Arc::new(AtomicBool::new(false));
            let release = Arc::new(AtomicBool::new(false));
            let in_job_w = Arc::clone(&in_job);
            let release_w = Arc::clone(&release);
            pool.submit(move || {
                in_job_w.store(true, Ordering::Release);
                let guard_deadline = Instant::now() + Duration::from_secs(5);
                while !release_w.load(Ordering::Acquire) && Instant::now() < guard_deadline {
                    std::thread::yield_now();
                }
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !in_job.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(in_job.load(Ordering::Acquire), "worker failed to enter blocker job");
            assert_eq!(pool.sleeping_workers(), 0);

            let notifies_before = pool.wake_condvar_notifies_count();
            let skipped_before = pool.wake_fast_skipped_count();
            let done = Arc::new(AtomicUsize::new(0));
            for _ in 0..BURST {
                let d = Arc::clone(&done);
                pool.submit(move || {
                    d.fetch_add(1, Ordering::Relaxed);
                });
            }
            assert_eq!(
                pool.wake_condvar_notifies_count(),
                notifies_before,
                "expected zero condvar notifies while worker is active"
            );
            assert_eq!(
                pool.wake_fast_skipped_count(),
                skipped_before + BURST,
                "expected every burst submit to hit sleeping_workers == 0 fast-path"
            );

            release.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(5);
            while done.load(Ordering::Acquire) < BURST && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(done.load(Ordering::Acquire), BURST);
            pool.shutdown();
            assert_eq!(pool.executed_count(), 1 + BURST);
        }

        #[test]
        fn dekker_wake_push_pop_burst_stress_zero_lost_wakeups() {
            const WORKERS: usize = 4;
            const ROUNDS: usize = 64;
            const PER_PRODUCER: usize = 16;
            let pool = Arc::new(UnifiedWorkPool::new_for_test(WORKERS));
            let completed = Arc::new(AtomicUsize::new(0));

            for round in 0..ROUNDS {
                let sleep_wait = if round == 0 {
                    Duration::from_secs(2)
                } else {
                    Duration::from_millis(5)
                };
                let sleep_deadline = Instant::now() + sleep_wait;
                while pool.sleeping_workers() < WORKERS && Instant::now() < sleep_deadline {
                    std::thread::yield_now();
                }
                if round == 0 {
                    assert_eq!(
                        pool.sleeping_workers(),
                        WORKERS,
                        "expected all idle workers to park before first burst"
                    );
                }
                let expected = (round + 1) * (PER_PRODUCER * 2);
                let p1_pool = Arc::clone(&pool);
                let p1_done = Arc::clone(&completed);
                let h1 = std::thread::spawn(move || {
                    for _ in 0..PER_PRODUCER {
                        let d = Arc::clone(&p1_done);
                        p1_pool.submit(move || {
                            d.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
                let p2_pool = Arc::clone(&pool);
                let p2_done = Arc::clone(&completed);
                let h2 = std::thread::spawn(move || {
                    for _ in 0..PER_PRODUCER {
                        let d = Arc::clone(&p2_done);
                        p2_pool.submit(move || {
                            d.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
                h1.join().unwrap();
                h2.join().unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                while completed.load(Ordering::Acquire) < expected && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                assert_eq!(
                    completed.load(Ordering::Acquire),
                    expected,
                    "lost wakeup detected in burst round {round}"
                );
            }
            assert!(
                pool.wake_condvar_notifies_count() > 0,
                "expected Dekker wake path to fire at least once"
            );
            pool.shutdown();
            assert_eq!(pool.executed_count(), ROUNDS * PER_PRODUCER * 2);
        }

        #[test]
        fn shutdown_wakes_sleeping_workers_and_drains_queued_jobs() {
            // Case A: pure idle pool with all workers parked.
            let idle = UnifiedWorkPool::new_for_test(4);
            let sleep_deadline = Instant::now() + Duration::from_secs(2);
            while idle.sleeping_workers() < 4 && Instant::now() < sleep_deadline {
                std::thread::yield_now();
            }
            assert_eq!(idle.sleeping_workers(), 4);
            idle.shutdown();
            assert_eq!(idle.executed_count(), 0);

            // Case B: drain queued jobs before exiting on shutdown.
            const QUEUED: usize = 64;
            let pool = UnifiedWorkPool::new_for_test(1);
            let in_job = Arc::new(AtomicBool::new(false));
            let release = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicUsize::new(0));
            let in_job_w = Arc::clone(&in_job);
            let release_w = Arc::clone(&release);
            let done_w = Arc::clone(&done);
            pool.submit(move || {
                in_job_w.store(true, Ordering::Release);
                let guard_deadline = Instant::now() + Duration::from_secs(5);
                while !release_w.load(Ordering::Acquire) && Instant::now() < guard_deadline {
                    std::thread::yield_now();
                }
                done_w.fetch_add(1, Ordering::Relaxed);
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !in_job.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(in_job.load(Ordering::Acquire));
            for _ in 0..QUEUED {
                let d = Arc::clone(&done);
                pool.submit(move || {
                    d.fetch_add(1, Ordering::Relaxed);
                });
            }
            release.store(true, Ordering::Release);
            pool.shutdown();
            assert_eq!(done.load(Ordering::Acquire), 1 + QUEUED);
            assert_eq!(pool.executed_count(), 1 + QUEUED);
        }
    }
}
