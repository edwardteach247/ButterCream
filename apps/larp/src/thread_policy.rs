//! SysDependency worker futex policy: Dekker exact wake, linked-pool recheck,
//! and render-half phase-aware spin budget (`LARP_PHASE_AWARE_SPIN`,
//! `LARP_SYSDEP_EXACT_WAKE`, `LARP_SYSDEP_LINKED_RECHECK`, `LARP_SYSDEP_RENDER_PARK`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

const SYSDEP_SPIN_ITERS: u32 = 16;
const UPDATE_SPIN_ITERS: u32 = 128;
const MAX_EXACT_SLOTS: usize = 64;
const SLOT_POOL: usize = 0x08;
const POOL_QUEUES: usize = 0x08;
const POOL_TOP_PRIORITY: usize = 0x18;
const POOL_LINKED: usize = 0x30;
const QUEUE_STRIDE: usize = 0x6008;
const QUEUE_DEQUEUE: usize = 0x04;
const QUEUE_SEQS: usize = 0x08;
const QUEUE_MASK: u32 = 0x7FF;

fn parse_render_park(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("on")
    })
}

fn parse_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Plain flags populated once in [`start`] (before any title thread spawns) so
/// [`sysdep_spin_iters`] avoids repeated `OnceLock` state checks on the hot path.
static PHASE_AWARE: AtomicBool = AtomicBool::new(true);
static RENDER_PARK: AtomicBool = AtomicBool::new(false);

fn render_park_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_render_park(std::env::var("LARP_SYSDEP_RENDER_PARK").ok().as_deref()))
}

fn phase_aware_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_PHASE_AWARE_SPIN").ok().as_deref()))
}

pub(crate) fn exact_wake_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_EXACT_WAKE").ok().as_deref()))
}

pub(crate) fn linked_recheck_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_LINKED_RECHECK").ok().as_deref()))
}

/// Default-ON unified topology-pinned Chase-Lev work-stealing runtime and
/// shared timer wheel (`FN2-CPU.1` / `V7-E6a`). Set `LARP_UNIFIED_WORK_POOL=0`
/// (or `LARP_CHASE_LEV_POOL=0`) as a kill-switch to restore legacy per-subsystem pools.
pub(crate) fn parse_chase_lev_pool(raw: Option<&str>) -> bool {
    parse_default_on(raw)
}

pub(crate) fn parse_unified_work_pool(unified: Option<&str>, chase_lev: Option<&str>) -> bool {
    if let Some(raw) = unified {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return parse_chase_lev_pool(Some(trimmed));
        }
    }
    if let Some(raw) = chase_lev {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return parse_chase_lev_pool(Some(trimmed));
        }
    }
    true
}

pub(crate) fn chase_lev_pool_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_unified_work_pool(
            std::env::var("LARP_UNIFIED_WORK_POOL").ok().as_deref(),
            std::env::var("LARP_CHASE_LEV_POOL").ok().as_deref(),
        )
    })
}

/// Maximum worker count for the unified Chase-Lev pool:
/// - `<= 24` total workers on `<= 8` fast physical cores (e.g. 8C/16T)
/// - `<= 36` total workers on `> 8` fast physical cores (e.g. 16C/32T)
/// Always respects `usable_logical` from `larp_hle::cpus::usable()`.
pub(crate) fn unified_worker_cap(usable_logical: usize, fast_cores: usize) -> usize {
    let hard_cap = if fast_cores <= 8 { 24 } else { 36 };
    usable_logical.clamp(2, hard_cap)
}

/// Splits the unified pool budget into `(frame_workers, bg_workers)`:
/// - **Tier 1 (Frame):** `4..=6` `ABOVE_NORMAL` workers on CCD0/P-cores (servicing
///   `encode`/`p78`/`rt-record`).
/// - **Tier 2 (Background):** `4..=10` `BELOW_NORMAL` workers on CCD1/E-cores (or full
///   domain on homogeneous single-CCD 8C like 7700X). Uses `cap * 3 / 8` so 8C/16T
///   gets `6` BG workers (up from `4`, curing `V7-E6a` BG starvation across `detile` +
///   `textures` + `BCPack` + `xasync` + `cache_gc`) without oversubscribing.
/// On tiny CPUs (`< 8` logical), scales proportionally while keeping `frame + bg <= cap`.
pub(crate) fn unified_tier_split(cap: usize) -> (usize, usize) {
    let cap = cap.max(2);
    if cap < 8 {
        let frame = (cap / 2).clamp(1, 3);
        let bg = cap.saturating_sub(frame).max(1);
        return (frame, bg);
    }
    let frame = (cap / 4).clamp(4, 6);
    let bg = (cap * 3 / 8).clamp(4, 10).min(cap.saturating_sub(frame).max(1));
    (frame, bg)
}

/// Fair per-subsystem cap on concurrent background drainers (`dstorage-detile`,
/// `larp-textures`) sharing the unified Background tier so neither subsystem
/// can occupy every background worker and starve the other (or BCPack fan-out).
#[cfg(test)]
pub(crate) fn unified_subsystem_drainer_cap(bg_workers: usize) -> usize {
    (bg_workers / 2).max(1)
}

/// Win32 thread priority for each unified pool tier:
/// - Tier 1 (Frame, `background = false`): `THREAD_PRIORITY_ABOVE_NORMAL`
/// - Tier 2 (Background, `background = true`): `THREAD_PRIORITY_BELOW_NORMAL`
#[inline]
pub(crate) fn tier_thread_priority(background: bool) -> i32 {
    use windows_sys::Win32::System::Threading::{
        THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL,
    };
    if background {
        THREAD_PRIORITY_BELOW_NORMAL
    } else {
        THREAD_PRIORITY_ABOVE_NORMAL
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CpuSetEntry {
    id: u32,
    group: u16,
    logical_index: u8,
}

/// Selects the **multi-LP domain bitmask** (never a single-bit `1 << bit` pin on a
/// multi-core domain) for either unified pool tier:
/// - Frame tier (`background = false`): ALL CCD0/P-core LPs -> ALL P-core LPs -> all allowed LPs
/// - Background tier (`background = true`): ALL E-core LPs -> ALL CCD1/secondary P-core LPs
///   -> full allowed domain (homogeneous single-CCD 8C like 7700X).
///
/// Returns `0` when no group-0 bit mask applies.
pub(crate) fn worker_domain_mask_tier(
    usable_mask: u64,
    p_core_mask: u64,
    e_core_mask: u64,
    primary_ccd_mask: u64,
    background: bool,
) -> u64 {
    let allowed = if usable_mask != 0 {
        usable_mask
    } else {
        p_core_mask | e_core_mask | primary_ccd_mask
    };
    if allowed == 0 {
        return 0;
    }
    let primary_p = allowed & p_core_mask & primary_ccd_mask;
    let all_p = allowed & p_core_mask;
    let secondary_p = all_p & !primary_p;
    let e_cores = allowed & if e_core_mask != 0 { e_core_mask } else { !p_core_mask };
    if background {
        if e_cores != 0 {
            e_cores
        } else if secondary_p != 0 {
            secondary_p
        } else {
            allowed
        }
    } else if primary_p != 0 {
        primary_p
    } else if all_p != 0 {
        all_p
    } else {
        allowed
    }
}

fn select_cpu_set_ids(entries: &[CpuSetEntry], domain_mask: u64) -> Vec<u32> {
    if domain_mask == 0 {
        return Vec::new();
    }
    let mut ids = Vec::with_capacity(domain_mask.count_ones() as usize);
    for &entry in entries {
        if entry.group != 0 || entry.logical_index >= 64 {
            continue;
        }
        if (domain_mask & (1u64 << entry.logical_index)) != 0 {
            ids.push(entry.id);
        }
    }
    ids
}

fn parse_cpu_set_entries(buf: &[u8]) -> Option<Vec<CpuSetEntry>> {
    use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;

    const MIN_SIZE: usize = std::mem::size_of::<SYSTEM_CPU_SET_INFORMATION>();
    const CPU_SET_TYPE: i32 = 0; // `CpuSetInformation`
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= buf.len() {
        let size = u32::from_le_bytes(buf[at..at + 4].try_into().ok()?) as usize;
        if size < MIN_SIZE || at.checked_add(size).is_none_or(|end| end > buf.len()) {
            return None;
        }
        let kind = i32::from_le_bytes(buf[at + 4..at + 8].try_into().ok()?);
        if kind == CPU_SET_TYPE {
            // SAFETY: `at + MIN_SIZE <= buf.len()`; `read_unaligned` handles arbitrary byte offsets.
            let info = unsafe {
                buf.as_ptr()
                    .add(at)
                    .cast::<SYSTEM_CPU_SET_INFORMATION>()
                    .read_unaligned()
            };
            // SAFETY: `Type == CpuSetInformation` selects the `CpuSet` union variant.
            let cs = unsafe { info.Anonymous.CpuSet };
            out.push(CpuSetEntry {
                id: cs.Id,
                group: cs.Group,
                logical_index: cs.LogicalProcessorIndex,
            });
        }
        at += size;
    }
    (!out.is_empty()).then_some(out)
}

fn cached_cpu_set_entries() -> &'static [CpuSetEntry] {
    static ENTRIES: OnceLock<Vec<CpuSetEntry>> = OnceLock::new();
    ENTRIES
        .get_or_init(|| {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            type GetCpuSetsFn = unsafe extern "system" fn(
                *mut SYSTEM_CPU_SET_INFORMATION,
                u32,
                *mut u32,
                HANDLE,
                u32,
            ) -> i32;
            let Some(get_fn) = (unsafe {
                let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
                if k32.is_null() {
                    None
                } else {
                    GetProcAddress(k32, c"GetSystemCpuSetInformation".as_ptr().cast()).map(|f| {
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, GetCpuSetsFn>(f)
                    })
                }
            }) else {
                return Vec::new();
            };
            // SAFETY: null buffer queries required byte count for the current process.
            let process = unsafe { GetCurrentProcess() };
            let mut len = 0u32;
            unsafe { get_fn(std::ptr::null_mut(), 0, &mut len, process, 0) };
            if len == 0 {
                return Vec::new();
            }
            let mut words = vec![0u64; (len as usize).div_ceil(8)];
            let cap = (words.len() * 8).min(u32::MAX as usize) as u32;
            // SAFETY: buffer holds `cap >= len` bytes with 8-byte alignment.
            if unsafe { get_fn(words.as_mut_ptr().cast(), cap, &mut len, process, 0) } == 0 {
                return Vec::new();
            }
            let bytes: Vec<u8> = words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take(len as usize)
                .collect();
            parse_cpu_set_entries(&bytes).unwrap_or_default()
        })
        .as_slice()
}

/// Returns the multi-LP domain mask for either unified pool tier (never single-bit
/// when multiple LPs belong to the domain). Returns `None` when empty.
#[cfg(test)]
pub(crate) fn worker_pin_mask_tier(
    _worker_idx: usize,
    usable_mask: usize,
    p_core_mask: u64,
    primary_ccd_mask: u64,
    background: bool,
) -> Option<usize> {
    let e_core_mask = if usable_mask != 0 {
        (usable_mask as u64) & !p_core_mask
    } else {
        0
    };
    let mask = worker_domain_mask_tier(
        usable_mask as u64,
        p_core_mask,
        e_core_mask,
        primary_ccd_mask,
        background,
    );
    (mask != 0).then_some(mask as usize)
}

#[cfg(test)]
pub(crate) fn worker_pin_mask(
    worker_idx: usize,
    usable_mask: usize,
    p_core_mask: u64,
    primary_ccd_mask: u64,
) -> Option<usize> {
    worker_pin_mask_tier(worker_idx, usable_mask, p_core_mask, primary_ccd_mask, false)
}

/// Outcome of applying two-tier `SetThreadSelectedCpuSets` + priority policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WorkerPinResult {
    pub cpu_sets_active: bool,
    pub domain_cpu_set_count: usize,
    pub priority: i32,
}

/// Applies two-tier thread priority (`ABOVE_NORMAL` Frame / `BELOW_NORMAL` Background)
/// and soft domain placement via dynamic `SetThreadSelectedCpuSets` (never hard
/// single-bit `SetThreadAffinityMask`). Falls back cleanly to OS default placement
/// when `SetThreadSelectedCpuSets` is unavailable, rejected, or `LARP_CORES=free`.
pub(crate) fn pin_current_worker_tier(_worker_idx: usize, background: bool) -> WorkerPinResult {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadPriority,
    };

    let priority = tier_thread_priority(background);
    // SAFETY: pseudo-handle of the calling worker thread.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), priority);
    }

    if std::env::var("LARP_CORES").is_ok_and(|v| v.trim().eq_ignore_ascii_case("free")) {
        return WorkerPinResult {
            cpu_sets_active: false,
            domain_cpu_set_count: 0,
            priority,
        };
    }

    let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
    // SAFETY: local out-pointers; pseudo-handle needs no close.
    let ok =
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) } != 0;
    let usable_mask = if ok { proc_mask as u64 } else { 0 };
    let domain_mask = worker_domain_mask_tier(
        usable_mask,
        larp_hle::cpus::p_core_mask(),
        larp_hle::cpus::e_core_mask(),
        larp_hle::cpus::primary_ccd_mask(),
        background,
    );
    let ids = select_cpu_set_ids(cached_cpu_set_entries(), domain_mask);
    let domain_cpu_set_count = ids.len();
    // Reuses `crates/larp-gpu/src/cpus.rs:434` dynamic `kernel32.dll` `SetThreadSelectedCpuSets`.
    let cpu_sets_active =
        !ids.is_empty() && larp_hle::cpus::set_thread_selected_cpu_sets(&ids);
    WorkerPinResult {
        cpu_sets_active,
        domain_cpu_set_count,
        priority,
    }
}

unsafe fn queue_head_published(queue: usize) -> bool {
    let dequeue = unsafe { &*((queue + QUEUE_DEQUEUE) as *const AtomicU32) }.load(Ordering::Acquire);
    let seq = unsafe { &*((queue + QUEUE_SEQS + 4 * (dequeue & QUEUE_MASK) as usize) as *const AtomicU32) };
    seq.load(Ordering::Acquire) == dequeue.wrapping_add(1)
}

pub(crate) unsafe fn pool_has_published_job(pool: usize) -> bool {
    if pool == 0 {
        return false;
    }
    let top = unsafe { ((pool + POOL_TOP_PRIORITY) as *const i32).read_volatile() };
    let queues = unsafe { ((pool + POOL_QUEUES) as *const usize).read_volatile() };
    if top < 0 || queues == 0 {
        return false;
    }
    (0..=top as usize)
        .rev()
        .any(|priority| unsafe { queue_head_published(queues + priority * QUEUE_STRIDE) })
}

pub(crate) unsafe fn linked_job_waiting(slot: usize) -> bool {
    fence(Ordering::SeqCst);
    let pool = unsafe { ((slot + SLOT_POOL) as *const usize).read_volatile() };
    if pool == 0 {
        return false;
    }
    let linked = unsafe { &*((pool + POOL_LINKED) as *const AtomicUsize) }.load(Ordering::Acquire);
    unsafe { pool_has_published_job(linked) }
}

pub(crate) fn note_linked_recheck_hit() -> u64 {
    static HITS: AtomicU64 = AtomicU64::new(0);
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() {
        tracing::info!(
            hits,
            "SysDependency linked-pool recheck kept a worker awake for a queued linked-pool job"
        );
    }
    hits
}

fn spin_iters(
    phase_aware: bool,
    render_park: bool,
    in_run_phases: bool,
    budget: SpinBudget,
) -> u32 {
    match (phase_aware, in_run_phases) {
        (true, true) => 0,
        (true, false) => budget.update,
        (false, true) if render_park => 0,
        _ => budget.fallback,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpinBudget {
    update: u32,
    fallback: u32,
}

#[derive(Debug, Clone, Copy)]
struct CachedSpinPolicy {
    fast: SpinBudget,
    slow: SpinBudget,
    /// Group-0 lower-efficiency (E-core) mask; `0` on symmetric CPUs so the hot
    /// wait path skips querying the current processor index completely.
    e_core_mask: u64,
    fast_logical: usize,
    logical: usize,
    hybrid: bool,
}

#[inline]
fn is_cpu_in_mask(cpu: u32, mask: u64) -> bool {
    cpu < 64 && (mask & (1u64 << cpu)) != 0
}

/// Computes SysDependency pre-futex spin budgets scaled to the active process
/// topology (`larp_hle::cpus::Topology`) and whether the calling thread is
/// currently running on a hybrid E-core.
///
/// Oversubscribed lower-core-count CPUs (e.g. 8C/16T running recording + title
/// + SysDependency workers) and hybrid Intel cores (longer `PAUSE` latency and
/// slower E-cores) get shorter spin windows so spinning workers yield instead
/// of starving runnable threads or piling up on `WaitOnAddress`.
fn spin_budget_for(topo: &larp_hle::cpus::Topology, on_e_core: bool) -> SpinBudget {
    if topo.logical <= 1 {
        return SpinBudget { update: 0, fallback: 0 };
    }
    let (update, fallback) = match topo.fast_logical() {
        0..=4 => (8, 4),
        5..=8 => (16, 8),
        9..=12 => (32, 8),
        13..=16 => (64, 16),
        17..=23 => (96, 16),
        _ => (UPDATE_SPIN_ITERS, SYSDEP_SPIN_ITERS),
    };
    if topo.slow_cores == 0 {
        return SpinBudget { update, fallback };
    }
    if on_e_core {
        SpinBudget {
            update: (update / 4).clamp(2, 8).min(update),
            fallback: (fallback / 2).clamp(1, 4).min(fallback),
        }
    } else {
        SpinBudget {
            update: (update / 2).max(4).min(update),
            fallback: (fallback / 2).max(2).min(fallback),
        }
    }
}

fn cached_spin_policy() -> &'static CachedSpinPolicy {
    static POLICY: OnceLock<CachedSpinPolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let topo = larp_hle::cpus::this_pc();
        let fast = spin_budget_for(topo, false);
        let slow = spin_budget_for(topo, true);
        // `cpus::e_core_mask()` encodes group-0 logical CPUs `0..64`; stay
        // fail-closed to the P-core budget if `logical > 64` spans groups.
        let e_core_mask = if topo.slow_cores > 0 && topo.logical <= 64 {
            larp_hle::cpus::e_core_mask()
        } else {
            0
        };
        CachedSpinPolicy {
            fast,
            slow,
            e_core_mask,
            fast_logical: topo.fast_logical(),
            logical: topo.logical,
            hybrid: topo.slow_cores > 0,
        }
    })
}

#[inline]
fn current_spin_budget() -> SpinBudget {
    let policy = cached_spin_policy();
    if policy.e_core_mask == 0 {
        return policy.fast;
    }
    // SAFETY: `GetCurrentProcessorNumber` has no preconditions and returns the
    // calling thread's group-0 logical processor index (guarded by `logical <= 64`).
    let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() };
    if is_cpu_in_mask(cpu, policy.e_core_mask) {
        policy.slow
    } else {
        policy.fast
    }
}

#[inline]
pub(crate) fn sysdep_spin_iters() -> u32 {
    let phase_aware = PHASE_AWARE.load(Ordering::Relaxed);
    let render_park = RENDER_PARK.load(Ordering::Relaxed);
    if (phase_aware || render_park) && larp_core::phase::in_run_phases() {
        return 0;
    }
    spin_iters(phase_aware, render_park, false, current_spin_budget())
}

pub(crate) fn wake_exact<'a>(
    n: usize,
    ask: i32,
    slot: impl Fn(usize) -> &'a AtomicU32,
    mut wake: impl FnMut(usize),
) -> Option<u32> {
    if n > MAX_EXACT_SLOTS {
        return None;
    }
    fence(Ordering::SeqCst);
    let mut need = i64::from(ask).min(n as i64);
    let mut asleep = [0u8; MAX_EXACT_SLOTS];
    let mut sleepers = 0;
    for i in 0..n {
        if slot(i).load(Ordering::SeqCst) != 0 {
            need -= 1;
        } else {
            asleep[sleepers] = i as u8;
            sleepers += 1;
        }
    }
    let mut woken = 0;
    for &i in &asleep[..sleepers] {
        if need <= 0 {
            break;
        }
        let i = usize::from(i);
        if slot(i).compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
            wake(i);
            woken += 1;
        }
        need -= 1;
    }
    Some(woken)
}

pub(crate) fn start() {
    let phase_aware = phase_aware_enabled();
    let render_park = render_park_enabled();
    PHASE_AWARE.store(phase_aware, Ordering::Release);
    RENDER_PARK.store(render_park, Ordering::Release);
    let policy = cached_spin_policy();
    if phase_aware || render_park {
        larp_core::phase::enable_run_phases_tracking();
    }
    if phase_aware {
        tracing::info!(
            update = policy.fast.update,
            update_e = policy.slow.update,
            render = 0,
            fast_logical = policy.fast_logical,
            logical = policy.logical,
            hybrid = policy.hybrid,
            e_core_mask = format_args!("{:#x}", policy.e_core_mask),
            "LARP_PHASE_AWARE_SPIN=1: topology-aware SysDependency spin before futex wait depends on run_phases"
        );
    } else if render_park {
        tracing::info!(
            fallback = policy.fast.fallback,
            fallback_e = policy.slow.fallback,
            fast_logical = policy.fast_logical,
            hybrid = policy.hybrid,
            "LARP_SYSDEP_RENDER_PARK requested for SysDependency futex waits"
        );
    }
    tracing::info!(
        enabled = linked_recheck_enabled(),
        "LARP_SYSDEP_LINKED_RECHECK: SysDependency workers recheck the linked pool before sleeping"
    );
}

#[cfg(test)]
pub(crate) mod sysdep_fake {
    use std::cell::UnsafeCell;

    const SLOT_POOL: usize = 0x08;
    const POOL_QUEUES: usize = 0x08;
    const POOL_TOP_PRIORITY: usize = 0x18;
    const POOL_LINKED: usize = 0x30;
    const QUEUE_STRIDE: usize = 0x6008;
    const QUEUE_DEQUEUE: usize = 0x04;
    const QUEUE_SEQS: usize = 0x08;
    const QUEUE_ITEMS: usize = 0x2008;
    pub(crate) const QUEUE_SLOTS: u32 = 2048;

    struct Words(Box<[UnsafeCell<u64>]>);

    impl Words {
        fn new(count: usize) -> Self {
            Self((0..count).map(|_| UnsafeCell::new(0)).collect())
        }

        fn at(&self) -> usize {
            UnsafeCell::raw_get(self.0.as_ptr()) as usize
        }
    }

    fn read_u32(at: usize) -> u32 {
        unsafe { (at as *const u32).read_volatile() }
    }

    fn write_u32(at: usize, value: u32) {
        unsafe { (at as *mut u32).write_volatile(value) }
    }

    fn write_u64(at: usize, value: u64) {
        unsafe { (at as *mut u64).write_volatile(value) }
    }

    fn seq_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_SEQS + 4 * (pos % QUEUE_SLOTS) as usize
    }

    fn item_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_ITEMS + 8 * (pos % QUEUE_SLOTS) as usize
    }

    pub(crate) struct Pool {
        words: Words,
        queues: Words,
    }

    impl Pool {
        pub(crate) fn new(top: i32) -> Self {
            let count = usize::try_from(top + 1).unwrap_or(0).max(1);
            let pool = Self {
                words: Words::new(8),
                queues: Words::new(count * QUEUE_STRIDE / 8),
            };
            for queue in 0..count {
                for i in 0..QUEUE_SLOTS {
                    write_u32(seq_at(pool.queue(queue), i), i);
                }
            }
            write_u64(pool.at() + POOL_QUEUES, pool.queues.at() as u64);
            pool.set_top(top);
            pool
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }

        fn queue(&self, priority: usize) -> usize {
            self.queues.at() + priority * QUEUE_STRIDE
        }

        pub(crate) fn set_top(&self, top: i32) {
            write_u32(self.at() + POOL_TOP_PRIORITY, top as u32);
        }

        pub(crate) fn clear_queues(&self) {
            write_u64(self.at() + POOL_QUEUES, 0);
        }

        pub(crate) fn link_to(&self, other: Option<&Pool>) {
            write_u64(self.at() + POOL_LINKED, other.map_or(0, |p| p.at() as u64));
        }

        pub(crate) fn reserve(&self, priority: usize) -> u32 {
            let queue = self.queue(priority);
            let pos = read_u32(queue);
            assert_eq!(read_u32(seq_at(queue, pos)), pos);
            write_u32(queue, pos.wrapping_add(1));
            pos
        }

        pub(crate) fn publish(&self, priority: usize, pos: u32, job: u64) {
            let queue = self.queue(priority);
            write_u64(item_at(queue, pos), job);
            write_u32(seq_at(queue, pos), pos.wrapping_add(1));
        }

        pub(crate) fn push(&self, priority: usize, job: u64) {
            let pos = self.reserve(priority);
            self.publish(priority, pos, job);
        }

        pub(crate) fn pop(&self, priority: usize) -> Option<u64> {
            let queue = self.queue(priority);
            let pos = read_u32(queue + QUEUE_DEQUEUE);
            if read_u32(seq_at(queue, pos)) != pos.wrapping_add(1) {
                return None;
            }
            write_u32(queue + QUEUE_DEQUEUE, pos.wrapping_add(1));
            let job = unsafe { (item_at(queue, pos) as *const u64).read_volatile() };
            write_u32(seq_at(queue, pos), pos.wrapping_add(QUEUE_SLOTS));
            Some(job)
        }
    }

    pub(crate) struct Worker {
        words: Words,
    }

    impl Worker {
        pub(crate) fn of(pool: Option<&Pool>) -> Self {
            let worker = Self { words: Words::new(8) };
            write_u64(worker.at() + SLOT_POOL, pool.map_or(0, |p| p.at() as u64));
            worker
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn linked_pair(top: i32) -> (sysdep_fake::Pool, sysdep_fake::Pool, sysdep_fake::Worker) {
        let local = sysdep_fake::Pool::new(top);
        let linked = sysdep_fake::Pool::new(top);
        local.link_to(Some(&linked));
        let worker = sysdep_fake::Worker::of(Some(&local));
        (local, linked, worker)
    }

    #[test]
    fn linked_recheck_sees_a_published_linked_job_at_every_priority() {
        for priority in 0..=3usize {
            let (_local, linked, worker) = linked_pair(3);
            assert!(!unsafe { linked_job_waiting(worker.at()) });
            linked.push(priority, 0x1000 + priority as u64);
            assert!(unsafe { linked_job_waiting(worker.at()) }, "priority {priority}");
            assert_eq!(linked.pop(priority), Some(0x1000 + priority as u64));
            assert!(!unsafe { linked_job_waiting(worker.at()) }, "priority {priority} after pop");
        }
    }

    #[test]
    fn linked_recheck_ignores_a_reserved_slot_the_guest_pop_cannot_take_yet() {
        let (_local, linked, worker) = linked_pair(2);
        let pos = linked.reserve(1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        assert_eq!(linked.pop(1), None);
        linked.publish(1, pos, 7);
        assert!(unsafe { linked_job_waiting(worker.at()) });
        assert_eq!(linked.pop(1), Some(7));
    }

    #[test]
    fn linked_recheck_looks_only_at_the_linked_pool_while_linked() {
        let (local, linked, worker) = linked_pair(1);
        local.push(0, 1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.push(0, 2);
        local.link_to(None);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        local.link_to(Some(&linked));
        assert!(unsafe { linked_job_waiting(worker.at()) });
        let orphan = sysdep_fake::Worker::of(None);
        assert!(!unsafe { linked_job_waiting(orphan.at()) });
    }

    #[test]
    fn linked_recheck_follows_the_queue_across_its_ring_wrap() {
        let (_local, linked, worker) = linked_pair(0);
        for job in 0..(3 * u64::from(sysdep_fake::QUEUE_SLOTS) + 5) {
            linked.push(0, job);
            assert!(unsafe { linked_job_waiting(worker.at()) }, "job {job}");
            assert_eq!(linked.pop(0), Some(job));
            assert!(!unsafe { linked_job_waiting(worker.at()) }, "job {job} after pop");
        }
    }

    #[test]
    fn linked_recheck_declines_a_pool_without_queues() {
        let (_local, linked, worker) = linked_pair(1);
        linked.push(1, 9);
        linked.set_top(0);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.set_top(-1);
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        linked.set_top(1);
        assert!(unsafe { linked_job_waiting(worker.at()) });
        linked.clear_queues();
        assert!(!unsafe { linked_job_waiting(worker.at()) });
        assert!(!unsafe { pool_has_published_job(0) });
    }

    #[test]
    fn phase_aware_spin_is_long_in_update_and_zero_in_render() {
        let budget = SpinBudget { update: UPDATE_SPIN_ITERS, fallback: SYSDEP_SPIN_ITERS };
        for render_park in [false, true] {
            assert_eq!(spin_iters(true, render_park, false, budget), UPDATE_SPIN_ITERS);
            assert_eq!(spin_iters(true, render_park, true, budget), 0);
        }
        assert_eq!(spin_iters(false, false, true, budget), SYSDEP_SPIN_ITERS);
        assert_eq!(spin_iters(false, true, true, budget), 0);
        assert_eq!(spin_iters(false, true, false, budget), SYSDEP_SPIN_ITERS);
    }

    #[test]
    fn spin_budget_scales_with_topology_and_hybrid_cores() {
        use larp_hle::cpus::Topology;

        let b = |fast, slow, smt, on_e| spin_budget_for(&Topology::of(fast, slow, smt), on_e);
        assert_eq!(b(1, 0, false, false), SpinBudget { update: 0, fallback: 0 });
        assert_eq!(b(2, 0, true, false), SpinBudget { update: 8, fallback: 4 });
        assert_eq!(b(4, 0, true, false), SpinBudget { update: 16, fallback: 8 });
        assert_eq!(b(6, 0, true, false), SpinBudget { update: 32, fallback: 8 });
        assert_eq!(b(8, 0, true, false), SpinBudget { update: 64, fallback: 16 });
        assert_eq!(b(10, 0, true, false), SpinBudget { update: 96, fallback: 16 });
        assert_eq!(b(12, 0, true, false), SpinBudget { update: 128, fallback: 16 });
        assert_eq!(b(16, 0, true, false), SpinBudget { update: 128, fallback: 16 });
        // Symmetric CPUs ignore `on_e_core`.
        assert_eq!(b(8, 0, true, true), b(8, 0, true, false));

        // Hybrid CPUs (6P+8E SMT, 8P+16E SMT, 8P+16E non-SMT).
        assert_eq!(b(6, 8, true, false), SpinBudget { update: 16, fallback: 4 });
        assert_eq!(b(6, 8, true, true), SpinBudget { update: 8, fallback: 4 });
        assert_eq!(b(8, 16, true, false), SpinBudget { update: 32, fallback: 8 });
        assert_eq!(b(8, 16, true, true), SpinBudget { update: 8, fallback: 4 });
        assert_eq!(b(8, 16, false, false), SpinBudget { update: 8, fallback: 4 });
        assert_eq!(b(8, 16, false, true), SpinBudget { update: 4, fallback: 4 });

        // Monotonicity and invariants: fallback <= update, E <= P <= symmetric.
        for fast_cores in [2, 4, 6, 8, 10, 12, 16] {
            for smt in [false, true] {
                let sym = b(fast_cores, 0, smt, false);
                let hyb_p = b(fast_cores, 8, smt, false);
                let hyb_e = b(fast_cores, 8, smt, true);
                assert!(sym.fallback <= sym.update);
                assert!(hyb_p.fallback <= hyb_p.update);
                assert!(hyb_e.fallback <= hyb_e.update);
                assert!(hyb_e.update <= hyb_p.update && hyb_p.update <= sym.update);
                assert!(hyb_e.fallback <= hyb_p.fallback && hyb_p.fallback <= sym.fallback);
            }
        }

        // Mask helper bounds check.
        assert!(!is_cpu_in_mask(0, 0));
        assert!(is_cpu_in_mask(16, 1u64 << 16));
        assert!(!is_cpu_in_mask(15, 1u64 << 16));
        assert!(is_cpu_in_mask(63, 1u64 << 63));
        assert!(!is_cpu_in_mask(64, u64::MAX));
    }

    fn slots(awake: &[u32]) -> Vec<AtomicU32> {
        awake.iter().map(|&a| AtomicU32::new(a)).collect()
    }

    fn woken_by(awake: &[u32], ask: i32) -> (Option<u32>, Vec<usize>, Vec<u32>) {
        let s = slots(awake);
        let mut hit = Vec::new();
        let r = wake_exact(s.len(), ask, |i| &s[i], |i| hit.push(i));
        (r, hit, s.iter().map(|a| a.load(Ordering::SeqCst)).collect())
    }

    #[test]
    fn exact_wake_claims_only_ask_minus_awake_sleepers() {
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 2), (Some(0), vec![], vec![1, 0, 0, 1, 0]));
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 4), (Some(2), vec![1, 2], vec![1, 1, 1, 1, 0]));
        assert_eq!(woken_by(&[1, 0, 0, 1, 0], 99), (Some(3), vec![1, 2, 4], vec![1; 5]));
        assert_eq!(woken_by(&[0, 0, 0], 0), (Some(0), vec![], vec![0, 0, 0]));
        assert_eq!(woken_by(&[0, 0, 0], -3), (Some(0), vec![], vec![0, 0, 0]));
        assert_eq!(woken_by(&[], 5), (Some(0), vec![], vec![]));
    }

    #[test]
    fn exact_wake_with_dekker_fence_never_loses_a_wake_under_contention() {
        const WORKERS: usize = 8;
        const BATCHES: usize = 1000;
        let awake = Arc::new((0..WORKERS).map(|_| AtomicU32::new(1)).collect::<Vec<_>>());
        let pushed = Arc::new(AtomicUsize::new(0));
        let taken = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let take = |pushed: &AtomicUsize, taken: &AtomicUsize| loop {
            let t = taken.load(Ordering::SeqCst);
            if t >= pushed.load(Ordering::SeqCst) {
                return false;
            }
            if taken.compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                return true;
            }
        };
        let handles: Vec<_> = (0..WORKERS)
            .map(|i| {
                let (awake, pushed, taken, done) = (
                    Arc::clone(&awake),
                    Arc::clone(&pushed),
                    Arc::clone(&taken),
                    Arc::clone(&done),
                );
                std::thread::spawn(move || {
                    while !done.load(Ordering::SeqCst) {
                        if take(&pushed, &taken) {
                            continue;
                        }
                        awake[i].swap(0, Ordering::SeqCst);
                        if take(&pushed, &taken) {
                            awake[i].store(1, Ordering::SeqCst);
                            continue;
                        }
                        while awake[i].load(Ordering::SeqCst) == 0 && !done.load(Ordering::SeqCst) {
                            std::thread::park_timeout(Duration::from_millis(20));
                        }
                    }
                })
            })
            .collect();
        let threads: Vec<_> = handles.iter().map(|h| h.thread().clone()).collect();
        for batch in 0..BATCHES {
            let k = 1 + batch % 5;
            pushed.fetch_add(k, Ordering::SeqCst);
            let woken = wake_exact(WORKERS, k as i32, |i| &awake[i], |i| threads[i].unpark()).unwrap();
            assert!(woken as usize <= k);
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while taken.load(Ordering::SeqCst) < pushed.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        done.store(true, Ordering::SeqCst);
        for t in &threads {
            t.unpark();
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(taken.load(Ordering::SeqCst), pushed.load(Ordering::SeqCst));
    }

    #[test]
    fn chase_lev_pool_env_cap_and_topology_pin_masks() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
        };

        assert!(parse_chase_lev_pool(None));
        assert!(!parse_chase_lev_pool(Some("0")));
        assert!(!parse_chase_lev_pool(Some("off")));
        assert!(!parse_chase_lev_pool(Some("false")));
        assert!(!parse_chase_lev_pool(Some("no")));
        assert!(parse_chase_lev_pool(Some("1")));
        assert!(parse_chase_lev_pool(Some("on")));
        assert!(parse_chase_lev_pool(Some("TRUE")));
        assert!(parse_unified_work_pool(Some("1"), Some("0")));
        assert!(!parse_unified_work_pool(Some("0"), Some("1")));
        assert!(parse_unified_work_pool(None, Some("1")));
        assert!(!parse_unified_work_pool(None, Some("0")));
        assert!(parse_unified_work_pool(Some(""), Some("1")));
        assert!(!parse_unified_work_pool(Some(""), Some("0")));
        assert!(parse_unified_work_pool(None, None));

        // Tier 1 (4..=6) and Tier 2 (4..=10) worker splits on >= 8 logical CPUs.
        // 8C/16T gets (4, 6) so BG doesn't starve at 4 while staying <= 10/16 LPs.
        assert_eq!(unified_tier_split(8), (4, 4));
        assert_eq!(unified_tier_split(12), (4, 4));
        assert_eq!(unified_tier_split(16), (4, 6));
        assert_eq!(unified_tier_split(24), (6, 9));
        assert_eq!(unified_tier_split(32), (6, 10));
        assert_eq!(unified_tier_split(36), (6, 10));
        assert_eq!(unified_tier_split(2), (1, 1));
        assert_eq!(unified_subsystem_drainer_cap(1), 1);
        assert_eq!(unified_subsystem_drainer_cap(2), 1);
        assert_eq!(unified_subsystem_drainer_cap(4), 2);
        assert_eq!(unified_subsystem_drainer_cap(6), 3);
        assert_eq!(unified_subsystem_drainer_cap(9), 4);
        assert_eq!(unified_subsystem_drainer_cap(10), 5);

        // Thread priority separation: Frame ABOVE_NORMAL > NORMAL > Background BELOW_NORMAL.
        let fg_prio = tier_thread_priority(false);
        let bg_prio = tier_thread_priority(true);
        assert_eq!(fg_prio, THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(bg_prio, THREAD_PRIORITY_BELOW_NORMAL);
        assert!(fg_prio > THREAD_PRIORITY_NORMAL && THREAD_PRIORITY_NORMAL > bg_prio);

        // Thread caps: <= 24 on <= 8C, <= 36 on > 8C, strictly respects usable_logical.
        assert_eq!(unified_worker_cap(1, 1), 2);
        assert_eq!(unified_worker_cap(16, 8), 16);
        assert_eq!(unified_worker_cap(32, 8), 24);
        assert_eq!(unified_worker_cap(32, 16), 32);
        assert_eq!(unified_worker_cap(64, 16), 36);
        assert_eq!(unified_worker_cap(128, 32), 36);

        // Homogeneous single-CCD 8C/16T (7700X): BOTH tiers receive the FULL 16-LP domain.
        assert_eq!(worker_domain_mask_tier(0xFFFF, 0xFFFF, 0, 0xFFFF, false), 0xFFFF);
        assert_eq!(worker_domain_mask_tier(0xFFFF, 0xFFFF, 0, 0xFFFF, true), 0xFFFF);
        assert_eq!(worker_pin_mask(0, 0xFFFF, 0xFFFF, 0xFFFF), Some(0xFFFF));

        // Dual-CCD Zen 5 X3D: Frame gets ALL 16 CCD0 LPs; Background gets ALL 16 CCD1 LPs.
        let ccd0 = 0x0000_FFFFu64;
        let ccd1 = 0xFFFF_0000u64;
        let all_p = 0xFFFF_FFFFu64;
        assert_eq!(worker_domain_mask_tier(all_p, all_p, 0, ccd0, false), ccd0);
        assert_eq!(worker_domain_mask_tier(all_p, all_p, 0, ccd0, true), ccd1);
        assert!(worker_pin_mask(0, 0xFFFF_FFFF, all_p, ccd0).unwrap().count_ones() > 1);
        assert!(worker_pin_mask_tier(0, 0xFFFF_FFFF, all_p, ccd0, true).unwrap().count_ones() > 1);
        assert_eq!(worker_pin_mask(0, 0xFFFF_FFFF, all_p, ccd0), Some(ccd0 as usize));
        assert_eq!(worker_pin_mask(16, 0xFFFF_FFFF, all_p, ccd0), Some(ccd0 as usize));
        assert_eq!(
            worker_pin_mask_tier(0, 0xFFFF_FFFF, all_p, ccd0, true),
            Some(ccd1 as usize)
        );

        // Hybrid Intel CPU (4P bits 0..4, 4E bits 4..8): Frame gets ALL P-core LPs, Background ALL E-core LPs.
        let usable = (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6);
        let p_mask = 0b0000_1111u64;
        let e_mask = 0b1111_0000u64;
        assert_eq!(
            worker_domain_mask_tier(usable as u64, p_mask, e_mask, p_mask, false),
            (1 << 1) | (1 << 2)
        );
        assert_eq!(
            worker_domain_mask_tier(usable as u64, p_mask, e_mask, p_mask, true),
            (1 << 5) | (1 << 6)
        );
        assert_eq!(worker_pin_mask(0, usable, p_mask, p_mask), Some((1 << 1) | (1 << 2)));
        assert_eq!(
            worker_pin_mask_tier(0, usable, p_mask, p_mask, true),
            Some((1 << 5) | (1 << 6))
        );
        assert_eq!(worker_pin_mask(0, 0, 0, 0), None);

        // CPU-set ID selection preserves multi-LP domain entries and filters group != 0 / index >= 64.
        let entries = [
            CpuSetEntry { id: 256, group: 0, logical_index: 1 },
            CpuSetEntry { id: 257, group: 0, logical_index: 2 },
            CpuSetEntry { id: 258, group: 0, logical_index: 5 },
            CpuSetEntry { id: 999, group: 1, logical_index: 1 },
            CpuSetEntry { id: 1000, group: 0, logical_index: 64 },
        ];
        assert_eq!(select_cpu_set_ids(&entries, (1 << 1) | (1 << 2)), vec![256, 257]);
        assert_eq!(select_cpu_set_ids(&entries, 1 << 5), vec![258]);
        assert!(select_cpu_set_ids(&entries, 0).is_empty());
    }
}
