//! The processors this process may run on, and how many threads each of
//! the layer's pools gets from them (`LARP_THREADS_AUTO`, default ON).
//!
//! `std::thread::available_parallelism` counts every processor of the PC on
//! Windows, also where the process was started on fewer (a launcher's or a
//! job's affinity, `start /affinity`): pools sized by it put more threads
//! than processors on that share of the PC. [`usable`] counts the process's
//! own processors; [`Topology::detect`] reads its cores (SMT, a hybrid's P-
//! and E-cores) within them.

use std::sync::OnceLock;

/// Maximum `Pool::Recording` worker count (`GH #3`): retail `1.0.2.1` has a
/// 12-bit context-slot mask (`rvadb::gpu::SUBRENDER_CTX_SLOT_MASK_RVA`, RVA `0x075E_7EB8 = 0x0FFF`, `0..=11`, `title+0x247116e`),
/// so `10` recording workers + `1` render thread = `11 <= 12` (1 spare slot).
pub const MAX_RECORDING_THREADS: usize = 10;
static LIFTED_MAX_RECORDING_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Raises the effective `Pool::Recording` ceiling after `poolfix::pre_subrender_recorder_lift`
/// has relocated the 8 static 12-slot BSS arrays and patched `rvadb::gpu::SUBRENDER_CTX_SLOT_INIT_RVA` (RVA `0x0247_116E`, `V7-E6b`).
pub fn set_max_recording_threads(cap: usize) {
    let clamped = cap.clamp(MAX_RECORDING_THREADS, 15);
    LIFTED_MAX_RECORDING_THREADS.store(clamped, std::sync::atomic::Ordering::Release);
}

/// Active `Pool::Recording` ceiling (`10` by default; `11..=15` after verified lift).
pub fn max_recording_threads() -> usize {
    LIFTED_MAX_RECORDING_THREADS
        .load(std::sync::atomic::Ordering::Acquire)
        .max(MAX_RECORDING_THREADS)
}

/// Queries mimalloc's lock-free segment map (`mi_is_in_heap_region`) when the
/// `mimalloc` feature is enabled (`W12A-7`), keeping `libmimalloc-sys` anchored
/// in the link graph even when tests do not install `MiMalloc` as `#[global_allocator]`.
#[cfg(feature = "mimalloc")]
pub fn mimalloc_in_heap(p: *const std::ffi::c_void) -> bool {
    let _anchor: unsafe fn(&mimalloc::MiMalloc, *mut u8, std::alloc::Layout) =
        <mimalloc::MiMalloc as std::alloc::GlobalAlloc>::dealloc;
    std::hint::black_box(_anchor);
    unsafe extern "C" {
        fn mi_is_in_heap_region(p: *const std::ffi::c_void) -> bool;
    }
    // SAFETY: `mi_is_in_heap_region` inspects mimalloc's lock-free segment map
    // without dereferencing `p`.
    unsafe { mi_is_in_heap_region(p) }
}

/// Minimum logical P-core threads in a single LLC/CCD before preferring that
/// single domain (or restricting a hybrid thread's selected CPU sets to P-cores).
const MIN_PRIMARY_CCD_THREADS: u32 = 8;

/// The logical processors in the process's affinity mask, at least 1; the
/// PC's count where the system does not say. Asked once.
pub fn usable() -> usize {
    process_mask().1
}

/// The process's affinity mask (0: not told) and its processor count.
fn process_mask() -> (usize, usize) {
    static MASK: OnceLock<(usize, usize)> = OnceLock::new();
    *MASK.get_or_init(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let (mut process, mut system) = (0usize, 0usize);
        // SAFETY: out pointers to locals; the pseudo handle needs no closing.
        let told = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0;
        let usable = in_mask(told.then_some(process), all);
        if usable < all {
            tracing::info!("processors: process started on {usable} of {all} logical CPUs; sizing pools by affinity mask");
        }
        (if told { process } else { 0 }, usable)
    })
}

fn in_mask(mask: Option<usize>, all: usize) -> usize {
    match mask {
        Some(mask) if mask != 0 => (mask.count_ones() as usize).min(all).max(1),
        _ => all.max(1),
    }
}

/// Normalized logical processor entry from `GetSystemCpuSetInformation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuSet {
    pub id: u32,
    pub group: u16,
    pub logical_index: u8,
    pub core_index: u8,
    pub llc_index: u8,
    pub efficiency_class: u8,
}

/// One Last-Level Cache (LLC / CCD) domain containing P-core processors inside
/// the active process affinity mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlcGroup {
    pub llc_index: u8,
    pub fast_mask: u64,
    pub all_mask: u64,
    pub cache_bytes: u64,
}

/// Hybrid- and CCD-aware CPU topology intersected with `GetProcessAffinityMask`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSetTopology {
    pub summary: Topology,
    pub p_core_mask: u64,
    pub e_core_mask: u64,
    pub primary_ccd_mask: u64,
    pub fast_logical: usize,
    pub llc_groups: Vec<LlcGroup>,
    pub p_core_ids: Vec<u32>,
    pub primary_ccd_ids: Vec<u32>,
}

impl CpuSetTopology {
    /// Builds a fail-closed topology from `CpuSet` records, intersected with
    /// `allowed_mask` (`0` means unrestricted), and optional `(bytes, mask)` L3
    /// cache sizes from `RelationCache` (used to prefer a larger 3D V-Cache CCD).
    ///
    /// Returns `None` if no group-0 logical processor falls inside `allowed_mask`.
    pub fn from_sets(sets: &[CpuSet], allowed_mask: u64, l3_sizes: &[(u64, u64)]) -> Option<Self> {
        let mut seen = 0u64;
        let mut filtered: Vec<CpuSet> = Vec::with_capacity(sets.len());
        for &s in sets {
            if s.group != 0 || s.logical_index >= 64 {
                continue;
            }
            let bit = 1u64 << s.logical_index;
            if (allowed_mask != 0 && (allowed_mask & bit) == 0) || (seen & bit) != 0 {
                continue;
            }
            seen |= bit;
            filtered.push(s);
        }
        if filtered.is_empty() {
            return None;
        }
        filtered.sort_unstable_by_key(|s| s.logical_index);

        let best_class = filtered.iter().map(|s| s.efficiency_class).max()?;
        let mut p_core_mask = 0u64;
        let mut e_core_mask = 0u64;
        let mut p_core_counts = [0u8; 256];
        let mut e_core_seen = [false; 256];
        let mut llc_all = [0u64; 256];
        let mut llc_fast = [0u64; 256];
        let mut p_core_ids = Vec::with_capacity(filtered.len());

        for &s in &filtered {
            let bit = 1u64 << s.logical_index;
            llc_all[usize::from(s.llc_index)] |= bit;
            if s.efficiency_class == best_class {
                p_core_mask |= bit;
                p_core_counts[usize::from(s.core_index)] =
                    p_core_counts[usize::from(s.core_index)].saturating_add(1);
                llc_fast[usize::from(s.llc_index)] |= bit;
                p_core_ids.push(s.id);
            } else {
                e_core_mask |= bit;
                e_core_seen[usize::from(s.core_index)] = true;
            }
        }

        let fast_cores = p_core_counts.iter().filter(|&&c| c > 0).count().max(1);
        let slow_cores = e_core_seen.iter().filter(|&&present| present).count();
        let smt = p_core_counts.iter().any(|&c| c > 1);
        let fast_logical = p_core_mask.count_ones() as usize;
        let logical = filtered.len();

        let mut llc_groups = Vec::new();
        for idx in 0..256usize {
            let fast_mask = llc_fast[idx];
            if fast_mask == 0 {
                continue;
            }
            let cache_bytes = l3_sizes
                .iter()
                .filter(|&&(_, mask)| (mask & fast_mask) != 0)
                .map(|&(size, _)| size)
                .max()
                .unwrap_or(0);
            llc_groups.push(LlcGroup {
                llc_index: idx as u8,
                fast_mask,
                all_mask: llc_all[idx],
                cache_bytes,
            });
        }

        let primary_ccd_mask = select_primary_ccd(&mut llc_groups, p_core_mask);
        let primary_ccd_ids = filtered
            .iter()
            .filter(|s| s.efficiency_class == best_class && (primary_ccd_mask & (1u64 << s.logical_index)) != 0)
            .map(|s| s.id)
            .collect();

        Some(Self {
            summary: Topology { fast_cores, slow_cores, logical, smt },
            p_core_mask,
            e_core_mask,
            primary_ccd_mask,
            fast_logical,
            llc_groups,
            p_core_ids,
            primary_ccd_ids,
        })
    }

    fn from_legacy_cores(cores: &[(u8, u64)], allowed: u64, l3_sizes: &[(u64, u64)]) -> Option<Self> {
        let summary = Topology::from_cores(cores, allowed)?;
        let masked: Vec<(u8, u64)> = cores
            .iter()
            .map(|&(class, mask)| (class, if allowed == 0 { mask } else { mask & allowed }))
            .filter(|&(_, m)| m != 0)
            .collect();
        let best = masked.iter().map(|&(c, _)| c).max()?;
        let p_core_mask = masked.iter().filter(|&&(c, _)| c == best).fold(0u64, |a, &(_, m)| a | m);
        let e_core_mask = masked.iter().filter(|&&(c, _)| c != best).fold(0u64, |a, &(_, m)| a | m);
        let mut llc_groups = Vec::new();
        let mut covered = 0u64;
        for &(size, mask) in l3_sizes {
            let fast_mask = mask & p_core_mask;
            if fast_mask == 0 || llc_groups.iter().any(|g: &LlcGroup| g.fast_mask == fast_mask) {
                continue;
            }
            covered |= fast_mask;
            llc_groups.push(LlcGroup {
                llc_index: llc_groups.len() as u8,
                fast_mask,
                all_mask: mask & (p_core_mask | e_core_mask),
                cache_bytes: size,
            });
        }
        let leftover = p_core_mask & !covered;
        if leftover != 0 || llc_groups.is_empty() {
            llc_groups.push(LlcGroup {
                llc_index: llc_groups.len() as u8,
                fast_mask: if leftover != 0 { leftover } else { p_core_mask },
                all_mask: if leftover != 0 { leftover } else { p_core_mask | e_core_mask },
                cache_bytes: 0,
            });
        }
        let primary_ccd_mask = select_primary_ccd(&mut llc_groups, p_core_mask);
        Some(Self {
            summary,
            p_core_mask,
            e_core_mask,
            primary_ccd_mask,
            fast_logical: (p_core_mask.count_ones() as usize).max(1),
            llc_groups,
            p_core_ids: Vec::new(),
            primary_ccd_ids: Vec::new(),
        })
    }

    pub fn is_hybrid(&self) -> bool {
        self.e_core_mask != 0
    }

    pub fn ccd_count(&self) -> usize {
        self.llc_groups.len().max(1)
    }

    pub fn threads(&self, pool: Pool) -> usize {
        match pool {
            Pool::Recording => recording_threads_for(self.fast_logical),
            _ => Budget::of(&self.summary).threads(pool),
        }
    }
}

fn select_primary_ccd(llc_groups: &mut [LlcGroup], p_core_mask: u64) -> u64 {
    llc_groups.sort_unstable_by(|a, b| {
        let a_enough = a.fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS;
        let b_enough = b.fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS;
        b_enough
            .cmp(&a_enough)
            .then_with(|| b.cache_bytes.cmp(&a.cache_bytes))
            .then_with(|| b.fast_mask.count_ones().cmp(&a.fast_mask.count_ones()))
            .then_with(|| a.fast_mask.trailing_zeros().cmp(&b.fast_mask.trailing_zeros()))
    });
    if llc_groups.len() <= 1 {
        p_core_mask
    } else if llc_groups[0].fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS {
        llc_groups[0].fast_mask
    } else {
        p_core_mask
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Topology {
    pub fast_cores: usize,
    pub slow_cores: usize,
    pub logical: usize,
    pub smt: bool,
}

impl Topology {
    pub fn of(fast: usize, slow: usize, smt: bool) -> Topology {
        let fast = fast.max(1);
        Topology {
            fast_cores: fast,
            slow_cores: slow,
            logical: fast * (1 + usize::from(smt)) + slow,
            smt,
        }
    }

    /// Logical processors belonging to the fastest core class (P-cores), at least 1.
    pub fn fast_logical(&self) -> usize {
        if self.slow_cores == 0 {
            self.logical.max(1)
        } else {
            let max_fast = self.fast_cores.max(1) * (1 + usize::from(self.smt));
            max_fast.min(self.logical.saturating_sub(self.slow_cores)).max(1)
        }
    }

    fn from_cores(cores: &[(u8, u64)], allowed: u64) -> Option<Topology> {
        let mine: Vec<(u8, u32)> = cores
            .iter()
            .map(|&(class, mask)| (class, (if allowed == 0 { mask } else { mask & allowed }).count_ones()))
            .filter(|&(_, n)| n > 0)
            .collect();
        let best = mine.iter().map(|c| c.0).max()?;
        let fast: Vec<_> = mine.iter().filter(|c| c.0 == best).collect();
        Some(Topology {
            fast_cores: fast.len(),
            slow_cores: mine.len() - fast.len(),
            logical: mine.iter().map(|c| c.1 as usize).sum(),
            smt: fast.iter().any(|c| c.1 > 1),
        })
    }

    pub fn detect() -> Topology {
        detect_cpu_set_topology().summary
    }

    pub fn describe(&self) -> String {
        let kinds = if self.slow_cores > 0 {
            format!("{}P + {}E", self.fast_cores, self.slow_cores)
        } else {
            "all alike".to_owned()
        };
        format!(
            "{} cores / {} threads ({kinds}{})",
            self.fast_cores + self.slow_cores,
            self.logical,
            if self.smt { ", SMT" } else { "" }
        )
    }
}

fn detect_cpu_set_topology() -> CpuSetTopology {
    let mask = process_mask().0 as u64;
    let caches = system_l3_caches().unwrap_or_default();
    if let Some(sets) = system_cpu_sets()
        && let Some(topo) = CpuSetTopology::from_sets(&sets, mask, &caches)
    {
        return topo;
    }
    if let Some(cores) = system_cores()
        && let Some(topo) = CpuSetTopology::from_legacy_cores(&cores, mask, &caches)
    {
        return topo;
    }
    let logical = usable();
    CpuSetTopology {
        summary: Topology {
            fast_cores: (logical / 2).max(1),
            slow_cores: 0,
            logical,
            smt: logical > 1,
        },
        p_core_mask: mask,
        e_core_mask: 0,
        primary_ccd_mask: mask,
        fast_logical: logical.max(1),
        llc_groups: Vec::new(),
        p_core_ids: Vec::new(),
        primary_ccd_ids: Vec::new(),
    }
}

fn system_topology() -> &'static CpuSetTopology {
    static TOPO: OnceLock<CpuSetTopology> = OnceLock::new();
    TOPO.get_or_init(detect_cpu_set_topology)
}

pub fn this_pc() -> &'static Topology {
    &system_topology().summary
}

/// Bitmask of highest-`EfficiencyClass` (P-core) logical processors in the
/// active process affinity mask (`0` only when the OS gave no mask).
pub fn p_core_mask() -> u64 {
    system_topology().p_core_mask
}

/// Bitmask of lower-`EfficiencyClass` (E-core) logical processors in the
/// active process affinity mask (`0` on symmetric CPUs).
pub fn e_core_mask() -> u64 {
    system_topology().e_core_mask
}

/// Preferred single LLC/CCD P-core bitmask when it holds at least 8 logical
/// P-core threads (preferring the largest L3 on asymmetric X3D CPUs); otherwise
/// equals [`p_core_mask`].
pub fn primary_ccd_mask() -> u64 {
    system_topology().primary_ccd_mask
}

/// Exact count of P-core logical processors in the active process affinity mask
/// (at least 1; equals [`usable`] on symmetric CPUs).
pub fn fast_logical() -> usize {
    system_topology().fast_logical
}

/// Number of distinct LLC/CCD domains containing P-cores (at least 1).
pub fn ccd_count() -> usize {
    system_topology().ccd_count()
}

/// True when the process affinity mask spans multiple `EfficiencyClass` tiers.
pub fn is_hybrid() -> bool {
    system_topology().is_hybrid()
}

/// Applies `SetThreadSelectedCpuSets` to the calling thread via dynamic
/// `kernel32.dll` lookup. Returns `false` if unavailable, empty, or rejected.
pub fn set_thread_selected_cpu_sets(cpu_set_ids: &[u32]) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    let Ok(count) = u32::try_from(cpu_set_ids.len()) else {
        return false;
    };
    if count == 0 {
        return false;
    }
    type SetSelectedFn = unsafe extern "system" fn(HANDLE, *const u32, u32) -> i32;
    static API: OnceLock<Option<SetSelectedFn>> = OnceLock::new();
    let Some(set_fn) = *API.get_or_init(|| {
        // SAFETY: `kernel32.dll` is permanently loaded in every Win32 process.
        unsafe {
            let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if k32.is_null() {
                return None;
            }
            GetProcAddress(k32, c"SetThreadSelectedCpuSets".as_ptr().cast()).map(|f| {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, SetSelectedFn>(f)
            })
        }
    }) else {
        return false;
    };
    // SAFETY: `GetCurrentThread()` pseudo-handle and live `cpu_set_ids` slice.
    unsafe { set_fn(GetCurrentThread(), cpu_set_ids.as_ptr(), count) != 0 }
}

/// Sets the calling thread's selected CPU sets to P-cores on hybrid CPUs with
/// at least 8 logical P-core threads (unless `LARP_CORES=free`). Strict no-op
/// returning `false` on symmetric CPUs.
pub fn pin_to_p_cores_if_hybrid() -> bool {
    let topo = system_topology();
    if !topo.is_hybrid()
        || topo.p_core_mask.count_ones() < MIN_PRIMARY_CCD_THREADS
        || topo.p_core_ids.is_empty()
        || std::env::var("LARP_CORES").is_ok_and(|v| v.trim().eq_ignore_ascii_case("free"))
    {
        return false;
    }
    set_thread_selected_cpu_sets(&topo.p_core_ids)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    Pipelines,
    Wide,
    Storage,
    Recording,
}

impl Pool {
    pub const ALL: [Pool; 4] = [Pool::Pipelines, Pool::Wide, Pool::Storage, Pool::Recording];

    fn name(self) -> &'static str {
        match self {
            Pool::Pipelines => "pipelines",
            Pool::Wide => "wide",
            Pool::Storage => "storage",
            Pool::Recording => "recording",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub pc: Topology,
    pub title_cores: usize,
    pub spare: usize,
}

fn recording_threads_for(fast_logical: usize) -> usize {
    // Wave B.1 + C.2 + V3-2.7 + GitHub #3 + V4-E3: size latency-sensitive
    // recording workers by P-core (highest `EfficiencyClass`) logical threads
    // inside the process affinity mask so hybrid E-cores never oversubscribe
    // P-core-bound recording threads, while 8C/16T keeps 8 and dual-CCD
    // 12C/24T / 16C/32T keep 10. Cap strictly at `MAX_RECORDING_THREADS = 10`:
    // retail `1.0.2.1` initializes a second 16-bit context-slot mask
    // `rvadb::gpu::SUBRENDER_CTX_SLOT_MASK_RVA` (RVA `0x075E_7EB8 = 0x0FFF`, 12 slots `0..=11`, `title+0x247116e`), so
    // `10` workers + `1` render thread = `11 <= 12` (1 spare slot).
    let max_rec = max_recording_threads();
    match fast_logical {
        0..=11 => 5,
        12..=15 => 6,
        16..=23 => 8,
        _ => max_rec,
    }
    .min(max_rec)
}

impl Budget {
    pub fn of(pc: &Topology) -> Budget {
        let fast = pc.fast_cores.max(1);
        let title_cores = (fast / 2).clamp(2, 4);
        Budget {
            pc: *pc,
            title_cores,
            spare: fast.saturating_sub(1 + title_cores).max(1),
        }
    }

    pub fn threads(&self, pool: Pool) -> usize {
        let logical = self.pc.logical.max(1);
        // V5-D5: On homogeneous <=16T CPUs (e.g. 8C/16T single-CCD), trim
        // redundant background pool oversubscription so the 8 recording + title
        // + submit threads suffer less context-switch contention, while hybrid
        // P+E and >16T (12C/16C) topologies keep full capacity.
        let compact_homogeneous = self.pc.slow_cores == 0 && logical <= 16;
        match pool {
            // Compile and DirectStorage pools can safely spill onto E-cores.
            Pool::Pipelines => {
                if compact_homogeneous {
                    (logical / 2).clamp(2, 8)
                } else {
                    (logical * 3 / 4).clamp(2, 24)
                }
            }
            Pool::Wide => {
                if compact_homogeneous {
                    self.spare.clamp(2, 6)
                } else {
                    (self.spare + 1).clamp(2, 6)
                }
            }
            Pool::Storage => {
                if compact_homogeneous {
                    (logical / 2).clamp(2, 6)
                } else {
                    (logical / 2).clamp(2, 8)
                }
            }
            Pool::Recording => recording_threads_for(self.pc.fast_logical()),
        }
    }
}

fn before(pool: Pool, usable: usize) -> usize {
    match pool {
        Pool::Pipelines => (usable * 3 / 4).clamp(2, 24),
        Pool::Wide => (usable / 4).clamp(2, 6),
        Pool::Storage => (usable / 2).clamp(4, 8),
        Pool::Recording => 8,
    }
}

pub fn auto() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_THREADS_AUTO").map_or(true, |v| v.trim() != "0"))
}

pub fn threads(pool: Pool) -> usize {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!("threads: {}", line()));
    if auto() {
        system_topology().threads(pool)
    } else {
        before(pool, usable())
    }
}

/// Caps DirectStorage worker threads at 4 on `2048..=8704 MiB` (2–8 GiB class,
/// including DXGI-reported `~8192`–`8704 MiB`) discrete GPUs so concurrent
/// staging does not oversubscribe tight VRAM budgets (`26-mandy`). UMA/APU
/// adapters and GPUs outside that range keep `base`.
pub fn storage_threads_for_vram(base: usize, dedicated_vram_mib: u64, is_uma: bool) -> usize {
    if !is_uma && (2048..=8704).contains(&dedicated_vram_mib) {
        base.min(4)
    } else {
        base
    }
}

fn line() -> String {
    let topo = system_topology();
    let budget = Budget::of(&topo.summary);
    let pools = Pool::ALL
        .iter()
        .map(|&p| {
            let (rule, old) = (topo.threads(p), before(p, usable()));
            if auto() || rule == old {
                format!("{} {rule}", p.name())
            } else {
                format!("{} {old} (the rule: {rule})", p.name())
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let locality = if topo.is_hybrid() || topo.ccd_count() > 1 {
        format!(
            ", {}P logical, {} CCD(s), primary_ccd={:#x}, p_mask={:#x}, e_mask={:#x}",
            topo.fast_logical,
            topo.ccd_count(),
            topo.primary_ccd_mask,
            topo.p_core_mask,
            topo.e_core_mask,
        )
    } else {
        String::new()
    };
    format!(
        "this process: {}{locality}; kept 1 core to submit, {} for the title; pools {}: {pools}",
        budget.pc.describe(),
        budget.title_cores,
        if auto() { "by the PC" } else { "as before (LARP_THREADS_AUTO=0)" }
    )
}

fn system_cpu_sets() -> Option<Vec<CpuSet>> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type GetCpuSetsFn =
        unsafe extern "system" fn(*mut SYSTEM_CPU_SET_INFORMATION, u32, *mut u32, HANDLE, u32) -> i32;
    let get_fn: GetCpuSetsFn = unsafe {
        let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
        if k32.is_null() {
            return None;
        }
        let proc = GetProcAddress(k32, c"GetSystemCpuSetInformation".as_ptr().cast())?;
        std::mem::transmute::<unsafe extern "system" fn() -> isize, GetCpuSetsFn>(proc)
    };
    let process = unsafe { GetCurrentProcess() };
    let mut len = 0u32;
    // SAFETY: null buffer queries required byte count.
    unsafe { get_fn(std::ptr::null_mut(), 0, &mut len, process, 0) };
    if len == 0 {
        return None;
    }
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    let cap = (words.len() * 8).min(u32::MAX as usize) as u32;
    // SAFETY: buffer holds `cap >= len` bytes with 8-byte alignment.
    if unsafe { get_fn(words.as_mut_ptr().cast(), cap, &mut len, process, 0) } == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    parse_cpu_sets(&bytes)
}

fn parse_cpu_sets(buf: &[u8]) -> Option<Vec<CpuSet>> {
    use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;

    const MIN_SIZE: usize = std::mem::size_of::<SYSTEM_CPU_SET_INFORMATION>();
    const CPU_SET_TYPE: i32 = 0; // `CpuSetInformation`
    let mut sets = Vec::new();
    let mut at = 0usize;
    while at + 8 <= buf.len() {
        let size = u32::from_le_bytes(buf[at..at + 4].try_into().ok()?) as usize;
        if size < MIN_SIZE || at.checked_add(size).is_none_or(|end| end > buf.len()) {
            return None;
        }
        let kind = i32::from_le_bytes(buf[at + 4..at + 8].try_into().ok()?);
        if kind == CPU_SET_TYPE {
            // SAFETY: `at + MIN_SIZE <= buf.len()`; `read_unaligned` handles arbitrary byte offsets.
            let info = unsafe { buf.as_ptr().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>().read_unaligned() };
            // SAFETY: `Type == CpuSetInformation` selects the `CpuSet` union variant.
            let cs = unsafe { info.Anonymous.CpuSet };
            sets.push(CpuSet {
                id: cs.Id,
                group: cs.Group,
                logical_index: cs.LogicalProcessorIndex,
                core_index: cs.CoreIndex,
                llc_index: cs.LastLevelCacheIndex,
                efficiency_class: cs.EfficiencyClass,
            });
        }
        at += size;
    }
    (!sets.is_empty()).then_some(sets)
}

fn system_l3_caches() -> Option<Vec<(u64, u64)>> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache,
    };

    let mut len = 0u32;
    // SAFETY: null buffer queries required byte count.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut len) };
    if len == 0 {
        return None;
    }
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: buffer holds `len` bytes with 8-byte alignment.
    if unsafe { GetLogicalProcessorInformationEx(RelationCache, words.as_mut_ptr().cast(), &mut len) } == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    parse_l3_caches(&bytes)
}

fn parse_l3_caches(buf: &[u8]) -> Option<Vec<(u64, u64)>> {
    const RELATION_CACHE: u64 = 2;
    const MIN_ENTRY: usize = 56;
    let word = |at: usize, n: usize| buf[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    let mut caches = Vec::new();
    let mut at = 0usize;
    while at + 8 <= buf.len() {
        let size = word(at + 4, 4) as usize;
        if size < 8 || at + size > buf.len() {
            return None;
        }
        if word(at, 4) == RELATION_CACHE && size >= MIN_ENTRY && buf[at + 8] == 3 && word(at + 48, 2) == 0 {
            let group_count = word(at + 38, 2);
            if group_count <= 1 {
                let cache_size = word(at + 12, 4);
                let mask = word(at + 40, 8);
                if cache_size > 0 && mask != 0 {
                    caches.push((cache_size, mask));
                }
            }
        }
        at += size;
    }
    Some(caches)
}

fn system_cores() -> Option<Vec<(u8, u64)>> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
    };
    let mut len = 0u32;
    // SAFETY: a null buffer asks for the size.
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len)
    };
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer holds `len` bytes.
    if len == 0
        || unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                words.as_mut_ptr().cast(),
                &mut len,
            )
        } == 0
    {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    parse_cores(&bytes)
}

fn parse_cores(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let word = |at: usize, n: usize| buf[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    let mut cores = Vec::new();
    let mut at = 0;
    while at + 8 <= buf.len() {
        let size = word(at + 4, 4) as usize;
        if size < 48 || at + size > buf.len() {
            return None;
        }
        if word(at, 4) == 0 {
            if word(at + 30, 2) != 1 || word(at + 40, 2) != 0 {
                return None;
            }
            cores.push((buf[at + 9], word(at + 32, 8)));
        }
        at += size;
    }
    (!cores.is_empty()).then_some(cores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_the_mask() {
        assert_eq!(in_mask(Some(0xffff), 16), 16);
        assert_eq!(in_mask(Some(0x3f), 16), 6);
        assert_eq!(in_mask(Some(0x555), 16), 6);
        assert_eq!(in_mask(None, 12), 12);
        assert_eq!(in_mask(Some(0), 12), 12);
        assert_eq!(in_mask(Some(usize::MAX), 32), 32);
        assert_eq!(in_mask(None, 0), 1);
    }

    fn sizes(pc: Topology) -> [usize; 4] {
        let b = Budget::of(&pc);
        Pool::ALL.map(|p| b.threads(p))
    }

    #[test]
    fn the_rule_on_testers_pcs() {
        let cases = [
            (Topology::of(4, 0, true), [4, 2, 4, 5]),
            (Topology::of(6, 0, false), [3, 2, 3, 5]),
            (Topology::of(6, 0, true), [6, 2, 6, 6]),
            (Topology::of(8, 0, true), [8, 3, 6, 8]),
            (Topology::of(12, 0, true), [18, 6, 8, 10]),
            (Topology::of(16, 0, true), [24, 6, 8, 10]),
            (Topology::of(6, 8, true), [15, 3, 8, 6]),
            (Topology::of(3, 0, true), [3, 2, 3, 5]),
        ];
        for (pc, want) in cases {
            assert_eq!(sizes(pc), want, "{}", pc.describe());
        }
        // GitHub #3 + V4-E3: hybrid 8P/16T + 8E/8T (24T) sizes Recording by its 16 P-core
        // logical threads (= 8 <= 10), while Pipelines (18) and Storage (8) spill onto E-cores.
        assert_eq!(sizes(Topology::of(8, 8, true)), [18, 4, 8, 8]);
        // Non-SMT Core Ultra 8P/8T + 16E/16T (24T): Recording stays 5 (no oversubscription).
        assert_eq!(sizes(Topology::of(8, 16, false)), [18, 4, 8, 5]);
        // High-core symmetric stays strictly capped at MAX_RECORDING_THREADS (10).
        assert_eq!(recording_threads_for(64), MAX_RECORDING_THREADS);
    }

    fn record(class: u8, smt: bool, mask: u64) -> Vec<u8> {
        let mut r = vec![0u8; 48];
        r[4..8].copy_from_slice(&48u32.to_le_bytes());
        r[8] = u8::from(smt);
        r[9] = class;
        r[30..32].copy_from_slice(&1u16.to_le_bytes());
        r[32..40].copy_from_slice(&mask.to_le_bytes());
        r
    }

    #[test]
    fn records_are_read_into_a_topology() {
        let mut buf = Vec::new();
        buf.extend(record(1, true, 0b11));
        buf.extend(record(1, true, 0b1100));
        for i in 0..3 {
            buf.extend(record(0, false, 1 << (4 + i)));
        }
        let cores = parse_cores(&buf).unwrap();
        let t = Topology::from_cores(&cores, 0).unwrap();
        assert_eq!(t, Topology { fast_cores: 2, slow_cores: 3, logical: 7, smt: true });
        assert_eq!(t.describe(), "5 cores / 7 threads (2P + 3E, SMT)");
        assert_eq!(
            Topology::from_cores(&cores, 0b1_0101).unwrap(),
            Topology { fast_cores: 2, slow_cores: 1, logical: 3, smt: false }
        );
        assert!(parse_cores(&buf[..40]).is_none());
        assert!(parse_cores(&[]).is_none());
    }

    #[test]
    fn storage_threads_capped_only_for_small_discrete_vram() {
        for mib in [0, 512, 2047, 8705, 12_288, 16_384, 24_576] {
            assert_eq!(storage_threads_for_vram(8, mib, false), 8, "discrete {mib} MiB");
        }
        for mib in [2048, 3072, 4096, 6144, 8192, 8704] {
            assert_eq!(storage_threads_for_vram(8, mib, false), 4, "discrete {mib} MiB");
            assert_eq!(storage_threads_for_vram(4, mib, false), 4, "discrete {mib} MiB base 4");
            assert_eq!(storage_threads_for_vram(3, mib, false), 3, "discrete {mib} MiB base 3");
            assert_eq!(storage_threads_for_vram(0, mib, false), 0, "discrete {mib} MiB base 0");
            assert_eq!(storage_threads_for_vram(8, mib, true), 8, "UMA {mib} MiB uncapped");
        }
    }

    fn make_cpu_set(id: u32, logical: u8, core: u8, llc: u8, class: u8) -> CpuSet {
        CpuSet {
            id,
            group: 0,
            logical_index: logical,
            core_index: core,
            llc_index: llc,
            efficiency_class: class,
        }
    }

    fn cpu_set_record_bytes(s: CpuSet) -> [u8; 32] {
        let mut r = [0u8; 32];
        r[0..4].copy_from_slice(&32u32.to_le_bytes());
        r[4..8].copy_from_slice(&0i32.to_le_bytes());
        r[8..12].copy_from_slice(&s.id.to_le_bytes());
        r[12..14].copy_from_slice(&s.group.to_le_bytes());
        r[14] = s.logical_index;
        r[15] = s.core_index;
        r[16] = s.llc_index;
        r[18] = s.efficiency_class;
        r
    }

    #[test]
    fn synthetic_cpu_sets_single_ccd_zen4_8c16t() {
        let sets: Vec<CpuSet> = (0..16u8)
            .map(|l| make_cpu_set(256 + u32::from(l), l, l / 2, 0, 0))
            .collect();
        let topo = CpuSetTopology::from_sets(&sets, 0xFFFF, &[(32 << 20, 0xFFFF)]).unwrap();
        assert_eq!(topo.summary, Topology::of(8, 0, true));
        assert!(!topo.is_hybrid());
        assert_eq!(topo.ccd_count(), 1);
        assert_eq!(topo.p_core_mask, 0xFFFF);
        assert_eq!(topo.e_core_mask, 0);
        assert_eq!(topo.primary_ccd_mask, 0xFFFF);
        assert_eq!(topo.fast_logical, 16);
        assert_eq!(Pool::ALL.map(|p| topo.threads(p)), [8, 3, 6, 8]);
    }

    #[test]
    fn synthetic_cpu_sets_dual_ccd_zen5_16c32t_and_x3d() {
        let sets: Vec<CpuSet> = (0..32u8)
            .map(|l| make_cpu_set(256 + u32::from(l), l, l / 2, l / 16, 0))
            .collect();
        // Symmetric 32 MiB + 32 MiB dual-CCD prefers lowest-numbered CCD0.
        let sym = CpuSetTopology::from_sets(
            &sets,
            0xFFFF_FFFF,
            &[(32 << 20, 0x0000_FFFF), (32 << 20, 0xFFFF_0000)],
        )
        .unwrap();
        assert_eq!(sym.summary, Topology::of(16, 0, true));
        assert!(!sym.is_hybrid());
        assert_eq!(sym.ccd_count(), 2);
        assert_eq!(sym.p_core_mask, 0xFFFF_FFFF);
        assert_eq!(sym.primary_ccd_mask, 0x0000_FFFF);
        assert_eq!(sym.primary_ccd_ids.len(), 16);
        assert_eq!(sym.threads(Pool::Recording), 10);

        // Asymmetric X3D with 96 MiB V-Cache on CCD1 prefers CCD1.
        let x3d = CpuSetTopology::from_sets(
            &sets,
            0xFFFF_FFFF,
            &[(32 << 20, 0x0000_FFFF), (96 << 20, 0xFFFF_0000)],
        )
        .unwrap();
        assert_eq!(x3d.primary_ccd_mask, 0xFFFF_0000);

        // Affinity restricting CCD0 to 4T while CCD1 has 16T prefers CCD1.
        let skewed = CpuSetTopology::from_sets(&sets, 0xFFFF_000F, &[]).unwrap();
        assert_eq!(skewed.primary_ccd_mask, 0xFFFF_0000);
        assert_eq!(skewed.fast_logical, 20);
        assert_eq!(skewed.threads(Pool::Recording), 8);

        // Tiny split affinity (4T CCD0 + 4T CCD1, neither >= 8T) unions both CCDs.
        let tiny = CpuSetTopology::from_sets(&sets, 0x000F_000F, &[]).unwrap();
        assert_eq!(tiny.primary_ccd_mask, 0x000F_000F);
        assert_eq!(tiny.threads(Pool::Recording), 5);
    }

    #[test]
    fn synthetic_cpu_sets_intel_hybrid_8p16t_8e8t() {
        let mut sets = Vec::new();
        for l in 0..16u8 {
            sets.push(make_cpu_set(256 + u32::from(l), l, l / 2, 0, 1));
        }
        for e in 0..8u8 {
            let l = 16 + e;
            sets.push(make_cpu_set(256 + u32::from(l), l, 8 + e, 0, 0));
        }
        let topo = CpuSetTopology::from_sets(&sets, 0x00FF_FFFF, &[(30 << 20, 0x00FF_FFFF)]).unwrap();
        assert_eq!(topo.summary, Topology::of(8, 8, true));
        assert!(topo.is_hybrid());
        assert_eq!(topo.ccd_count(), 1);
        assert_eq!(topo.p_core_mask, 0x0000_FFFF);
        assert_eq!(topo.e_core_mask, 0x00FF_0000);
        assert_eq!(topo.primary_ccd_mask, 0x0000_FFFF);
        assert_eq!(topo.p_core_ids.len(), 16);
        assert_eq!(topo.fast_logical, 16);
        assert_eq!(Pool::ALL.map(|p| topo.threads(p)), [18, 4, 8, 8]);

        // Restricting process affinity strictly to E-cores fails gracefully (all alike).
        let e_only = CpuSetTopology::from_sets(&sets, 0x00FF_0000, &[]).unwrap();
        assert!(!e_only.is_hybrid());
        assert_eq!(e_only.p_core_mask, 0x00FF_0000);
        assert_eq!(e_only.e_core_mask, 0);
        assert_eq!(e_only.fast_logical, 8);
        assert_eq!(e_only.threads(Pool::Recording), 5);

        // Round-trip binary `SYSTEM_CPU_SET_INFORMATION` parsing.
        let mut raw = Vec::new();
        for &s in &sets {
            raw.extend_from_slice(&cpu_set_record_bytes(s));
        }
        assert_eq!(parse_cpu_sets(&raw).unwrap(), sets);
        assert!(parse_cpu_sets(&raw[..16]).is_none());
        assert!(parse_cpu_sets(&[]).is_none());
    }

    #[test]
    fn synthetic_cpu_sets_restricted_6c12t_affinity() {
        let sets: Vec<CpuSet> = (0..16u8)
            .map(|l| make_cpu_set(256 + u32::from(l), l, l / 2, 0, 0))
            .collect();
        let topo = CpuSetTopology::from_sets(&sets, 0x0FFF, &[(32 << 20, 0xFFFF)]).unwrap();
        assert_eq!(topo.summary, Topology::of(6, 0, true));
        assert_eq!(topo.p_core_mask, 0x0FFF);
        assert_eq!(topo.e_core_mask, 0);
        assert_eq!(topo.primary_ccd_mask, 0x0FFF);
        assert_eq!(topo.fast_logical, 12);
        assert_eq!(Pool::ALL.map(|p| topo.threads(p)), [6, 2, 6, 6]);

        // Empty intersection or non-group-0-only fails closed to `None`.
        let g1 = [CpuSet { id: 1, group: 1, logical_index: 0, core_index: 0, llc_index: 0, efficiency_class: 0 }];
        assert!(CpuSetTopology::from_sets(&g1, 0xFFFF, &[]).is_none());
        assert!(CpuSetTopology::from_sets(&sets, 0xFFFF_0000, &[]).is_none());
    }

    #[test]
    fn this_process() {
        let n = usable();
        assert!(n >= 1 && n <= std::thread::available_parallelism().map_or(usize::MAX, |n| n.get()));
        let pc = Topology::detect();
        assert!(pc.fast_cores >= 1 && pc.logical >= pc.fast_cores + pc.slow_cores && pc.logical <= n);
        assert!(fast_logical() >= 1 && fast_logical() <= n);
        assert!(ccd_count() >= 1);
        assert_eq!(p_core_mask() & e_core_mask(), 0);
        if p_core_mask() != 0 {
            assert_eq!(primary_ccd_mask() & !p_core_mask(), 0);
            assert_ne!(primary_ccd_mask(), 0);
        }
        assert!(!set_thread_selected_cpu_sets(&[]));
    }
}
