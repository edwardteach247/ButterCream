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

/// The process's affinity mask (`0`: unrestricted across multiple groups or
/// not told) and its logical processor count.
fn process_mask() -> (usize, usize) {
    static MASK: OnceLock<(usize, usize)> = OnceLock::new();
    *MASK.get_or_init(|| {
        use windows_sys::Win32::System::Threading::{
            GetActiveProcessorGroupCount, GetCurrentProcess, GetProcessAffinityMask,
            GetProcessDefaultCpuSets,
        };
        let all = std::thread::available_parallelism().map_or(4, |n| n.get());
        let (mut process, mut system, mut default_sets) = (0usize, 0usize, 0u32);
        // SAFETY: out pointers to locals; the pseudo handle needs no closing and
        // the zero-capacity default CPU-set query reads no IDs.
        let (active_groups, told, default_ok) = unsafe {
            let handle = GetCurrentProcess();
            let groups = GetActiveProcessorGroupCount();
            let told = GetProcessAffinityMask(handle, &mut process, &mut system) != 0;
            let default_ok =
                GetProcessDefaultCpuSets(handle, std::ptr::null_mut(), 0, &mut default_sets) != 0;
            (groups, told, default_ok)
        };
        let default_count = if default_ok { default_sets as usize } else { 0 };
        let (effective_mask, usable) = in_mask_for_groups(
            told.then_some((process, system)),
            active_groups,
            default_count,
            all,
        );
        if usable < all {
            tracing::info!("processors: process started on {usable} of {all} logical CPUs; sizing pools by affinity mask");
        } else if active_groups > 1 {
            tracing::info!("processors: multi-group process spans {all} logical CPUs across {active_groups} processor groups");
        }
        (effective_mask, usable)
    })
}

fn in_mask(mask: Option<usize>, all: usize) -> usize {
    match mask {
        Some(mask) if mask != 0 => (mask.count_ones() as usize).min(all).max(1),
        _ => all.max(1),
    }
}

/// Computes `(group0_mask_or_zero, usable_count)` while remaining 100%
/// identical to [`in_mask`] when `active_groups <= 1`. On `>= 2` groups
/// (e.g. `96T`/`128T` Threadripper/EPYC), an unrestricted process returns
/// `(0, all)` instead of falsely clipping to group 0's `48`/`64` bits.
fn in_mask_for_groups(
    mask: Option<(usize, usize)>,
    active_groups: u16,
    default_cpu_set_count: usize,
    all: usize,
) -> (usize, usize) {
    if active_groups <= 1 {
        let process = mask.map(|(p, _)| p);
        return (process.unwrap_or(0), in_mask(process, all));
    }
    if default_cpu_set_count > 0 {
        return (0, default_cpu_set_count.min(all).max(1));
    }
    match mask {
        Some((process, system)) if process != 0 && process != system => {
            (process, (process.count_ones() as usize).min(all).max(1))
        }
        _ => (0, all.max(1)),
    }
}

/// One Windows processor-group bitmask (`GROUP_AFFINITY` subset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupMask {
    pub group: u16,
    pub mask: u64,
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
/// the active group-0 process affinity mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlcGroup {
    pub llc_index: u8,
    pub fast_mask: u64,
    pub all_mask: u64,
    pub cache_bytes: u64,
}

/// One Last-Level Cache (LLC / CCD) domain containing P-core processors inside
/// the active process affinity mask across any processor group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlcDomain {
    pub group: u16,
    pub llc_index: u8,
    pub fast_mask: u64,
    pub all_mask: u64,
    pub cache_bytes: u64,
    pub fast_ids: Vec<u32>,
    pub all_ids: Vec<u32>,
    /// First logical processor `CpuSet` ID per physical P-core in this domain.
    pub p_core_first_ids: Vec<u32>,
}

/// Hybrid- and CCD-aware CPU topology intersected with `GetProcessAffinityMask`
/// (or multi-group CPU sets when the process spans `>= 2` processor groups).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSetTopology {
    pub summary: Topology,
    pub p_core_mask: u64,
    pub e_core_mask: u64,
    pub primary_ccd_mask: u64,
    pub fast_logical: usize,
    pub group_count: usize,
    pub llc_groups: Vec<LlcGroup>,
    pub llc_domains: Vec<LlcDomain>,
    pub p_core_ids: Vec<u32>,
    pub primary_ccd_ids: Vec<u32>,
    pub all_sets: Vec<CpuSet>,
}

impl CpuSetTopology {
    /// Builds a topology from `CpuSet` records intersected with a group-0
    /// `allowed_mask` (`0` means unrestricted across ALL processor groups) and
    /// optional group-0 `(bytes, mask)` L3 cache sizes from `RelationCache`.
    ///
    /// Returns `None` if no logical processor falls inside the restriction.
    pub fn from_sets(sets: &[CpuSet], allowed_mask: u64, l3_sizes: &[(u64, u64)]) -> Option<Self> {
        let allowed_groups = if allowed_mask == 0 {
            Vec::new()
        } else {
            vec![GroupMask { group: 0, mask: allowed_mask }]
        };
        let grouped_l3: Vec<(u64, GroupMask)> = l3_sizes
            .iter()
            .map(|&(bytes, mask)| (bytes, GroupMask { group: 0, mask }))
            .collect();
        Self::from_sets_multi_group(sets, &allowed_groups, &grouped_l3)
    }

    /// Builds a multi-processor-group topology from `CpuSet` records,
    /// intersected with `allowed_groups` (empty means unrestricted across all
    /// groups), and optional `(bytes, GroupMask)` L3 cache descriptors from
    /// `RelationCache`.
    pub fn from_sets_multi_group(
        sets: &[CpuSet],
        allowed_groups: &[GroupMask],
        l3_sizes: &[(u64, GroupMask)],
    ) -> Option<Self> {
        use std::collections::{BTreeMap, BTreeSet};

        let mut allowed_by_group: BTreeMap<u16, u64> = BTreeMap::new();
        for &gm in allowed_groups {
            if gm.mask != 0 {
                *allowed_by_group.entry(gm.group).or_insert(0) |= gm.mask;
            }
        }
        let restricted = !allowed_groups.is_empty();

        let mut seen: BTreeMap<u16, u64> = BTreeMap::new();
        let mut filtered: Vec<CpuSet> = Vec::with_capacity(sets.len());
        for &s in sets {
            if s.logical_index >= 64 {
                continue;
            }
            let bit = 1u64 << s.logical_index;
            if restricted && (allowed_by_group.get(&s.group).copied().unwrap_or(0) & bit) == 0 {
                continue;
            }
            let seen_bits = seen.entry(s.group).or_insert(0);
            if (*seen_bits & bit) != 0 {
                continue;
            }
            *seen_bits |= bit;
            filtered.push(s);
        }
        if filtered.is_empty() {
            return None;
        }
        filtered.sort_unstable_by_key(|s| (s.group, s.logical_index));

        let best_class = filtered.iter().map(|s| s.efficiency_class).max()?;
        let mut p_core_mask = 0u64;
        let mut e_core_mask = 0u64;
        let mut p_core_counts: BTreeMap<(u16, u8), u8> = BTreeMap::new();
        let mut e_core_seen: BTreeSet<(u16, u8)> = BTreeSet::new();
        let mut llc_all: BTreeMap<(u16, u8), (u64, Vec<u32>)> = BTreeMap::new();
        let mut llc_fast: BTreeMap<(u16, u8), (u64, Vec<u32>, BTreeMap<u8, u32>)> = BTreeMap::new();
        let mut active_groups: BTreeSet<u16> = BTreeSet::new();
        let mut p_core_ids = Vec::with_capacity(filtered.len());
        let mut fast_logical = 0usize;

        for &s in &filtered {
            active_groups.insert(s.group);
            let bit = 1u64 << s.logical_index;
            let all_entry = llc_all.entry((s.group, s.llc_index)).or_insert_with(|| (0, Vec::new()));
            all_entry.0 |= bit;
            all_entry.1.push(s.id);
            if s.efficiency_class == best_class {
                fast_logical += 1;
                if s.group == 0 {
                    p_core_mask |= bit;
                }
                let cnt = p_core_counts.entry((s.group, s.core_index)).or_insert(0);
                *cnt = cnt.saturating_add(1);
                let fast_entry = llc_fast
                    .entry((s.group, s.llc_index))
                    .or_insert_with(|| (0, Vec::new(), BTreeMap::new()));
                fast_entry.0 |= bit;
                fast_entry.1.push(s.id);
                fast_entry.2.entry(s.core_index).or_insert(s.id);
                p_core_ids.push(s.id);
            } else {
                if s.group == 0 {
                    e_core_mask |= bit;
                }
                e_core_seen.insert((s.group, s.core_index));
            }
        }

        let fast_cores = p_core_counts.len().max(1);
        let slow_cores = e_core_seen.len();
        let smt = p_core_counts.values().any(|&c| c > 1);
        let logical = filtered.len();
        let group_count = active_groups.len().max(1);

        let mut llc_domains = Vec::with_capacity(llc_fast.len());
        for ((group, llc_index), (fast_mask, fast_ids, core_first)) in llc_fast {
            let (all_mask, all_ids) = llc_all.remove(&(group, llc_index)).unwrap_or((fast_mask, fast_ids.clone()));
            let cache_bytes = l3_sizes
                .iter()
                .filter(|&&(size, gm)| size > 0 && gm.group == group && (gm.mask & fast_mask) != 0)
                .map(|&(size, _)| size)
                .max()
                .unwrap_or(0);
            let p_core_first_ids = core_first.into_values().collect();
            llc_domains.push(LlcDomain {
                group,
                llc_index,
                fast_mask,
                all_mask,
                cache_bytes,
                fast_ids,
                all_ids,
                p_core_first_ids,
            });
        }

        let (primary_ccd_mask, primary_ccd_ids) =
            select_primary_domain(&mut llc_domains, p_core_mask, &p_core_ids);
        let llc_groups: Vec<LlcGroup> = llc_domains
            .iter()
            .filter(|d| d.group == 0)
            .map(|d| LlcGroup {
                llc_index: d.llc_index,
                fast_mask: d.fast_mask,
                all_mask: d.all_mask,
                cache_bytes: d.cache_bytes,
            })
            .collect();

        Some(Self {
            summary: Topology { fast_cores, slow_cores, logical, smt },
            p_core_mask,
            e_core_mask,
            primary_ccd_mask,
            fast_logical,
            group_count,
            llc_groups,
            llc_domains,
            p_core_ids,
            primary_ccd_ids,
            all_sets: filtered,
        })
    }

    fn from_legacy_cores_grouped(
        cores: &[(u8, GroupMask)],
        allowed_groups: &[GroupMask],
        l3_sizes: &[(u64, GroupMask)],
    ) -> Option<Self> {
        use std::collections::{BTreeMap, BTreeSet};

        let mut allowed_by_group: BTreeMap<u16, u64> = BTreeMap::new();
        for &gm in allowed_groups {
            if gm.mask != 0 {
                *allowed_by_group.entry(gm.group).or_insert(0) |= gm.mask;
            }
        }
        let restricted = !allowed_groups.is_empty();
        let masked: Vec<(u8, GroupMask)> = cores
            .iter()
            .filter_map(|&(class, gm)| {
                let m = if restricted {
                    gm.mask & allowed_by_group.get(&gm.group).copied().unwrap_or(0)
                } else {
                    gm.mask
                };
                (m != 0).then_some((class, GroupMask { group: gm.group, mask: m }))
            })
            .collect();
        let best = masked.iter().map(|&(c, _)| c).max()?;
        let mut active_groups: BTreeSet<u16> = BTreeSet::new();
        let mut p_core_mask = 0u64;
        let mut e_core_mask = 0u64;
        let mut fast_by_group: BTreeMap<u16, u64> = BTreeMap::new();
        let mut all_by_group: BTreeMap<u16, u64> = BTreeMap::new();
        let mut fast_cores = 0usize;
        let mut slow_cores = 0usize;
        let mut fast_logical = 0usize;
        let mut logical = 0usize;
        let mut smt = false;
        for &(class, gm) in &masked {
            active_groups.insert(gm.group);
            let count = gm.mask.count_ones() as usize;
            logical += count;
            *all_by_group.entry(gm.group).or_insert(0) |= gm.mask;
            if class == best {
                fast_cores += 1;
                fast_logical += count;
                smt |= count > 1;
                *fast_by_group.entry(gm.group).or_insert(0) |= gm.mask;
                if gm.group == 0 {
                    p_core_mask |= gm.mask;
                }
            } else {
                slow_cores += 1;
                if gm.group == 0 {
                    e_core_mask |= gm.mask;
                }
            }
        }
        let mut llc_domains: Vec<LlcDomain> = Vec::new();
        let mut covered: BTreeMap<u16, u64> = BTreeMap::new();
        for &(size, gm) in l3_sizes {
            let fast_m = gm.mask & fast_by_group.get(&gm.group).copied().unwrap_or(0);
            if fast_m == 0
                || llc_domains
                    .iter()
                    .any(|d| d.group == gm.group && d.fast_mask == fast_m)
            {
                continue;
            }
            *covered.entry(gm.group).or_insert(0) |= fast_m;
            llc_domains.push(LlcDomain {
                group: gm.group,
                llc_index: (llc_domains.len() & 0xFF) as u8,
                fast_mask: fast_m,
                all_mask: gm.mask & all_by_group.get(&gm.group).copied().unwrap_or(0),
                cache_bytes: size,
                fast_ids: Vec::new(),
                all_ids: Vec::new(),
                p_core_first_ids: Vec::new(),
            });
        }
        for (&group, &fast_m) in &fast_by_group {
            let leftover = fast_m & !covered.get(&group).copied().unwrap_or(0);
            if leftover != 0 || !llc_domains.iter().any(|d| d.group == group) {
                let all_m = if leftover != 0 {
                    leftover
                } else {
                    all_by_group.get(&group).copied().unwrap_or(fast_m)
                };
                llc_domains.push(LlcDomain {
                    group,
                    llc_index: (llc_domains.len() & 0xFF) as u8,
                    fast_mask: if leftover != 0 { leftover } else { fast_m },
                    all_mask: all_m,
                    cache_bytes: 0,
                    fast_ids: Vec::new(),
                    all_ids: Vec::new(),
                    p_core_first_ids: Vec::new(),
                });
            }
        }
        let (primary_ccd_mask, _) = select_primary_domain(&mut llc_domains, p_core_mask, &[]);
        let llc_groups: Vec<LlcGroup> = llc_domains
            .iter()
            .filter(|d| d.group == 0)
            .map(|d| LlcGroup {
                llc_index: d.llc_index,
                fast_mask: d.fast_mask,
                all_mask: d.all_mask,
                cache_bytes: d.cache_bytes,
            })
            .collect();
        Some(Self {
            summary: Topology {
                fast_cores: fast_cores.max(1),
                slow_cores,
                logical,
                smt,
            },
            p_core_mask,
            e_core_mask,
            primary_ccd_mask,
            fast_logical: fast_logical.max(1),
            group_count: active_groups.len().max(1),
            llc_groups,
            llc_domains,
            p_core_ids: Vec::new(),
            primary_ccd_ids: Vec::new(),
            all_sets: Vec::new(),
        })
    }

    pub fn is_hybrid(&self) -> bool {
        self.summary.slow_cores > 0 || self.e_core_mask != 0
    }

    pub fn is_multi_group(&self) -> bool {
        self.group_count > 1
    }

    pub fn ccd_count(&self) -> usize {
        self.llc_domains.len().max(self.llc_groups.len()).max(1)
    }

    /// Computes asymmetric-L3 physical-core `CpuSet` IDs for startup preload
    /// workers (larger L3 domains first, then smaller L3 domains) across any
    /// number of processor groups (`02-larpcity #6307`, `HA-PF3`).
    pub fn preload_cpu_set_ids(&self, workers: usize) -> Vec<u32> {
        if workers == 0 || self.llc_domains.len() < 2 {
            return Vec::new();
        }
        if self.llc_domains.iter().any(|d| d.cache_bytes == 0 || d.p_core_first_ids.is_empty()) {
            return Vec::new();
        }
        let max_bytes = self.llc_domains.iter().map(|d| d.cache_bytes).max().unwrap_or(0);
        let min_bytes = self.llc_domains.iter().map(|d| d.cache_bytes).min().unwrap_or(0);
        if max_bytes == 0 || max_bytes == min_bytes {
            return Vec::new();
        }
        let total: usize = self.llc_domains.iter().map(|d| d.p_core_first_ids.len()).sum();
        if workers > total {
            return Vec::new();
        }
        let mut ordered: Vec<&LlcDomain> = self.llc_domains.iter().collect();
        ordered.sort_unstable_by(|a, b| {
            b.cache_bytes
                .cmp(&a.cache_bytes)
                .then_with(|| (a.group, a.fast_mask.trailing_zeros()).cmp(&(b.group, b.fast_mask.trailing_zeros())))
        });
        let mut plan = Vec::with_capacity(workers);
        for dom in ordered {
            for &id in &dom.p_core_first_ids {
                if plan.len() == workers {
                    return plan;
                }
                plan.push(id);
            }
        }
        plan
    }

    /// Resolves `CpuSet` IDs matching any of the requested `(group, mask)` pairs.
    pub fn cpu_set_ids_for_groups(&self, groups: &[GroupMask]) -> Vec<u32> {
        let mut ids = Vec::new();
        for &s in &self.all_sets {
            if s.logical_index >= 64 {
                continue;
            }
            let bit = 1u64 << s.logical_index;
            if groups.iter().any(|gm| gm.group == s.group && (gm.mask & bit) != 0) {
                ids.push(s.id);
            }
        }
        ids
    }

    pub fn threads(&self, pool: Pool) -> usize {
        match pool {
            Pool::Recording => recording_threads_for(self.fast_logical),
            _ => Budget::of(&self.summary).threads(pool),
        }
    }
}

fn select_primary_domain(
    llc_domains: &mut [LlcDomain],
    p_core_mask: u64,
    p_core_ids: &[u32],
) -> (u64, Vec<u32>) {
    llc_domains.sort_unstable_by(|a, b| {
        let a_enough = a.fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS;
        let b_enough = b.fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS;
        b_enough
            .cmp(&a_enough)
            .then_with(|| b.cache_bytes.cmp(&a.cache_bytes))
            .then_with(|| b.fast_mask.count_ones().cmp(&a.fast_mask.count_ones()))
            .then_with(|| {
                (a.group, a.fast_mask.trailing_zeros())
                    .cmp(&(b.group, b.fast_mask.trailing_zeros()))
            })
    });
    if llc_domains.len() <= 1 {
        (p_core_mask, p_core_ids.to_vec())
    } else if llc_domains[0].fast_mask.count_ones() >= MIN_PRIMARY_CCD_THREADS {
        let mask = if llc_domains[0].group == 0 { llc_domains[0].fast_mask } else { 0 };
        (mask, llc_domains[0].fast_ids.clone())
    } else {
        (p_core_mask, p_core_ids.to_vec())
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

fn process_default_cpu_set_ids() -> Option<Vec<u32>> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessDefaultCpuSets};
    let mut count = 0u32;
    // SAFETY: current-process pseudo handle and zero-capacity query.
    let ok = unsafe { GetProcessDefaultCpuSets(GetCurrentProcess(), std::ptr::null_mut(), 0, &mut count) };
    if ok == 0 || count == 0 {
        return None;
    }
    let mut ids = vec![0u32; count as usize];
    // SAFETY: buffer has `count` elements matching the required count.
    if unsafe { GetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_mut_ptr(), count, &mut count) } == 0 {
        return None;
    }
    ids.truncate(count as usize);
    (!ids.is_empty()).then_some(ids)
}

fn detect_cpu_set_topology() -> CpuSetTopology {
    let mask = process_mask().0 as u64;
    let allowed_groups = if mask == 0 {
        Vec::new()
    } else {
        vec![GroupMask { group: 0, mask }]
    };
    let caches = system_l3_caches_grouped().unwrap_or_default();
    if let Some(mut sets) = system_cpu_sets() {
        if let Some(default_ids) = process_default_cpu_set_ids() {
            sets.retain(|s| default_ids.contains(&s.id));
        }
        if let Some(topo) = CpuSetTopology::from_sets_multi_group(&sets, &allowed_groups, &caches) {
            return topo;
        }
    }
    if let Some(cores) = system_cores_grouped()
        && let Some(topo) = CpuSetTopology::from_legacy_cores_grouped(&cores, &allowed_groups, &caches)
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
        group_count: 1,
        llc_groups: Vec::new(),
        llc_domains: Vec::new(),
        p_core_ids: Vec::new(),
        primary_ccd_ids: Vec::new(),
        all_sets: Vec::new(),
    }
}

/// Returns asymmetric-L3 physical-core `CpuSet` IDs for startup preload workers
/// across any number of processor groups (`HA-PF3`).
pub(crate) fn preload_cpu_set_ids(workers: usize) -> Vec<u32> {
    system_topology().preload_cpu_set_ids(workers)
}

/// Resolves group-agnostic `CpuSet` IDs matching `(group, mask)` pairs.
pub fn cpu_set_ids_for_groups(groups: &[(u16, u64)]) -> Vec<u32> {
    let converted: Vec<GroupMask> = groups
        .iter()
        .map(|&(group, mask)| GroupMask { group, mask })
        .collect();
    system_topology().cpu_set_ids_for_groups(&converted)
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

type SetSelectedCpuSetsFn =
    unsafe extern "system" fn(windows_sys::Win32::Foundation::HANDLE, *const u32, u32) -> i32;

fn set_selected_cpu_sets_fn() -> Option<SetSelectedCpuSetsFn> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

    static API: OnceLock<Option<SetSelectedCpuSetsFn>> = OnceLock::new();
    *API.get_or_init(|| {
        // SAFETY: `kernel32.dll` is permanently loaded in every Win32 process.
        unsafe {
            let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
            if k32.is_null() {
                return None;
            }
            GetProcAddress(k32, c"SetThreadSelectedCpuSets".as_ptr().cast()).map(|f| {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, SetSelectedCpuSetsFn>(f)
            })
        }
    })
}

/// Applies `SetThreadSelectedCpuSets` to the calling thread via dynamic
/// `kernel32.dll` lookup. Returns `false` if unavailable, empty, or rejected.
pub fn set_thread_selected_cpu_sets(cpu_set_ids: &[u32]) -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    let Ok(count) = u32::try_from(cpu_set_ids.len()) else {
        return false;
    };
    if count == 0 {
        return false;
    }
    let Some(set_fn) = set_selected_cpu_sets_fn() else {
        return false;
    };
    // SAFETY: `GetCurrentThread()` pseudo-handle and live `cpu_set_ids` slice.
    unsafe { set_fn(GetCurrentThread(), cpu_set_ids.as_ptr(), count) != 0 }
}

/// Clears selected CPU sets on the calling thread (`SetThreadSelectedCpuSets(thread, NULL, 0)`).
pub(crate) fn clear_thread_selected_cpu_sets() -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    let Some(set_fn) = set_selected_cpu_sets_fn() else {
        return false;
    };
    // SAFETY: null pointer with zero count clears selected CPU sets per Win32 docs.
    unsafe { set_fn(GetCurrentThread(), std::ptr::null(), 0) != 0 }
}

/// Reads the calling thread's currently selected CPU set IDs (empty when unrestricted).
pub(crate) fn get_thread_selected_cpu_sets() -> Option<Vec<u32>> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadSelectedCpuSets};

    let mut count = 0u32;
    // SAFETY: current-thread pseudo handle and zero-capacity count query.
    let ok = unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), std::ptr::null_mut(), 0, &mut count) };
    if ok == 0 {
        return None;
    }
    if count == 0 {
        return Some(Vec::new());
    }
    let mut ids = vec![0u32; count as usize];
    // SAFETY: buffer holds `count` elements matching the required ID count.
    if unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), ids.as_mut_ptr(), count, &mut count) } == 0 {
        return None;
    }
    ids.truncate(count as usize);
    Some(ids)
}

/// Sets the calling thread's selected CPU sets to P-cores on hybrid CPUs with
/// at least 8 logical P-core threads (unless `LARP_CORES=free`). Strict no-op
/// returning `false` on symmetric CPUs.
pub fn pin_to_p_cores_if_hybrid() -> bool {
    let topo = system_topology();
    if !topo.is_hybrid()
        || topo.fast_logical < MIN_PRIMARY_CCD_THREADS as usize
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
    let locality = if topo.is_hybrid() || topo.ccd_count() > 1 || topo.is_multi_group() {
        format!(
            ", {}P logical, {} group(s), {} CCD(s), primary_ccd={:#x}, p_mask={:#x}, e_mask={:#x}",
            topo.fast_logical,
            topo.group_count,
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

fn system_l3_caches_grouped() -> Option<Vec<(u64, GroupMask)>> {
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
    parse_l3_caches_grouped(&bytes)
}

fn parse_l3_caches_grouped(buf: &[u8]) -> Option<Vec<(u64, GroupMask)>> {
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
        if word(at, 4) == RELATION_CACHE && size >= MIN_ENTRY && buf[at + 8] == 3 {
            let group_count = (word(at + 38, 2) as usize).max(1);
            if 40 + group_count * 16 > size {
                return None;
            }
            let cache_size = word(at + 12, 4);
            if cache_size > 0 {
                for i in 0..group_count {
                    let off = at + 40 + i * 16;
                    let mask = word(off, 8);
                    let group = word(off + 8, 2) as u16;
                    if mask != 0 {
                        caches.push((cache_size, GroupMask { group, mask }));
                    }
                }
            }
        }
        at += size;
    }
    Some(caches)
}

fn system_cores_grouped() -> Option<Vec<(u8, GroupMask)>> {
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
    parse_cores_grouped(&bytes)
}

fn parse_cores_grouped(buf: &[u8]) -> Option<Vec<(u8, GroupMask)>> {
    let word = |at: usize, n: usize| buf[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    let mut cores = Vec::new();
    let mut at = 0;
    while at + 8 <= buf.len() {
        let size = word(at + 4, 4) as usize;
        if size < 48 || at + size > buf.len() {
            return None;
        }
        if word(at, 4) == 0 {
            let group_count = word(at + 30, 2) as usize;
            if group_count == 0 || 32 + group_count * 16 > size {
                return None;
            }
            let class = buf[at + 9];
            for i in 0..group_count {
                let off = at + 32 + i * 16;
                let mask = word(off, 8);
                let group = word(off + 8, 2) as u16;
                if mask != 0 {
                    cores.push((class, GroupMask { group, mask }));
                }
            }
        }
        at += size;
    }
    (!cores.is_empty()).then_some(cores)
}

#[cfg(test)]
fn parse_cores(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let grouped = parse_cores_grouped(buf)?;
    if grouped.iter().any(|&(_, gm)| gm.group != 0) {
        return None;
    }
    Some(grouped.into_iter().map(|(c, gm)| (c, gm.mask)).collect())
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

        // Empty intersection or group-0 mask against group-1-only fails closed to `None`.
        let g1 = [CpuSet { id: 1, group: 1, logical_index: 0, core_index: 0, llc_index: 0, efficiency_class: 0 }];
        assert!(CpuSetTopology::from_sets(&g1, 0xFFFF, &[]).is_none());
        assert!(CpuSetTopology::from_sets(&sets, 0xFFFF_0000, &[]).is_none());
        // Unrestricted `allowed_mask == 0` includes group-1 processors.
        let g1_open = CpuSetTopology::from_sets(&g1, 0, &[]).unwrap();
        assert_eq!(g1_open.summary.logical, 1);
        assert_eq!(g1_open.fast_logical, 1);
        assert_eq!(g1_open.group_count, 1);
        assert_eq!(g1_open.p_core_mask, 0);
        assert_eq!(g1_open.p_core_ids, [1]);
    }

    fn cache_record(level: u8, bytes: u32, groups: &[GroupMask]) -> Vec<u8> {
        let gc = groups.len().max(1);
        let size = 40 + gc * 16;
        let mut r = vec![0u8; size];
        r[0..4].copy_from_slice(&2u32.to_le_bytes()); // RelationCache
        r[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        r[8] = level;
        r[12..16].copy_from_slice(&bytes.to_le_bytes());
        r[38..40].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for (i, gm) in groups.iter().enumerate() {
            let off = 40 + i * 16;
            r[off..off + 8].copy_from_slice(&gm.mask.to_le_bytes());
            r[off + 8..off + 10].copy_from_slice(&gm.group.to_le_bytes());
        }
        r
    }

    fn core_record_group(class: u8, smt: bool, gm: GroupMask) -> Vec<u8> {
        let mut r = record(class, smt, gm.mask);
        r[40..42].copy_from_slice(&gm.group.to_le_bytes());
        r
    }

    #[test]
    fn multi_group_96t_two_groups_cpuset_and_relation_cache() {
        // Synthetic 48C/96T Threadripper: 2 processor groups x 48T (3 CCDs x 16T per group).
        let mut sets = Vec::with_capacity(96);
        let mut raw_sets = Vec::with_capacity(96 * 32);
        let mut raw_cores = Vec::new();
        let mut raw_caches = Vec::new();
        let group_mask_48 = (1u64 << 48) - 1;
        for group in 0..2u16 {
            for l in 0..48u8 {
                let s = CpuSet {
                    id: 256 + u32::from(group) * 64 + u32::from(l),
                    group,
                    logical_index: l,
                    core_index: l / 2,
                    llc_index: l / 16,
                    efficiency_class: 0,
                };
                raw_sets.extend_from_slice(&cpu_set_record_bytes(s));
                sets.push(s);
            }
            for c in 0..24u8 {
                raw_cores.extend(core_record_group(0, true, GroupMask { group, mask: 3u64 << (c * 2) }));
            }
            for ccd in 0..3u8 {
                raw_caches.extend(cache_record(
                    3,
                    32 << 20,
                    &[GroupMask { group, mask: 0xFFFFu64 << (ccd * 16) }],
                ));
            }
        }
        let parsed_sets = parse_cpu_sets(&raw_sets).unwrap();
        assert_eq!(parsed_sets.len(), 96);
        let parsed_cores = parse_cores_grouped(&raw_cores).unwrap();
        assert_eq!(parsed_cores.len(), 48);
        let parsed_l3 = parse_l3_caches_grouped(&raw_caches).unwrap();
        assert_eq!(parsed_l3.len(), 6);

        let topo = CpuSetTopology::from_sets_multi_group(&parsed_sets, &[], &parsed_l3).unwrap();
        assert_eq!(topo.summary, Topology::of(48, 0, true));
        assert_eq!(topo.fast_logical, 96);
        assert_eq!(topo.group_count, 2);
        assert_eq!(topo.ccd_count(), 6);
        assert!(topo.is_multi_group());
        assert!(!topo.is_hybrid());
        assert_eq!(topo.p_core_mask, group_mask_48);
        assert_eq!(topo.p_core_ids.len(), 96);
        assert_eq!(topo.primary_ccd_mask, 0xFFFF);
        assert_eq!(topo.primary_ccd_ids.len(), 16);
        assert_eq!(Pool::ALL.map(|p| topo.threads(p)), [24, 6, 8, 10]);
        // Equal-size L3 across all 6 CCDs returns no asymmetric preload plan.
        assert!(topo.preload_cpu_set_ids(8).is_empty());

        // `in_mask_for_groups` preserves 96T when unrestricted on 2 groups,
        // while keeping explicit restrictions and <=64T single-group bit-identical.
        assert_eq!(in_mask_for_groups(Some((group_mask_48 as usize, group_mask_48 as usize)), 2, 0, 96), (0, 96));
        assert_eq!(in_mask_for_groups(Some((0, 0)), 2, 0, 96), (0, 96));
        assert_eq!(in_mask_for_groups(Some((0x0FFF, group_mask_48 as usize)), 2, 0, 96), (0x0FFF, 12));
        assert_eq!(in_mask_for_groups(Some((0xFFFF, 0xFFFF)), 1, 0, 16), (0xFFFF, 16));
        assert_eq!(in_mask_for_groups(Some((0x0FFF, 0xFFFF)), 1, 0, 16), (0x0FFF, 12));
        assert_eq!(in_mask_for_groups(Some((0, 0)), 2, 24, 96), (0, 24));

        // Legacy `from_legacy_cores_grouped` fallback handles 96T across 2 groups too.
        let legacy = CpuSetTopology::from_legacy_cores_grouped(&parsed_cores, &[], &parsed_l3).unwrap();
        assert_eq!(legacy.summary, Topology::of(48, 0, true));
        assert_eq!(legacy.group_count, 2);
        assert_eq!(legacy.ccd_count(), 6);
        assert_eq!(legacy.fast_logical, 96);
    }

    #[test]
    fn multi_group_128t_two_groups_and_asymmetric_l3_preload() {
        // Synthetic 64C/128T EPYC/Threadripper: 2 processor groups x 64T (2 CCDs x 32T per group).
        let mut sets = Vec::with_capacity(128);
        let mut raw_caches = Vec::new();
        for group in 0..2u16 {
            for l in 0..64u8 {
                sets.push(CpuSet {
                    id: 512 + u32::from(group) * 64 + u32::from(l),
                    group,
                    logical_index: l,
                    core_index: l / 2,
                    llc_index: l / 32,
                    efficiency_class: 0,
                });
            }
            // Group 1 CCD1 gets 96 MiB 3D V-Cache; the other 3 CCDs get 32 MiB.
            for ccd in 0..2u8 {
                let bytes = if group == 1 && ccd == 1 { 96 << 20 } else { 32 << 20 };
                raw_caches.extend(cache_record(
                    3,
                    bytes,
                    &[GroupMask { group, mask: 0xFFFF_FFFFu64 << (ccd * 32) }],
                ));
            }
        }
        // Also verify a RelationCache entry spanning 2 groups parses both GroupMasks.
        raw_caches.extend(cache_record(
            3,
            16 << 20,
            &[
                GroupMask { group: 0, mask: 0xF },
                GroupMask { group: 1, mask: 0xF },
            ],
        ));
        let l3 = parse_l3_caches_grouped(&raw_caches).unwrap();
        assert_eq!(l3.len(), 6);
        let topo = CpuSetTopology::from_sets_multi_group(&sets, &[], &l3).unwrap();
        assert_eq!(topo.summary, Topology::of(64, 0, true));
        assert_eq!(topo.fast_logical, 128);
        assert_eq!(topo.group_count, 2);
        assert_eq!(topo.ccd_count(), 4);
        assert_eq!(topo.p_core_mask, u64::MAX);
        // Preferred CCD is in group 1, so group-0 `primary_ccd_mask` is 0 while
        // `primary_ccd_ids` contains all 32 group-1 CCD1 CpuSet IDs.
        assert_eq!(topo.primary_ccd_mask, 0);
        assert_eq!(topo.primary_ccd_ids.len(), 32);
        assert!(topo.primary_ccd_ids.iter().all(|&id| id >= 512 + 64 + 32));
        // Preload plan picks one sibling per physical core on group-1 CCD1 first (16 IDs),
        // then spills into the remaining 32 MiB CCDs.
        let plan_16 = topo.preload_cpu_set_ids(16);
        assert_eq!(plan_16.len(), 16);
        assert!(plan_16.iter().all(|&id| id >= 512 + 64 + 32));
        let plan_20 = topo.preload_cpu_set_ids(20);
        assert_eq!(plan_20.len(), 20);
        assert!(plan_20[..16].iter().all(|&id| id >= 512 + 64 + 32));
        assert!(plan_20[16..].iter().all(|&id| id < 512 + 64));
        assert!(topo.preload_cpu_set_ids(0).is_empty());
        assert!(topo.preload_cpu_set_ids(65).is_empty());

        // `cpu_set_ids_for_groups` resolves explicit masks across both groups.
        let resolved = topo.cpu_set_ids_for_groups(&[
            GroupMask { group: 0, mask: 0b11 },
            GroupMask { group: 1, mask: 1u64 << 63 },
        ]);
        assert_eq!(resolved, vec![512, 513, 512 + 64 + 63]);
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
        if primary_ccd_mask() != 0 {
            assert_eq!(primary_ccd_mask() & !p_core_mask(), 0);
        }
        if !system_topology().is_multi_group() && p_core_mask() != 0 {
            assert_ne!(primary_ccd_mask(), 0);
        }
        assert!(!set_thread_selected_cpu_sets(&[]));
    }
}
