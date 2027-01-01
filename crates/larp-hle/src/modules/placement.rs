//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

#[path = "recordside.rs"]
mod recordside;

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy, Debug)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind across processor groups in deterministic
/// `(group, trailing_zeros)` order: the first [`CONSOLE_PROCESSORS`] of them,
/// one for each console processor (`HA-PF3`).
fn cores() -> &'static Result<[GroupMask; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[GroupMask; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores_grouped();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&gm| format!("g{}:{}", gm.group, listed(gm.mask))).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    (at == bytes.len()).then_some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// One Windows processor-group bitmask (`GROUP_AFFINITY` subset).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupMask {
    group: u16,
    mask: u64,
}

fn parse_classed_cores_grouped(entries: &[Vec<u8>]) -> Result<Vec<(u8, GroupMask)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core: relationship and
    /// size, flags, efficiency class, 20 reserved bytes, group count at 30, and
    /// `GROUP_AFFINITY[GroupCount]` (16 bytes each: mask at +0, group at +8) at 32.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in entries {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        let group_count = word(entry, 30, 2) as usize;
        if group_count == 0 || 32 + group_count * 16 > entry.len() {
            return Err(NoCores::NotTold);
        }
        let class = entry[9];
        for i in 0..group_count {
            let off = 32 + i * 16;
            let mask = word(entry, off, 8);
            let group = word(entry, off + 8, 2) as u16;
            if mask != 0 {
                found.push((class, GroupMask { group, mask }));
            }
        }
    }
    Ok(found)
}

/// The host's cores across all processor groups: efficiency class and `(group, mask)`.
fn classed_cores_grouped() -> Result<Vec<(u8, GroupMask)>, NoCores> {
    parse_classed_cores_grouped(&described(CORE).ok_or(NoCores::NotTold)?)
}

/// The host's cores in group 0: of each, its efficiency class and its processors.
/// Legacy group-0 callers receive `Err(NoCores::Groups)` if any core lives in group `>= 1`.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    let grouped = classed_cores_grouped()?;
    if grouped.iter().any(|&(_, gm)| gm.group != 0) {
        return Err(NoCores::Groups);
    }
    Ok(grouped.into_iter().map(|(c, gm)| (c, gm.mask)).collect())
}

fn parse_l3_caches_grouped(entries: &[Vec<u8>]) -> Vec<(u64, GroupMask)> {
    const ENTRY: usize = 56;
    let mut out = Vec::new();
    for entry in entries {
        if entry.len() < ENTRY || entry[8] != 3 || word(entry, 16, 4) != 0 {
            continue;
        }
        let group_count = (word(entry, 38, 2) as usize).max(1);
        if 40 + group_count * 16 > entry.len() {
            continue;
        }
        let size = word(entry, 12, 4);
        if size == 0 {
            continue;
        }
        for i in 0..group_count {
            let off = 40 + i * 16;
            let mask = word(entry, off, 8);
            let group = word(entry, off + 8, 2) as u16;
            if mask != 0 {
                out.push((size, GroupMask { group, mask }));
            }
        }
    }
    out
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// `W20C-1`: equal-L3 symmetric dual-CCD pinning regresses frame pacing (+58% hitches),
/// so equal-size L3 domains stay unioned (unbound) by default. Asymmetric X3D V-Cache
/// domains still pick the single largest L3 CCD unconditionally. Opt in to symmetric
/// single-CCD pinning via `LARP_PIN_SYMMETRIC=1` (or legacy `LARP_CCD_SINGLE=1`).
fn parse_pin_symmetric(pin_symmetric: Option<&str>, legacy_single: Option<&str>) -> bool {
    let is_on = |v: &str| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
    match pin_symmetric.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => is_on(v),
        None => legacy_single.map(str::trim).filter(|v| !v.is_empty()).is_some_and(is_on),
    }
}

fn single_ccd_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_pin_symmetric(
            std::env::var("LARP_PIN_SYMMETRIC").ok().as_deref(),
            std::env::var("LARP_CCD_SINGLE").ok().as_deref(),
        )
    })
}

/// Stage 0 classification for `W20C-1` L3 / dual-CCD / hybrid placement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DualCcdMode {
    SingleDomainUnpinned,
    AsymmetricX3dPinned,
    SymmetricDualCcdUnpinned,
    SymmetricDualCcdPinned,
    SymmetricDualCcdTooSmall,
    HybridPcoreUnpinnedLowLp,
    PinnedFastClass,
}

impl DualCcdMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::SingleDomainUnpinned => "single_domain_unpinned",
            Self::AsymmetricX3dPinned => "asymmetric_x3d_pinned",
            Self::SymmetricDualCcdUnpinned => "symmetric_dual_ccd_unpinned",
            Self::SymmetricDualCcdPinned => "symmetric_dual_ccd_pinned",
            Self::SymmetricDualCcdTooSmall => "symmetric_dual_ccd_too_small",
            Self::HybridPcoreUnpinnedLowLp => "hybrid_pcore_unpinned_low_lp",
            Self::PinnedFastClass => "pinned_fast_class",
        }
    }
}

fn select_l3_mask_and_mode(
    caches: &[(u64, u64)],
    fast: u64,
    pin_symmetric: bool,
) -> (u64, DualCcdMode) {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return (0, DualCcdMode::SingleDomainUnpinned);
    };
    let has_smaller_fast_l3 = caches
        .iter()
        .any(|(size, mask)| *size != 0 && *size < largest && *mask & fast != 0);
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1 {
        if !pin_symmetric {
            let union = masks.into_iter().fold(0, |all, mask| all | mask);
            return (union, DualCcdMode::SymmetricDualCcdUnpinned);
        }
        if let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
        {
            return (mask, DualCcdMode::SymmetricDualCcdPinned);
        }
        let union = masks.into_iter().fold(0, |all, mask| all | mask);
        return (union, DualCcdMode::SymmetricDualCcdTooSmall);
    }
    let mask = masks.into_iter().fold(0, |all, m| all | m);
    let mode = if has_smaller_fast_l3 {
        DualCcdMode::AsymmetricX3dPinned
    } else {
        DualCcdMode::SingleDomainUnpinned
    };
    (mask, mode)
}

fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    largest_cache_mask_with(caches, fast, single_ccd_enabled())
}

fn largest_cache_mask_with(caches: &[(u64, u64)], fast: u64, pin_symmetric: bool) -> u64 {
    select_l3_mask_and_mode(caches, fast, pin_symmetric).0
}

fn normalize_group_masks(masks: impl IntoIterator<Item = GroupMask>) -> Vec<GroupMask> {
    let mut by_group: std::collections::BTreeMap<u16, u64> = std::collections::BTreeMap::new();
    for gm in masks {
        if gm.mask != 0 {
            *by_group.entry(gm.group).or_insert(0) |= gm.mask;
        }
    }
    by_group
        .into_iter()
        .map(|(group, mask)| GroupMask { group, mask })
        .collect()
}

fn intersect_group_mask(target: GroupMask, allowed: &[GroupMask]) -> u64 {
    allowed
        .iter()
        .filter(|gm| gm.group == target.group)
        .fold(0u64, |acc, gm| acc | (target.mask & gm.mask))
}

fn total_group_cpus(masks: &[GroupMask]) -> u32 {
    masks.iter().map(|gm| gm.mask.count_ones()).sum()
}

fn select_l3_group_masks_and_mode(
    caches: &[(u64, GroupMask)],
    fast: &[GroupMask],
    pin_symmetric: bool,
) -> (Vec<GroupMask>, DualCcdMode) {
    let largest = caches
        .iter()
        .filter(|(_, gm)| intersect_group_mask(*gm, fast) != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return (Vec::new(), DualCcdMode::SingleDomainUnpinned);
    };
    let has_smaller_fast_l3 = caches
        .iter()
        .any(|(size, gm)| *size != 0 && *size < largest && intersect_group_mask(*gm, fast) != 0);
    let mut masks: Vec<GroupMask> = caches
        .iter()
        .filter(|(size, _)| *size == largest)
        .filter_map(|(_, gm)| {
            let hit = intersect_group_mask(*gm, fast);
            (hit != 0).then_some(GroupMask { group: gm.group, mask: hit })
        })
        .collect();
    masks.sort_unstable_by_key(|gm| (gm.group, gm.mask.trailing_zeros(), gm.mask));
    masks.dedup();
    if masks.len() > 1 {
        if !pin_symmetric {
            return (normalize_group_masks(masks), DualCcdMode::SymmetricDualCcdUnpinned);
        }
        if let Some(gm) = masks
            .iter()
            .copied()
            .find(|gm| gm.mask.count_ones() >= CONSOLE_PROCESSORS as u32)
        {
            return (vec![gm], DualCcdMode::SymmetricDualCcdPinned);
        }
        return (normalize_group_masks(masks), DualCcdMode::SymmetricDualCcdTooSmall);
    }
    let mode = if has_smaller_fast_l3 {
        DualCcdMode::AsymmetricX3dPinned
    } else {
        DualCcdMode::SingleDomainUnpinned
    };
    (normalize_group_masks(masks), mode)
}

fn resolve_group_placement_mode(
    l3_mode: DualCcdMode,
    wanted: &[GroupMask],
    allowed: &[GroupMask],
    min_bound: u32,
) -> DualCcdMode {
    let wanted_norm = normalize_group_masks(wanted.iter().copied());
    let allowed_norm = normalize_group_masks(allowed.iter().copied());
    if wanted_norm.is_empty() || wanted_norm == allowed_norm {
        return l3_mode;
    }
    if total_group_cpus(&wanted_norm) < min_bound {
        return DualCcdMode::HybridPcoreUnpinnedLowLp;
    }
    if l3_mode == DualCcdMode::SingleDomainUnpinned {
        DualCcdMode::PinnedFastClass
    } else {
        l3_mode
    }
}

fn resolve_placement_mode(
    l3_mode: DualCcdMode,
    wanted: u64,
    allowed: u64,
    min_bound: u32,
) -> DualCcdMode {
    if wanted == 0 || wanted == allowed {
        return l3_mode;
    }
    if wanted.count_ones() < min_bound {
        return DualCcdMode::HybridPcoreUnpinnedLowLp;
    }
    if l3_mode == DualCcdMode::SingleDomainUnpinned {
        DualCcdMode::PinnedFastClass
    } else {
        l3_mode
    }
}

/// Pure dual-CCD topology detector (Wave C.2 Wall V2-2): given `(size, mask)` L3
/// domains over `fast` cores and the process `allowed` mask, returns
/// `Some((ccd0_preferred, ccd1_secondary))` when at least 2 disjoint fast-core L3
/// domains exist (e.g., dual-CCD Ryzen 9 7950X3D/9950X3D/7900X3D/9900X3D) with
/// `>= 12` logical CPUs on each CCD (`B-15`: excludes Zen 2 4C/8T CCX pairs).
/// Returns `None` on single-CCD / hybrid Intel CPUs.
pub(super) fn detect_dual_ccd_masks(caches: &[(u64, u64)], fast: u64, allowed: u64) -> Option<(u64, u64)> {
    let mut domains: Vec<(u64, u64)> = caches
        .iter()
        .map(|&(size, mask)| (size, mask & fast & allowed))
        .filter(|&(_, m)| m.count_ones() >= 12)
        .collect();
    domains.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.trailing_zeros().cmp(&b.1.trailing_zeros())));
    domains.dedup_by_key(|d| d.1);
    if domains.len() < 2 {
        return None;
    }
    let ccd0 = domains[0].1;
    let ccd1 = domains[1..].iter().fold(0u64, |acc, &(_, m)| acc | (m & !ccd0));
    (ccd0.count_ones() >= 12 && ccd1.count_ones() >= 12).then_some((ccd0, ccd1))
}

/// Validates whether `cores` and L3 `caches` form two equal-size, equal-width,
/// whole-core, non-overlapping L3 domains suitable for `SplitL3` placement
/// (`04-jaxe 156c200` guard against unequal-L3 X3D/Zen5c mobile layouts, clipped
/// SMT siblings, zero-sized cache descriptors, and mixed core classes).
#[allow(dead_code)]
pub(super) fn validate_split_l3_topology(
    allowed: u64,
    cores: &[(u8, u64)],
    caches: &[(u64, u64)],
) -> Option<[u64; 2]> {
    if allowed == 0 || cores.is_empty() {
        return None;
    }
    let mut visible_cores: Vec<(u8, u64)> = Vec::new();
    let mut covered = 0u64;
    for &(class, mask) in cores {
        if mask & allowed == 0 {
            continue;
        }
        // Reject process masks that clip an SMT sibling or overlapping core records.
        if mask & allowed != mask || covered & mask != 0 {
            return None;
        }
        covered |= mask;
        visible_cores.push((class, mask));
    }
    if covered != allowed {
        return None;
    }
    let first_class = visible_cores[0].0;
    let first_width = visible_cores[0].1.count_ones();
    if visible_cores
        .iter()
        .any(|&(class, mask)| class != first_class || mask.count_ones() != first_width)
    {
        return None;
    }
    let visible_caches: Vec<(u64, u64)> = caches
        .iter()
        .copied()
        .filter(|&(_, mask)| mask & allowed != 0)
        .collect();
    let [(bytes_a, a), (bytes_b, b)] = visible_caches.as_slice() else {
        return None;
    };
    if *bytes_a == 0 || bytes_a != bytes_b {
        return None;
    }
    let (a, b) = (*a & allowed, *b & allowed);
    if a.count_ones() < 4
        || b.count_ones() < 4
        || a & b != 0
        || a | b != allowed
        || a.count_ones() != b.count_ones()
    {
        return None;
    }
    if visible_cores
        .iter()
        .any(|&(_, mask)| mask & a != 0 && mask & b != 0)
    {
        return None;
    }
    Some([a, b])
}

/// Validates mixed-class fast-core L3 cache coverage (`04-jaxe 156c200`):
/// rejects zero-sized L3 entries or uneven cache coverage across `fast` cores
/// (e.g., mobile Zen 5 + Zen 5c or incomplete BIOS cache tables).
fn fast_l3_coverage_ok(caches: &[(u64, u64)], fast: u64) -> bool {
    if fast == 0 {
        return false;
    }
    if caches.iter().any(|&(size, mask)| size == 0 && mask & fast != 0) {
        return false;
    }
    let covering: Vec<(u64, u64)> = caches
        .iter()
        .copied()
        .filter(|&(size, mask)| size != 0 && mask & fast != 0)
        .collect();
    covering.is_empty() || largest_cache_mask(&covering, fast) == fast
}

/// Returns `(ccd0_preferred, ccd1_secondary)` on dual-CCD AMD CPUs when
/// `LARP_CORES=fast` is active, or `None` on single-CCD / Intel hybrid hosts.
pub(super) fn dual_ccd_masks() -> Option<(u64, u64)> {
    static MASKS: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *MASKS.get_or_init(|| {
        if mode() != Mode::Fast {
            return None;
        }
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return None;
        }
        const ENTRY: usize = 56;
        let cores = classed_cores().ok()?;
        let fastest = cores.iter().map(|core| core.0).max()?;
        // Only split across symmetric/X3D dual-CCD fast domains (not P+E hybrid).
        if !cores.iter().all(|core| core.0 == fastest) {
            return None;
        }
        let fast = cores.iter().fold(0u64, |all, core| all | core.1);
        let caches: Vec<(u64, u64)> = described(CACHE)
            .unwrap_or_default()
            .iter()
            .filter(|entry| {
                entry.len() >= ENTRY
                    && entry[8] == 3
                    && word(entry, 48, 2) == 0
                    && single_group_cache(entry)
                    && word(entry, 12, 4) != 0
            })
            .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
            .collect();
        detect_dual_ccd_masks(&caches, fast, allowed as u64)
    })
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large domain when equal-sized L3 caches
/// span multiple CCDs; otherwise all of that class. `None` where the host
/// does not describe its cores or has several processor groups.
fn better_with_mode() -> Option<(u64, DualCcdMode)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    let all_mask = cores.iter().fold(0u64, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let raw_caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| {
            entry.len() >= ENTRY
                && entry[8] == 3
                && word(entry, 48, 2) == 0
                && single_group_cache(entry)
        })
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    if fast != all_mask && !fast_l3_coverage_ok(&raw_caches, fast) {
        tracing::info!(
            placement_dual_ccd_mode = DualCcdMode::SingleDomainUnpinned.as_str(),
            "thread placement: uneven or unknown L3 cache coverage over fastest core class; leaving threads unbound"
        );
        return None;
    }
    let caches: Vec<(u64, u64)> = raw_caches
        .into_iter()
        .filter(|&(size, _)| size != 0)
        .collect();
    let (under, l3_mode) = select_l3_mask_and_mode(&caches, fast, single_ccd_enabled());
    Some((if under & fast != 0 { under & fast } else { fast }, l3_mode))
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fast,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_CORES").as_deref().map(str::trim) {
            Ok("title") => Mode::Title,
            Ok("free") => Mode::Free,
            Ok("fast") | Err(_) => Mode::Fast,
            Ok(other) => {
                tracing::warn!("thread placement: LARP_CORES={other} is none of fast, title and free; fast is used");
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Asymmetric two-domain L3 layout (dual-CCD X3D) physical-core masks for
/// NVIDIA preload workers (`02-larpcity #6307`).
fn preload_cores(cores: &[(u8, u64)], caches: &[(u64, u64)]) -> Option<(u64, u64)> {
    let &[(a, first), (b, second)] = caches else { return None };
    if a == b || a == 0 || b == 0 || first & second != 0 || first == 0 || second == 0 {
        return None;
    }
    let (large, small) = if a > b { (first, second) } else { (second, first) };
    let mut seen = 0;
    let mut large_cpus = 0;
    let mut small_cpus = 0;
    for &(_, core) in cores {
        let in_large = core & large != 0;
        let in_small = core & small != 0;
        if core == 0
            || core & seen != 0
            || (in_large && core & large != core)
            || (in_small && core & small != core)
            || (in_large && in_small)
        {
            return None;
        }
        seen |= core;
        let first_sibling = core & core.wrapping_neg();
        if in_large {
            large_cpus |= first_sibling;
        } else if in_small {
            small_cpus |= first_sibling;
        }
    }
    (seen == (first | second) && large_cpus != 0).then_some((large_cpus, small_cpus))
}

fn single_group_cache(entry: &[u8]) -> bool {
    word(entry, 16, 4) == 0 && word(entry, 38, 2) <= 1
}

/// Computes asymmetric dual-CCD X3D preload physical-core masks once at startup.
fn preload_masks(system: u64) -> Option<(u64, u64)> {
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let entries = described(CACHE)?;
    let mut caches = Vec::new();
    for entry in entries {
        if entry.len() < ENTRY || entry[8] > 3 {
            return None;
        }
        if entry[8] == 3 {
            if word(&entry, 48, 2) != 0 || !single_group_cache(&entry) {
                return None;
            }
            caches.push((word(&entry, 12, 4), word(&entry, 40, 8)));
        }
    }
    if cores.iter().fold(0, |all, core| all | core.1) != system {
        return None;
    }
    preload_cores(&cores, &caches)
}

/// Opts the process out of Windows 11 EcoQoS execution-speed throttling and
/// timer-resolution throttling (`FN2-P0.6`; `LARP_ECOQOS=1` keeps EcoQoS).
/// Delegates to [`crate::runtime::disable_power_throttling`] so `placement` and
/// `runtime` share the exact combined-mask + Win10 fallback without clobbering
/// `EXECUTION_SPEED`.
pub fn opt_out_ecoqos() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let (applied, readback) = crate::runtime::disable_power_throttling();
        tracing::debug!(
            applied = format_args!("{applied:#x}"),
            readback = ?readback,
            "thread placement: process EcoQoS opt-out (LARP_ECOQOS=1 keeps EcoQoS)"
        );
    });
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    opt_out_ecoqos();
    boost_start();
    if let Some(mask) = intel_hybrid_driver_bg_mask() {
        larp_gpu::pipeline::set_intel_hybrid_ecore_mask(mask);
    }
    if bound_target().is_some() {
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
    larp_gpu::on_bulk_thread(bulk_thread);
}

/// What `LARP_BULK_CORES` asks for bulk workers (DStorage bulk, pipeline workers,
/// blob writer): defaults to `after_warm` on hybrid CPUs so cold startup keeps
/// all cores while gameplay pins background bulk work to E-cores (`=0`/`off` disables).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BulkMode {
    Off,
    On,
    AfterWarm,
}

pub fn bulk_mode() -> BulkMode {
    static MODE: OnceLock<BulkMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if mode() == Mode::Free {
            return BulkMode::Off;
        }
        let raw = std::env::var("LARP_BULK_CORES")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("LARP_CORES_BG").ok().filter(|v| !v.trim().is_empty()))
            .or_else(|| std::env::var("LARP_BG_ECORES").ok().filter(|v| !v.trim().is_empty()));
        match raw.as_deref().map(str::trim) {
            Some("0" | "off" | "false" | "no") => BulkMode::Off,
            Some("1" | "on" | "true" | "yes") => BulkMode::On,
            None | Some("after_warm") => BulkMode::AfterWarm,
            Some(other) => {
                tracing::warn!("bulk cores: LARP_BULK_CORES={other} unknown; using after_warm");
                BulkMode::AfterWarm
            }
        }
    })
}

/// `LARP_CORES_E_SHARE` (`0..=100`, default `0`; `W8C-4` from `27-cnf-kittygasm bf9085b`):
/// percentage of lesser-efficiency E-cores lent to title/frame threads on Intel hybrid CPUs
/// (strictly disjoint from the remaining E-cores reserved for `slow_cores()` background pools).
/// Ignored when `LARP_CORES=free|title` or on uniform-class CPUs.
fn e_core_share_percent() -> u32 {
    static SHARE: OnceLock<u32> = OnceLock::new();
    *SHARE.get_or_init(|| {
        if mode() != Mode::Fast {
            return 0;
        }
        match std::env::var("LARP_CORES_E_SHARE").ok().as_deref().map(str::trim) {
            None | Some("") => 0,
            Some(raw) => match raw.parse::<u32>() {
                Ok(v) if v <= 100 => v,
                _ => {
                    tracing::warn!("thread placement: LARP_CORES_E_SHARE={raw} not in 0..=100; using 0");
                    0
                }
            },
        }
    })
}

/// Splits `lesser` (E-core logical CPU bitmask) into `(overflow_for_title, remaining_for_bg)`
/// strictly disjointly according to `share_pct` (`0..=100`).
fn split_lesser_cores(lesser: u64, share_pct: u32) -> (u64, u64) {
    let total = lesser.count_ones();
    if total == 0 || share_pct == 0 {
        return (0, lesser);
    }
    let want = ((total * share_pct + 50) / 100).min(total);
    let mut rem = lesser;
    let mut overflow = 0u64;
    for _ in 0..want {
        let lsb = rem & rem.wrapping_neg();
        if lsb == 0 {
            break;
        }
        overflow |= lsb;
        rem &= !lsb;
    }
    (overflow, rem)
}

/// Slow (E-core) or secondary-CCD logical CPU mask within the process affinity mask.
/// On Intel hybrid CPUs returns the remaining background E-core mask after applying
/// `LARP_CORES_E_SHARE`; on dual-CCD AMD Ryzen (X3D or multi-CCD with uniform
/// efficiency class) returns the non-preferred CCD (`allowed & !better`).
/// Returns `None` on single-CCD uniform CPUs.
pub fn slow_cores() -> Option<usize> {
    static SLOW: OnceLock<Option<usize>> = OnceLock::new();
    *SLOW.get_or_init(|| {
        if mode() == Mode::Free {
            return None;
        }
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return None;
        }
        let cores = classed_cores().ok()?;
        let fastest = cores.iter().map(|core| core.0).max()?;
        if !cores.iter().all(|core| core.0 == fastest) {
            let slow = cores
                .iter()
                .filter(|core| core.0 != fastest)
                .fold(0u64, |all, core| all | core.1)
                & allowed as u64;
            let (_, bg_only) = split_lesser_cores(slow, e_core_share_percent());
            if bg_only != 0 && bg_only != allowed as u64 {
                return Some(bg_only as usize);
            }
            return None;
        }
        let best = better_with_mode()?.0 & allowed as u64;
        let other = (allowed as u64) & !best;
        (other != 0 && best != 0).then_some(other as usize)
    })
}

/// Optional disjoint portion of Intel hybrid E-cores lent to title/frame threads via `LARP_CORES_E_SHARE`.
fn overflow_lesser_cores_mask(allowed: u64) -> u64 {
    let share = e_core_share_percent();
    if share == 0 {
        return 0;
    }
    let Ok(cores) = classed_cores() else { return 0 };
    let Some(fastest) = cores.iter().map(|c| c.0).max() else { return 0 };
    if cores.iter().all(|c| c.0 == fastest) {
        return 0;
    }
    let lesser = cores
        .iter()
        .filter(|c| c.0 != fastest)
        .fold(0u64, |acc, c| acc | c.1)
        & allowed;
    split_lesser_cores(lesser, share).0
}

/// Warm-cache fallback frame threshold before `LARP_BULK_CORES=after_warm`
/// transitions bulk pools to E-cores (matches `dstorage`'s 180-frame boot window
/// so pools stay unpinned through splash screens and initial world streaming).
const WARM_FALLBACK_FRAMES: u64 = 180;

#[inline]
fn warm_over_state(holding_input: bool, seen_hold: bool, frame: u64) -> (bool, bool) {
    if holding_input {
        return (false, true);
    }
    (seen_hold || frame >= WARM_FALLBACK_FRAMES, seen_hold)
}

fn warm_over() -> bool {
    static SEEN_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let (over, next_seen) = warm_over_state(
        larp_gpu::pipeline::holding_input(),
        SEEN_HOLD.load(Relaxed),
        larp_gpu::frame::current(),
    );
    if next_seen {
        SEEN_HOLD.store(true, Relaxed);
    }
    over
}

/// Decides whether a dynamically-managed bulk worker thread should transition
/// affinity: `Some(true)` pins to `slow_cores()`, `Some(false)` restores its
/// pre-pin process affinity mask, and `None` leaves affinity unchanged.
#[inline]
fn next_bulk_pin_action(
    mode: BulkMode,
    warm: bool,
    currently_pinned: bool,
    want_pinned: bool,
) -> Option<bool> {
    match mode {
        BulkMode::Off => currently_pinned.then_some(false),
        BulkMode::On => (!currently_pinned).then_some(true),
        BulkMode::AfterWarm => {
            if !warm {
                return currently_pinned.then_some(false);
            }
            if want_pinned != currently_pinned {
                Some(want_pinned)
            } else {
                None
            }
        }
    }
}

fn log_bulk_pin_once(pool: &'static str, before: usize, mask: usize) {
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&pool) {
        said.push(pool);
        tracing::info!(
            pool,
            before = listed(before as u64),
            now = listed(mask as u64),
            "bulk cores: pinned pool workers to slow/E-cores (LARP_BULK_CORES=0 disables)"
        );
    }
}

/// Minimum free background E-core logical CPUs required for `AudioCores::Auto`
/// to offload the 4 dedicated `larp-apu`/`larp-dsp` threads off hybrid P-cores.
const MIN_AUDIO_ECO_CORES: u32 = 4;

/// What `LARP_AUDIO_CORES` asks for dedicated audio/DSP coprocessor threads (`W19Q-2F`):
/// - `auto` (default): on true hybrid CPUs with `>= 4` background E-core LPs (e.g. `8P+8E`
///   `i7-14650HX`), pins `ABOVE_NORMAL` audio/DSP workers to E-cores so they hit their
///   `5.3 ms` deadline without preempting P-core game/recording threads; falls back to `fast`
///   on non-hybrid CPUs (incl. dual-CCD AMD and `<= 12T` `GH #78` CPUs) or `< 4` E-cores.
/// - `eco`: pins to hybrid E-cores when available (even `< 4`), else falls back to `fast`.
/// - `fast`: P-cores / preferred L3 CCD (avoids E-core latency & cross-CCD bounce).
/// - `primary`: compact primary physical-core cluster within the fast domain (tightest cache locality).
/// - `all`: unrestricted across the process affinity mask.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AudioCores {
    Auto,
    Eco,
    Fast,
    Primary,
    All,
}

fn parse_audio_cores(raw: Option<&str>) -> AudioCores {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("eco" | "e" | "ecore" | "ecores" | "slow") => AudioCores::Eco,
        Some("fast" | "p" | "pcore" | "pcores") => AudioCores::Fast,
        Some("primary") => AudioCores::Primary,
        Some("all" | "any" | "free" | "0" | "off") => AudioCores::All,
        _ => AudioCores::Auto,
    }
}

fn audio_cores_mode() -> AudioCores {
    static MODE: OnceLock<AudioCores> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_audio_cores(std::env::var("LARP_AUDIO_CORES").ok().as_deref());
        tracing::info!(
            mode = ?m,
            "audio cores: coprocessor affinity policy (LARP_AUDIO_CORES=auto|eco|fast|primary|all)"
        );
        m
    })
}

/// Returns the background E-core bitmask on true hybrid CPUs (distinct efficiency classes),
/// excluding any E-cores lent to title/frame threads via `LARP_CORES_E_SHARE`.
/// Returns `None` on uniform-class CPUs (dual-CCD AMD Ryzen and `<= 12T` non-hybrid CPUs).
fn hybrid_e_mask_from_cores(cores: &[(u8, u64)], allowed: u64, e_share_pct: u32) -> Option<u64> {
    let fastest = cores.iter().map(|core| core.0).max()?;
    if cores.iter().all(|core| core.0 == fastest) {
        return None;
    }
    let lesser = cores
        .iter()
        .filter(|core| core.0 != fastest)
        .fold(0u64, |acc, core| acc | core.1)
        & allowed;
    let (_, bg_only) = split_lesser_cores(lesser, e_share_pct);
    (bg_only != 0 && bg_only != allowed).then_some(bg_only)
}

fn hybrid_e_cores() -> Option<usize> {
    static ECO: OnceLock<Option<usize>> = OnceLock::new();
    *ECO.get_or_init(|| {
        let allowed = process_allowed_mask() as u64;
        if allowed == 0 {
            return None;
        }
        let cores = classed_cores().ok()?;
        hybrid_e_mask_from_cores(&cores, allowed, e_core_share_percent()).map(|m| m as usize)
    })
}

/// Minimum slower (E-core) logical CPUs required before pinning D3D driver
/// background compile threads onto Intel hybrid E-cores (`20-tequila 891d8c8f`).
const DRIVER_BG_MIN_E_CORES: u32 = 4;
/// On Intel hybrids whose P-cores provide strictly fewer than 14 logical CPUs
/// (e.g. 6P+8E i9-13900H, 6P+4E i7-13620H/i5-14450HX), engine workers share the
/// E-cores with background I/O pools (`20-tequila c174109b`).
const SHARED_HYBRID_MAX_P_THREADS: u32 = 14;

fn is_genuine_intel() -> bool {
    static INTEL: OnceLock<bool> = OnceLock::new();
    *INTEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            // CPUID leaf 0 returns vendor string in EBX:EDX:ECX.
            let leaf = core::arch::x86_64::__cpuid(0);
            let mut vendor = [0u8; 12];
            vendor[0..4].copy_from_slice(&leaf.ebx.to_le_bytes());
            vendor[4..8].copy_from_slice(&leaf.edx.to_le_bytes());
            vendor[8..12].copy_from_slice(&leaf.ecx.to_le_bytes());
            &vendor == b"GenuineIntel"
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Returns all slower-class logical CPUs on an Intel hybrid with `>= 4` E-cores
/// allowed to this process (for D3D driver background compile threads;
/// `20-tequila 891d8c8f`). Returns `None` on uniform CPUs, non-Intel vendors,
/// or `< 4` allowed slower cores.
pub fn intel_hybrid_slower_mask_from_cores(
    cores: &[(u8, u64)],
    allowed: u64,
    is_intel: bool,
) -> Option<usize> {
    if !is_intel {
        return None;
    }
    let fastest = cores.iter().map(|c| c.0).max()?;
    let slow = cores
        .iter()
        .filter(|c| c.0 < fastest)
        .fold(0u64, |acc, c| acc | c.1)
        & allowed;
    (slow.count_ones() >= DRIVER_BG_MIN_E_CORES).then_some(slow as usize)
}

/// Returns `true` on Intel hybrids with two+ efficiency classes where the
/// fastest class (P-cores) holds `< 14` allowed logical CPUs (`20-tequila c174109b`).
pub fn intel_hybrid_shared_behind_from_cores(
    cores: &[(u8, u64)],
    allowed: u64,
    is_intel: bool,
) -> bool {
    if !is_intel {
        return false;
    }
    let Some(fastest) = cores.iter().map(|c| c.0).max() else {
        return false;
    };
    let slow = cores
        .iter()
        .filter(|c| c.0 < fastest)
        .fold(0u64, |acc, c| acc | c.1)
        & allowed;
    if slow == 0 {
        return false;
    }
    let fast = cores
        .iter()
        .filter(|c| c.0 == fastest)
        .fold(0u64, |acc, c| acc | c.1)
        & allowed;
    let fast_lps = fast.count_ones();
    fast_lps > 0 && fast_lps < SHARED_HYBRID_MAX_P_THREADS
}

/// E-core affinity mask for D3D driver background compile threads on Intel
/// hybrid CPUs with two+ core classes and `>= 4` slower logical processors.
/// Ready for `larp-gpu::pipeline::drivercomp` integration (`NS3-9.4` / `891d8c8f`).
pub fn intel_hybrid_driver_bg_mask() -> Option<usize> {
    static MASK: OnceLock<Option<usize>> = OnceLock::new();
    *MASK.get_or_init(|| {
        let allowed = process_allowed_mask() as u64;
        let cores = classed_cores().ok()?;
        intel_hybrid_slower_mask_from_cores(&cores, allowed, is_genuine_intel())
    })
}

/// Whether this host is an Intel hybrid CPU with `< 14` P-core logical threads
/// sharing E-cores with background DirectStorage readers (`20-tequila c174109b`).
pub(crate) fn intel_hybrid_shared_behind() -> bool {
    static SHARED: OnceLock<bool> = OnceLock::new();
    *SHARED.get_or_init(|| {
        let allowed = process_allowed_mask() as u64;
        let Ok(cores) = classed_cores() else {
            return false;
        };
        intel_hybrid_shared_behind_from_cores(&cores, allowed, is_genuine_intel())
    })
}

/// Computes `(tier, affinity_mask)` for audio/DSP coprocessor workers.
/// Returns `None` mask when workers should remain unrestricted across all allowed CPUs.
fn select_audio_cores_mask(
    mode: AudioCores,
    fast_mask: Option<usize>,
    hybrid_e_mask: Option<usize>,
    allowed_mask: usize,
) -> (&'static str, Option<usize>) {
    if allowed_mask == 0 {
        return ("all", None);
    }
    let fast_filtered = fast_mask
        .map(|m| m & allowed_mask)
        .filter(|&m| m != 0 && m != allowed_mask);
    let eco_filtered = hybrid_e_mask
        .map(|m| m & allowed_mask)
        .filter(|&m| m != 0 && m != allowed_mask);
    match mode {
        AudioCores::All => ("all", None),
        AudioCores::Auto => {
            if let Some(m) = eco_filtered.filter(|m| m.count_ones() >= MIN_AUDIO_ECO_CORES) {
                ("eco", Some(m))
            } else if let Some(m) = fast_filtered {
                ("fast", Some(m))
            } else {
                ("all", None)
            }
        }
        AudioCores::Eco => {
            if let Some(m) = eco_filtered {
                ("eco", Some(m))
            } else if let Some(m) = fast_filtered {
                ("fast", Some(m))
            } else {
                ("all", None)
            }
        }
        AudioCores::Fast => (if fast_filtered.is_some() { "fast" } else { "all" }, fast_filtered),
        AudioCores::Primary => {
            let domain = fast_mask
                .map(|m| m & allowed_mask)
                .filter(|&m| m != 0)
                .unwrap_or(allowed_mask);
            // Select up to 2 lowest logical CPUs (1 physical SMT core or 2 non-SMT cores)
            // so 1-2 coprocessor threads stay L1/L2 warm without starving title workers.
            let mut rem = domain;
            let mut picked = 0usize;
            for _ in 0..2 {
                let lsb = rem & rem.wrapping_neg();
                if lsb == 0 {
                    break;
                }
                picked |= lsb;
                rem &= !lsb;
            }
            let mask = (picked != 0 && picked != allowed_mask).then_some(picked);
            (if mask.is_some() { "primary" } else { "all" }, mask)
        }
    }
}

static AUDIO_THREADS_PLACED: AtomicU64 = AtomicU64::new(0);
static BINK_THREADS_PLACED: AtomicU64 = AtomicU64::new(0);

/// Stage 0 counter of Bink2 decode threads placed onto Tier-2 cores.
#[allow(dead_code)]
pub(crate) fn bink_threads_placed() -> u64 {
    BINK_THREADS_PLACED.load(Relaxed)
}

/// Stage 0 counter of audio/DSP coprocessor threads configured via `LARP_AUDIO_CORES`.
#[allow(dead_code)]
pub(crate) fn audio_threads_placed() -> u64 {
    AUDIO_THREADS_PLACED.load(Relaxed)
}

fn process_allowed_mask() -> usize {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) != 0 {
        allowed
    } else {
        0
    }
}

/// Places the calling dedicated audio/DSP coprocessor thread according to
/// `LARP_AUDIO_CORES=auto|eco|fast|primary|all` (`W19Q-2F`).
pub(crate) fn audio_coproc_thread(pool: &'static str) {
    let audio_mode = audio_cores_mode();
    let allowed = process_allowed_mask();
    let eco = if audio_mode == AudioCores::Auto && mode() == Mode::Free {
        None
    } else {
        hybrid_e_cores()
    };
    let (tier, mask) = select_audio_cores_mask(audio_mode, bound_to(), eco, allowed);
    let n = AUDIO_THREADS_PLACED.fetch_add(1, Relaxed) + 1;
    if let Some(mask) = mask {
        let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
        let before = set(current_thread(), mask);
        static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if before != 0 && !said.contains(&pool) {
            said.push(pool);
            tracing::info!(
                pool,
                mode = ?audio_mode,
                tier,
                before = listed(before as u64),
                now = listed(mask as u64),
                audio_threads_placed = n,
                "audio cores: pinned coprocessor worker (LARP_AUDIO_CORES=auto|eco|fast|primary|all)"
            );
        }
    } else if n <= 4 {
        tracing::debug!(
            pool,
            mode = ?audio_mode,
            tier,
            audio_threads_placed = n,
            "audio cores: coprocessor worker running across all allowed CPUs"
        );
    }
}

const PRIORITY_BELOW_NORMAL: i32 = -1;
const PRIORITY_NORMAL: i32 = 0;

/// Whether `LARP_BINK_TIER2` isolates Bink2 decode threads on Tier-2 cores (default ON).
fn bink_tier2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_BINK_TIER2")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn parse_bink_priority(raw: Option<&str>) -> i32 {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "0") => PRIORITY_NORMAL,
        _ => PRIORITY_BELOW_NORMAL,
    }
}

fn bink_priority() -> i32 {
    static PRIO: OnceLock<i32> = OnceLock::new();
    *PRIO.get_or_init(|| parse_bink_priority(std::env::var("LARP_BINK_PRIORITY").ok().as_deref()))
}

/// Computes `(affinity_mask, thread_priority)` for a Bink2 Tier-2 decode thread.
fn bink_decode_thread_policy(
    enabled: bool,
    slow_mask: Option<usize>,
    allowed_mask: usize,
    priority: i32,
) -> (Option<usize>, i32) {
    if !enabled {
        return (None, PRIORITY_NORMAL);
    }
    let mask = slow_mask
        .map(|m| if allowed_mask != 0 { m & allowed_mask } else { m })
        .filter(|&m| m != 0 && (allowed_mask == 0 || m != allowed_mask));
    let clamped = if priority == PRIORITY_NORMAL { PRIORITY_NORMAL } else { PRIORITY_BELOW_NORMAL };
    (mask, clamped)
}

thread_local! {
    static BINK_SPAWN_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// RAII scope marking threads spawned on the current thread inside
/// `BinkStartAsyncThread` as Bink2 Tier-2 decode threads.
pub(crate) struct BinkSpawnScope;

impl BinkSpawnScope {
    pub(crate) fn enter() -> Self {
        BINK_SPAWN_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for BinkSpawnScope {
    fn drop(&mut self) {
        BINK_SPAWN_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn in_bink_spawn_scope() -> bool {
    BINK_SPAWN_DEPTH.with(|d| d.get() > 0)
}

#[cfg(windows)]
fn is_bink_module_address(addr: usize) -> bool {
    if addr == 0 {
        return false;
    }
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: `UNCHANGED_REFCOUNT` does not take ownership of `module`; `addr` is a code pointer.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u16,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return false;
    }
    let mut buf = [0u16; 260];
    // SAFETY: `module` is a loaded module handle valid during `CreateThread`.
    let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len > buf.len() {
        return false;
    }
    let path = String::from_utf16_lossy(&buf[..len]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or(&path);
    file.len() >= 4 && file[..4].eq_ignore_ascii_case("bink")
}

#[cfg(not(windows))]
fn is_bink_module_address(_addr: usize) -> bool {
    false
}

/// Places a Bink2 async decode thread onto Tier-2 CCD1/E-cores at
/// `BELOW_NORMAL` (or `NORMAL` with `LARP_BINK_PRIORITY=normal`) so in-world
/// TV/billboard/phone videos never preempt RAGE Tier-1 render recorders.
/// Returns `true` if Tier-2 placement policy was applied.
pub(crate) fn place_bink_decode_thread(thread: *mut c_void, label: &'static str) -> bool {
    if thread.is_null() || !bink_tier2_enabled() {
        return false;
    }
    let allowed = process_allowed_mask();
    let (mask, prio) = bink_decode_thread_policy(true, slow_cores(), allowed, bink_priority());
    let set_aff = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let set_prio = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let aff_ok = mask.is_none_or(|m| set_aff(thread, m) != 0);
    let prio_ok = set_prio(thread, prio) != 0;
    let placed_count = BINK_THREADS_PLACED.fetch_add(1, Relaxed) + 1;
    if placed_count <= 4 || placed_count.is_power_of_two() {
        tracing::info!(
            label,
            bink_threads_placed = placed_count,
            tier2_mask = mask.map(|m| listed(m as u64)).unwrap_or_else(|| "all".into()),
            priority = prio,
            aff_ok,
            prio_ok,
            "bink: placed decode thread on Tier-2 cores (LARP_BINK_TIER2=0 disables)"
        );
    }
    aff_ok && prio_ok
}

/// Pins the calling bulk worker thread of `pool` to E-cores (`slow_cores()`)
/// according to `LARP_BULK_CORES` (default `after_warm`). Zero cost once pinned
/// or on non-hybrid CPUs.
pub fn bulk_thread(pool: &'static str) {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if DONE.get() {
        return;
    }
    let mode = bulk_mode();
    let Some(mask) = slow_cores().filter(|_| matches!(mode, BulkMode::On | BulkMode::AfterWarm)) else {
        DONE.set(true);
        return;
    };
    if mode == BulkMode::AfterWarm && !warm_over() {
        return;
    }
    DONE.set(true);
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let before = set(current_thread(), mask);
    if before != 0 {
        log_bulk_pin_once(pool, before, mask);
    }
}

/// Like [`bulk_thread`], but in default `LARP_BULK_CORES=after_warm` mode lets
/// streaming workers (`dstorage` bulk) temporarily release their E-core affinity
/// back to the process mask while a deep streaming backlog drains (still at
/// `BELOW_NORMAL` priority, never preempting `NORMAL`/`ABOVE_NORMAL` frame
/// threads), then re-pin cleanly once calm. Zero syscalls on non-hybrid CPUs or
/// when steady.
pub(crate) fn bulk_thread_dynamic(pool: &'static str, want_pinned: bool) {
    thread_local! {
        // 0 = unpinned, 1 = pinned to slow_cores, 2 = permanently inactive
        static STATE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        static SAVED_MASK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let state = STATE.get();
    if state == 2 {
        return;
    }
    let mode = bulk_mode();
    let Some(mask) = slow_cores().filter(|_| matches!(mode, BulkMode::On | BulkMode::AfterWarm)) else {
        STATE.set(2);
        return;
    };
    let currently_pinned = state == 1;
    let warm = mode == BulkMode::On || warm_over();
    let Some(action) = next_bulk_pin_action(mode, warm, currently_pinned, want_pinned) else {
        return;
    };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if action {
        let before = set(current_thread(), mask);
        if before != 0 {
            if SAVED_MASK.get() == 0 {
                SAVED_MASK.set(before);
            }
            STATE.set(1);
            log_bulk_pin_once(pool, before, mask);
        }
    } else {
        let restore = SAVED_MASK.get();
        if restore != 0 && set(current_thread(), restore) != 0 {
            STATE.set(0);
        }
    }
}

/// Optional priority override from `LARP_RECORD_SIDE=1` for `kernel::SetThreadPriority`.
pub(crate) fn recordside_priority_override(thread: *mut c_void, asked: i32) -> Option<i32> {
    recordside::priority_override(thread, asked)
}

/// Target processor binding supporting single-group `<= 64T` affinity masks
/// (100% bit-identical) and multi-processor-group (`96T`/`128T`) `GROUP_AFFINITY`
/// or `SetThreadSelectedCpuSets` IDs (`HA-PF3`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum BoundTarget {
    SingleGroup(usize),
    Group(GroupMask),
    CpuSets(Vec<u32>),
}

/// Returns the resolved thread binding target, if any.
fn bound_target() -> Option<&'static BoundTarget> {
    static BOUND: OnceLock<Option<BoundTarget>> = OnceLock::new();
    BOUND.get_or_init(|| if mode() == Mode::Fast { chosen_target() } else { None }).as_ref()
}

/// The group-0 bitmask the title's threads and the layer's frame threads are
/// bound to, if single-group; otherwise `None` so group-0-only callers never
/// confuse a group-1 bit for a group-0 processor.
fn bound_to() -> Option<usize> {
    match bound_target() {
        Some(BoundTarget::SingleGroup(mask)) => Some(*mask),
        _ => None,
    }
}

fn listed_groups(groups: &[GroupMask]) -> String {
    groups
        .iter()
        .map(|gm| format!("g{}:{}", gm.group, listed(gm.mask)))
        .collect::<Vec<_>>()
        .join("; ")
}

fn chosen_multi_group(cores: &[(u8, GroupMask)]) -> Option<BoundTarget> {
    let fastest = cores.iter().map(|c| c.0).max()?;
    let all_groups = normalize_group_masks(cores.iter().map(|&(_, gm)| gm));
    let fast_groups = normalize_group_masks(
        cores.iter().filter(|&&(c, _)| c == fastest).map(|&(_, gm)| gm),
    );
    let raw_caches = parse_l3_caches_grouped(&described(CACHE).unwrap_or_default());
    let (under, l3_mode) =
        select_l3_group_masks_and_mode(&raw_caches, &fast_groups, single_ccd_enabled());
    let wanted = if under.is_empty() { fast_groups.clone() } else { under };
    let min_bound = min_bound_threads(single_ccd_enabled());
    let placement_dual_ccd_mode =
        resolve_group_placement_mode(l3_mode, &wanted, &all_groups, min_bound).as_str();
    if wanted.is_empty() || wanted == all_groups {
        tracing::info!(
            processors = listed_groups(&all_groups),
            placement_dual_ccd_mode,
            "thread placement: multi-group host cores are uniform or kept unioned; nothing is bound"
        );
        return None;
    }
    let count = total_group_cpus(&wanted);
    if count < min_bound {
        tracing::info!(
            bound = listed_groups(&wanted),
            count,
            min = min_bound,
            placement_dual_ccd_mode,
            "thread placement: too few better logical processors across groups; nothing is bound"
        );
        return None;
    }
    if wanted.len() == 1 {
        let gm = wanted[0];
        tracing::info!(
            bound = listed_groups(&wanted),
            free = listed_groups(&all_groups),
            placement_dual_ccd_mode,
            "thread placement: binding title/frame threads via SetThreadGroupAffinity on multi-group host"
        );
        return Some(BoundTarget::Group(gm));
    }
    let pairs: Vec<(u16, u64)> = wanted.iter().map(|gm| (gm.group, gm.mask)).collect();
    let ids = larp_gpu::cpus::cpu_set_ids_for_groups(&pairs);
    if ids.is_empty() {
        tracing::info!(
            bound = listed_groups(&wanted),
            placement_dual_ccd_mode,
            "thread placement: no CpuSet IDs resolved for multi-group domain; nothing is bound"
        );
        return None;
    }
    tracing::info!(
        bound = listed_groups(&wanted),
        cpu_sets = ids.len(),
        free = listed_groups(&all_groups),
        placement_dual_ccd_mode,
        "thread placement: binding title/frame threads via SetThreadSelectedCpuSets across processor groups"
    );
    Some(BoundTarget::CpuSets(ids))
}

fn chosen_target() -> Option<BoundTarget> {
    if let Ok(grouped) = classed_cores_grouped()
        && grouped.iter().any(|&(_, gm)| gm.group != 0)
    {
        return chosen_multi_group(&grouped);
    }
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some((better, l3_mode)) = better_with_mode() else {
        tracing::info!(
            placement_dual_ccd_mode = DualCcdMode::SingleDomainUnpinned.as_str(),
            "thread placement: the host does not describe its cores; nothing is bound"
        );
        return None;
    };
    let min_bound = min_bound_threads(single_ccd_enabled());
    // (Inside what the process was started with, plus optional disjoint `LARP_CORES_E_SHARE` overflow.)
    let overflow_e = overflow_lesser_cores_mask(allowed as u64);
    let wanted = (better | overflow_e) & allowed as u64;
    let placement_dual_ccd_mode =
        resolve_placement_mode(l3_mode, wanted, allowed as u64, min_bound).as_str();
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            placement_dual_ccd_mode,
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    if allowed == system
        && let Some((preload_large, preload_small)) = preload_masks(system as u64)
    {
        larp_gpu::set_preload_cores(system, preload_large as usize, preload_small as usize);
    }
    // W20C-1: avoid squeezing 14+ title threads onto <12T hybrid P-core clusters
    // (keeps 6C/12T+ X3D V-Cache CCDs pinned while leaving 4P/8T and 8P/8T unbound
    // unless `LARP_PIN_SYMMETRIC=1` opts back in to the old 8T floor).
    if wanted.count_ones() < min_bound {
        tracing::info!(
            bound = listed(wanted),
            count = wanted.count_ones(),
            min = min_bound,
            placement_dual_ccd_mode,
            "thread placement: too few better logical processors to hold the title alone; nothing is bound"
        );
        return None;
    }
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        placement_dual_ccd_mode,
        "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
         as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
         libraries' threads) runs on all of the process's processors"
    );
    Some(BoundTarget::SingleGroup(wanted as usize))
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn bind_mask(thread: *mut c_void, side: Side, mask: usize) {
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn bind_group_mask(thread: *mut c_void, side: Side, gm: GroupMask) {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    let ga = GroupAffinity { mask: gm.mask as usize, group: gm.group, reserved: [0; 3] };
    if set(thread, &ga, std::ptr::null_mut()) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                group = gm.group,
                mask = listed(gm.mask),
                "thread placement: the host refused SetThreadGroupAffinity"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Binds `thread` to [`bound_target`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(target) = bound_target() else { return };
    match target {
        BoundTarget::SingleGroup(mask) => bind_mask(thread, side, *mask),
        BoundTarget::Group(gm) => bind_group_mask(thread, side, *gm),
        BoundTarget::CpuSets(ids) => {
            if thread == current_thread() {
                if larp_gpu::cpus::set_thread_selected_cpu_sets(ids) {
                    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
                } else if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
                    tracing::warn!("thread placement: SetThreadSelectedCpuSets refused multi-group binding");
                }
            } else {
                use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
                type SetSelectedFn = unsafe extern "system" fn(*mut c_void, *const u32, u32) -> i32;
                let ok = unsafe {
                    let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
                    let Some(proc) = (!k32.is_null())
                        .then(|| GetProcAddress(k32, c"SetThreadSelectedCpuSets".as_ptr().cast()))
                        .flatten()
                    else {
                        return;
                    };
                    let set_fn = std::mem::transmute::<unsafe extern "system" fn() -> isize, SetSelectedFn>(proc);
                    set_fn(thread, ids.as_ptr(), ids.len() as u32) != 0
                };
                if ok {
                    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
                } else if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
                    tracing::warn!("thread placement: SetThreadSelectedCpuSets refused target thread binding");
                }
            }
        }
    }
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Selects the highest allowed logical processor (secondary SMT sibling when
/// SMT is active) on the last `1..=3` physical cores for soft background hints.
/// Returns an empty list on CPUs with fewer than 4 physical cores
/// (origin `skuza-oss/vodka` PR #3364, via `16-darlinglucia` `c75b97f`, GPL-3.0-or-later).
fn background_ideal_cpus(cores: &[(u8, u64)], allowed: u64) -> Vec<u32> {
    if cores.len() < 4 || allowed == 0 {
        return Vec::new();
    }
    let tail = (cores.len() / 2).clamp(1, 3);
    let mut cpus = Vec::with_capacity(tail);
    for &(_, siblings) in cores.iter().rev().take(tail) {
        let usable = siblings & allowed;
        if usable != 0 {
            cpus.push(63u32 - usable.leading_zeros());
        }
    }
    cpus
}

/// Parses `LARP_DSTORAGE_TAIL_SMT` (strictly opt-in; default OFF).
fn tail_smt_opt_in(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Applies a soft `SetThreadIdealProcessor` hint for background DirectStorage
/// workers on uniform SMT CPUs (e.g. 6C/12T or 8C/16T where [`bound_to`] is `None`)
/// when `LARP_DSTORAGE_TAIL_SMT=1` (opt-in OFF by default).
pub(crate) fn prefer_background_ideal_core(worker_idx: usize) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        tail_smt_opt_in(std::env::var("LARP_DSTORAGE_TAIL_SMT").ok().as_deref())
    });
    if !enabled || mode() == Mode::Free || bound_to().is_some() {
        return;
    }
    static TARGETS: OnceLock<Vec<u32>> = OnceLock::new();
    let targets = TARGETS.get_or_init(|| {
        let Ok(cores) = classed_cores() else {
            return Vec::new();
        };
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return Vec::new();
        }
        let cpus = background_ideal_cpus(&cores, allowed as u64);
        if !cpus.is_empty() {
            let mask = cpus.iter().fold(0u64, |acc, &cpu| acc | (1u64 << cpu));
            tracing::info!(
                cpus = listed(mask),
                "thread placement: background DirectStorage workers prefer tail SMT siblings (LARP_DSTORAGE_TAIL_SMT)"
            );
        }
        cpus
    });
    if targets.is_empty() {
        return;
    }
    let cpu = targets[worker_idx % targets.len()];
    let set_ideal = host!("kernel32.dll", "SetThreadIdealProcessor": extern "system" fn(*mut c_void, u32) -> u32);
    let _ = set_ideal(current_thread(), cpu);
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
const FTZ_DAZ: u32 = 0x8000 | 0x0040;
/// Standard x86-64 IEEE-754 MXCSR control bits (exceptions masked, round-to-nearest-even, FTZ/DAZ clear).
const MXCSR_IEEE_CTRL: u32 = 0x1f80;
/// MXCSR sticky exception status bits (`IE..PE`, preserved when resetting control bits).
const MXCSR_STATUS_MASK: u32 = 0x003f;
/// x87 FPU control word matching console/x86-64 reset state: exceptions masked (`0x003f`),
/// reserved bit 6 (`0x0040`), 64-bit extended precision (`PC = 0b11`, `0x0300`),
/// round-to-nearest-even (`RC = 0b00`).
const X87_CONSOLE_CW: u16 = 0x037f;

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr() -> u32 {
    let mut csr = 0u32;
    // SAFETY: reads this thread's SSE MXCSR register into a stack local.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack, preserves_flags));
    }
    csr
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn write_mxcsr(csr: u32) {
    // SAFETY: writes this thread's SSE MXCSR register from a valid stack local.
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_x87_cw() -> u16 {
    let mut cw = 0u16;
    // SAFETY: `fnstcw` (no-wait) stores this thread's x87 control word without faulting.
    unsafe {
        std::arch::asm!("fnstcw word ptr [{}]", in(reg) &raw mut cw, options(nostack, preserves_flags));
    }
    cw
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn write_x87_cw(cw: u16) {
    // SAFETY: `fldcw` loads this thread's x87 control word from a valid 16-bit local.
    unsafe {
        std::arch::asm!("fldcw word ptr [{}]", in(reg) &raw const cw, options(nostack, preserves_flags));
    }
}

/// RAII guard that isolates host Rust callbacks from guest MXCSR/x87 state.
///
/// [`HostFloatGuard::enter`] switches to standard IEEE-754 control bits
/// (FTZ/DAZ cleared, round-to-nearest-even, exceptions masked, x87 control word
/// `0x037f`) and restores the caller's exact saved MXCSR and x87 control word
/// on drop (including during unwinding). [`HostFloatGuard::save`] snapshots and
/// restores without changing the current registers.
pub struct HostFloatGuard {
    prev_mxcsr: u32,
    prev_x87_cw: u16,
    restore_mxcsr: bool,
    restore_x87: bool,
}

impl HostFloatGuard {
    /// Saves current MXCSR and x87 control word, then applies standard IEEE-754
    /// host control state until dropped.
    #[inline]
    pub fn enter() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let prev_mxcsr = read_mxcsr();
            let prev_x87_cw = read_x87_cw();
            let want_mxcsr = (prev_mxcsr & MXCSR_STATUS_MASK) | MXCSR_IEEE_CTRL;
            let restore_mxcsr = prev_mxcsr != want_mxcsr;
            if restore_mxcsr {
                write_mxcsr(want_mxcsr);
            }
            let restore_x87 = prev_x87_cw != X87_CONSOLE_CW;
            if restore_x87 {
                write_x87_cw(X87_CONSOLE_CW);
            }
            Self {
                prev_mxcsr,
                prev_x87_cw,
                restore_mxcsr,
                restore_x87,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                prev_mxcsr: 0,
                prev_x87_cw: 0,
                restore_mxcsr: false,
                restore_x87: false,
            }
        }
    }

    /// Snapshots current MXCSR and x87 control word without modifying them,
    /// restoring the snapshot when dropped.
    #[inline]
    pub fn save() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                prev_mxcsr: read_mxcsr(),
                prev_x87_cw: read_x87_cw(),
                restore_mxcsr: true,
                restore_x87: true,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                prev_mxcsr: 0,
                prev_x87_cw: 0,
                restore_mxcsr: false,
                restore_x87: false,
            }
        }
    }
}

impl Drop for HostFloatGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            if self.restore_mxcsr && read_mxcsr() != self.prev_mxcsr {
                write_mxcsr(self.prev_mxcsr);
            }
            if self.restore_x87 && read_x87_cw() != self.prev_x87_cw {
                write_x87_cw(self.prev_x87_cw);
            }
        }
    }
}

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            x87_cw = format_args!("{X87_CONSOLE_CW:#06x}"),
            "title threads: denormal floats flushed to zero and x87 control word set as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Sets flush-to-zero / denormals-are-zero (MXCSR `0x8040`) and x87 control word
/// `0x037f` on the calling thread, as the console runs title code (prevents
/// 20-30 min denormal CPU creep / audio crackle and x87 precision/mask drift).
pub fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let csr = read_mxcsr();
        if (csr & FTZ_DAZ) != FTZ_DAZ {
            write_mxcsr(csr | FTZ_DAZ);
        }
        if read_x87_cw() != X87_CONSOLE_CW {
            write_x87_cw(X87_CONSOLE_CW);
        }
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
struct Start {
    start: extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
}

/// Where a title image's new thread starts: the console's floating point
/// mode first, then the title's own start routine.
extern "system" fn title_start(start: *mut c_void) -> u32 {
    // SAFETY: made by `CreateThread` below with `Box::into_raw`, for this
    // thread alone.
    let Start { start, parameter } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    console_float_mode();
    start(parameter)
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    let me = current_thread();
    recordside::register(me, recordside::Class::Main);
    bind(me, Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
pub fn frame_thread() {
    let me = current_thread();
    let class = recordside::frame_thread_class();
    recordside::register(me, class);
    if let Some(mask) = recordside::live_mask(class) {
        bind_mask(me, Side::Layer, mask);
    } else {
        bind(me, Side::Layer);
    }
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// Mask of logical processors available for critical title threads (used by
/// `spin_floor` to measure spare-core headroom before busy-spinning).
pub(crate) fn critical_title_mask(process_mask: usize) -> usize {
    if let Some(bound) = bound_to() {
        let masked = bound & process_mask;
        if masked != 0 {
            return masked;
        }
    }
    process_mask
}

/// Maps `CreateThread` handle -> real guest engine thread entry RVA (when started
/// via the title's trampoline at `title+0x2215ea0`) so `SetThreadPriority` can
/// preserve the audio mixer's `TIME_CRITICAL` + MMCSS `"Pro Audio"` scheduling.
static THREAD_ENTRY_RVA: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);

fn record_thread_entry(
    thread: *mut c_void,
    start: *const c_void,
    parameter: *mut c_void,
) -> Option<usize> {
    if thread.is_null() || parameter.is_null() {
        return None;
    }
    let Some(base) = crate::runtime::main_image() else {
        return None;
    };
    if (start as usize).wrapping_sub(base) != 0x221_5ea0 {
        return None;
    }
    // SAFETY: title's thread-start wrapper block `[real_fn, real_arg, handle]`.
    let real_fn = unsafe { (parameter as *const usize).read_unaligned() };
    let rva = real_fn.wrapping_sub(base);
    let mut map = THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner());
    map.get_or_insert_with(std::collections::HashMap::new)
        .insert(thread as usize, rva);
    Some(rva)
}

#[cfg(any(windows, test))]
fn encode_thread_name_utf16(name: &str, out: &mut [u16; 64]) -> usize {
    let mut len = 0usize;
    let mut tmp = [0u16; 2];
    for ch in name.chars() {
        let enc = ch.encode_utf16(&mut tmp);
        if len + enc.len() >= out.len() {
            break;
        }
        out[len..len + enc.len()].copy_from_slice(enc);
        len += enc.len();
    }
    out[len] = 0;
    len
}

#[cfg(windows)]
fn set_thread_description(thread: *mut c_void, name: &str) {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type SetThreadDescriptionFn = unsafe extern "system" fn(*mut c_void, *const u16) -> i32;

    if thread.is_null() || name.is_empty() {
        return;
    }
    // Resolved once (`None` if absent on legacy Windows / Wine); zero crash if unavailable.
    static SET_DESC: OnceLock<Option<SetThreadDescriptionFn>> = OnceLock::new();
    let Some(set_fn) = *SET_DESC.get_or_init(|| {
        // SAFETY: DLL and export names are static NUL-terminated ASCII strings;
        // `GetModuleHandleA` does not increment module refcounts.
        unsafe {
            for dll in [c"kernel32.dll", c"kernelbase.dll"] {
                let module = GetModuleHandleA(dll.as_ptr().cast());
                if module.is_null() {
                    continue;
                }
                if let Some(proc) = GetProcAddress(module, c"SetThreadDescription".as_ptr().cast())
                {
                    return Some(std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        SetThreadDescriptionFn,
                    >(proc));
                }
            }
            None
        }
    }) else {
        return;
    };
    let mut wide = [0u16; 64];
    encode_thread_name_utf16(name, &mut wide);
    // SAFETY: `set_fn` is `SetThreadDescription(HANDLE, PCWSTR)` resolved from
    // `kernel32.dll`/`kernelbase.dll`. `thread` is a valid handle returned by
    // `CreateThread`, and `wide` is NUL-terminated for the call duration; the OS
    // copies the string and neither retains nor closes `thread`.
    unsafe {
        let _ = set_fn(thread, wide.as_ptr());
    }
}

#[cfg(not(windows))]
fn set_thread_description(_thread: *mut c_void, _name: &str) {}

fn format_title_thread_name(
    class: recordside::Class,
    entry_rva: Option<usize>,
    start: usize,
    image_base: Option<usize>,
) -> std::borrow::Cow<'static, str> {
    use std::borrow::Cow;
    match class {
        recordside::Class::Main => Cow::Borrowed("rage-main"),
        recordside::Class::Render => Cow::Borrowed("rage-render"),
        recordside::Class::Recorder | recordside::Class::RecorderCcd1 => {
            Cow::Borrowed("rage-recorder")
        }
        recordside::Class::Submit => Cow::Borrowed("rage-submit"),
        recordside::Class::Pool0 => Cow::Borrowed("rage-pool0"),
        recordside::Class::Pool1 => Cow::Borrowed("rage-pool1"),
        recordside::Class::PoolLow => Cow::Borrowed("rage-pool-low"),
        recordside::Class::Pool3 => Cow::Borrowed("rage-pool3"),
        recordside::Class::Relay => Cow::Borrowed("rage-relay"),
        recordside::Class::Lander => Cow::Borrowed("rage-lander"),
        recordside::Class::Helper => Cow::Borrowed("rage-helper"),
        recordside::Class::Other => {
            if let Some(rva) = entry_rva {
                Cow::Owned(format!("rage-worker-0x{rva:x}"))
            } else if let Some(base) = image_base
                && start >= base
                && start - base < 0x1000_0000
            {
                Cow::Owned(format!("rage-0x{:x}", start - base))
            } else {
                Cow::Borrowed("rage-thread")
            }
        }
    }
}

fn name_title_thread(
    thread: *mut c_void,
    class: recordside::Class,
    entry_rva: Option<usize>,
    start: usize,
) {
    let name = format_title_thread_name(class, entry_rva, start, crate::runtime::main_image());
    set_thread_description(thread, &name);
}

#[cfg(test)]
const PRIORITY_TIME_CRITICAL: i32 = 15;
const PRIORITY_MODE_BACKGROUND_BEGIN: i32 = 0x0001_0000;
const PRIORITY_MODE_BACKGROUND_END: i32 = 0x0002_0000;

/// `Some(false)` for explicit off (`LARP_TITLE_PRIORITY_CAP=0`), `Some(true)`
/// for explicit on, `None` for default ON across all CPUs including homogeneous
/// `>12T` (`W18C-2` `09-darner 0feb1b3e`).
fn parse_title_priority_cap(raw: Option<&str>) -> Option<bool> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        _ => None,
    }
}

fn should_cap_title_priority(explicit: Option<bool>, _usable_cpus: u32, _is_hybrid: bool) -> bool {
    explicit.unwrap_or(true)
}

/// Exact `09-darner 0feb1b3e` rule: caps `ABOVE_NORMAL (1)` and `HIGHEST (2)`
/// to `NORMAL (0)` while preserving `<= 0`, `TIME_CRITICAL (15)` audio, and
/// `THREAD_MODE_BACKGROUND_BEGIN/END` (`0x10000`/`0x20000`) untouched.
fn cap_title_priority(priority: i32) -> i32 {
    if priority == PRIORITY_MODE_BACKGROUND_BEGIN || priority == PRIORITY_MODE_BACKGROUND_END {
        return priority;
    }
    if priority <= PRIORITY_HIGHEST {
        priority.min(0)
    } else {
        priority
    }
}

fn is_hybrid_host(process_mask: usize) -> bool {
    let Ok(cores) = classed_cores_grouped() else {
        return false;
    };
    let multi_group = cores.iter().any(|&(_, gm)| gm.group != 0);
    let mut seen = [false; 256];
    let mut count = 0usize;
    for &(class, gm) in &cores {
        if !multi_group && process_mask != 0 && (gm.mask & (process_mask as u64)) == 0 {
            continue;
        }
        if !seen[class as usize] {
            seen[class as usize] = true;
            count += 1;
        }
    }
    count > 1
}

fn title_priority_cap_active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let raw = std::env::var("LARP_TITLE_PRIORITY_CAP")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let explicit = parse_title_priority_cap(raw.as_deref());
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        let mask = if get(process, &mut allowed, &mut system) != 0 && allowed != 0 {
            allowed
        } else {
            0
        };
        let usable = if mask != 0 {
            mask.count_ones()
        } else {
            std::thread::available_parallelism().map_or(16, |n| n.get() as u32)
        };
        let hybrid = is_hybrid_host(mask);
        let active = should_cap_title_priority(explicit, usable, hybrid);
        if active {
            tracing::info!(
                usable,
                hybrid,
                "thread priority: capping title ABOVE_NORMAL/HIGHEST (1..=2) to NORMAL (0); TIME_CRITICAL (15) & background mode (0x10000/0x20000) untouched (LARP_TITLE_PRIORITY_CAP=0 disables)"
            );
        } else {
            tracing::info!(
                usable,
                hybrid,
                "thread priority: cap disabled via LARP_TITLE_PRIORITY_CAP=0 (pass-through)"
            );
        }
        active
    })
}

/// Intercepts the title's `SetThreadPriority`:
/// 1. Preserves title audio mixer (`0x221_c1f0`) `TIME_CRITICAL` + registers it
///    for MMCSS `"Pro Audio"` (skipped on Wine, W9C+-4).
/// 2. On hybrid P+E or `<=12T` CPUs only, caps non-audio priorities above
///    `ABOVE_NORMAL` (strictly pass-through on homogeneous `>12T` CPUs, W9E-2).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, mut priority: i32) -> i32 {
    use super::audio::scheduling;

    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let rva = THREAD_ENTRY_RVA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&(thread as usize)).copied());
    if let Some(rva) = rva
        && let Some(policy) = scheduling::title_policy(rva, priority)
    {
        let result = set(thread, policy.priority);
        scheduling::note_mixer(thread, policy, result != 0);
        return result;
    }
    if title_priority_cap_active() {
        priority = cap_title_priority(priority);
    }
    set(thread, priority)
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_OPERATION_ABORTED: u32 = 995;
const CREATE_THREAD_MAX_RETRIES: u32 = 2;
const CREATE_THREAD_RETRY_DELAY_MS: u32 = 1;
static CREATE_THREAD_FAIL_LOGS: AtomicU64 = AtomicU64::new(0);

/// Returns retry backoff in ms for a failed host `CreateThread` (`PengVIn 5e286848`,
/// via `18-larpcity-neo aaa8fe6`, GPL-3.0-or-later): retries up to twice, 1 ms apart,
/// strictly on transient `ERROR_NOT_ENOUGH_MEMORY`.
const fn create_thread_retry_delay_ms(error: u32, attempt: u32) -> Option<u32> {
    if error == ERROR_NOT_ENOUGH_MEMORY && attempt < CREATE_THREAD_MAX_RETRIES {
        Some(CREATE_THREAD_RETRY_DELAY_MS)
    } else {
        None
    }
}

fn create_thread_with_retry(
    mut create: impl FnMut() -> *mut c_void,
    mut last_error: impl FnMut() -> u32,
    mut sleep_ms: impl FnMut(u32),
    mut on_failure: impl FnMut(u32, u32),
) -> *mut c_void {
    let mut attempt = 0u32;
    loop {
        let thread = create();
        if !thread.is_null() {
            return thread;
        }
        let error = last_error();
        let Some(delay_ms) = create_thread_retry_delay_ms(error, attempt) else {
            if attempt != 0 || error == ERROR_NOT_ENOUGH_MEMORY {
                on_failure(error, attempt);
            }
            return std::ptr::null_mut();
        };
        attempt += 1;
        sleep_ms(delay_ms);
    }
}

/// Resumes a newly created suspended thread unless the caller asked for
/// `CREATE_SUSPENDED`. On `ResumeThread == u32::MAX`, terminates and closes the
/// suspended thread so it never leaks (`02-larpcity 2aae93b72` `#198`).
fn resume_created_thread(
    thread: *mut c_void,
    flags: u32,
    resume: impl FnOnce(*mut c_void) -> u32,
    terminate: impl FnOnce(*mut c_void),
    close: impl FnOnce(*mut c_void),
) -> bool {
    if flags & CREATE_SUSPENDED != 0 {
        return true;
    }
    if resume(thread) == u32::MAX {
        terminate(thread);
        close(thread);
        return false;
    }
    true
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    let get_last_error = host!("kernel32.dll", "GetLastError": extern "system" fn() -> u32);
    let set_last_error = host!("kernel32.dll", "SetLastError": extern "system" fn(u32));
    let original = (start as usize, parameter as usize);
    // The title's start routine behind ours, which sets the console's
    // floating point mode first ([`title_start`]).
    let (start, parameter, wrapped) = if !start.is_null() && flush_denormals() {
        // SAFETY: the title passes a thread start routine.
        let routine = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(*mut c_void) -> u32>(start) };
        let wrapped = Box::into_raw(Box::new(Start { start: routine, parameter }));
        (title_start as *const c_void, wrapped.cast::<c_void>(), Some(wrapped))
    } else {
        (start, parameter, None)
    };
    let free_wrapped = |wrapped: Option<*mut Start>| {
        if let Some(wrapped) = wrapped {
            // SAFETY: no thread started to consume `wrapped`.
            drop(unsafe { Box::from_raw(wrapped) });
        }
    };
    let spawn_retried = |create_flags: u32| {
        create_thread_with_retry(
            || create(attributes, stack, start, parameter, create_flags, id),
            || get_last_error(),
            |ms| std::thread::sleep(std::time::Duration::from_millis(u64::from(ms))),
            |error, attempts| {
                let n = CREATE_THREAD_FAIL_LOGS.fetch_add(1, Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::error!(
                        error,
                        stack,
                        attempts,
                        failures = n,
                        "thread placement: CreateThread failed after resource-pressure retries"
                    );
                }
                set_last_error(error);
            },
        )
    };
    let is_bink_thread = bink_tier2_enabled()
        && (in_bink_spawn_scope() || is_bink_module_address(original.0));
    if bound_target().is_none() && !recordside::on() && !is_bink_thread {
        let thread = spawn_retried(flags);
        if thread.is_null() {
            free_wrapped(wrapped);
        } else {
            let entry_rva =
                record_thread_entry(thread, original.0 as *const c_void, original.1 as *mut c_void);
            let class = recordside::title_class(original.0, original.1);
            name_title_thread(thread, class, entry_rva, original.0);
        }
        return thread;
    }
    let thread = spawn_retried(flags | CREATE_SUSPENDED);
    if thread.is_null() {
        free_wrapped(wrapped);
        return thread;
    }
    let entry_rva =
        record_thread_entry(thread, original.0 as *const c_void, original.1 as *mut c_void);
    if is_bink_thread {
        let label = if in_bink_spawn_scope() { "bink-async" } else { "bink-dll" };
        set_thread_description(thread, label);
        let _ = place_bink_decode_thread(thread, label);
    } else {
        let class = recordside::title_class(original.0, original.1);
        if recordside::on() {
            recordside::register(thread, class);
        }
        name_title_thread(thread, class, entry_rva, original.0);
        if let Some(mask) = recordside::live_mask(class) {
            bind_mask(thread, Side::Title, mask);
        } else {
            bind(thread, Side::Title);
        }
    }
    let mut resume_error = 0u32;
    if !resume_created_thread(
        thread,
        flags,
        |h| {
            let resumed = host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(h);
            if resumed == u32::MAX {
                resume_error = get_last_error();
            }
            resumed
        },
        |h| {
            let terminate = host!("kernel32.dll", "TerminateThread": extern "system" fn(*mut c_void, u32) -> i32);
            if terminate(h, ERROR_OPERATION_ABORTED) == 0 {
                let error = get_last_error();
                tracing::warn!(error, "thread placement: TerminateThread failed after ResumeThread failure");
            }
        },
        |h| {
            host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(h);
        },
    ) {
        if let Some(map) = THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&(thread as usize));
        }
        free_wrapped(wrapped);
        tracing::warn!(
            error = resume_error,
            "thread placement: ResumeThread failed; terminated and closed suspended title thread"
        );
        set_last_error(resume_error);
        return std::ptr::null_mut();
    }
    thread
}

/// Logical-processor threshold below which wrapped console core indices float
/// across all available logical CPUs instead of colliding on an overloaded host core.
const LOW_LP_UNWRAP_THRESHOLD: u32 = 13;

/// Returns `true` when `console_mask` requests a console processor index
/// `>= own_cpus` on a host with fewer than 13 logical processors (`<= 12T`).
///
/// Hosts with `own_cpus >= 13` (including all `16T+` CPUs) are unaffected.
const fn wraps_on_low_lp(console_mask: u64, own_cpus: u32) -> bool {
    if own_cpus == 0
        || own_cpus >= LOW_LP_UNWRAP_THRESHOLD
        || console_mask == 0
        || (console_mask >> CONSOLE_PROCESSORS) != 0
    {
        return false;
    }
    console_mask >= (1u64 << own_cpus)
}

/// Returns `(process_allowed_mask, own_cpu_count)` cached once per process.
/// On multi-group hosts (`>= 65` LPs), reports `own_cpu_count >= 65` so `< 13`-LP
/// unwrapping never fires.
fn process_allowed_info() -> (usize, u32) {
    static INFO: OnceLock<(usize, u32)> = OnceLock::new();
    *INFO.get_or_init(|| {
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        let mask = if get(process, &mut allowed, &mut system) != 0 && allowed != 0 {
            allowed
        } else {
            0
        };
        let multi_group = classed_cores_grouped()
            .is_ok_and(|g| g.iter().any(|&(_, gm)| gm.group != 0));
        let own_cpus = if multi_group {
            let n = classed_cores_grouped()
                .map(|g| g.iter().map(|&(_, gm)| gm.mask.count_ones()).sum::<u32>())
                .unwrap_or(65);
            n.max(LOW_LP_UNWRAP_THRESHOLD)
        } else if mask != 0 {
            mask.count_ones()
        } else {
            std::thread::available_parallelism().map_or(16, |n| n.get() as u32)
        };
        (mask, own_cpus)
    })
}

/// Resolves an affinity mask for `SetThreadAffinityMask` outside `Mode::Fast`:
/// on `< 13`-LP hosts, any console mask wrapping `>= own_cpus` floats across
/// `allowed_mask` (all available logical CPUs) instead of pinning two heavy
/// console threads onto the same host core.
const fn resolve_low_lp_affinity(requested_mask: usize, own_cpus: u32, allowed_mask: usize) -> usize {
    if allowed_mask != 0 && wraps_on_low_lp(requested_mask as u64, own_cpus) {
        allowed_mask
    } else {
        requested_mask
    }
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on even on
/// uniform single-CCD hosts so Xbox single-core pinning masks cannot stack hot
/// threads onto the same host core; in [`Mode::Title`], wrapped console core
/// masks on `< 13`-LP hosts float across all available logical CPUs; in
/// [`Mode::Free`], passed through as asked.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    static SAID_LOW_LP: std::sync::Once = std::sync::Once::new();
    let mode = mode();
    let (allowed, own_cpus) = process_allowed_info();
    if mode == Mode::Fast {
        let effective = bound_to().unwrap_or(if allowed != 0 { allowed } else { mask.max(1) });
        SAID.call_once(|| {
            tracing::debug!(
                asked = listed(mask as u64),
                effective = listed(effective as u64),
                "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on in fast mode"
            )
        });
        effective
    } else {
        let target = if mode == Mode::Title {
            let resolved = resolve_low_lp_affinity(mask, own_cpus, allowed);
            if resolved != mask {
                SAID_LOW_LP.call_once(|| {
                    tracing::info!(
                        asked = listed(mask as u64),
                        own_cpus,
                        effective = listed(resolved as u64),
                        "thread placement: wrapped console core mask on <13-LP host floated across all available logical CPUs"
                    );
                });
            }
            resolved
        } else {
            mask
        };
        host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, target)
    }
}

fn host_cores_grouped() -> Result<[GroupMask; CONSOLE_PROCESSORS], NoCores> {
    let found = classed_cores_grouped()?;
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<GroupMask> = found
        .iter()
        .filter(|core| core.0 == fastest && core.1.mask != 0)
        .map(|core| core.1)
        .collect();
    masks.sort_unstable_by_key(|gm| (gm.group, gm.mask.trailing_zeros()));
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors mapped onto a single host processor group.
    Host(GroupMask),
    /// A mask of console processors on a host with no core for each (or a mask
    /// spanning two processor groups): the thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed_from_cores(mask: u64, cores: &[GroupMask; CONSOLE_PROCESSORS]) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    let mut target_group: Option<u16> = None;
    let mut target_mask = 0u64;
    for k in 0..CONSOLE_PROCESSORS {
        if mask >> k & 1 == 1 {
            let gm = cores[k];
            if let Some(g) = target_group
                && g != gm.group
            {
                return Placed::Dropped;
            }
            target_group = Some(gm.group);
            target_mask |= gm.mask;
        }
    }
    match target_group {
        Some(group) if target_mask != 0 => Placed::Host(GroupMask { group, mask: target_mask }),
        _ => Placed::Dropped,
    }
}

fn placed_with_lp_count(
    mask: u64,
    own_cpus: u32,
    cores: Option<&[GroupMask; CONSOLE_PROCESSORS]>,
) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    if wraps_on_low_lp(mask, own_cpus) {
        return Placed::Dropped;
    }
    match cores {
        Some(cores) => placed_from_cores(mask, cores),
        None => Placed::Dropped,
    }
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    let (_, own_cpus) = process_allowed_info();
    if wraps_on_low_lp(mask, own_cpus) {
        return Placed::Dropped;
    }
    placed_with_lp_count(mask, own_cpus, cores().as_ref().ok())
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
/// Console processors assigned to the title's command-list recording threads (8..=12).
const RECORDING_PROCESSORS: u64 = 0x1F00;
const PRIORITY_ABOVE_NORMAL: i32 = 1;
const PRIORITY_HIGHEST: i32 = 2;
static RECORD_PRIORITY_RAISED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Wave B.1 (Wall V2-6 / D-OFF #1): target priority for console recording threads (8..=12).
/// Defaults to `THREAD_PRIORITY_ABOVE_NORMAL (+1)` (Tier 1 parity with Render/Submit/`larp-submit`/
/// `larp-encode-*`/`larp-relay`), `LARP_RECORD_PRIORITY=highest` uses `+2`, `=0` disables.
fn recording_priority_target() -> Option<i32> {
    static TARGET: OnceLock<Option<i32>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let target = match std::env::var("LARP_RECORD_PRIORITY")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false" | "no") => None,
            Some("highest" | "2") => Some(PRIORITY_HIGHEST),
            _ => Some(PRIORITY_ABOVE_NORMAL),
        };
        if let Some(p) = target {
            tracing::info!(
                priority = p,
                "recording threads: Tier 1 priority enabled (LARP_RECORD_PRIORITY=0 disables, =highest for +2)"
            );
        }
        target
    })
}

fn maybe_raise_recording_priority(thread: *mut c_void, mask: u64) {
    let Some(target) = recording_priority_target() else {
        return;
    };
    if mask == 0 || mask & !RECORDING_PROCESSORS != 0 {
        return;
    }
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    if set(thread, target) == 0 {
        if RECORD_PRIORITY_RAISED[1].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(priority = target, error = %std::io::Error::last_os_error(), "recording threads: SetThreadPriority refused");
        }
        return;
    }
    if RECORD_PRIORITY_RAISED[0].fetch_add(1, Relaxed) == 0 {
        tracing::info!(console = listed(mask), priority = target, "recording threads: raised to Tier 1 priority");
    }
}

/// Validates `GROUP_AFFINITY.Group` against `GetActiveProcessorGroupCount()` (`02-larpcity #198`).
const fn validate_group_affinity(group: u16, active_groups: u16) -> bool {
    group == 0 || (active_groups > 0 && group < active_groups)
}

pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    if asked.group != 0 {
        let active_groups = host!("kernel32.dll", "GetActiveProcessorGroupCount": extern "system" fn() -> u16)();
        if !validate_group_affinity(asked.group, active_groups) {
            host!("kernel32.dll", "SetLastError": extern "system" fn(u32))(ERROR_INVALID_PARAMETER);
            return 0;
        }
    }
    maybe_raise_recording_priority(thread, asked.mask as u64);
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(gm) => {
            let host = GroupAffinity { mask: gm.mask as usize, group: gm.group, reserved: [0; 3] };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(gm.mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// What `LARP_PRIORITY_BOOST` asks for about the title's
/// `SetProcessPriorityBoost` (the title turns the host's wake boost off for
/// the whole process at startup, so the layer's threads lose it too):
/// - unset/`keep`/`1`/`on`: calls asking to disable priority boost are answered
///   done without calling Windows, keeping wake boost on (default); calls asking
///   it on pass through;
/// - `0`/`off`: passed on as asked;
/// - `report`: counted and logged, passed on as asked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Boost {
    Off,
    Report,
    Keep,
}

fn parse_boost(raw: Option<&str>) -> Boost {
    match raw.map(str::trim) {
        None | Some("") | Some("keep") | Some("1") | Some("on") => Boost::Keep,
        Some("0") | Some("off") => Boost::Off,
        Some("report") => Boost::Report,
        Some(other) => {
            tracing::warn!("priority boost: LARP_PRIORITY_BOOST={other} is neither keep, report, nor 0; keeping wake boost on");
            Boost::Keep
        }
    }
}

fn boost_mode() -> Boost {
    static MODE: OnceLock<Boost> = OnceLock::new();
    *MODE.get_or_init(|| parse_boost(std::env::var("LARP_PRIORITY_BOOST").ok().as_deref()))
}

fn boost_text() -> &'static str {
    match boost_mode() {
        Boost::Off => "unset",
        Boost::Report => "report",
        Boost::Keep => "keep",
    }
}

/// The title's `SetProcessPriorityBoost` calls: all, asking boost off, held back.
static BOOST_CALLS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn boost_now() -> Option<bool> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessPriorityBoost": extern "system" fn(*mut c_void, *mut i32) -> i32);
    let mut disabled = 0i32;
    (get(process, &mut disabled) != 0).then_some(disabled != 0)
}

fn boost_now_text() -> &'static str {
    match boost_now() {
        Some(true) => "off",
        Some(false) => "on",
        None => "not told",
    }
}

/// Opt-in `SetProcessPriorityBoost` interception (`LARP_PRIORITY_BOOST=report|keep`).
pub extern "system" fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    let set = host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32);
    let mode = boost_mode();
    if mode == Boost::Off {
        return set(process, disable);
    }
    BOOST_CALLS[0].fetch_add(1, Relaxed);
    if disable != 0 {
        BOOST_CALLS[1].fetch_add(1, Relaxed);
    }
    let own = {
        let id = host!("kernel32.dll", "GetProcessId": extern "system" fn(*mut c_void) -> u32)(process);
        id != 0 && id == host!("kernel32.dll", "GetCurrentProcessId": extern "system" fn() -> u32)()
    };
    if disable != 0 && mode == Boost::Keep {
        BOOST_CALLS[2].fetch_add(1, Relaxed);
        tracing::info!(
            disable,
            own_process = own,
            calls = BOOST_CALLS[0].load(Relaxed),
            boost_now = boost_now_text(),
            "priority boost (LARP_PRIORITY_BOOST=keep): title asked wake boost off; answered done, not passed on"
        );
        return 1;
    }
    let done = set(process, disable);
    tracing::info!(
        disable,
        own_process = own,
        done,
        calls = BOOST_CALLS[0].load(Relaxed),
        boost_now = boost_now_text(),
        "priority boost (LARP_PRIORITY_BOOST={}): title SetProcessPriorityBoost passed on as asked",
        boost_text()
    );
    done
}

/// The title's `SetThreadPriorityBoost` calls: all, asking boost off, held back.
static THREAD_BOOST_CALLS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `SetThreadPriorityBoost` interception sharing `LARP_PRIORITY_BOOST`
/// (adapted from `TrustNo1/Darner` `31fd6961`, GPL-3.0-or-later).
pub extern "system" fn SetThreadPriorityBoost(thread: *mut c_void, disable: i32) -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    let set = host!("kernel32.dll", "SetThreadPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32);
    let mode = boost_mode();
    if mode == Boost::Off {
        return set(thread, disable);
    }
    let n = THREAD_BOOST_CALLS[0].fetch_add(1, Relaxed) + 1;
    if disable != 0 {
        THREAD_BOOST_CALLS[1].fetch_add(1, Relaxed);
    }
    if disable != 0 && mode == Boost::Keep {
        THREAD_BOOST_CALLS[2].fetch_add(1, Relaxed);
        if n <= 4 {
            tracing::info!(
                disable,
                calls = n,
                "priority boost (LARP_PRIORITY_BOOST=keep): title SetThreadPriorityBoost asked wake boost off; answered done, not passed on"
            );
        }
        return 1;
    }
    let done = set(thread, disable);
    if n <= 4 {
        tracing::info!(
            disable,
            done,
            calls = n,
            "priority boost (LARP_PRIORITY_BOOST={}): title SetThreadPriorityBoost passed on as asked",
            boost_text()
        );
    }
    done
}

fn boost_start() {
    if boost_mode() == Boost::Off {
        return;
    }
    tracing::info!(
        "priority boost (LARP_PRIORITY_BOOST={}): {}; process wake boost is {} now",
        boost_text(),
        if boost_mode() == Boost::Keep {
            "calls asking wake boost off are answered done and not passed on"
        } else {
            "calls are counted and passed on as asked"
        },
        boost_now_text()
    );
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(SetThreadPriority),
            hle_export!(CreateThread),
            hle_export!(SetProcessPriorityBoost),
            hle_export!(SetThreadPriorityBoost),
        ],
    }
}

fn min_bound_threads(pin_symmetric: bool) -> u32 {
    if pin_symmetric { 8 } else { 12 }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, DualCcdMode, largest_cache_mask, largest_cache_mask_with,
        min_bound_threads, parse_pin_symmetric, resolve_placement_mode, select_l3_mask_and_mode,
    };

    #[test]
    fn dual_ccd_mode_classification_and_hybrid_floor() {
        let first = 0xFFFFu64;
        let second = 0xFFFF_0000u64;
        assert_eq!(
            select_l3_mask_and_mode(&[(32, second), (32, first)], first | second, false),
            (first | second, DualCcdMode::SymmetricDualCcdUnpinned)
        );
        assert_eq!(
            select_l3_mask_and_mode(&[(32, second), (32, first)], first | second, true),
            (first, DualCcdMode::SymmetricDualCcdPinned)
        );
        let twelve_a = 0x0FFFu64;
        let twelve_b = 0x0FFF_0000u64;
        assert_eq!(
            select_l3_mask_and_mode(&[(32, twelve_a), (32, twelve_b)], twelve_a | twelve_b, true),
            (twelve_a | twelve_b, DualCcdMode::SymmetricDualCcdTooSmall)
        );
        assert_eq!(
            select_l3_mask_and_mode(&[(96, second), (32, first)], first | second, false),
            (second, DualCcdMode::AsymmetricX3dPinned)
        );
        assert_eq!(
            resolve_placement_mode(DualCcdMode::SymmetricDualCcdUnpinned, first | second, first | second, 12),
            DualCcdMode::SymmetricDualCcdUnpinned
        );
        assert_eq!(
            resolve_placement_mode(DualCcdMode::SingleDomainUnpinned, 0xFF, 0xFFFF, 12),
            DualCcdMode::HybridPcoreUnpinnedLowLp
        );
        assert_eq!(
            resolve_placement_mode(DualCcdMode::SingleDomainUnpinned, 0x0FFF, 0xFFFF, 12),
            DualCcdMode::PinnedFastClass
        );
        assert_eq!(
            resolve_placement_mode(DualCcdMode::AsymmetricX3dPinned, 0x0FFF, 0x0FFF_FFFF, 12),
            DualCcdMode::AsymmetricX3dPinned
        );
        assert_eq!(DualCcdMode::SymmetricDualCcdUnpinned.as_str(), "symmetric_dual_ccd_unpinned");
        assert_eq!(DualCcdMode::HybridPcoreUnpinnedLowLp.as_str(), "hybrid_pcore_unpinned_low_lp");
    }

    #[test]
    fn symmetric_l3_domains_stay_unioned_by_default_and_pin_only_when_opted_in() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert!(!parse_pin_symmetric(None, None));
        assert!(!parse_pin_symmetric(Some("0"), Some("1")));
        assert!(parse_pin_symmetric(Some("1"), None));
        assert!(parse_pin_symmetric(None, Some("1")));
        assert_eq!(min_bound_threads(false), 12);
        assert_eq!(min_bound_threads(true), 8);
        assert_eq!(
            largest_cache_mask_with(&[(32, second), (32, first)], first | second, false),
            first | second
        );
        assert_eq!(
            largest_cache_mask_with(&[(32, second), (32, first)], first | second, true),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask_with(&[(32, first), (32, second)], first | second, true),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask_with(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen,
                false
            ),
            fourteen | second_fourteen
        );
        assert_eq!(
            largest_cache_mask_with(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen,
                true
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask_with(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen,
                true
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    #[test]
    fn priority_boost_defaults_keep_and_parses_off_report() {
        use super::{Boost, parse_boost};
        assert_eq!(parse_boost(None), Boost::Keep);
        assert_eq!(parse_boost(Some("")), Boost::Keep);
        assert_eq!(parse_boost(Some("0")), Boost::Off);
        assert_eq!(parse_boost(Some("off")), Boost::Off);
        assert_eq!(parse_boost(Some("report")), Boost::Report);
        assert_eq!(parse_boost(Some(" keep ")), Boost::Keep);
        assert_eq!(parse_boost(Some("bogus")), Boost::Keep);
    }

    #[test]
    fn title_priority_cap_caps_above_normal_and_preserves_audio_and_bg_modes() {
        use super::{
            PRIORITY_ABOVE_NORMAL, PRIORITY_HIGHEST, PRIORITY_MODE_BACKGROUND_BEGIN,
            PRIORITY_MODE_BACKGROUND_END, PRIORITY_TIME_CRITICAL, cap_title_priority,
            parse_title_priority_cap, should_cap_title_priority,
        };
        // W18C-2 (09-darner 0feb1b3e): default ON across all CPUs including homogeneous >12T.
        for (cpus, hybrid) in [(8, false), (12, false), (16, false), (32, false), (20, true), (24, true)] {
            assert!(should_cap_title_priority(None, cpus, hybrid), "cpus={cpus} hybrid={hybrid}");
        }
        // Explicit env overrides win (`LARP_TITLE_PRIORITY_CAP=0` disables).
        assert!(should_cap_title_priority(parse_title_priority_cap(Some("1")), 32, false));
        assert!(!should_cap_title_priority(parse_title_priority_cap(Some("0")), 32, false));
        assert!(!should_cap_title_priority(parse_title_priority_cap(Some("0")), 12, true));
        assert_eq!(parse_title_priority_cap(Some("auto")), None);

        // Rule: `if given <= 2 { given.min(0) } else { given }`.
        assert_eq!(cap_title_priority(-15), -15);
        assert_eq!(cap_title_priority(-2), -2);
        assert_eq!(cap_title_priority(-1), -1);
        assert_eq!(cap_title_priority(0), 0);
        assert_eq!(cap_title_priority(PRIORITY_ABOVE_NORMAL), 0);
        assert_eq!(cap_title_priority(PRIORITY_HIGHEST), 0);
        assert_eq!(cap_title_priority(PRIORITY_TIME_CRITICAL), PRIORITY_TIME_CRITICAL);
        assert_eq!(cap_title_priority(PRIORITY_MODE_BACKGROUND_BEGIN), PRIORITY_MODE_BACKGROUND_BEGIN);
        assert_eq!(cap_title_priority(PRIORITY_MODE_BACKGROUND_END), PRIORITY_MODE_BACKGROUND_END);
    }

    #[test]
    fn bulk_pin_waits_past_boot_splash_and_unpins_on_backlog_in_after_warm() {
        use super::{BulkMode, WARM_FALLBACK_FRAMES, next_bulk_pin_action, warm_over_state};
        // Splash/boot frames before 180 stay unpinned so initial streaming uses all cores.
        assert_eq!(warm_over_state(false, false, 30), (false, false));
        assert_eq!(warm_over_state(false, false, WARM_FALLBACK_FRAMES - 1), (false, false));
        assert_eq!(warm_over_state(false, false, WARM_FALLBACK_FRAMES), (true, false));
        // Shader warm (`holding_input=true`) defers pinning and flips immediately once released.
        assert_eq!(warm_over_state(true, false, 200), (false, true));
        assert_eq!(warm_over_state(false, true, 5), (true, true));

        // `AfterWarm`: stays unpinned while warming, pins when calm, unpins during deep backlog.
        assert_eq!(next_bulk_pin_action(BulkMode::AfterWarm, false, false, true), None);
        assert_eq!(next_bulk_pin_action(BulkMode::AfterWarm, true, false, true), Some(true));
        assert_eq!(next_bulk_pin_action(BulkMode::AfterWarm, true, true, true), None);
        assert_eq!(next_bulk_pin_action(BulkMode::AfterWarm, true, true, false), Some(false));
        assert_eq!(next_bulk_pin_action(BulkMode::AfterWarm, true, false, false), None);
        // Explicit `On` always pins; `Off` never pins.
        assert_eq!(next_bulk_pin_action(BulkMode::On, false, false, false), Some(true));
        assert_eq!(next_bulk_pin_action(BulkMode::On, true, true, false), None);
        assert_eq!(next_bulk_pin_action(BulkMode::Off, true, false, true), None);
        assert_eq!(next_bulk_pin_action(BulkMode::Off, true, true, true), Some(false));
    }

    #[test]
    fn create_thread_retries_only_not_enough_memory_up_to_twice() {
        use super::{
            CREATE_THREAD_RETRY_DELAY_MS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
            create_thread_retry_delay_ms, create_thread_with_retry,
        };
        use std::ffi::c_void;

        assert_eq!(create_thread_retry_delay_ms(ERROR_NOT_ENOUGH_MEMORY, 0), Some(CREATE_THREAD_RETRY_DELAY_MS));
        assert_eq!(create_thread_retry_delay_ms(ERROR_NOT_ENOUGH_MEMORY, 1), Some(CREATE_THREAD_RETRY_DELAY_MS));
        assert_eq!(create_thread_retry_delay_ms(ERROR_NOT_ENOUGH_MEMORY, 2), None);
        assert_eq!(create_thread_retry_delay_ms(ERROR_INVALID_PARAMETER, 0), None);

        // Recovers on 3rd attempt (after 2 retries).
        let sentinel = 0x1234usize as *mut c_void;
        let mut calls = 0u32;
        let mut sleeps = Vec::new();
        let mut failures = 0u32;
        let got = create_thread_with_retry(
            || {
                calls += 1;
                if calls < 3 { std::ptr::null_mut() } else { sentinel }
            },
            || ERROR_NOT_ENOUGH_MEMORY,
            |ms| sleeps.push(ms),
            |_, _| failures += 1,
        );
        assert_eq!(got, sentinel);
        assert_eq!(calls, 3);
        assert_eq!(sleeps, vec![1, 1]);
        assert_eq!(failures, 0);

        // Exhausts after 2 retries and notifies failure once.
        let mut calls = 0u32;
        let mut sleeps = Vec::new();
        let mut logged = None;
        let got = create_thread_with_retry(
            || {
                calls += 1;
                std::ptr::null_mut()
            },
            || ERROR_NOT_ENOUGH_MEMORY,
            |ms| sleeps.push(ms),
            |err, att| logged = Some((err, att)),
        );
        assert!(got.is_null());
        assert_eq!(calls, 3);
        assert_eq!(sleeps, vec![1, 1]);
        assert_eq!(logged, Some((ERROR_NOT_ENOUGH_MEMORY, 2)));

        // Non-OOM errors fail immediately without sleeping.
        let mut calls = 0u32;
        let mut sleeps = 0u32;
        let got = create_thread_with_retry(
            || {
                calls += 1;
                std::ptr::null_mut()
            },
            || ERROR_INVALID_PARAMETER,
            |_| sleeps += 1,
            |_, _| panic!("non-OOM initial error must not log retry failure"),
        );
        assert!(got.is_null());
        assert_eq!(calls, 1);
        assert_eq!(sleeps, 0);
    }

    #[test]
    fn failed_resume_terminates_and_closes_and_suspended_skips_resume() {
        use super::{CREATE_SUSPENDED, resume_created_thread};
        use std::ffi::c_void;

        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let events = std::cell::RefCell::new(Vec::new());
        assert!(!resume_created_thread(
            thread,
            0,
            |h| {
                assert_eq!(h, thread);
                u32::MAX
            },
            |h| {
                assert_eq!(h, thread);
                events.borrow_mut().push("terminate");
            },
            |h| {
                assert_eq!(h, thread);
                events.borrow_mut().push("close");
            },
        ));
        assert_eq!(*events.borrow(), vec!["terminate", "close"]);

        assert!(resume_created_thread(
            thread,
            CREATE_SUSPENDED,
            |_| panic!("must not resume CREATE_SUSPENDED thread"),
            |_| panic!("must not terminate"),
            |_| panic!("must not close"),
        ));
    }

    #[test]
    fn invalid_non_zero_processor_group_is_rejected() {
        use super::validate_group_affinity;
        assert!(validate_group_affinity(0, 1));
        assert!(validate_group_affinity(0, 0));
        assert!(!validate_group_affinity(1, 1));
        assert!(!validate_group_affinity(1, 0));
        assert!(validate_group_affinity(1, 2));
        assert!(!validate_group_affinity(2, 2));
    }

    #[test]
    fn split_l3_guard_rejects_unequal_x3d_zen5c_clipped_and_inconsistent_layouts() {
        use super::{fast_l3_coverage_ok, validate_split_l3_topology};
        let smt16: Vec<(u8, u64)> = (0..16).map(|i| (0, 3u64 << (i * 2))).collect();
        // Symmetric dual-CCD (e.g. 9950X): accepted.
        assert_eq!(
            validate_split_l3_topology(0xffff_ffff, &smt16, &[(32 << 20, 0xffff), (32 << 20, 0xffff_0000)]),
            Some([0xffff, 0xffff_0000])
        );
        // Unequal dual-CCD X3D (e.g. 9950X3D 96 MiB + 32 MiB): rejected for equal SplitL3.
        assert_eq!(
            validate_split_l3_topology(0xffff_ffff, &smt16, &[(96 << 20, 0xffff), (32 << 20, 0xffff_0000)]),
            None
        );
        // Unknown zero-size L3, overlapping masks, partial coverage, clipped SMT sibling: rejected.
        assert_eq!(validate_split_l3_topology(0xffff_ffff, &smt16, &[(0, 0xffff), (0, 0xffff_0000)]), None);
        assert_eq!(validate_split_l3_topology(0xffff_ffff, &smt16, &[(32, 0x1ffff), (32, 0xffff_0000)]), None);
        assert_eq!(validate_split_l3_topology(0xffff_ffff, &smt16, &[(32, 0x0fff), (32, 0xffff_0000)]), None);
        assert_eq!(validate_split_l3_topology(0x0f0f_0f0f, &smt16, &[(32, 0xffff), (32, 0xffff_0000)]), Some([0x0f0f, 0x0f0f_0000]));
        assert_eq!(validate_split_l3_topology(0x5555_5555, &smt16, &[(32, 0xffff), (32, 0xffff_0000)]), None);
        // Mixed Zen 5 + Zen 5c core classes: rejected for SplitL3; uneven fast L3 rejected.
        let mut zen5_5c: Vec<(u8, u64)> = (0..12).map(|i| (0, 3u64 << (i * 2))).collect();
        for core in &mut zen5_5c[..4] {
            core.0 = 1;
        }
        assert_eq!(
            validate_split_l3_topology(0x00ff_ffff, &zen5_5c, &[(16 << 20, 0x00ff), (8 << 20, 0xffff00)]),
            None
        );
        assert!(fast_l3_coverage_ok(&[(16 << 20, 0x00ff)], 0x00ff));
        assert!(!fast_l3_coverage_ok(&[(0, 0x00ff)], 0x00ff));
        assert!(!fast_l3_coverage_ok(&[(16 << 20, 0x000f), (8 << 20, 0x00f0)], 0x00ff));
    }

    #[test]
    fn audio_cores_and_bink_tier2_placement_policies() {
        use super::{
            AudioCores, PRIORITY_BELOW_NORMAL, PRIORITY_NORMAL, bink_decode_thread_policy,
            parse_audio_cores, parse_bink_priority, select_audio_cores_mask,
        };
        assert_eq!(parse_audio_cores(None), AudioCores::Auto);
        assert_eq!(parse_audio_cores(Some("auto")), AudioCores::Auto);
        assert_eq!(parse_audio_cores(Some("ECO")), AudioCores::Eco);
        assert_eq!(parse_audio_cores(Some("fast")), AudioCores::Fast);
        assert_eq!(parse_audio_cores(Some("PRIMARY")), AudioCores::Primary);
        assert_eq!(parse_audio_cores(Some("all")), AudioCores::All);
        assert_eq!(parse_audio_cores(Some("0")), AudioCores::All);

        // Hybrid 8P (0x00FF) + 8E (0xFF00) host (allowed = 0xFFFF).
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x00FF), Some(0xFF00), 0xFFFF),
            ("eco", Some(0xFF00))
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Eco, Some(0x00FF), Some(0xFF00), 0xFFFF),
            ("eco", Some(0xFF00))
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::All, Some(0x00FF), Some(0xFF00), 0xFFFF),
            ("all", None)
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Fast, Some(0x00FF), Some(0xFF00), 0xFFFF),
            ("fast", Some(0x00FF))
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Primary, Some(0x00FF), Some(0xFF00), 0xFFFF),
            ("primary", Some(0x0003))
        );
        // Uniform host (fast_mask = None, hybrid_e_mask = None).
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, None, None, 0xFFFF),
            ("all", None)
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Fast, None, None, 0xFFFF),
            ("all", None)
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Primary, None, None, 0xFFFF),
            ("primary", Some(0x0003))
        );
        // Narrow 2-CPU host: Primary matches allowed so returns None (no redundant pin).
        assert_eq!(
            select_audio_cores_mask(AudioCores::Primary, None, None, 0x0003),
            ("all", None)
        );

        // Bink2 Tier-2 policy: routes onto slow_mask at BELOW_NORMAL by default, NORMAL on override.
        assert_eq!(parse_bink_priority(None), PRIORITY_BELOW_NORMAL);
        assert_eq!(parse_bink_priority(Some("normal")), PRIORITY_NORMAL);
        assert_eq!(
            bink_decode_thread_policy(true, Some(0xFF00), 0xFFFF, PRIORITY_BELOW_NORMAL),
            (Some(0xFF00), PRIORITY_BELOW_NORMAL)
        );
        assert_eq!(
            bink_decode_thread_policy(true, None, 0xFFFF, PRIORITY_NORMAL),
            (None, PRIORITY_NORMAL)
        );
        assert_eq!(
            bink_decode_thread_policy(false, Some(0xFF00), 0xFFFF, PRIORITY_BELOW_NORMAL),
            (None, PRIORITY_NORMAL)
        );
        assert_eq!(
            bink_decode_thread_policy(true, Some(0xFFFF), 0xFFFF, PRIORITY_BELOW_NORMAL),
            (None, PRIORITY_BELOW_NORMAL)
        );
    }

    #[test]
    fn audio_cores_hybrid_eco_and_gh78_non_hybrid() {
        use super::{AudioCores, hybrid_e_mask_from_cores, select_audio_cores_mask};

        // i7-14650HX: 8P SMT (16 LPs, class 1) + 8E (8 LPs, class 0) = 24T.
        let mut hx_cores = Vec::with_capacity(16);
        for p in 0..8 {
            hx_cores.push((1u8, 0b11u64 << (p * 2)));
        }
        for e in 0..8 {
            hx_cores.push((0u8, 1u64 << (16 + e)));
        }
        let hx_allowed = 0x00FF_FFFFu64;
        let hx_eco = hybrid_e_mask_from_cores(&hx_cores, hx_allowed, 0);
        assert_eq!(hx_eco, Some(0x00FF_0000));
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x0000_FFFF), hx_eco.map(|m| m as usize), hx_allowed as usize),
            ("eco", Some(0x00FF_0000))
        );
        // With 50% E-core share lent to title (4 remain), Auto stays on the 4 remaining E-cores.
        let hx_eco_50 = hybrid_e_mask_from_cores(&hx_cores, hx_allowed, 50);
        assert_eq!(hx_eco_50, Some(0x00F0_0000));
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x0000_FFFF), hx_eco_50.map(|m| m as usize), hx_allowed as usize),
            ("eco", Some(0x00F0_0000))
        );
        // With 75% E-core share lent to title (2 remain < MIN_AUDIO_ECO_CORES=4), Auto falls back to Fast.
        let hx_eco_75 = hybrid_e_mask_from_cores(&hx_cores, hx_allowed, 75);
        assert_eq!(hx_eco_75, Some(0x00C0_0000));
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x0000_FFFF), hx_eco_75.map(|m| m as usize), hx_allowed as usize),
            ("fast", Some(0x0000_FFFF))
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Eco, Some(0x0000_FFFF), hx_eco_75.map(|m| m as usize), hx_allowed as usize),
            ("eco", Some(0x00C0_0000))
        );

        // 4P+4E (popcount 4 == MIN_AUDIO_ECO_CORES): Auto offloads to E-cores.
        let hybrid_4e: Vec<(u8, u64)> = (0..4)
            .map(|p| (1u8, 0b11u64 << (p * 2)))
            .chain((0..4).map(|e| (0u8, 1u64 << (8 + e))))
            .collect();
        let eco_4e = hybrid_e_mask_from_cores(&hybrid_4e, 0x0FFF, 0);
        assert_eq!(eco_4e, Some(0x0F00));
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, None, eco_4e.map(|m| m as usize), 0x0FFF),
            ("eco", Some(0x0F00))
        );

        // 4P+2E (popcount 2 < 4): Auto avoids crowding 4 audio threads onto 2 E-cores.
        let hybrid_2e: Vec<(u8, u64)> = (0..4)
            .map(|p| (1u8, 0b11u64 << (p * 2)))
            .chain((0..2).map(|e| (0u8, 1u64 << (8 + e))))
            .collect();
        let eco_2e = hybrid_e_mask_from_cores(&hybrid_2e, 0x03FF, 0);
        assert_eq!(eco_2e, Some(0x0300));
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x00FF), eco_2e.map(|m| m as usize), 0x03FF),
            ("fast", Some(0x00FF))
        );
        assert_eq!(
            select_audio_cores_mask(AudioCores::Eco, Some(0x00FF), eco_2e.map(|m| m as usize), 0x03FF),
            ("eco", Some(0x0300))
        );

        // 8C/16T non-hybrid (e.g. Ryzen 7 7700X, uniform class 0): never routed to E-cores.
        let zen_8c: Vec<(u8, u64)> = (0..8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        assert_eq!(hybrid_e_mask_from_cores(&zen_8c, 0xFFFF, 0), None);
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, None, None, 0xFFFF),
            ("all", None)
        );
        // Dual-CCD uniform AMD (e.g. 9950X3D, all class 0): stays on preferred CCD (`fast_mask`),
        // never pushed onto CCD1 by `hybrid_e_mask_from_cores`.
        let amd_dual: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        assert_eq!(hybrid_e_mask_from_cores(&amd_dual, 0xFFFF_FFFF, 0), None);
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, Some(0x0000_FFFF), None, 0xFFFF_FFFF),
            ("fast", Some(0x0000_FFFF))
        );

        // 6C/12T non-hybrid (i7-8700K, GH #78): unrestricted across all 12 threads.
        let cpu_6c12t: Vec<(u8, u64)> = (0..6).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        assert_eq!(hybrid_e_mask_from_cores(&cpu_6c12t, 0x0FFF, 0), None);
        assert_eq!(
            select_audio_cores_mask(AudioCores::Auto, None, None, 0x0FFF),
            ("all", None)
        );
    }

    fn core_entry_group(class: u8, smt: bool, group: u16, mask: u64) -> Vec<u8> {
        let mut r = vec![0u8; 48];
        r[4..8].copy_from_slice(&48u32.to_le_bytes());
        r[8] = u8::from(smt);
        r[9] = class;
        r[30..32].copy_from_slice(&1u16.to_le_bytes());
        r[32..40].copy_from_slice(&mask.to_le_bytes());
        r[40..42].copy_from_slice(&group.to_le_bytes());
        r
    }

    fn cache_entry_groups(bytes: u32, groups: &[(u16, u64)]) -> Vec<u8> {
        let gc = groups.len().max(1);
        let size = 40 + gc * 16;
        let mut r = vec![0u8; size];
        r[0..4].copy_from_slice(&2u32.to_le_bytes());
        r[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        r[8] = 3; // L3
        r[12..16].copy_from_slice(&bytes.to_le_bytes());
        r[38..40].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for (i, &(group, mask)) in groups.iter().enumerate() {
            let off = 40 + i * 16;
            r[off..off + 8].copy_from_slice(&mask.to_le_bytes());
            r[off + 8..off + 10].copy_from_slice(&group.to_le_bytes());
        }
        r
    }

    #[test]
    fn multi_group_96t_and_128t_placement_parses_without_failing_closed() {
        use super::{
            GroupMask, Placed, normalize_group_masks, parse_classed_cores_grouped,
            parse_l3_caches_grouped, placed_from_cores, resolve_group_placement_mode,
            select_l3_group_masks_and_mode,
        };

        // 96T (2 groups x 48T, 3 CCDs x 16T per group, equal 32 MiB L3).
        let g48 = (1u64 << 48) - 1;
        let mut entries_96 = Vec::new();
        let mut caches_96 = Vec::new();
        for group in 0..2u16 {
            for c in 0..24u8 {
                entries_96.push(core_entry_group(0, true, group, 3u64 << (c * 2)));
            }
            for ccd in 0..3u8 {
                caches_96.push(cache_entry_groups(32 << 20, &[(group, 0xFFFFu64 << (ccd * 16))]));
            }
        }
        let cores_96 = parse_classed_cores_grouped(&entries_96).unwrap();
        assert_eq!(cores_96.len(), 48);
        let l3_96 = parse_l3_caches_grouped(&caches_96);
        assert_eq!(l3_96.len(), 6);
        let fast_96 = normalize_group_masks(cores_96.iter().map(|&(_, gm)| gm));
        assert_eq!(
            fast_96,
            vec![
                GroupMask { group: 0, mask: g48 },
                GroupMask { group: 1, mask: g48 },
            ]
        );
        // Default keeps symmetric 96T unioned across both groups; opt-in pins CCD0.
        let (sel_96, mode_96) = select_l3_group_masks_and_mode(&l3_96, &fast_96, false);
        assert_eq!(sel_96, fast_96);
        assert_eq!(mode_96, DualCcdMode::SymmetricDualCcdUnpinned);
        assert_eq!(
            resolve_group_placement_mode(mode_96, &sel_96, &fast_96, 12),
            DualCcdMode::SymmetricDualCcdUnpinned
        );
        let (pin_96, pin_mode_96) = select_l3_group_masks_and_mode(&l3_96, &fast_96, true);
        assert_eq!(pin_96, vec![GroupMask { group: 0, mask: 0xFFFF }]);
        assert_eq!(pin_mode_96, DualCcdMode::SymmetricDualCcdPinned);

        // 128T (2 groups x 64T, asymmetric 96 MiB V-Cache on group 1 CCD1).
        let mut entries_128 = Vec::new();
        let mut caches_128 = Vec::new();
        for group in 0..2u16 {
            for c in 0..32u8 {
                entries_128.push(core_entry_group(0, true, group, 3u64 << (c * 2)));
            }
            for ccd in 0..2u8 {
                let bytes = if group == 1 && ccd == 1 { 96 << 20 } else { 32 << 20 };
                caches_128.push(cache_entry_groups(bytes, &[(group, 0xFFFF_FFFFu64 << (ccd * 32))]));
            }
        }
        let cores_128 = parse_classed_cores_grouped(&entries_128).unwrap();
        let l3_128 = parse_l3_caches_grouped(&caches_128);
        let fast_128 = normalize_group_masks(cores_128.iter().map(|&(_, gm)| gm));
        let (sel_128, mode_128) = select_l3_group_masks_and_mode(&l3_128, &fast_128, false);
        assert_eq!(sel_128, vec![GroupMask { group: 1, mask: 0xFFFF_FFFF_0000_0000 }]);
        assert_eq!(mode_128, DualCcdMode::AsymmetricX3dPinned);
        assert_eq!(
            resolve_group_placement_mode(mode_128, &sel_128, &fast_128, 12),
            DualCcdMode::AsymmetricX3dPinned
        );

        // `LARP_CORES=title` maps 14 console processors onto group 0 cores cleanly,
        // and drops a single mask that would have to span two processor groups.
        let host_14: [GroupMask; CONSOLE_PROCESSORS] =
            std::array::from_fn(|k| GroupMask { group: 0, mask: 3u64 << (k * 2) });
        match placed_from_cores(0x1F00, &host_14) {
            Placed::Host(gm) => assert_eq!(gm, GroupMask { group: 0, mask: 0x3FF_0000 }),
            _ => panic!("expected Placed::Host"),
        }
        let mut split_14 = host_14;
        split_14[13] = GroupMask { group: 1, mask: 0b11 };
        assert!(matches!(placed_from_cores(1 << 13, &split_14), Placed::Host(GroupMask { group: 1, mask: 0b11 })));
        assert!(matches!(placed_from_cores((1 << 12) | (1 << 13), &split_14), Placed::Dropped));
        assert!(matches!(placed_from_cores(0, &host_14), Placed::AsItIs));
    }

    #[test]
    fn title_thread_names_and_utf16_encoding_cover_all_classes_and_bounds() {
        use super::recordside::Class;
        use super::{encode_thread_name_utf16, format_title_thread_name};

        let base = Some(0x1_4000_0000usize);
        assert_eq!(format_title_thread_name(Class::Main, None, 0, base).as_ref(), "rage-main");
        assert_eq!(format_title_thread_name(Class::Render, None, 0, base).as_ref(), "rage-render");
        assert_eq!(
            format_title_thread_name(Class::Recorder, None, 0, base).as_ref(),
            "rage-recorder"
        );
        assert_eq!(
            format_title_thread_name(Class::RecorderCcd1, None, 0, base).as_ref(),
            "rage-recorder"
        );
        assert_eq!(format_title_thread_name(Class::Submit, None, 0, base).as_ref(), "rage-submit");
        assert_eq!(format_title_thread_name(Class::Pool0, None, 0, base).as_ref(), "rage-pool0");
        assert_eq!(format_title_thread_name(Class::Pool1, None, 0, base).as_ref(), "rage-pool1");
        assert_eq!(
            format_title_thread_name(Class::PoolLow, None, 0, base).as_ref(),
            "rage-pool-low"
        );
        assert_eq!(format_title_thread_name(Class::Pool3, None, 0, base).as_ref(), "rage-pool3");
        assert_eq!(format_title_thread_name(Class::Relay, None, 0, base).as_ref(), "rage-relay");
        assert_eq!(format_title_thread_name(Class::Lander, None, 0, base).as_ref(), "rage-lander");
        assert_eq!(format_title_thread_name(Class::Helper, None, 0, base).as_ref(), "rage-helper");
        assert_eq!(
            format_title_thread_name(Class::Other, Some(0x221_c1f0), 0x1_4221_5ea0, base).as_ref(),
            "rage-worker-0x221c1f0"
        );
        assert_eq!(
            format_title_thread_name(Class::Other, None, 0x1_4221_5ea0, base).as_ref(),
            "rage-0x2215ea0"
        );
        assert_eq!(
            format_title_thread_name(Class::Other, None, 0x1_4000_0000 + 0x2000_0000, base)
                .as_ref(),
            "rage-thread"
        );
        assert_eq!(
            format_title_thread_name(Class::Other, None, 0x1_4221_5ea0, None).as_ref(),
            "rage-thread"
        );

        let mut buf = [0xFFFFu16; 64];
        let n = encode_thread_name_utf16("rage-pool0", &mut buf);
        assert_eq!(n, 10);
        assert_eq!(buf[10], 0);
        assert_eq!(String::from_utf16_lossy(&buf[..n]), "rage-pool0");

        let mut buf = [0xFFFFu16; 64];
        let n = encode_thread_name_utf16(&"a".repeat(80), &mut buf);
        assert_eq!(n, 63);
        assert_eq!(buf[63], 0);

        // Non-BMP char (2 UTF-16 code units) at offset 62 must not split surrogate pair.
        let mut s = "a".repeat(62);
        s.push('\u{1F600}');
        let mut buf = [0xFFFFu16; 64];
        let n = encode_thread_name_utf16(&s, &mut buf);
        assert_eq!(n, 62);
        assert_eq!(buf[62], 0);
    }

    #[test]
    fn low_lp_wrapped_console_masks_float_while_16t_stays_pinned() {
        use super::{
            GroupMask, Placed, placed_with_lp_count, resolve_low_lp_affinity, wraps_on_low_lp,
        };

        let host_14: [GroupMask; CONSOLE_PROCESSORS] =
            std::array::from_fn(|k| GroupMask { group: 0, mask: 3u64 << (k * 2) });

        // 4C/8T (8 LPs): core 8..=13 wrap -> float across all 8 LPs (0xFF); core 7 stays mapped.
        assert!(wraps_on_low_lp(1 << 8, 8));
        assert!(wraps_on_low_lp(0x1F00, 8));
        assert!(!wraps_on_low_lp(1 << 7, 8));
        assert_eq!(resolve_low_lp_affinity(1 << 8, 8, 0xFF), 0xFF);
        assert_eq!(resolve_low_lp_affinity(1 << 7, 8, 0xFF), 1 << 7);
        assert!(matches!(placed_with_lp_count(1 << 8, 8, Some(&host_14)), Placed::Dropped));
        assert!(matches!(placed_with_lp_count(1 << 7, 8, Some(&host_14)), Placed::Host(_)));

        // 5C/10T (10 LPs): core 10 wraps -> float across 0x03FF.
        assert!(wraps_on_low_lp(1 << 10, 10));
        assert!(!wraps_on_low_lp(1 << 9, 10));
        assert_eq!(resolve_low_lp_affinity(1 << 10, 10, 0x03FF), 0x03FF);

        // 6C/12T (12 LPs): recording mask 0x1F00 includes core 12 -> float across 0x0FFF; core 11 stays.
        assert!(wraps_on_low_lp(1 << 12, 12));
        assert!(wraps_on_low_lp(0x1F00, 12));
        assert!(!wraps_on_low_lp(1 << 11, 12));
        assert_eq!(resolve_low_lp_affinity(0x1F00, 12, 0x0FFF), 0x0FFF);
        assert_eq!(resolve_low_lp_affinity(1 << 11, 12, 0x0FFF), 1 << 11);
        assert!(matches!(placed_with_lp_count(0x1F00, 12, Some(&host_14)), Placed::Dropped));
        assert!(matches!(placed_with_lp_count(1 << 11, 12, Some(&host_14)), Placed::Host(_)));

        // 13T+ and 16T+: zero effect on wrapped mask check or placement.
        for lps in [13u32, 16, 32] {
            let allowed = if lps >= 32 { 0xFFFF_FFFF } else { (1usize << lps) - 1 };
            assert!(!wraps_on_low_lp(1 << 12, lps));
            assert!(!wraps_on_low_lp(1 << 13, lps));
            assert!(!wraps_on_low_lp(0x1F00, lps));
            assert_eq!(resolve_low_lp_affinity(0x1F00, lps, allowed), 0x1F00);
            assert!(matches!(
                placed_with_lp_count(0x1F00, lps, Some(&host_14)),
                Placed::Host(GroupMask { group: 0, mask: 0x3FF_0000 })
            ));
        }

        // Zero / "all host CPUs" masks (> 14 bits) pass through untouched.
        assert!(!wraps_on_low_lp(0, 8));
        assert!(!wraps_on_low_lp(1 << CONSOLE_PROCESSORS, 8));
        assert!(matches!(placed_with_lp_count(0, 8, Some(&host_14)), Placed::AsItIs));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x87_and_mxcsr_console_mode_and_host_float_guard_save_restore() {
        use super::{
            FTZ_DAZ, HostFloatGuard, MXCSR_IEEE_CTRL, X87_CONSOLE_CW, console_float_mode,
            read_mxcsr, read_x87_cw, write_mxcsr, write_x87_cw,
        };

        let orig_mxcsr = read_mxcsr();
        let orig_x87 = read_x87_cw();
        struct Restore(u32, u16);
        impl Drop for Restore {
            fn drop(&mut self) {
                write_mxcsr(self.0);
                write_x87_cw(self.1);
            }
        }
        let _restore = Restore(orig_mxcsr, orig_x87);

        // Start from non-default x87 (53-bit precision, RC=toward-zero: 0x0e7f) and cleared FTZ/DAZ.
        write_mxcsr(MXCSR_IEEE_CTRL);
        write_x87_cw(0x0e7f);
        console_float_mode();
        assert_eq!(read_mxcsr() & FTZ_DAZ, FTZ_DAZ);
        assert_eq!(read_x87_cw(), X87_CONSOLE_CW);

        // `enter()` switches to standard IEEE-754 host state (FTZ/DAZ cleared, x87 0x037f)
        // and restores exact guest MXCSR + x87 CW on drop (including across unwind).
        write_mxcsr(MXCSR_IEEE_CTRL | FTZ_DAZ);
        write_x87_cw(0x027f);
        let unwind = std::panic::catch_unwind(|| {
            let _guard = HostFloatGuard::enter();
            assert_eq!(read_mxcsr() & FTZ_DAZ, 0);
            assert_eq!(read_x87_cw(), X87_CONSOLE_CW);
            // Mutate inside callback; Drop must still restore caller's exact state.
            write_x87_cw(0x0f7f);
            panic!("unwind check");
        });
        assert!(unwind.is_err());
        assert_eq!(read_mxcsr() & FTZ_DAZ, FTZ_DAZ);
        assert_eq!(read_x87_cw(), 0x027f);

        // `save()` snapshots without modifying and restores on drop.
        write_x87_cw(0x0e7f);
        {
            let _guard = HostFloatGuard::save();
            assert_eq!(read_x87_cw(), 0x0e7f);
            write_x87_cw(X87_CONSOLE_CW);
            write_mxcsr(MXCSR_IEEE_CTRL);
        }
        assert_eq!(read_x87_cw(), 0x0e7f);
        assert_eq!(read_mxcsr() & FTZ_DAZ, FTZ_DAZ);
    }

    #[test]
    fn intel_hybrid_driver_bg_and_shared_behind_helpers() {
        use super::{intel_hybrid_shared_behind_from_cores, intel_hybrid_slower_mask_from_cores};
        let whole = u64::MAX;
        // 6P+8E (i9-13900H): 12 P-core LPs (< 14), 8 E-core LPs (>= 4).
        let i9_13900h = [(1, 0x0000_0FFF), (0, 0x000F_F000)];
        assert_eq!(
            intel_hybrid_slower_mask_from_cores(&i9_13900h, whole, true),
            Some(0x000F_F000)
        );
        assert!(intel_hybrid_shared_behind_from_cores(&i9_13900h, whole, true));

        // 6P+4E (i7-13620H / i5-14450HX): 12 P-core LPs (< 14), 4 E-core LPs (>= 4).
        let i7_13620h = [(1, 0x0000_0FFF), (0, 0x0000_F000)];
        assert_eq!(
            intel_hybrid_slower_mask_from_cores(&i7_13620h, whole, true),
            Some(0x0000_F000)
        );
        assert!(intel_hybrid_shared_behind_from_cores(&i7_13620h, whole, true));

        // 8P+16E (i9-14900K): 16 P-core LPs (>= 14 -> NOT shared_behind), 16 E-cores.
        let i9_14900k = [(1, 0x0000_FFFF), (0, 0xFFFF_0000)];
        assert_eq!(
            intel_hybrid_slower_mask_from_cores(&i9_14900k, whole, true),
            Some(0xFFFF_0000)
        );
        assert!(!intel_hybrid_shared_behind_from_cores(&i9_14900k, whole, true));

        // Three-class Core Ultra (P + E + LPE): collects all slower classes.
        let ultra = [(2, 0x0000_0FFF), (1, 0x000F_F000), (0, 0x0030_0000)];
        assert_eq!(
            intel_hybrid_slower_mask_from_cores(&ultra, whole, true),
            Some(0x003F_F000)
        );
        assert!(intel_hybrid_shared_behind_from_cores(&ultra, whole, true));

        // Restricted affinity masking down to < 4 E-cores disables driver-bg pinning.
        assert_eq!(intel_hybrid_slower_mask_from_cores(&i9_13900h, 0x0007_0FFF, true), None);

        // Non-Intel, uniform-class, and empty topologies return None/false.
        assert_eq!(intel_hybrid_slower_mask_from_cores(&i9_13900h, whole, false), None);
        assert!(!intel_hybrid_shared_behind_from_cores(&i9_13900h, whole, false));
        let uniform = [(0, 0x000F_FFFF)];
        assert_eq!(intel_hybrid_slower_mask_from_cores(&uniform, whole, true), None);
        assert!(!intel_hybrid_shared_behind_from_cores(&uniform, whole, true));
        assert_eq!(intel_hybrid_slower_mask_from_cores(&[], whole, true), None);
        assert!(!intel_hybrid_shared_behind_from_cores(&[], whole, true));
    }
}
