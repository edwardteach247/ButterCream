//! Temporary worker placement for native NVIDIA preload on two unequal L3s
//! (`02-larpcity #6307`, GPL-3.0-or-later). An empty plan leaves all slots to the scheduler.

use std::ptr::null_mut;
use std::sync::OnceLock;
use windows_sys::Win32::System::Threading::{
    GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask,
    GetProcessDefaultCpuSets, GetThreadSelectedCpuSets, SetThreadAffinityMask,
};

struct PreloadCores {
    system: usize,
    large: usize,
    small: usize,
}

static PRELOAD: OnceLock<PreloadCores> = OnceLock::new();
/// Multi-processor-group preload plan storing `CpuSet` IDs when
/// `GetActiveProcessorGroupCount() >= 2`. Never populated on single-group hosts
/// so `<= 64T` stays 100% bit-identical using raw group-0 affinity masks.
static PRELOAD_CPU_SETS: OnceLock<Vec<u32>> = OnceLock::new();

/// Records one logical processor per physical core on the larger-L3 X3D domain
/// first, then the smaller-L3 domain, from title placement.
/// Called once before any workers start. A changed process mask cancels placement.
pub fn set_preload_cores(system: usize, large: usize, small: usize) {
    let _ = PRELOAD.set(PreloadCores { system, large, small });
}

fn take_bits(mut mask: usize, count: usize, out: &mut Vec<usize>) {
    for _ in 0..count {
        if mask == 0 {
            break;
        }
        let cpu = mask & mask.wrapping_neg();
        mask ^= cpu;
        out.push(cpu);
    }
}

fn placement(large: usize, small: usize, workers: usize) -> Vec<usize> {
    if workers == 0 || large == 0 {
        return Vec::new();
    }
    let large_count = large.count_ones() as usize;
    let total = large_count + small.count_ones() as usize;
    if workers > total {
        return Vec::new();
    }
    let mut plan = Vec::with_capacity(workers);
    let from_large = workers.min(large_count);
    take_bits(large, from_large, &mut plan);
    take_bits(small, workers - from_large, &mut plan);
    plan
}

fn process_unrestricted_for_groups(
    active_groups: u16,
    affinity_ok: bool,
    process: usize,
    system: usize,
    system_at_start: usize,
    default_sets_ok: bool,
    default_sets: u32,
) -> bool {
    if active_groups == 0 || !default_sets_ok || default_sets != 0 {
        return false;
    }
    if active_groups == 1 {
        return affinity_ok && process == system && system == system_at_start;
    }
    // On >= 2 processor groups (96T/128T Threadripper/EPYC), Windows may return
    // `(0, 0)` from `GetProcessAffinityMask` when threads span groups, or
    // `process == system` for the primary group when unrestricted.
    if affinity_ok && process != 0 && process != system {
        return false;
    }
    if system_at_start != 0 && affinity_ok && system != 0 && system != system_at_start {
        return false;
    }
    true
}

fn unrestricted_process(system_at_start: usize) -> bool {
    let (mut process, mut system, mut sets) = (0, 0, 0);
    // SAFETY: the current-process pseudo handle needs no close. Both masks
    // and the required ID count are writable, the zero-capacity query reads no IDs.
    unsafe {
        let handle = GetCurrentProcess();
        let active_groups = GetActiveProcessorGroupCount();
        let affinity_ok = GetProcessAffinityMask(handle, &mut process, &mut system) != 0;
        let default_sets_ok = GetProcessDefaultCpuSets(handle, null_mut(), 0, &mut sets) != 0;
        process_unrestricted_for_groups(
            active_groups,
            affinity_ok,
            process,
            system,
            system_at_start,
            default_sets_ok,
            sets,
        )
    }
}

fn active_processor_groups() -> u16 {
    // SAFETY: plain Win32 query with no pointer arguments.
    unsafe { GetActiveProcessorGroupCount() }
}

/// Computes placement once for the startup pool, before spawning any workers.
/// Single-group (`<= 64T`) returns raw group-0 affinity bitmasks; multi-group
/// (`>= 2` groups, `96T`/`128T`) stores group-agnostic `CpuSet` IDs and returns
/// 1-based tokens interpreted by [`pin`].
pub(crate) fn plan(workers: usize) -> Vec<usize> {
    if crate::host::on_wine() || !crate::host::host().is_some_and(|h| h.is_discrete_nvidia()) {
        return Vec::new();
    }
    if active_processor_groups() >= 2 {
        if !unrestricted_process(0) {
            return Vec::new();
        }
        let ids = PRELOAD_CPU_SETS.get_or_init(|| crate::cpus::preload_cpu_set_ids(workers));
        if ids.len() != workers || ids.is_empty() {
            return Vec::new();
        }
        return (1..=ids.len()).collect();
    }
    let Some(cores) = PRELOAD.get() else { return Vec::new() };
    if !unrestricted_process(cores.system) {
        return Vec::new();
    }
    placement(cores.large, cores.small, workers)
}

/// Checks the newly spawned worker's own CPU sets before taking work.
pub(crate) fn unrestricted_thread() -> bool {
    let mut sets = 0;
    // SAFETY: current-thread pseudo handle and a writable count for a zero-capacity query.
    unsafe {
        GetThreadSelectedCpuSets(GetCurrentThread(), null_mut(), 0, &mut sets) != 0 && sets == 0
    }
}

struct AffinityGuard<F: Fn(usize) -> usize> {
    set: F,
    previous: usize,
    process_mask: fn() -> usize,
}

impl<F: Fn(usize) -> usize> Drop for AffinityGuard<F> {
    fn drop(&mut self) {
        if (self.set)(self.previous) == 0 {
            let allowed = (self.process_mask)();
            if allowed != 0 {
                let overlap = self.previous & allowed;
                (self.set)(if overlap == 0 { allowed } else { overlap });
            }
        }
    }
}

fn process_mask() -> usize {
    let (mut allowed, mut system) = (0, 0);
    // SAFETY: current process pseudo handle and two writable masks.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) } == 0 {
        return 0;
    }
    allowed
}

fn enter<F: Fn(usize) -> usize>(
    cpu: usize,
    warming: bool,
    requested: bool,
    process_mask: fn() -> usize,
    set: F,
) -> Option<AffinityGuard<F>> {
    if !warming || requested || cpu == 0 {
        return None;
    }
    let previous = set(cpu);
    if previous == 0 {
        return None;
    }
    Some(AffinityGuard { set, previous, process_mask })
}

struct CpuSetGuard<F: Fn(&[u32]) -> bool> {
    set: F,
    previous: Vec<u32>,
}

impl<F: Fn(&[u32]) -> bool> Drop for CpuSetGuard<F> {
    fn drop(&mut self) {
        if !(self.set)(&self.previous) && !self.previous.is_empty() {
            let _ = (self.set)(&[]);
        }
    }
}

fn enter_cpu_set<F: Fn(&[u32]) -> bool>(
    cpu_set_id: u32,
    warming: bool,
    requested: bool,
    get_previous: impl FnOnce() -> Option<Vec<u32>>,
    set: F,
) -> Option<CpuSetGuard<F>> {
    if !warming || requested || cpu_set_id == 0 {
        return None;
    }
    let previous = get_previous().unwrap_or_default();
    if !set(&[cpu_set_id]) {
        return None;
    }
    Some(CpuSetGuard { set, previous })
}

fn set_current_thread_mask(mask: usize) -> usize {
    // SAFETY: `GetCurrentThread()` pseudo handle is valid on the calling thread and needs no close.
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) }
}

fn set_current_thread_cpu_sets(target: &[u32]) -> bool {
    if target.is_empty() {
        crate::cpus::clear_thread_selected_cpu_sets()
    } else {
        crate::cpus::set_thread_selected_cpu_sets(target)
    }
}

struct PinGuard {
    _mask: Option<AffinityGuard<fn(usize) -> usize>>,
    _cpu_set: Option<CpuSetGuard<fn(&[u32]) -> bool>>,
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl Drop for PinGuard {
    fn drop(&mut self) {}
}

/// Pins just the current background compile during startup warmup. `!Send` keeps
/// the guard on the calling thread so `Drop` restores that thread, including on unwind.
/// Uses group-0 `SetThreadAffinityMask` on single-group hosts (`<= 64T`) and
/// group-agnostic `SetThreadSelectedCpuSets` on multi-group hosts (`96T`/`128T`).
pub(crate) fn pin(cpu: usize, warming: bool, requested: bool) -> Option<impl Drop> {
    if let Some(ids) = PRELOAD_CPU_SETS.get() {
        let idx = cpu.checked_sub(1)?;
        let &cpu_set_id = ids.get(idx)?;
        let guard = enter_cpu_set(
            cpu_set_id,
            warming,
            requested,
            crate::cpus::get_thread_selected_cpu_sets,
            set_current_thread_cpu_sets as fn(&[u32]) -> bool,
        )?;
        return Some(PinGuard {
            _mask: None,
            _cpu_set: Some(guard),
            _not_send: std::marker::PhantomData,
        });
    }
    let guard = enter(
        cpu,
        warming,
        requested,
        process_mask,
        set_current_thread_mask as fn(usize) -> usize,
    )?;
    Some(PinGuard {
        _mask: Some(guard),
        _cpu_set: None,
        _not_send: std::marker::PhantomData,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn prefers_large_l3_physical_cores_first_and_spills_to_small_physical_cores() {
        let large = 0x5555;
        let small = 0x5555_0000;
        let large_cpus = [1, 4, 16, 64, 256, 1024, 4096, 16384];
        let small_cpus = large_cpus.map(|cpu| cpu << 16);

        assert_eq!(placement(large, small, 8), large_cpus);
        assert_eq!(placement(large, small, 3), [1, 4, 16]);

        let mut all_16 = Vec::with_capacity(16);
        all_16.extend_from_slice(&large_cpus);
        all_16.extend_from_slice(&small_cpus);
        assert_eq!(placement(large, small, 16), all_16);
        assert_eq!(placement(large, small, 10), [1, 4, 16, 64, 256, 1024, 4096, 16384, 1 << 16, 1 << 18]);

        for workers in [0, 17, 24, 32] {
            assert!(placement(large, small, workers).is_empty(), "{workers}");
        }
        assert!(placement(0, small, 1).is_empty());
    }

    #[test]
    fn restore_retries_with_the_current_process_mask_after_a_restriction() {
        let current = Cell::new(0xff);
        let set = |mask| {
            if mask == 0xff { 0 } else { current.replace(mask) }
        };
        drop(enter(4, true, false, || 0x0f, set).unwrap());
        assert_eq!(current.get(), 0x0f);
    }

    #[test]
    fn restored_after_normal_exit_early_return_and_unwind() {
        let current = Cell::new(0x55);
        let work = |fail| -> Result<(), ()> {
            let _guard = enter(4, true, false, || unreachable!(), |m| current.replace(m)).unwrap();
            assert_eq!(current.get(), 4);
            if fail {
                return Err(());
            }
            Ok(())
        };
        assert_eq!(work(false), Ok(()));
        assert_eq!(current.get(), 0x55);
        assert_eq!(work(true), Err(()));
        assert_eq!(current.get(), 0x55);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = enter(4, true, false, || unreachable!(), |m| current.replace(m)).unwrap();
            panic!("compile unwound");
        }));
        assert!(result.is_err());
        assert_eq!(current.get(), 0x55);
    }

    #[test]
    fn no_calls_for_draws_or_after_warmup_and_no_restore_on_failure() {
        let calls = Cell::new(0);
        let fail = |mask| {
            assert_eq!(mask, 4);
            calls.set(calls.get() + 1);
            0
        };
        assert!(enter(4, true, true, || unreachable!(), fail).is_none());
        assert!(enter(4, false, false, || unreachable!(), fail).is_none());
        assert_eq!(calls.get(), 0);
        assert!(enter(4, true, false, || unreachable!(), fail).is_none());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn unrestricted_process_supports_multi_group_without_changing_single_group() {
        // Single-group (`<= 64T`): exact original invariants.
        assert!(process_unrestricted_for_groups(1, true, 0xFFFF, 0xFFFF, 0xFFFF, true, 0));
        assert!(!process_unrestricted_for_groups(1, true, 0x0FFF, 0xFFFF, 0xFFFF, true, 0));
        assert!(!process_unrestricted_for_groups(1, true, 0xFFFF, 0xFFFF, 0x0FFF, true, 0));
        assert!(!process_unrestricted_for_groups(1, false, 0xFFFF, 0xFFFF, 0xFFFF, true, 0));
        assert!(!process_unrestricted_for_groups(1, true, 0xFFFF, 0xFFFF, 0xFFFF, true, 1));
        assert!(!process_unrestricted_for_groups(0, true, 0xFFFF, 0xFFFF, 0xFFFF, true, 0));

        // Multi-group (`96T`/`128T`): accepts unrestricted primary-group mask or `(0, 0)`,
        // rejects explicit affinity restriction or non-empty default CPU sets.
        let g48 = (1usize << 48) - 1;
        assert!(process_unrestricted_for_groups(2, true, g48, g48, 0, true, 0));
        assert!(process_unrestricted_for_groups(2, true, 0, 0, 0, true, 0));
        assert!(process_unrestricted_for_groups(2, false, 0, 0, 0, true, 0));
        assert!(!process_unrestricted_for_groups(2, true, 0x0FFF, g48, 0, true, 0));
        assert!(!process_unrestricted_for_groups(2, true, g48, g48, 0, true, 4));
        assert!(!process_unrestricted_for_groups(2, true, g48, g48, 0, false, 0));
        assert!(!process_unrestricted_for_groups(2, true, g48, g48, 0xFFFF, true, 0));
    }

    #[test]
    fn cpu_set_guard_pins_and_restores_across_normal_unwind_and_fallback() {
        use std::cell::RefCell;

        let active = RefCell::new(Vec::<u32>::new());
        {
            let _guard = enter_cpu_set(
                608,
                true,
                false,
                || Some(vec![]),
                |ids| {
                    *active.borrow_mut() = ids.to_vec();
                    true
                },
            )
            .unwrap();
            assert_eq!(*active.borrow(), vec![608]);
        }
        assert!(active.borrow().is_empty());

        // Restores non-empty previous CPU set on unwind, and clears if restoring previous fails.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = enter_cpu_set(
                609,
                true,
                false,
                || Some(vec![256, 257]),
                |ids| {
                    if ids == [256, 257] {
                        return false;
                    }
                    *active.borrow_mut() = ids.to_vec();
                    true
                },
            )
            .unwrap();
            assert_eq!(*active.borrow(), vec![609]);
            panic!("unwind cpu set pin");
        }));
        assert!(result.is_err());
        assert!(active.borrow().is_empty());

        // Skips draws, post-warmup, and zero IDs.
        let calls = Cell::new(0);
        let spy = |_: &[u32]| {
            calls.set(calls.get() + 1);
            true
        };
        assert!(enter_cpu_set(608, true, true, || unreachable!(), spy).is_none());
        assert!(enter_cpu_set(608, false, false, || unreachable!(), spy).is_none());
        assert!(enter_cpu_set(0, true, false, || unreachable!(), spy).is_none());
        assert_eq!(calls.get(), 0);
    }
}
