//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `larp_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use larp_loader::larp_titledb::rvadb::{self, resolve_rva};

fn active_title_registry() -> &'static larp_title_api::TitleRegistry {
    static REGISTRY: std::sync::OnceLock<larp_title_api::TitleRegistry> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(larp_title_gtavi::default_registry)
}

/// Returns the non-fallback [`larp_title_api::TitleProfile`] cartridge owning
/// `blake3_hex`, or `None` so unknown Scarlett binaries under
/// `DefaultScarlettProfile` install zero title-specific detours.
fn matched_title_profile(blake3_hex: &str) -> Option<&'static dyn larp_title_api::TitleProfile> {
    active_title_registry()
        .profiles()
        .iter()
        .map(|p| p.as_ref())
        .find(|p| !p.is_fallback() && p.matches_digest(blake3_hex))
}

/// Returns the GTA VI `1.0.2.1` cartridge handle when `blake3_hex` matches
/// `GtaViProfile` through the active [`larp_title_api::TitleRegistry`].
fn gtavi_hook_profile(blake3_hex: &str) -> Option<larp_title_gtavi::GtaViProfile> {
    matched_title_profile(blake3_hex)
        .filter(|p| p.id() == larp_title_gtavi::GtaViProfile::PROFILE_ID)
        .map(|_| larp_title_gtavi::GtaViProfile::new())
}

/// Resolves legacy `larp_game::hooks::Hooks` strictly through the active
/// `GtaViProfile` cartridge seam (`None` for any non-GTA-VI Scarlett title).
#[inline]
fn gtavi_game_hooks(blake3_hex: &str) -> Option<&'static larp_game::hooks::Hooks> {
    gtavi_hook_profile(blake3_hex).and_then(|profile| profile.game_hooks_by_digest(blake3_hex))
}

static FENCE_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
static ORIG_SYSDEP_WAKE: AtomicUsize = AtomicUsize::new(0);
static SYSDEP_FUTEX_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SYSDEP_LINKED_RECHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Packed immutable `SysDependency` wait configuration written once in [`install_sysdep_futex`]
/// so [`sysdep_worker_wait`] reads a single relaxed `u32` instead of probing
/// `OnceLock<CachedSpinPolicy>`, `GetCurrentProcessorNumber`, and
/// `SYSDEP_LINKED_RECHECK` on every call.
/// - bit 31 (`SYSDEP_CFG_DYNAMIC`): hybrid topology or pre-init -> tail-call dynamic path.
/// - bits 0..15: cached spin iteration budget for symmetric topologies
///   (phase-aware zero-spin during `run_phases` is baked ON; `LARP_PHASE_AWARE_SPIN`
///   retired in NS3-4.4).
const SYSDEP_CFG_DYNAMIC: u32 = 1 << 31;
const SYSDEP_CFG_ITERS_MASK: u32 = 0xffff;
static SYSDEP_WAIT_CFG: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(SYSDEP_CFG_DYNAMIC);
const SYSDEP_WAIT_TIMEOUT_MS: u32 = 50;

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const std::ffi::c_void,
        compare_address: *const std::ffi::c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressSingle(address: *const std::ffi::c_void);
}

/// Replaces `GAME+0x4da4240` (`SysDependency::WakeWorkers(pool, count)`) with
/// `WakeByAddressSingle` on `[slot + 0x10]` using Dekker-fenced exact wake.
extern "system" fn sysdep_wake_workers(pool: usize, mut count: i32) {
    if !SYSDEP_FUTEX_READY.load(Ordering::Acquire) || pool == 0 {
        let orig: extern "system" fn(usize, i32) =
            unsafe { std::mem::transmute(ORIG_SYSDEP_WAKE.load(Ordering::Acquire)) };
        orig(pool, count);
        return;
    }
    // SAFETY: `pool` is the engine's `SysDependency` worker pool struct.
    unsafe {
        let n = ((pool + 0x14) as *const u32).read() as usize;
        if n == 0 {
            return;
        }
        let slots = (pool as *const usize).read();
        if slots == 0 {
            return;
        }
        if crate::thread_policy::exact_wake_enabled()
            && crate::thread_policy::wake_exact(
                n,
                count,
                |i| &*((slots + i * 0x40 + 0x10) as *const std::sync::atomic::AtomicU32),
                |i| WakeByAddressSingle((slots + i * 0x40 + 0x10) as *const std::ffi::c_void),
            )
            .is_some()
        {
            return;
        }
        if count > n as i32 {
            count = n as i32;
        }
        for i in 0..n {
            let awake = &*((slots + i * 0x40 + 0x10) as *const std::sync::atomic::AtomicU32);
            count -= awake.load(Ordering::Acquire) as i32;
        }
        if count <= 0 {
            return;
        }
        for i in 0..n {
            let awake = &*((slots + i * 0x40 + 0x10) as *const std::sync::atomic::AtomicU32);
            if awake.load(Ordering::Relaxed) == 0
                && awake
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                WakeByAddressSingle((awake as *const std::sync::atomic::AtomicU32).cast());
                count -= 1;
                if count <= 0 {
                    break;
                }
            }
        }
    }
}

/// Spins up to `iters` `PAUSE` iterations after the caller already observed `awake == 0`.
/// Returns `true` (with an `Acquire` fence) as soon as `awake` becomes non-zero.
#[inline(always)]
fn sysdep_spin_wait(awake: &std::sync::atomic::AtomicU32, iters: u32) -> bool {
    let mut rem = iters;
    while rem != 0 {
        std::hint::spin_loop();
        if awake.load(Ordering::Relaxed) != 0 {
            std::sync::atomic::fence(Ordering::Acquire);
            return true;
        }
        rem -= 1;
    }
    false
}

/// Outlined 1-argument `extern "C"` sleep path (linked-pool Dekker recheck + `WaitOnAddress`)
/// so [`sysdep_worker_wait`] tail-calls it with zero SEH frame, zero stack pushes, and zero
/// `sub rsp` on fast/spin wakes.
#[inline(never)]
unsafe extern "C" fn sysdep_worker_park(slot: usize) {
    let awake = unsafe { &*((slot + 0x10) as *const std::sync::atomic::AtomicU32) };
    if SYSDEP_LINKED_RECHECK.load(Ordering::Relaxed) {
        // Overlap `[pool + 0x30]` fetch with the `SeqCst` fence inside `linked_job_waiting`
        // rather than prefetching eagerly before a spin loop that may wake without parking.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let pool = ((slot + 0x08) as *const usize).read();
            if pool != 0 {
                std::arch::x86_64::_mm_prefetch(
                    (pool + 0x30) as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        if unsafe { crate::thread_policy::linked_job_waiting(slot) } {
            awake.store(1, Ordering::SeqCst);
            crate::thread_policy::note_linked_recheck_hit();
            return;
        }
    }
    let zero: u32 = 0;
    // SAFETY: `awake` is an aligned live `AtomicU32` in the worker slot; `zero` is stack-live.
    let _ = unsafe {
        WaitOnAddress(
            (awake as *const std::sync::atomic::AtomicU32).cast(),
            (&zero as *const u32).cast(),
            4,
            SYSDEP_WAIT_TIMEOUT_MS,
        )
    };
}

/// Outlined fallback for hybrid topologies (per-core P/E budget) or calls prior to
/// [`install_sysdep_futex`], keeping `OnceLock` init and `GetCurrentProcessorNumber`
/// out of [`sysdep_worker_wait`].
#[cold]
#[inline(never)]
unsafe extern "C" fn sysdep_worker_wait_dynamic(slot: usize) {
    let awake = unsafe { &*((slot + 0x10) as *const std::sync::atomic::AtomicU32) };
    let iters = crate::thread_policy::sysdep_spin_iters();
    if sysdep_spin_wait(awake, iters) {
        return;
    }
    unsafe { sysdep_worker_park(slot) };
}

/// Replaces `0x221c3b9: mov rcx, [rsi+0x18]; call 0x1784d0` (`WaitForSingleObject`)
/// in `SysDependency` worker sleep with phase-aware spin + linked-pool recheck + `WaitOnAddress`.
/// Only installed by [`install_sysdep_futex`].
extern "system" fn sysdep_worker_wait(slot: usize) {
    // SAFETY: `slot` is a 64-byte-aligned `SysDependency` worker slot with `pool` at
    // `+0x08` and `awake` at `+0x10` (same cache line).
    unsafe {
        let awake = &*((slot + 0x10) as *const std::sync::atomic::AtomicU32);
        // Check `awake` BEFORE querying config or cross-core `RUN_PHASES_DEPTH` so already-woken
        // workers return in a few instructions without touching shared state or `MFENCE`.
        if awake.load(Ordering::Acquire) != 0 {
            return;
        }
        let cfg = SYSDEP_WAIT_CFG.load(Ordering::Relaxed);
        if (cfg & SYSDEP_CFG_DYNAMIC) != 0 {
            sysdep_worker_wait_dynamic(slot);
            return;
        }
        if larp_core::phase::in_run_phases() {
            sysdep_worker_park(slot);
            return;
        }
        if sysdep_spin_wait(awake, cfg & SYSDEP_CFG_ITERS_MASK) {
            return;
        }
        sysdep_worker_park(slot);
    }
}

/// Computes the packed [`SYSDEP_WAIT_CFG`] value for `install_sysdep_futex` on symmetric CPUs.
fn pack_sysdep_wait_cfg(is_hybrid: bool, in_run_phases: bool, iters: u32) -> u32 {
    if is_hybrid || in_run_phases || iters > SYSDEP_CFG_ITERS_MASK {
        return SYSDEP_CFG_DYNAMIC;
    }
    iters
}

/// Repairs the cross-pool lost-wakeup window at `SYSDEP_JOB_WAKE_RVA` (`+0x221C381`,
/// 51 B in-place, `S-04`, `BNT-031` / `BNT-073`) by executing `xor eax, eax; xchg [rsi+0x10], eax`
/// before checking either the helped pool (`[rdi+0x30]`) or the own pool (`rdi`).
/// Ends at `+0x221C3B4`, 5 bytes before [`rvadb::apps::SYSDEP_WORKER_WAIT_CALL_RVA`].
///
/// Adapted from `02-larpcity 2094185ad` (`PengVIn` `job_workers.rs`, GPL-3.0-or-later).
/// Default-ON on retail `1.0.2.1` (zero new env flags).
pub fn install_job_wake(blake3_hex: &str, base: usize) {
    if gtavi_game_hooks(blake3_hex).is_none() {
        return;
    }
    let addr = resolve_rva(base, rvadb::apps::SYSDEP_JOB_WAKE_RVA);
    // SAFETY: retail 1.0.2.1 image mapped, no title threads run yet; `patch` verifies
    // all 51 original bytes before writing whole instructions of identical length.
    match unsafe {
        larp_loader::patch(
            addr,
            &rvadb::apps::SYSDEP_JOB_WAKE_OLD,
            &rvadb::apps::SYSDEP_JOB_WAKE_NEW,
        )
    } {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", rvadb::apps::SYSDEP_JOB_WAKE_RVA),
            bytes = rvadb::apps::SYSDEP_JOB_WAKE_NEW.len(),
            "job wake: installed lost-wakeup repair (mark asleep before helped+own pool checks)"
        ),
        Err(e) => tracing::warn!(
            rva = format_args!("{:#x}", rvadb::apps::SYSDEP_JOB_WAKE_RVA),
            error = %e,
            "job wake: retail bytes mismatch; left title code untouched"
        ),
    }
}

/// Installs the `SysDependency` `WaitOnAddress` futex + Dekker exact wake + linked-pool
/// recheck on retail build 1.0.2.1 (baked ON; `LARP_JOB_FUTEX` retired in NS3-4.4).
/// Must be called AFTER `joinwake::install` (which verifies `0x4da4240` bytes first).
pub fn install_sysdep_futex(blake3_hex: &str, base: usize) {
    if gtavi_game_hooks(blake3_hex).is_none() {
        return;
    }
    SYSDEP_LINKED_RECHECK.store(crate::thread_policy::linked_recheck_enabled(), Ordering::Relaxed);
    let topo = larp_hle::cpus::this_pc();
    let in_run = larp_core::phase::in_run_phases();
    let iters = crate::thread_policy::sysdep_spin_iters();
    SYSDEP_WAIT_CFG.store(
        pack_sysdep_wait_cfg(topo.slow_cores > 0, in_run, iters),
        Ordering::Release,
    );
    const WAKE_ENTRY: &[u8] = &[
        0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x71, 0x14, 0x48, 0x85,
        0xF6,
    ];
    const WAIT_OLD: &[u8] = &[0x48, 0x8B, 0x4E, 0x18, 0xE8, 0x0E, 0xC1, 0xF5, 0xFD];
    let mut stub = vec![0x48, 0x89, 0xF1, 0xFF, 0x25, 0, 0, 0, 0];
    stub.extend((sysdep_worker_wait as *const () as usize as u64).to_le_bytes());
    // SAFETY: exact 1.0.2.1 prologue/call bytes verified before patching; no title threads run yet.
    unsafe {
        if let Err(e) = larp_loader::detour(
            resolve_rva(base, rvadb::apps::SYSDEP_WAKE_WORKERS_RVA),
            WAKE_ENTRY,
            &[],
            sysdep_wake_workers as *const () as usize,
            &ORIG_SYSDEP_WAKE,
        ) {
            tracing::warn!("SysDependency futex: wake detour not placed: {e}");
            return;
        }
        if let Err(e) = larp_loader::call_stub(
            resolve_rva(base, rvadb::apps::SYSDEP_WORKER_WAIT_CALL_RVA),
            WAIT_OLD,
            &stub,
        ) {
            tracing::warn!("SysDependency futex: wait stub not placed: {e}");
            return;
        }
    }
    SYSDEP_FUTEX_READY.store(true, Ordering::Release);
    tracing::info!("SysDependency futex: installed (WaitOnAddress + exact_wake + linked_recheck)");
}
#[cfg(feature = "diagnostics")]
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// Safety-net timeout on `WaitOnAddress` (25 ms, Darner `adcd2c6a`): `larp_gpu::fence::set`,
/// the sole writer, wakes waiters immediately via `WakeByAddressAll`.
const FENCE_WAIT_TIMEOUT_MS: u32 = 25;

/// Installs the native `WaitOnAddress` title fence wait detour on supported builds unless
/// disabled via `LARP_OPT_FENCE_WAIT=0` (OceanDrive `#4477` + Darner 25 ms timeout).
pub fn fence_wait(blake3_hex: &str, base: usize) {
    if !larp_hle::opt_fence_wait() {
        return;
    }
    let Some(hook) = gtavi_game_hooks(blake3_hex).and_then(|h| h.fence_wait) else {
        tracing::debug!("hook: fence wait is unavailable for this build");
        return;
    };
    DEFAULT_COMPARE.store(base + hook.default_compare, Ordering::Relaxed);
    let f = hook.wait;
    // SAFETY: this build's entry and signature are known, and no title thread runs yet.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            fence_wait_detour as *const () as usize,
            &FENCE_WAIT_ORIG,
        )
    } {
        Ok(()) => tracing::info!("hook: installed title fence wait (WaitOnAddress, 25 ms safety timeout)"),
        Err(error) => tracing::warn!(%error, "hook: could not install title fence wait"),
    }
}

#[repr(C)]
struct FenceDesc {
    context: usize,
    compare: usize,
}

fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

extern "system" fn fence_wait_detour(obj: *const c_void, expected: u64, desc: *const FenceDesc, mode: u8) {
    let fallback = || {
        #[cfg(feature = "diagnostics")]
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        type Original = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);
        // SAFETY: the installed detour saved the original with this ABI.
        let original: Original = unsafe { std::mem::transmute(FENCE_WAIT_ORIG.load(Ordering::Acquire)) };
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title passes a live descriptor for this call.
    let desc = unsafe { &*desc };
    if desc.context != 0 || desc.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    type Address = extern "system" fn(*const c_void) -> u64;
    // SAFETY: the title's live fence object has `GetGpuAddress` at vtable slot 12 (`0x60`).
    let get_address: Address = unsafe {
        let vtable = *obj.cast::<*const usize>();
        std::mem::transmute(*vtable.add(0x60 / size_of::<usize>()))
    };
    let addr = get_address(obj);
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence owns this aligned qword throughout the call.
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        #[cfg(feature = "diagnostics")]
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            #[cfg(feature = "diagnostics")]
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    loop {
        // SAFETY: `addr` is an aligned live fence qword and `observed` is a local u64.
        let woken = unsafe {
            larp_hle::wait_on_address(
                addr as *const c_void,
                (&raw const observed).cast(),
                8,
                FENCE_WAIT_TIMEOUT_MS,
            )
        };
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            #[cfg(feature = "diagnostics")]
            {
                let hit = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
                let hits = hit.fetch_add(1, Ordering::Relaxed) + 1;
                if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits.is_multiple_of(4096) {
                    tracing::info!(
                        fast_hits = FAST_HITS.load(Ordering::Relaxed),
                        spin_hits = SPIN_HITS.load(Ordering::Relaxed),
                        wake_hits = WAKE_HITS.load(Ordering::Relaxed),
                        timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
                        timeouts = TIMEOUTS.load(Ordering::Relaxed),
                        fallbacks = FALLBACKS.load(Ordering::Relaxed),
                        "hook: title fence wait counters"
                    );
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = woken;
            return;
        }
        #[cfg(feature = "diagnostics")]
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`larp_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`larp_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn constant_uploads(blake3_hex: &str, base: usize) {
    let Some(hooks) = gtavi_game_hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty()) else {
        tracing::warn!("hook: none for this build (constant buffer uploads): tables' constant views are copied");
        return;
    };
    let placed = hooks
        .constant_alignments
        .iter()
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet; `mov r8d, 10h` becomes
        // `mov r8d, 100h`.
        .filter(|&&rva| match unsafe {
            larp_loader::patch(base + rva, &[0x41, 0xB8, 0x10, 0, 0, 0], &[0x41, 0xB8, 0, 1, 0, 0])
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: constant alignment at title+{rva:#x} not patched: {e}");
                false
            }
        })
        .count();
    tracing::debug!(
        "hook: {placed} of {} constant buffer uploads allocate on 256 bytes of the transient pool (bound in place)",
        hooks.constant_alignments.len()
    );
}

/// Whether the title is in its mode without an audio output, as the last
/// [`audio_output_mode`] saw it.
static AUDIO_NO_OUTPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Entered at `aud_engine_set_no_output_q(engine, on)`: says when the title
/// gives up on an audio output, and when it has one again after that.
unsafe extern "C" fn audio_output_mode(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: the thunk passes its saved registers.
    let on = unsafe { (*regs).rdx } & 0xFF != 0;
    let was = AUDIO_NO_OUTPUT.swap(on, Ordering::Relaxed);
    if on && !was {
        if larp_hle::modules::lifecycle::is_ending() {
            tracing::debug!("audio: title tore down audio output during shutdown");
        } else {
            tracing::warn!(
                "audio: the title found no audio output it could use and runs without sound (it may stay silent until the playback device changes or the game restarts)"
            );
        }
    } else if !on && was {
        tracing::info!("audio: the title has an output again");
    }
}

/// Points the early return of the title's audio mix, taken when it has no
/// output stream, at the function's own exit that gives the stream
/// manager's lock back, and says when the title runs without an output
/// (`larp_game::hooks::AudioMixUnlock`), if it is a build we have them
/// for. Without the first, once the title's setup of the playback device
/// has failed the audio thread waits for the lock forever and the title
/// breaks when an effect command buffer is full. Call before the title
/// runs.
pub fn audio_mix_unlock(blake3_hex: &str, base: usize) {
    let Some(p) = gtavi_game_hooks(blake3_hex).and_then(|h| h.audio_mix_unlock.as_ref()) else {
        tracing::warn!(
            "hook: none for this build (audio mix lock): without a playback device the title's audio stalls and it breaks"
        );
        return;
    };
    let f = &p.no_output;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet; `hook_entry` checks the prologue,
    // which is whole instructions without a relative operand.
    if let Err(e) = unsafe { larp_loader::callhook::hook_entry(base + f.rva, f.entry, audio_output_mode) } {
        tracing::warn!("hook: audio output mode not watched: {e}");
    }
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`; a read of its code.
    let tail = unsafe { std::slice::from_raw_parts((base + p.tail) as *const u8, p.tail_bytes.len()) };
    if tail != p.tail_bytes {
        tracing::warn!(
            "hook: audio mix lock not patched: the unlocking exit at title+{:#x} is {tail:02x?}, expected {:02x?}",
            p.tail,
            p.tail_bytes
        );
        return;
    }
    let Some(new) = p.patched() else {
        tracing::warn!("hook: audio mix lock not patched: the unlocking exit is out of a jump's reach");
        return;
    };
    // SAFETY: as above, and no title code runs yet; a `je rel32` becomes
    // one of the same length to another exit of the same function.
    match unsafe { larp_loader::patch(base + p.rva, &p.bytes, &new) } {
        Ok(()) => tracing::debug!("hook: the audio mix gives the stream lock back when it has no output stream"),
        Err(e) => tracing::warn!("hook: audio mix lock at title+{:#x} not patched: {e}", p.rva),
    }
}

/// Computes the 2 MiB-aligned UI memory pool size for a `w x h` output.
/// Below 4K (`uiOverlay` on), allocates two 3840x2160 legacy UI surfaces plus
/// two `w x h` RGBA8 64 KiB-tiled (`SW_64KB_D_X`, 128x128 px/tile) back buffers.
/// At 4K (`(3840, 2160)`), `settings.rs` turns the separate UI plane off so
/// only two 4K back buffers (`0x0400_0000`, 64 MiB) are allocated (matching
/// Series X stock and avoiding the Series S `+0x247AF2D` assert at 4K).
pub fn ui_pool_bytes_for(w: u32, h: u32) -> u32 {
    if (w, h) == (3840, 2160) {
        let surface_64k = u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128)) * 65_536;
        return (surface_64k * 2).next_multiple_of(2 << 20) as u32;
    }
    ui_pool_bytes_for_layout((3840, 2160), (w, h))
}

pub(crate) fn ui_pool_bytes_for_layout(legacy: (u32, u32), output: (u32, u32)) -> u32 {
    let surface_64k = |(width, height): (u32, u32)| -> u64 {
        u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * 65_536
    };
    let total = surface_64k(legacy) * 2 + surface_64k(output) * 2;
    total.next_multiple_of(2 << 20) as u32
}

/// 4K separate-interface-plane pool size (`W14A-15`, `02-larpcity #509`):
/// allocates both two legacy 4K UI surfaces and two `w x h` output back
/// buffers (`128 MiB` at `3840x2160`) so FG never warps the 4K HUD.
/// Kept separate from [`ui_pool_bytes_for`] until unowned `settings.rs`
/// (`+0x638 = 1`) and `run.rs` are updated together.
#[allow(dead_code)]
pub(crate) fn ui_pool_bytes_with_interface_plane(w: u32, h: u32) -> u32 {
    ui_pool_bytes_for_layout((3840, 2160), (w, h))
}

/// The settings collection's copy (`0x1D70750`), which every settings store
/// goes through (the init's apply, the runtime updates, the backups): its
/// last store of the video block and the `vzeroupper` after it (11 bytes).
/// The video settings start at collection `+0x450`, so the legacy UI flag is
/// at `+0x638` (settings `+0x1E8`, byte), the legacy UI size at
/// `+0x63C/+0x640` (`+0x1EC/+0x1F0`) and the output size at `+0x654/+0x658`
/// (`+0x204/+0x208`).
const SETTINGS_COPY: u32 = larp_title_gtavi::hooks::SETTINGS_CAVE_SPEC.copy_rva;
const STOCK_SETTINGS_COPY: &str = larp_title_gtavi::hooks::SETTINGS_CAVE_SPEC.stock_copy_blake3;
const SETTINGS_COPY_LEN: usize = larp_title_gtavi::hooks::SETTINGS_CAVE_SPEC.copy_len;
/// Padding (`int3`, 60 bytes from `0x55FF284`) between two functions, inside
/// the mapped code.
const SETTINGS_CAVE: u32 = larp_title_gtavi::hooks::SETTINGS_CAVE_SPEC.cave_rva;
const SETTINGS_CAVE_LEN: usize = larp_title_gtavi::hooks::SETTINGS_CAVE_SPEC.cave_len;
/// Tracks whether `SETTINGS_COPY` (`+0x1d70b98`) has already been redirected
/// into `SETTINGS_CAVE` (`+0x55ff285`) so `ultrawide_output`, `ui_pool_for_resolution`,
/// and `ensure_two_plane_ui_for_default_4k` never double-patch the site.
static SETTINGS_COPY_INSTALLED: AtomicBool = AtomicBool::new(false);
/// Shared UI-recreate pulse consumed once by `HudRecreateUiCompare` (`0x0248_D829`).
static LIVE_RECREATE_UI: AtomicU8 = AtomicU8::new(0);
static RECREATE_UI_INSTALLED: AtomicBool = AtomicBool::new(false);
static UI_POOL_DYNAMIC_INSTALLED: AtomicBool = AtomicBool::new(false);
static LIVE_UI_POOL_PTR: AtomicUsize = AtomicUsize::new(0);
static LIVE_OUTPUT_PTR: AtomicUsize = AtomicUsize::new(0);
static LIVE_OUTPUT_BASE: AtomicUsize = AtomicUsize::new(0);
static LIVE_OUTPUT_SERIES_S: AtomicBool = AtomicBool::new(false);
static LISTENERS_READY_DONE: AtomicBool = AtomicBool::new(false);

/// Safe `ReadProcessMemory` read of a `u64` inside this process (zero fault risk).
fn peek_u64(addr: usize) -> Option<u64> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if addr < 0x1_0000 {
        return None;
    }
    let mut out = 0u64;
    let mut done = 0usize;
    // SAFETY: `ReadProcessMemory` validates readability without faulting.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const core::ffi::c_void,
            (&mut out as *mut u64).cast(),
            core::mem::size_of::<u64>(),
            &mut done,
        )
    };
    (ok != 0 && done == core::mem::size_of::<u64>()).then_some(out)
}

/// Retail 1.0.2.1 boot-init DAG and frame-reset listener singletons checked before
/// raising `g_frame_reset_request` (prevents the `+0x577d480` / `+0x2a615de` NULL deref
/// when changing `upscaler`, `upscaler_mode`, or `resolution` live).
fn reset_listeners_ready() -> bool {
    const SETTINGS_LISTENER_SINGLETON: usize =
        larp_title_gtavi::hooks::RESET_LISTENER_GLOBALS.settings_listener;
    const RADAR_TXD_SINGLETON: usize = larp_title_gtavi::hooks::RESET_LISTENER_GLOBALS.radar_txd;
    const RESET_LISTENER_35_SINGLETON: usize =
        larp_title_gtavi::hooks::RESET_LISTENER_GLOBALS.reset_listener_35;
    const BOOT_INIT_DAG: usize = larp_title_gtavi::hooks::RESET_LISTENER_GLOBALS.boot_init_dag;
    if LISTENERS_READY_DONE.load(Ordering::Acquire) {
        return true;
    }
    let base = LIVE_OUTPUT_BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    let ready = peek_u64(base + SETTINGS_LISTENER_SINGLETON).is_some_and(|p| p >= 0x1_0000)
        && peek_u64(base + RESET_LISTENER_35_SINGLETON).is_some_and(|p| p >= 0x1_0000)
        && peek_u64(base + BOOT_INIT_DAG) == Some(0)
        && peek_u64(base + RADAR_TXD_SINGLETON)
            .filter(|&p| p >= 0x1_0000)
            .is_some_and(|render_ptr| {
                peek_u64(render_ptr as usize + 0xc68).is_some_and(|p| p >= 0x1_0000)
                    && peek_u64(render_ptr as usize + 0xc78).is_some_and(|p| p >= 0x1_0000)
            });
    if ready {
        LISTENERS_READY_DONE.store(true, Ordering::Release);
        tracing::info!("settings: boot frame-reset listener singletons ready; live res/upscaler resets unlocked");
    }
    ready
}

/// Requests that the next frame reset rebuild the title's UI pool and surfaces.
pub(crate) fn pulse_recreate_ui() {
    LIVE_RECREATE_UI.store(1, Ordering::Release);
}

/// Preserves the game's UI legacy-flag comparison unless `request` was pulsed to `1`.
fn recreate_ui_compare_stub(request: usize, title_flag: usize) -> Vec<u8> {
    let mut code = vec![0x52, 0x50, 0x48, 0xba]; // push rdx; push rax; mov rdx, request
    code.extend_from_slice(&(request as u64).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xc0, 0x86, 0x02, 0x84, 0xc0, 0x58, 0x75, 0x0e]);
    // xor eax,eax; xchg [rdx],al; test al,al; pop rax; jnz force
    code.extend_from_slice(&[0x48, 0xba]); // mov rdx, title_flag
    code.extend_from_slice(&(title_flag as u64).to_le_bytes());
    code.extend_from_slice(&[0x38, 0x02, 0x5a, 0xc3]); // cmp [rdx],al; pop rdx; ret
    code.extend_from_slice(&[0x5a, 0xc3]); // force: pop rdx; ret (ZF = 0)
    code
}

/// Installs the shared `HudRecreateUiCompare` (`0x0248_D829`) stub at most once.
pub(crate) fn install_recreate_ui_compare_stub(blake3_hex: &str, base: usize) -> anyhow::Result<bool> {
    anyhow::ensure!(
        gtavi_hook_profile(blake3_hex).is_some(),
        "unsupported build for live UI recreate stub"
    );
    if RECREATE_UI_INSTALLED.load(Ordering::Acquire) {
        return Ok(true);
    }
    let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
    let compare = db
        .resolve(base, larp_loader::larp_titledb::SymbolId::HudRecreateUiCompare)
        .ok_or_else(|| anyhow::anyhow!("HUD compare site missing from TitleDb"))?;
    let legacy_flag = db
        .resolve(base, larp_loader::larp_titledb::SymbolId::HudLegacyUiFlag)
        .ok_or_else(|| anyhow::anyhow!("HUD legacy UI flag missing from TitleDb"))?;
    let expected = [0x38, 0x05, 0xc5, 0x60, 0x4b, 0x08];
    let stub = recreate_ui_compare_stub(&LIVE_RECREATE_UI as *const AtomicU8 as usize, legacy_flag);
    // SAFETY: verified retail image; called before title threads start.
    unsafe { larp_loader::call_stub(compare, &expected, &stub) }?;
    RECREATE_UI_INSTALLED.store(true, Ordering::Release);
    Ok(true)
}

/// Cave stub that enables RAGE's 2-plane UI switch (`[rsi+0x638] = 1`) and
/// UI plane size (`[rsi+0x63C/+0x640] = legacy`) on every settings store while
/// preserving the output size `[rsi+0x654/+0x658]` untouched (`40` bytes `<= 59`).
fn two_plane_ui_cave_bytes(legacy: (u32, u32)) -> anyhow::Result<Vec<u8>> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy size
    cave.extend_from_slice(&pair(legacy.0, legacy.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = i64::from(SETTINGS_COPY) + SETTINGS_COPY_LEN as i64 - (i64::from(SETTINGS_CAVE) + cave.len() as i64 + 5);
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&i32::try_from(back)?.to_le_bytes());
    anyhow::ensure!(cave.len() <= SETTINGS_CAVE_LEN, "two-plane UI cave code too long");
    Ok(cave)
}

/// Installs the `SETTINGS_COPY -> SETTINGS_CAVE` trampoline forcing `[rsi+0x638] = 1`
/// so RAGE emits a separate crisp UI plane (`plane 1`, `over` non-empty in `frame_end`)
/// on 16:9 Series X runs (`NS3-0.9` / `FN2-DSP.2`).
///
/// Reuses the verified existing retail `1.0.2.1` sites in `hooks.rs` (`SETTINGS_COPY`
/// `0x01d7_0b98`, `SETTINGS_CAVE` `0x055f_f285`; zero new unregistered RVAs).
fn install_two_plane_ui_cave(
    blake3_hex: &str,
    base: usize,
    legacy: (u32, u32),
    image_size: Option<usize>,
) -> bool {
    if gtavi_hook_profile(blake3_hex).is_none() {
        return false;
    }
    if SETTINGS_COPY_INSTALLED.load(Ordering::Acquire) {
        return true;
    }
    let copy_end = (SETTINGS_COPY as usize).checked_add(SETTINGS_COPY_LEN);
    let cave_end = (SETTINGS_CAVE as usize).checked_add(SETTINGS_CAVE_LEN);
    if let Some(sz) = image_size
        && (copy_end.is_none_or(|e| e > sz) || cave_end.is_none_or(|e| e > sz))
    {
        tracing::warn!("hook: 2-plane UI cave bounds exceed mapped image size {sz:#x}");
        return false;
    }
    let copy = base + SETTINGS_COPY as usize;
    let cave = base + SETTINGS_CAVE as usize;
    // SAFETY: verified retail build hash and bounds above; called before title threads start.
    unsafe {
        let stock_copy = (copy as *const [u8; SETTINGS_COPY_LEN]).read_unaligned();
        if blake3::hash(&stock_copy).to_hex().as_str() != STOCK_SETTINGS_COPY {
            tracing::warn!(
                rva = format_args!("{SETTINGS_COPY:#x}"),
                "hook: unexpected SETTINGS_COPY bytes; leaving 2-plane UI switch untouched"
            );
            return false;
        }
        if (cave as *const [u8; SETTINGS_CAVE_LEN]).read_unaligned() != [0xcc; SETTINGS_CAVE_LEN] {
            tracing::warn!(
                rva = format_args!("{SETTINGS_CAVE:#x}"),
                "hook: unexpected SETTINGS_CAVE padding; leaving 2-plane UI switch untouched"
            );
            return false;
        }
        let code = match two_plane_ui_cave_bytes(legacy) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("hook: failed to encode 2-plane UI cave: {e}");
                return false;
            }
        };
        let jump = match settings_copy_bytes() {
            Ok(j) => j,
            Err(e) => {
                tracing::warn!("hook: failed to encode SETTINGS_COPY jump: {e}");
                return false;
            }
        };
        if let Err(e) = larp_loader::patch(cave, &[0xcc; SETTINGS_CAVE_LEN][..code.len()], &code) {
            tracing::warn!("hook: failed to write 2-plane UI cave at title+{SETTINGS_CAVE:#x}: {e}");
            return false;
        }
        if let Err(e) = larp_loader::patch(copy, &stock_copy, &jump) {
            tracing::warn!("hook: failed to patch SETTINGS_COPY at title+{SETTINGS_COPY:#x}: {e}");
            return false;
        }
    }
    SETTINGS_COPY_INSTALLED.store(true, Ordering::Release);
    tracing::info!(
        copy_rva = format_args!("{SETTINGS_COPY:#x}"),
        cave_rva = format_args!("{SETTINGS_CAVE:#x}"),
        ui_plane = format_args!("{}x{}", legacy.0, legacy.1),
        planes_active = 2u8,
        "hook: RAGE 2-plane UI switch activated (+0x638=1, planes_active=2; LARP_NATIVE_2PLANE=0 disables)"
    );
    true
}

/// Our code for the cave: the copy's store (as `vmovdqu`, the same store),
/// then the three settings as Series S has them, with `output` (or mutable
/// `output_stage` when provided) as the output, and the jump back after the
/// patched site.
#[cfg(test)]
fn settings_cave_bytes(base: usize, output: (u32, u32), legacy: (u32, u32), stage: Option<usize>) -> anyhow::Result<Vec<u8>> {
    settings_cave_bytes_live(base, output, legacy, stage, None)
}

fn settings_cave_bytes_live(
    base: usize,
    output: (u32, u32),
    legacy: (u32, u32),
    stage: Option<usize>,
    output_stage: Option<usize>,
) -> anyhow::Result<Vec<u8>> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    if let Some(stage) = stage {
        // The same aligned pair is read by the redirected UI-size references.
        // Keeping one source of truth permits a later frame-boundary update.
        cave.extend_from_slice(&[0x48, 0x8b, 0x05]); // mov rax, [rip + disp32]
        let next = base + SETTINGS_CAVE as usize + cave.len() + 4;
        let displacement = i32::try_from(stage as i64 - next as i64)?;
        cave.extend_from_slice(&displacement.to_le_bytes());
    } else {
        cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy size
        cave.extend_from_slice(&pair(legacy.0, legacy.1));
    }
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    if let Some(out_stage) = output_stage {
        cave.extend_from_slice(&[0x48, 0x8b, 0x05]); // mov rax, [rip + disp32]
        let next = base + SETTINGS_CAVE as usize + cave.len() + 4;
        let displacement = i32::try_from(out_stage as i64 - next as i64)?;
        cave.extend_from_slice(&displacement.to_le_bytes());
    } else {
        cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, output size
        cave.extend_from_slice(&pair(output.0, output.1));
    }
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = i64::from(SETTINGS_COPY) + SETTINGS_COPY_LEN as i64 - (i64::from(SETTINGS_CAVE) + cave.len() as i64 + 5);
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&i32::try_from(back)?.to_le_bytes());
    anyhow::ensure!(cave.len() <= SETTINGS_CAVE_LEN, "settings cave code too long");
    Ok(cave)
}

/// `jmp cave` and NOPs over the copy's last store.
fn settings_copy_bytes() -> anyhow::Result<[u8; SETTINGS_COPY_LEN]> {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = i64::from(SETTINGS_CAVE) - (i64::from(SETTINGS_COPY) + 5);
    site[1..5].copy_from_slice(&i32::try_from(to)?.to_le_bytes());
    Ok(site)
}

/// Replace the allocator's `mov ecx, immediate` (Series X) or `mov eax, immediate`
/// (Series S) with a read of a mutable size. Preserves flags and stack depth.
fn ui_pool_load_stub(address: usize, series_s: bool) -> Vec<u8> {
    let mut code = vec![0x48, if series_s { 0xb8 } else { 0xb9 }]; // mov rax/rcx, address
    code.extend_from_slice(&(address as u64).to_le_bytes());
    code.extend_from_slice(if series_s {
        &[0x8b, 0x00, 0xc3] // mov eax, [rax]; ret
    } else {
        &[0x8b, 0x09, 0xc3] // mov ecx, [rcx]; ret
    });
    code
}

/// Installs the dynamic `UI_POOL_X`/`UI_POOL_S` load stub and relaxes the
/// `<= 2 MiB` slack check at most once, initialized to `initial_bytes`.
fn install_live_ui_pool_stub(base: usize, series_s: bool, initial_bytes: u32) -> anyhow::Result<()> {
    if UI_POOL_DYNAMIC_INSTALLED.load(Ordering::Acquire) {
        let ptr = LIVE_UI_POOL_PTR.load(Ordering::Acquire);
        if ptr != 0 {
            // SAFETY: aligned writable `AtomicU32` kept alive for the process lifetime.
            unsafe { (*(ptr as *const std::sync::atomic::AtomicU32)).fetch_max(initial_bytes, Ordering::AcqRel) };
        }
        return Ok(());
    }
    let (pool, stock_pool) = if series_s {
        (resolve_rva(base, rvadb::apps::ULTRAWIDE_UI_POOL_SERIES_S_RVA), [0xb8, 0, 0, 0x20, 5])
    } else {
        (resolve_rva(base, rvadb::apps::ULTRAWIDE_UI_POOL_SERIES_X_RVA), [0xb9, 0, 0, 0, 4])
    };
    let check = resolve_rva(base, rvadb::apps::ULTRAWIDE_UI_POOL_SIZE_CHECK_RVA);
    let stock_check = [0x76, 0x01];
    let oversized_ok = [0xeb, 0x01];
    let ptr = match crate::hud_virtual::pool_address() {
        Some(addr) => addr,
        None => larp_loader::near_data(base, 8)?,
    };
    // SAFETY: verified retail build; called before title threads start.
    unsafe {
        let cur_check = (check as *const [u8; 2]).read_unaligned();
        anyhow::ensure!(
            cur_check == stock_check || cur_check == oversized_ok,
            "unexpected UI pool size check"
        );
        (ptr as *mut std::sync::atomic::AtomicU32)
            .write(std::sync::atomic::AtomicU32::new(initial_bytes));
        larp_loader::call_stub(pool, &stock_pool, &ui_pool_load_stub(ptr, series_s))?;
        if cur_check == stock_check {
            larp_loader::patch(check, &stock_check, &oversized_ok)?;
        }
    }
    LIVE_UI_POOL_PTR.store(ptr, Ordering::Release);
    UI_POOL_DYNAMIC_INSTALLED.store(true, Ordering::Release);
    Ok(())
}

/// Computes the UI pool floor required for a live output resolution `(w, h)`.
fn live_ui_pool_bytes(w: u32, h: u32) -> u32 {
    let series_s = LIVE_OUTPUT_SERIES_S.load(Ordering::Acquire);
    let low_preset = larp_hle::settings::low_preset();
    let two_plane_active = !series_s && two_plane_ui_pool_needed((w, h));
    let uw_budget = crate::letterbox::approved_uw_map_budget().map_or(0, |(_, b)| b);
    effective_ui_pool_bytes_for_mode(series_s, low_preset, two_plane_active, (w, h)).max(uw_budget)
}

/// Prepares the title's UI pool, output cave, and UI-recreate pulse before
/// `SettingsManager::set` triggers a frame reset for a new output resolution.
fn prepare_live_output(w: u32, h: u32) {
    let pool_needed = live_ui_pool_bytes(w, h);
    let pool_ptr = LIVE_UI_POOL_PTR.load(Ordering::Acquire);
    if pool_ptr != 0 {
        // SAFETY: aligned writable `AtomicU32` kept alive for the process lifetime.
        unsafe { (*(pool_ptr as *const std::sync::atomic::AtomicU32)).fetch_max(pool_needed, Ordering::AcqRel) };
    }
    let out_ptr = LIVE_OUTPUT_PTR.load(Ordering::Acquire);
    if out_ptr != 0 {
        let packed = u64::from(w) | (u64::from(h) << 32);
        // SAFETY: aligned writable `AtomicU64` kept alive for the process lifetime.
        unsafe { (*(out_ptr as *const std::sync::atomic::AtomicU64)).store(packed, Ordering::Release) };
    }
    pulse_recreate_ui();
    tracing::info!(width = w, height = h, pool_mb = pool_needed >> 20, "resolution: prepared UI pool & recreate pulse for live frame reset");
}

/// Ensures dynamic UI pool and output-cave state stay synced when a frame reset
/// commits a new output resolution `(w, h)`.
fn applied_live_output(w: u32, h: u32) {
    prepare_live_output(w, h);
}

/// Installs the live output-resolution UI pool stub, `HudRecreateUiCompare` pulse
/// stub, and retail listener-readiness gate on retail build 1.0.2.1.
pub fn install_live_output(blake3_hex: &str, base: usize, series_s: bool, image_size: usize) {
    LIVE_OUTPUT_BASE.store(base, Ordering::Release);
    LIVE_OUTPUT_SERIES_S.store(series_s, Ordering::Release);
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    larp_hle::dlss::set_reset_listeners_ready(reset_listeners_ready);
    const UI_POOL_END: usize =
        larp_title_gtavi::hooks::UI_POOL_SITES.series_x_rva + larp_title_gtavi::hooks::UI_POOL_SITES.series_x_len;
    const UI_POOL_CHECK_END: usize =
        larp_title_gtavi::hooks::UI_POOL_SITES.slack_check_rva + larp_title_gtavi::hooks::UI_POOL_SITES.slack_check_len;
    if UI_POOL_END > image_size || UI_POOL_CHECK_END > image_size {
        tracing::warn!("resolution: live UI pool patch bounds exceed mapped image size {image_size:#x}");
        return;
    }
    let stock_bytes = if series_s {
        UI_POOL_FLOOR_SERIES_S_LOW
    } else {
        larp_title_gtavi::hooks::UI_POOL_SITES.series_x_stock_bytes
    };
    if let Err(e) = install_live_ui_pool_stub(base, series_s, stock_bytes) {
        tracing::warn!("resolution: live UI pool stub not installed ({e}); resolution stays restart-only");
        return;
    }
    if let Err(e) = install_recreate_ui_compare_stub(blake3_hex, base) {
        tracing::warn!("resolution: live UI recreate stub not installed ({e}); resolution stays restart-only");
        return;
    }
    larp_hle::settings::set_live_output_hooks(prepare_live_output, applied_live_output);
    tracing::info!("resolution: live F10 resolution switching enabled (dynamic UI pool + recreate stub + listener gate)");
}

/// Darner's native output profile (GPL-3.0-or-later). Verify the mode, scale
/// and pool together before changing the mapped image or starting title threads.
pub unsafe fn ultrawide_output(hash: &str, base: usize, series_s: bool, output: (u32, u32), legacy: (u32, u32)) -> anyhow::Result<()> {
    anyhow::ensure!(
        gtavi_hook_profile(hash).is_some(),
        "unsupported build for native ultrawide output"
    );
    let mode = resolve_rva(base, rvadb::apps::ULTRAWIDE_SDR_MODE_RVA);
    let scale = resolve_rva(base, rvadb::apps::ULTRAWIDE_TEMPORAL_SCALE_RVA);
    let (pool, stock_pool) = if series_s {
        (resolve_rva(base, rvadb::apps::ULTRAWIDE_UI_POOL_SERIES_S_RVA), [0xb8, 0, 0, 0x20, 5])
    } else {
        (resolve_rva(base, rvadb::apps::ULTRAWIDE_UI_POOL_SERIES_X_RVA), [0xb9, 0, 0, 0, 4])
    };
    // SAFETY: the caller holds the mapped retail image, identified above.
    unsafe {
        let stock_mode = (mode as *const [u8; 16]).read_unaligned();
        anyhow::ensure!(blake3::hash(&stock_mode).to_hex().as_str() ==
            "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf", "unexpected SDR mode");
        let stock_scale = (2.0f32 / 3.0).to_le_bytes();
        anyhow::ensure!((scale as *const [u8; 4]).read_unaligned() == stock_scale, "unexpected temporal scale");
        anyhow::ensure!((pool as *const [u8; 5]).read_unaligned() == stock_pool, "unexpected UI pool");
        let copy = base + SETTINGS_COPY as usize;
        let cave = base + SETTINGS_CAVE as usize;
        let stock_copy = (copy as *const [u8; SETTINGS_COPY_LEN]).read_unaligned();
        anyhow::ensure!(blake3::hash(&stock_copy).to_hex().as_str() == STOCK_SETTINGS_COPY, "unexpected settings copy");
        let out_stage = larp_loader::near_data(base, 8)?;
        let out_packed = u64::from(output.0) | (u64::from(output.1) << 32);
        // SAFETY: fresh aligned writable 8-byte allocation kept alive for the process lifetime.
        (out_stage as *mut std::sync::atomic::AtomicU64)
            .write(std::sync::atomic::AtomicU64::new(out_packed));
        let code = settings_cave_bytes_live(base, output, legacy, crate::hud_virtual::stage_address(), Some(out_stage))?;
        let jump = settings_copy_bytes()?;
        anyhow::ensure!((cave as *const [u8; SETTINGS_CAVE_LEN]).read_unaligned() == [0xcc; SETTINGS_CAVE_LEN], "unexpected settings padding");
        let mut new_mode = stock_mode;
        new_mode[..4].copy_from_slice(&output.0.to_le_bytes());
        new_mode[4..8].copy_from_slice(&output.1.to_le_bytes());
        larp_loader::patch(cave, &[0xcc; SETTINGS_CAVE_LEN][..code.len()], &code)?;
        larp_loader::patch(copy, &stock_copy, &jump)?;
        SETTINGS_COPY_INSTALLED.store(true, Ordering::Release);
        LIVE_OUTPUT_PTR.store(out_stage, Ordering::Release);
        larp_loader::patch(mode, &stock_mode, &new_mode)?;
        larp_loader::patch(scale, &stock_scale, &1.0f32.to_le_bytes())?;
        let initial_pool = ui_pool_bytes_for_layout(legacy, output);
        if install_live_ui_pool_stub(base, series_s, initial_pool).is_err() {
            let mut new_pool = stock_pool;
            new_pool[1..].copy_from_slice(&initial_pool.to_le_bytes());
            larp_loader::patch(pool, &stock_pool, &new_pool)?;
        }
    }
    larp_hle::dlss::render_pools_ready(output.0, output.1);
    Ok(())
}

/// Minimum UI pool size (`82 MiB`, stock Series S allocation) enforced when
/// Series S or Low presets run on 4K output (`Panzanella/linux-native` `39ad84b`
/// `UI_POOL` offset/budget reference; avoids allocator OOM on Series S target layout).
const UI_POOL_FLOOR_SERIES_S_LOW: u32 = larp_title_gtavi::hooks::UI_POOL_SITES.series_s_floor_bytes;

/// Retail `1.0.2.1` cutscene letterbox blend factor (`0.0..=1.0`, `09-darner 3f015d91`).
#[allow(dead_code)]
pub const LETTERBOX_BLEND_RVA: usize = crate::letterbox::LETTERBOX_BLEND_RVA;

/// Effective UI memory pool size for `(w, h)`, enforcing `>= 82 MiB` when
/// Series S or Low presets run on 4K output.
#[cfg(test)]
pub(crate) fn effective_ui_pool_bytes(series_s: bool, low_preset: bool, (w, h): (u32, u32)) -> u32 {
    effective_ui_pool_bytes_for_mode(series_s, low_preset, false, (w, h))
}

/// Effective UI memory pool size including the `FN2-DSP.2` / `W18A-7 #4`
/// (`50-larp-nerr 0d72247`) override: allocates the full `128 MiB` 2-plane pool
/// at Series X `(3840, 2160)` whenever 2-plane UI is active (HDR, `LARP_SM86_HUD=1`,
/// FG, or `LARP_UW_MAP=plane`).
pub(crate) fn effective_ui_pool_bytes_for_mode(
    series_s: bool,
    low_preset: bool,
    two_plane_active: bool,
    (w, h): (u32, u32),
) -> u32 {
    let base = ui_pool_bytes_for(w, h);
    if !series_s && two_plane_active {
        base.max(ui_pool_bytes_with_interface_plane(w, h))
    } else if (series_s || low_preset) && (w, h) == (3840, 2160) {
        base.max(UI_POOL_FLOOR_SERIES_S_LOW)
    } else {
        base
    }
}

/// Pure gate for AMD wide/4K (`>= 3840` px wide) Series X 2-plane UI default
/// (`GH #78/#83`: RX 6700 XT hits `0x887A0006` at `0x3024000..0x66d1000` in 1-plane
/// mode at `3840x2160` and `3840x1200`, while 2-plane passes at `3840x1200`,
/// `3840x2160`, and `3840x2400`).
pub(crate) fn amd_wide_2plane_needed((w, _h): (u32, u32), is_amd: bool) -> bool {
    is_amd && w >= 3840
}

#[cfg(windows)]
fn primary_gpu_is_amd() -> bool {
    static IS_AMD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_AMD.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
        const AMD_VENDOR_ID: u32 = 0x1002;
        // SAFETY: standard COM factory creation with no preconditions.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return false;
        };
        let wanted = std::env::var("LARP_ADAPTER")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        let wanted_index = wanted.as_deref().and_then(|s| s.parse::<u32>().ok());
        let wanted_sub = wanted
            .as_deref()
            .filter(|s| s.parse::<u32>().is_err())
            .map(str::to_ascii_lowercase);
        let mut best: Option<(u64, bool)> = None;
        for index in 0..32u32 {
            // SAFETY: valid `IDXGIFactory1`.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            // SAFETY: valid `IDXGIAdapter1`.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let is_amd = desc.VendorId == AMD_VENDOR_ID;
            if wanted_index == Some(index) {
                return is_amd;
            }
            let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end]);
            if wanted_sub.as_deref().is_some_and(|sub| name.to_ascii_lowercase().contains(sub)) {
                return is_amd;
            }
            let vram = desc.DedicatedVideoMemory as u64;
            if best.is_none_or(|(best_vram, _)| vram > best_vram) {
                best = Some((vram, is_amd));
            }
        }
        best.is_some_and(|(_, is_amd)| is_amd)
    })
}

#[cfg(not(windows))]
fn primary_gpu_is_amd() -> bool {
    false
}

/// Pure trigger predicate for forcing RAGE's 2-plane UI switch (`[rsi+0x638]=1`)
/// on 16:9 Series X runs (`LARP_NATIVE_2PLANE=0` kill-switch overrides all).
pub(crate) fn two_plane_ui_requested(
    native_2plane: bool,
    hdr: bool,
    sm86_hud: bool,
    fg: bool,
    frame_warp: bool,
    uw_plane: bool,
    amd_wide_2plane: bool,
) -> bool {
    native_2plane && (hdr || sm86_hud || fg || frame_warp || uw_plane || amd_wide_2plane)
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

fn two_plane_ui_pool_needed((w, h): (u32, u32)) -> bool {
    let native_2plane = env_on_unless_zero("LARP_NATIVE_2PLANE");
    let hdr = larp_hle::hdr::hdr_enabled()
        || std::env::var("LARP_HDR")
            .or_else(|_| std::env::var("DARNER_HDR"))
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes" | "hdr10" | "pq" | "scrgb"
                )
            });
    let sm86_hud = env_truthy("LARP_SM86_HUD");
    let fg_gen_env = std::env::var("LARP_FRAME_GENERATION").ok().is_some_and(|v| {
        let t = v.trim().to_ascii_lowercase();
        !t.is_empty() && !matches!(t.as_str(), "0" | "1" | "off" | "none" | "false")
    });
    let xefg_env = std::env::var("LARP_XESS_FG")
        .or_else(|_| std::env::var("JAXE_XESS_FG"))
        .ok()
        .is_some_and(|v| {
            v.trim()
                .trim_end_matches(['x', 'X'])
                .parse::<u32>()
                .is_ok_and(|n| (2..=4).contains(&n))
        });
    let fg = larp_hle::dlssfg::asked_count() != 0
        || larp_hle::dlssfg::generated_each() != 0
        || fg_gen_env
        || xefg_env
        || std::env::var("LARP_FRAME_GENERATOR").ok().is_some_and(|v| {
            let t = v.trim().to_ascii_lowercase();
            !t.is_empty() && !matches!(t.as_str(), "0" | "off" | "none" | "false")
        })
        || env_truthy("LARP_SLFG");
    let frame_warp = larp_hle::framewarp::wants_inputs() || env_truthy("LARP_FRAME_WARP");
    let uw_plane = crate::letterbox::parse_uw_map_mode(std::env::var("LARP_UW_MAP").ok().as_deref())
        == crate::letterbox::UwMapMode::Plane
        && crate::letterbox::uw_map_plane_size((w, h), true, true, false, crate::letterbox::UwMapMode::Plane)
            .is_some();
    let amd_wide_2plane = amd_wide_2plane_needed((w, h), primary_gpu_is_amd());
    if native_2plane && amd_wide_2plane {
        tracing::info!(
            width = w,
            height = h,
            "hook: AMD wide/4K (>=3840px) defaulting to 2-plane UI to avoid 1-plane 0x887A0006 (GH #78/#83; LARP_NATIVE_2PLANE=0 disables)"
        );
    }
    two_plane_ui_requested(native_2plane, hdr, sm86_hud, fg, frame_warp, uw_plane, amd_wide_2plane)
}

/// Ensures default Series X `3840x2160` runs (when `requested_resolution()` is `None`
/// and `run.rs` skipped `ui_pool_for_resolution`) still enlarge the UI pool to
/// `128 MiB` and activate RAGE's 2-plane UI switch (`[rsi+0x638] = 1`) whenever FG,
/// HDR10, Frame Warp, or `LARP_SM86_HUD` is enabled (`NS3-0.9` / `FN2-DSP.2`).
pub(crate) fn ensure_two_plane_ui_for_default_4k(blake3_hex: &str, base: usize, image_size: usize) -> bool {
    if gtavi_hook_profile(blake3_hex).is_none()
        || SETTINGS_COPY_INSTALLED.load(Ordering::Acquire)
        || larp_hle::console::current() != larp_hle::console::Console::SeriesX
        || !two_plane_ui_pool_needed((3840, 2160))
    {
        return false;
    }
    const UI_POOL_X_END: usize =
        larp_title_gtavi::hooks::UI_POOL_SITES.series_x_rva + larp_title_gtavi::hooks::UI_POOL_SITES.series_x_len;
    const UI_POOL_CHECK_END: usize =
        larp_title_gtavi::hooks::UI_POOL_SITES.slack_check_rva + larp_title_gtavi::hooks::UI_POOL_SITES.slack_check_len;
    if UI_POOL_X_END > image_size
        || UI_POOL_CHECK_END > image_size
        || (SETTINGS_CAVE as usize).saturating_add(SETTINGS_CAVE_LEN) > image_size
    {
        return false;
    }
    ui_pool_for_resolution_with_size(blake3_hex, base, false, (3840, 2160), Some(image_size));
    SETTINGS_COPY_INSTALLED.load(Ordering::Acquire)
}

/// Patches the Series X (`+0x247AD4A`) and Series S (`+0x247AD45`) UI memory
/// pool sizes in the retail build when a custom output resolution is requested,
/// preventing the `+0x247AF2D` (`exit -2147483645`) assert at `System Init`.
/// Also enforces `>= 0x0520_0000` (`82 MiB`) for Series S / Low presets at 4K,
/// and activates RAGE's 2-plane UI switch (`SETTINGS_COPY -> SETTINGS_CAVE`,
/// `[rsi+0x638] = 1`, `128 MiB` at 4K / `94 MiB` at 1440p / `82 MiB` at 1080p)
/// whenever FG, HDR10, Frame Warp, `LARP_SM86_HUD`, or `LARP_UW_MAP=plane` is active
/// (`NS3-0.9` / `FN2-DSP.2`).
pub fn ui_pool_for_resolution(blake3_hex: &str, base: usize, series_s: bool, (w, h): (u32, u32)) {
    ui_pool_for_resolution_with_size(blake3_hex, base, series_s, (w, h), None);
}

fn ui_pool_for_resolution_with_size(
    blake3_hex: &str,
    base: usize,
    series_s: bool,
    (w, h): (u32, u32),
    image_size: Option<usize>,
) {
    const UI_POOL_X: usize = larp_title_gtavi::hooks::UI_POOL_SITES.series_x_rva; // mov ecx, 0x04000000 (64 MiB)
    const UI_POOL_S: usize = larp_title_gtavi::hooks::UI_POOL_SITES.series_s_rva; // mov eax, 0x05200000 (82 MiB)
    const UI_POOL_CHECK: usize = larp_title_gtavi::hooks::UI_POOL_SITES.slack_check_rva; // jbe +1 over int3 (slack <= 2 MiB)
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    let low_preset = larp_hle::settings::low_preset();
    let two_plane_active = !series_s && two_plane_ui_pool_needed((w, h));
    let uw_budget = crate::letterbox::approved_uw_map_budget().map_or(0, |(_, b)| b);
    let base_pool = ui_pool_bytes_for(w, h);
    let pool = effective_ui_pool_bytes_for_mode(series_s, low_preset, two_plane_active, (w, h)).max(uw_budget);
    let floored = pool > base_pool;
    // Stock Series X @ 3840x2160 (legacy flag 0, non-Low, 2-plane inactive) and Stock Series S @ 1920x1080 need no patch.
    if (!series_s && !floored && !two_plane_active && (w, h) == (3840, 2160))
        || (series_s && (w, h) == (1920, 1080))
    {
        larp_hle::dlss::render_pools_ready(w, h);
        return;
    }
    if series_s && pool == UI_POOL_FLOOR_SERIES_S_LOW {
        // Stock `UI_POOL_S` is already 0x0520_0000 (82 MiB); preserve it without shrinking to 64 MiB.
        if floored || two_plane_active {
            // SAFETY: verified retail build hash and exact 2-byte opcode (`jbe +1` -> `jmp +1`).
            if let Err(e) = unsafe { larp_loader::patch(base + UI_POOL_CHECK, &[0x76, 0x01], &[0xeb, 0x01]) } {
                tracing::warn!("hook: UI pool slack check at title+{UI_POOL_CHECK:#x} not patched: {e}");
            }
        }
        larp_hle::dlss::render_pools_ready(w, h);
        tracing::info!(
            width = w,
            height = h,
            pool_mb = pool >> 20,
            "hook: preserved stock 82 MiB Series S UI pool floor at {w}x{h}"
        );
        return;
    }
    let rva = if series_s { UI_POOL_S } else { UI_POOL_X };
    // Patch through the shared mutable UI-pool load stub so live resolution changes
    // can grow the UI pool without restarting (`install_live_output` reuses it).
    match install_live_ui_pool_stub(base, series_s, pool) {
        Ok(()) => {
            if two_plane_active {
                // Fail-closed: only force `+0x638 = 1` after the 2-plane UI pool patch succeeds.
                if install_two_plane_ui_cave(blake3_hex, base, (3840, 2160), image_size)
                    && (w, h) == (3840, 2160)
                {
                    larp_hle::settings::set_force_two_plane_ui_4k(true);
                }
            }
            larp_hle::dlss::render_pools_ready(w, h);
            tracing::info!(
                width = w,
                height = h,
                pool_mb = pool >> 20,
                floored,
                "hook: UI memory pool patched for custom resolution (live-resizable)"
            );
            println!(
                "resolution     UI memory pool adjusted to {} MiB for {w}x{h}",
                pool >> 20
            );
        }
        Err(e) => {
            tracing::warn!("hook: UI pool at title+{rva:#x} not patched: {e}");
        }
    }
}

#[cfg(test)]
mod ui_pool_tests {
    use super::{SETTINGS_CAVE, settings_cave_bytes, ui_pool_bytes_for, ui_pool_bytes_for_layout};

    #[test]
    fn settings_copy_reads_live_output_and_ui_pool_stub_matches_console_reg() {
        use larp_loader::larp_titledb::rvadb::{self, RETAIL_1_0_2_1_IMAGE_BASE, resolve_rva};

        let base = RETAIL_1_0_2_1_IMAGE_BASE;
        let hud_stage = resolve_rva(base, rvadb::apps::TEST_SETTINGS_STAGE_OFFSET);
        let out_stage = hud_stage + 16;
        let cave = super::settings_cave_bytes_live(
            base,
            (3440, 1440),
            (5160, 2160),
            Some(hud_stage),
            Some(out_stage),
        )
        .unwrap();
        assert!(cave.len() <= super::SETTINGS_CAVE_LEN);
        let loads: Vec<usize> = cave
            .windows(3)
            .enumerate()
            .filter_map(|(i, b)| (b == [0x48, 0x8b, 0x05]).then_some(i))
            .collect();
        assert_eq!(loads.len(), 2);
        let target_at = |i: usize| {
            let disp = i32::from_le_bytes(cave[i + 3..i + 7].try_into().unwrap());
            (base + SETTINGS_CAVE as usize + i + 7).checked_add_signed(disp as isize)
        };
        assert_eq!(target_at(loads[0]), Some(hud_stage));
        assert_eq!(target_at(loads[1]), Some(out_stage));

        let stub_x = super::ui_pool_load_stub(0x1_4000_0000, false);
        assert_eq!(&stub_x[0..2], &[0x48, 0xb9]); // mov rcx, imm64
        assert_eq!(&stub_x[10..], &[0x8b, 0x09, 0xc3]); // mov ecx, [rcx]; ret

        let stub_s = super::ui_pool_load_stub(0x1_4000_0000, true);
        assert_eq!(&stub_s[0..2], &[0x48, 0xb8]); // mov rax, imm64
        assert_eq!(&stub_s[10..], &[0x8b, 0x00, 0xc3]); // mov eax, [rax]; ret
    }

    #[test]
    fn settings_copy_reads_the_shared_hud_size() {
        use larp_loader::larp_titledb::rvadb::{self, RETAIL_1_0_2_1_IMAGE_BASE, resolve_rva};

        let base = RETAIL_1_0_2_1_IMAGE_BASE;
        let stage = resolve_rva(base, rvadb::apps::TEST_SETTINGS_STAGE_OFFSET);
        let cave = settings_cave_bytes(base, (3440, 1440), (5160, 2160), Some(stage)).unwrap();
        let load = cave.windows(3).position(|bytes| bytes == [0x48, 0x8b, 0x05]).unwrap();
        let displacement = i32::from_le_bytes(cave[load + 3..load + 7].try_into().unwrap());
        let next = base + SETTINGS_CAVE as usize + load + 7;
        assert_eq!(next.checked_add_signed(displacement as isize), Some(stage));
    }

    #[test]
    fn ui_pool_matches_known_console_and_1440p_sizes() {
        assert_eq!(ui_pool_bytes_for(1920, 1080), 0x0520_0000); // 82 MiB (exact Series S stock)
        assert_eq!(ui_pool_bytes_for(2560, 1440), 0x05E0_0000); // 94 MiB (exact Darner 1440p)
        assert_eq!(ui_pool_bytes_for(3840, 2160), 0x0400_0000); // 64 MiB (4K UI plane off; Series X & Series S)
        assert_eq!(ui_pool_bytes_for(1664, 936), 0x04E0_0000); // 78 MiB
        assert_eq!(ui_pool_bytes_for(1280, 720), 0x0480_0000); // 72 MiB
        assert_eq!(ui_pool_bytes_for_layout((5160, 2160), (3440, 1440)), 128 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (3440, 1440)), 106 << 20);
        assert_eq!(super::effective_ui_pool_bytes(false, false, (3840, 2160)), 0x0400_0000);
        assert_eq!(super::effective_ui_pool_bytes(true, false, (3840, 2160)), 0x0520_0000);
        assert_eq!(super::effective_ui_pool_bytes(false, true, (3840, 2160)), 0x0520_0000);
        assert_eq!(super::effective_ui_pool_bytes(true, true, (3840, 2160)), 0x0520_0000);
        assert_eq!(super::effective_ui_pool_bytes(true, false, (2560, 1440)), 0x05E0_0000);
        assert_eq!(super::effective_ui_pool_bytes(true, false, (1280, 720)), 0x0480_0000);
        // W18A-7 #4 / NS3-0.9: 2-plane UI at Series X 1080p/1440p/4K keeps exact 2-plane pools.
        assert_eq!(super::effective_ui_pool_bytes_for_mode(false, false, true, (3840, 2160)), 128 << 20);
        assert_eq!(super::effective_ui_pool_bytes_for_mode(false, false, true, (2560, 1440)), 94 << 20);
        assert_eq!(super::effective_ui_pool_bytes_for_mode(false, false, true, (1920, 1080)), 82 << 20);
        assert_eq!(super::effective_ui_pool_bytes_for_mode(false, false, false, (3840, 2160)), 64 << 20);
        assert_eq!(super::effective_ui_pool_bytes_for_mode(true, false, true, (3840, 2160)), 0x0520_0000);
    }

    #[test]
    fn two_plane_ui_cave_forces_flag_without_clobbering_output_and_honors_kill_switch() {
        let cave = super::two_plane_ui_cave_bytes((3840, 2160)).unwrap();
        assert_eq!(cave.len(), 40);
        assert!(cave.len() <= super::SETTINGS_CAVE_LEN);
        // Preserves original ymm0 store, forces byte [rsi+0x638] = 1, writes 3840x2160 to [rsi+0x63c].
        assert_eq!(&cave[0..8], &[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]);
        assert_eq!(&cave[8..15], &[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]);
        assert_eq!(&cave[15..17], &[0x48, 0xb8]);
        let pair = (u64::from(2160u32) << 32 | u64::from(3840u32)).to_le_bytes();
        assert_eq!(&cave[17..25], &pair);
        assert_eq!(&cave[25..32], &[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]);
        // Output size slot [rsi+0x654] is never overwritten.
        assert!(!cave.windows(4).any(|w| w == [0x54, 0x06, 0, 0]));
        assert_eq!(&cave[32..35], &[0xc5, 0xf8, 0x77]);
        assert_eq!(cave[35], 0xe9);
        let rel = i32::from_le_bytes(cave[36..40].try_into().unwrap());
        let next = i64::from(SETTINGS_CAVE) + cave.len() as i64;
        assert_eq!(next + i64::from(rel), i64::from(super::SETTINGS_COPY) + super::SETTINGS_COPY_LEN as i64);

        // Trigger predicate activates for HDR, SM86 HUD, FG, Frame Warp, UW plane, or AMD >=3840px; kill-switch disables all.
        assert!(!super::two_plane_ui_requested(true, false, false, false, false, false, false));
        assert!(super::two_plane_ui_requested(true, true, false, false, false, false, false));
        assert!(super::two_plane_ui_requested(true, false, true, false, false, false, false));
        assert!(super::two_plane_ui_requested(true, false, false, true, false, false, false));
        assert!(super::two_plane_ui_requested(true, false, false, false, true, false, false));
        assert!(super::two_plane_ui_requested(true, false, false, false, false, true, false));
        assert!(super::two_plane_ui_requested(true, false, false, false, false, false, true));
        assert!(!super::two_plane_ui_requested(false, true, true, true, true, true, true));

        assert!(super::amd_wide_2plane_needed((3840, 2160), true));
        assert!(super::amd_wide_2plane_needed((3840, 1200), true));
        assert!(!super::amd_wide_2plane_needed((2560, 1440), true));
        assert!(!super::amd_wide_2plane_needed((3200, 1800), true));
        assert!(!super::amd_wide_2plane_needed((3840, 2160), false));
    }

    #[test]
    fn sysdep_spin_wait_handles_zero_timeout_and_wake() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let awake = AtomicU32::new(0);
        assert!(!super::sysdep_spin_wait(&awake, 0));
        assert!(!super::sysdep_spin_wait(&awake, 4));
        awake.store(1, Ordering::Release);
        assert!(!super::sysdep_spin_wait(&awake, 0));
        assert!(super::sysdep_spin_wait(&awake, 4));
    }

    #[test]
    fn pack_sysdep_wait_cfg_encodes_symmetric_and_dynamic_modes() {
        assert_eq!(super::pack_sysdep_wait_cfg(true, false, 64), super::SYSDEP_CFG_DYNAMIC);
        assert_eq!(super::pack_sysdep_wait_cfg(false, true, 0), super::SYSDEP_CFG_DYNAMIC);
        assert_eq!(super::pack_sysdep_wait_cfg(false, false, 64), 64);
        assert_eq!(super::pack_sysdep_wait_cfg(false, false, 16), 16);
    }

    #[test]
    fn sysdep_job_wake_patch_is_disjoint_valid_and_eliminates_lost_wakeup() {
        use larp_loader::larp_titledb::rvadb::apps::{
            SYSDEP_JOB_WAKE_NEW, SYSDEP_JOB_WAKE_OLD, SYSDEP_JOB_WAKE_RVA,
            SYSDEP_JOB_WAKE_TAKE_RVA, SYSDEP_WAKE_WORKERS_RVA, SYSDEP_WORKER_WAIT_CALL_RVA,
        };

        let old = &SYSDEP_JOB_WAKE_OLD;
        let new = &SYSDEP_JOB_WAKE_NEW;
        assert_eq!(old.len(), 51);
        assert_eq!(new.len(), 51);
        assert!(larp_loader::whole_instructions(old));
        assert!(larp_loader::whole_instructions(new));

        // Disjoint from `sysdep_worker_wait` (5-byte gap before `0x0221_C3B9`) and wake detour.
        let end = SYSDEP_JOB_WAKE_RVA + old.len();
        assert_eq!(end, 0x0221_C3B4);
        assert_eq!(end + 5, SYSDEP_WORKER_WAIT_CALL_RVA);
        assert!(
            end <= SYSDEP_WAKE_WORKERS_RVA
                || SYSDEP_JOB_WAKE_RVA >= SYSDEP_WAKE_WORKERS_RVA + 16
        );

        let target_at = |code: &[u8], rel_end: usize| {
            let disp = i32::from_le_bytes(code[rel_end - 4..rel_end].try_into().unwrap());
            (SYSDEP_JOB_WAKE_RVA + rel_end).wrapping_add_signed(disp as isize)
        };

        // Both call targets in OLD and NEW resolve to `Job_PoolPop` (`0x04D9_D9F0`).
        assert_eq!(old[9], 0xE8);
        assert_eq!(target_at(old, 14), SYSDEP_JOB_WAKE_TAKE_RVA);
        assert_eq!(old[31], 0xE8);
        assert_eq!(target_at(old, 36), SYSDEP_JOB_WAKE_TAKE_RVA);
        assert_eq!(new[14], 0xE8);
        assert_eq!(target_at(new, 19), SYSDEP_JOB_WAKE_TAKE_RVA);
        assert_eq!(new[31], 0xE8);
        assert_eq!(target_at(new, 36), SYSDEP_JOB_WAKE_TAKE_RVA);

        // Mark-asleep comes first in NEW; helped-pool skip lands on `mov rcx, rdi` (`+0x1C`),
        // helped-pool hit jumps to `mov rbx, rax; mov [rsi+0x10], 1` (`+0x29`),
        // and own-pool empty `je` lands on `SYSDEP_WORKER_WAIT_CALL_RVA`.
        const MARK: [u8; 5] = [0x31, 0xC0, 0x87, 0x46, 0x10];
        const HELPED: [u8; 4] = [0x48, 0x8B, 0x4F, 0x30];
        const OWN: [u8; 3] = [0x48, 0x89, 0xF9];
        const AWAKE_AGAIN: [u8; 10] =
            [0x48, 0x89, 0xC3, 0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00];
        assert_eq!(&old[23..28], &MARK);
        assert_eq!(&new[0..5], &MARK);
        assert_eq!(&new[5..14], &old[0..9]);
        assert_eq!(14 + new[13] as usize, 28);
        assert_eq!(&new[28..31], &OWN);
        assert_eq!(&new[22..24], &[0x0F, 0x85]);
        assert_eq!(target_at(new, 28) - SYSDEP_JOB_WAKE_RVA, 41);
        assert_eq!(&new[41..51], &AWAKE_AGAIN);
        assert_eq!(&new[28..], &old[28..]);
        assert_eq!(SYSDEP_JOB_WAKE_RVA + 41 + new[40] as usize, SYSDEP_WORKER_WAIT_CALL_RVA);

        // Exhaustive interleaving check against a helped-pool job giver.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Step {
            LookHelped,
            MarkAsleep,
            LookOwn,
        }
        #[derive(Clone, Copy)]
        struct Shared {
            job: bool,
            awake: bool,
            event: bool,
        }
        fn find_one(code: &[u8], pat: &[u8]) -> usize {
            let mut it = code
                .windows(pat.len())
                .enumerate()
                .filter_map(|(i, w)| (w == pat).then_some(i));
            let pos = it.next().expect("pattern present");
            assert!(it.next().is_none(), "pattern unique");
            pos
        }
        fn step_order(code: &[u8]) -> [Step; 3] {
            let mut s = [
                (find_one(code, &HELPED), Step::LookHelped),
                (find_one(code, &MARK), Step::MarkAsleep),
                (find_one(code, &OWN), Step::LookOwn),
            ];
            s.sort_by_key(|&(i, _)| i);
            s.map(|(_, st)| st)
        }
        fn run(steps: [Step; 3], st: Shared, giver: usize, next: usize, missed: &mut bool) {
            if giver < 3 {
                let mut g = st;
                let g_next = match giver {
                    0 => {
                        g.job = true;
                        1
                    }
                    1 if g.awake => 3,
                    1 => {
                        g.awake = true;
                        2
                    }
                    _ => {
                        g.event = true;
                        3
                    }
                };
                run(steps, g, g_next, next, missed);
            }
            let Some(&step) = steps.get(next) else {
                if giver >= 3 && st.job && !st.event {
                    *missed = true;
                }
                return;
            };
            let mut w = st;
            match step {
                Step::LookHelped if w.job => return,
                Step::LookHelped | Step::LookOwn => {}
                Step::MarkAsleep => w.awake = false,
            }
            run(steps, w, giver, next + 1, missed);
        }

        let init = Shared { job: false, awake: true, event: false };
        let mut old_missed = false;
        let mut new_missed = false;
        run(step_order(old), init, 0, 0, &mut old_missed);
        run(step_order(new), init, 0, 0, &mut new_missed);
        assert!(old_missed, "retail order must exhibit the lost-wakeup interleaving");
        assert!(!new_missed, "repaired order must have zero lost-wakeup interleavings");
    }
}

/// The write-combined heap's size given to the title in place of the
/// console's: the most its allocator's u32 offsets hold, on the heap's
/// 2 MiB pages.
const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's pages given to the title in place of the console's
/// (~4 GiB virtual reserve, zero extra committed RAM): the title turns the
/// count into bytes in 32 bits (`0xFFFF << 16 == 0xFFFF_0000`, clearing
/// 4K Ultra's `0x975D_0000`-byte placement demand).
const ALIAS_PAGES: u32 = 0xFFFF;

#[cfg(test)]
mod alias_pool_tests {
    use super::ALIAS_PAGES;

    #[test]
    fn alias_pages_fit_u32_bytes_and_4k_ultra_demand() {
        let bytes = ALIAS_PAGES.checked_mul(1 << 16).expect("ALIAS_PAGES * 64 KiB fits in u32");
        assert_eq!((bytes + 0xFFFF) >> 16, ALIAS_PAGES);
        assert!(u64::from(bytes) >= 0x975D_0000, "4K Ultra placer needs 0x975D_0000 bytes");
    }
}

/// `xmem_extheap_alloc_vfn` and `xmem_extheap_free_vfn` as they were.
static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_extheap_alloc_vfn(allocator, size, align)`: the
/// function as it was, then the pages of what it handed out are committed
/// if the allocator is the write-combined heap's (`larp_gpu::wcdemand`). When
/// the host refuses them, the block is returned to the allocator and the title
/// receives `0` (no room) instead of an address that would fault.
extern "system" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: the function as it was, with its arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    if at != 0 && !larp_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize) {
        let free = WC_HEAP_FREE.load(Ordering::Acquire);
        if free != 0 {
            // SAFETY: `xmem_extheap_free_vfn` as it was, returning the refused block to the allocator.
            let original_free: extern "system" fn(u64, u64) -> u64 =
                unsafe { std::mem::transmute(free) };
            original_free(allocator, at);
        }
        return 0;
    }
    at
}

/// In place of `xmem_extheap_free_vfn(allocator, address)`: the pages only
/// this allocation holds are given back, then the function as it was.
extern "system" fn wc_heap_free(allocator: u64, at: u64) -> u64 {
    larp_hle::wcdemand::freeing(allocator as usize, at as usize);
    // SAFETY: the function as it was, with its arguments; its `rax` is passed back.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_FREE.load(Ordering::Acquire)) };
    original(allocator, at)
}

/// Gives the title's write-combined heap and its alias pool room past the
/// console's (`larp_game::hooks::Capacities`), in the image at `base`,
/// if it is a build we have them for. Both are sized for the console's
/// memory, by the model the title sees, and the title stops at a break
/// when its render targets do not fit: at the render sizes and quality
/// options this host is given they do not (the pool's placer wanted 811
/// and 1293 MiB of its 710; the heap had no range for a target of the
/// output's size). Here neither size is memory: the heap is a reservation
/// committed as the title allocates from it (`larp_gpu::wcdemand`), and
/// the pool's pages are a section never committed, its targets and buffers
/// on the card only (`larp_gpu::regions`).
///
/// The pool's page numbers lie in a table in the image with room for 1 GiB
/// of pages, so the table moves to memory of ours near the image and the
/// four instructions that address it are aimed there; without that the
/// pool keeps the console's size. Call before the title runs.
pub fn capacities(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(c) = gtavi_game_hooks(blake3_hex).and_then(|h| h.capacities.as_ref()) else {
        tracing::warn!("hook: none for this build (capacities): the write-combined heap and the alias pool are the console's");
        return Ok(());
    };
    larp_hle::title_wc_heap(base + c.wc_heap_allocator);
    reflection_resolution(c, base);
    // The heap committed as it is used: both entries hooked, or the heap
    // stays the title's own commit (at the size patched below).
    let entries = [
        ("xmem_extheap_alloc_vfn", c.wc_heap_alloc, wc_heap_alloc as *const () as usize, &WC_HEAP_ALLOC),
        ("xmem_extheap_free_vfn", c.wc_heap_free, wc_heap_free as *const () as usize, &WC_HEAP_FREE),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = entries
        .iter()
        .find(|(_, f, ..)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    match differs {
        Some((name, f, ..)) => tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva),
        None => {
            // SAFETY: the table is for this exact image (its hash), mapped at `base`, its
            // entries compared above, and no title code runs yet. The alloc's detour goes
            // first: alone it commits pages that are committed already.
            let placed = entries.iter().all(|&(name, f, hook, original)| {
                match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
                    Ok(()) => true,
                    Err(e) => {
                        tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                        false
                    }
                }
            });
            if placed {
                larp_hle::wcdemand::arm(base + c.wc_heap_allocator);
                tracing::debug!("hook: write-combined heap reserved, committed as the title allocates from it");
            }
        }
    }
    // SAFETY (every patch below): the table is for this exact image (its
    // hash), mapped at `base`; each patch replaces bytes it compares
    // first with as many, and no title code runs yet.
    let heap = c
        .wc_heap
        .iter()
        .filter(|&&(rva, size)| match unsafe {
            larp_loader::patch(base + rva, &size.to_le_bytes(), &WC_HEAP.to_le_bytes())
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: write-combined heap size at title+{rva:#x} not patched: {e}");
                false
            }
        })
        .count();
    tracing::debug!(
        "hook: write-combined heap of {WC_HEAP:#x} bytes in {heap} of {} rows of the title's sizes",
        c.wc_heap.len()
    );

    let table = match larp_loader::near_data(base + c.alias_page_table, ALIAS_PAGES as usize * 8) {
        Ok(table) => table,
        Err(e) => {
            tracing::warn!("hook: alias pool not enlarged: {e}");
            return Ok(());
        }
    };
    let image = base + c.alias_page_table;
    // SAFETY: table verified for this exact mapped image; no title thread runs yet.
    let pages = patch_alias_pool_with(
        base,
        image,
        table,
        ALIAS_PAGES,
        &c.alias_page_table_uses,
        &c.alias_pages,
        |addr, old, new| unsafe { larp_loader::patch(addr, old, new) }.map_err(|e| e.to_string()),
    )?;
    if pages > 0 {
        larp_hle::alias_pool_pages(ALIAS_PAGES as usize);
        tracing::debug!(
            "hook: alias pool of {ALIAS_PAGES:#x} pages ({} MiB) in {pages} of {} console models' counts, its page table moved to {table:#x}",
            ALIAS_PAGES as usize >> 4,
            c.alias_pages.len()
        );
    }
    Ok(())
}

/// Atomically patches the alias-pool page-table LEA sites and page-count sites
/// (`W15A-6 #3`, `37-legend 9fd1fe50`). Returns `Ok(0)` if a patch failed and all
/// modified sites rolled back cleanly, or `Err(...)` to refuse launch if any
/// rollback fails (leaving the title image half-patched).
fn patch_alias_pool_with(
    base: usize,
    image: usize,
    table: usize,
    alias_pages: u32,
    uses: &[(usize, [u8; 3])],
    page_sites: &[(usize, u8, u32)],
    mut patch: impl FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
) -> Result<usize, String> {
    // An instruction that addresses the table, aimed at `to`.
    let lea = |rva: usize, head: [u8; 3], to: usize| -> Option<[u8; 7]> {
        let disp = i32::try_from(to as i64 - (base + rva + 7) as i64).ok()?;
        let mut code = [0u8; 7];
        code[..3].copy_from_slice(&head);
        code[3..].copy_from_slice(&disp.to_le_bytes());
        Some(code)
    };
    let mut moved = 0;
    for &(rva, head) in uses {
        let done = match (lea(rva, head, image), lea(rva, head, table)) {
            (Some(old), Some(new)) => patch(base + rva, &old, &new),
            _ => Err("the table of ours is out of reach".to_owned()),
        };
        if let Err(e) = done {
            tracing::warn!("hook: alias pool not enlarged: its page table's use at title+{rva:#x}: {e}");
            break;
        }
        moved += 1;
    }
    if moved < uses.len() {
        let mut stuck = Vec::new();
        // All or none: the page allocation fills the table the placer reads.
        for &(rva, head) in uses[..moved].iter().rev() {
            if let (Some(old), Some(new)) = (lea(rva, head, image), lea(rva, head, table)) {
                if let Err(e) = patch(base + rva, &new, &old) {
                    tracing::error!("hook: alias pool table rollback FAILED at title+{rva:#x}: {e}");
                    stuck.push(format!("title+{rva:#x} ({e})"));
                }
            }
        }
        if !stuck.is_empty() {
            return Err(format!(
                "alias pool patch rolled back with site(s) NOT put back: {}",
                stuck.join(", ")
            ));
        }
        return Ok(0);
    }
    let mut patched_pages: Vec<(usize, [u8; 5], [u8; 5])> = Vec::with_capacity(page_sites.len());
    for &(rva, opcode, count) in page_sites {
        let code = |n: u32| {
            let mut code = [opcode; 5];
            code[1..].copy_from_slice(&n.to_le_bytes());
            code
        };
        let old = code(count);
        let new = code(alias_pages);
        match patch(base + rva, &old, &new) {
            Ok(()) => patched_pages.push((rva, old, new)),
            Err(e) => {
                tracing::warn!("hook: alias pool page count at title+{rva:#x} not patched: {e}; rolling back all sites");
                break;
            }
        }
    }
    if patched_pages.len() < page_sites.len() {
        let mut stuck = Vec::new();
        for &(rva, ref old, ref new) in patched_pages.iter().rev() {
            if let Err(e) = patch(base + rva, new, old) {
                tracing::error!("hook: alias pool rollback FAILED at title+{rva:#x}: {e}");
                stuck.push(format!("title+{rva:#x} ({e})"));
            }
        }
        for &(rva, head) in uses.iter().rev() {
            if let (Some(old), Some(new)) = (lea(rva, head, image), lea(rva, head, table)) {
                if let Err(e) = patch(base + rva, &new, &old) {
                    tracing::error!("hook: alias pool table rollback FAILED at title+{rva:#x}: {e}");
                    stuck.push(format!("title+{rva:#x} ({e})"));
                }
            }
        }
        if !stuck.is_empty() {
            return Err(format!(
                "alias pool patch rolled back with site(s) NOT put back: {}",
                stuck.join(", ")
            ));
        }
        return Ok(0);
    }
    Ok(patched_pages.len())
}

#[cfg(test)]
mod alias_pool_rollback_tests {
    use super::patch_alias_pool_with;

    #[test]
    fn partial_failure_rolls_back_cleanly_or_refuses_launch_when_rollback_fails() {
        let uses = [(0x10usize, [0x48, 0x8D, 0x05]), (0x20usize, [0x48, 0x8D, 0x0D])];
        let pages = [(0x30usize, 0xB8u8, 0x4000u32), (0x40usize, 0xB9u8, 0x4000u32)];
        let mut mem = [0u8; 0x60];
        let base = 0usize;
        let image = 0x100usize;
        let table = 0x200usize;
        let seed_lea = |buf: &mut [u8], rva: usize, head: [u8; 3], to: usize| {
            buf[rva..rva + 3].copy_from_slice(&head);
            let disp = (to as i64 - (base + rva + 7) as i64) as i32;
            buf[rva + 3..rva + 7].copy_from_slice(&disp.to_le_bytes());
        };
        let seed_page = |buf: &mut [u8], rva: usize, op: u8, n: u32| {
            buf[rva] = op;
            buf[rva + 1..rva + 5].copy_from_slice(&n.to_le_bytes());
        };
        for &(rva, head) in &uses {
            seed_lea(&mut mem, rva, head, image);
        }
        for &(rva, op, n) in &pages {
            seed_page(&mut mem, rva, op, n);
        }
        let orig = mem;

        // Fail second page site; clean rollback restores all bytes and returns Ok(0).
        let res = patch_alias_pool_with(base, image, table, 0xFFFF, &uses, &pages, |addr, old, new| {
            if addr == 0x40 {
                return Err("denied".to_owned());
            }
            assert_eq!(&mem[addr..addr + old.len()], old);
            mem[addr..addr + new.len()].copy_from_slice(new);
            Ok(())
        });
        assert_eq!(res, Ok(0));
        assert_eq!(mem, orig);

        // Fail second page site AND fail rollback of first use site -> Err refuses launch.
        let res = patch_alias_pool_with(base, image, table, 0xFFFF, &uses, &pages, |addr, old, new| {
            if addr == 0x40 {
                return Err("denied".to_owned());
            }
            if addr == 0x10 && new != &orig[0x10..0x17] {
                mem[addr..addr + new.len()].copy_from_slice(new);
                return Ok(());
            }
            if addr == 0x10 {
                return Err("unwritable".to_owned());
            }
            assert_eq!(&mem[addr..addr + old.len()], old);
            mem[addr..addr + new.len()].copy_from_slice(new);
            Ok(())
        });
        let err = res.unwrap_err();
        assert!(err.contains("NOT put back: title+0x10"), "{err}");
    }
}

/// The title's ray-traced reflections at the full render size where
/// `reflection_resolution` says full: the three reflection profiles'
/// resolution shifts (1, half of each side) become 0. Native spatial filters
/// (`63381c32` / `ff6fdf23`, patched for full-res 4-pass + `s90` stores in
/// `by_hash/code.rs`) stay ON whenever DLSS Ray Reconstruction is inactive;
/// `rr_reflections.rs` (`LARP_RR_REFLECTION_BYPASS=auto`) handles dynamic
/// RR-only bypass instead of unconditionally patching `0x15EB674`/`0x1EED726`.
fn reflection_resolution(c: &larp_game::hooks::Capacities, base: usize) {
    if !larp_hle::settings::full_reflections() {
        return;
    }
    const HALF: [u8; 12] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
    let mut patched = 0;
    for rva in c.reflection_shifts {
        // SAFETY: the table is for this exact image, mapped at `base`; the
        // stock values are compared before the write; the title has not run.
        match unsafe { larp_loader::patch(base + rva, &HALF, &[0; 12]) } {
            Ok(()) => patched += 1,
            Err(e) => tracing::warn!("hook: reflection profile at title+{rva:#x} not patched: {e}"),
        }
    }
    tracing::info!(
        "hook: ray-traced reflections at the full render size, {patched} of 3 profiles patched (native spatial filters kept ON unless RR bypasses them)"
    );
}

/// Retail 1.0.2.1 executable BLAKE3 for inlined RVAs (`turn_limit`, `instance_list`).
const RETAIL_1_0_2_1_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const TURN_LIMIT_SITE_RVA: usize = 0x87_52D4;
const TURN_LIMIT_JA_BYTES: [u8; 6] = [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00];
const RECENT_MOUSE_TURN_FRAMES: u32 = 15;

/// Flag read directly by the 44-byte `call_stub` at `title+0x8752D4`.
/// Stays `false` (preserving stick easing and vehicle turn clamp) unless a
/// mouse camera turn was recorded within [`RECENT_MOUSE_TURN_FRAMES`] frames.
static MOUSE_TURNING: AtomicBool = AtomicBool::new(false);
/// Encodes the last frame the mouse turned the camera as `frame + 1` (`0` = never),
/// staying wrap-exact across all `u32` frame counts (`0..=u32::MAX`).
static LAST_MOUSE_TURN_FRAME: AtomicU64 = AtomicU64::new(0);

const fn mouse_turn_recent(frame: u32, encoded_last: u64) -> bool {
    encoded_last != 0 && frame.wrapping_sub((encoded_last - 1) as u32) <= RECENT_MOUSE_TURN_FRAMES
}

fn parse_mouse_turn_free(turn_limit_env: Option<&str>, mouse_free_env: Option<&str>) -> bool {
    if turn_limit_env.is_some_and(|v| v.trim() == "1") {
        return false;
    }
    !mouse_free_env.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn ja_rel32_target(site: usize, bytes: [u8; 6]) -> Option<usize> {
    if bytes[0] != 0x0F || bytes[1] != 0x87 {
        return None;
    }
    let rel = isize::try_from(i32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]])).ok()?;
    site.checked_add(bytes.len())?.checked_add_signed(rel)
}

/// Builds a 44-byte x86-64 `call_stub` replacing `ja easing` at `title+0x8752D4`
/// (clean-room implementation; site and 15-frame window attributed to
/// `46-ravana 8cfd4755`). Preserves `RFLAGS` and `RAX`: when `*turning != 0`
/// (mouse recently turned) or `!JA` (within clamp), returns to `site + 6`;
/// otherwise drops the return address via `lea rsp, [rsp+8]` and jumps to `easing`.
fn build_turn_limit_stub(turning_ptr: u64, easing_addr: u64) -> [u8; 44] {
    let mut out = [0u8; 44];
    out[0..4].copy_from_slice(&[0x9C, 0x50, 0x48, 0xB8]); // pushfq; push rax; movabs rax, turning_ptr
    out[4..12].copy_from_slice(&turning_ptr.to_le_bytes());
    out[12..17].copy_from_slice(&[0x80, 0x38, 0x00, 0x75, 0x05]); // cmp byte ptr [rax], 0; jnz +5 (-> 22)
    out[17..22].copy_from_slice(&[0x58, 0x9D, 0x77, 0x04, 0xC3]); // pop rax; popfq; ja +4 (-> 25); ret
    out[22..25].copy_from_slice(&[0x58, 0x9D, 0xC3]); // pop rax; popfq; ret
    out[25..30].copy_from_slice(&[0x48, 0x8D, 0x64, 0x24, 0x08]); // lea rsp, [rsp + 8]
    out[30..36].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]); // jmp qword ptr [rip + 0]
    out[36..44].copy_from_slice(&easing_addr.to_le_bytes());
    out
}

/// Updates the 15-frame mouse-only turn-rate bypass state for `frame`
/// (intended to be called from `larp_hle::mousehook` on each camera look poll).
#[allow(dead_code)]
pub fn note_mouse_camera_turn(frame: Option<u32>, turns: bool) {
    let Some(frame) = frame else {
        MOUSE_TURNING.store(turns, Ordering::Relaxed);
        return;
    };
    if turns {
        LAST_MOUSE_TURN_FRAME.store(u64::from(frame) + 1, Ordering::Relaxed);
    }
    MOUSE_TURNING.store(
        mouse_turn_recent(frame, LAST_MOUSE_TURN_FRAME.load(Ordering::Relaxed)),
        Ordering::Relaxed,
    );
}

/// `fn(u32, bool)` adapter for callback registration from `larp_hle::mousehook`.
#[allow(dead_code)]
pub fn note_mouse_camera_turn_u32(frame: u32, turns: bool) {
    note_mouse_camera_turn(Some(frame), turns);
}

/// Configures the title's camera turn-rate clamp (`title+0x8752D4`):
/// - `LARP_TURN_LIMIT=0`: unconditionally NOPs the clamp jump (legacy opt-in;
///   note `JAXE a11cc8d` vehicle tail-light smearing).
/// - `LARP_MOUSE_TURN_FREE` (default ON unless `0|off|false|no`, or
///   `LARP_TURN_LIMIT=1`): installs a conditional 44-byte `call_stub` on retail
///   `1.0.2.1` that bypasses easing only while `MOUSE_TURNING` is set (15-frame
///   mouse window), keeping controller stick easing intact (`46-ravana 8cfd4755`).
pub fn turn_limit(blake3_hex: &str, base: usize) {
    let Some(l) = gtavi_game_hooks(blake3_hex).and_then(|h| h.turn_limit) else {
        tracing::warn!("hook: none for this build (camera frame): the motion vectors of fast turns stay short");
        return;
    };
    let turn_env = std::env::var("LARP_TURN_LIMIT").ok();
    if turn_env.as_deref().map(str::trim) == Some("0") {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
        // code runs yet; a conditional jump becomes nops of its length: the way of a slow turn.
        match unsafe { larp_loader::patch(base + l.rva, l.old, l.new) } {
            Ok(()) => tracing::info!("hook: motion vectors follow the camera through fast turns (title+{:#x})", l.rva),
            Err(e) => tracing::warn!(
                "hook: the turn limit at title+{:#x} not patched: {e}; the motion vectors of fast turns stay short",
                l.rva
            ),
        }
        return;
    }
    let mouse_env = std::env::var("LARP_MOUSE_TURN_FREE").ok();
    if !parse_mouse_turn_free(turn_env.as_deref(), mouse_env.as_deref()) {
        tracing::info!("hook: keeping title camera turn-rate clamp (LARP_MOUSE_TURN_FREE=0)");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3)
        || l.rva != TURN_LIMIT_SITE_RVA
        || l.old != TURN_LIMIT_JA_BYTES
    {
        tracing::info!("hook: keeping title camera turn-rate clamp (set LARP_TURN_LIMIT=0 to remove)");
        return;
    }
    let site = base + l.rva;
    let Some(easing) = ja_rel32_target(site, TURN_LIMIT_JA_BYTES) else {
        return;
    };
    let stub = build_turn_limit_stub(MOUSE_TURNING.as_ptr() as u64, easing as u64);
    // SAFETY: verified 6-byte `ja rel32` in retail 1.0.2.1 before title threads start;
    // `stub` is 44 bytes (`<= detour::SLOT`) and preserves `RFLAGS`, `RAX`, and stack balance.
    match unsafe { larp_loader::call_stub(site, &TURN_LIMIT_JA_BYTES, &stub) } {
        Ok(()) => tracing::info!(
            "hook: conditional mouse-only camera turn-rate bypass installed at title+{:#x} ({RECENT_MOUSE_TURN_FRAMES}-frame window; LARP_MOUSE_TURN_FREE=0 disables)",
            l.rva
        ),
        Err(e) => tracing::warn!(
            "hook: conditional camera turn-rate bypass at title+{:#x} not placed: {e}",
            l.rva
        ),
    }
}

/// `sub_140BC0380(this, size, slot)` as it was.
static SLOT_ENSURE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The allocator's recursive critical section, as the image has it: the
/// object, the lock and the unlock.
static ALLOCATOR_LOCK_OBJECT: AtomicUsize = AtomicUsize::new(0);
static ALLOCATOR_LOCK: AtomicUsize = AtomicUsize::new(0);
static ALLOCATOR_UNLOCK: AtomicUsize = AtomicUsize::new(0);
/// The allocator's capacity, watermark and two list heads, and whether the
/// one-shot log of them has run.
static RANGE_GLOBALS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static RANGE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
type LockFn = unsafe extern "system" fn(usize);

fn range_geometry_once() {
    if RANGE_LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: the title's four globals in its mapped image, read as the title
    // writes them (a u32 and three u16); this is a diagnostic of values the
    // allocator keeps for the run.
    let (capacity, watermark, head_a, head_b) = unsafe {
        (
            (RANGE_GLOBALS[0].load(Ordering::Relaxed) as *const u32).read_volatile(),
            (RANGE_GLOBALS[1].load(Ordering::Relaxed) as *const u16).read_volatile(),
            (RANGE_GLOBALS[2].load(Ordering::Relaxed) as *const u16).read_volatile(),
            (RANGE_GLOBALS[3].load(Ordering::Relaxed) as *const u16).read_volatile(),
        )
    };
    tracing::info!(
        capacity,
        watermark,
        head_a,
        head_b,
        "hook: range allocator's nodes, watermark, heads (heads adjacent, capacity-2/capacity-1: {})",
        head_a.wrapping_add(1) == head_b
    );
}

/// In place of `sub_140BC0380`: runs the slot size read, helper calls and tail
/// call as one step under the allocator's own recursive lock (issue #395).
unsafe extern "system" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    // SAFETY: all three are stored before the detour is placed and never change.
    let (lock, unlock, original) = unsafe {
        (
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_LOCK.load(Ordering::Relaxed)),
            std::mem::transmute::<usize, LockFn>(ALLOCATOR_UNLOCK.load(Ordering::Relaxed)),
            std::mem::transmute::<usize, SlotEnsureFn>(SLOT_ENSURE_ORIGINAL.load(Ordering::Acquire)),
        )
    };
    let object = ALLOCATOR_LOCK_OBJECT.load(Ordering::Relaxed);
    range_geometry_once();
    // SAFETY: the allocator's own object and entry points, and the body as it
    // was with its own arguments. Also holds `vehlock` (re-entrant SRWLOCK) so
    // `sub_140BC0380` and `vehfree`'s alloc/free detours never interleave.
    crate::vehlock::held(|| unsafe {
        lock(object);
        let out = original(this, size, slot);
        unlock(object);
        out
    })
}

/// Wraps the title's 16-bit range allocator's slot ensure in the allocator's
/// own lock and makes its free-node check reject the -1 link (issue #395 / PR #466).
pub fn range_allocator(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "#395's hang and its -1 crash are not fixed";
    let Some(r) = gtavi_game_hooks(blake3_hex).and_then(|h| h.range_allocator.as_ref()) else {
        tracing::warn!("hook: none for this build (range allocator): {WITHOUT}");
        return;
    };
    for (slot, rva) in RANGE_GLOBALS.iter().zip([r.capacity, r.watermark, r.head_a, r.head_b]) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    ALLOCATOR_LOCK_OBJECT.store(base + r.lock_object, Ordering::Relaxed);
    ALLOCATOR_LOCK.store(base + r.lock, Ordering::Relaxed);
    ALLOCATOR_UNLOCK.store(base + r.unlock, Ordering::Relaxed);
    let f = &r.slot_ensure;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // the entry bytes are whole instructions with no rip-relative operand and
    // no branch into them, and no title code runs yet.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            slot_ensure_locked as *const () as usize,
            &SLOT_ENSURE_ORIGINAL,
        )
    } {
        Ok(()) => tracing::info!(
            site = format_args!("{:#x}", f.rva),
            "hook: range allocator's slot ensure runs under the allocator's lock"
        ),
        Err(e) => tracing::warn!(
            "hook: range allocator's slot ensure at title+{:#x} not placed: {e}; {WITHOUT}",
            f.rva
        ),
    }
    let p = &r.is_free_node_head;
    // SAFETY: as above; the patch replaces bytes it compares first with as many.
    match unsafe { larp_loader::patch(base + p.rva, p.old, p.new) } {
        Ok(()) => tracing::info!(
            site = format_args!("{:#x}", p.rva),
            "hook: range allocator's free-node check rejects the -1 link"
        ),
        Err(e) => tracing::warn!(
            "hook: range allocator's free-node check at title+{:#x} not patched: {e}; {WITHOUT}",
            p.rva
        ),
    }
}

#[cfg(test)]
mod range_allocator_tests {
    fn range_allocator() -> larp_game::hooks::RangeAllocator {
        larp_title_gtavi::GtaViProfile::new()
            .game_hooks_by_digest(larp_title_gtavi::hooks::RETAIL_1_0_2_1_BLAKE3)
            .and_then(|h| h.range_allocator)
            .expect("the build's entry")
    }

    #[test]
    fn the_free_node_check_rejects_the_negative_index() {
        let p = range_allocator().is_free_node_head;
        assert_eq!(p.old.len(), p.new.len());
        assert_eq!(p.old[7], 0x74, "je short");
        assert_eq!(p.new[7], 0x76, "jbe short");
        assert_eq!(&p.old[..7], &p.new[..7], "the compare is as it was");
        assert_eq!(p.old[8], p.new[8], "the same target");
        assert_eq!(p.old.iter().zip(p.new).filter(|(old, new)| old != new).count(), 1);
    }

    #[test]
    fn the_slot_ensure_prologue_fits_a_detour() {
        let f = range_allocator().slot_ensure;
        assert_eq!(f.entry.len(), 15);
        assert!((5..=19).contains(&f.entry.len()));
        assert!(f.rip_relative.is_empty());
    }

    #[test]
    fn the_allocator_geometry_is_the_one_the_init_sets() {
        let r = range_allocator();
        assert_eq!(r.watermark, r.capacity + 0x12);
        assert_eq!(r.head_a, r.capacity + 0x14);
        assert_eq!(r.head_b, r.capacity + 0x16);
        assert_eq!(r.head_b - r.head_a, 2);
    }
}

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
fn pager_windows() -> larp_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe { (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
    larp_hle::streamed::Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// A resource map's physical chunks: count of virtual chunks at +0, of
/// physical chunks at +1, then an array of 24-byte entries
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; calls `f` with `(destination, size)` slice using a stack
/// buffer for the common `<= 16` chunk case.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
unsafe fn with_physical_chunks<R>(map: *const u8, f: impl FnOnce(&[(usize, usize)]) -> R) -> R {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        if physicals <= 16 {
            let mut stack = [(0usize, 0usize); 16];
            for (slot, i) in stack[..physicals].iter_mut().zip(virtuals..virtuals + physicals) {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                *slot = (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize);
            }
            f(&stack[..physicals])
        } else {
            let chunks: Vec<(usize, usize)> = (virtuals..virtuals + physicals)
                .map(|i| {
                    let chunk = map.add(16 + 24 * i).cast::<u64>();
                    (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
                })
                .collect();
            f(&chunks)
        }
    }
}

unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: by the contract.
    unsafe { with_physical_chunks(map, |chunks| chunks.to_vec()) }
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`larp_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    unsafe {
        with_physical_chunks(map, |chunks| {
            larp_hle::streamed::placed(pager_windows(), chunks);
        });
    }
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        larp_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
            larp_hle::streamed::Release::Chunk,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call.
    let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
    let windows = pager_windows();
    for (address, size) in chunks {
        if address != 0 && (whole || size < 0x801) {
            larp_hle::streamed::released(windows, address, size, larp_hle::streamed::Release::InMap);
        }
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`larp_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
        let buffer = if copy == 0 { 0 } else { (copy as *const u8).add(32).cast::<usize>().read_unaligned() };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    larp_hle::streamed::filled(pager_windows(), memory, len);
    result
}

extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Detours the streaming pager's placement and releases of chunks in the
/// image at `base`, if it is a build we have them for: what they say makes
/// physical chunks final for the host copies (`larp_gpu::streamed`).
/// Call before the title runs.
pub fn streamed_final(blake3_hex: &str, base: usize) {
    let Some(chunks) = gtavi_game_hooks(blake3_hex).and_then(|h| h.streamed) else {
        tracing::warn!("hook: none for this build (streamed chunks): no streamed chunk is final");
        return;
    };
    for (slot, rva) in WINDOW_GLOBALS.iter().zip([chunks.window_a, chunks.window_size, chunks.window_b]) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    // The vertex copies' fills: without them a vertex copy's piece keeps
    // the bytes it had when it was made (`larp_gpu::pieces::filled`).
    let fills = [
        ("gbuf_vertex_copy_fill_q", vertex_copy_filled_0 as *const () as usize),
        ("gbuf_vertex_copy_fill_from_editor_q", vertex_copy_filled_1 as *const () as usize),
        ("gbuf_vertex_copy_fill_b_q", vertex_copy_filled_2 as *const () as usize),
    ];
    for (((name, hook), f), original) in fills.into_iter().zip(&chunks.vertex_copy_fills).zip(&VERTEX_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {e}; vertex copies it fills keep the bytes \
                 they were made with (streamed chunks)",
                f.rva
            ),
        }
    }
    // The releases first: a placement detoured without them would leave
    // ranges final after their release.
    let detours = [
        ("xmem_stream_free_single_chunk_q", &chunks.release, chunk_released as *const () as usize, &RELEASE),
        ("xmem_resource_map_release_q", &chunks.release_map, map_released as *const () as usize, &RELEASE_MAP),
    ];
    for (name, f, hook, original) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; no streamed chunk is final \
                     (streamed chunks)",
                    f.rva
                );
                return;
            }
        }
    }
    let f = &chunks.place;
    // SAFETY: as above; the function is replaced for good (its entry is
    // compared first).
    match unsafe { larp_loader::replace(base + f.rva, f.entry, chunks_placed as *const () as usize) } {
        Ok(()) => tracing::debug!(
            "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} replaced (streamed chunks)",
            f.rva
        ),
        Err(e) => {
            tracing::warn!(
                "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} not replaced: {e}; no \
                 streamed chunk is final (streamed chunks)",
                f.rva
            );
            return;
        }
    }
}

/// Where the title keeps what the replacements of its pager read: the
/// windows' bases and size, the prereserved window and its size (offsets
/// resolved to addresses), and the functions the readback's destination
/// calls.
static PAGER_GLOBALS: std::sync::OnceLock<PagerGlobals> = std::sync::OnceLock::new();

struct PagerGlobals {
    window_a: usize,
    window_size: usize,
    window_b: usize,
    prereserved: usize,
    prereserved_size: usize,
    readback: larp_game::hooks::ReadbackCalls,
    base: usize,
}

fn pager_globals() -> &'static PagerGlobals {
    PAGER_GLOBALS.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), in the title's window's
/// address range (XMem flags 0x21: from 4 GiB to 2^40), published as both
/// windows; no pool, no pool view, no queue. Beside it, by the same call,
/// the range of the pieces' addresses (`larp_gpu::pieces`), of the
/// same size: reserved, never backed. 0 if the windows are set already, or
/// the arena cannot be reserved (said).
extern "system" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let g = pager_globals();
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(g.window_a) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(g.prereserved), read(g.prereserved_size));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    let arena =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if arena.is_null() {
        larp_hle::pager::not_reserved(size);
        return 0;
    }
    larp_hle::pager::open(arena as usize, size);
    let pieces =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if pieces.is_null() {
        larp_hle::pieces::not_reserved(size);
    } else {
        larp_hle::pieces::open(pieces as usize, size);
    }
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (g.window_size as *mut u64).write_volatile(size as u64);
        (g.window_b as *mut u64).write_volatile(arena as u64);
        (g.window_a as *mut u64).write_volatile(arena as u64);
    }
    1
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
extern "system" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { larp_hle::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
extern "system" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { larp_hle::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
extern "system" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (RVA `0x9799E0`, read
/// in its disassembly): it sizes the item and says where the CPU reads the
/// texture, as the title's does with three differences. The copy into a
/// block of the general heap is made whenever `tex_readback_copy_wanted_q`
/// says so (the title's test that window A is not window B is gone: the
/// card's memory is apart from the processor's here, always); the
/// texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows); and an item over
/// a texture the card writes reads a block of the layer's (below).
///
/// The item (`rage_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`rage_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "system" fn readback_dest(item: *mut u8) -> u64 {
    let g = pager_globals();
    let calls = &g.readback;
    let at = |rva: usize| g.base + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.substitute)),
            std::mem::transmute::<usize, extern "system" fn(u32, u32, u32) -> u32>(at(calls.blocks)),
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.bits)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> usize>(at(calls.getter)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize)>(at(calls.set_getter)),
            std::mem::transmute::<usize, extern "system" fn(usize, u8) -> u64>(at(calls.copy_wanted)),
            std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(at(calls.new16)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> u32>(at(calls.plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // A texture the card writes: the console's reader read its memory
        // in place, through a layout of the texture's. Here the item reads
        // a block of the layer's holding the item's level, rows in order at
        // the item's pitch (`crate::copyback::item_block`), through the
        // layout of the item's description (its level the first) in the
        // plain layout: swizzle mode (byte 8) 0 and flags byte 0xC without
        // 0x10, which would force a tiled mode (`tex_desc_to_d3d_desc`).
        let resource = texture.add(0x20).cast::<usize>().read_unaligned();
        if crate::copyback::card_written(resource) {
            let mut block = [0u64; 4];
            let b = block.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(item.add(8).cast_const(), b, 14);
            b.add(8).write(0);
            b.add(0xC).write(b.add(0xC).read() & !0x10);
            b.add(0xE).write(texture.add(0x10).read() & 3);
            b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
            b.add(0x1C).write(item.add(0x48).read());
            let layout = getter(b);
            set_getter(item, layout);
            return crate::copyback::item_block(item as usize, resource, layout);
        }
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "system" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator (`larp_gpu::pager`). All or none: every entry
/// is compared before the first is written. The layer serves streamed
/// memory only through the allocator, so a build with no table, or an
/// image whose entries are not the code the table names, is an error that
/// stops the run. Call before the title runs, and before
/// [`streamed_final`], which follows it.
/// `budget`: the pool budget the launch asked for in the title's place, in
/// bytes (`larp_gpu::pager`, `lower_budget`).
pub fn stream_pager(blake3_hex: &str, base: usize, budget: Option<u64>) -> Result<(), String> {
    let Some(p) = gtavi_game_hooks(blake3_hex).and_then(|h| h.stream_pager) else {
        return Err("no table of the streaming pager's entry points for this build (stream pager): the layer serves \
                    streamed memory only through its allocator in the pager's place"
            .into());
    };
    let replacements = [
        ("xmem_pager_init", p.init, pager_init as *const () as usize),
        ("xmem_pager_alloc_resource_map", p.alloc_map, pager_alloc_map as *const () as usize),
        ("xmem_pager_free_resource_map", p.free_map, pager_free_map as *const () as usize),
        ("xmem_pager_span_encode", p.span_encode, pager_span_encode as *const () as usize),
        ("xmem_readback_item_alloc_dest_q", p.readback_dest, readback_dest as *const () as usize),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (stream pager): the layer serves streamed memory \
             only through its allocator in the pager's place",
            f.rva
        ));
    }
    let _ = PAGER_GLOBALS.set(PagerGlobals {
        window_a: base + p.window_a,
        window_size: base + p.window_size,
        window_b: base + p.window_b,
        prereserved: base + p.prereserved,
        prereserved_size: base + p.prereserved_size,
        readback: p.readback_calls,
        base,
    });
    larp_hle::pager::install(
        larp_hle::pager::Title {
            lock: base + p.lock,
            lock_fn: base + p.lock_fn,
            unlock_fn: base + p.unlock_fn,
            used: base + p.used,
            budget: base + p.budget,
            starved: base + p.starved,
            peak: base + p.peak,
            categories: base + p.categories,
            of_kinds: if p.of_kinds != 0 { base + p.of_kinds } else { 0 },
            size: if p.size != 0 { base + p.size } else { 0 },
            pause: base + p.pause,
        },
        larp_hle::modules::dstorage::destination_in_flight,
        budget,
    );
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { larp_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced (stream pager)", f.rva),
            // With some replaced and not all, hand-outs and releases would
            // go to two allocators.
            Err(e) => panic!("{name} at title+{:#x} not replaced after its entry was compared: {e}; the pager would be \
                              half replaced", f.rva),
        }
    }
    Ok(())
}

/// The title's function that calls a render phase, as it was; the offset
/// of the phase's number in its record; and for each number the names of
/// its zone on the card's rows and of its zone on the recording thread.
static PHASE_INVOKE: AtomicUsize = AtomicUsize::new(0);
static PHASE_ID: AtomicUsize = AtomicUsize::new(0);
static PHASE_NAMES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();

/// In place of the title's call of a render phase: the same call, with the
/// phase named to the layer for as long as it records
/// (`larp_hle::cardzones::title_records`), and a zone on this thread.
extern "system" fn phase_invoke(phase: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(PHASE_INVOKE.load(Ordering::Acquire)) };
    // SAFETY: the title's record of the phase, which it is about to read.
    let id = unsafe { ((phase + PHASE_ID.load(Ordering::Relaxed)) as *const u32).read_unaligned() };
    let names = PHASE_NAMES.get().and_then(|names| names.get(id as usize)).copied();
    let _zone = larp_tracy::Zone::named(names.map_or("title records a phase", |n| n.1));
    let before = larp_hle::cardzones::title_records(names.map(|n| n.0));
    let _skip = larp_hle::legacy::enter_skip_phase_draws(id);
    let result = original(phase);
    drop(_skip);
    larp_hle::cardzones::title_records(before);
    result
}

/// In a build that is a profiler's client: detours the title's call of a
/// render phase in the image at `base`, if it is a build we have it for,
/// so the zones of the card's time are grouped by the phase whose work
/// they are. Call before the title runs.
pub fn render_phases(blake3_hex: &str, base: usize) {
    let want_zones = larp_hle::cardzones::on();
    let want_skip = larp_hle::legacy::env_wants_phase_skip();
    if !want_zones && !want_skip {
        return;
    }
    const WITHOUT: &str = "the zones of the card's time are not grouped by the title's phases";
    let Some(phases) = gtavi_game_hooks(blake3_hex).and_then(|h| h.render_phases) else {
        tracing::warn!("hook: none for this build (render phases): {WITHOUT}");
        return;
    };
    PHASE_ID.store(phases.id, Ordering::Relaxed);
    if want_zones {
        let _ = PHASE_NAMES.set(
            (0..256u32)
                .map(|id| -> (&'static str, &'static str) {
                    let text = match phases.names.iter().find(|(n, _)| *n == id) {
                        Some((_, name)) => format!("phase {id}: {name}"),
                        None => format!("phase {id}"),
                    };
                    let recorded = format!("title records {text}");
                    (Box::leak(text.into_boxed_str()), Box::leak(recorded.into_boxed_str()))
                })
                .collect(),
        );
    }
    let f = phases.invoke;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, phase_invoke as *const () as usize, &PHASE_INVOKE) } {
        Ok(()) => tracing::debug!("hook: frame_render_phase_invoke at title+{:#x} (render phases)", f.rva),
        Err(e) => tracing::warn!("hook: frame_render_phase_invoke at title+{:#x} not placed: {e}; {WITHOUT} (render phases)", f.rva),
    }
}

/// `frame_render_phases_create` as it was.
static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_render_phases_create()`: the function, which ends
/// with the title's own wait for all its pipeline jobs, then the layer's
/// wait for the host pipelines of what it created
/// (`larp_gpu::pipeline`, `make::wait_until_all_made`).
extern "system" fn phases_created() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    let result = original();
    larp_hle::modules::d3d12x::wait_until_all_made();
    result
}

/// Detours the routine that builds the title's render phases in the image
/// at `base`, if it is a build we have it for: the title then waits there
/// for the host pipelines too, and its world does not start before they
/// are made. Call before the title runs.
pub fn render_phases_create(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a first run's world starts while its pipelines are still being made";
    let Some(f) = gtavi_game_hooks(blake3_hex).and_then(|h| h.render_phases_create) else {
        tracing::warn!("hook: none for this build (frame_render_phases_create): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, phases_created as *const () as usize, &PHASES_CREATE) } {
        Ok(()) => {
            larp_hle::modules::d3d12x::render_phases_hooked();
            tracing::debug!("hook: frame_render_phases_create at title+{:#x} (held until every pipeline is made)", f.rva);
        }
        Err(e) => tracing::warn!("hook: frame_render_phases_create at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// `frame_game_state_ingame_tick_q` as it was.
static INGAME_TICK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_game_state_ingame_tick_q(state)`: the function,
/// between the driver's sleep with the start of a frame's simulation and
/// that simulation's end (`larp_gpu::reflex`).
extern "system" fn ingame_ticking(state: usize) -> usize {
    // SAFETY: the function as it was; its caller passes the state alone.
    let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(INGAME_TICK.load(Ordering::Acquire)) };
    larp_hle::antilag::tick_start();
    larp_hle::reflex::tick_begin();
    let result = original(state);
    larp_hle::reflex::tick_end();
    result
}

/// `frame_post_frame_token` as it was.
static POST_FRAME_TOKEN: AtomicUsize = AtomicUsize::new(0);

/// Lock-free monotonic frame timestamp for `larp_hle::mips::level_pace::frame` (`W9C-8`).
static PACE_ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static PACE_LAST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_level_pace_frame() {
    let now = std::time::Instant::now();
    let origin = *PACE_ORIGIN.get_or_init(|| now);
    let now_ns = now.saturating_duration_since(origin).as_nanos() as u64;
    let prev = PACE_LAST_NS.swap(now_ns.max(1), Ordering::Relaxed);
    if prev != 0 {
        let dt = std::time::Duration::from_nanos(now_ns.saturating_sub(prev));
        larp_hle::mips::level_pace::frame(now, dt);
    }
}

/// In place of `frame_post_frame_token(token)`, which the render thread
/// calls as it begins a frame: the frame takes its number
/// (`larp_gpu::reflex`), a change of upscaler not yet taken asks for the
/// title's frame reset (`larp_gpu::dlss` `render_frame_begins`), then
/// the function, which posts the item the submit thread runs.
extern "system" fn frame_token_posting(token: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(POST_FRAME_TOKEN.load(Ordering::Acquire)) };
    record_level_pace_frame();
    larp_hle::reflex::frame_posted(token);
    larp_hle::dlss::render_frame_begins();
    crate::hud_virtual::frame_begins();
    crate::stream_speed::frame(None);
    sync_reflection_upscale_if_needed();
    original(token)
}

/// Installs Wave 17 title-side hooks before any title thread starts:
/// - `watchdog_table` (opt-in `LARP_TITLE_WATCHDOG=table-probe` AVX probe guard)
/// - `stream_speed` (`LARP_STREAM_SCORE` / `LARP_STREAM_SPEED_RULE`)
/// (Note: `0x5ad_a160` frame-batch pool expansion is already installed by `jobpool::install`.)
pub fn wave17_title_hooks(blake3_hex: &str, base: usize) {
    if blake3_hex == crate::watchdog_table::BUILD {
        crate::watchdog_table::install(base);
    }
    crate::stream_speed::install(blake3_hex, base);
}

/// Detours the title's in-game tick and its render thread's posting of a
/// frame's token item in the image at `base`, if it is a build we have them
/// for: the driver's low latency mode then decides when a frame's
/// simulation starts, the frame's number goes with it to its present, and
/// the render thread's frame begin is where the upscaler asks for a frame reset
/// (the third place, the frame heaps' flip, is a heap event's hook). Call
/// before the title runs.
pub fn reflex(blake3_hex: &str, base: usize) {
    let hooks = gtavi_game_hooks(blake3_hex);
    const NO_TICK: &str = "Reflex's markers have no simulation and its sleep is not called";
    const NO_POST: &str = "no present carries its tick's frame number, and a change of upscaler waits for the next start";
    let places = [
        ("frame_game_state_ingame_tick_q", hooks.and_then(|h| h.ingame_tick), ingame_ticking as *const () as usize, &INGAME_TICK, NO_TICK),
        ("frame_post_frame_token", hooks.and_then(|h| h.post_frame_token), frame_token_posting as *const () as usize, &POST_FRAME_TOKEN, NO_POST),
    ];
    for (name, function, replacement, original, without) in places {
        let Some(f) = function else {
            tracing::warn!("hook: none for this build ({name}): {without}");
            continue;
        };
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, replacement, original) } {
            Ok(()) => {
                tracing::debug!("hook: {name} at title+{:#x} (Reflex)", f.rva);
                if std::ptr::eq(original, &INGAME_TICK) {
                    larp_hle::antilag::tick_hooked();
                }
                if std::ptr::eq(original, &POST_FRAME_TOKEN) {
                    larp_hle::dlss::render_thread_hooked();
                }
            }
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {without}", f.rva),
        }
    }
    frame_ahead(blake3_hex, base);
}

// `LARP_FRAME_AHEAD` (`larp_gpu::queue::ahead`, exported via `larp_hle::ahead`):
// render thread's frame-end wait, using ButterCream's YMM-safe `callhook` / `call_site`.
const AHEAD_LOOP: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.loop_rva;
const AHEAD_LOOP_BYTES: [u8; 22] = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.loop_bytes;
const AHEAD_WAIT_CALL: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.wait_call_rva;
const AHEAD_WAIT_CALL_BYTES: [u8; 5] = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.wait_call_bytes;
const AHEAD_WAIT: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.wait_rva;
const AHEAD_WAIT_PROLOGUE: [u8; 6] = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.wait_prologue;
const AHEAD_ARM_FROM: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.arm_from_rva;
const AHEAD_ARM_BYTES: [u8; 14] = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.arm_bytes;
const AHEAD_FRAME_WAIT: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.frame_wait_rva;
const AHEAD_POLL: usize = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.poll_rva;
const AHEAD_POLL_PROLOGUE: [u8; 6] = larp_title_gtavi::hooks::FRAME_AHEAD_SITES.poll_prologue;

static AHEAD_BASE: AtomicUsize = AtomicUsize::new(0);

extern "system" fn ahead_frame_end_wait(value: u64, flag: u32) -> u64 {
    let early = larp_hle::hookguard::guard("Frame_WaitPrevFrameFence (LARP_FRAME_AHEAD)", || {
        larp_hle::ahead::frame_end(value)
    });
    let result = if early {
        0
    } else {
        // SAFETY: verified entry of `Gfx_FenceWaitTagged`.
        let original: extern "system" fn(u64, u32) -> u64 =
            unsafe { std::mem::transmute(AHEAD_BASE.load(Ordering::Acquire) + AHEAD_WAIT) };
        larp_hle::ahead::our_wait(true);
        let result = original(value, flag);
        larp_hle::ahead::our_wait(false);
        result
    };
    larp_hle::hookguard::guard("Frame_WaitPrevFrameFence (LARP_FRAME_AHEAD)", || {
        larp_hle::ahead::frame_end_returned(value, early)
    });
    result
}

unsafe extern "C" fn ahead_armed(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: YMM-safe callhook thunk's saved registers.
    let param = unsafe { (*regs).rcx };
    larp_hle::hookguard::guard("Frame_RenderEndOfFrame (LARP_FRAME_AHEAD)", || {
        larp_hle::ahead::armed(param)
    });
}

unsafe extern "C" fn ahead_other_wait(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: YMM-safe callhook thunk's saved registers.
    let tagged = unsafe { (*regs).rcx };
    larp_hle::hookguard::guard("Gfx_FenceWaitTagged (LARP_FRAME_AHEAD)", || {
        larp_hle::ahead::other_read(0, tagged)
    });
}

unsafe extern "C" fn ahead_other_poll(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: YMM-safe callhook thunk's saved registers.
    let tagged = unsafe { (*regs).rcx };
    larp_hle::hookguard::guard("Gfx_FenceIsComplete (LARP_FRAME_AHEAD)", || {
        larp_hle::ahead::other_read(1, tagged)
    });
}

fn frame_ahead(blake3_hex: &str, base: usize) {
    if !larp_hle::ahead::on() {
        return;
    }
    if gtavi_game_hooks(blake3_hex).is_none() {
        tracing::warn!("frame ahead (LARP_FRAME_AHEAD): unknown build; not hooked");
        larp_hle::ahead::frame_end_hooked(false);
        return;
    }
    // SAFETY: mapped title image at `base`, verified by hash before any title code runs.
    let holds =
        |at: usize, expected: &[u8]| unsafe { std::slice::from_raw_parts((base + at) as *const u8, expected.len()) } == expected;
    AHEAD_BASE.store(base, Ordering::Release);
    larp_hle::ahead::image(base);
    for (name, at, prologue, routine) in [
        ("Gfx_FenceWaitTagged", AHEAD_WAIT, &AHEAD_WAIT_PROLOGUE, ahead_other_wait as larp_loader::callhook::Before),
        ("Gfx_FenceIsComplete", AHEAD_POLL, &AHEAD_POLL_PROLOGUE, ahead_other_poll as larp_loader::callhook::Before),
    ] {
        // SAFETY: verified integer-ABI function entries (`rcx = tagged`); thin `hook_entry_int`
        // skips 12x 256-bit YMM spills on these ultra-hot fence poll/wait functions.
        match unsafe { larp_loader::callhook::hook_entry_int(base + at, prologue, routine) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{at:#x} (LARP_FRAME_AHEAD)"),
            Err(e) => tracing::warn!("hook: {name} at title+{at:#x} not placed: {e} (LARP_FRAME_AHEAD)"),
        }
    }
    let mut frame_end = false;
    if holds(AHEAD_LOOP, &AHEAD_LOOP_BYTES) && holds(AHEAD_ARM_FROM, &AHEAD_ARM_BYTES) {
        // SAFETY: verified 5-byte `call rel32` instruction.
        match unsafe {
            larp_loader::call_site(base + AHEAD_WAIT_CALL, &AHEAD_WAIT_CALL_BYTES, ahead_frame_end_wait as *const () as usize)
        } {
            Ok(()) => {
                // SAFETY: verified integer-ABI `call Frame_WaitPrevFrameFence`; thin `redirect_call_int`.
                match unsafe {
                    larp_loader::callhook::redirect_call_int(base + AHEAD_ARM_FROM + 3, base + AHEAD_FRAME_WAIT, ahead_armed)
                } {
                    Ok(()) => frame_end = true,
                    Err(e) => tracing::warn!("frame ahead (LARP_FRAME_AHEAD): redirect_call failed: {e}"),
                }
            }
            Err(e) => tracing::warn!("frame ahead (LARP_FRAME_AHEAD): call_site patch failed: {e}"),
        }
    } else {
        tracing::warn!("frame ahead (LARP_FRAME_AHEAD): frame-end wait bytes mismatch; not hooked");
    }
    larp_hle::ahead::frame_end_hooked(frame_end);
    tracing::info!(
        frame_end,
        "frame ahead (LARP_FRAME_AHEAD): frame-end wait {}",
        if frame_end { "hooked" } else { "not hooked" }
    );
}

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are;
/// the lock one thread holds while a block's table is rewritten; first
/// binds that took the lock, and those of them that found another thread
/// holding it.
static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
const GLOBAL_TABLE_STRIPES: usize = 64;
static GLOBAL_TABLE_WRITERS: larp_hle::onewriter::OneWriter<GLOBAL_TABLE_STRIPES> =
    larp_hle::onewriter::OneWriter::new();
static GLOBAL_TABLE_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one thread at a time in it while the block's byte says its table is not
/// written this frame. The first thread rewrites the table and sets the
/// byte; the others wait, find the byte set and bind the address alone, so
/// no thread rewrites a table that another already records draws from
/// (`larp_game::hooks::GlobalTables`). A bind that finds the byte set
/// takes no lock: the byte is set after the last entry is written.
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// (`larp_gpu` `table_lists`), where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
/// Address of the title's first written-back frame-heap buffer slot (`WL-A13`,
/// `61-aura` `0d6b93b`), read proactively before taking a global-table stripe lock.
static FRAME_HEAP_BUFFER: AtomicUsize = AtomicUsize::new(0);
const FRAME_HEAPS_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

fn wait_until(deadline: std::time::Instant, mut ready: impl FnMut() -> bool) -> bool {
    let mut spins = 0u32;
    while !ready() {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        if spins < 64 {
            spins += 1;
            std::hint::spin_loop();
        } else if spins < 128 {
            spins += 1;
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    true
}

fn frame_heaps_laid() -> bool {
    let slot = FRAME_HEAP_BUFFER.load(Ordering::Relaxed);
    if slot == 0 {
        return true;
    }
    // SAFETY: `slot` points to a mapped `u64` buffer base in the title image's `.data`.
    unsafe { (slot as *const u64).read_volatile() != 0 }
}

fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let is_written = || {
        index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
            // SAFETY: the title's array of a byte per block, in its image.
            && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0
    };
    if is_written() {
        return original(context, block);
    }
    if FRAME_HEAP_BUFFER.load(Ordering::Relaxed) != 0 && !frame_heaps_laid() {
        let ready = wait_until(std::time::Instant::now() + FRAME_HEAPS_WAIT, frame_heaps_laid);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            if ready {
                tracing::info!("global tables: frame heaps published before first bind (WL-A13)");
            } else {
                tracing::warn!(
                    timeout_s = FRAME_HEAPS_WAIT.as_secs(),
                    "global tables: timed out waiting for frame heaps before first bind (WL-A13)"
                );
            }
        });
    }
    let slot = index & (GLOBAL_TABLE_STRIPES - 1);
    let me = larp_hle::onewriter::this_thread();
    match GLOBAL_TABLE_WRITERS.claim_guard(slot, me, is_written, || {
        let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
        if waited.is_power_of_two() {
            tracing::debug!(
                "global tables: a frame's first bind found another thread in one {waited} times so far, of {} \
                 first binds",
                GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
            );
        }
    }) {
        Ok(_guard) => {
            GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            original(context, block)
        }
        Err(
            larp_hle::onewriter::Claim::Done
            | larp_hle::onewriter::Claim::Inside
            | larp_hle::onewriter::Claim::Circle,
        ) => original(context, block),
        Err(larp_hle::onewriter::Claim::Mine) => original(context, block),
    }
}

extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// Detours the two functions that bind a global block's shared table in
/// the image at `base`, if it is a build we have them for, so that one
/// thread rewrites a block's table in a frame and no other thread records
/// from it meanwhile. Call before the title runs.
pub fn global_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "threads that record may rewrite a shared table of views while another reads it";
    let Some(tables) = gtavi_game_hooks(blake3_hex).and_then(|h| h.global_tables) else {
        tracing::warn!("hook: none for this build (global tables): {WITHOUT}");
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Ordering::Relaxed);
    if let Some(f) = gtavi_game_hooks(blake3_hex)
        .and_then(|h| h.heap_events)
        .map(|e| e.frame_heaps)
    {
        FRAME_HEAP_BUFFER.store(
            base + f.buffers + f.buffer_stride * f.written_back[0],
            Ordering::Relaxed,
        );
    }
    let binds = [
        ("desc_global_table_bind_gfx_q", global_table_bound_gfx as *const () as usize),
        ("desc_global_table_bind_compute_q", global_table_bound_compute as *const () as usize),
    ];
    for (((name, hook), f), original) in binds.into_iter().zip(&tables.binds).zip(&GLOBAL_TABLE_BINDS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (global tables)", f.rva),
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT} (global tables)", f.rva),
        }
    }
}

/// The two fill functions as they were (graphics, async compute).
static TABLE_FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// NS3-3.3 Step B relay mode resolved from `LARP_VERIFY_FLUSH` (`--verify-flush`),
/// `LARP_NATIVE_GRC_FLUSH`, `LARP_DIRECT_SM66_BINDLESS`, and `LARP_USER_DATA_DENSE`.
/// Default is `Native` (paired Step B default-ON; runtime fails closed if `!sm66`
/// once `D3D12CreateDevice` runs, and any `=0` kill-switch keeps relays `Off`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushRelayMode {
    Off,
    Verify,
    Native,
}

fn flush_relay_mode_from(
    verify_env: Option<&str>,
    native_env: Option<&str>,
    direct_sm66_env: Option<&str>,
    user_data_dense_env: Option<&str>,
) -> FlushRelayMode {
    use larp_hle::modules::d3d12x::grc_flush::{FlushMode, resolve_step_b_activation};
    match resolve_step_b_activation(
        verify_env,
        native_env,
        direct_sm66_env,
        user_data_dense_env,
        true,
    )
    .flush_mode
    {
        FlushMode::Verify => FlushRelayMode::Verify,
        FlushMode::Native => FlushRelayMode::Native,
        FlushMode::Off => FlushRelayMode::Off,
    }
}

fn flush_relay_mode() -> FlushRelayMode {
    static MODE: std::sync::OnceLock<FlushRelayMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        flush_relay_mode_from(
            std::env::var("LARP_VERIFY_FLUSH").ok().as_deref(),
            std::env::var("LARP_NATIVE_GRC_FLUSH").ok().as_deref(),
            std::env::var("LARP_DIRECT_SM66_BINDLESS").ok().as_deref(),
            std::env::var("LARP_USER_DATA_DENSE").ok().as_deref(),
        )
    })
}

static ORIG_FLUSH_DRAW_STATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_FLUSH_DRAW_BINDINGS: AtomicUsize = AtomicUsize::new(0);
static ORIG_FLUSH_COMPUTE_WIDE: AtomicUsize = AtomicUsize::new(0);
static ORIG_FLUSH_COMPUTE_NARROW: AtomicUsize = AtomicUsize::new(0);
/// Optional surgical `larp-recomp::render` fallback entry points chained when
/// `FlushRelayMode::Native` owns the prologues of `0x0003_2130`, `0x0248_C2A0`,
/// and `0x0248_C6B0` before `larp_recomp::apply_asked` runs (preventing any
/// fallback/transient-table/non-SM66 call from degrading back to uncompiled RAGE x86).
static RECOMP_FALLBACK_DRAW_BINDINGS: AtomicUsize = AtomicUsize::new(0);
static RECOMP_FALLBACK_COMPUTE_WIDE: AtomicUsize = AtomicUsize::new(0);
static RECOMP_FALLBACK_COMPUTE_NARROW: AtomicUsize = AtomicUsize::new(0);
static GRC_FLUSH_VERIFIED: AtomicU64 = AtomicU64::new(0);
static GRC_FLUSH_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static GRC_FLUSH_NATIVE_CALLS: AtomicU64 = AtomicU64::new(0);
static TABLE_FILL_VERIFIED: AtomicU64 = AtomicU64::new(0);
static TABLE_FILL_MISMATCHES: AtomicU64 = AtomicU64::new(0);
/// Optional native `CmdSink` callbacks `[draw_state, draw_bindings, compute_wide, compute_narrow]`
/// registered once Wave FN2-4B `FN2-SHD.4` enables the SM 6.6 root signature. While `0`,
/// `LARP_NATIVE_GRC_FLUSH=1` executes `HookMode::Replace` thunks that safely delegate to `orig`.
static NATIVE_FLUSH_SINKS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static FLUSH_RELAY_HANDLES: std::sync::OnceLock<Vec<larp_loader::AtomicRelayHook>> =
    std::sync::OnceLock::new();

#[inline]
fn flush_hook_mode(mode: FlushRelayMode) -> larp_loader::larp_titledb::HookMode {
    use larp_loader::larp_titledb::HookMode;
    match mode {
        FlushRelayMode::Off => HookMode::Off,
        FlushRelayMode::Verify => HookMode::VerifyShadow,
        FlushRelayMode::Native => HookMode::Replace,
    }
}

#[inline]
fn maybe_log_grc_flush_verify(total: u64) {
    if total != 0 && (total & 0xFFFF) == 0 {
        let snap = larp_hle::modules::d3d12x::grc_flush::log_snapshot("verify_progress");
        tracing::info!(
            target: "larp::grc_flush",
            grc_flush_verified = GRC_FLUSH_VERIFIED.load(Ordering::Relaxed),
            grc_flush_mismatches = GRC_FLUSH_MISMATCHES.load(Ordering::Relaxed),
            grc_flush_native_calls = GRC_FLUSH_NATIVE_CALLS.load(Ordering::Relaxed),
            flush_verify_gfx_checked = snap.flush_verify_gfx_checked,
            flush_verify_cmp_checked = snap.flush_verify_cmp_checked,
            flush_verify_mismatches = snap.flush_verify_mismatches,
            direct_sm66_draws_dispatched = snap.direct_sm66_draws_dispatched,
            table_fill_verified = TABLE_FILL_VERIFIED.load(Ordering::Relaxed),
            table_fill_mismatches = TABLE_FILL_MISMATCHES.load(Ordering::Relaxed),
            "grc_flush verify progress"
        );
    }
}

#[inline]
fn record_native_flush_call() {
    thread_local! {
        static LOCAL_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    const BATCH: u32 = 256;
    let next = LOCAL_CALLS.with(|c| {
        let v = c.get().wrapping_add(1);
        if v >= BATCH {
            c.set(0);
            true
        } else {
            c.set(v);
            false
        }
    });
    if !next {
        return;
    }
    let calls = GRC_FLUSH_NATIVE_CALLS.fetch_add(u64::from(BATCH), Ordering::Relaxed)
        + u64::from(BATCH);
    if ((calls & 0xFFFF) == 0 || calls == u64::from(BATCH))
        && larp_hle::modules::d3d12x::grc_flush::should_log_native_progress()
    {
        let snap = larp_hle::modules::d3d12x::grc_flush::log_snapshot("native_progress");
        tracing::info!(
            target: "larp::grc_flush",
            grc_flush_native_calls = calls,
            grc_flush_native_draws = snap.grc_flush_native_draws,
            direct_sm66_draws_dispatched = snap.direct_sm66_draws_dispatched,
            direct_manifest_hits = snap.direct_manifest_hits,
            direct_manifest_misses = snap.direct_manifest_misses,
            "grc_flush native relay progress"
        );
    }
}

extern "system" fn verify_draw_state_thunk(ctx: u64, dirty: u64) -> u64 {
    let orig: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_FLUSH_DRAW_STATE.load(Ordering::Acquire)) };
    if ctx == 0 {
        return orig(ctx, dirty);
    }
    // SAFETY: `ctx` is a live `grcContext` (or `>= 0x12400` zeroed test stub where `draw_program == 0`).
    let guard =
        unsafe { larp_hle::modules::d3d12x::grc_flush::FlushShadowGuard::begin_draw_state(ctx) };
    let given_pipeline = if guard.is_none() {
        // Verified retail 1.0.2.1 offsets (`FlushLayout::retail_1_0_2_1`):
        // `given_pipeline = +0x12330`, `applied_pipeline = +0x123B0`.
        unsafe { (ctx as *const u8).add(0x12330).cast::<u64>().read_unaligned() }
    } else {
        0
    };
    let ret = orig(ctx, dirty);
    let ok = if let Some(g) = guard {
        // SAFETY: `ctx` remained valid across `orig`.
        unsafe { g.finish_and_verify(dirty) }
    } else if given_pipeline != 0 {
        let applied = unsafe { (ctx as *const u8).add(0x123B0).cast::<u64>().read_unaligned() };
        applied == given_pipeline
    } else {
        true
    };
    let total = if ok {
        GRC_FLUSH_VERIFIED.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        GRC_FLUSH_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        larp_loader::record_verify_mismatch();
        GRC_FLUSH_VERIFIED.load(Ordering::Relaxed)
    };
    maybe_log_grc_flush_verify(total);
    ret
}

extern "system" fn native_draw_state_thunk(ctx: u64, dirty: u64) -> u64 {
    record_native_flush_call();
    let sink = NATIVE_FLUSH_SINKS[0].load(Ordering::Acquire);
    if sink != 0 {
        if sink == larp_hle::modules::d3d12x::grc_flush::native_sink_draw_state as *const () as usize
        {
            if larp_hle::modules::d3d12x::grc_flush::try_native_draw_state(ctx, dirty) {
                return 0;
            }
        } else {
            let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(sink) };
            return f(ctx, dirty);
        }
    }
    let orig: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_FLUSH_DRAW_STATE.load(Ordering::Acquire)) };
    let ret = orig(ctx, dirty);
    if ctx != 0 && larp_hle::modules::d3d12x::grc_flush::direct_sm66_native_enabled() {
        larp_hle::modules::d3d12x::grc_flush::observe_post_draw_state(ctx);
    }
    ret
}

#[inline(always)]
fn select_native_fallback(recomp: usize, orig: usize) -> (usize, bool) {
    if recomp != 0 {
        (recomp, true)
    } else {
        (orig, false)
    }
}

/// Bitmask of flush entry points currently hooked by `grc_flush` relays
/// (`bit 0 = draw_bindings / Alt`, `bit 1 = compute_wide / Gfx`, `bit 2 = compute_narrow / Cmp`).
pub fn flush_relays_hooked_mask() -> u8 {
    if flush_relay_mode() == FlushRelayMode::Off {
        return 0;
    }
    let mut mask = 0u8;
    if ORIG_FLUSH_DRAW_BINDINGS.load(Ordering::Acquire) != 0 {
        mask |= 1 << 0;
    }
    if ORIG_FLUSH_COMPUTE_WIDE.load(Ordering::Acquire) != 0 {
        mask |= 1 << 1;
    }
    if ORIG_FLUSH_COMPUTE_NARROW.load(Ordering::Acquire) != 0 {
        mask |= 1 << 2;
    }
    mask
}

/// Registers `larp-recomp::render` surgical Rust fallbacks for the 3 flush
/// entry points (`draw_bindings`, `compute_wide`, `compute_narrow`) when
/// `FlushRelayMode::Native` installed relays before `larp_recomp::apply_asked`.
/// No-op in `FlushRelayMode::Verify` (shadow checks always run untouched RAGE)
/// or `FlushRelayMode::Off` (`larp-recomp` patches the prologues directly).
pub fn register_recomp_flush_fallbacks(
    draw_bindings: usize,
    compute_wide: usize,
    compute_narrow: usize,
) {
    if flush_relay_mode() != FlushRelayMode::Native {
        return;
    }
    RECOMP_FALLBACK_DRAW_BINDINGS.store(draw_bindings, Ordering::Release);
    RECOMP_FALLBACK_COMPUTE_WIDE.store(compute_wide, Ordering::Release);
    RECOMP_FALLBACK_COMPUTE_NARROW.store(compute_narrow, Ordering::Release);
    tracing::info!(
        target: "larp::grc_flush",
        "grc_flush: chained larp-recomp::render fallbacks behind Native flush relays"
    );
}

extern "system" fn native_draw_bindings_thunk(ctx: u64, dirty: u64) -> u64 {
    record_native_flush_call();
    let sink = NATIVE_FLUSH_SINKS[1].load(Ordering::Acquire);
    if sink != 0 {
        if sink
            == larp_hle::modules::d3d12x::grc_flush::native_sink_draw_bindings as *const () as usize
        {
            if larp_hle::modules::d3d12x::grc_flush::try_native_draw_bindings(ctx, dirty) {
                return 0;
            }
        } else {
            let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(sink) };
            return f(ctx, dirty);
        }
    } else if larp_hle::modules::d3d12x::grc_flush::direct_sm66_native_enabled()
        && larp_hle::modules::d3d12x::grc_flush::try_native_draw_bindings(ctx, dirty)
    {
        return 0;
    }
    let (target, is_recomp) = select_native_fallback(
        RECOMP_FALLBACK_DRAW_BINDINGS.load(Ordering::Acquire),
        ORIG_FLUSH_DRAW_BINDINGS.load(Ordering::Acquire),
    );
    if is_recomp {
        let f: extern "win64" fn(*mut u8, u64) = unsafe { std::mem::transmute(target) };
        f(ctx as *mut u8, dirty);
        0
    } else {
        let orig: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(target) };
        orig(ctx, dirty)
    }
}

extern "system" fn native_compute_wide_thunk(ctx: u64) -> u64 {
    record_native_flush_call();
    let sink = NATIVE_FLUSH_SINKS[2].load(Ordering::Acquire);
    if sink != 0 {
        if sink
            == larp_hle::modules::d3d12x::grc_flush::native_sink_compute_wide as *const () as usize
        {
            if larp_hle::modules::d3d12x::grc_flush::try_native_compute_wide(ctx) {
                return 0;
            }
        } else {
            let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(sink) };
            return f(ctx);
        }
    }
    let (target, is_recomp) = select_native_fallback(
        RECOMP_FALLBACK_COMPUTE_WIDE.load(Ordering::Acquire),
        ORIG_FLUSH_COMPUTE_WIDE.load(Ordering::Acquire),
    );
    if is_recomp {
        let f: extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(target) };
        f(ctx as *mut u8);
        0
    } else {
        let orig: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(target) };
        orig(ctx)
    }
}

extern "system" fn native_compute_narrow_thunk(ctx: u64) -> u64 {
    record_native_flush_call();
    let sink = NATIVE_FLUSH_SINKS[3].load(Ordering::Acquire);
    if sink != 0 {
        if sink
            == larp_hle::modules::d3d12x::grc_flush::native_sink_compute_narrow as *const () as usize
        {
            if larp_hle::modules::d3d12x::grc_flush::try_native_compute_narrow(ctx) {
                return 0;
            }
        } else {
            let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(sink) };
            return f(ctx);
        }
    }
    let (target, is_recomp) = select_native_fallback(
        RECOMP_FALLBACK_COMPUTE_NARROW.load(Ordering::Acquire),
        ORIG_FLUSH_COMPUTE_NARROW.load(Ordering::Acquire),
    );
    if is_recomp {
        let f: extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(target) };
        f(ctx as *mut u8);
        0
    } else {
        let orig: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(target) };
        orig(ctx)
    }
}

extern "system" fn verify_draw_bindings_thunk(ctx: u64, dirty: u64) -> u64 {
    let orig: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_FLUSH_DRAW_BINDINGS.load(Ordering::Acquire)) };
    if ctx == 0 {
        return orig(ctx, dirty);
    }
    // SAFETY: `ctx` is a live `grcContext` with `draw_program` at `+0x12328`.
    let guard =
        unsafe { larp_hle::modules::d3d12x::grc_flush::FlushShadowGuard::begin_draw_bindings(ctx) };
    let ret = orig(ctx, dirty);
    let ok = if let Some(g) = guard {
        // SAFETY: `ctx` remained valid across `orig`.
        unsafe { g.finish_and_verify(dirty) }
    } else {
        true
    };
    let total = if ok {
        GRC_FLUSH_VERIFIED.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        GRC_FLUSH_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        larp_loader::record_verify_mismatch();
        GRC_FLUSH_VERIFIED.load(Ordering::Relaxed)
    };
    maybe_log_grc_flush_verify(total);
    ret
}

extern "system" fn verify_compute_wide_thunk(ctx: u64) -> u64 {
    let orig: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_FLUSH_COMPUTE_WIDE.load(Ordering::Acquire)) };
    if ctx == 0 {
        return orig(ctx);
    }
    // SAFETY: `ctx` is a live `grcContext` with `compute_program` at `+0x10`.
    let guard =
        unsafe { larp_hle::modules::d3d12x::grc_flush::FlushShadowGuard::begin_compute(ctx, false) };
    let ret = orig(ctx);
    let ok = if let Some(g) = guard {
        // SAFETY: `ctx` remained valid across `orig`.
        unsafe { g.finish_and_verify(0) }
    } else {
        unsafe { (ctx as *const u8).add(0x12528).cast::<u64>().read_unaligned() == 0 }
    };
    let total = if ok {
        GRC_FLUSH_VERIFIED.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        GRC_FLUSH_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        larp_loader::record_verify_mismatch();
        GRC_FLUSH_VERIFIED.load(Ordering::Relaxed)
    };
    maybe_log_grc_flush_verify(total);
    ret
}

extern "system" fn verify_compute_narrow_thunk(ctx: u64) -> u64 {
    let orig: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(ORIG_FLUSH_COMPUTE_NARROW.load(Ordering::Acquire)) };
    if ctx == 0 {
        return orig(ctx);
    }
    // SAFETY: `ctx` is a live `grcContext` with `compute_program` at `+0x10`.
    let guard =
        unsafe { larp_hle::modules::d3d12x::grc_flush::FlushShadowGuard::begin_compute(ctx, true) };
    let ret = orig(ctx);
    let ok = if let Some(g) = guard {
        // SAFETY: `ctx` remained valid across `orig`.
        unsafe { g.finish_and_verify(0) }
    } else {
        unsafe { (ctx as *const u8).add(0x20).cast::<u64>().read_unaligned() == 0 }
    };
    let total = if ok {
        GRC_FLUSH_VERIFIED.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        GRC_FLUSH_MISMATCHES.fetch_add(1, Ordering::Relaxed);
        larp_loader::record_verify_mismatch();
        GRC_FLUSH_VERIFIED.load(Ordering::Relaxed)
    };
    maybe_log_grc_flush_verify(total);
    ret
}

fn pe_size_of_image(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is the mapped title PE image header.
    unsafe {
        let dos = base as *const u8;
        if dos.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = dos.add(0x3C).cast::<u32>().read_unaligned() as usize;
        if e_lfanew == 0 || e_lfanew > 0x1000 {
            return None;
        }
        let nt = dos.add(e_lfanew);
        if nt.cast::<u32>().read_unaligned() != 0x0000_4550 {
            return None;
        }
        let size = nt.add(0x50).cast::<u32>().read_unaligned() as usize;
        (size > 0x1000).then_some(size)
    }
}

/// Pre-detour trampolines `[gfx, compute]` saved by [`descriptor_tables`] for
/// `larp-recomp`'s direct tablefill bridge (0 if not installed).
pub fn orig_table_fills() -> [usize; 2] {
    [
        TABLE_FILLS[0].load(Ordering::Acquire),
        TABLE_FILLS[1].load(Ordering::Acquire),
    ]
}

/// In place of a descriptor table fill `fn(binding block, layout, table)`:
/// the function fills the table, then the layer is told the table and its
/// layout, for the bind that follows on this thread
/// (`larp_gpu::tablefill`).
fn table_filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes. `TABLE_FILLS` is stored
    // during startup detour installation before any title thread runs.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TABLE_FILLS[N].load(Ordering::Relaxed)) };
    let result = original(block, layout, table);
    larp_hle::tablefill::filled(table, layout);
    if flush_relay_mode() == FlushRelayMode::Verify {
        // SAFETY: `table_fill_gfx` (`N == 0`) or `cctx_descriptor_table_fill_impl` (`N == 1`)
        // just filled `table` from `block` + `layout`.
        let ok = unsafe {
            larp_hle::modules::d3d12x::grc_flush::verify_table_fill_shadow(
                N == 1,
                block,
                layout,
                table,
            )
        };
        if ok {
            TABLE_FILL_VERIFIED.fetch_add(1, Ordering::Relaxed);
        } else {
            TABLE_FILL_MISMATCHES.fetch_add(1, Ordering::Relaxed);
            larp_loader::record_verify_mismatch();
        }
    }
    result
}

extern "system" fn table_filled_gfx(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<0>(block, layout, table)
}

extern "system" fn table_filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<1>(block, layout, table)
}

/// Installs `larp-titledb` `.pdata`-safe [`larp_loader::AtomicRelayHook`] relays
/// for `table_fill` and the 4 `grcContext::Flush` entry points using zero raw
/// hex RVAs. No-op (bypass-free) when `FlushRelayMode::Off` (explicit `=0`
/// burn-in kill-switch). When `FlushRelayMode::Native`, arms `NATIVE_FLUSH_SINKS[0..4]`
/// and RAGE's verified compute `pre_bind` barrier callbacks; runtime dispatch
/// still fails closed per-adapter if `!sm66` and per-pipeline if a shader lacks
/// a `DirectBindingManifest`.
pub fn install_grc_flush_relays(blake3_hex: &str, base: usize, image_size: usize) -> usize {
    let mode = flush_relay_mode();
    if mode == FlushRelayMode::Off {
        return 0;
    }
    use larp_loader::larp_titledb::rvadb::recomp::render as recomp_rvadb;
    use larp_loader::larp_titledb::rvadb::resolve_rva;
    use larp_loader::larp_titledb::{SymbolId, TitleDb};
    let db = TitleDb::retail_1_0_2_1();
    if gtavi_hook_profile(blake3_hex).is_none() {
        return 0;
    }
    if mode == FlushRelayMode::Native
        && larp_hle::modules::d3d12x::grc_flush::step_b_env_enabled()
    {
        let addrs = larp_hle::modules::d3d12x::grc_flush::native_flush_sink_addrs();
        for (slot, addr) in NATIVE_FLUSH_SINKS.iter().zip(addrs) {
            slot.store(addr, Ordering::Release);
        }
        let wide_pre_bind = resolve_rva(base, recomp_rvadb::GFX_PRE_BIND_RVA);
        let narrow_pre_bind = resolve_rva(base, recomp_rvadb::CMP_PRE_BIND_RVA);
        larp_hle::modules::d3d12x::grc_flush::register_compute_pre_bind_callbacks(
            wide_pre_bind,
            narrow_pre_bind,
        );
        tracing::info!(
            target: "larp::grc_flush",
            "grc_flush: armed NATIVE_FLUSH_SINKS[0..4] + compute pre_bind barrier callbacks (NS3-3.3 Step B; runtime SM 6.6 gated)"
        );
    }
    let Ok(zone) = larp_loader::RelayZone::create_near(base, image_size, 0x1_0000, 0x4000) else {
        tracing::warn!("grc_flush: failed to reserve RelayZone near title image");
        return 0;
    };
    let mut installed = Vec::new();
    let specs: [(SymbolId, usize, usize, &AtomicUsize); 4] = [
        (
            SymbolId::GrcFlushDrawState,
            native_draw_state_thunk as *const () as usize,
            verify_draw_state_thunk as *const () as usize,
            &ORIG_FLUSH_DRAW_STATE,
        ),
        (
            SymbolId::GrcFlushDrawBindings,
            native_draw_bindings_thunk as *const () as usize,
            verify_draw_bindings_thunk as *const () as usize,
            &ORIG_FLUSH_DRAW_BINDINGS,
        ),
        (
            SymbolId::GrcFlushComputeWide,
            native_compute_wide_thunk as *const () as usize,
            verify_compute_wide_thunk as *const () as usize,
            &ORIG_FLUSH_COMPUTE_WIDE,
        ),
        (
            SymbolId::GrcFlushComputeNarrow,
            native_compute_narrow_thunk as *const () as usize,
            verify_compute_narrow_thunk as *const () as usize,
            &ORIG_FLUSH_COMPUTE_NARROW,
        ),
    ];
    let hook_mode = flush_hook_mode(mode);
    for (id, native_fn, verify_fn, orig_slot) in specs {
        let Some(entry) = db.get(id) else {
            continue;
        };
        if !entry.has_verified_prologue() {
            tracing::debug!(
                symbol = entry.name,
                "grc_flush: prologue mask empty in TitleDb; failing closed"
            );
            continue;
        }
        // SAFETY: mapped title image; no title thread runs yet.
        if let Err(err) = unsafe { db.verify_prologue(base, entry) } {
            tracing::warn!(symbol = entry.name, %err, "grc_flush: prologue mismatch, skipped");
            continue;
        }
        if verify_fn == 0 || native_fn == 0 {
            continue;
        }
        let target = base + entry.rva as usize;
        // SAFETY: prologue verified against retail 1.0.2.1 TitleDb before patching.
        match unsafe { zone.install_with_verify(target, 0, native_fn, verify_fn, hook_mode) } {
            Ok(relay) => {
                if matches!(mode, FlushRelayMode::Verify | FlushRelayMode::Native) {
                    orig_slot.store(relay.original(), Ordering::Release);
                }
                tracing::info!(
                    target: "larp::grc_flush",
                    symbol = entry.name,
                    ?mode,
                    ?hook_mode,
                    "grc_flush: AtomicRelayHook installed"
                );
                installed.push(relay);
            }
            Err(err) => {
                tracing::warn!(symbol = entry.name, %err, "grc_flush: AtomicRelayHook failed");
            }
        }
    }
    let _ = zone.seal();
    let count = installed.len();
    let _ = FLUSH_RELAY_HANDLES.set(installed);
    count
}

/// Detours the two functions that fill a transient descriptor table in the
/// image at `base`, and places the title's array of persistent tables, so
/// that the layer is told what each table a draw binds holds. Without them
/// (another build, or a detour not placed) no transient table is described
/// and every draw or dispatch that reads one is dropped: the layer has no
/// other way to a table's contents. Call before the title runs.
pub fn descriptor_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "every draw or dispatch that reads a transient descriptor table is dropped";
    let Some(tables) = gtavi_game_hooks(blake3_hex).and_then(|h| h.descriptor_tables) else {
        tracing::error!("hook: none for this build (descriptor table fills): {WITHOUT}");
        return;
    };
    larp_hle::tablefill::persistent_tables(
        base + tables.objects,
        tables.count,
        base + tables.made,
        tables.layout_at,
        tables.table_at,
    );
    let mode = flush_relay_mode();
    let fills = [
        (
            larp_loader::larp_titledb::SymbolId::TableFillGfx,
            "descriptor_table_fill",
            table_filled_gfx as *const () as usize,
        ),
        (
            larp_loader::larp_titledb::SymbolId::TableFillCompute,
            "cctx_descriptor_table_fill_impl",
            table_filled_compute as *const () as usize,
        ),
    ];
    if mode != FlushRelayMode::Off
        && let Some(img_size) = pe_size_of_image(base)
        && let Ok(zone) = larp_loader::RelayZone::create_near(base, img_size, 0x8000, 0x2000)
    {
        let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
        let mut relays = Vec::new();
        for ((sym, name, hook), original) in fills.into_iter().zip(&TABLE_FILLS) {
            let Some(entry) = db.get(sym) else { continue };
            if let Err(e) = unsafe { db.verify_prologue(base, entry) } {
                tracing::error!("hook: {name} prologue failed ({e}); {WITHOUT}");
                continue;
            }
            // SAFETY: TitleDb prologue verified on untouched retail image before title threads start.
            match unsafe {
                zone.install_with_verify(
                    base + entry.rva as usize,
                    0,
                    hook,
                    hook,
                    flush_hook_mode(mode),
                )
            } {
                Ok(relay) => {
                    original.store(relay.original(), Ordering::Release);
                    tracing::info!(
                        target: "larp::grc_flush",
                        symbol = entry.name,
                        ?mode,
                        "grc_flush: table_fill AtomicRelayHook installed"
                    );
                    relays.push(relay);
                }
                Err(e) => tracing::error!("hook: {name} relay not placed: {e}; {WITHOUT}"),
            }
        }
        let _ = zone.seal();
        let _ = install_grc_flush_relays(blake3_hex, base, img_size);
        std::mem::forget(relays);
        return;
    }
    for (((_, name, hook), f), original) in fills.into_iter().zip(&tables.fills).zip(&TABLE_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (descriptor tables)", f.rva),
            Err(e) => tracing::error!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
        }
    }
}

#[cfg(test)]
mod grc_flush_step_b_tests {
    use super::*;

    #[test]
    fn flush_hook_mode_maps_native_to_replace_and_verify_to_shadow() {
        use larp_loader::larp_titledb::HookMode;
        assert_eq!(flush_hook_mode(FlushRelayMode::Off), HookMode::Off);
        assert_eq!(flush_hook_mode(FlushRelayMode::Verify), HookMode::VerifyShadow);
        assert_eq!(flush_hook_mode(FlushRelayMode::Native), HookMode::Replace);

        extern "system" fn mock_orig(_ctx: u64, dirty: u64) -> u64 {
            dirty + 7
        }
        ORIG_FLUSH_DRAW_STATE.store(mock_orig as *const () as usize, Ordering::Release);
        NATIVE_FLUSH_SINKS[0].store(0, Ordering::Release);
        assert_eq!(native_draw_state_thunk(0, 10), 17);

        let mut ctx = vec![0u8; 0x12400];
        let ptr = ctx.as_mut_ptr() as u64;
        assert_eq!(verify_draw_state_thunk(ptr, 5), 12);

        ORIG_FLUSH_DRAW_BINDINGS.store(mock_orig as *const () as usize, Ordering::Release);
        NATIVE_FLUSH_SINKS[1].store(0, Ordering::Release);
        assert_eq!(native_draw_bindings_thunk(ptr, 9), 16);
    }
}

/// The title's functions as they were, for the write-combined heap's
/// detours below.
#[cfg(feature = "diagnostics")]
static RING_LOCK: AtomicUsize = AtomicUsize::new(0);
static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
static RING_FILL: AtomicUsize = AtomicUsize::new(0);
static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);
/// The functions that make rings whose members are taken, as they were.
static TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The functions that make rings whose members are buffer objects, as they
/// were.
static OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
/// The open-lock diagnostic's rings: where their globals are, and their
/// offsets in the image (their names).
#[cfg(feature = "diagnostics")]
static WATCHED_RINGS: [(AtomicUsize, AtomicUsize); 2] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 2];

/// A title buffer's fields the write-combined heap's events need, as
/// `larp_game::hooks::WcHeapWrites` lays them out, and its bind flags
/// (+0xE, two bytes) for the diagnostics.
///
/// # Safety
/// `resource` is a resource object the title passed to one of its
/// functions, alive for the call.
pub(crate) unsafe fn resource_at(resource: *const u8) -> larp_hle::wcheap::Resource {
    // SAFETY: by the contract, the object's header.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        larp_hle::wcheap::Resource {
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
        }
    }
}

/// A title lock as it is now (`rage_tex_lock`).
///
/// # Safety
/// `lock` is a lock the title passed to one of its functions, alive for
/// the call; its resource, if not null, is alive too.
pub(crate) unsafe fn lock_at(lock: *const u8) -> larp_hle::wcheap::Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        larp_hle::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

/// In place of `gbuf_ring_lock_write(ring, lock) -> bool` (diagnostics
/// builds): the function (which ends in `tex_lock`, told above), then a
/// lock of a watched ring is told to the open-lock diagnostic.
#[cfg(feature = "diagnostics")]
extern "system" fn ring_locked(ring: usize, lock: *mut u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *mut u8) -> u64 =
        unsafe { std::mem::transmute(RING_LOCK.load(Ordering::Acquire)) };
    let result = original(ring, lock);
    if result & 0xff != 0 {
        watched_ring_locked(ring, lock);
    }
    result
}

/// A ring lock that succeeded, if the ring is one the open-lock
/// diagnostic watches: its member locked, its members and its counter.
#[cfg(feature = "diagnostics")]
fn watched_ring_locked(ring: usize, lock: *const u8) {
    for (global, name) in &WATCHED_RINGS {
        let global = global.load(Ordering::Relaxed);
        // SAFETY: the title's global, eight bytes in its mapped image.
        if global == 0 || unsafe { (global as *const usize).read_volatile() } != ring {
            continue;
        }
        // SAFETY: the ring the title locked and the lock it passed, alive
        // for this call (`rage_gpu_buffer_ring`: members +0, flags +0x18,
        // counter +0x20; the lock's resource +0x30; a member's memory
        // +0x18).
        unsafe {
            let ring_at = ring as *const u8;
            let count: u8 = if ring_at.add(0x18).cast::<u32>().read_unaligned() & 2 != 0 { 3 } else { 2 };
            let resource = lock.add(0x30).cast::<usize>().read_unaligned();
            let mut members = [0usize; 3];
            let mut member = None;
            for i in 0..count as usize {
                let buffer = ring_at.add(8 * i).cast::<usize>().read_unaligned();
                if buffer != 0 {
                    members[i] = (buffer as *const u8).add(0x18).cast::<usize>().read_unaligned();
                }
                if buffer == resource {
                    member = Some(i as u8);
                }
            }
            let counter = ring_at.add(0x20).cast::<u64>().read_unaligned();
            larp_hle::wcheap::watched_ring_locked(name.load(Ordering::Relaxed), ring, member, members, count, counter);
        }
        return;
    }
}

/// In place of `tex_unlock(lock)`: the end of the write window is told,
/// then the function runs with the lock's mode left for the Unmap it makes
/// (the texture events take it there: `tex_lock` never passes the mode to
/// the API), and the mode is taken back after it.
extern "system" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` is passed back as it comes.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    // SAFETY: the lock the title passed, alive for this call.
    let l = unsafe { lock_at(lock) };
    larp_hle::wcheap::unlocking(l);
    larp_hle::texevents::unlocking(Some(l.mode));
    let result = original(lock);
    larp_hle::texevents::unlocking(None);
    result
}

/// In place of `gbuf_release(buffer)`: a buffer on borrowed memory is told
/// released (one that owns its memory is told by `gbuf_release_parts`,
/// which this calls) and a buffer over streamed memory ended, its piece
/// with it (`larp_gpu::pieces`: this is where the title ends a buffer
/// object's resource, from every class's destructor and for an object it
/// makes again); then the function runs.
extern "system" fn buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    // SAFETY: the buffer the title passed, alive for this call.
    let resource = unsafe { resource_at(buffer) };
    larp_hle::pieces::ended(buffer as usize, resource.memory);
    larp_hle::wcheap::buffer_releasing(resource);
    original(buffer)
}

/// In place of `gbuf_ring_fill(ring, flags, factory) -> bool`: the buffers
/// created while it runs on this thread are ring members.
extern "system" fn ring_filled(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: as above, three arguments; `rax` passed back.
    let original: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { std::mem::transmute(RING_FILL.load(Ordering::Acquire)) };
    larp_hle::wcheap::ring_filling(true);
    let result = original(ring, flags, factory);
    larp_hle::wcheap::ring_filling(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// taken (at most three arguments; the four argument registers are passed
/// as found): the ring members made while it runs on this thread are the
/// GPU's.
extern "system" fn taken_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TAKEN_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::taken_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::taken_rings_making(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// buffer objects despite their bind (at most three arguments; the four
/// argument registers are passed as found): the ring members made while it
/// runs on this thread are in the CPU-written class.
extern "system" fn object_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(OBJECT_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::object_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::object_rings_making(false);
    result
}

/// In place of `gbuf_release_parts(parts)`: the buffer's memory is told
/// released, then the function gives it back.
extern "system" fn buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    // SAFETY: the parts record the title passed, alive for this call.
    let (memory, cpu_kind) =
        unsafe { (parts.add(0x18).cast::<u64>().read_unaligned() as usize, parts.add(0x10).read()) };
    larp_hle::wcheap::released(memory, cpu_kind);
    original(parts)
}

/// Detours the write-combined heap's write windows (`gbuf_ring_lock_write`,
/// `tex_unlock`) and its buffers' release in the image at `base`, if it is
/// a build we have them for, and has the replacements of `tex_lock` and
/// `gbuf_create_resource` tell their events (`crate::pieces`): what they
/// say makes buffers there final for the host copies
/// (`larp_gpu::wcheap`). Call before the title runs.
pub fn wcheap_final(blake3_hex: &str, base: usize) {
    let Some(writes) = gtavi_game_hooks(blake3_hex).and_then(|h| h.wcheap) else {
        tracing::warn!("hook: none for this build (write-combined heap): nothing in the write-combined heap is final");
        return;
    };
    // The ends first: the release (without it a range would stay final
    // over memory handed to another owner), the unlock, then the lock's
    // event and the ring fill, then the creation's event. A failure leaves
    // the rest unplaced, and what is placed makes nothing final without
    // what follows it. The ring fill goes before the creation's event:
    // without it a ring member could not be told apart from a buffer the GPU
    // is given, and no creation is seen.
    let detours = [
        ("gbuf_release_parts", &writes.release, buffer_parts_released as *const () as usize, &RELEASE_PARTS),
        ("tex_unlock", &writes.unlock, tex_unlocking as *const () as usize, &TEX_UNLOCK),
        ("gbuf_ring_fill", &writes.ring_fill, ring_filled as *const () as usize, &RING_FILL),
    ];
    for (i, (name, f, hook, original)) in detours.into_iter().enumerate() {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; the hooks after it are not placed \
                     (write-combined heap)",
                    f.rva
                );
                if i == 2 {
                    crate::pieces::wcheap_hooked(false);
                }
                return;
            }
        }
    }
    crate::pieces::wcheap_hooked(true);
    // The rings whose members are taken: without a hook its rings'
    // members are mirrored ring members, as every other ring's.
    let hooks = [
        taken_rings_made::<0> as *const () as usize,
        taken_rings_made::<1> as *const () as usize,
        taken_rings_made::<2> as *const () as usize,
        taken_rings_made::<3> as *const () as usize,
    ];
    for ((f, hook), original) in writes.taken_rings.iter().zip(hooks).zip(&TAKEN_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: a creation of taken rings at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => tracing::warn!(
                "hook: a creation of taken rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The rings whose members are buffer objects: without a hook its rings'
    // members are mirrored ring members, as every other ring's with a
    // copy-destination bind.
    let hooks = [object_rings_made::<0> as *const () as usize];
    for ((f, hook), original) in writes.object_rings.iter().zip(hooks).zip(&OBJECT_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: a creation of object rings at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => tracing::warn!(
                "hook: a creation of object rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The open-lock diagnostic's rings and its detour of the ring lock.
    #[cfg(feature = "diagnostics")]
    {
        let watched = &writes.watched_rings;
        for ((global, name), &rva) in WATCHED_RINGS.iter().zip(watched.rings) {
            global.store(base + rva, Ordering::Relaxed);
            name.store(rva, Ordering::Relaxed);
        }
        larp_hle::wcheap::watch_rings(larp_hle::wcheap::RingWatch {
            tls_index: larp_loader::title_tls_index(),
            flags_at: watched.thread_flags,
            flags_mask: watched.thread_mask,
            live_counter: base + watched.live_counter,
            snapshot_counter: base + watched.snapshot_counter,
        });
        let f = &writes.ring_lock;
        let hook = ring_locked as *const () as usize;
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &RING_LOCK) } {
            Ok(()) => tracing::debug!("hook: gbuf_ring_lock_write at title+{:#x} (write-combined heap, diagnostics)", f.rva),
            Err(e) => tracing::debug!(
                "hook: gbuf_ring_lock_write at title+{:#x} not placed: {e}; the watched rings' line is empty \
                 (write-combined heap, diagnostics)",
                f.rva
            ),
        }
    }
    // The release of a buffer on borrowed memory: without it no such
    // buffer is registered (`larp_gpu::wcheap::created_borrowed`), and
    // a piece ends only when its object is made again or the allocator
    // takes its memory back (so too where a failure above left this
    // unplaced).
    let f = &writes.buffer_release;
    let hook = buffer_released as *const () as usize;
    // SAFETY: as above.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &BUFFER_RELEASE) } {
        Ok(()) => {
            larp_hle::wcheap::borrowed_releases_seen();
            tracing::debug!("hook: gbuf_release at title+{:#x} (write-combined heap; a piece's end)", f.rva);
        }
        Err(e) => tracing::warn!(
            "hook: gbuf_release at title+{:#x} not placed: {e}; no buffer on borrowed memory is registered \
             (write-combined heap), and no piece ends with its buffer object",
            f.rva
        ),
    }
}

/// The title's upscaler pick as it was, and where its caps are.
static PICK_MODE: AtomicUsize = AtomicUsize::new(0);
static UPSCALER_CAPS: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_upscaler_pick_mode() -> u32`: the function itself,
/// then where it picked the title's own upscaler (6) on a device that is
/// not a Series S, FidelityFX (7) under the same condition on the caps as
/// its Series S branch (0x40), read after the call (it fills them on first
/// use), while the settings have DLSS, FSR or DittoSR as the title last took
/// them (`larp_gpu::dlss` `answers`). FidelityFX is then answered by that.
/// When none answers and the title picked FidelityFX (7, Series S's
/// `FFX_FSR4`), fall back to its own temporal upscaler (6) so unsupported
/// Xbox FSR4 ACO shaders do not fail or stall pipeline compilation.
extern "system" fn upscaler_mode_picked() -> u32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns the mode in eax.
    let original: extern "system" fn() -> u32 = unsafe { std::mem::transmute(PICK_MODE.load(Ordering::Acquire)) };
    let picked = original();
    // SAFETY: the title's global, a byte in its mapped image.
    let caps = unsafe { (UPSCALER_CAPS.load(Ordering::Relaxed) as *const u8).read_volatile() };
    let answered = if picked == 6 && caps & 0x40 != 0 && larp_hle::dlss::answers() {
        7
    } else if picked == 7 && !larp_hle::dlss::answers() {
        6
    } else {
        picked
    };
    larp_hle::dlss::mode_picked(picked, answered);
    answered
}

/// The title's viewport records, as addresses ([`camera_source`]).
static VIEWPORTS: std::sync::OnceLock<(larp_game::hooks::Viewports, usize, u32)> = std::sync::OnceLock::new();

/// The calling thread's block of the title's static thread-local data.
/// The title's code reads it as slot 0 of the thread's TLS array (it was
/// built as the process's executable); the loader maps the title as a
/// library with a TLS index of its own and redirects those loads
/// (`larp_loader::title_tls_index`), so code of ours that does what a
/// title function does takes the block from that index. Slot 0 is another
/// module's block: a write at a title offset there lands past its end, in
/// whatever the heap put behind it.
pub(crate) fn title_tls_block() -> usize {
    // SAFETY: reads the calling thread's title static TLS block via direct inline
    // TEB `TlsSlots` (supporting both `V3-2.4` manual large-page mapping and
    // `LARP_TLS_DIRECT=1`) with automatic fallback to `gs:[0x58][index]`.
    unsafe { larp_loader::current_title_tls_block() }
}

/// The camera of the frame the calling thread draws, from the title's
/// viewport record: the one `pass_postfx_chain_q` takes its upscaler's
/// planes and field of view from, picked as it picks it (by the thread's
/// flags). For frame generation (`larp_gpu::dlssfg`), which checks it
/// against the dispatch.
fn camera() -> Option<larp_hle::dlssfg::Camera> {
    let (v, base, _tls_index) = VIEWPORTS.get()?;
    // SAFETY: the thread's title static TLS block (supports both manual
    // large-page TLS and OS loader TLS) and the title's globals in its
    // mapped image, the index bounded so that the record read is inside it.
    unsafe {
        let block = larp_loader::current_title_tls_block();
        if block == 0 {
            return None;
        }
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index = ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] = ((record + v.perspective) as *const [f32; 4]).read_volatile();
        Some(larp_hle::dlssfg::Camera { matrix, near, far, fov_degrees, aspect })
    }
}

/// Fallback camera pose reader for the Full F9 panel when no upscaler/FG calls
/// `dlssfg::camera_now()` (reads the active render viewport index without TLS).
fn camera_pose_fallback() -> Option<larp_hle::overlay::perf::CameraPose> {
    let (v, base, _tls_index) = VIEWPORTS.get()?;
    // SAFETY: read-only `.data` globals of the verified build; index bounded to `0..16`.
    unsafe {
        let mut index = ((base + v.index[1]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            index = ((base + v.index[0]) as *const i32).read_volatile();
        }
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [_near, _far, fov_degrees, _aspect] =
            ((record + v.perspective) as *const [f32; 4]).read_volatile();
        larp_hle::overlay::perf::camera_pose_from_matrix(matrix, fov_degrees)
    }
}

/// Gives frame generation the title's camera, if this build's viewport
/// records are known; false if not. Call before the title runs.
pub fn camera_source(blake3_hex: &str, base: usize) -> bool {
    let Some(viewports) = gtavi_game_hooks(blake3_hex).and_then(|h| h.viewports) else {
        return false;
    };
    let Some(tls_index) = larp_loader::title_tls_index() else {
        return false;
    };
    let _ = VIEWPORTS.set((viewports, base, tls_index));
    larp_hle::dlssfg::set_camera_source(camera);
    larp_hle::overlay::perf::set_camera_reader(camera_pose_fallback);
    true
}

/// The FidelityFX object's render size as it was.
static FSR_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
/// Enables the render-size override in `fsr_render_size` only after both
/// `render_size` and `pick` detours succeed (`18-larpcity-neo 91f3538`).
static FSR_RENDER_SIZE_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// The frame reset's callback that sets the sizes, as it was.
static RESET_SIZES: AtomicUsize = AtomicUsize::new(0);

/// The virtual HUD needs the frame boundary even when no external upscaler
/// is available. Reuse an upscaler-installed hook if one already exists.
pub fn frame_reset_for_hud(base: usize, mode: &larp_game::hooks::UpscalerMode) -> bool {
    if POST_FRAME_TOKEN.load(Ordering::Acquire) == 0 {
        tracing::warn!("HUD frame reset unavailable: render frame hook was not installed");
        return false;
    }
    if RESET_SIZES.load(Ordering::Acquire) != 0 {
        return true;
    }
    let f = &mode.reset_sizes;
    // SAFETY: this verified build's function is patched before title threads start.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, reset_sizes as *const () as usize, &RESET_SIZES) } {
        Ok(()) => {
            larp_hle::dlss::reset_hooked(base + mode.reset_request);
            true
        }
        Err(e) => {
            tracing::warn!("HUD frame reset hook at title+{:#x} not placed: {e}", f.rva);
            false
        }
    }
}

/// In place of `frame_reset_cb_output_render_size()`: what the settings ask
/// of the upscaler is taken (`larp_gpu::dlss` `resetting`), then the function
/// itself, which asks the upscaler's pick and render size, as does every
/// callback of the reset after it.
extern "system" fn reset_sizes() {
    larp_hle::dlss::resetting();
    crate::hud_virtual::resetting();
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns nothing.
    let original: extern "system" fn() = unsafe { std::mem::transmute(RESET_SIZES.load(Ordering::Acquire)) };
    original()
}

/// In place of `frame_upscaler_fsr_render_size`: the function itself, then
/// a render size of ours over its results. On a device that is not a
/// Series S the function gives the output size, which no state of the
/// title renders at (its own upscaler renders at 0.6667 of the output on
/// both consoles, its Series S branch here too) and whose render targets
/// the title's write-combined heap has no room for.
/// The render size on the path DLSS or FSR answers is the part of the output size
/// the settings ask for, on the title's grid (`larp_gpu::dlss`
/// `render_size`); the title's own on its consoles is 0.6667, DLSS Quality.
extern "system" fn fsr_render_size(fsr: usize, width: *mut i32, height: *mut i32, out_width: i32, out_height: i32) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: Original = unsafe { std::mem::transmute(FSR_RENDER_SIZE.load(Ordering::Acquire)) };
    let result = original(fsr, width, height, out_width, out_height);
    if !FSR_RENDER_SIZE_OVERRIDE.load(Ordering::Acquire) {
        return result;
    }
    let (w, h) = larp_hle::dlss::render_size(out_width, out_height);
    // SAFETY: the two results the title's function has just written.
    unsafe {
        width.write(w);
        height.write(h);
    }
    h
}

static OWN_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
static OWN_RESOLVE_SIZE: AtomicUsize = AtomicUsize::new(0);

#[path = "constant_heap.rs"]
pub mod constant_heap;

/// Title upscaler tile grid (matches `larp_gpu::dlss::GRID`).
const OWN_SIZE_GRID: i32 = 16;

/// Rounds one side of the title's own upscaler render size up to the 16-pixel
/// grid without exceeding `output` or shrinking below `asked` (`W14A-15`,
/// `37-legend 117c06e`; fixes GI Ultra right-edge water mask dots at 1440p).
pub(crate) fn own_side_on_grid(asked: i32, output: i32) -> i32 {
    if output <= 0 || asked <= 0 {
        return asked;
    }
    let up = asked.saturating_add(OWN_SIZE_GRID - 1) / OWN_SIZE_GRID * OWN_SIZE_GRID;
    up.min(output).max(asked)
}

fn own_size_on_grid(
    original: &AtomicUsize,
    own: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> usize {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> usize;
    // SAFETY: stored by `detour` before title threads run.
    let original: Original = unsafe { std::mem::transmute(original.load(Ordering::Acquire)) };
    let res = original(own, width, height, out_width, out_height);
    // SAFETY: both output pointers were just written by `original`.
    unsafe {
        if !width.is_null() {
            width.write(own_side_on_grid(width.read(), out_width));
        }
        if !height.is_null() {
            height.write(own_side_on_grid(height.read(), out_height));
        }
    }
    res
}

/// Checks that every target function's entry bytes still match before patching
/// any of them (`02-larpcity #5288`).
fn first_other_code<'a>(base: usize, fns: &[&'a larp_game::hooks::Function]) -> Option<&'a larp_game::hooks::Function> {
    fns.iter().copied().find(|f| {
        // SAFETY: `base` is the mapped title image; `f.rva..+f.entry.len()` lies inside `.text`.
        let live = unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) };
        live != f.entry
    })
}

extern "system" fn own_render_size(
    this: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> usize {
    own_size_on_grid(&OWN_RENDER_SIZE, this, width, height, out_width, out_height)
}

extern "system" fn own_resolve_size(
    this: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> usize {
    own_size_on_grid(&OWN_RESOLVE_SIZE, this, width, height, out_width, out_height)
}

/// Detours the title's own upscaler render/max size functions to keep its
/// native 2/3 result (never forcing 1/1 — avoids `#6755`) rounded up to the
/// 16-pixel grid (`W14A-15`, `37-legend 117c06e`; baked ON, `LARP_OWN_SIZE_GRID` retired in `NS3-4.4`).
pub fn own_sizes_on_grid(base: usize, mode: &larp_game::hooks::UpscalerMode) -> bool {
    if let Some(bad) = first_other_code(base, &[&mode.own_resolve_size, &mode.own_render_size]) {
        tracing::warn!(
            rva = format_args!("{:#x}", bad.rva),
            "upscaler: own render/max size bytes differ; 16-px grid rounding skipped"
        );
        return false;
    }
    // Install max/resolve size first so render size can never exceed targets.
    // SAFETY: both prologues verified before patching; no title thread runs yet.
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + mode.own_resolve_size.rva,
            mode.own_resolve_size.entry,
            mode.own_resolve_size.rip_relative,
            own_resolve_size as *const () as usize,
            &OWN_RESOLVE_SIZE,
        )
    } {
        tracing::warn!(error = %e, "upscaler: own max/resolve size hook failed; grid rounding skipped");
        return false;
    }
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + mode.own_render_size.rva,
            mode.own_render_size.entry,
            mode.own_render_size.rip_relative,
            own_render_size as *const () as usize,
            &OWN_RENDER_SIZE,
        )
    } {
        tracing::warn!(error = %e, "upscaler: own render size hook failed");
        return false;
    }
    tracing::info!(
        "hook: own upscaler sizes rounded to 16-px grid at title+{:#x}/{:#x}",
        mode.own_render_size.rva,
        mode.own_resolve_size.rva
    );
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpscalerHook {
    RenderSize,
    Pick,
}

fn place_upscaler_mode<E>(
    base: usize,
    mode: &larp_game::hooks::UpscalerMode,
    render_size_hook: usize,
    pick_hook: usize,
    render_size_original: &AtomicUsize,
    pick_original: &AtomicUsize,
    override_on: &AtomicBool,
    mut place: impl FnMut(usize, &larp_game::hooks::Function, usize, &AtomicUsize) -> Result<(), E>,
) -> Result<(), (UpscalerHook, E)> {
    override_on.store(false, Ordering::Release);
    if let Err(e) = place(base, &mode.render_size, render_size_hook, render_size_original) {
        return Err((UpscalerHook::RenderSize, e));
    }
    if let Err(e) = place(base, &mode.pick, pick_hook, pick_original) {
        return Err((UpscalerHook::Pick, e));
    }
    override_on.store(true, Ordering::Release);
    Ok(())
}

/// Detours the title's upscaler pick in the image at `base` so that the
/// FidelityFX path is taken (`LARP_UPSCALER`), and that path's render size;
/// false if not placed, which leaves the pick as it was. Call before the
/// title runs.
pub fn upscaler_mode(base: usize, mode: &larp_game::hooks::UpscalerMode) -> bool {
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    // W8A-2 (#6755): never force 1/1 render scale here; `own_sizes_on_grid`
    // (called from `run::dlss`) only rounds the title's own 2/3 result to 16 px.
    let placed = place_upscaler_mode(
        base,
        mode,
        fsr_render_size as *const () as usize,
        upscaler_mode_picked as *const () as usize,
        &FSR_RENDER_SIZE,
        &PICK_MODE,
        &FSR_RENDER_SIZE_OVERRIDE,
        |img_base, f, hook, orig| {
            // SAFETY: verified image table mapped at `img_base`, before title threads run.
            unsafe { larp_loader::detour(img_base + f.rva, f.entry, f.rip_relative, hook, orig) }
        },
    );
    match placed {
        Ok(()) => {
            tracing::debug!(
                "hook: frame_upscaler_fsr_render_size at title+{:#x} (LARP_UPSCALER): the settings' part of the output size",
                mode.render_size.rva
            );
            tracing::debug!(
                "hook: frame_upscaler_pick_mode at title+{:#x} (LARP_UPSCALER): the FidelityFX path, answered by DLSS or FSR",
                mode.pick.rva
            );
            // The frame reset last: a change of the settings while the
            // title runs needs it, the start does not.
            let f = &mode.reset_sizes;
            let entry = reset_sizes as *const () as usize;
            // SAFETY: as above.
            match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &RESET_SIZES) } {
                Ok(()) => {
                    larp_hle::dlss::reset_hooked(base + mode.reset_request);
                    tracing::debug!(
                        "hook: frame_reset_cb_output_render_size at title+{:#x} (LARP_UPSCALER): the settings' \
                         upscaler and render size taken at the title's frame reset",
                        f.rva
                    );
                }
                Err(e) => tracing::warn!(
                    "upscaler: frame_reset_cb_output_render_size at title+{:#x} not placed: {e}; a change of upscaler \
                     or its render size waits for the next start",
                    f.rva
                ),
            }
            true
        }
        Err((which, e)) => {
            let (name, rva) = match which {
                UpscalerHook::RenderSize => ("frame_upscaler_fsr_render_size", mode.render_size.rva),
                UpscalerHook::Pick => ("frame_upscaler_pick_mode", mode.pick.rva),
            };
            println!("dlss           not used: {name} at title+{rva:#x} not placed: {e}");
            larp_hle::dlss::not_used("a hook of the title's upscaler was not placed");
            false
        }
    }
}

/// Detours `frame_upscaler_pick_mode` alone when no external upscaler is
/// active, so Series S (`FFX_FSR4`) falls back cleanly to native TAAU (6).
pub fn upscaler_fallback(base: usize, mode: &larp_game::hooks::UpscalerMode) {
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    // V4-A7 / W8A-2 (#6755): match `upscaler()` above — do not install
    // `hook_own_upscaler_sizes` when `LARP_UPSCALER=off` or `--safe-strict`
    // (crashes 4/4 on startup).
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => tracing::debug!(
            "hook: frame_upscaler_pick_mode at title+{:#x} (Series S TAAU fallback)",
            f.rva
        ),
        Err(e) => tracing::warn!(
            "upscaler: frame_upscaler_pick_mode at title+{:#x} not placed: {e}",
            f.rva
        ),
    }
}

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`larp_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
extern "system" fn bvh_alloc(size: u64) -> u64 {
    larp_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`larp_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
extern "system" fn bvh_freed(memory: u64) -> u64 {
    if !larp_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` in the image at `base`, both or
/// neither (both entries compared first), and gives `larp_gpu::bvh` the structure arena's
/// global and the allocation-failure counts. True when both are in place: only then may the
/// builder's imports be hooked (`run.rs` `bvh_builder`), so that the title's structure memory
/// is the layer's buffers exactly when the layer builds the title's structures. Until the
/// imports are hooked the detours run the functions as they were. Call before the title runs.
pub fn bvh_memory(blake3_hex: &str, base: usize) -> bool {
    let hooks = gtavi_game_hooks(blake3_hex);
    let (Some(alloc), Some(free), Some(arena)) =
        (hooks.and_then(|h| h.bvh_alloc), hooks.and_then(|h| h.bvh_free), hooks.and_then(|h| h.bvh_arena))
    else {
        tracing::warn!("hook: none for this build (xmem_alloc_wc_256_or_break, xmem_free_bvh, g_mem_bvh_arena_q)");
        return false;
    };
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = [("xmem_alloc_wc_256_or_break", alloc), ("xmem_free_bvh", free)]
        .into_iter()
        .find(|(_, f)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f)) = differs {
        tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva);
        return false;
    }
    larp_hle::bvh::arena_at(base + arena, hooks.and_then(|h| h.bvh_alloc_fail).map(|rva| base + rva));
    let placed = [
        ("xmem_alloc_wc_256_or_break", alloc, bvh_alloc as *const () as usize, &BVH_ALLOC),
        ("xmem_free_bvh", free, bvh_freed as *const () as usize, &BVH_FREE),
    ];
    for (name, f, hook, original) in placed {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry
        // compared above, and no title code runs yet. A detour placed before the other fails
        // runs the function as it was until the imports are hooked, which they then are not.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (host ray tracing)", f.rva),
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                return false;
            }
        }
    }
    true
}

/// `desc_view_pool_free` as it was.
static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `desc_view_pool_free(slot)`: the layer is told that the
/// slot is no texture's any more; the slot's record is made to read as no
/// view and the slot is held back from the title's pool until no list in
/// flight can name it, when the function as it was pushes it
/// (`larp_gpu::slotfree`); then the layer is told that the slot holds no
/// view (`larp_gpu::descriptor`). The function's `rax` was its
/// compare-and-exchange's leftover, which no caller reads:
/// `desc_view_free_slot` and `gbuf_release_parts` return nothing, and
/// `desc_view_free_slot_nocheck` leaves `rax` as it came when the view has
/// no slot.
extern "system" fn view_pool_freed(slot: u64) -> u64 {
    larp_hle::view_slot_freeing(slot);
    larp_hle::slotfree::defer(slot);
    larp_hle::view_slot_freed(slot);
    0
}

/// Detours `desc_view_pool_free` in the image at `base`, if it is a build
/// we have it for: a view slot the title frees is told to the layer, which
/// no device call does. Call before the title runs.
pub fn view_pool_free(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a freed view slot is found by the sweep of the buffer views picked by index";
    let Some(f) = gtavi_game_hooks(blake3_hex).and_then(|h| h.view_pool_free) else {
        tracing::warn!("hook: none for this build (desc_view_pool_free): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, view_pool_freed as *const () as usize, &VIEW_POOL_FREE) } {
        Ok(()) => {
            larp_hle::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
            tracing::debug!("hook: desc_view_pool_free at title+{:#x} (freed view slots, held back from the pool)", f.rva);
        }
        Err(e) => tracing::warn!("hook: desc_view_pool_free at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// In place of `tex_stream_band_from_thresholds(d2, thresholds, n, scale)`:
/// the title's band rule (`larp_game::hooks` `Hooks::stream_band`), lowered
/// by the levels `larp_hle::cardmem::band_drop` asks for using the `4^below`
/// squared-distance rule (`46-ravana 1c8f71ee`) clamped to at least
/// `near.saturating_sub(below)`.
///
/// Because thresholds stand four times apart (two times in distance), scaling
/// the squared distance by `4^below` moves every texture `below` bands coarser
/// except the nearest ones within half the finest band's distance (for `below`
/// = 1; a quarter for `below` = 2), which keep their finest level. The title
/// drops the levels through its own jobs and sets its own views; a texture
/// whose class has fewer levels is capped by the title after this, as before.
#[inline]
fn stream_band_rule(at: f32, thresholds: &[f32]) -> u32 {
    let first = thresholds
        .iter()
        .position(|&threshold| threshold > at)
        .unwrap_or(thresholds.len());
    3u32.saturating_sub(u32::try_from(first).unwrap_or(u32::MAX))
}

#[inline]
fn stream_band_for_with_near(d2: f32, thresholds: &[f32], scale: f32, near: u32, below: u32) -> u32 {
    if below == 0 {
        return near;
    }
    let factor = 4.0f32.powi(i32::try_from(below).unwrap_or(i32::MAX));
    stream_band_rule(d2 * scale * factor, thresholds).max(near.saturating_sub(below))
}

#[cfg(test)]
#[inline]
fn stream_band_for(d2: f32, thresholds: &[f32], scale: f32, below: u32) -> u32 {
    stream_band_for_with_near(d2, thresholds, scale, stream_band_rule(d2 * scale, thresholds), below)
}

extern "system" fn stream_band(d2: f32, thresholds: *const f32, n: u32, scale: f32) -> u32 {
    // With none the title reads nothing (the pointer need not be one).
    let thresholds = if n == 0 {
        &[]
    } else {
        // SAFETY: the title's `n` thresholds, as the function it replaces
        // reads them.
        unsafe { std::slice::from_raw_parts(thresholds, n as usize) }
    };
    let near = stream_band_rule(d2 * scale, thresholds);
    let below = larp_hle::cardmem::band_drop(near);
    stream_band_for_with_near(d2, thresholds, scale, near, below)
}

/// Replaces the title's band choice of streamed textures in the image at
/// `base` ([`stream_band`]), if it is a build we have it for: the texture
/// detail of the menu then takes effect. Call before the title runs.
pub fn stream_band_choice(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the texture detail option does nothing";
    let Some(f) = gtavi_game_hooks(blake3_hex).and_then(|h| h.stream_band) else {
        tracing::warn!("hook: none for this build (tex_stream_band_from_thresholds): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry compared by
    // the call; the replacement has the function's signature and no title code runs yet.
    match unsafe { larp_loader::replace(base + f.rva, f.entry, stream_band as *const () as usize) } {
        Ok(()) => {
            larp_hle::cardmem::texture_drop_placed();
            tracing::debug!("hook: tex_stream_band_from_thresholds at title+{:#x} replaced (texture detail)", f.rva);
        }
        Err(e) => tracing::warn!("hook: tex_stream_band_from_thresholds at title+{:#x} not replaced: {e}; {WITHOUT}", f.rva),
    }
}

/// Dedicated VRAM threshold (strictly `> 10 GiB`) above which
/// `tex_stream_band_motion_demote_q` is skipped to keep full streamed texture
/// detail while driving fast (`<= 8-10 GiB` GPUs keep stock motion demotion
/// to protect `HighwayGlide` VRAM headroom; `42-yotikz` `743854c3`,
/// `GPL-3.0-or-later`).
const MOTION_DEMOTE_SKIP_MIN_VRAM_EXCLUSIVE: u64 = 10 * 1024 * 1024 * 1024;
const MOTION_SPEED_OFFSET: usize = 0x10;
const MOTION_DRIVING_OFFSET: usize = 0x1D;
const MOTION_LEAST_OFFSET: usize = 0x30;

static MOTION_STATE_ADDR: AtomicUsize = AtomicUsize::new(0);
static MOTION_DEMOTE_INSTALLED: AtomicBool = AtomicBool::new(false);
static MOTION_DEMOTE_SKIPPED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_skip_motion_demote(vram_bytes: Option<u64>) -> bool {
    vram_bytes.is_some_and(|b| b > MOTION_DEMOTE_SKIP_MIN_VRAM_EXCLUSIVE)
}

#[inline]
fn should_count_motion_demote_skip(new: u8, old: u8, driving: u8, speed: f32, least: f32) -> bool {
    new > old
        && driving == 1
        && matches!(
            speed.partial_cmp(&least),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        )
}

extern "system" fn tex_stream_band_motion_demote_skip(
    new: u8,
    old: u8,
    _entity: *const u8,
) -> u32 {
    if new > old {
        let motion = MOTION_STATE_ADDR.load(Ordering::Relaxed);
        if motion != 0 {
            // SAFETY: title's global streaming motion state (`MipCounts::motion`),
            // mapped for the process lifetime and read without a lock by the title itself.
            let (speed, driving, least) = unsafe {
                (
                    ((motion + MOTION_SPEED_OFFSET) as *const f32).read_volatile(),
                    ((motion + MOTION_DRIVING_OFFSET) as *const u8).read_volatile(),
                    ((motion + MOTION_LEAST_OFFSET) as *const f32).read_volatile(),
                )
            };
            if should_count_motion_demote_skip(new, old, driving, speed, least) {
                let skipped = MOTION_DEMOTE_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
                if skipped == 1 || skipped.is_multiple_of(50_000) {
                    tracing::info!(
                        motion_demote_skipped = skipped,
                        "tex_stream_band_motion_demote_q: skipped motion demotion (>10 GiB VRAM)"
                    );
                }
            }
        }
    }
    u32::from(new)
}

/// Replaces `tex_stream_band_motion_demote_q(new, old, entity)` on GPUs with
/// strictly `> 10 GiB` dedicated VRAM (`42-yotikz` `743854c3`, `GPL-3.0-or-later`).
/// GPUs with `<= 10 GiB` (or unknown VRAM) keep stock motion demotion to protect
/// `HighwayGlide` VRAM headroom. Call before the title runs.
pub fn motion_demote_choice(blake3_hex: &str, base: usize, vram_bytes: Option<u64>) {
    const WITHOUT: &str = "stock fast-driving texture motion demotion kept";
    if !should_skip_motion_demote(vram_bytes) {
        tracing::info!(
            vram_mib = vram_bytes.map_or(0, |b| b >> 20),
            "hook: tex_stream_band_motion_demote_q not replaced (<=10 GiB VRAM); {WITHOUT}"
        );
        return;
    }
    let Some(h) = gtavi_game_hooks(blake3_hex) else {
        tracing::warn!("hook: none for this build (tex_stream_band_motion_demote_q): {WITHOUT}");
        return;
    };
    let Some(f) = h.motion_demote else {
        tracing::warn!("hook: none for this build (tex_stream_band_motion_demote_q): {WITHOUT}");
        return;
    };
    let motion_addr = h.mip_counts.as_ref().map_or(0, |m| base + m.motion);
    MOTION_STATE_ADDR.store(motion_addr, Ordering::Release);
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry compared by
    // the call; the replacement has the function's signature and no title code runs yet.
    match unsafe {
        larp_loader::replace(
            base + f.rva,
            f.entry,
            tex_stream_band_motion_demote_skip as *const () as usize,
        )
    } {
        Ok(()) => {
            MOTION_DEMOTE_INSTALLED.store(true, Ordering::Release);
            tracing::info!(
                vram_mib = vram_bytes.map_or(0, |b| b >> 20),
                rva = format_args!("{:#x}", f.rva),
                "hook: tex_stream_band_motion_demote_q replaced (skip motion demotion, >10 GiB VRAM)"
            );
        }
        Err(e) => {
            MOTION_STATE_ADDR.store(0, Ordering::Release);
            tracing::warn!(
                "hook: tex_stream_band_motion_demote_q at title+{:#x} not replaced: {e}; {WITHOUT}",
                f.rva
            );
        }
    }
}

/// Logs the Stage-0 `motion_demote_skipped` count at shutdown when installed.
pub fn log_motion_demote_shutdown_stats() {
    if MOTION_DEMOTE_INSTALLED.load(Ordering::Relaxed) {
        tracing::info!(
            motion_demote_skipped = MOTION_DEMOTE_SKIPPED.load(Ordering::Relaxed),
            "tex_stream_band_motion_demote_q shutdown summary"
        );
    }
}

#[cfg(test)]
mod stream_band_tests {
    use super::stream_band_for;

    #[test]
    fn the_nearest_keep_their_finest_level() {
        let fours = [1.0, 4.0, 16.0];
        assert_eq!(stream_band_for(0.2, &fours, 1.0, 0), 3);
        assert_eq!(stream_band_for(2.0, &fours, 1.0, 0), 2);
        assert_eq!(stream_band_for(8.0, &fours, 1.0, 0), 1);
        assert_eq!(stream_band_for(20.0, &fours, 1.0, 0), 0);
        assert_eq!(stream_band_for(0.2, &fours, 1.0, 1), 3);
        assert_eq!(stream_band_for(0.3, &fours, 1.0, 1), 2);
        assert_eq!(stream_band_for(2.0, &fours, 1.0, 1), 1);
        assert_eq!(stream_band_for(8.0, &fours, 1.0, 1), 0);
        assert_eq!(stream_band_for(0.05, &fours, 1.0, 2), 3);
        assert_eq!(stream_band_for(0.1, &fours, 1.0, 2), 2);
        assert_eq!(stream_band_for(0.5, &fours, 1.0, 2), 1);
        assert_eq!(stream_band_for(0.25, &fours, 2.0, 1), 2);
        assert_eq!(stream_band_for(10.0, &[], 1.0, 0), 3);
        assert_eq!(stream_band_for(10.0, &[], 1.0, 1), 3);

        let uneven = [1.0, 1.5, 16.0];
        assert_eq!(stream_band_for(0.3, &uneven, 1.0, 1), 2);
        assert_eq!(stream_band_for(0.9, &uneven, 1.0, 1), 2);
    }

    #[test]
    fn nan_and_monotonic_bounds() {
        let fours = [1.0, 4.0, 16.0];
        let uneven = [1.0, 1.5, 16.0];
        assert_eq!(stream_band_for(f32::NAN, &fours, 1.0, 0), 0);
        assert_eq!(stream_band_for(f32::NAN, &fours, 1.0, 1), 0);
        assert_eq!(stream_band_for(f32::NAN, &fours, 1.0, 2), 0);
        assert_eq!(stream_band_for(0.5, &[1.0, f32::NAN, 16.0], 1.0, 1), 2);

        for step in 0_u16..400 {
            let d2 = f32::from(step) * 0.07;
            for below in 0..3 {
                for thresholds in [&fours[..], &uneven[..]] {
                    let plain = stream_band_for(d2, thresholds, 1.0, 0);
                    let banded = stream_band_for(d2, thresholds, 1.0, below);
                    assert!(banded >= plain.saturating_sub(below) && banded <= plain);
                }
            }
        }
    }

    #[test]
    fn motion_demote_vram_gate_and_skip_counter() {
        use super::{
            MOTION_DEMOTE_SKIP_MIN_VRAM_EXCLUSIVE, should_count_motion_demote_skip,
            should_skip_motion_demote,
        };
        assert_eq!(MOTION_DEMOTE_SKIP_MIN_VRAM_EXCLUSIVE, 10 << 30);
        assert!(!should_skip_motion_demote(None));
        assert!(!should_skip_motion_demote(Some(8 << 30)));
        assert!(!should_skip_motion_demote(Some(10 << 30)));
        assert!(should_skip_motion_demote(Some((10 << 30) + 1)));
        assert!(should_skip_motion_demote(Some(12 << 30)));
        assert!(should_skip_motion_demote(Some(16 << 30)));

        assert!(!should_count_motion_demote_skip(2, 2, 1, 35.0, 28.0));
        assert!(!should_count_motion_demote_skip(1, 2, 1, 35.0, 28.0));
        assert!(!should_count_motion_demote_skip(3, 1, 0, 35.0, 28.0));
        assert!(!should_count_motion_demote_skip(3, 1, 1, 27.9, 28.0));
        assert!(!should_count_motion_demote_skip(3, 1, 1, f32::NAN, 28.0));
        assert!(should_count_motion_demote_skip(3, 1, 1, 28.0, 28.0));
        assert!(should_count_motion_demote_skip(3, 0, 1, 45.0, 28.0));
    }
}

/// `frame_settings_mgr_apply` and `frame_settings_mgr_update` as they were.
static SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static SETTINGS_UPDATE: AtomicUsize = AtomicUsize::new(0);
/// `frame_settings_mgr_needs_update` as it was.
static SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);
static LOD_INIT: AtomicUsize = AtomicUsize::new(0);
static WORLD_LOD: AtomicUsize = AtomicUsize::new(0);

// Let the initializer finish its vector stores. Only the first lane is
// owned by the object distance setting. The caller ignores the return.
extern "system" fn lod_init() {
    // SAFETY: the checked initializer takes no arguments.
    let original: extern "system" fn() = unsafe { std::mem::transmute(LOD_INIT.load(Ordering::Acquire)) };
    original();
    // SAFETY: the build table names the aligned float just initialized
    // on this thread, before control returns to the world startup code.
    unsafe { larp_hle::settings::lod_initialized(WORLD_LOD.load(Ordering::Acquire) as *mut f32) };
}

/// In place of `frame_settings_mgr_apply(manager, settings, flag)`: the
/// layer's settings go into the block (`larp_hle::settings`), then the
/// function applies it. Every reader of the settings reads them from the
/// block this makes current.
extern "system" fn settings_applied(manager: usize, settings: usize, flag: u32) -> u64 {
    // SAFETY: the title's settings block, 0x6F8 bytes, which it is about to
    // read whole on this thread.
    unsafe { larp_hle::settings::applying(settings as *mut u8) };
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(SETTINGS_APPLY.load(Ordering::Acquire)) };
    original(manager, settings, flag)
}

/// In place of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted (`larp_hle::settings`). The function takes its one
/// argument in rcx and returns in al.
#[cfg(feature = "diagnostics")]
extern "system" fn settings_updated(manager: usize) -> u64 {
    // SAFETY: the title's settings manager.
    unsafe { larp_hle::settings::updating(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_UPDATE.load(Ordering::Acquire)) };
    original(manager)
}

/// In place of `frame_settings_mgr_needs_update(manager)`, the condition
/// of the update's node: a change of the layer's settings that takes
/// effect in this run goes to the manager's set first
/// (`larp_hle::settings::asking`), then the condition answers with what
/// the set left pending. One argument in rcx; `al` returned.
extern "system" fn settings_asked(manager: usize) -> u64 {
    // SAFETY: the title's settings manager, at the entry of its update's
    // condition.
    unsafe { larp_hle::settings::asking(manager, WORLD_LOD.load(Ordering::Acquire) as *const f32) };
    crate::rr_reflections::frame();
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

/// `pass_rain_collision_render_prepare_q` as it was.
static RAIN_PREPARE: AtomicUsize = AtomicUsize::new(0);

/// In place of `pass_rain_collision_render_prepare_q(phase)`: the function
/// copies the phase's view for its depth draws, then the layer copies the
/// height range that goes with that view (`larp_hle::rainrange`).
extern "system" fn rain_collision_prepared(phase: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(RAIN_PREPARE.load(Ordering::Acquire)) };
    let result = original(phase);
    // SAFETY: the rain collision phase object, whose prepare this is.
    unsafe { larp_hle::rainrange::prepared(phase) };
    result
}

/// In place of `pass_rain_collision_phase_get()` at the height map build's
/// two calls: the load after each reads the copy's top or bottom.
extern "system" fn rain_height_range_read() -> usize {
    larp_hle::rainrange::read()
}

/// Detours the rain collision phase's prepare and retargets the height
/// map build's two reads of the phase's height range in the image at
/// `base`, if it is a build we have them for: the build then turns a
/// frame's depth into heights with the range that depth was drawn with,
/// GI Ultra's row of the title's ray-tracing quality table (build 1.0.2.1:
/// four rows of 0x100 bytes from title+0x6B4D760, Ultra the last) holds
/// five ranges of four floats at +0x60..+0xB0, each `[1, 1, 1, 1]` as shipped.
/// Reflections divide by `end - start = 0`, producing NaNs at Ultra (`13-larp-rt`
/// `bb6e5732`, credit `sov87/larp-rt-ultra`). Patch each range to `[1, 2, 1, 1]`.
const ULTRA_RANGES: usize = larp_title_gtavi::hooks::ULTRA_REFL_RANGES.rva;
const ULTRA_RANGE_FLOATS: usize = larp_title_gtavi::hooks::ULTRA_REFL_RANGES.float_count;

fn ultra_range_bytes() -> ([u8; ULTRA_RANGE_FLOATS * 4], [u8; ULTRA_RANGE_FLOATS * 4]) {
    let (mut old, mut new) = ([0u8; ULTRA_RANGE_FLOATS * 4], [0u8; ULTRA_RANGE_FLOATS * 4]);
    for (i, (o, n)) in old.chunks_exact_mut(4).zip(new.chunks_exact_mut(4)).enumerate() {
        let end: f32 = if i % 4 == 1 { 2.0 } else { 1.0 };
        o.copy_from_slice(&1.0f32.to_le_bytes());
        n.copy_from_slice(&end.to_le_bytes());
    }
    (old, new)
}

pub fn ultra_reflection_ranges(blake3_hex: &str, base: usize) {
    if gtavi_hook_profile(blake3_hex).is_none() {
        tracing::debug!("hook: none for this build (GI Ultra reflection ranges)");
        return;
    }
    let (old, new) = ultra_range_bytes();
    // SAFETY: exact retail build image mapped at `base`; bytes verified against `old`
    // before writing; no title code runs yet.
    match unsafe { larp_loader::patch(base + ULTRA_RANGES, &old, &new) } {
        Ok(()) => tracing::info!(
            "hook: GI Ultra's five reflection ranges at title+{:#x} made [1, 2, 1, 1] from [1, 1, 1, 1]",
            ULTRA_RANGES
        ),
        Err(e) => tracing::warn!(
            "hook: GI Ultra's reflection ranges at title+{:#x} not patched: {e}",
            ULTRA_RANGES
        ),
    }
}

#[cfg(test)]
mod ultra_range_tests {
    #[test]
    fn each_range_keeps_its_start_and_ends_past_it() {
        let (old, new) = super::ultra_range_bytes();
        let floats = |b: &[u8]| {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        };
        assert_eq!(floats(&old), vec![1.0f32; 20]);
        let new = floats(&new);
        assert_eq!(new.len(), 20);
        for range in new.chunks_exact(4) {
            assert_eq!(range, &[1.0f32, 2.0, 1.0, 1.0][..]);
        }
        assert_eq!(
            super::ULTRA_RANGES,
            larp_loader::larp_titledb::w22_b2::REFL_ULTRA_ROW_RVA + 0x60
        );
    }
}

/// Keeps the reflections' two tile-list slots separated after Ultra GI exits
/// (`W16A-3`, `01-vodka` `f00685b`, retail 1.0.2.1).
const REFLECTION_TILE_KINDS: usize = 3;
const REFLECTION_SETUP_RVA: usize = 0x1EE_A9E0;
const REFLECTION_SETUP_ENTRY: &[u8] = &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const REFLECTION_TILE_SLOTS: [(usize, usize); 2] = [
    (0x876_E680, 0x876_E640),
    (0x876_E6A0, 0x876_E660),
];
type TileSlots = [AtomicUsize; REFLECTION_TILE_KINDS];
static REFLECTION_SETUP: AtomicUsize = AtomicUsize::new(0);
static REFLECTION_SETUP_DETOURED: AtomicBool = AtomicBool::new(false);
static REFLECTION_TILES: std::sync::OnceLock<[(usize, usize); 2]> = std::sync::OnceLock::new();
static OWN_TILES: [TileSlots; 2] =
    [const { [const { AtomicUsize::new(0) }; REFLECTION_TILE_KINDS] }; 2];

fn with_own_tiles(lists: &[(&TileSlots, &TileSlots, &TileSlots)], setup: impl FnOnce()) -> usize {
    let each = || {
        lists
            .iter()
            .flat_map(|&(first, second, own)| first.iter().zip(second).zip(own))
    };
    let shares = |a: &AtomicUsize, b: &AtomicUsize| {
        let object = b.load(Ordering::Relaxed);
        object != 0 && object == a.load(Ordering::Relaxed)
    };
    let mut shared = 0;
    for ((a, b), own) in each() {
        if shares(a, b) {
            b.store(own.swap(0, Ordering::Relaxed), Ordering::Relaxed);
            shared += 1;
        }
    }
    let before: Vec<usize> = each().map(|((_, b), _)| b.load(Ordering::Relaxed)).collect();
    setup();
    for (((a, b), own), before) in each().zip(before) {
        if before != 0 && shares(a, b) {
            own.store(before, Ordering::Relaxed);
        }
    }
    shared
}

pub fn reflection_setup_detoured() -> bool {
    REFLECTION_SETUP_DETOURED.load(Ordering::Acquire)
}

/// Separates aliased reflection tile-list slots before retail `SR_Destroy` (`0x358_D170`),
/// restoring saved `OWN_TILES` handles (clearing each restored slot to `0` so a freed handle
/// can never be restored twice). Returns `(separated, own_restored)`.
pub fn separate_reflection_tiles_for_destroy() -> (usize, usize) {
    let Some(slots) = REFLECTION_TILES.get() else {
        return (0, 0);
    };
    let at = |address: usize| unsafe { &*(address as *const TileSlots) };
    let mut separated = 0usize;
    let mut restored = 0usize;
    for i in 0..2 {
        let first = at(slots[i].0);
        let second = at(slots[i].1);
        let own = &OWN_TILES[i];
        for ((a, b), saved) in first.iter().zip(second).zip(own) {
            let obj = b.load(Ordering::Relaxed);
            if obj != 0 && obj == a.load(Ordering::Relaxed) {
                let own_handle = saved.swap(0, Ordering::Relaxed);
                b.store(own_handle, Ordering::Relaxed);
                separated += 1;
                if own_handle != 0 {
                    restored += 1;
                }
            }
        }
    }
    (separated, restored)
}

/// `W22A-19(d)` (`02-larpcity #1366`): keeps the RT reflection upscale byte in step
/// with the live GI tier across both `reflection_setup` (off-thread reset) and
/// `frame_token_posting` (render thread), serialized by `REFL_SIZE_SYNC`.
static REFL_SIZE_BASE: AtomicUsize = AtomicUsize::new(0);
static REFL_SIZE_SYNC: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn desired_reflection_upscale(tier: i32, full_reflections: bool) -> u8 {
    if full_reflections {
        0 // `reflection_resolution=full` zeroed shifts for Low/Medium/High/Ultra alike.
    } else {
        u8::from(tier < 2) // Half-res on Low/Medium (0,1) => upscale 1; High/Ultra (>=2) => 0.
    }
}

#[cfg(test)]
mod reflection_upscale_tests {
    use super::desired_reflection_upscale;

    #[test]
    fn full_reflections_clears_upscale_across_all_gi_tiers() {
        for tier in [0, 1, 2, 3] {
            assert_eq!(desired_reflection_upscale(tier, true), 0);
        }
        assert_eq!(desired_reflection_upscale(0, false), 1);
        assert_eq!(desired_reflection_upscale(1, false), 1);
        assert_eq!(desired_reflection_upscale(2, false), 0);
        assert_eq!(desired_reflection_upscale(3, false), 0);
    }
}

fn sync_reflection_upscale(force: bool) {
    use larp_loader::larp_titledb::w22_b2::{REFL_GI_TIER_RVA, REFL_SR_UPSCALE_RVA};
    let base = REFL_SIZE_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    let full = larp_hle::settings::full_reflections() || larp_hle::rrraw::running();
    // SAFETY: verified retail 1.0.2.1 `.data` RVAs stored after bounds check in `reflection_tiles`.
    let (tier, cur) = unsafe {
        (
            ((base + REFL_GI_TIER_RVA) as *const i32).read_volatile(),
            ((base + REFL_SR_UPSCALE_RVA) as *const u8).read_volatile(),
        )
    };
    let want = desired_reflection_upscale(tier, full);
    if !force && cur == want {
        return;
    }
    let _guard = REFL_SIZE_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    // Re-read under lock so stale thread views cannot overwrite newer tiers.
    unsafe {
        let tier2 = ((base + REFL_GI_TIER_RVA) as *const i32).read_volatile();
        let full2 = larp_hle::settings::full_reflections() || larp_hle::rrraw::running();
        let want2 = desired_reflection_upscale(tier2, full2);
        ((base + REFL_SR_UPSCALE_RVA) as *mut u8).write_volatile(want2);
    }
}

fn sync_reflection_upscale_if_needed() {
    sync_reflection_upscale(false);
}

extern "system" fn reflection_setup(reset: *const c_void) {
    // SAFETY: relocated original reflection setup callback with matching signature.
    let original: extern "system" fn(*const c_void) =
        unsafe { std::mem::transmute(REFLECTION_SETUP.load(Ordering::Acquire)) };
    let Some(slots) = REFLECTION_TILES.get() else {
        return original(reset);
    };
    sync_reflection_upscale(true);
    // SAFETY: aligned pointer slots in the verified retail image data segment;
    // nothing draws while the frame-reset setup callback runs.
    let at = |address: usize| unsafe { &*(address as *const TileSlots) };
    let lists = [0, 1].map(|i| (at(slots[i].0), at(slots[i].1), &OWN_TILES[i]));
    larp_hle::rt_clarity::before_sr_reset();
    let shared = with_own_tiles(&lists, || {
        crate::rr_reflections::run_reset_chained(reset as u64, || original(reset));
    });
    larp_hle::rt_clarity::after_sr_reset();
    if shared != 0 {
        tracing::info!("reflections: {shared} shared tile list slots separated");
    }
}

/// Detours retail 1.0.2.1 reflection setup so leaving Ultra GI does not leave
/// both tile lists pointing at the same buffer (`W16A-3`, `01-vodka` `f00685b`).
pub fn reflection_tiles(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "reflections can break into squares after global illumination leaves ultra";
    if gtavi_hook_profile(blake3_hex).is_none() {
        tracing::debug!("hook: none for this build (the reflections' tile lists): {WITHOUT}");
        return;
    }
    let _ = REFLECTION_TILES.set(REFLECTION_TILE_SLOTS.map(|(first, second)| (base + first, base + second)));
    if !std::env::var_os("LARP_RT_HIGH_FULL_REFLECTIONS").is_some_and(|v| v == "0") {
        let size = larp_loader::mapped_image_size(base).unwrap_or(0);
        let ok = [
            larp_loader::larp_titledb::w22_b2::REFL_GI_TIER_RVA + 4,
            larp_loader::larp_titledb::w22_b2::REFL_SR_UPSCALE_RVA + 1,
            larp_loader::larp_titledb::w22_b2::REFL_HIGH_ROW_RVA + 0x2c,
            larp_loader::larp_titledb::w22_b2::REFL_ULTRA_ROW_RVA + 0x2c,
        ]
        .into_iter()
        .all(|end| end <= size);
        if ok {
            REFL_SIZE_BASE.store(base, Ordering::Release);
            tracing::info!("hook: reflection_size #1366 upscale sync armed on reset + frame begin");
        }
    }
    // SAFETY: verified retail 1.0.2.1 hash mapped at `base`, before any title thread starts.
    match unsafe {
        larp_loader::detour(
            base + REFLECTION_SETUP_RVA,
            REFLECTION_SETUP_ENTRY,
            &[],
            reflection_setup as *const () as usize,
            &REFLECTION_SETUP,
        )
    } {
        Ok(()) => {
            REFLECTION_SETUP_DETOURED.store(true, Ordering::Release);
            tracing::info!(
                site = format_args!("{REFLECTION_SETUP_RVA:#x}"),
                "hook: reflections' setup detoured (tile-list separation after Ultra GI)"
            );
        }
        Err(e) => tracing::warn!(
            "hook: the reflections' setup at title+{REFLECTION_SETUP_RVA:#x} not placed: {e}; {WITHOUT}"
        ),
    }
}

#[cfg(test)]
mod reflection_tile_tests {
    use super::*;

    fn title(first: &TileSlots, second: &TileSlots, full: bool, next: &AtomicUsize) {
        for (a, b) in first.iter().zip(second) {
            for slot in [a, b] {
                if slot.load(Ordering::Relaxed) == 0 && !(full && std::ptr::eq(slot, b)) {
                    slot.store(next.fetch_add(0x10, Ordering::Relaxed), Ordering::Relaxed);
                }
            }
            if full {
                b.store(a.load(Ordering::Relaxed), Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn the_second_list_keeps_its_own_objects_over_a_level_that_shares() {
        let slots = || [const { AtomicUsize::new(0) }; REFLECTION_TILE_KINDS];
        let (first, second, own, next) = (slots(), slots(), slots(), AtomicUsize::new(0x100));
        let values = |s: &TileSlots| s.each_ref().map(|v| v.load(Ordering::Relaxed));
        let run = |full| with_own_tiles(&[(&first, &second, &own)], || title(&first, &second, full, &next));
        assert_eq!(run(false), 0);
        let (a, b) = (values(&first), values(&second));
        assert!(a.iter().all(|v| !b.contains(v)));
        for _ in 0..3 {
            assert_eq!(run(true), 0);
            assert_eq!((values(&second), values(&own)), (a, b));
            assert_eq!(run(true), 3);
            assert_eq!((values(&second), values(&own)), (a, b));
            assert_eq!(run(false), 3);
            assert_eq!((values(&first), values(&second), values(&own)), (a, b, [0; 3]));
        }
        assert_eq!(next.load(Ordering::Relaxed), 0x100 + 6 * 0x10);
    }

    #[test]
    fn a_start_at_the_level_that_shares_gets_a_second_list_after_it() {
        let slots = || [const { AtomicUsize::new(0) }; REFLECTION_TILE_KINDS];
        let (first, second, own, next) = (slots(), slots(), slots(), AtomicUsize::new(0x100));
        let run = |full| with_own_tiles(&[(&first, &second, &own)], || title(&first, &second, full, &next));
        assert_eq!(run(true), 0);
        assert_eq!(run(false), 3);
        assert!(first.iter().zip(&second).all(|(a, b)| a.load(Ordering::Relaxed) != b.load(Ordering::Relaxed)));
    }

    #[test]
    fn the_slots_are_four_sets_apart() {
        let mut sets = REFLECTION_TILE_SLOTS.map(|(a, b)| [a, b]).concat();
        sets.sort_unstable();
        assert!(sets.iter().all(|at| at % 8 == 0));
        assert!(sets.windows(2).all(|w| w[1] - w[0] >= REFLECTION_TILE_KINDS * 8));
    }
}

/// Retail 1.0.2.1 crash guards (`P0-Z13`, `08-victory-xmem` `a6138ef`/`bbe47f9`/`a60b8e8`):
/// 1. `global_cbuf_upload` (`0x4E3_10F0`): skip early `table != 0 && buf == 0` uploads before
///    ring buffer pool 1 (`0x77A_E318`/`0x77A_E348`) finishes initializing (prevents boot `int3`).
/// 2. `interior_pool_aabb` (`0x50E_7329`): guard null `+0x188` interior bounds pointer in `fwPool`
///    scan by returning a 16-byte-aligned inverted AABB (`min > max`) so `vcmpleps` skips the slot.
/// 3. `fw_pool_guard` (`0x524_7960`): re-entrant `CRITICAL_SECTION` serializing the 8-worker
///    `fwPool` archetype load phase (`LARP_NO_FWPOOL_GUARD=1` rollback).
const GLOBAL_CBUF_UPLOAD_RVA: usize = 0x4E3_10F0;
const GLOBAL_CBUF_UPLOAD_ENTRY: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70];
const GLOBAL_CBUF_RING1_BASE_RVA: usize = 0x77A_E318;
const GLOBAL_CBUF_RING1_STATE_RVA: usize = 0x77A_E348;

static GLOBAL_CBUF_UPLOAD: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_CBUF_RING1: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_CBUF_RING1_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GLOBAL_CBUF_RING1_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn should_skip_global_cbuf_upload(table: u64, buf: u64, ring1_base: u64, ring1_state: u64) -> bool {
    table != 0 && buf == 0 && (ring1_base == 0 || ring1_state == 0)
}

extern "system" fn global_cbuf_upload_guarded(ctx: u64, table: u64, buf: u64) -> u64 {
    // SAFETY: relocated original `global_cbuf_upload` (`rvadb::apps::GLOBAL_CBUF_UPLOAD_RVA`).
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_CBUF_UPLOAD.load(Ordering::Acquire)) };
    if larp_hle::tequila_retail::FasterStartup::should_skip_hand_over(table as usize, buf as usize) {
        return 0;
    }
    if table == 0 || buf != 0 || GLOBAL_CBUF_RING1_READY.load(Ordering::Acquire) {
        return original(ctx, table, buf);
    }
    let base_addr = GLOBAL_CBUF_RING1[0].load(Ordering::Relaxed);
    let state_addr = GLOBAL_CBUF_RING1[1].load(Ordering::Relaxed);
    // SAFETY: verified retail 1.0.2.1 8-byte-aligned globals in mapped image.
    let ring1_base = unsafe { (base_addr as *const u64).read_volatile() };
    std::sync::atomic::fence(Ordering::Acquire);
    let ring1_state = unsafe { (state_addr as *const u64).read_volatile() };
    if should_skip_global_cbuf_upload(table, buf, ring1_base, ring1_state) {
        let skipped = GLOBAL_CBUF_RING1_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped == 1 || skipped.is_power_of_two() {
            tracing::info!(
                skipped,
                ring1_base = format_args!("{ring1_base:#x}"),
                ring1_state = format_args!("{ring1_state:#x}"),
                "hook: skipped early global constant buffer upload before ring pool 1 init"
            );
        }
        return 0;
    }
    GLOBAL_CBUF_RING1_READY.store(true, Ordering::Release);
    original(ctx, table, buf)
}

pub fn global_cbuf_upload(blake3_hex: &str, base: usize) {
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    GLOBAL_CBUF_RING1[0].store(base + GLOBAL_CBUF_RING1_BASE_RVA, Ordering::Relaxed);
    GLOBAL_CBUF_RING1[1].store(base + GLOBAL_CBUF_RING1_STATE_RVA, Ordering::Relaxed);
    GLOBAL_CBUF_RING1_READY.store(false, Ordering::Relaxed);
    // SAFETY: verified retail build image mapped at `base`; prologue verified before patching.
    match unsafe {
        larp_loader::detour(
            base + GLOBAL_CBUF_UPLOAD_RVA,
            &GLOBAL_CBUF_UPLOAD_ENTRY,
            &[],
            global_cbuf_upload_guarded as *const () as usize,
            &GLOBAL_CBUF_UPLOAD,
        )
    } {
        Ok(()) => tracing::debug!(
            rva = format_args!("{GLOBAL_CBUF_UPLOAD_RVA:#x}"),
            "hook: global_cbuf_upload ring1 init guard placed"
        ),
        Err(e) => tracing::warn!(
            rva = format_args!("{GLOBAL_CBUF_UPLOAD_RVA:#x}"),
            error = %e,
            "hook: global_cbuf_upload guard not placed"
        ),
    }
}

const INTERIOR_AABB_OFFSET: usize = 0x70;
const INTERIOR_CALL_RVA: usize = 0x50E_7329;
const INTERIOR_CALL_BYTES: [u8; 5] = [0xE8, 0xE2, 0x02, 0x00, 0x00];
const INTERIOR_CTX_RVA: usize = 0x50E_7321;
const INTERIOR_CTX_BYTES: [u8; 41] = [
    0x4A, 0x8B, 0x8C, 0x2B, 0x88, 0x01, 0x00, 0x00, 0xE8, 0xE2, 0x02, 0x00, 0x00, 0xC5, 0xF8,
    0x28, 0x08, 0xC5, 0xF8, 0x28, 0x50, 0x10, 0xC5, 0xF0, 0xC2, 0xC2, 0x02, 0xC5, 0xF8, 0x50,
    0xC0, 0xF6, 0xD0, 0xA8, 0x07, 0x0F, 0x85, 0x9C, 0x00, 0x00, 0x00,
];
const INTERIOR_CALLEE_RVA: usize = 0x50E_7610;
const INTERIOR_CALLEE_BYTES: [u8; 5] = [0x48, 0x8D, 0x41, 0x70, 0xC3];

#[repr(C, align(16))]
struct EmptyAabb {
    min: [f32; 4],
    max: [f32; 4],
}

static EMPTY_AABB: EmptyAabb = EmptyAabb {
    min: [1.0, 1.0, 1.0, 0.0],
    max: [-1.0, -1.0, -1.0, 0.0],
};

static INTERIOR_AABB_NULL_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cold]
#[inline(never)]
fn interior_aabb_null_fallback() -> usize {
    let skipped = INTERIOR_AABB_NULL_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped == 1 || skipped.is_power_of_two() {
        tracing::info!(
            skipped,
            "hook: skipped null interior bounds pointer during pool scan (title+0x50e7329)"
        );
    }
    (&raw const EMPTY_AABB) as usize
}

extern "system" fn interior_aabb_guarded(obj: usize) -> usize {
    if obj != 0 {
        return obj + INTERIOR_AABB_OFFSET;
    }
    interior_aabb_null_fallback()
}

pub fn interior_pool_aabb(blake3_hex: &str, base: usize, image_size: usize) {
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    if INTERIOR_CTX_RVA + INTERIOR_CTX_BYTES.len() > image_size
        || INTERIOR_CALLEE_RVA + INTERIOR_CALLEE_BYTES.len() > image_size
    {
        return;
    }
    // SAFETY: bounds verified above on mapped retail image.
    let ctx_ok = unsafe {
        std::slice::from_raw_parts((base + INTERIOR_CTX_RVA) as *const u8, INTERIOR_CTX_BYTES.len())
            == INTERIOR_CTX_BYTES
    };
    let callee_ok = unsafe {
        std::slice::from_raw_parts((base + INTERIOR_CALLEE_RVA) as *const u8, INTERIOR_CALLEE_BYTES.len())
            == INTERIOR_CALLEE_BYTES
    };
    if !ctx_ok || !callee_ok {
        tracing::warn!("hook: interior pool AABB context/callee mismatch; skipped");
        return;
    }
    // SAFETY: verified direct call site on retail 1.0.2.1 before title threads run.
    match unsafe {
        larp_loader::call_site(
            base + INTERIOR_CALL_RVA,
            &INTERIOR_CALL_BYTES,
            interior_aabb_guarded as *const () as usize,
        )
    } {
        Ok(()) => tracing::info!(
            site = format_args!("{INTERIOR_CALL_RVA:#x}"),
            "hook: interior pool null-bounds AABB guard placed"
        ),
        Err(e) => tracing::warn!(
            site = format_args!("{INTERIOR_CALL_RVA:#x}"),
            error = %e,
            "hook: interior pool null-bounds AABB guard not placed"
        ),
    }
}

pub fn fw_pool_guard(blake3_hex: &str, base: usize, image_size: usize) {
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    use larp_loader::fwpool::{FWPOOL_PROLOGUE, FWPOOL_RVA, InstallResult, NO_FWPOOL_GUARD_ENV};
    // SAFETY: verified retail build hash, mapped image of `image_size` bytes, no title threads yet.
    match unsafe { larp_loader::fwpool::install(base, image_size, FWPOOL_RVA, &FWPOOL_PROLOGUE, &[]) } {
        InstallResult::DisabledByEnv => tracing::info!(
            "hook: fwPool race guard at title+{FWPOOL_RVA:#x} disabled by {NO_FWPOOL_GUARD_ENV}"
        ),
        InstallResult::OutOfBounds => tracing::warn!(
            rva = format_args!("{FWPOOL_RVA:#x}"),
            image_size = format_args!("{image_size:#x}"),
            "hook: fwPool race guard not placed: RVA outside image"
        ),
        InstallResult::PrologueMismatch => tracing::warn!(
            rva = format_args!("{FWPOOL_RVA:#x}"),
            "hook: fwPool race guard not placed: 16-byte prologue mismatch"
        ),
        InstallResult::Placed => tracing::info!(
            site = format_args!("{FWPOOL_RVA:#x}"),
            "hook: fwPool 8-worker re-entrant CRITICAL_SECTION race guard placed"
        ),
        InstallResult::DetourFailed(e) => tracing::warn!(
            rva = format_args!("{FWPOOL_RVA:#x}"),
            error = %e,
            "hook: fwPool race guard detour failed"
        ),
    }
}

fn env_on_unless_zero(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Retail 1.0.2.1 `frame_batch_take` empty-pool `int3` guard (`W14A-6`, `02-larpcity #146`,
/// `bfed0eb95`, issue #2989): catches `+0x8F67E7` when pool `+0x99AAD38` reads `0x1FFFE`
/// and waits for a context to return before resuming at `+0x8F6607`.
pub fn frame_batch_take(blake3_hex: &str, base: usize) {
    const POOL_RVA: usize = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.pool_rva;
    const FREE_HEAD: usize = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.free_head;
    const FREE_INDEX: u64 = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.free_index;
    const FREE_NONE: u64 = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.free_none;
    const RETEST_RVA: usize = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.retest_rva;
    const BREAKS_RVA: usize = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.breaks_rva;
    const EMPTY_RSI: u64 = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.empty_rsi;
    const RETEST_OLD: [u8; 22] = larp_title_gtavi::hooks::FRAME_BATCH_TAKE.retest_old;
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    if !env_on_unless_zero("LARP_FRAME_BATCH_RECOVERY") {
        tracing::info!("hook: frame batch take empty-pool guard disabled by LARP_FRAME_BATCH_RECOVERY=0");
        return;
    }
    let (retest, breaks) = (base + RETEST_RVA, base + BREAKS_RVA);
    // SAFETY: verified retail 1.0.2.1 build hash mapped at `base`.
    let (test, int3) = unsafe {
        (
            std::slice::from_raw_parts(retest as *const u8, RETEST_OLD.len()),
            *(breaks as *const u8),
        )
    };
    if test != RETEST_OLD || int3 != larp_title_gtavi::hooks::FRAME_BATCH_TAKE.breaks_byte {
        tracing::warn!(
            rva = format_args!("{RETEST_RVA:#x}"),
            "hook: frame batch take not placed: test or int3 bytes differ from retail 1.0.2.1"
        );
        return;
    }
    let take = larp_loader::frame_batch_take::EmptyTake {
        pool: base + POOL_RVA,
        free_head: FREE_HEAD,
        free_index: FREE_INDEX,
        free_none: FREE_NONE,
        breaks,
        retest,
        empty_rsi: EMPTY_RSI,
    };
    use larp_loader::frame_batch_take::Install;
    // SAFETY: verified exact 22-byte head test and `int3` breakpoint above.
    match unsafe { larp_loader::frame_batch_take::install(take) } {
        Install::Done => tracing::info!(
            site = format_args!("{BREAKS_RVA:#x}"),
            "hook: frame batch take empty-pool wait guard placed (#2989)"
        ),
        Install::AlreadyInstalled => tracing::debug!("hook: frame batch take already placed"),
        Install::RegistrationFailed => tracing::warn!(
            site = format_args!("{BREAKS_RVA:#x}"),
            "hook: frame batch take not placed: VEH registration failed"
        ),
    }
}

/// Retail 1.0.2.1 cold `vtable_guard` at `title+0x4dfa590` (`WL-A15`, `36-revictory-punk` `7af42a5`).
pub fn vtable_guard(blake3_hex: &str, base: usize, image_size: usize) {
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    use larp_loader::vtable_guard::Patched;
    // SAFETY: verified retail 1.0.2.1 hash mapped at `base` with `image_size` bytes.
    match unsafe { larp_loader::vtable_guard::apply_asked(base, image_size, blake3_hex) } {
        Some(Patched::Done) => tracing::info!(
            site = format_args!("{:#x}", larp_loader::vtable_guard::FUNC_RVA),
            "hook: cold vtable bounds-check guard placed (LARP_VTABLE_GUARD=0 disables)"
        ),
        Some(Patched::Differs) | None => tracing::debug!("hook: cold vtable guard skipped (bytes differ or disabled)"),
        Some(Patched::Failed(why)) => tracing::warn!(why, "hook: cold vtable guard failed"),
    }
}

/// Keeps the quarter-size scene copy bound for underwater glass pass type `0xB`
/// (`W14A-15`, `46-ravana` `ad9fa16d`, GPL-3.0-or-later; settled default-ON, retired `LARP_GLASS_UNDER_WATER`).
pub fn underwater_glass(blake3_hex: &str, base: usize) {
    const TEST: usize = 0x20_5046;
    const TEST_CODE: [u8; 8] = [0x89, 0xF0, 0x83, 0xC8, 0x20, 0x83, 0xF8, 0x2B];
    const JUMP_CODE: [u8; 6] = [0x0F, 0x84, 0xEA, 0x02, 0x00, 0x00];
    const FLAG_READ: [u8; 8] = [0x8D, 0x46, 0xF5, 0x24, 0xDF, 0x40, 0x08, 0xF8];
    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    // SAFETY: verified retail 1.0.2.1 image mapped at `base`.
    let jump_ok = unsafe {
        std::slice::from_raw_parts((base + TEST + TEST_CODE.len()) as *const u8, JUMP_CODE.len())
            == JUMP_CODE
    };
    if !jump_ok {
        tracing::warn!(
            site = format_args!("{TEST:#x}"),
            "hook: underwater glass jump differs from retail 1.0.2.1"
        );
        return;
    }
    // SAFETY: exact 8-byte replacement preserving flags for the following `je`.
    match unsafe { larp_loader::patch(base + TEST, &TEST_CODE, &FLAG_READ) } {
        Ok(()) => tracing::info!(
            site = format_args!("{TEST:#x}"),
            "hook: underwater glass keeps scene copy bound"
        ),
        Err(e) => tracing::warn!(error = %e, "hook: underwater glass patch failed"),
    }
}

/// Preserves auto-exposure reset counter `+0x7659800` around the phone modifier
/// (`0x89FC4A95`) so opening/closing the phone keeps easing exposure (`W14A-15`,
/// `46-ravana` `487e20d1`, GPL-3.0-or-later; settled default-ON, retired `LARP_PHONE_EXPOSURE`).
pub fn phone_exposure(blake3_hex: &str, base: usize) {
    const SET: usize = 0x3C2_3680;
    const SET_CODE: [u8; 48] = [
        0x48, 0x83, 0xEC, 0x28, 0x89, 0xCA, 0x48, 0x8D, 0x0D, 0x33, 0x32, 0xF2, 0x06, 0xE8, 0xAE,
        0xE9, 0xA5, 0xFC, 0x89, 0x05, 0x6C, 0x84, 0xF2, 0x06, 0xC7, 0x05, 0x6A, 0x84, 0xF2, 0x06,
        0xFF, 0xFF, 0xFF, 0xFF, 0xB9, 0x03, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x40,
        0xA2, 0xF5, 0x01,
    ];
    const SET_COVERED: usize = 6;
    const CLEAR: usize = 0x3C3_5F40;
    const CLEAR_CODE: [u8; 44] = [
        0x48, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x80, 0x3F, 0xB9, 0x03, 0x00, 0x00, 0x00,
        0x48, 0x89, 0x05, 0xAE, 0x5B, 0xF1, 0x06, 0xC7, 0x05, 0xAC, 0x5B, 0xF1, 0x06, 0xFF, 0xFF,
        0xFF, 0xFF, 0xC6, 0x05, 0xB1, 0x5B, 0xF1, 0x06, 0x00, 0xE9, 0x84, 0x79, 0xF4, 0x01,
    ];
    const CLEAR_COVERED: usize = 10;
    const REQUEST: usize = 0x5B7_D8F0;
    const REQUEST_CODE: [u8; 7] = [0x89, 0x0D, 0x0A, 0xBF, 0xAD, 0x01, 0xC3];
    const READ: usize = 0x555_30D8;
    const READ_CODE: [u8; 7] = [0x44, 0x8B, 0x05, 0x21, 0x67, 0x10, 0x02];
    const COUNT_DOWN: usize = 0x555_322F;
    const COUNT_DOWN_CODE: [u8; 10] = [0x41, 0xFF, 0xC8, 0x44, 0x89, 0x05, 0xC7, 0x65, 0x10, 0x02];
    const COUNTER: usize = 0x765_9800;
    const SCRIPT_MODIFIER: usize = 0xAB4_BB04;
    const ASKED: u32 = 3;
    const PHONE_HASH: u32 = 0x89FC_4A95;

    static SET_AT: AtomicUsize = AtomicUsize::new(0);
    static CLEAR_AT: AtomicUsize = AtomicUsize::new(0);
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static PHONE_INDEX: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

    extern "system" fn set_hook(hash: u32) -> u64 {
        let img = BASE.load(Ordering::Acquire);
        // SAFETY: `COUNTER` lies in the mapped retail image's `.data`.
        let ctr = unsafe { std::sync::atomic::AtomicU32::from_ptr((img + COUNTER) as *mut u32) };
        let before = ctr.load(Ordering::Relaxed);
        let orig: extern "system" fn(u32) -> u64 =
            unsafe { std::mem::transmute(SET_AT.load(Ordering::Acquire)) };
        let ans = orig(hash);
        if hash == PHONE_HASH {
            let _ = ctr.compare_exchange(ASKED, before, Ordering::Relaxed, Ordering::Relaxed);
            // SAFETY: `SCRIPT_MODIFIER` lies in the mapped retail image's `.data`.
            let idx = unsafe { ((img + SCRIPT_MODIFIER) as *const i32).read_volatile() };
            PHONE_INDEX.store(idx, Ordering::Relaxed);
        }
        ans
    }

    extern "system" fn clear_hook(unused: u32) -> u64 {
        let img = BASE.load(Ordering::Acquire);
        // SAFETY: `SCRIPT_MODIFIER` and `COUNTER` lie in the mapped retail image's `.data`.
        let cur = unsafe { ((img + SCRIPT_MODIFIER) as *const i32).read_volatile() };
        let phone = PHONE_INDEX.load(Ordering::Relaxed);
        let is_phone = cur >= 0 && cur == phone;
        let ctr = unsafe { std::sync::atomic::AtomicU32::from_ptr((img + COUNTER) as *mut u32) };
        let before = ctr.load(Ordering::Relaxed);
        let orig: extern "system" fn(u32) -> u64 =
            unsafe { std::mem::transmute(CLEAR_AT.load(Ordering::Acquire)) };
        let ans = orig(unused);
        if is_phone {
            let _ = ctr.compare_exchange(ASKED, before, Ordering::Relaxed, Ordering::Relaxed);
        }
        ans
    }

    if gtavi_hook_profile(blake3_hex).is_none() {
        return;
    }
    let sites: [(usize, &[u8]); 5] = [
        (SET, &SET_CODE),
        (CLEAR, &CLEAR_CODE),
        (REQUEST, &REQUEST_CODE),
        (READ, &READ_CODE),
        (COUNT_DOWN, &COUNT_DOWN_CODE),
    ];
    for (off, expected) in sites {
        // SAFETY: verified retail 1.0.2.1 build hash mapped at `base`.
        let matches =
            unsafe { std::slice::from_raw_parts((base + off) as *const u8, expected.len()) == expected };
        if !matches {
            tracing::warn!(
                site = format_args!("{off:#x}"),
                "hook: phone exposure skipped: bytes differ from retail 1.0.2.1"
            );
            return;
        }
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: exact verified prologue bytes with zero RIP-relative operands.
    if let Err(e) = unsafe {
        larp_loader::detour(base + SET, &SET_CODE[..SET_COVERED], &[], set_hook as *const () as usize, &SET_AT)
    } {
        tracing::warn!(error = %e, "hook: phone exposure SET detour failed");
        return;
    }
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + CLEAR,
            &CLEAR_CODE[..CLEAR_COVERED],
            &[],
            clear_hook as *const () as usize,
            &CLEAR_AT,
        )
    } {
        tracing::warn!(error = %e, "hook: phone exposure CLEAR detour failed");
        return;
    }
    tracing::info!("hook: phone modifier keeps auto-exposure easing");
}

/// Delays saved settings pending-apply (`+0xCAB420`/`+0xCAB468`/`+0x2246720`)
/// up to 20 s until renderer init (`+0x1E777E0`) completes stage 2 so saved HDR
/// calibration lands on startup (`W14A-15`, `46-ravana` `40839118`; `W18A-7 #7`,
/// `L1-pengvin` `2aba0df` non-`Hufflez` `hk_update` stage-2 deferral).
/// Only active when `LARP_HDR` / `DARNER_HDR` opts into HDR (SDR never stalls).
/// Opt out: `LARP_HDR_CALIBRATION=0`.
static HDR_CALIB_HELD_SINCE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static HDR_CALIB_READY: AtomicBool = AtomicBool::new(false);

/// True while a saved HDR settings block is being deferred until renderer init
/// stage 2 registers its listeners (`W18A-7 #7`).
#[allow(dead_code)]
pub fn hdr_calibration_holding() -> bool {
    HDR_CALIB_HELD_SINCE.get().is_some() && !HDR_CALIB_READY.load(Ordering::Acquire)
}

pub fn hdr_calibration_delay(blake3_hex: &str, base: usize) {
    const UPDATE: usize = 0xCA_B420;
    const UPDATE_CODE: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20];
    const OFF_PENDING_FLAG: usize = 0x2488;
    const CALL: usize = 0xCA_B468;
    const CALL_CODE: [u8; 5] = [0xE8, 0xB3, 0xB2, 0x59, 0x01];
    const CLEAR: usize = 0xCA_B46D;
    const CLEAR_CODE: [u8; 7] = [0xC6, 0x86, 0x88, 0x24, 0x00, 0x00, 0x00];
    const ANSWER_KEPT: [u8; 7] = [0x88, 0x86, 0x88, 0x24, 0x00, 0x00, 0x90];
    const PENDING: usize = 0x224_6720;
    const PENDING_CODE: [u8; 25] = [
        0x80, 0xB9, 0x8B, 0x24, 0x00, 0x00, 0x00, 0x74, 0x01, 0xC3, 0x48, 0x8D, 0x91, 0x40, 0x0F,
        0x00, 0x00, 0x45, 0x31, 0xC0, 0xE9, 0x07, 0xA5, 0xB2, 0xFF,
    ];
    const PENDING_COVERED: usize = 7; // cmp byte ptr [rcx+0x248B], 0
    const INIT: usize = 0x1E7_77E0;
    const INIT_START: [u8; 5] = [0x41, 0x56, 0x56, 0x57, 0x53];
    const LISTENERS_STAGE: u32 = 2;
    const HOLD_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);

    static UPDATE_AT: AtomicUsize = AtomicUsize::new(0);
    static INIT_AT: AtomicUsize = AtomicUsize::new(0);
    static PENDING_AT: AtomicUsize = AtomicUsize::new(0);
    static HOLDING: AtomicBool = AtomicBool::new(false);
    static HELD_NOW: AtomicBool = AtomicBool::new(false);
    static APPLIED_TOLD: AtomicBool = AtomicBool::new(false);

    extern "system" fn update_hook(manager: usize) -> u64 {
        let orig: extern "system" fn(usize) -> u64 =
            unsafe { std::mem::transmute(UPDATE_AT.load(Ordering::Acquire)) };
        let ans = orig(manager);
        if HELD_NOW.swap(false, Ordering::AcqRel) && manager > 0x10000 {
            // Re-raise pending flag after `SettingsManager::update` returns so no
            // concurrent worker can observe a cleared flag before stage 2 returns.
            // SAFETY: `manager` passed validation in `pending_hook`; `OFF_PENDING_FLAG`
            // is the title SettingsManager's pending byte.
            unsafe { ((manager + OFF_PENDING_FLAG) as *mut u8).write_volatile(1) };
        }
        ans
    }

    extern "system" fn pending_hook(manager: usize) -> u64 {
        let orig: extern "system" fn(usize) -> u64 =
            unsafe { std::mem::transmute(PENDING_AT.load(Ordering::Acquire)) };
        if manager <= 0x10000 {
            return orig(manager);
        }
        let since = HDR_CALIB_HELD_SINCE.get().map(std::time::Instant::elapsed);
        let ready = HDR_CALIB_READY.load(Ordering::Acquire);
        if HOLDING.load(Ordering::Acquire) && !ready {
            if since.is_none_or(|elapsed| elapsed < HOLD_LIMIT) {
                if since.is_none() {
                    let _ = HDR_CALIB_HELD_SINCE.set(std::time::Instant::now());
                    tracing::info!("hook: holding pending HDR settings block until renderer init stage 2");
                }
                HELD_NOW.store(true, Ordering::Release);
                return 1;
            }
            // Latch ready on timeout so later frames never re-enter hold checks.
            HDR_CALIB_READY.store(true, Ordering::Release);
            larp_hle::hdr::mark_stage2_calibration_ready();
            tracing::warn!("hook: renderer init stage 2 did not finish in 20s; applying held HDR settings");
        }
        if since.is_some() && !APPLIED_TOLD.swap(true, Ordering::Relaxed) {
            tracing::info!(
                listeners = HDR_CALIB_READY.load(Ordering::Acquire),
                "hook: applying held HDR settings block"
            );
        }
        let _ = orig(manager);
        0
    }

    extern "system" fn init_hook(stage: u32) -> u64 {
        let orig: extern "system" fn(u32) -> u64 =
            unsafe { std::mem::transmute(INIT_AT.load(Ordering::Acquire)) };
        let ans = orig(stage);
        if stage == LISTENERS_STAGE && !HDR_CALIB_READY.swap(true, Ordering::AcqRel) {
            larp_hle::hdr::mark_stage2_calibration_ready();
            tracing::info!(
                held = HDR_CALIB_HELD_SINCE.get().is_some(),
                "hook: renderer init stage 2 registered HDR settings listeners"
            );
        }
        ans
    }

    let hdr_requested = std::env::var("LARP_HDR")
        .or_else(|_| std::env::var("DARNER_HDR"))
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes" | "hdr10" | "pq" | "scrgb"
            )
        });
    if gtavi_hook_profile(blake3_hex).is_none()
        || !env_on_unless_zero("LARP_HDR_CALIBRATION")
        || !hdr_requested
    {
        return;
    }
    let sites: [(usize, &[u8]); 5] = [
        (UPDATE, &UPDATE_CODE),
        (CALL, &CALL_CODE),
        (CLEAR, &CLEAR_CODE),
        (PENDING, &PENDING_CODE),
        (INIT, &INIT_START),
    ];
    for (off, expected) in sites {
        // SAFETY: verified retail 1.0.2.1 image mapped at `base`.
        let matches =
            unsafe { std::slice::from_raw_parts((base + off) as *const u8, expected.len()) == expected };
        if !matches {
            tracing::warn!(
                site = format_args!("{off:#x}"),
                "hook: HDR calibration delay skipped: bytes differ from retail 1.0.2.1"
            );
            return;
        }
    }
    // Hook order matches `L1-pengvin`: `update` first so no block is held without
    // flag preservation, then `init`, then `pending_apply`.
    if let Err(e) = unsafe {
        larp_loader::detour(base + UPDATE, &UPDATE_CODE, &[], update_hook as *const () as usize, &UPDATE_AT)
    } {
        HDR_CALIB_READY.store(true, Ordering::Release);
        tracing::warn!(error = %e, "hook: HDR calibration UPDATE detour failed");
        return;
    }
    // SAFETY: exact verified prologue bytes with zero RIP-relative operands.
    if let Err(e) = unsafe {
        larp_loader::detour(base + INIT, &INIT_START, &[], init_hook as *const () as usize, &INIT_AT)
    } {
        HDR_CALIB_READY.store(true, Ordering::Release);
        tracing::warn!(error = %e, "hook: HDR calibration INIT detour failed");
        return;
    }
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + PENDING,
            &PENDING_CODE[..PENDING_COVERED],
            &[],
            pending_hook as *const () as usize,
            &PENDING_AT,
        )
    } {
        HDR_CALIB_READY.store(true, Ordering::Release);
        tracing::warn!(error = %e, "hook: HDR calibration PENDING detour failed");
        return;
    }
    match unsafe { larp_loader::patch(base + CLEAR, &CLEAR_CODE, &ANSWER_KEPT) } {
        Ok(()) => {
            HOLDING.store(true, Ordering::Release);
            tracing::info!("hook: HDR calibration delay + hk_update deferral placed (LARP_HDR_CALIBRATION=0 disables)");
        }
        Err(e) => {
            HDR_CALIB_READY.store(true, Ordering::Release);
            tracing::warn!(error = %e, "hook: HDR calibration CLEAR patch failed");
        }
    }
}

/// Fixes retail 1.0.2.1 weather cycle day-0 unsigned underflow (`+0x2370F28`),
/// persisting-clear (`+0x3EB8516`), scaled blend flag (`+0x1F6D11E`), and
/// blend rate-limit order (`+0x5384F07`) (`W14A-15`, `46-ravana` `f1f94171`,
/// GPL-3.0-or-later). Opt out: `LARP_WEATHER_CYCLE=0`.
pub fn weather_cycle_day0(blake3_hex: &str, base: usize) {
    const PREVIOUS_DAY: usize = 0x237_0F28;
    const PREVIOUS_DAY_CODE: [u8; 28] = [
        0xFF, 0xC8, 0x31, 0xD2, 0xF7, 0xF1, 0x41, 0x8B, 0x04, 0x91, 0x48, 0x8D, 0x04, 0x80, 0x48,
        0xC1, 0xE0, 0x04, 0x48, 0x03, 0x05, 0xE7, 0x55, 0x7D, 0x08, 0xC3, 0xCC, 0xCC,
    ];
    const PREVIOUS_DAY_FIXED: [u8; 28] = [
        0x8D, 0x44, 0x08, 0xFF, 0x31, 0xD2, 0xF7, 0xF1, 0x41, 0x8B, 0x04, 0x91, 0x48, 0x8D, 0x04,
        0x80, 0x48, 0xC1, 0xE0, 0x04, 0x48, 0x03, 0x05, 0xE5, 0x55, 0x7D, 0x08, 0xC3,
    ];
    const CLEAR: usize = 0x3EB_8516;
    const CLEAR_CODE: [u8; 19] = [
        0x85, 0xC9, 0x78, 0x07, 0xB2, 0x01, 0xE9, 0xEF, 0x86, 0x4B, 0xFE, 0xC3, 0xCC, 0xCC, 0xCC,
        0xCC, 0xCC, 0xCC, 0xCC,
    ];
    const CLEAR_FIXED: [u8; 19] = [
        0x85, 0xC9, 0x79, 0x08, 0xC6, 0x05, 0xA4, 0xDC, 0xC8, 0x06, 0x00, 0xC3, 0xB2, 0x01, 0xE9,
        0xE7, 0x86, 0x4B, 0xFE,
    ];
    const SCALED: usize = 0x1F6_D11E;
    const SCALED_CODE: [u8; 5] = [0xC6, 0x44, 0x24, 0x20, 0x01];
    const SCALED_FIXED: [u8; 5] = [0xC6, 0x44, 0x24, 0x20, 0x00];
    const BLEND: usize = 0x538_4F07;
    const BLEND_CODE: [u8; 105] = [
        0xC5, 0xFA, 0x11, 0x01, 0x84, 0xC0, 0x74, 0x09, 0x83, 0x3D, 0x9A, 0x12, 0x7C, 0x05, 0xFF,
        0x74, 0x01, 0xC3, 0xC5, 0xFA, 0x10, 0x0D, 0x2B, 0xA0, 0x83, 0x05, 0xC4, 0xE2, 0x79, 0x18,
        0x1D, 0xE6, 0x1F, 0xC4, 0x00, 0xC5, 0xFA, 0x5C, 0xD0, 0xC5, 0xF2, 0x59, 0x0D, 0xEA, 0x20,
        0xC4, 0x00, 0xC5, 0xE8, 0x57, 0xE3, 0xC5, 0xDA, 0x5F, 0xE2, 0xC5, 0xF8, 0x2E, 0xCC, 0x77,
        0xD4, 0xC5, 0xD8, 0x57, 0xE4, 0xC5, 0xF0, 0x57, 0xDB, 0xC5, 0xDA, 0xC2, 0xD2, 0x01, 0xC4,
        0xE3, 0x61, 0x4A, 0xC9, 0x20, 0xC5, 0xFA, 0x58, 0xC1, 0xC5, 0xFA, 0x11, 0x01, 0xEB, 0xB7,
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ];
    const BLEND_FIXED: [u8; 105] = [
        0xC5, 0xFA, 0x10, 0x29, 0x84, 0xC0, 0x74, 0x52, 0x83, 0x3D, 0x9A, 0x12, 0x7C, 0x05, 0xFF,
        0x75, 0x49, 0x90, 0xC5, 0xFA, 0x10, 0x0D, 0x2B, 0xA0, 0x83, 0x05, 0xC4, 0xE2, 0x79, 0x18,
        0x1D, 0xE6, 0x1F, 0xC4, 0x00, 0xC5, 0xFA, 0x5C, 0xD5, 0xC5, 0xF2, 0x59, 0x0D, 0xEA, 0x20,
        0xC4, 0x00, 0xC5, 0xE8, 0x57, 0xE3, 0xC5, 0xDA, 0x5F, 0xE2, 0xC5, 0xF8, 0x2E, 0xCC, 0x77,
        0x1D, 0xC5, 0xD8, 0x57, 0xE4, 0xC5, 0xF0, 0x57, 0xDB, 0xC5, 0xDA, 0xC2, 0xD2, 0x01, 0xC4,
        0xE3, 0x61, 0x4A, 0xC9, 0x20, 0xC5, 0xD2, 0x58, 0xC1, 0xC5, 0xFA, 0x11, 0x01, 0xC3, 0xCC,
        0xC5, 0xFA, 0x11, 0x01, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ];
    if gtavi_hook_profile(blake3_hex).is_none() || !env_on_unless_zero("LARP_WEATHER_CYCLE") {
        return;
    }
    let checks: [(usize, &[u8], &[u8]); 4] = [
        (PREVIOUS_DAY, &PREVIOUS_DAY_CODE, &PREVIOUS_DAY_FIXED),
        (CLEAR, &CLEAR_CODE, &CLEAR_FIXED),
        (SCALED, &SCALED_CODE, &SCALED_FIXED),
        (BLEND, &BLEND_CODE, &BLEND_FIXED),
    ];
    for (off, old, _) in checks {
        // SAFETY: verified retail 1.0.2.1 build hash mapped at `base`.
        let ok = unsafe { std::slice::from_raw_parts((base + off) as *const u8, old.len()) == old };
        if !ok {
            tracing::warn!(
                site = format_args!("{off:#x}"),
                "hook: weather cycle fix skipped: bytes differ from retail 1.0.2.1"
            );
            return;
        }
    }
    for (off, old, new) in checks {
        // SAFETY: exact byte-for-byte verified in-place rewrite (`SCALED` precedes `BLEND`).
        if let Err(e) = unsafe { larp_loader::patch(base + off, old, new) } {
            tracing::warn!(site = format_args!("{off:#x}"), error = %e, "hook: weather cycle patch failed");
            return;
        }
    }
    tracing::info!("hook: weather cycle day-0 underflow, clear & blend fixes placed (LARP_WEATHER_CYCLE=0 disables)");
}

#[cfg(test)]
mod retail_crash_guard_tests {
    use super::*;

    #[test]
    fn global_cbuf_upload_skips_only_uninitialized_ring1_table_uploads() {
        let table = rvadb::retail_va_u64(rvadb::apps::TEST_GLOBAL_CBUF_TABLE_RVA);
        assert!(!should_skip_global_cbuf_upload(0, 0, 0, 0));
        assert!(!should_skip_global_cbuf_upload(table, 0x15d6_00000, 0, 0));
        assert!(should_skip_global_cbuf_upload(table, 0, 0, 0));
        assert!(should_skip_global_cbuf_upload(table, 0, 0, 0x0120_0000u64 << 32));
        assert!(should_skip_global_cbuf_upload(table, 0, 0x2000_0000, 0));
        assert!(!should_skip_global_cbuf_upload(table, 0, 0x2000_0000, 0x0120_0000u64 << 32));
    }

    #[test]
    fn interior_aabb_guarded_returns_inverted_aabb_on_null() {
        assert_eq!(interior_aabb_guarded(0x1000), 0x1070);
        let ptr = interior_aabb_guarded(0);
        assert_eq!(ptr % 16, 0);
        let aabb = unsafe { &*(ptr as *const EmptyAabb) };
        for i in 0..3 {
            assert!(aabb.min[i] > aabb.max[i]);
        }
        let call_off = INTERIOR_CALL_RVA - INTERIOR_CTX_RVA;
        assert_eq!(&INTERIOR_CTX_BYTES[call_off..call_off + 5], &INTERIOR_CALL_BYTES);
    }

    #[test]
    fn frame_heaps_wait_and_interface_plane_pool_size() {
        let mut checks = 0usize;
        assert!(wait_until(
            std::time::Instant::now() + std::time::Duration::from_secs(1),
            || {
                checks += 1;
                checks >= 3
            }
        ));
        assert_eq!(checks, 3);
        assert!(!wait_until(std::time::Instant::now(), || false));

        let word = AtomicU64::new(0);
        let prev = FRAME_HEAP_BUFFER.swap(&word as *const AtomicU64 as usize, Ordering::AcqRel);
        assert!(!frame_heaps_laid());
        word.store(0x2000_0000, Ordering::Release);
        assert!(frame_heaps_laid());
        FRAME_HEAP_BUFFER.store(prev, Ordering::Release);

        assert_eq!(ui_pool_bytes_for(3840, 2160), 64 << 20);
        assert_eq!(ui_pool_bytes_with_interface_plane(3840, 2160), 128 << 20);
    }
}

/// Call before the title runs.
pub fn rain_height_range(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the height map's build reads the range as the tick leaves it (heights off for a frame when it changes)";
    let Some(r) = gtavi_game_hooks(blake3_hex).and_then(|h| h.rain_height_range.as_ref()) else {
        tracing::warn!("hook: none for this build (rain height range): {WITHOUT}");
        return;
    };
    for site in &r.reads {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`.
        if unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) } != site.bytes {
            tracing::warn!("hook: the height map build's call at title+{:#x} is not the code the table names: {WITHOUT}", site.rva);
            return;
        }
    }
    larp_hle::rainrange::hooked(r);
    let f = &r.prepare;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, rain_collision_prepared as *const () as usize, &RAIN_PREPARE)
    } {
        Ok(()) => tracing::debug!("hook: pass_rain_collision_render_prepare_q at title+{:#x} (the height range copied with the view)", f.rva),
        Err(e) => {
            tracing::warn!("hook: pass_rain_collision_render_prepare_q at title+{:#x} not placed: {e}; {WITHOUT}", f.rva);
            return;
        }
    }
    let mut changed: Vec<usize> = Vec::new();
    for site in &r.reads {
        // SAFETY: a direct call of this exact image, compared above; the hook has the called
        // function's signature; no title code runs yet.
        match unsafe { larp_loader::call_site(base + site.rva, &site.bytes, rain_height_range_read as *const () as usize) } {
            Ok(()) => {
                changed.push(site.rva);
                tracing::debug!("hook: the height map build's call at title+{:#x} reads the copied height range", site.rva);
            }
            Err(e) => {
                // Its two reads would be of different ranges: roll back any
                // call sites already patched instead of leaving half-patched code.
                tracing::error!(
                    "hook: the height map build's call at title+{:#x} not changed after it was compared: {e}; the \
                     calls changed before it are put back: {WITHOUT}",
                    site.rva
                );
                for s in r.reads.iter().filter(|s| changed.contains(&s.rva)) {
                    // SAFETY: the 5 bytes this loop wrote a moment ago at a call of this
                    // image, put back as they were; no title code runs yet.
                    let now = unsafe { std::slice::from_raw_parts((base + s.rva) as *const u8, 5) }.to_vec();
                    if let Err(e) = unsafe { larp_loader::patch(base + s.rva, &now, &s.bytes) } {
                        tracing::error!("hook: the height map build's call at title+{:#x} not put back: {e}", s.rva);
                    }
                }
                return;
            }
        }
    }
}

/// Detours the title's settings apply and its settings manager's update
/// in the image at `base`, if it is a build we have them for: the layer's
/// settings (the settings file and the menu, `larp_hle::settings`,
/// among them the frame-rate cap of `LARP_FRAME_RATE`) reach the title
/// at its own points. Call before the title runs, after the settings are
/// loaded.
pub fn settings(blake3_hex: &str, base: usize) -> bool {
    let Some(m) = gtavi_game_hooks(blake3_hex).and_then(|h| h.settings.as_ref()) else {
        tracing::warn!("hook: none for this build (frame_settings_mgr_apply): the title's settings are not changed");
        return false;
    };
    let f = &m.apply;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_applied as *const () as usize, &SETTINGS_APPLY)
    } {
        Ok(()) => tracing::debug!("hook: frame_settings_mgr_apply at title+{:#x} (settings)", f.rva),
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_apply at title+{:#x} not placed: {e}; the title's settings are not changed", f.rva);
            return false;
        }
    }
    WORLD_LOD.store(base + m.world_lod, Ordering::Release);
    let f = &m.lod_init;
    // SAFETY: same hash-checked image, before any title code runs.
    if let Err(e) = unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, lod_init as *const () as usize, &LOD_INIT)
    } {
        tracing::warn!("settings: world LOD initialization hook unavailable: {e}");
    }
    let f = &m.needs_update;
    // SAFETY: as above.
    let live = match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_asked as *const () as usize, &SETTINGS_ASK)
    } {
        Ok(()) => {
            tracing::debug!("hook: frame_settings_mgr_needs_update at title+{:#x} (settings changed while the title runs)", f.rva);
            true
        }
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_needs_update at title+{:#x} not placed: {e}; every change waits for the next start", f.rva);
            false
        }
    };
    #[cfg(feature = "diagnostics")]
    {
        let f = &m.update;
        // SAFETY: as above.
        match unsafe {
            larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_updated as *const () as usize, &SETTINGS_UPDATE)
        } {
            Ok(()) => tracing::debug!("hook: frame_settings_mgr_update at title+{:#x} (counted)", f.rva),
            Err(e) => tracing::debug!("settings: frame_settings_mgr_update at title+{:#x} not placed: {e}; its calls are not counted", f.rva),
        }
    }
    larp_hle::settings::hooked(m, live);
    live
}

/// Installs the title's native first-person view hooks (`view_state::Update`
/// transition + native 1P/3P prompt + 1P blink suppression) if the image is
/// a build we have offsets for (`larp_game::hooks::FirstPerson`).
/// Call before the title runs.
pub fn first_person(blake3_hex: &str, base: usize) {
    let Some(p) = gtavi_game_hooks(blake3_hex).and_then(|h| h.first_person.as_ref()) else {
        tracing::warn!("hook: none for this build (first-person view): the first-person option does nothing");
        return;
    };
    // SAFETY: mapped title image for this exact BLAKE3 hash; no title thread runs yet.
    unsafe { larp_hle::firstperson::install_view_state(base, p) };
}

/// `tex_mip_request_eligible_q` as it was (shared between Release `W9C-8`
/// `level_pace` and diagnostics `mip_counts` so the function is detoured once).
static MIP_ELIGIBLE: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static MIP_COUNTS_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Retail 1.0.2.1 mip job byte layout (`46-ravana db8b66a5`): `entries` at +0x70,
/// `fresh_loads` at +0x90, checked bytes `0x94`.
const MIP_JOB_ENTRIES_OFF: usize = 0x70;
const MIP_JOB_FRESH_OFF: usize = 0x90;
const MIP_JOB_BYTES: usize = 0x94;
const MIP_LIMIT_UNSCALED: u32 = 1 << 16;

/// Maps a job's live count `count` under active `quarters` (`1..=4`, from
/// `larp_hle::mips::level_pace::quarters`) so the title's `count >= L` check
/// refuses at the exact paced limit `larp_hle::mips::level_pace::scaled(L, quarters)`:
/// `floor(4 * count / quarters) >= L` iff `count >= ceil(L * quarters / 4)`.
/// Loading-screen limits (`>= 65,536`) are left untouched.
#[inline]
fn paced_job_count(count: u32, quarters: u32) -> u32 {
    let q = quarters.clamp(larp_hle::mips::level_pace::MIN, larp_hle::mips::level_pace::FULL);
    if q >= larp_hle::mips::level_pace::FULL || count == 0 || count >= MIP_LIMIT_UNSCALED {
        return count;
    }
    (count.saturating_mul(larp_hle::mips::level_pace::FULL)) / q
}

/// Copies the title's mip job and scales its `entries` and `fresh` counts for
/// `tex_mip_request_eligible_q` when `level_pace::quarters() < FULL`.
///
/// # Safety
/// `job` must point to at least `MIP_JOB_BYTES` readable bytes of the title's job struct.
unsafe fn build_paced_job(job: usize, quarters: u32) -> [u8; MIP_JOB_BYTES] {
    let mut copy = [0u8; MIP_JOB_BYTES];
    // SAFETY: caller passes a valid live title mip job pointer.
    unsafe { std::ptr::copy_nonoverlapping(job as *const u8, copy.as_mut_ptr(), MIP_JOB_BYTES) };
    for off in [MIP_JOB_ENTRIES_OFF, MIP_JOB_FRESH_OFF] {
        let count = u32::from_le_bytes(copy[off..off + 4].try_into().expect("4 bytes"));
        // Also ensure a single-entry budget at minimum pace still honours `scaled_now(1) == 1`.
        let scaled = if larp_hle::mips::level_pace::scaled_now(1) == 0 {
            count
        } else {
            paced_job_count(count, quarters)
        };
        copy[off..off + 4].copy_from_slice(&scaled.to_le_bytes());
    }
    copy
}

/// In place of `tex_mip_request_eligible_q(class, slot, job, target, force)`:
/// scales the job's counts on a stack copy while `RAVANA_LEVEL_PACE` is throttled
/// (`W9C-8`), leaving the title's job memory untouched; reports diagnostics counts
/// when `mip_counts` is active.
extern "system" fn mip_eligible(class: u64, slot: u64, job: u64, target: u64, force: u64) -> u64 {
    // SAFETY: `MIP_ELIGIBLE` holds the verified trampoline to the original function.
    let original: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(MIP_ELIGIBLE.load(Ordering::Acquire)) };
    let quarters = larp_hle::mips::level_pace::quarters();
    let result = if force == 0
        && job != 0
        && quarters < larp_hle::mips::level_pace::FULL
    {
        // SAFETY: live title mip job passed to `tex_mip_request_eligible_q`.
        let copy = unsafe { build_paced_job(job as usize, quarters) };
        original(class, slot, copy.as_ptr() as u64, target, force)
    } else {
        original(class, slot, job, target, force)
    };
    #[cfg(feature = "diagnostics")]
    if MIP_COUNTS_ACTIVE.load(Ordering::Acquire) {
        larp_hle::texevents::mips::eligible(
            class as u32,
            slot as u16,
            job as usize,
            target as u8,
            force as u8 != 0,
            result as u8 != 0,
        );
    }
    result
}

/// Installs `RAVANA_LEVEL_PACE` (`W9C-8`) on `tex_mip_request_eligible_q` for
/// known builds (default ON; `RAVANA_LEVEL_PACE=0` leaves limits untouched).
pub fn mip_level_pace(blake3_hex: &str, base: usize) {
    larp_hle::mips::level_pace::start();
    if !larp_hle::mips::level_pace::enabled() {
        return;
    }
    let Some(m) = gtavi_game_hooks(blake3_hex).and_then(|h| h.mip_counts) else {
        return;
    };
    if MIP_ELIGIBLE.load(Ordering::Acquire) != 0 {
        return;
    }
    let f = &m.eligible;
    // SAFETY: verified build table at `base`; no title threads running yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, mip_eligible as *const () as usize, &MIP_ELIGIBLE) } {
        Ok(()) => tracing::info!(
            "hook: tex_mip_request_eligible_q at title+{:#x} (RAVANA_LEVEL_PACE)",
            f.rva
        ),
        Err(e) => tracing::warn!(
            "hook: tex_mip_request_eligible_q at title+{:#x} not placed: {e} (RAVANA_LEVEL_PACE)",
            f.rva
        ),
    }
}

/// Mip streaming's decisions as they were, for the diagnostics counts
/// (`larp_gpu::texevents::mips`): add entry, eligible, lower caps,
/// records' expiry, handle release, record init, owner band (the swap-in's
/// count is taken by its replacement, `crate::mips`).
#[cfg(feature = "diagnostics")]
static MIP_COUNTS: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

/// # Safety
/// Slot `i` of [`MIP_COUNTS`] holds the function as it was, of type `F`.
#[cfg(feature = "diagnostics")]
unsafe fn mip_original<F: Copy>(i: usize) -> F {
    let at = MIP_COUNTS[i].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// In place of `tex_mip_job_add_entry_q(job, texinfo, target, prio)`:
/// four register arguments, nothing read above its return address; `rax`
/// (0 added, 1 the job's pages, 2 its ring) passed back.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_add_entry(job: u64, texinfo: u64, target: u64, prio: u64) -> u64 {
    use larp_hle::texevents::mips;
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(0) };
    let queued = mips::queued(texinfo as usize);
    let outcome = original(job, texinfo, target, prio);
    mips::asked(texinfo as usize, target as u8, queued, outcome as u32);
    outcome
}

/// In place of `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_lower_caps(saved: u64, shortfall: u64, lo: u64, hi: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(2) };
    let read = || {
        if saved == 0 {
            return 0;
        }
        // SAFETY: the title's i64 the function adds to, alive through its call.
        unsafe { (saved as *const i64).read_unaligned() }
    };
    let before = read();
    let result = original(saved, shortfall, lo, hi);
    larp_hle::texevents::mips::lowered(shortfall as i64, read().wrapping_sub(before));
    result
}

/// In place of `tex_stream_records_expire_q(map)`: the thread marked while
/// it runs.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_expire(map: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(3) };
    larp_hle::texevents::mips::expiring(true);
    let result = original(map);
    larp_hle::texevents::mips::expiring(false);
    result
}

/// In place of `tex_stream_handle_release(&handle)`: a live handle counted
/// before the call (which clears it).
#[cfg(feature = "diagnostics")]
extern "system" fn mip_release(handle: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(4) };
    // SAFETY: the title's handle dword, alive through its own call.
    if handle != 0 && unsafe { (handle as *const u32).read_unaligned() } & 0x1FFF_FFFF != 0 {
        larp_hle::texevents::mips::released();
    }
    original(handle)
}

/// In place of `tex_stream_record_init_q`: seven arguments, the last three
/// on the stack (the sixth a float, passed on by its bits).
#[cfg(feature = "diagnostics")]
extern "system" fn mip_record_init(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(5) };
    larp_hle::texevents::mips::record_made();
    original(a, b, c, d, e, f, g)
}

/// In place of `tex_stream_owner_set_band(owner, band)`: the owner's band
/// (+13 bits 4-6) read before the call.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_set_band(owner: u64, band: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64) -> u64 = unsafe { mip_original(6) };
    // SAFETY: the title's owner, alive through its own call.
    let old = if owner != 0 { (unsafe { (owner as *const u8).add(13).read() } >> 4) & 7 } else { 4 };
    larp_hle::texevents::mips::band_set(old, band as u8);
    original(owner, band)
}

/// Diagnostics builds: detours mip streaming's decisions and the stream
/// records' life in the image at `base`, if it is a build we have them
/// for, for the counts that follow each mip slot and the stream memory's
/// state (`larp_gpu::texevents::mips`). Call before the title runs.
#[cfg(feature = "diagnostics")]
pub fn mip_counts(blake3_hex: &str, base: usize) {
    let Some(m) = gtavi_game_hooks(blake3_hex).and_then(|h| h.mip_counts) else {
        tracing::debug!("hook: none for this build (mip counts): mip slots are not followed");
        return;
    };
    larp_hle::texevents::mips::hooked(larp_hle::texevents::mips::Globals {
        slots: base + m.slots,
        classes: base + m.classes,
        limits: base + m.limits,
        starved: base + m.starved,
        pressure: base + m.pressure,
        reserve: base + m.reserve,
        used: base + m.used,
        budget: base + m.budget,
        step: base + m.step,
        view: base + m.view,
        scales: base + m.scales,
        mip_bias: base + m.mip_bias,
        motion: base + m.motion,
    });
    MIP_COUNTS_ACTIVE.store(true, Ordering::Release);
    let detours: [(&str, &larp_game::hooks::Function, usize); 7] = [
        ("tex_mip_job_add_entry_q", &m.add_entry, mip_add_entry as *const () as usize),
        ("tex_mip_request_eligible_q", &m.eligible, mip_eligible as *const () as usize),
        ("tex_stream_budget_lower_caps", &m.lower_caps, mip_lower_caps as *const () as usize),
        ("tex_stream_records_expire_q", &m.expire, mip_expire as *const () as usize),
        ("tex_stream_handle_release", &m.release, mip_release as *const () as usize),
        ("tex_stream_record_init_q", &m.record_init, mip_record_init as *const () as usize),
        ("tex_stream_owner_set_band", &m.set_band, mip_set_band as *const () as usize),
    ];
    for (i, (name, f, hook)) in detours.into_iter().enumerate() {
        let slot = if i == 1 {
            if MIP_ELIGIBLE.load(Ordering::Acquire) != 0 {
                continue;
            }
            &MIP_ELIGIBLE
        } else {
            &MIP_COUNTS[i]
        };
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, slot) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (mip counts)", f.rva),
            Err(e) => tracing::debug!("hook: {name} at title+{:#x} not placed: {e} (mip counts)", f.rva),
        }
    }
}

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`larp_game::hooks::VideoPlanes`).
static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`larp_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
extern "system" fn planes_written_back(player: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    use larp_hle::texevents::VideoSkip;
    // `tex_bink_writeback_frame_planes` only executes Xbox UMA `CLWB` cache-line
    // writebacks on decoded video planes; coherent PC RAM makes it a pure L1/L2
    // eviction cost.
    let result = 0u64;
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        larp_hle::texevents::video_skipped(VideoSkip::NoTextures);
        return result;
    }
    if usize::from(state) != playing {
        larp_hle::texevents::video_skipped(VideoSkip::NotPlaying);
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        larp_hle::texevents::video_skipped(VideoSkip::SetIndex);
        return result;
    }
    if planes <= 8 {
        let mut stack = [(0u32, 0usize); 8];
        let mut count = 0usize;
        for plane in 0..planes {
            // SAFETY: as above: the set's planes, 16 bytes each.
            let (buffer, allocate) = unsafe {
                let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
                (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
            };
            if allocate != 0 && buffer != 0 {
                stack[count] = (plane as u32, buffer as usize);
                count += 1;
            }
        }
        larp_hle::texevents::video_written(pager_windows(), player as usize, set, &stack[..count]);
    } else {
        let mut present = Vec::with_capacity(planes);
        for plane in 0..planes {
            // SAFETY: as above: the set's planes, 16 bytes each.
            let (buffer, allocate) = unsafe {
                let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
                (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
            };
            if allocate != 0 && buffer != 0 {
                present.push((plane as u32, buffer as usize));
            }
        }
        larp_hle::texevents::video_written(pager_windows(), player as usize, set, &present);
    }
    result
}

/// Detours the video player's write-back of a decoded frame's planes in
/// the image at `base`, if it is a build we have it for and the pager's
/// windows are known (`streamed_final` placed its detours: the plane
/// pointers are window-A addresses): each plane of the set just decoded
/// goes up whole into the host textures at its window-B address
/// (`larp_gpu::texevents`). Call after `streamed_final`, before the
/// title runs.
pub fn video_planes(blake3_hex: &str, base: usize) {
    let Some(v) = gtavi_game_hooks(blake3_hex).and_then(|h| h.video_planes) else {
        tracing::warn!("hook: none for this build (video planes): video planes get no statement of their write-back (texture events)");
        return;
    };
    if WINDOW_GLOBALS[0].load(Ordering::Relaxed) == 0 {
        tracing::warn!(
            "hook: tex_bink_writeback_frame_planes not placed: the pager's windows are not known; video \
             planes get no statement of their write-back (texture events)"
        );
        return;
    }
    let fields = [
        v.no_textures_at,
        v.state_at,
        usize::from(v.playing),
        v.set_at,
        v.sets_at,
        v.set_stride,
        v.plane_stride,
        v.sets as usize,
        v.planes as usize,
    ];
    for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
        slot.store(value, Ordering::Relaxed);
    }
    let f = &v.writeback;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, planes_written_back as *const () as usize, &WRITEBACK)
    } {
        Ok(()) => tracing::debug!("hook: tex_bink_writeback_frame_planes at title+{:#x} (texture events)", f.rva),
        Err(e) => tracing::warn!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} not placed: {e}; video planes get no \
             statement of their write-back (texture events)",
            f.rva
        ),
    }
}

/// TEMPORARY (phone audio): `aud_speech_line_play_q` and the two speech
/// prepares as they were.
#[cfg(feature = "diagnostics")]
static LINE_PLAY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_SOUND: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_WITH_DSP: AtomicUsize = AtomicUsize::new(0);

/// A title string of at most 96 bytes, or `-` for a null pointer.
#[cfg(feature = "diagnostics")]
fn title_str(at: usize) -> String {
    if at == 0 {
        return "-".into();
    }
    // SAFETY: a string the title reads in the same function.
    let bytes = (0..96).map(|i| unsafe { ((at + i) as *const u8).read() }).take_while(|&b| b != 0);
    String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned()
}

/// In place of `aud_speech_line_play_q(line, params)`: the function, and a
/// line naming the line, its volume type and route, the player index the
/// route set, the result and the speech sound and owner it made, which the
/// prepare lines name.
#[cfg(feature = "diagnostics")]
extern "system" fn speech_line_play(line: usize, params: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(LINE_PLAY.load(Ordering::Acquire)) };
    // SAFETY: the title's line and its sound parameters, which the function reads.
    let ((context, other, kind), route, player) = unsafe {
        let desc = ((line + 48) as *const usize).read();
        let names = if desc == 0 {
            ("-".to_string(), "-".to_string(), u32::MAX)
        } else {
            (
                title_str((desc as *const usize).read()),
                title_str(((desc + 8) as *const usize).read()),
                ((desc + 16) as *const u32).read(),
            )
        };
        (names, ((params + 96) as *const u32).read(), ((params + 404) as *const u8).read())
    };
    let result = original(line, params);
    // SAFETY: as above; the sound the function stored, live unless its state is 6.
    let (sound, owner) = unsafe {
        let sound = ((line + 24) as *const usize).read();
        let live = sound != 0 && ((sound + 532) as *const u32).read() != 6;
        (sound, if live { ((sound + 456) as *const usize).read() } else { 0 })
    };
    tracing::debug!(
        %context,
        %other,
        volume_type = kind,
        route = format_args!("{route:#010x}"),
        player,
        played = result as u8,
        sound = format_args!("{sound:#x}"),
        owner = format_args!("{owner:#x}"),
        "speech line"
    );
    result
}

/// The last result each speech owner's prepare gave, by function.
#[cfg(feature = "diagnostics")]
fn speech_prepared(which: &'static str, owner: usize, slot: usize, result: u32) {
    static LAST: std::sync::Mutex<Option<std::collections::HashMap<(&'static str, usize), u32>>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let before = last.get_or_insert_with(Default::default).insert((which, owner), result);
    if before != Some(result) {
        tracing::debug!(
            owner = format_args!("{owner:#x}"),
            slot = format_args!("{slot:#x}"),
            before = ?before,
            result,
            "speech {which}: result changed (0 ready, 1 pending, 2 failed)"
        );
    }
}

#[cfg(feature = "diagnostics")]
extern "system" fn speech_prepare_sound(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_SOUND.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare", owner, slot, result as u32);
    result
}

#[cfg(feature = "diagnostics")]
extern "system" fn speech_prepare_with_dsp(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_WITH_DSP.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare with DSP presets", owner, slot, result as u32);
    result
}

/// TEMPORARY (phone audio): detours the title's speech line play and its
/// speech prepares, in a diagnostics build, to log what each line does.
/// Call before the title runs.
#[cfg(feature = "diagnostics")]
pub fn speech(blake3_hex: &str, base: usize) {
    let Some(s) = gtavi_game_hooks(blake3_hex).and_then(|h| h.speech) else {
        tracing::warn!("hook: none for this build (speech): no speech lines are logged");
        return;
    };
    let hooks: [(&str, larp_game::hooks::Function, usize, &AtomicUsize); 3] = [
        ("aud_speech_line_play_q", s.line_play, speech_line_play as *const () as usize, &LINE_PLAY),
        ("aud_speech_prepare_sound_q", s.prepare_sound, speech_prepare_sound as *const () as usize, &PREPARE_SOUND),
        ("aud_speech_prepare_with_dsp_q", s.prepare_with_dsp, speech_prepare_with_dsp as *const () as usize, &PREPARE_WITH_DSP),
    ];
    for (name, f, hook, original) in hooks {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (speech lines)", f.rva),
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e} (speech lines)", f.rva),
        }
    }
}

static SR_INIT_RESET: AtomicUsize = AtomicUsize::new(0);

extern "system" fn sr_init_reset_hook(arg: usize) {
    larp_hle::rt_clarity::before_sr_reset();
    // SAFETY: stored before the detour is enabled; the original's signature.
    let original: extern "system" fn(usize) =
        unsafe { std::mem::transmute(SR_INIT_RESET.load(Ordering::Acquire)) };
    original(arg);
    larp_hle::rt_clarity::after_sr_reset();
}

unsafe extern "system" {
    fn RtlDeleteFunctionTable(function_table: *mut c_void) -> u8;
}

const THUNK_SLAB_PAGE: usize = 0x1000;

/// 19-byte prologue preserving `rflags` + volatile GPRs and allocating `0x88`
/// bytes (`0x20` shadow space + `6 * 16` B `xmm0..xmm5` + 8 B align pad).
const PRE_HOOK_PROLOGUE: [u8; 19] = [
    0x9C, // pushfq (end=1)
    0x50, // push rax (end=2)
    0x51, // push rcx (end=3)
    0x52, // push rdx (end=4)
    0x41, 0x50, // push r8 (end=6)
    0x41, 0x51, // push r9 (end=8)
    0x41, 0x52, // push r10 (end=10)
    0x41, 0x53, // push r11 (end=12)
    0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, // sub rsp, 0x88 (end=19)
];
const PRE_HOOK_EPILOGUE: [u8; 19] = [
    0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, // add rsp, 0x88
    0x41, 0x5B, // pop r11
    0x41, 0x5A, // pop r10
    0x41, 0x59, // pop r9
    0x41, 0x58, // pop r8
    0x5A, // pop rdx
    0x59, // pop rcx
    0x58, // pop rax
    0x9D, // popfq
];
/// Exact Windows x64 `UNWIND_INFO` for [`PRE_HOOK_PROLOGUE`]:
/// version 1, prolog 19 bytes, 10 unwind-code slots (`4 + 10*2 = 24` bytes).
const PRE_HOOK_UNWIND_INFO: [u8; 24] = [
    0x01, 19, 10, 0x00,
    19, 0x01, 0x11, 0x00, // UWOP_ALLOC_LARGE(OpInfo=0 -> 0x11 * 8 = 0x88)
    12, 0x02,
    10, 0x02,
    8, 0x02,
    6, 0x02,
    4, 0x02,
    3, 0x02,
    2, 0x02,
    1, 0x02,
];
/// `19` prologue + `30` xmm0..5 save + `6` call [rip] + `30` xmm0..5 restore +
/// `19` epilogue + `6` jmp [rip] = `110` bytes.
const PRE_HOOK_THUNK_SIZE: usize = 110;
const PRE_HOOK_THUNK_STRIDE: usize = (PRE_HOOK_THUNK_SIZE + 15) & !15;

fn write_thunk_rip_rel(
    out: &mut [u8],
    mut at: usize,
    thunk_ip: u64,
    opcode: &[u8],
    target: u64,
) -> Result<usize, String> {
    out[at..at + opcode.len()].copy_from_slice(opcode);
    at += opcode.len();
    let next_ip = thunk_ip + (at + 4) as u64;
    let disp = i32::try_from(target as i128 - next_ip as i128)
        .map_err(|_| format!("hook thunk target {target:#x} out of rel32 range from {next_ip:#x}"))?;
    out[at..at + 4].copy_from_slice(&disp.to_le_bytes());
    Ok(at + 4)
}

/// Emits a `.pdata`-compatible x64 pre-call thunk preserving caller volatile
/// registers (`rax, rcx, rdx, r8..r11, xmm0..xmm5, rflags`) across `pre()`
/// before tail-jumping to `*orig_slot` (`DropItLikeItsHot` PR #282 / sov87).
fn emit_pre_hook_thunk(
    thunk_ip: u64,
    pre_slot: u64,
    orig_slot: u64,
) -> Result<[u8; PRE_HOOK_THUNK_SIZE], String> {
    let mut out = [0xCCu8; PRE_HOOK_THUNK_SIZE];
    let mut at = 0usize;
    out[at..at + PRE_HOOK_PROLOGUE.len()].copy_from_slice(&PRE_HOOK_PROLOGUE);
    at += PRE_HOOK_PROLOGUE.len();
    for i in 0..6u8 {
        let save = [0x0F, 0x11, 0x44 | (i << 3), 0x24, 0x20 + i * 0x10];
        out[at..at + save.len()].copy_from_slice(&save);
        at += save.len();
    }
    at = write_thunk_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x15], pre_slot)?;
    for i in 0..6u8 {
        let restore = [0x0F, 0x10, 0x44 | (i << 3), 0x24, 0x20 + i * 0x10];
        out[at..at + restore.len()].copy_from_slice(&restore);
        at += restore.len();
    }
    out[at..at + PRE_HOOK_EPILOGUE.len()].copy_from_slice(&PRE_HOOK_EPILOGUE);
    at += PRE_HOOK_EPILOGUE.len();
    at = write_thunk_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x25], orig_slot)?;
    debug_assert_eq!(at, PRE_HOOK_THUNK_SIZE);
    Ok(out)
}

/// W^X 2-page `.pdata`-registered slab hosting `sr_frame_update` and `sr_destroy`
/// pre-call thunks (`RtlAddFunctionTable` + `PAGE_EXECUTE_READ`).
struct RtClarityThunkSlab {
    base: usize,
    table_ptr: usize,
    thunks: [usize; 2],
    orig_slots: [usize; 2],
}

// SAFETY: owned VirtualAlloc slab; mutable trampoline pointers live in atomic slots.
unsafe impl Send for RtClarityThunkSlab {}
unsafe impl Sync for RtClarityThunkSlab {}

impl RtClarityThunkSlab {
    fn new(pre_fns: [usize; 2]) -> Result<Self, String> {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
            RtlAddFunctionTable,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                THUNK_SLAB_PAGE * 2,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        if base == 0 {
            return Err("rt tuning: VirtualAlloc for .pdata pre-hook slab failed".to_owned());
        }
        let cleanup = |base: usize| unsafe {
            let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        };

        let data_base = base + THUNK_SLAB_PAGE;
        let unwind_addr = data_base;
        let table_addr = unwind_addr + PRE_HOOK_UNWIND_INFO.len(); // +0x18 (8-byte aligned)
        let pre_slots_base = table_addr + 2 * std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>();
        let pre_slots = [pre_slots_base, pre_slots_base + 8];
        let orig_slots = [pre_slots_base + 16, pre_slots_base + 24];
        let thunks = [base, base + PRE_HOOK_THUNK_STRIDE];

        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0xCC, THUNK_SLAB_PAGE);
            std::ptr::copy_nonoverlapping(
                PRE_HOOK_UNWIND_INFO.as_ptr(),
                unwind_addr as *mut u8,
                PRE_HOOK_UNWIND_INFO.len(),
            );
            for i in 0..2 {
                (pre_slots[i] as *mut usize).write(pre_fns[i]);
                (orig_slots[i] as *mut AtomicUsize).write(AtomicUsize::new(0));
            }
        }

        for i in 0..2 {
            let code = match emit_pre_hook_thunk(
                thunks[i] as u64,
                pre_slots[i] as u64,
                orig_slots[i] as u64,
            ) {
                Ok(c) => c,
                Err(e) => {
                    cleanup(base);
                    return Err(e);
                }
            };
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), thunks[i] as *mut u8, code.len());
            }
        }

        let unwind_rva = (unwind_addr - base) as u32;
        let entries = [
            IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (thunks[0] - base) as u32,
                EndAddress: (thunks[0] + PRE_HOOK_THUNK_SIZE - base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: unwind_rva,
                },
            },
            IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (thunks[1] - base) as u32,
                EndAddress: (thunks[1] + PRE_HOOK_THUNK_SIZE - base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: unwind_rva,
                },
            },
        ];

        let mut old = 0u32;
        unsafe {
            if VirtualProtect(
                base as *const c_void,
                THUNK_SLAB_PAGE,
                PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                cleanup(base);
                return Err("rt tuning: VirtualProtect(PAGE_EXECUTE_READ) failed".to_owned());
            }
            FlushInstructionCache(GetCurrentProcess(), base as *const c_void, THUNK_SLAB_PAGE);
            let tbl = table_addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            std::ptr::copy_nonoverlapping(entries.as_ptr(), tbl, entries.len());
            if !RtlAddFunctionTable(tbl, entries.len() as u32, base as u64) {
                cleanup(base);
                return Err("rt tuning: RtlAddFunctionTable failed".to_owned());
            }
        }

        Ok(Self {
            base,
            table_ptr: table_addr,
            thunks,
            orig_slots,
        })
    }

    #[inline]
    fn thunk_addr(&self, idx: usize) -> usize {
        self.thunks[idx]
    }

    #[inline]
    fn orig_slot(&self, idx: usize) -> &AtomicUsize {
        // SAFETY: `orig_slots[idx]` lives inside the owned data page for `&self`.
        unsafe { &*(self.orig_slots[idx] as *const AtomicUsize) }
    }
}

impl Drop for RtClarityThunkSlab {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: matches `RtlAddFunctionTable` and `VirtualAlloc` in `Self::new`.
        unsafe {
            let _ = RtlDeleteFunctionTable(self.table_ptr as *mut c_void);
            let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

static RT_CLARITY_THUNKS: std::sync::OnceLock<Result<RtClarityThunkSlab, String>> =
    std::sync::OnceLock::new();

extern "C" fn sr_frame_updating() {
    larp_hle::rt_clarity::on_sr_frame_update();
}

extern "C" fn sr_destroying() {
    larp_hle::rt_clarity::before_sr_destroy();
}

/// Ultra RT 2.0 ray-tracing tuning (`DropItLikeItsHot` PR #282 / sov87): detours
/// `sr_init_reset`, `sr_frame_update`, and (when Q3 guard is asked) `sr_destroy`
/// only when asked via `LARP_RT_CLARITY`, `LARP_GI_HIGH_PLUS`, `LARP_RT_Q3_NAN_GUARD=1`,
/// or `LARP_GI_ULTRA_PROBES`. Default OFF: places zero hooks unless requested.
pub fn rt_clarity(blake3_hex: &str, base: usize) {
    larp_hle::rt_clarity::read_env();
    if !larp_hle::rt_clarity::asked() {
        tracing::debug!("rt tuning: nothing asked; no hooks placed");
        return;
    }
    let Some(table) = gtavi_game_hooks(blake3_hex).and_then(|h| h.rt_clarity.as_ref()) else {
        tracing::warn!("rt tuning: no table for this build; Ultra RT 2.0 tuning inactive");
        return;
    };
    let f = &table.sr_init_reset;
    // Reuse `reflection_tiles`' existing detour at `REFLECTION_SETUP_RVA` (0x1eea9e0)
    // so both tile-list separation and Ultra RT 2.0 / `rt_clarity` run cleanly.
    let init_hook = if REFLECTION_SETUP_DETOURED.load(Ordering::Acquire)
        && f.rva == REFLECTION_SETUP_RVA
    {
        tracing::debug!(
            "rt tuning: reusing existing sr_init_reset detour at title+{:#x}",
            f.rva
        );
        Ok(())
    } else {
        // SAFETY: table verified for this exact image hash; single-threaded before title entry.
        unsafe {
            larp_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                sr_init_reset_hook as *const () as usize,
                &SR_INIT_RESET,
            )
        }
    };
    match init_hook {
        Ok(()) => {
            // SAFETY: `base` is the mapped image `table` describes.
            unsafe { larp_hle::rt_clarity::hooked(base, table) };
            let slab = match RT_CLARITY_THUNKS.get_or_init(|| {
                RtClarityThunkSlab::new([
                    sr_frame_updating as *const () as usize,
                    sr_destroying as *const () as usize,
                ])
            }) {
                Ok(slab) => Some(slab),
                Err(why) => {
                    tracing::warn!("{why}; sr_frame_update & sr_destroy hooks skipped");
                    if larp_hle::rt_clarity::q3_guard_asked() {
                        larp_hle::rt_clarity::disable_q3_guard();
                    }
                    None
                }
            };
            if let Some(slab) = slab {
                let fu = &table.sr_frame_update;
                match unsafe {
                    larp_loader::detour(
                        base + fu.rva,
                        fu.entry,
                        fu.rip_relative,
                        slab.thunk_addr(0),
                        slab.orig_slot(0),
                    )
                } {
                    Ok(()) => tracing::debug!("rt tuning: sr_frame_update at title+{:#x} hooked", fu.rva),
                    Err(e) => tracing::warn!(
                        "rt tuning: sr_frame_update at title+{:#x} not placed: {e}; timecycle ticks may revert SR tuning",
                        fu.rva
                    ),
                }
                if larp_hle::rt_clarity::q3_guard_asked() {
                    let fd = &table.sr_destroy;
                    match unsafe {
                        larp_loader::detour(
                            base + fd.rva,
                            fd.entry,
                            fd.rip_relative,
                            slab.thunk_addr(1),
                            slab.orig_slot(1),
                        )
                    } {
                        Ok(()) => tracing::debug!("rt tuning: sr_destroy at title+{:#x} hooked (Q3 double-free guard)", fd.rva),
                        Err(e) => {
                            larp_hle::rt_clarity::disable_q3_guard();
                            tracing::warn!(
                                "rt tuning: sr_destroy at title+{:#x} not placed: {e}; Q3 guard disabled to avoid double-free",
                                fd.rva
                            );
                        }
                    }
                }
            }
            tracing::info!(
                clarity = larp_hle::rt_clarity::mode().label(),
                q3_guard = larp_hle::rt_clarity::q3_guard_asked(),
                q3_probes = larp_hle::rt_clarity::q3_probes().label(),
                "rt tuning: sr_init_reset at title+{:#x} hooked (Ultra RT 2.0)",
                f.rva
            );
        }
        Err(e) => tracing::warn!("rt tuning: sr_init_reset at title+{:#x} not placed: {e}", f.rva),
    }
}

/// 5-byte prologue for population density scale wrappers:
/// `pushfq; sub rsp, 0x20` (`rsp % 16 == 0` with Win64 shadow space).
const POP_DENSITY_PROLOGUE: [u8; 5] = [
    0x9C, // pushfq (end=1)
    0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20 (end=5)
];
/// Exact Windows x64 `UNWIND_INFO` for [`POP_DENSITY_PROLOGUE`]:
/// version 1, prolog 5 bytes, 2 unwind-code slots (`4 + 2*2 = 8` bytes).
const POP_DENSITY_UNWIND_INFO: [u8; 8] = [
    0x01, 5, 2, 0x00,
    5, 0x32, // UWOP_ALLOC_SMALL(OpInfo=3 -> 0x20 bytes)
    1, 0x02, // UWOP_ALLOC_SMALL(OpInfo=0 -> 8 bytes for pushfq)
];
/// `5` prologue + `6` call [rip+orig] + `8` vmulss xmm0, xmm0, [rip+scale] +
/// `4` add rsp, 0x20 + `1` popfq + `1` ret = `25` bytes.
const POP_DENSITY_THUNK_SIZE: usize = 25;
const POP_DENSITY_THUNK_STRIDE: usize = (POP_DENSITY_THUNK_SIZE + 15) & !15;

fn emit_pop_density_thunk(
    thunk_ip: u64,
    orig_slot: u64,
    scale_slot: u64,
) -> Result<[u8; POP_DENSITY_THUNK_SIZE], String> {
    let mut out = [0xCCu8; POP_DENSITY_THUNK_SIZE];
    let mut at = 0usize;
    out[at..at + POP_DENSITY_PROLOGUE.len()].copy_from_slice(&POP_DENSITY_PROLOGUE);
    at += POP_DENSITY_PROLOGUE.len();
    at = write_thunk_rip_rel(&mut out, at, thunk_ip, &[0xFF, 0x15], orig_slot)?;
    // vmulss xmm0, xmm0, dword ptr [rip + disp32]
    at = write_thunk_rip_rel(&mut out, at, thunk_ip, &[0xC5, 0xFA, 0x59, 0x05], scale_slot)?;
    let epilog = [0x48, 0x83, 0xC4, 0x20, 0x9D, 0xC3]; // add rsp, 0x20; popfq; ret
    out[at..at + epilog.len()].copy_from_slice(&epilog);
    at += epilog.len();
    debug_assert_eq!(at, POP_DENSITY_THUNK_SIZE);
    Ok(out)
}

/// W^X 2-page `.pdata`-registered slab hosting the 5 population density scale
/// wrappers plus their atomic `orig` trampoline slots and live `f32` scale slots.
struct PopDensityThunkSlab {
    base: usize,
    table_ptr: usize,
    thunks: [usize; 5],
    orig_slots: [usize; 5],
    scale_slots: [usize; 3], // [crowd_cap, crowd, traffic]
}

// SAFETY: owned VirtualAlloc slab; mutable trampoline and scale slots are atomic.
unsafe impl Send for PopDensityThunkSlab {}
unsafe impl Sync for PopDensityThunkSlab {}

impl PopDensityThunkSlab {
    fn new() -> Result<Self, String> {
        use std::sync::atomic::AtomicU32;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
            RtlAddFunctionTable,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                THUNK_SLAB_PAGE * 2,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        if base == 0 {
            return Err("population: VirtualAlloc for .pdata thunk slab failed".to_owned());
        }
        let cleanup = |base: usize| unsafe {
            let _ = VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        };

        let data_base = base + THUNK_SLAB_PAGE;
        let unwind_addr = data_base;
        let table_addr = unwind_addr + POP_DENSITY_UNWIND_INFO.len(); // +0x08 (8-byte aligned)
        let table_bytes = 5 * std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>(); // 60 bytes
        let orig_base = (table_addr + table_bytes + 7) & !7; // 8-byte aligned (+0x48)
        let orig_slots = std::array::from_fn(|i| orig_base + i * 8);
        let scale_base = orig_base + 5 * 8; // +0x70 (4-byte aligned)
        let scale_slots = std::array::from_fn(|i| scale_base + i * 4);
        let thunks = std::array::from_fn(|i| base + i * POP_DENSITY_THUNK_STRIDE);
        // [ped_desired_scale -> crowd_cap, ped_density -> crowd, ped_scenario -> crowd,
        //  vehicle_density -> traffic, vehicle_parked -> traffic]
        const SCALE_MAP: [usize; 5] = [0, 1, 1, 2, 2];

        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0xCC, THUNK_SLAB_PAGE);
            std::ptr::copy_nonoverlapping(
                POP_DENSITY_UNWIND_INFO.as_ptr(),
                unwind_addr as *mut u8,
                POP_DENSITY_UNWIND_INFO.len(),
            );
            for &slot in &orig_slots {
                (slot as *mut AtomicUsize).write(AtomicUsize::new(0));
            }
            for &slot in &scale_slots {
                (slot as *mut AtomicU32).write(AtomicU32::new(1.0_f32.to_bits()));
            }
        }

        let unwind_rva = (unwind_addr - base) as u32;
        let mut entries = [IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: 0,
            EndAddress: 0,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                UnwindInfoAddress: unwind_rva,
            },
        }; 5];

        for i in 0..5 {
            let code = match emit_pop_density_thunk(
                thunks[i] as u64,
                orig_slots[i] as u64,
                scale_slots[SCALE_MAP[i]] as u64,
            ) {
                Ok(c) => c,
                Err(e) => {
                    cleanup(base);
                    return Err(e);
                }
            };
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), thunks[i] as *mut u8, code.len());
            }
            entries[i] = IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: (thunks[i] - base) as u32,
                EndAddress: (thunks[i] + POP_DENSITY_THUNK_SIZE - base) as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindInfoAddress: unwind_rva,
                },
            };
        }

        let mut old = 0u32;
        unsafe {
            if VirtualProtect(
                base as *const c_void,
                THUNK_SLAB_PAGE,
                PAGE_EXECUTE_READ,
                &mut old,
            ) == 0
            {
                cleanup(base);
                return Err("population: VirtualProtect(PAGE_EXECUTE_READ) failed".to_owned());
            }
            FlushInstructionCache(GetCurrentProcess(), base as *const c_void, THUNK_SLAB_PAGE);
            let tbl = table_addr as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
            std::ptr::copy_nonoverlapping(entries.as_ptr(), tbl, entries.len());
            if !RtlAddFunctionTable(tbl, entries.len() as u32, base as u64) {
                cleanup(base);
                return Err("population: RtlAddFunctionTable failed".to_owned());
            }
        }

        Ok(Self {
            base,
            table_ptr: table_addr,
            thunks,
            orig_slots,
            scale_slots,
        })
    }

    #[inline]
    fn thunk_addr(&self, idx: usize) -> usize {
        self.thunks[idx]
    }

    #[inline]
    fn orig_slot(&self, idx: usize) -> &AtomicUsize {
        // SAFETY: `orig_slots[idx]` lives inside the owned data page for `&self`.
        unsafe { &*(self.orig_slots[idx] as *const AtomicUsize) }
    }

    #[inline]
    fn scale_slot(&self, idx: usize) -> &std::sync::atomic::AtomicU32 {
        // SAFETY: `scale_slots[idx]` lives inside the owned data page for `&self`.
        unsafe { &*(self.scale_slots[idx] as *const std::sync::atomic::AtomicU32) }
    }
}

impl Drop for PopDensityThunkSlab {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: matches `RtlAddFunctionTable` and `VirtualAlloc` in `Self::new`.
        unsafe {
            let _ = RtlDeleteFunctionTable(self.table_ptr as *mut c_void);
            let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

static POP_DENSITY_THUNKS: std::sync::OnceLock<Result<PopDensityThunkSlab, String>> =
    std::sync::OnceLock::new();

/// Detours the title's population density getters so crowd/traffic sliders adjust live (`larpcity` #2563 / `vodka`).
pub fn population(blake3_hex: &str, base: usize) {
    let Some(p) = gtavi_game_hooks(blake3_hex).and_then(|h| h.population.as_ref()) else {
        tracing::warn!("hook: none for this build (population): crowd/traffic sliders do nothing");
        larp_hle::population::mark_hooked(false, false);
        return;
    };
    let slab = match POP_DENSITY_THUNKS.get_or_init(PopDensityThunkSlab::new) {
        Ok(slab) => slab,
        Err(why) => {
            tracing::warn!("hook: population .pdata thunk slab failed ({why}); sliders inactive");
            larp_hle::population::mark_hooked(false, false);
            return;
        }
    };
    let place = |name: &str, f: &larp_game::hooks::Function, hook: usize, slot: &AtomicUsize| -> bool {
        // SAFETY: verified prologues in mapped image `base` before title execution starts.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, slot) } {
            Ok(()) => {
                tracing::debug!("hook: {name} at title+{:#x}", f.rva);
                true
            }
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                false
            }
        }
    };
    let crowd_specs = [
        ("ped desired scale", &p.ped_desired_scale, slab.thunk_addr(0), slab.orig_slot(0)),
        ("ped density", &p.ped_density, slab.thunk_addr(1), slab.orig_slot(1)),
        ("ped scenario density", &p.ped_scenario_density, slab.thunk_addr(2), slab.orig_slot(2)),
    ];
    let traffic_specs = [
        ("vehicle density", &p.vehicle_density, slab.thunk_addr(3), slab.orig_slot(3)),
        ("vehicle parked density", &p.vehicle_parked_density, slab.thunk_addr(4), slab.orig_slot(4)),
    ];
    let crowd_ok = crowd_specs.iter().all(|&(n, f, h, s)| place(n, f, h, s));
    let traffic_ok = traffic_specs.iter().all(|&(n, f, h, s)| place(n, f, h, s));
    if !crowd_ok {
        tracing::warn!("hook: crowd population hooks incomplete; crowd_density stays at 1.0");
    }
    if !traffic_ok {
        tracing::warn!("hook: traffic population hooks incomplete; traffic_density stays at 1.0");
    }
    larp_hle::population::mark_hooked(crowd_ok, traffic_ok);
    larp_hle::population::set_hook_targets(slab.scale_slot(0), slab.scale_slot(1), slab.scale_slot(2));
}

/// Installs the spatial audio virtual-device fallback detour (`DropItLikeItsHot` / `larpcity` v1.2.6-rc.1).
pub fn spatial_audio_init(blake3_hex: &str, base: usize) {
    let Some(spec) = gtavi_game_hooks(blake3_hex).and_then(|h| h.spatial_audio_init) else {
        return;
    };
    // SAFETY: verified prologue in mapped image `base` before title runs.
    match unsafe { larp_hle::spatial_fallback::install(base, &spec) } {
        Ok(()) => tracing::debug!("hook: spatial audio fallback at title+{:#x}", spec.init.rva),
        Err(e) => tracing::warn!("hook: spatial audio fallback at title+{:#x} not placed: {e}", spec.init.rva),
    }
}

/// Installs the default-ON visibility instance-list (`add` + `add_batch` +
/// 5,500-slot batch table), proactive `+0x31F50` loading-screen race guard,
/// clean-room `WL3-A2..A4` guards (`FN2-P0.7`), `0x116_5F8F` pre-free reverb
/// teardown (`FN2-AUD.4`), and `0x221_59F0` `WM_ENTERSIZEMOVE` watchdog
/// heartbeat (`FN2-P0.9`). Called right after `subrender::recording_threads`
/// finishes so relocated `marks[]` are picked up.
pub fn install_instance_list_guard(hash: &str, base: usize, size_of_image: usize) {
    crate::instance_list::install(hash, base, size_of_image);
    crate::loading_frame::install(hash, base, size_of_image);
    crate::wl3_guards::install(hash, base, size_of_image);
    // SAFETY: mapped retail title image `base`; runs before title threads start.
    if let Err(e) = unsafe { crate::reverb_free::install(hash, base) } {
        tracing::warn!("{e}");
    }
    if gtavi_hook_profile(hash).is_some() {
        let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
        if let Some(entry) = db.get(larp_loader::larp_titledb::SymbolId::WatchdogHeartbeat) {
            let rva = entry.rva as usize;
            let len = entry.mask_byte_len();
            if rva.saturating_add(len) <= size_of_image {
                // SAFETY: bounds checked against `size_of_image` of the mapped title image.
                match unsafe { db.verify_prologue(base, entry) } {
                    Ok(_) => {
                        larp_hle::modules::lifecycle::register_watchdog_heartbeat(base + rva);
                        tracing::info!(
                            site = format_args!("title+{rva:#x}"),
                            "lifecycle: registered WM_ENTERSIZEMOVE watchdog heartbeat"
                        );
                    }
                    Err(e) => tracing::warn!(
                        site = format_args!("title+{rva:#x}"),
                        "lifecycle: watchdog heartbeat prologue mismatch; skipped: {e}"
                    ),
                }
            }
        }
    }
}

#[cfg(test)]
mod fence_wait_tests {
    use super::fence_reached;

    #[test]
    fn fence_wait_uses_the_titles_wrapping_comparison() {
        assert!(fence_reached(42, 42));
        assert!(!fence_reached(41, 42));
        assert!(fence_reached(1, u64::MAX - 1));
        assert!(!fence_reached(0x0080_0000_0000_0000, 0));
    }

    #[test]
    fn level_pace_job_count_matches_scaled_limit_exactly() {
        use super::{MIP_JOB_BYTES, MIP_JOB_ENTRIES_OFF, MIP_JOB_FRESH_OFF, build_paced_job, paced_job_count};
        use larp_hle::mips::level_pace;

        for q in level_pace::MIN..=level_pace::FULL {
            for limit in [1u32, 2, 3, 4, 5, 8, 10, 16, 32, 127, 128, 512, 1536] {
                let cap = level_pace::scaled(limit as usize, q) as u32;
                assert!(paced_job_count(cap.saturating_sub(1), q) < limit, "q={q} limit={limit} cap={cap}");
                assert!(paced_job_count(cap, q) >= limit, "q={q} limit={limit} cap={cap}");
            }
        }
        let mut job = [0xA5u8; MIP_JOB_BYTES];
        job[MIP_JOB_ENTRIES_OFF..MIP_JOB_ENTRIES_OFF + 4].copy_from_slice(&10u32.to_le_bytes());
        job[MIP_JOB_FRESH_OFF..MIP_JOB_FRESH_OFF + 4].copy_from_slice(&4u32.to_le_bytes());
        let orig = job;
        // SAFETY: `job` is a valid 0x94-byte test buffer.
        let copy = unsafe { build_paced_job(job.as_ptr() as usize, 2) };
        assert_eq!(job, orig, "original title job memory must remain untouched");
        assert_eq!(u32::from_le_bytes(copy[MIP_JOB_ENTRIES_OFF..MIP_JOB_ENTRIES_OFF + 4].try_into().unwrap()), 20);
        assert_eq!(u32::from_le_bytes(copy[MIP_JOB_FRESH_OFF..MIP_JOB_FRESH_OFF + 4].try_into().unwrap()), 8);
    }

    #[test]
    fn upscaler_override_enables_only_when_both_detours_succeed() {
        use super::{AtomicBool, AtomicUsize, Ordering, RETAIL_1_0_2_1_BLAKE3, UpscalerHook, place_upscaler_mode};
        let mode = larp_game::hooks::hooks(RETAIL_1_0_2_1_BLAKE3)
            .and_then(|h| h.upscaler_mode)
            .expect("1.0.2.1 upscaler_mode");
        let (r_orig, p_orig) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let flag = AtomicBool::new(false);

        let err = place_upscaler_mode(0x1000, &mode, 1, 2, &r_orig, &p_orig, &flag, |_, f, _, o| {
            if f.rva == mode.pick.rva {
                Err("pick failed")
            } else {
                o.store(0x100, Ordering::Release);
                Ok(())
            }
        });
        assert_eq!(err, Err((UpscalerHook::Pick, "pick failed")));
        assert!(!flag.load(Ordering::Acquire));

        flag.store(true, Ordering::Relaxed);
        let mut calls = 0;
        let err = place_upscaler_mode(0x1000, &mode, 1, 2, &r_orig, &p_orig, &flag, |_, _, _, _| {
            calls += 1;
            Err("render failed")
        });
        assert_eq!(err, Err((UpscalerHook::RenderSize, "render failed")));
        assert_eq!(calls, 1);
        assert!(!flag.load(Ordering::Acquire));

        assert!(place_upscaler_mode(0x1000, &mode, 1, 2, &r_orig, &p_orig, &flag, |_, _, _, _| Ok::<_, &str>(())).is_ok());
        assert!(flag.load(Ordering::Acquire));
    }

    #[test]
    fn mouse_turn_limit_window_wraps_cleanly_and_stub_matches_encoding() {
        use super::{
            RECENT_MOUSE_TURN_FRAMES, TURN_LIMIT_JA_BYTES, TURN_LIMIT_SITE_RVA, build_turn_limit_stub,
            ja_rel32_target, mouse_turn_recent, parse_mouse_turn_free,
        };
        assert!(parse_mouse_turn_free(None, None));
        assert!(parse_mouse_turn_free(None, Some("1")));
        assert!(!parse_mouse_turn_free(Some("1"), None));
        assert!(!parse_mouse_turn_free(None, Some("0")));
        assert!(!parse_mouse_turn_free(None, Some("off")));

        assert!(!mouse_turn_recent(0, 0));
        let last_max = u64::from(u32::MAX) + 1;
        assert!(mouse_turn_recent(u32::MAX, last_max));
        assert!(mouse_turn_recent(0, last_max));
        assert!(mouse_turn_recent(RECENT_MOUSE_TURN_FRAMES - 1, last_max));
        assert!(!mouse_turn_recent(RECENT_MOUSE_TURN_FRAMES, last_max));

        let site = 0x1_4000_0000usize + TURN_LIMIT_SITE_RVA;
        assert_eq!(ja_rel32_target(site, TURN_LIMIT_JA_BYTES), Some(0x1_4000_0000 + 0x87_5600));
        let stub = build_turn_limit_stub(0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(stub.len(), 44);
        assert_eq!(u64::from_le_bytes(stub[4..12].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(u64::from_le_bytes(stub[36..44].try_into().unwrap()), 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(stub[24], 0xC3);
        assert_eq!(&stub[30..36], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn own_sizes_round_up_to_16_px_grid_preserving_return_value() {
        use std::sync::atomic::AtomicUsize;
        use super::{OWN_SIZE_GRID, own_side_on_grid, own_size_on_grid};
        extern "system" fn two_thirds(own: usize, w: *mut i32, h: *mut i32, out_w: i32, out_h: i32) -> usize {
            assert_eq!(own, 7);
            unsafe {
                w.write((out_w as f32 * f32::from_bits(0x3F2A_AAAB)) as i32);
                h.write((out_h as f32 * f32::from_bits(0x3F2A_AAAB)) as i32);
            }
            0xDEAD_BEEF
        }
        let orig = AtomicUsize::new(two_thirds as *const () as usize);
        for (out, want) in [
            ((2560, 1440), (1712, 960)),
            ((3440, 1440), (2304, 960)),
            ((3840, 2160), (2560, 1440)),
            ((1920, 1080), (1280, 720)),
            ((1600, 900), (1072, 608)),
        ] {
            let (mut w, mut h) = (0, 0);
            let res = own_size_on_grid(&orig, 7, &mut w, &mut h, out.0, out.1);
            assert_eq!(res, 0xDEAD_BEEF);
            assert_eq!((w, h), want);
        }
        for output in 640..=7680 {
            let asked = (output as f32 * f32::from_bits(0x3F2A_AAAB)) as i32;
            let side = own_side_on_grid(asked, output);
            assert!(side >= asked && side < asked + OWN_SIZE_GRID && side <= output);
            assert_eq!(side % OWN_SIZE_GRID, 0);
            assert_eq!(own_side_on_grid(output, output), output);
        }
    }

    #[test]
    fn grc_flush_relay_mode_and_titledb_resolution() {
        use super::{FlushRelayMode, flush_relay_mode_from};
        use larp_loader::larp_titledb::rvadb::recomp::render as recomp_rvadb;
        use larp_loader::larp_titledb::{SymbolId, TitleDb};

        // Step B paired default-ON (all unset -> Native); any `=0` kill-switch -> Off.
        assert_eq!(flush_relay_mode_from(None, None, None, None), FlushRelayMode::Native);
        assert_eq!(flush_relay_mode_from(Some("0"), Some("0"), None, None), FlushRelayMode::Off);
        assert_eq!(flush_relay_mode_from(None, Some("0"), None, None), FlushRelayMode::Off);
        assert_eq!(flush_relay_mode_from(None, None, Some("0"), None), FlushRelayMode::Off);
        assert_eq!(flush_relay_mode_from(None, None, None, Some("0")), FlushRelayMode::Off);
        // `LARP_VERIFY_FLUSH=1` always wins regardless of native/direct/dense flags.
        assert_eq!(flush_relay_mode_from(Some("1"), None, None, None), FlushRelayMode::Verify);
        assert_eq!(flush_relay_mode_from(Some("1"), Some("1"), Some("1"), Some("1")), FlushRelayMode::Verify);
        assert_eq!(flush_relay_mode_from(Some("1"), Some("0"), Some("0"), Some("0")), FlushRelayMode::Verify);
        // Explicit `LARP_NATIVE_GRC_FLUSH=1` still arms relays cleanly.
        assert_eq!(flush_relay_mode_from(None, Some("1"), None, None), FlushRelayMode::Native);
        assert_eq!(flush_relay_mode_from(None, Some("1"), Some("0"), None), FlushRelayMode::Native);

        assert_ne!(recomp_rvadb::GFX_PRE_BIND_RVA, 0);
        assert_ne!(recomp_rvadb::CMP_PRE_BIND_RVA, 0);

        // Native flush relays prefer chained `larp-recomp::render` fallbacks over raw guest RAGE.
        assert_eq!(super::select_native_fallback(0x1234, 0x5678), (0x1234, true));
        assert_eq!(super::select_native_fallback(0, 0x5678), (0x5678, false));

        let db = TitleDb::retail_1_0_2_1();
        for id in [
            SymbolId::TableFillGfx,
            SymbolId::TableFillCompute,
            SymbolId::GrcFlushDrawState,
            SymbolId::GrcFlushDrawBindings,
            SymbolId::GrcFlushComputeWide,
            SymbolId::GrcFlushComputeNarrow,
        ] {
            assert!(db.get(id).is_some(), "missing TitleDb symbol {id:?}");
        }
    }

    #[test]
    fn pdata_rt_clarity_and_population_thunks_decode_unwind_and_execute() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        use super::{
            POP_DENSITY_THUNK_SIZE, PRE_HOOK_THUNK_SIZE, PopDensityThunkSlab, RtClarityThunkSlab,
        };

        static PRE_HITS: AtomicU32 = AtomicU32::new(0);
        extern "C" fn pre0() {
            PRE_HITS.fetch_add(1, Ordering::Relaxed);
        }
        extern "C" fn pre1() {
            PRE_HITS.fetch_add(10, Ordering::Relaxed);
        }
        extern "system" fn sample_orig(a: u64, b: f32, c: u64) -> u64 {
            a.wrapping_add(b.to_bits() as u64).wrapping_add(c * 7)
        }

        let rt_slab = RtClarityThunkSlab::new([
            pre0 as *const () as usize,
            pre1 as *const () as usize,
        ])
        .expect("create .pdata rt_clarity thunk slab");

        for idx in 0..2 {
            let addr = rt_slab.thunk_addr(idx);
            let code = unsafe { std::slice::from_raw_parts(addr as *const u8, PRE_HOOK_THUNK_SIZE) };
            let mut dec = iced_x86::Decoder::with_ip(64, code, addr as u64, iced_x86::DecoderOptions::NONE);
            let mut count = 0usize;
            while dec.can_decode() {
                let insn = dec.decode();
                assert!(!insn.is_invalid());
                count += 1;
            }
            assert!(count >= 25);
            let mut img_base = 0u64;
            let rf = unsafe { RtlLookupFunctionEntry(addr as u64, &mut img_base, std::ptr::null_mut()) };
            assert!(!rf.is_null(), "rt_clarity thunk {idx} missing .pdata");
            assert_eq!(img_base, rt_slab.base as u64);
            rt_slab.orig_slot(idx).store(sample_orig as *const () as usize, Ordering::Release);
        }

        let f0: extern "system" fn(u64, f32, u64) -> u64 =
            unsafe { std::mem::transmute(rt_slab.thunk_addr(0)) };
        let f1: extern "system" fn(u64, f32, u64) -> u64 =
            unsafe { std::mem::transmute(rt_slab.thunk_addr(1)) };
        assert_eq!(f0(13, 2.5, 9), sample_orig(13, 2.5, 9));
        assert_eq!(f1(21, -4.25, 3), sample_orig(21, -4.25, 3));
        assert_eq!(PRE_HITS.load(Ordering::Relaxed), 11);

        let rt_addr0 = rt_slab.thunk_addr(0);
        drop(rt_slab);
        let mut after_base = 0u64;
        assert!(unsafe { RtlLookupFunctionEntry(rt_addr0 as u64, &mut after_base, std::ptr::null_mut()) }.is_null());

        extern "system" fn base_density(x: u64) -> f32 {
            (x as f32) * 0.5
        }
        let pop_slab = PopDensityThunkSlab::new().expect("create .pdata population thunk slab");
        for idx in 0..5 {
            let addr = pop_slab.thunk_addr(idx);
            let code = unsafe { std::slice::from_raw_parts(addr as *const u8, POP_DENSITY_THUNK_SIZE) };
            let mut dec = iced_x86::Decoder::with_ip(64, code, addr as u64, iced_x86::DecoderOptions::NONE);
            let mut mnemonics = Vec::new();
            while dec.can_decode() {
                let insn = dec.decode();
                assert!(!insn.is_invalid());
                mnemonics.push(insn.mnemonic());
            }
            assert_eq!(
                mnemonics,
                vec![
                    iced_x86::Mnemonic::Pushfq,
                    iced_x86::Mnemonic::Sub,
                    iced_x86::Mnemonic::Call,
                    iced_x86::Mnemonic::Vmulss,
                    iced_x86::Mnemonic::Add,
                    iced_x86::Mnemonic::Popfq,
                    iced_x86::Mnemonic::Ret,
                ]
            );
            let mut img_base = 0u64;
            let rf = unsafe { RtlLookupFunctionEntry(addr as u64, &mut img_base, std::ptr::null_mut()) };
            assert!(!rf.is_null(), "population thunk {idx} missing .pdata");
            assert_eq!(img_base, pop_slab.base as u64);
            pop_slab.orig_slot(idx).store(base_density as *const () as usize, Ordering::Release);
        }

        if std::is_x86_feature_detected!("avx") {
            let p_cap: extern "system" fn(u64) -> f32 = unsafe { std::mem::transmute(pop_slab.thunk_addr(0)) };
            let p_crowd: extern "system" fn(u64) -> f32 = unsafe { std::mem::transmute(pop_slab.thunk_addr(1)) };
            let p_veh: extern "system" fn(u64) -> f32 = unsafe { std::mem::transmute(pop_slab.thunk_addr(3)) };
            assert_eq!(p_cap(4), 2.0);
            pop_slab.scale_slot(0).store(0.5_f32.to_bits(), Ordering::Release);
            pop_slab.scale_slot(1).store(1.5_f32.to_bits(), Ordering::Release);
            pop_slab.scale_slot(2).store(0.25_f32.to_bits(), Ordering::Release);
            assert_eq!(p_cap(4), 1.0);
            assert_eq!(p_crowd(4), 3.0);
            assert_eq!(p_veh(8), 1.0);
        }

        let pop_addr0 = pop_slab.thunk_addr(0);
        drop(pop_slab);
        assert!(unsafe { RtlLookupFunctionEntry(pop_addr0 as u64, &mut after_base, std::ptr::null_mut()) }.is_null());
    }

    #[test]
    fn title_profile_seam_gates_gtavi_hooks_and_skips_other_scarlett_titles() {
        use larp_title_api::TitleProfile;

        let retail_hex = larp_title_gtavi::hooks::RETAIL_1_0_2_1_BLAKE3;
        let other_hex = "1111111111111111111111111111111111111111111111111111111111111111";

        let gtavi = super::gtavi_hook_profile(retail_hex)
            .expect("retail 1.0.2.1 digest must resolve GtaViProfile");
        assert!(gtavi.hook_spec(retail_hex, "settings_copy_site").is_some());
        assert!(gtavi.hook_spec(&retail_hex.to_uppercase(), "frame_ahead_wait").is_some());
        assert!(super::gtavi_game_hooks(retail_hex).is_some());

        // Non-GTA-VI Scarlett digest installs zero GTA VI detours through the seam.
        assert!(super::matched_title_profile(other_hex).is_none());
        assert!(super::gtavi_hook_profile(other_hex).is_none());
        assert!(super::gtavi_game_hooks(other_hex).is_none());
        assert!(gtavi.hook_spec(other_hex, "settings_copy_site").is_none());
    }
}
