//! Off-thread pre-zeroed transient mip read buffer pool (`W8C-4` #2, ported from
//! `37-legend ef1bfef` + `82e0179`, GPL-3.0-or-later), with `cardmem`-driven
//! pressure shrinking (`W10C-3`, ported from `VIBox/VIBox` `17d844bd`,
//! GPL-3.0-or-later; scratch-pool release rule after `Delusion Native Trial`
//! 9.58, `2.0.0-experimental.3.rc.1+native.9.82`, `docs/experimental-3.md`).
//!
//! Keeps up to 4 × 4 MiB (16 MiB) zero-filled buffers recycled & zeroed on a
//! dedicated `BELOW_NORMAL` background thread so `mips::Memory::zeroed(len)`
//! pops a pre-faulted, already-zeroed buffer in ~20 ns instead of suffering
//! multi-ms OS zero-page fault storms during streaming bursts (`28.7 ms -> 0.027 ms`).
//!
//! Controlled by `LARP_MIP_POOL_PRESSURE` (default ON; `0`/`off`/`false`/`no`
//! disables): frees idle slabs after 15 s (2 s and quarter cap = 1 slab / 4 MiB
//! within two `cardmem` reserves of `target`), and empties the pool past
//! `used + reserve > target`. All slab deallocations happen outside the pool lock.

use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Maximum pooled buffer size (4 MiB per slot; larger allocations fall back to heap).
pub(super) const POOL_BUF_CAP: usize = 4 << 20;
/// Maximum retained buffers (4 × 4 MiB = 16 MiB cap on <= 24 GiB RAM hosts;
/// 8 × 4 MiB = 32 MiB on >= 28 GiB RAM hosts, `W15C-6`).
const POOL_SLOTS_LOW_RAM: usize = 4;
const POOL_SLOTS: usize = 8;
const HIGH_RAM_BYTES: u64 = 28 << 30;
/// Idle timeout under calm VRAM headroom (`15 s`).
const CALM_IDLE_MS: u64 = 15_000;
/// Idle timeout within two `cardmem` reserves of `target` (`2 s`).
const NEAR_IDLE_MS: u64 = 2_000;
/// Background wakeup cadence while ready slabs sit idle and pressure shrinking is active.
const PRESSURE_POLL: Duration = Duration::from_secs(1);

fn max_slots_for_ram(total_bytes: Option<u64>) -> usize {
    if total_bytes.is_some_and(|b| b >= HIGH_RAM_BYTES) {
        POOL_SLOTS
    } else {
        POOL_SLOTS_LOW_RAM
    }
}

fn ram_pool_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| max_slots_for_ram(crate::host::total_physical_ram()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PoolPolicy {
    max_slots: usize,
    idle_ms: u64,
}

impl PoolPolicy {
    fn fixed(cap: usize) -> Self { Self { max_slots: cap, idle_ms: u64::MAX } }
    fn calm(cap: usize) -> Self { Self { max_slots: cap, idle_ms: CALM_IDLE_MS } }
    fn near(cap: usize) -> Self { Self { max_slots: (cap / 4).max(1), idle_ms: NEAR_IDLE_MS } }
    const PAST: Self = Self { max_slots: 0, idle_ms: 0 };
}

fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// `LARP_MIP_POOL_PRESSURE` (default ON; `0`/`off`/`false`/`no` disables).
fn pressure_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_MIP_POOL_PRESSURE").ok().as_deref()))
}

/// Computes the pool's retention policy from `cardmem`'s `(used, target, reserve)`
/// figures (`None` when no budget is reported yet: keep full cap with 15 s idle trim).
fn pool_policy(figures: Option<(u64, u64, u64)>, cap: usize) -> PoolPolicy {
    let Some((used, target, reserve)) = figures else {
        return PoolPolicy::calm(cap);
    };
    if used.saturating_add(reserve) > target {
        PoolPolicy::PAST
    } else if used.saturating_add(reserve.saturating_mul(2)) > target {
        PoolPolicy::near(cap)
    } else {
        PoolPolicy::calm(cap)
    }
}

fn current_policy() -> PoolPolicy {
    let cap = ram_pool_slots();
    if !pressure_enabled() {
        return PoolPolicy::fixed(cap);
    }
    let figures = crate::cardmem::cached_figures()
        .filter(|f| f.budget != 0)
        .map(|f| (f.used, f.target(), f.reserve()));
    pool_policy(figures, cap)
}

fn pool_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

struct Pool {
    state: Mutex<PoolState>,
    wake_zeroer: Condvar,
}

struct PoolState {
    ready: Vec<(Box<[u8]>, u64)>,
    dirty: Vec<Box<[u8]>>,
    primed: usize,
    limit: usize,
}

impl PoolState {
    fn new() -> Self {
        Self {
            ready: Vec::with_capacity(POOL_SLOTS),
            dirty: Vec::with_capacity(POOL_SLOTS),
            primed: 0,
            limit: POOL_SLOTS,
        }
    }

    /// Updates `limit` and drains expired or excess slabs into `dropped` so the
    /// caller frees them outside the pool lock.
    fn relax(&mut self, now_ms: u64, policy: PoolPolicy, dropped: &mut Vec<Box<[u8]>>) {
        self.limit = policy.max_slots.min(POOL_SLOTS);
        if policy.idle_ms != u64::MAX {
            let mut i = 0;
            while i < self.ready.len() {
                if now_ms.saturating_sub(self.ready[i].1) >= policy.idle_ms {
                    dropped.push(self.ready.remove(i).0);
                } else {
                    i += 1;
                }
            }
        }
        while self.ready.len() > self.limit {
            // Drop the oldest ready slab first so the hottest LIFO slab stays warm.
            dropped.push(self.ready.remove(0).0);
        }
        while self.ready.len() + self.dirty.len() > self.limit {
            let Some(buf) = self.dirty.pop() else { break };
            dropped.push(buf);
        }
    }

    /// Stores a newly zeroed slab if `ready` is below `limit` (displacing an
    /// unzeroed `dirty` slab first so zeroing work is not wasted); otherwise
    /// moves `buf` into `dropped`.
    fn store_ready(&mut self, buf: Box<[u8]>, now_ms: u64, dropped: &mut Vec<Box<[u8]>>) {
        if self.ready.len() < self.limit {
            self.ready.push((buf, now_ms));
            while self.ready.len() + self.dirty.len() > self.limit {
                let Some(extra) = self.dirty.pop() else { break };
                dropped.push(extra);
            }
        } else {
            dropped.push(buf);
        }
    }
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let p = Pool { state: Mutex::new(PoolState::new()), wake_zeroer: Condvar::new() };
        let _ = std::thread::Builder::new().name("larp-mips-zero".into()).spawn(zeroer_loop);
        p
    })
}

fn zeroer_loop() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let p = pool();
    let mut dropped = Vec::new();
    loop {
        dropped.clear();
        enum Work {
            Zero(Box<[u8]>),
            Prime,
            Yield,
        }
        let work = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            let policy = current_policy();
            let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
            st.relax(now, policy, &mut dropped);
            if let Some(buf) = st.dirty.pop() {
                Work::Zero(buf)
            } else if st.primed < st.limit && st.ready.len() < st.limit {
                st.primed += 1;
                Work::Prime
            } else if !dropped.is_empty() {
                Work::Yield
            } else if pressure_enabled() && !st.ready.is_empty() {
                drop(p.wake_zeroer.wait_timeout(st, PRESSURE_POLL));
                continue;
            } else {
                drop(p.wake_zeroer.wait(st));
                continue;
            }
        };
        // Free drained slabs outside the pool lock before touching memory.
        dropped.clear();
        let ready_buf = match work {
            Work::Zero(mut buf) => {
                buf.fill(0);
                buf
            }
            Work::Prime => vec![0u8; POOL_BUF_CAP].into_boxed_slice(),
            Work::Yield => continue,
        };
        let policy = current_policy();
        let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
        {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            st.relax(now, policy, &mut dropped);
            st.store_ready(ready_buf, now, &mut dropped);
        }
    }
}

/// Acquires a zeroed buffer of at least `len` bytes. Returns `(ptr, logical_len, backing_cap)`
/// where `backing_cap == POOL_BUF_CAP` for pooled buffers (returned via [`release`]) or
/// `backing_cap == len` for unpooled direct heap allocations.
pub(super) fn acquire(len: usize) -> (*mut u8, usize, usize) {
    if len <= POOL_BUF_CAP {
        let p = pool();
        let (popped, allow_prime) = {
            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.ready.pop().map(|(buf, _)| buf), st.limit > 0)
        };
        if let Some(buf) = popped {
            let cap = buf.len();
            let raw = Box::into_raw(buf).cast::<u8>();
            return (raw, len, cap);
        }
        // Pool momentarily empty: allocate a full `POOL_BUF_CAP` slab if `len >= 256 KiB`
        // and the pool is allowed to retain slabs (re-checking policy if `limit` was 0 so
        // recovery after pressure resumes recycling without waking the zeroer while idle).
        if len >= (256 << 10) && (allow_prime || current_policy().max_slots > 0) {
            let buf = vec![0u8; POOL_BUF_CAP].into_boxed_slice();
            let raw = Box::into_raw(buf).cast::<u8>();
            return (raw, len, POOL_BUF_CAP);
        }
    }
    let buf = vec![0u8; len].into_boxed_slice();
    let raw = Box::into_raw(buf).cast::<u8>();
    (raw, len, len)
}

/// Releases a buffer acquired via [`acquire`], recycling `POOL_BUF_CAP` slabs to the
/// off-thread zeroer up to the current pressure-adjusted slot limit.
///
/// # Safety
/// `(ptr, cap)` must have been returned by [`acquire`] and must not be used afterwards.
pub(super) unsafe fn release(ptr: *mut u8, cap: usize) {
    // SAFETY: reconstructs the exact boxed slice allocated by `acquire`.
    let buf = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, cap)) };
    let mut dropped = Vec::new();
    if cap == POOL_BUF_CAP {
        let p = pool();
        let policy = current_policy();
        let now = if policy.idle_ms != u64::MAX { pool_ms() } else { 0 };
        let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        st.relax(now, policy, &mut dropped);
        if st.ready.len() + st.dirty.len() < st.limit {
            st.dirty.push(buf);
            p.wake_zeroer.notify_one();
            drop(st);
            drop(dropped);
            return;
        }
        drop(st);
    }
    drop(dropped);
    drop(buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stub_slab(tag: u8) -> Box<[u8]> {
        vec![tag; 16].into_boxed_slice()
    }

    #[test]
    fn pressure_kill_switch_defaults_on_and_policy_tracks_cardmem_figures() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));

        const MB: u64 = 1 << 20;
        let (target, reserve) = (10_000 * MB, 600 * MB);
        assert_eq!(max_slots_for_ram(Some(16 << 30)), 4);
        assert_eq!(max_slots_for_ram(Some(32 << 30)), 8);
        assert_eq!(max_slots_for_ram(None), 4);
        assert_eq!(pool_policy(None, 4), PoolPolicy::calm(4));
        assert_eq!(pool_policy(Some((5_000 * MB, target, reserve)), 4), PoolPolicy::calm(4));
        assert_eq!(pool_policy(Some((target - 2 * reserve, target, reserve)), 4), PoolPolicy::calm(4));
        assert_eq!(pool_policy(Some((target - 2 * reserve + 1, target, reserve)), 4), PoolPolicy::near(4));
        assert_eq!(pool_policy(Some((target - reserve, target, reserve)), 4), PoolPolicy::near(4));
        assert_eq!(pool_policy(Some((target - reserve + 1, target, reserve)), 4), PoolPolicy::PAST);
        assert_eq!(PoolPolicy::calm(4).max_slots, 4);
        assert_eq!(PoolPolicy::near(4).max_slots, 1);
        assert_eq!(PoolPolicy::calm(8).max_slots, 8);
        assert_eq!(PoolPolicy::near(8).max_slots, 2);
        assert_eq!(PoolPolicy::PAST.max_slots, 0);
    }

    #[test]
    fn relax_evicts_idle_and_excess_slabs_and_recovers_after_pressure() {
        let mut st = PoolState::new();
        let mut dropped = Vec::new();
        st.ready.push((stub_slab(1), 100));
        st.ready.push((stub_slab(2), 500));
        st.ready.push((stub_slab(3), 1_200));
        st.dirty.push(stub_slab(4));

        // Near target (limit 1, idle 2 s): keeps the newest ready slab (3) and drops older ready slabs plus the dirty slab.
        st.relax(1_500, PoolPolicy::near(4), &mut dropped);
        assert_eq!(st.limit, 1);
        assert_eq!(st.dirty.len(), 0);
        assert_eq!(st.ready.len(), 1);
        assert_eq!(st.ready[0].0[0], 3);
        assert_eq!(dropped.len(), 3);
        dropped.clear();

        // Once idle for >= 2 s, the last ready slab is drained.
        st.relax(3_200, PoolPolicy::near(4), &mut dropped);
        assert!(st.ready.is_empty());
        assert_eq!(dropped.len(), 1);
        dropped.clear();

        // Past target empties immediately and refuses storing newly zeroed slabs.
        st.ready.push((stub_slab(5), 3_200));
        st.relax(3_200, PoolPolicy::PAST, &mut dropped);
        assert_eq!(st.limit, 0);
        assert!(st.ready.is_empty());
        assert_eq!(dropped.len(), 1);
        dropped.clear();
        st.store_ready(stub_slab(6), 3_200, &mut dropped);
        assert!(st.ready.is_empty());
        assert_eq!(dropped.len(), 1);
        dropped.clear();

        // Fixed mode (kill-switch off) restores full cap and ignores idle age.
        st.relax(u64::MAX / 2, PoolPolicy::fixed(POOL_SLOTS), &mut dropped);
        assert_eq!(st.limit, POOL_SLOTS);
        st.store_ready(stub_slab(7), 0, &mut dropped);
        st.dirty.push(stub_slab(8));
        st.relax(u64::MAX / 2, PoolPolicy::fixed(POOL_SLOTS), &mut dropped);
        assert_eq!(st.ready.len(), 1);
        assert_eq!(st.dirty.len(), 1);
        assert!(dropped.is_empty());
    }

    #[test]
    fn pooled_acquire_and_release_recycles_zeroed_buffers() {
        let (ptr, len, cap) = acquire(512 << 10);
        assert_eq!(len, 512 << 10);
        assert_eq!(cap, POOL_BUF_CAP);
        unsafe {
            let s = std::slice::from_raw_parts_mut(ptr, len);
            assert!(s.iter().all(|&b| b == 0));
            s.fill(0x5A);
            release(ptr, cap);
        }
        // Wait briefly for the zeroer thread to zero and publish the slab back.
        std::thread::sleep(std::time::Duration::from_millis(30));
        let (ptr2, len2, cap2) = acquire(128 << 10);
        assert_eq!(len2, 128 << 10);
        unsafe {
            let s = std::slice::from_raw_parts(ptr2, len2);
            assert!(s.iter().all(|&b| b == 0));
            release(ptr2, cap2);
        }
    }
}
