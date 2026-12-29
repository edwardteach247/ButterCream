//! WDDM per-priority evicted-VRAM telemetry (`A-07`, `02-larpcity #1586`) and
//! non-`fetch_back` unshown-texture trim policy (`WL-A13`, `09-darner 52dcea8b`/`cc8148b6`).
//!
//! When local VRAM fills up, WDDM silently demotes allocations into system RAM
//! and may leave them paged out even after VRAM headroom returns; DXGI's local
//! usage figures do not surface those demoted bytes.
//!
//! - **Telemetry (`A-07`):** Dynamically resolves `gdi32!D3DKMTQueryStatistics`
//!   (`D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP` / `LOCAL`, exact `0x328`-byte
//!   x64 ABI) to read WDDM's exact per-priority `Demoted[0..5]` byte counts across
//!   all GPU vendors. Skips Wine and UMA/APU adapters, and returns `None` cleanly
//!   if the export is absent or returns a negative `NTSTATUS`.
//! - **Unshown-texture trim policy (`WL-A13`):** **NEVER** performs active-heap
//!   `fetch_back` (`09-darner 439db16b` self-reverted `dadeba34` after 2/4 NVIDIA
//!   TDRs and 45 s 2× slowdowns). Instead, while WDDM spill `> 0` and local VRAM
//!   exceeds `75%` of budget, steps an extra unshown-texture free-space demand up
//!   by `256 MiB` every `12 s` up to `1 GiB` (capped at `budget / 8` on small GPUs),
//!   and steps back down by `256 MiB` after `10 min` with zero WDDM spill.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Exact `d3dkmthk.h` x64 `D3DKMT_QUERYSTATISTICS` layout (`0x328` = `808` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3dkmtQueryStatistics {
    kind: i32,
    luid_low: u32,
    luid_high: i32,
    _pad: u32,
    h_process: usize,
    result: [u64; 97],
    group: u32,
    _tail: u32,
}

const _: () = assert!(std::mem::size_of::<D3dkmtQueryStatistics>() == 0x328);

const D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP: i32 = 9;
const D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;

/// Windows' residency priority classes (`D3DKMT_QUERYSTATISTICS_ALLOCATION_PRIORITY_CLASS`),
/// ordered lowest to highest.
const CLASSES: [&str; 5] = ["lowest", "low", "normal", "high", "highest"];

/// Minimum moved-off delta worth emitting a fresh `INFO` log line (`64 MiB`).
const LOG_STEP_BYTES: u64 = 64 << 20;

/// Off-frame polling cadence (`3 s`) for `D3DKMTQueryStatistics`.
const POLL_INTERVAL_MS: u64 = 3_000;

/// Non-`fetch_back` unshown-texture trim step (`256 MiB`), hard ceiling (`1 GiB`),
/// sustained-spill step interval (`12 s`), and calm relaxation interval (`10 min`).
const TRIM_STEP_BYTES: u64 = 256 << 20;
const TRIM_MAX_BYTES: u64 = 1 << 30;
const TRIM_STEP_INTERVAL_MS: u64 = 12_000;
const TRIM_RELAX_INTERVAL_MS: u64 = 600_000;

type D3dkmtQueryStatisticsFn = unsafe extern "system" fn(*mut D3dkmtQueryStatistics) -> i32;

/// Process-local VRAM and WDDM-demoted bytes reported by the Windows graphics kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Count {
    pub(crate) budget: u64,
    pub(crate) on_card: u64,
    /// Bytes held in system RAM instead of local VRAM, indexed by [`CLASSES`].
    pub(crate) moved: [u64; CLASSES.len()],
}

impl Count {
    #[inline]
    pub(crate) fn moved_in_all(&self) -> u64 {
        self.moved
            .iter()
            .fold(0u64, |sum, &bytes| sum.saturating_add(bytes))
    }
}

/// Skips Wine (no WDDM segment-group counters) and UMA/APU adapters (where all
/// GPU memory already lives in system RAM and would falsely read as evicted).
#[inline]
const fn should_query(on_wine: bool, is_uma: bool) -> bool {
    !on_wine && !is_uma
}

/// Emits on the first report, on any `0 <-> >0` transition, or once moved-off
/// bytes drift by at least [`LOG_STEP_BYTES`] (`64 MiB`) from the last report.
#[inline]
fn worth_saying(said: Option<u64>, now: u64) -> bool {
    said.is_none_or(|prev| (prev == 0) != (now == 0) || prev.abs_diff(now) >= LOG_STEP_BYTES)
}

fn format_priority_breakdown(moved: [u64; CLASSES.len()]) -> String {
    let mb = |bytes: u64| bytes.div_ceil(1 << 20);
    CLASSES
        .iter()
        .zip(moved)
        .filter(|&(_, bytes)| bytes != 0)
        .map(|(class, bytes)| format!("{} MB {class}", mb(bytes)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_line(count: &Count) -> String {
    let mb = |bytes: u64| bytes.div_ceil(1 << 20);
    let (on_card, budget) = (mb(count.on_card), mb(count.budget));
    let moved_total = count.moved_in_all();
    if moved_total == 0 {
        return format!("card memory moved off: none; {on_card} MB on the card, budget {budget} MB");
    }
    let by_class = format_priority_breakdown(count.moved);
    format!(
        "card memory moved off: Windows holds {} MB of larp's card memory in the PC's memory \
         (by priority: {by_class}); {on_card} MB on the card, budget {budget} MB",
        mb(moved_total),
    )
}

/// Outcome of one [`UnshownTrimPolicy::observe`] step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrimUpdate {
    /// Current steady-state extra unshown-texture free-space demand (`0..=1 GiB`).
    extra_free_bytes: u64,
    /// Incremental bytes added on a step-up (`0` unless a new `12 s` step fired).
    step_up_bytes: u64,
    /// True whenever `extra_free_bytes` increased or relaxed.
    changed: bool,
}

/// Rate-limited unshown-texture trim demand (`WL-A13`, `09-darner 52dcea8b`):
/// grows by `256 MiB` every `12 s` while WDDM spill `> 0` and VRAM `> 75%` of
/// budget (capped at `min(1 GiB, budget / 8)`), and relaxes by `256 MiB` every
/// `10 min` with zero WDDM spill. Shown textures and active heaps are untouched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UnshownTrimPolicy {
    extra_free_bytes: u64,
    spill_since_ms: Option<u64>,
    calm_since_ms: Option<u64>,
}

impl UnshownTrimPolicy {
    const fn new() -> Self {
        Self {
            extra_free_bytes: 0,
            spill_since_ms: None,
            calm_since_ms: None,
        }
    }

    #[inline]
    const fn cap_for(budget: u64) -> u64 {
        let eighth = budget / 8;
        if eighth < TRIM_MAX_BYTES {
            eighth
        } else {
            TRIM_MAX_BYTES
        }
    }

    #[inline]
    fn vram_over_75_pct(used: u64, budget: u64) -> bool {
        budget != 0 && u128::from(used) * 4 > u128::from(budget) * 3
    }

    fn observe(&mut self, moved_bytes: u64, used: u64, budget: u64, now_ms: u64) -> TrimUpdate {
        if moved_bytes == 0 {
            self.spill_since_ms = None;
            if self.extra_free_bytes > 0 {
                let since = *self.calm_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(since) >= TRIM_RELAX_INTERVAL_MS {
                    let next = self.extra_free_bytes.saturating_sub(TRIM_STEP_BYTES);
                    self.extra_free_bytes = next;
                    self.calm_since_ms = (next > 0).then_some(now_ms);
                    return TrimUpdate {
                        extra_free_bytes: next,
                        step_up_bytes: 0,
                        changed: true,
                    };
                }
            } else {
                self.calm_since_ms = None;
            }
            return TrimUpdate {
                extra_free_bytes: self.extra_free_bytes,
                step_up_bytes: 0,
                changed: false,
            };
        }

        self.calm_since_ms = None;
        if !Self::vram_over_75_pct(used, budget) {
            self.spill_since_ms = None;
            return TrimUpdate {
                extra_free_bytes: self.extra_free_bytes,
                step_up_bytes: 0,
                changed: false,
            };
        }

        let since = *self.spill_since_ms.get_or_insert(now_ms);
        if now_ms.saturating_sub(since) >= TRIM_STEP_INTERVAL_MS {
            self.spill_since_ms = Some(now_ms);
            let cap = Self::cap_for(budget);
            let next = self.extra_free_bytes.saturating_add(TRIM_STEP_BYTES).min(cap);
            if next > self.extra_free_bytes {
                let delta = next - self.extra_free_bytes;
                self.extra_free_bytes = next;
                return TrimUpdate {
                    extra_free_bytes: next,
                    step_up_bytes: delta,
                    changed: true,
                };
            }
        }
        TrimUpdate {
            extra_free_bytes: self.extra_free_bytes,
            step_up_bytes: 0,
            changed: false,
        }
    }
}

/// Resolves `gdi32!D3DKMTQueryStatistics` dynamically so systems without it
/// still start cleanly and return `None`.
fn query_statistics_fn() -> Option<D3dkmtQueryStatisticsFn> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
    static FN: OnceLock<Option<D3dkmtQueryStatisticsFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        let dll: Vec<u16> = "gdi32.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated System32 DLL name; `gdi32.dll` stays loaded for process lifetime.
        let module = unsafe {
            let h = GetModuleHandleW(dll.as_ptr());
            if !h.is_null() {
                h
            } else {
                LoadLibraryW(dll.as_ptr())
            }
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: exact Win32 export name matching `D3DKMTQueryStatistics` ABI.
        let sym = unsafe { GetProcAddress(module, c"D3DKMTQueryStatistics".as_ptr().cast())? };
        // SAFETY: `D3DKMTQueryStatistics` takes `*mut D3DKMT_QUERYSTATISTICS` and returns `NTSTATUS` (`i32`).
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, D3dkmtQueryStatisticsFn>(sym)
        })
    })
}

fn query_with(
    call: D3dkmtQueryStatisticsFn,
    luid_low: u32,
    luid_high: i32,
    process_handle: usize,
) -> Option<Count> {
    let mut req = D3dkmtQueryStatistics {
        kind: D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP,
        luid_low,
        luid_high,
        _pad: 0,
        h_process: process_handle,
        result: [0; 97],
        group: D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL,
        _tail: 0,
    };
    // SAFETY: exact 0x328-byte `D3DKMT_QUERYSTATISTICS` x64 ABI passed via `&raw mut req`.
    if unsafe { call(&raw mut req) } < 0 {
        return None;
    }
    Some(Count {
        budget: req.result[0],
        on_card: req.result[2],
        moved: [
            req.result[3],
            req.result[4],
            req.result[5],
            req.result[6],
            req.result[7],
        ],
    })
}

fn query_current_adapter() -> Option<Count> {
    let call = query_statistics_fn()?;
    let host = crate::host::host_if_initialized()?;
    let adapter = host.adapter()?;
    // SAFETY: plain read-only DXGI adapter description query.
    let luid = unsafe { adapter.GetDesc1() }.ok()?.AdapterLuid;
    // SAFETY: `GetCurrentProcess` returns the current-process pseudo-handle.
    let process_handle = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() } as usize;
    query_with(call, luid.LowPart, luid.HighPart, process_handle)
}

struct PollState {
    said: Option<u64>,
    none_logged: bool,
    policy: UnshownTrimPolicy,
}

impl PollState {
    const fn new() -> Self {
        Self {
            said: None,
            none_logged: false,
            policy: UnshownTrimPolicy::new(),
        }
    }
}

static STATE: Mutex<PollState> = Mutex::new(PollState::new());
static LAST_POLL_MS: AtomicU64 = AtomicU64::new(0);
static LAST_MOVED_TOTAL: AtomicU64 = AtomicU64::new(0);
static LAST_MOVED_BY_CLASS: [AtomicU64; CLASSES.len()] = [const { AtomicU64::new(0) }; CLASSES.len()];
static EXTRA_FREE_BYTES: AtomicU64 = AtomicU64::new(0);
static PENDING_UNSHOWN_TRIM: AtomicU64 = AtomicU64::new(0);

/// Polls WDDM per-priority evicted VRAM at a `3 s` cadence off the render thread
/// (`cardmem::pressure_tick` on `larp-housekeeping`), updating lock-free telemetry
/// and the non-`fetch_back` unshown-texture trim demand (`WL-A13`).
pub(crate) fn poll_if_due(used: u64, budget: u64, now_ms: u64) {
    if !should_query(
        crate::host::on_wine(),
        crate::host::uma_opt() || crate::host::is_uma_if_ready(),
    ) {
        return;
    }
    let prev = LAST_POLL_MS.load(Ordering::Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < POLL_INTERVAL_MS {
        return;
    }
    if LAST_POLL_MS
        .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }

    let Some(count) = query_current_adapter() else {
        let log_once = {
            let mut st = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.none_logged {
                false
            } else {
                st.none_logged = true;
                true
            }
        };
        if log_once {
            tracing::info!("card memory moved off: D3DKMTQueryStatistics unavailable (said once)");
        }
        return;
    };

    let moved_total = count.moved_in_all();
    LAST_MOVED_TOTAL.store(moved_total, Ordering::Relaxed);
    for (slot, &bytes) in LAST_MOVED_BY_CLASS.iter().zip(&count.moved) {
        slot.store(bytes, Ordering::Relaxed);
    }

    // Prefer the non-zero DXGI budget passed by `cardmem`, falling back to WDDM's budget.
    let eff_budget = if budget != 0 { budget } else { count.budget };
    let eff_used = if used != 0 { used } else { count.on_card };
    let (status_line, trim_update) = {
        let mut st = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let line = if worth_saying(st.said, moved_total) {
            st.said = Some(moved_total);
            Some(format_line(&count))
        } else {
            None
        };
        let update = st.policy.observe(moved_total, eff_used, eff_budget, now_ms);
        (line, update)
    };

    EXTRA_FREE_BYTES.store(trim_update.extra_free_bytes, Ordering::Release);
    if trim_update.step_up_bytes > 0 {
        let _ = PENDING_UNSHOWN_TRIM.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
            Some(cur.saturating_add(trim_update.step_up_bytes).min(TRIM_MAX_BYTES))
        });
    }

    if let Some(line) = status_line {
        tracing::info!("{line}");
    }
    if trim_update.changed {
        tracing::info!(
            moved_mib = moved_total.div_ceil(1 << 20),
            extra_free_mib = trim_update.extra_free_bytes >> 20,
            step_up_mib = trim_update.step_up_bytes >> 20,
            used_mib = eff_used >> 20,
            budget_mib = eff_budget >> 20,
            "card memory moved off: unshown-texture trim target adjusted (WL-A13)"
        );
    }
}

/// Lock-free total bytes WDDM currently holds in system RAM across all priority classes.
#[inline]
pub(crate) fn moved_bytes() -> u64 {
    LAST_MOVED_TOTAL.load(Ordering::Relaxed)
}

/// Lock-free per-priority `[lowest, low, normal, high, highest]` WDDM-evicted bytes.
#[inline]
pub(crate) fn moved_by_priority() -> [u64; CLASSES.len()] {
    std::array::from_fn(|i| LAST_MOVED_BY_CLASS[i].load(Ordering::Relaxed))
}

/// Lock-free steady-state extra unshown-texture free-space demand (`0..=1 GiB`)
/// for `mips::Store::trim()` and `texheap` to reserve headroom so WDDM naturally
/// promotes evicted allocations back without `fetch_back` thrashing.
#[inline]
pub(crate) fn extra_free_bytes() -> u64 {
    EXTRA_FREE_BYTES.load(Ordering::Acquire)
}

/// Consumes any newly stepped-up unshown-texture trim bytes (`+256 MiB` per `12 s`
/// sustained WDDM spill step) for `cardmem`/`mips`/`texheap`.
#[inline]
pub(crate) fn take_unshown_trim_bytes() -> u64 {
    if PENDING_UNSHOWN_TRIM.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    PENDING_UNSHOWN_TRIM.swap(0, Ordering::AcqRel)
}

/// Compact summary appended to `cardmem::line()` when WDDM eviction or trim is active.
pub(crate) fn summary_line() -> String {
    let moved = moved_bytes();
    let extra = extra_free_bytes();
    if moved == 0 && extra == 0 {
        return String::new();
    }
    let mb_ceil = |b: u64| b.div_ceil(1 << 20);
    if moved == 0 {
        return format!("; moved_off: 0 MB, unshown_extra_free={} MB", extra >> 20);
    }
    let by_class = format_priority_breakdown(moved_by_priority());
    format!(
        "; moved_off: {} MB ({by_class}), unshown_extra_free={} MB",
        mb_ceil(moved),
        extra >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::{
        Count, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL, D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP,
        D3dkmtQueryStatistics, LOG_STEP_BYTES, TRIM_MAX_BYTES, TRIM_RELAX_INTERVAL_MS,
        TRIM_STEP_BYTES, TRIM_STEP_INTERVAL_MS, UnshownTrimPolicy, format_line, query_with,
        should_query, worth_saying,
    };

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn d3dkmt_querystatistics_layout_matches_0x328_abi() {
        assert_eq!(std::mem::size_of::<D3dkmtQueryStatistics>(), 0x328);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, kind), 0);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, luid_low), 4);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, luid_high), 8);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, h_process), 16);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, result), 24);
        assert_eq!(std::mem::offset_of!(D3dkmtQueryStatistics, group), 0x320);
    }

    #[test]
    fn skips_wine_and_uma_adapters() {
        assert!(should_query(false, false));
        assert!(!should_query(true, false));
        assert!(!should_query(false, true));
        assert!(!should_query(true, true));
    }

    #[test]
    fn query_with_marshals_fields_and_handles_ntstatus_errors() {
        unsafe extern "system" fn fake_ok(q: *mut D3dkmtQueryStatistics) -> i32 {
            // SAFETY: test-owned valid pointer from `query_with`.
            let r = unsafe { &mut *q };
            assert_eq!(r.kind, D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP);
            assert_eq!(r.group, D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL);
            assert_eq!(r.luid_low, 0x1234_5678);
            assert_eq!(r.luid_high, 0x0000_0042);
            assert_eq!(r.h_process, 0xDEAD_BEEF);
            r.result[0] = 11_200 * MIB; // Budget
            r.result[1] = 10_500 * MIB; // Requested
            r.result[2] = 9_800 * MIB; // Usage
            r.result[3] = 0; // lowest
            r.result[4] = 16 * MIB; // low
            r.result[5] = 300 * MIB; // normal
            r.result[6] = 64 * MIB; // high
            r.result[7] = 0; // highest
            0
        }

        unsafe extern "system" fn fake_err(_q: *mut D3dkmtQueryStatistics) -> i32 {
            -1073741822 // STATUS_NOT_IMPLEMENTED (0xC0000002)
        }

        let got = query_with(fake_ok, 0x1234_5678, 0x42, 0xDEAD_BEEF).expect("ok query");
        assert_eq!(
            got,
            Count {
                budget: 11_200 * MIB,
                on_card: 9_800 * MIB,
                moved: [0, 16 * MIB, 300 * MIB, 64 * MIB, 0],
            }
        );
        assert_eq!(got.moved_in_all(), 380 * MIB);
        assert_eq!(query_with(fake_err, 1, 2, 3), None);
    }

    #[test]
    fn log_line_formats_priority_classes_and_respects_64_mib_step() {
        let mut said = None;
        let mut emitted = Vec::new();
        for mb in [0, 0, 1, 1, 814, 814, 840, 870, 877, 878, 300, 0, 0] {
            let bytes = mb * MIB;
            if worth_saying(said, bytes) {
                said = Some(bytes);
                emitted.push(mb);
            }
        }
        assert_eq!(emitted, [0, 1, 814, 878, 300, 0]);
        assert!(!worth_saying(Some(LOG_STEP_BYTES), 2 * LOG_STEP_BYTES - 1));

        let c = Count {
            budget: 7_022 * MIB,
            on_card: 6_301 * MIB,
            moved: [0, 0, 700 * MIB, 114 * MIB, 0],
        };
        let line = format_line(&c);
        for part in [
            "holds 814 MB",
            "700 MB normal, 114 MB high)",
            "6301 MB on the card",
            "budget 7022 MB",
        ] {
            assert!(line.contains(part), "{part:?} missing from {line:?}");
        }
        assert!(!line.contains("MB low"), "zero class omitted: {line}");
        let none = format_line(&Count { moved: [0; 5], ..c });
        assert!(none.contains("moved off: none"));
        // Sub-MiB non-zero spill rounds up to 1 MB.
        assert!(format_line(&Count { moved: [0, 0, 0, 1, 0], ..c }).contains("holds 1 MB"));
    }

    #[test]
    fn unshown_trim_policy_steps_256_mib_per_12s_up_to_1_gib_and_relaxes() {
        assert_eq!(TRIM_STEP_BYTES, 256 * MIB);
        assert_eq!(TRIM_MAX_BYTES, 1 * GIB);
        assert_eq!(TRIM_STEP_INTERVAL_MS, 12_000);
        assert_eq!(TRIM_RELAX_INTERVAL_MS, 600_000);

        let budget_12g = 12 * GIB;
        let under_75 = 9 * GIB; // exact 75% (not strictly > 75%)
        let over_75 = 9 * GIB + MIB;

        let mut p = UnshownTrimPolicy::new();
        // Exact 75% does not arm trim even with WDDM spill > 0.
        assert!(!p.observe(128 * MIB, under_75, budget_12g, 0).changed);
        assert!(!p.observe(128 * MIB, under_75, budget_12g, 30_000).changed);
        assert_eq!(p.extra_free_bytes, 0);

        // WDDM spill > 0 and VRAM > 75% arms timer at t=1000, steps +256 MiB every 12 s up to 1 GiB.
        assert!(!p.observe(128 * MIB, over_75, budget_12g, 1_000).changed);
        assert!(!p.observe(128 * MIB, over_75, budget_12g, 12_999).changed);

        let u1 = p.observe(128 * MIB, over_75, budget_12g, 13_000);
        assert!(u1.changed);
        assert_eq!(u1.step_up_bytes, 256 * MIB);
        assert_eq!(u1.extra_free_bytes, 256 * MIB);

        let u2 = p.observe(128 * MIB, over_75, budget_12g, 25_000);
        assert!(u2.changed);
        assert_eq!(u2.step_up_bytes, 256 * MIB);
        assert_eq!(u2.extra_free_bytes, 512 * MIB);

        let u3 = p.observe(128 * MIB, over_75, budget_12g, 37_000);
        assert!(u3.changed);
        assert_eq!(u3.step_up_bytes, 256 * MIB);
        assert_eq!(u3.extra_free_bytes, 768 * MIB);

        let u4 = p.observe(128 * MIB, over_75, budget_12g, 49_000);
        assert!(u4.changed);
        assert_eq!(u4.step_up_bytes, 256 * MIB);
        assert_eq!(u4.extra_free_bytes, 1 * GIB);

        // Further spill beyond 1 GiB cap does not overshoot or re-trigger trim.
        let u5 = p.observe(128 * MIB, over_75, budget_12g, 73_000);
        assert!(!u5.changed);
        assert_eq!(u5.step_up_bytes, 0);
        assert_eq!(u5.extra_free_bytes, 1 * GIB);

        // Calm (spill == 0) relaxes by 256 MiB every 10 minutes (600 s).
        assert!(!p.observe(0, over_75, budget_12g, 80_000).changed);
        assert!(!p.observe(0, over_75, budget_12g, 679_999).changed);
        let r1 = p.observe(0, over_75, budget_12g, 680_000);
        assert!(r1.changed);
        assert_eq!(r1.step_up_bytes, 0);
        assert_eq!(r1.extra_free_bytes, 768 * MIB);

        // Brief spill while <= 75% pauses calm timer without growing extra_free_bytes.
        assert!(!p.observe(64 * MIB, under_75, budget_12g, 900_000).changed);
        assert_eq!(p.extra_free_bytes, 768 * MIB);

        // Small-VRAM GPU (< 8 GiB budget) caps extra_free at budget / 8 (e.g. 384 MiB on 3 GiB).
        let mut small = UnshownTrimPolicy::new();
        let budget_3g = 3 * GIB;
        let used_3g = 2_600 * MIB;
        assert!(!small.observe(64 * MIB, used_3g, budget_3g, 0).changed);
        let s1 = small.observe(64 * MIB, used_3g, budget_3g, 12_000);
        assert_eq!((s1.step_up_bytes, s1.extra_free_bytes), (256 * MIB, 256 * MIB));
        let s2 = small.observe(64 * MIB, used_3g, budget_3g, 24_000);
        assert_eq!((s2.step_up_bytes, s2.extra_free_bytes), (128 * MIB, 384 * MIB));
        let s3 = small.observe(64 * MIB, used_3g, budget_3g, 36_000);
        assert!(!s3.changed);
        assert_eq!(s3.extra_free_bytes, 384 * MIB);
    }
}
