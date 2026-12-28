//! Boot-time expansion of the title's 48-byte render record pool
//! (`g_heap_events_pool` in GPU slab R3) and 32-byte GPU record pool
//! (`DAT_148f23608[9]`, stride 32, hash `0x037D22C8` in GPU slab R4).
//!
//! Fixes repeatable `0xC0000005` write `+0x10` crashes at `title+0x4F3FC13`
//! (`FUN_144f3fad0` dereferencing NULL after hitting the `0x1FFFF` empty
//! free-list sentinel when all 20,000 stock 48-byte render records or the
//! 32-byte GPU record pool are simultaneously live near dense NPC scenes).
//!
//! Configuration (`LARP_RECORD_POOL`):
//! - Unset / `1` / `on` / `true` / `auto`: enabled (default). Grows the 48-byte
//!   render record pool to 40,000 entries (2x stock, matching the 40,000-slot
//!   per-frame BSS deferred-free ring at `title+0x8F71F58`) and grows the
//!   32-byte GPU record pool (`pool[9]`, cap 40,000).
//! - `0` / `off` / `false` / `no`: disabled (leave stock capacities untouched).
//! - Explicit integer (e.g. `32000`): target count for both pools, clamped to
//!   `20_000..=40_000` (bounded by the 40,000-slot static BSS per-frame
//!   deferred-free ring, as well as strictly below `u16::MAX`, `0x1FFFF`, and
//!   `0x600000 / 48` checked in `FUN_140cc0f80`).
//!
//! Also doubles the three retail 1.0.2.1 worker-thread object pools
//! (`192`, `544`, and `224` bytes; prevents the `0x1FFFE` empty free-list
//! `int3` assertion at `title+0x5248f91`), capped at `0x1FFF0`, with
//! 10-second `used/peak/room` telemetry (`LARP_POOL_ROOM`, default ON;
//! offsets and pool hashes attributed to `46-ravana ab3d2b8c`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::hooks::{Function, RecordPools};
use larp_loader::larp_titledb::{HookMode, SymbolId, TitleDb, ns3_14};

/// Extra bytes added to GPU slabs R3 and R4 before `FUN_145c5ff00` allocates
/// them (4 MiB each, rounded to 64 KiB by the title).
const R3_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
const R4_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
/// Extra R3 bytes added for the `18 -> 64 MiB` material constant pool (`09-darner`
/// `pool.rs`), composed cleanly with `R3_EXTRA_BYTES` (`+50 MiB` total in R3).
const MATCB_EXTRA_BYTES: u64 = 46 * 1024 * 1024;
const MATCB_EXTRA_KIB: u32 = (MATCB_EXTRA_BYTES >> 10) as u32;
/// Offset of `sizes[7]` (material constant pool KiB) in `FUN_140cc8170`'s config block.
const MATCB_SIZE_OFFSET: usize = 0x1C;
/// Alignment and safety headroom reserved inside each extra slab allocation.
const SLAB_HEADROOM_BYTES: u64 = 1024 * 1024;

const RECORD48_STRIDE: u64 = 48;
const RECORD32_STRIDE: u64 = 32;

/// Stock 48-byte record pool count (20,000); we never shrink below stock.
const MIN_RECORD_COUNT: u32 = 20_000;
/// Default expanded count: 2x stock and equal to the 40,000-slot static BSS
/// per-frame deferred-free ring capacity (`0x27108 = 40_000 * 4 + 8`).
const DEFAULT_RECORD_COUNT: u32 = 40_000;
/// Hard ceiling matching the 40,000-slot static BSS per-frame deferred-free
/// ring (strictly below `u16::MAX`, `0x1FFFF` sentinel, and `0x60_0000 / 48`).
const MAX_RECORD_COUNT: u32 = 40_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolConfig {
    Default,
    Explicit(u32),
}

struct At {
    rp: RecordPools,
    base: usize,
    cfg: PoolConfig,
}

static AT: OnceLock<At> = OnceLock::new();
static SLABS_GROWN: AtomicBool = AtomicBool::new(false);
static MATCB_ARMED: AtomicBool = AtomicBool::new(false);
static MATCB_GROWN: AtomicBool = AtomicBool::new(false);
static ON256_ROLLBACK_CB: AtomicUsize = AtomicUsize::new(0);
static LOGGED_RECORD32: AtomicBool = AtomicBool::new(false);

/// Returns `true` when `poolfix` installed cleanly and armed `+46 MiB` material
/// constant pool expansion (`+50 MiB` total with `R3_EXTRA_BYTES`).
pub fn material_pool_armed() -> bool {
    MATCB_ARMED.load(Ordering::Acquire)
}

/// Returns `true` after `FUN_145c5ff00` succeeded with the `+46 MiB` R3 expansion.
pub fn material_pool_grown() -> bool {
    MATCB_GROWN.load(Ordering::Acquire)
}

/// Disarms the `+46 MiB` material pool bump (e.g., `LARP_ON256_EXTENDED=0` or patch failure).
pub fn disarm_material_pool() {
    MATCB_ARMED.store(false, Ordering::Release);
    MATCB_GROWN.store(false, Ordering::Release);
}

/// Registers the rollback function invoked if `FUN_145c5ff00` fails with expanded slabs.
pub fn set_on256_rollback(cb: fn(usize)) {
    ON256_ROLLBACK_CB.store(cb as usize, Ordering::Release);
}

fn r3_total_extra_bytes(matcb_armed: bool) -> u64 {
    R3_EXTRA_BYTES + if matcb_armed { MATCB_EXTRA_BYTES } else { 0 }
}

fn on256_env_enabled() -> bool {
    !matches!(
        std::env::var("LARP_ON256_EXTENDED")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

static ORIG_GPU_SLABS_INIT: AtomicUsize = AtomicUsize::new(0);
static ORIG_FRAMEHEAP_LAYOUT_INIT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GPUPOOL_COUNT_LOOKUP: AtomicUsize = AtomicUsize::new(0);

fn at() -> &'static At {
    AT.get().expect("poolfix hooks installed before title runs")
}

/// Parses `LARP_RECORD_POOL`: unset/`1`/`on`/`true`/`auto` -> `Default`,
/// `0`/`off`/`false`/`no` -> `None`, integer -> clamped `Explicit(n)`.
fn parse_config(value: Option<&str>) -> Result<Option<PoolConfig>, String> {
    let Some(raw) = value else {
        return Ok(Some(PoolConfig::Default));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Some(PoolConfig::Default));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(None),
        "1" | "on" | "true" | "auto" | "yes" => Ok(Some(PoolConfig::Default)),
        _ => match trimmed.parse::<u32>() {
            Ok(0) => Ok(None),
            Ok(n) => Ok(Some(PoolConfig::Explicit(n.clamp(MIN_RECORD_COUNT, MAX_RECORD_COUNT)))),
            Err(_) => Err(format!("invalid LARP_RECORD_POOL={raw:?}")),
        },
    }
}

/// Computes a safe grown count strictly bounded by `MAX_RECORD_COUNT` and the
/// extra slab bytes available for `stride`-byte entries. Never shrinks `stock`
/// and leaves `stock == 0` untouched.
fn bounded_target(stock: u32, desired: u32, stride: u64, extra_slab_bytes: u64) -> u32 {
    if stock == 0 {
        return 0;
    }
    let usable = extra_slab_bytes.saturating_sub(SLAB_HEADROOM_BYTES);
    let max_delta = (usable / stride).min(u64::from(u32::MAX)) as u32;
    let budget_cap = stock.saturating_add(max_delta).min(MAX_RECORD_COUNT);
    desired.min(budget_cap).max(stock)
}

fn record48_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        PoolConfig::Default => DEFAULT_RECORD_COUNT,
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD48_STRIDE, R3_EXTRA_BYTES)
}

fn record32_target_count(stock: u32, cfg: PoolConfig) -> u32 {
    let desired = match cfg {
        // Double stock (floor 40,000) so `pool[9]` always gains real headroom even
        // if gameconfig already configured >20,000 entries.
        PoolConfig::Default => DEFAULT_RECORD_COUNT.max(stock.saturating_mul(2)),
        PoolConfig::Explicit(n) => n,
    };
    bounded_target(stock, desired, RECORD32_STRIDE, R4_EXTRA_BYTES)
}

/// Hook 1 (`0x5C5FF00`): expands the R3 and R4 slab sizes by +4 MiB each before
/// the title allocates its unified GPU slabs. If allocation fails on a tight-RAM
/// host, restores the original sizes, leaves `SLABS_GROWN = false`, and retries.
extern "system" fn hook_gpu_slabs_init() -> u64 {
    let t = at();
    let orig: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(ORIG_GPU_SLABS_INIT.load(Ordering::Acquire)) };
    let r3_ptr = (t.base + t.rp.r3_slab_size) as *mut u64;
    let r4_ptr = (t.base + t.rp.r4_slab_size) as *mut u64;

    // SAFETY: `r3_slab_size` and `r4_slab_size` are the title's own u64 slab size
    // globals read exclusively by `FUN_145c5ff00` once during boot.
    let (old_r3, old_r4) = unsafe { (r3_ptr.read_unaligned(), r4_ptr.read_unaligned()) };
    if old_r3 == 0 || old_r4 == 0 {
        return orig();
    }

    let matcb_armed = MATCB_ARMED.load(Ordering::Acquire);
    let r3_extra = r3_total_extra_bytes(matcb_armed);
    let new_r3 = old_r3.saturating_add(r3_extra);
    let new_r4 = old_r4.saturating_add(R4_EXTRA_BYTES);
    unsafe {
        r3_ptr.write_unaligned(new_r3);
        r4_ptr.write_unaligned(new_r4);
    }

    let ret = orig();
    if (ret as u8) != 0 {
        SLABS_GROWN.store(true, Ordering::Release);
        MATCB_GROWN.store(matcb_armed, Ordering::Release);
        tracing::info!(
            "poolfix: grew GPU slabs R3 {} -> {} MiB (+{} MiB; matcb +{} MiB), R4 {} -> {} MiB",
            old_r3 >> 20,
            new_r3 >> 20,
            r3_extra >> 20,
            if matcb_armed { MATCB_EXTRA_BYTES >> 20 } else { 0 },
            old_r4 >> 20,
            new_r4 >> 20
        );
        return ret;
    }

    // `FUN_145c5ff00` already tore down and zeroed its partial allocation via
    // `FUN_142481c30`; restore stock slab sizes, roll back extended `on256` sites
    // so 256 B stride can never overflow the stock 18 MiB pool, and retry cleanly.
    SLABS_GROWN.store(false, Ordering::Release);
    MATCB_GROWN.store(false, Ordering::Release);
    MATCB_ARMED.store(false, Ordering::Release);
    let cb = ON256_ROLLBACK_CB.load(Ordering::Acquire);
    if cb != 0 {
        // SAFETY: function pointer registered via `set_on256_rollback`.
        let rollback: fn(usize) = unsafe { std::mem::transmute(cb) };
        rollback(t.base);
    }
    unsafe {
        r3_ptr.write_unaligned(old_r3);
        r4_ptr.write_unaligned(old_r4);
    }
    tracing::warn!("poolfix: expanded R3/R4 slab allocation failed; rolled back matcb/on256 and retrying with stock slab sizes");
    orig()
}

/// Hook 2 (`0x0CC8170`): deepens the 48-byte render record pool count inside the
/// stack config block passed by `FUN_140cba630` before `FUN_140cc8170` slices R3
/// and sets `DAT_1477ae300`.
extern "system" fn hook_frameheap_layout_init(cfg_ptr: usize, r4_bytes: usize, param_3: i32) {
    let t = at();
    let orig: extern "system" fn(usize, usize, i32) =
        unsafe { std::mem::transmute(ORIG_FRAMEHEAP_LAYOUT_INIT.load(Ordering::Acquire)) };

    if SLABS_GROWN.load(Ordering::Acquire) && cfg_ptr != 0 {
        let count_ptr = (cfg_ptr + t.rp.record48_count_offset) as *mut u32;
        // SAFETY: `cfg_ptr` is the live stack config block built by `FUN_140cba630`;
        // `+0x18` is the u32 48-byte render record pool entry count.
        let old_n = unsafe { count_ptr.read_unaligned() };
        let new_n = record48_target_count(old_n, t.cfg);
        if new_n > old_n {
            unsafe { count_ptr.write_unaligned(new_n) };
            let extra_kib = (u64::from(new_n - old_n) * RECORD48_STRIDE) >> 10;
            tracing::info!("poolfix: 48-byte render record pool {old_n} -> {new_n} (+{extra_kib} KiB in R3)");
        }
    }
    if MATCB_GROWN.load(Ordering::Acquire) && cfg_ptr != 0 {
        let matcb_ptr = (cfg_ptr + MATCB_SIZE_OFFSET) as *mut u32;
        // SAFETY: `cfg_ptr + 0x1C` is `sizes[7]` (material constant pool KiB) verified in `0x0CC_8170`.
        let old_kib = unsafe { matcb_ptr.read_unaligned() };
        if old_kib > 0 && old_kib < (1 << 20) {
            let new_kib = old_kib.saturating_add(MATCB_EXTRA_KIB);
            unsafe { matcb_ptr.write_unaligned(new_kib) };
            tracing::info!(
                "poolfix: material constant pool {old_kib} -> {new_kib} KiB (+{} MiB in R3 for 18 on256 sites)",
                MATCB_EXTRA_BYTES >> 20
            );
        }
    }

    orig(cfg_ptr, r4_bytes, param_3);
}

/// Hook 3 (`0x50CEF10`): deepens the 32-byte GPU record pool (`pool[9]`) across
/// all four title consumers (R4 sizing, `atMemoryPool` setup, and gfx/compute
/// SRV binds).
extern "system" fn hook_gpupool_count_lookup(pool_idx: u32) -> u32 {
    let t = at();
    let orig: extern "system" fn(u32) -> u32 =
        unsafe { std::mem::transmute(ORIG_GPUPOOL_COUNT_LOOKUP.load(Ordering::Acquire)) };
    let stock = orig(pool_idx);

    if pool_idx == t.rp.record32_pool_index && SLABS_GROWN.load(Ordering::Acquire) {
        let grown = record32_target_count(stock, t.cfg);
        if grown > stock && !LOGGED_RECORD32.swap(true, Ordering::AcqRel) {
            let extra_kib = (u64::from(grown - stock) * RECORD32_STRIDE) >> 10;
            tracing::info!(
                "poolfix: 32-byte GPU record pool[{pool_idx}] {stock} -> {grown} (+{extra_kib} KiB in R4)"
            );
        }
        return grown;
    }

    stock
}

/// Atomically installs all three detours; if any fails, rolls back every
/// previously placed detour and clears its trampoline pointer.
fn install_all_atomic<FDetour, FRestore>(
    base: usize,
    detours: &[(&str, Function, usize, &AtomicUsize); 3],
    mut apply_detour: FDetour,
    mut restore_bytes: FRestore,
) -> Result<usize, String>
where
    FDetour: FnMut(usize, &[u8], &[usize], usize, &AtomicUsize) -> Result<(), String>,
    FRestore: FnMut(usize, &[u8]),
{
    let mut placed: Vec<(usize, &'static [u8], &AtomicUsize)> = Vec::with_capacity(detours.len());
    for &(name, f, hook, original) in detours {
        if let Err(e) = apply_detour(base + f.rva, f.entry, f.rip_relative, hook, original) {
            for (addr, orig_bytes, orig_tramp) in placed.into_iter().rev() {
                restore_bytes(addr, orig_bytes);
                orig_tramp.store(0, Ordering::Release);
            }
            return Err(format!("{name} at title+{:#x} not detoured: {e}; rolled back all poolfix hooks", f.rva));
        }
        placed.push((base + f.rva, f.entry, original));
    }
    Ok(placed.len())
}

unsafe fn restore_code_bytes(target: usize, orig: &[u8]) {
    let mut current = vec![0u8; orig.len()];
    // SAFETY: mapped code verified readable at `target`.
    unsafe { core::ptr::copy_nonoverlapping(target as *const u8, current.as_mut_ptr(), orig.len()) };
    if current != orig {
        if let Err(e) = unsafe { larp_loader::patch(target, &current, orig) } {
            tracing::error!("poolfix: rollback at {target:#x} failed: {e}");
        }
    }
}

/// Installs the render record pool, 32-byte GPU record pool, shared 24-pool
/// deferred-free ring overflow guard, and worker-thread object pool expansion
/// hooks before title code runs.
pub fn install(blake3_hex: &str, base: usize) {
    install_record_pools(blake3_hex, base);
    install_give_back_guard(blake3_hex, base);
    install_worker_pools(blake3_hex, base);
    audit_recorder_cap_lift(blake3_hex, base);
    install_arena4_canary(blake3_hex, base);
}

fn install_record_pools(blake3_hex: &str, base: usize) {
    let raw = std::env::var("LARP_RECORD_POOL").ok();
    let cfg = match parse_config(raw.as_deref()) {
        Ok(Some(c)) => c,
        Ok(None) => {
            tracing::info!("poolfix: disabled (LARP_RECORD_POOL=0/off)");
            return;
        }
        Err(why) => {
            tracing::warn!("poolfix: {why}; using default expansion");
            PoolConfig::Default
        }
    };

    let Some(rp) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.record_pools) else {
        tracing::debug!("poolfix: no hook table for this build");
        return;
    };

    let expected: [(&str, usize, &[u8]); 3] = [
        ("gpu_slabs_init", rp.gpu_slabs_init.rva, rp.gpu_slabs_init.entry),
        ("frameheap_layout_init", rp.frameheap_layout_init.rva, rp.frameheap_layout_init.entry),
        ("gpupool_count_lookup", rp.gpupool_count_lookup.rva, rp.gpupool_count_lookup.entry),
    ];
    for (name, rva, want) in expected {
        // SAFETY: mapped title image before any title thread runs.
        let got = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, want.len()) };
        if got != want {
            tracing::warn!("poolfix: title+{rva:#x} ({name}) bytes do not match this build; left out");
            return;
        }
    }

    let detours: [(&str, Function, usize, &AtomicUsize); 3] = [
        (
            "gpu_slabs_init",
            rp.gpu_slabs_init,
            hook_gpu_slabs_init as *const () as usize,
            &ORIG_GPU_SLABS_INIT,
        ),
        (
            "frameheap_layout_init",
            rp.frameheap_layout_init,
            hook_frameheap_layout_init as *const () as usize,
            &ORIG_FRAMEHEAP_LAYOUT_INIT,
        ),
        (
            "gpupool_count_lookup",
            rp.gpupool_count_lookup,
            hook_gpupool_count_lookup as *const () as usize,
            &ORIG_GPUPOOL_COUNT_LOOKUP,
        ),
    ];

    match install_all_atomic(
        base,
        &detours,
        |addr, entry, rip_rel, hook, orig| {
            // SAFETY: all 3 sites verified above before any title thread runs.
            unsafe { larp_loader::detour(addr, entry, rip_rel, hook, orig) }.map_err(|e| e.to_string())
        },
        |addr, orig| unsafe { restore_code_bytes(addr, orig) },
    ) {
        Ok(placed) => {
            let _ = AT.set(At { rp, base, cfg });
            let arm_matcb = on256_env_enabled()
                && larp_game::hooks::hooks(blake3_hex).is_some_and(|h| h.on256_extended.is_some());
            MATCB_ARMED.store(arm_matcb, Ordering::Release);
            tracing::info!(
                "poolfix: record48 + 32-byte GPU pool expansion installed ({placed}/3 hooks; matcb +46 MiB armed={arm_matcb})"
            );
        }
        Err(why) => {
            tracing::warn!("poolfix: {why}");
        }
    }
}

/// Retail 1.0.2.1 executable BLAKE3 for the worker-thread object pool hooks.
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const WORKER_POOL_ENV: &str = "LARP_POOL_ROOM";
const WORKER_LOOKUP_RVA: usize = 0x50C_EF40;
const WORKER_LOOKUP_PROLOGUE: [u8; 6] = [0x85, 0xD2, 0x74, 0x2A, 0x41, 0x89];
/// Strict ceiling under the 17-bit `0x1FFFE` empty free-list sentinel.
const WORKER_POOL_CAP: u32 = 0x1_FFF0;
const WORKER_POOL_SCALE: u32 = 2;
const WORKER_ROOM_OFF: usize = 0x0C;
const WORKER_USED_OFF: usize = 0x10;
const WORKER_TELEMETRY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Clone, Copy)]
struct WorkerPoolSpec {
    call_rva: usize,
    mov_r8d_rva: usize,
    hash: u32,
    global_rva: usize,
    stride: u32,
}

/// Retail lock-free object pools doubled under `LARP_POOL_ROOM` (first 3 attributed to
/// `46-ravana ab3d2b8c`; 4th `0x77e92dfa` 48-byte pointer-set node pool fixes GH #12
/// `0x80000003` at `title+0x3e42d40`, 18-bit index packing `<= 0x3_FFE0`, 0 fixed-size
/// companion arrays).
const WORKER_POOLS: [WorkerPoolSpec; 4] = [
    WorkerPoolSpec { call_rva: 0x5AB_B940, mov_r8d_rva: 0x5AB_B92D, hash: 0x1EFC_75E3, global_rva: 0x98F_14D0, stride: 192 },
    WorkerPoolSpec { call_rva: 0x5AB_BA40, mov_r8d_rva: 0x5AB_BA2D, hash: 0xDA79_3F18, global_rva: 0x98F_14D8, stride: 544 },
    WorkerPoolSpec { call_rva: 0x5AB_BE40, mov_r8d_rva: 0x5AB_BE2D, hash: 0x89FD_A7D2, global_rva: 0x98F_14E0, stride: 224 },
    WorkerPoolSpec { call_rva: 0x1D4_B890, mov_r8d_rva: 0x1D4_B87D, hash: 0x77E9_2DFA, global_rva: 0x98C_C210, stride: 48 },
];

static WORKER_LOOKUP_AT: AtomicUsize = AtomicUsize::new(0);
static WORKER_BASE: AtomicUsize = AtomicUsize::new(0);
static WORKER_GROWN: AtomicBool = AtomicBool::new(false);
static WORKER_ASKED: [AtomicU32; WORKER_POOLS.len()] = [const { AtomicU32::new(0) }; WORKER_POOLS.len()];
static WORKER_PEAKS: [AtomicU32; WORKER_POOLS.len()] = [const { AtomicU32::new(0) }; WORKER_POOLS.len()];
static WORKER_TELEMETRY_STARTED: AtomicBool = AtomicBool::new(false);

fn parse_pool_room_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|raw| {
        matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Doubles `asked`, capped at `WORKER_POOL_CAP`, without ever shrinking an
/// already-larger requested capacity.
const fn worker_pool_target(asked: u32) -> u32 {
    let doubled = asked.saturating_mul(WORKER_POOL_SCALE);
    let ceiling = if asked > WORKER_POOL_CAP { asked } else { WORKER_POOL_CAP };
    if doubled > ceiling { ceiling } else { doubled }
}

fn expected_mov_r8d(hash: u32) -> [u8; 6] {
    let le = hash.to_le_bytes();
    [0x41, 0xB8, le[0], le[1], le[2], le[3]]
}

fn expected_call_rel32(call_rva: usize, target_rva: usize) -> Option<[u8; 5]> {
    let next = call_rva.checked_add(5)? as i128;
    let delta = target_rva as i128 - next;
    let rel = i32::try_from(delta).ok()?;
    let le = rel.to_le_bytes();
    Some([0xE8, le[0], le[1], le[2], le[3]])
}

extern "system" fn hook_worker_pool_size(buckets: usize, count: u32, hash: u32, fallback: u32) -> u32 {
    let addr = WORKER_LOOKUP_AT.load(Ordering::Acquire);
    // SAFETY: verified retail pool-size lookup stored before call sites are retargeted.
    let orig: extern "system" fn(usize, u32, u32, u32) -> u32 = unsafe { std::mem::transmute(addr) };
    let asked = orig(buckets, count, hash, fallback);
    let Some(idx) = WORKER_POOLS.iter().position(|spec| spec.hash == hash) else {
        return asked;
    };
    let room = worker_pool_target(asked);
    WORKER_ASKED[idx].store(asked, Ordering::Relaxed);
    tracing::info!(
        hash = format_args!("{hash:#010x}"),
        stride = WORKER_POOLS[idx].stride,
        asked,
        room,
        "poolfix: expanded worker-thread object pool ({WORKER_POOL_ENV})"
    );
    room
}

fn read_process_bytes(address: usize, out: &mut [u8]) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn ReadProcessMemory(
            process: isize,
            base: *const core::ffi::c_void,
            buf: *mut core::ffi::c_void,
            size: usize,
            read: *mut usize,
        ) -> i32;
    }
    if address < 0x1_0000 || address.checked_add(out.len()).is_none() {
        return false;
    }
    let mut copied = 0usize;
    // SAFETY: `out` is writable for `out.len()` bytes; kernel validates `address`.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const core::ffi::c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &mut copied,
        )
    };
    ok != 0 && copied == out.len()
}

fn read_process_u32(address: usize) -> Option<u32> {
    let mut buf = [0u8; 4];
    read_process_bytes(address, &mut buf).then(|| u32::from_le_bytes(buf))
}

fn read_process_ptr(address: usize) -> Option<usize> {
    let mut buf = [0u8; 8];
    read_process_bytes(address, &mut buf)
        .then(|| usize::try_from(u64::from_le_bytes(buf)).ok())
        .flatten()
        .filter(|&ptr| ptr >= 0x1_0000)
}

fn format_worker_pool_slot(base: usize, idx: usize, spec: &WorkerPoolSpec) -> Option<String> {
    let ptr = base.checked_add(spec.global_rva).and_then(read_process_ptr)?;
    let used = read_process_u32(ptr.checked_add(WORKER_USED_OFF)?)?;
    let room = read_process_u32(ptr.checked_add(WORKER_ROOM_OFF)?)?;
    let peak = WORKER_PEAKS[idx].fetch_max(used, Ordering::Relaxed).max(used);
    Some(format!("{used}/{peak}/{room}"))
}

fn spawn_worker_pool_telemetry() {
    if cfg!(test) {
        return;
    }
    if WORKER_TELEMETRY_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-worker-pools".to_owned())
        .spawn(|| {
            let mut any_seen = false;
            let mut synced_lazy = [(0u64, [0u64; ARENA4_LAZY_BITMAP_WORDS]); ARENA4_LAZY_MAX_SLOTS];
            loop {
                std::thread::sleep(WORKER_TELEMETRY_INTERVAL);
                if ARENA4_LAZY_ENABLED.load(Ordering::Acquire) {
                    sync_arena4_lazy_valloc_tracking(&mut synced_lazy);
                    let stats = arena4_lazy_stats();
                    tracing::info!(
                        armed = stats.spans > 0,
                        spans = stats.spans,
                        reserved_mib = stats.reserved_bytes >> 20,
                        committed_kib = stats.committed_bytes >> 10,
                        demand_faults = stats.demand_faults,
                        first_rip = format_args!("{:#x}", stats.first_rip),
                        first_off = format_args!("{:#x}", stats.first_off),
                        saved_mib = stats.reserved_bytes.saturating_sub(stats.committed_bytes) >> 20,
                        "poolfix: WL3-M2 arena4_lazy status"
                    );
                }
                let base = WORKER_BASE.load(Ordering::Acquire);
                if base == 0 {
                    continue;
                }
                let samples = std::array::from_fn::<_, { WORKER_POOLS.len() }, _>(|i| {
                    format_worker_pool_slot(base, i, &WORKER_POOLS[i])
                });
                if !any_seen && !samples.iter().any(Option::is_some) {
                    continue;
                }
                any_seen = true;
                let labels = samples.map(|s| s.unwrap_or_else(|| "-".to_owned()));
                let asked = WORKER_ASKED.each_ref().map(|a| a.load(Ordering::Relaxed));
                tracing::info!(
                    pool_192 = %labels[0],
                    pool_544 = %labels[1],
                    pool_224 = %labels[2],
                    pool_48_set = %labels[3],
                    asked = ?asked,
                    grown = WORKER_GROWN.load(Ordering::Acquire),
                    give_back_waiting = GIVE_BACK_GUARD.waiting.load(Ordering::Relaxed),
                    give_back_spilled = GIVE_BACK_GUARD.spilled.load(Ordering::Relaxed),
                    give_back_drained = GIVE_BACK_GUARD.drained.load(Ordering::Relaxed),
                    give_back_dropped = GIVE_BACK_GUARD.dropped.load(Ordering::Relaxed),
                    give_back_peak_waiting = GIVE_BACK_GUARD.peak_waiting.load(Ordering::Relaxed),
                    "poolfix: worker-thread object pools used/peak/room ({WORKER_POOL_ENV})"
                );
                if ARENA4_ENABLED.load(Ordering::Acquire) {
                    if ARENA4_LAZY_ENABLED.load(Ordering::Acquire) {
                        let stats = arena4_lazy_stats();
                        let (primary_base, primary_len) = arena4_lazy_primary_span();
                        tracing::info!(
                            armed = stats.spans > 0,
                            lazy = true,
                            base = format_args!("{primary_base:#x}"),
                            len_mib = primary_len >> 20,
                            committed_kib = stats.committed_bytes >> 10,
                            faults = stats.demand_faults,
                            first_rip = format_args!("{:#x}", stats.first_rip),
                            first_off = format_args!("{:#x}", stats.first_off),
                            "poolfix: WL3-M2 arena4 canary status"
                        );
                    } else {
                        let base = ARENA4_CANARY_BASE.load(Ordering::Acquire);
                        let end = ARENA4_CANARY_END.load(Ordering::Acquire);
                        let (faults, first_rip, first_off) = arena4_canary_stats();
                        tracing::info!(
                            armed = base != 0 && end > base,
                            base = format_args!("{base:#x}"),
                            len_mib = end.saturating_sub(base) >> 20,
                            faults,
                            first_rip = format_args!("{first_rip:#x}"),
                            first_off = format_args!("{first_off:#x}"),
                            "poolfix: WL3-M2 arena4 canary status"
                        );
                    }
                }
            }
        });
}

fn install_worker_pools(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    let raw = std::env::var(WORKER_POOL_ENV).ok();
    let enabled = parse_pool_room_enabled(raw.as_deref());
    WORKER_BASE.store(base, Ordering::Release);
    if !enabled {
        tracing::info!("poolfix: worker-thread pool growth disabled ({WORKER_POOL_ENV}=0/off); telemetry remains active");
        spawn_worker_pool_telemetry();
        return;
    }
    let mut prologue = [0u8; WORKER_LOOKUP_PROLOGUE.len()];
    if !read_process_bytes(base.wrapping_add(WORKER_LOOKUP_RVA), &mut prologue)
        || prologue != WORKER_LOOKUP_PROLOGUE
    {
        tracing::warn!(
            "poolfix: worker pool lookup at title+{WORKER_LOOKUP_RVA:#x} bytes mismatch; left stock ({WORKER_POOL_ENV})"
        );
        spawn_worker_pool_telemetry();
        return;
    }
    let total_pools = WORKER_POOLS.len();
    let mut expected_calls = [[0u8; 5]; WORKER_POOLS.len()];
    for (idx, spec) in WORKER_POOLS.iter().enumerate() {
        let want_mov = expected_mov_r8d(spec.hash);
        let mut got_mov = [0u8; 6];
        if !read_process_bytes(base.wrapping_add(spec.mov_r8d_rva), &mut got_mov) || got_mov != want_mov {
            tracing::warn!(
                hash = format_args!("{:#010x}", spec.hash),
                rva = format_args!("{:#x}", spec.mov_r8d_rva),
                "poolfix: worker pool mov r8d hash mismatch; left all {total_pools} pools stock ({WORKER_POOL_ENV})"
            );
            spawn_worker_pool_telemetry();
            return;
        }
        let Some(want_call) = expected_call_rel32(spec.call_rva, WORKER_LOOKUP_RVA) else {
            return;
        };
        let mut got_call = [0u8; 5];
        if !read_process_bytes(base.wrapping_add(spec.call_rva), &mut got_call) || got_call != want_call {
            tracing::warn!(
                hash = format_args!("{:#010x}", spec.hash),
                rva = format_args!("{:#x}", spec.call_rva),
                "poolfix: worker pool call site mismatch; left all {total_pools} pools stock ({WORKER_POOL_ENV})"
            );
            spawn_worker_pool_telemetry();
            return;
        }
        expected_calls[idx] = want_call;
    }
    WORKER_LOOKUP_AT.store(base + WORKER_LOOKUP_RVA, Ordering::Release);
    let hook = hook_worker_pool_size as *const () as usize;
    let mut placed = 0usize;
    for (spec, call_bytes) in WORKER_POOLS.iter().zip(expected_calls.iter()) {
        // SAFETY: exact retail image mapped at `base`, all bytes verified above, no title thread runs yet.
        match unsafe { larp_loader::call_site(base + spec.call_rva, call_bytes, hook) } {
            Ok(()) => placed += 1,
            Err(e) => tracing::warn!(
                hash = format_args!("{:#010x}", spec.hash),
                rva = format_args!("{:#x}", spec.call_rva),
                "poolfix: worker pool call site not retargeted: {e}"
            ),
        }
    }
    if placed > 0 {
        WORKER_GROWN.store(true, Ordering::Release);
        tracing::info!("poolfix: worker-thread object pool 2x growth installed ({placed}/{total_pools} sites, cap {WORKER_POOL_CAP:#x})");
    }
    spawn_worker_pool_telemetry();
}

// ---------------------------------------------------------------------------
// NS3-1.4 Tier A #5: Bounded overflow guard for the shared 24-pool deferred-free
// ring writer (`SymbolId::PoolGiveBack`). Adapted from
// `128-claudetheftauto-hustler` `crates/hustler-pc/src/render/crowd.rs`
// (`GPL-3.0-or-later`, Mercinarie88 original).
//
// Retail `give_back(pool: u8, place: u32)` blindly executes `lock xadd` on
// `LISTED` and writes `(pool & 0xFF) | (place << 8)` into the active 40,000-slot
// ring with zero bounds check. When multiple pools return objects together and
// `LISTED` reaches `40_000`, stock corrupts adjacent BSS memory. Our
// `.pdata`-registered `AtomicRelayHook` claims slots strictly below `40_000`,
// spills overflow entries into a bounded `Mutex<Vec<u32>>` (`GIVE_BACK_OVERFLOW_CAP`),
// and drains up to `GIVE_BACK_DRAIN_PER_CALL` (64) entries per subsequent call
// once the next frame flips `TURN`.
// ---------------------------------------------------------------------------

/// Maximum deferred entries retained in the overflow queue (262,144 * 4 B = 1 MiB).
const GIVE_BACK_OVERFLOW_CAP: usize = 262_144;
/// Maximum deferred entries drained into the active ring per `give_back` call.
const GIVE_BACK_DRAIN_PER_CALL: usize = 64;
/// Sentinel indicating no pending spill turn-gate is active.
const NO_SPILL_TURN: u32 = u32::MAX;

struct GiveBackGuard {
    late: Mutex<Vec<u32>>,
    cap: usize,
    waiting: AtomicUsize,
    peak_waiting: AtomicUsize,
    spill_turn: AtomicU32,
    spilled: AtomicU64,
    drained: AtomicU64,
    dropped: AtomicU64,
}

impl GiveBackGuard {
    const fn new() -> Self {
        Self::with_cap(GIVE_BACK_OVERFLOW_CAP)
    }

    const fn with_cap(cap: usize) -> Self {
        Self {
            late: Mutex::new(Vec::new()),
            cap,
            waiting: AtomicUsize::new(0),
            peak_waiting: AtomicUsize::new(0),
            spill_turn: AtomicU32::new(NO_SPILL_TURN),
            spilled: AtomicU64::new(0),
            drained: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Writes `entry` into the active deferred-free ring if `LISTED < 40_000`.
    ///
    /// # Safety
    /// `lists`, `listed`, and `turn` must point to the live BSS ring storage
    /// (`2 * GIVE_BACK_RING_STEP` bytes, `u32`, `u32`).
    unsafe fn try_push_ring(&self, [lists, listed, turn]: [usize; 3], entry: u32) -> bool {
        // SAFETY: caller guarantees valid shared atomic ring counter.
        let count = unsafe { AtomicU32::from_ptr(listed as *mut u32) };
        let Ok(slot) = count.fetch_update(
            Ordering::AcqRel,
            Ordering::Relaxed,
            |n| (n < ns3_14::GIVE_BACK_RING_CAP).then_some(n + 1),
        ) else {
            return false;
        };
        // SAFETY: `slot < GIVE_BACK_RING_CAP` is exclusively owned by this caller;
        // `list_idx` is masked to `0..=1`, keeping offset strictly inside both rings.
        unsafe {
            let list_idx = AtomicU32::from_ptr(turn as *mut u32).load(Ordering::Acquire) as usize & 1;
            let addr = lists
                + list_idx * ns3_14::GIVE_BACK_RING_STEP
                + ns3_14::GIVE_BACK_RING_FIRST
                + 4 * slot as usize;
            AtomicU32::from_ptr(addr as *mut u32).store(entry, Ordering::Release);
        }
        true
    }

    /// Bounded replacement for retail `pool_give_back(pool: u8, place: u32)`.
    ///
    /// # Safety
    /// Same requirements as [`Self::try_push_ring`].
    unsafe fn give_back(&self, at: [usize; 3], pool: u32, place: u32) {
        let entry = (pool & 0xFF) | (place << 8);
        // SAFETY: caller guarantees live ring pointers.
        if !unsafe { self.try_push_ring(at, entry) } {
            let turn_now = unsafe { AtomicU32::from_ptr(at[2] as *mut u32).load(Ordering::Acquire) } & 1;
            let mut late = self.late.lock().unwrap_or_else(|e| e.into_inner());
            if late.len() >= self.cap {
                let dropped = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
                let waiting = late.len();
                drop(late);
                if dropped.is_power_of_two() {
                    tracing::error!(
                        cap = self.cap,
                        waiting,
                        dropped,
                        "poolfix: deferred-free overflow queue reached safe cap; dropping excess entry (logged at powers of 2)"
                    );
                }
                return;
            }
            late.push(entry);
            let waiting = late.len();
            self.spill_turn.store(turn_now, Ordering::Release);
            self.waiting.store(waiting, Ordering::Release);
            self.peak_waiting.fetch_max(waiting, Ordering::Relaxed);
            let spilled = self.spilled.fetch_add(1, Ordering::Relaxed) + 1;
            drop(late);
            if spilled.is_power_of_two() {
                tracing::warn!(
                    ring_cap = ns3_14::GIVE_BACK_RING_CAP,
                    waiting,
                    spilled,
                    "poolfix: shared 24-pool deferred-free ring full; spilled entry for next turn flip (logged at powers of 2)"
                );
            }
            return;
        }

        // Empty-queue fast path: single atomic acquire load, zero mutex traffic.
        if self.waiting.load(Ordering::Acquire) == 0 {
            return;
        }
        // SAFETY: caller guarantees live `TURN` word pointer.
        let turn_now = unsafe { AtomicU32::from_ptr(at[2] as *mut u32).load(Ordering::Acquire) } & 1;
        let spill_turn = self.spill_turn.load(Ordering::Acquire);
        if spill_turn != NO_SPILL_TURN && turn_now == spill_turn {
            return;
        }
        if let Ok(mut late) = self.late.try_lock() {
            let spill_turn = self.spill_turn.load(Ordering::Acquire);
            if spill_turn != NO_SPILL_TURN && turn_now == spill_turn {
                return;
            }
            let mut drained_now = 0u64;
            for _ in 0..GIVE_BACK_DRAIN_PER_CALL {
                let Some(&queued) = late.last() else { break };
                // SAFETY: caller guarantees live ring pointers.
                if !unsafe { self.try_push_ring(at, queued) } {
                    break;
                }
                late.pop();
                drained_now += 1;
            }
            let rem = late.len();
            self.waiting.store(rem, Ordering::Release);
            if rem == 0 {
                self.spill_turn.store(NO_SPILL_TURN, Ordering::Release);
            }
            if drained_now != 0 {
                self.drained.fetch_add(drained_now, Ordering::Relaxed);
            }
        }
    }
}

static GIVE_BACK_GUARD: GiveBackGuard = GiveBackGuard::new();
static GIVE_BACK_LISTS_ADDR: AtomicUsize = AtomicUsize::new(0);
static GIVE_BACK_LISTED_ADDR: AtomicUsize = AtomicUsize::new(0);
static GIVE_BACK_TURN_ADDR: AtomicUsize = AtomicUsize::new(0);
static GIVE_BACK_RELAY: OnceLock<larp_loader::AtomicRelayHook> = OnceLock::new();

extern "system" fn hook_pool_give_back(pool: u8, place: u32) {
    let lists = GIVE_BACK_LISTS_ADDR.load(Ordering::Acquire);
    let listed = GIVE_BACK_LISTED_ADDR.load(Ordering::Acquire);
    let turn = GIVE_BACK_TURN_ADDR.load(Ordering::Acquire);
    if lists == 0 || listed == 0 || turn == 0 {
        return;
    }
    // SAFETY: resolved and verified from retail `1.0.2.1` `TitleDb` before hook activation.
    unsafe { GIVE_BACK_GUARD.give_back([lists, listed, turn], u32::from(pool), place) };
}

fn pe_image_size(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` points to the mapped title PE header before title threads run.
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

fn install_give_back_guard(blake3_hex: &str, base: usize) {
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(blake3_hex) {
        return;
    }
    if GIVE_BACK_RELAY.get().is_some() {
        return;
    }
    let (Some(entry), Some(target), Some(lists), Some(listed), Some(turn)) = (
        db.get(SymbolId::PoolGiveBack),
        db.resolve(base, SymbolId::PoolGiveBack),
        db.resolve(base, SymbolId::PoolGiveBackLists),
        db.resolve(base, SymbolId::PoolGiveBackListed),
        db.resolve(base, SymbolId::PoolGiveBackTurn),
    ) else {
        tracing::warn!("poolfix: NS3-1.4 TitleDb symbols missing; give_back left stock");
        return;
    };
    let Some(image_size) = pe_image_size(base) else {
        tracing::warn!("poolfix: could not read PE SizeOfImage; give_back left stock");
        return;
    };
    let end = (entry.rva as usize).saturating_add(entry.mask_byte_len());
    if end > image_size {
        tracing::warn!(
            rva = format_args!("{:#x}", entry.rva),
            image_size,
            "poolfix: pool_give_back outside mapped image; left stock"
        );
        return;
    }
    // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads run.
    if let Err(err) = unsafe { db.verify_prologue(base, entry) } {
        tracing::warn!(symbol = entry.name, %err, "poolfix: pool_give_back prologue mismatch; left stock");
        return;
    }
    GIVE_BACK_LISTS_ADDR.store(lists, Ordering::Release);
    GIVE_BACK_LISTED_ADDR.store(listed, Ordering::Release);
    GIVE_BACK_TURN_ADDR.store(turn, Ordering::Release);

    let Ok(zone) = larp_loader::RelayZone::create_near(base, image_size, 0x1_0000, 0x4000) else {
        tracing::warn!("poolfix: failed to reserve .pdata RelayZone for pool_give_back; left stock");
        return;
    };
    // SAFETY: exact 51-byte retail `1.0.2.1` leaf function verified above before title threads start.
    match unsafe {
        zone.install(
            target,
            ns3_14::GIVE_BACK_LEN,
            hook_pool_give_back as *const () as usize,
            HookMode::Replace,
        )
    } {
        Ok(relay) => {
            let _ = zone.seal();
            let _ = GIVE_BACK_RELAY.set(relay);
            tracing::info!(
                ring_cap = ns3_14::GIVE_BACK_RING_CAP,
                overflow_cap = GIVE_BACK_OVERFLOW_CAP,
                drain_per_call = GIVE_BACK_DRAIN_PER_CALL,
                "poolfix: installed .pdata-safe bounded overflow guard for shared 24-pool deferred-free ring (NS3-1.4)"
            );
        }
        Err(err) => {
            tracing::warn!(%err, "poolfix: AtomicRelayHook install failed for pool_give_back; left stock");
        }
    }
}

// ---------------------------------------------------------------------------
// V7-E6 Pillar 2: Retail 1.0.2.1 10->15 recorder cap lift via coordinated
// pre-`subrender` `move_data` relocation of ALL 8 static 12-slot `.data` BSS
// arrays (345 verified RIP-relative xrefs) + `title+0x247116E` `0x0FFF -> 0xFFFF`
// patch (`LARP_RECORDER_CAP_LIFT=0|1|force`, default `0`, strictly fail-closed).
//
// Exhaustive static scan of `game_scarlett_master.exe` (default PE image base,
// `.text` `0x1000..0x5f40966`, `.data` `0x67e2000..0xabce398`) proved:
//
// 1. `title+0x75E7EB8` (RVA `0x75E_7EB8`, `.data` BSS, `u16` slot-allocator bitmask,
//    stock `0x0FFF` = 12 slots `0..=11`) has **EXACTLY 4** RIP-relative xrefs:
//      - `title+0x247116E` (init): `66 c7 05 41 6d 17 05 ff 0f` (`mov word [rip+0x5176d41], 0x0FFF`)
//      - `title+0x24751CE` (free): `66 f0 09 05 e0 2c 17 05`    (`lock or word [rip+0x5172ce0], ax`)
//      - `title+0x5EB21B0` (read): `66 8b 15 01 5d 73 01`       (`mov dx, word [rip+0x1735d01]`)
//      - `title+0x5EB21C7` (CAS):  `66 f0 44 0f b1 0d ea 5c 73 01` (`lock cmpxchg word [rip+0x1735cea], r9w`)
//
// 2. `[obj + 0x12190]` is loaded at **473** `.text` sites and indexes **8 packed
//    static `.data` BSS arrays** (NOT `title+0xA943AC0`!):
//      - `title+0x75E7EC0` (`12 x 8 = 0x60` B -> `16 x 8 = 0x80` B, 2 refs)
//      - `title+0x75E7F20` (`12 x 8 = 0x60` B -> `16 x 8 = 0x80` B, 2 refs)
//      - `title+0x9AB3B80` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 92 refs)
//      - `title+0x9AB3BB0` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 81 refs)
//      - `title+0x9AB3BE0` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 80 refs)
//      - `title+0x9AB3C10` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 78 refs)
//      - `title+0x75E8F34` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 5 refs)
//      - `title+0x75E8F80` (`12 x 4 = 0x30` B -> `16 x 4 = 0x40` B, 5 refs)
//
// 3. Before calling `larp_loader::move_data(base, &CTX_MASK16_BSS_ARRAYS)` and
//    patching `title+0x247116E` `0x0FFF -> 0xFFFF`, we verify all 8 core signatures,
//    exact RIP-relative xref counts (`345`), and **zero interior base+offset
//    folds** (any RIP-relative operand hitting `rva < target < rva + len` or
//    cross-array folded displacement fails closed cleanly to `10` recorders!).
// ---------------------------------------------------------------------------

const RECORDER_CAP_LIFT_ENV: &str = "LARP_RECORDER_CAP_LIFT";
const RECORDER_CAP_LIFT_ALIAS_ENV: &str = "LARP_RECORDER_LIFT";
const RECORDER_SAFE_CAP: usize = 10;
const RECORDER_MIN_CPUS_FOR_LIFT: usize = 24;
const CTX_MASK16_STATIC_ARRAYS: usize = 8;
const CTX_MASK16_STATIC_ARRAY_XREFS: usize = 2 + 2 + 92 + 81 + 80 + 78 + 5 + 5;
const CTX_MASK16_INIT_RVA: usize = 0x247_116E;
const CTX_MASK16_INIT_OLD: [u8; 9] = [0x66, 0xC7, 0x05, 0x41, 0x6D, 0x17, 0x05, 0xFF, 0x0F];
const CTX_MASK16_INIT_NEW: [u8; 9] = [0x66, 0xC7, 0x05, 0x41, 0x6D, 0x17, 0x05, 0xFF, 0xFF];

/// All 8 packed 12-slot `.data` BSS arrays relocated to 16 slots each via
/// `larp_loader::move_data` before `title+0x247116E` is widened from `0x0FFF` to `0xFFFF`.
const CTX_MASK16_BSS_ARRAYS: [larp_loader::Moved; CTX_MASK16_STATIC_ARRAYS] = [
    larp_loader::Moved { rva: 0x75E_7EC0, len: 12 * 8, room: 16 * 8, sites: 2, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x75E_7F20, len: 12 * 8, room: 16 * 8, sites: 2, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x9AB_3B80, len: 12 * 4, room: 16 * 4, sites: 92, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x9AB_3BB0, len: 12 * 4, room: 16 * 4, sites: 81, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x9AB_3BE0, len: 12 * 4, room: 16 * 4, sites: 80, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x9AB_3C10, len: 12 * 4, room: 16 * 4, sites: 78, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x75E_8F34, len: 12 * 4, room: 16 * 4, sites: 5, extra: &[], fields: &[] },
    larp_loader::Moved { rva: 0x75E_8F80, len: 12 * 4, room: 16 * 4, sites: 5, extra: &[], fields: &[] },
];

static LIFTED_RECORDER_CAP: AtomicUsize = AtomicUsize::new(0);
static RECORDER_LIFT_DONE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
struct SigSite {
    name: &'static str,
    rva: usize,
    bytes: &'static [u8],
}

/// All 4 exact RIP-relative instructions touching `title+0x75E7EB8` (`ctx_mask16`).
const CTX_MASK16_SITES: [SigSite; 4] = [
    SigSite {
        name: "ctx_mask16_init_0fff",
        rva: CTX_MASK16_INIT_RVA,
        bytes: &CTX_MASK16_INIT_OLD,
    },
    SigSite {
        name: "ctx_mask16_free_lock_or",
        rva: 0x247_51D0,
        bytes: &[0x66, 0xF0, 0x09, 0x05, 0xE0, 0x2C, 0x17, 0x05],
    },
    SigSite {
        name: "ctx_mask16_alloc_read",
        rva: 0x5EB_21B0,
        bytes: &[0x66, 0x8B, 0x15, 0x01, 0x5D, 0x73, 0x01],
    },
    SigSite {
        name: "ctx_mask16_alloc_cas",
        rva: 0x5EB_21C4,
        bytes: &[0x66, 0xF0, 0x44, 0x0F, 0xB1, 0x0D, 0xEA, 0x5C, 0x73, 0x01],
    },
];

/// All 4 exact RIP-relative `lea` instructions touching `title+0x75E7EC0` and `title+0x75E7F20`.
const CTX_PTR_TABLE_SITES: [SigSite; 4] = [
    SigSite {
        name: "ctx_ptr_a_dtor",
        rva: 0x249_0D3D,
        bytes: &[0x48, 0x8D, 0x1D, 0x7C, 0x71, 0x15, 0x05],
    },
    SigSite {
        name: "ctx_ptr_a_alloc",
        rva: 0x4E6_B09D,
        bytes: &[0x48, 0x8D, 0x3D, 0x1C, 0xCE, 0x77, 0x02],
    },
    SigSite {
        name: "ctx_ptr_b_dtor",
        rva: 0x249_0D5A,
        bytes: &[0x48, 0x8D, 0x0D, 0xBF, 0x71, 0x15, 0x05],
    },
    SigSite {
        name: "ctx_ptr_b_alloc",
        rva: 0x4E6_B0FD,
        bytes: &[0x48, 0x8D, 0x15, 0x1C, 0xCE, 0x77, 0x02],
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiftMode {
    Off,
    Auto,
    On,
    Force,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiftDecision {
    Disabled,
    BelowCpuThreshold { usable_cpus: usize },
    SignatureMismatch { site: &'static str, rva: usize },
    InteriorFold { insn_rva: u32, range_rva: u32, offset: u32 },
    XrefCountMismatch { range_rva: u32, found: u32, expected: u32 },
    MoveFailed,
    PatchFailed,
    Lifted { target_cap: usize, forced: bool, array_count: usize, total_xrefs: usize },
}

fn parse_recorder_cap_lift_mode(raw: Option<&str>) -> LiftMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => LiftMode::Off,
        Some("force") => LiftMode::Force,
        Some("1" | "on" | "true" | "yes") => LiftMode::On,
        None | Some("" | "auto") => LiftMode::Auto,
        _ => LiftMode::Auto,
    }
}

/// Target lifted recorder ceiling for high-core hosts once all packed 12-slot
/// BSS arrays are relocated (`14` on `12C/24T`, `15` on `>=16C/32T`, keeping
/// `8` recorders on `8C/16T`; `14` on `=1`/`=force` below 24 LPs).
fn lifted_recorder_target(usable_cpus: usize, force: bool) -> usize {
    if usable_cpus >= 32 {
        15
    } else if usable_cpus >= RECORDER_MIN_CPUS_FOR_LIFT || force {
        14
    } else {
        RECORDER_SAFE_CAP
    }
}

fn verify_ctx_sites(mut read: impl FnMut(usize, &mut [u8]) -> bool) -> Result<(), SigSite> {
    let mut buf = [0u8; 16];
    for site in CTX_MASK16_SITES.iter().chain(CTX_PTR_TABLE_SITES.iter()).copied() {
        let slot = &mut buf[..site.bytes.len()];
        if !read(site.rva, slot) || slot != site.bytes {
            return Err(site);
        }
    }
    Ok(())
}

/// Scans executable code bytes for RIP-relative references into `moved`.
/// Rejects ANY interior target (`rva < target < rva + len`) or xref-count mismatch
/// before `larp_loader::move_data` touches a single byte of code.
#[cfg(test)]
fn scan_zero_interior_folds(
    base: u64,
    code_rva: u32,
    code_bytes: &[u8],
    moved: &[larp_loader::Moved],
) -> Result<[u32; CTX_MASK16_STATIC_ARRAYS], LiftDecision> {
    let counts = scan_section_counts(base, code_rva, code_bytes, moved)?;
    for (idx, m) in moved.iter().enumerate() {
        if counts[idx] != m.sites {
            return Err(LiftDecision::XrefCountMismatch {
                range_rva: m.rva,
                found: counts[idx],
                expected: m.sites,
            });
        }
    }
    Ok(counts)
}

/// Scans executable sections of the mapped PE32+ image at `base` using
/// [`scan_zero_interior_folds`], failing closed on malformed headers or folds.
///
/// # Safety
/// `base` must point to a mapped PE32+ image whose `.text` sections are readable.
unsafe fn verify_image_zero_interior_folds(
    base: usize,
    moved: &[larp_loader::Moved],
) -> Result<(), LiftDecision> {
    // SAFETY: caller guarantees mapped PE32+ image.
    let sections = unsafe {
        let u16_at = |off: usize| ((base + off) as *const u16).read_unaligned();
        let u32_at = |off: usize| ((base + off) as *const u32).read_unaligned();
        if u16_at(0) != 0x5A4D {
            return Err(LiftDecision::MoveFailed);
        }
        let pe = u32_at(0x3C) as usize;
        let opt = pe.checked_add(24).ok_or(LiftDecision::MoveFailed)?;
        if u32_at(pe) != 0x4550 || u16_at(opt) != 0x20B {
            return Err(LiftDecision::MoveFailed);
        }
        let count = u16_at(pe + 6) as usize;
        let opt_sz = u16_at(pe + 20) as usize;
        let first = opt.checked_add(opt_sz).ok_or(LiftDecision::MoveFailed)?;
        let mut secs = Vec::new();
        for s in 0..count {
            let at = first + s * 40;
            if u32_at(at + 36) & 0x2000_0000 != 0 {
                let va = u32_at(at + 12);
                let sz = u32_at(at + 8);
                secs.push((va, sz));
            }
        }
        secs
    };
    let mut totals = [0u32; CTX_MASK16_STATIC_ARRAYS];
    for (va, sz) in sections {
        // SAFETY: executable section of mapped image.
        let bytes = unsafe { std::slice::from_raw_parts((base + va as usize) as *const u8, sz as usize) };
        match scan_section_counts(base as u64, va, bytes, moved) {
            Ok(c) => {
                for i in 0..CTX_MASK16_STATIC_ARRAYS {
                    totals[i] = totals[i].saturating_add(c[i]);
                }
            }
            Err(err) => return Err(err),
        }
    }
    for (idx, m) in moved.iter().enumerate() {
        if totals[idx] != m.sites {
            return Err(LiftDecision::XrefCountMismatch {
                range_rva: m.rva,
                found: totals[idx],
                expected: m.sites,
            });
        }
    }
    Ok(())
}

fn scan_section_counts(
    base: u64,
    code_rva: u32,
    code_bytes: &[u8],
    moved: &[larp_loader::Moved],
) -> Result<[u32; CTX_MASK16_STATIC_ARRAYS], LiftDecision> {
    use iced_x86::{Decoder, DecoderOptions};
    let mut counts = [0u32; CTX_MASK16_STATIC_ARRAYS];
    let mut at = 0usize;
    let mut ins = iced_x86::Instruction::default();
    while at < code_bytes.len() {
        if code_bytes[at] == 0xCC {
            at += 1;
            continue;
        }
        let mut decoder = Decoder::with_ip(
            64,
            &code_bytes[at..],
            base + u64::from(code_rva) + at as u64,
            DecoderOptions::NONE,
        );
        let mut good = 0usize;
        while decoder.can_decode() {
            decoder.decode_out(&mut ins);
            if ins.is_invalid() {
                break;
            }
            if ins.is_ip_rel_memory_operand() {
                if let Some(rel) = ins.ip_rel_memory_address().checked_sub(base)
                    && let Ok(target_rva) = u32::try_from(rel)
                {
                    let insn_rva = (ins.ip() - base) as u32;
                    for (idx, m) in moved.iter().enumerate() {
                        let end = m.rva.saturating_add(m.len);
                        if target_rva >= m.rva && target_rva < end {
                            let offset = target_rva - m.rva;
                            if offset != 0 {
                                return Err(LiftDecision::InteriorFold {
                                    insn_rva,
                                    range_rva: m.rva,
                                    offset,
                                });
                            }
                            counts[idx] = counts[idx].saturating_add(1);
                        }
                    }
                }
            }
            good = decoder.position();
        }
        at += good.max(1);
    }
    Ok(counts)
}

fn evaluate_recorder_cap_lift_with(
    mode: LiftMode,
    usable_cpus: usize,
    read: impl FnMut(usize, &mut [u8]) -> bool,
    verify_folds: impl FnOnce() -> Result<(), LiftDecision>,
    relocate_arrays: impl FnOnce() -> Result<(), String>,
    patch_mask: impl FnOnce() -> Result<(), String>,
) -> LiftDecision {
    if mode == LiftMode::Off {
        return LiftDecision::Disabled;
    }
    let forced = matches!(mode, LiftMode::On | LiftMode::Force);
    if !forced && usable_cpus < RECORDER_MIN_CPUS_FOR_LIFT {
        return LiftDecision::BelowCpuThreshold { usable_cpus };
    }
    if let Err(site) = verify_ctx_sites(read) {
        return LiftDecision::SignatureMismatch { site: site.name, rva: site.rva };
    }
    if let Err(fold_err) = verify_folds() {
        return fold_err;
    }
    if relocate_arrays().is_err() {
        return LiftDecision::MoveFailed;
    }
    if patch_mask().is_err() {
        return LiftDecision::PatchFailed;
    }
    LiftDecision::Lifted {
        target_cap: lifted_recorder_target(usable_cpus, forced),
        forced,
        array_count: CTX_MASK16_STATIC_ARRAYS,
        total_xrefs: CTX_MASK16_STATIC_ARRAY_XREFS,
    }
}

/// Returns the lifted recorder cap (`Some(14..=15)`) after successful
/// `move_data` relocation + `title+0x247116E` `0x0FFF -> 0xFFFF` patch.
#[allow(dead_code)]
pub fn lifted_recorder_cap() -> Option<usize> {
    let cap = LIFTED_RECORDER_CAP.load(Ordering::Acquire);
    (cap > RECORDER_SAFE_CAP).then_some(cap)
}

/// Pre-`subrender` entry point: call right before `subrender::recording_threads`
/// so `subrender.rs:1083` observes `0xFFFF` at `title+0x247116E`. Also invoked
/// idempotently from `poolfix::install` if not called earlier.
pub fn pre_subrender_recorder_lift(blake3_hex: &str, base: usize) -> Option<usize> {
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return None;
    }
    if RECORDER_LIFT_DONE.swap(true, Ordering::AcqRel) {
        return lifted_recorder_cap();
    }
    let raw_mode = std::env::var(RECORDER_CAP_LIFT_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var(RECORDER_CAP_LIFT_ALIAS_ENV).ok());
    let mode = parse_recorder_cap_lift_mode(raw_mode.as_deref());
    if mode == LiftMode::Off {
        return None;
    }
    let usable = larp_hle::cpus::usable();
    let decision = evaluate_recorder_cap_lift_with(
        mode,
        usable,
        |rva, buf| read_process_bytes(base.wrapping_add(rva), buf),
        || unsafe { verify_image_zero_interior_folds(base, &CTX_MASK16_BSS_ARRAYS) },
        || {
            // SAFETY: single-threaded before title entry; exact 8 arrays verified above.
            unsafe { larp_loader::move_data(base, &CTX_MASK16_BSS_ARRAYS) }
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
        || {
            // SAFETY: called strictly after all 8 arrays relocated cleanly with `move_data`.
            unsafe {
                larp_loader::patch(
                    base + CTX_MASK16_INIT_RVA,
                    &CTX_MASK16_INIT_OLD,
                    &CTX_MASK16_INIT_NEW,
                )
            }
            .map_err(|e| e.to_string())
        },
    );
    match decision {
        LiftDecision::Disabled => None,
        LiftDecision::BelowCpuThreshold { usable_cpus } => {
            tracing::info!(
                usable_cpus,
                min_cpus = RECORDER_MIN_CPUS_FOR_LIFT,
                "poolfix: {RECORDER_CAP_LIFT_ENV}=auto kept at {RECORDER_SAFE_CAP} recorders (< {RECORDER_MIN_CPUS_FOR_LIFT} usable CPUs; set =1 to force)"
            );
            None
        }
        LiftDecision::SignatureMismatch { site, rva } => {
            tracing::warn!(
                site,
                rva = format_args!("{rva:#x}"),
                "poolfix: {RECORDER_CAP_LIFT_ENV} byte signature mismatch; fail-closed at {RECORDER_SAFE_CAP} recorders"
            );
            None
        }
        LiftDecision::InteriorFold { insn_rva, range_rva, offset } => {
            tracing::warn!(
                insn_rva = format_args!("{insn_rva:#x}"),
                range_rva = format_args!("{range_rva:#x}"),
                offset = format_args!("{offset:#x}"),
                "poolfix: {RECORDER_CAP_LIFT_ENV} rejected interior base+offset fold; fail-closed at {RECORDER_SAFE_CAP} recorders"
            );
            None
        }
        LiftDecision::XrefCountMismatch { range_rva, found, expected } => {
            tracing::warn!(
                range_rva = format_args!("{range_rva:#x}"),
                found,
                expected,
                "poolfix: {RECORDER_CAP_LIFT_ENV} xref count mismatch; fail-closed at {RECORDER_SAFE_CAP} recorders"
            );
            None
        }
        LiftDecision::MoveFailed => {
            tracing::warn!(
                "poolfix: {RECORDER_CAP_LIFT_ENV} move_data relocation failed; fail-closed at {RECORDER_SAFE_CAP} recorders"
            );
            None
        }
        LiftDecision::PatchFailed => {
            tracing::error!(
                "poolfix: {RECORDER_CAP_LIFT_ENV} moved 8 arrays but title+0x247116E 0x0FFF->0xFFFF patch failed"
            );
            None
        }
        LiftDecision::Lifted { target_cap, forced, array_count, total_xrefs } => {
            LIFTED_RECORDER_CAP.store(target_cap, Ordering::Release);
            larp_hle::cpus::set_max_recording_threads(target_cap);
            tracing::info!(
                usable_cpus = usable,
                target_cap,
                forced,
                array_count,
                total_xrefs,
                "poolfix: {RECORDER_CAP_LIFT_ENV} relocated all 8 static 12-slot BSS arrays (16 slots each, 0 interior folds) and patched title+0x247116E 0x0FFF->0xFFFF"
            );
            Some(target_cap)
        }
    }
}

fn audit_recorder_cap_lift(blake3_hex: &str, base: usize) {
    let _ = pre_subrender_recorder_lift(blake3_hex, base);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_config_parses_default_disable_and_clamped_explicit() {
        assert_eq!(parse_config(None), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("1")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("auto")), Ok(Some(PoolConfig::Default)));
        assert_eq!(parse_config(Some("0")), Ok(None));
        assert_eq!(parse_config(Some("off")), Ok(None));
        assert_eq!(parse_config(Some("FALSE")), Ok(None));
        assert_eq!(parse_config(Some("32000")), Ok(Some(PoolConfig::Explicit(32_000))));
        assert_eq!(parse_config(Some("50000")), Ok(Some(PoolConfig::Explicit(40_000))));
        assert_eq!(parse_config(Some("500")), Ok(Some(PoolConfig::Explicit(MIN_RECORD_COUNT))));
        assert_eq!(parse_config(Some("999999")), Ok(Some(PoolConfig::Explicit(MAX_RECORD_COUNT))));
        assert!(parse_config(Some("bogus")).is_err());
    }

    #[test]
    fn targets_respect_u16_sentinel_and_slab_budgets() {
        // Hard invariants from the target title image:
        // 1. Sub-pool indices stored in u16 by gpupool_record48_rebuild_q (< 65,535).
        assert!(MAX_RECORD_COUNT < u32::from(u16::MAX));
        // 2. Free-list empty sentinel is 0x1FFFF.
        assert!(MAX_RECORD_COUNT < 0x1_FFFF);
        // 3. FUN_140cc0f80 checks byte_size < 0x60_0000 for g_heap_events_pool.
        assert!(u64::from(MAX_RECORD_COUNT) * RECORD48_STRIDE < 0x60_0000);

        // Zero stock stays zero.
        assert_eq!(record48_target_count(0, PoolConfig::Default), 0);
        assert_eq!(record32_target_count(0, PoolConfig::Default), 0);

        // Default expansion grows 20,000 -> 40,000 (matching the 40,000-slot BSS free ring).
        assert_eq!(MAX_RECORD_COUNT, 40_000);
        assert_eq!(record48_target_count(20_000, PoolConfig::Default), 40_000);
        assert_eq!(record32_target_count(20_000, PoolConfig::Default), 40_000);
        // Cap stays strictly at 40,000 (matching the 40,000-slot per-frame deferred-free ring).
        assert_eq!(record32_target_count(40_000, PoolConfig::Default), 40_000);
        // Never shrinks if stock already exceeds target.
        assert_eq!(record48_target_count(50_000, PoolConfig::Default), 50_000);
        // Explicit counts above 40,000 clamp to 40,000 and fit inside the 4 MiB R3/R4 slab growth budget.
        let r48 = record48_target_count(20_000, PoolConfig::Explicit(60_000));
        assert_eq!(r48, 40_000);
        assert!(u64::from(r48 - 20_000) * RECORD48_STRIDE <= R3_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
        let r32 = record32_target_count(16_384, PoolConfig::Explicit(65_000));
        assert_eq!(r32, 40_000);
        assert!(u64::from(r32 - 16_384) * RECORD32_STRIDE <= R4_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
    }

    #[test]
    fn partial_detour_failure_rolls_back_all_three_sites() {
        let rp = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.record_pools)
            .expect("1.0.2.1 record_pools table");
        let origs: [AtomicUsize; 3] = std::array::from_fn(|_| AtomicUsize::new(0));
        let detours = [
            ("gpu_slabs_init", rp.gpu_slabs_init, 1, &origs[0]),
            ("frameheap_layout_init", rp.frameheap_layout_init, 2, &origs[1]),
            ("gpupool_count_lookup", rp.gpupool_count_lookup, 3, &origs[2]),
        ];
        let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
            std::cell::RefCell::new(std::collections::BTreeMap::new());
        let mut calls = 0usize;
        let res = install_all_atomic(
            0x2000_0000,
            &detours,
            |addr, entry, _rip, _hook, orig| {
                calls += 1;
                if calls == 3 {
                    return Err("injected failure on detour #3".to_owned());
                }
                patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
                orig.store(0xBEEF_0000 + calls, Ordering::Release);
                Ok(())
            },
            |addr, orig_bytes| {
                patched.borrow_mut().insert(addr, orig_bytes.to_vec());
            },
        );
        assert!(res.is_err());
        assert!(AT.get().is_none());
        let patched = patched.borrow();
        assert_eq!(
            patched.get(&(0x2000_0000 + rp.gpu_slabs_init.rva)).map(Vec::as_slice),
            Some(rp.gpu_slabs_init.entry)
        );
        assert_eq!(
            patched.get(&(0x2000_0000 + rp.frameheap_layout_init.rva)).map(Vec::as_slice),
            Some(rp.frameheap_layout_init.entry)
        );
        for orig in &origs {
            assert_eq!(orig.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn worker_pool_sizing_and_call_encoding() {
        assert!(parse_pool_room_enabled(None));
        assert!(parse_pool_room_enabled(Some("")));
        assert!(parse_pool_room_enabled(Some("1")));
        assert!(parse_pool_room_enabled(Some("on")));
        for off in ["0", "off", "FALSE", " no "] {
            assert!(!parse_pool_room_enabled(Some(off)), "{off:?}");
        }
        assert_eq!(worker_pool_target(0), 0);
        assert_eq!(worker_pool_target(1), 2);
        assert_eq!(worker_pool_target(20_000), 40_000);
        assert_eq!(worker_pool_target(WORKER_POOL_CAP / 2 + 1), WORKER_POOL_CAP);
        assert_eq!(worker_pool_target(WORKER_POOL_CAP), WORKER_POOL_CAP);
        assert_eq!(worker_pool_target(WORKER_POOL_CAP + 7), WORKER_POOL_CAP + 7);
        assert_eq!(WORKER_POOL_CAP, 0x1_FFF0);
        assert_eq!(MAX_RECORD_COUNT, 40_000);
        for spec in WORKER_POOLS {
            let mov = expected_mov_r8d(spec.hash);
            assert_eq!(&mov[..2], &[0x41, 0xB8]);
            assert_eq!(u32::from_le_bytes(mov[2..6].try_into().unwrap()), spec.hash);
            let call = expected_call_rel32(spec.call_rva, WORKER_LOOKUP_RVA).expect("rel32");
            assert_eq!(call[0], 0xE8);
            let rel = i32::from_le_bytes(call[1..5].try_into().unwrap());
            assert_eq!((spec.call_rva as i64 + 5 + rel as i64) as usize, WORKER_LOOKUP_RVA);
        }
    }

    #[test]
    fn recorder_cap_lift_relocates_8_arrays_checks_folds_and_patches_mask() {
        assert_eq!(parse_recorder_cap_lift_mode(None), LiftMode::Auto);
        assert_eq!(parse_recorder_cap_lift_mode(Some("")), LiftMode::Auto);
        assert_eq!(parse_recorder_cap_lift_mode(Some("auto")), LiftMode::Auto);
        assert_eq!(parse_recorder_cap_lift_mode(Some("0")), LiftMode::Off);
        assert_eq!(parse_recorder_cap_lift_mode(Some("off")), LiftMode::Off);
        assert_eq!(parse_recorder_cap_lift_mode(Some("1")), LiftMode::On);
        assert_eq!(parse_recorder_cap_lift_mode(Some("on")), LiftMode::On);
        assert_eq!(parse_recorder_cap_lift_mode(Some("FORCE")), LiftMode::Force);
        assert_eq!(RECORDER_MIN_CPUS_FOR_LIFT, 24);
        assert_eq!(lifted_recorder_target(8, false), 10);
        assert_eq!(lifted_recorder_target(16, false), 10);
        assert_eq!(lifted_recorder_target(16, true), 14);
        assert_eq!(lifted_recorder_target(24, false), 14);
        assert_eq!(lifted_recorder_target(32, false), 15);

        // Verify all 8 Moved descriptors: non-overlapping, 12->16 slot room, exact 345 xrefs.
        let mut total_sites = 0u32;
        for (i, m) in CTX_MASK16_BSS_ARRAYS.iter().enumerate() {
            assert!(m.room > m.len && m.len > 0);
            assert!(m.len.is_multiple_of(12) && m.room.is_multiple_of(16));
            let stride = m.len / 12;
            assert_eq!(m.room, stride * 16);
            assert!(m.rva.is_multiple_of(stride));
            total_sites += m.sites;
            for (j, other) in CTX_MASK16_BSS_ARRAYS.iter().enumerate() {
                if i != j {
                    let (a0, a1) = (m.rva, m.rva + m.len);
                    let (b0, b1) = (other.rva, other.rva + other.len);
                    assert!(a1 <= b0 || b1 <= a0, "array {i} overlaps {j}");
                }
            }
        }
        assert_eq!(total_sites as usize, CTX_MASK16_STATIC_ARRAY_XREFS);
        assert_eq!(CTX_MASK16_STATIC_ARRAY_XREFS, 345);

        // Verify `0x0FFF -> 0xFFFF` byte patch modifies ONLY the immediate high byte.
        assert_eq!(&CTX_MASK16_INIT_OLD[..8], &CTX_MASK16_INIT_NEW[..8]);
        assert_eq!(u16::from_le_bytes([CTX_MASK16_INIT_OLD[7], CTX_MASK16_INIT_OLD[8]]), 0x0FFF);
        assert_eq!(u16::from_le_bytes([CTX_MASK16_INIT_NEW[7], CTX_MASK16_INIT_NEW[8]]), 0xFFFF);

        // Interior-fold scanner rejects any RIP-relative hit inside `(rva, rva + len)`.
        let synth_base = 0x1_4000_0000u64;
        // `lea rax, [rip + disp]` targeting exact base 0x75E_7EC0 -> accepted.
        let code_rva = 0x1000u32;
        let disp_base = (0x75E_7EC0i64 - (code_rva as i64 + 7)) as i32;
        let mut good_code = vec![0x48u8, 0x8D, 0x05];
        good_code.extend_from_slice(&disp_base.to_le_bytes());
        let one_moved = [larp_loader::Moved {
            rva: 0x75E_7EC0,
            len: 0x60,
            room: 0x80,
            sites: 1,
            extra: &[],
            fields: &[],
        }];
        let mut bad_code = vec![0x48u8, 0x8D, 0x05];
        bad_code.extend_from_slice(&(disp_base + 0x08).to_le_bytes()); // interior +8 fold!
        assert_eq!(
            scan_section_counts(synth_base, code_rva, &bad_code, &one_moved),
            Err(LiftDecision::InteriorFold {
                insn_rva: code_rva,
                range_rva: 0x75E_7EC0,
                offset: 0x08,
            })
        );
        // Exact-base hit succeeds via `scan_zero_interior_folds` with 1-element slice.
        assert!(scan_zero_interior_folds(synth_base, code_rva, &good_code, &one_moved).is_ok());
        // Xref count mismatch fails closed.
        let wrong_count = [larp_loader::Moved { sites: 2, ..one_moved[0] }];
        assert_eq!(
            scan_zero_interior_folds(synth_base, code_rva, &good_code, &wrong_count),
            Err(LiftDecision::XrefCountMismatch {
                range_rva: 0x75E_7EC0,
                found: 1,
                expected: 2,
            })
        );

        let good_read = |rva: usize, out: &mut [u8]| -> bool {
            for site in CTX_MASK16_SITES.iter().chain(CTX_PTR_TABLE_SITES.iter()) {
                if site.rva == rva && out.len() == site.bytes.len() {
                    out.copy_from_slice(site.bytes);
                    return true;
                }
            }
            false
        };

        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::Off, 32, good_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::Disabled
        );
        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::Auto, 16, good_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::BelowCpuThreshold { usable_cpus: 16 }
        );
        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::Auto, 24, good_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::Lifted {
                target_cap: 14,
                forced: false,
                array_count: 8,
                total_xrefs: 345,
            }
        );
        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::Auto, 32, good_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::Lifted {
                target_cap: 15,
                forced: false,
                array_count: 8,
                total_xrefs: 345,
            }
        );
        // `=1` (`LiftMode::On`) force-enables lift even below 24 LPs.
        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::On, 16, good_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::Lifted {
                target_cap: 14,
                forced: true,
                array_count: 8,
                total_xrefs: 345,
            }
        );
        // Ordering invariant: if relocation fails, `patch_mask` must NOT run!
        let mut patched = false;
        assert_eq!(
            evaluate_recorder_cap_lift_with(
                LiftMode::On,
                32,
                good_read,
                || Ok(()),
                || Err("boom".to_owned()),
                || {
                    patched = true;
                    Ok(())
                }
            ),
            LiftDecision::MoveFailed
        );
        assert!(!patched);

        // `force` bypasses CPU threshold while still verifying sigs + folds + move_data + patch.
        let order = std::cell::RefCell::new(Vec::new());
        assert_eq!(
            evaluate_recorder_cap_lift_with(
                LiftMode::Force,
                16,
                good_read,
                || {
                    order.borrow_mut().push("folds");
                    Ok(())
                },
                || {
                    order.borrow_mut().push("move_data");
                    Ok(())
                },
                || {
                    order.borrow_mut().push("patch");
                    Ok(())
                }
            ),
            LiftDecision::Lifted {
                target_cap: 14,
                forced: true,
                array_count: 8,
                total_xrefs: 345,
            }
        );
        assert_eq!(*order.borrow(), vec!["folds", "move_data", "patch"]);

        // Tampering a single byte on any verified site must reject immediately.
        let tampered_read = |rva: usize, out: &mut [u8]| -> bool {
            if !good_read(rva, out) {
                return false;
            }
            if rva == CTX_MASK16_INIT_RVA {
                out[8] = 0xFF;
            }
            true
        };
        assert_eq!(
            evaluate_recorder_cap_lift_with(LiftMode::On, 32, tampered_read, || Ok(()), || Ok(()), || Ok(())),
            LiftDecision::SignatureMismatch {
                site: "ctx_mask16_init_0fff",
                rva: CTX_MASK16_INIT_RVA,
            }
        );
    }

    #[test]
    fn matcb_46mib_composes_with_4mib_r3_extra() {
        assert_eq!(r3_total_extra_bytes(false), 4 << 20);
        assert_eq!(r3_total_extra_bytes(true), 50 << 20);
        assert_eq!(MATCB_EXTRA_KIB, 47_104);
        assert_eq!(MATCB_SIZE_OFFSET, 0x1C);
    }

    struct TestFreeRings {
        words: Vec<u32>,
        meta: Box<[u32; 2]>, // [listed, turn]
    }

    impl TestFreeRings {
        const GUARD: u32 = 0xDEAD_BEEF;

        fn new() -> Self {
            Self {
                words: vec![Self::GUARD; 2 * ns3_14::GIVE_BACK_RING_STEP / 4 + 16],
                meta: Box::new([0; 2]),
            }
        }

        fn addrs(&mut self) -> [usize; 3] {
            let meta_ptr = self.meta.as_mut_ptr() as usize;
            [self.words.as_mut_ptr() as usize, meta_ptr, meta_ptr + 4]
        }

        fn listed(&self) -> u32 {
            self.meta[0]
        }

        fn set_listed(&mut self, v: u32) {
            self.meta[0] = v;
        }

        fn flip_turn(&mut self) -> Vec<u32> {
            let n = self.meta[0] as usize;
            let turn = self.meta[1] as usize;
            assert!(n <= ns3_14::GIVE_BACK_RING_CAP as usize);
            let start = (turn * ns3_14::GIVE_BACK_RING_STEP + ns3_14::GIVE_BACK_RING_FIRST) / 4;
            let drained = self.words[start..start + n].to_vec();
            self.words[start..start + n].fill(Self::GUARD);
            assert!(self.words.iter().all(|&w| w == Self::GUARD));
            self.meta[0] = 0;
            self.meta[1] = 1 - turn as u32;
            drained
        }
    }

    #[test]
    fn give_back_empty_queue_fast_path_packs_and_selects_turn() {
        let guard = GiveBackGuard::new();
        let mut rings = TestFreeRings::new();
        let at = rings.addrs();

        for turn in [0u32, 1u32] {
            rings.meta[1] = turn;
            rings.set_listed(0);
            unsafe {
                guard.give_back(at, 0xFF09, 42);
                guard.give_back(at, 0x0017, 0x00FF_FFFF);
            }
            assert_eq!(rings.listed(), 2);
            assert_eq!(guard.waiting.load(Ordering::Relaxed), 0);
            assert_eq!(guard.spilled.load(Ordering::Relaxed), 0);
            assert_eq!(guard.drained.load(Ordering::Relaxed), 0);
            assert_eq!(guard.spill_turn.load(Ordering::Relaxed), NO_SPILL_TURN);
            let got = rings.flip_turn();
            assert_eq!(got, vec![(9 | (42 << 8)), (0x17 | (0x00FF_FFFF << 8))]);
        }
    }

    #[test]
    fn give_back_spills_at_cap_waits_for_turn_flip_and_drains_64_per_call() {
        let guard = GiveBackGuard::new();
        let mut rings = TestFreeRings::new();
        let at = rings.addrs();
        let cap = ns3_14::GIVE_BACK_RING_CAP;

        // Fill ring 0 completely to 40,000 entries.
        for i in 0..cap {
            unsafe { guard.give_back(at, 9, i) };
        }
        assert_eq!(rings.listed(), cap);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 0);

        // Next 100 entries spill cleanly into the overflow queue without OOB writes.
        for i in cap..cap + 100 {
            unsafe { guard.give_back(at, 9, i) };
        }
        assert_eq!(rings.listed(), cap);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 100);
        assert_eq!(guard.peak_waiting.load(Ordering::Relaxed), 100);
        assert_eq!(guard.spilled.load(Ordering::Relaxed), 100);
        assert_eq!(guard.drained.load(Ordering::Relaxed), 0);
        assert_eq!(guard.dropped.load(Ordering::Relaxed), 0);
        assert_eq!(guard.spill_turn.load(Ordering::Relaxed), 0);

        // Even if LISTED drops while TURN has not flipped, wait for the next frame flip.
        rings.set_listed(0);
        unsafe { guard.give_back(at, 9, 49_999) };
        assert_eq!(rings.listed(), 1);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 100);
        assert_eq!(guard.drained.load(Ordering::Relaxed), 0);

        // Restore ring 0 contents before flipping turn to verify exact integrity.
        rings.set_listed(cap);
        for i in 0..cap {
            let slot = (ns3_14::GIVE_BACK_RING_FIRST / 4) + i as usize;
            rings.words[slot] = 9 | (i << 8);
        }
        let frame0 = rings.flip_turn();
        assert_eq!(frame0, (0..cap).map(|i| 9 | (i << 8)).collect::<Vec<_>>());

        // Turn flipped to 1: call #1 writes incoming + drains exactly 64; call #2 drains final 36.
        unsafe { guard.give_back(at, 9, 50_000) };
        assert_eq!(rings.listed(), 1 + GIVE_BACK_DRAIN_PER_CALL as u32);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 36);
        assert_eq!(guard.drained.load(Ordering::Relaxed), 64);
        assert_eq!(guard.spill_turn.load(Ordering::Relaxed), 0);

        unsafe { guard.give_back(at, 9, 50_001) };
        assert_eq!(rings.listed(), 102);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 0);
        assert_eq!(guard.drained.load(Ordering::Relaxed), 100);
        assert_eq!(guard.spill_turn.load(Ordering::Relaxed), NO_SPILL_TURN);

        let mut frame1 = rings.flip_turn();
        frame1.sort_unstable();
        let expected: Vec<u32> = (cap..cap + 100)
            .chain(50_000..50_002)
            .map(|i| 9 | (i << 8))
            .collect();
        assert_eq!(frame1, expected);

        // Drain must also stop cleanly if the ring fills mid-drain.
        for i in 0..cap + 10 {
            unsafe { guard.give_back(at, 9, i) };
        }
        let _ = rings.flip_turn();
        rings.set_listed(cap - 3);
        let turn_now = rings.meta[1] as usize;
        let base_word = (turn_now * ns3_14::GIVE_BACK_RING_STEP + ns3_14::GIVE_BACK_RING_FIRST) / 4;
        rings.words[base_word..base_word + (cap as usize - 3)].fill(0);
        unsafe { guard.give_back(at, 9, 777) };
        assert_eq!(rings.listed(), cap);
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 8);
        assert_eq!(guard.dropped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn give_back_overflow_queue_enforces_safe_cap_and_counts_drops() {
        let guard = GiveBackGuard::with_cap(4);
        let mut rings = TestFreeRings::new();
        let at = rings.addrs();
        let cap = ns3_14::GIVE_BACK_RING_CAP;

        rings.set_listed(cap);
        for i in 0..7 {
            unsafe { guard.give_back(at, 3, i) };
        }
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 4);
        assert_eq!(guard.peak_waiting.load(Ordering::Relaxed), 4);
        assert_eq!(guard.spilled.load(Ordering::Relaxed), 4);
        assert_eq!(guard.dropped.load(Ordering::Relaxed), 3);

        // Flip turn and verify the 4 retained entries drain cleanly.
        rings.meta[1] = 1;
        rings.set_listed(0);
        unsafe { guard.give_back(at, 3, 99) };
        assert_eq!(guard.waiting.load(Ordering::Relaxed), 0);
        assert_eq!(guard.drained.load(Ordering::Relaxed), 4);
        let mut got = rings.flip_turn();
        got.sort_unstable();
        assert_eq!(got, vec![3 | (0 << 8), 3 | (1 << 8), 3 | (2 << 8), 3 | (3 << 8), 3 | (99 << 8)]);
    }

    #[test]
    fn give_back_multithreaded_loses_zero_entries_and_stays_in_bounds() {
        const THREADS: u32 = 6;
        const EACH: u32 = 9_000;
        let guard = GiveBackGuard::new();
        let mut rings = TestFreeRings::new();
        let mut seen = Vec::new();

        for frame in 0..4 {
            let at = rings.addrs();
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    let g = &guard;
                    s.spawn(move || {
                        for i in 0..EACH {
                            unsafe { g.give_back(at, t, frame * EACH + i) };
                        }
                    });
                }
            });
            seen.extend(rings.flip_turn());
        }
        assert!(guard.spilled.load(Ordering::Relaxed) >= u64::from(THREADS * EACH - ns3_14::GIVE_BACK_RING_CAP));
        assert_eq!(guard.dropped.load(Ordering::Relaxed), 0);

        while guard.waiting.load(Ordering::Relaxed) != 0 {
            let at = rings.addrs();
            for _ in 0..700 {
                unsafe { guard.give_back(at, 23, 0) };
            }
            seen.extend(rings.flip_turn().into_iter().filter(|e| e & 0xFF != 23));
        }
        seen.sort_unstable();
        let mut expected: Vec<u32> = (0..THREADS)
            .flat_map(|t| (0..4 * EACH).map(move |i| t | (i << 8)))
            .collect();
        expected.sort_unstable();
        assert_eq!(seen, expected);
    }

    #[test]
    fn texture_pool_room_gates_series_s_unless_explicitly_forced() {
        assert!(should_expand_texture_room(None, false));
        assert!(!should_expand_texture_room(None, true));
        assert!(should_expand_texture_room(Some("auto"), false));
        assert!(!should_expand_texture_room(Some("auto"), true));
        assert!(should_expand_texture_room(Some("1"), true));
        assert!(!should_expand_texture_room(Some("0"), false));
        assert!(!should_expand_texture_room(Some("off"), false));
    }

    #[test]
    fn texture_pool_room_respects_u16_sentinel_and_updates_rdx() {
        let p = TexturePoolSpec {
            made: 0,
            maker: 0,
            stock: 40_000,
            most: 60_000,
            table_more: 4_096,
        };
        assert!(p.most > p.stock);
        assert!(p.most + p.table_more <= 0xFFFE);
        assert!(p.stock * 2 > 0xFFFE);
        for asked in [1, p.stock, 59_999] {
            assert_eq!(texture_pool_target(&p, asked), 60_000);
        }
        for kept in [0, 60_000, 60_001, u32::MAX] {
            assert_eq!(texture_pool_target(&p, kept), kept);
        }
        let _ = TEXTURE_POOL.set(p);
        let mut regs = larp_loader::callhook::Regs {
            r11: 0,
            r10: 0,
            r9: 0,
            r8: 64,
            rdx: 40_000,
            rcx: 0x1234,
            rax: 0,
            flags: 0,
            ret: 0,
        };
        // SAFETY: points at live local `Regs`.
        unsafe { texture_pool_making(&mut regs) };
        assert_eq!(regs.rdx, 60_000);
        assert_eq!(regs.r8, 64);
    }

    #[test]
    fn arena4_canary_skips_when_disabled_or_disable_shared_pools_present() {
        assert!(!should_enable_arena4_canary(None, ""));
        assert!(!should_enable_arena4_canary(Some("0"), ""));
        assert!(!should_enable_arena4_canary(Some("off"), ""));
        assert!(should_enable_arena4_canary(Some("1"), ""));
        assert!(should_enable_arena4_canary(Some("ON"), "-fullscreen"));
        assert!(!should_enable_arena4_canary(Some("1"), "+disableSharedPools"));
        assert!(!should_enable_arena4_canary(Some("1"), "game.exe +disablesharedpools -x"));
        assert!(!should_enable_arena4_canary(Some("true"), "-foo +DISABLESHAREDPOOLS=1"));

        let db = TitleDb::retail_1_0_2_1();
        assert!(db.get(SymbolId::Arena4Range0).is_some());
        assert!(db.get(SymbolId::Arena4Range1).is_some());
    }

    #[cfg(windows)]
    #[test]
    fn arena4_canary_veh_counts_fault_unprotects_page_and_recovers() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _guard = ARENA4_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let len = 16 * 1024usize;
        // SAFETY: fresh owned test allocation released below after disarming.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let base = mem as usize;
        assert!(arm_arena4_canary_region(base, len));
        let off = 4096usize + 128;
        // SAFETY: faulting read lands inside armed canary; VEH records and flips page RW.
        let val = unsafe { std::ptr::read_volatile((base + off) as *const u8) };
        assert_eq!(val, 0);
        let (faults, first_rip, first_off) = arena4_canary_stats();
        assert_eq!(faults, 1);
        assert_ne!(first_rip, 0);
        assert_eq!(first_off, off as u64);
        // Second read on the same recovered page must not fault again.
        let val2 = unsafe { std::ptr::read_volatile((base + off + 4) as *const u8) };
        assert_eq!(val2, 0);
        assert_eq!(arena4_canary_stats().0, 1);
        disarm_arena4_canary_region();
        // SAFETY: disarmed owned test allocation.
        unsafe {
            VirtualFree(mem, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn arena4_lazy_kill_switch_and_disable_shared_pools_bypass() {
        assert!(should_enable_arena4_lazy(None, ""));
        assert!(should_enable_arena4_lazy(Some(""), ""));
        assert!(should_enable_arena4_lazy(Some("1"), ""));
        assert!(should_enable_arena4_lazy(Some("on"), "-fullscreen"));
        assert!(!should_enable_arena4_lazy(Some("0"), ""));
        assert!(!should_enable_arena4_lazy(Some("off"), ""));
        assert!(!should_enable_arena4_lazy(Some("FALSE"), ""));
        assert!(!should_enable_arena4_lazy(Some("no"), ""));
        assert!(!should_enable_arena4_lazy(None, "+disableSharedPools"));
        assert!(!should_enable_arena4_lazy(Some("1"), "game.exe +disablesharedpools -x"));
        assert!(!should_enable_arena4_lazy(Some("true"), "-foo +DISABLESHAREDPOOLS=1"));
    }

    #[test]
    fn arena4_lazy_chunk_alignment_and_span_end_clamping() {
        let base = 0x2_3960_0000usize;
        let len = 80 * 1024usize;
        let end = base + len;
        assert_eq!(arena4_lazy_chunk_bounds(base, end, base - 1), None);
        assert_eq!(arena4_lazy_chunk_bounds(base, end, end), None);
        assert_eq!(arena4_lazy_chunk_bounds(base, end, base + 0x10), Some((base, base + ARENA4_LAZY_CHUNK_SIZE)));
        assert_eq!(
            arena4_lazy_chunk_bounds(base, end, base + ARENA4_LAZY_CHUNK_SIZE - 1),
            Some((base, base + ARENA4_LAZY_CHUNK_SIZE))
        );
        // Second chunk clamped strictly to `span_end` (16 KiB tail).
        assert_eq!(
            arena4_lazy_chunk_bounds(base, end, base + 70 * 1024),
            Some((base + ARENA4_LAZY_CHUNK_SIZE, end))
        );
        assert_eq!(arena4_lazy_chunk_index(base, base), Some(0));
        assert_eq!(arena4_lazy_chunk_index(base, base + ARENA4_LAZY_CHUNK_SIZE), Some(1));
        assert_eq!(arena4_lazy_chunk_index(base, base + ARENA4_LAZY_BITMAP_MAX_BYTES), None);
    }

    #[cfg(windows)]
    #[test]
    fn arena4_lazy_two_span_lookup_and_veh_64k_demand_commit() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let _guard = ARENA4_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_arena4_lazy_state_for_test();
        let len = 256 * 1024usize;
        // SAFETY: fresh owned test reservations released below after disarming.
        let mem0 = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
        let mem1 = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!mem0.is_null() && !mem1.is_null());
        let base0 = mem0 as usize;
        let base1 = mem1 as usize;
        assert!(ensure_arena4_veh());
        ARENA4_LAZY_ENABLED.store(true, Ordering::Release);
        assert!(register_arena4_lazy_span(base0, len, false));
        assert!(register_arena4_lazy_span(base1, len, true));
        // Third slot rejected so callers fall back to eager commit.
        assert!(!register_arena4_lazy_span(base1.wrapping_add(0x1000_0000), len, false));

        // Write 1 byte inside span 0 offset +0x10: commits exactly 64 KiB.
        unsafe { std::ptr::write_volatile((base0 + 0x10) as *mut u8, 0x5A) };
        let val0 = unsafe { std::ptr::read_volatile((base0 + 0x10) as *const u8) };
        assert_eq!(val0, 0x5A);
        let stats = arena4_lazy_stats();
        assert_eq!(stats.spans, 2);
        assert_eq!(stats.reserved_bytes, len * 2);
        assert_eq!(stats.committed_bytes, ARENA4_LAZY_CHUNK_SIZE);
        assert_eq!(stats.demand_faults, 1);
        assert_ne!(stats.first_rip, 0);
        assert_eq!(stats.first_off, 0x10);

        // Second access in same 64 KiB chunk must not fault or commit more.
        unsafe { std::ptr::write_volatile((base0 + 0x200) as *mut u8, 0xA5) };
        assert_eq!(arena4_lazy_stats().demand_faults, 1);
        assert_eq!(arena4_lazy_stats().committed_bytes, ARENA4_LAZY_CHUNK_SIZE);

        // Remaining 192 KiB of span 0 and all 256 KiB of span 1 stay `MEM_RESERVE`.
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(
            unsafe { VirtualQuery((base0 + ARENA4_LAZY_CHUNK_SIZE) as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) },
            0
        );
        assert_eq!(mbi.State, MEM_RESERVE);
        assert_ne!(unsafe { VirtualQuery(base1 as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) }, 0);
        assert_eq!(mbi.State, MEM_RESERVE);

        // Write 1 byte inside span 1 offset +0x1_0020: proves 2-span VEH lookup.
        unsafe { std::ptr::write_volatile((base1 + 0x1_0020) as *mut u8, 0x77) };
        let stats2 = arena4_lazy_stats();
        assert_eq!(stats2.demand_faults, 2);
        assert_eq!(stats2.committed_bytes, ARENA4_LAZY_CHUNK_SIZE * 2);
        // `first_rip` / `first_off` stay locked to the very first fault.
        assert_eq!(stats2.first_off, 0x10);
        assert_ne!(
            unsafe { VirtualQuery((base1 + 0x1_0000) as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) },
            0
        );
        assert_eq!(mbi.State, MEM_COMMIT);

        // Idempotent helper: already-committed range adds 0 bytes; new chunk adds 64 KiB without incrementing faults.
        ensure_arena4_committed(base0 + 0x10, 0x1000);
        assert_eq!(arena4_lazy_stats().committed_bytes, ARENA4_LAZY_CHUNK_SIZE * 2);
        ensure_arena4_committed(base0 + ARENA4_LAZY_CHUNK_SIZE, 0x4000);
        let stats3 = arena4_lazy_stats();
        assert_eq!(stats3.committed_bytes, ARENA4_LAZY_CHUNK_SIZE * 3);
        assert_eq!(stats3.demand_faults, 2);

        reset_arena4_lazy_state_for_test();
        // SAFETY: disarmed owned test reservations.
        unsafe {
            assert_ne!(VirtualFree(mem0, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(mem1, 0, MEM_RELEASE), 0);
        }
    }
}

// ---------------------------------------------------------------------------
// NS3-7.3 WL3-M2: Arena 4 lazy 64 KiB VEH demand-commit (`LARP_LAZY_ARENA4`,
// default ON; `=0|off|false|no` reverts to eager commit) + optional Stage-0
// canary (`LARP_ARENA4_CANARY=1`, default OFF).
//
// Reads verified `Arena4Range0` / `Arena4Range1` entries exclusively from
// `TitleDb::retail_1_0_2_1()` (zero raw hex RVAs in `poolfix.rs`).
// Skips completely whenever `+disableSharedPools` is active on cmdline.
// VEH handler is 100% lock-free (zero mutexes, zero heap allocations).
// ---------------------------------------------------------------------------

const ARENA4_LAZY_ENV: &str = "LARP_LAZY_ARENA4";
const ARENA4_CANARY_ENV: &str = "LARP_ARENA4_CANARY";
const ARENA4_PAGE_SIZE: usize = 4096;
const ARENA4_LAZY_CHUNK_SIZE: usize = 64 * 1024;
const ARENA4_LAZY_MAX_SLOTS: usize = 2;
/// 256 * 64 = 16,384 bits * 64 KiB = 1 GiB coverage per slot (retail max is 563 MiB).
const ARENA4_LAZY_BITMAP_WORDS: usize = 256;
const ARENA4_LAZY_BITMAP_BITS: usize = ARENA4_LAZY_BITMAP_WORDS * 64;
const ARENA4_LAZY_BITMAP_MAX_BYTES: usize = ARENA4_LAZY_BITMAP_BITS * ARENA4_LAZY_CHUNK_SIZE;

struct Arena4LazySlot {
    /// `0` = empty, `usize::MAX` = claim-in-progress, otherwise live span base.
    base: AtomicUsize,
    end: AtomicUsize,
    gpu_opt: AtomicBool,
    generation: AtomicU64,
    committed_bytes: AtomicUsize,
    bitmap: [AtomicU64; ARENA4_LAZY_BITMAP_WORDS],
}

impl Arena4LazySlot {
    const fn new() -> Self {
        Self {
            base: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            gpu_opt: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            committed_bytes: AtomicUsize::new(0),
            bitmap: [const { AtomicU64::new(0) }; ARENA4_LAZY_BITMAP_WORDS],
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Arena4LazyStats {
    spans: usize,
    reserved_bytes: usize,
    committed_bytes: usize,
    demand_faults: u64,
    first_rip: u64,
    first_off: u64,
}

static ARENA4_VEH_HANDLE: AtomicUsize = AtomicUsize::new(0);
static ARENA4_CANARY_BASE: AtomicUsize = AtomicUsize::new(0);
static ARENA4_CANARY_END: AtomicUsize = AtomicUsize::new(0);
static ARENA4_EXPECTED_LEN0: AtomicUsize = AtomicUsize::new(0);
static ARENA4_EXPECTED_LEN1: AtomicUsize = AtomicUsize::new(0);
static ARENA4_FAULTS: AtomicU64 = AtomicU64::new(0);
static ARENA4_FIRST_RIP: AtomicU64 = AtomicU64::new(0);
static ARENA4_FIRST_OFFSET: AtomicU64 = AtomicU64::new(u64::MAX);
static ARENA4_ENABLED: AtomicBool = AtomicBool::new(false);

static ARENA4_LAZY_ENABLED: AtomicBool = AtomicBool::new(false);
static ARENA4_LAZY_SLOTS: [Arena4LazySlot; ARENA4_LAZY_MAX_SLOTS] =
    [const { Arena4LazySlot::new() }; ARENA4_LAZY_MAX_SLOTS];
static ARENA4_LAZY_GEN: AtomicU64 = AtomicU64::new(1);
static ARENA4_DEMAND_FAULTS: AtomicU64 = AtomicU64::new(0);
static ARENA4_COMMITTED_BYTES: AtomicUsize = AtomicUsize::new(0);
static ARENA4_LAZY_FIRST_RIP: AtomicU64 = AtomicU64::new(0);
static ARENA4_LAZY_FIRST_OFFSET: AtomicU64 = AtomicU64::new(u64::MAX);

#[cfg(test)]
static ARENA4_TEST_LOCK: Mutex<()> = Mutex::new(());

fn parse_disabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| {
        matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn cmdline_has_disable_shared_pools(cmdline: &str) -> bool {
    cmdline.to_ascii_lowercase().contains("+disablesharedpools")
}

fn should_enable_arena4_lazy(env_val: Option<&str>, cmdline: &str) -> bool {
    !parse_disabled(env_val) && !cmdline_has_disable_shared_pools(cmdline)
}

fn should_enable_arena4_canary(env_val: Option<&str>, cmdline: &str) -> bool {
    let on = env_val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    });
    on && !cmdline_has_disable_shared_pools(cmdline)
}

fn arena4_lazy_chunk_bounds(span_base: usize, span_end: usize, addr: usize) -> Option<(usize, usize)> {
    if span_base == 0 || span_base == usize::MAX || span_end <= span_base || addr < span_base || addr >= span_end {
        return None;
    }
    let aligned = addr & !(ARENA4_LAZY_CHUNK_SIZE - 1);
    let chunk_start = aligned.max(span_base);
    let chunk_end = aligned.saturating_add(ARENA4_LAZY_CHUNK_SIZE).min(span_end);
    (chunk_end > chunk_start).then_some((chunk_start, chunk_end))
}

fn arena4_lazy_chunk_index(span_base: usize, chunk_start: usize) -> Option<usize> {
    let base_aligned = span_base & !(ARENA4_LAZY_CHUNK_SIZE - 1);
    let off = chunk_start.checked_sub(base_aligned)?;
    let idx = off / ARENA4_LAZY_CHUNK_SIZE;
    (idx < ARENA4_LAZY_BITMAP_BITS).then_some(idx)
}

fn register_arena4_lazy_span(region_base: usize, region_len: usize, gpu_opt: bool) -> bool {
    if region_base == 0 || region_base == usize::MAX || region_len == 0 || region_len > ARENA4_LAZY_BITMAP_MAX_BYTES {
        return false;
    }
    let Some(end) = region_base.checked_add(region_len) else {
        return false;
    };
    for slot in &ARENA4_LAZY_SLOTS {
        if slot
            .base
            .compare_exchange(0, usize::MAX, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            for word in &slot.bitmap {
                word.store(0, Ordering::Release);
            }
            slot.committed_bytes.store(0, Ordering::Release);
            slot.gpu_opt.store(gpu_opt, Ordering::Release);
            slot.generation.store(ARENA4_LAZY_GEN.fetch_add(1, Ordering::Relaxed), Ordering::Release);
            slot.end.store(end, Ordering::Release);
            slot.base.store(region_base, Ordering::Release);
            return true;
        }
    }
    false
}

fn arena4_lazy_stats() -> Arena4LazyStats {
    let mut spans = 0usize;
    let mut reserved_bytes = 0usize;
    for slot in &ARENA4_LAZY_SLOTS {
        let base = slot.base.load(Ordering::Acquire);
        let end = slot.end.load(Ordering::Acquire);
        if base != 0 && base != usize::MAX && end > base {
            spans += 1;
            reserved_bytes = reserved_bytes.saturating_add(end - base);
        }
    }
    let off = ARENA4_LAZY_FIRST_OFFSET.load(Ordering::Acquire);
    Arena4LazyStats {
        spans,
        reserved_bytes,
        committed_bytes: ARENA4_COMMITTED_BYTES.load(Ordering::Acquire),
        demand_faults: ARENA4_DEMAND_FAULTS.load(Ordering::Acquire),
        first_rip: ARENA4_LAZY_FIRST_RIP.load(Ordering::Acquire),
        first_off: if off == u64::MAX { 0 } else { off },
    }
}

fn arena4_lazy_primary_span() -> (usize, usize) {
    for slot in &ARENA4_LAZY_SLOTS {
        let base = slot.base.load(Ordering::Acquire);
        let end = slot.end.load(Ordering::Acquire);
        if base != 0 && base != usize::MAX && end > base {
            return (base, end - base);
        }
    }
    (0, 0)
}

#[cfg(test)]
fn reset_arena4_lazy_state_for_test() {
    ARENA4_LAZY_ENABLED.store(false, Ordering::Release);
    for slot in &ARENA4_LAZY_SLOTS {
        slot.base.store(0, Ordering::Release);
        slot.end.store(0, Ordering::Release);
        slot.gpu_opt.store(false, Ordering::Release);
        slot.committed_bytes.store(0, Ordering::Release);
        for word in &slot.bitmap {
            word.store(0, Ordering::Release);
        }
    }
    ARENA4_DEMAND_FAULTS.store(0, Ordering::Release);
    ARENA4_COMMITTED_BYTES.store(0, Ordering::Release);
    ARENA4_LAZY_FIRST_RIP.store(0, Ordering::Release);
    ARENA4_LAZY_FIRST_OFFSET.store(u64::MAX, Ordering::Release);
}

#[cfg(windows)]
fn sync_arena4_lazy_valloc_tracking(
    synced: &mut [(u64, [u64; ARENA4_LAZY_BITMAP_WORDS]); ARENA4_LAZY_MAX_SLOTS],
) {
    for (slot_idx, slot) in ARENA4_LAZY_SLOTS.iter().enumerate() {
        let base = slot.base.load(Ordering::Acquire);
        let end = slot.end.load(Ordering::Acquire);
        let slot_gen = slot.generation.load(Ordering::Acquire);
        if base == 0 || base == usize::MAX || end <= base {
            continue;
        }
        if synced[slot_idx].0 != slot_gen {
            synced[slot_idx] = (slot_gen, [0u64; ARENA4_LAZY_BITMAP_WORDS]);
        }
        let gpu_opt = slot.gpu_opt.load(Ordering::Acquire);
        let base_aligned = base & !(ARENA4_LAZY_CHUNK_SIZE - 1);
        for word_idx in 0..ARENA4_LAZY_BITMAP_WORDS {
            let cur = slot.bitmap[word_idx].load(Ordering::Acquire);
            let fresh = cur & !synced[slot_idx].1[word_idx];
            if fresh == 0 {
                continue;
            }
            let mut bit = 0usize;
            while bit < 64 {
                if (fresh >> bit) & 1 == 0 {
                    bit += 1;
                    continue;
                }
                let run_lo = bit;
                while bit < 64 && ((fresh >> bit) & 1) != 0 {
                    bit += 1;
                }
                let run_hi = bit;
                let chunk0 = base_aligned.saturating_add((word_idx * 64 + run_lo) * ARENA4_LAZY_CHUNK_SIZE);
                let chunk1 = base_aligned.saturating_add((word_idx * 64 + run_hi) * ARENA4_LAZY_CHUNK_SIZE);
                let c_start = chunk0.max(base);
                let c_end = chunk1.min(end);
                if c_end > c_start {
                    larp_hle::modules::xmem::track_deferred_valloc_commit(c_start, c_end - c_start, gpu_opt);
                }
            }
            synced[slot_idx].1[word_idx] |= fresh;
        }
    }
}

#[cfg(not(windows))]
fn sync_arena4_lazy_valloc_tracking(
    _synced: &mut [(u64, [u64; ARENA4_LAZY_BITMAP_WORDS]); ARENA4_LAZY_MAX_SLOTS],
) {
}

#[cfg(windows)]
fn commit_arena4_lazy_chunk(
    slot: &Arena4LazySlot,
    span_base: usize,
    chunk_start: usize,
    chunk_end: usize,
    is_fault: bool,
) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    let chunk_len = chunk_end - chunk_start;
    let idx = arena4_lazy_chunk_index(span_base, chunk_start);
    if !is_fault
        && let Some(i) = idx
        && slot.bitmap[i / 64].load(Ordering::Acquire) & (1u64 << (i % 64)) != 0
    {
        return true;
    }
    // SAFETY: `chunk_start..chunk_end` lies inside an owned `MEM_RESERVE` span;
    // `VirtualAlloc(MEM_COMMIT)` is thread-safe and idempotent.
    let ok = !unsafe { VirtualAlloc(chunk_start as *const _, chunk_len, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    if !ok {
        return false;
    }
    let newly_committed = match idx {
        Some(i) => {
            let mask = 1u64 << (i % 64);
            (slot.bitmap[i / 64].fetch_or(mask, Ordering::AcqRel) & mask) == 0
        }
        None => true,
    };
    if newly_committed {
        slot.committed_bytes.fetch_add(chunk_len, Ordering::Relaxed);
        ARENA4_COMMITTED_BYTES.fetch_add(chunk_len, Ordering::Relaxed);
        if is_fault {
            ARENA4_DEMAND_FAULTS.fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// Idempotently commits all 64 KiB chunks covering `[addr, addr + len)` inside
/// any lazy-reserved Arena 4 span (safe no-op outside lazy spans).
#[cfg(all(test, windows))]
pub fn ensure_arena4_committed(addr: usize, len: usize) {
    if len == 0 || !ARENA4_LAZY_ENABLED.load(Ordering::Acquire) {
        return;
    }
    let req_end = addr.saturating_add(len);
    for slot in &ARENA4_LAZY_SLOTS {
        let base = slot.base.load(Ordering::Acquire);
        let end = slot.end.load(Ordering::Acquire);
        if base == 0 || base == usize::MAX || end <= base {
            continue;
        }
        let lo = addr.max(base);
        let hi = req_end.min(end);
        if lo >= hi {
            continue;
        }
        let mut cursor = lo & !(ARENA4_LAZY_CHUNK_SIZE - 1);
        while cursor < hi {
            let c_start = cursor.max(base);
            let c_end = cursor.saturating_add(ARENA4_LAZY_CHUNK_SIZE).min(end);
            if c_end > c_start {
                let _ = commit_arena4_lazy_chunk(slot, base, c_start, c_end, false);
            }
            let Some(next) = cursor.checked_add(ARENA4_LAZY_CHUNK_SIZE) else {
                break;
            };
            cursor = next;
        }
    }
}

#[cfg(all(test, not(windows)))]
pub fn ensure_arena4_committed(_addr: usize, _len: usize) {}

#[cfg(windows)]
unsafe fn protect_allows_access(protect: u32, access_kind: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    match access_kind {
        1 => matches!(
            protect & 0xFF,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
        8 => matches!(
            protect & 0xFF,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
        _ => matches!(
            protect & 0xFF,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY
        ),
    }
}

#[cfg(windows)]
unsafe fn handle_arena4_lazy_fault(
    fault: usize,
    access_kind: usize,
    ctx: *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    for slot in &ARENA4_LAZY_SLOTS {
        let base = slot.base.load(Ordering::Acquire);
        let end = slot.end.load(Ordering::Acquire);
        let Some((chunk_start, chunk_end)) = arena4_lazy_chunk_bounds(base, end, fault) else {
            continue;
        };
        let idx = arena4_lazy_chunk_index(base, chunk_start);
        if let Some(i) = idx
            && slot.bitmap[i / 64].load(Ordering::Acquire) & (1u64 << (i % 64)) != 0
        {
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries metadata of the faulting address; strictly lock-free.
            let got = unsafe { VirtualQuery(fault as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
            if got == 0 {
                return false;
            }
            if mbi.State == MEM_COMMIT {
                // Benign race where another thread finished committing; do not loop on RO/guard faults.
                return unsafe { protect_allows_access(mbi.Protect, access_kind) };
            }
            if mbi.State != MEM_RESERVE {
                return false;
            }
        }
        if !commit_arena4_lazy_chunk(slot, base, chunk_start, chunk_end, true) {
            return false;
        }
        let off = (fault - base) as u64;
        let _ = ARENA4_LAZY_FIRST_OFFSET.compare_exchange(u64::MAX, off, Ordering::AcqRel, Ordering::Relaxed);
        // SAFETY: OS exception context pointer when non-null.
        if !ctx.is_null() {
            let _ = ARENA4_LAZY_FIRST_RIP.compare_exchange(0, unsafe { (*ctx).Rip }, Ordering::AcqRel, Ordering::Relaxed);
        }
        return true;
    }
    false
}

#[cfg(windows)]
fn process_cmdline() -> String {
    use windows_sys::Win32::System::Environment::GetCommandLineW;
    // SAFETY: returns a live null-terminated UTF-16 command line owned by the OS.
    let ptr = unsafe { GetCommandLineW() };
    if ptr.is_null() {
        return std::env::args().collect::<Vec<_>>().join(" ");
    }
    let mut len = 0usize;
    // SAFETY: scanning null-terminated UTF-16 buffer.
    while unsafe { *ptr.add(len) } != 0 && len < 32_768 {
        len += 1;
    }
    // SAFETY: `len` UTF-16 code units before terminator.
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(slice)
}

#[cfg(not(windows))]
fn process_cmdline() -> String {
    std::env::args().collect::<Vec<_>>().join(" ")
}

#[cfg(windows)]
unsafe extern "system" fn arena4_veh_handler(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: OS-provided exception pointers; strictly lock-free (zero mutexes!).
    unsafe {
        let rec = (*info).ExceptionRecord;
        if rec.is_null() || (*rec).ExceptionCode != EXCEPTION_ACCESS_VIOLATION || (*rec).NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let fault = (*rec).ExceptionInformation[1];
        if ARENA4_LAZY_ENABLED.load(Ordering::Acquire)
            && handle_arena4_lazy_fault(fault, (*rec).ExceptionInformation[0], (*info).ContextRecord)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        let base = ARENA4_CANARY_BASE.load(Ordering::Acquire);
        let end = ARENA4_CANARY_END.load(Ordering::Acquire);
        if base == 0 || end <= base || fault < base || fault >= end {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        ARENA4_FAULTS.fetch_add(1, Ordering::Relaxed);
        let off = (fault - base) as u64;
        let _ = ARENA4_FIRST_OFFSET.compare_exchange(u64::MAX, off, Ordering::AcqRel, Ordering::Relaxed);
        let ctx = (*info).ContextRecord;
        if !ctx.is_null() {
            let _ = ARENA4_FIRST_RIP.compare_exchange(0, (*ctx).Rip, Ordering::AcqRel, Ordering::Relaxed);
        }
        let page = fault & !(ARENA4_PAGE_SIZE - 1);
        let mut old = 0u32;
        if VirtualProtect(page as *const _, ARENA4_PAGE_SIZE, PAGE_READWRITE, &mut old) != 0 {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }
}

#[cfg(windows)]
fn ensure_arena4_veh() -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    if ARENA4_VEH_HANDLE.load(Ordering::Acquire) != 0 {
        return true;
    }
    // SAFETY: lock-free VEH handler registered once before arming any canary region.
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(arena4_veh_handler)) };
    if handle.is_null() {
        return false;
    }
    let prev = ARENA4_VEH_HANDLE.compare_exchange(0, handle as usize, Ordering::AcqRel, Ordering::Acquire);
    if prev.is_err() {
        use windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler;
        // SAFETY: lost registration race; remove our duplicate handle.
        unsafe { RemoveVectoredExceptionHandler(handle) };
    }
    true
}

/// Arms the clean-room `PAGE_NOACCESS` + lock-free VEH canary over `[region_base, region_base + region_len)`.
/// Callers (`xmem.rs` on Arena 4 commit) MUST skip when `+disableSharedPools` is active.
#[cfg(windows)]
pub fn arm_arena4_canary_region(region_base: usize, region_len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
    if region_base == 0 || region_len == 0 || !region_base.is_multiple_of(ARENA4_PAGE_SIZE) {
        return false;
    }
    let Some(end) = region_base.checked_add(region_len) else {
        return false;
    };
    if !ensure_arena4_veh() {
        return false;
    }
    ARENA4_FAULTS.store(0, Ordering::Release);
    ARENA4_FIRST_RIP.store(0, Ordering::Release);
    ARENA4_FIRST_OFFSET.store(u64::MAX, Ordering::Release);
    ARENA4_CANARY_BASE.store(region_base, Ordering::Release);
    ARENA4_CANARY_END.store(end, Ordering::Release);
    let mut old = 0u32;
    // SAFETY: caller owns committed writable span `[region_base, end)`.
    let ok = unsafe { VirtualProtect(region_base as *const _, region_len, PAGE_NOACCESS, &mut old) } != 0;
    if !ok {
        ARENA4_CANARY_BASE.store(0, Ordering::Release);
        ARENA4_CANARY_END.store(0, Ordering::Release);
    }
    ok
}

#[cfg(test)]
fn disarm_arena4_canary_region() {
    ARENA4_CANARY_BASE.store(0, Ordering::Release);
    ARENA4_CANARY_END.store(0, Ordering::Release);
}

/// Returns `(fault_count, first_rip, first_offset)` recorded by the Arena 4 canary VEH.
pub fn arena4_canary_stats() -> (u64, u64, u64) {
    let off = ARENA4_FIRST_OFFSET.load(Ordering::Acquire);
    (
        ARENA4_FAULTS.load(Ordering::Acquire),
        ARENA4_FIRST_RIP.load(Ordering::Acquire),
        if off == u64::MAX { 0 } else { off },
    )
}

fn read_rdata_u64_pair(base: usize, entry: &larp_loader::larp_titledb::SymbolEntry) -> Option<([u8; 16], u64, u64)> {
    let addr = base.checked_add(entry.rva as usize)?;
    let mut buf = [0u8; 16];
    if !read_process_bytes(addr, &mut buf) {
        return None;
    }
    let lo = u64::from_le_bytes(buf[0..8].try_into().ok()?);
    let hi = u64::from_le_bytes(buf[8..16].try_into().ok()?);
    Some((buf, lo, hi))
}

#[cfg(windows)]
fn arena4_commit_len_matches(region_len: usize, len0: usize, len1: usize) -> bool {
    region_len > 0 && ((len0 > 0 && region_len == len0) || (len1 > 0 && region_len == len1))
}

#[cfg(windows)]
fn arena4_lazy_should_reserve(size: usize, asked_kind: u32, _flags: u64, _protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::MEM_COMMIT;
    if !ARENA4_LAZY_ENABLED.load(Ordering::Acquire) {
        return false;
    }
    if asked_kind & MEM_COMMIT == 0 || size == 0 || size > ARENA4_LAZY_BITMAP_MAX_BYTES {
        return false;
    }
    let len0 = ARENA4_EXPECTED_LEN0.load(Ordering::Acquire);
    let len1 = ARENA4_EXPECTED_LEN1.load(Ordering::Acquire);
    arena4_commit_len_matches(size, len0, len1)
        && ARENA4_LAZY_SLOTS.iter().any(|s| s.base.load(Ordering::Acquire) == 0)
}

#[cfg(windows)]
fn on_xmem_arena4_lazy_reserve(
    region_base: usize,
    region_len: usize,
    gpu_opt: bool,
    asked_kind: u32,
    flags: u64,
    asked_protect: u32,
) {
    if register_arena4_lazy_span(region_base, region_len, gpu_opt) {
        tracing::info!(
            base = format_args!("{region_base:#x}"),
            len_mib = region_len >> 20,
            gpu_opt,
            asked_kind = format_args!("{asked_kind:#x}"),
            flags = format_args!("{flags:#x}"),
            protect = format_args!("{asked_protect:#x}"),
            "poolfix: WL3-M2 arena4_lazy span armed for 64 KiB VEH demand-commit"
        );
    } else {
        tracing::warn!(
            base = format_args!("{region_base:#x}"),
            len_mib = region_len >> 20,
            "poolfix: WL3-M2 arena4_lazy span table full or invalid span"
        );
    }
}

#[cfg(windows)]
fn on_xmem_arena4_commit(region_base: usize, region_len: usize) -> bool {
    // Never call `VirtualProtect(PAGE_NOACCESS)` on uncommitted lazy pages.
    if ARENA4_LAZY_ENABLED.load(Ordering::Acquire) {
        return false;
    }
    let len0 = ARENA4_EXPECTED_LEN0.load(Ordering::Acquire);
    let len1 = ARENA4_EXPECTED_LEN1.load(Ordering::Acquire);
    if !ARENA4_ENABLED.load(Ordering::Acquire)
        || !arena4_commit_len_matches(region_len, len0, len1)
        || ARENA4_CANARY_BASE.load(Ordering::Acquire) != 0
    {
        return false;
    }
    let armed = arm_arena4_canary_region(region_base, region_len);
    if armed {
        tracing::info!(
            base = format_args!("{region_base:#x}"),
            len_mib = region_len >> 20,
            "poolfix: WL3-M2 armed Arena 4 PAGE_NOACCESS canary via xmem commit hook"
        );
    }
    armed
}

fn install_arena4_canary(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    let raw_lazy = std::env::var(ARENA4_LAZY_ENV).ok();
    let raw_canary = std::env::var(ARENA4_CANARY_ENV).ok();
    let cmdline = process_cmdline();
    if cmdline_has_disable_shared_pools(&cmdline) {
        if raw_lazy.is_some() || raw_canary.is_some() {
            tracing::info!("poolfix: WL3-M2 arena4 lazy/canary skipped (+disableSharedPools active)");
        }
        return;
    }
    let lazy_on = should_enable_arena4_lazy(raw_lazy.as_deref(), &cmdline);
    let canary_on = should_enable_arena4_canary(raw_canary.as_deref(), &cmdline);
    if !lazy_on && !canary_on {
        if raw_lazy.is_some() {
            tracing::info!("poolfix: WL3-M2 arena4_lazy disabled ({ARENA4_LAZY_ENV}=0/off); using eager commit");
        }
        return;
    }
    let db = TitleDb::retail_1_0_2_1();
    let (Some(e0), Some(e1)) = (db.get(SymbolId::Arena4Range0), db.get(SymbolId::Arena4Range1)) else {
        tracing::warn!("poolfix: WL3-M2 arena4 titledb entries unavailable");
        return;
    };
    let (Some((buf0, lo0, hi0)), Some((buf1, lo1, hi1))) =
        (read_rdata_u64_pair(base, e0), read_rdata_u64_pair(base, e1))
    else {
        tracing::warn!("poolfix: WL3-M2 arena4 .rdata entries unreadable");
        return;
    };
    // Verify exact retail table bytes before arming VEH (never VirtualProtect .rdata itself).
    if db.verify_prologue_slice(&buf0, e0, None).is_err()
        || db.verify_prologue_slice(&buf1, e1, None).is_err()
    {
        tracing::warn!("poolfix: WL3-M2 arena4 .rdata prologue mismatch; lazy/canary disabled");
        return;
    }
    #[cfg(windows)]
    if !ensure_arena4_veh() {
        tracing::warn!("poolfix: WL3-M2 arena4 VEH registration failed");
        return;
    }
    ARENA4_EXPECTED_LEN0.store(lo0 as usize, Ordering::Release);
    ARENA4_EXPECTED_LEN1.store(lo1 as usize, Ordering::Release);
    if lazy_on {
        ARENA4_LAZY_ENABLED.store(true, Ordering::Release);
        #[cfg(windows)]
        larp_hle::modules::xmem::register_arena4_lazy_hooks(
            arena4_lazy_should_reserve,
            on_xmem_arena4_lazy_reserve,
        );
        if canary_on {
            // Telemetry flag only: skip registering `ARENA4_CANARY_HOOK` so lazy
            // uncommitted pages are never passed to `VirtualProtect(PAGE_NOACCESS)`.
            ARENA4_ENABLED.store(true, Ordering::Release);
        }
        tracing::info!(
            armed = true,
            canary_also_requested = canary_on,
            range0_lo = format_args!("{lo0:#x}"),
            range0_hi = format_args!("{hi0:#x}"),
            range1_lo = format_args!("{lo1:#x}"),
            range1_hi = format_args!("{hi1:#x}"),
            expected_len0_mib = lo0 >> 20,
            expected_len1_mib = lo1 >> 20,
            chunk_kib = ARENA4_LAZY_CHUNK_SIZE >> 10,
            "poolfix: NS3-7.3 WL3-M2 arena4_lazy: armed=true (LARP_LAZY_ARENA4 default ON; 64 KiB VEH demand-commit)"
        );
        return;
    }
    ARENA4_ENABLED.store(true, Ordering::Release);
    #[cfg(windows)]
    larp_hle::modules::xmem::register_arena4_canary_hook(on_xmem_arena4_commit);
    tracing::info!(
        range0_lo = format_args!("{lo0:#x}"),
        range0_hi = format_args!("{hi0:#x}"),
        range1_lo = format_args!("{lo1:#x}"),
        range1_hi = format_args!("{hi1:#x}"),
        expected_len0_mib = lo0 >> 20,
        expected_len1_mib = lo1 >> 20,
        veh_ready = ARENA4_ENABLED.load(Ordering::Acquire),
        "poolfix: NS3-7.3 WL3-M2 arena4 lock-free VEH canary ready (LARP_ARENA4_CANARY=1; xmem commit hook registered)"
    );
}

/// Texture-streaming record pool spec (`02-larpcity d5cb16a4b #1396`, GPL-3.0-or-later).
/// Distinct from `poolfix`'s 48-byte render record pool (`g_heap_events_pool`, strictly capped
/// at 40,000 by the static BSS deferred-free ring): indices are 16-bit with `0xFFFE` empty mark,
/// and the accompanying lookup table allocates `most + table_more` entries.
#[derive(Debug, Clone, Copy)]
pub struct TexturePoolSpec {
    pub made: usize,
    pub maker: usize,
    pub stock: u32,
    pub most: u32,
    pub table_more: u32,
}

static TEXTURE_POOL: OnceLock<TexturePoolSpec> = OnceLock::new();

fn texture_pool_target(pool: &TexturePoolSpec, asked: u32) -> u32 {
    if asked == 0 { 0 } else { asked.max(pool.most) }
}

unsafe extern "C" fn texture_pool_making(regs: *mut larp_loader::callhook::Regs) {
    let Some(pool) = TEXTURE_POOL.get() else { return };
    // SAFETY: callhook thunk passes live saved registers.
    let regs = unsafe { &mut *regs };
    let asked = regs.rdx as u32;
    let given = texture_pool_target(pool, asked);
    if given == asked {
        return;
    }
    regs.rdx = u64::from(given);
    let more = u64::from(given - asked) * u64::from(regs.r8 as u32);
    tracing::info!(
        "texture records: pool expanded {asked} -> {given} ({} KiB more, LARP_TEXTURE_ROOM=0 disables)",
        more >> 10
    );
}

fn should_expand_texture_room(env_val: Option<&str>, is_series_s: bool) -> bool {
    match env_val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => !is_series_s,
    }
}

/// Redirects the title's single texture-streaming pool creation call using RVAs
/// supplied by `larp-titledb` (keeps zero raw RVAs outside `larp-titledb`).
///
/// Bucket 3 console-profile gate: expands `40,000 -> 60,000` by default on
/// Series X, while keeping stock `40,000` on Series S (`Lockhart`'s tighter
/// fixed game heap traps `0x80000003` at `+0x22106e0` `rdx=0xf618` during boot
/// when expanded on top of `poolfix`'s GPU slab & worker-pool growth).
///
/// # Safety
/// The image at `base` is mapped and no title thread is executing yet.
pub unsafe fn install_texture_room(
    pool: TexturePoolSpec,
    base: usize,
    is_series_s: bool,
) -> Result<(), String> {
    let env_val = std::env::var("LARP_TEXTURE_ROOM").ok();
    if !should_expand_texture_room(env_val.as_deref(), is_series_s) {
        if is_series_s && env_val.is_none() {
            tracing::info!(
                "texture records: keeping stock {} count on Series S (Lockhart fixed heap; LARP_TEXTURE_ROOM=1 forces 60k)",
                pool.stock
            );
        } else {
            tracing::info!("texture records: leaving stock count (LARP_TEXTURE_ROOM=0)");
        }
        return Ok(());
    }
    if pool.most.saturating_add(pool.table_more) > 0xFFFE {
        return Err("texture pool most + table_more exceeds 0xFFFE sentinel".to_owned());
    }
    let _ = TEXTURE_POOL.set(pool);
    // SAFETY: caller guarantees mapped image before title execution; callhook checks target bytes.
    unsafe {
        larp_loader::callhook::redirect_call(
            base.checked_add(pool.made).ok_or("texture pool made overflow")?,
            base.checked_add(pool.maker).ok_or("texture pool maker overflow")?,
            texture_pool_making,
        )
    }
    .map_err(|e| format!("{e:#}"))
}

// ---------------------------------------------------------------------------
// NS3-8.1 #8c (`46-ravana c29bb994`): Series S graphics heap floor guard
// + NS3-7.3 #4 (`WL3-M2`): Arena 4 shutdown summary logger.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeriesSHeapAction {
    SkipNotSeriesS,
    SkipLowHostRam,
    AlreadyExpanded,
    Upgrade,
    Mismatch,
}

fn series_s_heap_action(
    is_series_s: bool,
    host_ram_gib: u64,
    cur_s: u64,
    cur_x: u64,
) -> SeriesSHeapAction {
    use larp_loader::larp_titledb::rvadb::w24::series_s_heap as s;
    if !is_series_s {
        return SeriesSHeapAction::SkipNotSeriesS;
    }
    if host_ram_gib < s::MIN_HOST_RAM_GIB {
        return SeriesSHeapAction::SkipLowHostRam;
    }
    if cur_s >= s::SERIES_X_HEAP_BYTES {
        return SeriesSHeapAction::AlreadyExpanded;
    }
    if cur_s == s::SERIES_S_HEAP_BYTES && cur_x == s::SERIES_X_HEAP_BYTES {
        return SeriesSHeapAction::Upgrade;
    }
    SeriesSHeapAction::Mismatch
}

/// Ensures a Series S retail `1.0.2.1` image with `host_ram_gib >= 16` has at
/// least the Series X `2,199 MiB` main graphics heap floor (`46-ravana c29bb994`).
///
/// Must only be called *after* `hooks::capacities`: ButterCream already lifts
/// both table slots to `WC_HEAP = 0xF000_0000` (3,840 MiB demand-committed), so
/// this helper treats `cur_s >= 2,199 MiB` as `AlreadyExpanded` and never shrinks it.
pub fn ensure_series_s_graphics_heap_floor(
    blake3_hex: &str,
    base: usize,
    image_size: usize,
    is_series_s: bool,
    host_ram_gib: u64,
) -> bool {
    use larp_loader::larp_titledb::rvadb::{resolve_rva, w24::series_s_heap as s};
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) || base == 0 {
        return false;
    }
    let Some(end_s) = s::SERIES_S_HEAP_RVA.checked_add(8) else {
        return false;
    };
    let Some(end_x) = s::SERIES_X_HEAP_RVA.checked_add(8) else {
        return false;
    };
    if end_s > image_size || end_x > image_size {
        return false;
    }
    let mut b_s = [0u8; 8];
    let mut b_x = [0u8; 8];
    let addr_s = resolve_rva(base, s::SERIES_S_HEAP_RVA);
    let addr_x = resolve_rva(base, s::SERIES_X_HEAP_RVA);
    if !read_process_bytes(addr_s, &mut b_s) || !read_process_bytes(addr_x, &mut b_x) {
        return false;
    }
    let cur_s = u64::from_le_bytes(b_s);
    let cur_x = u64::from_le_bytes(b_x);
    match series_s_heap_action(is_series_s, host_ram_gib, cur_s, cur_x) {
        SeriesSHeapAction::SkipNotSeriesS | SeriesSHeapAction::SkipLowHostRam => false,
        SeriesSHeapAction::AlreadyExpanded => {
            tracing::debug!(
                cur_mib = cur_s >> 20,
                "poolfix: Series S main graphics heap already >= 2,199 MiB (WC_HEAP preserved)"
            );
            true
        }
        SeriesSHeapAction::Mismatch => {
            tracing::warn!(
                cur_s_mib = cur_s >> 20,
                cur_x_mib = cur_x >> 20,
                "poolfix: Series S graphics heap table mismatch; keeping stock size"
            );
            false
        }
        SeriesSHeapAction::Upgrade => {
            let own = s::SERIES_S_HEAP_BYTES.to_le_bytes();
            let target = s::SERIES_X_HEAP_BYTES.to_le_bytes();
            // SAFETY: mapped verified retail image before title threads start; both table entries checked.
            match unsafe { larp_loader::patch(addr_s, &own, &target) } {
                Ok(()) => {
                    tracing::info!(
                        from_mib = s::SERIES_S_HEAP_BYTES >> 20,
                        to_mib = s::SERIES_X_HEAP_BYTES >> 20,
                        host_ram_gib,
                        "poolfix: lifted Series S main graphics heap floor to Series X size"
                    );
                    true
                }
                Err(why) => {
                    tracing::warn!(%why, "poolfix: Series S graphics heap patch failed");
                    false
                }
            }
        }
    }
}

/// Logs Arena 4 (`WL3-M2`) Stage-0 canary and lazy demand-commit totals cleanly
/// on process shutdown.
pub fn log_arena4_shutdown_stats() {
    let lazy_on = ARENA4_LAZY_ENABLED.load(Ordering::Acquire);
    let canary_on = ARENA4_ENABLED.load(Ordering::Acquire);
    if !lazy_on && !canary_on {
        return;
    }
    if lazy_on {
        let stats = arena4_lazy_stats();
        tracing::info!(
            spans = stats.spans,
            reserved_mib = stats.reserved_bytes >> 20,
            committed_kib = stats.committed_bytes >> 10,
            demand_faults = stats.demand_faults,
            first_rip = format_args!("{:#x}", stats.first_rip),
            first_off = format_args!("{:#x}", stats.first_off),
            saved_mib = stats.reserved_bytes.saturating_sub(stats.committed_bytes) >> 20,
            "poolfix: WL3-M2 arena4_lazy shutdown summary"
        );
    }
    if canary_on && !lazy_on {
        let base = ARENA4_CANARY_BASE.load(Ordering::Acquire);
        let end = ARENA4_CANARY_END.load(Ordering::Acquire);
        let (faults, first_rip, first_off) = arena4_canary_stats();
        tracing::info!(
            armed = base != 0 && end > base,
            len_mib = end.saturating_sub(base) >> 20,
            faults,
            first_rip = format_args!("{first_rip:#x}"),
            first_off = format_args!("{first_off:#x}"),
            "poolfix: WL3-M2 arena4 Stage-0 canary shutdown summary"
        );
    }
}

#[cfg(test)]
mod w24_poolfix_tests {
    use super::*;
    use larp_loader::larp_titledb::rvadb::w24::series_s_heap as s;

    #[test]
    fn series_s_heap_policy_preserves_wc_heap_and_gates_ram() {
        assert_eq!(
            series_s_heap_action(false, 32, s::SERIES_S_HEAP_BYTES, s::SERIES_X_HEAP_BYTES),
            SeriesSHeapAction::SkipNotSeriesS
        );
        assert_eq!(
            series_s_heap_action(true, 12, s::SERIES_S_HEAP_BYTES, s::SERIES_X_HEAP_BYTES),
            SeriesSHeapAction::SkipLowHostRam
        );
        assert_eq!(
            series_s_heap_action(true, 16, s::SERIES_S_HEAP_BYTES, s::SERIES_X_HEAP_BYTES),
            SeriesSHeapAction::Upgrade
        );
        // ButterCream's `WC_HEAP` (0xF000_0000 = 3,840 MiB) must never be shrunk.
        assert_eq!(
            series_s_heap_action(true, 32, 0xF000_0000, 0xF000_0000),
            SeriesSHeapAction::AlreadyExpanded
        );
        assert_eq!(
            series_s_heap_action(true, 32, s::SERIES_S_HEAP_BYTES, 0x1234),
            SeriesSHeapAction::Mismatch
        );
        assert!(!ensure_series_s_graphics_heap_floor("other", 0, 0, true, 32));
        log_arena4_shutdown_stats();
    }
}
