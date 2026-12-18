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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::{Function, RecordPools};

/// Extra bytes added to GPU slabs R3 and R4 before `FUN_145c5ff00` allocates
/// them (4 MiB each, rounded to 64 KiB by the title).
const R3_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
const R4_EXTRA_BYTES: u64 = 4 * 1024 * 1024;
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
static LOGGED_RECORD32: AtomicBool = AtomicBool::new(false);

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

    let new_r3 = old_r3.saturating_add(R3_EXTRA_BYTES);
    let new_r4 = old_r4.saturating_add(R4_EXTRA_BYTES);
    unsafe {
        r3_ptr.write_unaligned(new_r3);
        r4_ptr.write_unaligned(new_r4);
    }

    let ret = orig();
    if (ret as u8) != 0 {
        SLABS_GROWN.store(true, Ordering::Release);
        tracing::info!(
            "poolfix: grew GPU slabs R3 {} -> {} MiB, R4 {} -> {} MiB",
            old_r3 >> 20,
            new_r3 >> 20,
            old_r4 >> 20,
            new_r4 >> 20
        );
        return ret;
    }

    // `FUN_145c5ff00` already tore down and zeroed its partial allocation via
    // `FUN_142481c30`; restore stock slab sizes and retry cleanly.
    SLABS_GROWN.store(false, Ordering::Release);
    unsafe {
        r3_ptr.write_unaligned(old_r3);
        r4_ptr.write_unaligned(old_r4);
    }
    tracing::warn!("poolfix: expanded R3/R4 slab allocation failed; retrying with stock slab sizes");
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

/// Installs the render record pool, 32-byte GPU record pool, and worker-thread
/// object pool expansion hooks before title code runs.
pub fn install(blake3_hex: &str, base: usize) {
    install_record_pools(blake3_hex, base);
    install_worker_pools(blake3_hex, base);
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
            tracing::info!("poolfix: record48 + 32-byte GPU pool expansion installed ({placed}/3 hooks)");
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
            loop {
                std::thread::sleep(WORKER_TELEMETRY_INTERVAL);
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
                    "poolfix: worker-thread object pools used/peak/room ({WORKER_POOL_ENV})"
                );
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
}
