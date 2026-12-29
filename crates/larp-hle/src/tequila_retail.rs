//! Pure-Rust retail `1.0.2.1` hooks & patches from Wave `NS3-9.5` (`BNT-046`).
//!
//! All retail RVAs, prologue masks, and patch payloads live in
//! `larp_titledb::rvadb::ns3_95` and `larp_titledb::TitleDb::retail_1_0_2_1()`.
//! Zero raw hex RVAs, zero naked detours, and zero `nvapi64.dll` IAT patches.
//!
//! - [`apply_tree_crossfade_10m`] (`20-tequila ab869c2b`, `GPL-3.0-or-later`, Marc Mas)
//! - [`apply_crisp_sun_shadows`] (`20-tequila d54775e7`, `GPL-3.0-or-later`, recompdev / Peacerabbit)
//! - [`AskedCallSiteHooks`] (`20-tequila` `asked.rs`, `GPL-3.0-or-later`, call-site relays only)
//! - [`FasterStartup`] (`20-tequila 1327962e`, Zlizz3R Faster Startup 1.2.0, `MIT`)
//!
//! Wiring into `apps/larp/src/{run,hooks}.rs` post-W19 is 3 lines:
//! 1. `larp_hle::tequila_retail::apply_tree_crossfade_10m(base, build_id);`
//! 2. `larp_hle::tequila_retail::apply_crisp_sun_shadows(base, build_id, vram_gib);`
//! 3. `larp_hle::tequila_retail::AskedCallSiteHooks::install(base, build_id, on_unknown)?;`
//!    and `larp_hle::tequila_retail::FasterStartup::install(base, build_id, image_size, bench_ipc_active)?;`

use std::cell::Cell;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};
use std::time::Instant;

use larp_titledb::rvadb::{ns3_95, resolve_rva};
use larp_titledb::{BuildId, SymbolId, TitleDb};
use windows_sys::Win32::Foundation::{
    CompareObjectHandles, GENERIC_READ, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_SEQUENTIAL_SCAN, FILE_SHARE_DELETE, FILE_SHARE_READ, GetFinalPathNameByHandleW,
    ReOpenFile,
};
use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[inline]
fn build_is_retail(build_id: &str) -> bool {
    BuildId::RETAIL_1_0_2_1.matches_hex(build_id)
}

#[inline]
unsafe fn read_bytes(addr: usize, len: usize) -> &'static [u8] {
    // SAFETY: callers guarantee `addr..addr + len` lies inside the mapped retail image.
    unsafe { std::slice::from_raw_parts(addr as *const u8, len) }
}

#[inline]
unsafe fn matches_at(base: usize, rva: usize, expected: &[u8]) -> bool {
    let Some(addr) = base.checked_add(rva) else {
        return false;
    };
    if addr == 0 || addr.checked_add(expected.len()).is_none() {
        return false;
    }
    // SAFETY: caller guarantees mapped retail image at `base`.
    unsafe { read_bytes(addr, expected.len()) == expected }
}

#[inline]
fn verify_symbol(base: usize, id: SymbolId) -> Result<usize, String> {
    let db = TitleDb::retail_1_0_2_1();
    let entry = db
        .get(id)
        .ok_or_else(|| format!("missing TitleDb symbol {id:?}"))?;
    let addr = db
        .resolve(base, id)
        .ok_or_else(|| format!("failed to resolve TitleDb symbol {}", entry.name))?;
    let len = entry.mask_byte_len();
    if addr == 0 || addr.checked_add(len).is_none() {
        return Err(format!("invalid address span for {}", entry.name));
    }
    // SAFETY: caller guarantees `base` holds the mapped retail image covering `entry`.
    let bytes = unsafe { read_bytes(addr, len) };
    db.verify_prologue_slice(bytes, entry, None)
        .map_err(|e| format!("prologue mismatch for {}: {e}", entry.name))?;
    Ok(addr)
}

// =============================================================================
// 1. Tree imposter-to-3D crossfade 5 m -> 10 m (`ab869c2b`)
// =============================================================================

/// Patches `CS_Tree_BatchCull`'s single 9-byte load (`SymbolId::TreeCrossfadeLoad`)
/// to read the retail `10.0` float constant instead of `[r15 + 0x334]` (`5.0`).
///
/// Fails closed (zero bytes modified) on any build-hash, prologue, or constant mismatch.
pub fn apply_tree_crossfade_10m(base: usize, build_id: &str) -> bool {
    use ns3_95::tree_fade;

    if !build_is_retail(build_id) || base == 0 {
        tracing::info!("tequila_retail: tree_crossfade_10m=skipped_build");
        return false;
    }
    let Ok(load_addr) = verify_symbol(base, SymbolId::TreeCrossfadeLoad) else {
        tracing::warn!("tequila_retail: tree_crossfade_10m=skipped_mismatch");
        return false;
    };
    // SAFETY: verified retail image range checked via `matches_at`.
    if unsafe { !matches_at(base, tree_fade::CONST_10M_RVA, &tree_fade::CONST_10M_BYTES) } {
        tracing::warn!("tequila_retail: tree_crossfade_10m=skipped_const");
        return false;
    }
    // SAFETY: verified 9-byte retail instruction before title threads run.
    match unsafe { larp_loader::patch(load_addr, &tree_fade::LOAD_STOCK, &tree_fade::PATCH_10M) } {
        Ok(()) => {
            tracing::info!("tequila_retail: tree_crossfade_10m=applied");
            true
        }
        Err(error) => {
            tracing::warn!(%error, "tequila_retail: tree_crossfade_10m=failed");
            false
        }
    }
}

// =============================================================================
// 2. Crisp sun shadows (`CSM_NO_HALFRES` / `KEEP_DENSITY`, `d54775e7`)
// =============================================================================

/// Outcome returned by [`apply_crisp_sun_shadows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrispShadowOutcome {
    Applied,
    SkippedVram,
    SkippedBuild,
    SkippedMismatch,
}

static CSM_HIGH_RES: AtomicU32 = AtomicU32::new(ns3_95::csm_crisp::CSM_HIGH_STOCK);
static CSM_GAIN_BITS: AtomicU32 = AtomicU32::new(0);
static CSM_RES_ORIG: AtomicUsize = AtomicUsize::new(0);
static CSM_HALFRES_ORIG: AtomicUsize = AtomicUsize::new(0);
static CSM_HALFRES_BLOCKED: AtomicU64 = AtomicU64::new(0);
static CSM_PSSM_ORIG: AtomicUsize = AtomicUsize::new(0);
static CSM_BUBBLE_ORIG: AtomicUsize = AtomicUsize::new(0);
static CSM_BASE: AtomicUsize = AtomicUsize::new(0);
static CSM_C0_WIDENED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static FOR_C0: Cell<bool> = const { Cell::new(false) };
}

/// Resolution gain factor for High quality relative to stock `2048`.
#[inline]
pub fn csm_gain_of(quality: u32, high_res: u32) -> f32 {
    if quality == ns3_95::csm_crisp::CSM_HIGH_QUALITY {
        high_res as f32 / ns3_95::csm_crisp::CSM_HIGH_STOCK as f32
    } else {
        1.0
    }
}

/// Holds `target` lambda no lower than keeps every cascade at least as dense as `stock`.
#[inline]
pub fn csm_lambda_for(stock: f32, target: f32, keep_density: bool, gain: f32) -> f32 {
    if !(stock > 0.0 && (0.10..=0.99).contains(&target)) {
        return stock;
    }
    if !keep_density {
        return target;
    }
    if gain > 1.0 {
        target.max(1.0 - gain * (1.0 - stock))
    } else {
        stock
    }
}

/// Widens Cascade 0 to the full frustum only when the shadow map in use is larger than stock.
#[inline]
pub fn csm_full_c0_when_larger(gain: f32) -> bool {
    gain > 1.0
}

#[inline]
fn csm_gain() -> f32 {
    f32::from_bits(CSM_GAIN_BITS.load(Ordering::Relaxed))
}

/// Stage 0 counter: dynamic half-res CSM fallback attempts suppressed.
#[inline]
pub fn csm_halfres_blocked_count() -> u64 {
    CSM_HALFRES_BLOCKED.load(Ordering::Relaxed)
}

/// Stage 0 counter: Cascade 0 tight-bubble overrides widened to full frustum.
#[inline]
pub fn csm_c0_widened_count() -> u64 {
    CSM_C0_WIDENED.load(Ordering::Relaxed)
}

extern "system" fn csm_res_detour(
    out: *mut [u32; 2],
    quality: u32,
    clamp: u32,
    half: u8,
    out_bias: *mut u32,
) {
    type Original = extern "system" fn(*mut [u32; 2], u32, u32, u8, *mut u32);
    // SAFETY: `apply_crisp_sun_shadows` stored the verified trampoline with Win64 ABI.
    let original: Original = unsafe { std::mem::transmute(CSM_RES_ORIG.load(Ordering::Acquire)) };
    original(out, quality, clamp, half, out_bias);
    if half == 0 && !out_bias.is_null() {
        let gain = csm_gain_of(quality, CSM_HIGH_RES.load(Ordering::Relaxed));
        let prev = f32::from_bits(CSM_GAIN_BITS.swap(gain.to_bits(), Ordering::Relaxed));
        if gain > 1.0 && prev <= 1.0 {
            tracing::info!(quality, gain, high_res = CSM_HIGH_RES.load(Ordering::Relaxed), "tequila_retail: csm_res active (3072 High CSM)");
        }
    }
}

extern "system" fn csm_no_halfres_detour(mgr: *const c_void) -> u8 {
    type Original = extern "system" fn(*const c_void) -> u8;
    // SAFETY: `apply_crisp_sun_shadows` stored the verified trampoline with Win64 ABI.
    let original: Original =
        unsafe { std::mem::transmute(CSM_HALFRES_ORIG.load(Ordering::Acquire)) };
    let stock = original(mgr);
    if stock != 0 {
        let blocked = CSM_HALFRES_BLOCKED.fetch_add(1, Ordering::Relaxed) + 1;
        if blocked == 1 || blocked == 60 || blocked.is_multiple_of(600) {
            tracing::info!(blocked, "tequila_retail: csm_no_halfres suppressed fallback");
        }
    }
    0
}

extern "system" fn csm_pssm_detour(stock_lambda: f32) {
    type Original = extern "system" fn(f32);
    // SAFETY: `apply_crisp_sun_shadows` stored the verified trampoline with Win64 ABI.
    let original: Original = unsafe { std::mem::transmute(CSM_PSSM_ORIG.load(Ordering::Acquire)) };
    let active = csm_lambda_for(
        stock_lambda,
        ns3_95::csm_crisp::CSM_LAMBDA_CRISP,
        true,
        csm_gain(),
    );
    original(active);
}

unsafe extern "C" fn csm_c0_asks(_: *mut larp_loader::callhook::Regs) {
    FOR_C0.set(true);
}

extern "system" fn csm_bubble_detour(out_sphere: *mut [f32; 4], arg1: f32, arg2: f32) -> u8 {
    type Original = extern "system" fn(*mut [f32; 4], f32, f32) -> u8;
    // SAFETY: `apply_crisp_sun_shadows` stored the verified trampoline with Win64 ABI.
    let original: Original = unsafe { std::mem::transmute(CSM_BUBBLE_ORIG.load(Ordering::Acquire)) };
    if FOR_C0.replace(false) && csm_full_c0_when_larger(csm_gain()) {
        let n = CSM_C0_WIDENED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            tracing::info!(widened = n, "tequila_retail: csm_c0_widened active (full C0 frustum on 3072 CSM)");
        }
        return 0;
    }
    original(out_sphere, arg1, arg2)
}

/// Applies `CSM_NO_HALFRES` + `KEEP_DENSITY` (`3072x12288` High CSM, `lambda <= 0.78`
/// bounded to preserve stock texel density, Cascade 0 widened only when gain > 1.0).
///
/// Automatically skips on `< 10 GiB` VRAM GPUs to protect 6–8 GB cards from shadow-pass
/// regressions, and verifies every table/prologue before mutating a single byte.
pub fn apply_crisp_sun_shadows(base: usize, build_id: &str, vram_gib: u64) -> CrispShadowOutcome {
    use ns3_95::csm_crisp;

    if !build_is_retail(build_id) || base == 0 {
        tracing::info!("tequila_retail: csm_crisp=skipped_build");
        return CrispShadowOutcome::SkippedBuild;
    }
    if vram_gib < csm_crisp::MIN_CRISP_VRAM_GIB {
        tracing::info!(vram_gib, "tequila_retail: csm_crisp=skipped_vram");
        return CrispShadowOutcome::SkippedVram;
    }

    // Fail-closed pre-flight check of every site before mutating any byte.
    let Ok(res_addr) = verify_symbol(base, SymbolId::CsmRes) else {
        tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (csm_res)");
        return CrispShadowOutcome::SkippedMismatch;
    };
    let Ok(halfres_addr) = verify_symbol(base, SymbolId::CsmHalfres) else {
        tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (csm_halfres)");
        return CrispShadowOutcome::SkippedMismatch;
    };
    let Ok(pssm_addr) = verify_symbol(base, SymbolId::CsmPssm) else {
        tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (csm_pssm)");
        return CrispShadowOutcome::SkippedMismatch;
    };
    let Ok(c0_call_addr) = verify_symbol(base, SymbolId::CsmTightC0Call) else {
        tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (csm_tight_c0_call)");
        return CrispShadowOutcome::SkippedMismatch;
    };
    // Decode live `call rel32` target at `c0_call_addr`: resolves to `LOCAL_BUBBLE_SPHERE_RVA`
    // on stock PE or to BOLT's `.texthot` relocated function when `V3-2.5 BOLT` is active.
    // SAFETY: `c0_call_addr` is a verified 5-byte `call rel32` inside the mapped retail image.
    let call_bytes = unsafe { read_bytes(c0_call_addr, 5) };
    if call_bytes[0] != 0xE8 {
        tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (csm_tight_c0_opcode)");
        return CrispShadowOutcome::SkippedMismatch;
    }
    let rel32 = i32::from_le_bytes([call_bytes[1], call_bytes[2], call_bytes[3], call_bytes[4]]);
    let bubble_addr = c0_call_addr
        .wrapping_add(5)
        .wrapping_add(rel32 as isize as usize);
    // SAFETY: caller guarantees mapped retail image at `base`; `bubble_addr` is verified against
    // the exact 10-byte `ComputeBubbleSphere` prologue before patching any byte.
    if bubble_addr == 0
        || unsafe {
            !matches_at(base, csm_crisp::CSM_RES_TABLE_RVA, &csm_crisp::CSM_RES_TABLE_STOCK)
                || read_bytes(bubble_addr, csm_crisp::LOCAL_BUBBLE_SPHERE_ENTRY.len())
                    != csm_crisp::LOCAL_BUBBLE_SPHERE_ENTRY
        }
    {
        tracing::warn!(
            bubble_rva = format_args!("{:#x}", bubble_addr.wrapping_sub(base)),
            "tequila_retail: csm_crisp=skipped_mismatch (table_or_bubble)"
        );
        return CrispShadowOutcome::SkippedMismatch;
    }

    let table_addr = resolve_rva(base, csm_crisp::CSM_RES_TABLE_RVA);
    let mut patched_table = csm_crisp::CSM_RES_TABLE_STOCK;
    patched_table[8..12].copy_from_slice(&csm_crisp::CSM_HIGH_CRISP.to_le_bytes());

    CSM_BASE.store(base, Ordering::Release);
    // SAFETY: all 6 retail sites/tables verified above, before title threads start.
    unsafe {
        if larp_loader::patch(table_addr, &csm_crisp::CSM_RES_TABLE_STOCK, &patched_table).is_err() {
            tracing::warn!("tequila_retail: csm_crisp=skipped_mismatch (patch_table)");
            return CrispShadowOutcome::SkippedMismatch;
        }
        CSM_HIGH_RES.store(csm_crisp::CSM_HIGH_CRISP, Ordering::Release);
        if larp_loader::detour(
            res_addr,
            &csm_crisp::CSM_RES_ENTRY,
            &[],
            csm_res_detour as *const () as usize,
            &CSM_RES_ORIG,
        )
        .is_err()
            || larp_loader::detour(
                halfres_addr,
                &csm_crisp::CSM_HALFRES_ENTRY,
                &[],
                csm_no_halfres_detour as *const () as usize,
                &CSM_HALFRES_ORIG,
            )
            .is_err()
            || larp_loader::detour(
                pssm_addr,
                &csm_crisp::CSM_PSSM_ENTRY,
                &[],
                csm_pssm_detour as *const () as usize,
                &CSM_PSSM_ORIG,
            )
            .is_err()
            || larp_loader::callhook::redirect_call(c0_call_addr, bubble_addr, csm_c0_asks).is_err()
            || larp_loader::detour(
                bubble_addr,
                &csm_crisp::LOCAL_BUBBLE_SPHERE_ENTRY,
                &[],
                csm_bubble_detour as *const () as usize,
                &CSM_BUBBLE_ORIG,
            )
            .is_err()
        {
            tracing::warn!("tequila_retail: csm_crisp=partial_failure");
            return CrispShadowOutcome::SkippedMismatch;
        }
    }
    tracing::info!(
        vram_gib,
        high_res = csm_crisp::CSM_HIGH_CRISP,
        "tequila_retail: csm_crisp=applied"
    );
    CrispShadowOutcome::Applied
}

// =============================================================================
// 3. `asked.rs` `.pdata`-safe call-site relays (NEVER patch `0x0193_DE10` entry)
// =============================================================================

type UnknownCallback = Arc<dyn Fn(usize) + Send + Sync + 'static>;

static ASKED_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static ASKED_UNKNOWN_COUNT: AtomicU64 = AtomicU64::new(0);
static ASKED_CALLBACK: LazyLock<RwLock<Option<UnknownCallback>>> =
    LazyLock::new(|| RwLock::new(None));

/// `.pdata`-safe call-site relay installed at `SymbolId::AskedCallSite0` and
/// `SymbolId::AskedCallSite1` (never at `SymbolId::AskedTexCreate`'s entry).
pub struct AskedCallSiteHooks;

impl AskedCallSiteHooks {
    /// Installs relays at both verified `tex_create_resource` call sites.
    ///
    /// When `create(texture, from)` succeeds (`done as u8 != 0`), `from` gave no
    /// memory (`from == 0 || [from+0x10] == 0`), and `[texture+0x18] == 0`, invokes
    /// `on_unknown(object)` where `object = [texture+0x20]`.
    pub fn install<F>(base: usize, build_id: &str, on_unknown: F) -> Result<bool, String>
    where
        F: Fn(usize) + Send + Sync + 'static,
    {
        if !build_is_retail(build_id) || base == 0 {
            tracing::info!("tequila_retail: asked_callsites=skipped_build");
            return Ok(false);
        }
        // Verify CREATE entry (read-only!) and BOTH call sites before mutating either.
        let create_addr = verify_symbol(base, SymbolId::AskedTexCreate)?;
        let call0_addr = verify_symbol(base, SymbolId::AskedCallSite0)?;
        let call1_addr = verify_symbol(base, SymbolId::AskedCallSite1)?;

        *ASKED_CALLBACK
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(on_unknown));
        ASKED_ORIGINAL.store(create_addr, Ordering::Release);

        // SAFETY: both call sites were verified to call `create_addr`; `asked_made` matches ABI.
        unsafe {
            larp_loader::call_site(
                call0_addr,
                &ns3_95::asked::CALL_0_ORIG,
                asked_made as *const () as usize,
            )
            .map_err(|e| format!("asked call site 0: {e}"))?;
            larp_loader::call_site(
                call1_addr,
                &ns3_95::asked::CALL_1_ORIG,
                asked_made as *const () as usize,
            )
            .map_err(|e| format!("asked call site 1: {e}"))?;
        }
        tracing::info!("tequila_retail: asked_callsites=applied");
        Ok(true)
    }

    /// Stage 0 counter: textures reported as having no CPU address known by the title.
    #[inline]
    pub fn unknown_count() -> u64 {
        ASKED_UNKNOWN_COUNT.load(Ordering::Relaxed)
    }
}

extern "system" fn asked_made(texture: usize, from: usize) -> u64 {
    use ns3_95::asked::{FROM_GIVEN_OFF, TEX_MEMORY_OFF, TEX_OBJECT_OFF};
    type CreateFn = extern "system" fn(usize, usize) -> u64;
    // SAFETY: invoked only from verified retail `tex_create_resource` call sites.
    unsafe {
        let given = from != 0 && ((from + FROM_GIVEN_OFF) as *const u64).read_unaligned() != 0;
        let create: CreateFn = std::mem::transmute(ASKED_ORIGINAL.load(Ordering::Acquire));
        let done = create(texture, from);
        if (done as u8) != 0
            && !given
            && texture != 0
            && ((texture + TEX_MEMORY_OFF) as *const u64).read_unaligned() == 0
        {
            let object = ((texture + TEX_OBJECT_OFF) as *const u64).read_unaligned() as usize;
            if object != 0 {
                ASKED_UNKNOWN_COUNT.fetch_add(1, Ordering::Relaxed);
                if let Some(cb) = ASKED_CALLBACK
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
                {
                    cb(object);
                }
            }
        }
        done
    }
}

// =============================================================================
// 4. Faster Startup 1.2.0 (Zlizz3R, MIT) — HARD-DISABLED under `bench_ipc_active`
//    and ZERO `startup_profiles.rs` `nvapi64.dll` export-table patch!
// =============================================================================

const FS_OFF: u8 = 0;
const FS_ACCOUNT: u8 = 1;
const FS_PASSED: u8 = 2;

static FS_PHASE: AtomicU8 = AtomicU8::new(FS_OFF);
static FS_BASE: AtomicUsize = AtomicUsize::new(0);
static FS_UPDATE_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_READY_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_SEARCH_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_SCENES_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_CREATE_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_SHADER_READ_ORIG: AtomicUsize = AtomicUsize::new(0);
static FS_POLL_HITS: AtomicU64 = AtomicU64::new(0);
static FS_HAND_OVER_DEFERRED: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct Waits {
    steps: u8,
    cancelled: bool,
    since: Option<u8>,
    last: Option<u64>,
}

impl Waits {
    fn advance(&mut self, frame: u64, busy: bool) -> bool {
        if self.steps >= 2 {
            return false;
        }
        if busy {
            self.since = Some(0);
        } else if self.last != Some(frame)
            && let Some(n) = &mut self.since
        {
            *n += 1;
            if *n == 4 {
                self.steps += 1;
                self.since = None;
                self.last = Some(frame);
                return true;
            }
        }
        self.last = Some(frame);
        false
    }
}

#[derive(Default)]
struct Opening {
    candidates: Vec<u32>,
    created: Vec<u32>,
    shortened: Option<u32>,
    waits: Waits,
    seen_loading: bool,
}

impl Opening {
    fn created(&mut self, name: u32) {
        if self.shortened.is_none()
            && name != 0
            && self.created.len() < 8
            && self.candidates.contains(&name)
            && !self.created.contains(&name)
        {
            self.created.push(name);
        }
    }

    fn matches(&self, name: u32, seconds: f32) -> bool {
        self.shortened.is_none()
            && seconds > 0.5
            && seconds < 60.0
            && self.created.contains(&name)
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

static FS_OPENING: LazyLock<Mutex<Opening>> = LazyLock::new(Mutex::default);

struct ArchiveSnapshot {
    original: OwnedHandle,
    data: Vec<u8>,
    reads: u64,
}

impl ArchiveSnapshot {
    fn load(handle: HANDLE, attempted: &mut bool) -> Option<Self> {
        if *attempted {
            return None;
        }
        let mut path = [0u16; 1024];
        // SAFETY: caller owns `handle` throughout this call.
        let n = unsafe {
            GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, 0)
        } as usize;
        let name = path.get(..n)?.rsplit(|&c| c == u16::from(b'\\')).next()?;
        if !String::from_utf16_lossy(name).eq_ignore_ascii_case("shaders.rpf") {
            return None;
        }
        *attempted = true;
        // SAFETY: caller guarantees `handle` is live during this call.
        let original = unsafe { BorrowedHandle::borrow_raw(handle) }
            .try_clone_to_owned()
            .ok()?;
        let raw = unsafe {
            ReOpenFile(
                handle,
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_DELETE,
                FILE_FLAG_SEQUENTIAL_SCAN,
            )
        };
        if raw == INVALID_HANDLE_VALUE {
            return None;
        }
        // SAFETY: freshly reopened private handle, closed on drop.
        let mut file = unsafe { File::from_raw_handle(raw) };
        let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(1..=512 << 20).contains(&size) {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(size).ok()?;
        data.resize(size, 0);
        file.read_exact(&mut data).ok()?;
        Some(Self {
            original,
            data,
            reads: 0,
        })
    }

    fn part(&mut self, handle: HANDLE, offset: u64, n: usize) -> Option<&[u8]> {
        // SAFETY: kernel-object identity check prevents handle-number reuse bugs.
        if unsafe { CompareObjectHandles(handle, self.original.as_raw_handle()) } == 0 {
            return None;
        }
        let start = usize::try_from(offset).ok()?;
        let slice = self.data.get(start..start.checked_add(n)?)?;
        self.reads += 1;
        Some(slice)
    }
}

struct ShaderCache {
    attempted: bool,
    archive: Option<ArchiveSnapshot>,
}

static FS_SHADER_CACHE: Mutex<ShaderCache> = Mutex::new(ShaderCache {
    attempted: false,
    archive: None,
});

#[inline]
fn confirm_account(shown: u8, picker: u8, signal: u32) -> bool {
    shown & 1 != 0 && picker & 1 == 0 && signal == 0
}

#[inline]
fn missing_room(phase: u8, b: usize, c: usize, room: u32) -> bool {
    phase != FS_OFF && b != 0 && c == 0 && room == 0
}

fn last_named(entries: &[[u32; 3]], name: u32) -> Option<usize> {
    if name == 0 {
        return None;
    }
    if entries.len() >= 8 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; each chunk holds exactly 24 u32 words (3 x 256-bit).
        return unsafe { last_eight_avx2(entries, name) };
    }
    entries.iter().rposition(|entry| entry[0] == name)
}

#[target_feature(enable = "avx2")]
unsafe fn last_eight_avx2(mut entries: &[[u32; 3]], name: u32) -> Option<usize> {
    use std::arch::x86_64::*;
    let want = _mm256_set1_epi32(name as i32);
    while let Some((rest, block)) = entries.split_last_chunk::<8>() {
        let words = block.as_ptr().cast::<__m256i>();
        let mask = |i| {
            // SAFETY: 3 unaligned 256-bit loads span `block` (96 bytes) exactly.
            let got = unsafe { _mm256_loadu_si256(words.add(i)) };
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(got, want))) as u32
        };
        let hits = (mask(0) | (mask(1) << 8) | (mask(2) << 16)) & 0x24_9249;
        if hits != 0 {
            return Some(rest.len() + hits.ilog2() as usize / 3);
        }
        entries = rest;
    }
    entries.iter().rposition(|entry| entry[0] == name)
}

#[inline]
fn fs_read<const N: usize>(at: usize) -> Option<[u8; N]> {
    if at == 0 || at.checked_add(N).is_none() {
        return None;
    }
    let mut out = [0u8; N];
    // SAFETY: called only on live mapped title memory verified by `FasterStartup::install`.
    unsafe {
        std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), N);
    }
    Some(out)
}

#[inline]
fn fs_ptr(at: usize) -> Option<usize> {
    let p = usize::from_le_bytes(fs_read(at)?);
    (p != 0).then_some(p)
}

#[inline]
fn fs_u32(at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(fs_read(at)?))
}

#[inline]
fn fs_loading() -> bool {
    let base = FS_BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    let addr = resolve_rva(base, ns3_95::faster_startup::LOADING_RVA);
    // SAFETY: verified retail boolean getter.
    unsafe { std::mem::transmute::<usize, extern "system" fn() -> u8>(addr)() != 0 }
}

fn scene_lookup(manager: usize, id: u32) -> Option<usize> {
    let groups = fs_u32(manager.checked_add(8)?)? as usize;
    if id == 0 || !(1..=4096).contains(&groups) {
        return None;
    }
    let table = fs_ptr(manager.checked_add(16)?)?;
    for group in 0..groups {
        let row = fs_read::<0x110>(table.checked_add(group * 0x110)?)?;
        for (i, entry) in row[16..].chunks_exact(16).enumerate() {
            if row[i] < 0x80 && entry[..4] == id.to_le_bytes() {
                return Some(usize::from_le_bytes(entry[8..].try_into().ok()?))
                    .filter(|&p| p != 0);
            }
        }
    }
    None
}

fn flight_candidates(call: usize) -> Option<Vec<u32>> {
    let args = fs_ptr(call)?;
    let result = fs_ptr(call.checked_add(8)?)?;
    let n = fs_u32(result)? as usize;
    if !(1..=256).contains(&n) {
        return None;
    }
    let array = fs_ptr(fs_ptr(args.checked_add(8)?)?)?;
    let stride = fs_u32(array.checked_add(0x10)?)? as usize;
    if !matches!(stride, 4 | 8) || fs_read::<1>(array.checked_add(0x14)?)?[0] & 1 != 0 {
        return None;
    }
    let data_ptr = array.checked_add(0x28)?;
    let byte_len = n.checked_mul(stride)?;
    if data_ptr.checked_add(byte_len).is_none() {
        return None;
    }
    // SAFETY: bounded read of verified script array inline elements.
    let data = unsafe { read_bytes(data_ptr, byte_len) };
    Some(
        data.chunks_exact(stride)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .filter(|&name| name != 0)
            .collect(),
    )
}

fn shorten_opening_scene(base: usize, opening: &Opening) -> Option<u32> {
    let id = fs_u32(resolve_rva(base, ns3_95::faster_startup::FLIGHT_CURRENT_RVA))?;
    if id == 0 {
        return None;
    }
    let mgr = fs_ptr(resolve_rva(base, ns3_95::faster_startup::FLIGHT_MANAGER_RVA))?;
    let scene = scene_lookup(mgr, id)?;
    let name = fs_u32(scene.checked_add(0x5C)?)?;
    let at = scene.checked_add(0x480)?;
    let duration = f32::from_le_bytes(fs_read(at)?);
    if !opening.matches(name, duration)
        || fs_u32(resolve_rva(base, ns3_95::faster_startup::FLIGHT_CURRENT_RVA))? != id
    {
        return None;
    }
    let mut wrote = 0usize;
    let short = 0.001f32;
    // SAFETY: kernel validates destination writability; writes only this scene's duration.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            at as *mut c_void,
            (&short as *const f32).cast(),
            4,
            &mut wrote,
        )
    };
    (ok != 0 && wrote == 4).then_some(id)
}

fn fs_account_update_inner(screen: usize) {
    // SAFETY: verified retail account screen pointer and trampoline.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(usize)>(
            FS_UPDATE_ORIG.load(Ordering::Acquire),
        )(screen);
        if FS_PHASE.load(Ordering::Acquire) != FS_ACCOUNT || screen == 0 {
            return;
        }
        let shown = ((screen + 0x48) as *const u8).read_unaligned();
        let picker = ((screen + 0x80) as *const u8).read_unaligned();
        let signal = ((screen + 0x18) as *const u32).read_unaligned();
        if !confirm_account(shown, picker, signal) {
            return;
        }
        let base = FS_BASE.load(Ordering::Acquire);
        let player_fn = resolve_rva(base, ns3_95::faster_startup::PLAYER_RVA);
        let player = std::mem::transmute::<usize, extern "system" fn() -> usize>(player_fn)();
        if player != 0
            && FS_PHASE
                .compare_exchange(FS_ACCOUNT, FS_PASSED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            ((screen + 0x18) as *mut u32)
                .write_unaligned(ns3_95::faster_startup::ACCOUNT_CONFIRM_SIGNAL);
        }
    }
}

extern "system" fn fs_account_update(screen: usize) {
    fs_account_update_inner(screen);
}

fn fs_check_device_at(devices: usize, who: i32, is_lost_site: bool) -> u8 {
    // SAFETY: verified retail `DEVICE_READY_RVA` signature and object layout.
    unsafe {
        let original = std::mem::transmute::<usize, extern "system" fn(usize, i32) -> u8>(
            FS_READY_ORIG.load(Ordering::Acquire),
        );
        let answer = original(devices, who);
        if answer != 0 {
            return answer;
        }
        match FS_PHASE.load(Ordering::Acquire) {
            FS_PASSED if is_lost_site => 1,
            FS_ACCOUNT if !is_lost_site && devices != 0 && (0..5).contains(&who) => {
                let which = ((devices + 0x190) as *const usize).read_unaligned();
                if which == 0 {
                    return 0;
                }
                let index = (which as *const i32).read_unaligned();
                if !(0..5).contains(&index) {
                    return 0;
                }
                let now = ((devices + who as usize * 0x50) as *const u32).read_unaligned();
                ((devices + index as usize * 0x50 + 0x18) as *mut u32).write_unaligned(now);
                original(devices, who)
            }
            _ => 0,
        }
    }
}

// `.pdata`-safe call-site relays (zero naked detours).
extern "system" fn fs_ready_idle_wait(devices: usize, who: i32) -> u8 {
    fs_check_device_at(devices, who, false)
}

extern "system" fn fs_ready_lost(devices: usize, who: i32) -> u8 {
    fs_check_device_at(devices, who, true)
}

extern "system" fn fs_search(list: usize, predicate: usize) -> u32 {
    // SAFETY: specializes only the verified `SAME_NAME_RVA` equality predicate.
    unsafe {
        let base = FS_BASE.load(Ordering::Acquire);
        if FasterStartup::is_active()
            && base != 0
            && list != 0
            && predicate != 0
            && ((predicate + 0x50) as *const usize).read_unaligned()
                == resolve_rva(base, ns3_95::faster_startup::SAME_NAME_RVA)
        {
            let count = ((list + 0x2C) as *const i32).read_unaligned();
            let entries = ((list + 0x30) as *const usize).read_unaligned();
            let captures = (predicate + 15) & !15;
            let out = (captures as *const usize).read_unaligned();
            let key = ((captures + 8) as *const usize).read_unaligned();
            if (1..=1_000_000).contains(&count)
                && entries != 0
                && entries.is_multiple_of(4)
                && out != 0
                && key != 0
            {
                let all = std::slice::from_raw_parts(entries as *const [u32; 3], count as usize);
                let needle = (key as *const u32).read_unaligned();
                if let Some(i) = last_named(all, needle) {
                    (out as *mut usize).write_unaligned(entries + i * 12);
                    return 0;
                }
                return 1;
            }
        }
        std::mem::transmute::<usize, extern "system" fn(usize, usize) -> u32>(
            FS_SEARCH_ORIG.load(Ordering::Acquire),
        )(list, predicate)
    }
}

extern "system" fn fs_flight_scenes(call: usize) {
    // SAFETY: verified retail native handler trampoline.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(usize)>(
            FS_SCENES_ORIG.load(Ordering::Acquire),
        )(call);
    }
    if FS_PHASE.load(Ordering::Acquire) != FS_PASSED
        || !fs_loading()
        || fs_u32(call.wrapping_add(16)).is_none_or(|n| !(2..=32).contains(&n))
    {
        return;
    }
    let mut opening = FS_OPENING.lock().unwrap_or_else(PoisonError::into_inner);
    if opening.shortened.is_none() && FasterStartup::is_active() {
        opening.seen_loading = true;
        opening.candidates = flight_candidates(call).unwrap_or_default();
    }
}

extern "system" fn fs_flight_create(call: usize) {
    if FS_PHASE.load(Ordering::Acquire) == FS_PASSED
        && fs_loading()
        && fs_u32(call.wrapping_add(16)).is_some_and(|n| (1..=32).contains(&n))
        && let Some(name) = fs_ptr(call).and_then(fs_u32)
    {
        FS_OPENING
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .created(name);
    }
    // SAFETY: preserve original call and result slot.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(usize)>(
            FS_CREATE_ORIG.load(Ordering::Acquire),
        )(call);
    }
}

extern "system" fn fs_shader_read(
    this: usize,
    file: HANDLE,
    offset: u64,
    out: *mut u8,
    n: u32,
) -> u32 {
    if FasterStartup::is_active()
        && !out.is_null()
        && (1..=1 << 20).contains(&n)
        && !file.is_null()
        && file != INVALID_HANDLE_VALUE
        && let Ok(mut cache) = FS_SHADER_CACHE.try_lock()
        && FasterStartup::is_active()
    {
        if cache.archive.is_none() {
            cache.archive = ArchiveSnapshot::load(file, &mut cache.attempted);
        }
        if let Some(data) = cache
            .archive
            .as_mut()
            .and_then(|a| a.part(file, offset, n as usize))
        {
            // SAFETY: verified positional reader owns `n` bytes at `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
            }
            return n;
        }
    }
    type ReadAt = extern "system" fn(usize, HANDLE, u64, *mut u8, u32) -> u32;
    // SAFETY: verified retail positional reader trampoline.
    unsafe {
        std::mem::transmute::<usize, ReadAt>(FS_SHADER_READ_ORIG.load(Ordering::Acquire))(
            this, file, offset, out, n,
        )
    }
}

/// First-load-only Faster Startup controller (Zlizz3R MIT 1.2.0).
///
/// **Hard safety invariant:** when `bench_ipc_active == true`, installation is a
/// strict zero-patch no-op (zero hooks, zero byte writes, `is_active() == false`).
pub struct FasterStartup;

impl FasterStartup {
    /// Returns `true` only when Faster Startup is permitted (never under bench IPC).
    #[inline]
    pub fn should_enable(bench_ipc_active: bool, env_override: Option<&str>) -> bool {
        if bench_ipc_active {
            return false;
        }
        match env_override.map(str::trim).filter(|s| !s.is_empty()) {
            Some(v) => !matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            ),
            None => true,
        }
    }

    /// Returns `true` while Faster Startup is armed during the first world load.
    #[inline]
    pub fn is_active() -> bool {
        FS_PHASE.load(Ordering::Acquire) != FS_OFF
    }

    /// Stage 0 counter: loading file-poll `Sleep(1|2)` waits converted to 25 us spin+yield.
    #[inline]
    pub fn poll_hits() -> u64 {
        FS_POLL_HITS.load(Ordering::Relaxed)
    }

    /// Returns `true` when `0x04E3_10F0` was deferred to `hooks::global_cbuf_upload`.
    #[inline]
    pub fn hand_over_deferred() -> bool {
        FS_HAND_OVER_DEFERRED.load(Ordering::Relaxed)
    }

    /// Returns `true` iff `(place, ms)` is one of the 8 verified retail loading file-poll loops.
    #[inline]
    pub fn is_loading_poll(place: usize, ms: u32) -> bool {
        matches!(ms, 1 | 2) && ns3_95::faster_startup::POLLS.contains(&place)
    }

    /// Hook entry for `larp-hle/src/modules/waits.rs::sleep_from` (post-W19):
    /// spins 25 us + yields for the 8 verified loading file-poll loops while active.
    pub fn maybe_spin_poll(place: usize, ms: u32) -> bool {
        if !Self::is_active() || !Self::is_loading_poll(place, ms) {
            return false;
        }
        FS_POLL_HITS.fetch_add(1, Ordering::Relaxed);
        let began = Instant::now();
        while began.elapsed().as_micros() < ns3_95::faster_startup::POLL_SPIN_US {
            std::hint::spin_loop();
        }
        std::thread::yield_now();
        true
    }

    /// Composition predicate for `apps/larp/src/hooks.rs::global_cbuf_upload_guarded`
    /// (shares retail `SymbolId::FastStartupHandOver` = `0x04E3_10F0`).
    pub fn should_skip_hand_over(b: usize, c: usize) -> bool {
        let phase = FS_PHASE.load(Ordering::Acquire);
        let base = FS_BASE.load(Ordering::Acquire);
        if phase == FS_OFF || base == 0 {
            return false;
        }
        let room = fs_u32(resolve_rva(base, ns3_95::faster_startup::ROOM_RVA)).unwrap_or(1);
        missing_room(phase, b, c, room)
    }

    /// Verifies all 8 `POLLS` call sites in `base` actually call `SLEEP_THUNK_RVA`.
    pub fn verify_poll_sites(base: usize) -> bool {
        let ids = [
            SymbolId::FastStartupPoll0,
            SymbolId::FastStartupPoll1,
            SymbolId::FastStartupPoll2,
            SymbolId::FastStartupPoll3,
            SymbolId::FastStartupPoll4,
            SymbolId::FastStartupPoll5,
            SymbolId::FastStartupPoll6,
            SymbolId::FastStartupPoll7,
        ];
        ids.into_iter().all(|id| verify_symbol(base, id).is_ok())
    }

    /// Full fail-closed integrity check matching `fast_startup.rs::verified`.
    pub fn verify_image(base: usize, build_id: &str, image_size: usize) -> bool {
        if !build_is_retail(build_id)
            || base == 0
            || image_size == 0
            || base.checked_add(image_size).is_none()
        {
            return false;
        }
        ns3_95::faster_startup::CHECKS.iter().all(|&(rva, bytes)| {
            rva.checked_add(bytes.len()).is_some_and(|end| end <= image_size)
                // SAFETY: `end <= image_size` verified above on mapped image `base`.
                && unsafe { matches_at(base, rva, bytes) }
        }) && Self::verify_poll_sites(base)
            && verify_symbol(base, SymbolId::FastStartupAccountUpdate).is_ok()
            && verify_symbol(base, SymbolId::FastStartupDeviceReady).is_ok()
            && verify_symbol(base, SymbolId::FastStartupSearch).is_ok()
            && verify_symbol(base, SymbolId::FastStartupFlightScenes).is_ok()
            && verify_symbol(base, SymbolId::FastStartupFlightCreate).is_ok()
            && verify_symbol(base, SymbolId::FastStartupShaderRead).is_ok()
    }

    /// Installs Faster Startup hooks for the first load only.
    ///
    /// Hard-disables 100% of hooks when `bench_ipc_active == true` (zero mutations).
    /// Defers `SymbolId::FastStartupHandOver` (`0x04E3_10F0`) cleanly so it composes
    /// with `apps/larp/src/hooks.rs::global_cbuf_upload` via [`Self::should_skip_hand_over`].
    pub fn install(
        base: usize,
        build_id: &str,
        image_size: usize,
        bench_ipc_active: bool,
    ) -> Result<bool, String> {
        let env_val = std::env::var("LARP_FAST_STARTUP").ok();
        if !Self::should_enable(bench_ipc_active, env_val.as_deref()) {
            Self::finish();
            tracing::info!(
                bench_ipc_active,
                "tequila_retail: fast_startup=disabled"
            );
            return Ok(false);
        }
        if !Self::verify_image(base, build_id, image_size) {
            Self::finish();
            tracing::warn!("tequila_retail: fast_startup=skipped_mismatch");
            return Ok(false);
        }

        // Compose cleanly with `hooks::global_cbuf_upload` on `0x04E3_10F0`.
        FS_HAND_OVER_DEFERRED.store(true, Ordering::Release);
        FS_READY_ORIG.store(
            resolve_rva(base, ns3_95::faster_startup::DEVICE_READY_RVA),
            Ordering::Release,
        );

        let update_addr = verify_symbol(base, SymbolId::FastStartupAccountUpdate)?;
        let search_addr = verify_symbol(base, SymbolId::FastStartupSearch)?;
        let scenes_addr = verify_symbol(base, SymbolId::FastStartupFlightScenes)?;
        let create_addr = verify_symbol(base, SymbolId::FastStartupFlightCreate)?;
        let shader_addr = verify_symbol(base, SymbolId::FastStartupShaderRead)?;

        // SAFETY: full retail image + prologues verified above, before title threads start.
        unsafe {
            larp_loader::detour(
                update_addr,
                &ns3_95::faster_startup::ACCOUNT_UPDATE_ENTRY,
                &[],
                fs_account_update as *const () as usize,
                &FS_UPDATE_ORIG,
            )
            .map_err(|e| format!("fast_startup account_update: {e}"))?;
            larp_loader::detour(
                search_addr,
                &ns3_95::faster_startup::SEARCH_ENTRY,
                &[],
                fs_search as *const () as usize,
                &FS_SEARCH_ORIG,
            )
            .map_err(|e| format!("fast_startup search: {e}"))?;
            larp_loader::detour(
                scenes_addr,
                &ns3_95::faster_startup::FLIGHT_SCENES_ENTRY,
                &[],
                fs_flight_scenes as *const () as usize,
                &FS_SCENES_ORIG,
            )
            .map_err(|e| format!("fast_startup flight_scenes: {e}"))?;
            larp_loader::detour(
                create_addr,
                &ns3_95::faster_startup::FLIGHT_CREATE_ENTRY,
                &[],
                fs_flight_create as *const () as usize,
                &FS_CREATE_ORIG,
            )
            .map_err(|e| format!("fast_startup flight_create: {e}"))?;
            larp_loader::detour(
                shader_addr,
                &ns3_95::faster_startup::SHADER_READ_ENTRY,
                &[],
                fs_shader_read as *const () as usize,
                &FS_SHADER_READ_ORIG,
            )
            .map_err(|e| format!("fast_startup shader_read: {e}"))?;
            // `.pdata`-safe call-site relays (replaces upstream naked entry detour).
            for (rva, orig, _) in ns3_95::faster_startup::IDLE_WAIT_CALLS {
                larp_loader::call_site(
                    resolve_rva(base, rva),
                    &orig,
                    fs_ready_idle_wait as *const () as usize,
                )
                .map_err(|e| format!("fast_startup idle_wait {rva:#x}: {e}"))?;
            }
            larp_loader::call_site(
                resolve_rva(base, ns3_95::faster_startup::LOST_CALL_RVA),
                &ns3_95::faster_startup::LOST_CALL_ORIG,
                fs_ready_lost as *const () as usize,
            )
            .map_err(|e| format!("fast_startup lost_call: {e}"))?;
        }

        FS_OPENING
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reset();
        FS_BASE.store(base, Ordering::Release);
        FS_PHASE.store(FS_ACCOUNT, Ordering::Release);
        tracing::info!("tequila_retail: fast_startup=applied (hand_over=deferred)");
        Ok(true)
    }

    /// Advances the first-load flight/wait state machine once per script update.
    pub fn tick(frame: u64, world_drawn: bool) {
        if !Self::is_active() {
            return;
        }
        let mut opening = FS_OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        if !Self::is_active() {
            return;
        }
        if !fs_loading() {
            if opening.seen_loading || world_drawn {
                let flight = opening.shortened.is_some();
                let waits = opening.waits.steps;
                Self::finish();
                tracing::info!(flight, waits, "tequila_retail: fast_startup=finished");
            }
            return;
        }
        if FS_PHASE.load(Ordering::Acquire) != FS_PASSED {
            return;
        }
        opening.seen_loading = true;
        let base = FS_BASE.load(Ordering::Acquire);
        if base == 0 {
            return;
        }
        if opening.shortened.is_none() && !opening.created.is_empty() {
            opening.shortened = shorten_opening_scene(base, &opening);
        }
        if let Some(id) = opening.shortened
            && opening.waits.steps < 2
            && !opening.waits.cancelled
        {
            if !matches!(
                fs_u32(resolve_rva(base, ns3_95::faster_startup::FLIGHT_CURRENT_RVA)),
                Some(current) if current == 0 || current == id
            ) {
                opening.waits.cancelled = true;
                return;
            }
            let busy = fs_read::<1>(resolve_rva(base, ns3_95::faster_startup::FLIGHT_BUSY_RVA))
                .is_some_and(|b| b[0] & 1 != 0);
            if opening.waits.advance(frame, busy) {
                let clock = resolve_rva(base, ns3_95::faster_startup::FLIGHT_CLOCK_RVA);
                // SAFETY: verified retail clock pair; advances current & previous together.
                unsafe {
                    for at in [clock, clock + 8] {
                        let cur = (at as *const u32).read_unaligned();
                        (at as *mut u32).write_unaligned(cur.wrapping_add(2100));
                    }
                }
            }
        }
    }

    /// Permanently disarms Faster Startup and frees any cached `shaders.rpf` snapshot.
    pub fn finish() {
        FS_PHASE.store(FS_OFF, Ordering::Release);
        if let Ok(mut cache) = FS_SHADER_CACHE.lock()
            && let Some(archive) = cache.archive.take()
        {
            tracing::info!(
                reads = archive.reads,
                "tequila_retail: fast_startup released shaders.rpf"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize as TestAtomic;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn bench_ipc_active_hard_disables_faster_startup_zero_patch() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        FasterStartup::finish();

        // Even with explicit env="1", `bench_ipc_active == true` MUST disable 100%.
        assert!(!FasterStartup::should_enable(true, Some("1")));
        assert!(!FasterStartup::should_enable(true, None));
        assert!(FasterStartup::should_enable(false, None));
        assert!(FasterStartup::should_enable(false, Some("1")));
        assert!(!FasterStartup::should_enable(false, Some("0")));

        // Verify zero bytes are mutated when `bench_ipc_active == true`.
        let mut fake = vec![0xCCu8; 0x600_0000.min(1024)];
        fake.fill(0xA5);
        let before = fake.clone();
        let res = FasterStartup::install(
            fake.as_mut_ptr() as usize,
            BuildId::RETAIL_1_0_2_1.blake3_hex,
            fake.len(),
            true,
        );
        assert_eq!(res, Ok(false));
        assert!(!FasterStartup::is_active());
        assert_eq!(fake, before);
        assert!(!FasterStartup::maybe_spin_poll(
            ns3_95::faster_startup::POLLS[0],
            1
        ));
    }

    #[test]
    fn build_mismatch_fails_closed_for_all_retail_helpers() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let wrong_build = "0".repeat(64);
        assert!(!apply_tree_crossfade_10m(0x1000, &wrong_build));
        assert_eq!(
            apply_crisp_sun_shadows(0x1000, &wrong_build, 24),
            CrispShadowOutcome::SkippedBuild
        );
        assert_eq!(
            AskedCallSiteHooks::install(0x1000, &wrong_build, |_| {}),
            Ok(false)
        );
        assert_eq!(
            FasterStartup::install(0x1000, &wrong_build, 0x1000, false),
            Ok(false)
        );
    }

    #[test]
    fn crisp_sun_shadows_skips_low_vram_and_preserves_stock_density() {
        assert_eq!(
            apply_crisp_sun_shadows(0x1000, BuildId::RETAIL_1_0_2_1.blake3_hex, 8),
            CrispShadowOutcome::SkippedVram
        );
        assert_eq!(
            apply_crisp_sun_shadows(0x1000, BuildId::RETAIL_1_0_2_1.blake3_hex, 6),
            CrispShadowOutcome::SkippedVram
        );

        let before = [51.6f32, 104.55, 146.8, 180.8];
        let splits = |lambda: f32| {
            let (near, far) = (0.05f32, before[3]);
            before.map(|s| s - lambda * (s - near * (far / near).powf((s - near) / (far - near))))
        };
        for stock in [0.6f32, 0.78, 0.85, 0.894, 0.95] {
            for quality in 0..4u32 {
                let gain = csm_gain_of(quality, 3072);
                let lambda = csm_lambda_for(stock, 0.78, true, gain);
                let worst = splits(lambda)
                    .into_iter()
                    .zip(splits(stock))
                    .map(|(ours, base)| ours / base / gain)
                    .fold(0.0f32, f32::max);
                assert!(worst <= 1.0001, "stock={stock} q={quality} lambda={lambda}");
                assert!(quality == ns3_95::csm_crisp::CSM_HIGH_QUALITY || lambda == stock);
            }
        }
        assert!(!csm_full_c0_when_larger(1.0));
        assert!(csm_full_c0_when_larger(1.5));
    }

    #[test]
    fn asked_relay_notifies_only_when_engine_allocated_memory_itself() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        static SEEN: TestAtomic = TestAtomic::new(0);
        SEEN.store(0, Ordering::Relaxed);

        extern "system" fn fake_create(texture: usize, from: usize) -> u64 {
            // SAFETY: local test stack arrays.
            unsafe {
                let given = if from == 0 {
                    0
                } else {
                    ((from + ns3_95::asked::FROM_GIVEN_OFF) as *const u64).read()
                };
                ((texture + ns3_95::asked::TEX_MEMORY_OFF) as *mut u64).write(given);
                ((texture + ns3_95::asked::TEX_OBJECT_OFF) as *mut u64).write(0xCAFE);
            }
            0xFF01
        }

        ASKED_ORIGINAL.store(fake_create as *const () as usize, Ordering::Release);
        *ASKED_CALLBACK
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(|obj| {
            SEEN.store(obj, Ordering::Relaxed);
        }));

        let tex = [0u64; 8];
        let tex_ptr = std::hint::black_box(&tex).as_ptr() as usize;
        assert_eq!(asked_made(tex_ptr, 0), 0xFF01);
        assert_eq!(SEEN.load(Ordering::Relaxed), 0xCAFE);

        SEEN.store(0, Ordering::Relaxed);
        let from = [0u64, 0, 0x7000, 0, 0, 0, 0];
        assert_eq!(asked_made(tex_ptr, from.as_ptr() as usize), 0xFF01);
        assert_eq!(SEEN.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn faster_startup_state_machine_polls_and_avx2_search() {
        assert!(confirm_account(1, 0, 0));
        assert!(!confirm_account(0, 0, 0));
        assert!(!confirm_account(1, 1, 0));
        assert!(!confirm_account(1, 0, 1));

        for place in ns3_95::faster_startup::POLLS {
            assert!(FasterStartup::is_loading_poll(place, 1));
            assert!(FasterStartup::is_loading_poll(place, 2));
            assert!(!FasterStartup::is_loading_poll(place, 33));
        }
        assert!(!FasterStartup::is_loading_poll(0x023C_A9F9, 1));

        for n in 0..40u32 {
            let all: Vec<[u32; 3]> = (0..n).map(|i| [i % 11, 11, 12]).collect();
            for name in 0..13u32 {
                assert_eq!(
                    last_named(&all, name),
                    all.iter().rposition(|e| name != 0 && e[0] == name)
                );
            }
        }

        let mut waits = Waits::default();
        assert!(!waits.advance(1, true));
        for f in 2..5 {
            assert!(!waits.advance(f, false));
        }
        assert!(waits.advance(5, false));
        assert!(!waits.advance(6, false));
    }

    #[test]
    fn faster_startup_hand_over_and_opening_guards() {
        assert!(missing_room(FS_ACCOUNT, 1, 0, 0));
        assert!(missing_room(FS_PASSED, 1, 0, 0));
        assert!(!missing_room(FS_OFF, 1, 0, 0));
        assert!(!missing_room(FS_PASSED, 0, 0, 0));
        assert!(!missing_room(FS_PASSED, 1, 1, 0));
        assert!(!missing_room(FS_PASSED, 1, 0, 1024));

        let mut opening = Opening {
            candidates: vec![42, 73],
            ..Default::default()
        };
        opening.created(999);
        assert!(!opening.matches(999, 8.0));
        assert!(!opening.matches(42, 8.0));
        opening.created(42);
        assert!(opening.matches(42, 8.0));
        assert!(!opening.matches(42, 0.5));
        assert!(!opening.matches(42, 60.0));
        assert!(!opening.matches(42, f32::NAN));
    }
}
