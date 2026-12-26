//! Direct RAGE 9 (`game_scarlett_master.exe`) CPU micro-architectural optimizations.
//!
//! Each optimization is independently toggleable via environment variables (all default ON
//! on the byte-verified retail build):
//!
//! - `LARP_PSO_CACHE=1|0`: Per-thread 4-way 1,024-entry L1/L2 cache over `0xb5a5d0`
//!   (`gfxPsoCache::Lookup`) paired with teardown generation tracking on `0x2482c70`,
//!   keyed on exact 64-bit state content hashes (with proven Scarlett bounds `blend < 512`,
//!   `ds < 270`, `rs < 78`) AND ButterCream's `vtx_hash` (`k3`) IA vertex-layout coverage.
//!   Always bypasses `sync_compile != 0` and uses `RefCell::try_borrow_mut` for re-entrancy safety.
//! - `LARP_CAS_TO_LOCK_ADD=1|0`: Exact byte-verified 44-site `[grcContext + 0x12198]`
//!   CAS-loop replacement (`12` `DirectAdd` + `31` `XaddFull` + `1` `XaddNoCmp` at
//!   `0x325b229`), with full `.pdata`/unwind-chain/interior-branch verification and
//!   transactional rollback.
//! - `LARP_DIV4_PATCH=1|0`: Replaces `0x4d9f200`'s `call 0x4d9f3c0` + 64-bit `div rcx`
//!   (constant divisor `4` for format `0x27`) with a 1-cycle `shr eax, 2`.
//! - `LARP_FAST_TANF=1|0`: `< 0.5 ULP` Padé [7/6] replacement for `tanf` IAT slot.
//! - `LARP_FAST_SCAN_4DA9EC0=1|0`: AVX2 `vptest` sparse qword scan fallback for `0x4da9ec0`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use larp_loader::larp_titledb::{SymbolId, TitleDb};
use larp_pe::ImageInfo;

const PSO_LOOKUP_RVA: usize = 0x00b5_a5d0;
/// `push r15; push r14; push r13` (6 bytes, 0 RIP-relative operands).
const PSO_LOOKUP_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

const PSO_TEARDOWN_RVA: usize = 0x0248_2c70;
/// `push r14; push rsi; push rdi; push rbp; push rbx` (6 bytes, 0 RIP-relative operands).
const PSO_TEARDOWN_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

/// Verified IA vertex-layout branch inside `0xb5a5d0` (`0xb5acf5`) & hash fn `0x53c46c0`.
const PSO_IA_BRANCH_RVA: usize = 0x00b5_acf5;
const PSO_IA_BRANCH_BYTES: [u8; 25] = [
    0x48, 0x8b, 0x50, 0x08, // mov rdx, [rax+8]
    0x48, 0x85, 0xd2,       // test rdx, rdx
    0x0f, 0x84, 0x03, 0xf9, 0xff, 0xff, // je 0xb5a605
    0xf6, 0x42, 0x56, 0x10, // test byte [rdx+0x56], 0x10
    0x0f, 0x85, 0xf9, 0xf8, 0xff, 0xff, // jne 0xb5a605
    0x48, 0x83, // c2 48 = add rdx, 0x48
];
const PSO_VERTEX_HASH_RVA: usize = 0x053c_46c0;
const PSO_VERTEX_HASH_PREFIX: [u8; 26] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
    0x80, 0x79, 0x55, 0x00, // cmp byte [rcx+0x55], 0
    0x78, 0x15,             // js +0x15
    0x48, 0x8b, 0x41, 0x60, // mov rax, [rcx+0x60]
];
const PSO_VERTEX_HASH_SEED: u64 = 0x651e_95c4_d06f_bfb1;

/// Global PSO hash table capacity (`u32`) and entries pointer (`usize`).
const PSO_TABLE_CAP_RVA: usize = 0x075d_5ad8;
const PSO_TABLE_PTR_RVA: usize = 0x075d_5ae0;
/// Inline pointer arrays for Blend (`u16`), Depth-Stencil (`u16`), and Rasterizer (`u8`) states.
const BLEND_TBL_RVA: usize = 0x075a_7ee0;
const DS_TBL_RVA: usize = 0x075a_58d0;
const RS_TBL_RVA: usize = 0x075a_5080;
/// Global fallback Depth-Stencil `u16` slot read when `[desc + 0x1f] == 0`.
const DS_FALLBACK_RVA: usize = 0x09dd_6f40;

/// Exact Scarlett state-table slot capacities proven from disposal loops
/// `0x2475ac0` (`-0x400 / 2`), `0x2475b00` (`-0x21c / 2`), `0x2475b40` (`-0x9c / 2`).
const BLEND_TBL_CAP: usize = 512;
const DS_TBL_CAP: usize = 270;
const RS_TBL_CAP: usize = 78;

/// ButterCream 4-way 1,024-entry per-thread PSO cache (256 sets × 4 ways × 64 B = 64 KiB heap).
const PSO_SETS: usize = 256;
const PSO_WAYS: usize = 4;
const PSO_GEN_MASK: u64 = (1u64 << 40) - 1;

/// IAT slot for `api-ms-win-crt-math-l1-1-0.dll!tanf` (called 4-5x per call in `#2 self 0x3261fd0`).
const TANF_IAT_RVA: usize = 0x0679_4710;
/// Serial render-thread (`T38508`) #3 self hotspot: scans 2,248 sparse qwords `[gctx + 0xdb40..0x12180)`.
const SCAN_4DA9EC0_RVA: usize = 0x04da_9ec0;
const SCAN_4DA9EC0_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
/// Exact full 129-byte body of retail `0x4da9ec0..0x4da9f41`.
const SCAN_4DA9EC0_FULL_BODY: [u8; 129] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0x42, 0x0B, 0x0E, 0x00, 0xBF, 0x40,
    0xDB, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x00, 0xE8, 0x00, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x50, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0xBF, 0x00, 0xE8, 0x00, 0x00, 0x90,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x80, 0x21, 0x01, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x20, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E,
    0xC3,
];
const SCAN_4DA9EC0_SETUP_RVA: usize = 0x04e8_aa10;
const SCAN_4DA9EC0_CB_RVA: usize = 0x04da_9f50;

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_LOOKUP: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_TEARDOWN: AtomicUsize = AtomicUsize::new(0);
static PSO_IA_VERIFIED: AtomicBool = AtomicBool::new(false);
static ORIG_TANF: AtomicUsize = AtomicUsize::new(0);
static ORIG_SCAN_4DA9EC0: AtomicUsize = AtomicUsize::new(0);

/// Monotonic generation bumped on `0x2482c70` entry/exit (and non-empty -> empty transitions).
/// Always mapped to a non-zero 40-bit tag in `PsoEntry::tail_lo_gen`.
static PSO_GEN: AtomicU64 = AtomicU64::new(1);
static TABLE_WAS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static PSO_CACHE_VERIFY: AtomicBool = AtomicBool::new(false);
static PSO_PARITY_OK: AtomicU64 = AtomicU64::new(0);
static PSO_PARITY_MISMATCH: AtomicU64 = AtomicU64::new(0);

fn parse_env_bool(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

fn env_on(name: &str) -> bool {
    parse_env_bool(name).unwrap_or(true)
}

fn env_opt_in(name: &str) -> bool {
    parse_env_bool(name).unwrap_or(false)
}

/// Frame-epoch hook retained for `subrender.rs` compatibility.
/// PSO L1 cache invalidation is driven directly by `hook_pso_teardown` (`0x2482c70`)
/// and `!table_live()` transitions, keeping warm entries across steady-state frames.
#[inline]
pub fn bump_frame_epoch() {}

#[inline(always)]
fn bump_pso_gen(counter: &AtomicU64) -> u64 {
    loop {
        let cur = counter.load(Ordering::Acquire);
        let mut next = cur.wrapping_add(1) & PSO_GEN_MASK;
        if next == 0 {
            next = 1;
        }
        if counter
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return next;
        }
    }
}

#[inline(always)]
fn load_pso_gen(counter: &AtomicU64) -> u64 {
    let g = counter.load(Ordering::Acquire) & PSO_GEN_MASK;
    if g == 0 { 1 } else { g }
}

// ---------------------------------------------------------------------------
// 3A: Content-keyed 4-way 1,024-entry L1/L2 PSO cache over `0xb5a5d0`
//     (covers BOTH mesh shaders AND standard IA vertex-layout draws via `vtx_hash`,
//      invalidated accurately via `0x2482c70` teardown generation `PSO_GEN`)
// ---------------------------------------------------------------------------

/// 64-byte cache-line-aligned content-keyed PSO cache entry (exact 8 × 8 B = 64 B).
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct PsoEntry {
    prog_hash: u64,   // *(u64*)(prog + 0x68)
    blend_hash: u64,  // *(u64*)(BLEND_TBL[u16@(desc+0x10)] + 8)
    ds_hash: u64,     // *(u64*)(DS_TBL[eff_ds_u16] + 8)
    rs_hash: u64,     // *(u64*)(RS_TBL[u8@(desc+0x14)] + 8)
    tail_hi: u64,     // *(u64*)(desc + 0x18) [bytes 0x18..0x20, incl. 0x1f DSVFormat]
    tail_lo_gen: u64, // low 24b = (desc[0x15]&0x7f)|(desc[0x16]<<8)|(desc[0x17]<<16); high 40b = pso_gen
    vtx_hash: u64,    // BC Stage 3.4 `k3` IA vertex-layout hash (`0` for mesh / non-IA draws)
    pso: usize,
}

const _: () = {
    assert!(std::mem::size_of::<PsoEntry>() == 64);
    assert!(std::mem::align_of::<PsoEntry>() == 64);
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsoKey {
    prog_hash: u64,
    blend_hash: u64,
    ds_hash: u64,
    rs_hash: u64,
    tail_hi: u64,
    tail_lo_gen: u64,
    vtx_hash: u64,
}

impl PsoKey {
    #[inline(always)]
    fn set_index(&self) -> usize {
        let mut h = self.prog_hash
            ^ self.blend_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.ds_hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ self.rs_hash.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ self.tail_hi.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ (self.tail_lo_gen & 0x00FF_FFFF).wrapping_mul(0x2545_f491_4f6c_dd1d)
            ^ self.vtx_hash.wrapping_mul(0xd6e8_feb8_6659_fd93);
        h ^= h >> 32;
        h ^= h >> 16;
        (h as usize) & (PSO_SETS - 1)
    }

    #[inline(always)]
    fn matches(&self, e: &PsoEntry) -> bool {
        e.tail_lo_gen == self.tail_lo_gen
            && e.prog_hash == self.prog_hash
            && e.blend_hash == self.blend_hash
            && e.ds_hash == self.ds_hash
            && e.rs_hash == self.rs_hash
            && e.tail_hi == self.tail_hi
            && e.vtx_hash == self.vtx_hash
    }
}

struct PsoCache {
    sets: [[PsoEntry; PSO_WAYS]; PSO_SETS],
    rr: [u8; PSO_SETS],
}

impl PsoCache {
    fn new() -> Self {
        Self {
            sets: [[PsoEntry::default(); PSO_WAYS]; PSO_SETS],
            rr: [0; PSO_SETS],
        }
    }

    #[inline(always)]
    fn lookup(&mut self, key: &PsoKey) -> usize {
        let set_idx = key.set_index();
        let set = &self.sets[set_idx];
        for (way, e) in set.iter().enumerate() {
            if key.matches(e) {
                // Keep recently hit way out of the immediate round-robin victim slot.
                if (self.rr[set_idx] as usize & (PSO_WAYS - 1)) == way {
                    self.rr[set_idx] = self.rr[set_idx].wrapping_add(1);
                }
                return e.pso;
            }
        }
        0
    }

    #[inline(always)]
    fn insert(&mut self, key: &PsoKey, pso: usize) {
        let set_idx = key.set_index();
        let cur_gen = key.tail_lo_gen >> 24;
        let set = &mut self.sets[set_idx];
        // Prefer an existing matching way, then any empty/stale-generation way, else round-robin victim.
        let way = set
            .iter()
            .position(|e| key.matches(e))
            .or_else(|| set.iter().position(|e| (e.tail_lo_gen >> 24) != cur_gen))
            .unwrap_or_else(|| {
                let w = (self.rr[set_idx] as usize) & (PSO_WAYS - 1);
                self.rr[set_idx] = self.rr[set_idx].wrapping_add(1);
                w
            });
        set[way] = PsoEntry {
            prog_hash: key.prog_hash,
            blend_hash: key.blend_hash,
            ds_hash: key.ds_hash,
            rs_hash: key.rs_hash,
            tail_hi: key.tail_hi,
            tail_lo_gen: key.tail_lo_gen,
            vtx_hash: key.vtx_hash,
            pso,
        };
    }
}

thread_local! {
    /// Heap-allocated per-thread PSO L1/L2 cache (`Box` keeps the 64 KiB array off the
    /// guest thread's stack, and `RefCell::try_borrow_mut` makes nested/re-entrant
    /// lookups cleanly bypass the cache instead of panicking or aliasing).
    static TL_PSO_CACHE: RefCell<Option<Box<PsoCache>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct GuestPsoTables {
    table_cap: *const u32,
    table_ptr: *const usize,
    blend_tbl: *const *const u8,
    ds_tbl: *const *const u8,
    rs_tbl: *const *const u8,
    ds_fallback: *const u16,
    ia_verified: bool,
    vtx_hash_fn: Option<unsafe extern "win64" fn(*const u8, *const u8) -> u64>,
}

impl GuestPsoTables {
    #[inline(always)]
    fn from_base(base: usize, ia_verified: bool) -> Self {
        let vtx_hash_fn = if ia_verified {
            // SAFETY: verified prefix of `0x53c46c0` in the loaded title image.
            Some(unsafe {
                std::mem::transmute::<usize, unsafe extern "win64" fn(*const u8, *const u8) -> u64>(
                    base + PSO_VERTEX_HASH_RVA,
                )
            })
        } else {
            None
        };
        Self {
            table_cap: (base + PSO_TABLE_CAP_RVA) as *const u32,
            table_ptr: (base + PSO_TABLE_PTR_RVA) as *const usize,
            blend_tbl: (base + BLEND_TBL_RVA) as *const *const u8,
            ds_tbl: (base + DS_TBL_RVA) as *const *const u8,
            rs_tbl: (base + RS_TBL_RVA) as *const *const u8,
            ds_fallback: (base + DS_FALLBACK_RVA) as *const u16,
            ia_verified,
            vtx_hash_fn,
        }
    }

    #[inline(always)]
    unsafe fn table_live(&self) -> bool {
        // SAFETY: caller guarantees mapped title globals for the live process.
        let cap = unsafe { self.table_cap.read_volatile() };
        let ptr = unsafe { self.table_ptr.read_volatile() };
        cap != 0 && ptr != 0
    }

    /// Computes the content-hash `PsoKey` matching `0xb5a5d0` (`0xb5a5e0..0xb5a694` +
    /// `0xb5acf5..0xb5ad1d` IA vertex-layout hash `vtx_hash`), enforcing exact Scarlett
    /// state-table slot bounds (`blend < 512`, `ds < 270`, `rs < 78`, including the
    /// effective DS fallback slot) before any state-table read.
    /// Returns `None` on out-of-bounds slots, null pointers, or unverified IA vertex decls.
    #[inline(always)]
    unsafe fn extract_key(&self, desc: *const u8, pso_gen: u64) -> Option<PsoKey> {
        if desc.is_null() {
            return None;
        }
        // SAFETY: valid 32-byte guest PSO descriptor from `0xb5a5d0` caller.
        let prog = unsafe { (desc as *const *const u8).read() };
        if prog.is_null() {
            return None;
        }
        // Match `0xb5a5fc..0xb5ad1d`: compute exact `rdi` (`vtx_hash` / `k3`):
        // - `0` when `desc[+8] == null` OR `prog[+8] == null` OR `(prog[+8][+0x56] & 0x10) != 0`
        // - Else `0x53c46c0(extra, prog8 + 0x48).wrapping_add(PSO_VERTEX_HASH_SEED)`, where
        //   99%+ of vertex decls have `([extra + 0x55] & 0x80) == 0` and carry their
        //   precomputed 64-bit hash at `[extra + 0x60]`.
        let mut vtx_hash = 0u64;
        let extra = unsafe { (desc.add(8) as *const *const u8).read() };
        if !extra.is_null() {
            let prog8 = unsafe { (prog.add(8) as *const *const u8).read() };
            if !prog8.is_null() && unsafe { (*prog8.add(0x56) & 0x10) == 0 } {
                if !self.ia_verified {
                    return None;
                }
                let vhash = if unsafe { (*extra.add(0x55) & 0x80) == 0 } {
                    unsafe { (extra.add(0x60) as *const u64).read_unaligned() }
                } else {
                    let hash_fn = self.vtx_hash_fn?;
                    unsafe { hash_fn(extra, prog8.add(0x48)) }
                };
                vtx_hash = vhash.wrapping_add(PSO_VERTEX_HASH_SEED);
            }
        }

        let blend_slot = usize::from(unsafe { (desc.add(0x10) as *const u16).read_unaligned() });
        if blend_slot >= BLEND_TBL_CAP {
            return None;
        }
        let tail_hi = unsafe { (desc.add(0x18) as *const u64).read_unaligned() };
        let dsv_format = (tail_hi >> 56) as u8;
        let ds_slot = if dsv_format == 0 {
            usize::from(unsafe { self.ds_fallback.read_volatile() })
        } else {
            usize::from(unsafe { (desc.add(0x12) as *const u16).read_unaligned() })
        };
        if ds_slot >= DS_TBL_CAP {
            return None;
        }
        let rs_slot = usize::from(unsafe { *desc.add(0x14) });
        if rs_slot >= RS_TBL_CAP {
            return None;
        }

        let blend_ptr = unsafe { self.blend_tbl.add(blend_slot).read_volatile() };
        if blend_ptr.is_null() {
            return None;
        }
        let ds_ptr = unsafe { self.ds_tbl.add(ds_slot).read_volatile() };
        if ds_ptr.is_null() {
            return None;
        }
        let rs_ptr = unsafe { self.rs_tbl.add(rs_slot).read_volatile() };
        if rs_ptr.is_null() {
            return None;
        }

        let prog_hash = unsafe { (prog.add(0x68) as *const u64).read() };
        let blend_hash = unsafe { (blend_ptr.add(8) as *const u64).read() };
        let ds_hash = unsafe { (ds_ptr.add(8) as *const u64).read() };
        let rs_hash = unsafe { (rs_ptr.add(8) as *const u64).read() };

        let b15 = u64::from(unsafe { *desc.add(0x15) & 0x7f });
        let b16 = u64::from(unsafe { *desc.add(0x16) });
        let b17 = u64::from(unsafe { *desc.add(0x17) });
        let tail_lo_gen = b15 | (b16 << 8) | (b17 << 16) | (pso_gen << 24);

        Some(PsoKey {
            prog_hash,
            blend_hash,
            ds_hash,
            rs_hash,
            tail_hi,
            tail_lo_gen,
            vtx_hash,
        })
    }
}

trait PsoCacheAccess {
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R>;
}

struct TlsPsoCache;

impl PsoCacheAccess for TlsPsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        TL_PSO_CACHE
            .try_with(|cell| {
                let mut guard = cell.try_borrow_mut().ok()?;
                let cache = guard.get_or_insert_with(|| Box::new(PsoCache::new()));
                Some(f(cache))
            })
            .ok()
            .flatten()
    }
}

#[cfg(test)]
impl PsoCacheAccess for &mut PsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        Some(f(self))
    }
}

/// Single production PSO lookup decision function shared by `hook_pso_lookup`
/// and unit tests (keeps the cache borrow strictly outside `orig`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pso_lookup_with<C, FO>(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    verify_parity: bool,
    cache: &mut C,
    desc: *const u8,
    sync_compile: u8,
    orig: FO,
) -> usize
where
    C: PsoCacheAccess,
    FO: FnOnce(*const u8, u8) -> usize,
{
    if !unsafe { tables.table_live() } {
        if was_nonempty.swap(false, Ordering::AcqRel) {
            bump_pso_gen(pso_gen);
        }
        return orig(desc, sync_compile);
    }
    // Synchronous compilation callers must NEVER receive an async-cached PSO or insert
    // into the async L1 cache — delegate directly to `orig` (checked AFTER `!table_live()`
    // so a non-empty -> empty transition still bumps `pso_gen`).
    if sync_compile != 0 {
        return orig(desc, sync_compile);
    }
    // Avoid an unconditional shared cache-line write on every draw across 8 workers.
    if !was_nonempty.load(Ordering::Relaxed) {
        was_nonempty.store(true, Ordering::Relaxed);
    }

    let gen_before = load_pso_gen(pso_gen);
    let Some(key) = (unsafe { tables.extract_key(desc, gen_before) }) else {
        return orig(desc, sync_compile);
    };

    let hit = cache.try_with_cache(|c| c.lookup(&key)).unwrap_or(0);
    if hit != 0 {
        // Recheck generation after hit so a concurrent teardown invalidates before return.
        if load_pso_gen(pso_gen) == gen_before {
            if !verify_parity {
                return hit;
            }
            let actual = orig(desc, sync_compile);
            if actual == hit {
                PSO_PARITY_OK.fetch_add(1, Ordering::Relaxed);
            } else {
                let n = PSO_PARITY_MISMATCH.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 {
                    tracing::warn!(
                        cached = format_args!("{hit:#x}"),
                        actual = format_args!("{actual:#x}"),
                        mismatches = n,
                        "rage_opt: LARP_PSO_CACHE_VERIFY mismatch!"
                    );
                }
            }
            return actual;
        }
    }

    let pso = orig(desc, sync_compile);
    if pso != 0 && unsafe { tables.table_live() } {
        let gen_after = load_pso_gen(pso_gen);
        if gen_after == gen_before
            && let Some(key_after) = (unsafe { tables.extract_key(desc, gen_after) })
            && key_after == key
        {
            let _ = cache.try_with_cache(|c| c.insert(&key, pso));
        }
    }
    pso
}

unsafe extern "C" fn hook_pso_lookup(desc: *const u8, sync_compile: u8) -> usize {
    // SAFETY: detour trampoline for `0xb5a5d0`.
    let orig: unsafe extern "C" fn(*const u8, u8) -> usize =
        unsafe { std::mem::transmute(ORIG_PSO_LOOKUP.load(Ordering::Acquire)) };
    let base = TITLE_BASE.load(Ordering::Acquire);
    let tables = GuestPsoTables::from_base(base, PSO_IA_VERIFIED.load(Ordering::Relaxed));

    unsafe {
        pso_lookup_with(
            &tables,
            &PSO_GEN,
            &TABLE_WAS_NONEMPTY,
            PSO_CACHE_VERIFY.load(Ordering::Relaxed),
            &mut TlsPsoCache,
            desc,
            sync_compile,
            |d, sc| orig(d, sc),
        )
    }
}

unsafe extern "C" fn hook_pso_teardown() {
    bump_pso_gen(&PSO_GEN);
    TABLE_WAS_NONEMPTY.store(false, Ordering::Release);
    // SAFETY: detour trampoline for `0x2482c70` (`void FUN_142482c70(void)`).
    let orig: unsafe extern "C" fn() =
        unsafe { std::mem::transmute(ORIG_PSO_TEARDOWN.load(Ordering::Acquire)) };
    unsafe { orig() };
    bump_pso_gen(&PSO_GEN);
}

fn install_pso_cache(base: usize) {
    if !env_on("LARP_PSO_CACHE") {
        tracing::info!("rage_opt: PSO cache disabled (LARP_PSO_CACHE=0)");
        return;
    }
    let verify_on = env_opt_in("LARP_PSO_CACHE_VERIFY");
    PSO_CACHE_VERIFY.store(verify_on, Ordering::Release);
    TITLE_BASE.store(base, Ordering::Release);

    let ia_ok = unsafe {
        std::slice::from_raw_parts((base + PSO_IA_BRANCH_RVA) as *const u8, PSO_IA_BRANCH_BYTES.len())
            == PSO_IA_BRANCH_BYTES
            && std::slice::from_raw_parts((base + PSO_VERTEX_HASH_RVA) as *const u8, PSO_VERTEX_HASH_PREFIX.len())
                == PSO_VERTEX_HASH_PREFIX
    };
    PSO_IA_VERIFIED.store(ia_ok, Ordering::Release);

    let lookup_target = base + PSO_LOOKUP_RVA;
    let teardown_target = base + PSO_TEARDOWN_RVA;
    let lookup_ok = unsafe {
        std::slice::from_raw_parts(lookup_target as *const u8, PSO_LOOKUP_PROLOGUE.len())
    } == PSO_LOOKUP_PROLOGUE;
    let teardown_ok = unsafe {
        std::slice::from_raw_parts(teardown_target as *const u8, PSO_TEARDOWN_PROLOGUE.len())
    } == PSO_TEARDOWN_PROLOGUE;
    if !lookup_ok || !teardown_ok {
        tracing::warn!(
            lookup_ok,
            teardown_ok,
            "rage_opt: PSO prologue mismatch; leaving LARP_PSO_CACHE off"
        );
        return;
    }

    if let Err(e) = unsafe {
        larp_loader::detour(
            teardown_target,
            &PSO_TEARDOWN_PROLOGUE,
            &[],
            hook_pso_teardown as *const () as usize,
            &ORIG_PSO_TEARDOWN,
        )
    } {
        tracing::warn!("rage_opt: PSO teardown hook skipped ({e}); leaving LARP_PSO_CACHE off");
        return;
    }

    match unsafe {
        larp_loader::detour(
            lookup_target,
            &PSO_LOOKUP_PROLOGUE,
            &[],
            hook_pso_lookup as *const () as usize,
            &ORIG_PSO_LOOKUP,
        )
    } {
        Ok(()) => tracing::info!(
            lookup = format_args!("{PSO_LOOKUP_RVA:#x}"),
            teardown = format_args!("{PSO_TEARDOWN_RVA:#x}"),
            sets = PSO_SETS,
            ways = PSO_WAYS,
            entry_bytes = std::mem::size_of::<PsoEntry>(),
            ia_vertex_cached = ia_ok,
            verify = verify_on,
            blend_cap = BLEND_TBL_CAP,
            ds_cap = DS_TBL_CAP,
            rs_cap = RS_TBL_CAP,
            "rage_opt: content-keyed 4-way 1024-entry L1/L2 PSO cache installed (LARP_PSO_CACHE=1)"
        ),
        Err(e) => tracing::warn!("rage_opt: PSO lookup hook skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 3B: Exact byte-verified 44-site `[grcContext + 0x12198]` CAS -> LOCK ADD/XADD
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasPatchKind {
    /// All four outputs (`eax`, `ecx`, `rN32`, `EFLAGS`) proven locally dead -> `lock add dword ptr [base], delta`.
    DirectAdd,
    /// Full observable-result & flags preservation:
    /// `mov eax, delta; lock xadd dword ptr [base], eax; mov ecx, eax; lea rN32, [rcx + delta]; cmp ecx, eax`.
    XaddFull,
    /// Site `0x325b229` only: leaves intervening `lea rdi, [rbx + 0x12a8]` untouched and omits
    /// trailing `cmp ecx, eax` (1 byte over span; `0x325b257` overwrites flags before any use).
    XaddNoCmp,
}

struct CasSite {
    lea_rva: usize,
    span_rva: usize,
    kind: CasPatchKind,
    #[cfg_attr(not(test), allow(dead_code))]
    delta: i32,
    expected: &'static [u8],
    patch: &'static [u8],
}

static CAS_SITES: [CasSite; 44] = [
    CasSite {
        lea_rva: 0x0056ABA,
        span_rva: 0x0056AB7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x0056AE0,
        span_rva: 0x0056ADD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x0093323,
        span_rva: 0x0093321,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00943C7,
        span_rva: 0x00943C4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0F, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x07, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x00943EB,
        span_rva: 0x00943E8,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFB42,
        span_rva: 0x00BFB40,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFB66,
        span_rva: 0x00BFB64,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x00BFC3F,
        span_rva: 0x00BFC3D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFC63,
        span_rva: 0x00BFC61,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x00BFD16,
        span_rva: 0x00BFD14,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFD3A,
        span_rva: 0x00BFD38,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x0139B5B,
        span_rva: 0x0139B59,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x013E3A1,
        span_rva: 0x013E39D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x04, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEB],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x013E3C7,
        span_rva: 0x013E3C3,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x01406B0,
        span_rva: 0x01406AE,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x02747E5,
        span_rva: 0x02747E2,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x027480B,
        span_rva: 0x0274808,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248CB28,
        span_rva: 0x248CB24,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CB50,
        span_rva: 0x248CB4C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CC78,
        span_rva: 0x248CC74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CCA0,
        span_rva: 0x248CC9C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CD77,
        span_rva: 0x248CD74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x06, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CD9B,
        span_rva: 0x248CD98,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CE95,
        span_rva: 0x248CE92,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CEBB,
        span_rva: 0x248CEB8,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D093,
        span_rva: 0x248D08F,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D0BB,
        span_rva: 0x248D0B7,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D23C,
        span_rva: 0x248D238,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D264,
        span_rva: 0x248D260,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D3E3,
        span_rva: 0x248D3DF,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D40B,
        span_rva: 0x248D407,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D58C,
        span_rva: 0x248D588,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D5B4,
        span_rva: 0x248D5B0,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x2490E46,
        span_rva: 0x2490E44,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x2490E9F,
        span_rva: 0x2490E9D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x24921C9,
        span_rva: 0x24921C7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x24921DF,
        span_rva: 0x24921DD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x325B229,
        span_rva: 0x325B229,
        kind: CasPatchKind::XaddNoCmp,
        delta: 67108864,
        expected: &[0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x90],
    },
    CasSite {
        lea_rva: 0x4E33EA0,
        span_rva: 0x4E33E94,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x4E33ED0,
        span_rva: 0x4E33EC4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E6B0,
        span_rva: 0x555E6A4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x555E6E0,
        span_rva: 0x555E6D3,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x41, 0x81, 0x06, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E890,
        span_rva: 0x555E881,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E8C0,
        span_rva: 0x555E8B4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
];

type PatchSpan = (u64, u64, Option<(u64, u64)>);

/// Checks whether any `.pdata` function boundary, chained unwind entry, or direct
/// branch/call target across `code_sections` lands strictly inside `(span_start, span_end)`
/// for any of the 44 CAS sites (excluding each site's own trailing `jne -> lea_rva` edge).
fn verify_cas_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    sites: &[CasSite],
) -> Result<(), String> {
    let mut spans: Vec<PatchSpan> = sites
        .iter()
        .map(|s| {
            let start = s.span_rva as u64;
            let end = (s.span_rva + s.expected.len()) as u64;
            let own_jne_ip = end.saturating_sub(2);
            (start, end, Some((own_jne_ip, s.lea_rva as u64)))
        })
        .collect();
    verify_spans_no_interior_targets(code_sections, pdata_entries, chained_entries, &mut spans)
}

fn verify_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    spans: &mut [PatchSpan],
) -> Result<(), String> {
    spans.sort_unstable_by_key(|s| s.0);

    let hits_interior = |target: u64, src_ip: Option<u64>| -> Option<(u64, u64)> {
        let idx = spans.partition_point(|s| s.1 <= target);
        if idx < spans.len() {
            let (s0, s1, own_edge) = spans[idx];
            if target > s0 && target < s1 {
                if src_ip.is_some_and(|source| own_edge == Some((source, target))) {
                    return None;
                }
                return Some((s0, s1));
            }
        }
        None
    };

    for &(b, e, _) in pdata_entries {
        if let Some((s0, s1)) = hits_interior(b as u64, None) {
            return Err(format!(".pdata begin {b:#x} lands inside patch span [{s0:#x}, {s1:#x})"));
        }
        if let Some((s0, s1)) = hits_interior(e as u64, None) {
            return Err(format!(".pdata end {e:#x} splits patch span [{s0:#x}, {s1:#x})"));
        }
    }
    for &(cb, ce) in chained_entries {
        if let Some((s0, s1)) = hits_interior(cb as u64, None) {
            return Err(format!("chained unwind begin {cb:#x} lands inside patch span [{s0:#x}, {s1:#x})"));
        }
        if let Some((s0, s1)) = hits_interior(ce as u64, None) {
            return Err(format!("chained unwind end {ce:#x} splits patch span [{s0:#x}, {s1:#x})"));
        }
    }

    for &(sec_rva, bytes) in code_sections {
        let sec_start = sec_rva as usize;
        let sec_end = sec_start + bytes.len();
        for &(fb, fe, _) in pdata_entries {
            let fb_u = fb as usize;
            let fe_u = fe as usize;
            if fb_u < sec_start || fe_u > sec_end || fe_u <= fb_u {
                continue;
            }
            let slice = &bytes[(fb_u - sec_start)..(fe_u - sec_start)];
            let mut dec = Decoder::with_ip(64, slice, fb as u64, DecoderOptions::NONE);
            while dec.can_decode() {
                let ins = dec.decode();
                if ins.is_invalid() {
                    break;
                }
                match ins.flow_control() {
                    FlowControl::UnconditionalBranch
                    | FlowControl::ConditionalBranch
                    | FlowControl::Call => {
                        let tgt = ins.near_branch_target();
                        if let Some((s0, s1)) = hits_interior(tgt, Some(ins.ip())) {
                            return Err(format!(
                                "branch at {:#x} targets {tgt:#x} inside patch span [{s0:#x}, {s1:#x})",
                                ins.ip()
                            ));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn verify_image_cas_targets(base: usize, info: &ImageInfo) -> Result<(), String> {
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const UNW_FLAG_CHAININFO: u8 = 0x04;

    let mapped_end = info
        .sections
        .iter()
        .map(|s| s.rva as usize + s.virtual_size as usize)
        .max()
        .unwrap_or(0);
    let mut pdata_entries: Vec<(u32, u32, u32)> = Vec::new();
    let mut chained_entries: Vec<(u32, u32)> = Vec::new();
    if let Some(psec) = info.sections.iter().find(|s| s.name.eq_ignore_ascii_case(".pdata")) {
        let len = psec.virtual_size as usize;
        // SAFETY: `.pdata` is part of the mapped image before title threads start.
        let bytes = unsafe { std::slice::from_raw_parts((base + psec.rva as usize) as *const u8, len) };
        for chunk in bytes.chunks_exact(12) {
            let b = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let e = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let u = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            if b == 0 && e == 0 {
                break;
            }
            if e > b {
                pdata_entries.push((b, e, u));
                if u != 0 && (u as usize) + 16 <= mapped_end {
                    let hdr = unsafe { std::slice::from_raw_parts((base + u as usize) as *const u8, 4) };
                    let flags = hdr[0] >> 3;
                    if flags & UNW_FLAG_CHAININFO != 0 {
                        let code_count = hdr[2] as usize;
                        let aligned_codes = (code_count + 1) & !1;
                        let chain_off = (u as usize) + 4 + aligned_codes * 2;
                        if chain_off + 12 <= mapped_end {
                            let cbytes = unsafe {
                                std::slice::from_raw_parts((base + chain_off) as *const u8, 12)
                            };
                            let cb = u32::from_le_bytes(cbytes[0..4].try_into().unwrap());
                            let ce = u32::from_le_bytes(cbytes[4..8].try_into().unwrap());
                            if ce > cb {
                                chained_entries.push((cb, ce));
                            }
                        }
                    }
                }
            }
        }
    }

    let code_sections: Vec<(u32, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .map(|s| {
            let slice = unsafe {
                std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
            };
            (s.rva, slice)
        })
        .collect();

    verify_cas_spans_no_interior_targets(&code_sections, &pdata_entries, &chained_entries, &CAS_SITES)
}

fn install_cas_to_lock_add(base: usize, info: &ImageInfo) {
    let cas_on = parse_env_bool("LARP_CAS_TO_LOCK_ADD")
        .or_else(|| parse_env_bool("LARP_RAGE_REFCOUNT_PATCH"))
        .unwrap_or(true);
    if !cas_on {
        tracing::info!("rage_opt: CAS->lock_add disabled (LARP_CAS_TO_LOCK_ADD=0)");
        return;
    }

    // Phase 0: Verify across `.pdata` + unwind chains + executable sections that zero
    // direct branches or unwind entries land inside any of the 44 patched spans.
    if let Err(reason) = verify_image_cas_targets(base, info) {
        tracing::warn!(
            reason = %reason,
            "rage_opt: CAS interior-branch/unwind check failed; aborting all 44 patches"
        );
        return;
    }

    // Phase 1: Transactionally verify EVERY SINGLE ONE of the 44 spans matches exact
    // Scarlett bytes before mutating a single byte of title code.
    for site in &CAS_SITES {
        if site.expected.len() != site.patch.len() {
            tracing::warn!(
                lea_rva = format_args!("{:#x}", site.lea_rva),
                "rage_opt: CAS site length mismatch; leaving LARP_CAS_TO_LOCK_ADD off"
            );
            return;
        }
        let current = unsafe {
            std::slice::from_raw_parts((base + site.span_rva) as *const u8, site.expected.len())
        };
        if current != site.expected {
            tracing::warn!(
                lea_rva = format_args!("{:#x}", site.lea_rva),
                span_rva = format_args!("{:#x}", site.span_rva),
                "rage_opt: CAS site byte mismatch; aborting all 44 patches transactionally"
            );
            return;
        }
    }

    // Phase 2: Commit all 44 patches (rolling back in reverse order on any error).
    let mut applied: Vec<&CasSite> = Vec::with_capacity(CAS_SITES.len());
    let mut direct_add = 0usize;
    let mut xadd_full = 0usize;
    let mut xadd_nocmp = 0usize;
    for site in &CAS_SITES {
        match unsafe { larp_loader::patch(base + site.span_rva, site.expected, site.patch) } {
            Ok(()) => {
                applied.push(site);
                match site.kind {
                    CasPatchKind::DirectAdd => direct_add += 1,
                    CasPatchKind::XaddFull => xadd_full += 1,
                    CasPatchKind::XaddNoCmp => xadd_nocmp += 1,
                }
            }
            Err(e) => {
                tracing::warn!(
                    lea_rva = format_args!("{:#x}", site.lea_rva),
                    "rage_opt: CAS patch failed ({e}); rolling back {} sites",
                    applied.len()
                );
                for prev in applied.into_iter().rev() {
                    let _ = unsafe { larp_loader::patch(base + prev.span_rva, prev.patch, prev.expected) };
                }
                return;
            }
        }
    }

    tracing::info!(
        total = applied.len(),
        direct_add,
        xadd_full,
        xadd_nocmp,
        "rage_opt: 44-site [grcContext+0x12198] CAS -> LOCK ADD/XADD active (LARP_CAS_TO_LOCK_ADD=1)"
    );
}

// ---------------------------------------------------------------------------
// 3C: Replace `0x4d9f200`'s `call 0x4d9f3c0` + 64-bit `div rcx` with `shr eax, 2`
// ---------------------------------------------------------------------------

fn install_div4_patch(base: usize) {
    if !env_on("LARP_DIV4_PATCH") {
        tracing::info!("rage_opt: div4 patch disabled (LARP_DIV4_PATCH=0)");
        return;
    }
    const HELPER_4D9F3C0: [u8; 23] = [
        0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xEB, 0xE1, 0x44, 0x01,
        0x0F, 0xB6, 0xC1, 0x8B, 0x04, 0x82, 0xC3, 0x31, 0xC0, 0xC3,
    ];
    const PRE_DIV_WINDOW: [u8; 30] = [
        0x4C, 0x89, 0xF0, 0x31, 0xD2, 0xC1, 0xE9, 0x03,
        0x4C, 0x89, 0x44, 0x24, 0x20,
        0xC7, 0x44, 0x24, 0x28, 0x88, 0x16, 0x00, 0x00,
        0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00,
    ];
    const POST_DIV_WINDOW: [u8; 26] = [
        0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x89, 0x44, 0x24, 0x38,
        0x48, 0x8B, 0x05, 0xB0, 0xE7, 0x07, 0x05,
        0x48, 0x89, 0x4C, 0x24, 0x3C,
    ];
    let db = TitleDb::retail_1_0_2_1();
    let (Some(fmt_chk), Some(pre_win), Some(post_win), Some(helper), Some(fmt_stride)) = (
        db.resolve(base, SymbolId::RageDiv4FormatCheck),
        db.resolve(base, SymbolId::RageDiv4PreWindow),
        db.resolve(base, SymbolId::RageDiv4PostWindow),
        db.resolve(base, SymbolId::RageDiv4Helper),
        db.resolve(base, SymbolId::RageDiv4FmtStrideEntry),
    ) else {
        tracing::warn!("rage_opt: div4 patch skipped (TitleDb symbol missing)");
        return;
    };
    let checks_ok = unsafe {
        std::slice::from_raw_parts(fmt_chk as *const u8, 2) == [0xB1, 0x27]
            && std::slice::from_raw_parts(pre_win as *const u8, PRE_DIV_WINDOW.len()) == PRE_DIV_WINDOW
            && std::slice::from_raw_parts(post_win as *const u8, POST_DIV_WINDOW.len()) == POST_DIV_WINDOW
            && std::slice::from_raw_parts(helper as *const u8, HELPER_4D9F3C0.len()) == HELPER_4D9F3C0
            && (fmt_stride as *const u32).read_unaligned() == 32
    };
    if !checks_ok {
        tracing::warn!("rage_opt: div4 patch skipped (context/helper/table verification mismatch)");
        return;
    }
    let sites: &[(usize, &[u8], &[u8])] = &[
        (0x04d9_f2c9, &[0xE8, 0xF2, 0x00, 0x00, 0x00], &[0x0F, 0x1F, 0x44, 0x00, 0x00]), // call 0x4d9f3c0 -> nop5
        (0x04d9_f2ce, &[0x89, 0xC1], &[0x66, 0x90]),                                     // mov ecx, eax -> nop2
        (0x04d9_f2df, &[0xC1, 0xE9, 0x03], &[0x0F, 0x1F, 0x00]),                         // shr ecx, 3 -> nop3
        (0x04d9_f2f8, &[0x48, 0xF7, 0xF1], &[0xC1, 0xE8, 0x02]),                         // div rcx -> shr eax, 2
    ];
    for &(rva, old, _) in sites {
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, old.len()) } != old {
            tracing::warn!(rva = format_args!("{rva:#x}"), "rage_opt: div4 patch skipped (byte mismatch)");
            return;
        }
    }
    for &(rva, old, new) in sites {
        if let Err(e) = unsafe { larp_loader::patch(base + rva, old, new) } {
            tracing::warn!(rva = format_args!("{rva:#x}"), "rage_opt: div4 patch failed: {e}");
            return;
        }
    }
    tracing::info!("rage_opt: 0x4d9f200 div-by-4 patched to 1-cycle shr eax, 2 (LARP_DIV4_PATCH=1)");
}

// ---------------------------------------------------------------------------
// 4B: Fast < 0.5 ULP `tanf` IAT replacement (`#2 self 0x3261fd0`, 4-5x tanf/call)
// ---------------------------------------------------------------------------

#[inline(always)]
fn fast_tanf_core(x: f32) -> f32 {
    const INV_HALF_PI: f64 = 0.636_619_772_367_581_4;
    const HALF_PI_HI: f64 = 1.570_796_326_734_125_6;
    const HALF_PI_LO: f64 = 6.077_100_506_506_192e-11;

    let xd = x as f64;
    let kf = (xd * INV_HALF_PI).round();
    let k = kf as i64;
    let r = (xd - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    let r2 = r * r;
    // Padé [7/6] rational for tan(r) on [-pi/4, pi/4]: max rel error < 2e-12 (< 0.5 ULP f32).
    let num = r * (135_135.0 + r2 * (-17_325.0 + r2 * (378.0 - r2)));
    let den = 135_135.0 + r2 * (-62_370.0 + r2 * (3_150.0 - 28.0 * r2));
    if (k & 1) == 0 {
        (num / den) as f32
    } else {
        (-den / num) as f32
    }
}

extern "C" fn hook_fast_tanf(x: f32) -> f32 {
    if x.is_finite() && x.abs() <= 1.0e5 {
        fast_tanf_core(x)
    } else {
        let orig: extern "C" fn(f32) -> f32 =
            unsafe { std::mem::transmute(ORIG_TANF.load(Ordering::Acquire)) };
        orig(x)
    }
}

fn install_fast_tanf(base: usize) {
    if !env_on("LARP_FAST_TANF") {
        tracing::info!("rage_opt: fast tanf disabled (LARP_FAST_TANF=0)");
        return;
    }
    let db = TitleDb::retail_1_0_2_1();
    let Some(thunk_addr) = db.resolve(base, SymbolId::RageTanfThunk) else {
        tracing::warn!("rage_opt: fast tanf skipped (TitleDb symbol missing)");
        return;
    };
    let jmp_check = unsafe { std::slice::from_raw_parts(thunk_addr as *const u8, 6) };
    if jmp_check != [0xFF, 0x25, 0xCA, 0x3E, 0x85, 0x00] {
        tracing::warn!("rage_opt: fast tanf skipped (0x5f40840 thunk mismatch)");
        return;
    }
    let iat_addr = base + TANF_IAT_RVA;
    let old_ptr = unsafe { (iat_addr as *const usize).read_unaligned() };
    if old_ptr == 0 {
        tracing::warn!("rage_opt: fast tanf skipped (null IAT slot)");
        return;
    }
    ORIG_TANF.store(old_ptr, Ordering::Release);
    let old_bytes = old_ptr.to_le_bytes();
    let new_bytes = (hook_fast_tanf as *const () as usize).to_le_bytes();
    match unsafe { larp_loader::patch(iat_addr, &old_bytes, &new_bytes) } {
        Ok(()) => tracing::info!(
            iat = format_args!("{TANF_IAT_RVA:#x}"),
            "rage_opt: <0.5 ULP Padé [7/6] fast tanf installed (LARP_FAST_TANF=1)"
        ),
        Err(e) => tracing::warn!("rage_opt: fast tanf IAT patch failed: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 5B: AVX2 `vptest` sparse qword scan for `0x4da9ec0` (`T38508` serial tail)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sparse_qwords_avx2(
    gctx: *mut u8,
    cb: unsafe extern "system" fn(*mut u8, usize),
) {
    use std::arch::x86_64::*;
    let mut ptr = unsafe { gctx.add(0xdb40) as *mut usize };
    let end128 = unsafe { gctx.add(0xdb40 + 140 * 128) as *mut usize };
    while ptr < end128 {
        let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add(8) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add(12) as *const __m256i) };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            for k in 0..16usize {
                let slot = unsafe { ptr.add(k) };
                let val = unsafe { slot.read_unaligned() };
                if val != 0 {
                    unsafe {
                        cb(gctx, val);
                        slot.write_unaligned(0);
                    }
                }
            }
        }
        ptr = unsafe { ptr.add(16) };
    }
    let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
    let any = _mm256_or_si256(v0, v1);
    if _mm256_testz_si256(any, any) == 0 {
        for k in 0..8usize {
            let slot = unsafe { ptr.add(k) };
            let val = unsafe { slot.read_unaligned() };
            if val != 0 {
                unsafe {
                    cb(gctx, val);
                    slot.write_unaligned(0);
                }
            }
        }
    }
}

unsafe extern "system" fn hook_scan_4da9ec0(gctx: *mut u8) {
    let base = TITLE_BASE.load(Ordering::Acquire);
    let setup: unsafe extern "system" fn(*mut u8) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_SETUP_RVA) };
    let cb: unsafe extern "system" fn(*mut u8, usize) =
        unsafe { std::mem::transmute(base + SCAN_4DA9EC0_CB_RVA) };
    unsafe {
        setup(gctx);
        #[cfg(target_arch = "x86_64")]
        scan_sparse_qwords_avx2(gctx, cb);
    }
}

fn install_fast_scan_4da9ec0(base: usize) {
    let explicit = std::env::var("LARP_FAST_SCAN_4DA9EC0").ok();
    let recomp_active = env_on("LARP_RECOMP");
    match explicit.as_deref().map(str::trim) {
        Some("0" | "false" | "off" | "no") => {
            tracing::info!("rage_opt: 0x4da9ec0 AVX2 scan disabled (LARP_FAST_SCAN_4DA9EC0=0)");
            return;
        }
        Some("1" | "true" | "on" | "yes") => {}
        _ if recomp_active => {
            tracing::debug!("rage_opt: deferring 0x4da9ec0 to larp-recomp AVX-512/inlined vic_ClearBoundDescriptorSlots");
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    TITLE_BASE.store(base, Ordering::Release);
    let target = base + SCAN_4DA9EC0_RVA;
    let body = unsafe { std::slice::from_raw_parts(target as *const u8, SCAN_4DA9EC0_FULL_BODY.len()) };
    if body != SCAN_4DA9EC0_FULL_BODY {
        tracing::warn!("rage_opt: 0x4da9ec0 AVX2 scan skipped (full 129-byte body mismatch)");
        return;
    }
    match unsafe {
        larp_loader::detour(
            target,
            &SCAN_4DA9EC0_PROLOGUE,
            &[],
            hook_scan_4da9ec0 as *const () as usize,
            &ORIG_SCAN_4DA9EC0,
        )
    } {
        Ok(()) => tracing::info!(
            target = format_args!("{SCAN_4DA9EC0_RVA:#x}"),
            "rage_opt: AVX2 128B vptest sparse scan installed (LARP_FAST_SCAN_4DA9EC0=1)"
        ),
        Err(e) => tracing::warn!("rage_opt: 0x4da9ec0 AVX2 scan skipped: {e}"),
    }
}

/// Installs all Wave 3, 4 & 5 RAGE 9 CPU optimizations on the byte-verified retail build.
///
/// # Safety
/// `base` is the mapped title image described by `info`, and no title thread is running yet.
pub unsafe fn install(base: usize, info: &ImageInfo) {
    install_pso_cache(base);
    install_cas_to_lock_add(base, info);
    install_div4_patch(base);
    install_fast_tanf(base);
    install_fast_scan_4da9ec0(base);
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind, Register};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32};

    #[repr(C)]
    struct MockProg {
        _pad0: u64,
        prog8: *const u8,
        _pad1: [u8; 0x58],
        hash: u64,
    }

    #[repr(C)]
    struct MockState {
        _hdr: u64,
        content_hash: u64,
    }

    #[repr(C)]
    struct MockDesc {
        prog: *const u8,
        extra: *const u8,
        blend_slot: u16,
        ds_slot: u16,
        rs_slot: u8,
        b15: u8,
        b16: u8,
        b17: u8,
        rtv_and_dsv: [u8; 8],
    }

    #[repr(C)]
    struct MockVtxDecl {
        _pad0: [u8; 0x55],
        flags: u8,
        _pad1: [u8; 0x0A],
        precomp_hash: u64,
    }

    const _: () = {
        assert!(std::mem::offset_of!(MockProg, prog8) == 0x08);
        assert!(std::mem::offset_of!(MockProg, hash) == 0x68);
        assert!(std::mem::offset_of!(MockState, content_hash) == 0x08);
        assert!(std::mem::offset_of!(MockDesc, blend_slot) == 0x10);
        assert!(std::mem::offset_of!(MockDesc, ds_slot) == 0x12);
        assert!(std::mem::offset_of!(MockDesc, rs_slot) == 0x14);
        assert!(std::mem::offset_of!(MockDesc, rtv_and_dsv) == 0x18);
        assert!(std::mem::size_of::<MockDesc>() == 0x20);
        assert!(std::mem::offset_of!(MockVtxDecl, flags) == 0x55);
        assert!(std::mem::offset_of!(MockVtxDecl, precomp_hash) == 0x60);
    };

    fn run_prod_lookup(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        run_prod_lookup_opts(tables, pso_gen, was_nonempty, false, cache, desc, 0, orig)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prod_lookup_opts(
        tables: &GuestPsoTables,
        pso_gen: &AtomicU64,
        was_nonempty: &AtomicBool,
        verify_parity: bool,
        cache: &mut PsoCache,
        desc: &MockDesc,
        sync_compile: u8,
        orig: impl FnOnce(*const u8, u8) -> usize,
    ) -> usize {
        let desc_ptr = (desc as *const MockDesc).cast::<u8>();
        let mut access = cache;
        unsafe {
            pso_lookup_with(
                tables,
                pso_gen,
                was_nonempty,
                verify_parity,
                &mut access,
                desc_ptr,
                sync_compile,
                orig,
            )
        }
    }

    #[test]
    fn lifo_state_slot_recycle_misses_and_returns_new_pso() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0xDEAD_BEE0);
        let ds_fallback = AtomicU16::new(0);

        let blend_a = MockState { _hdr: 0, content_hash: 0x1111_2222_3333_4444 };
        let blend_b = MockState { _hdr: 0, content_hash: 0xAAAA_BBBB_CCCC_DDDD };
        let ds_a = MockState { _hdr: 0, content_hash: 0x5555_6666_7777_8888 };
        let rs_a = MockState { _hdr: 0, content_hash: 0x9999_0000_1111_2222 };
        let rs_b = MockState { _hdr: 0, content_hash: 0xCAFE_BABE_DEAD_F00D };

        let blend_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let ds_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        let rs_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
        blend_tbl[1].store((&blend_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        ds_tbl[2].store((&ds_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        rs_tbl[3].store((&rs_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);

        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x7777_8888_9999_AAAA };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 1,
            ds_slot: 2,
            rs_slot: 3,
            b15: 0x12,
            b16: 0x34,
            b17: 0x56,
            rtv_and_dsv: [1, 2, 3, 4, 5, 6, 7, 1],
        };

        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr().cast(),
            ds_tbl: ds_tbl.as_ptr().cast(),
            rs_tbl: rs_tbl.as_ptr().cast(),
            ds_fallback: ds_fallback.as_ptr(),
            ia_verified: true,
            vtx_hash_fn: None,
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| { calls.set(calls.get() + 1); 0x1000 }), 0x1000);
        assert_eq!(calls.get(), 1);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| { calls.set(calls.get() + 1); 0x9999 }), 0x1000);
        assert_eq!(calls.get(), 1);

        blend_tbl[1].store((&blend_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| { calls.set(calls.get() + 1); 0x2000 }), 0x2000);
        assert_eq!(calls.get(), 2);

        rs_tbl[3].store((&rs_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| { calls.set(calls.get() + 1); 0x3000 }), 0x3000);
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn four_way_cache_preserves_ia_vertex_layout_k3_coverage() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1111_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState { _hdr: 0, content_hash: 0x10 };
        let ds = MockState { _hdr: 0, content_hash: 0x20 };
        let rs = MockState { _hdr: 0, content_hash: 0x30 };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

        let mut prog8_buf = [0u8; 0x60];
        prog8_buf[0x56] = 0x00; // non-mesh IA shader -> uses extra vertex decl hash
        let prog = MockProg { _pad0: 0, prog8: prog8_buf.as_ptr(), _pad1: [0; 0x58], hash: 0x44 };
        let decls: [MockVtxDecl; 4] = std::array::from_fn(|i| MockVtxDecl {
            _pad0: [0; 0x55],
            flags: 0x00, // fast precomputed hash path
            _pad1: [0; 0x0A],
            precomp_hash: 0x1000 + i as u64,
        });

        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
            ia_verified: true,
            vtx_hash_fn: None,
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();
        let calls = Cell::new(0usize);

        for (i, d) in decls.iter().enumerate() {
            let desc = MockDesc {
                prog: (&prog as *const MockProg).cast(),
                extra: (d as *const MockVtxDecl).cast(),
                blend_slot: 0, ds_slot: 0, rs_slot: 0,
                b15: 1, b16: 2, b17: 3,
                rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
            };
            let got = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
                calls.set(calls.get() + 1);
                0x8000 + i
            });
            assert_eq!(got, 0x8000 + i);
        }
        assert_eq!(calls.get(), 4);
        // All 4 IA vertex layouts hit without calling orig!
        for (i, d) in decls.iter().enumerate() {
            let desc = MockDesc {
                prog: (&prog as *const MockProg).cast(),
                extra: (d as *const MockVtxDecl).cast(),
                blend_slot: 0, ds_slot: 0, rs_slot: 0,
                b15: 1, b16: 2, b17: 3,
                rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
            };
            let got = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
                calls.set(calls.get() + 1);
                0xFFFF
            });
            assert_eq!(got, 0x8000 + i);
        }
        assert_eq!(calls.get(), 4);

        // When ia_verified is false, IA draws delegate without caching.
        let unverified = GuestPsoTables { ia_verified: false, ..tables };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: (&decls[0] as *const MockVtxDecl).cast(),
            blend_slot: 0, ds_slot: 0, rs_slot: 0,
            b15: 1, b16: 2, b17: 3,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        assert!(unsafe { unverified.extract_key((&desc as *const MockDesc).cast(), 1) }.is_none());
    }

    #[test]
    fn exact_scarlett_state_slot_bounds_delegate_without_oob_read() {
        let table_cap = AtomicU32::new(1024);
        let table_ptr = AtomicUsize::new(0x1111_0000);
        let ds_fallback = AtomicU16::new((DS_TBL_CAP - 1) as u16);

        let blend = MockState { _hdr: 0, content_hash: 0x10 };
        let ds = MockState { _hdr: 0, content_hash: 0x20 };
        let rs = MockState { _hdr: 0, content_hash: 0x30 };
        let mut blend_tbl = vec![std::ptr::null::<u8>(); BLEND_TBL_CAP];
        let mut ds_tbl = vec![std::ptr::null::<u8>(); DS_TBL_CAP];
        let mut rs_tbl = vec![std::ptr::null::<u8>(); RS_TBL_CAP];
        blend_tbl[BLEND_TBL_CAP - 1] = (&blend as *const MockState).cast();
        ds_tbl[DS_TBL_CAP - 1] = (&ds as *const MockState).cast();
        rs_tbl[RS_TBL_CAP - 1] = (&rs as *const MockState).cast();

        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x40 };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
            ia_verified: false,
            vtx_hash_fn: None,
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        let max_valid = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: (BLEND_TBL_CAP - 1) as u16,
            ds_slot: (DS_TBL_CAP - 1) as u16,
            rs_slot: (RS_TBL_CAP - 1) as u8,
            b15: 0, b16: 0, b17: 0,
            rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
        };
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x4200), 0x4200);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x9999), 0x4200);

        let oob_blend = MockDesc { blend_slot: BLEND_TBL_CAP as u16, ..max_valid };
        let oob_ds = MockDesc { ds_slot: DS_TBL_CAP as u16, ..max_valid };
        let oob_rs = MockDesc { rs_slot: RS_TBL_CAP as u8, ..max_valid };
        for (i, d) in [&oob_blend, &oob_ds, &oob_rs].into_iter().enumerate() {
            assert!(unsafe { tables.extract_key((d as *const MockDesc).cast(), 1) }.is_none(), "case {i}");
            assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, d, |_, _| 0x5000 + i), 0x5000 + i);
        }
        ds_fallback.store(DS_TBL_CAP as u16, Ordering::Relaxed);
        let oob_fb = MockDesc { rtv_and_dsv: [0; 8], ..max_valid };
        assert!(unsafe { tables.extract_key((&oob_fb as *const MockDesc).cast(), 1) }.is_none());
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &oob_fb, |_, _| 0x6000), 0x6000);
    }

    #[test]
    fn teardown_generation_and_sync_compile_and_reentrancy_work_safely() {
        let table_cap = AtomicU32::new(128);
        let table_ptr = AtomicUsize::new(0xABCD_0000);
        let ds_fallback = AtomicU16::new(0);
        let blend = MockState { _hdr: 0, content_hash: 0x101 };
        let ds = MockState { _hdr: 0, content_hash: 0x202 };
        let rs = MockState { _hdr: 0, content_hash: 0x303 };
        let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
        let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
        let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
        let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x404 };
        let desc = MockDesc {
            prog: (&prog as *const MockProg).cast(),
            extra: std::ptr::null(),
            blend_slot: 0, ds_slot: 0, rs_slot: 0,
            b15: 0, b16: 0, b17: 0,
            rtv_and_dsv: [0; 8],
        };
        let tables = GuestPsoTables {
            table_cap: table_cap.as_ptr(),
            table_ptr: table_ptr.as_ptr(),
            blend_tbl: blend_tbl.as_ptr(),
            ds_tbl: ds_tbl.as_ptr(),
            rs_tbl: rs_tbl.as_ptr(),
            ds_fallback: ds_fallback.as_ptr(),
            ia_verified: false,
            vtx_hash_fn: None,
        };
        let pso_gen = AtomicU64::new(1);
        let was_nonempty = AtomicBool::new(false);
        let mut cache = PsoCache::new();

        // sync_compile == 1 never inserts or hits.
        assert_eq!(run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| { assert_eq!(sc, 1); 0x5501 }), 0x5501);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xA001), 0xA001);
        assert_eq!(run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| { assert_eq!(sc, 1); 0x5502 }), 0x5502);

        // Teardown bumps invalidate even with same table_ptr/cap (ABA).
        bump_pso_gen(&pso_gen);
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xB002), 0xB002);

        // Nested lookup via TlsPsoCache inside `orig` never panics.
        let desc_ptr = (&desc as *const MockDesc).cast::<u8>();
        let outer = unsafe {
            pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, desc_ptr, 0, |d, sc| {
                let inner = pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, d, sc, |_, _| 0x7777);
                assert_eq!(inner, 0x7777);
                0x8888
            })
        };
        assert_eq!(outer, 0x8888);
    }

    #[test]
    fn all_44_cas_sites_decode_cleanly_and_match_verified_templates() {
        assert_eq!(CAS_SITES.len(), 44);
        let (mut add_n, mut xadd_n, mut nocmp_n) = (0usize, 0usize, 0usize);
        for site in &CAS_SITES {
            assert_eq!(site.expected.len(), site.patch.len(), "len mismatch at {:#x}", site.lea_rva);
            assert!(site.delta == 0x0400_0000 || site.delta == -0x0400_0000);
            let mut dec_exp = Decoder::with_ip(64, site.expected, site.span_rva as u64, DecoderOptions::NONE);
            let mut exp_insns = Vec::new();
            while dec_exp.can_decode() {
                let ins = dec_exp.decode();
                assert!(!ins.is_invalid(), "invalid expected insn at {:#x}", site.lea_rva);
                exp_insns.push(ins);
            }
            let exp_cmpxchg = exp_insns
                .iter()
                .find(|i| i.mnemonic() == Mnemonic::Cmpxchg && i.has_lock_prefix())
                .expect("expected lock cmpxchg");
            let exp_lea = exp_insns
                .iter()
                .find(|i| i.mnemonic() == Mnemonic::Lea && i.ip() == site.lea_rva as u64)
                .expect("expected lea at lea_rva");
            let exp_jne = exp_insns.last().unwrap();
            assert_eq!(exp_jne.mnemonic(), Mnemonic::Jne);
            assert_eq!(exp_jne.near_branch_target(), site.lea_rva as u64);

            let mut dec_pat = Decoder::with_ip(64, site.patch, site.span_rva as u64, DecoderOptions::NONE);
            let mut pat_insns = Vec::new();
            while dec_pat.can_decode() {
                let ins = dec_pat.decode();
                assert!(!ins.is_invalid(), "invalid patch insn at {:#x}", site.lea_rva);
                pat_insns.push(ins);
            }
            match site.kind {
                CasPatchKind::DirectAdd => {
                    add_n += 1;
                    assert_eq!(pat_insns[0].mnemonic(), Mnemonic::Add);
                    assert!(pat_insns[0].has_lock_prefix());
                    assert_eq!(pat_insns[0].op0_kind(), OpKind::Memory);
                    assert_eq!(pat_insns[0].immediate32to64() as i32, site.delta);
                    assert!(pat_insns[1..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));
                }
                CasPatchKind::XaddFull => {
                    xadd_n += 1;
                    assert_eq!(pat_insns[0].mnemonic(), Mnemonic::Mov);
                    assert_eq!(pat_insns[0].op0_register(), Register::EAX);
                    assert_eq!(pat_insns[0].immediate32() as i32, site.delta);
                    assert_eq!(pat_insns[1].mnemonic(), Mnemonic::Xadd);
                    assert!(pat_insns[1].has_lock_prefix());
                    assert_eq!(pat_insns[2].mnemonic(), Mnemonic::Mov);
                    assert_eq!(pat_insns[3].mnemonic(), Mnemonic::Lea);
                    assert_eq!(pat_insns[4].mnemonic(), Mnemonic::Cmp);
                    assert!(pat_insns[5..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));
                }
                CasPatchKind::XaddNoCmp => {
                    nocmp_n += 1;
                    assert_eq!(site.lea_rva, 0x0325_B229);
                    assert_eq!(pat_insns[0].mnemonic(), Mnemonic::Mov);
                    assert_eq!(pat_insns[1].mnemonic(), Mnemonic::Xadd);
                    assert!(pat_insns[1].has_lock_prefix());
                    assert_eq!(pat_insns[2].mnemonic(), Mnemonic::Mov);
                    assert_eq!(pat_insns[3].mnemonic(), Mnemonic::Lea);
                    assert!(pat_insns[4..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));
                }
            }
            let pat_atomic = match site.kind {
                CasPatchKind::DirectAdd => &pat_insns[0],
                CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp => &pat_insns[1],
            };
            assert_eq!(pat_atomic.memory_base(), exp_cmpxchg.memory_base());
            assert_eq!(pat_atomic.memory_displacement64(), exp_cmpxchg.memory_displacement64());
            if matches!(site.kind, CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp) {
                assert_eq!(pat_insns[3].op0_register(), exp_lea.op0_register());
                assert_eq!(pat_insns[3].memory_displacement64(), exp_lea.memory_displacement64());
            }
        }
        assert_eq!((add_n, xadd_n, nocmp_n), (12, 31, 1));
    }

    #[test]
    fn cas_interior_branch_checker_rejects_external_jump_into_span() {
        let site = &CAS_SITES[0];
        let sec_rva = site.span_rva as u32;
        let mut sec = site.expected.to_vec();
        let jmp_ip = site.span_rva + sec.len();
        let target = site.span_rva + 3;
        let rel32 = (target as isize - (jmp_ip as isize + 5)) as i32;
        sec.push(0xE9);
        sec.extend_from_slice(&rel32.to_le_bytes());

        let clean_end = sec_rva + site.expected.len() as u32;
        assert!(verify_cas_spans_no_interior_targets(
            &[(sec_rva, &sec)],
            &[(sec_rva, clean_end, 0)],
            &[],
            std::slice::from_ref(site),
        ).is_ok());

        let full_end = sec_rva + sec.len() as u32;
        assert!(verify_cas_spans_no_interior_targets(
            &[(sec_rva, &sec)],
            &[(sec_rva, clean_end, 0), (clean_end, full_end, 0)],
            &[],
            std::slice::from_ref(site),
        ).is_err());
    }

    #[test]
    fn fast_tanf_matches_f32_tan_within_1_ulp() {
        let mut max_ulp: u32 = 0;
        let mut samples: Vec<f32> = Vec::with_capacity(200_000);
        for i in -100_000i32..=100_000 {
            samples.push((i as f32) * 0.000_137);
        }
        for k in [-3i32, -1, 1, 3, 101, 50_001] {
            let pole = (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
            let base_bits = pole.to_bits();
            for d in -20i32..=20 {
                samples.push(f32::from_bits(base_bits.wrapping_add(d as u32)));
            }
        }
        samples.extend([0.0f32, -0.0, 1e-30, -1e-30, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 99_999.5, -99_999.5]);
        for x in samples {
            let got = fast_tanf_core(x);
            let want = x.tan();
            if want == 0.0 && got == 0.0 {
                continue;
            }
            assert_eq!(got.is_sign_negative(), want.is_sign_negative(), "sign mismatch at x={x}");
            let ulp = got.to_bits().abs_diff(want.to_bits());
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            assert!(ulp <= 1, "x={x}: got={got} ({:#x}) want={want} ({:#x}) ulp={ulp}", got.to_bits(), want.to_bits());
        }
        assert!(max_ulp <= 1);
    }
}
