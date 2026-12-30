//! Surgical native-Rust recompilation of hot retail `game_scarlett_master.exe`
//! (1.0.2.1) functions — zero-collision bundle for ButterCream.
//!
//! Default ON (`LARP_RECOMP=0` disables all; per-subsystem overrides
//! `LARP_RECOMP_RING=0`, `LARP_RECOMP_SYNC=0`, `LARP_RECOMP_ALLOC=0`,
//! `LARP_RECOMP_RENDER=0`, `LARP_RECOMP_LOOKUP=0`, `LARP_RECOMP_SPATIAL=0`,
//! `LARP_RECOMP_CORE=0`, `LARP_RECOMP_JOBS=0`, `LARP_RECOMP_STREAM=0`,
//! `LARP_RECOMP_LOD=0` allow instant zero-rebuild A/B bisecting; the 6 net-negative
//! cold cross-module lock/list detours default OFF with opt-in
//! `LARP_RECOMP_COLD_LOCKS=1`).
//!
//! Every target verifies its exact 1.0.2.1 prologue bytes (accepting both
//! `LARP_TLS_DIRECT=1` in-place `gs:[0x1480 + s*8]` rewrites and legacy
//! `call thunk; nop4` rewrites) before installing a 5-byte `jmp rel32` to a
//! nearby 14-byte zero-clobber `jmp qword ptr [rip+0]` stub.

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod alloc;
pub mod bucket_filter;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod core_rt;
pub mod ext_find;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod jobs;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod lod;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod lookup;
#[cfg(all(windows, target_arch = "x86_64"))]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod ns4_4c;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod render;
pub mod ring;
#[cfg(all(windows, target_arch = "x86_64"))]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod rt_build;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod rt_ring;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod spatial;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod stream_gc;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod sync;
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod title_jobs;
pub mod tupdate;
#[cfg(all(windows, target_arch = "x86_64"))]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod wl_s08;

use std::sync::atomic::AtomicU64;

/// What became of replacing one title function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecompStatus {
    Done,
    Differs,
    Failed(&'static str),
}

/// Which surgical recompilation subsystems are enabled (default ALL ON).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub ring: bool,
    pub sync: bool,
    pub render: bool,
    pub lookup: bool,
    pub alloc: bool,
    pub lod: bool,
    pub spatial: bool,
    pub core_rt: bool,
    pub jobs: bool,
    pub stream_gc: bool,
    pub title_jobs: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ring: true,
            sync: true,
            render: true,
            lookup: true,
            alloc: true,
            lod: true,
            spatial: true,
            core_rt: true,
            jobs: true,
            stream_gc: true,
            title_jobs: true,
        }
    }
}

impl Config {
    pub fn any(self) -> bool {
        self.ring
            || self.sync
            || self.render
            || self.lookup
            || self.alloc
            || self.lod
            || self.spatial
            || self.core_rt
            || self.jobs
            || self.stream_gc
            || self.title_jobs
    }

    #[allow(clippy::too_many_arguments)]
    pub fn parse(
        master: Option<&str>,
        ring_env: Option<&str>,
        sync_env: Option<&str>,
        render_env: Option<&str>,
        lookup_env: Option<&str>,
        alloc_env: Option<&str>,
        lod_env: Option<&str>,
        spatial_env: Option<&str>,
        core_env: Option<&str>,
        jobs_env: Option<&str>,
        stream_env: Option<&str>,
    ) -> Self {
        let mut cfg = Self::default();
        if let Some(spec) = master {
            let trimmed = spec.trim();
            if matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "none") {
                cfg = Self {
                    ring: false,
                    sync: false,
                    render: false,
                    lookup: false,
                    alloc: false,
                    lod: false,
                    spatial: false,
                    core_rt: false,
                    jobs: false,
                    stream_gc: false,
                    title_jobs: false,
                };
            } else if !matches!(trimmed.to_ascii_lowercase().as_str(), "1" | "on" | "all" | "true" | "") {
                cfg = Self {
                    ring: false,
                    sync: false,
                    render: false,
                    lookup: false,
                    alloc: false,
                    lod: false,
                    spatial: false,
                    core_rt: false,
                    jobs: false,
                    stream_gc: false,
                    title_jobs: false,
                };
                for part in trimmed.split([',', ';', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
                    match part.to_ascii_lowercase().as_str() {
                        "ring" | "constants" => cfg.ring = true,
                        "sync" | "locks" => cfg.sync = true,
                        "render" | "bind" => cfg.render = true,
                        "lookup" | "hash" => cfg.lookup = true,
                        "alloc" | "lcm" => cfg.alloc = true,
                        "lod" => cfg.lod = true,
                        "spatial" | "cull" => cfg.spatial = true,
                        "core" | "core_rt" => cfg.core_rt = true,
                        "jobs" => cfg.jobs = true,
                        "stream" | "stream_gc" => cfg.stream_gc = true,
                        "title_jobs" => cfg.title_jobs = true,
                        _ => {}
                    }
                }
            }
        }
        if let Some(v) = ring_env.and_then(parse_bool) { cfg.ring = v; }
        if let Some(v) = sync_env.and_then(parse_bool) { cfg.sync = v; }
        if let Some(v) = render_env.and_then(parse_bool) { cfg.render = v; }
        if let Some(v) = lookup_env.and_then(parse_bool) { cfg.lookup = v; }
        if let Some(v) = alloc_env.and_then(parse_bool) { cfg.alloc = v; }
        if let Some(v) = lod_env.and_then(parse_bool) { cfg.lod = v; }
        if let Some(v) = spatial_env.and_then(parse_bool) { cfg.spatial = v; }
        if let Some(v) = core_env.and_then(parse_bool) { cfg.core_rt = v; }
        if let Some(v) = jobs_env.and_then(parse_bool) { cfg.jobs = v; }
        if let Some(v) = stream_env.and_then(parse_bool) { cfg.stream_gc = v; }
        cfg
    }

    pub fn from_env() -> Self {
        let get = |k: &str| std::env::var(k).ok();
        Self::parse(
            get("LARP_RECOMP").as_deref(),
            get("LARP_RECOMP_RING").as_deref(),
            get("LARP_RECOMP_SYNC").as_deref(),
            get("LARP_RECOMP_RENDER").as_deref(),
            get("LARP_RECOMP_LOOKUP").as_deref(),
            get("LARP_RECOMP_ALLOC").as_deref(),
            get("LARP_RECOMP_LOD").as_deref(),
            get("LARP_RECOMP_SPATIAL").as_deref(),
            get("LARP_RECOMP_CORE").as_deref(),
            get("LARP_RECOMP_JOBS").as_deref(),
            get("LARP_RECOMP_STREAM").as_deref(),
        )
    }
}

pub(crate) fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Summary of what `apply` installed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Applied {
    pub ring_replaced: usize,
    pub ring_entries_owned: bool,
    pub sync_replaced: usize,
    pub render_replaced: usize,
    pub lookup_replaced: usize,
    pub alloc_replaced: usize,
    pub lod_replaced: usize,
    pub spatial_replaced: usize,
    pub core_rt_replaced: usize,
    pub jobs_replaced: usize,
    pub stream_gc_replaced: usize,
    pub title_jobs_replaced: usize,
    pub ns4_4c_replaced: usize,
    pub ext_find_replaced: usize,
    pub bucket_filter_replaced: usize,
}

impl Applied {
    pub fn total(self) -> usize {
        self.ring_replaced
            + self.sync_replaced
            + self.render_replaced
            + self.lookup_replaced
            + self.alloc_replaced
            + self.lod_replaced
            + self.spatial_replaced
            + self.core_rt_replaced
            + self.jobs_replaced
            + self.stream_gc_replaced
            + self.title_jobs_replaced
            + self.ns4_4c_replaced
            + self.ext_find_replaced
            + self.bucket_filter_replaced
    }
}

pub struct FunctionTarget {
    pub name: &'static str,
    pub offset: usize,
    pub prologue: &'static [u8],
    pub replacement: usize,
}

/// 14-byte zero-clobber indirect absolute tail jump (`jmp qword ptr [rip + 0]`).
pub fn tail_jump_stub(target: usize) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[..6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    out[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    out
}

/// 5-byte relative jump (`jmp rel32`) if `target` lies within ±2 GiB of `from + 5`.
pub fn rel32_jump(from: usize, target: usize) -> Option<[u8; 5]> {
    let delta = (target as i128) - ((from as i128) + 5);
    let rel = i32::try_from(delta).ok()?;
    let mut out = [0u8; 5];
    out[0] = 0xe9;
    out[1..5].copy_from_slice(&rel.to_le_bytes());
    Some(out)
}

/// Compares live title code against an expected 1.0.2.1 prologue, tolerating
/// both `LARP_TLS_DIRECT=1` in-place `mov r64, gs:[0x1480 + s*8]` rewrites and
/// `LARP_TLS_DIRECT=0` `call thunk; nop4` rewrites of `mov r64, gs:[0x58]`.
pub fn same_code(live: &[u8], expected: &[u8]) -> bool {
    if live.len() != expected.len() {
        return false;
    }
    let mut i = 0usize;
    while i < expected.len() {
        if i + 9 <= expected.len()
            && expected[i] == 0x65
            && (expected[i + 1] == 0x48 || expected[i + 1] == 0x4c)
            && expected[i + 2] == 0x8b
            && (expected[i + 3] & 0xc7) == 0x04
            && expected[i + 4] == 0x25
            && expected[i + 5..i + 9] == [0x58, 0x00, 0x00, 0x00]
        {
            // Direct TLS rewrite: same 5-byte opcode prefix, TEB::TlsSlots disp32 (`0x1480..0x1680`).
            let direct_ok = live[i..i + 5] == expected[i..i + 5] && {
                let disp = u32::from_le_bytes(live[i + 5..i + 9].try_into().unwrap());
                disp == 0x58 || ((0x1480..0x1680).contains(&disp) && (disp & 7) == 0)
            };
            // Legacy TLS thunk rewrite: `e8 <rel32> 0f 1f 40 00`.
            let thunk_ok = live[i] == 0xe8 && live[i + 5..i + 9] == [0x0f, 0x1f, 0x40, 0x00];
            if direct_ok || thunk_ok {
                i += 9;
                continue;
            }
            return false;
        }
        if live[i] != expected[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(windows)]
const STUBS_LEN: usize = 64 * 1024;

#[cfg(windows)]
fn alloc_near_rw(near_addr: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    const STEP: usize = 64 * 1024;
    const LIMIT: usize = 0x7000_0000;
    let base = near_addr & !(STEP - 1);
    let mut off = STEP;
    while off < LIMIT {
        for cand in [base.saturating_sub(off), base.saturating_add(off)] {
            if cand < 0x10000 {
                continue;
            }
            // SAFETY: reserving a fresh RW stub page near `near_addr`; `DetourPool::seal()`
            // transitions it to `PAGE_EXECUTE_READ` + `FlushInstructionCache` before title threads run.
            let ptr = unsafe {
                VirtualAlloc(
                    cand as *const _,
                    STUBS_LEN,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if !ptr.is_null() {
                let addr = ptr as usize;
                if rel32_jump(near_addr, addr).is_some() {
                    return Some(addr);
                }
            }
        }
        off = off.saturating_add(STEP * 16);
    }
    None
}

#[cfg(windows)]
unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut old = 0u32;
    // SAFETY: valid code page inside mapped title image, before title threads run.
    if !unsafe { larp_loader::protect_for_patch(at, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } {
        return Err("VirtualProtect RWX failed");
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        larp_loader::restore_after_patch(at, bytes.len(), old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) struct DetourPool {
    base: usize,
    used: usize,
    from_slab: bool,
}

#[cfg(windows)]
impl DetourPool {
    pub(crate) fn new(near_addr: usize) -> Option<Self> {
        if let Some(slab) = larp_loader::alloc_from_stub_slab(STUBS_LEN, 64) {
            return Some(Self { base: slab, used: 0, from_slab: true });
        }
        Some(Self { base: alloc_near_rw(near_addr)?, used: 0, from_slab: false })
    }

    pub(crate) fn emit_tail_jump(&mut self, replacement: usize) -> Option<usize> {
        let stub = tail_jump_stub(replacement);
        let align_len = stub.len().next_multiple_of(16);
        if self.used + align_len > STUBS_LEN {
            return None;
        }
        let addr = self.base + self.used;
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), addr as *mut u8, stub.len());
        }
        self.used += align_len;
        Some(addr)
    }

    /// Transitions the detour stub pool from `PAGE_READWRITE` to `PAGE_EXECUTE_READ`
    /// and flushes the instruction cache once all detours have been emitted (Wave C.3, W^X).
    pub(crate) fn seal(&self) {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old = 0u32;
        // SAFETY: `self.base..self.base + STUBS_LEN` is our RW allocation; no title threads run yet.
        unsafe {
            if !self.from_slab {
                let ok = VirtualProtect(self.base as *const _, STUBS_LEN, PAGE_EXECUTE_READ, &mut old);
                if ok == 0 {
                    tracing::warn!("larp-recomp: VirtualProtect(PAGE_EXECUTE_READ) on DetourPool failed");
                }
            }
            if self.used > 0 {
                FlushInstructionCache(GetCurrentProcess(), self.base as *const _, self.used);
            }
        }
    }
}

#[cfg(windows)]
pub(crate) unsafe fn verify_target(base: usize, size: usize, target: &FunctionTarget) -> RecompStatus {
    if target.prologue.len() < 5 {
        return RecompStatus::Failed("prologue signature shorter than 5-byte jump");
    }
    if target.offset.checked_add(target.prologue.len()).is_none_or(|end| end > size) {
        return RecompStatus::Failed("target prologue extends past mapped image");
    }
    let live = unsafe { std::slice::from_raw_parts((base + target.offset) as *const u8, target.prologue.len()) };
    if same_code(live, target.prologue) {
        RecompStatus::Done
    } else {
        RecompStatus::Differs
    }
}

/// The 6 exact retail `1.0.2.1` cold cross-module lock/list `larp-recomp` detour RVAs.
///
/// Wave A (`83a3d19`) proved that deferring these 6 tiny cross-module detours improved
/// `infgpu` `62.1 -> 63.3 FPS (+1.2 FPS)` because 16+ GiB cross-module jumps
/// (`larp-image -> stub_slab -> larp.exe`) blew L1i/L2i/iTLB (`recomp_critical_section_lock`
/// `CPI 4.31`, `L2_IC_MISS 40 PTI`, `L1_ITLB 13.1 PTI`). They are also the exact 6 RVAs
/// whose entry prologues are verified verbatim by upstream VIper Framework (`v0.3.12`).
///
/// Retired OFF by default (`LARP_RECOMP_COLD_LOCKS=1` opts back in unless
/// `LARP_VIPER_COMPAT` is active), while keeping all 67+ proven hot/high-ROI detours
/// (`fill_gfx_table_native`, `ring`, `build_b`, `RT_SwissTableFindOrInsertA/B`,
/// `entity_fade`, etc.) default ON.
pub const COLD_CROSS_MODULE_RECOMP_RVAS: &[usize] = &[
    sync::CRIT_SECTION_LOCK_RVA,               // 0x0000_4B40 (LOCK_ENTER)
    lookup::FIND_KEY_IN_CHAINED_TABLES_RVA,    // 0x0007_46E0 (SKEL_CONVERT_BONE_ID_TO_IDX)
    sync::RWLOCK_REL_READ_RVA,                 // 0x002C_59F0 (READ_LOCK_LEAVE)
    sync::CRIT_SECTION_UNLOCK_RVA,             // 0x04D9_DAB0 (LOCK_LEAVE)
    core_rt::PED_FIND_ACTIVE_TASK_IN_TREE_RVA, // 0x04F3_EA40 (TASK_FIND_ACTIVE_OF_TYPE)
    core_rt::UNLINK_POOL_LIST_NODE_RVA,        // 0x050C_B0E0 (STREAMING_REF_RELEASE)
];

/// Alias of [`COLD_CROSS_MODULE_RECOMP_RVAS`] naming the 6 RVAs verified verbatim by
/// upstream VIper Framework (`v0.3.12`).
pub(crate) const VIPER_CONFLICTING_RECOMP_RVAS: &[usize] = COLD_CROSS_MODULE_RECOMP_RVAS;

/// Why a candidate `larp-recomp` detour site was skipped before prologue patching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetourSkipReason {
    /// Deferred because VIper mod compatibility is active (takes precedence even when
    /// `LARP_RECOMP_COLD_LOCKS=1` is set).
    ViperCompat,
    /// Retired by default to eliminate net-negative 16+ GiB cross-module L1i/L2i/iTLB
    /// thrash (`+1.2 FPS` in Wave A); opt in via `LARP_RECOMP_COLD_LOCKS=1`.
    ColdCrossModule,
}

/// Parses `LARP_RECOMP_COLD_LOCKS` (`false` by default; `1|on|true|yes` enables).
#[inline]
pub fn cold_locks_enabled_from(raw: Option<&str>) -> bool {
    raw.and_then(parse_bool).unwrap_or(false)
}

/// Whether the 6 retired cold cross-module lock/list detours are opted in via
/// `LARP_RECOMP_COLD_LOCKS=1` (default OFF).
#[inline]
pub fn cold_locks_enabled() -> bool {
    cold_locks_enabled_from(std::env::var("LARP_RECOMP_COLD_LOCKS").ok().as_deref())
}

/// Pure skip decision for a `larp-recomp` detour RVA given `(cold_locks, viper_compat)`.
#[inline]
pub fn detour_skip_reason_for(
    offset: usize,
    cold_locks: bool,
    viper_compat: bool,
) -> Option<DetourSkipReason> {
    if viper_compat && VIPER_CONFLICTING_RECOMP_RVAS.contains(&offset) {
        return Some(DetourSkipReason::ViperCompat);
    }
    if !cold_locks && COLD_CROSS_MODULE_RECOMP_RVAS.contains(&offset) {
        return Some(DetourSkipReason::ColdCrossModule);
    }
    None
}

/// Runtime skip decision for `offset`, respecting both `LARP_VIPER_COMPAT` and
/// default-OFF `LARP_RECOMP_COLD_LOCKS`.
#[inline]
pub fn detour_skip_reason(offset: usize) -> Option<DetourSkipReason> {
    detour_skip_reason_for(offset, cold_locks_enabled(), larp_loader::viper_compat_active())
}

#[allow(dead_code)]
#[inline]
pub(crate) fn should_skip_for_viper_compat(offset: usize) -> bool {
    larp_loader::viper_compat_active() && VIPER_CONFLICTING_RECOMP_RVAS.contains(&offset)
}

#[cfg(windows)]
pub(crate) unsafe fn install_detour(
    base: usize,
    size: usize,
    pool: &mut DetourPool,
    target: &FunctionTarget,
) -> RecompStatus {
    if detour_skip_reason(target.offset).is_some() {
        return RecompStatus::Differs;
    }
    let verified = unsafe { verify_target(base, size, target) };
    if verified != RecompStatus::Done {
        return verified;
    }
    let at = base + target.offset;
    let Some(stub_addr) = pool.emit_tail_jump(target.replacement) else {
        return RecompStatus::Failed("no room in detour pool");
    };
    let Some(jump) = rel32_jump(at, stub_addr) else {
        return RecompStatus::Failed("detour stub out of rel32 reach");
    };
    match unsafe { write_code(at, &jump) } {
        Ok(()) => RecompStatus::Done,
        Err(why) => RecompStatus::Failed(why),
    }
}

pub struct RecompStats {
    pub ring_fast_allocs: AtomicU64,
    pub ring_slow_allocs: AtomicU64,
    pub ring_page_incs: AtomicU64,
}

pub static STATS: RecompStats = RecompStats {
    ring_fast_allocs: AtomicU64::new(0),
    ring_slow_allocs: AtomicU64::new(0),
    ring_page_incs: AtomicU64::new(0),
};

/// Applies all requested zero-collision surgical recompilations to retail 1.0.2.1.
///
/// `rootsize_learned` should be `Some(larp_hle::rootsize::learned)` when
/// `pieces::install` has already patched `vic_BindDrawVertexStreams` (`+0x0033cc0`)
/// and replaced `gctx_set_root_srv` (`+0x4f80240`); passing it enables the native
/// `pieces`-aware `vic_BindDrawVertexStreams` replacement.
///
/// # Safety
/// Must be called after `joinwake::install`, `pieces::install`, `heap_events`,
/// and `viper_load::install`, and before `spawn_main` starts any title thread.
#[cfg(windows)]
pub unsafe fn apply_asked(
    base: usize,
    size: usize,
    cbv_min_align: u32,
    rootsize_learned: Option<render::RootSizeLearnedFn>,
    wait_semaphores_info: Option<(usize, &'static [u8])>,
) -> Applied {
    let cfg = Config::from_env();
    if !cfg.any() {
        tracing::info!("larp-recomp: disabled via LARP_RECOMP=0");
        return Applied::default();
    }
    let Some(mut pool) = DetourPool::new(base) else {
        tracing::warn!("larp-recomp: could not allocate executable stub pool near title image");
        return Applied::default();
    };
    sync::init_base(base);
    alloc::init_base(base);
    let mut applied = Applied::default();
    if cfg.ring {
        let (replaced, entries_owned) = unsafe { ring::install(base, size, cbv_min_align, &mut pool) };
        applied.ring_replaced = replaced;
        applied.ring_entries_owned = entries_owned;
    }
    if cfg.sync {
        applied.sync_replaced = unsafe { sync::apply(base, size, &mut pool, wait_semaphores_info) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        applied.ns4_4c_replaced =
            unsafe { ns4_4c::apply(base, size, &mut pool, cfg.sync, cfg.spatial) };
    }
    if cfg.render {
        applied.render_replaced = unsafe { render::apply(base, size, &mut pool, rootsize_learned) };
        applied.bucket_filter_replaced = unsafe { bucket_filter::install(base, size, &mut pool) };
    }
    if cfg.lookup {
        applied.lookup_replaced = unsafe { lookup::apply(base, size, &mut pool) };
    }
    if cfg.alloc {
        applied.alloc_replaced = unsafe { alloc::apply(base, size, &mut pool) };
    }
    if cfg.lod {
        applied.lod_replaced = unsafe { lod::apply(base, size, &mut pool) };
    }
    if cfg.spatial {
        applied.spatial_replaced = unsafe { spatial::apply(base, size, &mut pool) };
    }
    if cfg.core_rt {
        applied.core_rt_replaced = unsafe { core_rt::apply(base, size, &mut pool) };
        applied.ext_find_replaced = unsafe { ext_find::install(base, size, &mut pool) };
    }
    if cfg.jobs {
        applied.jobs_replaced = unsafe { jobs::apply(base, size, &mut pool) };
    }
    if cfg.stream_gc {
        applied.stream_gc_replaced = unsafe { stream_gc::apply(base, size, &mut pool) };
    }
    if cfg.title_jobs {
        applied.title_jobs_replaced = unsafe { title_jobs::apply(base, size, &mut pool) };
    }
    pool.seal();
    tracing::info!(
        total = applied.total(),
        ring = applied.ring_replaced,
        sync = applied.sync_replaced,
        render = applied.render_replaced,
        lookup = applied.lookup_replaced,
        alloc = applied.alloc_replaced,
        lod = applied.lod_replaced,
        spatial = applied.spatial_replaced,
        core_rt = applied.core_rt_replaced,
        jobs = applied.jobs_replaced,
        stream_gc = applied.stream_gc_replaced,
        title_jobs = applied.title_jobs_replaced,
        ns4_4c = applied.ns4_4c_replaced,
        ext_find = applied.ext_find_replaced,
        bucket_filter = applied.bucket_filter_replaced,
        "larp-recomp: native Rust title functions installed (W^X RX slab, LARP_RECOMP=0 disables)"
    );
    applied
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_code_accepts_direct_tls_and_thunk_rewrites() {
        let expected = [0x56, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00];
        // Direct TEB::TlsSlots rewrite (`0x1480 + 5*8 = 0x14a8`).
        let direct = [0x56, 0x65, 0x48, 0x8b, 0x04, 0x25, 0xa8, 0x14, 0x00, 0x00, 0x48, 0x8b, 0x00];
        // Legacy call-thunk rewrite.
        let thunk = [0x56, 0xe8, 0x12, 0x34, 0x56, 0x78, 0x0f, 0x1f, 0x40, 0x00, 0x48, 0x8b, 0x00];
        let bad = [0x56, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x99, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00];
        assert!(same_code(&expected, &expected));
        assert!(same_code(&direct, &expected));
        assert!(same_code(&thunk, &expected));
        assert!(!same_code(&bad, &expected));
    }

    #[test]
    fn config_defaults_on_and_respects_kill_switches() {
        let def = Config::parse(None, None, None, None, None, None, None, None, None, None, None);
        assert!(def.any());
        assert!(def.ring && def.sync && def.render && def.spatial && def.lookup && def.title_jobs);
        let off = Config::parse(Some("0"), None, None, None, None, None, None, None, None, None, None);
        assert!(!off.any());
        let partial = Config::parse(None, Some("0"), None, None, None, None, None, None, None, None, None);
        assert!(!partial.ring && partial.sync && partial.title_jobs);
        let only_tj = Config::parse(Some("title_jobs"), None, None, None, None, None, None, None, None, None, None);
        assert!(only_tj.title_jobs && !only_tj.ring);
    }

    #[test]
    fn cold_cross_module_locks_default_off_opt_in_and_respect_viper_compat() {
        // Default OFF for None / 0 / off / false / no / unknown; ON only for explicit opt-in.
        assert!(!cold_locks_enabled_from(None));
        assert!(!cold_locks_enabled_from(Some("0")));
        assert!(!cold_locks_enabled_from(Some("off")));
        assert!(!cold_locks_enabled_from(Some("false")));
        assert!(!cold_locks_enabled_from(Some("no")));
        assert!(!cold_locks_enabled_from(Some("")));
        assert!(cold_locks_enabled_from(Some("1")));
        assert!(cold_locks_enabled_from(Some("on")));
        assert!(cold_locks_enabled_from(Some("true")));
        assert!(cold_locks_enabled_from(Some("YES")));

        // Exactly the 6 verified net-negative Wave A RVAs are retired by default.
        let retired = [
            sync::CRIT_SECTION_LOCK_RVA,
            sync::CRIT_SECTION_UNLOCK_RVA,
            sync::RWLOCK_REL_READ_RVA,
            lookup::FIND_KEY_IN_CHAINED_TABLES_RVA,
            core_rt::PED_FIND_ACTIVE_TASK_IN_TREE_RVA,
            core_rt::UNLINK_POOL_LIST_NODE_RVA,
        ];
        assert_eq!(COLD_CROSS_MODULE_RECOMP_RVAS.len(), 6);
        for rva in retired {
            assert_eq!(
                detour_skip_reason_for(rva, false, false),
                Some(DetourSkipReason::ColdCrossModule),
                "RVA {rva:#x} must default OFF when LARP_RECOMP_COLD_LOCKS is unset"
            );
            assert_eq!(
                detour_skip_reason_for(rva, true, false),
                None,
                "RVA {rva:#x} must opt back in when LARP_RECOMP_COLD_LOCKS=1 and VIper is inactive"
            );
            assert_eq!(
                detour_skip_reason_for(rva, true, true),
                Some(DetourSkipReason::ViperCompat),
                "RVA {rva:#x} must stay deferred under LARP_VIPER_COMPAT even with LARP_RECOMP_COLD_LOCKS=1"
            );
            assert_eq!(
                detour_skip_reason_for(rva, false, true),
                Some(DetourSkipReason::ViperCompat),
            );
        }

        // Proven hot / high-ROI detours remain default ON regardless of LARP_RECOMP_COLD_LOCKS or VIper.
        let hot_rvas = [
            sync::MPMC_PRIORITY_POP_RVA,
            sync::MPMC_PRIORITY_PUSH_RVA,
            sync::RWLOCK_ACQ_READ_RVA,
            sync::RWLOCK_ACQ_WRITE_RVA,
            sync::WAIT_GFX_FLUSH_RVA,
            lookup::RT_SWISSTABLE_A_RVA,
            lookup::RT_SWISSTABLE_B_RVA,
            lookup::LOOKUP_ENTITY_FADE_PARAMS_RVA,
            lookup::MURMUR3_LOOKUP_U16_RVA,
            lookup::MURMUR3_LOCKED_LOOKUP_PTR_RVA,
            core_rt::SET_TLS_BITSET_PLANE_FLAGS_RVA,
            core_rt::AI_SEARCH_TASK_TREE_DFS_RVA,
            core_rt::ADD_WEAK_REF_NODE_TO_OBJECT_RVA,
        ];
        for rva in hot_rvas {
            assert_eq!(detour_skip_reason_for(rva, false, false), None);
            assert_eq!(detour_skip_reason_for(rva, false, true), None);
            assert_eq!(detour_skip_reason_for(rva, true, false), None);
        }
    }

    #[test]
    fn cold_locks_env_var_default_off_and_opt_in_roundtrip() {
        struct EnvGuard(Option<String>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                match self.0.as_deref() {
                    // SAFETY: single-threaded unit test restoring previous env state.
                    Some(v) => unsafe { std::env::set_var("LARP_RECOMP_COLD_LOCKS", v) },
                    None => unsafe { std::env::remove_var("LARP_RECOMP_COLD_LOCKS") },
                }
            }
        }
        let _guard = EnvGuard(std::env::var("LARP_RECOMP_COLD_LOCKS").ok());

        // SAFETY: test runs with `--test-threads=1` and restores env in `EnvGuard::drop`.
        unsafe { std::env::remove_var("LARP_RECOMP_COLD_LOCKS") };
        assert!(!cold_locks_enabled());
        assert_eq!(
            detour_skip_reason(sync::CRIT_SECTION_LOCK_RVA),
            Some(if larp_loader::viper_compat_active() {
                DetourSkipReason::ViperCompat
            } else {
                DetourSkipReason::ColdCrossModule
            })
        );

        unsafe { std::env::set_var("LARP_RECOMP_COLD_LOCKS", "1") };
        assert!(cold_locks_enabled());
        assert_eq!(
            detour_skip_reason(sync::CRIT_SECTION_LOCK_RVA),
            larp_loader::viper_compat_active().then_some(DetourSkipReason::ViperCompat)
        );
        // Non-cold hot detour is unaffected either way.
        assert_eq!(detour_skip_reason(lookup::RT_SWISSTABLE_A_RVA), None);
    }
}
