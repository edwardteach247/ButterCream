//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! A graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod crashed;
mod hydrate;
#[path = "measured.rs"]
mod measured;
mod warm;

static DEFER_GRAPHICS_WARMUP: AtomicBool = AtomicBool::new(false);
static OFFLINE_PRECOMPILE: AtomicBool = AtomicBool::new(false);
static PRECOMPILE_PACE: Mutex<Option<super::timeleft::PrecompileSession>> = Mutex::new(None);

struct PrecompilePaceGuard {
    slot: usize,
}

impl PrecompilePaceGuard {
    fn begin(slot: usize, p: &Arc<Pending>) -> Self {
        if let Some(session) = PRECOMPILE_PACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            session.begin(slot, Arc::as_ptr(p) as usize);
        }
        Self { slot }
    }
}

impl Drop for PrecompilePaceGuard {
    fn drop(&mut self) {
        if let Some(session) = PRECOMPILE_PACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            session.end(self.slot);
        }
    }
}
/// True once the title leaves the starting menu and begins loading/rendering the
/// 3D world (`wait_until_all_made` or first world frame).
static WORLD_ENTERED: AtomicBool = AtomicBool::new(false);

const CURRENT_PIPELINE_CAP: usize = 64;

#[derive(Clone, Copy)]
struct CurrentPipelineName {
    buf: [u8; CURRENT_PIPELINE_CAP],
    len: u8,
}

impl CurrentPipelineName {
    const EMPTY: Self = Self { buf: [0; CURRENT_PIPELINE_CAP], len: 0 };

    fn from_str(name: &str) -> Self {
        let bytes = name.as_bytes();
        let mut n = bytes.len().min(CURRENT_PIPELINE_CAP);
        while n > 0 && !name.is_char_boundary(n) {
            n -= 1;
        }
        let mut buf = [0; CURRENT_PIPELINE_CAP];
        buf[..n].copy_from_slice(&bytes[..n]);
        Self { buf, len: n as u8 }
    }

    fn as_str(&self) -> Option<&str> {
        let n = usize::from(self.len);
        (n > 0).then(|| std::str::from_utf8(&self.buf[..n]).ok()).flatten()
    }
}

thread_local! {
    /// The host refused a pipeline on this thread for want of memory
    /// ([`note_graphics_error`]) since [`Pending::make`] last cleared it.
    static OUT_OF_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Key/name of the pipeline currently being translated or built on this thread.
    static CURRENT_PIPELINE_NAME: std::cell::Cell<CurrentPipelineName> =
        const { std::cell::Cell::new(CurrentPipelineName::EMPTY) };
}

struct CurrentPipelineGuard(CurrentPipelineName);

impl CurrentPipelineGuard {
    fn enter(name: &str) -> Self {
        let next = CurrentPipelineName::from_str(name);
        let prev = CURRENT_PIPELINE_NAME
            .try_with(|slot| slot.replace(next))
            .unwrap_or(CurrentPipelineName::EMPTY);
        Self(prev)
    }
}

impl Drop for CurrentPipelineGuard {
    fn drop(&mut self) {
        let _ = CURRENT_PIPELINE_NAME.try_with(|slot| slot.set(self.0));
    }
}

/// Returns the key/name of the pipeline currently being translated or built on
/// this thread (for panic/crash-stack attribution), or `None` when idle.
#[allow(dead_code)] // Re-export via `pipeline.rs` (`pub use make::making_on_this_thread;`) for cross-crate callers.
pub fn making_on_this_thread() -> Option<String> {
    CURRENT_PIPELINE_NAME
        .try_with(|slot| slot.get().as_str().map(str::to_owned))
        .ok()
        .flatten()
}

/// Whether the host refused for want of memory: the system's commit
/// limit reached (the driver's compiler commits as it works), not a
/// pipeline it cannot make.
pub(super) fn out_of_memory(error: &windows::core::Error) -> bool {
    let code = error.code();
    code == windows::Win32::Foundation::E_OUTOFMEMORY || (code.0 as u32) == 0x8007_05AF
}

/// Consumes whether the current thread observed a transient OOM /
/// `ERROR_COMMITMENT_LIMIT` during the most recent pipeline creation (`FN2-P0.9`).
pub(super) fn take_transient_oom() -> bool {
    OUT_OF_MEMORY.replace(false)
}

/// A host refusal of a pipeline or root signature. One for want of memory
/// is noted for [`Pending::make`], which makes it again later instead of
/// keeping the refusal, and stops making graphics pipelines nothing has
/// asked for while commit is low.
pub(super) fn note_graphics_error(error: &windows::core::Error) {
    if super::blobs::device_lost(error.code()) {
        note_compile_device_lost();
    }
    if out_of_memory(error) {
        OUT_OF_MEMORY.set(true);
        slash_dynamic_worker_limit();
        let left = commit_left();
        if left.is_some_and(|b| b < LOW_COMMIT) && !DEFER_GRAPHICS_WARMUP.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                commit_left_mb = left.unwrap_or(0) >> 20,
                "graphics pipeline memory exhausted: deferring speculative graphics compiles until commit recovers"
            );
        }
    }
}

/// Commit left under which speculative graphics compiles stop, and over
/// which they go on again ([`defer_warmup`]).
const LOW_COMMIT: u64 = 6 << 30;
const RESUME_COMMIT: u64 = 10 << 30;

/// Real available commit and physical RAM `(ullAvailPageFile, ullAvailPhys)`
/// without hypothetical page-file growth, for the compile-memory OOM throttle.
pub(super) fn memory_headroom() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    Some((m.ullAvailPageFile, m.ullAvailPhys))
}

/// Samples growable commit headroom (`ullAvailPageFile` + capped page-file growth,
/// respecting `LARP_SIM_COMMIT_MB`) alongside real available physical RAM in one
/// `GlobalMemoryStatusEx` call (`A-09`, `02-larpcity #1661`).
fn sample_compile_room_bytes() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let grow = if commit_growth_on() {
        page_file_growth(m.ullTotalPhys, m.ullTotalPageFile)
    } else {
        0
    };
    let mut commit = m.ullAvailPageFile.saturating_add(grow);
    if let Some(cap) = crate::commit_pressure::sim_commit_cap_bytes() {
        commit = commit.min(cap);
    }
    Some((commit, m.ullAvailPhys))
}

/// Continuous RAM-scaled cap for background `in_play` pipeline workers during
/// live gameplay (reserves ~8 GiB for OS + game world and budgets ~2.5 GiB per
/// in-play background compiler, clamped `2..=24`). Explicit `LARP_PIPELINE_WORKERS`
/// still overrides.
fn memory_cap_mib(ram_mib: Option<u64>) -> usize {
    match ram_mib {
        Some(mib) => ((mib.saturating_sub(8192) / 2560) as usize).clamp(2, 24),
        None => 8,
    }
}

/// Continuous RAM-scaled ceiling for burst compilation (`larp precompile`,
/// locked-out boot hold, render-phase hold, and Fast-Play starting menu).
/// Empirically, concurrent cold `nvgpucomp64` giant-RT compiles peak at ~220 MiB
/// per worker (~400-512 MiB with safety margin):
/// - Offline (`larp precompile`, game not loaded): reserves 3 GiB, ~400 MiB/worker.
/// - In-game (`HOLD` / `AT_PHASES` / Fast-Play menu): reserves 5.5 GiB, ~512 MiB/worker.
///
/// Combined with [`DYNAMIC_WORKER_LIMIT`], low-RAM PCs never crash while high-RAM /
/// high-core machines saturate up to 100% of logical CPUs.
fn ram_burst_ceiling(ram_mib: Option<u64>, offline: bool) -> usize {
    let Some(mib) = ram_mib else {
        return 16;
    };
    let (reserve_mib, per_worker_mib) = if offline {
        (3072u64, 400u64)
    } else {
        (5632u64, 512u64)
    };
    ((mib.saturating_sub(reserve_mib) / per_worker_mib) as usize).clamp(2, 64)
}

/// Initial active concurrency computed from live free RAM + commit at worker
/// pool startup so even a RAM-constrained PC with browsers/apps open begins at
/// a safe concurrency and ramps up/down via [`aimd_next_worker_limit`].
fn initial_active_workers(max_workers: usize, headroom: Option<(u64, u64)>, offline: bool) -> usize {
    let max_w = max_workers.max(2);
    let Some((avail_commit, avail_phys)) = headroom else {
        return max_w;
    };
    const MIB: u64 = 1 << 20;
    let avail_commit_mib = avail_commit / MIB;
    let avail_phys_mib = avail_phys / MIB;
    let (reserve_phys, reserve_commit, per_worker_mib) = if offline {
        (1536u64, 2560u64, 320u64)
    } else {
        (2304u64, 3584u64, 384u64)
    };
    let by_phys = (avail_phys_mib.saturating_sub(reserve_phys) / per_worker_mib) as usize;
    let by_commit = (avail_commit_mib.saturating_sub(reserve_commit) / per_worker_mib) as usize;
    by_phys.min(by_commit).clamp(2, max_w)
}

fn initial_active_workers_for(
    max_workers: usize,
    headroom: Option<(u64, u64)>,
    offline: bool,
    legacy_compact: bool,
) -> usize {
    let base = initial_active_workers(max_workers, headroom, offline);
    if legacy_compact && !offline {
        base.min(LEGACY_COLD_CAP)
    } else {
        base
    }
}

/// The system's commit left (`ullAvailPageFile` plus remaining page-file growth
/// capped by each drive's own free space).
pub(super) fn commit_left() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let grow = if commit_growth_on() {
        page_file_growth(m.ullTotalPhys, m.ullTotalPageFile)
    } else {
        0
    };
    Some(m.ullAvailPageFile.saturating_add(grow))
}

const COMMIT_MIB: u64 = 1 << 20;

/// Whether the page files' growth counts as commit left (`LARP_COMMIT_GROWTH`;
/// `0`: not).
fn commit_growth_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_COMMIT_GROWTH").is_none_or(|v| v != "0"))
}

/// One page file as the registry names it: its drive letter (`None`: `?:`,
/// on whichever drive Windows picks) and its maximum in MiB (`None`:
/// system-managed).
#[derive(Debug, PartialEq, Eq)]
struct PageFile {
    drive: Option<char>,
    max_mib: Option<u64>,
}

/// Parses `PagingFiles` entries (`c:\pagefile.sys 32768 49152`,
/// `?:\pagefile.sys`, `c:\pagefile.sys 0 0`: the last two system-managed).
fn parse_page_files<'a>(entries: impl IntoIterator<Item = &'a str>) -> Vec<PageFile> {
    entries
        .into_iter()
        .filter_map(|e| {
            let mut parts = e.split_whitespace();
            let path = parts.next()?;
            let drive = path
                .chars()
                .next()
                .filter(|c| c.is_ascii_alphabetic())
                .map(|c| c.to_ascii_uppercase());
            let min = parts.next().and_then(|v| v.parse::<u64>().ok());
            let max = parts.next().and_then(|v| v.parse::<u64>().ok());
            let max_mib = match (min, max) {
                (Some(0), Some(0)) | (None, _) => None,
                (Some(min), None) => Some(min),
                (_, Some(max)) => Some(max),
            };
            Some(PageFile { drive, max_mib })
        })
        .collect()
}

/// How far the page files can still grow, in bytes, given the PC's memory and
/// today's commit limit (`total_commit`, memory plus page files). Looked at
/// once every ten seconds.
fn page_file_growth(phys: u64, total_commit: u64) -> u64 {
    static CACHE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, grow)) = *cache
        && at.elapsed().as_secs() < 10
    {
        return grow;
    }
    let files = parse_page_files(read_paging_files().iter().map(String::as_str));
    let grow = page_file_growth_for(&files, phys, total_commit, |letter| {
        drive_space(letter).unwrap_or((0, 0))
    });
    *cache = Some((Instant::now(), grow));
    grow
}

/// [`page_file_growth`] for `files`, with `space` a drive's free bytes and size.
fn page_file_growth_for(
    files: &[PageFile],
    phys: u64,
    total_commit: u64,
    space: impl Fn(char) -> (u64, u64),
) -> u64 {
    let current = total_commit.saturating_sub(phys);
    let system = || {
        std::env::var("SystemDrive")
            .ok()
            .and_then(|d| d.chars().next())
            .unwrap_or('C')
    };
    let mut per_drive: Vec<(char, u64, u64)> = Vec::new();
    for f in files {
        let letter = f.drive.unwrap_or_else(system);
        let (free, size) = space(letter);
        let max_bytes = f
            .max_mib
            .map_or_else(|| phys.saturating_mul(3).min(size / 8), |mb| mb * COMMIT_MIB);
        if let Some(entry) = per_drive.iter_mut().find(|(d, _, _)| *d == letter) {
            entry.1 = entry.1.saturating_add(max_bytes);
        } else {
            per_drive.push((letter, max_bytes, free.saturating_sub(1 << 30)));
        }
    }
    let most: u64 = per_drive.iter().map(|(_, m, _)| *m).sum();
    let room: u64 = per_drive.iter().map(|(_, m, r)| (*m).min(*r)).sum();
    most.saturating_sub(current).min(room)
}

/// The `PagingFiles` value of the memory manager's key.
fn read_paging_files() -> Vec<String> {
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW,
    };
    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let name = wide("PagingFiles");
    let mut buf = vec![0u16; 2048];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: NUL-terminated names and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return Vec::new();
    }
    buf.truncate(bytes as usize / 2);
    String::from_utf16_lossy(&buf)
        .split('\0')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Free bytes and size of drive `letter`.
fn drive_space(letter: char) -> Option<(u64, u64)> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let root: Vec<u16> = format!("{letter}:\\")
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let (mut free, mut size) = (0u64, 0u64);
    // SAFETY: a NUL-terminated root and a live output.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            root.as_ptr(),
            &mut free,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some((free, size))
}

/// Whether graphics pipelines nothing asked for are passed over for now
/// ([`note_graphics_error`]): until commit left is back over [`RESUME_COMMIT`].
fn defer_warmup() -> bool {
    if !warm::ram_gate_allows() {
        warm::ram_gate_note_refused(1);
        return true;
    }
    if !DEFER_GRAPHICS_WARMUP.load(Ordering::Relaxed) {
        return false;
    }
    let left = commit_left();
    if left.is_some_and(|b| b > RESUME_COMMIT) && DEFER_GRAPHICS_WARMUP.swap(false, Ordering::Relaxed) {
        tracing::info!(
            commit_left_mb = left.unwrap_or(0) >> 20,
            "graphics pipeline memory recovered: speculative graphics compiles resume"
        );
        return false;
    }
    true
}

static OUT_OF_MEMORY_RETRIES: AtomicU64 = AtomicU64::new(0);
const MOST_RETRIES: u32 = 6;

fn retry_frames(tries: u32) -> u64 {
    (30u64 << tries.saturating_sub(1).min(5)).min(600)
}

/// Inline 32-byte ASCII hex pipeline key (16 raw BLAKE3 bytes) stored directly
/// inside [`Pending`] with zero heap allocation per pipeline (~84,000 fewer
/// `<4 KiB` heap blocks).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct InlineKey {
    raw: [u8; 16],
    hex: [u8; 32],
}

impl InlineKey {
    fn from_hash(hash: blake3::Hash) -> Self {
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&hash.as_bytes()[..16]);
        let full_hex = hash.to_hex();
        let mut hex = [0u8; 32];
        hex.copy_from_slice(&full_hex.as_bytes()[..32]);
        Self { raw, hex }
    }

    fn from_raw(raw: [u8; 16]) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut hex = [0u8; 32];
        for (i, byte) in raw.into_iter().enumerate() {
            hex[i * 2] = HEX[usize::from(byte >> 4)];
            hex[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
        }
        Self { raw, hex }
    }

    #[inline]
    fn raw(&self) -> [u8; 16] {
        self.raw
    }

    #[inline]
    fn as_str(&self) -> &str {
        // SAFETY: `hex` holds exclusively ASCII hex digits produced by `blake3::Hash::to_hex`.
        unsafe { std::str::from_utf8_unchecked(&self.hex) }
    }
}

impl std::ops::Deref for InlineKey {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Display for InlineKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lock-free host pipeline slot (1-instruction `Acquire` load on the
/// [`ready`] hot path, matching `OnceLock`), supporting safe deferred release
/// under memory pressure (`LARP_PIPELINES_RELEASE`) via [`GRAVE`] + `host::retire`.
struct Made(AtomicPtr<Option<HostPipeline>>);

impl Made {
    const fn new() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    #[inline]
    fn get(&self) -> Option<&Option<HostPipeline>> {
        let p = self.0.load(Ordering::Acquire);
        // SAFETY: set from a leaked `Box` and freed only after `GRAVE_FRAMES` + GPU retire.
        (!p.is_null()).then(|| unsafe { &*p })
    }

    fn set(&self, v: Option<HostPipeline>) -> Result<(), Option<HostPipeline>> {
        let b = Box::into_raw(Box::new(v));
        if self
            .0
            .compare_exchange(std::ptr::null_mut(), b, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            Ok(())
        } else {
            // SAFETY: `b` was never published.
            Err(*unsafe { Box::from_raw(b) })
        }
    }

    fn take(&self) -> Option<Box<Option<HostPipeline>>> {
        let p = self.0.swap(std::ptr::null_mut(), Ordering::AcqRel);
        // SAFETY: leaked by `set` and claimed exclusively by `swap`.
        (!p.is_null()).then(|| unsafe { Box::from_raw(p) })
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        let p = *self.0.get_mut();
        if !p.is_null() {
            // SAFETY: exclusive `&mut self` drop.
            drop(unsafe { Box::from_raw(p) });
        }
    }
}

/// Per-pipeline completion notifier (`32-tequesta` `1df825a`, GPL-3.0):
/// finishing a pipeline wakes only threads waiting on that specific pipeline
/// instead of thundering-herding every thread waiting on any other pipeline.
struct Completion {
    lock: Mutex<()>,
    done: Condvar,
}

/// Per-draw wait cap aligned with `super::host::runaway::RUNAWAY_HOLD` (30 s,
/// `20-tequila 70a3d42f`): ensures a hung driver PSO compile never freezes the
/// render thread indefinitely.
const DRAW_WAIT_CAP: Duration = super::host::runaway::RUNAWAY_HOLD;

#[inline]
fn draw_wait_timed_out(elapsed: Duration, cap: Duration) -> bool {
    elapsed >= cap
}

impl Completion {
    const fn new() -> Self {
        Self { lock: Mutex::new(()), done: Condvar::new() }
    }

    fn notify(&self) {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.done.notify_all();
    }

    fn wait(&self, started: Instant, budget: Duration, ready: impl FnMut() -> bool) {
        self.wait_with_cap(started, budget, DRAW_WAIT_CAP, ready);
    }

    fn wait_with_cap(&self, started: Instant, budget: Duration, cap: Duration, mut ready: impl FnMut() -> bool) {
        let effective = budget.min(cap);
        let mut held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !ready() {
            let rest = effective.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            held = self.done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Box<[Arc<Shader>]>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    made: Made,
    completion: Completion,
    /// What identifies it across runs (shader containers and state).
    key: InlineKey,
    /// Last frame a draw or dispatch bound this pipeline (`u64::MAX` = never used).
    last_used: AtomicU64,
    /// Monotonic build-commit sequence assigned when `made` is populated (`FN2-P0.9` reverse-LRU).
    made_seq: AtomicU64,
    /// Released under memory pressure (`LARP_PIPELINES_RELEASE`): next draw waits
    /// synchronously for the fast disk-blob reload instead of skipping the draw.
    pressed: AtomicBool,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Present in `used-pipelines.txt` from earlier gameplay: load from its
    /// cached blob and keep resident at boot instead of releasing it.
    keep_resident: AtomicBool,
    /// Deferred by opt-in `LARP_WARM=used|used_only`.
    deferred: AtomicBool,
    /// An in-world wait expired (`01-vodka a40d8cf`): subsequent requests share
    /// the frame budget and leave this compile to background workers.
    slow: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// Latest title frame in which a budgeted wait (`LARP_PIPELINE_WAIT_MS`)
    /// dropped a draw with this pipeline (`NO_DROPPED_FRAME` while never
    /// dropped, `#1642`). Prevents same-frame repeats from escalating to a
    /// full wait while preserving strictly-later-frame `#335` protection.
    dropped_frame: AtomicU64,
    /// A budgeted wait timed out with this pipeline still unmade: subsequent
    /// draws skip re-waiting until workers finish it (`LARP_PIPELINE_REWAIT=1`
    /// restores repeated waiting, `21-foxhound ef0b06b`).
    timed_out: AtomicBool,
    /// True once a live foreground draw/dispatch (`wait_for` / `ready_slow`) is
    /// actively demanding this pipeline, separating live draws from speculative
    /// `family_index` sibling prefetches in `Queue::requested`.
    urgent: AtomicBool,
    /// Frame in which a cold `.nvph` uncached graphics wait expired
    /// (`NO_DROPPED_FRAME` otherwise), allowing one bounded warm recovery
    /// attempt once `cold_dxcache` clears.
    cold_expired_frame: AtomicU64,
    /// Timestamp of the first draw ask when this pipeline was not yet made,
    /// used to cap warm-gameplay async waits so no draw can wait indefinitely.
    first_asked: OnceLock<Instant>,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// The pipeline whose graphics state this one reuses ([`Pending::ab_of`], `W8E-2`).
    state_of: Option<Arc<Pending>>,
    /// Refusals for want of memory, and the frame before which it is not
    /// made again ([`Pending::make`], [`ready`]).
    out_of_memory: AtomicU32,
    retry_at: AtomicU64,
    /// Bounded retry count and `host::now_ms()` backoff deadline for transient
    /// D3D12 driver PSO refusals (`W23A-14`, `48-amer dd1af49`, `GPL-3.0-or-later`).
    /// Copyright (C) 2026 Moriz Brasco (AMER) — GPL-3.0 §7(b) notice preserved.
    retry_count: AtomicU8,
    retry_after_ms: AtomicU64,
    /// Win32 thread ID of the worker currently building this pipeline (0 when none),
    /// so a foreground draw blocking in [`wait_for`] or [`until_made`] can boost a
    /// `THREAD_PRIORITY_LOWEST` background worker and avoid multi-second priority inversion.
    maker_tid: AtomicU32,
    /// Non-opening compute PSO (`04-jaxe` `735b23a`): warmed onto disk at boot
    /// so first dispatch never stalls on cold compile, then released until asked.
    lazy: AtomicBool,
    /// Cached per-pipeline `warm-manifest-v2.bin` scope (rules + active replacements +
    /// quad/rect topology) so unrelated replacement edits leave unaffected entries warm.
    entry_scope: OnceLock<[u8; 16]>,
    /// Whether this pipeline draws once what the title keeps (decoration bake / blend).
    bakes: OnceLock<bool>,
    /// Intentional `left_out` reason (`LARP_LEAVE_OUT`, AMD workarounds,
    /// `glass_resolve`, etc.) separating policy skips from compile failures.
    left_out_reason: OnceLock<&'static str>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// Maximum number of previously-drawn graphics PSOs (plus shader-set siblings)
/// kept resident at boot (`16384` on >= 24 GiB RAM hosts, `12288` on 18..24 GiB,
/// `1500` on <= 16 GiB per `27-cnf-kittygasm f6bfd0d`, or `1500` when NVIDIA's
/// shader heap is at `<= 512 MiB` so boot-warm PSOs do not exhaust the driver
/// heap (`ButterCream#32`/`#34`)).
const NV_SMALL_HEAP_KEEP_USED_CAP: usize = 1_500;

fn default_keep_used_cap_for(ram_bytes: Option<u64>, nv_heap_mb: Option<u32>) -> usize {
    let base = match ram_bytes.map(|b| b >> 30) {
        Some(gib) if gib >= 24 => 16_384,
        Some(gib) if gib >= 18 => 12_288,
        Some(_) => 1_500,
        None => 12_288,
    };
    if nv_heap_mb.is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB) {
        base.min(NV_SMALL_HEAP_KEEP_USED_CAP)
    } else {
        base
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn default_keep_used_cap(ram_bytes: Option<u64>) -> usize {
    default_keep_used_cap_for(ram_bytes, None)
}

fn keep_used_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let ram_bytes = crate::host::total_physical_ram();
        let heap_mb = nv_shader_heap_mb();
        let ram_cap = default_keep_used_cap_for(ram_bytes, None);
        let cap = default_keep_used_cap_for(ram_bytes, heap_mb);
        if cap < ram_cap {
            tracing::info!(
                cap,
                ram_cap,
                nv_shader_heap_mb = heap_mb.unwrap_or(0),
                "pipelines: capping boot-warm resident graphics PSOs for <=512 MiB NVIDIA shader heap (run `larp nv-profile --mb 1024` to lift)"
            );
        }
        cap
    })
}

fn parse_toggle_default_on(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Cycle 9 Lane 2 (`LARP_WARM_DEFER_SIBLINGS`, default ON; `=0` restores
/// promoting unused shader-set siblings into synchronous `HOLD` under
/// `LARP_WARM=used_only`).
fn warm_defer_siblings_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_toggle_default_on(std::env::var("LARP_WARM_DEFER_SIBLINGS").ok().as_deref()))
}

fn should_promote_siblings_in_hold(
    keep_siblings: bool,
    has_used_exact: bool,
    used_only: bool,
    defer_siblings: bool,
) -> bool {
    keep_siblings && has_used_exact && !(used_only && defer_siblings)
}

/// Selects up to `cap` unique keys from `used-pipelines.txt`, optionally
/// restricted to keys in `allowed` (e.g. `recent::keep` rolling `LARP_RECENT_RUNS`
/// filter). Preserves the most-recently-appended (tail) unique keys so recently
/// played combat, explosion, and highway PSOs survive 16 GiB RAM caps instead of
/// dropping arbitrary hex hashes via alphabetical truncation.
fn cap_used_keys_with_filter(
    listed: &str,
    cap: usize,
    allowed: Option<&HashSet<String>>,
) -> (HashSet<String>, usize, usize) {
    let listed = listed.strip_prefix('\u{feff}').unwrap_or(listed);
    let permits = |line: &str| !line.is_empty() && allowed.is_none_or(|set| set.contains(line));
    if cap == 0 {
        let unique: HashSet<&str> = listed.lines().filter(|l| permits(l)).collect();
        let total = unique.len();
        return (HashSet::new(), total, total);
    }
    let mut unique: HashSet<&str> = HashSet::new();
    let mut kept: HashSet<String> = HashSet::new();
    for line in listed.lines().rev().filter(|l| permits(l)) {
        if unique.insert(line) && kept.len() < cap {
            kept.insert(line.to_owned());
        }
    }
    let total = unique.len();
    let dropped = total.saturating_sub(kept.len());
    (kept, total, dropped)
}

#[cfg_attr(not(test), allow(dead_code))]
fn cap_used_keys(listed: &str, cap: usize) -> (HashSet<String>, usize, usize) {
    cap_used_keys_with_filter(listed, cap, None)
}

/// Keys loaded from `used-pipelines.txt` once at startup (filtered by rolling
/// `LARP_RECENT_RUNS` via `super::recent::keep` and capped at `keep_used_cap()`).
fn used_at_start() -> &'static HashSet<String> {
    static USED: OnceLock<HashSet<String>> = OnceLock::new();
    USED.get_or_init(|| {
        let cap = keep_used_cap();
        let (listed, recent_allowed) = match super::blobs::dir() {
            Some(dir) => {
                let _ = std::fs::create_dir_all(dir);
                super::created::seed_missing_lists(dir);
                let raw = std::fs::read_to_string(dir.join("used-pipelines.txt")).unwrap_or_default();
                let all: HashSet<String> = raw
                    .strip_prefix('\u{feff}')
                    .unwrap_or(&raw)
                    .lines()
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned)
                    .collect();
                let allowed = (!all.is_empty()).then(|| super::recent::keep(dir, all));
                (raw, allowed)
            }
            None => (String::new(), None),
        };
        let (set, raw_len, dropped) = cap_used_keys_with_filter(&listed, cap, recent_allowed.as_ref());
        if !set.is_empty() {
            tracing::info!(
                used_keys = set.len(),
                total_on_disk = raw_len,
                cap,
                used_keys_dropped = dropped,
                used_keys_mode = "recency_tail",
                "pipelines: loaded drawn graphics keys for warm residency"
            );
        }
        set
    })
}

/// The card's use, in tenths of its budget, past which no more warm-start
/// graphics pipelines are kept resident: the rest are released to disk and
/// loaded on demand (`60-vodka-rdna` `f48ed06` + `3c740bc`).
///
/// Each kept host pipeline's code lives in card memory outside any pool tracked
/// by `cardmem`, so an ever-growing `used-pipelines.txt` can crowd out streamed
/// world textures on 8-12 GB cards and trigger `0x887A0006` on warm starts.
/// Six tenths leaves streamed world copies a fifth of budget under their 8/10 cap
/// on 8-12 GB cards. On `ultra_low_vram` (`<= 4,608 MiB`, e.g. 3 GiB GTX 970M),
/// boot textures alone hit `~1,556 / 2,564 MiB` (`60.7%`), turning `6/10` into a
/// 20 MiB coin-flip that permanently skips `1,746-2,977` hot `used_keys` PSOs
/// (`-0.8..1.0 FPS`, `3.3-5.1 s` stalls, `+400-550 ms` bursts, `+5..49` drops).
/// Use `9/10` on `ultra_low_vram` (still stops before OOM); override via
/// `LARP_PRELOAD_CARD_TENTHS=1..=10` (`=6` restores the legacy ceiling).
const PRELOAD_CARD_TENTHS: u64 = 6;
const PRELOAD_CARD_TENTHS_ULTRA_LOW: u64 = 9;
const PRELOAD_CARD_SAMPLE_STRIDE: u64 = 32;

fn preload_card_tenths_for(ultra_low_vram: bool, env: Option<&str>) -> u64 {
    if let Some(t) = env.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&t| (1..=10).contains(&t)) {
        return t;
    }
    if ultra_low_vram {
        PRELOAD_CARD_TENTHS_ULTRA_LOW
    } else {
        PRELOAD_CARD_TENTHS
    }
}

fn preload_card_tenths() -> u64 {
    static TENTHS: OnceLock<u64> = OnceLock::new();
    *TENTHS.get_or_init(|| {
        let env = std::env::var("LARP_PRELOAD_CARD_TENTHS").ok();
        let ultra_low_vram = crate::cardmem::cached_figures()
            .or_else(crate::cardmem::figures)
            .is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
        let tenths = preload_card_tenths_for(ultra_low_vram, env.as_deref());
        if ultra_low_vram || env.is_some() {
            tracing::info!(
                tenths,
                ultra_low_vram,
                "pipelines: preload card ceiling configured (LARP_PRELOAD_CARD_TENTHS=1..=10 overrides)"
            );
        }
        tenths
    })
}

/// Whether the card's `(budget, used)` leaves room to keep another warm-start
/// preloaded pipeline resident for the given `tenths` ceiling. With no figures
/// (or an uninitialized zero budget), it does.
fn card_allows_preload_at(card: Option<(u64, u64)>, tenths: u64) -> bool {
    match card {
        Some((budget, used)) if budget > 0 => used <= budget / 10 * tenths,
        _ => true,
    }
}

#[cfg(test)]
fn card_allows_preload(card: Option<(u64, u64)>) -> bool {
    card_allows_preload_at(card, PRELOAD_CARD_TENTHS)
}

struct PreloadCardGuard {
    checks: AtomicU64,
    stopped: AtomicBool,
    skipped: AtomicU64,
}

impl PreloadCardGuard {
    const fn new() -> Self {
        Self {
            checks: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
            skipped: AtomicU64::new(0),
        }
    }

    fn allows(&self, tenths: u64, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            self.skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self.checks.fetch_add(1, Ordering::Relaxed).is_multiple_of(PRELOAD_CARD_SAMPLE_STRIDE) {
            let card = sample();
            if !card_allows_preload_at(card, tenths) {
                if !self.stopped.swap(true, Ordering::Relaxed) {
                    let (budget_mb, used_mb) = card.map_or((0, 0), |(b, u)| (b >> 20, u >> 20));
                    tracing::info!(
                        card_used_mb = used_mb,
                        card_budget_mb = budget_mb,
                        tenths,
                        ceiling_mb = (budget_mb / 10) * tenths,
                        "pipelines: card memory reached the preload ceiling; the remaining preloads load on demand"
                    );
                }
                self.skipped.fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }
        true
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    fn skipped(&self) -> u64 {
        self.skipped.load(Ordering::Relaxed)
    }
}

static PRELOAD_CARD: PreloadCardGuard = PreloadCardGuard::new();

fn preload_card_allows() -> bool {
    PRELOAD_CARD.allows(preload_card_tenths(), || crate::cardmem::figures().map(|f| (f.budget, f.used)))
}

fn should_keep_resident(key: &str, computes: bool) -> bool {
    !computes && used_at_start().contains(key)
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let key = inline_key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        Self::build_with_key(shaders, graphics, key)
    }

    /// Constructs a [`Pending`] reusing a precomputed 16-byte pipeline key from
    /// `created-pipelines.idx` (avoids re-formatting and BLAKE3-hashing graphics
    /// state + shader hashes for every listed pipeline at boot).
    pub(crate) fn new_with_key(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        raw_key: [u8; 16],
    ) -> Pending {
        Self::build_with_key(shaders, graphics, InlineKey::from_raw(raw_key))
    }

    fn build_with_key(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        key: InlineKey,
    ) -> Pending {
        let computes = matches!(shaders.as_slice(), [only] if only.stage == "compute");
        let keep_resident = should_keep_resident(&key, computes);
        Pending {
            shaders: shaders.into_boxed_slice(),
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: Made::new(),
            completion: Completion::new(),
            key,
            last_used: AtomicU64::new(u64::MAX),
            made_seq: AtomicU64::new(0),
            pressed: AtomicBool::new(false),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            keep_resident: AtomicBool::new(keep_resident),
            deferred: AtomicBool::new(false),
            slow: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            timed_out: AtomicBool::new(false),
            urgent: AtomicBool::new(false),
            cold_expired_frame: AtomicU64::new(NO_DROPPED_FRAME),
            first_asked: OnceLock::new(),
            base: None,
            state_of: None,
            out_of_memory: AtomicU32::new(0),
            retry_at: AtomicU64::new(0),
            retry_count: AtomicU8::new(0),
            retry_after_ms: AtomicU64::new(0),
            maker_tid: AtomicU32::new(0),
            lazy: AtomicBool::new(false),
            entry_scope: OnceLock::new(),
            bakes: OnceLock::new(),
            left_out_reason: OnceLock::new(),
        }
    }

    pub(crate) fn shaders(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        let key = quad_key(&base.key);
        let keep_resident = should_keep_resident(&key, false);
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: Made::new(),
            completion: Completion::new(),
            key,
            last_used: AtomicU64::new(u64::MAX),
            made_seq: AtomicU64::new(0),
            pressed: AtomicBool::new(false),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            keep_resident: AtomicBool::new(keep_resident),
            deferred: AtomicBool::new(false),
            slow: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            timed_out: AtomicBool::new(false),
            urgent: AtomicBool::new(false),
            cold_expired_frame: AtomicU64::new(NO_DROPPED_FRAME),
            first_asked: OnceLock::new(),
            base: Some(base.clone()),
            state_of: None,
            out_of_memory: AtomicU32::new(0),
            retry_at: AtomicU64::new(0),
            retry_count: AtomicU8::new(0),
            retry_after_ms: AtomicU64::new(0),
            maker_tid: AtomicU32::new(0),
            lazy: AtomicBool::new(false),
            entry_scope: OnceLock::new(),
            bakes: OnceLock::new(),
            left_out_reason: OnceLock::new(),
        }
    }

    /// What the A/B variant of `base`'s host pipeline is made from (`crate::host::shader_ab`, `W8E-2`).
    pub(crate) fn ab_of(base: &Arc<Pending>, shaders: Vec<Arc<Shader>>) -> Pending {
        let key = ab_key(&base.key);
        Pending {
            shaders: shaders.into_boxed_slice(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: Made::new(),
            completion: Completion::new(),
            key,
            last_used: AtomicU64::new(u64::MAX),
            made_seq: AtomicU64::new(0),
            pressed: AtomicBool::new(false),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            keep_resident: AtomicBool::new(false),
            deferred: AtomicBool::new(false),
            slow: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(NO_DROPPED_FRAME),
            timed_out: AtomicBool::new(false),
            urgent: AtomicBool::new(false),
            cold_expired_frame: AtomicU64::new(NO_DROPPED_FRAME),
            first_asked: OnceLock::new(),
            base: None,
            state_of: Some(base.clone()),
            out_of_memory: AtomicU32::new(0),
            retry_at: AtomicU64::new(0),
            retry_count: AtomicU8::new(0),
            retry_after_ms: AtomicU64::new(0),
            maker_tid: AtomicU32::new(0),
            lazy: AtomicBool::new(false),
            entry_scope: OnceLock::new(),
            bakes: OnceLock::new(),
            left_out_reason: OnceLock::new(),
        }
    }

    /// Intentional `left_out` reason, if this pipeline was skipped by policy
    /// rather than failing to translate or compile.
    #[cfg_attr(not(any(feature = "diagnostics", test)), allow(dead_code))]
    pub(crate) fn is_left_out(&self) -> Option<&'static str> {
        self.left_out_reason.get().copied()
    }

    fn mark_left_out(&self, why: &'static str) {
        let _ = self.left_out_reason.set(why);
        let left_out_hits = LEFT_OUT_HITS.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            pipeline = %self.key,
            reason = why,
            left_out_hits,
            "pipeline: left out"
        );
        let _ = self.made.set(None);
        self.completion.notify();
    }

    /// Whether a draw or dispatch asked for this pipeline (`drivercomp::admit`).
    fn demand(&self) -> super::drivercomp::Demand<'_> {
        super::drivercomp::Demand(&self.asked)
    }

    /// Whether any stage of this pipeline belongs to the culling chain (`cullfirst`).
    fn culls(&self) -> bool {
        self.shaders.iter().any(|s| s.cull) && crate::cullfirst::on()
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        self.key.as_str()
    }

    /// Raw 16-byte form of [`Self::key`] (no hex decoding).
    #[inline]
    fn key_raw(&self) -> [u8; 16] {
        self.key.raw()
    }

    /// Still waiting in the bulk queue ([`QUEUED`]): not promoted, claimed, or made.
    #[inline]
    fn is_queued(&self) -> bool {
        self.queue_state.load(Ordering::Relaxed) == QUEUED
    }

    /// Per-pipeline scope for `warm-manifest-v2.bin`: hashes each stage's shader
    /// rules + active replacement identity, quad-mask flag, and topology.
    pub(crate) fn entry_scope(&self) -> [u8; 16] {
        *self.entry_scope.get_or_init(|| {
            let graphics = self.base.as_deref().unwrap_or(self).graphics.as_deref();
            entry_scope_for(&self.shaders, graphics, self.base.is_some())
        })
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    ///
    /// A panic in the making (the translator's or ours) is caught here
    /// (`47-clancy-larp` / `LumeGX 5a31cc3`, GPL-3.0-or-later): the pipeline
    /// stands as not made, its waiters are woken via `self.completion`, and
    /// the worker continues with the next job instead of hanging draw threads.
    fn make(&self) {
        self.guarded(|| self.make_unguarded());
    }

    /// Runs `make`, catching any panic so waiters never hang indefinitely.
    fn guarded(&self, make: impl FnOnce()) {
        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)) {
            self.panicked(panic.as_ref());
        }
    }

    /// After a panic out of [`Pending::make_unguarded`]: answers the pipeline
    /// with `None` (unless already answered), clears thread-local description
    /// state, and wakes all threads waiting on this pipeline.
    fn panicked(&self, panic: &(dyn std::any::Any + Send)) {
        let why = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("(no message)");
        forget_described();
        let answered_now = self.made.set(None).is_ok();
        self.completion.notify();
        tracing::error!(
            pipeline = %self.key,
            shaders = ?self.shaders,
            answered_now,
            why,
            "pipeline: making it panicked; it stands as not made"
        );
    }

    fn make_unguarded(&self) {
        if self.made.get().is_some() {
            return;
        }
        // The driver's compiler crashed on this pipeline before: never made.
        if is_bad_key(&self.key) || crashed::is_listed(&self.key) {
            SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                pipeline = %self.key,
                shaders = ?self.shaders,
                "pipeline: not made, the driver's compiler crashed on it before (LARP_WARM_BAD=0: the list is unread)"
            );
            let _ = self.made.set(None);
            self.completion.notify();
            return;
        }
        if let Some(why) = left_out(&self.shaders) {
            self.mark_left_out(why);
            return;
        }
        let _making = CurrentPipelineGuard::enter(self.key.as_str());
        let cached_on_disk = has_blob(self);
        let host = || {
            // Pre-translate shaders BEFORE entering `drivercomp::admit` so no thread
            // holds a driver compilation slot while waiting on another thread's translation.
            // On uncached compiles (`!cached_on_disk`), pin deduplicated `Arc<[u8]>` stage
            // DXIL buffers via `STAGE_DXIL_INTERNER` (`WL-A07`) so concurrent workers
            // compiling sibling/evicted stages share one RAM copy.
            let is_quad = self.base.is_some();
            let mesh_emul = crate::legacy::compat().mesh_emul;
            let replay_opt = warm_replay_opt_enabled();
            let hold_translate_t0 = HOLD.load(Ordering::Relaxed).then(Instant::now);
            let mut stage_dxil_pins: Vec<Arc<[u8]>> = Vec::new();
            for s in &self.shaders {
                if should_skip_pretranslate_stage(s.stage, mesh_emul, replay_opt) {
                    continue;
                }
                let translated = if is_quad && s.stage == "pixel" {
                    s.quad_translated()
                } else {
                    s.translated()
                };
                if !cached_on_disk
                    && let Some(t) = translated
                    && let Some(pin) = intern_stage_dxil_from_translated(t)
                {
                    stage_dxil_pins.push(pin);
                }
            }
            if let Some(t0) = hold_translate_t0 {
                HOLD_TRANSLATE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let _admit = super::drivercomp::admit(self.demand());
            let _in_flight = InFlight::begin(&self.key, &self.shaders, cached_on_disk);
            let _runaway = super::host::runaway::begin(
                self.key.to_string(),
                format!("{:?}", self.shaders),
                crate::host::private_bytes(),
            );
            let hold_host_t0 = HOLD.load(Ordering::Relaxed).then(Instant::now);
            let made = crashed::guard_making(&self.key, &self.shaders, || match &self.base {
                None => {
                    let graphics = self
                        .graphics
                        .as_deref()
                        .or_else(|| self.state_of.as_ref()?.graphics.as_deref());
                    HostPipeline::new(&self.shaders, graphics, false)
                }
                Some(base) => {
                    let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                    if let Some(p) = &made {
                        tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_made(p.quad_stage);
                    }
                    made
                }
            });
            drop(stage_dxil_pins);
            if let Some(t0) = hold_host_t0 {
                HOLD_HOST_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            made
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk` / `super::manifest`).
        OUT_OF_MEMORY.set(false);
        let offline = OFFLINE_PRECOMPILE.load(Ordering::Relaxed);
        let resident = !offline && self.keep_resident.load(Ordering::Relaxed) && preload_card_allows();
        let lazy = self.lazy.load(Ordering::Relaxed);
        let retain_compute = self.computes() && !lazy;
        let warming = !retain_compute && !resident && self.asked.load(Ordering::Relaxed) == u64::MAX;
        let defer = warming
            && !offline
            && (defer_warmup()
                || super::host::runaway::hold_active()
                || super::host::runaway::should_skip_warm(&self.key));
        let scope = self.entry_scope();
        let expected = if warming && !defer { super::manifest::expected(&self.key, scope) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming && !defer,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::has_blob_on_disk),
        );
        let manifest_skip = decision == super::manifest::Warm::Skip;
        let skip = defer || manifest_skip;
        let late_t0 = gameplay_live().then(Instant::now);
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                if made.is_some() || passed {
                    super::manifest::note(&self.key, scope, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                let passed = passed || (warming && made.is_none() && DEFER_GRAPHICS_WARMUP.load(Ordering::Relaxed));
                (made, passed)
            },
            || {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
                if !asked {
                    self.warmed.store(true, Ordering::Relaxed);
                    self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                }
                !asked
            },
            || {
                forget_described();
                let (made, _) = super::blobs::unless_on_disk(false, host);
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note(&self.key, scope, name, super::samplers::take_run_own());
                }
                made
            },
        );
        if warmed.is_none() {
            if !defer {
                super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
            }
            if manifest_skip {
                super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
            }
            self.completion.notify();
            return;
        }
        let made = warmed.unwrap();
        if let Some(t0) = late_t0 {
            let elapsed = t0.elapsed();
            let from_blob = super::blobs::last_loaded();
            note_blob_load_for_stale_cache(from_blob, elapsed);
            if should_log_late_compile(true, elapsed, from_blob) {
                tracing::info!(
                    pipeline = %self.key,
                    stage = %late_compile_stage(&self.shaders),
                    hashes = %late_compile_hashes(&self.shaders),
                    elapsed_ms = format_args!("{:.2}", elapsed.as_secs_f64() * 1e3),
                    source = late_compile_source(cached_on_disk, from_blob),
                    on_demand = self.asked.load(Ordering::Relaxed) != u64::MAX,
                    made_here = !on_worker(),
                    ok = made.is_some(),
                    "pipeline: late in-world compile"
                );
            }
        }
        if made.is_none() && OUT_OF_MEMORY.take() && self.out_of_memory.load(Ordering::Relaxed) < MOST_RETRIES {
            let tries = self.out_of_memory.fetch_add(1, Ordering::Relaxed) + 1;
            let wait = retry_frames(tries);
            self.retry_at.store(crate::frame::current() + wait, Ordering::Relaxed);
            {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
            if OUT_OF_MEMORY_RETRIES.fetch_add(1, Ordering::Relaxed) < 16 || tries.is_power_of_two() {
                tracing::warn!(
                    pipeline = %self.key,
                    tries,
                    retry_in_frames = wait,
                    "pipeline: refused for want of memory, to be made again"
                );
            }
            self.completion.notify();
            return;
        }
        if made.is_none() && super::host::take_transient_driver_refusal() && self.schedule_driver_retry() {
            self.completion.notify();
            return;
        }
        if made.is_some() {
            self.retry_after_ms.store(0, Ordering::Release);
        }
        if self.out_of_memory.load(Ordering::Relaxed) != 0 && made.is_some() {
            tracing::info!(
                pipeline = %self.key,
                tries = self.out_of_memory.load(Ordering::Relaxed),
                "pipeline: made after refusals for want of memory"
            );
        }
        if made.is_some() {
            super::opening::note_d3dscache_warm(self.key_raw());
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            super::host::suspects::note_compiled(self.key.to_string(), now_secs);
        }
        let compute = made.is_some() && self.computes() && !self.lazy.load(Ordering::Relaxed);
        let retain_compute = compute;
        let resident_keep = resident && !PRELOAD_CARD.is_stopped();
        let keep = !offline
            && (made.is_none() || retain_compute || resident_keep || {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
                if !asked {
                    self.warmed.store(true, Ordering::Relaxed);
                    self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                }
                asked
            });
        if keep {
            let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            if made.is_some() {
                self.made_seq.store(MADE_SEQ.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
            }
            let _ = self.made.set(made);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            release_warm_pipeline(made);
        }
        self.completion.notify();
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// True while this pipeline is cooling down after a transient driver refusal.
    #[inline]
    fn in_driver_backoff(&self, now_ms: u64) -> bool {
        let until = self.retry_after_ms.load(Ordering::Acquire);
        until != 0 && now_ms < until
    }

    /// Re-arms this pipeline for bounded backoff retry (`1000, 2000, 4000, 8000` ms).
    fn schedule_driver_retry(&self) -> bool {
        const MAX_DRIVER_RETRIES: u8 = 4;
        let attempt = self.retry_count.fetch_add(1, Ordering::AcqRel);
        if attempt >= MAX_DRIVER_RETRIES {
            self.retry_after_ms.store(0, Ordering::Release);
            return false;
        }
        let delay_ms = driver_retry_delay_ms(attempt);
        let until = crate::host::now_ms().saturating_add(delay_ms);
        {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            self.retry_after_ms.store(until, Ordering::Release);
            self.queue_state.store(NOT_QUEUED, Ordering::Release);
        }
        tracing::warn!(
            pipeline = %self.key,
            attempt = attempt + 1,
            max_retries = MAX_DRIVER_RETRIES,
            delay_ms,
            "pipeline: driver refused PSO; scheduled bounded backoff retry"
        );
        true
    }

    /// Refused for want of memory and not queued again yet: nothing is
    /// making it, so a wait for it ends.
    fn backed_off(&self) -> bool {
        self.made.get().is_none()
            && self.queue_state.load(Ordering::Relaxed) == NOT_QUEUED
            && (self.out_of_memory.load(Ordering::Relaxed) != 0
                || self.in_driver_backoff(crate::host::now_ms()))
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(&*self.shaders, [only] if only.stage == "compute")
    }

    /// Identity keys of this pipeline's shader stages (for `#4434` cold-start
    /// compile dedup): shared shader pointer, plus bit 0 for a quad-mask
    /// variant's pixel stage (`larpcity/larp` `#4434` parity).
    fn stage_keys(&self) -> impl Iterator<Item = usize> + '_ {
        let quad = self.base.is_some();
        self.base
            .as_deref()
            .unwrap_or(self)
            .shaders
            .iter()
            .map(move |s| Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel"))
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes() || self.bakes()
    }

    /// Whether it draws something once that the title then keeps: a hash in
    /// [`crate::draw::BAKE_PIXEL_SHADERS`], or any `PS_BakeDecorations_*` /
    /// `PS_DecorationBlend_*` pixel shader matched by container name (`W37-A23(c)`,
    /// adapted from `47-clancy-larp @ 45a05dbc`). Cached once per `Pending`.
    fn bakes(&self) -> bool {
        *self.bakes.get_or_init(|| {
            self.shaders.iter().any(|s| {
                crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
                    || (s.stage == "pixel"
                        && decorates(&s.container.get(crate::memman::Kind::Container)))
            })
        })
    }

    /// Graphics state for this pipeline, following quad-mask and A/B variants back to
    /// their base pipeline's state.
    fn graphics_state(&self) -> Option<&GraphicsState> {
        self.graphics
            .as_deref()
            .or_else(|| self.base.as_deref().and_then(|b| b.graphics.as_deref()))
            .or_else(|| self.state_of.as_deref().and_then(|b| b.graphics.as_deref()))
    }

    /// Depth-tested world geometry or depth-only shadow PSO that can compile
    /// asynchronously during warm gameplay without breaking fullscreen lighting
    /// or one-time persistent caches.
    fn is_async_geometry(&self) -> bool {
        !self.lasting()
            && self.graphics_state().is_some_and(GraphicsState::is_depth_tested_geometry)
    }

    /// Depth-tested graphics PSO with `DepthWriteMask == ZERO` (transparent VFX,
    /// explosions, smoke, fire, decals) that still uses a real depth buffer and
    /// is therefore distinct from fullscreen no-depth lighting/post-process passes.
    fn is_depth_tested_no_write(&self) -> bool {
        if self.lasting() {
            return false;
        }
        let Some(g) = self.graphics_state() else {
            return false;
        };
        if g.is_depth_tested_geometry() {
            return false;
        }
        let (raster, _) = g.host_raster(false);
        g.with_described_raster(raster, false, false, is_depth_tested_from_desc)
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                let c = s.container.get(crate::memman::Kind::Container);
                format!("{} {} {}", s.stage, s.hash, entry_name(&c).unwrap_or("?"))
            })
            .collect();
        named.join(", ")
    }
}

/// Whether a pixel shader container draws character decorations (`PS_BakeDecorations_*`
/// or `PS_DecorationBlend_*`) based on the compiler name embedded in the container.
fn decorates(container: &[u8]) -> bool {
    [&b"PS_BakeDecorations_"[..], b"PS_DecorationBlend_"]
        .into_iter()
        .any(|name| container.windows(name.len()).any(|w| w == name))
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None` if
/// it was passed over for its blob and released.
fn warm_or_make<T>(
    skip: bool,
    describe: impl FnOnce() -> (Option<T>, bool),
    release: impl FnOnce() -> bool,
    host: impl FnOnce() -> Option<T>,
) -> Option<Option<T>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if !passed {
        return Some(made);
    }
    if release() {
        return None;
    }
    Some(host())
}

/// Clears this thread's last pipeline blob name and run-own sampler flag before
/// describing a new pipeline for the warm manifest.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
fn inline_key_of<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone,
    graphics: Option<&GraphicsState>,
) -> InlineKey {
    if let Some(g) = graphics {
        return InlineKey::from_hash(g.key_hash_with_shaders(shaders));
    }
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    InlineKey::from_hash(key.finalize())
}

#[cfg(test)]
pub(crate) fn key_of<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone,
    graphics: Option<&GraphicsState>,
) -> String {
    inline_key_of(shaders, graphics).as_str().to_owned()
}

/// Raw 16-byte form of [`inline_key_of`] without allocating a `String`.
pub(crate) fn key_bytes_of<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone,
    graphics: Option<&GraphicsState>,
) -> [u8; 16] {
    inline_key_of(shaders, graphics).raw()
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its intentional
/// `left_out` reason, its shaders that do not translate, else "refused" or
/// "being made"; `None` if it has one.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            if let Some(reason) = p.is_left_out() {
                return Some(format!("left out ({reason})"));
            }
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Graphics pipelines kept for the draws that asked for them, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// On native NVIDIA 610.74, Present drains completed shader jobs while holding
/// the driver's manager lock while `CShader::FinalRelease` takes the job first
/// (`02-larpcity 86b6f70cb`, `W15A-2`). Serializes unclaimed warm PSO destruction
/// against both DXGI Present paths without slowing parallel creation.
struct ReleaseTurn {
    busy: Mutex<bool>,
    waiting: AtomicU64,
    free: Condvar,
}

impl ReleaseTurn {
    const fn new() -> Self {
        Self { busy: Mutex::new(false), waiting: AtomicU64::new(0), free: Condvar::new() }
    }

    fn reserve(&self) -> ReleaseGuard<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        if *busy {
            self.waiting.fetch_add(1, Ordering::Relaxed);
            while *busy {
                busy = self.free.wait(busy).unwrap_or_else(|e| e.into_inner());
            }
            self.waiting.fetch_sub(1, Ordering::Relaxed);
        }
        *busy = true;
        ReleaseGuard(self)
    }
}

struct ReleaseGuard<'a>(&'a ReleaseTurn);

impl Drop for ReleaseGuard<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.free.notify_one();
    }
}

pub(crate) struct WarmPipelineRelease(Option<ReleaseTurn>);

impl WarmPipelineRelease {
    pub(crate) fn for_driver(nvidia: Option<u32>) -> Self {
        Self((nvidia == Some(61_074)).then(ReleaseTurn::new))
    }

    pub(crate) fn present<R>(&self, call: impl FnOnce() -> R) -> R {
        let _turn = self.0.as_ref().map(ReleaseTurn::reserve);
        call()
    }

    pub(crate) fn release<T>(&self, pipeline: T) {
        let _turn = self.0.as_ref().map(ReleaseTurn::reserve);
        drop(pipeline);
    }
}

static WARM_RELEASE: OnceLock<WarmPipelineRelease> = OnceLock::new();

/// Call once from `host::create` with `host.nvidia_driver_version()`.
pub(crate) fn init_warm_pipeline_release(nvidia_driver: Option<u32>) {
    let _ = WARM_RELEASE.set(WarmPipelineRelease::for_driver(nvidia_driver));
}

/// Wrap both DXGI Present paths in `host.rs` (`W15A-2`, `02-larpcity 86b6f70cb`).
pub(crate) fn warm_pipeline_present<R>(call: impl FnOnce() -> R) -> R {
    match WARM_RELEASE.get() {
        Some(gate) => gate.present(call),
        None => call(),
    }
}

pub(crate) fn release_warm_pipeline<T>(pipeline: T) {
    match WARM_RELEASE.get() {
        Some(gate) => gate.release(pipeline),
        None => drop(pipeline),
    }
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Separate file from `WARM_BAD_FILE` so runaway 2-strike persistence never
/// overwrites driver-crash or Tier-B OOM entries (`Q-2.2`).
const WARM_RUNAWAY_FILE: &str = "warm-runaway.txt";

/// True while `p` is queued or compiling and has not finished yet (`W22A-19(c)`).
#[inline]
pub(crate) fn is_on_its_way(p: &Arc<Pending>) -> bool {
    p.made.get().is_none()
        && (p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
            || p.asked.load(Ordering::Relaxed) != u64::MAX)
}

/// Polls active compiles for runaway wall-time / commit growth and persists
/// 2-strike quarantined keys to `warm-runaway.txt` (`Q-2.2`).
pub(crate) fn check_runaway_compiles() {
    let newly_bad = super::host::runaway::check_active(Instant::now(), crate::host::private_bytes());
    if !newly_bad.is_empty()
        && let Some(dir) = super::blobs::dir()
        && let Err(err) = super::host::runaway::save_warm_bad_file(&dir.join(WARM_RUNAWAY_FILE))
    {
        tracing::warn!(error = %err, "pipeline: failed to save warm-runaway.txt");
    }
}

/// Sentinel for [`Pending::dropped_frame`] when no budgeted wait has missed yet (`#1642`).
const NO_DROPPED_FRAME: u64 = u64::MAX;

/// Latest title frame in which a budgeted wait (`LARP_PIPELINE_WAIT_MS`)
/// dropped a draw with this pipeline (`NO_DROPPED_FRAME` while never dropped).
/// Monotonic CAS (`fetch_update`) prevents out-of-order concurrent misses from
/// regressing the marker while keeping cross-frame `#335` protection intact.
fn record_budget_miss(dropped_frame: &AtomicU64, frame: u64) {
    let recorded = frame.min(NO_DROPPED_FRAME - 1);
    let _ = dropped_frame.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur == NO_DROPPED_FRAME || recorded > cur {
            Some(recorded)
        } else {
            None
        }
    });
}

/// Non-blocking peek of `p`'s host pipeline: returns `Some` only if already
/// made, without queuing, waiting, or updating drop state (`#1642`).
#[inline]
pub(crate) fn peek(p: &Pending) -> Option<&HostPipeline> {
    p.made.get()?.as_ref()
}

/// Non-blocking A/B variant fetch (`42-yotikz 3785751`, `W8E-2`): returns the
/// compiled `~b` pipeline if already ready, else queues it ahead of background
/// work without blocking the frame (the frame runs the A pipeline meanwhile).
pub(crate) fn ab_ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.made.get().is_none() {
        let frame = crate::frame::current();
        let _ = p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
        if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED {
            start(p, REQUESTED);
        }
        return None;
    }
    let made = p.made.get()?.as_ref()?;
    let frame = crate::frame::current();
    if p.last_used.load(Ordering::Relaxed) != frame {
        p.last_used.store(frame, Ordering::Relaxed);
    }
    Some(made)
}

/// Maximum PSOs queued per shader hash and per streamed chunk call during
/// `prewarm_for_hashes` so shared uber-shaders never flood compile workers.
const MAX_STREAM_PREWARM_PER_HASH: usize = 32;
const MAX_STREAM_PREWARM_PER_CALL: usize = 64;
/// Adaptive demand-load sibling PSO lookahead window (`WL-A07`, clean-room):
/// 64 on tight-RAM/VRAM hosts, scaling to 128 on roomy systems to absorb
/// interior shader-family bursts without stall spikes.
const DEMAND_LOOKAHEAD_MIN: usize = 64;
const DEMAND_LOOKAHEAD_MAX: usize = 128;
const DEMAND_LOOKAHEAD_ROOMY_RAM: u64 = 8 << 30;
/// Bounded cap on extra resident graphics PSOs promoted by predictive stream-ahead
/// prewarming so roaming across the entire map never overflows VRAM or driver heaps.
const STREAM_PREWARM_RESIDENT_CAP: u64 = 1_024;
const STREAM_PREWARM_MIN_FREE_RAM: u64 = 3 << 30;

static STREAM_PREWARM_CHUNKS: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_HASHES: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_QUEUED: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_RESIDENT: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_SKIPPED_BUDGET: AtomicU64 = AtomicU64::new(0);
static STREAM_PREWARM_LAST_LOG: AtomicU64 = AtomicU64::new(0);
static DEMAND_SIBLINGS_PRELOADED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn demand_sibling_lookahead_for(avail_ram: Option<u64>, tight_vram: bool) -> usize {
    if !tight_vram && avail_ram.is_none_or(|avail| avail >= DEMAND_LOOKAHEAD_ROOMY_RAM) {
        DEMAND_LOOKAHEAD_MAX
    } else {
        DEMAND_LOOKAHEAD_MIN
    }
}

fn demand_sibling_lookahead() -> usize {
    demand_sibling_lookahead_for(
        crate::host::available_physical_ram(),
        crate::cardmem::mid_or_low_vram()
            || nv_shader_heap_mb().is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamPrewarmAction {
    /// Do not queue (already cached on disk with no resident budget, or missing required blob).
    Skip,
    /// Promote `keep_resident` / clear `lazy` so `Pending::make()` actually loads & keeps `p.made`
    /// instead of hitting `manifest_skip` / releasing immediately.
    QueueResident,
    /// Resident budget full on an uncached PSO: still compile to disk ahead of frustum entry.
    QueueDiskWarm,
}

#[inline]
fn classify_stream_prewarm_action(
    is_compute: bool,
    is_lazy: bool,
    has_blob: bool,
    already_resident: bool,
    allow_resident: bool,
    require_blob: bool,
) -> StreamPrewarmAction {
    if require_blob && !has_blob {
        return StreamPrewarmAction::Skip;
    }
    if already_resident {
        return StreamPrewarmAction::QueueResident;
    }
    if is_compute {
        if has_blob {
            if is_lazy && !allow_resident {
                StreamPrewarmAction::Skip
            } else {
                StreamPrewarmAction::QueueResident
            }
        } else if allow_resident {
            StreamPrewarmAction::QueueResident
        } else {
            StreamPrewarmAction::QueueDiskWarm
        }
    } else if has_blob {
        // Without `keep_resident = true`, `Pending::make()` treats an unasked graphics
        // PSO with an existing disk blob as `warming=true` and `manifest_skip`s it (no-op).
        if allow_resident {
            StreamPrewarmAction::QueueResident
        } else {
            StreamPrewarmAction::Skip
        }
    } else if allow_resident {
        StreamPrewarmAction::QueueResident
    } else {
        StreamPrewarmAction::QueueDiskWarm
    }
}

#[inline]
fn stream_prewarm_can_keep_resident_for(
    offline: bool,
    card_stopped: bool,
    card_allows: bool,
    nv_heap_mb: Option<u32>,
    avail_ram: Option<u64>,
    current_resident: u64,
) -> bool {
    if offline
        || card_stopped
        || !card_allows
        || nv_heap_mb.is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB)
        || avail_ram.is_some_and(|avail| avail < STREAM_PREWARM_MIN_FREE_RAM)
    {
        return false;
    }
    current_resident < STREAM_PREWARM_RESIDENT_CAP
}

fn stream_prewarm_can_keep_resident() -> bool {
    stream_prewarm_can_keep_resident_for(
        OFFLINE_PRECOMPILE.load(Ordering::Relaxed),
        PRELOAD_CARD.is_stopped(),
        preload_card_allows(),
        nv_shader_heap_mb(),
        crate::host::available_physical_ram(),
        STREAM_PREWARM_RESIDENT.load(Ordering::Relaxed),
    )
}

fn try_reserve_stream_prewarm_resident() -> bool {
    STREAM_PREWARM_RESIDENT
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            (cur < STREAM_PREWARM_RESIDENT_CAP).then_some(cur + 1)
        })
        .is_ok()
}

/// Validates and prepares a candidate PSO for stream-ahead queuing so `Pending::make()`
/// genuinely loads cached blobs into `p.made` (avoiding `manifest_skip` no-ops) while
/// respecting VRAM, RAM, and NVIDIA `<= 512 MiB` shader-heap limits.
fn prepare_stream_prewarm_candidate(p: &Pending, require_blob: bool) -> bool {
    if p.made.get().is_some()
        || p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
        || p.shaders.is_empty()
        || is_bad_key(p.key())
        || crashed::is_listed(p.key())
        || super::skipped_shader(&p.shaders).is_some()
    {
        return false;
    }
    let blob = has_blob(p);
    let is_compute = p.computes();
    let is_lazy = p.lazy.load(Ordering::Relaxed);
    let already_resident = if is_compute {
        !is_lazy
    } else {
        p.keep_resident.load(Ordering::Relaxed)
    };
    let allow_resident = already_resident || stream_prewarm_can_keep_resident();
    match classify_stream_prewarm_action(
        is_compute,
        is_lazy,
        blob,
        already_resident,
        allow_resident,
        require_blob,
    ) {
        StreamPrewarmAction::Skip => {
            if blob && !already_resident && !allow_resident {
                STREAM_PREWARM_SKIPPED_BUDGET.fetch_add(1, Ordering::Relaxed);
            }
            false
        }
        StreamPrewarmAction::QueueResident => {
            if !is_compute && !already_resident {
                if try_reserve_stream_prewarm_resident() {
                    p.keep_resident.store(true, Ordering::Relaxed);
                } else {
                    STREAM_PREWARM_SKIPPED_BUDGET.fetch_add(1, Ordering::Relaxed);
                    if blob || require_blob {
                        return false;
                    }
                }
            } else if is_compute && is_lazy {
                p.lazy.store(false, Ordering::Relaxed);
            }
            p.warmed.store(false, Ordering::Relaxed);
            p.deferred.store(false, Ordering::Relaxed);
            true
        }
        StreamPrewarmAction::QueueDiskWarm => {
            p.warmed.store(false, Ordering::Relaxed);
            p.deferred.store(false, Ordering::Relaxed);
            true
        }
    }
}

/// Lightweight byte-offset catalog installed once during `listed()` so predictive
/// stream-prewarm can materialize un-warmed PSOs missing from `SHARED` (especially
/// under `LARP_WARM=used_only`) via bounded `seek_read` without keeping any Windows
/// file mapping open across `created::save()`.
struct StreamPrewarmCatalog {
    pipes_path: Arc<std::path::Path>,
    shaders_path: Arc<std::path::Path>,
    pipe_offsets: crate::host::FastMap<[u8; 16], (u64, u32)>,
    shader_offsets: crate::host::FastMap<u64, ([u8; 32], u64, u32, bool)>,
}

static STREAM_PREWARM_CATALOG: OnceLock<StreamPrewarmCatalog> = OnceLock::new();

fn install_stream_prewarm_catalog(
    pipes_path: Option<Arc<std::path::Path>>,
    shaders_path: Option<Arc<std::path::Path>>,
    pipe_idx: &super::created::PipelineIndex,
    shd_idx: &super::created::ShaderIndex,
) {
    let (Some(pipes_path), Some(shaders_path)) = (pipes_path, shaders_path) else {
        return;
    };
    if pipe_idx.entries.is_empty() || shd_idx.entries.is_empty() {
        return;
    }
    let mut pipe_offsets =
        crate::host::FastMap::with_capacity_and_hasher(pipe_idx.entries.len(), Default::default());
    for e in &pipe_idx.entries {
        pipe_offsets.entry(e.pipeline_key).or_insert((e.offset, e.len));
    }
    let mut shader_offsets =
        crate::host::FastMap::with_capacity_and_hasher(shd_idx.entries.len(), Default::default());
    for e in &shd_idx.entries {
        shader_offsets
            .entry(e.short_hash)
            .or_insert((e.full_blake3, e.offset, e.len, e.is_cull_pixel()));
    }
    let pipes_n = pipe_offsets.len();
    let shaders_n = shader_offsets.len();
    if STREAM_PREWARM_CATALOG
        .set(StreamPrewarmCatalog { pipes_path, shaders_path, pipe_offsets, shader_offsets })
        .is_ok()
    {
        tracing::debug!(
            pipes = pipes_n,
            shaders = shaders_n,
            "pipelines: stream_prewarm byte-offset catalog installed (zero open mappings)"
        );
    }
}

fn seek_read_exact(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> bool {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        match file.seek_read(&mut buf[done..], offset + done as u64) {
            Ok(0) | Err(_) => return false,
            Ok(n) => done += n,
        }
    }
    true
}

/// Materializes un-warmed catalog PSOs for `keys` via targeted `seek_read`s against
/// `created-pipelines.bin` + `created-shaders.bin` (never holds open file mappings).
fn materialize_catalog_keys(catalog: &StreamPrewarmCatalog, keys: &[[u8; 16]]) -> Vec<Pending> {
    if keys.is_empty() {
        return Vec::new();
    }
    let Ok(pipe_file) = std::fs::File::open(&catalog.pipes_path) else {
        return Vec::new();
    };
    let Ok(shd_file) = std::fs::File::open(&catalog.shaders_path) else {
        return Vec::new();
    };
    let mut pipe_buf = Vec::new();
    let mut shd_buf = Vec::new();
    let mut shader_cache: crate::host::FastMap<(&'static str, u64), Arc<Shader>> =
        crate::host::FastMap::default();
    let mut out = Vec::with_capacity(keys.len());
    for &key in keys {
        let Some(&(offset, len)) = catalog.pipe_offsets.get(&key) else {
            continue;
        };
        let len = len as usize;
        if len == 0 || len > 16 << 20 {
            continue;
        }
        pipe_buf.resize(len, 0);
        if !seek_read_exact(&pipe_file, offset, &mut pipe_buf) {
            continue;
        }
        let Some(listed) = super::created::prepare_listed_body(&pipe_buf) else {
            continue;
        };
        let mut shaders = Vec::with_capacity(listed.shaders_slice().len());
        let mut ok = true;
        for &(stage, short_hash) in listed.shaders_slice() {
            if let Some(cached) = shader_cache.get(&(stage, short_hash)) {
                shaders.push(Arc::clone(cached));
                continue;
            }
            let Some(&(full_blake3, s_off, s_len, is_cull)) = catalog.shader_offsets.get(&short_hash)
            else {
                ok = false;
                break;
            };
            let s_len = s_len as usize;
            if s_len == 0 || s_len > 32 << 20 {
                ok = false;
                break;
            }
            shd_buf.resize(s_len, 0);
            if !seek_read_exact(&shd_file, s_off, &mut shd_buf) {
                ok = false;
                break;
            }
            let backing = Some((Arc::clone(&catalog.shaders_path), s_off));
            let known_cull = (stage == "pixel").then_some(is_cull);
            let shader = super::shader_hashed_backed_with_cull(
                stage,
                &shd_buf,
                blake3::Hash::from_bytes(full_blake3),
                backing,
                known_cull,
            );
            shader_cache.insert((stage, short_hash), Arc::clone(&shader));
            shaders.push(shader);
        }
        if !ok || shaders.is_empty() {
            continue;
        }
        out.push(Pending::new_with_key(shaders, listed.graphics(), key));
    }
    out
}

fn note_stream_prewarm_queued(added: u64, materialized: u64) {
    if materialized > 0 {
        STREAM_PREWARM_MATERIALIZED.fetch_add(materialized, Ordering::Relaxed);
    }
    if added == 0 {
        return;
    }
    let total = STREAM_PREWARM_QUEUED.fetch_add(added, Ordering::Relaxed) + added;
    let last = STREAM_PREWARM_LAST_LOG.load(Ordering::Relaxed);
    if (total == added || total.saturating_sub(last) >= 64)
        && STREAM_PREWARM_LAST_LOG
            .compare_exchange(last, total, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            stream_prewarm_chunks = STREAM_PREWARM_CHUNKS.load(Ordering::Relaxed),
            stream_prewarm_hashes = STREAM_PREWARM_HASHES.load(Ordering::Relaxed),
            stream_prewarm_queued = total,
            stream_prewarm_materialized = STREAM_PREWARM_MATERIALIZED.load(Ordering::Relaxed),
            stream_prewarm_resident = STREAM_PREWARM_RESIDENT.load(Ordering::Relaxed),
            stream_prewarm_skipped_budget = STREAM_PREWARM_SKIPPED_BUDGET.load(Ordering::Relaxed),
            "pipelines: stream_prewarm progress"
        );
    }
}

fn run_stream_prewarm_materialization(keys: Vec<[u8; 16]>, require_blob: bool) {
    if HOLD.load(Ordering::Acquire) || keys.is_empty() {
        return;
    }
    let Some(catalog) = STREAM_PREWARM_CATALOG.get() else {
        return;
    };
    let built = materialize_catalog_keys(catalog, &keys);
    let mat_count = built.len() as u64;
    if built.is_empty() {
        return;
    }
    let mut to_queue = Vec::with_capacity(built.len());
    for pending in built {
        let p = shared(pending);
        if prepare_stream_prewarm_candidate(&p, require_blob) {
            to_queue.push(p);
        }
    }
    if to_queue.is_empty() {
        if mat_count > 0 {
            STREAM_PREWARM_MATERIALIZED.fetch_add(mat_count, Ordering::Relaxed);
        }
        return;
    }
    let (added, _, _) = start_priority_batch_counted(&to_queue, QUEUED);
    note_stream_prewarm_queued(added, mat_count);
}

fn dispatch_stream_prewarm_missing(keys: Vec<[u8; 16]>, require_blob: bool) {
    if keys.is_empty() || STREAM_PREWARM_CATALOG.get().is_none() {
        return;
    }
    if crate::gpu_decomp::global_pool::is_installed() {
        let _ = crate::gpu_decomp::global_pool::submit_bg(move || {
            run_stream_prewarm_materialization(keys, require_blob);
        });
        return;
    }
    static WORKER_TX: OnceLock<Option<std::sync::mpsc::SyncSender<(Vec<[u8; 16]>, bool)>>> = OnceLock::new();
    let tx = WORKER_TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<[u8; 16]>, bool)>(32);
        let spawned = std::thread::Builder::new()
            .name("larp-stream-prewarm".into())
            .spawn(move || {
                while let Ok((batch, req_blob)) = rx.recv() {
                    run_stream_prewarm_materialization(batch, req_blob);
                }
            });
        spawned.ok().map(|_| tx)
    });
    if let Some(tx) = tx.as_ref() {
        let _ = tx.try_send((keys, require_blob));
    }
}

pub(super) fn stream_prewarm_stats_full() -> (u64, u64, u64, u64, u64, u64) {
    (
        STREAM_PREWARM_CHUNKS.load(Ordering::Relaxed),
        STREAM_PREWARM_HASHES.load(Ordering::Relaxed),
        STREAM_PREWARM_QUEUED.load(Ordering::Relaxed),
        STREAM_PREWARM_MATERIALIZED.load(Ordering::Relaxed),
        STREAM_PREWARM_RESIDENT.load(Ordering::Relaxed),
        STREAM_PREWARM_SKIPPED_BUDGET.load(Ordering::Relaxed),
    )
}

struct ShaderReverseIndex {
    map: crate::host::FastMap<u64, Vec<[u8; 16]>>,
    queued_seen: crate::host::FastSet<[u8; 16]>,
}

impl ShaderReverseIndex {
    fn from_map(map: crate::host::FastMap<u64, Vec<[u8; 16]>>) -> Self {
        Self { map, queued_seen: crate::host::FastSet::default() }
    }

    fn merge_map(&mut self, map: crate::host::FastMap<u64, Vec<[u8; 16]>>) {
        for (hash, keys) in map {
            match self.map.entry(hash) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(keys);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let bucket = o.get_mut();
                    for key in keys {
                        if bucket.last() != Some(&key) && !bucket.contains(&key) {
                            bucket.push(key);
                        }
                    }
                }
            }
        }
    }

    fn has_pipeline(&self, key: [u8; 16], shaders: &[Arc<Shader>]) -> bool {
        shaders.iter().all(|shader| {
            let Ok(hash) = u64::from_str_radix(&shader.hash, 16) else {
                return true;
            };
            self.map.get(&hash).is_some_and(|bucket| bucket.contains(&key))
        })
    }

    fn insert_pipeline(&mut self, key: [u8; 16], shaders: &[Arc<Shader>]) {
        for shader in shaders {
            let Ok(hash) = u64::from_str_radix(&shader.hash, 16) else {
                continue;
            };
            let bucket = self.map.entry(hash).or_default();
            if bucket.last() != Some(&key) && !bucket.contains(&key) {
                bucket.push(key);
            }
        }
    }

    fn collect_candidates(
        &mut self,
        hashes: &[u64],
        max_per_hash: usize,
        max_total: usize,
        mut skip: impl FnMut(&[u8; 16]) -> bool,
    ) -> Vec<[u8; 16]> {
        let mut out = Vec::new();
        for &hash in hashes {
            if out.len() >= max_total {
                break;
            }
            let Some(keys) = self.map.get(&hash) else {
                continue;
            };
            let mut taken_for_hash = 0usize;
            for &key in keys {
                if taken_for_hash >= max_per_hash || out.len() >= max_total {
                    break;
                }
                if self.queued_seen.contains(&key) {
                    continue;
                }
                if skip(&key) {
                    self.queued_seen.insert(key);
                    continue;
                }
                self.queued_seen.insert(key);
                out.push(key);
                taken_for_hash += 1;
            }
        }
        out
    }
}

static STREAM_REVERSE_INDEX: OnceLock<std::sync::RwLock<ShaderReverseIndex>> = OnceLock::new();

fn stream_reverse_index() -> &'static std::sync::RwLock<ShaderReverseIndex> {
    STREAM_REVERSE_INDEX.get_or_init(|| {
        std::sync::RwLock::new(ShaderReverseIndex::from_map(crate::host::FastMap::default()))
    })
}

fn install_stream_reverse_index(map: crate::host::FastMap<u64, Vec<[u8; 16]>>) {
    stream_reverse_index()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .merge_map(map);
}

fn record_stream_reverse_index(p: &Pending) {
    if p.shaders.is_empty() {
        return;
    }
    let rev = stream_reverse_index();
    let key = p.key_raw();
    if rev
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .has_pipeline(key, &p.shaders)
    {
        return;
    }
    rev.write()
        .unwrap_or_else(|e| e.into_inner())
        .insert_pipeline(key, &p.shaders);
}

/// Pre-warms cached-blob (`has_blob`) sibling PSOs referencing unseen draw
/// shader hashes (`B2`, `FN2-GFX.4` Part 2) on background workers at `QUEUED`
/// priority with `keep_resident` promotion so newly streamed highway/district
/// shader families load into `p.made` before the camera pans onto their other
/// permutations (zero cold compiles, zero `manifest_skip` no-ops).
///
/// Under `LARP_WARM=used_only`, un-warmed sibling PSOs are not yet in `SHARED`;
/// missing keys are materialized off-thread via [`StreamPrewarmCatalog`].
fn prewarm_cached_siblings_for_hashes(hashes: &[u64]) -> usize {
    if hashes.is_empty()
        || HOLD.load(Ordering::Acquire)
        || !stream_prewarm_can_keep_resident()
    {
        return 0;
    }
    let lookahead = demand_sibling_lookahead();
    let per_hash = (lookahead / 2).max(MAX_STREAM_PREWARM_PER_HASH);
    let rev = stream_reverse_index();
    let candidate_keys = {
        let mut guard = rev.write().unwrap_or_else(|e| e.into_inner());
        guard.collect_candidates(hashes, per_hash, lookahead, |_| false)
    };
    if candidate_keys.is_empty() {
        return 0;
    }
    let mut in_shared: Vec<Arc<Pending>> = Vec::new();
    let mut missing: Vec<[u8; 16]> = Vec::new();
    {
        let shared_guard = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared_guard.as_ref();
        for key in candidate_keys {
            if let Some(p) = map.and_then(|m| m.get(&key)) {
                if p.made.get().is_none()
                    && p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED
                    && !p.shaders.is_empty()
                {
                    in_shared.push(Arc::clone(p));
                }
            } else {
                missing.push(key);
            }
        }
    }
    let to_queue: Vec<Arc<Pending>> = in_shared
        .into_iter()
        .filter(|p| prepare_stream_prewarm_candidate(p, true))
        .collect();
    let dispatch_missing = !missing.is_empty() && stream_prewarm_can_keep_resident();
    if to_queue.is_empty() && !dispatch_missing {
        return 0;
    }
    STREAM_PREWARM_CHUNKS.fetch_add(1, Ordering::Relaxed);
    STREAM_PREWARM_HASHES.fetch_add(hashes.len() as u64, Ordering::Relaxed);
    let mut added_now = 0u64;
    if !to_queue.is_empty() {
        let (added, _, _) = start_priority_batch_counted(&to_queue, QUEUED);
        added_now = added;
        note_stream_prewarm_queued(added, 0);
    }
    if dispatch_missing {
        dispatch_stream_prewarm_missing(missing, true);
    }
    added_now as usize
}

fn maybe_prewarm_draw_shaders(p: &Pending) {
    if p.computes() || HOLD.load(Ordering::Relaxed) || AT_PHASES.load(Ordering::Relaxed) {
        return;
    }
    static SEEN_SHADERS: Mutex<Option<crate::host::FastSet<u64>>> = Mutex::new(None);
    let mut unseen = Vec::with_capacity(p.shaders.len());
    {
        let mut guard = SEEN_SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(crate::host::FastSet::default);
        for s in &p.shaders {
            if matches!(s.stage, "mesh" | "vertex" | "pixel")
                && let Ok(h) = u64::from_str_radix(&s.hash, 16)
                && set.insert(h)
            {
                unseen.push(h);
            }
        }
    }
    if !unseen.is_empty() {
        let _ = prewarm_cached_siblings_for_hashes(&unseen);
    }
}

#[inline]
fn stream_prewarm_requires_blob(from_created_note: bool, warm_mode: warm::WarmMode) -> bool {
    from_created_note || matches!(warm_mode, warm::WarmMode::UsedOnly | warm::WarmMode::Off)
}

/// Predictive stream-ahead PSO prewarm (`FN2-GFX.4`): looks up un-warmed PSOs
/// referencing `hashes` in the `created.rs` + live `SHARED` shader-to-PSO reverse
/// index, materializing catalog PSOs absent from `SHARED` (under `LARP_WARM=used_only`)
/// off-thread via [`StreamPrewarmCatalog`], promoting `keep_resident` within
/// [`STREAM_PREWARM_RESIDENT_CAP`] so cached blobs actually load into `p.made`
/// ahead of frustum entry, and queueing uncached compiles at `QUEUED` priority
/// (strictly cached-blob-only under `created::note` and `LARP_WARM=used_only` so
/// fresh `used_only` caches never trigger a 40k-PSO cold-compile boot storm).
pub fn prewarm_for_hashes(hashes: &[u64]) -> usize {
    prewarm_for_hashes_excluding(hashes, None)
}

fn prewarm_for_hashes_excluding(hashes: &[u64], exclude_key: Option<[u8; 16]>) -> usize {
    let require_blob = stream_prewarm_requires_blob(exclude_key.is_some(), warm::mode());
    if hashes.is_empty()
        || HOLD.load(Ordering::Acquire)
        || (require_blob && !stream_prewarm_can_keep_resident())
    {
        return 0;
    }
    let rev = stream_reverse_index();
    let candidate_keys = {
        let mut guard = rev.write().unwrap_or_else(|e| e.into_inner());
        guard.collect_candidates(
            hashes,
            MAX_STREAM_PREWARM_PER_HASH,
            MAX_STREAM_PREWARM_PER_CALL,
            |k| exclude_key.is_some_and(|ex| *k == ex),
        )
    };
    if candidate_keys.is_empty() {
        return 0;
    }
    let mut in_shared: Vec<Arc<Pending>> = Vec::new();
    let mut missing: Vec<[u8; 16]> = Vec::new();
    {
        let shared_guard = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared_guard.as_ref();
        for key in candidate_keys {
            if let Some(p) = map.and_then(|m| m.get(&key)) {
                if p.made.get().is_none()
                    && p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED
                    && !p.shaders.is_empty()
                {
                    in_shared.push(Arc::clone(p));
                }
            } else {
                missing.push(key);
            }
        }
    }
    let to_queue: Vec<Arc<Pending>> = in_shared
        .into_iter()
        .filter(|p| prepare_stream_prewarm_candidate(p, require_blob))
        .collect();
    let dispatch_missing =
        !missing.is_empty() && (!require_blob || stream_prewarm_can_keep_resident());
    if to_queue.is_empty() && !dispatch_missing {
        return 0;
    }
    STREAM_PREWARM_CHUNKS.fetch_add(1, Ordering::Relaxed);
    STREAM_PREWARM_HASHES.fetch_add(hashes.len() as u64, Ordering::Relaxed);
    let mut added_now = 0u64;
    if !to_queue.is_empty() {
        let (added, _, _) = start_priority_batch_counted(&to_queue, QUEUED);
        added_now = added;
        note_stream_prewarm_queued(added, 0);
    }
    if dispatch_missing {
        dispatch_stream_prewarm_missing(missing, require_blob);
    }
    added_now as usize
}

/// Predictive stream-ahead PSO pre-warm queue entry (`FN2-GFX.4` Part 2).
/// Triggered when streamed shader/drawable groups register (`created::note`,
/// `recent::note_used`, or streamed `dstorage` chunks) so un-warmed PSOs compile
/// or load from cached blobs off-thread at `QUEUED` priority before frustum entry.
pub fn queue_stream_prewarm(hashes: &[u64]) -> usize {
    prewarm_for_hashes_excluding(hashes, None)
}

/// Like [`queue_stream_prewarm`], excluding `exclude_key` (used by `created::note`
/// right before `make::created` inserts that same pipeline into `SHARED`).
pub(crate) fn queue_stream_prewarm_excluding(hashes: &[u64], exclude_key: Option<[u8; 16]>) -> usize {
    prewarm_for_hashes_excluding(hashes, exclude_key)
}

/// Resolves graphics shader hashes from newly drawn pipeline keys (`recent::note_used`)
/// and feeds them into [`queue_stream_prewarm`] without holding `SHARED`.
pub(crate) fn queue_stream_prewarm_for_keys(keys: &[String]) -> usize {
    if keys.is_empty() || HOLD.load(Ordering::Acquire) {
        return 0;
    }
    let mut hashes = Vec::new();
    {
        let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shared.as_ref() else {
            return 0;
        };
        for key in keys {
            let Some(raw) = super::manifest::parse_key16(key) else {
                continue;
            };
            let Some(p) = map.get(&raw) else {
                continue;
            };
            if p.computes() {
                continue;
            }
            for s in &p.shaders {
                if matches!(s.stage, "mesh" | "vertex" | "pixel")
                    && let Ok(h) = u64::from_str_radix(&s.hash, 16)
                {
                    hashes.push(h);
                }
            }
        }
    }
    if hashes.is_empty() {
        return 0;
    }
    hashes.sort_unstable();
    hashes.dedup();
    queue_stream_prewarm(&hashes)
}

#[cfg(test)]
fn collect_and_queue_stream_prewarm(
    hashes: &[u64],
    rev: &mut ShaderReverseIndex,
    skip: impl FnMut(&[u8; 16]) -> bool,
    mut enqueue: impl FnMut(&[[u8; 16]]) -> u64,
    counter: &AtomicU64,
) -> usize {
    let candidates = rev.collect_candidates(
        hashes,
        MAX_STREAM_PREWARM_PER_HASH,
        MAX_STREAM_PREWARM_PER_CALL,
        skip,
    );
    if candidates.is_empty() {
        return 0;
    }
    let added = enqueue(&candidates);
    if added > 0 {
        counter.fetch_add(added, Ordering::Relaxed);
    }
    added as usize
}

/// Non-blocking peek for `pipeline::bind_and_peek`: returns `Some` only if
/// already asked (so first-draw bookkeeping in `ready_slow` still runs) and
/// already made, refreshing `last_used` for memory-pressure tracking.
#[inline]
pub(crate) fn peek_for_bind(p: &Pending) -> Option<&HostPipeline> {
    if p.asked.load(Ordering::Relaxed) == u64::MAX {
        return None;
    }
    let frame = crate::frame::current();
    if p.last_used.load(Ordering::Relaxed) != frame {
        p.last_used.store(frame, Ordering::Release);
    }
    let made = p.made.get()?.as_ref()?;
    if p.pressed.load(Ordering::Acquire) {
        return None;
    }
    Some(made)
}
#[inline]
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.asked.load(Ordering::Relaxed) != u64::MAX {
        // Store `last_used` before loading `made` so `take_back_for_pressure`
        // cannot swap out and bury a pipeline concurrently borrowed by `ready()`.
        let frame = crate::frame::current();
        if p.last_used.load(Ordering::Relaxed) != frame {
            p.last_used.store(frame, Ordering::Release);
        }
        if let Some(made) = p.made.get()
            && !p.pressed.load(Ordering::Acquire)
        {
            return made.as_ref();
        }
    }
    ready_slow(p)
}

#[cold]
fn ready_slow(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let frame = crate::frame::current();
    if p.last_used.load(Ordering::Relaxed) != frame {
        p.last_used.store(frame, Ordering::Relaxed);
    }
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        super::drivercomp::promote(p.demand());
        warm::note_ask(p);
        maybe_prewarm_draw_shaders(p);
        if !p.computes() && !p.lasting() && p.base.is_none() {
            ASKED_GRAPHICS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(p));
        }
        if !p.computes() && !p.keep_resident.load(Ordering::Relaxed) {
            super::created::note_used(&p.key);
        } else if p.computes() {
            super::created::note_dispatched(&p.key);
        }
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
    }
    if p.made.get().is_none()
        && (frame < p.retry_at.load(Ordering::Relaxed) || p.in_driver_backoff(crate::host::now_ms()))
    {
        return None;
    }
    if p.made.get().is_none() {
        let cull = p.culls();
        let pressed = p.pressed.load(Ordering::Acquire);
        if pressed {
            // Claim-before-start (Stage 2.1): claim directly on this foreground
            // P-core thread instead of waking a LOWEST/E-core background worker first.
            let began = Instant::now();
            wait_for(p, frame);
            let made = matches!(p.made.get(), Some(Some(_)));
            if made {
                p.pressed.store(false, Ordering::Release);
            }
            note_pressure_reload(began.elapsed(), made, p.key());
        } else if !cull && p.slow.load(Ordering::Relaxed) {
            // Previous in-world wait expired (`01-vodka a40d8cf`): keep it on workers
            // and spend only the regular frame budget. A pipeline expired by
            // `cold_dxcache` gets one bounded recovery attempt on a later frame once
            // `.nvph` is no longer cold instead of dropping draws indefinitely under
            // `timed_out=true`.
            start_urgent(p);
            let cold_frame = p.cold_expired_frame.load(Ordering::Acquire);
            match cold_expired_recovery_action(
                cold_frame,
                frame,
                crate::drivercache::cold_dxcache(),
            ) {
                ColdExpiredAction::SkipWait => return None,
                ColdExpiredAction::RecoverOnce => {
                    if p.cold_expired_frame
                        .compare_exchange(
                            cold_frame,
                            NO_DROPPED_FRAME,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        p.timed_out.store(false, Ordering::Release);
                        let n = COLD_RECOVERED.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 8 || n.is_power_of_two() {
                            tracing::info!(
                                key = %p.key(),
                                frame,
                                expired_frame = cold_frame,
                                cold_recovered = n,
                                cold_expiry_saved = COLD_EXPIRY_SAVED.load(Ordering::Relaxed),
                                urgent_preempts = URGENT_PREEMPTS.load(Ordering::Relaxed),
                                "pipeline: cold-dxcache expiry cleared for bounded warm wait"
                            );
                        }
                    }
                }
                ColdExpiredAction::RegularWait => {}
            }
            wait(p, frame);
        } else if !cull
            && !p.lasting()
            && let Some(budget) = pipeline_wait_budget()
        {
            let deferred_retry = warm::deferred_builds()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .find(p.key())
                .is_some();
            let accepted = start(p, REQUESTED);
            let dropped = p.dropped_frame.load(Ordering::Acquire);
            if dropped == NO_DROPPED_FRAME {
                wait_budgeted(p, frame, budget);
                if p.made.get().is_none() {
                    record_budget_miss(&p.dropped_frame, frame);
                }
            } else if frame <= dropped {
                // Already queued and budget-dropped earlier in this frame (`#1642`):
                // return immediately without escalating to a same-frame full wait.
            } else if waits_for_all() {
                wait_for(p, frame);
            } else {
                wait(p, frame);
                if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                    wait_lasting(p, frame);
                }
            }
            let (ready_ok, failed) = match p.made.get() {
                Some(Some(_)) => (true, false),
                Some(None) => (false, true),
                None => (false, false),
            };
            match warm::decide_deferred_build(ready_ok, failed, deferred_retry, accepted) {
                warm::DeferredBuildAction::TakeReady | warm::DeferredBuildAction::Failed => {
                    if deferred_retry {
                        warm::deferred_builds()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take(p.key());
                    }
                }
                warm::DeferredBuildAction::Pending => {
                    if !deferred_retry {
                        warm::deferred_builds()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .keep_if_accepted(p.key(), Arc::clone(p), accepted);
                    }
                }
                warm::DeferredBuildAction::CompileInline => {
                    if !p.slow.load(Ordering::Relaxed) && claim(p) {
                        make_here(p);
                    }
                }
            }
        } else {
            let world_frames = crate::hitch::world_frames_drawn();
            let unseen_budget = if !cull && !p.lasting() && !wait_all_graphics() && world_frames >= 180 {
                unseen_gfx_wait_budget()
            } else {
                None
            };
            let is_async = unseen_budget.is_some() && p.is_async_geometry();
            let is_nowrite = unseen_budget.is_some() && !is_async && p.is_depth_tested_no_write();
            let within_window = (is_async || is_nowrite)
                && (p.first_asked.get_or_init(Instant::now).elapsed() < Duration::from_millis(15_000)
                    || p.queue_state.load(Ordering::Relaxed) == MAKING);
            match classify_warm_unseen_gfx(
                cull,
                p.lasting(),
                wait_all_graphics(),
                world_frames,
                unseen_budget.is_some(),
                is_async,
                is_nowrite,
                within_window,
            ) {
                WarmUnseenAction::AsyncGeometry => {
                    let budget = unseen_budget.unwrap();
                    let blob = has_blob(p);
                    if blob {
                        // Cached-blob live draws jump ahead of speculative
                        // siblings/compiles onto the urgent-blob lane so the
                        // 2 ms micro-wait lands cleanly without pop-in.
                        start_urgent(p);
                        wait_budgeted(p, frame, budget.min(Duration::from_millis(2)));
                    } else {
                        start(p, REQUESTED);
                    }
                }
                WarmUnseenAction::BoundedDepthNoWrite => {
                    let budget = unseen_budget.unwrap();
                    let blob = has_blob(p);
                    start_urgent(p);
                    wait_budgeted(p, frame, budget);
                    let n = UNSEEN_NOWRITE_BOUNDED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        tracing::info!(
                            key = %p.key(),
                            frame,
                            has_blob = blob,
                            budget_ms = budget.as_millis() as u64,
                            unseen_nowrite_bounded = n,
                            "pipeline: warm-gameplay depth-tested no-write PSO used bounded wait"
                        );
                    }
                }
                WarmUnseenAction::SyncWait if waits_for_all() || cull => {
                    // Claim-before-start (Stage 2.1, Wall 20): claim `p` directly on this
                    // foreground P-core thread BEFORE waking background LOWEST/E-core
                    // workers via `start(p, REQUESTED)`, eliminating priority-inversion
                    // `PipelineWait` stalls where a background worker races to steal `p`.
                    wait_for(p, frame);
                }
                WarmUnseenAction::SyncWait => {
                    start(p, REQUESTED);
                    wait(p, frame);
                    if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

fn on_worker() -> bool {
    WORKER_SLOT.try_with(|s| s.get() < MAX_SLOTS).unwrap_or(false)
}

/// Legacy 8 ms cold wait threshold (`V5-A4`) retained for recovery telemetry.
const COLD_DXCACHE_GFX_WAIT_LEGACY: Duration = Duration::from_millis(8);

/// Bounded wait for a non-lasting, non-cull uncached graphics PSO when NVIDIA's
/// `DXCache\*.nvph` is not yet warm-mapped: lets normal 9–32 ms compiles land
/// on-frame instead of expiring prematurely at 8–9 ms and dropping draws for
/// 10+ s, while staying ~140x under the 4–12 s initial 16 GiB `.nvph` map stall
/// (`V5-A4`).
const COLD_DXCACHE_GFX_WAIT: Duration = Duration::from_millis(32);

/// Aggregate per-frame cold uncached graphics wait cap so a multi-hundred PSO
/// burst (e.g. GTX 1080 `frame=11232`) cannot freeze one frame for `N * 32 ms`.
const COLD_DXCACHE_FRAME_BUDGET: Duration = Duration::from_millis(64);

static URGENT_PREEMPTS: AtomicU64 = AtomicU64::new(0);
static COLD_EXPIRY_SAVED: AtomicU64 = AtomicU64::new(0);
static COLD_RECOVERED: AtomicU64 = AtomicU64::new(0);
static COLD_WAIT_DROPPED: AtomicU64 = AtomicU64::new(0);
static COLD_FRAME_SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));

fn record_urgent_preempt() {
    let n = URGENT_PREEMPTS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(
            urgent_preempts = n,
            cold_expiry_saved = COLD_EXPIRY_SAVED.load(Ordering::Relaxed),
            cold_recovered = COLD_RECOVERED.load(Ordering::Relaxed),
            cold_wait_dropped = COLD_WAIT_DROPPED.load(Ordering::Relaxed),
            "pipelines: urgent live draw preempted backlog"
        );
    }
}

fn reserve_cold_wait(
    spent: &mut (u64, Duration),
    frame: u64,
    per_pso: Duration,
    frame_budget: Duration,
) -> Duration {
    if spent.0 == u64::MAX || frame > spent.0 {
        *spent = (frame, Duration::ZERO);
    } else if frame < spent.0 {
        return Duration::ZERO;
    }
    let slice = frame_budget.saturating_sub(spent.1).min(per_pso);
    spent.1 += slice;
    slice
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdExpiredAction {
    RegularWait,
    SkipWait,
    RecoverOnce,
}

fn cold_expired_recovery_action(
    cold_expired_frame: u64,
    frame: u64,
    cold_dxcache: bool,
) -> ColdExpiredAction {
    if cold_expired_frame == NO_DROPPED_FRAME {
        return ColdExpiredAction::RegularWait;
    }
    if frame <= cold_expired_frame || cold_dxcache {
        return ColdExpiredAction::SkipWait;
    }
    ColdExpiredAction::RecoverOnce
}

fn refund_cold_wait(spent: &mut (u64, Duration), frame: u64, reserved: Duration, elapsed: Duration) {
    if spent.0 == frame {
        let unused = reserved.saturating_sub(elapsed.min(reserved));
        spent.1 = spent.1.saturating_sub(unused);
    }
}

/// Bounded in-world non-cull wait limit (`01-vodka a40d8cf`, `V5-A4`):
/// - Startup and culling chains wait unboundedly.
/// - In-world compute/lasting waits cap at 10 s.
/// - In-world uncached non-lasting graphics when NVIDIA `.nvph` is still cold
///   (`cold_dxcache && !cached_blob`) cap at [`COLD_DXCACHE_GFX_WAIT`] (32 ms).
/// - All other in-world non-cull graphics waits cap at 4 s.
fn worker_wait_limit_for_cache_mode(
    startup: bool,
    culls: bool,
    lasting: bool,
    cold_dxcache: bool,
    cached_blob: bool,
) -> Option<Duration> {
    if startup || culls {
        return None;
    }
    if lasting {
        return Some(Duration::from_secs(10));
    }
    if cold_dxcache && !cached_blob {
        return Some(COLD_DXCACHE_GFX_WAIT);
    }
    Some(Duration::from_secs(4))
}

#[cfg(test)]
fn worker_wait_limit_for_cache(
    startup: bool,
    culls: bool,
    lasting: bool,
    cold_dxcache: bool,
    cached_blob: bool,
) -> Option<Duration> {
    worker_wait_limit_for_cache_mode(startup, culls, lasting, cold_dxcache, cached_blob)
}

#[cfg(test)]
fn worker_wait_limit_for(startup: bool, culls: bool, lasting: bool) -> Option<Duration> {
    worker_wait_limit_for_cache_mode(startup, culls, lasting, false, false)
}

fn worker_wait_limit(
    p: &Pending,
    startup: bool,
    cold_dxcache: bool,
    cached_blob: bool,
) -> Option<Duration> {
    worker_wait_limit_for_cache_mode(startup, p.culls(), p.lasting(), cold_dxcache, cached_blob)
}

/// Whether [`wait_for`] may claim and build `p` directly on the foreground
/// thread (`make_here`) rather than handing it off to a background worker:
/// - Never if a prior in-world wait on `p` already timed out (`slow`).
/// - Always during `startup`, for `culls` chains, when `cold_dxcache` is false,
///   or when `p` is BOTH cached on disk AND known warm in this executable's
///   Windows `D3DSCache` (`known_warm_d3ds`: guaranteed fast load without
///   triggering NVIDIA's lazy 1.8–12 s `.nvph` map on a foreground draw thread,
///   `B1` / `B4`).
/// - Defers uncached or non-`D3DSCache`-warm in-world non-cull PSOs while
///   NVIDIA's `.nvph` is still cold (`cold_dxcache && !known_warm_d3ds`),
///   keeping the initial `.nvph` map strictly off foreground draw threads.
fn can_claim_for_sync_wait(
    startup: bool,
    cold_dxcache: bool,
    known_warm_d3ds: bool,
    culls: bool,
    slow: bool,
) -> bool {
    !slow && (startup || !cold_dxcache || known_warm_d3ds || culls)
}

/// On native Windows AMD with `LARP_COMPILER_GUARD` active, cold PSO compiles
/// (no cached blob on disk) must run on replaceable VEH-guarded worker threads
/// instead of inline on a foreground title thread (`made_here=true`), so any
/// `amdxc64.dll` compiler fault parks & replaces a worker without crashing or
/// deadlocking a title thread.
#[inline]
fn can_claim_for_sync_wait_guarded(can_claim: bool, amd_guard_active: bool, has_cached_blob: bool) -> bool {
    can_claim && (!amd_guard_active || has_cached_blob)
}

/// Records an expired in-world `wait_for` timeout on `p`: sets `slow` (returns
/// `true` on the first expiration for log deduplication) and, for non-lasting
/// pipelines, also sets `timed_out` so follow-up draws on the same or next frame
/// do not spend an extra `WAIT_BUDGET` (500 ms) inside [`wait`] (`V5-A4`).
/// When `cold_gfx_expiry` is true, also records `cold_expired_frame` so
/// [`ready_slow`] can perform one bounded recovery wait once `cold_dxcache`
/// clears instead of dropping draws indefinitely.
fn mark_wait_expired_for(p: &Pending, frame: u64, cold_gfx_expiry: bool) -> bool {
    if !p.lasting() {
        if cold_gfx_expiry {
            p.cold_expired_frame.store(frame.min(NO_DROPPED_FRAME - 1), Ordering::Release);
        }
        p.timed_out.store(true, Ordering::Release);
    }
    !p.slow.swap(true, Ordering::Relaxed)
}

#[cfg(test)]
fn mark_wait_expired(p: &Pending) -> bool {
    mark_wait_expired_for(p, 0, false)
}

/// True while startup NVIDIA DXCache warm-map probe is running so the watchdog
/// feeder keeps the title heartbeat alive (`01-vodka a40d8cf`).
static WARMING_CACHE: AtomicBool = AtomicBool::new(false);

fn wait_all_graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WAIT_PIPELINES").is_some_and(|v| v == "1"))
}

fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Warm-gameplay unseen depth-tested `DepthWriteMask == ZERO` PSOs diverted to
/// bounded `start_urgent` + `wait_budgeted`.
static UNSEEN_NOWRITE_BOUNDED: AtomicU64 = AtomicU64::new(0);

/// Cycle 3 pipeline hitch fixes (always enabled; retained for `bgidle.rs`).
#[inline]
pub(crate) fn pipe_hitch_fix_enabled() -> bool {
    true
}

/// Extracts `DepthEnable != 0 && depth_format != DXGI_FORMAT_UNKNOWN` from a
/// formatted `GraphicsState` description (`host::GraphicsState::with_described_raster`).
/// Keeps fullscreen no-depth lighting/post-process/UI passes strictly synchronous.
fn is_depth_tested_from_desc(desc: &str) -> bool {
    let Some((_, ds_section)) = desc.split_once("D3D12_DEPTH_STENCIL_DESC") else {
        return false;
    };
    let Some((_, rest)) = ds_section.split_once("DepthEnable:") else {
        return false;
    };
    let val = rest.trim_start();
    let depth_enabled = if let Some(after) = val.strip_prefix("BOOL(") {
        after
            .split(')')
            .next()
            .and_then(|n| n.trim().parse::<i32>().ok())
            .is_some_and(|n| n != 0)
    } else {
        val.starts_with("true") || val.starts_with("TRUE")
    };
    if !depth_enabled {
        return false;
    }
    let Some(before_samples) = desc.split("DXGI_SAMPLE_DESC").next() else {
        return false;
    };
    before_samples
        .split_whitespace()
        .last()
        .and_then(|tok| tok.parse::<i32>().ok())
        .is_some_and(|fmt| fmt != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmUnseenAction {
    SyncWait,
    AsyncGeometry,
    BoundedDepthNoWrite,
}

#[allow(clippy::too_many_arguments)]
fn classify_warm_unseen_gfx(
    cull: bool,
    lasting: bool,
    wait_all_graphics: bool,
    world_frames: u64,
    has_budget: bool,
    is_async_geometry: bool,
    is_depth_tested_no_write: bool,
    within_window: bool,
) -> WarmUnseenAction {
    if cull || lasting || wait_all_graphics || world_frames < 180 || !has_budget || !within_window {
        return WarmUnseenAction::SyncWait;
    }
    if is_async_geometry {
        return WarmUnseenAction::AsyncGeometry;
    }
    if is_depth_tested_no_write {
        return WarmUnseenAction::BoundedDepthNoWrite;
    }
    WarmUnseenAction::SyncWait
}

/// Bounded per-frame wait budget (`LARP_UNSEEN_GFX_WAIT_MS`, default `4` ms;
/// `0`/`off` disables) for brand-new unseen non-lasting graphics pipelines
/// during warm gameplay after world entry (`world_frames_drawn() >= 180`).
fn unseen_gfx_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = match std::env::var("LARP_UNSEEN_GFX_WAIT_MS").ok() {
            Some(raw) => {
                let t = raw.trim();
                if t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") || t == "0" {
                    None
                } else {
                    parse_wait_budget(Some(t))
                }
            }
            None => Some(Duration::from_millis(4)),
        };
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: warm-gameplay unseen graphics PSOs use bounded async wait (LARP_UNSEEN_GFX_WAIT_MS)"
            );
        }
        budget
    })
}

/// Opt-in per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for
/// non-lasting graphics pipelines. Unset or 0 keeps the default wait path.
fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(std::env::var("LARP_PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    crate::host::register_watchdog_feeder(card_wait_feeds);
    feeder();
}

/// Feeds the title's watchdog heartbeat once during long host GPU waits (`host.rs`).
pub(crate) fn card_wait_feeds() {
    let at = HEARTBEAT.load(Ordering::Relaxed);
    if at != 0 {
        // SAFETY: `HEARTBEAT` holds the title's aligned 8-byte watchdog heartbeat (`larp_loader::watchdog_heartbeat`).
        unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
        FEEDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; `crate::host`). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DEBUG").is_some()
            && std::env::var_os("LARP_D3D12_GBV").is_some()
    })
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);
/// Foreground threads currently inside [`until_made`] (`wait` / `wait_lasting` / `wait_budgeted`).
static FOREGROUND_BOOST_ACTIVE: AtomicU64 = AtomicU64::new(0);

/// Returns true while any foreground thread is blocked in [`wait_for`] or
/// [`until_made`] waiting on a PSO compile/load (so `bgidle` never re-lowers
/// `D3D Background Thread`s back to idle mid-stall).
#[inline]
pub(crate) fn is_wait_active() -> bool {
    IN_WAIT.load(Ordering::Acquire) > 0 || FOREGROUND_BOOST_ACTIVE.load(Ordering::Acquire) > 0
}

struct ForegroundBoostGuard;

impl ForegroundBoostGuard {
    #[inline]
    fn enter() -> Self {
        FOREGROUND_BOOST_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ForegroundBoostGuard {
    #[inline]
    fn drop(&mut self) {
        FOREGROUND_BOOST_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::AcqRel) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    let made_here_flag = {
        let _in_use_wait = InUseWaitGuard::enter(frame);
        // Temporarily boost throttled NVIDIA compiler threads (`drivercomp.rs`) for
        // BOTH direct synchronous `make_here` (`PipelineMake`) and `PipelineWait` so
        // an in-world on-demand PSO compile is never starved at priority `-1`.
        let _driver_boost = super::drivercomp::boost_guard();
        let startup = HOLD.load(Ordering::Acquire) || AT_PHASES.load(Ordering::Acquire);
        let cold_dxcache = !startup && crate::drivercache::cold_dxcache();
        let cached_blob = cold_dxcache && has_blob(p);
        let known_warm_d3ds = cached_blob && super::opening::is_d3dscache_warm(&p.key_raw());
        let is_cold_gfx = cold_dxcache && !known_warm_d3ds && !p.lasting() && !p.culls();
        let mut limit = worker_wait_limit(p, startup, cold_dxcache, known_warm_d3ds);
        let can_claim_base = can_claim_for_sync_wait(
            startup,
            cold_dxcache,
            known_warm_d3ds,
            p.culls(),
            p.slow.load(Ordering::Relaxed),
        );
        let amd_guard_active =
            AMDXC_BASE.load(Ordering::Relaxed) != 0 && GUARD_ACTIVE.load(Ordering::Acquire);
        let can_claim = can_claim_for_sync_wait_guarded(
            can_claim_base,
            amd_guard_active,
            cached_blob || (amd_guard_active && has_blob(p)),
        );
        let made_here_flag = can_claim && claim_for_sync_wait(p);
        if made_here_flag {
            let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
            make_here(p);
        } else {
            if p.made.get().is_none() && p.queue_state.load(Ordering::Relaxed) != MAKING {
                start_urgent(p);
            }
            let reserved_cold = is_cold_gfx.then(|| {
                let per_pso = limit.unwrap_or(COLD_DXCACHE_GFX_WAIT);
                let mut spent = COLD_FRAME_SPENT.lock().unwrap_or_else(|e| e.into_inner());
                let slice = reserve_cold_wait(&mut spent, frame, per_pso, COLD_DXCACHE_FRAME_BUDGET);
                limit = Some(slice);
                slice
            });
            let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
            let mut boosted_tid = 0u32;
            let mut held = p.completion.lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut said = Duration::from_secs(5);
            while p.made.get().is_none() && !p.backed_off() {
                let elapsed = started.elapsed();
                if !startup && elapsed >= Duration::from_secs(1) {
                    crate::drivercache::long_wait(bulk_building());
                }
                if limit.is_some_and(|max| elapsed >= max) {
                    if p.made.get().is_none() && mark_wait_expired_for(p, frame, is_cold_gfx) {
                        let dropped = if is_cold_gfx {
                            COLD_WAIT_DROPPED.fetch_add(1, Ordering::Relaxed) + 1
                        } else {
                            COLD_WAIT_DROPPED.load(Ordering::Relaxed)
                        };
                        tracing::warn!(
                            key = %p.key(),
                            frame,
                            ms = elapsed.as_millis() as u64,
                            s = elapsed.as_secs(),
                            lasting = p.lasting(),
                            cold_dxcache,
                            mapped_mb = crate::drivercache::last_mapped_mb(),
                            urgent_preempts = URGENT_PREEMPTS.load(Ordering::Relaxed),
                            cold_expiry_saved = COLD_EXPIRY_SAVED.load(Ordering::Relaxed),
                            cold_recovered = COLD_RECOVERED.load(Ordering::Relaxed),
                            cold_wait_dropped = dropped,
                            "pipeline: in-world wait expired, leaving compile on workers until ready"
                        );
                    }
                    break;
                }
                if limit.is_none() && draw_wait_timed_out(elapsed, DRAW_WAIT_CAP) {
                    if p.made.get().is_none() && mark_wait_expired_for(p, frame, false) {
                        tracing::warn!(
                            key = %p.key(),
                            frame,
                            s = elapsed.as_secs(),
                            lasting = p.lasting(),
                            cold_dxcache,
                            "pipeline: draw wait exceeded 30 s runaway cap; releasing render thread"
                        );
                    }
                    break;
                }
                let tid = p.maker_tid.load(Ordering::Acquire);
                if tid != 0 && tid != boosted_tid {
                    boost_maker_thread(tid);
                    boosted_tid = tid;
                }
                let mut step = if boosted_tid == 0 {
                    Duration::from_millis(1)
                } else {
                    Duration::from_millis(250)
                };
                if let Some(max) = limit {
                    step = step.min(max.saturating_sub(elapsed).max(Duration::from_millis(1)));
                } else {
                    step = step.min(DRAW_WAIT_CAP.saturating_sub(elapsed).max(Duration::from_millis(1)));
                }
                held = p.completion.done.wait_timeout(held, step).unwrap_or_else(|e| e.into_inner()).0;
                if started.elapsed() >= said {
                    said *= 2;
                    tracing::warn!(
                        s = started.elapsed().as_secs(),
                        key = %p.key(),
                        mapped_mb = crate::drivercache::last_mapped_mb(),
                        being_made = waiting(),
                        shaders = ?p.shaders,
                        "pipeline: a draw or dispatch is still waiting for it"
                    );
                }
            }
            drop(held);
            let elapsed = started.elapsed();
            if let Some(reserved) = reserved_cold {
                let mut spent = COLD_FRAME_SPENT.lock().unwrap_or_else(|e| e.into_inner());
                refund_cold_wait(&mut spent, frame, reserved, elapsed);
                if p.made.get().is_some() && elapsed >= COLD_DXCACHE_GFX_WAIT_LEGACY {
                    let saved = COLD_EXPIRY_SAVED.fetch_add(1, Ordering::Relaxed) + 1;
                    if saved <= 8 || saved.is_power_of_two() {
                        tracing::info!(
                            key = %p.key(),
                            frame,
                            ms = elapsed.as_millis() as u64,
                            cold_expiry_saved = saved,
                            cold_wait_dropped = COLD_WAIT_DROPPED.load(Ordering::Relaxed),
                            urgent_preempts = URGENT_PREEMPTS.load(Ordering::Relaxed),
                            "pipeline: cold-dxcache wait landed past legacy 8 ms cap without dropping draw"
                        );
                    }
                }
            }
        }
        made_here_flag
    };
    let waited = started.elapsed();
    if !holding_input() && !AT_PHASES.load(Ordering::Relaxed) {
        measured::waited(p.key_raw(), waited);
    }
    if p.computes() && waited >= Duration::from_millis(5) && p.made.get().is_some_and(Option::is_some) {
        super::opening::note_slow(p.key());
    } else if !p.computes() && waited >= Duration::from_millis(50) && p.made.get().is_some_and(Option::is_some) {
        super::opening::note_slow_graphics(p.key());
        super::created::note_used(p.key());
    }
    if waited >= Duration::from_millis(50) {
        let kind = if p.computes() {
            "compute"
        } else if p.lasting() {
            "bake"
        } else if p.graphics_state().is_some_and(GraphicsState::is_depth_tested_geometry) {
            "graphics_depth"
        } else if p.is_depth_tested_no_write() {
            "graphics_depth_nowrite"
        } else {
            "graphics_no_depth"
        };
        let rts = p.graphics_state().map_or(0, |g| g.targets.NumRenderTargets);
        tracing::info!(
            pipeline = %p.key(),
            stage = %late_compile_stage(&p.shaders),
            ms = waited.as_millis() as u64,
            kind,
            rts,
            made_here = made_here_flag,
            frame,
            being_made = waiting(),
            "pipeline: stall on draw/dispatch"
        );
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::AcqRel) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Saves the first-draw stall history if this session added to it
/// (`blobs::save_created`, beside `warm-manifest-v2.bin`).
pub(super) fn save_stall_history() {
    match measured::flush() {
        Some(Ok(rows)) => tracing::debug!(rows, "pipelines: first-draw stall history saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipelines: first-draw stall history not saved"),
        None => {}
    }
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || WARMING_CACHE.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, ahead of speculative
/// siblings in `requested` (preserving FIFO among urgent live draws).
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED && queue.promote_urgent(p) {
        record_urgent_preempt();
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
/// Whether a title thread leaves a graphics pipeline's compile to a guarded
/// worker (`12-funk-larp` `75c6f28b`): `amdxc64.dll` crashes on whichever
/// thread calls `Create*PipelineState`, and the VEH guard parks only workers.
fn guarded_title_wait() -> bool {
    is_windows_amd() && GUARD_ACTIVE.load(Ordering::Acquire)
}

fn is_windows_amd() -> bool {
    static IS_WIN_AMD: OnceLock<bool> = OnceLock::new();
    *IS_WIN_AMD.get_or_init(|| !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_amd()))
}

fn claim(p: &Pending) -> bool {
    // Route compute PSOs through guarded workers on Windows AMD as well (`W16A-1 #2`).
    if guarded_title_wait() {
        return false;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != BASE && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    queue.compile_starts = queue.compile_starts.saturating_add(1);
    true
}

/// Atomically claims `p` for immediate foreground execution (`make_here`),
/// including when `p` is still `NOT_QUEUED` (claim-before-start), so a
/// foreground render thread never wakes a `LOWEST`/E-core worker to race on `p`.
/// Maintains the `WAITING` invariant balanced against `finished(p)`.
fn claim_for_sync_wait(p: &Pending) -> bool {
    // Route compute PSOs through guarded workers on Windows AMD as well (`W16A-1 #2`).
    if guarded_title_wait() {
        return false;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.made.get().is_some() {
        return false;
    }
    let state = p.queue_state.load(Ordering::Relaxed);
    if state == MAKING {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    queue.compile_starts = queue.compile_starts.saturating_add(1);
    if state == NOT_QUEUED {
        if p.computes() {
            WAITING_COMPUTES.fetch_add(1, Ordering::Relaxed);
        }
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
    }
    true
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// Temporarily promotes the worker building `p` to `ABOVE_NORMAL` when a
/// foreground title thread blocks waiting on it (`made_here = false`), preventing
/// priority inversion against `THREAD_PRIORITY_LOWEST` background compilation.
fn boost_maker_thread(tid: u32) {
    // SAFETY: valid Win32 thread ID query/boost; handle is closed immediately.
    unsafe {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::*;
        if tid == GetCurrentThreadId() {
            return;
        }
        if let Ok(handle) = OpenThread(THREAD_SET_LIMITED_INFORMATION, false, tid) {
            let _ = SetThreadPriority(handle, THREAD_PRIORITY_ABOVE_NORMAL);
            let _ = CloseHandle(handle);
        }
    }
}

/// Builds `p`, catching panics so counters, waiters, and `WAITING` always settle
/// and a failure in an `extern "system"` call path cannot abort the process.
fn run_make(p: &Pending, active: &AtomicU64) -> bool {
    struct Scope<'a>(&'a Pending, &'a AtomicU64);
    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            self.0.maker_tid.store(0, Ordering::Release);
            self.1.fetch_sub(1, Ordering::Relaxed);
            finished(self.0);
        }
    }
    // SAFETY: plain Win32 query of current thread ID.
    let tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
    p.maker_tid.store(tid, Ordering::Release);
    active.fetch_add(1, Ordering::Relaxed);
    let _scope = Scope(p, active);
    let made_before = super::blobs::MADE.load(Ordering::Relaxed);
    let make_t0 = Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.make()));
    if super::blobs::MADE.load(Ordering::Relaxed) > made_before {
        let elapsed_ns = u64::try_from(make_t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        NEW_COMPILE_WORK_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
        if !HOLD.load(Ordering::Acquire) && !AT_PHASES.load(Ordering::Acquire) {
            crate::drivercache::note_cold_compile();
        }
    }
    if let Err(payload) = result {
        let msg = panic_message(payload);
        tracing::error!("pipeline: build panicked and was skipped: {msg}");
        warm::unsaved(1);
        // Idempotent cleanup alongside `drivercomp::abandon` in case unwinding skipped a drop.
        super::drivercomp::abandon(p.demand());
        super::host::runaway::abandon(p.key());
        let _ = p.made.set(None);
        p.completion.notify();
        return false;
    }
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would.
fn make_here(p: &Pending) {
    if run_make(p, &HERE_NOW) {
        MADE_HERE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == u64::MAX || frame > spent.frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        } else if frame < spent.frame {
            return;
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    {
        let _in_use_wait = InUseWaitGuard::enter(frame);
        if !p.slow.load(Ordering::Relaxed) && !p.computes() && claim(p) {
            make_here(p);
        } else {
            bump(p);
            until_made(p, left);
        }
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let _fg_boost = ForegroundBoostGuard::enter();
    let _driver_boost = super::drivercomp::boost_guard();
    let tid = p.maker_tid.load(Ordering::Acquire);
    if tid != 0 {
        boost_maker_thread(tid);
    }
    p.completion.wait(started, left, || {
        p.made.get().is_some() || p.in_driver_backoff(crate::host::now_ms())
    });
}

#[inline]
const fn driver_retry_delay_ms(attempt: u8) -> u64 {
    let shift = if attempt > 3 { 3 } else { attempt };
    1_000_u64 << (shift as u32)
}

#[cfg(test)]
#[test]
fn driver_retry_backoff_doubles_and_stops_at_retry_limit() {
    assert_eq!(driver_retry_delay_ms(0), 1_000);
    assert_eq!(driver_retry_delay_ms(1), 2_000);
    assert_eq!(driver_retry_delay_ms(2), 4_000);
    assert_eq!(driver_retry_delay_ms(3), 8_000);
    assert_eq!(driver_retry_delay_ms(9), 8_000);
    let p = Pending::new(Vec::new(), None);
    assert!(!p.in_driver_backoff(0));
    for _ in 0..4 {
        assert!(p.schedule_driver_retry());
        assert_eq!(p.queue_state.load(Ordering::Acquire), NOT_QUEUED);
        let until = p.retry_after_ms.load(Ordering::Acquire);
        assert!(until > 0);
        assert!(p.in_driver_backoff(until - 1));
        assert!(!p.in_driver_backoff(until));
    }
    assert!(!p.schedule_driver_retry());
    assert_eq!(p.retry_after_ms.load(Ordering::Acquire), 0);
}

/// Computes the per-pipeline `warm-manifest-v2.bin` scope shared by runtime
/// `Pending::entry_scope` and offline `pipeline::precompile`.
pub(super) fn entry_scope_for(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, is_quad: bool) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(&(shaders.len() as u32).to_le_bytes());
    for s in shaders {
        h.update(s.stage.as_bytes());
        h.update(&[0]);
        h.update(s.hash.as_bytes());
        h.update(&s.rules_hash());
    }
    h.update(&[u8::from(is_quad)]);
    let topo = graphics.map_or(0i32, |g| g.topology.0);
    h.update(&topo.to_le_bytes());
    let full = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full.as_bytes()[..16]);
    out
}

/// Raw 16-byte form of [`quad_key`] matching `Pending::quad_of` byte-for-byte.
pub(super) fn quad_key_bytes(base_key: [u8; 16]) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 32];
    for (i, byte) in base_key.into_iter().enumerate() {
        buf[i * 2] = HEX[usize::from(byte >> 4)];
        buf[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
    }
    let mut h = blake3::Hasher::new();
    h.update(&buf);
    h.update(b" quad mask");
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> InlineKey {
    let mut h = blake3::Hasher::new();
    h.update(key.as_bytes());
    h.update(b" quad mask");
    InlineKey::from_hash(h.finalize())
}

fn ab_key(key: &str) -> InlineKey {
    let mut h = blake3::Hasher::new();
    h.update(key.as_bytes());
    h.update(crate::host::shader_ab::B_SUFFIX.as_bytes());
    InlineKey::from_hash(h.finalize())
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<crate::host::FastMap<[u8; 16], Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let (p, inserted) = {
        let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let map = shared.get_or_insert_with(Default::default);
        let key = p.key.raw();
        let inserted = !map.contains_key(&key);
        let p = map.entry(key).or_insert_with(|| Arc::new(p));
        (p.clone(), inserted)
    };
    if inserted {
        record_stream_reverse_index(&p);
        if !p.computes() && p.graphics.is_some() {
            family_index::record(&p);
        }
    }
    p
}

/// `LARP_PIPELINES_RELEASE` (default: on under memory pressure; `0`/`off` disables;
/// `always` releases idle pipelines unconditionally for testing): releases idle graphics
/// pipelines unused for 5+ minutes (`IDLE_SECS`) when system commit >= 85% or process
/// private bytes >= 70% of physical RAM (5% hysteresis off), freeing hundreds of MiB of
/// driver PSO memory on 16-32 GB machines without hurting gameplay or dropping draws
/// (ported from `05-larp-dilih` `chunks/pressure.rs` + `make/chunked.rs`, native without
/// position hooks).
const PRESSURE_IDLE_SECS: f64 = 300.0;
const PRESSURE_IDLE_CRIT_RAM_SECS: f64 = 60.0;
const PRESSURE_BATCH: usize = 256;
const PRESSURE_EVERY_SECS: u64 = 30;
const PRESSURE_COMMIT_ON_PCT: u64 = 85;
const PRESSURE_PRIVATE_ON_PCT: u64 = 70;
const PRESSURE_OFF_BELOW: u64 = 5;
const PRESSURE_EST_KB: u64 = 134;
const PRESSURE_LOGGED_ASKS: u64 = 20;
const GRAVE_FRAMES: u64 = 300;
/// Live graphics PSO watermarks when NVIDIA's driver shader heap is still at
/// `<= 512 MiB` (`ButterCream#32`/`#34`): proactively release idle graphics PSOs
/// back to the on-disk pipeline library before the 512 MiB heap overflows with
/// `0x887A0005` `DXGI_ERROR_DEVICE_REMOVED`. Zero effect on `>= 1024 MiB` NVIDIA
/// profiles or AMD/Intel GPUs.
const NV_SMALL_HEAP_KEEP_HI: u64 = 2_400;
const NV_SMALL_HEAP_KEEP_LO: u64 = 2_000;
const NV_SMALL_HEAP_KEEP_CRIT: u64 = 3_200;

fn nv_shader_heap_pressure(was_nv: bool, nv_heap_mb: Option<u32>, kept_draws: u64) -> (bool, bool) {
    if !nv_heap_mb.is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB) {
        return (false, false);
    }
    let threshold = if was_nv { NV_SMALL_HEAP_KEEP_LO } else { NV_SMALL_HEAP_KEEP_HI };
    let active = kept_draws >= threshold;
    let short_idle = kept_draws >= NV_SMALL_HEAP_KEEP_CRIT;
    (active, short_idle)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PressureMode {
    Off,
    Pressure,
    Always,
}

fn parse_pressure_mode(v: Option<&str>) -> PressureMode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => PressureMode::Off,
        Some("always") => PressureMode::Always,
        _ => PressureMode::Pressure,
    }
}

fn pressure_mode() -> PressureMode {
    static MODE: OnceLock<PressureMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_pressure_mode(std::env::var("LARP_PIPELINES_RELEASE").ok().as_deref());
        tracing::info!(
            mode = ?m,
            idle_s = PRESSURE_IDLE_SECS,
            commit_pct = PRESSURE_COMMIT_ON_PCT,
            private_of_ram_pct = PRESSURE_PRIVATE_ON_PCT,
            "pipelines release: idle graphics PSOs unused 5+ minutes are released under memory pressure \
             (LARP_PIPELINES_RELEASE: 0 off, always for testing)"
        );
        m
    })
}

fn short_of_memory(was: bool, private: u64, commit: u64, limit: u64, ram: u64) -> Option<&'static str> {
    let pct = |part: u64, whole: u64| part.saturating_mul(100).checked_div(whole).unwrap_or(0);
    let less = if was { PRESSURE_OFF_BELOW } else { 0 };
    if limit > 0 && pct(commit, limit) >= PRESSURE_COMMIT_ON_PCT - less {
        Some("commit")
    } else if ram > 0 && pct(private, ram) >= PRESSURE_PRIVATE_ON_PCT - less {
        Some("private bytes")
    } else {
        None
    }
}

fn frame_before(samples: &VecDeque<(f64, u64)>, now_s: f64, idle_s: f64) -> Option<u64> {
    samples.iter().rev().find(|(t, _)| *t <= now_s - idle_s).map(|(_, f)| *f)
}

/// Monotonic build sequence for reverse-build-order (`sooner`) eviction of
/// unrequested precompiled PSOs (`FN2-P0.9`, `121-cointosser` `pipelines.rs:143`).
static MADE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Eviction order for `(last_used_turn, made_seq)` where `last_used_turn == 0`
/// means no draw ever requested the pipeline:
/// - Unrequested PSOs (`0`) always go before requested PSOs (`> 0`).
/// - Among unrequested PSOs, **last-built** goes first (reverse build order,
///   preserving likeliest-first precompiled PSOs).
/// - Among requested PSOs, **oldest-used** goes first (breaking ties by earliest built).
pub(crate) fn sooner_eviction(a: (u64, u64), b: (u64, u64)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then_with(|| if a.0 == 0 { b.1.cmp(&a.1) } else { a.1.cmp(&b.1) })
}

#[cfg(test)]
fn pick_oldest(cands: &[u64], cutoff: u64, max: usize) -> Vec<usize> {
    let mut picked: Vec<usize> = (0..cands.len())
        .filter(|&i| cands[i] != u64::MAX && cands[i] <= cutoff)
        .collect();
    picked.sort_by_key(|&i| cands[i]);
    picked.truncate(max);
    picked
}

fn pick_eviction_order(cands: &[(u64, u64)], cutoff: u64, max: usize) -> Vec<usize> {
    let mut picked: Vec<usize> = (0..cands.len())
        .filter(|&i| cands[i].0 == 0 || cands[i].0 <= cutoff)
        .collect();
    picked.sort_by(|&a, &b| sooner_eviction(cands[a], cands[b]));
    picked.truncate(max);
    picked
}

/// Minimum available physical RAM (MiB) below which idle graphics PSO release
/// engages (`LARP_KEEP_MIN_FREE_MB`, `20-tequila`, default `2560` MiB, `+512 MiB`
/// hysteresis off; `0` disables the physical-RAM floor check).
const DEFAULT_KEEP_MIN_FREE_MB: u64 = 2560;
const KEEP_MIN_FREE_HYSTERESIS_BYTES: u64 = 512 << 20;

fn keep_min_free_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_KEEP_MIN_FREE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_KEEP_MIN_FREE_MB)
            .saturating_mul(1 << 20)
    })
}

fn short_of_memory_with_free(
    was: bool,
    private: u64,
    commit: u64,
    limit: u64,
    ram: u64,
    avail_phys: u64,
    min_free: u64,
) -> Option<&'static str> {
    if let Some(why) = short_of_memory(was, private, commit, limit, ram) {
        return Some(why);
    }
    if min_free > 0 {
        let floor = if was { min_free.saturating_add(KEEP_MIN_FREE_HYSTERESIS_BYTES) } else { min_free };
        if avail_phys < floor {
            return Some("free RAM");
        }
    }
    None
}

fn process_memory_figures() -> Option<(u64, u64, u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: current process and sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return None;
    }
    // SAFETY: plain data filled by `GlobalMemoryStatusEx`.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let private = c.PagefileUsage as u64;
    let limit = m.ullTotalPageFile;
    let commit = limit.saturating_sub(m.ullAvailPageFile);
    let ram = m.ullTotalPhys;
    let avail_phys = m.ullAvailPhys;
    Some((private, commit, limit, ram, avail_phys))
}

struct Graved(#[allow(dead_code)] Box<Option<HostPipeline>>);
// SAFETY: D3D12 objects inside `HostPipeline` are free-threaded (same as `Pending`).
unsafe impl Send for Graved {}

/// Minimum wall-clock age before a pressure-evicted pipeline in `GRAVE` can be
/// freed, guarding against bursts of 300 fast menu/loading frames (`[CLEAN-ROOM]`
/// PSO UAF guard).
const GRAVE_MIN_AGE: Duration = Duration::from_secs(5);

static ASKED_GRAPHICS: Mutex<Vec<Arc<Pending>>> = Mutex::new(Vec::new());
static GRAVE: Mutex<VecDeque<(u64, Instant, Graved)>> = Mutex::new(VecDeque::new());
static GRAVE_LEN: AtomicUsize = AtomicUsize::new(0);
static PRESSURE_SHORT: AtomicBool = AtomicBool::new(false);
static PRESSURE_NV_HEAP: AtomicBool = AtomicBool::new(false);
static PRESSURE_RELEASED: AtomicU64 = AtomicU64::new(0);
static PRESSURE_GROWTH_SKIPS: AtomicU64 = AtomicU64::new(0);
static PRESSURE_RELOADED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRESSURE_WAIT_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Emergency physical-RAM floor below which PSO eviction runs even if the
/// pagefile still has growth headroom on disk (`512 MiB`).
const PRESSURE_PHYS_EMERGENCY_BYTES: u64 = 512 << 20;

/// Kill-switch `LARP_PIPELINES_RELEASE_GROWTH_GUARD=0` restores legacy raw
/// `commit_pct`-only PSO eviction on auto-expanding-pagefile PCs.
fn release_growth_guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_PIPELINES_RELEASE_GROWTH_GUARD")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Suppresses live-PSO commit eviction while Windows' auto-expanding pagefile
/// keeps total usable commit headroom healthy (`>= commit_pressure::NORMAL_FROM`,
/// 5 GiB) and free physical RAM is above the emergency floor (`512 MiB`).
/// On fixed-pagefile PCs (`growth == 0`), `usable_headroom` drops below 5 GiB
/// and eviction still engages to prevent Win32 `1455` crashes.
#[inline]
fn commit_headroom_guards_pso_release(
    growth_guard_on: bool,
    avail_phys: u64,
    usable_headroom: Option<u64>,
) -> bool {
    growth_guard_on
        && avail_phys >= PRESSURE_PHYS_EMERGENCY_BYTES
        && usable_headroom.is_some_and(|h| h >= crate::commit_pressure::NORMAL_FROM)
}

struct PressureState {
    t0: Instant,
    samples: VecDeque<(f64, u64)>,
    last_sample: Option<Instant>,
    last_pass: Option<Instant>,
}

static PRESSURE_STATE: Mutex<Option<PressureState>> = Mutex::new(None);

#[inline]
fn grave_ready_to_bury(at_frame: u64, now_frame: u64, at_time: Instant, now_time: Instant) -> bool {
    now_frame.saturating_sub(at_frame) >= GRAVE_FRAMES
        && now_time.saturating_duration_since(at_time) >= GRAVE_MIN_AGE
}

fn bury_graved(now_frame: u64) {
    if GRAVE_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    let now_time = Instant::now();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    while grave
        .front()
        .is_some_and(|(at, at_time, _)| grave_ready_to_bury(*at, now_frame, *at_time, now_time))
    {
        if let Some((_, _, g)) = grave.pop_front() {
            GRAVE_LEN.fetch_sub(1, Ordering::Relaxed);
            crate::host::retire(g);
        }
    }
}

fn take_back_for_pressure(p: &Pending, frame: u64, cutoff: u64) -> bool {
    let taken = {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if p.queue_state.load(Ordering::Relaxed) != MAKING
            || p.maker_tid.load(Ordering::Acquire) != 0
            || !matches!(p.made.get(), Some(Some(_)))
        {
            return false;
        }
        let last = p.last_used.load(Ordering::Relaxed);
        let asked = p.asked.load(Ordering::Relaxed);
        if asked != u64::MAX && (last == u64::MAX || last > cutoff) {
            return false;
        }
        p.pressed.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let recheck_last = p.last_used.load(Ordering::SeqCst);
        if asked != u64::MAX && (recheck_last == u64::MAX || recheck_last > cutoff) {
            p.pressed.store(false, Ordering::Release);
            return false;
        }
        let taken = p.made.take();
        if taken.is_none() {
            p.pressed.store(false, Ordering::Release);
            return false;
        }
        super::bump_invalidation_epoch();
        p.queue_state.store(NOT_QUEUED, Ordering::Release);
        p.warmed.store(true, Ordering::Relaxed);
        taken
    };
    let Some(taken) = taken else {
        return false;
    };
    KEPT_FOR_DRAWS.fetch_sub(1, Ordering::Relaxed);
    GRAVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((frame, Instant::now(), Graved(taken)));
    GRAVE_LEN.fetch_add(1, Ordering::Relaxed);
    true
}

fn note_pressure_reload(waited: Duration, made: bool, key: &str) {
    let idx = usize::from(!made);
    let n = PRESSURE_RELOADED[idx].fetch_add(1, Ordering::Relaxed) + 1;
    let us = waited.as_micros() as u64;
    PRESSURE_WAIT_US[0].fetch_add(us, Ordering::Relaxed);
    PRESSURE_WAIT_US[1].fetch_max(us, Ordering::Relaxed);
    let total = PRESSURE_RELOADED[0].load(Ordering::Relaxed) + PRESSURE_RELOADED[1].load(Ordering::Relaxed);
    if total <= PRESSURE_LOGGED_ASKS || !made {
        tracing::info!(
            made,
            waited_ms = format_args!("{:.2}", us as f64 / 1e3),
            asked_again = n,
            key,
            "pipelines release: asked again after pressure release (reloaded from blob; {})",
            if made { "draw waited, not skipped" } else { "still not made: draw dropped" }
        );
    }
}

/// Periodic 1-second hook called from `host.rs`. Samples frame timestamps every 5 s,
/// drains [`GRAVE`] once `>= GRAVE_FRAMES` have elapsed, and every 30 s under memory
/// pressure releases up to [`PRESSURE_BATCH`] oldest graphics PSOs unused `>= 300 s`
/// whose blobs exist on disk.
pub(crate) fn pressure_pass() {
    let mode = pressure_mode();
    if mode == PressureMode::Off {
        return;
    }
    let frame = crate::frame::current();
    bury_graved(frame);
    if !gameplay_live() {
        return;
    }
    let now = Instant::now();
    let (cutoff_300, cutoff_60) = {
        let mut guard = PRESSURE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let st = guard.get_or_insert_with(|| PressureState {
            t0: now,
            samples: VecDeque::new(),
            last_sample: None,
            last_pass: None,
        });
        let now_s = now.duration_since(st.t0).as_secs_f64();
        if st
            .last_sample
            .is_none_or(|at| now.duration_since(at) >= Duration::from_secs(5))
        {
            st.last_sample = Some(now);
            st.samples.push_back((now_s, frame));
            while st
                .samples
                .front()
                .is_some_and(|(t, _)| *t < now_s - PRESSURE_IDLE_SECS - 120.0)
            {
                st.samples.pop_front();
            }
        }
        if st
            .last_pass
            .is_some_and(|at| now.duration_since(at) < Duration::from_secs(PRESSURE_EVERY_SECS))
        {
            return;
        }
        st.last_pass = Some(now);
        (
            frame_before(&st.samples, now_s, PRESSURE_IDLE_SECS),
            frame_before(&st.samples, now_s, PRESSURE_IDLE_CRIT_RAM_SECS),
        )
    };
    // Evict any re-opened `ID3D12PipelineLibrary1` shards idle for >= 120s (`V3-4.5`).
    super::blobs::evict_sealed_shards(7200);
    let mut use_short_idle = false;
    let why = match mode {
        PressureMode::Always => Some("always (LARP_PIPELINES_RELEASE=always)"),
        PressureMode::Pressure => {
            let Some((private, commit, limit, ram, avail_phys)) = process_memory_figures() else {
                return;
            };
            let was = PRESSURE_SHORT.load(Ordering::Relaxed);
            // Only shrink the idle PSO release window to 60s when OOM is truly imminent
            // (`commit_pct >= 96` or `avail_phys < 1 GiB && commit_pct >= 94`), and stay calm
            // while `commit_pct < 94` (unless `avail_phys < 1 GiB && commit_pct >= 90`) —
            // on Windows `ullAvailPhys` dips transiently under RPF/file-cache pressure while
            // commit is only ~85–88%, and evicting 150–430 PSOs frees only ~19–56 MB while
            // causing synchronous `40–85 ms` `PipelineMake` reload hitches (V3 §8)!
            let commit_pct = limit.checked_div(100).map_or(0, |u| commit.checked_div(u).unwrap_or(0));
            let raw_mem_trigger = commit_pct >= 94 || (avail_phys < (1 << 30) && commit_pct >= 90);
            let growth_guard = raw_mem_trigger
                && commit_headroom_guards_pso_release(
                    release_growth_guard_on(),
                    avail_phys,
                    crate::commit_pressure::last_headroom_bytes(),
                );
            if growth_guard {
                let skips = PRESSURE_GROWTH_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
                if skips == 1 || skips.is_power_of_two() {
                    tracing::info!(
                        skips,
                        commit_pct,
                        private_mb = private >> 20,
                        commit_mb = commit >> 20,
                        limit_mb = limit >> 20,
                        avail_phys_mb = avail_phys >> 20,
                        usable_headroom_mb = crate::commit_pressure::last_headroom_bytes().unwrap_or(0) >> 20,
                        "pipelines release: skipped commit/private eviction — auto-expanding pagefile headroom healthy (LARP_PIPELINES_RELEASE_GROWTH_GUARD=0 disables)"
                    );
                }
            }
            if !growth_guard && (commit_pct >= 96 || (avail_phys < (1 << 30) && commit_pct >= 94)) {
                use_short_idle = true;
            }
            let why_mem = if !raw_mem_trigger || growth_guard {
                None
            } else {
                short_of_memory_with_free(was, private, commit, limit, ram, avail_phys, keep_min_free_bytes())
            };
            if why_mem.is_some() != was {
                PRESSURE_SHORT.store(why_mem.is_some(), Ordering::Relaxed);
                tracing::info!(
                    short = why_mem.is_some(),
                    why = why_mem.unwrap_or("-"),
                    private_mb = private >> 20,
                    commit_mb = commit >> 20,
                    limit_mb = limit >> 20,
                    ram_mb = ram >> 20,
                    "pipelines release: memory pressure {}",
                    if why_mem.is_some() {
                        "began: idle graphics pipelines will be released"
                    } else {
                        "over"
                    }
                );
            }
            let was_nv = PRESSURE_NV_HEAP.load(Ordering::Relaxed);
            let heap_mb = nv_shader_heap_mb();
            let kept_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed);
            let (nv_active, nv_short) = nv_shader_heap_pressure(was_nv, heap_mb, kept_draws);
            if nv_active != was_nv {
                PRESSURE_NV_HEAP.store(nv_active, Ordering::Relaxed);
                tracing::info!(
                    short = nv_active,
                    nv_shader_heap_mb = heap_mb.unwrap_or(0),
                    kept_for_draws = kept_draws,
                    kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
                    "pipelines release: <=512 MiB NVIDIA shader heap pressure {}",
                    if nv_active {
                        "began: idle graphics pipelines will be released (run `larp nv-profile --mb 1024` to lift)"
                    } else {
                        "over"
                    }
                );
            }
            if nv_active {
                use_short_idle |= nv_short;
            }
            why_mem.or_else(|| nv_active.then_some("nv shader heap (<=512 MiB)"))
        }
        PressureMode::Off => None,
    };
    let cutoff = if use_short_idle { cutoff_60.or(cutoff_300) } else { cutoff_300 };
    let (Some(why), Some(cutoff)) = (why, cutoff) else {
        return;
    };
    if super::blobs::dir().is_none() {
        return;
    }
    let mut candidates: Vec<Arc<Pending>> = ASKED_GRAPHICS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|p| {
            let last = p.last_used.load(Ordering::Relaxed);
            last != u64::MAX
                && last <= cutoff
                && matches!(p.made.get(), Some(Some(_)))
                && !p.computes()
                && !p.lasting()
                && p.base.is_none()
                && has_blob(p)
        })
        .cloned()
        .collect();
    // Include unrequested precompiled/resident graphics PSOs so reverse-build-order
    // (`sooner_eviction`) trims them before any draw-requested PSO (`FN2-P0.9`).
    if let Some(shared) = SHARED.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        for p in shared.values() {
            if p.asked.load(Ordering::Relaxed) == u64::MAX
                && matches!(p.made.get(), Some(Some(_)))
                && !p.computes()
                && !p.lasting()
                && p.base.is_none()
                && has_blob(p)
            {
                candidates.push(Arc::clone(p));
            }
        }
    }
    if candidates.is_empty() {
        return;
    }
    let keys: Vec<(u64, u64)> = candidates
        .iter()
        .map(|p| {
            let turn = if p.asked.load(Ordering::Relaxed) == u64::MAX {
                0
            } else {
                p.last_used.load(Ordering::Relaxed)
            };
            (turn, p.made_seq.load(Ordering::Relaxed))
        })
        .collect();
    let mut released = 0u64;
    for i in pick_eviction_order(&keys, cutoff, PRESSURE_BATCH) {
        if take_back_for_pressure(&candidates[i], frame, cutoff) {
            released += 1;
        }
    }
    if released > 0 {
        let total = PRESSURE_RELEASED.fetch_add(released, Ordering::Relaxed) + released;
        tracing::info!(
            released,
            est_mb_freed = released * PRESSURE_EST_KB / 1024,
            released_total = total,
            est_mb_freed_total = total * PRESSURE_EST_KB / 1024,
            why,
            "pipelines release: released idle graphics PSOs unused 5+ minutes (reloaded from blob on next draw)"
        );
    }
}

/// Hands `p` to the workers unless it is queued or made, deferred by `LARP_WARM`,
/// or one of its shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>, _from_title: bool) -> bool {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) || p.shaders.is_empty() || super::skipped_shader(&p.shaders).is_some() {
        return false;
    }
    if p.computes() && !OFFLINE_PRECOMPILE.load(Ordering::Relaxed) {
        if let Some(opening) = super::opening::previous()
            && !opening.contains(p.key())
        {
            // Warm non-opening compute PSOs onto disk at boot (skipped if already on
            // disk, released immediately after saving blob) so first dispatch loads
            // from blob in ~1 ms instead of stalling on a multi-second cold compile.
            p.lazy.store(true, Ordering::Relaxed);
        } else if !super::opening::enabled()
            && HOLD.load(Ordering::Acquire)
            && let Some(keep_eager) = super::opening::bg_keep_eager()
            && super::opening::should_defer_compute_to_bg(
                true,
                false,
                has_blob(p) || BG_COMPUTE_VAULT_FALLBACK.load(Ordering::Acquire),
                keep_eager.contains(p.key()),
                false,
                true,
            )
            && defer_compute_to_bg(p)
        {
            return false;
        }
    } else if !p.computes()
        && !OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
        && HOLD.load(Ordering::Acquire)
        && let Some(keep_eager) = super::opening::bg_keep_eager_graphics()
        && super::opening::should_defer_gfx_to_bg(
            super::opening::bg_gfx_enabled(),
            true,
            has_blob(p) || BG_COMPUTE_VAULT_FALLBACK.load(Ordering::Acquire),
            keep_eager.contains(p.key()),
            p.culls() || p.lasting(),
            false,
            true,
        )
        && defer_gfx_to_bg(p)
    {
        return false;
    }
    if warm::defers(p) {
        return false;
    }
    start(p, QUEUED);
    true
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    queue(&p, true);
    p
}

/// Compact 128-bit signature of a pipeline's `(stage, shader_hash)` list so
/// [`listed`] can promote shader-set siblings in a single catalog pass.
pub(super) fn shader_set_sig_raw(shaders: &[(&'static str, u64)]) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut h = blake3::Hasher::new();
    for &(stage, hash) in shaders {
        let mut buf = [0u8; 16];
        for (i, byte) in hash.to_be_bytes().into_iter().enumerate() {
            buf[i * 2] = HEX[usize::from(byte >> 4)];
            buf[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
        }
        h.update(stage.as_bytes());
        h.update(&[0]);
        h.update(&buf);
        h.update(&[0]);
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Opt-in `LARP_PRELOAD_D3D_CACHE_OFF=1` (`Mangrove dba7db4`, native Windows only):
/// disables D3D12's implicit driver cache during startup warmup hold via
/// `ID3D12Device9::ShaderCacheControl` so our disk blob cache does not fight
/// implicit driver-cache I/O; restored immediately when the hold ends.
static PRELOAD_CACHE: Mutex<Option<windows::Win32::Graphics::Direct3D12::ID3D12Device9>> = Mutex::new(None);
static WARM_HOLD_ENDED_CB: OnceLock<fn()> = OnceLock::new();
static WARM_HOLD_ENDED_FIRED: AtomicBool = AtomicBool::new(false);

/// Registers a one-shot callback fired when startup warmup hold ends (used by
/// `pgo-generate` builds to reset LLVM profile counters before gameplay).
pub fn on_warm_hold_ended(f: fn()) {
    let _ = WARM_HOLD_ENDED_CB.set(f);
}

fn preload_cache_requested(value: Option<&str>, wine: bool, is_amd: bool) -> bool {
    if wine {
        return false;
    }
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        // On AMD RDNA (with Windows Developer Mode enabled), `IMPLICIT_DRIVER_MANAGED`
        // backs AMD's live DxCache ISA cache; disabling it collapses warmup >500x
        // (~4s -> 36-60m). Keep default-ON on non-AMD (NVIDIA `DXCache`) where Windows
        // `D3DSCache` holds the ISA, and honor explicit `=1`/`=0` overrides everywhere.
        _ => !is_amd,
    }
}

/// Once-per-`(exe, driver, cache_file)` stale/dropped `D3DSCache` detector
/// (`NS3-9.1` / `20-tequila 3de2fbab`). Counts disk-blob loads taking `>= 50 ms`;
/// at `>= 40` writes a persistent marker file and logs once (NEVER deletes
/// `D3DSCache`, zero boot loops).
const STALE_SLOW_LOAD_MS: u64 = 50;
const STALE_SLOW_LOAD_COUNT: u32 = 40;
static STALE_SLOW_BLOB_LOADS: AtomicU32 = AtomicU32::new(0);
static STALE_CACHE_LOGGED: AtomicBool = AtomicBool::new(false);

fn stale_marker_path(
    dir: &std::path::Path,
    exe_hash: u64,
    driver: i64,
    cache_id: (u64, u64, u64),
) -> std::path::PathBuf {
    dir.join(format!(
        "stale-{exe_hash:016x}-{:016x}-{:016x}-{:016x}-{:016x}.mark",
        driver as u64, cache_id.0, cache_id.1, cache_id.2
    ))
}

fn stale_cache_record(
    slow_count: u32,
    dir: &std::path::Path,
    exe_hash: u64,
    driver: i64,
    cache_id: (u64, u64, u64),
) -> (bool, bool) {
    if slow_count < STALE_SLOW_LOAD_COUNT {
        return (false, false);
    }
    let path = stale_marker_path(dir, exe_hash, driver, cache_id);
    if path.is_file() {
        return (false, true);
    }
    let payload = format!(
        "exe={exe_hash:016x} driver={} bucket={:016x} file={:016x} made={} slow={slow_count}\n",
        driver as u64, cache_id.0, cache_id.1, cache_id.2
    );
    let wrote = std::fs::write(&path, payload).is_ok();
    (wrote, false)
}

fn note_blob_load_for_stale_cache(from_blob: bool, elapsed: Duration) {
    if !from_blob || elapsed < Duration::from_millis(STALE_SLOW_LOAD_MS) {
        return;
    }
    let count = STALE_SLOW_BLOB_LOADS.fetch_add(1, Ordering::Relaxed) + 1;
    if count < STALE_SLOW_LOAD_COUNT || STALE_CACHE_LOGGED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(dir) = super::blobs::dir() else { return };
    let Some(cache_id) = crate::drivercache::d3dscache_identity() else { return };
    let exe = std::env::current_exe().ok().map_or(0u64, |p| {
        let h = blake3::hash(p.to_string_lossy().as_bytes());
        u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
    });
    let driver = driver_version();
    let (marked, already) = stale_cache_record(count, dir, exe, driver, cache_id);
    if marked {
        tracing::warn!(
            stale_slow_blob_loads = count,
            min_ms = STALE_SLOW_LOAD_MS,
            exe_hash = format_args!("{exe:016x}"),
            driver,
            "pipeline: D3DSCache dropped precompiled entries ({count} slow >=50ms disk-blob loads); marked once for this (exe, driver, cache_file) (never deletes D3DSCache)"
        );
    } else if already {
        tracing::info!(
            stale_slow_blob_loads = count,
            "pipeline: D3DSCache stale marker already present for this (exe, driver, cache_file); suppressing repeat mark"
        );
    }
}

fn preload_cache_begin() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    let Some(h) = crate::host::host() else { return };
    if crate::drivercache::d3dscache_truncated() {
        if crate::drivercache::d3dscache_emptied() {
            tracing::warn!(
                "pipeline: Windows D3DSCache was emptied (< 1/4 of prior recorded size); keeping implicit driver shader cache enabled for refill (B-08/BNT-015)"
            );
        } else {
            tracing::warn!(
                "pipeline: Windows D3DSCache truncated (< code_bytes/4); keeping implicit driver shader cache enabled"
            );
        }
        return;
    }
    let value = std::env::var("LARP_PRELOAD_D3D_CACHE_OFF").ok();
    if !preload_cache_requested(value.as_deref(), crate::host::on_wine(), h.is_amd()) {
        return;
    }
    let Ok(device) = h.device.cast::<ID3D12Device9>() else {
        tracing::debug!("pipeline cache control unavailable: ID3D12Device9 missing");
        return;
    };
    let mut slot = PRELOAD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() || !HOLD.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: live device, documented implicit cache kind and disable flag.
    // Disable ONLY `IMPLICIT_DRIVER_MANAGED` (`NVIDIA\DXCache`, which bloats RAM
    // and stalls on cold map) — NEVER `IMPLICIT_D3D_CACHE_FOR_DRIVER` (Windows
    // `D3DSCache`, which holds the final GPU ISA; `FN2-P0.6` / `A3` / `121-cointosser`).
    match unsafe {
        device.ShaderCacheControl(
            D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED,
            D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE,
        )
    } {
        Ok(()) => {
            *slot = Some(device);
            tracing::info!("implicit driver-managed shader cache disabled during pipeline warmup (LARP_PRELOAD_D3D_CACHE_OFF=0 restores, keeping Windows D3DSCache enabled)");
        }
        Err(e) => tracing::debug!(error = %e, "implicit driver-managed shader cache unchanged (Developer Mode off or unsupported)"),
    }
}

fn preload_cache_end() {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut slot = PRELOAD_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = slot.as_ref() {
        // SAFETY: restore only the cache this device successfully disabled.
        match unsafe {
            device.ShaderCacheControl(
                D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED,
                D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE,
            )
        } {
            Ok(()) => {
                *slot = None;
                tracing::info!("implicit driver-managed shader cache restored");
            }
            Err(e) => tracing::warn!(error = %e, "could not restore implicit driver-managed shader cache"),
        }
    }
}

static HOLD_BEGAN: OnceLock<Instant> = OnceLock::new();
static HOLD_TRANSLATE_NS: AtomicU64 = AtomicU64::new(0);
static HOLD_HOST_NS: AtomicU64 = AtomicU64::new(0);
static SIBLINGS_DEFERRED: AtomicU64 = AtomicU64::new(0);
static BG_COMPUTE_QUEUED: AtomicU64 = AtomicU64::new(0);
static BG_COMPUTE_VAULT_FALLBACK: AtomicBool = AtomicBool::new(false);
static BG_GFX_QUEUED: AtomicU64 = AtomicU64::new(0);

fn select_bg_compute_defers(
    bg_enabled: bool,
    lazy_policy: bool,
    offline: bool,
    holding: bool,
    exact_flags: &[bool],
    vault_pipeline_count: usize,
) -> (Vec<bool>, bool) {
    let exact_hits = exact_flags.iter().filter(|&&b| b).count();
    let use_vault_fallback =
        bg_enabled && !lazy_policy && !offline && holding && exact_hits == 0 && vault_pipeline_count > 0;
    let defer = exact_flags
        .iter()
        .map(|&exact_hit| {
            let is_cached =
                super::opening::bg_compute_candidate_is_warm(exact_hit, exact_hits, vault_pipeline_count);
            super::opening::should_defer_compute_to_bg(
                bg_enabled,
                lazy_policy,
                is_cached,
                false,
                offline,
                holding,
            )
        })
        .collect();
    (defer, use_vault_fallback)
}

struct BgComputeState {
    started: bool,
    queuing: bool,
    pending: Vec<Arc<Pending>>,
}

impl BgComputeState {
    const fn new() -> Self {
        Self { started: false, queuing: false, pending: Vec::new() }
    }

    fn defer_if_not_started(&mut self, p: &Arc<Pending>) -> bool {
        if self.started {
            return false;
        }
        if !p.deferred.swap(true, Ordering::Relaxed) {
            self.pending.push(Arc::clone(p));
            BG_COMPUTE_QUEUED.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    #[cfg(test)]
    fn take_and_start(&mut self) -> Vec<Arc<Pending>> {
        self.started = true;
        std::mem::take(&mut self.pending)
    }

    fn begin_handoff(&mut self) -> Vec<Arc<Pending>> {
        self.started = true;
        self.queuing = true;
        std::mem::take(&mut self.pending)
    }

    fn finish_handoff(&mut self) {
        self.queuing = false;
    }

    fn has_unstarted_or_queuing(&self) -> bool {
        (!self.started && !self.pending.is_empty()) || self.queuing
    }

    fn pending_count(&self) -> usize {
        let unstarted = if !self.started { self.pending.len() } else { 0 };
        unstarted.saturating_add(usize::from(self.queuing))
    }
}

static BG_COMPUTE: Mutex<BgComputeState> = Mutex::new(BgComputeState::new());
static BG_GFX: Mutex<BgComputeState> = Mutex::new(BgComputeState::new());

fn bg_pending_total(bg_gfx: usize, bg_compute: usize, waiting: u64) -> usize {
    bg_gfx
        .saturating_add(bg_compute)
        .saturating_add(usize::try_from(waiting).unwrap_or(usize::MAX))
}

/// Total background PSO compiles still unstarted, handing off, queued, or
/// in-flight (`BG_GFX` + `BG_COMPUTE` + `WAITING`). `0` means zero background
/// PSO compiles remain across handoff and worker queues.
pub(crate) fn bg_gfx_pending_count() -> usize {
    let bg_compute = BG_COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).pending_count();
    let bg_gfx = BG_GFX.lock().unwrap_or_else(|e| e.into_inner()).pending_count();
    let waiting = WAITING.load(Ordering::Acquire);
    bg_pending_total(bg_gfx, bg_compute, waiting)
}

fn bg_compute_pending_handoff() -> bool {
    BG_COMPUTE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .has_unstarted_or_queuing()
        || BG_GFX
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_unstarted_or_queuing()
}

fn defer_gfx_to_bg(p: &Arc<Pending>) -> bool {
    let mut state = BG_GFX.lock().unwrap_or_else(|e| e.into_inner());
    if state.started {
        return false;
    }
    if !p.deferred.swap(true, Ordering::Relaxed) {
        state.pending.push(Arc::clone(p));
        BG_GFX_QUEUED.fetch_add(1, Ordering::Relaxed);
    }
    true
}

fn start_bg_gfx_warm() {
    if !super::opening::bg_gfx_enabled()
        || warm::mode() == warm::WarmMode::Off
        || OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
    {
        return;
    }
    let _ = std::thread::Builder::new().name("larp-bg-gfx-warm".into()).spawn(|| {
        struct HandoffGuard;
        impl Drop for HandoffGuard {
            fn drop(&mut self) {
                BG_GFX.lock().unwrap_or_else(|e| e.into_inner()).finish_handoff();
            }
        }
        let wait_start = Instant::now();
        while !LISTED_QUEUED.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(25));
        }
        let pending = BG_GFX.lock().unwrap_or_else(|e| e.into_inner()).begin_handoff();
        let handoff = HandoffGuard;
        if pending.is_empty()
            || PRELOAD_CARD.is_stopped()
            || crate::commit_pressure::play_warm_stopped()
        {
            drop(handoff);
            maybe_evict_disk_backed();
            return;
        }
        let mut batch: Vec<Arc<Pending>> = Vec::with_capacity(pending.len());
        for p in pending {
            p.deferred.store(false, Ordering::Relaxed);
            if p.made.get().is_some()
                || p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
                || p.warmed.load(Ordering::Relaxed)
                || p.shaders.is_empty()
                || is_bad_key(p.key())
                || crashed::is_listed(p.key())
                || super::skipped_shader(&p.shaders).is_some()
            {
                continue;
            }
            batch.push(p);
        }
        if batch.is_empty() {
            drop(handoff);
            maybe_evict_disk_backed();
            return;
        }
        sort_batch_by_lib_shard(&mut batch);
        let began = Instant::now();
        let (added, blob_ms, push_ms) = start_priority_batch_counted(&batch, QUEUED);
        drop(handoff);
        if added == 0 {
            maybe_evict_disk_backed();
        }
        tracing::info!(
            queued = added,
            candidates = batch.len(),
            waiting = WAITING.load(Ordering::Relaxed),
            blob_ms,
            push_ms,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: post-HOLD background cached graphics warming queued (LARP_WARM_BG_GFX=0 disables)"
        );
    });
}

/// Groups a warm batch by `LibShardVault` sealed shard ID (`A3`) so parallel
/// startup workers load consecutive PSOs from the same mapped shard instead of
/// contending across 165+ shards in random order.
fn sort_batch_by_lib_shard(batch: &mut [Arc<Pending>]) {
    if batch.len() < 2 {
        return;
    }
    batch.sort_by_cached_key(|p| {
        super::manifest::expected(p.key(), p.entry_scope())
            .and_then(|name| super::blobs::shard_id_for_blob(&name))
            .unwrap_or(u32::MAX)
    });
}

fn should_evict_disk_backed_on_drain(
    offline: bool,
    listed_queued: bool,
    waiting: u64,
    bg_compute_pending: bool,
) -> bool {
    !offline && listed_queued && waiting == 0 && !bg_compute_pending
}

fn defer_compute_to_bg(p: &Arc<Pending>) -> bool {
    BG_COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).defer_if_not_started(p)
}

fn start_bg_compute_warm() {
    if !super::opening::bg_compute_enabled()
        || super::opening::enabled()
        || warm::mode() == warm::WarmMode::Off
        || OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
    {
        return;
    }
    let _ = std::thread::Builder::new().name("larp-bg-compute-warm".into()).spawn(|| {
        struct HandoffGuard;
        impl Drop for HandoffGuard {
            fn drop(&mut self) {
                BG_COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).finish_handoff();
            }
        }
        let wait_start = Instant::now();
        while !LISTED_QUEUED.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(25));
        }
        let pending = BG_COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).begin_handoff();
        let handoff = HandoffGuard;
        if pending.is_empty()
            || PRELOAD_CARD.is_stopped()
            || crate::commit_pressure::play_warm_stopped()
        {
            drop(handoff);
            maybe_evict_disk_backed();
            return;
        }
        let mut batch: Vec<Arc<Pending>> = Vec::with_capacity(pending.len());
        for p in pending {
            p.deferred.store(false, Ordering::Relaxed);
            if p.made.get().is_some()
                || p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
                || p.warmed.load(Ordering::Relaxed)
                || p.shaders.is_empty()
                || is_bad_key(p.key())
                || crashed::is_listed(p.key())
                || super::skipped_shader(&p.shaders).is_some()
            {
                continue;
            }
            batch.push(p);
        }
        if batch.is_empty() {
            drop(handoff);
            maybe_evict_disk_backed();
            return;
        }
        let began = Instant::now();
        let (added, blob_ms, push_ms) = start_priority_batch_counted(&batch, QUEUED);
        drop(handoff);
        if added == 0 {
            maybe_evict_disk_backed();
        }
        tracing::info!(
            queued = added,
            candidates = batch.len(),
            skipped_already_queued = batch.len().saturating_sub(added as usize),
            waiting = WAITING.load(Ordering::Relaxed),
            blob_ms,
            push_ms,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: post-HOLD background cached compute warming queued (LARP_WARM_BG_COMPUTE=0 disables)"
        );
    });
}

fn finish_warm_hold() {
    let ended = *HOLD_ENDED.get_or_init(Instant::now);
    preload_cache_end();
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HOLD.store(false, Ordering::Release);
        queue.lending.menu = None;
    }
    AVAILABLE.notify_all();
    REQUESTED_AVAIL.notify_all();
    if !WARM_HOLD_ENDED_FIRED.swap(true, Ordering::AcqRel) {
        let hold_ms = HOLD_BEGAN.get().map_or(0, |t| ended.saturating_duration_since(*t).as_millis() as u64);
        let (shards_premapped, load_slot_calls, load_slot_ms) = super::blobs::premap_and_load_slot_stats();
        let (load_compute_ms, load_compute_n, load_gfx_ms, load_gfx_n, create_pipe_ms, create_pipe_n) =
            super::blobs::hold_pipe_timing_stats();
        let (corner_ms, rs_ms) = super::host::hold_host_timing_stats();
        tracing::info!(
            hold_ms,
            made = FINISHED.load(Ordering::Relaxed),
            loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
            skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
            siblings_deferred = SIBLINGS_DEFERRED.load(Ordering::Relaxed),
            bg_compute_queued = BG_COMPUTE_QUEUED.load(Ordering::Relaxed),
            bg_compute_vault_fallback = BG_COMPUTE_VAULT_FALLBACK.load(Ordering::Relaxed),
            bg_gfx_queued = BG_GFX_QUEUED.load(Ordering::Relaxed),
            shards_premapped,
            load_slot_calls,
            load_slot_ms,
            translate_ms = HOLD_TRANSLATE_NS.load(Ordering::Relaxed) / 1_000_000,
            host_ms = HOLD_HOST_NS.load(Ordering::Relaxed) / 1_000_000,
            load_compute_ms,
            load_compute_n,
            load_gfx_ms,
            load_gfx_n,
            create_pipe_ms,
            create_pipe_n,
            corner_ms,
            rs_ms,
            worker_wait_ms = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000,
            worker_busy_ms = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000,
            defer_siblings = warm_defer_siblings_enabled(),
            bg_compute = super::opening::bg_compute_enabled(),
            "pipelines: warm HOLD Stage 0 breakdown"
        );
        if let Some(cb) = WARM_HOLD_ENDED_CB.get() {
            cb();
        }
        super::drivercomp::start();
        start_bg_compute_warm();
        start_bg_gfx_warm();
        start_post_warm_prebind();
        // Warm-map NVIDIA DXCache asynchronously right after warm hold so the
        // first uncached in-world PSO never triggers a lazy 4-12 s driver map freeze.
        if !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_nvidia()) {
            let _ = std::thread::Builder::new()
                .name("larp-dxcache-warm".into())
                .spawn(|| {
                    struct Warming;
                    impl Drop for Warming {
                        fn drop(&mut self) {
                            WARMING_CACHE.store(false, Ordering::Relaxed);
                        }
                    }
                    feeder();
                    WARMING_CACHE.store(true, Ordering::Relaxed);
                    let _warming = Warming;
                    crate::drivercache::warm_at_startup();
                });
        }
    }
}

/// Auto post-warmup PSO prebind: loads already-cached on-disk PSO blobs into
/// D3D12 memory in the background at low priority after warmup ends so never-yet-drawn
/// combat/explosion shaders do not stall foreground draws on first appearance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PrebindMode {
    Off,
    /// Wave E.2: rate-limited background prebind of ONLY blocking non-async-geometry
    /// (VFX/explosion/fullscreen/compute) and `quad_of` PSOs on `>= 30 GiB` hosts.
    BlockingOnly,
    All,
}

const NV_SHADER_HEAP_UNSET: u32 = u32::MAX;
const NV_SHADER_HEAP_COMPACT_MAX_MB: u32 = 512;
static NV_SHADER_HEAP_MB: AtomicU32 = AtomicU32::new(NV_SHADER_HEAP_UNSET);

/// Records the NVIDIA driver shader-cache/heap size in MiB (clean-room, W11C-8g)
/// so [`default_prebind_mode`] downgrades `All` to `BlockingOnly` when `<= 512 MiB`.
/// Re-export via `pipeline.rs` and call from startup (`nvprofile::query_heap_mb`).
pub fn set_nv_shader_heap_mb(mb: Option<u32>) {
    let encoded = mb.map_or(NV_SHADER_HEAP_UNSET, |v| v.min(NV_SHADER_HEAP_UNSET - 1));
    NV_SHADER_HEAP_MB.store(encoded, Ordering::Relaxed);
}

fn nv_shader_heap_mb() -> Option<u32> {
    let raw = NV_SHADER_HEAP_MB.load(Ordering::Relaxed);
    (raw != NV_SHADER_HEAP_UNSET).then_some(raw)
}

fn default_prebind_mode_raw(ram_gib: Option<u64>) -> PrebindMode {
    match ram_gib {
        Some(gib) if gib >= 64 => PrebindMode::All,
        Some(gib) if gib >= 30 => PrebindMode::BlockingOnly,
        _ => PrebindMode::Off,
    }
}

fn default_prebind_mode_for(ram_gib: Option<u64>, nv_heap_mb: Option<u32>) -> PrebindMode {
    if nv_heap_mb.is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB) {
        // Speculatively prebinding 2,048+ never-yet-drawn PSOs onto NVIDIA's default
        // 512 MiB shader heap adds ~400+ MiB of untracked driver allocations at boot
        // and triggers 0x887A0005 Device Removed minutes into play (`ButterCream#32`/`#34`).
        return PrebindMode::Off;
    }
    default_prebind_mode_raw(ram_gib)
}

#[cfg_attr(not(test), allow(dead_code))]
fn default_prebind_mode(ram_gib: Option<u64>) -> PrebindMode {
    default_prebind_mode_for(ram_gib, nv_shader_heap_mb())
}

fn prebind_mode() -> PrebindMode {
    static MODE: OnceLock<PrebindMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let ram_gib = crate::host::total_physical_ram().map(|b| b >> 30);
        let heap_mb = nv_shader_heap_mb();
        let mode = default_prebind_mode_for(ram_gib, heap_mb);
        if default_prebind_mode_raw(ram_gib) != mode {
            tracing::info!(
                ?ram_gib,
                nv_shader_heap_mb = heap_mb.unwrap_or(0),
                ?mode,
                "pipelines: disabling default PSO prebind for <=512 MiB NVIDIA shader heap (run `larp nv-profile --mb 1024` to lift)"
            );
        }
        mode
    })
}

fn start_post_warm_prebind() {
    let mode = prebind_mode();
    if mode == PrebindMode::Off || warm::mode() == warm::WarmMode::Off || OFFLINE_PRECOMPILE.load(Ordering::Relaxed) {
        return;
    }
    let extra_cap: usize = match mode {
        PrebindMode::All => usize::MAX,
        PrebindMode::BlockingOnly => 2_048,
        PrebindMode::Off => return,
    };
    let blocking_only = mode == PrebindMode::BlockingOnly;
    let _ = std::thread::Builder::new().name("larp-pso-prebind".into()).spawn(move || {
        // Lower thread priority so prebind never competes with gameplay or frame recording.
        // SAFETY: current thread handle + standard Win32 priority constant.
        unsafe {
            windows::Win32::System::Threading::SetThreadPriority(
                windows::Win32::System::Threading::GetCurrentThread(),
                windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
            )
            .ok();
        }
        // Wait briefly until listed pipelines have finished populating `SHARED`.
        let wait_start = Instant::now();
        while !LISTED_QUEUED.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut candidates: Vec<Arc<Pending>> = {
            let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
            let Some(map) = shared.as_ref() else {
                return;
            };
            map.values()
                .filter(|p| {
                    p.made.get().is_none()
                        && (!p.computes() || p.lazy.load(Ordering::Relaxed))
                        && !p.keep_resident.load(Ordering::Relaxed)
                        && (!blocking_only || !p.is_async_geometry() || p.base.is_some())
                        && !is_bad_key(p.key())
                        && !crashed::is_listed(p.key())
                        && super::manifest::expected(p.key(), p.entry_scope())
                            .as_deref()
                            .is_some_and(super::blobs::has_blob_on_disk)
                })
                .cloned()
                .collect()
        };
        // V3-1.1.6: Sort deterministically instead of random `HashMap` order, prioritizing
        // non-async / transparent VFX & lighting PSOs before async opaque geometry.
        candidates.sort_unstable_by(|a, b| {
            a.is_async_geometry()
                .cmp(&b.is_async_geometry())
                .then_with(|| a.computes().cmp(&b.computes()))
                .then_with(|| a.key().cmp(b.key()))
        });
        candidates.truncate(extra_cap);
        if candidates.is_empty() {
            return;
        }
        let min_free_ram: u64 = if blocking_only { 4 << 30 } else { 3 << 30 };
        let batch_size: usize = if blocking_only { 4 } else { 32 };
        let wait_hi: u64 = if blocking_only { 2 } else { 128 };
        let mut promoted = 0usize;
        for p in candidates {
            if PRELOAD_CARD.is_stopped() || !preload_card_allows() {
                break;
            }
            if crate::host::available_physical_ram().is_some_and(|avail| avail < min_free_ram) {
                break;
            }
            if p.made.get().is_some() {
                continue;
            }
            p.keep_resident.store(true, Ordering::Relaxed);
            p.lazy.store(false, Ordering::Relaxed);
            p.deferred.store(false, Ordering::Relaxed);
            p.warmed.store(false, Ordering::Relaxed);
            start(&p, QUEUED);
            promoted += 1;
            // Pace submissions gently so background workers never saturate CPU/device locks.
            if promoted.is_multiple_of(batch_size) {
                if blocking_only {
                    std::thread::sleep(Duration::from_millis(25));
                }
                while waiting() > wait_hi {
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        }
        if promoted > 0 {
            tracing::info!(
                promoted,
                mode = match mode {
                    PrebindMode::All => "all",
                    PrebindMode::BlockingOnly => "blocking",
                    PrebindMode::Off => "off",
                },
                "pipelines: post-warmup cached-blob prebind queued"
            );
        }
    });
}

/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
fn listed() {
    let _ = HOLD_BEGAN.set(Instant::now());
    if let Some(dir) = super::blobs::dir() {
        let _ = std::fs::create_dir_all(dir);
        super::created::seed_missing_lists(dir);
    }
    let holding = waits() && warm::mode() != warm::WarmMode::Off;
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HOLD.store(holding, Ordering::Release);
        if holding {
            queue.lending.menu = Some(Instant::now());
        }
    }
    if holding {
        AVAILABLE.notify_all();
    }
    super::blobs::prewarm_disk_index();
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(move || {
        let began = Instant::now();
        if warm::mode() == warm::WarmMode::Off {
            tracing::info!("pipelines: none of the listed ones made at the start (LARP_WARM=0)");
            LISTED_QUEUED.store(true, Ordering::Release);
            finish_warm_hold();
            return;
        }
        preload_cache_begin();
        if let Some(dir) = super::blobs::dir() {
            let loaded = super::host::runaway::load_warm_bad_file(&dir.join(WARM_RUNAWAY_FILE));
            if loaded > 0 {
                tracing::info!(count = loaded, "pipelines: loaded runaway quarantine list (warm-runaway.txt)");
            }
        }
        super::manifest::load();
        measured::load();
        let idx_t0 = Instant::now();
        let catalog = super::created::container_catalog();
        let shd_idx = super::created::open_shader_index(&catalog);
        let pipe_cat = super::created::pipeline_catalog();
        let pipe_idx = super::created::open_pipeline_index(&pipe_cat);
        install_stream_reverse_index(super::created::build_shader_to_pipelines(
            pipe_cat.bytes(),
            &pipe_idx,
        ));
        install_stream_prewarm_catalog(
            super::created::pipelines_file_path(),
            super::created::shaders_file_path(),
            &pipe_idx,
            &shd_idx,
        );
        let idx_ms = idx_t0.elapsed().as_millis() as u64;
        let with_variant = super::created::quads();
        let with_variant_raw: crate::host::FastSet<[u8; 16]> = with_variant
            .iter()
            .filter_map(|k| super::manifest::parse_key16(k))
            .collect();
        let used_exact = used_at_start();
        let has_cache = !used_exact.is_empty()
            || !with_variant.is_empty()
            || super::blobs::cache_present();
        WARMING_FROM_CACHE.store(has_cache, Ordering::Release);
        MANIFEST_CHECKED.store(true, Ordering::Release);
        if warm_replay_opt_enabled() && has_cache {
            let mut active = used_exact.clone();
            active.extend(super::created::dispatched());
            active.extend(with_variant.iter().cloned());
            super::blobs::spawn_premap_manifest_shards(active);
        }
        if has_cache {
            crate::drivercache::spawn_d3dscache_readahead();
        }
        if crate::drivercache::d3dscache_truncated() {
            preload_cache_end();
        }
        let used_raw: crate::host::FastSet<[u8; 16]> = used_exact
            .iter()
            .filter_map(|k| super::manifest::parse_key16(k))
            .collect();
        let cap = keep_used_cap();
        let used_only = warm::mode() == warm::WarmMode::UsedOnly;
        let select_siblings = !used_exact.is_empty();
        let defer_siblings = used_only && warm_defer_siblings_enabled();
        let promote_siblings = should_promote_siblings_in_hold(
            true,
            !used_exact.is_empty(),
            used_only,
            defer_siblings,
        );
        let filter_t0 = Instant::now();
        let mut used_shader_sets: crate::host::FastSet<[u8; 16]> = crate::host::FastSet::default();
        if select_siblings || used_only {
            for e in &pipe_idx.entries {
                if e.is_compute() {
                    continue;
                }
                let mut hit = used_raw.contains(&e.pipeline_key);
                if !hit && with_variant_raw.contains(&e.pipeline_key) {
                    hit = used_raw.contains(&quad_key_bytes(e.pipeline_key));
                }
                if hit {
                    used_shader_sets.insert(e.shader_set_sig);
                }
            }
        }
        let total_listed = pipe_idx.entries.len() as u64;
        let selected: Vec<usize> = if used_only {
            let mut out = Vec::with_capacity(used_raw.len().saturating_mul(2).min(pipe_idx.entries.len()));
            for (i, e) in pipe_idx.entries.iter().enumerate() {
                if e.is_compute()
                    || used_raw.contains(&e.pipeline_key)
                    || (with_variant_raw.contains(&e.pipeline_key)
                        && used_raw.contains(&quad_key_bytes(e.pipeline_key)))
                    || (select_siblings && e.has_state() && used_shader_sets.contains(&e.shader_set_sig))
                {
                    out.push(i);
                }
            }
            out
        } else {
            (0..pipe_idx.entries.len()).collect()
        };
        let skipped_by_idx = total_listed.saturating_sub(selected.len() as u64);
        let filter_ms = filter_t0.elapsed().as_millis() as u64;
        let resolve_t0 = Instant::now();
        let pipe_bytes = pipe_cat.bytes();
        let mut prepared = Vec::with_capacity(selected.len());
        let mut unique_keys: crate::host::FastSet<(&'static str, u64)> =
            crate::host::FastSet::with_capacity_and_hasher(selected.len().min(shd_idx.entries.len()), Default::default());
        for i in selected {
            let entry = &pipe_idx.entries[i];
            if let Some(listed) = super::created::prepare_at(pipe_bytes, entry) {
                for &(stage, hash) in listed.shaders_slice() {
                    unique_keys.insert((stage, hash));
                }
                prepared.push((i, listed));
            }
        }
        let unique_shaders = unique_keys.len() as u64;
        let resolved_out = super::created::resolve_shader_idx_parallel(&shd_idx, catalog.bytes(), &unique_keys);
        let resolved = resolved_out.map;
        let rules_idx_hit = resolved_out.rules_hits;
        let rules_idx_miss = resolved_out.rules_misses;
        let resolve_ms = resolve_t0.elapsed().as_millis() as u64;
        let pending_t0 = Instant::now();
        let mut sibling_candidates: Vec<([u8; 16], Arc<Pending>)> = Vec::new();
        let mut bg_compute_candidates: Vec<Arc<Pending>> = Vec::new();
        let mut bg_gfx_candidates: Vec<Arc<Pending>> = Vec::new();
        let mut base_batch: Vec<Arc<Pending>> = Vec::new();
        let mut queued_batch: Vec<Arc<Pending>> = Vec::new();
        let mut kept_resident_total = used_exact.len();
        let mut siblings_promoted = 0usize;
        let mut siblings_deferred = 0usize;
        let offline = OFFLINE_PRECOMPILE.load(Ordering::Relaxed);
        let opening = (!offline).then(super::opening::previous).flatten();
        let bg_keep = (!offline && !super::opening::enabled())
            .then(super::opening::bg_keep_eager)
            .flatten();
        let bg_keep_gfx = (!offline)
            .then(super::opening::bg_keep_eager_graphics)
            .flatten();
        let [mut queued, mut variants, mut without_shader] = [0u64; 3];
        let prepare_for_batch = |p: &Arc<Pending>, _base: &mut Vec<Arc<Pending>>, bulk: &mut Vec<Arc<Pending>>| -> bool {
            if p.warmed.load(Ordering::Relaxed)
                || p.shaders.is_empty()
                || super::skipped_shader(&p.shaders).is_some()
                || super::host::runaway::should_skip_warm(&p.key)
            {
                return false;
            }
            if p.computes()
                && let Some(opening_set) = opening
                && !opening_set.contains(p.key())
            {
                p.lazy.store(true, Ordering::Relaxed);
            }
            if warm::defers(p) {
                return false;
            }
            bulk.push(Arc::clone(p));
            true
        };
        for (i, listed) in prepared {
            let entry = &pipe_idx.entries[i];
            let raw_shaders = listed.shaders_slice();
            let shaders: Option<Vec<Arc<Shader>>> = raw_shaders
                .iter()
                .map(|&(stage, hash)| resolved.get(&(stage, hash)).cloned())
                .collect();
            let Some(shaders) = shaders else {
                without_shader += 1;
                continue;
            };
            let is_graphics = !entry.is_compute();
            let sig = entry.shader_set_sig;
            let p = shared(Pending::new_with_key(shaders, listed.graphics(), entry.pipeline_key));
            if is_graphics && p.graphics.is_some() {
                family_index::record(&p);
            }
            if is_graphics
                && !used_raw.contains(&entry.pipeline_key)
                && p.graphics.is_some()
                && !p.keep_resident.load(Ordering::Relaxed)
                && !p.is_async_geometry()
            {
                // Only promote non-async-geometry siblings (`graphics_no_depth` /
                // fullscreen / UI / post-FX / bake). Depth-tested geometry & mesh
                // siblings already load asynchronously via the urgent-blob lane
                // without blocking draws, so skipping ~4,500 unused mesh variants
                // saves hundreds of MiB of RAM + driver PSO VRAM and ~8s of boot.
                if promote_siblings {
                    sibling_candidates.push((sig, Arc::clone(&p)));
                } else if defer_siblings && used_shader_sets.contains(&sig) {
                    siblings_deferred += 1;
                }
            }
            if !is_graphics
                && bg_keep.is_some_and(|keep_eager| !keep_eager.contains(p.key()))
                && !p.warmed.load(Ordering::Relaxed)
                && !p.shaders.is_empty()
                && super::skipped_shader(&p.shaders).is_none()
            {
                bg_compute_candidates.push(Arc::clone(&p));
            } else if is_graphics
                && bg_keep_gfx.is_some_and(|keep_eager| !keep_eager.contains(p.key()))
                && !p.culls()
                && !p.lasting()
                && !p.warmed.load(Ordering::Relaxed)
                && !p.shaders.is_empty()
                && super::skipped_shader(&p.shaders).is_none()
            {
                bg_gfx_candidates.push(Arc::clone(&p));
            } else if prepare_for_batch(&p, &mut base_batch, &mut queued_batch) {
                queued += 1;
            }
            if p.graphics.is_some() && with_variant_raw.contains(&entry.pipeline_key) {
                let q = shared(Pending::quad_of(&p));
                if is_graphics
                    && !used_raw.contains(&quad_key_bytes(entry.pipeline_key))
                    && !q.keep_resident.load(Ordering::Relaxed)
                    && !q.is_async_geometry()
                {
                    if promote_siblings {
                        sibling_candidates.push((sig, Arc::clone(&q)));
                    } else if defer_siblings && used_shader_sets.contains(&sig) {
                        siblings_deferred += 1;
                    }
                }
                if prepare_for_batch(&q, &mut base_batch, &mut queued_batch) {
                    variants += 1;
                }
            }
        }
        let pending_ms = pending_t0.elapsed().as_millis() as u64;
        let mut bg_compute_deferred = 0usize;
        let mut bg_compute_vault_fallback = false;
        let mut bg_vault_pipes = 0usize;
        if !bg_compute_candidates.is_empty() {
            let cached_flags = has_blob_batch(&bg_compute_candidates, None);
            let exact_hits = cached_flags.iter().filter(|&&b| b).count();
            bg_vault_pipes = if exact_hits == 0 {
                super::blobs::warm_vault_pipeline_count()
            } else {
                0
            };
            let bg_on = super::opening::bg_compute_enabled();
            let lazy_on = super::opening::enabled();
            let holding = HOLD.load(Ordering::Relaxed);
            let (defer_flags, use_fallback) =
                select_bg_compute_defers(bg_on, lazy_on, offline, holding, &cached_flags, bg_vault_pipes);
            bg_compute_vault_fallback = use_fallback;
            BG_COMPUTE_VAULT_FALLBACK.store(use_fallback, Ordering::Release);
            for (p, should_defer) in bg_compute_candidates.into_iter().zip(defer_flags) {
                if should_defer && defer_compute_to_bg(&p) {
                    bg_compute_deferred += 1;
                } else if prepare_for_batch(&p, &mut base_batch, &mut queued_batch) {
                    queued += 1;
                }
            }
        }
        let mut bg_gfx_deferred = 0usize;
        if !bg_gfx_candidates.is_empty() {
            let cached_flags = has_blob_batch(&bg_gfx_candidates, None);
            let bg_on = super::opening::bg_gfx_enabled();
            let holding = HOLD.load(Ordering::Relaxed);
            for (p, has_b) in bg_gfx_candidates.into_iter().zip(cached_flags) {
                let defer = super::opening::should_defer_gfx_to_bg(
                    bg_on,
                    bg_keep_gfx.is_some(),
                    has_b,
                    false,
                    p.culls() || p.lasting(),
                    offline,
                    holding,
                );
                if defer && defer_gfx_to_bg(&p) {
                    bg_gfx_deferred += 1;
                } else if prepare_for_batch(&p, &mut base_batch, &mut queued_batch) {
                    queued += 1;
                }
            }
        }
        SIBLINGS_DEFERRED.fetch_add(siblings_deferred as u64, Ordering::Relaxed);
        let sib_t0 = Instant::now();
        if promote_siblings && !used_shader_sets.is_empty() {
            for (sig, p) in sibling_candidates {
                if kept_resident_total >= cap || PRELOAD_CARD.is_stopped() {
                    break;
                }
                if !p.keep_resident.load(Ordering::Relaxed) && used_shader_sets.contains(&sig) {
                    p.keep_resident.store(true, Ordering::Relaxed);
                    kept_resident_total += 1;
                    siblings_promoted += 1;
                    if p.warmed.swap(false, Ordering::Relaxed) && p.made.get().is_none() {
                        queued_batch.push(p);
                    }
                }
            }
        }
        let siblings_ms = sib_t0.elapsed().as_millis() as u64;
        if warm_replay_opt_enabled() && has_cache {
            let mut extra_premap: HashSet<String> = HashSet::with_capacity(
                base_batch.len() + queued_batch.len() + bg_compute_deferred,
            );
            for p in base_batch.iter().chain(queued_batch.iter()) {
                extra_premap.insert(p.key().to_owned());
            }
            if bg_compute_deferred > 0 {
                let state = BG_COMPUTE.lock().unwrap_or_else(|e| e.into_inner());
                for p in &state.pending {
                    extra_premap.insert(p.key().to_owned());
                }
            }
            if !extra_premap.is_empty() {
                super::blobs::spawn_premap_manifest_shards(extra_premap);
            }
        }
        let queue_t0 = Instant::now();
        // A2: Pre-warm disk-cached DXIL of the compact HOLD opening shader set
        // in parallel so workers do not contend on per-shader OnceLocks.
        if !offline && HOLD.load(Ordering::Relaxed) && has_cache {
            let mut seen_ptrs: crate::host::FastSet<usize> = crate::host::FastSet::default();
            let mut hold_shaders: Vec<(Arc<Shader>, bool)> = Vec::new();
            for p in base_batch.iter().chain(queued_batch.iter()) {
                let is_quad = p.base.is_some();
                for s in &p.shaders {
                    let key_ptr = (Arc::as_ptr(s) as usize) ^ usize::from(is_quad && s.stage == "pixel");
                    if seen_ptrs.insert(key_ptr) {
                        hold_shaders.push((Arc::clone(s), is_quad && s.stage == "pixel"));
                    }
                }
            }
            if hold_shaders.len() >= 16 {
                let next = AtomicUsize::new(0);
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(2, 8);
                std::thread::scope(|scope| {
                    for _ in 0..n_threads {
                        scope.spawn(|| {
                            while let Some((s, quad_px)) = hold_shaders.get(next.fetch_add(1, Ordering::Relaxed)) {
                                if *quad_px {
                                    let _ = s.quad_translated();
                                } else {
                                    let _ = s.translated();
                                }
                            }
                        });
                    }
                });
            }
        }
        // A3: Sort queued warm PSOs by LibShardVault shard ID to maximize
        // sequential shard locality and cut worker lock contention.
        if warm_replay_opt_enabled() && has_cache {
            sort_batch_by_lib_shard(&mut base_batch);
            sort_batch_by_lib_shard(&mut queued_batch);
        }
        let (mut blob_ms, mut push_ms) = (0u64, 0u64);
        if !base_batch.is_empty() {
            let (bm, pm) = start_priority_batch(&base_batch, BASE);
            blob_ms += bm;
            push_ms += pm;
        }
        if !queued_batch.is_empty() {
            let (bm, pm) = start_priority_batch(&queued_batch, QUEUED);
            blob_ms += bm;
            push_ms += pm;
        }
        let queue_ms = queue_t0.elapsed().as_millis() as u64;
        let _ = bg_gfx_deferred;
        let decode_queue_ms = resolve_ms + pending_ms + queue_ms;
        let (unique_states, intern_calls) = GraphicsState::intern_stats();
        tracing::info!(
            listed = total_listed,
            queued,
            skipped_by_idx,
            unique_shaders,
            shader_idx_hit = shd_idx.from_cache,
            pipe_idx_hit = pipe_idx.from_cache,
            rules_idx_hit,
            rules_idx_miss,
            idx_ms,
            filter_ms,
            resolve_ms,
            pending_ms,
            siblings_ms,
            blob_ms,
            push_ms,
            queue_ms,
            decode_queue_ms,
            quad_mask_variants = variants,
            kept_resident_keys = used_exact.len(),
            siblings_promoted,
            siblings_deferred,
            bg_compute_queued = bg_compute_deferred,
            bg_compute_vault_fallback,
            bg_vault_pipes,
            unique_graphics_states = unique_states,
            graphics_state_intern_calls = intern_calls,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Release);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        warm::unsaved(1);
        LISTED_QUEUED.store(true, Ordering::Release);
    }
    progress();
}

/// Offline warmup for an existing pipeline catalog (`larp precompile [--used-only]`),
/// using the guarded pipeline workers and adapter-scoped blob cache.
pub(super) fn precompile(used_only: bool) -> Result<u64, &'static str> {
    let mut has_any = false;
    super::created::visit_list(|_| has_any = true);
    if !has_any {
        return Err("no recorded pipeline catalog; launch the title once to collect its pipeline recipes");
    }
    crate::host::host().ok_or("could not initialize a D3D12 device")?;
    super::blobs::offline_writes()?;
    OFFLINE_PRECOMPILE.store(true, Ordering::Relaxed);
    super::blobs::prewarm_disk_index();
    if !workers() {
        return Err("could not start the pipeline workers");
    }
    super::manifest::load();
    let used = super::created::used();
    let variants = super::created::quads();
    let has_cache = !used.is_empty() || !variants.is_empty() || super::blobs::cache_present();
    WARMING_FROM_CACHE.store(has_cache, Ordering::Release);
    MANIFEST_CHECKED.store(true, Ordering::Release);
    if warm_replay_opt_enabled() && has_cache {
        let mut active = used.clone();
        active.extend(super::created::dispatched());
        active.extend(variants.iter().cloned());
        super::blobs::spawn_premap_manifest_shards(active);
    }
    let catalog = super::created::container_catalog();
    let shd_idx = super::created::open_shader_index(&catalog);
    let mut stored = super::created::ListedShaders::indexed(catalog.bytes(), &shd_idx);
    let mut tasks = Vec::new();
    super::created::prepare_list(|record| {
        let Some(shaders) = record
            .shaders_slice()
            .iter()
            .map(|&(stage, hash)| stored.resolve_hash(stage, hash))
            .collect::<Option<Vec<_>>>()
        else {
            return;
        };
        let task = shared(Pending::new(shaders, record.graphics()));
        let drawn = used.contains(task.key());
        if used_only && !drawn && !task.computes() {
            return;
        }
        let priority = if task.computes() { 0u8 } else if drawn { 1 } else { 2 };
        if !task.computes() && variants.contains(task.key()) {
            let quad = shared(Pending::quad_of(&task));
            let bytes: usize = quad.shaders.iter().map(|s| s.container_resident_len()).sum();
            tasks.push((priority, std::cmp::Reverse(bytes), quad));
        }
        let bytes: usize = task.shaders.iter().map(|s| s.container_resident_len()).sum();
        tasks.push((priority, std::cmp::Reverse(bytes), task));
    });
    // Launch largest/slowest shaders first within each priority tier so all CPU
    // cores finish together without single-core straggler tails.
    tasks.sort_unstable_by_key(|(priority, rev_bytes, _)| (*priority, *rev_bytes));
    let started = Instant::now();
    // Phase 1 (`W37-B14`, `116-ryuki ad2ee0d`): parallel disk-blob look separates
    // fast cached hits from pipelines requiring compilation/translation.
    let task_refs: Vec<Arc<Pending>> = tasks.iter().map(|(_, _, t)| t.clone()).collect();
    let on_disk = has_blob_batch(&task_refs, None);
    let mut cached = Vec::new();
    let mut missing = Vec::new();
    for ((_, _, task), hit) in tasks.into_iter().zip(on_disk) {
        if hit {
            cached.push(task);
        } else {
            missing.push(task);
        }
    }
    let total_all = (cached.len() + missing.len()) as u64;
    eprintln!(
        "precompile: looked at {total_all} pipelines ({} on disk, {} to build)",
        cached.len(),
        missing.len()
    );
    if !cached.is_empty() {
        start_queued_batch(cached.iter());
        while WAITING.load(Ordering::Relaxed) != 0 {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    // Phase 2: classify missing pipelines across 4 size-weighted kinds and run
    // up to 16 samples of each kind first so early ETA stays accurate.
    let mut seen_shaders: HashSet<usize> = HashSet::new();
    let mut kinds_map = std::collections::HashMap::with_capacity(missing.len());
    let mut left_counts = [0u64; super::timeleft::PRECOMPILE_KINDS];
    let mut weighs = [0.0f64; super::timeleft::PRECOMPILE_KINDS];
    let mut meta: Vec<(usize, Vec<usize>)> = Vec::with_capacity(missing.len());
    for task in &missing {
        let mut stage_keys = Vec::new();
        let mut new_weight = 0.0f64;
        let base_shaders = task.base.as_deref().unwrap_or(task).shaders.iter();
        for (key, shader) in task.stage_keys().zip(base_shaders) {
            stage_keys.push(key);
            if seen_shaders.insert(key) {
                new_weight += super::timeleft::shader_weight(shader.container_resident_len());
            }
        }
        let computes = task.computes();
        let kind = 2 * usize::from(!computes) + usize::from(new_weight == 0.0);
        let w = if new_weight == 0.0 { 1.0 } else { new_weight };
        kinds_map.insert(Arc::as_ptr(task) as usize, (kind, w));
        left_counts[kind] += 1;
        weighs[kind] += w;
        meta.push((kind, stage_keys));
    }
    let meta_refs: Vec<(usize, &[usize])> =
        meta.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let first = super::timeleft::first_of_each(&meta_refs);
    let is_first: HashSet<usize> = first.iter().copied().collect();
    let mut ordered: Vec<Arc<Pending>> = Vec::with_capacity(missing.len());
    for &idx in &first {
        ordered.push(missing[idx].clone());
    }
    for (idx, task) in missing.into_iter().enumerate() {
        if !is_first.contains(&idx) {
            ordered.push(task);
        }
    }
    let missing_count = ordered.len() as u64;
    if missing_count > 0 {
        *PRECOMPILE_PACE.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(super::timeleft::PrecompileSession::new(
                left_counts,
                weighs,
                kinds_map,
                missing_count,
                super::blobs::dir().map(std::path::PathBuf::as_path),
            ));
        start_queued_batch(ordered.iter());
    }
    let total = WAITING.load(Ordering::Relaxed) + FINISHED.load(Ordering::Relaxed);
    let mut next_report = Instant::now();
    while WAITING.load(Ordering::Relaxed) != 0 {
        let now = Instant::now();
        if now >= next_report {
            let finished = FINISHED.load(Ordering::Relaxed);
            let workers_n = WORKERS.load(Ordering::Relaxed).max(1) as usize;
            let pace_note = PRECOMPILE_PACE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|s| {
                    let (made, of, left) = s.status(workers_n);
                    let eta = left
                        .map(|secs| super::timeleft::Left::round(secs).text())
                        .unwrap_or_else(|| "estimating...".to_owned());
                    format!(" ({made}/{of} new, {eta})")
                })
                .unwrap_or_default();
            eprintln!("precompile: {finished}/{total} pipelines processed{pace_note}");
            next_report = now + Duration::from_secs(5);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if let Some(session) = PRECOMPILE_PACE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        session.finish(super::blobs::dir().map(std::path::PathBuf::as_path));
    }
    super::blobs::finish_offline_writes()?;
    if !crate::host::lost() {
        note_world_entered_for_tdr();
    }
    report_warmup(started);
    Ok(FINISHED.load(Ordering::Relaxed))
}

/// Whether the title waits for the prewarm pipeline batch (`LARP_PIPELINE_WAIT=0`
/// lets the game start immediately while pipelines compile in the background).
fn waits() -> bool {
    static WAITS: OnceLock<bool> = OnceLock::new();
    *WAITS.get_or_init(|| std::env::var_os("LARP_PIPELINE_WAIT").is_none_or(|v| v != "0"))
}

/// Stuck-compile safety valves:
/// - Fast valve (`STUCK_AFTER = 90s`): releases when `<= STUCK_LEFT` pipelines remain.
/// - Unconditional valve (`HOLD_STUCK = 180s`, `17-revive 15e0e1b`): releases for ANY
///   `waiting > 0` with zero progress so a wedged batch never hangs startup indefinitely.
const STUCK_LEFT: u64 = 16;
const STUCK_AFTER: Duration = Duration::from_secs(90);
const HOLD_STUCK: Duration = Duration::from_secs(180);
static STUCK: AtomicBool = AtomicBool::new(false);

/// Closed-loop AIMD dynamic active worker target (`2..=startup`).
/// Continuously scales active compile workers up toward `startup` when free RAM
/// and commit are healthy, steps down gently under moderate pressure, and cuts
/// in half immediately under critical pressure or `E_OUTOFMEMORY`.
static DYNAMIC_WORKER_LIMIT: AtomicUsize = AtomicUsize::new(64);
static DYNAMIC_TUNE: Mutex<Option<Instant>> = Mutex::new(None);

/// Pure closed-loop AIMD step function for live RAM/commit adaptive scaling.
/// Uses a hysteresis deadband between soft-decrease and healthy-increase
/// thresholds to avoid oscillation.
fn aimd_next_worker_limit(
    cur: usize,
    max_workers: usize,
    avail_commit: u64,
    avail_phys: u64,
    offline: bool,
) -> usize {
    const MIB: u64 = 1 << 20;
    let max_w = max_workers.max(2);
    let cur = cur.clamp(2, max_w);
    let (hard_phys, hard_commit, soft_phys, soft_commit, grow_phys, grow_commit) = if offline {
        (768 * MIB, 1280 * MIB, 1536 * MIB, 2560 * MIB, 2304 * MIB, 3584 * MIB)
    } else {
        (1280 * MIB, 2048 * MIB, 2304 * MIB, 3584 * MIB, 3072 * MIB, 4608 * MIB)
    };
    if avail_phys < hard_phys || avail_commit < hard_commit {
        (cur / 2).max(2)
    } else if avail_phys < soft_phys || avail_commit < soft_commit {
        cur.saturating_sub(2).max(2)
    } else if avail_phys >= grow_phys && avail_commit >= grow_commit {
        (cur + 2).min(max_w)
    } else {
        cur
    }
}

/// Immediately slashes [`DYNAMIC_WORKER_LIMIT`] in half when the D3D12 driver
/// reports `E_OUTOFMEMORY` during pipeline creation.
fn slash_dynamic_worker_limit() {
    let mut guard = DYNAMIC_TUNE.lock().unwrap_or_else(|e| e.into_inner());
    let cur = DYNAMIC_WORKER_LIMIT.load(Ordering::Relaxed);
    let next = (cur / 2).max(2);
    if next != cur {
        DYNAMIC_WORKER_LIMIT.store(next, Ordering::Release);
        tracing::warn!(
            prev = cur,
            next,
            "pipeline workers: E_OUTOFMEMORY caught, immediately halving active compile concurrency"
        );
    }
    *guard = Some(Instant::now());
}

fn aimd_cold_cap(max_workers: usize, offline: bool, legacy_compact: bool) -> usize {
    let max_w = max_workers.max(2);
    if legacy_compact && !offline {
        max_w.min(LEGACY_COLD_CAP)
    } else {
        max_w
    }
}

/// Computes the next `DYNAMIC_WORKER_LIMIT` from live memory headroom and
/// warm-boost policy. When `warm_replay_opt` is disabled (or `LARP_LEGACY_WARM_BOOST=0`),
/// `legacy_compact` GPUs lock the non-boosted/cold AIMD ceiling to [`LEGACY_COLD_CAP`] (`3`).
/// When `warm_replay_opt` is enabled, uncached `create(None)` compiles are gated separately
/// in `blobs.rs`, so cached replay scales up to `max_workers` whenever warming from cache
/// or `loaded_blobs > 0` across both `HOLD` and `AT_PHASES`.
#[allow(clippy::too_many_arguments)]
fn dynamic_worker_limit_step(
    cur: usize,
    max_workers: usize,
    commit: u64,
    phys: u64,
    offline: bool,
    legacy_compact: bool,
    legacy_warm_boost: bool,
    loaded_blobs: u64,
    warm_replay_opt: bool,
    warming_from_manifest: bool,
    boost: impl FnOnce(usize, usize) -> usize,
) -> usize {
    let max_w = max_workers.max(2);
    let cap_all_legacy = legacy_compact && (!warm_replay_opt || !legacy_warm_boost);
    let aimd_max = aimd_cold_cap(max_w, offline, cap_all_legacy);
    let aimd = aimd_next_worker_limit(cur, aimd_max, commit, phys, offline);
    let cold_stall = legacy_compact
        && (!legacy_warm_boost
            || (loaded_blobs == 0 && !(warm_replay_opt && warming_from_manifest)));
    if offline || cold_stall {
        return if legacy_compact { aimd.min(LEGACY_COLD_CAP) } else { aimd };
    }
    boost(aimd, max_w)
}

/// Set after `manifest::load()` reports whether an active warm cache or manifest exists.
static MANIFEST_CHECKED: AtomicBool = AtomicBool::new(false);
static WARMING_FROM_CACHE: AtomicBool = AtomicBool::new(false);

/// Refreshes [`DYNAMIC_WORKER_LIMIT`] at most once every 250 ms from live OS
/// memory headroom and returns the current allowed active worker count.
fn tune_dynamic_worker_limit(total_workers: usize) -> usize {
    let max_w = total_workers.max(2);
    let cur = DYNAMIC_WORKER_LIMIT.load(Ordering::Acquire).clamp(2, max_w);
    let Ok(mut guard) = DYNAMIC_TUNE.try_lock() else {
        return cur;
    };
    if let Some(at) = *guard
        && at.elapsed() < Duration::from_millis(250)
    {
        return cur;
    }
    let offline = OFFLINE_PRECOMPILE.load(Ordering::Relaxed);
    let legacy_compact = legacy_compact_compile_cap();
    let legacy_warm_boost = legacy_warm_boost_enabled();
    let warm_replay_opt = warm_replay_opt_enabled();
    let warming_from_manifest =
        !MANIFEST_CHECKED.load(Ordering::Acquire) || WARMING_FROM_CACHE.load(Ordering::Acquire);
    let in_warm_window =
        HOLD.load(Ordering::Relaxed) || (warm_replay_opt && AT_PHASES.load(Ordering::Relaxed));
    let total_ram_gib = crate::host::total_physical_ram().map(|b| b >> 30);
    let next = match memory_headroom() {
        Some((commit, phys)) => {
            let vram_budget = crate::cardmem::cached_figures()
                .map(|f| f.budget)
                .filter(|&b| b > 0)
                .or_else(|| crate::host::host().map(|h| h.adapter_memory()).filter(|&b| b > 0));
            let next = dynamic_worker_limit_step(
                cur,
                max_w,
                commit,
                phys,
                offline,
                legacy_compact,
                legacy_warm_boost,
                super::blobs::LOADED.load(Ordering::Relaxed),
                warm_replay_opt,
                warming_from_manifest,
                |aimd, max_w| {
                    warm::boost_target(
                        aimd,
                        max_w,
                        in_warm_window,
                        explicit_workers_set(),
                        !amd_host() && !crate::vendor::is_intel_native(),
                        super::blobs::MADE.load(Ordering::Relaxed),
                        Some((commit, phys)),
                        crate::cardmem::room().1,
                        vram_budget,
                        total_ram_gib,
                        legacy_compact && warm_replay_opt,
                        warm_replay_opt,
                    )
                },
            );
            if next != cur {
                DYNAMIC_WORKER_LIMIT.store(next, Ordering::Release);
                tracing::debug!(
                    prev = cur,
                    next,
                    max_workers = max_w,
                    avail_phys_mb = phys >> 20,
                    avail_commit_mb = commit >> 20,
                    offline,
                    legacy_compact,
                    legacy_warm_boost,
                    warm_replay_opt,
                    warming_from_manifest,
                    in_warm_window,
                    "pipeline workers: dynamically scaled active concurrency from live RAM/commit headroom"
                );
            }
            next
        }
        None => cur,
    };
    *guard = Some(Instant::now());
    next
}

/// Dynamic RAM + commit adaptive concurrency gate (`LARP_COMPILE_MEMORY=0` disables).
/// Workers `0..2` always run; higher workers wait whenever `pool_idx >= limit`
/// as [`DYNAMIC_WORKER_LIMIT`] scales continuously with live free RAM & commit.
fn compile_memory_wait(pool_idx: usize, total_workers: usize) {
    if pool_idx < 2 {
        return;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LARP_COMPILE_MEMORY").is_none_or(|v| v != "0")) {
        return;
    }
    let mut limit = tune_dynamic_worker_limit(total_workers);
    if pool_idx < limit {
        return;
    }
    while pool_idx >= limit && IN_WAIT.load(Ordering::Relaxed) == 0 {
        std::thread::sleep(Duration::from_millis(150));
        limit = tune_dynamic_worker_limit(total_workers);
    }
}

/// Clean-room pure predicate determining whether startup burst workers stay active
/// (`A-09`, `02-larpcity #1578`): active during offline precompile, startup hold,
/// render-phase wait, or while `PHASES_HOOKED && !PHASES_DONE && !WORLD_ENTERED`
/// so cold menu-to-world batches stay at burst concurrency until phases finish.
#[inline]
fn burst_workers_active(
    offline: bool,
    hold: bool,
    at_phases: bool,
    phases_hooked: bool,
    phases_done: bool,
    world_entered: bool,
) -> bool {
    offline || hold || at_phases || (phases_hooked && !phases_done && !world_entered)
}

/// True whenever pipeline workers should use 100% available CPU resources at
/// `NORMAL` priority (zero E-core offload): offline `larp precompile`,
/// user-locked-out boot hold (`HOLD`), render-phase hold (`AT_PHASES`), or
/// hooked pre-world phase build (`PHASES_HOOKED && !PHASES_DONE`).
#[inline]
pub(super) fn full_compile_burst() -> bool {
    burst_workers_active(
        OFFLINE_PRECOMPILE.load(Ordering::Relaxed),
        HOLD.load(Ordering::Relaxed),
        AT_PHASES.load(Ordering::Relaxed),
        PHASES_HOOKED.load(Ordering::Acquire),
        PHASES_DONE.load(Ordering::Acquire),
        WORLD_ENTERED.load(Ordering::Acquire),
    )
}

/// True while startup hold, phase warmup, or offline precompile is running.
pub(super) fn bulk_building() -> bool {
    full_compile_burst()
}

/// Pure predicate for `drop_pause` input-disconnect suppression:
/// active during any `full_compile_burst()` window AND whenever pre-world
/// pipelines are still queued (`!world_entered && waiting > 0`), without
/// suppressing genuine mid-game controller disconnects after world entry.
#[inline]
fn input_drop_hold_active(burst: bool, world_entered: bool, waiting: u64) -> bool {
    burst || (!world_entered && waiting > 0)
}

/// True whenever startup/menu-load pipeline compilation is active and transient
/// controller drops should not raise the title's disconnect modal (`BNT-133`).
/// Does not widen `full_compile_burst()` worker priority / E-core placement.
#[inline]
pub(super) fn compiling_or_holding_input() -> bool {
    input_drop_hold_active(
        full_compile_burst(),
        WORLD_ENTERED.load(Ordering::Acquire),
        WAITING.load(Ordering::Acquire),
    )
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Relaxed)
}

/// Distinct pipeline compilation phases shown in the top progress banner so
/// users can immediately tell startup prewarm, Fast-Play base hold, post-Play
/// world render-phase pipelines (~22,867), and in-game background compilation apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProgressStage {
    Startup,
    RenderPhases,
    Background,
}

fn progress_title_key(stage: ProgressStage, loading_cache: bool) -> &'static str {
    match (stage, loading_cache) {
        (ProgressStage::Startup, false) => "overlay.compiling_startup_pipelines",
        (ProgressStage::Startup, true) => "overlay.loading_startup_pipelines",
        (ProgressStage::RenderPhases, false) => "overlay.compiling_world_pipelines",
        (ProgressStage::RenderPhases, true) => "overlay.loading_world_pipelines",
        (ProgressStage::Background, false) => "overlay.compiling_background_pipelines",
        (ProgressStage::Background, true) => "overlay.loading_background_pipelines",
    }
}

fn wake_workers_after_hold() {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    AVAILABLE.notify_all();
    REQUESTED_AVAIL.notify_all();
}

const HOLD_EMPTY: Duration = Duration::from_millis(400);

/// Whether `frame_render_phases_create` was hooked, and whether it has returned
/// (`09-darner 8741ec24`: defers `g_frame_reset_request` until render phases exist).
static PHASES_HOOKED: AtomicBool = AtomicBool::new(false);
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

pub(crate) fn render_phases_hooked() {
    PHASES_HOOKED.store(true, Ordering::Release);
}

pub(crate) fn render_phases_ready() -> bool {
    !PHASES_HOOKED.load(Ordering::Acquire) || PHASES_DONE.load(Ordering::Acquire)
}

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Moment startup warmup hold ended ([`finish_warm_hold`]), used by `W14E-3`
/// (`62-linkoarts 1bed0fa64`) to log once per minute while stalled at the start screen.
static HOLD_ENDED: OnceLock<Instant> = OnceLock::new();

/// Returns the whole-minute count to log when the title stays on its start screen
/// `since_ready` after warmup finished (`62-linkoarts 1bed0fa64`, GPL-3.0-or-later).
fn start_screen_line(since_ready: Duration, said: u64) -> Option<u64> {
    let minutes = since_ready.as_secs() / 60;
    (minutes > said).then_some(minutes)
}

fn start_screen_line_if_drained(since_ready: Duration, said: u64, waiting: u64) -> Option<u64> {
    (waiting == 0).then(|| start_screen_line(since_ready, said)).flatten()
}

const POST_HOLD_STALL_FIRST: Duration = Duration::from_secs(30);
const POST_HOLD_STALL_REPEAT: Duration = Duration::from_secs(60);

fn post_hold_stall_due(
    hold: bool,
    listed_queued: bool,
    waiting: u64,
    stalled_for: Duration,
    next_log_at: Duration,
) -> bool {
    !hold && listed_queued && waiting > 0 && stalled_for >= next_log_at
}

fn log_post_hold_stall(waiting: u64, finished_now: u64, stalled_for: Duration) {
    let (queue_locked, bg_workers, compiling_n, queued_len, base_len, requested_len) =
        match QUEUE.try_lock() {
            Ok(q) => (
                false,
                q.bg_workers.len(),
                q.compiling.len(),
                q.queued.len(),
                q.base.len(),
                q.requested.len(),
            ),
            Err(_) => (true, 0, 0, 0, 0, 0),
        };
    let (active_jobs_locked, active_jobs) = match ACTIVE_JOBS.try_lock() {
        Ok(jobs) => {
            let mut list = Vec::new();
            for (slot, job) in jobs.iter().enumerate() {
                if let Some(p) = job {
                    let tid = p.maker_tid.load(Ordering::Relaxed);
                    list.push(format!("s{slot}:{}@t{tid}", p.key()));
                    if list.len() >= 16 {
                        break;
                    }
                }
            }
            (false, list)
        }
        Err(_) => (true, Vec::new()),
    };
    let bg_compute_pending = BG_COMPUTE
        .try_lock()
        .map(|s| s.has_unstarted_or_queuing())
        .unwrap_or(false);
    tracing::warn!(
        waiting,
        finished = finished_now,
        stalled_s = stalled_for.as_secs(),
        busy = BUSY.load(Ordering::Relaxed),
        here_now = HERE_NOW.load(Ordering::Relaxed),
        in_play_workers = IN_PLAY_WORKERS.load(Ordering::Relaxed),
        dynamic_limit = DYNAMIC_WORKER_LIMIT.load(Ordering::Relaxed),
        guard_caught = GUARD_CAUGHT.load(Ordering::Relaxed),
        commit_pressure = ?crate::commit_pressure::current(),
        bg_compute_pending,
        queue_locked,
        bg_workers,
        compiling_n,
        queued_len,
        base_len,
        requested_len,
        active_jobs_locked,
        active_jobs = ?active_jobs,
        "pipelines: post-HOLD queue stalled (no completion progress)"
    );
}

/// Returns whether post-warmup DXIL/container shedding is enabled
/// (`LARP_SHED_DXIL`, default ON; `0|off|false|no` disables for A/B commit testing).
fn shed_dxil_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SHED_DXIL").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Clean-room content-addressed `Arc<[u8]>` stage-DXIL interner (`WL-A07`):
/// deduplicates identical stage DXIL payloads across concurrent workers and
/// shared/evicted reloads using weak references (0 bytes retained once all
/// active compiles drop their pins).
struct StageDxilInterner {
    entries: Mutex<crate::host::FastMap<[u8; 32], std::sync::Weak<[u8]>>>,
    sweep_at: AtomicUsize,
}

static STAGE_DXIL_INTERNER: OnceLock<StageDxilInterner> = OnceLock::new();
static STAGE_DXIL_INTERN_HITS: AtomicU64 = AtomicU64::new(0);
static STAGE_DXIL_INTERN_MISSES: AtomicU64 = AtomicU64::new(0);
static STAGE_DXIL_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);

impl StageDxilInterner {
    const INITIAL_SWEEP_AT: usize = 512;

    fn new() -> Self {
        Self {
            entries: Mutex::new(crate::host::FastMap::default()),
            sweep_at: AtomicUsize::new(Self::INITIAL_SWEEP_AT),
        }
    }

    fn intern_arc(&self, bytes: Arc<[u8]>) -> (Arc<[u8]>, bool) {
        if bytes.is_empty() {
            return (bytes, false);
        }
        let digest = *blake3::hash(&bytes).as_bytes();
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&digest).and_then(std::sync::Weak::upgrade)
            && existing.as_ref() == bytes.as_ref()
        {
            STAGE_DXIL_INTERN_HITS.fetch_add(1, Ordering::Relaxed);
            STAGE_DXIL_BYTES_SAVED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return (existing, true);
        }
        if map.len() >= self.sweep_at.load(Ordering::Relaxed) {
            map.retain(|_, w| w.strong_count() > 0);
            let next = (map.len().saturating_mul(2)).max(Self::INITIAL_SWEEP_AT);
            self.sweep_at.store(next, Ordering::Relaxed);
        }
        map.insert(digest, Arc::downgrade(&bytes));
        STAGE_DXIL_INTERN_MISSES.fetch_add(1, Ordering::Relaxed);
        (bytes, false)
    }

    #[cfg(test)]
    fn intern_bytes(&self, bytes: &[u8]) -> (Arc<[u8]>, bool) {
        if bytes.is_empty() {
            return (Arc::from([] as [u8; 0]), false);
        }
        let digest = *blake3::hash(bytes).as_bytes();
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&digest).and_then(std::sync::Weak::upgrade)
            && existing.as_ref() == bytes
        {
            STAGE_DXIL_INTERN_HITS.fetch_add(1, Ordering::Relaxed);
            STAGE_DXIL_BYTES_SAVED.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return (existing, true);
        }
        let arc: Arc<[u8]> = Arc::from(bytes);
        map.insert(digest, Arc::downgrade(&arc));
        STAGE_DXIL_INTERN_MISSES.fetch_add(1, Ordering::Relaxed);
        (arc, false)
    }

    fn sweep_dead(&self) -> usize {
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|_, w| w.strong_count() > 0);
        let next = (map.len().saturating_mul(2)).max(Self::INITIAL_SWEEP_AT);
        self.sweep_at.store(next, Ordering::Relaxed);
        before.saturating_sub(map.len())
    }
}

fn stage_dxil_interner() -> &'static StageDxilInterner {
    STAGE_DXIL_INTERNER.get_or_init(StageDxilInterner::new)
}

/// Interns a shared `Arc<[u8]>` stage DXIL buffer, deduplicating identical
/// payloads across concurrent compiles (`WL-A07`).
#[allow(dead_code)]
pub(super) fn intern_stage_dxil(bytes: Arc<[u8]>) -> Arc<[u8]> {
    stage_dxil_interner().intern_arc(bytes).0
}

fn intern_stage_dxil_from_translated(t: &super::Translated) -> Option<Arc<[u8]>> {
    match t.dxil() {
        crate::memman::Code::Shared(arc) if !arc.is_empty() => Some(stage_dxil_interner().intern_arc(arc).0),
        _ => None,
    }
}

fn stage_dxil_intern_stats() -> (u64, u64, u64) {
    (
        STAGE_DXIL_INTERN_HITS.load(Ordering::Relaxed),
        STAGE_DXIL_INTERN_MISSES.load(Ordering::Relaxed),
        STAGE_DXIL_BYTES_SAVED.load(Ordering::Relaxed),
    )
}

/// Clean-room mid-session cache checkpointing (`WL-A07`): persists newly compiled
/// lists/manifest/shader-cache mid-session once `>= 10 s` of fresh compile work
/// accumulated, `>= 2 min` elapsed since session start / last checkpoint, and
/// `>= 1.5 GiB` of physical RAM remain free so crashes/TDRs never lose progress.
const CHECKPOINT_MIN_WORK: Duration = Duration::from_secs(10);
const CHECKPOINT_MIN_INTERVAL: Duration = Duration::from_secs(120);
const CHECKPOINT_MIN_FREE_RAM: u64 = 1536 << 20;

static NEW_COMPILE_WORK_NS: AtomicU64 = AtomicU64::new(0);
static CHECKPOINTS_SAVED: AtomicU64 = AtomicU64::new(0);

#[allow(clippy::too_many_arguments)]
fn checkpoint_due(
    offline: bool,
    hold: bool,
    at_phases: bool,
    exiting: bool,
    in_flight: bool,
    elapsed_since_last: Duration,
    new_work_ns: u64,
    avail_phys_ram: Option<u64>,
) -> bool {
    !offline
        && !hold
        && !at_phases
        && !exiting
        && !in_flight
        && elapsed_since_last >= CHECKPOINT_MIN_INTERVAL
        && new_work_ns >= CHECKPOINT_MIN_WORK.as_nanos() as u64
        && avail_phys_ram.is_some_and(|avail| avail >= CHECKPOINT_MIN_FREE_RAM)
}

struct SessionCheckpoint {
    last_at: Instant,
    work_ns_at_last: u64,
    in_flight: Arc<AtomicBool>,
}

impl SessionCheckpoint {
    fn new(now: Instant) -> Self {
        Self {
            last_at: now,
            work_ns_at_last: NEW_COMPILE_WORK_NS.load(Ordering::Relaxed),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    fn maybe_spawn(&mut self, now: Instant) -> bool {
        let total_work = NEW_COMPILE_WORK_NS.load(Ordering::Relaxed);
        let new_work = total_work.saturating_sub(self.work_ns_at_last);
        let avail_ram = crate::host::available_physical_ram();
        if !checkpoint_due(
            OFFLINE_PRECOMPILE.load(Ordering::Relaxed),
            HOLD.load(Ordering::Relaxed),
            AT_PHASES.load(Ordering::Relaxed),
            super::exiting(),
            self.in_flight.load(Ordering::Acquire),
            now.saturating_duration_since(self.last_at),
            new_work,
            avail_ram,
        ) {
            return false;
        }
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.last_at = now;
        self.work_ns_at_last = total_work;
        let flag = Arc::clone(&self.in_flight);
        let avail_mb = avail_ram.unwrap_or(0) >> 20;
        let new_work_s = new_work / 1_000_000_000;
        let spawned = std::thread::Builder::new()
            .name("larp-cache-checkpoint".into())
            .spawn(move || {
                struct DoneGuard(Arc<AtomicBool>);
                impl Drop for DoneGuard {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _done = DoneGuard(flag);
                // SAFETY: plain priority call on this background checkpoint thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                if super::exiting() {
                    return;
                }
                crate::shader_cache::flush();
                super::blobs::save_created();
                let saved = CHECKPOINTS_SAVED.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::info!(
                    checkpoints = saved,
                    new_work_s,
                    avail_ram_mb = avail_mb,
                    "pipelines: mid-session cache checkpoint flushed"
                );
            });
        if spawned.is_err() {
            self.in_flight.store(false, Ordering::Release);
            return false;
        }
        true
    }
}

/// Clean-room bounded geometry+pixel digest pipeline family index (`WL-A07`):
/// files up to 128 sibling graphics PSOs per primary geometry (`mesh` or `vertex`)
/// and pixel shader digest so the first accepted `REQUESTED` submit demand-loads
/// 64–128 cached-blob siblings into `p.made` ahead of interior draw stalls.
mod family_index {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, Weak};

    use super::{Pending, Shader};
    use crate::host::FastMap;

    pub(super) const MAX_SIBLINGS: usize = super::DEMAND_LOOKAHEAD_MAX;

    pub(super) struct FamilyIndex {
        by_vs: FastMap<u64, FamilyBucket>,
        by_pixel: FastMap<u64, FamilyBucket>,
        max_siblings: usize,
        pub(super) hits: u64,
        pub(super) cap_spilled: u64,
    }

    struct FamilyBucket {
        entries: Vec<Weak<Pending>>,
        prefetched: bool,
    }

    impl FamilyIndex {
        pub(super) fn new(max_siblings: usize) -> Self {
            Self {
                by_vs: FastMap::default(),
                by_pixel: FastMap::default(),
                max_siblings,
                hits: 0,
                cap_spilled: 0,
            }
        }

        fn insert_into(
            map: &mut FastMap<u64, FamilyBucket>,
            max_siblings: usize,
            cap_spilled: &mut u64,
            hash: u64,
            p: &std::sync::Arc<Pending>,
        ) -> bool {
            if hash == 0 {
                return false;
            }
            let bucket = map.entry(hash).or_insert_with(|| FamilyBucket {
                entries: Vec::new(),
                prefetched: false,
            });
            let target = std::sync::Arc::as_ptr(p);
            if bucket.entries.iter().any(|w| w.as_ptr() == target) {
                return false;
            }
            if bucket.entries.len() >= max_siblings {
                *cap_spilled += 1;
                return false;
            }
            bucket.entries.push(std::sync::Arc::downgrade(p));
            true
        }

        pub(super) fn record(&mut self, vs_hash: u64, p: &std::sync::Arc<Pending>) -> bool {
            Self::insert_into(&mut self.by_vs, self.max_siblings, &mut self.cap_spilled, vs_hash, p)
        }

        pub(super) fn record_pipeline(
            &mut self,
            geom_hash: u64,
            pixel_hash: u64,
            p: &std::sync::Arc<Pending>,
        ) -> bool {
            let a = Self::insert_into(
                &mut self.by_vs,
                self.max_siblings,
                &mut self.cap_spilled,
                geom_hash,
                p,
            );
            let b = Self::insert_into(
                &mut self.by_pixel,
                self.max_siblings,
                &mut self.cap_spilled,
                pixel_hash,
                p,
            );
            a || b
        }

        pub(super) fn take_siblings(&mut self, vs_hash: u64, trigger: &Pending) -> Vec<std::sync::Arc<Pending>> {
            self.take_siblings_for_pipeline(vs_hash, 0, trigger, self.max_siblings)
        }

        pub(super) fn take_siblings_for_pipeline(
            &mut self,
            geom_hash: u64,
            pixel_hash: u64,
            trigger: &Pending,
            limit: usize,
        ) -> Vec<std::sync::Arc<Pending>> {
            if limit == 0 || (geom_hash == 0 && pixel_hash == 0) {
                return Vec::new();
            }
            let trigger_ptr = std::ptr::from_ref(trigger);
            let mut out = Vec::with_capacity(limit.min(self.max_siblings));
            let mut seen = crate::host::FastSet::default();
            seen.insert(trigger_ptr as usize);
            let mut drain_bucket = |bucket: &mut FamilyBucket, hits: &mut u64| {
                if bucket.prefetched || out.len() >= limit {
                    return;
                }
                bucket.prefetched = true;
                *hits += 1;
                for weak in &bucket.entries {
                    if out.len() >= limit {
                        break;
                    }
                    if let Some(sib) = weak.upgrade()
                        && seen.insert(std::sync::Arc::as_ptr(&sib) as usize)
                    {
                        out.push(sib);
                    }
                }
            };
            if geom_hash != 0
                && let Some(bucket) = self.by_vs.get_mut(&geom_hash)
            {
                drain_bucket(bucket, &mut self.hits);
            }
            if pixel_hash != 0
                && let Some(bucket) = self.by_pixel.get_mut(&pixel_hash)
            {
                drain_bucket(bucket, &mut self.hits);
            }
            out
        }
    }

    static INDEX: OnceLock<Mutex<FamilyIndex>> = OnceLock::new();
    static FAMILY_QUEUED: AtomicU64 = AtomicU64::new(0);
    static FAMILY_REFUSED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn stage_keys(shaders: &[std::sync::Arc<Shader>]) -> (u64, u64) {
        let mut geom = 0u64;
        let mut pixel = 0u64;
        for s in shaders {
            if geom == 0 && matches!(s.stage, "mesh" | "vertex") {
                geom = u64::from_str_radix(&s.hash, 16).unwrap_or(0);
            } else if pixel == 0 && s.stage == "pixel" {
                pixel = u64::from_str_radix(&s.hash, 16).unwrap_or(0);
            }
        }
        (geom, pixel)
    }

    pub(super) fn record(p: &std::sync::Arc<Pending>) {
        let (geom, pixel) = stage_keys(&p.shaders);
        if geom == 0 && pixel == 0 {
            return;
        }
        let idx = INDEX.get_or_init(|| Mutex::new(FamilyIndex::new(MAX_SIBLINGS)));
        idx.lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_pipeline(geom, pixel, p);
    }

    pub(super) fn on_requested(p: &Pending) {
        if super::OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
            || super::HOLD.load(Ordering::Acquire)
            || super::AT_PHASES.load(Ordering::Acquire)
            || !super::stream_prewarm_can_keep_resident()
        {
            return;
        }
        let (geom, pixel) = stage_keys(&p.shaders);
        if geom == 0 && pixel == 0 {
            return;
        }
        let Some(idx) = INDEX.get() else {
            return;
        };
        let limit = super::demand_sibling_lookahead();
        let siblings = idx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_siblings_for_pipeline(geom, pixel, p, limit);
        if siblings.is_empty() {
            return;
        }
        let (queued, refused) = super::queue_family_siblings(&siblings);
        if queued > 0 {
            let total = FAMILY_QUEUED.fetch_add(queued, Ordering::Relaxed) + queued;
            tracing::trace!(
                geom = format_args!("{geom:016x}"),
                pixel = format_args!("{pixel:016x}"),
                lookahead = limit,
                queued,
                refused,
                total,
                "pipelines: demand-load family sibling lookahead queued"
            );
        }
        if refused > 0 {
            FAMILY_REFUSED.fetch_add(refused, Ordering::Relaxed);
        }
    }
}

/// Slow-iGPU loading-screen release (`B-08`, `02-larpcity 5081fe6a4` `#1609`).
/// After standing `>= 10 min`, releases the title hold if the remaining queue
/// would take `>= 60 min` at the last `5 min` pace. Bypassed in offline `precompile`.
mod let_go {
    use std::collections::VecDeque;
    use std::time::Duration;

    pub(super) const STANDS: Duration = Duration::from_secs(10 * 60);
    pub(super) const REST: Duration = Duration::from_secs(60 * 60);
    const WINDOW: Duration = Duration::from_secs(5 * 60);
    const EVERY: Duration = Duration::from_secs(5);

    #[derive(Clone, Copy, Debug, Default)]
    pub(super) struct Counts {
        pub(super) computes_made: u64,
        pub(super) computes_waiting: u64,
        pub(super) all_made: u64,
        pub(super) all_waiting: u64,
    }

    #[derive(Default)]
    pub(super) struct Pace {
        computes: bool,
        seen: VecDeque<(Duration, u64)>,
    }

    impl Pace {
        pub(super) fn lets_go(&mut self, stood: Duration, counts: Counts) -> Option<Duration> {
            let computes = counts.computes_waiting > 0;
            if self.computes != computes {
                *self = Self {
                    computes,
                    seen: VecDeque::new(),
                };
            }
            let (made, waiting) = if computes {
                (counts.computes_made, counts.computes_waiting)
            } else {
                (counts.all_made, counts.all_waiting)
            };
            if self
                .seen
                .back()
                .is_none_or(|last| stood.saturating_sub(last.0) >= EVERY)
            {
                self.seen.push_back((stood, made));
            }
            while self
                .seen
                .get(1)
                .is_some_and(|second| stood.saturating_sub(second.0) >= WINDOW)
            {
                self.seen.pop_front();
            }
            let &(from, before) = self.seen.front()?;
            let took = stood.saturating_sub(from);
            // Count +1 for the pipeline currently in flight so a stalled driver still estimates.
            let done = made.saturating_sub(before) + 1;
            let rest = Duration::from_secs_f64(took.as_secs_f64() * waiting as f64 / done as f64);
            (stood >= STANDS && took >= WINDOW && rest >= REST).then_some(rest)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn let_go_after(each: Duration, after: u64) -> Option<u64> {
            let computes_take = (each * 2700).as_secs();
            let mut pace = Pace::default();
            (0..computes_take + 15_000 / after).find(|&s| {
                let computes_made = ((u128::from(s) * 1000 / each.as_millis()) as u64).min(2700);
                let others = s.saturating_sub(computes_take) * after;
                let all_made = computes_made + others;
                pace.lets_go(
                    Duration::from_secs(s),
                    Counts {
                        computes_made,
                        computes_waiting: 2700 - computes_made,
                        all_made,
                        all_waiting: 17_700 - all_made,
                    },
                )
                .is_some()
            })
        }

        #[test]
        fn hours_of_rest_let_go_and_shorter_or_drained_do_not() {
            assert_eq!(let_go_after(Duration::from_secs(15), 1), Some(STANDS.as_secs()));
            assert_eq!(let_go_after(Duration::from_millis(1200), 50), None);
            assert_eq!(let_go_after(Duration::from_millis(250), 100), None);

            // Compute drains at 2700s; remaining slow graphics pipelines let go after WINDOW.
            let at = let_go_after(Duration::from_secs(1), 1).expect("lets go");
            assert!((2700 + WINDOW.as_secs()..2700 + WINDOW.as_secs() + 10).contains(&at));

            // Stalled driver lets go only while work is waiting.
            for (waiting, lets) in [(500u64, true), (0u64, false)] {
                let mut pace = Pace::default();
                let counts = Counts {
                    all_made: 170,
                    all_waiting: waiting,
                    ..Counts::default()
                };
                let any = (0..3600).any(|s| pace.lets_go(Duration::from_secs(s), counts).is_some());
                assert_eq!(any, lets);
            }
        }
    }
}

/// Compute pipelines currently queued/making and finished (`B-08`, `02-larpcity 6c8b49d4e`).
static WAITING_COMPUTES: AtomicU64 = AtomicU64::new(0);
static FINISHED_COMPUTES: AtomicU64 = AtomicU64::new(0);

fn rest_too_long(pace: &mut let_go::Pace, stood: Duration) -> Option<Duration> {
    pace.lets_go(
        stood,
        let_go::Counts {
            computes_made: FINISHED_COMPUTES.load(Ordering::Relaxed),
            computes_waiting: WAITING_COMPUTES.load(Ordering::Relaxed),
            all_made: FINISHED.load(Ordering::Relaxed),
            all_waiting: WAITING.load(Ordering::Relaxed),
        },
    )
}

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let should_wait = waits();
    if should_wait {
        AT_PHASES.store(true, Ordering::Release);
        title_waits_lending(|l| l.loading = true);
    }
    PHASES_DONE.store(true, Ordering::Release);
    if !WORLD_ENTERED.swap(true, Ordering::AcqRel) {
        note_world_entered_for_tdr();
        wake_workers_after_hold();
    }
    if !should_wait {
        return;
    }
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    let mut pace = (!OFFLINE_PRECOMPILE.load(Ordering::Relaxed)).then(let_go::Pace::default);
    let mut rest_let_go: Option<Duration> = None;
    feeder();
    let mut last = (FINISHED.load(Ordering::Relaxed), Instant::now());
    while WAITING.load(Ordering::Relaxed) > 0 && !STUCK.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
        if let Some(p) = pace.as_mut()
            && let Some(rest) = rest_too_long(p, began.elapsed())
        {
            rest_let_go = Some(rest);
            break;
        }
        let now = FINISHED.load(Ordering::Relaxed);
        let left = WAITING.load(Ordering::Relaxed);
        if now != last.0 {
            last = (now, Instant::now());
        } else if (left <= STUCK_LEFT && last.1.elapsed() >= STUCK_AFTER) || last.1.elapsed() >= HOLD_STUCK {
            STUCK.store(true, Ordering::Relaxed);
            tracing::warn!(
                left,
                elapsed_s = last.1.elapsed().as_secs(),
                workers_busy = BUSY.load(Ordering::Relaxed),
                title_threads_making = HERE_NOW.load(Ordering::Relaxed),
                "pipelines: stuck at render phases, releasing hold without them"
            );
            break;
        }
    }
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        AT_PHASES.store(false, Ordering::Release);
        queue.lending.menu = None;
        queue.lending.loading = false;
    }
    AVAILABLE.notify_all();
    if let Some(rest) = rest_let_go {
        if HOLD.load(Ordering::Acquire) {
            finish_warm_hold();
        }
        tracing::warn!(
            queued_at_its_start = waiting,
            still_queued = WAITING.load(Ordering::Relaxed),
            computes_waiting = WAITING_COMPUTES.load(Ordering::Relaxed),
            stood_s = began.elapsed().as_secs(),
            rest_estimate_min = rest.as_secs() / 60,
            "pipelines: remaining queue projected >= 1h after 10m wait; releasing loading screen to finish in play (B-08)"
        );
    } else {
        tracing::info!(
            queued_at_its_start = waiting,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
        );
    }
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished(p: &Pending) {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if p.computes() {
        FINISHED_COMPUTES.fetch_add(1, Ordering::Relaxed);
        let _ = WAITING_COMPUTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(1))
        });
    }
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

/// Minimum single-wait or per-frame cumulative in-use pipeline wait duration
/// that triggers the gameplay stutter warning in the top progress box.
const IN_USE_STUTTER_THRESHOLD_US: u64 = 8_000;
/// Presented frame interval threshold for attributing a frame hitch to
/// concurrent on-demand (`REQUESTED`) pipeline compilation.
const PRESENT_STUTTER_US: u32 = 40_000;
/// How long the stutter notice remains visible after the most recent in-use
/// pipeline stutter so the player can clearly read it without 1-frame flicker.
const IN_USE_STUTTER_HOLD_US: u64 = 3_000_000;
/// Minimum spacing between immediate condvar wakeups to the progress thread.
const STUTTER_WAKE_MIN_GAP_US: u64 = 50_000;

/// Monotonic timestamp (`crate::host::now_us().max(1)`) of the most recent
/// gameplay stutter caused by compiling/waiting on an in-use pipeline (`0` = none).
static LAST_IN_USE_STUTTER_US: AtomicU64 = AtomicU64::new(0);
/// Packed `(frame as u32) << 32 | (accumulated_wait_us.min(u32::MAX) as u32)`
/// for lock-free per-frame accumulation of in-use pipeline waits across
/// concurrent recording threads.
static IN_USE_FRAME_WAIT: AtomicU64 = AtomicU64::new(0);
/// Live gameplay threads currently blocked waiting on or compiling an in-use
/// pipeline, the `now_us()` timestamp when the current wait burst started, and
/// the latest `now_us()` of an actual blocking wait (distinct from non-blocking
/// async `REQUESTED` background reloads).
static IN_USE_WAITERS: AtomicU64 = AtomicU64::new(0);
static IN_USE_WAIT_SINCE_US: AtomicU64 = AtomicU64::new(0);
static LAST_BLOCKING_WAIT_US: AtomicU64 = AtomicU64::new(0);
/// Worker / urgent-blob threads currently compiling an on-demand (`REQUESTED`)
/// in-use pipeline, and the `now_us()` of the latest `REQUESTED` activity.
static REQUESTED_MAKING: AtomicU64 = AtomicU64::new(0);
static LAST_REQUESTED_COMPILE_US: AtomicU64 = AtomicU64::new(0);
/// Count of newly queued pipelines that already had a cached blob on disk
/// (`has_blob(p)`), used so micro-batches of cached-blob reloads immediately
/// display "Loading" rather than flashing "Compiling" before the first finishes.
static WARMED_QUEUED: AtomicU64 = AtomicU64::new(0);
/// Wakes the progress thread immediately when a gameplay pipeline stutter hits.
static PROGRESS_WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());
static LAST_WAKE_US: AtomicU64 = AtomicU64::new(0);

#[inline]
fn gameplay_live() -> bool {
    !HOLD.load(Ordering::Relaxed)
        && !AT_PHASES.load(Ordering::Relaxed)
        && !OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
}

fn accumulate_frame_wait_us(slot: &AtomicU64, frame: u64, waited_us: u64) -> u64 {
    let tag = (frame as u32) as u64;
    let add = waited_us.min(u64::from(u32::MAX));
    let mut cur = slot.load(Ordering::Relaxed);
    loop {
        let prev_tag = cur >> 32;
        let prev_us = if prev_tag == tag { cur & 0xFFFF_FFFF } else { 0 };
        let next_us = prev_us.saturating_add(add).min(u64::from(u32::MAX));
        let next = (tag << 32) | next_us;
        match slot.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next_us,
            Err(actual) => cur = actual,
        }
    }
}

fn note_in_use_stutter_at(now_us: u64) {
    let stamp = now_us.max(1);
    LAST_IN_USE_STUTTER_US.fetch_max(stamp, Ordering::Release);
    let prev_wake = LAST_WAKE_US.load(Ordering::Relaxed);
    if stamp.saturating_sub(prev_wake) >= STUTTER_WAKE_MIN_GAP_US
        && LAST_WAKE_US
            .compare_exchange(prev_wake, stamp, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let (lock, cv) = &PROGRESS_WAKE;
        let mut seq = lock.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        cv.notify_all();
    }
}

fn stutter_banner_active(
    now_us: u64,
    last_stutter_us: u64,
    active_waiters: u64,
    wait_since_us: u64,
) -> bool {
    if last_stutter_us != 0 && now_us.saturating_sub(last_stutter_us) < IN_USE_STUTTER_HOLD_US {
        return true;
    }
    active_waiters > 0
        && wait_since_us != 0
        && now_us.saturating_sub(wait_since_us) >= IN_USE_STUTTER_THRESHOLD_US
}

struct InUseWaitGuard {
    frame: u64,
    live: bool,
    started: Instant,
}

impl InUseWaitGuard {
    fn enter(frame: u64) -> Self {
        let live = gameplay_live();
        if live {
            let now_us = crate::host::now_us().max(1);
            if IN_USE_WAITERS.fetch_add(1, Ordering::Relaxed) == 0 {
                IN_USE_WAIT_SINCE_US.store(now_us, Ordering::Release);
            } else {
                let _ = IN_USE_WAIT_SINCE_US.compare_exchange(
                    0,
                    now_us,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
            LAST_BLOCKING_WAIT_US.fetch_max(now_us, Ordering::Relaxed);
            LAST_REQUESTED_COMPILE_US.fetch_max(now_us, Ordering::Relaxed);
        }
        Self { frame, live, started: Instant::now() }
    }
}

impl Drop for InUseWaitGuard {
    fn drop(&mut self) {
        if !self.live {
            return;
        }
        if IN_USE_WAITERS.fetch_sub(1, Ordering::Relaxed) == 1 {
            IN_USE_WAIT_SINCE_US.store(0, Ordering::Release);
        }
        let waited_us = u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let now_us = crate::host::now_us().max(1);
        LAST_BLOCKING_WAIT_US.fetch_max(now_us, Ordering::Relaxed);
        LAST_REQUESTED_COMPILE_US.fetch_max(now_us, Ordering::Relaxed);
        if !gameplay_live() {
            return;
        }
        let frame_total_us = accumulate_frame_wait_us(&IN_USE_FRAME_WAIT, self.frame, waited_us);
        if waited_us >= IN_USE_STUTTER_THRESHOLD_US
            || frame_total_us >= IN_USE_STUTTER_THRESHOLD_US
        {
            note_in_use_stutter_at(now_us);
        }
    }
}

struct RequestedCompileGuard;

impl RequestedCompileGuard {
    fn enter() -> Self {
        REQUESTED_MAKING.fetch_add(1, Ordering::Relaxed);
        if gameplay_live() {
            LAST_REQUESTED_COMPILE_US.fetch_max(crate::host::now_us().max(1), Ordering::Relaxed);
        }
        Self
    }
}

impl Drop for RequestedCompileGuard {
    fn drop(&mut self) {
        REQUESTED_MAKING.fetch_sub(1, Ordering::Relaxed);
        if gameplay_live() {
            LAST_REQUESTED_COMPILE_US.fetch_max(crate::host::now_us().max(1), Ordering::Relaxed);
        }
    }
}

/// Called on each presented frame (`hitch::frame_end`) to flag frame-time
/// stutters occurring while on-demand (`REQUESTED`) in-use pipelines compile.
#[inline]
pub(super) fn on_frame_presented(dt_us: u32) {
    if dt_us < PRESENT_STUTTER_US {
        return;
    }
    on_frame_presented_slow(dt_us);
}

fn blocking_frame_stutter(
    dt_us: u32,
    now_us: u64,
    active_waiters: u64,
    here_now: u64,
    last_blocking_wait_us: u64,
) -> bool {
    if active_waiters > 0 || here_now > 0 {
        return true;
    }
    let recent_window = u64::from(dt_us).max(100_000);
    last_blocking_wait_us != 0 && now_us.saturating_sub(last_blocking_wait_us) <= recent_window
}

#[cold]
fn on_frame_presented_slow(dt_us: u32) {
    if !gameplay_live() {
        return;
    }
    let now_us = crate::host::now_us().max(1);
    // Only attribute a slow presented frame to in-use pipelines when a draw or
    // dispatch thread actually blocked (`IN_USE_WAITERS` / `HERE_NOW` /
    // `LAST_BLOCKING_WAIT_US`). Non-blocking async `REQUESTED` background
    // reloads must never falsely blame GPU-bound or streaming-bound frames.
    if blocking_frame_stutter(
        dt_us,
        now_us,
        IN_USE_WAITERS.load(Ordering::Relaxed),
        HERE_NOW.load(Ordering::Relaxed),
        LAST_BLOCKING_WAIT_US.load(Ordering::Relaxed),
    ) {
        note_in_use_stutter_at(now_us);
    }
}

/// Whether the current batch is predominantly loading cached blobs from disk
/// rather than compiling shaders from scratch (`<= 5%` fresh compiles per `B-08`,
/// `02-larpcity 6c8b49d4e` `#1603`). When no completions have arrived yet on a
/// warm cache (`warming_from_cache = true`), reports "Loading" instead of
/// falsely claiming "Compiling" during driver init / shard opens.
fn is_loading_cache(loaded: u64, compiled: u64, warmed_queued: u64, of: u64, warming_from_cache: bool) -> bool {
    if loaded > 0 || compiled > 0 {
        compiled.saturating_mul(20) <= loaded.saturating_add(compiled)
    } else {
        warming_from_cache || (warmed_queued > 0 && warmed_queued >= of)
    }
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "X of X shaders" for
/// the batch since the queue was last empty (while the title is held, during
/// background compilation, and when an in-use pipeline compile causes a
/// gameplay stutter), and that ends the hold.
/// Whether a startup is warming from on-disk blobs or rebuilding (`larpcity` #6016).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmKind {
    WarmReuse,
    ColdDriverCache,
    ManifestSkip,
    ColdRebuild,
}

impl WarmKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::WarmReuse => "warm reuse",
            Self::ColdDriverCache => "cold driver cache via library",
            Self::ManifestSkip => "manifest skip",
            Self::ColdRebuild => "cold rebuild",
        }
    }
}

#[cfg(test)]
fn warm_kind(loaded: u64, skipped: u64, compiled: u64) -> WarmKind {
    warm_kind_with_slow(loaded, skipped, compiled, 0)
}

fn warm_kind_with_slow(loaded: u64, skipped: u64, compiled: u64, slow_lib_loads: u64) -> WarmKind {
    if compiled == 0 {
        return if loaded > 0 {
            if slow_lib_loads > 0 && slow_lib_loads.saturating_mul(4) >= loaded {
                WarmKind::ColdDriverCache
            } else {
                WarmKind::WarmReuse
            }
        } else if skipped > 0 {
            WarmKind::ManifestSkip
        } else {
            WarmKind::ColdRebuild
        };
    }
    if loaded > 0 && loaded.saturating_mul(3) >= compiled {
        WarmKind::WarmReuse
    } else {
        WarmKind::ColdRebuild
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WarmReport {
    loaded: u64,
    skipped: u64,
    compiled: u64,
    slow_lib_loads: u64,
    kind: WarmKind,
}

impl WarmReport {
    #[cfg(test)]
    fn new(loaded: u64, skipped: u64, compiled: u64) -> Self {
        Self::with_slow_lib_loads(loaded, skipped, compiled, 0)
    }

    fn with_slow_lib_loads(loaded: u64, skipped: u64, compiled: u64, slow_lib_loads: u64) -> Self {
        Self {
            loaded,
            skipped,
            compiled,
            slow_lib_loads,
            kind: warm_kind_with_slow(loaded, skipped, compiled, slow_lib_loads),
        }
    }

    fn message(self) -> String {
        if self.slow_lib_loads > 0 {
            format!(
                "pipelines: warm start reusing {} blobs, {} made without ({}); {} already on disk and skipped; {} slow library loads (>={} ms, cold D3DSCache/driver)",
                self.loaded,
                self.compiled,
                self.kind.as_str(),
                self.skipped,
                self.slow_lib_loads,
                super::blobs::SLOW_LIB_LOAD_MS,
            )
        } else {
            format!(
                "pipelines: warm start reusing {} blobs, {} made without ({}); {} already on disk and skipped",
                self.loaded,
                self.compiled,
                self.kind.as_str(),
                self.skipped
            )
        }
    }
}

/// Estimated time left for the current pipeline batch once 50 are made and 10 s
/// have elapsed (`GimzzyLarp`, GPL-3.0-or-later).
fn time_left(made: u64, waiting: u64, spent: Duration) -> Option<String> {
    if waiting == 0 || made < 50 || spent < Duration::from_secs(10) {
        return None;
    }
    let secs = waiting as f64 * spent.as_secs_f64() / made as f64;
    Some(if secs < 60.0 {
        "under a minute left".into()
    } else {
        format!("about {} min left", (secs / 60.0).ceil() as u64)
    })
}

fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar (unless an in-use compile stuttered).
    const SHOWN_FROM: u64 = 10;
    const WARM_LOG_EVERY: Duration = Duration::from_secs(30);
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(move || {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut batch_comp_from = FINISHED_COMPUTES.load(Ordering::Relaxed);
        let mut batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
        let mut batch_slow_lib_from = super::blobs::SLOW_LIB_LOADS.load(Ordering::Relaxed);
        let mut batch_skipped_from = super::blobs::PASSED_OVER.load(Ordering::Relaxed);
        let mut batch_warmed_from = WARMED_QUEUED.load(Ordering::Relaxed);
        let mut batch_start = Instant::now();
        let mut last_stage: Option<ProgressStage> = None;
        let mut warm_logged_at: Option<Instant> = None;
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(ProgressStage, u64, u64, bool, bool, u64, u64, u64, u64, Option<String>)> = None;
        let mut eta_tracker = BannerEta::new();
        let mut time_left_est = super::timeleft::ByKind::default();
        let mut last = (0u64, Instant::now());
        let mut post_hold_stall_next = POST_HOLD_STALL_FIRST;
        let mut commit_checked_at: Option<Instant> = None;
        let mut was_commit_paused = false;
        let mut last_pause_evict: Option<Instant> = None;
        let mut start_screen_said = 0u64;
        let mut wake_seq = 0u64;
        // `A-09` (`02-larpcity #1661`): `workers()` takes the initial reading;
        // progress refreshes it at 4 Hz (`250 ms`) strictly while `WAITING > 0`.
        let mut memory_read = true;
        let mut last_memory_sample = Instant::now();
        let mut lending_was_active = false;
        let mut checkpoint = SessionCheckpoint::new(Instant::now());
        loop {
            if let Some(ready) = HOLD_ENDED.get().filter(|_| !PHASES_DONE.load(Ordering::Relaxed))
                && let Some(minutes) =
                    start_screen_line_if_drained(ready.elapsed(), start_screen_said, WAITING.load(Ordering::Relaxed))
            {
                start_screen_said = minutes;
                tracing::info!(
                    minutes,
                    "pipelines: all made {minutes} min ago; the title is still at its start screen, waiting for a key (Enter, A or a click), not loading"
                );
            }
            if commit_checked_at.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
                let now = Instant::now();
                commit_checked_at = Some(now);
                let _ = crate::commit_pressure::sample_and_note();
                if !OFFLINE_PRECOMPILE.load(Ordering::Relaxed) {
                    let paused = DEFER_GRAPHICS_WARMUP.load(Ordering::Relaxed)
                        || crate::commit_pressure::current() != crate::commit_pressure::CommitPressure::Normal;
                    if should_evict_while_commit_paused(paused, &mut was_commit_paused, &mut last_pause_evict, now) {
                        spawn_evict_disk_backed();
                    } else {
                        maybe_evict_periodic_idle();
                    }
                    let _ = checkpoint.maybe_spawn(now);
                }
            }
            let poll = if shown.is_some() || WAITING.load(Ordering::Relaxed) > 0 {
                Duration::from_millis(100)
            } else {
                Duration::from_millis(250)
            };
            {
                let (lock, cv) = &PROGRESS_WAKE;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if *guard == wake_seq {
                    let (guard, _) = cv.wait_timeout(guard, poll).unwrap_or_else(|e| e.into_inner());
                    wake_seq = *guard;
                } else {
                    wake_seq = *guard;
                }
            }
            let waiting = WAITING.load(Ordering::Relaxed);
            if crate::commit_pressure::enabled() {
                if waiting > 0 {
                    if !memory_read || last_memory_sample.elapsed() >= MEMORY_SAMPLE_INTERVAL {
                        note_compile_memory();
                        last_memory_sample = Instant::now();
                        memory_read = true;
                    }
                } else if std::mem::take(&mut memory_read) {
                    // Stale once the queue drains; wait for a fresh reading before bursting again.
                    set_compile_memory_in(&QUEUE, &AVAILABLE, CompileMemory::Unread);
                }
            }
            if waiting > 0 {
                let lending_now = QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .lending
                    .lends(Instant::now());
                if lending_now && !lending_was_active {
                    AVAILABLE.notify_all();
                }
                lending_was_active = lending_now;
            } else {
                lending_was_active = false;
            }
            let finished_now = FINISHED.load(Ordering::Relaxed);
            if crate::drivercache::d3dscache_truncated() {
                preload_cache_end();
            }
            if finished_now != last.0 || waiting == 0 {
                last = (finished_now, Instant::now());
                post_hold_stall_next = POST_HOLD_STALL_FIRST;
                STUCK.store(false, Ordering::Relaxed);
            } else if HOLD.load(Ordering::Relaxed)
                && LISTED_QUEUED.load(Ordering::Relaxed)
                && !STUCK.load(Ordering::Relaxed)
                && (((1..=STUCK_LEFT).contains(&waiting) && last.1.elapsed() >= STUCK_AFTER)
                    || last.1.elapsed() >= HOLD_STUCK)
            {
                STUCK.store(true, Ordering::Relaxed);
                finish_warm_hold();
                crate::overlay::hide_top();
                tracing::warn!(
                    left = waiting,
                    elapsed_s = last.1.elapsed().as_secs(),
                    workers_busy = BUSY.load(Ordering::Relaxed),
                    title_threads_making = HERE_NOW.load(Ordering::Relaxed),
                    "pipelines: stuck during prewarm, releasing title input without them"
                );
            } else if post_hold_stall_due(
                HOLD.load(Ordering::Relaxed),
                LISTED_QUEUED.load(Ordering::Relaxed),
                waiting,
                last.1.elapsed(),
                post_hold_stall_next,
            ) {
                log_post_hold_stall(waiting, finished_now, last.1.elapsed());
                post_hold_stall_next += POST_HOLD_STALL_REPEAT;
            }
            let made = finished_now.saturating_sub(batch_from);
            let of = made + waiting;
            let compiled = super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let slow_lib_loads =
                super::blobs::SLOW_LIB_LOADS.load(Ordering::Relaxed).saturating_sub(batch_slow_lib_from);
            let skipped = super::blobs::PASSED_OVER.load(Ordering::Relaxed).saturating_sub(batch_skipped_from);
            let warmed_queued = WARMED_QUEUED.load(Ordering::Relaxed).saturating_sub(batch_warmed_from);
            let loading_cache = is_loading_cache(
                loaded,
                compiled,
                warmed_queued,
                of,
                WARMING_FROM_CACHE.load(Ordering::Relaxed),
            );
            let hold = HOLD.load(Ordering::Relaxed);
            if hold
                && made > 0
                && LISTED_QUEUED.load(Ordering::Relaxed)
                && warm_logged_at.is_none_or(|at| at.elapsed() >= WARM_LOG_EVERY)
            {
                let report = WarmReport::with_slow_lib_loads(loaded, skipped, compiled, slow_lib_loads);
                tracing::info!(
                    loaded = report.loaded,
                    skipped = report.skipped,
                    compiled = report.compiled,
                    slow_lib_loads = report.slow_lib_loads,
                    lib_refused = super::blobs::LIB_REFUSED.load(Ordering::Relaxed),
                    d3dscache_warm_keys = super::opening::d3dscache_warm_count(),
                    kind = report.kind.as_str(),
                    "{}",
                    report.message()
                );
                warm_logged_at = Some(Instant::now());
            }
            {
                let ready = waiting == 0 && hold && LISTED_QUEUED.load(Ordering::Acquire)
                    && empty_since.is_some_and(|s| s.elapsed() >= HOLD_EMPTY);
                if hold && !crate::commit_pressure::play_warm_stopped() && warm::start_extra(ready, waiting) {
                    empty_since = None;
                } else if waiting == 0 {
                    let since = *empty_since.get_or_insert_with(Instant::now);
                    if hold && LISTED_QUEUED.load(Ordering::Acquire) && since.elapsed() >= HOLD_EMPTY {
                        if !crate::commit_pressure::play_warm_stopped() {
                            warm::warm_over();
                        }
                        warm::complete();
                        finish_warm_hold();
                        tracing::info!(
                            made,
                            loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                            slow_lib_loads = super::blobs::SLOW_LIB_LOADS.load(Ordering::Relaxed),
                            lib_refused = super::blobs::LIB_REFUSED.load(Ordering::Relaxed),
                            d3dscache_warm_keys = super::opening::d3dscache_warm_count(),
                            skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                            created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                            preload_card_stopped = PRELOAD_CARD.is_stopped(),
                            preload_card_skipped = PRELOAD_CARD.skipped(),
                            "pipelines: every queued one is made, the title gets its input"
                        );
                        if measured::enabled() {
                            let [ranked, served, reserved, recorded] = measured::counters();
                            tracing::info!(
                                ranked,
                                served,
                                reserved,
                                recorded,
                                known = measured::costs().map_or(0, |c| c.len()),
                                "pipelines (pso_stall_priority): ranked by earlier first-draw stalls"
                            );
                        }
                        if std::env::var_os("LARP_PRELOAD").is_some_and(|v| v != "0") {
                            preload_done(made);
                        }
                    }
                } else {
                    empty_since = None;
                }
            }
            let hold_now = HOLD.load(Ordering::Relaxed);
            if !WORLD_ENTERED.load(Ordering::Acquire)
                && crate::host::lost()
                && (BUSY.load(Ordering::Relaxed) > 0 || WAITING.load(Ordering::Relaxed) > 0)
            {
                note_compile_device_lost();
            }
            if !hold_now
                && !WORLD_ENTERED.load(Ordering::Relaxed)
                && crate::hitch::world_frames_drawn() > 0
                && !WORLD_ENTERED.swap(true, Ordering::AcqRel)
            {
                note_world_entered_for_tdr();
                wake_workers_after_hold();
            }
            static OPENING_RECORDED: AtomicBool = AtomicBool::new(false);
            if !hold_now
                && !OPENING_RECORDED.load(Ordering::Relaxed)
                && crate::hitch::world_frames_drawn() >= 600
                && !OPENING_RECORDED.swap(true, Ordering::Relaxed)
            {
                let (compute_keys, gfx_keys): (Vec<String>, Vec<String>) = SHARED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map(|m| {
                        let mut c = Vec::new();
                        let mut g = Vec::new();
                        for p in m.values() {
                            if p.asked.load(Ordering::Relaxed) != u64::MAX {
                                if p.computes() {
                                    c.push(p.key().to_owned());
                                } else {
                                    g.push(p.key().to_owned());
                                }
                            }
                        }
                        (c, g)
                    })
                    .unwrap_or_default();
                super::opening::record(compute_keys);
                super::opening::record_graphics(gfx_keys);
            }
            let at_phases = AT_PHASES.load(Ordering::Relaxed);
            let now_us = crate::host::now_us();
            let stuttering = !hold_now
                && !at_phases
                && stutter_banner_active(
                    now_us,
                    LAST_IN_USE_STUTTER_US.load(Ordering::Acquire),
                    IN_USE_WAITERS.load(Ordering::Acquire),
                    IN_USE_WAIT_SINCE_US.load(Ordering::Acquire),
                );
            if !hold_now && waiting == 0 && !stuttering {
                batch_from = FINISHED.load(Ordering::Relaxed);
                batch_comp_from = FINISHED_COMPUTES.load(Ordering::Relaxed);
                batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
                batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
                batch_slow_lib_from = super::blobs::SLOW_LIB_LOADS.load(Ordering::Relaxed);
                batch_skipped_from = super::blobs::PASSED_OVER.load(Ordering::Relaxed);
                batch_warmed_from = WARMED_QUEUED.load(Ordering::Relaxed);
                batch_start = Instant::now();
                eta_tracker.reset();
                time_left_est = super::timeleft::ByKind::default();
                last_stage = None;
                if shown.take().is_some() {
                    crate::overlay::hide_top();
                }
                continue;
            }
            let stage = if hold_now {
                ProgressStage::Startup
            } else if at_phases {
                ProgressStage::RenderPhases
            } else {
                ProgressStage::Background
            };
            if last_stage != Some(stage) {
                last_stage = Some(stage);
                batch_start = Instant::now();
                eta_tracker.reset();
                time_left_est = super::timeleft::ByKind::default();
            }
            let (disp_made, disp_of) = if of == 0 && stuttering {
                (finished_now, finished_now)
            } else {
                (made, of)
            };
            let should_show = hold_now
                || stage == ProgressStage::RenderPhases
                || disp_of >= SHOWN_FROM
                || stuttering;
            if !should_show {
                if shown.take().is_some() {
                    crate::overlay::hide_top();
                }
                continue;
            }
            let elapsed_secs = batch_start.elapsed().as_secs();
            let waiting_disp = disp_of.saturating_sub(disp_made);
            let comp_made = FINISHED_COMPUTES.load(Ordering::Relaxed).saturating_sub(batch_comp_from);
            let comp_waiting = WAITING_COMPUTES.load(Ordering::Relaxed);
            let tl_eta = time_left_est
                .update(
                    Instant::now(),
                    (comp_made, comp_waiting),
                    super::timeleft::Queue {
                        made: disp_made,
                        of: disp_of,
                        shaders_made: 0,
                        shaders_of: 0,
                    },
                    4,
                )
                .map(super::timeleft::Left::text);
            let eta = tl_eta
                .or_else(|| {
                    eta_tracker.sample(
                        batch_start.elapsed(),
                        disp_made,
                        waiting_disp,
                        LISTED_QUEUED.load(Ordering::Relaxed),
                    )
                })
                .or_else(|| time_left(disp_made, waiting_disp, batch_start.elapsed()));
            let next_key = (
                stage,
                disp_made,
                disp_of,
                loading_cache,
                stuttering,
                loaded,
                skipped,
                compiled,
                elapsed_secs,
                eta.clone(),
            );
            if shown.as_ref() != Some(&next_key) {
                shown = Some(next_key);
                crate::overlay::show_at_top(progress_panel(
                    stage,
                    disp_made,
                    disp_of,
                    loading_cache,
                    stuttering,
                    loaded,
                    skipped,
                    compiled,
                    Some(elapsed_secs),
                    eta.as_deref(),
                ));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        finish_warm_hold();
    }
}

/// The top F9-style progress panel: a distinct phase label, `X of X shaders`,
/// optional cache breakdown (`Loaded / Skipped / New`) and ETA, optional stutter
/// Rolling dual-window (15 s + 5 s) compile-banner ETA estimator (`03-gimzzy c837020`)
/// paired with ButterCream's palette (`#F4C97A` Whipped ButterCream Gold,
/// `#F06E9C` Berry Frosting Rose, `#FFF5E4` Vanilla Frosting via `overlay::*`).
/// Checks the latest 5 s separately from the 15 s window so a fast cache pass
/// never masks a slow compile tail, shows `"Estimating..."` while timing
/// stabilizes, and rounds long estimates cleanly to 1/5/15/30 s buckets.
struct BannerEta {
    history: std::collections::VecDeque<(Duration, u64, u64)>,
}

impl BannerEta {
    fn new() -> Self {
        Self { history: std::collections::VecDeque::new() }
    }

    fn reset(&mut self) {
        self.history.clear();
    }

    fn format_seconds(s: u64) -> String {
        if s < 60 {
            format!("About {s} s left")
        } else if s.is_multiple_of(60) {
            format!("About {} min left", s / 60)
        } else {
            format!("About {} min {} s left", s / 60, s % 60)
        }
    }

    fn remaining_seconds(now: (Duration, u64, u64), start: (Duration, u64, u64), recent: (Duration, u64, u64)) -> Option<u64> {
        let span = now.0.saturating_sub(start.0).as_secs_f64();
        let short = now.0.saturating_sub(recent.0).as_secs_f64();
        let done = now.1.saturating_sub(start.1);
        let last = now.1.saturating_sub(recent.1);
        let now_total = now.1.saturating_add(now.2);
        let start_total = start.1.saturating_add(start.2);
        if span < 10.0
            || short < 4.0
            || done < 20
            || last == 0
            || now_total.abs_diff(start_total) > (done / 20).max(2)
        {
            return None;
        }
        let rate = done as f64 / span;
        let latest = last as f64 / short;
        if rate.max(latest) > 2.0 * rate.min(latest) {
            return None;
        }
        let seconds = (now.2 as f64 / rate.min(latest)).ceil() as u64;
        let unit = match seconds {
            0..=10 | 56..=59 => 1,
            11..=55 => 5,
            60..=300 => 15,
            _ => 30,
        };
        Some(seconds.div_ceil(unit) * unit)
    }

    fn sample(&mut self, time: Duration, made: u64, waiting: u64, ready: bool) -> Option<String> {
        if !ready {
            self.history.clear();
            return Some("Estimating...".to_owned());
        }
        if waiting == 0 {
            self.history.clear();
            return Some("Finishing up...".to_owned());
        }
        while self.history.len() > 1 && time.saturating_sub(self.history[1].0) >= Duration::from_secs(15) {
            self.history.pop_front();
        }
        let recent = self
            .history
            .iter()
            .rev()
            .find(|s| time.saturating_sub(s.0) >= Duration::from_secs(5))
            .or_else(|| self.history.front())
            .copied();
        let out = recent
            .and_then(|r| Self::remaining_seconds((time, made, waiting), self.history[0], r))
            .map(Self::format_seconds)
            .unwrap_or_else(|| "Estimating...".to_owned());
        self.history.push_back((time, made, waiting));
        Some(out)
    }
}

/// ButterCream brand palette check for compile-banner meter/accent colors:
/// `#F4C97A` Whipped ButterCream Gold, `#F06E9C` Berry Frosting Rose, `#FFF5E4` Vanilla Frosting.
#[allow(dead_code)]
const BANNER_GOLD_RGB: [u8; 3] = [0xF4, 0xC9, 0x7A];
#[allow(dead_code)]
const BANNER_ROSE_RGB: [u8; 3] = [0xF0, 0x6E, 0x9C];
#[allow(dead_code)]
const BANNER_VANILLA_RGB: [u8; 3] = [0xFF, 0xF5, 0xE4];

/// warning when compiling in-use pipelines, and a progress bar.
#[allow(clippy::too_many_arguments)]
fn progress_panel(
    stage: ProgressStage,
    made: u64,
    of: u64,
    loading_cache: bool,
    stuttering: bool,
    loaded: u64,
    skipped: u64,
    compiled: u64,
    elapsed_secs: Option<u64>,
    eta: Option<&str>,
) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    let bar_normal = crate::overlay::accent_rgb();
    let bar_stutter = crate::overlay::warn_rgb();
    let text_stutter = crate::overlay::accent2_rgb();

    let key = progress_title_key(stage, loading_cache);
    let title = larp_core::i18n::text(key);
    let base_count = larp_core::i18n::format("overlay.shaders_progress", &[&made, &of]);
    // Append completion percentage (`35-shadder` `e138276`) when live elapsed timer is active.
    let count = if elapsed_secs.is_some() && of > 0 {
        let pct = super::timeleft::Queue { made: made.min(of), of, shaders_made: 0, shaders_of: 0 }.percent(4);
        crate::overlay::format_compile_progress(&base_count, pct)
    } else {
        base_count
    };
    let elapsed_tag = elapsed_secs.filter(|&s| s > 0).map(|s| format!("Elapsed {:02}:{:02}", s / 60, s % 60));
    let mut parts: Vec<String> = Vec::with_capacity(3);
    if loaded > 0 || skipped > 0 || compiled > 0 {
        parts.push(format!("Loaded {loaded}  Skipped {skipped}  New {compiled}"));
    }
    if let Some(el) = elapsed_tag {
        parts.push(el);
    }
    if let Some(left) = eta {
        parts.push(left.to_owned());
    }
    let detail = (!parts.is_empty()).then(|| parts.join("  -  "));
    let stutter_text = stuttering.then(|| larp_core::i18n::text("overlay.stuttering_in_use_pipelines"));
    let title_w = larp_core::i18n::display_width(title) as u16;
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let detail_w = detail.as_deref().map_or(0, |s| larp_core::i18n::display_width(s) as u16);
    let stutter_w = stutter_text.map_or(0, |s| larp_core::i18n::display_width(s) as u16);
    let row1_w = title_w.saturating_add(2).saturating_add(count_w);
    let columns = row1_w.max(detail_w).max(stutter_w).clamp(46, 74);
    let filled = if of == 0 { u16::MAX } else { (made.min(of) * u64::from(u16::MAX) / of) as u16 };
    let mut rows = Vec::with_capacity(4);
    rows.push(Row {
        band: Band::Plain,
        spans: vec![
            Span { column: 0, text: title.into(), tone: Tone::Text },
            Span { column: columns.saturating_sub(count_w), text: count, tone: Tone::Value },
        ],
    });
    if let Some(detail) = detail {
        rows.push(Row {
            band: Band::Plain,
            spans: vec![Span { column: 0, text: detail, tone: Tone::Dim }],
        });
    }
    if let Some(warning) = stutter_text {
        rows.push(Row {
            band: Band::Plain,
            spans: vec![Span {
                column: 0,
                text: warning.into(),
                tone: Tone::Rgb(text_stutter),
            }],
        });
    }
    rows.push(Row {
        band: Band::Meter {
            parts: vec![(filled, if stuttering { bar_stutter } else { bar_normal })],
            mark: None,
            thick: 4,
        },
        spans: Vec::new(),
    });
    Panel { columns, rows }
}

#[cfg(test)]
mod banner_eta_and_warm_tests {
    use super::*;

    #[test]
    fn time_left_follows_observed_batch_rate() {
        let s = Duration::from_secs;
        assert_eq!(time_left(49, 1000, s(60)), None);
        assert_eq!(time_left(500, 1000, s(9)), None);
        assert_eq!(time_left(500, 0, s(60)), None);
        assert_eq!(time_left(500, 3000, s(100)).as_deref(), Some("about 10 min left"));
        assert_eq!(time_left(500, 100, s(100)).as_deref(), Some("under a minute left"));
    }

    #[test]
    fn warm_report_classifies_reuse_skip_and_rebuild() {
        assert_eq!(WarmReport::new(100, 50, 0).kind, WarmKind::WarmReuse);
        assert_eq!(WarmReport::new(0, 500, 0).kind, WarmKind::ManifestSkip);
        assert_eq!(WarmReport::new(10, 0, 500).kind, WarmKind::ColdRebuild);
        assert_eq!(WarmReport::new(200, 0, 500).kind, WarmKind::WarmReuse);
        assert_eq!(warm_kind(100, 0, 0), WarmKind::WarmReuse);
        // Occasional slow load (<25%) stays WarmReuse, but message surfaces count.
        let minor = WarmReport::with_slow_lib_loads(100, 0, 0, 10);
        assert_eq!(minor.kind, WarmKind::WarmReuse);
        assert!(minor.message().contains("10 slow library loads"));
        // High slow-load ratio (>=25%) classifies as ColdDriverCache rather than WarmReuse.
        let cold = WarmReport::with_slow_lib_loads(100, 0, 0, 25);
        assert_eq!(cold.kind, WarmKind::ColdDriverCache);
        assert!(cold.message().contains("cold driver cache via library"));
        assert!(cold.message().contains("25 slow library loads"));
    }

    #[test]
    fn banner_eta_stabilizes_and_reestimates_on_slow_compile_tail() {
        let mut tracker = BannerEta::new();
        assert_eq!(
            tracker.sample(Duration::from_secs(1), 10, 990, false).as_deref(),
            Some("Estimating...")
        );
        for t in 0..=12u64 {
            let made = 1000 + t * 100;
            let waiting = 5000 - made;
            let out = tracker.sample(Duration::from_secs(t), made, waiting, true);
            if t < 10 {
                assert_eq!(out.as_deref(), Some("Estimating..."));
            } else if t == 12 {
                // 2800 remaining at 100/s = 28s -> rounded up to 5s bucket = 30s
                assert_eq!(out.as_deref(), Some("About 30 s left"));
            }
        }
        assert_eq!(
            tracker.sample(Duration::from_secs(13), 5000, 0, true).as_deref(),
            Some("Finishing up...")
        );
        assert_eq!(BANNER_GOLD_RGB, [244, 201, 122]);
        assert_eq!(BANNER_ROSE_RGB, [240, 110, 156]);
        assert_eq!(BANNER_VANILLA_RGB, [255, 245, 228]);
    }
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
fn run_with_frame_budget(
    spent_lock: &Mutex<(u64, Duration)>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 == u64::MAX || frame > spent.0 {
            *spent = (frame, Duration::ZERO);
        } else if frame < spent.0 {
            // An older frame's thread must never wipe a newer frame's wait budget (`05-larp-dilih` / `14-minixs`).
            return;
        }
        let left = budget.saturating_sub(spent.1);
        spent.1 += left;
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    {
        let _in_use_wait = InUseWaitGuard::enter(frame);
        f(left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// `LARP_PIPELINE_REWAIT=1`: wait again on later frames for a non-lasting
/// pipeline whose budgeted wait already timed out (`21-foxhound ef0b06b`).
fn rewait_timed_out() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PIPELINE_REWAIT").is_some_and(|v| v == "1"))
}

fn wait(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    if !p.lasting() && !rewait_timed_out() && p.timed_out.load(Ordering::Acquire) {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.slow.load(Ordering::Relaxed) && !p.computes() && claim(p) {
            make_here(p);
        } else {
            bump(p);
            until_made(p, left);
        }
    });
    if p.made.get().is_none() && !p.lasting() {
        p.timed_out.store(true, Ordering::Release);
    }
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Arc<Pending>, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    if !p.lasting() && !rewait_timed_out() && p.timed_out.load(Ordering::Acquire) {
        return;
    }
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        bump(p);
        until_made(p, left);
    });
    if p.made.get().is_none() && !p.lasting() {
        p.timed_out.store(true, Ordering::Release);
    }
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// Part of the Fast-Play base set compiled ahead of bulk background warmup.
const BASE: u8 = 2;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 3;
const MAKING: u8 = 4;

/// How far into `queued` [`Queue::pop_queued`] scans for a pipeline whose
/// uncompiled shaders no other worker is compiling (`LarpCity #4434`).
const GRAPHICS_SCAN: usize = 256;

/// Compile permits reserved for live draws during startup burst unless the title
/// waits calmly at its menu (`>= 30 s`) or loading screen (`02-larpcity #1578`).
const URGENT_RESERVE: usize = 2;
const RESERVE_CALM: Duration = Duration::from_secs(30);
/// 4 Hz `GlobalMemoryStatusEx` polling cadence while `WAITING > 0` (`02-larpcity #1661`).
const MEMORY_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

/// When queued work may borrow the [`URGENT_RESERVE`] slots during startup menu
/// or render-phase loading (`A-09`, `02-larpcity #1578`).
#[derive(Clone, Copy, Debug, Default)]
struct ReserveLending {
    menu: Option<Instant>,
    loading: bool,
    asked: Option<Instant>,
}

impl ReserveLending {
    const fn new() -> Self {
        Self { menu: None, loading: false, asked: None }
    }

    fn lends(&self, now: Instant) -> bool {
        let calm = |since: Instant| now.saturating_duration_since(since) >= RESERVE_CALM;
        (self.loading || self.menu.is_some_and(calm)) && self.asked.is_none_or(calm)
    }
}

fn title_waits_lending(change: impl FnOnce(&mut ReserveLending)) {
    change(&mut QUEUE.lock().unwrap_or_else(|e| e.into_inner()).lending);
    AVAILABLE.notify_all();
}

#[inline]
fn urgent_reserve(total: usize) -> usize {
    URGENT_RESERVE.min(total.saturating_sub(1))
}

/// Memory state gating queued background compiles (`A-09`, `02-larpcity #1661`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompileMemory {
    /// Commit pressure check disabled (`LARP_COMMIT_PRESSURE=0`, Wine): hold nothing back.
    Off,
    /// Queue was empty since the last reading: run 1 background compile until fresh sample.
    Unread,
    /// `GlobalMemoryStatusEx` failed: hold nothing back, other caps still apply.
    Untold,
    Read(CompileRoom),
}

/// Live OS memory available for queued compiles (`A-09`, `02-larpcity #1661`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompileRoom {
    /// Growable commit headroom (`ullAvailPageFile` + capped page-file growth).
    commit: u64,
    /// Real available physical RAM (`ullAvailPhys`).
    physical: u64,
    /// Peak memory weight of one driver compile (`2 GiB` Intel, `600 MiB` others).
    each: u64,
}

impl CompileRoom {
    /// Reserved growable commit for the title and OS (`3 GiB`).
    const KEPT_COMMIT: u64 = 3 << 30;
    /// Reserved physical RAM below which concurrent compiles thrash (`1 GiB`).
    const KEPT_PHYSICAL: u64 = 1 << 30;

    /// Whether one more queued compile fits beside `running` active compiles, of
    /// which `begun` started after the last memory sample. Compiles started after
    /// the sample are counted whole against commit and physical RAM; compiles
    /// already active at the sample have up to half their peak commit left to come.
    fn fits(self, running: usize, begun: usize) -> bool {
        let begun = begun.min(running) as u64;
        let before = (running as u64).saturating_sub(begun);
        let to_come = self
            .each
            .saturating_mul(begun.saturating_add(1))
            .saturating_add((self.each / 2).saturating_mul(before));
        let phys_need = Self::KEPT_PHYSICAL.saturating_add(self.each.saturating_mul(begun));
        let commit_need = Self::KEPT_COMMIT.saturating_add(to_come);
        self.physical >= phys_need && self.commit >= commit_need
    }
}

fn compile_peak_bytes(vendor: Option<u32>) -> u64 {
    if vendor == Some(crate::vendor::INTEL) {
        2 << 30
    } else {
        600 << 20
    }
}

fn note_compile_memory() {
    let vendor = crate::host::host().and_then(|h| h.adapter_vendor());
    let read = || {
        sample_compile_room_bytes().map_or(CompileMemory::Untold, |(commit, physical)| {
            CompileMemory::Read(CompileRoom {
                commit,
                physical,
                each: compile_peak_bytes(vendor),
            })
        })
    };
    if let Some(CompileMemory::Read(short)) = read_compile_memory_in(&QUEUE, &AVAILABLE, read) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                commit_left_mib = short.commit >> 20,
                physical_free_mib = short.physical >> 20,
                each_mib = short.each >> 20,
                "host pipelines: low commit/physical RAM; pacing queued compiles to 3 GiB commit + 1 GiB RAM reserve while draws proceed (said once)"
            );
        });
    }
}

/// Reads OS memory strictly outside `queue`'s lock, capturing `compile_starts`
/// before the call so any compile starting concurrently counts whole against
/// the newly published reading (`02-larpcity #1661`).
fn read_compile_memory_in(
    queue: &Mutex<Queue>,
    available: &Condvar,
    read: impl FnOnce() -> CompileMemory,
) -> Option<CompileMemory> {
    let lock = || queue.lock().unwrap_or_else(|e| e.into_inner());
    let starts = lock().compile_starts;
    let memory = read();
    let short = {
        let mut q = lock();
        let last = std::mem::replace(&mut q.compile_memory, memory);
        q.compile_starts_at_reading = starts;
        q.compile_memory_short.replace(false).then_some(last)
    };
    if short.is_some() {
        available.notify_all();
    }
    short
}

fn set_compile_memory_in(
    queue: &Mutex<Queue>,
    available: &Condvar,
    memory: CompileMemory,
) -> Option<CompileMemory> {
    read_compile_memory_in(queue, available, || memory)
}

/// Computes the allowed concurrent background compiles for `total` workers under
/// `pressure`, borrowing [`URGENT_RESERVE`] slots during burst menu/loading calm.
fn bg_limit_for(
    total: usize,
    burst: bool,
    offline: bool,
    pressure: crate::commit_pressure::CommitPressure,
    lending: &ReserveLending,
    now: Instant,
) -> usize {
    use crate::commit_pressure::CommitPressure::{Critical, Normal, Tight};
    let total = total.max(1);
    if offline {
        return match pressure {
            Normal => total,
            Tight => total.div_ceil(2),
            Critical => total.min(1),
        };
    }
    let share = if burst {
        if pressure == Normal && lending.lends(now) {
            total
        } else {
            total.saturating_sub(urgent_reserve(total)).max(1)
        }
    } else {
        total
    };
    match pressure {
        Normal => share,
        Tight => share.div_ceil(2),
        Critical => share.min(1),
    }
}

struct Queue {
    started: std::collections::BTreeSet<usize>,
    compiling: Vec<(usize, usize)>,
    queued: VecDeque<Arc<Pending>>,
    base: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Graphics pipelines with a `>= 8 ms` first-draw stall in an earlier session,
    /// dequeued ahead of `queued` at a `3:1` ratio (`LARP_PSO_STALL_PRIORITY`).
    measured: measured::Lane,
    /// Background workers currently holding a popped job (`W16C-4` `e39f04ebd`).
    bg_workers: std::collections::BTreeSet<usize>,
    /// Workers currently executing a `REQUESTED` live-draw/urgent job (`A-09`).
    req_workers: std::collections::BTreeSet<usize>,
    /// Menu / loading-screen urgent-reserve lending state (`A-09`, `#1578`).
    lending: ReserveLending,
    /// Latest 4 Hz commit + physical RAM reading (`A-09`, `#1661`).
    compile_memory: CompileMemory,
    /// Monotonic count of compiles started across workers and title threads.
    compile_starts: u64,
    /// [`Self::compile_starts`] sampled before [`Self::compile_memory`] was read.
    compile_starts_at_reading: u64,
    /// Set when queued background work was held back by [`Self::has_compile_room`].
    compile_memory_short: std::cell::Cell<bool>,
}

/// Background compile concurrency allowed under OS commit pressure (`02-larpcity e39f04ebd`, #710).
fn bg_admitted(
    pressure: crate::commit_pressure::CommitPressure,
    active_bg: usize,
    max_bg: usize,
) -> bool {
    use crate::commit_pressure::CommitPressure::{Critical, Normal, Tight};
    let cap = match pressure {
        Normal => max_bg,
        Tight => max_bg.div_ceil(2),
        Critical => max_bg.min(1),
    };
    active_bg < cap
}

/// Wakes parked pipeline workers (e.g., when `commit_pressure` relaxes).
#[allow(dead_code)]
pub(crate) fn wake_workers() {
    let _guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    AVAILABLE.notify_all();
    REQUESTED_AVAIL.notify_all();
}

fn pipeline_hold_weight(p: &Pending) -> (u8, usize) {
    let bytes: usize = p.shaders.iter().map(|s| s.container_resident_len()).sum();
    (u8::from(p.computes()), bytes)
}

impl Queue {
    const fn new() -> Self {
        Self {
            started: std::collections::BTreeSet::new(),
            compiling: Vec::new(),
            queued: VecDeque::new(),
            base: VecDeque::new(),
            requested: VecDeque::new(),
            measured: measured::Lane::new(),
            bg_workers: std::collections::BTreeSet::new(),
            req_workers: std::collections::BTreeSet::new(),
            lending: ReserveLending::new(),
            compile_memory: CompileMemory::Off,
            compile_starts: 0,
            compile_starts_at_reading: 0,
            compile_memory_short: std::cell::Cell::new(false),
        }
    }

    fn compile_begun(&self) -> usize {
        usize::try_from(self.compile_starts.saturating_sub(self.compile_starts_at_reading))
            .unwrap_or(usize::MAX)
    }

    fn active_compiles(&self, inline_active: usize) -> usize {
        self.bg_workers
            .len()
            .saturating_add(self.req_workers.len())
            .saturating_add(inline_active)
    }

    /// Whether another queued background compile fits within the 4 Hz commit +
    /// physical RAM headroom. One background compile always runs so the queue
    /// drains on any PC, and `REQUESTED` live asks are never held back.
    fn has_compile_room(&self, inline_active: usize) -> bool {
        let fits = self.bg_workers.is_empty()
            || match self.compile_memory {
                CompileMemory::Off | CompileMemory::Untold => true,
                CompileMemory::Unread => false,
                CompileMemory::Read(room) => {
                    room.fits(self.active_compiles(inline_active), self.compile_begun())
                }
            };
        if !fits {
            self.compile_memory_short.set(true);
        }
        fits
    }

    /// Releases `worker`'s `compiling`, `bg_workers`, and `req_workers` slots.
    /// Returns `true` iff freeing this slot can unblock waiting background work
    /// so callers wake `AVAILABLE` without spurious wakeups.
    fn done(&mut self, worker: usize) -> bool {
        self.compiling.retain(|&(w, _)| w != worker);
        let freed_bg = self.bg_workers.remove(&worker);
        let freed_req = self.req_workers.remove(&worker);
        let has_bg_work =
            !self.base.is_empty() || !self.queued.is_empty() || !self.measured.is_empty();
        let wakes_memory_waiter = freed_req && self.compile_memory_short.get();
        (freed_bg || wakes_memory_waiter) && has_bg_work
    }

    /// Queues a pipeline, or promotes a queued one to a higher priority lane.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        // A worker may have released the pipeline since `queue()` checked `warmed`
        // (`60-vodka-rdna` `ed80814` / `c69fa9d`).
        if prev >= priority || (priority == QUEUED && p.warmed.load(Ordering::Relaxed)) {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        match priority {
            REQUESTED => {
                p.urgent.store(false, Ordering::Release);
                self.lending.asked = Some(Instant::now());
                self.requested.push_back(p.clone());
            }
            BASE => self.base.push_back(p.clone()),
            _ if !(self.measured.attached() && self.measured.push(p)) => {
                self.queued.push_back(p.clone());
            }
            _ => {}
        }
        Some(prev == NOT_QUEUED)
    }

    /// Inserts `p` into `requested` right behind existing urgent live draws and
    /// strictly ahead of speculative `family_index` siblings. Returns whether at
    /// least one non-urgent entry was preempted.
    fn insert_urgent(&mut self, p: Arc<Pending>) -> bool {
        let idx = self
            .requested
            .iter()
            .position(|item| !item.urgent.load(Ordering::Acquire))
            .unwrap_or(self.requested.len());
        let preempted = idx < self.requested.len();
        self.requested.insert(idx, p);
        preempted
    }

    /// Marks `p` urgent and moves it ahead of speculative entries in `requested`,
    /// preserving FIFO order among urgent live draws without adding duplicates.
    /// Returns `true` iff `p` preempted an earlier non-urgent entry or backlog.
    fn promote_urgent(&mut self, p: &Arc<Pending>) -> bool {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED {
            return false;
        }
        let was_urgent = p.urgent.swap(true, Ordering::AcqRel);
        if was_urgent {
            return false;
        }
        let old_pos = self.requested.iter().position(|item| Arc::ptr_eq(item, p));
        if let Some(pos) = old_pos {
            self.requested.remove(pos);
        }
        let preempted = self.insert_urgent(Arc::clone(p));
        preempted || old_pos.is_some_and(|pos| pos > 0)
    }

    /// Queues or promotes a live foreground draw/dispatch (`REQUESTED` + `urgent=true`).
    /// Returns `(changed, added_new, preempted)`.
    fn push_urgent(&mut self, p: &Arc<Pending>) -> (bool, bool, bool) {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev == MAKING {
            return (false, false, false);
        }
        self.lending.asked = Some(Instant::now());
        if prev == REQUESTED {
            let preempted = self.promote_urgent(p);
            return (preempted, false, preempted);
        }
        p.queue_state.store(REQUESTED, Ordering::Relaxed);
        p.urgent.store(true, Ordering::Release);
        let jumped = self.insert_urgent(p.clone());
        let preempted = jumped || prev != NOT_QUEUED;
        (true, prev == NOT_QUEUED, preempted)
    }

    fn pop_queued(&mut self) -> Option<Arc<Pending>> {
        while self.queued.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            self.queued.pop_front();
        }
        if self.queued.is_empty() {
            return None;
        }
        let compiling = &self.compiling;
        let largest = full_compile_burst();
        let at = if largest {
            let mut best: Option<(usize, (u8, usize))> = None;
            for (idx, p) in self.queued.iter().take(GRAPHICS_SCAN).enumerate() {
                if p.queue_state.load(Ordering::Relaxed) != QUEUED {
                    continue;
                }
                if !compiling.is_empty()
                    && p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                {
                    continue;
                }
                let weight = pipeline_hold_weight(p);
                if best.is_none_or(|(_, bw)| weight > bw) {
                    best = Some((idx, weight));
                }
            }
            best.map_or(0, |(idx, _)| idx)
        } else if compiling.is_empty() {
            0
        } else {
            self.queued
                .iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        self.queued.remove(at)
    }

    /// Next bulk queued pipeline: highest-ranked stalled graphics pipeline from
    /// [`measured::Lane`], yielding every fourth pop (`3:1`) to `pop_queued`
    /// while the ordinary lane is non-empty so it never starves.
    fn pop_ranked(&mut self) -> Option<Arc<Pending>> {
        self.measured.attach(&mut self.queued);
        if self.measured.is_empty() {
            return self.pop_queued();
        }
        if self.measured.ordinary_turn()
            && let Some(p) = self.pop_queued()
        {
            self.measured.ordinary_made();
            return Some(p);
        }
        self.measured.pop(&self.compiling).or_else(|| self.pop_queued())
    }

    fn note_started(&mut self, worker: usize, p: &Pending) {
        for key in p.stage_keys() {
            if self.started.insert(key) {
                self.compiling.push((worker, key));
            }
        }
    }

    fn pop(&mut self, worker: usize, allow_background: bool) -> Option<(Arc<Pending>, bool)> {
        self.pop_with_policy(worker, allow_background)
    }

    fn pop_with_policy(
        &mut self,
        worker: usize,
        allow_background: bool,
    ) -> Option<(Arc<Pending>, bool)> {
        let burst = full_compile_burst();
        let offline = OFFLINE_PRECOMPILE.load(Ordering::Relaxed);
        let in_play = IN_PLAY_WORKERS.load(Ordering::Relaxed).max(2);
        let total = if burst {
            STARTUP_WORKERS.load(Ordering::Relaxed).max(in_play)
        } else {
            in_play
        };
        self.pop_with_policy_for(
            worker,
            allow_background,
            total,
            burst,
            offline,
            crate::commit_pressure::current(),
            HERE_NOW.load(Ordering::Relaxed) as usize,
            Instant::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pop_with_policy_for(
        &mut self,
        worker: usize,
        allow_background: bool,
        total_workers: usize,
        burst: bool,
        offline: bool,
        pressure: crate::commit_pressure::CommitPressure,
        inline_active: usize,
        now: Instant,
    ) -> Option<(Arc<Pending>, bool)> {
        self.done(worker);
        // Drop stale entries from front of `requested`.
        while self
            .requested
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != REQUESTED)
        {
            self.requested.pop_front();
        }
        // Wave E.2: prioritize live urgent blocking draws, then live urgent async
        // draws, then speculative non-async siblings, then remaining requested entries.
        if let Some((pick, preempted)) = pick_requested_index(&self.requested)
            && let Some(p) = self.requested.remove(pick)
            && p.queue_state.load(Ordering::Relaxed) == REQUESTED
        {
            if preempted {
                record_urgent_preempt();
            }
            self.note_started(worker, &p);
            self.req_workers.insert(worker);
            self.compile_starts = self.compile_starts.saturating_add(1);
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Some((p, true));
        }
        if !allow_background || GUARD_CAUGHT.load(Ordering::Relaxed) >= GUARD_PAUSE_AT {
            return None;
        }
        let bg_cap = bg_limit_for(total_workers, burst, offline, pressure, &self.lending, now);
        if self.bg_workers.len() >= bg_cap || !self.has_compile_room(inline_active) {
            return None;
        }
        if let Some(p) = std::iter::from_fn(|| self.base.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == BASE)
        {
            self.note_started(worker, &p);
            self.bg_workers.insert(worker);
            self.compile_starts = self.compile_starts.saturating_add(1);
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Some((p, false));
        }
        let p = self.pop_ranked()?;
        self.note_started(worker, &p);
        self.bg_workers.insert(worker);
        self.compile_starts = self.compile_starts.saturating_add(1);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some((p, false))
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();
static REQUESTED_AVAIL: Condvar = Condvar::new();
static URGENT_BLOB: Condvar = Condvar::new();

/// Selects the next valid `REQUESTED` index from `requested` and reports whether
/// it jumped ahead of an earlier queued entry (urgent blocking -> urgent async
/// -> speculative non-async -> speculative async).
fn pick_requested_index(requested: &VecDeque<Arc<Pending>>) -> Option<(usize, bool)> {
    if requested.is_empty() {
        return None;
    }
    let mut first_urgent: Option<usize> = None;
    let mut first_non_async: Option<usize> = None;
    let mut first_valid: Option<usize> = None;
    for (idx, p) in requested.iter().enumerate() {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(idx);
        }
        let urgent = p.urgent.load(Ordering::Acquire);
        let non_async = !p.is_async_geometry();
        if urgent && non_async {
            return Some((idx, first_valid != Some(idx)));
        }
        if urgent && first_urgent.is_none() {
            first_urgent = Some(idx);
        }
        if non_async && first_non_async.is_none() {
            first_non_async = Some(idx);
        }
    }
    let picked = first_urgent.or(first_non_async).or(first_valid)?;
    Some((picked, first_valid != Some(picked)))
}

/// Promotes or queues a live foreground draw/dispatch (`wait_for` / `ready_slow`)
/// ahead of speculative `family_index` siblings and bulk background queues.
fn start_urgent(p: &Arc<Pending>) -> bool {
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.urgent.store(true, Ordering::Release);
            p.make();
            return true;
        }
        return false;
    }
    let (changed, added, preempted) = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = queue.push_urgent(p);
        if outcome.0 {
            let blob = has_blob(p);
            if outcome.1 {
                if p.computes() {
                    WAITING_COMPUTES.fetch_add(1, Ordering::Relaxed);
                }
                PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
                if blob {
                    WARMED_QUEUED.fetch_add(1, Ordering::Relaxed);
                }
            }
            if blob {
                URGENT_BLOB.notify_one();
            }
            REQUESTED_AVAIL.notify_one();
            AVAILABLE.notify_one();
        }
        outcome
    };
    if preempted {
        record_urgent_preempt();
    }
    if added && !p.computes() {
        family_index::on_requested(p);
    }
    changed
}

/// Whether `p`, asked for by a draw, already has a warmed blob on disk that can
/// be loaded quickly on the dedicated `urgent-blob` lane without blocking behind
/// slow uncached compiles.
fn has_blob(p: &Pending) -> bool {
    super::blobs::dir().is_some()
        && (p.warmed.load(Ordering::Relaxed)
            || super::manifest::expected(p.key(), p.entry_scope())
                .is_some_and(|name| super::blobs::has_blob_on_disk(&name)))
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock. Returns `true` when
/// this call accepted `p` into the worker pool (or built it inline without workers).
fn start(p: &Arc<Pending>, priority: u8) -> bool {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return false;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
            return true;
        }
        return false;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let accepted = if let Some(new) = queue.push(p, priority) {
        let blob = has_blob(p);
        if new {
            if p.computes() {
                WAITING_COMPUTES.fetch_add(1, Ordering::Relaxed);
            }
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
            if blob {
                WARMED_QUEUED.fetch_add(1, Ordering::Relaxed);
            }
        }
        if priority == REQUESTED {
            if blob {
                URGENT_BLOB.notify_one();
            }
            REQUESTED_AVAIL.notify_one();
        }
        AVAILABLE.notify_one();
        new
    } else {
        false
    };
    drop(queue);
    if priority == REQUESTED && accepted && !p.computes() {
        family_index::on_requested(p);
    }
    accepted
}

/// Queues cached-blob sibling PSOs discovered by [`family_index`] without
/// recursing into [`family_index::on_requested`]. Promotes `keep_resident` within
/// [`STREAM_PREWARM_RESIDENT_CAP`] so `urgent-blob` workers actually demand-load
/// each sibling into `p.made` instead of hitting `manifest_skip` (`WL-A07`).
/// Returns `(queued, refused)`.
fn queue_family_siblings(siblings: &[Arc<Pending>]) -> (u64, u64) {
    let mut queued = 0u64;
    let mut refused = 0u64;
    let mut eligible: Vec<(Arc<Pending>, bool)> = Vec::new();
    for sib in siblings {
        if sib.made.get().is_some()
            || sib.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
            || is_bad_key(sib.key())
            || crashed::is_listed(sib.key())
            || super::skipped_shader(&sib.shaders).is_some()
            || !has_blob(sib)
        {
            refused += 1;
            continue;
        }
        let mut reserved_resident = false;
        if !sib.computes() && !sib.keep_resident.load(Ordering::Relaxed) {
            if !stream_prewarm_can_keep_resident() || !try_reserve_stream_prewarm_resident() {
                STREAM_PREWARM_SKIPPED_BUDGET.fetch_add(1, Ordering::Relaxed);
                refused += 1;
                continue;
            }
            sib.keep_resident.store(true, Ordering::Relaxed);
            reserved_resident = true;
        }
        sib.deferred.store(false, Ordering::Relaxed);
        eligible.push((Arc::clone(sib), reserved_resident));
    }
    if eligible.is_empty() {
        return (0, refused);
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut comp_queued = 0u64;
    for (sib, reserved_resident) in &eligible {
        if let Some(true) = queue.push(sib, REQUESTED) {
            queued += 1;
            if sib.computes() {
                comp_queued += 1;
            }
            WARMED_QUEUED.fetch_add(1, Ordering::Relaxed);
        } else {
            if *reserved_resident && sib.keep_resident.swap(false, Ordering::Relaxed) {
                let _ = STREAM_PREWARM_RESIDENT
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| cur.checked_sub(1));
            }
            refused += 1;
        }
    }
    if queued > 0 {
        if comp_queued > 0 {
            WAITING_COMPUTES.fetch_add(comp_queued, Ordering::Relaxed);
        }
        DEMAND_SIBLINGS_PRELOADED.fetch_add(queued, Ordering::Relaxed);
        let prev = WAITING.fetch_add(queued, Ordering::Relaxed);
        PEAK.fetch_max(prev + queued, Ordering::Relaxed);
        URGENT_BLOB.notify_all();
        REQUESTED_AVAIL.notify_all();
        AVAILABLE.notify_all();
    }
    (queued, refused)
}

/// Queues a batch of `QUEUED` pipelines under a single `QUEUE` lock +
/// `AVAILABLE.notify_all()` (used by offline `larp precompile` and startup `listed`).
fn start_queued_batch<'a>(tasks: impl IntoIterator<Item = &'a Arc<Pending>>) {
    let batch: Vec<Arc<Pending>> = tasks.into_iter().cloned().collect();
    let _ = start_priority_batch(&batch, QUEUED);
}

fn has_blob_batch(tasks: &[Arc<Pending>], min_priority: Option<u8>) -> Vec<bool> {
    if tasks.is_empty() || super::blobs::dir().is_none() {
        return vec![false; tasks.len()];
    }
    let check = |p: &Pending| {
        min_priority.is_none_or(|prio| p.queue_state.load(Ordering::Relaxed) < prio) && has_blob(p)
    };
    if tasks.len() < 256 {
        return tasks.iter().map(|p| check(p)).collect();
    }
    // Warm `LibShardVault` / `disk_index` once before spawning short chunks.
    let _ = check(&tasks[0]);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 8);
    let chunk_size = tasks.len().div_ceil(threads);
    let parts: Vec<Vec<bool>> = std::thread::scope(|scope| {
        let handles: Vec<_> = tasks
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || chunk.iter().map(|p| check(p)).collect::<Vec<bool>>()))
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let mut out = Vec::with_capacity(tasks.len());
    for part in parts {
        out.extend(part);
    }
    out
}

/// Queues a batch of `priority` pipelines (`QUEUED` or `BASE`) under a single
/// `QUEUE` lock + `AVAILABLE.notify_all()`. Precomputes `has_blob()` outside
/// `QUEUE.lock()` (in parallel for large batches) so `entry_scope()` hashing
/// and disk-index initialization never stall workers. Returns `(added, blob_ms, push_ms)`.
fn start_priority_batch_counted(tasks: &[Arc<Pending>], priority: u8) -> (u64, u64, u64) {
    if tasks.is_empty() {
        return (0, 0, 0);
    }
    if !workers() {
        let mut built = 0u64;
        for p in tasks {
            if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
                p.make();
                built += 1;
            }
        }
        return (built, 0, 0);
    }
    let blob_t0 = Instant::now();
    let blob_flags = has_blob_batch(tasks, Some(priority));
    let blob_ms = blob_t0.elapsed().as_millis() as u64;
    let push_t0 = Instant::now();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = 0u64;
    let mut comp_added = 0u64;
    for (i, p) in tasks.iter().enumerate() {
        if p.queue_state.load(Ordering::Relaxed) >= priority {
            continue;
        }
        if let Some(new) = queue.push(p, priority) {
            if new {
                added += 1;
                if p.computes() {
                    comp_added += 1;
                }
                if blob_flags.get(i).copied().unwrap_or(false) {
                    WARMED_QUEUED.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    if added > 0 {
        if comp_added > 0 {
            WAITING_COMPUTES.fetch_add(comp_added, Ordering::Relaxed);
        }
        let prev = WAITING.fetch_add(added, Ordering::Relaxed);
        PEAK.fetch_max(prev + added, Ordering::Relaxed);
        AVAILABLE.notify_all();
    }
    drop(queue);
    (added, blob_ms, push_t0.elapsed().as_millis() as u64)
}

fn start_priority_batch(tasks: &[Arc<Pending>], priority: u8) -> (u64, u64) {
    let (_, blob_ms, push_ms) = start_priority_batch_counted(tasks, priority);
    (blob_ms, push_ms)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NextLane {
    Queued,
    Requested,
    Hydrate,
}

fn next_with_hydration(
    worker: usize,
    priority_only: bool,
    park_non_burst: bool,
    mut hydration: Option<&mut hydrate::Pass>,
) -> Option<(Arc<Pending>, NextLane)> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let burst = full_compile_burst();
        if park_non_burst && !burst {
            if queue.done(worker) {
                AVAILABLE.notify_all();
            }
            return None;
        }
        let allow_bg = !priority_only || burst;
        if let Some((p, requested)) = queue.pop(worker, allow_bg) {
            return Some((p, if requested { NextLane::Requested } else { NextLane::Queued }));
        }
        if !priority_only
            && let Some(pass) = hydration.as_deref_mut()
            && !pass.exhausted()
        {
            if !bulk_building() && pass.delay().is_zero() && hydrate::idle() {
                drop(queue);
                let ready = pass.prepare();
                queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                if WAITING.load(Ordering::Relaxed) != 0 {
                    continue;
                }
                if ready
                    && !bulk_building()
                    && hydrate::idle()
                    && let Some(p) = pass.claim(&mut queue)
                {
                    return Some((p, NextLane::Hydrate));
                }
            } else if pass.delay().is_zero() {
                pass.postpone();
            }
            let delay = pass.delay().max(hydrate::GAP);
            queue = AVAILABLE.wait_timeout(queue, delay).unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        if allow_bg {
            queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
        } else {
            queue = REQUESTED_AVAIL.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Dedicated fast lane for `REQUESTED` asks that already have a cached blob on
/// disk (`Pending::warmed`), ensuring cached-blob draw loads are never
/// head-of-line blocked behind slow uncached compiles.
fn next_urgent_blob() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let mut first_any = None;
        let mut urgent_hit = None;
        for (i, p) in queue.requested.iter().enumerate() {
            if p.queue_state.load(Ordering::Relaxed) != REQUESTED || !has_blob(p) {
                continue;
            }
            if first_any.is_none() {
                first_any = Some(i);
            }
            if p.urgent.load(Ordering::Acquire) {
                if first_any != Some(i) {
                    record_urgent_preempt();
                }
                urgent_hit = Some(i);
                break;
            }
        }
        let picked = urgent_hit.or(first_any);
        if let Some(pos) = picked {
            let p = queue.requested.remove(pos).unwrap();
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return p;
        }
        queue = URGENT_BLOB.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Strictly pops `REQUESTED` live-gameplay asks (never background warmup jobs)
/// so dedicated P-core `ABOVE_NORMAL` urgent-req lanes never exceed startup
/// warmup concurrency caps while eliminating `LOWEST`/E-core priority inversion.
fn next_urgent_requested(worker: usize) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some((p, true)) = queue.pop(worker, false) {
            return p;
        }
        queue = REQUESTED_AVAIL.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Maximum default warmup/in-play workers on native Windows AMD RDNA 4
/// (`0x1002:0x75xx`, `12-funk-larp f13bc22` `W6A-2`) to avoid `amdxc64.dll`
/// parallel compiler crashes/hangs unless `LARP_PIPELINE_WORKERS` / `LARP_PRELOAD_THREADS` is set.
const WIN_AMD_RDNA4_BUSY_CAP: usize = 4;

/// Maximum default warmup workers and driver concurrency on native Windows
/// non-RDNA 4 AMD (RX 6000/7000). Lowered from 8 -> 4 (`12-funk-larp 91adcd8`)
/// to prevent `amdxc64.dll` `0x2000000c` multi-thread compiler crashes; reserves
/// foreground headroom.
const WIN_AMD_NON_RDNA4_CAP: usize = 4;

fn is_windows_amd_non_rdna4() -> bool {
    !crate::host::on_wine()
        && crate::host::host().is_some_and(|h| h.adapter_vendor() == Some(0x1002) && !h.is_amd_rdna4())
}

fn is_windows_amd_rdna4() -> bool {
    static IS_WIN_RDNA4: OnceLock<bool> = OnceLock::new();
    *IS_WIN_RDNA4.get_or_init(|| {
        !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_amd_rdna4())
    })
}

/// Default in-play pipeline workers from `cpus::threads(Pool::Pipelines)` (which
/// honors `LARP_THREADS_AUTO=0` and trims compact homogeneous `<=16T` CPUs to
/// `(logical / 2).clamp(2, 8)`), capped by RAM and native AMD stability limits
/// (`WIN_AMD_RDNA4_BUSY_CAP` on native Windows RDNA 4, `6` on other AMD).
pub(super) const LEGACY_COLD_CAP: usize = 3;
const LEGACY_WARM_MAX_WORKERS: usize = 16;

/// Cycle 5 Lane A2 (`LARP_WARM_REPLAY_OPT`, default ON; `0` restores legacy
/// whole-pool `LEGACY_COLD_CAP` throttling, `ms_6_6` pre-translation, and serial
/// shard loading).
pub(super) fn warm_replay_opt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WARM_REPLAY_OPT").is_none_or(|v| v != "0"))
}

/// True when pre-translation of `"mesh"` stages should be skipped because
/// `mesh_emul` lowers Tier-A `CornerVs` directly from console bytecode and
/// never uses native `ms_6_6` DXIL.
#[inline]
fn should_skip_pretranslate_stage(stage: &str, mesh_emul: bool, warm_replay_opt: bool) -> bool {
    warm_replay_opt && mesh_emul && stage == "mesh"
}

fn legacy_warm_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_LEGACY_WARM_BOOST").is_none_or(|v| v != "0"))
}

pub(super) fn legacy_compact_compile_cap() -> bool {
    crate::legacy::compat().mesh_emul
        && (nv_shader_heap_mb().is_some_and(|mb| mb <= NV_SHADER_HEAP_COMPACT_MAX_MB)
            || crate::vendor::own_mb() <= 8_704)
}

fn default_worker_count_for(
    pool_threads: usize,
    logical: usize,
    ram_cap: usize,
    windows_amd_rdna4: bool,
    vendor: Option<u32>,
    legacy_compact: bool,
) -> usize {
    let base = default_worker_count(pool_threads, logical, ram_cap, windows_amd_rdna4, vendor);
    if legacy_compact { base.min(LEGACY_COLD_CAP) } else { base }
}

fn default_worker_count(
    pool_threads: usize,
    logical: usize,
    ram_cap: usize,
    windows_amd_rdna4: bool,
    vendor: Option<u32>,
) -> usize {
    if windows_amd_rdna4 {
        (logical / 2).clamp(2, WIN_AMD_RDNA4_BUSY_CAP).min(ram_cap)
    } else if vendor == Some(0x1002) {
        (logical / 2).clamp(2, 6).min(ram_cap)
    } else {
        pool_threads.min(ram_cap)
    }
}

/// Shared GPU memory reserve on unified-memory (UMA) hosts (`16 GiB`, `02-larpcity #1578`).
const UMA_GPU_RAM_RESERVE_MIB: u64 = 16 * 1024;
/// Strictly above `32 GiB` (`32 * 1024 MiB`), UMA hosts scale steady workers up to
/// `logical / 2` within remaining RAM after reserving 16 GiB for shared GPU memory;
/// `<= 32 GiB` handhelds/APUs stay safely capped at `(logical / 4).clamp(2, 4)`.
fn apply_uma_worker_cap(base: usize, logical: usize, ram_mib: Option<u64>, uma: bool) -> usize {
    if !uma {
        return base;
    }
    let uma_mem = match ram_mib {
        Some(mib) => memory_cap_mib(Some(mib.saturating_sub(UMA_GPU_RAM_RESERVE_MIB))),
        None => 4,
    };
    let uma_cpu = if ram_mib.is_some_and(|mib| mib > 32 * 1024) {
        (logical / 2).clamp(2, 24)
    } else {
        (logical / 4).clamp(2, 4)
    };
    base.min(uma_cpu).min(uma_mem).max(2)
}

/// How many workers make pipelines: from `cpus::threads(Pool::Pipelines)`
/// (honoring `LARP_THREADS_AUTO=0`), capped by RAM, UMA shared-memory reserve
/// (scaling cleanly above 32 GiB UMA), AMD stability limits (2..=6 on AMD, or
/// 4 on native Windows RDNA 4), and legacy `!mesh` compact shader heaps (3 to
/// prevent `nvgpucomp64` `0x8007000E` `MeshCorner` OOMs), overridable via
/// `LARP_PIPELINE_WORKERS` / `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU`.
fn worker_count() -> usize {
    let logical = crate::cpus::usable();
    let pool_threads = crate::cpus::threads(crate::cpus::Pool::Pipelines);
    let vendor = crate::host::host().and_then(|h| h.adapter_vendor());
    let uma = crate::host::is_uma_if_ready()
        || crate::host::host().and_then(|h| h.uma_classification()).unwrap_or(false);
    let windows_amd_rdna4 = is_windows_amd_rdna4();
    let legacy_compact = legacy_compact_compile_cap();
    let env_val = std::env::var("LARP_PIPELINE_WORKERS")
        .or_else(|_| std::env::var("LARP_PRELOAD_THREADS"))
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let ram_mib = crate::host::total_physical_ram().map(|b| b >> 20);
    let ram_cap = memory_cap_mib(ram_mib);
    let default_workers = apply_uma_worker_cap(
        default_worker_count_for(
            pool_threads,
            logical,
            ram_cap,
            windows_amd_rdna4,
            vendor,
            legacy_compact,
        ),
        logical,
        ram_mib,
        uma,
    );
    let workers = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => (logical / 4).max(1),
        Some("medium" | "med") => (logical / 2).max(2),
        Some("high") => (logical * 3 / 4).clamp(2, 24),
        Some("max" | "full") => logical.clamp(2, 64),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 64)).unwrap_or(default_workers),
        None => default_workers,
    };
    tracing::info!(
        workers,
        pool_threads,
        threads_auto = crate::cpus::auto(),
        ram_gib = ram_mib.map(|m| m >> 10),
        ram_cap,
        uma,
        vendor,
        windows_amd_rdna4,
        "host pipeline workers: started"
    );
    workers
}

/// Computes the startup/boot/headless/Fast-Play-menu burst worker pool size by
/// scaling dynamically with BOTH host physical RAM and logical CPU cores:
/// - Low-RAM systems (e.g. 8-12 GB) keep a compact pool to avoid stack/compiler OOM.
/// - Mid/high-RAM systems (16 GB+ offline, 24-32 GB+ in-game) scale up to 100% of
///   logical CPUs while [`DYNAMIC_WORKER_LIMIT`] continuously tunes active threads
///   every 250 ms from live free RAM + commit headroom.
/// - Native Windows AMD keeps conservative driver compiler caps (`amdxc64` stability).
#[allow(clippy::too_many_arguments)]
fn startup_worker_count_for(
    logical: usize,
    ram_mib: Option<u64>,
    in_play: usize,
    explicit_workers: bool,
    is_win_rdna4: bool,
    vendor: Option<u32>,
    offline: bool,
    legacy_compact: bool,
    legacy_warm_boost: bool,
) -> usize {
    if explicit_workers {
        return in_play.clamp(1, 64);
    }
    if is_win_rdna4 {
        return WIN_AMD_RDNA4_BUSY_CAP.max(in_play);
    }
    if vendor == Some(0x1002) {
        return (logical / 2).clamp(2, 6).max(in_play);
    }
    if legacy_compact {
        if offline || !legacy_warm_boost {
            return in_play.clamp(1, 4);
        }
        let ram_ceiling = ram_burst_ceiling(ram_mib, offline);
        return logical.min(ram_ceiling).clamp(2, LEGACY_WARM_MAX_WORKERS).max(in_play);
    }
    let ram_ceiling = ram_burst_ceiling(ram_mib, offline);
    logical.min(ram_ceiling).clamp(2, 64).max(in_play)
}

fn startup_worker_count(
    logical: usize,
    ram_mib: Option<u64>,
    in_play: usize,
    explicit_workers: bool,
    is_win_rdna4: bool,
    vendor: Option<u32>,
    offline: bool,
) -> usize {
    startup_worker_count_for(
        logical,
        ram_mib,
        in_play,
        explicit_workers,
        is_win_rdna4,
        vendor,
        offline,
        legacy_compact_compile_cap(),
        legacy_warm_boost_enabled(),
    )
}

/// The pipeline workers' stack size (`8 MiB` default on native Windows per
/// `01-vodka #905` to avoid `nvgpucomp64`/`amdxc64` stack overflows; `64 MiB` on Wine).
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => Some(if crate::host::on_wine() { 64 << 20 } else { 8 << 20 }),
    }
}

/// Defers E-core / overflow-core pipeline worker offload until startup/menu
/// bulk compilation finishes (`12-funk-larp f13bc22` `W6A-3`).
#[inline]
fn should_offload_worker_now(holding: bool, boot_prio: bool, priority_only: bool) -> bool {
    !holding && !boot_prio && !priority_only
}

/// Pipeline compiler worker cap on the run after a pre-world GPU loss / TDR
/// while compiling pipelines (`62-linkoarts` `65be3a3`, `W11E++-1`). Restores
/// to normal worker counts once a subsequent run reaches the world.
const CAUTIOUS_WORKERS: usize = 2;
const COMPILE_TDR_FILE: &str = "compile-tdr.txt";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CompileTdrState {
    lost_while_building: bool,
    in_world: bool,
}

impl CompileTdrState {
    fn render(self) -> String {
        format!(
            "compile-tdr=1\nlost_while_building={}\nin_world={}\n",
            u8::from(self.lost_while_building),
            u8::from(self.in_world),
        )
    }

    fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()?.trim() != "compile-tdr=1" {
            return None;
        }
        let mut out = Self::default();
        let mut seen = 0u8;
        for line in lines {
            let Some((k, v)) = line.split_once('=') else { continue };
            let on = v.trim() == "1";
            match k.trim() {
                "lost_while_building" => {
                    out.lost_while_building = on;
                    seen |= 1;
                }
                "in_world" => {
                    out.in_world = on;
                    seen |= 2;
                }
                _ => {}
            }
        }
        (seen == 3).then_some(out)
    }
}

fn write_compile_tdr_state(dir: &std::path::Path, state: CompileTdrState) {
    let path = dir.join(COMPILE_TDR_FILE);
    let tmp = dir.join(format!("{COMPILE_TDR_FILE}.{}.tmp", std::process::id()));
    let text = state.render();
    let ok = std::fs::write(&tmp, &text)
        .and_then(|()| std::fs::rename(&tmp, &path))
        .or_else(|_| {
            let _ = std::fs::remove_file(&tmp);
            std::fs::write(&path, &text)
        });
    if let Err(e) = ok {
        tracing::debug!(file = %path.display(), error = %e, "pipelines: failed to write compile-tdr.txt");
    }
}

/// Whether the previous run lost the GPU while compiling pipelines before the
/// world (`compile-tdr.txt`), sampled once at worker startup before any writes.
fn previous_lost_while_building() -> bool {
    static PREVIOUS: OnceLock<bool> = OnceLock::new();
    *PREVIOUS.get_or_init(|| {
        super::blobs::dir()
            .and_then(|dir| std::fs::read_to_string(dir.join(COMPILE_TDR_FILE)).ok())
            .and_then(|text| CompileTdrState::parse(&text))
            .is_some_and(|s| s.lost_while_building && !s.in_world)
    })
}

/// Records a pre-world GPU device loss while pipelines are compiling so the
/// next launch throttles compiler workers to [`CAUTIOUS_WORKERS`].
fn note_compile_device_lost() {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if WORLD_ENTERED.load(Ordering::Acquire) || NOTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = previous_lost_while_building();
    if let Some(dir) = super::blobs::dir() {
        write_compile_tdr_state(dir, CompileTdrState { lost_while_building: true, in_world: false });
        tracing::warn!(
            cautious_workers = CAUTIOUS_WORKERS,
            "pipelines: GPU device lost while compiling pre-world; next run will throttle compiler workers to {CAUTIOUS_WORKERS} until the world loads"
        );
    }
}

/// Marks that this run reached the world cleanly, clearing any prior pre-world
/// compile-TDR throttle so the next run restores normal worker counts.
fn note_world_entered_for_tdr() {
    static CLEARED: AtomicBool = AtomicBool::new(false);
    if CLEARED.swap(true, Ordering::AcqRel) {
        return;
    }
    let was_cautious = previous_lost_while_building();
    if let Some(dir) = super::blobs::dir()
        && (was_cautious || dir.join(COMPILE_TDR_FILE).exists())
    {
        write_compile_tdr_state(dir, CompileTdrState { lost_while_building: false, in_world: true });
    }
}

/// Applies the [`CAUTIOUS_WORKERS`] cap when the previous run TDR'd while
/// compiling pipelines pre-world, unless the user explicitly configured workers.
fn apply_cautious_workers(
    in_play: usize,
    startup: usize,
    explicit_workers: bool,
    lost_while_building: bool,
) -> (usize, usize) {
    if !explicit_workers && lost_while_building {
        (in_play.min(CAUTIOUS_WORKERS), startup.min(CAUTIOUS_WORKERS))
    } else {
        (in_play, startup)
    }
}

static IN_PLAY_WORKERS: AtomicUsize = AtomicUsize::new(2);
static STARTUP_WORKERS: AtomicUsize = AtomicUsize::new(2);

fn explicit_workers_set() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var_os("LARP_PIPELINE_WORKERS")
            .or_else(|| std::env::var_os("LARP_PRELOAD_THREADS"))
            .or_else(|| std::env::var_os("LARP_PRELOAD_CPU"))
            .is_some()
    })
}

/// Starts the workers ([`worker_count`]) plus the dedicated `urgent-blob`
/// cached-blob loader lane on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        guard_start();
        let mut running = false;
        let logical = crate::cpus::usable();
        let explicit_workers = explicit_workers_set();
        let vendor = crate::host::host().and_then(|h| h.adapter_vendor());
        let ram_mib = crate::host::total_physical_ram().map(|b| b >> 20);
        let offline = OFFLINE_PRECOMPILE.load(Ordering::Relaxed);
        let raw_in_play = worker_count();
        let raw_startup = startup_worker_count(
            logical,
            ram_mib,
            raw_in_play,
            explicit_workers,
            is_windows_amd_rdna4(),
            vendor,
            offline,
        );
        let cautious = previous_lost_while_building();
        let (in_play, startup) = apply_cautious_workers(raw_in_play, raw_startup, explicit_workers, cautious);
        if (in_play, startup) != (raw_in_play, raw_startup) {
            tracing::info!(
                in_play,
                startup,
                raw_in_play,
                raw_startup,
                "host pipeline workers: held to {CAUTIOUS_WORKERS} this run after a pre-world GPU loss during compilation (compile-tdr.txt; restores once a run reaches the world)"
            );
        }
        IN_PLAY_WORKERS.store(in_play, Ordering::Relaxed);
        STARTUP_WORKERS.store(startup, Ordering::Relaxed);
        if crate::commit_pressure::enabled() {
            note_compile_memory();
        }
        let legacy_compact = legacy_compact_compile_cap();
        let legacy_warm_boost = legacy_warm_boost_enabled();
        let warm_replay_opt = warm_replay_opt_enabled();
        let initial_active = if explicit_workers || cautious {
            startup
        } else if offline && vendor != Some(0x1002) {
            warm::precompile_worker_cap(startup, ram_mib, memory_headroom(), true)
        } else {
            initial_active_workers_for(
                startup,
                memory_headroom(),
                offline,
                legacy_compact && (!warm_replay_opt || !legacy_warm_boost),
            )
        };
        DYNAMIC_WORKER_LIMIT.store(initial_active, Ordering::Release);
        let driver_cap = is_windows_amd_non_rdna4()
            .then_some(WIN_AMD_NON_RDNA4_CAP)
            .or_else(super::blobs::intel_igc_cap);
        super::drivercomp::configure(startup, driver_cap);
        let urgent_lanes = (logical / 4).clamp(2, 4);
        let urgent_req_lanes = if logical >= 8 { 2 } else { 1 };
        tracing::info!(
            in_play,
            startup,
            initial_active,
            logical,
            ram_gib = ram_mib.map(|m| m >> 10),
            offline,
            legacy_compact,
            legacy_warm_boost,
            warm_replay_opt,
            urgent_lanes,
            urgent_req_lanes,
            "host pipeline workers: adaptive RAM+core pool sized (dynamic AIMD boot/headless/menu burst, LOWEST play + P-core ABOVE_NORMAL urgent lanes)"
        );
        let preload_cpus = crate::affinity::plan(startup);
        for i in 0..startup {
            let preload_cpu = preload_cpus.get(i).copied().unwrap_or(0);
            running |= spawn_worker(i, in_play, startup, preload_cpu);
        }
        for i in 0..urgent_lanes {
            spawn_urgent_blob_worker(i);
        }
        for i in 0..urgent_req_lanes {
            spawn_urgent_requested_worker(i);
        }
        running
    })
}

/// Opts a pipeline compile worker out of Windows 11 EcoQoS thread power
/// throttling so unfocused/Alt-Tabbed pipeline builds keep full CPU clocks.
fn disable_worker_power_throttling() {
    // SAFETY: plain call on our own thread; `state` outlives the call.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE,
            ThreadPowerThrottling,
        };
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        );
    }
}

fn spawn_worker(pool_idx: usize, in_play: usize, total_workers: usize, preload_cpu: usize) -> bool {
    let priority_only = false;
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let name = format!("larp-pipelines-{slot}");
    let mut builder = std::thread::Builder::new().name(name);
    if let Some(stack) = worker_stack() {
        builder = builder.stack_size(stack);
    }
    let spawned = builder.spawn(move || {
        WORKER_SLOT.set(slot);
        super::blobs::waits_for_room();
        disable_worker_power_throttling();
        let preload_cpu = if preload_cpu != 0 && crate::affinity::unrestricted_thread() {
            preload_cpu
        } else {
            0
        };
        // Run at NORMAL during bulk startup/loading compilation so Alt-Tabbing
        // does not EcoQoS-starve shader compiles; drop to LOWEST once gameplay begins.
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
        }
        let park_non_burst = pool_idx >= in_play;
        let mut boot_prio = true;
        let mut parked = false;
        let mut offloaded = false;
        let hydrate_eligible = !priority_only && pool_idx == 1 && in_play >= 2;
        let mut hydration: Option<Option<hydrate::Pass>> = None;
        loop {
            let burst = full_compile_burst();
            if park_non_burst && !burst {
                if !parked {
                    if QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(slot) {
                        AVAILABLE.notify_all();
                    }
                    parked = true;
                }
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            parked = false;
            if burst != boot_prio {
                boot_prio = burst;
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let prio = if boot_prio || priority_only {
                        THREAD_PRIORITY_NORMAL
                    } else {
                        THREAD_PRIORITY_LOWEST
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), prio);
                }
            }
            if !priority_only || burst {
                compile_memory_wait(pool_idx, total_workers);
            }
            if hydrate_eligible && hydration.is_none() && WORLD_ENTERED.load(Ordering::Acquire) {
                hydration = Some(hydrate::Pass::new());
            }
            let asked = Instant::now();
            let Some((p, lane)) = next_with_hydration(
                slot,
                priority_only,
                park_non_burst,
                hydration.as_mut().and_then(Option::as_mut),
            ) else {
                continue;
            };
            if lane == NextLane::Hydrate {
                if let Some(Some(pass)) = hydration.as_mut() {
                    hydrate::run_hydrate(pass, &p);
                }
                // Restore base priority in case `wait_for` boosted `maker_tid` during a draw race.
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let base = if boot_prio || priority_only {
                        THREAD_PRIORITY_NORMAL
                    } else {
                        THREAD_PRIORITY_LOWEST
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), base);
                }
                continue;
            }
            let requested = lane == NextLane::Requested;
            let burst_now = full_compile_burst();
            if !offloaded && should_offload_worker_now(burst_now, boot_prio, priority_only) {
                crate::host::bulk_thread("pipelines");
                offloaded = true;
            }
            if requested && !boot_prio {
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                }
            }
            let began = Instant::now();
            {
                let _pin = crate::affinity::pin(preload_cpu, burst_now, requested);
                let _req = requested.then(RequestedCompileGuard::enter);
                // Keep throttled driver compiler threads (`drivercomp.rs`) boosted for the
                // full duration of an urgent live-draw compile even after `wait_for` returns.
                let _driver_boost = (requested && p.urgent.load(Ordering::Acquire))
                    .then(super::drivercomp::boost_guard);
                let _compile = Compile::begin(slot, &p);
                let _pace = OFFLINE_PRECOMPILE
                    .load(Ordering::Relaxed)
                    .then(|| PrecompilePaceGuard::begin(slot, &p));
                let _ = run_make(&p, &BUSY);
            }
            // Release `compiling` and `bg_workers` before looping back to
            // `compile_memory_wait` so a sleeping worker (`pool_idx >= 2`) never
            // holds a `CommitPressure::Critical` background slot and starves `0..2`.
            // Wake `AVAILABLE` if a freed background slot leaves queued work waiting,
            // preventing permanent post-HOLD stalls (`bg_workers=0, queued_len>0`).
            if QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(slot) {
                AVAILABLE.notify_all();
            }
            // Unconditionally restore base priority in case `wait_for` boosted
            // this thread from `LOWEST` to `ABOVE_NORMAL` mid-compile.
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let base = if boot_prio || priority_only {
                    THREAD_PRIORITY_NORMAL
                } else {
                    THREAD_PRIORITY_LOWEST
                };
                let _ = SetThreadPriority(GetCurrentThread(), base);
            }
            let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
            WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
            WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "host pipeline workers: one not started");
        false
    } else {
        WORKERS.fetch_add(1, Ordering::Relaxed);
        true
    }
}

fn spawn_urgent_blob_worker(idx: usize) {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-urgent-blob-{idx}"));
    if let Some(stack) = worker_stack() {
        builder = builder.stack_size(stack);
    }
    let spawned = builder.spawn(move || {
        WORKER_SLOT.set(slot);
        super::blobs::waits_for_room();
        disable_worker_power_throttling();
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
        loop {
            let p = next_urgent_blob();
            let _req = RequestedCompileGuard::enter();
            let _driver_boost = p.urgent.load(Ordering::Acquire)
                .then(super::drivercomp::boost_guard);
            let _compile = Compile::begin(slot, &p);
            let _ = run_make(&p, &BUSY);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "host pipeline workers: urgent-blob lane not started");
    }
}

/// Dedicated P-core `ABOVE_NORMAL` worker for any live gameplay `REQUESTED`
/// pipeline (cached or uncached), never offloaded via `bulk_thread` so draw-asked
/// compiles never suffer E-core / `LOWEST` priority inversion (Stage 2.1, Wall 20).
fn spawn_urgent_requested_worker(idx: usize) {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-urgent-req-{idx}"));
    if let Some(stack) = worker_stack() {
        builder = builder.stack_size(stack);
    }
    let spawned = builder.spawn(move || {
        WORKER_SLOT.set(slot);
        super::blobs::waits_for_room();
        disable_worker_power_throttling();
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
        loop {
            let p = next_urgent_requested(slot);
            let _req = RequestedCompileGuard::enter();
            let _driver_boost = p.urgent.load(Ordering::Acquire)
                .then(super::drivercomp::boost_guard);
            let _compile = Compile::begin(slot, &p);
            let _ = run_make(&p, &BUSY);
            if QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(slot) {
                AVAILABLE.notify_all();
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "host pipeline workers: urgent-req lane not started");
    }
}

fn report_warmup(started: Instant) {
    tracing::info!(
        elapsed_ms = started.elapsed().as_millis() as u64,
        worker_making_ms = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000,
        translation_ms = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000,
        waiting_for_translation_ms = super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000,
        "pipeline warmup: elapsed and summed worker milliseconds"
    );
    super::blobs::report_warmup();
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

const IDLE_EVICT_INTERVAL: Duration = Duration::from_secs(super::SHADER_IDLE_EVICT_S as u64);
static FIRST_EVICT_DONE: AtomicBool = AtomicBool::new(false);
static LAST_IDLE_EVICT_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_run_idle_evict(last_ms: u64, now_ms: u64, interval_ms: u64) -> bool {
    last_ms == 0 || now_ms.saturating_sub(last_ms) >= interval_ms
}

fn try_claim_idle_evict(now_ms: u64) -> bool {
    let interval_ms = IDLE_EVICT_INTERVAL.as_millis() as u64;
    let prev = LAST_IDLE_EVICT_MS.load(Ordering::Relaxed);
    if !should_run_idle_evict(prev, now_ms, interval_ms) {
        return false;
    }
    LAST_IDLE_EVICT_MS
        .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
}

fn maybe_evict_disk_backed() {
    if !should_evict_disk_backed_on_drain(
        OFFLINE_PRECOMPILE.load(Ordering::Relaxed),
        LISTED_QUEUED.load(Ordering::Relaxed),
        WAITING.load(Ordering::Relaxed),
        bg_compute_pending_handoff(),
    ) {
        return;
    }
    if !FIRST_EVICT_DONE.swap(true, Ordering::AcqRel) {
        LAST_IDLE_EVICT_MS.store(crate::host::now_ms().max(1), Ordering::Release);
        spawn_evict_idle_disk_backed(0);
        if let Some(interner) = STAGE_DXIL_INTERNER.get() {
            let _ = interner.sweep_dead();
        }
        crate::drivercache::trigger_early_trim();
        return;
    }
    if try_claim_idle_evict(crate::host::now_ms()) {
        spawn_evict_idle_disk_backed(super::SHADER_IDLE_EVICT_S);
        if let Some(interner) = STAGE_DXIL_INTERNER.get() {
            let _ = interner.sweep_dead();
        }
    }
}

fn maybe_evict_periodic_idle() {
    if !FIRST_EVICT_DONE.load(Ordering::Acquire) {
        return;
    }
    if try_claim_idle_evict(crate::host::now_ms()) {
        spawn_evict_idle_disk_backed(super::SHADER_IDLE_EVICT_S);
        if let Some(interner) = STAGE_DXIL_INTERNER.get() {
            let _ = interner.sweep_dead();
        }
    }
}

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        let (sp_draws, sp_hashes, sp_queued, sp_materialized, sp_resident, sp_skipped_budget) =
            stream_prewarm_stats_full();
        let (dxil_intern_hits, dxil_intern_misses, dxil_intern_bytes_saved) = stage_dxil_intern_stats();
        tracing::info!(
            driver_loaded = LOADED.load(Ordering::Relaxed),
            compiled_new = MADE.load(Ordering::Relaxed),
            passed_over = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            stream_prewarm_draws = sp_draws,
            stream_prewarm_hashes = sp_hashes,
            stream_prewarm_queued = sp_queued,
            stream_prewarm_materialized = sp_materialized,
            stream_prewarm_resident = sp_resident,
            stream_prewarm_skipped_budget = sp_skipped_budget,
            demand_siblings_preloaded = DEMAND_SIBLINGS_PRELOADED.load(Ordering::Relaxed),
            checkpoints_saved = CHECKPOINTS_SAVED.load(Ordering::Relaxed),
            stage_dxil_intern_hits = dxil_intern_hits,
            stage_dxil_intern_misses = dxil_intern_misses,
            stage_dxil_intern_saved_kb = dxil_intern_bytes_saved >> 10,
            "pipeline queue drained (session totals)"
        );
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            skipped_compiler_crash_list = SKIPPED_BAD.load(Ordering::Relaxed),
            workers_lost_to_compiler_crashes = GUARD_CAUGHT.load(Ordering::Relaxed),
            tier_b_oom_quarantined = TIER_B_OOM_QUARANTINED.load(Ordering::Relaxed),
            left_out_hits = LEFT_OUT_HITS.load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
    maybe_evict_disk_backed();
}

const COMMIT_PAUSED_EVICT_RETRY: Duration = Duration::from_secs(30);

/// Returns `true` on a rising `paused` edge and every 30 s while `paused` stays
/// true (`larpcity/larp 86df00ec`, W11C-8a).
fn should_evict_while_commit_paused(
    paused: bool,
    was_paused: &mut bool,
    last_evict: &mut Option<Instant>,
    now: Instant,
) -> bool {
    if !paused {
        *was_paused = false;
        return false;
    }
    if !*was_paused || last_evict.is_none_or(|t| now.saturating_duration_since(t) >= COMMIT_PAUSED_EVICT_RETRY) {
        *was_paused = true;
        *last_evict = Some(now);
        return true;
    }
    false
}

/// Runs `super::evict_disk_backed()` off-thread at below-normal priority
/// (immediate eviction for commit-pressure pauses).
fn spawn_evict_disk_backed() {
    spawn_evict_idle_disk_backed(0);
}

/// Runs `super::evict_idle_disk_backed(idle_s)` off-thread at below-normal priority,
/// ensuring at most one eviction scan runs at a time (`113-build-z3r0 0f0560b`).
fn spawn_evict_idle_disk_backed(idle_s: u32) {
    if !shed_dxil_enabled() {
        return;
    }
    static EVICT_RUNNING: AtomicBool = AtomicBool::new(false);
    if EVICT_RUNNING.swap(true, Ordering::AcqRel) {
        return;
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            EVICT_RUNNING.store(false, Ordering::Release);
        }
    }
    let spawned = std::thread::Builder::new().name("larp-shader-evict".into()).spawn(move || {
        let _guard = Guard;
        // SAFETY: plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
        super::evict_idle_disk_backed(idle_s);
    });
    if spawned.is_err() {
        EVICT_RUNNING.store(false, Ordering::Release);
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 4) and unknown AMD GPUs.
/// Known RDNA 3 (RX 7000) GPUs allowlisted by [`amd_glass_safe_device`] compile it cleanly.
/// Override via `LARP_AMD_GLASS_PREPASS=1|0`.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("LARP_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// Known RDNA 3 (RX 7000) Radeon display PCI DeviceIds safe to compile
/// [`AMD_GLASS_PREPASS`] without crashing or stalling `amdxc64` (`27-cnf-kittygasm` `d73298e`).
fn amd_glass_safe_device(device: u32) -> bool {
    matches!(
        device,
        0x744C // Navi 31
        | 0x747E // Navi 32
        | 0x73F0 | 0x7480 | 0x7483 | 0x7499 | 0x749F // Navi 33 (0x73F0 = RX 7600M XT)
    )
}

/// `amdxc64.dll+0xd5ae70` (`write 0x2000000c`) faulting hashes confirmed on RDNA 2
/// (`12-funk-larp 197ca4d` 8 hashes + `W16A-1 #3` 5 RX 6700 XT `#14` hashes).
const AMD_RDNA2_FAULTING_SHADERS: &[&str] = &[
    "7f05ddab771799a9",
    "05ba183058112919",
    "46539424133f9b74",
    "0aed4662a44cdf61",
    "49f2638c5dde0b23",
    "f8858586452e1ae7",
    "98b28a028bb1ab2a",
    "706c4f9cb0f4cbfd",
    "2007e47e566d5ca3",
    "72ffc690df101ebb",
    "365a74ae25a02341",
    "f606667fe7c6b893",
    "228e926c4faac818",
];

/// Whether a pipeline must be warmed through D3D12 rather than disk-only skip (`102-radeonturbo 399845c`, `W15E-1`).
#[allow(dead_code)]
pub(super) fn needs_driver_warm(compute: bool, used_before: bool) -> bool {
    used_before && !compute
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static SKIP_GLASS: OnceLock<bool> = OnceLock::new();
    let skip = *SKIP_GLASS.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return false;
        };
        if !host.is_amd() {
            return false;
        }
        let asked = match std::env::var("LARP_AMD_GLASS_PREPASS")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "on" | "true" | "yes") => Some(true),
            Some("0" | "off" | "false" | "no") => Some(false),
            _ => None,
        };
        let glass_safe = host.device_id().is_some_and(amd_glass_safe_device);
        let keep = asked.unwrap_or(glass_safe);
        if keep && glass_safe {
            tracing::info!(
                device_id = ?host.device_id(),
                "pipeline: keeping car-glass prepass shader on known AMD RDNA 3 (LARP_AMD_GLASS_PREPASS)"
            );
        }
        !keep
    });
    skip && shaders.iter().any(|s| {
        s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS)
            || AMD_RDNA2_FAULTING_SHADERS.iter().any(|h| s.hash.eq_ignore_ascii_case(h))
    })
}

/// Mesh program at whose `DispatchMesh` AMD's RX 9000 driver loses the device
/// (page fault, 0x887A0006). Left out by default on AMD cards (`LARP_AMD_LEAVE_OUT=off` draws it).
const AMD_MESH_RX9000: &str = "06a8af4c912176a2";

/// Mesh program tied to AMD RX 7000/9000 device removals (gun shop / hospital scene).
const AMD_MESH_ASKED: &str = "4cc64e0e379e2541";

/// Draw program tied to AMD GPU hang in a story mission's dive.
const AMD_DIVE: &str = "d36148c34da53e8c";

/// Programs `LARP_AMD_LEAVE_OUT` leaves out on an AMD card: unset or `default`
/// skips [`AMD_MESH_RX9000`], [`AMD_MESH_ASKED`] and [`AMD_DIVE`]; `off`/`0`/`none`
/// draws all; otherwise a comma-separated list of `default` and 16-digit hex hashes.
fn amd_leave_out_list(value: Option<&str>) -> Vec<String> {
    let value = value.map(str::trim).filter(|v| !v.is_empty()).unwrap_or("default");
    if matches!(value.to_ascii_lowercase().as_str(), "off" | "0" | "none") {
        return Vec::new();
    }
    let mut list: Vec<String> = Vec::new();
    for token in value.split(',').map(|t| t.trim().to_ascii_lowercase()) {
        let adds: Vec<String> = match token.as_str() {
            "default" => vec![
                AMD_MESH_RX9000.to_owned(),
                AMD_MESH_ASKED.to_owned(),
                AMD_DIVE.to_owned(),
            ],
            h if h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()) => vec![token.clone()],
            _ => continue,
        };
        for add in adds {
            if !list.contains(&add) {
                list.push(add);
            }
        }
    }
    list
}

/// [`amd_leave_out_list`] for this host: empty on non-AMD GPUs.
fn amd_leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        if crate::host::host().is_some_and(|h| h.is_amd()) {
            let list = amd_leave_out_list(std::env::var("LARP_AMD_LEAVE_OUT").ok().as_deref());
            if !list.is_empty() {
                tracing::info!(
                    programs = ?list,
                    "pipelines: AMD driver crash workarounds: these mesh programs are left out (LARP_AMD_LEAVE_OUT=off draws them)"
                );
            }
            list
        } else {
            Vec::new()
        }
    })
}

/// Distant RT shadow compute programs (Darner e5bd929): enabled by default;
/// `LARP_DISTANT_RT_SHADOWS=0` (or F10 `distant_rt_shadows = off`) leaves them
/// out independently of the main RT shadow setting.
const DISTANT_RT_SHADOWS: [&str; 4] = [
    "a1b20bc47e3c9597",
    "e8c962358d862e3f",
    "17829ac71aab4e8d",
    "afeea48bbb9913ad",
];

static DISTANT_RT_SHADOWS_OFF: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_driver_version(umd: u64) {
    warm::DRIVER.store(umd, Ordering::Relaxed);
}

pub fn set_distant_rt_shadows(on: bool) {
    DISTANT_RT_SHADOWS_OFF.store(!on, Ordering::Relaxed);
}

fn distant_rt_shadows_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ENV_OFF: OnceLock<bool> = OnceLock::new();
    let env_off = *ENV_OFF.get_or_init(|| {
        std::env::var("LARP_DISTANT_RT_SHADOWS").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    });
    if !(env_off || DISTANT_RT_SHADOWS_OFF.load(Ordering::Relaxed)) {
        return false;
    }
    shaders
        .iter()
        .any(|s| DISTANT_RT_SHADOWS.iter().any(|h| s.hash.eq_ignore_ascii_case(h)))
}

/// `34992f2b65a789a5` (`TemporalResolve1_Alpha`): left out while ray tracing is off
/// to prevent glowing indoor glass (`09-darner 0bf23efe`; `LARP_GLASS_RESOLVE=1` keeps it).
fn glass_resolve_left_out(shaders: &[Arc<Shader>]) -> bool {
    const GLASS_RESOLVE: &str = "34992f2b65a789a5";
    static KEPT: OnceLock<bool> = OnceLock::new();
    let kept = *KEPT.get_or_init(|| {
        std::env::var("LARP_GLASS_RESOLVE")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("1")
    });
    !kept
        && !crate::rt::expected_on()
        && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(GLASS_RESOLVE))
}

/// The alpha prepass pixel program of car lamp lenses (`PS_AlphaPrepass`,
/// `3f1c61d954b46f31`): on AMD cards its pipelines are left out by default
/// ([`lens_prepass_left_out`]), removing the "TV static" sparkle on head and
/// tail lamp lenses (the lens itself is drawn by other programs and stays;
/// `47-clancy-larp 751ec93`, `ka1qux`, GPL-3.0-or-later). NVIDIA and Intel
/// cards always draw it. `LARP_AMD_SKIP_LENS_PREPASS=0` keeps it on AMD.
const AMD_LENS_PREPASS: &str = "3f1c61d954b46f31";

fn lens_prepass_left_out(is_amd: bool, asked: Option<&str>) -> bool {
    let kept = asked.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    });
    is_amd && !kept
}

fn amd_lens_left_out(shaders: &[Arc<Shader>]) -> bool {
    static OUT: OnceLock<bool> = OnceLock::new();
    let out = *OUT.get_or_init(|| {
        let is_amd = crate::host::host().is_some_and(|h| h.is_amd());
        let asked = std::env::var("LARP_AMD_SKIP_LENS_PREPASS").ok();
        let out = lens_prepass_left_out(is_amd, asked.as_deref());
        if is_amd {
            tracing::info!(
                left_out = out,
                "pipelines: the lamp lens prepass on this AMD card (LARP_AMD_SKIP_LENS_PREPASS)"
            );
        }
        out
    });
    out && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_LENS_PREPASS))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in LARP_LEAVE_OUT");
    }
    if shaders
        .iter()
        .any(|s| amd_leave_out().iter().any(|h| s.hash.eq_ignore_ascii_case(h)))
    {
        return Some("AMD driver crash workaround (LARP_AMD_LEAVE_OUT=off draws it)");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    if amd_lens_left_out(shaders) {
        return Some("AMD lamp lens alpha prepass sparkle workaround (LARP_AMD_SKIP_LENS_PREPASS=0 keeps it)");
    }
    if !crate::amdgen::car_glass_allowed_for_host()
        && shaders
            .iter()
            .any(|s| s.hash.eq_ignore_ascii_case(crate::amdgen::CAR_GLASS_SHADER))
    {
        return Some("AMD car-glass shader gated on this Radeon generation (LARP_AMD_CAR_GLASS=on draws it)");
    }
    if distant_rt_shadows_left_out(shaders) {
        return Some("distant RT shadows turned off (LARP_DISTANT_RT_SHADOWS=0)");
    }
    if glass_resolve_left_out(shaders) {
        return Some("see-through temporal resolve left out while RT is off: prevents glowing indoor glass (LARP_GLASS_RESOLVE=1 keeps it)");
    }
    None
}

/// Compiler crashes recorded by the runtime guard, one per line (`warm-bad.txt`
/// beside the pipeline blobs). Entries carry `<key> fp=<fingerprint> ...` so
/// translator/driver updates retry quarantined pipelines automatically.
pub(crate) const WARM_BAD_FILE: &str = "warm-bad.txt";
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);
static GUARD_CAUGHT: AtomicU64 = AtomicU64::new(0);
static TIER_B_OOM_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT_HITS: AtomicU64 = AtomicU64::new(0);
static BAD_KEYS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn tier_b_oom_quarantine_enabled(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_none_or(|v| v != "0")
}

/// Kill-switch `LARP_TIER_B_OOM_QUARANTINE=0` (default ON) controlling
/// `warm-bad.txt` quarantine of Tier-B pull-VS `E_OUTOFMEMORY` driver AVs.
pub(super) fn tier_b_oom_quarantine_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tier_b_oom_quarantine_enabled(std::env::var_os("LARP_TIER_B_OOM_QUARANTINE").as_deref())
    })
}

fn format_tier_b_oom_reason(ms_hash: &str, ps_hash: Option<&str>, hr: u32) -> String {
    format!(
        "tier-b-pull-vs-oom ms={ms_hash} ps={} hr=0x{hr:08X}",
        ps_hash.unwrap_or("none")
    )
}

/// Quarantines the current thread's pipeline in `warm-bad.txt` after a Tier-B
/// pull-VS `CreateGraphicsPipelineState` returned `E_OUTOFMEMORY` with healthy
/// commit headroom and a live device (Pascal `560.94` internal driver AV).
/// Clears the thread-local `OUT_OF_MEMORY` flag so `make_unguarded` immediately
/// commits `None` instead of retrying on subsequent frames.
pub(super) fn quarantine_tier_b_oom(ms_hash: &str, ps_hash: Option<&str>, hr: u32) -> bool {
    if !tier_b_oom_quarantine_on() || warm_bad_disabled() {
        return false;
    }
    let Some(key) = making_on_this_thread() else {
        tracing::warn!(
            ms_hash = %ms_hash,
            ps_hash = ps_hash.unwrap_or("none"),
            stage = "tier_b_pull_vs",
            hresult = format_args!("0x{hr:08X}"),
            "pipeline: Tier-B pull-VS E_OUTOFMEMORY with no active pipeline key; cannot quarantine"
        );
        return false;
    };
    OUT_OF_MEMORY.set(false);
    let inserted = bad_keys(|keys| keys.insert(key.clone()));
    if inserted {
        let quarantined = TIER_B_OOM_QUARANTINED.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!(
            pipeline = %key,
            ms_hash = %ms_hash,
            ps_hash = ps_hash.unwrap_or("none"),
            stage = "tier_b_pull_vs",
            hresult = format_args!("0x{hr:08X}"),
            quarantined,
            "pipeline: Tier-B pull-VS returned E_OUTOFMEMORY with healthy commit; quarantined in warm-bad.txt (LARP_TIER_B_OOM_QUARANTINE=0 disables)"
        );
        if let Some(dir) = super::blobs::dir() {
            use std::io::Write;
            let reason = format_tier_b_oom_reason(ms_hash, ps_hash, hr);
            let fingerprint = warm_fingerprint();
            let entry = format_bad_entry(&key, &fingerprint, &reason);
            let path = dir.join(WARM_BAD_FILE);
            match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                Ok(mut f) => {
                    if let Err(err) = writeln!(f, "{entry}") {
                        tracing::warn!(pipeline = %key, error = %err, "pipeline: failed to write Tier-B OOM entry to warm-bad.txt");
                    }
                }
                Err(err) => {
                    tracing::warn!(pipeline = %key, error = %err, "pipeline: failed to open warm-bad.txt for Tier-B OOM entry");
                }
            }
        }
    }
    true
}

fn warm_bad_disabled() -> bool {
    std::env::var_os("LARP_WARM_BAD").is_some_and(|v| v == "0")
}

fn amd_host() -> bool {
    static AMD: OnceLock<bool> = OnceLock::new();
    *AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()))
}

fn warm_fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&(larp_shader::SOURCES.len() as u64).to_le_bytes());
    h.update(larp_shader::SOURCES.as_bytes());
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&[u8::from(amd_host())]);
    h.update(&driver_version().to_le_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

fn driver_version() -> i64 {
    static VERSION: OnceLock<i64> = OnceLock::new();
    *VERSION.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;
        let Some(host) = crate::host::host() else {
            return 0;
        };
        // SAFETY: plain factory and adapter queries for a live device.
        unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
                .and_then(|adapter| adapter.CheckInterfaceSupport(&IDXGIDevice::IID))
                .unwrap_or(0)
        }
    })
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn format_bad_entry(key: &str, fingerprint: &str, reason: &str) -> String {
    if reason.is_empty() {
        format!("{key} fp={fingerprint}")
    } else {
        format!("{key} fp={fingerprint} {reason}")
    }
}

fn warm_bad_retry() -> bool {
    std::env::var_os("LARP_WARM_BAD_RETRY").is_none_or(|v| v != "0")
}

/// Parsed `warm-bad.txt` entries for one fingerprint (`47-clancy-larp 05d7bbe`).
#[derive(Debug, Default)]
struct BadList {
    keys: HashSet<String>,
    /// Entries whose lines under this fingerprint are strictly device-removal
    /// strikes (eligible for one `# retry <key> fp=<fp>` expiration).
    #[cfg_attr(not(test), allow(dead_code))]
    by_removal: HashSet<String>,
    /// Per-key count of surviving `in-flight-crash` markers under this fingerprint.
    /// Requires 2 strikes before quarantining so an external kill / unrelated crash
    /// during cold compilation never permanently blacklists innocent pipelines.
    in_flight_strikes: std::collections::HashMap<String, u32>,
}

/// Number of surviving `in-flight-crash` strikes under the same fingerprint required
/// before quarantining a pipeline. A genuine uncatchable driver crash (`0xC0000409`)
/// recurs on the same pipeline on the next run (strike 2), whereas an external kill,
/// Alt+F4, timeout, or unrelated crash leaves 4–24 innocent worker markers behind
/// (strike 1 only, never quarantined).
const IN_FLIGHT_QUARANTINE_STRIKES: u32 = 2;

fn is_removal_reason(reason: &str) -> bool {
    let trimmed = reason.trim();
    trimmed.starts_with("removed-while-making") || trimmed.contains("in two runs")
}

fn is_in_flight_reason(reason: &str) -> bool {
    reason.trim() == "in-flight-crash"
}

fn parse_retry_line(line: &str, fingerprint: &str) -> Option<String> {
    let rest = line.strip_prefix("# retry ")?.trim_start();
    let mut parts = rest.split_whitespace();
    let key = parts.next()?;
    let fp = parts.next()?.strip_prefix("fp=")?;
    (is_hex(fp, 16) && fp == fingerprint && !key.is_empty()).then(|| key.to_owned())
}

fn parse_bad_list(text: &str, fingerprint: &str, retry: bool) -> BadList {
    let mut other = HashSet::new();
    let mut by_removal = HashSet::new();
    let mut retried = HashSet::new();
    let mut in_flight_strikes: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if retry
                && let Some(key) = parse_retry_line(line, fingerprint)
                && retried.insert(key.clone())
                && !other.contains(&key)
            {
                by_removal.remove(&key);
            }
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if let Some(second) = parts.next() {
            if let Some(fp) = second.strip_prefix("fp=")
                && is_hex(fp, 16)
            {
                if fp == fingerprint {
                    let reason = parts.collect::<Vec<_>>().join(" ");
                    if is_in_flight_reason(&reason) {
                        let strikes = in_flight_strikes.entry(first.to_owned()).or_insert(0);
                        *strikes = strikes.saturating_add(1);
                        if *strikes >= IN_FLIGHT_QUARANTINE_STRIKES {
                            by_removal.remove(first);
                            other.insert(first.to_owned());
                        }
                    } else if is_removal_reason(&reason) && !other.contains(first) {
                        by_removal.insert(first.to_owned());
                    } else {
                        by_removal.remove(first);
                        other.insert(first.to_owned());
                    }
                }
                continue;
            }
            if is_hex(first, 16) && is_hex(second, 32) {
                if first == fingerprint {
                    by_removal.remove(second);
                    other.insert(second.to_owned());
                }
                continue;
            }
        }
        by_removal.remove(first);
        other.insert(first.to_owned());
    }
    let mut keys = other;
    keys.extend(by_removal.iter().cloned());
    BadList { keys, by_removal, in_flight_strikes }
}

#[cfg(test)]
fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    parse_bad_list(text, fingerprint, warm_bad_retry()).keys
}

/// Lock-free in-memory crash ring recording active pipeline builds (64-bit
/// key prefix per slot, 0 = empty) so cached-blob loads pay ZERO NTFS file
/// create/delete syscalls (Stage 2.1, Wall 20), while genuinely uncached cold
/// compiles still write an NTFS `in-flight/<key>` marker to survive uncatchable
/// driver crashes (`0xC0000409`).
const IN_FLIGHT_RING_SLOTS: usize = 32;
static IN_FLIGHT_RING: [AtomicU64; IN_FLIGHT_RING_SLOTS] = [const { AtomicU64::new(0) }; IN_FLIGHT_RING_SLOTS];

fn in_flight_key_tag(key: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in key.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h.max(1)
}

fn acquire_in_flight_slot(tag: u64) -> Option<usize> {
    let start = (tag as usize) & (IN_FLIGHT_RING_SLOTS - 1);
    for probe in 0..IN_FLIGHT_RING_SLOTS {
        let idx = (start + probe) & (IN_FLIGHT_RING_SLOTS - 1);
        if IN_FLIGHT_RING[idx]
            .compare_exchange(0, tag, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return Some(idx);
        }
    }
    None
}

/// Lightweight pre-compile crash marker (`in-flight/<key>`, no fsync; `32-tequesta 911f5f7`):
/// uses a zero-syscall in-memory atomic ring slot for already-verified cached-blob loads,
/// and writes an NTFS marker only for uncached cold driver compiles that can crash
/// uncatchably (stack overflow, heap corruption, `0xC0000409`) bypassing `seh_guard.c`.
struct InFlight {
    slot: Option<usize>,
    disk: Option<std::path::PathBuf>,
}

fn in_flight_dir() -> Option<&'static std::path::Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if warm_bad_disabled() || crate::host::host().is_none() {
            return None;
        }
        let dir = super::blobs::dir()?.join("in-flight");
        std::fs::create_dir_all(&dir).ok()?;
        Some(dir)
    })
    .as_deref()
}

fn marker_text(fingerprint: &str, shaders: &[Arc<Shader>]) -> String {
    let mut text = format!("fingerprint {fingerprint}\n");
    for shader in shaders {
        text.push_str(&shader.hash);
        text.push('\n');
    }
    text
}

impl InFlight {
    fn begin(key: &str, shaders: &[Arc<Shader>], cached_on_disk: bool) -> Self {
        let slot = acquire_in_flight_slot(in_flight_key_tag(key));
        if cached_on_disk {
            // Already-verified cached blob: skip NTFS create/delete syscalls.
            return Self { slot, disk: None };
        }
        let Some(dir) = in_flight_dir() else {
            return Self { slot, disk: None };
        };
        let path = dir.join(key);
        if std::fs::write(&path, marker_text(&warm_fingerprint(), shaders)).is_err() {
            return Self { slot, disk: None };
        }
        Self { slot, disk: Some(path) }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            IN_FLIGHT_RING[slot].store(0, Ordering::Release);
        }
        if let Some(path) = &self.disk {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Scans `<blobs_dir>/in-flight/` for markers left behind by a prior uncatchable
/// driver crash. Surviving markers whose fingerprint matches `fingerprint` are
/// promoted into `BAD_KEYS` (and recorded in `warm-bad.txt`); all markers are cleaned.
fn recover_in_flight_markers(dir: &std::path::Path, fingerprint: &str) -> Vec<String> {
    let in_flight = dir.join("in-flight");
    let Ok(entries) = std::fs::read_dir(&in_flight) else {
        return Vec::new();
    };
    let mut promoted = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let key = entry.file_name().to_string_lossy().into_owned();
        if let Ok(text) = std::fs::read_to_string(&path)
            && text.lines().next().and_then(|l| l.strip_prefix("fingerprint ")) == Some(fingerprint)
            && !key.is_empty()
        {
            tracing::warn!(
                pipeline = %key,
                fingerprint,
                threshold = IN_FLIGHT_QUARANTINE_STRIKES,
                "pipeline: recovered surviving in-flight crash marker; recording strike (quarantines at threshold)"
            );
            promoted.push(key);
        }
        let _ = std::fs::remove_file(&path);
    }
    promoted
}

fn bad_keys<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if warm_bad_disabled() {
            return Default::default();
        }
        let fp = warm_fingerprint();
        let retry = warm_bad_retry();
        let mut bad = super::blobs::dir()
            .and_then(|d| std::fs::read_to_string(d.join(WARM_BAD_FILE)).ok())
            .map(|listed| parse_bad_list(&listed, &fp, retry))
            .unwrap_or_default();
        if let Some(dir) = super::blobs::dir() {
            let recovered = recover_in_flight_markers(&dir, &fp);
            if !recovered.is_empty() {
                use std::io::Write;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join(WARM_BAD_FILE))
                {
                    for key in &recovered {
                        let _ = writeln!(file, "{}", format_bad_entry(key, &fp, "in-flight-crash"));
                    }
                }
                let mut quarantined = 0usize;
                for key in recovered {
                    let strikes = bad.in_flight_strikes.entry(key.clone()).or_insert(0);
                    *strikes = strikes.saturating_add(1);
                    if *strikes >= IN_FLIGHT_QUARANTINE_STRIKES {
                        bad.keys.insert(key);
                        quarantined += 1;
                    }
                }
                tracing::info!(
                    quarantined,
                    threshold = IN_FLIGHT_QUARANTINE_STRIKES,
                    "pipeline: evaluated surviving in-flight markers (1st strike logged only; 2nd strike quarantined)"
                );
            }
        }
        bad.keys
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

const MAX_SLOTS: usize = 128;
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ACCESS: [AtomicUsize; MAX_SLOTS] = [const { AtomicUsize::new(0) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
static GUARD_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_JOBS: Mutex<Vec<Option<Arc<Pending>>>> = Mutex::new(Vec::new());

/// Where `amdxc64.dll` and `igc-default64.dll` are mapped, `[base, end)`: set
/// once by [`guard_start`] before the VEH handler is registered, read
/// lock-free in [`compiler_crashed`].
static AMDXC_BASE: AtomicU64 = AtomicU64::new(0);
static AMDXC_END: AtomicU64 = AtomicU64::new(0);
static IGC_BASE: AtomicU64 = AtomicU64::new(0);
static IGC_END: AtomicU64 = AtomicU64::new(0);
/// Intel `igc-default64.dll` access violations observed without parking the
/// worker (the driver catches its own fault and removes the device shortly after;
/// `47-clancy-larp 83c0cd8`).
static IGC_FAULTED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];

/// Windows `ExceptionInformation[0]` access type for a read access violation.
const ACCESS_VIOLATION_READ: usize = 0;
/// Windows `ExceptionInformation[0]` access type for a write access violation.
const ACCESS_VIOLATION_WRITE: usize = 1;
/// Windows `ExceptionInformation[0]` access type for an execute (DEP) access violation.
const ACCESS_VIOLATION_EXECUTE: usize = 8;
/// Exclusive upper bound of the near-null low pages guarded on AMD compiler
/// read or write faults.
const GUARD_LOW_PAGE_LIMIT: usize = 0x1_0000;
/// Documented RDNA2 `amdxc64.dll` indexed-null-write fault address.
const GUARD_RDNA2_INDEXED_NULL_WRITE_ADDR: usize = 0x2000_000c;

fn fault_access_kind(access: usize) -> &'static str {
    match access {
        ACCESS_VIOLATION_READ => "read",
        ACCESS_VIOLATION_WRITE => "write",
        ACCESS_VIOLATION_EXECUTE => "execute",
        _ => "unknown",
    }
}

/// The range `dll` is mapped at, pinned permanently via `GET_MODULE_HANDLE_EX_FLAG_PIN`
/// so the lock-free VEH ranges stay valid for the process lifetime (`B-11`).
fn module_range(dll: &str) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_PIN, GetModuleHandleExW, GetModuleHandleW,
    };
    use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let name: Vec<u16> = dll.encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated module name; pinning keeps the module resident so
    // the lock-free VEH never dereferences stale ranges.
    unsafe {
        let mut module = std::ptr::null_mut();
        if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, name.as_ptr(), &mut module) == 0
            || module.is_null()
        {
            module = GetModuleHandleW(name.as_ptr());
        }
        if module.is_null() {
            return None;
        }
        let mut info: MODULEINFO = std::mem::zeroed();
        if K32GetModuleInformation(
            GetCurrentProcess(),
            module,
            &mut info,
            std::mem::size_of::<MODULEINFO>() as u32,
        ) == 0
        {
            return None;
        }
        let base = info.lpBaseOfDll as u64;
        Some((base, base.saturating_add(u64::from(info.SizeOfImage))))
    }
}

/// Formats `rip` as `<module>+<offset>` when it falls inside a pinned compiler
/// range (`B-11`), keeping formatting strictly off the lock-free VEH path.
fn fault_site_label(rip: u64, amdxc: (u64, u64), igc: (u64, u64)) -> String {
    if amdxc.0 < amdxc.1 && (amdxc.0..amdxc.1).contains(&rip) {
        format!("amdxc64.dll+{:#x}", rip - amdxc.0)
    } else if igc.0 < igc.1 && (igc.0..igc.1).contains(&rip) {
        format!("igc-default64.dll+{:#x}", rip - igc.0)
    } else {
        format!("{rip:#x}")
    }
}

/// The range `amdxc64.dll` is mapped at, if it is loaded.
fn amdxc_range() -> Option<(u64, u64)> {
    module_range("amdxc64.dll")
}

/// The range Intel's `igc-default64.dll` compiler is mapped at, if it is loaded.
fn igc_range() -> Option<(u64, u64)> {
    module_range("igc-default64.dll")
}

/// Intel `igc-default64.dll` fault matcher (observe-only: caller MUST return
/// `EXCEPTION_CONTINUE_SEARCH` so Intel's own SEH runs and never strands locks).
fn is_igc_fault(
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    rip: u64,
    igc: (u64, u64),
    slot: usize,
) -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
        && record.NumberParameters >= 2
        && igc.0 < igc.1
        && (igc.0..igc.1).contains(&rip)
        && slot < MAX_SLOTS
}

/// Parking a worker can strand driver locks (`02-larpcity 60f796cda`, `#213`,
/// `ExzoTikStyle`, GPL-3.0-or-later; adapted from `funkyraptorzz/funk-larp 7000d312`).
/// Inside `amdxc64.dll` on an active guarded worker slot, handle only:
/// - near-null low-page reads or writes (`addr < 0x10000`, access read `0` or write `1`), or
/// - writes (`access == 1`) at the documented RDNA2 indexed-null-write address (`0x2000_000c`).
///
/// All other faults continue to the next exception handler.
fn is_guarded_fault(
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    rip: u64,
    amdxc: (u64, u64),
    slot: usize,
) -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
        || record.NumberParameters < 2
        || !(amdxc.0..amdxc.1).contains(&rip)
        || slot >= MAX_SLOTS
    {
        return false;
    }
    let access = record.ExceptionInformation[0];
    let addr = record.ExceptionInformation[1];
    let near_null_data_access =
        addr < GUARD_LOW_PAGE_LIMIT && matches!(access, ACCESS_VIOLATION_READ | ACCESS_VIOLATION_WRITE);
    let rdna2_indexed_null_write =
        access == ACCESS_VIOLATION_WRITE && addr == GUARD_RDNA2_INDEXED_NULL_WRITE_ADDR;
    near_null_data_access || rdna2_indexed_null_write
}

thread_local! {
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some(p.clone());
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // Guard AMD's `amdxc64.dll` (park near-null faults) and observe Intel's
        // `igc-default64.dll` (record into `warm-bad.txt`, always continue search
        // so driver locks are never stranded; `47-clancy-larp 83c0cd8`).
        let amdxc = amdxc_range();
        let igc = igc_range();
        if amdxc.is_none() && igc.is_none() {
            tracing::info!(
                "the driver's compiler guard is not installed: neither amdxc64.dll nor igc-default64.dll is loaded"
            );
            return;
        }
        if let Some((base, end)) = amdxc {
            AMDXC_BASE.store(base, Ordering::Relaxed);
            AMDXC_END.store(end, Ordering::Release);
        }
        if let Some((base, end)) = igc {
            IGC_BASE.store(base, Ordering::Relaxed);
            IGC_END.store(end, Ordering::Release);
        }
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("larp-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        GUARD_ACTIVE.store(true, Ordering::Release);
        tracing::info!("the driver's compiler crashing on a worker is caught (LARP_COMPILER_GUARD=0: not)");
    });
}

unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_CONTINUE_SEARCH;
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    // SAFETY: Windows passes a live exception record and context to the handler.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        #[cfg(target_arch = "x86_64")]
        let rip = (*(*info).ContextRecord).Rip;
        #[cfg(not(target_arch = "x86_64"))]
        let rip = 0;
        let end = AMDXC_END.load(Ordering::Acquire);
        let amdxc = (AMDXC_BASE.load(Ordering::Relaxed), end);
        let igc_end = IGC_END.load(Ordering::Acquire);
        let igc = (IGC_BASE.load(Ordering::Relaxed), igc_end);
        let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
        if is_guarded_fault(record, rip, amdxc, slot) {
            let _ = COMPILING.try_with(|c| c.set(false));
            FAULT_ACCESS[slot].store(record.ExceptionInformation[0], Ordering::Relaxed);
            FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
            FAULT_RIP[slot].store(rip, Ordering::Relaxed);
            CRASHED[slot].store(true, Ordering::Release);
            let event = CRASH_EVENT.load(Ordering::Acquire);
            if event != 0 {
                SetEvent(event as windows_sys::Win32::Foundation::HANDLE);
            }
            loop {
                Sleep(u32::MAX - 1);
            }
        }
        if is_igc_fault(record, rip, igc, slot) {
            FAULT_ACCESS[slot].store(record.ExceptionInformation[0], Ordering::Relaxed);
            FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
            FAULT_RIP[slot].store(rip, Ordering::Relaxed);
            IGC_FAULTED[slot].store(true, Ordering::Release);
            let event = CRASH_EVENT.load(Ordering::Acquire);
            if event != 0 {
                SetEvent(event as windows_sys::Win32::Foundation::HANDLE);
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }
}

pub(super) const STUCK_AFTER_CRASH: Duration = Duration::from_secs(120);

/// Maximum compiler-fault worker replacements before aborting (`W16A-1 #3`).
const MAX_GUARD_REPLACEMENTS: u64 = 24;
/// Pause speculative background dequeuing after this many compiler faults (`W16A-1 #3`).
const GUARD_PAUSE_AT: u64 = 3;

#[allow(dead_code)]
pub(super) fn compiler_crashed_this_run() -> bool {
    GUARD_CAUGHT.load(Ordering::Relaxed) != 0
}

fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    let created = || super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed);
    let mut since: Option<(Instant, u64)> = None;
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        let wait = if since.is_some() { 5_000 } else { INFINITE };
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, wait) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
                since = Some((Instant::now(), created()));
            }
            if IGC_FAULTED[slot].swap(false, Ordering::AcqRel) {
                record_igc_fault(slot);
            }
        }
        if let Some((at, then)) = since {
            if created() != then || making_now() == 0 {
                since = None;
            } else if at.elapsed() >= STUCK_AFTER_CRASH {
                crate::host::fail(format_args!(
                    "pipelines: none created in {} s since the driver's compiler crashed, with {} in the making: \
                     the driver is stuck where the crash left it. The pipeline it crashed on is in warm-bad.txt, \
                     and the next run passes over it (LARP_COMPILER_GUARD=0: not caught)",
                    STUCK_AFTER_CRASH.as_secs(),
                    making_now()
                ));
            }
        }
    }
}

/// Records an observed `igc-default64.dll` access violation in `warm-bad.txt`
/// without parking the worker or touching `BUSY`/`WORKERS` (the thread unwinds
/// normally through Intel's own SEH handler).
fn record_igc_fault(slot: usize) {
    let job = {
        let jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get(slot).and_then(Option::as_ref).cloned()
    };
    let Some(p) = job else {
        return;
    };
    let access = FAULT_ACCESS[slot].load(Ordering::Relaxed);
    let rip = FAULT_RIP[slot].load(Ordering::Relaxed);
    let amdxc = (AMDXC_BASE.load(Ordering::Relaxed), AMDXC_END.load(Ordering::Acquire));
    let igc = (IGC_BASE.load(Ordering::Relaxed), IGC_END.load(Ordering::Acquire));
    let site = fault_site_label(rip, amdxc, igc);
    tracing::error!(
        key = p.key(),
        shaders = ?p.shaders,
        access = format_args!("{} ({access})", fault_access_kind(access)),
        site = %site,
        rip = format_args!("{rip:#x}"),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "igc-default64.dll faulted making a pipeline: recorded in warm-bad.txt without parking worker (LARP_COMPILER_GUARD=0: not observed)"
    );
    let known = bad_keys(|keys| !keys.insert(p.key().to_owned()));
    if !known
        && let Some(dir) = super::blobs::dir()
    {
        use std::io::Write;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(WARM_BAD_FILE));
        if let Ok(mut f) = file {
            let fingerprint = warm_fingerprint();
            let reason = format!("igc-default64 faulted in a run: {:?}", p.shaders);
            let _ = writeln!(f, "{}", format_bad_entry(&p.key, &fingerprint, &reason));
        }
    }
}

fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some(p) = job else {
        return;
    };
    let parked = GUARD_CAUGHT.fetch_add(1, Ordering::Relaxed) + 1;
    let access = FAULT_ACCESS[slot].load(Ordering::Relaxed);
    let rip = FAULT_RIP[slot].load(Ordering::Relaxed);
    let amdxc = (AMDXC_BASE.load(Ordering::Relaxed), AMDXC_END.load(Ordering::Acquire));
    let igc = (IGC_BASE.load(Ordering::Relaxed), IGC_END.load(Ordering::Acquire));
    let site = fault_site_label(rip, amdxc, igc);
    tracing::error!(
        key = p.key(),
        shaders = ?p.shaders,
        access = format_args!("{} ({access})", fault_access_kind(access)),
        site = %site,
        rip = format_args!("{rip:#x}"),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced (LARP_COMPILER_GUARD=0: not caught)"
    );
    let known = bad_keys(|keys| !keys.insert(p.key().to_owned()));
    if !known
        && let Some(dir) = super::blobs::dir()
    {
        use std::io::Write;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(WARM_BAD_FILE));
        if let Ok(mut f) = file {
            let fingerprint = warm_fingerprint();
            let reason = format!("ended the compiler in a run: {:?}", p.shaders);
            let _ = writeln!(f, "{}", format_bad_entry(&p.key, &fingerprint, &reason));
        }
    }
    // The parked thread never leaves `drivercomp::admit` or drops `_runaway` on its own.
    super::drivercomp::abandon(p.demand());
    super::host::runaway::abandon(p.key());
    let _ = p.made.set(None);
    p.completion.notify();
    BUSY.fetch_sub(1, Ordering::Relaxed);
    WORKERS.fetch_sub(1, Ordering::Relaxed);
    finished(&p);
    // The exception handler cannot unwind the driver's stack. Pause background
    // dequeuing after GUARD_PAUSE_AT faults and stop replacing after MAX_GUARD_REPLACEMENTS.
    if parked == GUARD_PAUSE_AT {
        tracing::warn!(parked, "pipeline compiler guard paused background compiles after repeated driver faults");
    }
    if parked >= MAX_GUARD_REPLACEMENTS {
        crate::host::fail(format_args!(
            "pipeline compiler guard parked {parked} workers; shader quarantines were saved, restart the game"
        ));
    }
    let in_play = IN_PLAY_WORKERS.load(Ordering::Relaxed).max(2);
    let total = (WORKERS.load(Ordering::Relaxed) as usize + 1).max(in_play);
    if !spawn_worker(0, in_play, total, 0) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

static PRELOAD_EXIT: OnceLock<fn()> = OnceLock::new();

/// Registers the runner's orderly shutdown before starting preload workers
/// (`02-larpcity` Safe Mode crash marker cleanup).
pub fn on_preload_exit(hook: fn()) {
    let _ = PRELOAD_EXIT.set(hook);
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 10): how long
/// it waits for the blob writer before leaving.
pub fn preload_done(made: u64) -> ! {
    super::blobs::save_created();
    // The blobs are written by their own thread: give it time to drain.
    std::thread::sleep(Duration::from_secs(
        std::env::var("LARP_PRELOAD_FLUSH_S").ok().and_then(|s| s.parse().ok()).unwrap_or(10),
    ));
    tracing::info!(made, "pipelines: preload done, leaving");
    if let Some(hook) = PRELOAD_EXIT.get() {
        hook();
    }
    std::process::exit(0);
}

/// Minimum duration for logging an in-world cached blob load at `info!`.
const LATE_COMPILE_BLOB_LOG_MIN: Duration = Duration::from_millis(5);

#[inline]
fn should_log_late_compile(in_world: bool, elapsed: Duration, from_blob: bool) -> bool {
    in_world && (!from_blob || elapsed >= LATE_COMPILE_BLOB_LOG_MIN)
}

#[inline]
fn late_compile_source(cached_on_disk: bool, from_blob: bool) -> &'static str {
    if from_blob {
        "blob_hit"
    } else if cached_on_disk {
        "blob_refused_driver_compile"
    } else {
        "blob_miss_driver_compile"
    }
}

fn late_compile_stage(shaders: &[Arc<Shader>]) -> String {
    match shaders {
        [s] if s.stage == "compute" => "compute".to_owned(),
        [s] if s.stage == "vertex" => "vertex".to_owned(),
        [s] if s.stage == "pixel" => "pixel".to_owned(),
        [s] if s.stage == "mesh" => "mesh".to_owned(),
        [a, b] if a.stage == "vertex" && b.stage == "pixel" => "vs+ps".to_owned(),
        [a, b] if a.stage == "mesh" && b.stage == "pixel" => "ms+ps".to_owned(),
        _ => {
            let mut out = String::new();
            for (i, s) in shaders.iter().enumerate() {
                if i != 0 {
                    out.push('+');
                }
                out.push_str(match s.stage {
                    "vertex" => "vs",
                    "pixel" => "ps",
                    "compute" => "cs",
                    "mesh" => "ms",
                    other => other,
                });
            }
            out
        }
    }
}

fn late_compile_hashes(shaders: &[Arc<Shader>]) -> String {
    let mut out = String::new();
    for (i, s) in shaders.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&s.hash);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decorates_matches_bake_and_blend_names_only() {
        for n in 0..4u8 {
            let bake = format!("DXBC..\0PS_BakeDecorations_{n:04b}_583f45fe\0..").into_bytes();
            let blend = format!("DXBC..\0PS_DecorationBlend_{n:04b}_ff00f5de\0..").into_bytes();
            assert!(decorates(&bake));
            assert!(decorates(&blend));
        }
        for name in ["PS_DeferredTextured_c5fd36bb", "PS_Decal_Dynamic_Forward_0123abcd", "PS_Bake"] {
            let bytes = format!("DXBC..\0{name}\0..").into_bytes();
            assert!(!decorates(&bytes), "{name}");
        }
    }

    #[test]
    fn progress_stage_keys_are_distinct_across_phases() {
        let keys = [
            progress_title_key(ProgressStage::Startup, false),
            progress_title_key(ProgressStage::Startup, true),
            progress_title_key(ProgressStage::RenderPhases, false),
            progress_title_key(ProgressStage::RenderPhases, true),
            progress_title_key(ProgressStage::Background, false),
            progress_title_key(ProgressStage::Background, true),
        ];
        let unique: HashSet<&str> = keys.into_iter().collect();
        assert_eq!(unique.len(), 6);
        let panel = progress_panel(
            ProgressStage::RenderPhases,
            12345,
            22867,
            false,
            false,
            0,
            0,
            0,
            None,
            None,
        );
        assert!(panel.columns >= 46);
    }

    #[test]
    fn progress_panel_shows_shader_count_and_in_use_stutter_notice() {
        larp_core::i18n::set_language(Some("en"));
        let normal = progress_panel(
            ProgressStage::Background,
            1234,
            80500,
            false,
            false,
            0,
            0,
            0,
            None,
            None,
        );
        assert_eq!(normal.rows.len(), 2);
        assert_eq!(normal.rows[0].spans[0].text, "Compiling background pipelines");
        assert_eq!(normal.rows[0].spans[1].text, "1234 of 80500 shaders");
        assert!(matches!(
            &normal.rows[1].band,
            crate::overlay::Band::Meter { parts, .. } if parts.len() == 1 && parts[0].1 == crate::overlay::accent_rgb()
        ));

        let stuttering = progress_panel(
            ProgressStage::Background,
            1234,
            80500,
            false,
            true,
            0,
            0,
            0,
            None,
            None,
        );
        assert_eq!(stuttering.rows.len(), 3);
        assert_eq!(stuttering.rows[0].spans[0].text, "Compiling background pipelines");
        assert_eq!(stuttering.rows[0].spans[1].text, "1234 of 80500 shaders");
        assert_eq!(
            stuttering.rows[1].spans[0].text,
            "Stuttering from compiling in use pipelines"
        );
        assert!(matches!(
            &stuttering.rows[2].band,
            crate::overlay::Band::Meter { parts, .. } if parts.len() == 1 && parts[0].1 == crate::overlay::warn_rgb()
        ));
        // Width remains stable in English so toggling the stutter notice does not jitter horizontally.
        assert_eq!(normal.columns, stuttering.columns);

        // Live elapsed timer appends `(pct%)` and `Elapsed MM:SS`.
        let timed = progress_panel(
            ProgressStage::Startup,
            500,
            1000,
            false,
            false,
            200,
            50,
            250,
            Some(75),
            Some("under a minute left"),
        );
        assert!(timed.rows[0].spans[1].text.contains("(50%)"));
        assert!(timed.rows[1].spans[0].text.contains("Elapsed 01:15"));

        // Every bundled locale fits inside panel.columns without clipping.
        let stages = [
            ProgressStage::Startup,
            ProgressStage::RenderPhases,
            ProgressStage::Background,
        ];
        for (tag, _) in larp_core::i18n::languages() {
            larp_core::i18n::set_language(Some(tag));
            for stage in stages {
                for loading in [false, true] {
                    let p = progress_panel(stage, 123456, 123456, loading, true, 0, 0, 0, None, None);
                    let row1_end = p.rows[0].spans[1].column
                        + larp_core::i18n::display_width(&p.rows[0].spans[1].text) as u16;
                    let title_end = larp_core::i18n::display_width(&p.rows[0].spans[0].text) as u16;
                    let warn_end = larp_core::i18n::display_width(&p.rows[1].spans[0].text) as u16;
                    assert!(
                        title_end + 2 <= p.rows[0].spans[1].column,
                        "locale {tag} {stage:?} title overlaps count: title_end={title_end}, count_col={}",
                        p.rows[0].spans[1].column
                    );
                    assert!(
                        row1_end <= p.columns && warn_end <= p.columns,
                        "locale {tag} {stage:?} clips: cols={}, row1_end={row1_end}, warn_end={warn_end}",
                        p.columns
                    );
                }
            }
        }
        larp_core::i18n::set_language(Some("en"));
    }

    #[test]
    fn stutter_banner_hold_and_active_wait_logic() {
        assert!(!stutter_banner_active(10_000_000, 0, 0, 0));
        // Active immediately and throughout the 3.0s hold window after a stutter.
        assert!(stutter_banner_active(1_000_000, 1_000_000, 0, 0));
        assert!(stutter_banner_active(3_999_999, 1_000_000, 0, 0));
        assert!(!stutter_banner_active(4_000_000, 1_000_000, 0, 0));
        // Active mid-flight once a live draw wait crosses the 8ms stutter threshold.
        assert!(!stutter_banner_active(1_007_999, 0, 1, 1_000_000));
        assert!(stutter_banner_active(1_008_000, 0, 1, 1_000_000));
        assert!(!stutter_banner_active(1_050_000, 0, 0, 1_000_000));
    }

    #[test]
    fn slow_frame_ignores_non_blocking_async_loads_and_labels_cached_batches() {
        // No active blocking waiters and no recent blocking wait -> never blame a slow frame.
        assert!(!blocking_frame_stutter(55_000, 10_000_000, 0, 0, 0));
        assert!(!blocking_frame_stutter(55_000, 10_200_000, 0, 0, 10_000_000));
        // Active waiter, on-thread compile, or recent blocking wait within frame window -> attribute.
        assert!(blocking_frame_stutter(55_000, 10_000_000, 1, 0, 0));
        assert!(blocking_frame_stutter(55_000, 10_000_000, 0, 1, 0));
        assert!(blocking_frame_stutter(55_000, 10_050_000, 0, 0, 10_000_000));

        // Cached-blob micro-batch shows "Loading" immediately before first blob completes.
        assert!(is_loading_cache(0, 0, 4, 4, false));
        assert!(is_loading_cache(0, 0, 0, 4, true));
        assert!(!is_loading_cache(0, 0, 1, 4, false));
        assert!(!is_loading_cache(0, 0, 0, 4, false));
        // Once completions arrive, <= 5% (1 in 20) fresh compiles qualifies as loading cache.
        assert!(is_loading_cache(19, 1, 0, 20, false));
        assert!(!is_loading_cache(18, 2, 0, 20, true));
        assert!(!is_loading_cache(3, 1, 0, 4, true));
        assert!(!is_loading_cache(1, 3, 4, 4, true));
    }

    #[test]
    fn accumulate_frame_wait_tracks_per_frame_totals() {
        let slot = AtomicU64::new(0);
        assert_eq!(accumulate_frame_wait_us(&slot, 42, 3_000), 3_000);
        assert_eq!(accumulate_frame_wait_us(&slot, 42, 6_000), 9_000);
        // New frame resets the accumulated total cleanly.
        assert_eq!(accumulate_frame_wait_us(&slot, 43, 2_500), 2_500);
        // Saturates cleanly at u32::MAX without overflowing into the frame tag bits.
        assert_eq!(
            accumulate_frame_wait_us(&slot, 43, u64::from(u32::MAX)),
            u64::from(u32::MAX)
        );
        assert_eq!(accumulate_frame_wait_us(&slot, 44, 1_000), 1_000);
    }

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        assert_eq!(parse_wait_budget(None), None);
        assert_eq!(parse_wait_budget(Some("")), None);
        assert_eq!(parse_wait_budget(Some("0")), None);
        assert_eq!(parse_wait_budget(Some(" 0 ")), None);
        assert_eq!(parse_wait_budget(Some("-5")), None);
        assert_eq!(parse_wait_budget(Some("invalid")), None);
        assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
    }

    #[test]
    fn warm_bad_list_expires_with_fingerprint_and_skips_comments() {
        let k_stale = "a".repeat(32);
        let k_warm = "b".repeat(32);
        let k_no_reason = "c".repeat(32);
        let k_tab = "d".repeat(32);
        let k_fp_first = "e".repeat(32);
        let k_legacy = "f".repeat(32);
        let k_bare = "1".repeat(32);
        let k_bad_tag = "2".repeat(32);

        let warm_line = format_bad_entry(&k_warm, "8899aabbccddeeff", "hung for 180 s");
        assert_eq!(warm_line.split(' ').next(), Some(k_warm.as_str()));
        let stale_line = format_bad_entry(&k_stale, "0011223344556677", "exit code: 0xc0000005");
        let no_reason_line = format_bad_entry(&k_no_reason, "8899aabbccddeeff", "");
        assert_eq!(no_reason_line, format!("{k_no_reason} fp=8899aabbccddeeff"));

        let text = format!(
            "\n   \n# comment\n   # indented comment\n\
             {stale_line}\n\
             {warm_line}\n\
             {no_reason_line}\n\
             \t{k_tab}\tfp=8899aabbccddeeff\tended the compiler\n\
             8899aabbccddeeff {k_fp_first} legacy fp-first\n\
             {k_legacy} legacy crash\n\
             {k_bare}\n\
             manual-skip-key reason\n\
             {k_bad_tag} fp=nothex reason\n"
        );

        assert_eq!(
            parse_bad_keys(&text, "8899aabbccddeeff"),
            HashSet::from([
                k_warm,
                k_no_reason,
                k_tab,
                k_fp_first,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "0011223344556677"),
            HashSet::from([k_stale, k_legacy, k_bare, "manual-skip-key".to_owned(), k_bad_tag])
        );
    }

    #[test]
    fn warm_bad_retry_expires_only_removal_entries_once_per_fingerprint() {
        let fp = "8899aabbccddeeff";
        let k_rem = "1".repeat(32);
        let k_rem_twice = "2".repeat(32);
        let k_crash = "3".repeat(32);
        let k_manual = "4".repeat(32);
        let text = format!(
            "{k_rem} fp={fp} removed-while-making\n\
             {k_rem_twice} fp={fp} removed-while-making\n\
             {k_crash} fp={fp} igc-default64 faulted in a run\n\
             {k_manual}\n\
             # retry {k_rem} fp={fp}\n\
             # retry {k_rem_twice} fp={fp}\n\
             # retry {k_crash} fp={fp}\n\
             # retry {k_manual} fp={fp}\n\
             {k_rem_twice} fp={fp} device was removed in two runs\n\
             # retry {k_rem_twice} fp={fp}\n"
        );
        let retried = parse_bad_list(&text, fp, true);
        assert!(!retried.keys.contains(&k_rem));
        assert!(retried.by_removal.contains(&k_rem_twice));
        assert!(retried.keys.contains(&k_crash));
        assert!(retried.keys.contains(&k_manual));
        let disabled = parse_bad_list(&text, fp, false);
        assert!(disabled.keys.contains(&k_rem));
        assert!(disabled.by_removal.contains(&k_rem));
    }

    #[test]
    fn in_flight_crash_requires_two_strikes_before_quarantining() {
        let fp = "ef41e680ce2fec40";
        let k_once = "a".repeat(32);
        let k_twice = "b".repeat(32);
        let k_compiler = "c".repeat(32);
        let text = format!(
            "{k_once} fp={fp} in-flight-crash\n\
             {k_twice} fp={fp} in-flight-crash\n\
             {k_twice} fp={fp} in-flight-crash\n\
             {k_compiler} fp={fp} amdxc64 faulted in a run\n"
        );
        let parsed = parse_bad_list(&text, fp, true);
        assert!(!parsed.keys.contains(&k_once), "1st in-flight strike must not quarantine innocent pipelines");
        assert_eq!(parsed.in_flight_strikes.get(&k_once).copied(), Some(1));
        assert!(parsed.keys.contains(&k_twice), "2nd in-flight strike must quarantine genuine crasher");
        assert_eq!(parsed.in_flight_strikes.get(&k_twice).copied(), Some(2));
        assert!(parsed.keys.contains(&k_compiler), "confirmed compiler fault still quarantines on strike 1");
    }

    #[test]
    fn page_file_entries_name_their_drive_and_maximum() {
        let files = parse_page_files([
            "c:\\pagefile.sys 32768 49152",
            "?:\\pagefile.sys",
            "d:\\pagefile.sys 0 0",
            "e:\\pagefile.sys 4096",
        ]);
        assert_eq!(
            files,
            [
                PageFile { drive: Some('C'), max_mib: Some(49152) },
                PageFile { drive: None, max_mib: None },
                PageFile { drive: Some('D'), max_mib: None },
                PageFile { drive: Some('E'), max_mib: Some(4096) },
            ]
        );
    }

    #[test]
    fn growth_is_up_to_the_maximum_within_the_free_space() {
        const GIB: u64 = 1 << 30;
        let files = [PageFile { drive: Some('C'), max_mib: Some(48 * 1024) }];
        let total = 48 * GIB;
        assert_eq!(page_file_growth_for(&files, 32 * GIB, total, |_| (500 * GIB, 2000 * GIB)), 32 * GIB);
        assert_eq!(page_file_growth_for(&files, 32 * GIB, total, |_| (11 * GIB, 2000 * GIB)), 10 * GIB);
        let managed = [PageFile { drive: Some('C'), max_mib: None }];
        assert_eq!(page_file_growth_for(&managed, 32 * GIB, total, |_| (500 * GIB, 2000 * GIB)), 80 * GIB);
        assert_eq!(page_file_growth_for(&managed, 32 * GIB, total, |_| (200 * GIB, 256 * GIB)), 16 * GIB);
        let full = [PageFile { drive: Some('C'), max_mib: Some(16 * 1024) }];
        assert_eq!(page_file_growth_for(&full, 32 * GIB, total, |_| (500 * GIB, 2000 * GIB)), 0);
        assert_eq!(page_file_growth_for(&[], 32 * GIB, total, |_| (500 * GIB, 2000 * GIB)), 0);
        let multi = [
            PageFile { drive: Some('C'), max_mib: Some(64 * 1024) },
            PageFile { drive: Some('D'), max_mib: Some(4 * 1024) },
        ];
        assert_eq!(
            page_file_growth_for(&multi, 32 * GIB, total, |d| match d {
                'C' => (GIB, 500 * GIB),
                _ => (500 * GIB, 2000 * GIB),
            }),
            4 * GIB
        );
    }

    #[test]
    fn pressure_release_mode_hysteresis_and_oldest_selection() {
        const GB: u64 = 1 << 30;
        assert_eq!(parse_pressure_mode(None), PressureMode::Pressure);
        assert_eq!(parse_pressure_mode(Some("1")), PressureMode::Pressure);
        assert_eq!(parse_pressure_mode(Some(" 0 ")), PressureMode::Off);
        assert_eq!(parse_pressure_mode(Some("off")), PressureMode::Off);
        assert_eq!(parse_pressure_mode(Some("ALWAYS")), PressureMode::Always);

        // 64 GB host at 25 GB private / 45 of 63 GB commit -> calm; 32 GB host -> private pressure.
        assert_eq!(short_of_memory(false, 25 * GB, 45 * GB, 63 * GB, 63 * GB), None);
        assert_eq!(short_of_memory(false, 25 * GB, 40 * GB, 64 * GB, 32 * GB), Some("private bytes"));
        assert_eq!(short_of_memory(false, 10 * GB, 55 * GB, 64 * GB, 64 * GB), Some("commit"));
        // 5% hysteresis on commit (85% on / 80% off) and private bytes (70% on / 65% off).
        assert_eq!(short_of_memory(false, 0, 82, 100, 0), None);
        assert_eq!(short_of_memory(true, 0, 82, 100, 0), Some("commit"));
        assert_eq!(short_of_memory(true, 0, 79, 100, 0), None);
        assert_eq!(short_of_memory(false, 67, 0, 0, 100), None);
        assert_eq!(short_of_memory(true, 67, 0, 0, 100), Some("private bytes"));
        assert_eq!(short_of_memory(true, 64, 0, 0, 100), None);

        let samples: VecDeque<(f64, u64)> = [(0.0, 100), (100.0, 6100), (200.0, 12100), (305.0, 18400)].into();
        assert_eq!(frame_before(&samples, 250.0, 300.0), None);
        assert_eq!(frame_before(&samples, 300.0, 300.0), Some(100));
        assert_eq!(frame_before(&samples, 450.0, 300.0), Some(6100));
        assert_eq!(frame_before(&samples, 600.0, 300.0), Some(12100));

        assert_eq!(pick_oldest(&[500, 100, u64::MAX, 300, 200], 300, 2), vec![1, 4]);
        // Reverse-LRU `sooner_eviction` (`FN2-P0.9`): unrequested (`turn == 0`) go before
        // requested in reverse build order (`made_seq` desc); requested go oldest-first (`made_seq` asc).
        let cands = [
            (200, 1), // 0: requested, newer
            (0, 10),  // 1: unrequested, earliest built
            (0, 30),  // 2: unrequested, last built (evict first!)
            (100, 5), // 3: requested, oldest used
            (0, 20),  // 4: unrequested, middle built
            (100, 2), // 5: requested, oldest used, earlier built
            (500, 9), // 6: past cutoff
        ];
        assert_eq!(pick_eviction_order(&cands, 300, 7), vec![2, 4, 1, 5, 3, 0]);
        assert_eq!(pick_eviction_order(&cands, 300, 2), vec![2, 4]);
    }

    #[test]
    fn made_atomic_get_set_take_works() {
        let m = Made::new();
        assert!(m.get().is_none());
        assert!(m.set(None).is_ok());
        assert!(matches!(m.get(), Some(None)));
        // Second set fails while occupied.
        assert!(m.set(None).is_err());
        let taken = m.take();
        assert!(taken.is_some());
        assert!(m.get().is_none());
        assert!(m.take().is_none());
        // Can be set again after take (reloaded after pressure release).
        assert!(m.set(None).is_ok());
        assert!(matches!(m.get(), Some(None)));
    }

    #[test]
    fn preload_cache_is_default_on_native_and_disabled_on_wine_or_zero() {
        for value in [None, Some(""), Some("1"), Some("true")] {
            assert!(preload_cache_requested(value, false, false));
        }
        for value in [Some("0"), Some("off"), Some("false"), Some("no")] {
            assert!(!preload_cache_requested(value, false, false));
        }
        // AMD RDNA defaults OFF (DxCache ISA cache), while explicit `=1` still overrides.
        assert!(!preload_cache_requested(None, false, true));
        assert!(!preload_cache_requested(Some(""), false, true));
        assert!(!preload_cache_requested(Some("0"), false, true));
        assert!(preload_cache_requested(Some("1"), false, true));
        assert!(preload_cache_requested(Some("true"), false, true));
        assert!(!preload_cache_requested(None, true, false));
        assert!(!preload_cache_requested(Some("1"), true, false));
        assert!(!preload_cache_requested(Some("1"), true, true));
    }

    #[test]
    fn stale_cache_detector_marks_once_per_tuple_and_ignores_healthy() {
        let base = std::env::temp_dir().join(format!("larp-stale-mark-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let id = (0x11u64, 0x22u64, 0x33u64);
        assert_eq!(stale_cache_record(39, &base, 0xAA, 555, id), (false, false));
        assert_eq!(stale_cache_record(40, &base, 0xAA, 555, id), (true, false));
        // Second call for the exact same (exe, driver, cache_file) is suppressed.
        assert_eq!(stale_cache_record(41, &base, 0xAA, 555, id), (false, true));
        // A different driver or cache file gets its own one-time mark.
        assert_eq!(stale_cache_record(40, &base, 0xAA, 556, id), (true, false));
        assert_eq!(stale_cache_record(40, &base, 0xAA, 555, (0x11, 0x22, 0x34)), (true, false));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn keep_used_cap_scales_by_ram_and_free_ram_floor_has_hysteresis() {
        assert_eq!(default_keep_used_cap(Some(16u64 << 30)), 1_500);
        assert_eq!(default_keep_used_cap(Some(20u64 << 30)), 12_288);
        assert_eq!(default_keep_used_cap(Some(32u64 << 30)), 16_384);

        let floor = 2560u64 << 20;
        assert_eq!(short_of_memory_with_free(false, 0, 0, 100, 100, 3000 << 20, floor), None);
        assert_eq!(short_of_memory_with_free(false, 0, 0, 100, 100, 2000 << 20, floor), Some("free RAM"));
        // Hysteresis keeps pressure active until free RAM rises above floor + 512 MiB (3072 MiB).
        assert_eq!(short_of_memory_with_free(true, 0, 0, 100, 100, 2800 << 20, floor), Some("free RAM"));
        assert_eq!(short_of_memory_with_free(true, 0, 0, 100, 100, 3200 << 20, floor), None);
    }

    #[test]
    fn pso_release_growth_guard_spares_auto_expanding_pagefile_and_protects_fixed_oom() {
        let normal = crate::commit_pressure::NORMAL_FROM;
        // Auto-expanding pagefile with healthy headroom and RAM >= 512 MiB suppresses eviction.
        assert!(commit_headroom_guards_pso_release(true, 2000 << 20, Some(normal)));
        assert!(commit_headroom_guards_pso_release(true, 512 << 20, Some(48 << 30)));
        // Fixed pagefile / shrinking usable headroom still evicts to prevent Win32 1455.
        assert!(!commit_headroom_guards_pso_release(true, 2000 << 20, Some(normal - 1)));
        assert!(!commit_headroom_guards_pso_release(true, 2000 << 20, Some(0)));
        // Unknown headroom fails safe (allows eviction).
        assert!(!commit_headroom_guards_pso_release(true, 2000 << 20, None));
        // Extreme physical-RAM exhaustion (< 512 MiB) still evicts even with pagefile growth.
        assert!(!commit_headroom_guards_pso_release(true, 511 << 20, Some(48 << 30)));
        // Kill-switch =0 disables guard.
        assert!(!commit_headroom_guards_pso_release(false, 2000 << 20, Some(48 << 30)));
    }

    #[test]
    fn stage2_1_prebind_defaults_and_in_flight_ring() {
        assert_eq!(default_prebind_mode_for(None, None), PrebindMode::Off);
        assert_eq!(default_prebind_mode_for(Some(16), None), PrebindMode::Off);
        assert_eq!(default_prebind_mode_for(Some(32), None), PrebindMode::BlockingOnly);
        assert_eq!(default_prebind_mode_for(Some(64), None), PrebindMode::All);

        // Cached-on-disk InFlight acquires an atomic ring slot with zero disk file.
        let guard = InFlight::begin("0123456789abcdef0123456789abcdef", &[], true);
        assert!(guard.disk.is_none());
        let slot = guard.slot.expect("ring slot acquired");
        assert_ne!(IN_FLIGHT_RING[slot].load(Ordering::Acquire), 0);
        drop(guard);
        assert_eq!(IN_FLIGHT_RING[slot].load(Ordering::Acquire), 0);
    }

    #[test]
    fn default_worker_count_honors_pool_threads_and_caps() {
        // Non-AMD uses `cpus::threads(Pool::Pipelines)` capped by RAM (e.g. 8C/16T compact=8 vs LARP_THREADS_AUTO=0 -> 12.min(9)=9).
        assert_eq!(default_worker_count(8, 16, 9, false, Some(0x10DE)), 8);
        assert_eq!(default_worker_count(12, 16, 9, false, Some(0x10DE)), 9);
        assert_eq!(default_worker_count(8, 16, 3, false, Some(0x10DE)), 3);
        // AMD caps stay enforced regardless of `pool_threads`.
        assert_eq!(default_worker_count(18, 24, 9, true, Some(0x1002)), WIN_AMD_RDNA4_BUSY_CAP);
        assert_eq!(default_worker_count(18, 24, 9, false, Some(0x1002)), 6);
        assert_eq!(default_worker_count(18, 24, 3, true, Some(0x1002)), 3);
    }

    #[test]
    fn startup_workers_scale_continuously_with_ram_and_cores() {
        const GIB: u64 = 1024; // in MiB
        // Low-end 8 GB PC: stays compact in-game (5w) to prevent crashes, scales higher offline (12w max, capped by cores).
        assert_eq!(startup_worker_count(8, Some(8 * GIB), 2, false, false, Some(0x10DE), false), 5);
        assert_eq!(startup_worker_count(16, Some(8 * GIB), 2, false, false, Some(0x10DE), false), 5);
        assert_eq!(startup_worker_count(8, Some(8 * GIB), 2, false, false, Some(0x10DE), true), 8);
        assert_eq!(startup_worker_count(16, Some(8 * GIB), 2, false, false, Some(0x10DE), true), 12);
        // 16 GB 24-thread i7-14650HX + RTX 5060 Ti: 24/24 offline, 21/24 in-game (with live AIMD throttling).
        assert_eq!(startup_worker_count(24, Some(16 * GIB), 3, false, false, Some(0x10DE), true), 24);
        assert_eq!(startup_worker_count(24, Some(16 * GIB), 3, false, false, Some(0x10DE), false), 21);
        // 32 GB / 64 GB high-end PCs: 100% of logical cores both offline and in-game.
        assert_eq!(startup_worker_count(16, Some(32 * GIB), 9, false, false, Some(0x10DE), false), 16);
        assert_eq!(startup_worker_count(24, Some(32 * GIB), 9, false, false, Some(0x10DE), false), 24);
        assert_eq!(startup_worker_count(32, Some(64 * GIB), 21, false, false, Some(0x8086), false), 32);
        // Native Windows AMD RDNA 4 and AMD RDNA 2/3 stay safely capped.
        assert_eq!(startup_worker_count(24, Some(32 * GIB), 4, false, true, Some(0x1002), false), 4);
        assert_eq!(startup_worker_count(24, Some(32 * GIB), 6, false, false, Some(0x1002), false), 6);
        // Explicit LARP_PIPELINE_WORKERS override is respected directly.
        assert_eq!(startup_worker_count(24, Some(32 * GIB), 4, true, false, Some(0x10DE), false), 4);
        assert_eq!(startup_worker_count(24, Some(16 * GIB), 24, true, true, Some(0x1002), true), 24);
    }

    #[test]
    fn aimd_dynamic_worker_controller_ramps_smoothly_and_protects_low_ram() {
        const MIB: u64 = 1 << 20;
        // Initial active workers on a RAM-starved PC starts low instead of slamming 24 compilers at once.
        assert_eq!(initial_active_workers(24, Some((4096 * MIB, 3072 * MIB)), false), 2);
        assert_eq!(initial_active_workers(24, Some((16384 * MIB, 12288 * MIB)), false), 24);
        assert_eq!(initial_active_workers(24, Some((12288 * MIB, 10240 * MIB)), true), 24);

        // Healthy headroom: additive ramp-up (+2 per tick) up to max_workers.
        assert_eq!(aimd_next_worker_limit(10, 24, 6000 * MIB, 4000 * MIB, false), 12);
        assert_eq!(aimd_next_worker_limit(24, 24, 6000 * MIB, 4000 * MIB, false), 24);

        // Deadband (between soft 2.25/3.5 GiB and grow 3.0/4.5 GiB): holds steady without oscillation.
        assert_eq!(aimd_next_worker_limit(16, 24, 4000 * MIB, 2600 * MIB, false), 16);

        // Moderate pressure: smooth step-down (-2 per tick).
        assert_eq!(aimd_next_worker_limit(16, 24, 3000 * MIB, 2000 * MIB, false), 14);

        // Critical pressure: immediate multiplicative backoff (halved, min 2).
        assert_eq!(aimd_next_worker_limit(16, 24, 1500 * MIB, 1000 * MIB, false), 8);
        assert_eq!(aimd_next_worker_limit(3, 24, 1000 * MIB, 500 * MIB, false), 2);

        // Offline precompile uses leaner reserves (no game loaded).
        assert_eq!(aimd_next_worker_limit(16, 24, 3600 * MIB, 2400 * MIB, true), 18);
        assert_eq!(aimd_next_worker_limit(16, 24, 1000 * MIB, 600 * MIB, true), 8);
    }

    #[test]
    fn legacy_compact_warm_boost_scales_cached_loads_and_caps_cold_compiles() {
        const GIB_IN_MIB: u64 = 1024;
        const MIB: u64 = 1 << 20;
        let ok_ram = (16_384 * MIB, 12_288 * MIB);

        // GTX 1080 (8C/16T, 32 GB RAM): in_play=3, warm startup spawns 16, cold/disabled stays <= 3.
        assert_eq!(
            startup_worker_count_for(16, Some(32 * GIB_IN_MIB), 3, false, false, Some(0x10DE), false, true, true),
            16
        );
        assert_eq!(
            startup_worker_count_for(16, Some(32 * GIB_IN_MIB), 3, false, false, Some(0x10DE), false, true, false),
            3
        );
        assert_eq!(
            startup_worker_count_for(16, Some(32 * GIB_IN_MIB), 3, false, false, Some(0x10DE), true, true, true),
            3
        );
        // GTX 970M (4C/8T, 24 GB RAM): in_play=3, warm startup spawns 8, cold/disabled stays <= 3.
        assert_eq!(
            startup_worker_count_for(8, Some(24 * GIB_IN_MIB), 3, false, false, Some(0x10DE), false, true, true),
            8
        );
        assert_eq!(
            startup_worker_count_for(8, Some(24 * GIB_IN_MIB), 3, false, false, Some(0x10DE), false, true, false),
            3
        );

        // Initial active workers start capped at LEGACY_COLD_CAP (3) when warm_replay_opt is off,
        // and use full RAM-safe concurrency (16/8) when warm_replay_opt separates uncached compiles.
        assert_eq!(initial_active_workers_for(16, Some(ok_ram), false, true), 3);
        assert_eq!(initial_active_workers_for(8, Some(ok_ram), false, true), 3);
        assert_eq!(initial_active_workers_for(16, Some(ok_ram), false, false), 16);
        assert_eq!(initial_active_workers_for(8, Some(ok_ram), false, false), 8);

        // Legacy kill-switch (warm_replay_opt=false): cold start (loaded_blobs == 0) keeps worker limit at 3.
        assert_eq!(
            dynamic_worker_limit_step(3, 16, ok_ram.0, ok_ram.1, false, true, true, 0, false, false, |aimd, max_w| {
                warm::eval_boost(aimd, max_w, true, false, false, true, false, true, 0, Some(ok_ram), Some(4096 * MIB), Some(7162 * MIB)).target
            }),
            3
        );
        // Warm hydrated startup (loaded_blobs > 0, uncached_made <= 8) boosts straight to 16 (1080) and 8 (970M).
        let warm_1080 = dynamic_worker_limit_step(3, 16, ok_ram.0, ok_ram.1, false, true, true, 1, false, false, |aimd, max_w| {
            let d = warm::eval_boost(aimd, max_w, true, false, false, true, false, true, 8, Some(ok_ram), Some(4096 * MIB), Some(7162 * MIB));
            assert!(d.start && !d.retire);
            d.target
        });
        assert_eq!(warm_1080, 16);
        let warm_970m = dynamic_worker_limit_step(3, 8, ok_ram.0, ok_ram.1, false, true, true, 4, false, false, |aimd, max_w| {
            let d = warm::eval_boost(aimd, max_w, true, true, false, true, false, true, 0, Some(ok_ram), Some(900 * MIB), Some(2564 * MIB));
            assert!(!d.retire);
            d.target
        });
        assert_eq!(warm_970m, 8);
        // Legacy kill-switch cold compile transition (uncached_made > 8) retires boost and drops to 3.
        let retired_1080 = dynamic_worker_limit_step(16, 16, ok_ram.0, ok_ram.1, false, true, true, 4, false, false, |aimd, max_w| {
            let d = warm::eval_boost(aimd, max_w, true, true, false, true, false, true, 9, Some(ok_ram), Some(4096 * MIB), Some(7162 * MIB));
            assert!(d.retire);
            d.target
        });
        assert_eq!(retired_1080, 3);
        // Cycle 5 Lane A2 (warm_replay_opt=true): manifest warm does NOT stall on loaded_blobs == 0
        // and does NOT retire when uncached_made > 8 (blobs.rs enforces <= 3 uncached compiles).
        let replay_1080 = dynamic_worker_limit_step(16, 16, ok_ram.0, ok_ram.1, false, true, true, 0, true, true, |aimd, max_w| {
            let d = warm::eval_boost_with_policy(
                aimd, max_w, true, true, false, true, false, true, 42, Some(ok_ram), Some(4096 * MIB), Some(7162 * MIB), Some(32), true, true,
            );
            assert!(!d.retire);
            d.target
        });
        assert_eq!(replay_1080, 16);
        let replay_970m = dynamic_worker_limit_step(8, 8, 4096 * MIB, 2048 * MIB, false, true, true, 0, true, true, |aimd, max_w| {
            let d = warm::eval_boost_with_policy(
                aimd, max_w, true, false, false, true, false, true, 12, Some((4096 * MIB, 2048 * MIB)), Some(900 * MIB), Some(2564 * MIB), Some(24), true, true,
            );
            assert!(!d.retire);
            d.target
        });
        assert_eq!(replay_970m, 8);
        // Genuinely empty cold cache (loaded_blobs == 0, warming_from_manifest == false) stays <= 3.
        let empty_cold = dynamic_worker_limit_step(16, 16, ok_ram.0, ok_ram.1, false, true, true, 0, true, false, |_, max_w| max_w);
        assert_eq!(empty_cold, 3);
        // Kill-switch LARP_LEGACY_WARM_BOOST=0 never boosts past 3.
        assert_eq!(
            dynamic_worker_limit_step(3, 16, ok_ram.0, ok_ram.1, false, true, false, 100, true, true, |_, max_w| max_w),
            3
        );
    }

    #[test]
    fn mesh_emul_skips_native_ms_6_6_pretranslate_only() {
        assert!(should_skip_pretranslate_stage("mesh", true, true));
        assert!(!should_skip_pretranslate_stage("pixel", true, true));
        assert!(!should_skip_pretranslate_stage("vertex", true, true));
        assert!(!should_skip_pretranslate_stage("compute", true, true));
        assert!(!should_skip_pretranslate_stage("mesh", false, true));
        assert!(!should_skip_pretranslate_stage("mesh", true, false));
    }

    #[test]
    fn w9c7_pso_wait_bounds_in_world() {
        assert!(!on_worker());

        // Bounded in-world waits: startup & cull unbounded, graphics 4s, compute/lasting 10s.
        assert_eq!(worker_wait_limit_for(true, false, false), None);
        assert_eq!(worker_wait_limit_for(false, false, false), Some(Duration::from_secs(4)));
        assert_eq!(worker_wait_limit_for(false, false, true), Some(Duration::from_secs(10)));
        assert_eq!(worker_wait_limit_for(false, true, false), None);
        assert_eq!(worker_wait_limit_for(false, true, true), None);
    }

    #[test]
    fn completion_wait_caps_at_runaway_hold_and_idle_evict_throttles_30s() {
        assert_eq!(DRAW_WAIT_CAP, crate::pipeline::host::runaway::RUNAWAY_HOLD);
        assert!(!draw_wait_timed_out(Duration::from_millis(29_999), DRAW_WAIT_CAP));
        assert!(draw_wait_timed_out(Duration::from_millis(30_000), DRAW_WAIT_CAP));

        let c = Completion::new();
        let started = Instant::now();
        c.wait_with_cap(started, Duration::from_secs(60), Duration::from_millis(30), || false);
        assert!(started.elapsed() >= Duration::from_millis(25));
        assert!(started.elapsed() < Duration::from_millis(250));

        assert!(should_run_idle_evict(0, 1_000, 30_000));
        assert!(!should_run_idle_evict(10_000, 39_999, 30_000));
        assert!(should_run_idle_evict(10_000, 40_000, 30_000));
    }

    #[test]
    fn pso_urgent_fix_preempts_siblings_and_preserves_fifo() {
        // Build non-async (pixel) and async (depth-tested) PSOs.
        let non_async = |tag: &str| Arc::new(Pending::new(vec![test_shader("pixel", tag)], None));
        let sib1 = non_async("sib1");
        let sib2 = non_async("sib2");
        let live1 = non_async("live1");
        let live2 = non_async("live2");

        // Urgent live draws jump ahead of speculative siblings in strict FIFO order.
        let mut queue = Queue::new();
        assert_eq!(queue.push(&sib1, REQUESTED), Some(true));
        assert_eq!(queue.push(&sib2, REQUESTED), Some(true));
        assert_eq!(queue.push_urgent(&live1), (true, true, true));
        assert_eq!(queue.push_urgent(&live2), (true, true, true));
        // Promoting an already-queued speculative sibling moves it behind existing urgent
        // items and ahead of remaining speculative siblings without duplicating entries.
        assert_eq!(queue.push_urgent(&sib2), (true, false, true));
        assert_eq!(queue.requested.len(), 4);
        assert_eq!(queue.push_urgent(&sib2), (false, false, false));

        let order: Vec<_> = std::iter::from_fn(|| queue.pop_with_policy(0, true))
            .map(|(p, req)| {
                assert!(req);
                p
            })
            .collect();
        assert!(Arc::ptr_eq(&order[0], &live1));
        assert!(Arc::ptr_eq(&order[1], &live2));
        assert!(Arc::ptr_eq(&order[2], &sib2));
        assert!(Arc::ptr_eq(&order[3], &sib1));

        // Promoting a bulk `QUEUED` PSO moves it straight to `REQUESTED` + `urgent=true`.
        let bulk = non_async("bulk");
        let sib3 = non_async("sib3");
        let mut q2 = Queue::new();
        assert_eq!(q2.push(&bulk, QUEUED), Some(true));
        assert_eq!(q2.push(&sib3, REQUESTED), Some(true));
        assert_eq!(q2.push_urgent(&bulk), (true, false, true));
        let (first, is_req) = q2.pop_with_policy(0, false).unwrap();
        assert!(is_req && Arc::ptr_eq(&first, &bulk));
    }

    #[test]
    fn cold_dxcache_frame_budget_bounds_bursts_and_recovers_after_warm() {
        // Per-PSO cold wait is 32 ms (legacy 8 ms retained solely for recovery telemetry).
        assert_eq!(
            worker_wait_limit_for_cache_mode(false, false, false, true, false),
            Some(COLD_DXCACHE_GFX_WAIT),
        );
        assert_eq!(COLD_DXCACHE_GFX_WAIT, Duration::from_millis(32));
        assert_eq!(COLD_DXCACHE_GFX_WAIT_LEGACY, Duration::from_millis(8));

        // Per-frame cold budget caps a 400-PSO burst at 64 ms total and refunds unused time.
        let mut spent = (u64::MAX, Duration::ZERO);
        let r1 = reserve_cold_wait(&mut spent, 100, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET);
        assert_eq!(r1, Duration::from_millis(32));
        refund_cold_wait(&mut spent, 100, r1, Duration::from_millis(12));
        assert_eq!(spent, (100, Duration::from_millis(12)));
        let r2 = reserve_cold_wait(&mut spent, 100, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET);
        assert_eq!(r2, Duration::from_millis(32));
        let r3 = reserve_cold_wait(&mut spent, 100, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET);
        assert_eq!(r3, Duration::from_millis(20));
        let r4 = reserve_cold_wait(&mut spent, 100, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET);
        assert_eq!(r4, Duration::ZERO);
        // Older frame must not reset current frame budget; newer frame starts fresh.
        assert_eq!(
            reserve_cold_wait(&mut spent, 99, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET),
            Duration::ZERO,
        );
        assert_eq!(
            reserve_cold_wait(&mut spent, 101, COLD_DXCACHE_GFX_WAIT, COLD_DXCACHE_FRAME_BUDGET),
            Duration::from_millis(32),
        );

        // Cold expiry records `cold_expired_frame` when `cold_gfx_expiry=true`, and leaves it unset
        // when `cold_gfx_expiry=false` (non-cold expiry).
        let p_new = Pending::new(vec![test_shader("pixel", "cold-recover-new")], None);
        assert!(mark_wait_expired_for(&p_new, 13346, true));
        assert_eq!(p_new.cold_expired_frame.load(Ordering::Acquire), 13346);
        assert!(p_new.timed_out.load(Ordering::Acquire));

        let p_legacy = Pending::new(vec![test_shader("pixel", "cold-recover-legacy")], None);
        assert!(mark_wait_expired_for(&p_legacy, 13346, false));
        assert_eq!(p_legacy.cold_expired_frame.load(Ordering::Acquire), NO_DROPPED_FRAME);
        assert!(p_legacy.timed_out.load(Ordering::Acquire));

        // Recovery state machine: same-frame skip, still-cold skip, warmed recover-once.
        assert_eq!(cold_expired_recovery_action(13346, 13346, false), ColdExpiredAction::SkipWait);
        assert_eq!(cold_expired_recovery_action(13346, 13347, true), ColdExpiredAction::SkipWait);
        assert_eq!(cold_expired_recovery_action(13346, 13347, false), ColdExpiredAction::RecoverOnce);
        assert_eq!(
            cold_expired_recovery_action(NO_DROPPED_FRAME, 13347, false),
            ColdExpiredAction::RegularWait,
        );
    }

    #[test]
    fn cold_nvph_in_world_path_bounds_wait_and_marks_timed_out() {
        // Exact `4.1.0 infgpu-r2` path: in-world (`startup=false`), non-cull, non-lasting
        // graphics (`graphics_no_depth`), cold unmapped `.nvph` (`cold_dxcache=true`),
        // genuinely uncached (`cached_blob=false`): must offload to worker and bound wait to 8 ms.
        assert!(!can_claim_for_sync_wait(false, true, false, false, false));
        assert_eq!(
            worker_wait_limit_for_cache(false, false, false, true, false),
            Some(COLD_DXCACHE_GFX_WAIT),
        );

        // Warm cached blob (`ID3D12PipelineLibrary1` / `blobs.pack`) even while `.nvph` is
        // unmapped: safe to claim directly on foreground thread with normal 4 s worker limit.
        assert!(can_claim_for_sync_wait(false, true, true, false, false));
        assert_eq!(
            worker_wait_limit_for_cache(false, false, false, true, true),
            Some(Duration::from_secs(4)),
        );

        // Cold lasting/compute while `.nvph` is unmapped: still offloaded to worker,
        // keeps 10 s limit so once-only work is not dropped prematurely.
        assert!(!can_claim_for_sync_wait(false, true, false, false, false));
        assert_eq!(
            worker_wait_limit_for_cache(false, false, true, true, false),
            Some(Duration::from_secs(10)),
        );

        // Startup & culling chains always claim and wait unboundedly regardless of `.nvph`.
        assert!(can_claim_for_sync_wait(true, true, false, false, false));
        assert_eq!(worker_wait_limit_for_cache(true, false, false, true, false), None);
        assert!(can_claim_for_sync_wait(false, true, false, true, false));
        assert_eq!(worker_wait_limit_for_cache(false, true, false, true, false), None);

        // Once `.nvph` is warm-mapped (or non-NVIDIA / trim disabled -> `cold_dxcache=false`),
        // uncached in-world graphics returns to inline claiming and the 4 s worker limit.
        assert!(can_claim_for_sync_wait(false, false, false, false, false));
        assert_eq!(
            worker_wait_limit_for_cache(false, false, false, false, false),
            Some(Duration::from_secs(4)),
        );

        // A previously expired pipeline (`slow=true`) is never claimed inline again.
        assert!(!can_claim_for_sync_wait(true, false, true, true, true));
        // AMD compiler guard: cold compiles stay on replaceable VEH-guarded worker threads,
        // while warm cached-blob hits remain eligible for fast inline claim.
        assert!(!can_claim_for_sync_wait_guarded(true, true, false));
        assert!(can_claim_for_sync_wait_guarded(true, true, true));
        assert!(can_claim_for_sync_wait_guarded(true, false, false));
        assert!(!can_claim_for_sync_wait_guarded(false, false, true));

        // Expiration sets both `slow` and `timed_out` on non-lasting graphics (preventing
        // a 500 ms follow-up `WAIT_BUDGET` stall in `wait()`), while preserving `timed_out=false`
        // for lasting compute pipelines.
        let gfx = Pending::new(vec![test_shader("pixel", "cold-nvph-gfx")], None);
        assert!(mark_wait_expired(&gfx));
        assert!(!mark_wait_expired(&gfx)); // second caller deduplicated
        assert!(gfx.slow.load(Ordering::Relaxed));
        assert!(gfx.timed_out.load(Ordering::Acquire));

        let comp = Pending::new(vec![test_shader("compute", "cold-nvph-comp")], None);
        assert!(mark_wait_expired(&comp));
        assert!(comp.slow.load(Ordering::Relaxed));
        assert!(!comp.timed_out.load(Ordering::Acquire));
    }

    fn test_shader(stage: &'static str, tag: &str) -> Arc<Shader> {
        let bytes = format!("pso-stall-test:{stage}:{tag}");
        let full = blake3::hash(bytes.as_bytes());
        super::super::shader_hashed_backed(stage, bytes.as_bytes(), full, None)
    }

    fn ranked_queue(names: &[&str], stalls: &[(&str, u16)]) -> (Queue, Vec<Arc<Pending>>) {
        let ps: Vec<_> = names
            .iter()
            .map(|n| {
                let m = format!("m-{n}");
                let p = format!("p-{n}");
                Arc::new(Pending::new(vec![test_shader("mesh", &m), test_shader("pixel", &p)], None))
            })
            .collect();
        let costs: measured::Costs = stalls
            .iter()
            .filter_map(|(n, wait)| {
                let at = names.iter().position(|x| x == n)?;
                Some((ps[at].key_raw(), measured::cost_of(*wait)))
            })
            .collect();
        let mut queue = Queue::new();
        for p in &ps {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        queue.measured.attach_costs(Box::leak(Box::new(costs)), &mut queue.queued);
        (queue, ps)
    }

    #[test]
    fn pso_stall_priority_dequeues_three_to_one_and_preserves_demand_order() {
        let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
        let (mut queue, ps) =
            ranked_queue(&names, &[("c", 300), ("g", 900), ("e", 50), ("h", 300), ("i", 20)]);
        assert_eq!(queue.measured.len(), 5);
        assert_eq!(queue.queued.len(), 5);
        let label = |p: &Arc<Pending>| names[ps.iter().position(|x| Arc::ptr_eq(x, p)).unwrap()];
        let order: Vec<_> = std::iter::from_fn(|| queue.pop(0, true)).map(|(p, _)| label(&p)).collect();
        // 3 ranked (g=900, c=300, h=300 FIFO tie), 1 ordinary (a), remaining 2 ranked (e, i), then ordinary (b, d, f, j).
        assert_eq!(order, ["g", "c", "h", "a", "e", "i", "b", "d", "f", "j"]);
        assert!(ps.iter().all(|p| p.queue_state.load(Ordering::Relaxed) == MAKING));

        // Demand REQUESTED always beats ranked, BASE beats ranked, and promoted/claimed entries are made once.
        let (mut queue, ps) = ranked_queue(&["a", "b", "c", "d"], &[("b", 400), ("c", 200)]);
        assert_eq!(queue.push(&ps[2], REQUESTED), Some(false));
        assert_eq!(queue.push(&ps[3], BASE), Some(false));
        assert_eq!(queue.push(&ps[1], QUEUED), None);
        let order: Vec<_> = std::iter::from_fn(|| queue.pop(0, true))
            .map(|(p, req)| (ps.iter().position(|x| Arc::ptr_eq(x, &p)).unwrap(), req))
            .collect();
        assert_eq!(order, [(2, true), (3, false), (1, false), (0, false)]);

        // A ranked entry claimed by a title thread meanwhile is skipped cleanly.
        let (mut queue, ps) = ranked_queue(&["a", "b"], &[("a", 400), ("b", 200)]);
        ps[0].queue_state.store(MAKING, Ordering::Relaxed);
        let (popped, req) = queue.pop(0, true).unwrap();
        assert!(!req && Arc::ptr_eq(&popped, &ps[1]));
        assert!(queue.pop(0, true).is_none());
    }

    #[test]
    fn pso_stall_priority_leaves_compute_in_ordinary_lane_and_dedups_compiling_shaders() {
        // Compute pipelines stay in the ordinary queued lane even when listed in stall costs.
        let comp = Arc::new(Pending::new(vec![test_shader("compute", "c-stall")], None));
        let gfx = Arc::new(Pending::new(vec![test_shader("mesh", "mg"), test_shader("pixel", "pg")], None));
        let costs: measured::Costs = [
            (comp.key_raw(), measured::cost_of(900)),
            (gfx.key_raw(), measured::cost_of(100)),
        ]
        .into_iter()
        .collect();
        let mut queue = Queue::new();
        queue.push(&comp, QUEUED);
        queue.push(&gfx, QUEUED);
        queue.measured.attach_costs(Box::leak(Box::new(costs)), &mut queue.queued);
        assert_eq!(queue.measured.len(), 1);
        assert_eq!(queue.queued.len(), 1);

        // Ranked lane skips a pipeline whose shader another worker is currently compiling.
        let shared = test_shader("mesh", "shared-m");
        let a = Arc::new(Pending::new(vec![shared.clone(), test_shader("pixel", "pa")], None));
        let b = Arc::new(Pending::new(vec![shared, test_shader("pixel", "pb")], None));
        let other = Arc::new(Pending::new(vec![test_shader("mesh", "other-m"), test_shader("pixel", "pc")], None));
        let costs: measured::Costs = [(&a, 900), (&b, 800), (&other, 100)]
            .into_iter()
            .map(|(p, w)| (p.key_raw(), measured::cost_of(w)))
            .collect();
        let mut queue = Queue::new();
        queue.measured.attach_costs(Box::leak(Box::new(costs)), &mut queue.queued);
        for p in [&a, &b, &other] {
            queue.push(p, QUEUED);
        }
        assert!(Arc::ptr_eq(&queue.pop(0, true).unwrap().0, &a));
        assert!(Arc::ptr_eq(&queue.pop(1, true).unwrap().0, &other));
        queue.done(0);
        assert!(Arc::ptr_eq(&queue.pop(0, true).unwrap().0, &b));
    }

    #[test]
    fn making_on_this_thread_tracks_nested_unwound_and_truncated_names() {
        assert_eq!(making_on_this_thread(), None);
        let outer_key = "0123456789abcdef0123456789abcdef";
        {
            let _outer = CurrentPipelineGuard::enter(outer_key);
            assert_eq!(making_on_this_thread().as_deref(), Some(outer_key));
            assert_eq!(std::thread::spawn(making_on_this_thread).join().unwrap(), None);
            {
                let _inner = CurrentPipelineGuard::enter("inner-pso");
                assert_eq!(making_on_this_thread().as_deref(), Some("inner-pso"));
            }
            assert_eq!(making_on_this_thread().as_deref(), Some(outer_key));
            let _ = std::panic::catch_unwind(|| {
                let _panic_guard = CurrentPipelineGuard::enter("panicking-pso");
                assert_eq!(making_on_this_thread().as_deref(), Some("panicking-pso"));
                panic!("boom");
            });
            assert_eq!(making_on_this_thread().as_deref(), Some(outer_key));
        }
        assert_eq!(making_on_this_thread(), None);

        let long = format!("{}éé", "a".repeat(CURRENT_PIPELINE_CAP - 1));
        {
            let _g = CurrentPipelineGuard::enter(&long);
            let got = making_on_this_thread().unwrap();
            assert_eq!(got.len(), CURRENT_PIPELINE_CAP - 1);
            assert!(got.bytes().all(|b| b == b'a'));
        }
        assert_eq!(making_on_this_thread(), None);
    }

    #[test]
    fn commit_paused_evict_retry_fires_on_edge_and_every_30s() {
        let t0 = Instant::now();
        let mut was = false;
        let mut last = None;
        assert!(!should_evict_while_commit_paused(false, &mut was, &mut last, t0));
        assert!(should_evict_while_commit_paused(true, &mut was, &mut last, t0));
        assert!(!should_evict_while_commit_paused(true, &mut was, &mut last, t0 + Duration::from_secs(29)));
        assert!(should_evict_while_commit_paused(true, &mut was, &mut last, t0 + Duration::from_secs(30)));
        assert!(!should_evict_while_commit_paused(true, &mut was, &mut last, t0 + Duration::from_secs(59)));
        assert!(should_evict_while_commit_paused(true, &mut was, &mut last, t0 + Duration::from_secs(60)));
        assert!(!should_evict_while_commit_paused(false, &mut was, &mut last, t0 + Duration::from_secs(61)));
        // Fresh rising edge fires immediately even within 30 s.
        assert!(should_evict_while_commit_paused(true, &mut was, &mut last, t0 + Duration::from_secs(62)));
    }

    #[test]
    fn default_prebind_mode_caps_all_when_nv_shader_heap_is_small() {
        assert_eq!(default_prebind_mode_for(Some(64), None), PrebindMode::All);
        assert_eq!(default_prebind_mode_for(Some(64), Some(1024)), PrebindMode::All);
        assert_eq!(default_prebind_mode_for(Some(64), Some(513)), PrebindMode::All);
        assert_eq!(default_prebind_mode_for(Some(64), Some(512)), PrebindMode::Off);
        assert_eq!(default_prebind_mode_for(Some(64), Some(256)), PrebindMode::Off);
        assert_eq!(default_prebind_mode_for(Some(32), Some(512)), PrebindMode::Off);
        assert_eq!(default_prebind_mode_for(Some(32), Some(1024)), PrebindMode::BlockingOnly);
        assert_eq!(default_prebind_mode_for(Some(16), Some(512)), PrebindMode::Off);
        set_nv_shader_heap_mb(Some(512));
        assert_eq!(default_prebind_mode(Some(64)), PrebindMode::Off);
        assert_eq!(default_prebind_mode(Some(32)), PrebindMode::Off);
        set_nv_shader_heap_mb(Some(u32::MAX));
        assert_eq!(default_prebind_mode(Some(64)), PrebindMode::All);
        set_nv_shader_heap_mb(None);
        assert_eq!(default_prebind_mode(Some(64)), PrebindMode::All);
    }

    #[test]
    fn small_nv_shader_heap_caps_boot_residency_and_engages_pressure_hysteresis() {
        assert_eq!(default_keep_used_cap_for(Some(32u64 << 30), None), 16_384);
        assert_eq!(default_keep_used_cap_for(Some(32u64 << 30), Some(1024)), 16_384);
        assert_eq!(default_keep_used_cap_for(Some(32u64 << 30), Some(512)), 1_500);
        assert_eq!(default_keep_used_cap_for(Some(16u64 << 30), Some(512)), 1_500);

        // Non-NVIDIA and >= 1024 MiB NVIDIA profiles never engage small-heap PSO pressure.
        assert_eq!(nv_shader_heap_pressure(false, None, 10_000), (false, false));
        assert_eq!(nv_shader_heap_pressure(true, Some(1024), 10_000), (false, false));
        // <= 512 MiB NVIDIA shader heap engages at 2,400, holds until < 2,000, shortens idle at 3,200.
        assert_eq!(nv_shader_heap_pressure(false, Some(512), 2_399), (false, false));
        assert_eq!(nv_shader_heap_pressure(false, Some(512), 2_400), (true, false));
        assert_eq!(nv_shader_heap_pressure(true, Some(512), 2_000), (true, false));
        assert_eq!(nv_shader_heap_pressure(true, Some(512), 1_999), (false, false));
        assert_eq!(nv_shader_heap_pressure(false, Some(512), 3_200), (true, true));
    }

    #[test]
    fn compiler_guard_matches_only_amdxc_near_null_rw_and_rdna2_indexed_write() {
        use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, NTSTATUS};
        use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD;

        const AMDXC: (u64, u64) = (0x7ff0_0000_0000, 0x7ff0_0100_0000);
        let av = |access: usize, addr: usize| {
            let mut rec = EXCEPTION_RECORD {
                ExceptionCode: EXCEPTION_ACCESS_VIOLATION as NTSTATUS,
                NumberParameters: 2,
                ..Default::default()
            };
            rec.ExceptionInformation[0] = access;
            rec.ExceptionInformation[1] = addr;
            rec
        };
        let rip = AMDXC.0 + 0xd5aab0;
        // Near-null low-page reads/writes and RDNA2 0x2000_000c write match.
        assert!(is_guarded_fault(&av(0, 0), rip, AMDXC, 0));
        assert!(is_guarded_fault(&av(0, 0xffff), rip, AMDXC, 0));
        assert!(is_guarded_fault(&av(1, 0), rip, AMDXC, 0));
        assert!(is_guarded_fault(&av(1, 0xffff), rip, AMDXC, 0));
        assert!(is_guarded_fault(&av(1, 0x2000_000c), rip, AMDXC, MAX_SLOTS - 1));
        // Execute/unknown/high/neighbors/read-at-0x2000_000c pass through.
        assert!(!is_guarded_fault(&av(8, 8), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(2, 8), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(0, 0x1_0000), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 0x1_0000), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(0, 0x2000_000c), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 0x2000_000b), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 0x2000_000d), rip, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 0x1234_5678), rip, AMDXC, 0));
        // Outside amdxc64, invalid slot, non-AV, or too few params pass through.
        assert!(!is_guarded_fault(&av(1, 8), AMDXC.0 - 1, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 8), AMDXC.1, AMDXC, 0));
        assert!(!is_guarded_fault(&av(1, 8), rip, (0, 0), 0));
        assert!(!is_guarded_fault(&av(1, 8), rip, AMDXC, MAX_SLOTS));
        let mut non_av = av(1, 8);
        non_av.ExceptionCode = EXCEPTION_BREAKPOINT as NTSTATUS;
        assert!(!is_guarded_fault(&non_av, rip, AMDXC, 0));
        let mut short = av(1, 8);
        short.NumberParameters = 1;
        assert!(!is_guarded_fault(&short, rip, AMDXC, 0));
        assert_eq!(fault_access_kind(0), "read");
        assert_eq!(fault_access_kind(1), "write");
        assert_eq!(fault_access_kind(8), "execute");
        assert_eq!(fault_access_kind(99), "unknown");
    }

    #[test]
    fn pending_make_panic_answers_none_and_wakes_waiter() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        let waiter_p = Arc::clone(&p);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let started = Instant::now();
            entered_tx.send(()).unwrap();
            waiter_p.completion.wait(started, Duration::from_secs(5), || waiter_p.made.get().is_some());
            waiter_p.made.get().is_some_and(Option::is_none)
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        p.guarded(|| panic!("simulated translator panic"));
        assert!(p.made.get().is_some_and(Option::is_none));
        assert!(waiter.join().unwrap(), "waiter must wake and observe None after make panic");
    }

    #[test]
    fn amd_lens_prepass_left_out_on_amd_only_unless_kept() {
        assert!(lens_prepass_left_out(true, None));
        assert!(lens_prepass_left_out(true, Some("1")));
        assert!(lens_prepass_left_out(true, Some("")));
        assert!(!lens_prepass_left_out(true, Some("0")));
        assert!(!lens_prepass_left_out(true, Some(" off ")));
        assert!(!lens_prepass_left_out(true, Some("false")));
        assert!(!lens_prepass_left_out(true, Some("NO")));
        assert!(!lens_prepass_left_out(false, None));
        assert!(!lens_prepass_left_out(false, Some("1")));
    }

    #[test]
    fn released_pipeline_skips_late_warmup_but_accepts_a_draw() {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let (popped, requested) = queue.pop(0, true).unwrap();
        assert!(!requested);
        assert!(Arc::ptr_eq(&popped, &p));

        // Simulate worker releasing an unasked pipeline after another producer passed `queue()`'s fast check.
        assert!(!p.warmed.load(Ordering::Relaxed));
        p.warmed.store(true, Ordering::Relaxed);
        p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);

        assert_eq!(queue.push(&p, QUEUED), None);
        assert!(queue.pop(0, true).is_none());

        // First real draw must still be accepted ahead of background work.
        assert_eq!(queue.push(&p, REQUESTED), Some(true));
        let (popped_req, is_req) = queue.pop(0, true).unwrap();
        assert!(is_req);
        assert!(Arc::ptr_eq(&popped_req, &p));
    }

    #[test]
    fn preloads_stop_at_six_tenths_of_the_card_budget() {
        const GIB: u64 = 1 << 30;
        let budget = 71 * GIB / 10;
        let ceiling = budget / 10 * PRELOAD_CARD_TENTHS;
        assert!(card_allows_preload(Some((budget, 2 * GIB))));
        assert!(card_allows_preload(Some((budget, ceiling))));
        assert!(!card_allows_preload(Some((budget, ceiling + 1))));
        assert!(!card_allows_preload(Some((budget, budget))));
        assert_eq!(budget / 10 * 8 - ceiling, budget / 10 * 2);
        assert!(card_allows_preload(None));
        assert!(card_allows_preload(Some((0, 100))));

        let guard = PreloadCardGuard::new();
        assert!(guard.allows(PRELOAD_CARD_TENTHS, || Some((budget, ceiling))));
        assert!(!guard.is_stopped());
        // Next checks before sample stride pass without sampling; at stride, over-ceiling latches stop.
        for _ in 1..PRELOAD_CARD_SAMPLE_STRIDE {
            assert!(guard.allows(PRELOAD_CARD_TENTHS, || Some((budget, budget))));
        }
        assert!(!guard.allows(PRELOAD_CARD_TENTHS, || Some((budget, ceiling + 1))));
        assert!(guard.is_stopped());
        assert_eq!(guard.skipped(), 1);
        // Once stopped, stays latched without calling sampler.
        assert!(!guard.allows(PRELOAD_CARD_TENTHS, || Some((budget, 0))));
        assert_eq!(guard.skipped(), 2);

        // ultra_low_vram raises ceiling to 9/10 so boot textures (1,558 / 2,564 MiB)
        // never permanently evict hot `used_keys` PSOs; >4.5 GiB stays 6/10.
        assert_eq!(preload_card_tenths_for(true, None), 9);
        assert_eq!(preload_card_tenths_for(false, None), 6);
        assert_eq!(preload_card_tenths_for(true, Some("6")), 6);
        assert_eq!(preload_card_tenths_for(false, Some("10")), 10);
        assert_eq!(preload_card_tenths_for(true, Some("0")), 9);
        assert_eq!(preload_card_tenths_for(false, Some("11")), 6);
        let b970 = 2_564u64 << 20;
        assert!(!card_allows_preload_at(Some((b970, 1_558u64 << 20)), preload_card_tenths_for(true, Some("6"))));
        assert!(card_allows_preload_at(Some((b970, 1_558u64 << 20)), preload_card_tenths_for(true, None)));
        assert!(!card_allows_preload_at(Some((b970, 2_400u64 << 20)), preload_card_tenths_for(true, None)));
    }

    #[test]
    fn compile_tdr_state_and_cautious_worker_cap() {
        let lost = CompileTdrState { lost_while_building: true, in_world: false };
        assert_eq!(CompileTdrState::parse(&lost.render()), Some(lost));
        let world = CompileTdrState { lost_while_building: false, in_world: true };
        assert_eq!(CompileTdrState::parse(&world.render()), Some(world));
        assert_eq!(CompileTdrState::parse("compile-tdr=1\nlost_while_building=1\n"), None);
        assert_eq!(CompileTdrState::parse("bogus"), None);

        assert_eq!(apply_cautious_workers(8, 16, false, true), (CAUTIOUS_WORKERS, CAUTIOUS_WORKERS));
        assert_eq!(apply_cautious_workers(1, 2, false, true), (1, CAUTIOUS_WORKERS));
        assert_eq!(apply_cautious_workers(8, 16, false, false), (8, 16));
        assert_eq!(apply_cautious_workers(8, 16, true, true), (8, 16));
    }

    #[test]
    fn the_start_screen_is_said_once_a_whole_minute() {
        let s = Duration::from_secs;
        assert_eq!(start_screen_line(s(59), 0), None);
        assert_eq!(start_screen_line(s(60), 0), Some(1));
        assert_eq!(start_screen_line(s(61), 1), None);
        assert_eq!(start_screen_line(s(125), 1), Some(2));
        assert_eq!(start_screen_line(s(16 * 60 + 5), 2), Some(16));
        assert_eq!(start_screen_line(s(16 * 60 + 30), 16), None);
    }

    #[test]
    fn family_index_dedups_caps_at_64_and_prefetches_once() {
        let mut idx = family_index::FamilyIndex::new(family_index::MAX_SIBLINGS);
        let vs = test_shader("vertex", "0123456789abcdef");
        let make = |tag: &str| Arc::new(Pending::new(vec![vs.clone(), test_shader("pixel", tag)], None));
        let first = make("p0");
        assert!(!idx.record(0, &first));
        assert!(idx.record(0x1234, &first));
        assert!(!idx.record(0x1234, &first));
        let mut keep = vec![first.clone()];
        for i in 1..family_index::MAX_SIBLINGS {
            let sib = make(&format!("p{i}"));
            assert!(idx.record(0x1234, &sib));
            keep.push(sib);
        }
        // 65th sibling is dropped and counted in cap_spilled.
        let spill = make("spill");
        assert!(!idx.record(0x1234, &spill));
        assert_eq!(idx.cap_spilled, 1);

        // First trigger returns all 63 other live siblings; second trigger returns empty.
        let taken = idx.take_siblings(0x1234, &first);
        assert_eq!(taken.len(), family_index::MAX_SIBLINGS - 1);
        assert!(taken.iter().all(|s| !Arc::ptr_eq(s, &first)));
        assert_eq!(idx.hits, 1);
        assert!(idx.take_siblings(0x1234, &first).is_empty());
        assert_eq!(idx.hits, 1);
    }

    #[test]
    fn pending_new_with_key_matches_pending_new() {
        let vs = test_shader("vertex", "0123456789abcdef");
        let ps = test_shader("pixel", "fedcba9876543210");
        let expected = Pending::new(vec![vs.clone(), ps.clone()], None);
        let raw = key_bytes_of([("vertex", vs.hash.as_str()), ("pixel", ps.hash.as_str())].into_iter(), None);
        let fast = Pending::new_with_key(vec![vs, ps], None, raw);
        assert_eq!(fast.key(), expected.key());
        assert_eq!(fast.key_raw(), expected.key_raw());
        assert_eq!(
            fast.keep_resident.load(Ordering::Relaxed),
            expected.keep_resident.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn warm_pipeline_release_waits_for_present_on_610_74_only() {
        use std::sync::mpsc;
        struct Pipeline(mpsc::Sender<()>);
        impl Drop for Pipeline {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        for driver in [None, Some(61_073), Some(61_075)] {
            assert!(WarmPipelineRelease::for_driver(driver).0.is_none());
        }
        let gate = Arc::new(WarmPipelineRelease::for_driver(Some(61_074)));
        let turn = gate.0.as_ref().unwrap();
        let (released, received) = mpsc::channel();
        let limit = Duration::from_secs(10);
        let worker = gate.present(|| {
            let other = Arc::clone(&gate);
            let worker = std::thread::spawn(move || other.release(Pipeline(released)));
            let deadline = Instant::now() + limit;
            while turn.waiting.load(Ordering::Relaxed) == 0 {
                assert!(!worker.is_finished(), "worker released PSO inside Present");
                assert!(Instant::now() < deadline, "worker never reached release turn");
                std::thread::yield_now();
            }
            assert_eq!(received.try_recv(), Err(mpsc::TryRecvError::Empty));
            worker
        });
        received.recv_timeout(limit).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn commit_pressure_and_rdna2_fault_gates() {
        use crate::commit_pressure::CommitPressure::{Critical, Normal, Tight};
        assert!(bg_admitted(Normal, 5, 6));
        assert!(!bg_admitted(Normal, 6, 6));
        assert!(bg_admitted(Tight, 2, 6));
        assert!(!bg_admitted(Tight, 3, 6));
        assert!(bg_admitted(Critical, 0, 6));
        assert!(!bg_admitted(Critical, 1, 6));
        assert_eq!(AMD_RDNA2_FAULTING_SHADERS.len(), 13);
        assert_eq!(MAX_GUARD_REPLACEMENTS, 24);
        assert_eq!(GUARD_PAUSE_AT, 3);
        assert!(needs_driver_warm(false, true));
        assert!(!needs_driver_warm(true, true));
        assert!(!needs_driver_warm(false, false));
    }

    #[test]
    fn tier_b_oom_quarantine_kill_switch_and_first_strike_parse() {
        use std::ffi::OsStr;
        assert!(tier_b_oom_quarantine_enabled(None));
        assert!(tier_b_oom_quarantine_enabled(Some(OsStr::new("1"))));
        assert!(tier_b_oom_quarantine_enabled(Some(OsStr::new(""))));
        assert!(!tier_b_oom_quarantine_enabled(Some(OsStr::new("0"))));

        let key = "0123456789abcdef0123456789abcdef";
        let fp = "a1b2c3d4e5f60718";
        let other_fp = "1111222233334444";
        let reason = format_tier_b_oom_reason("ms_deadbeef", Some("ps_cafebabe"), 0x8007_000E);
        assert_eq!(
            reason,
            "tier-b-pull-vs-oom ms=ms_deadbeef ps=ps_cafebabe hr=0x8007000E"
        );
        let entry = format_bad_entry(key, fp, &reason);
        let parsed = parse_bad_list(&entry, fp, true);
        assert!(parsed.keys.contains(key));
        assert!(!parsed.by_removal.contains(key));
        let other = parse_bad_list(&entry, other_fp, true);
        assert!(!other.keys.contains(key));

        let no_ps = format_tier_b_oom_reason("ms_only", None, 0x8007_000E);
        assert_eq!(no_ps, "tier-b-pull-vs-oom ms=ms_only ps=none hr=0x8007000E");
    }

    #[test]
    fn pending_left_out_reason_distinguishes_from_compile_failure() {
        let vs = test_shader("vertex", "aaaa1111bbbb2222");
        let ps = test_shader("pixel", "cccc3333dddd4444");

        let left_out_p = Pending::new(vec![vs.clone(), ps.clone()], None);
        assert_eq!(left_out_p.is_left_out(), None);
        assert_eq!(missing(&left_out_p).as_deref(), Some("being made"));
        let before = LEFT_OUT_HITS.load(Ordering::Relaxed);
        left_out_p.mark_left_out("test intentional skip");
        assert!(LEFT_OUT_HITS.load(Ordering::Relaxed) >= before + 1);
        assert_eq!(left_out_p.is_left_out(), Some("test intentional skip"));
        assert_eq!(
            missing(&left_out_p).as_deref(),
            Some("left out (test intentional skip)")
        );

        let refused_p = Pending::new(vec![vs.clone(), ps], None);
        let _ = refused_p.made.set(None);
        assert_eq!(refused_p.is_left_out(), None);
        let refused_msg = missing(&refused_p).unwrap();
        assert!(refused_msg.starts_with("refused "), "got {refused_msg}");

        let fail_vs = test_shader("vertex", "eeee5555ffff6666");
        let expected_fail = format!("vertex {}", fail_vs.hash);
        let _ = fail_vs.translated.set(None);
        let tr_fail_p = Pending::new(vec![fail_vs], None);
        let _ = tr_fail_p.made.set(None);
        assert_eq!(tr_fail_p.is_left_out(), None);
        assert_eq!(missing(&tr_fail_p).as_deref(), Some(expected_fail.as_str()));
    }

    #[test]
    fn cap_used_keys_preserves_recency_tail_and_handles_edge_cases() {
        let listed = "\u{feff}ffff\r\n\r\n0001\r\n0002\r\naaaa\r\nbbbb\r\n";
        // Recency mode keeps the most-recently-appended unique keys (tail order).
        let (kept, total, dropped) = cap_used_keys(listed, 2);
        assert_eq!(total, 5);
        assert_eq!(dropped, 3);
        assert_eq!(kept, HashSet::from(["aaaa".to_owned(), "bbbb".to_owned()]));

        // Duplicate re-appended at tail counts as most recent and is deduplicated.
        let duped = "0001\n0002\n0003\n0001\n";
        let (kept, total, dropped) = cap_used_keys(duped, 2);
        assert_eq!(total, 3);
        assert_eq!(dropped, 1);
        assert_eq!(kept, HashSet::from(["0001".to_owned(), "0003".to_owned()]));

        // Cap 0 returns empty set; cap >= total keeps everything.
        assert_eq!(cap_used_keys(listed, 0), (HashSet::new(), 5, 5));
        let (all, total, dropped) = cap_used_keys(listed, 10);
        assert_eq!(all.len(), 5);
        assert_eq!((total, dropped), (5, 0));
    }

    #[test]
    fn wait_active_guard_tracks_in_wait_and_foreground_boost() {
        let before = is_wait_active();
        assert!(!before || IN_WAIT.load(Ordering::Acquire) > 0 || FOREGROUND_BOOST_ACTIVE.load(Ordering::Acquire) > 0);
        let guard = ForegroundBoostGuard::enter();
        assert!(is_wait_active());
        drop(guard);
        let prev = IN_WAIT.fetch_add(1, Ordering::AcqRel);
        assert!(is_wait_active());
        assert_eq!(IN_WAIT.fetch_sub(1, Ordering::AcqRel), prev + 1);
    }

    #[test]
    fn warm_unseen_classification_and_depth_no_write_detection() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_WRITE_MASK, D3D12_DEPTH_WRITE_MASK_ALL,
            D3D12_DEPTH_WRITE_MASK_ZERO,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_UNKNOWN,
        };

        let make_state =
            |depth_enable: bool, write_mask: D3D12_DEPTH_WRITE_MASK, fmt: DXGI_FORMAT| -> GraphicsState {
                let mut g = GraphicsState::default();
                let ds = D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: depth_enable.into(),
                    DepthWriteMask: write_mask,
                    ..Default::default()
                };
                let mut sub11 = [0u8; 4 + std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC>()];
                sub11[..4].copy_from_slice(&11u32.to_le_bytes());
                // SAFETY: writing initialized plain-data desc into aligned byte buffer read with `read_unaligned`.
                unsafe {
                    std::ptr::write_unaligned(sub11.as_mut_ptr().add(4).cast(), ds);
                    g.read(11, sub11.as_ptr());
                }
                let mut sub16 = [0u8; 8];
                sub16[..4].copy_from_slice(&16u32.to_le_bytes());
                sub16[4..8].copy_from_slice(&(fmt.0 as u32).to_le_bytes());
                // SAFETY: DSV format subobject (kind 16) is 4-byte tag + 4-byte DXGI_FORMAT.
                unsafe {
                    g.read(16, sub16.as_ptr());
                }
                g
            };

        let vs = test_shader("vertex", "1111222233334444");
        let ps = test_shader("pixel", "5555666677778888");
        let opaque = Pending::new(
            vec![vs.clone(), ps.clone()],
            Some(make_state(true, D3D12_DEPTH_WRITE_MASK_ALL, DXGI_FORMAT_D32_FLOAT).intern()),
        );
        let nowrite = Pending::new(
            vec![vs.clone(), ps.clone()],
            Some(make_state(true, D3D12_DEPTH_WRITE_MASK_ZERO, DXGI_FORMAT_D32_FLOAT).intern()),
        );
        let fullscreen = Pending::new(
            vec![vs.clone(), ps.clone()],
            Some(make_state(false, D3D12_DEPTH_WRITE_MASK_ZERO, DXGI_FORMAT_D32_FLOAT).intern()),
        );
        let no_dsv = Pending::new(
            vec![vs, ps],
            Some(make_state(true, D3D12_DEPTH_WRITE_MASK_ZERO, DXGI_FORMAT_UNKNOWN).intern()),
        );

        assert!(opaque.is_async_geometry());
        assert!(!opaque.is_depth_tested_no_write());
        assert!(!nowrite.is_async_geometry());
        assert!(nowrite.is_depth_tested_no_write());
        assert!(!fullscreen.is_async_geometry());
        assert!(!fullscreen.is_depth_tested_no_write());
        assert!(!no_dsv.is_async_geometry());
        assert!(!no_dsv.is_depth_tested_no_write());

        // `cull`, `lasting`, `wait_all_graphics`, early world, no budget, expired window,
        // and fullscreen/no-dsv PSOs must stay strictly synchronous.
        assert_eq!(
            classify_warm_unseen_gfx(true, false, false, 500, true, true, true, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, true, false, 500, true, true, true, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, true, 500, true, true, true, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 179, true, true, true, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 500, false, true, true, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 500, true, false, true, false),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 500, true, false, false, true),
            WarmUnseenAction::SyncWait
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 500, true, true, false, true),
            WarmUnseenAction::AsyncGeometry
        );
        assert_eq!(
            classify_warm_unseen_gfx(false, false, false, 500, true, false, true, true),
            WarmUnseenAction::BoundedDepthNoWrite
        );
    }

    #[test]
    fn warm_defer_siblings_policy_and_toggle() {
        assert!(parse_toggle_default_on(None));
        assert!(parse_toggle_default_on(Some("1")));
        assert!(parse_toggle_default_on(Some("true")));
        assert!(!parse_toggle_default_on(Some("0")));
        assert!(!parse_toggle_default_on(Some("off")));
        assert!(!parse_toggle_default_on(Some("false")));
        assert!(!parse_toggle_default_on(Some("NO")));

        // Under LARP_WARM=used_only with defer_siblings=true, siblings are NOT promoted.
        assert!(!should_promote_siblings_in_hold(true, true, true, true));
        // Kill-switch LARP_WARM_DEFER_SIBLINGS=0 restores promotion.
        assert!(should_promote_siblings_in_hold(true, true, true, false));
        // LARP_WARM=all preserves promotion.
        assert!(should_promote_siblings_in_hold(true, true, false, true));
        // keep_siblings=false or empty used_exact never promote.
        assert!(!should_promote_siblings_in_hold(false, true, false, false));
        assert!(!should_promote_siblings_in_hold(true, false, false, false));
    }

    #[test]
    fn bg_compute_state_dedups_and_stops_deferring_after_start() {
        let cs = test_shader("compute", "aaaa1111bbbb2222");
        let p1 = Arc::new(Pending::new(vec![cs.clone()], None));
        let p2 = Arc::new(Pending::new(vec![test_shader("compute", "cccc3333dddd4444")], None));
        let _ = cs;

        let mut state = BgComputeState::new();
        assert!(state.defer_if_not_started(&p1));
        // Second defer of the same Pending returns true without duplicating it.
        assert!(state.defer_if_not_started(&p1));
        let taken = state.take_and_start();
        assert_eq!(taken.len(), 1);
        assert!(Arc::ptr_eq(&taken[0], &p1));
        // After start, new compute PSOs are NOT deferred so they can never strand.
        assert!(!state.defer_if_not_started(&p2));
        assert!(!p2.deferred.load(Ordering::Relaxed));
    }

    #[test]
    fn bg_compute_defers_nonzero_on_eager_host_with_empty_manifest_and_warm_vault() {
        let p1 = Arc::new(Pending::new(vec![test_shader("compute", "1111aaaa2222bbbb")], None));
        let p2 = Arc::new(Pending::new(vec![test_shader("compute", "3333cccc4444dddd")], None));

        // >4.5 GiB non-lazy host, empty manifest (exact_flags all false), warm vault (30,301 PSOs).
        let (flags, used_fallback) =
            select_bg_compute_defers(true, false, false, true, &[false, false], 30_301);
        assert!(used_fallback);
        assert_eq!(flags, vec![true, true]);

        let mut state = BgComputeState::new();
        let mut queued = 0usize;
        for (p, should_defer) in [&p1, &p2].into_iter().zip(flags) {
            if should_defer && state.defer_if_not_started(p) {
                queued += 1;
            }
        }
        assert!(queued > 0, "expected bg_compute_queued > 0 on >4.5 GiB non-lazy host");
        assert_eq!(queued, 2);

        // Kill-switch =0, lazy_policy=true, offline, !holding, or empty cold vault -> 0 deferred.
        assert_eq!(select_bg_compute_defers(false, false, false, true, &[false], 30_301), (vec![false], false));
        assert_eq!(select_bg_compute_defers(true, true, false, true, &[false], 30_301), (vec![false], false));
        assert_eq!(select_bg_compute_defers(true, false, true, true, &[false], 30_301), (vec![false], false));
        assert_eq!(select_bg_compute_defers(true, false, false, false, &[false], 30_301), (vec![false], false));
        assert_eq!(select_bg_compute_defers(true, false, false, true, &[false], 0), (vec![false], false));

        // Populated manifest: defer strictly matching entries without enabling vault fallback.
        assert_eq!(
            select_bg_compute_defers(true, false, false, true, &[true, false], 30_301),
            (vec![true, false], false)
        );
    }

    #[test]
    fn bg_compute_eviction_waits_for_handoff_and_drain() {
        let cs = test_shader("compute", "5555eeee6666ffff");
        let p = Arc::new(Pending::new(vec![cs], None));
        let mut state = BgComputeState::new();
        // Disabled/empty state evicts immediately on drain.
        assert!(!state.has_unstarted_or_queuing());
        assert!(should_evict_disk_backed_on_drain(false, true, 0, state.has_unstarted_or_queuing()));
        // Deferred items waiting for post-HOLD start must defer eviction.
        assert!(state.defer_if_not_started(&p));
        assert!(state.has_unstarted_or_queuing());
        assert!(!should_evict_disk_backed_on_drain(false, true, 0, state.has_unstarted_or_queuing()));
        // Handoff window (`begin_handoff` before `WAITING` rises) still defers eviction.
        let taken = state.begin_handoff();
        assert_eq!(taken.len(), 1);
        assert!(state.has_unstarted_or_queuing());
        assert!(!should_evict_disk_backed_on_drain(false, true, 0, state.has_unstarted_or_queuing()));
        // After handoff completes, eviction still waits while `waiting > 0` and fires once `0`.
        state.finish_handoff();
        assert!(!state.has_unstarted_or_queuing());
        assert!(!should_evict_disk_backed_on_drain(false, true, 1760, state.has_unstarted_or_queuing()));
        assert!(!should_evict_disk_backed_on_drain(true, true, 0, false));
        assert!(!should_evict_disk_backed_on_drain(false, false, 0, false));
        assert!(should_evict_disk_backed_on_drain(false, true, 0, false));
    }

    #[test]
    fn worker_done_releases_bg_slot_before_critical_memory_wait() {
        let mut q = Queue::new();
        let p1 = Arc::new(Pending::new(vec![test_shader("compute", "7777aaaa8888bbbb")], None));
        let p2 = Arc::new(Pending::new(vec![test_shader("compute", "9999cccc0000dddd")], None));
        assert_eq!(q.push(&p1, QUEUED), Some(true));
        assert_eq!(q.push(&p2, QUEUED), Some(true));

        let (popped, req) = q.pop_with_policy(2, true).expect("worker 2 pops p1");
        assert!(!req);
        assert!(Arc::ptr_eq(&popped, &p1));
        assert_eq!(q.bg_workers.len(), 1);
        // If worker 2 entered `compile_memory_wait` while still in `bg_workers`,
        // `Critical` commit pressure (`cap = 1`) would starve workers 0 and 1.
        assert!(!bg_admitted(crate::commit_pressure::CommitPressure::Critical, q.bg_workers.len(), 3));
        q.done(2);
        assert_eq!(q.bg_workers.len(), 0);
        assert!(bg_admitted(crate::commit_pressure::CommitPressure::Critical, q.bg_workers.len(), 3));
        let (popped2, req2) = q.pop_with_policy(0, true).expect("worker 0 pops p2");
        assert!(!req2);
        assert!(Arc::ptr_eq(&popped2, &p2));
    }

    #[test]
    fn post_hold_stall_schedule_and_start_screen_guard() {
        assert_eq!(start_screen_line_if_drained(Duration::from_secs(120), 0, 1760), None);
        assert_eq!(start_screen_line_if_drained(Duration::from_secs(120), 0, 0), Some(2));
        assert!(!post_hold_stall_due(true, true, 1760, Duration::from_secs(60), POST_HOLD_STALL_FIRST));
        assert!(!post_hold_stall_due(false, false, 1760, Duration::from_secs(60), POST_HOLD_STALL_FIRST));
        assert!(!post_hold_stall_due(false, true, 0, Duration::from_secs(60), POST_HOLD_STALL_FIRST));
        assert!(!post_hold_stall_due(false, true, 1760, Duration::from_secs(29), POST_HOLD_STALL_FIRST));
        assert!(post_hold_stall_due(false, true, 1760, Duration::from_secs(30), POST_HOLD_STALL_FIRST));
        assert!(!post_hold_stall_due(false, true, 1760, Duration::from_secs(89), POST_HOLD_STALL_FIRST + POST_HOLD_STALL_REPEAT));
        assert!(post_hold_stall_due(false, true, 1760, Duration::from_secs(90), POST_HOLD_STALL_FIRST + POST_HOLD_STALL_REPEAT));
    }

    #[test]
    fn late_compile_log_predicate_and_labels() {
        assert!(!should_log_late_compile(false, Duration::from_secs(1), false));
        assert!(!should_log_late_compile(false, Duration::from_secs(1), true));
        assert!(!should_log_late_compile(true, Duration::from_millis(4), true));
        assert!(should_log_late_compile(true, Duration::from_millis(5), true));
        assert!(should_log_late_compile(true, Duration::from_millis(1), false));
        assert_eq!(late_compile_source(true, true), "blob_hit");
        assert_eq!(late_compile_source(false, true), "blob_hit");
        assert_eq!(late_compile_source(false, false), "blob_miss_driver_compile");
        assert_eq!(late_compile_source(true, false), "blob_refused_driver_compile");

        let cs = test_shader("compute", "34fb51b8a0312e82");
        let vs = test_shader("vertex", "1111222233334444");
        let ps = test_shader("pixel", "5555666677778888");
        assert_eq!(late_compile_stage(&[cs.clone()]), "compute");
        assert_eq!(late_compile_stage(&[vs.clone(), ps.clone()]), "vs+ps");
        assert_eq!(late_compile_hashes(&[vs.clone(), ps.clone()]), format!("{},{}", vs.hash, ps.hash));
    }

    #[test]
    fn queue_done_signals_wakeup_only_when_bg_slot_freed_with_waiting_work() {
        let mut q = Queue::new();
        let cs1 = test_shader("compute", "aaaa1111bbbb2222");
        let cs2 = test_shader("compute", "cccc3333dddd4444");
        let cs3 = test_shader("compute", "eeee5555ffff6666");
        let p1 = Arc::new(Pending::new(vec![cs1], None));
        let p2 = Arc::new(Pending::new(vec![cs2], None));
        let p3 = Arc::new(Pending::new(vec![cs3], None));
        assert_eq!(q.push(&p1, QUEUED), Some(true));
        assert_eq!(q.push(&p2, QUEUED), Some(true));
        assert_eq!(q.push(&p3, REQUESTED), Some(true));

        // Worker 0 takes REQUESTED (not a bg slot): done() must not spuriously signal.
        let (r0, is_req) = q.pop_with_policy(0, true).expect("worker 0 pops REQUESTED");
        assert!(is_req);
        assert!(Arc::ptr_eq(&r0, &p3));
        assert!(!q.done(0));

        // Worker 5 takes a QUEUED bg item while p2 remains queued: done(5) MUST signal
        // so sleeping in-play workers wake up if worker 5 parks post-HOLD.
        let (b1, is_req1) = q.pop_with_policy(5, true).expect("worker 5 pops p1");
        assert!(!is_req1);
        assert!(Arc::ptr_eq(&b1, &p1));
        assert!(q.done(5));

        // Worker 0 pops the last queued item p2: queue is now empty, so done(0) returns false.
        let (b2, is_req2) = q.pop_with_policy(0, true).expect("worker 0 pops p2");
        assert!(!is_req2);
        assert!(Arc::ptr_eq(&b2, &p2));
        assert!(!q.done(0));
    }

    #[test]
    fn next_with_hydration_parks_non_burst_worker_immediately_outside_burst() {
        // When `HOLD`/`AT_PHASES`/`OFFLINE_PRECOMPILE` are all false and the world has
        // entered (`!in_fast_menu_boost()`), a startup-only worker (`park_non_burst=true`)
        // must immediately return `None` from `next_with_hydration` instead of staying
        // on `AVAILABLE` and stealing post-HOLD `bg_workers` slots from `0..in_play`.
        let prev_offline = OFFLINE_PRECOMPILE.swap(false, Ordering::Relaxed);
        let prev_hold = HOLD.swap(false, Ordering::Relaxed);
        let prev_phases = AT_PHASES.swap(false, Ordering::Relaxed);
        let prev_entered = WORLD_ENTERED.swap(true, Ordering::Relaxed);
        let burst = full_compile_burst();
        let next = next_with_hydration(999, false, true, None);
        WORLD_ENTERED.store(prev_entered, Ordering::Relaxed);
        AT_PHASES.store(prev_phases, Ordering::Relaxed);
        HOLD.store(prev_hold, Ordering::Relaxed);
        OFFLINE_PRECOMPILE.store(prev_offline, Ordering::Relaxed);
        assert!(!burst);
        assert!(next.is_none());
    }

    #[test]
    fn input_drop_hold_active_covers_pre_world_waiting_without_masking_gameplay_unplugs() {
        assert!(input_drop_hold_active(true, false, 0));
        assert!(input_drop_hold_active(true, true, 0));
        // Pre-world queued pipelines remain protected even if burst flags cleared early.
        assert!(input_drop_hold_active(false, false, 1));
        assert!(!input_drop_hold_active(false, false, 0));
        // Once in-world outside burst, real controller disconnects still pass through.
        assert!(!input_drop_hold_active(false, true, 0));
        assert!(!input_drop_hold_active(false, true, 4));
    }

    #[test]
    fn stream_prewarm_reverse_index_dedups_and_caps() {
        let k1 = [1u8; 16];
        let k2 = [2u8; 16];
        let k3 = [3u8; 16];
        let k4 = [4u8; 16];
        let mut rev = ShaderReverseIndex::from_map(crate::host::FastMap::default());
        let s1 = test_shader("pixel", "0123456789abcdef");
        let s2 = test_shader("vertex", "fedcba9876543210");
        let h1 = u64::from_str_radix(&s1.hash, 16).unwrap();
        let h2 = u64::from_str_radix(&s2.hash, 16).unwrap();
        rev.insert_pipeline(k1, &[s1.clone()]);
        rev.insert_pipeline(k2, &[s1.clone(), s2.clone()]);
        rev.insert_pipeline(k3, &[s1]);
        rev.insert_pipeline(k4, &[s2]);
        // k2 is already warm in manifest; k3 exceeds per-hash cap of 1.
        let picked = rev.collect_candidates(&[h1, h2], 1, 2, |k| *k == k2);
        assert_eq!(picked, vec![k1, k4]);
        // Repeat query for the same hashes yields empty (already seen/warm).
        let repeat = rev.collect_candidates(&[h1, h2], 10, 10, |_| false);
        assert_eq!(repeat, vec![k3]);
        assert!(rev.collect_candidates(&[h1, h2], 10, 10, |_| false).is_empty());

        // Verify `stream_prewarm_queued` counter increments strictly for newly queued PSOs.
        let mut rev2 = ShaderReverseIndex::from_map(crate::host::FastMap::default());
        let s3 = test_shader("mesh", "aabbccddeeff0011");
        let h3 = u64::from_str_radix(&s3.hash, 16).unwrap();
        rev2.insert_pipeline(k1, &[s3.clone()]);
        rev2.insert_pipeline(k2, &[s3]);
        let queued = AtomicU64::new(0);
        let n1 = collect_and_queue_stream_prewarm(&[h3], &mut rev2, |k| *k == k1, |ks| ks.len() as u64, &queued);
        assert_eq!(n1, 1);
        assert_eq!(queued.load(Ordering::Relaxed), 1);
        let n2 = collect_and_queue_stream_prewarm(&[h3], &mut rev2, |_| false, |ks| ks.len() as u64, &queued);
        assert_eq!(n2, 0);
        assert_eq!(queued.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn bg_gfx_pending_count_tracks_unstarted_queuing_and_waiting() {
        let mut bg_gfx = BgComputeState::new();
        let mut bg_compute = BgComputeState::new();
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 0), 0);

        let p1 = Arc::new(Pending::new(vec![test_shader("pixel", "1234567890abcdef")], None));
        let p2 = Arc::new(Pending::new(vec![test_shader("vertex", "fedcba0987654321")], None));
        let p3 = Arc::new(Pending::new(vec![test_shader("compute", "0011223344556677")], None));

        // Unstarted BG_GFX entries count individually before handoff.
        assert!(bg_gfx.defer_if_not_started(&p1));
        assert!(bg_gfx.defer_if_not_started(&p2));
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 0), 2);

        // Handoff keeps count non-zero (1) even after pending Vec is taken, before WAITING increments.
        let taken = bg_gfx.begin_handoff();
        assert_eq!(taken.len(), 2);
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 0), 1);

        // BG_COMPUTE unstarted + BG_GFX queuing + WAITING all sum cleanly.
        assert!(bg_compute.defer_if_not_started(&p3));
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 2), 4);

        // Finishing handoff with non-zero WAITING stays non-zero until drained.
        bg_gfx.finish_handoff();
        let _ = bg_compute.begin_handoff();
        bg_compute.finish_handoff();
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 3), 3);
        assert_eq!(bg_pending_total(bg_gfx.pending_count(), bg_compute.pending_count(), 0), 0);
    }

    #[test]
    fn stream_prewarm_catalog_materializes_unwarmed_psos_without_shared() {
        let dir = std::env::temp_dir().join(format!("bc_stream_prewarm_cat_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let shd_path = dir.join("created-shaders.bin");
        let pipe_path = dir.join("created-pipelines.bin");

        // Write a minimal valid DXBC container into `created-shaders.bin`.
        let mut dxbc = vec![0u8; 64];
        dxbc[..4].copy_from_slice(b"DXBC");
        let dxbc_len = dxbc.len() as u32;
        dxbc[24..28].copy_from_slice(&dxbc_len.to_le_bytes());
        dxbc[32..].fill(0x42);
        let full = blake3::hash(&dxbc);
        let short = u64::from_be_bytes(full.as_bytes()[..8].try_into().unwrap());
        let shd_offset = 12u64; // header(8) + len(4)
        let mut shd_file_bytes = Vec::new();
        shd_file_bytes.extend_from_slice(b"VICSHD01");
        shd_file_bytes.extend_from_slice(&(dxbc.len() as u32).to_le_bytes());
        shd_file_bytes.extend_from_slice(&dxbc);
        std::fs::write(&shd_path, &shd_file_bytes).unwrap();

        // Write a minimal graphics-less compute recipe body: count=1, stage=5 ("compute"), hash=short, state=0.
        let mut body = Vec::new();
        body.push(1u8);
        body.push(5u8); // STAGES[5] == "compute"
        body.extend_from_slice(&short.to_le_bytes());
        body.push(0u8); // no graphics state
        let pipe_offset = 12u64;
        let mut pipe_file_bytes = Vec::new();
        pipe_file_bytes.extend_from_slice(b"VICPIP01");
        pipe_file_bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        pipe_file_bytes.extend_from_slice(&body);
        std::fs::write(&pipe_path, &pipe_file_bytes).unwrap();

        let key = [0x7Au8; 16];
        let mut pipe_offsets = crate::host::FastMap::default();
        pipe_offsets.insert(key, (pipe_offset, body.len() as u32));
        let mut shader_offsets = crate::host::FastMap::default();
        shader_offsets.insert(short, (*full.as_bytes(), shd_offset, dxbc.len() as u32, false));
        let cat = StreamPrewarmCatalog {
            pipes_path: Arc::from(pipe_path.as_path()),
            shaders_path: Arc::from(shd_path.as_path()),
            pipe_offsets,
            shader_offsets,
        };

        // Simulate `LARP_WARM=used_only`: key is in reverse index + catalog, NOT in `SHARED`.
        let mut rev = ShaderReverseIndex::from_map(crate::host::FastMap::default());
        rev.map.insert(short, vec![key]);
        let queued_counter = AtomicU64::new(0);
        let n = collect_and_queue_stream_prewarm(
            &[short],
            &mut rev,
            |_| false,
            |missing| {
                let built = materialize_catalog_keys(&cat, missing);
                assert_eq!(built.len(), 1);
                assert_eq!(built[0].key_raw(), key);
                assert_eq!(built[0].shaders.len(), 1);
                assert_eq!(built[0].shaders[0].hash, format!("{short:016x}"));
                built.len() as u64
            },
            &queued_counter,
        );
        assert_eq!(n, 1);
        assert_eq!(queued_counter.load(Ordering::Relaxed), 1);

        // Verify `StreamPrewarmCatalog` keeps zero open handles (dir deletion succeeds on Windows).
        std::fs::remove_dir_all(&dir).expect("zero open catalog handles allow clean removal");
    }

    #[test]
    fn stream_prewarm_policy_promotes_cached_blobs_and_respects_budget_and_merge() {
        // Cached graphics blob with resident budget MUST promote to `QueueResident`
        // (never queued with `keep_resident=false`, which `Pending::make` manifest-skips).
        assert_eq!(
            classify_stream_prewarm_action(false, false, true, false, true, true),
            StreamPrewarmAction::QueueResident
        );
        assert_eq!(
            classify_stream_prewarm_action(false, false, true, false, true, false),
            StreamPrewarmAction::QueueResident
        );
        // Cached graphics blob without resident budget MUST skip (zero no-op worker wakeups).
        assert_eq!(
            classify_stream_prewarm_action(false, false, true, false, false, true),
            StreamPrewarmAction::Skip
        );
        assert_eq!(
            classify_stream_prewarm_action(false, false, true, false, false, false),
            StreamPrewarmAction::Skip
        );
        // Uncached graphics PSO without resident budget still compiles to disk when `!require_blob`.
        assert_eq!(
            classify_stream_prewarm_action(false, false, false, false, false, false),
            StreamPrewarmAction::QueueDiskWarm
        );
        assert_eq!(
            classify_stream_prewarm_action(false, false, false, false, true, true),
            StreamPrewarmAction::Skip
        );
        // `created::note` and `WarmMode::UsedOnly`/`Off` require cached blobs (never 40k cold-compile boot storms).
        assert!(stream_prewarm_requires_blob(true, warm::WarmMode::Used));
        assert!(stream_prewarm_requires_blob(true, warm::WarmMode::All));
        assert!(stream_prewarm_requires_blob(false, warm::WarmMode::UsedOnly));
        assert!(stream_prewarm_requires_blob(false, warm::WarmMode::Off));
        assert!(!stream_prewarm_requires_blob(false, warm::WarmMode::Used));
        assert!(!stream_prewarm_requires_blob(false, warm::WarmMode::All));
        // Lazy compute PSO promotes when budget allows and skips cached no-op when budget exhausted.
        assert_eq!(
            classify_stream_prewarm_action(true, true, true, false, true, true),
            StreamPrewarmAction::QueueResident
        );
        assert_eq!(
            classify_stream_prewarm_action(true, true, true, false, false, true),
            StreamPrewarmAction::Skip
        );

        // Resident budget respects offline, card ceiling, NV <= 512 MiB heap, free RAM, and cap.
        assert!(stream_prewarm_can_keep_resident_for(false, false, true, Some(1024), Some(8 << 30), 0));
        assert!(stream_prewarm_can_keep_resident_for(false, false, true, None, Some(8 << 30), STREAM_PREWARM_RESIDENT_CAP - 1));
        assert!(!stream_prewarm_can_keep_resident_for(true, false, true, Some(1024), Some(8 << 30), 0));
        assert!(!stream_prewarm_can_keep_resident_for(false, true, true, Some(1024), Some(8 << 30), 0));
        assert!(!stream_prewarm_can_keep_resident_for(false, false, false, Some(1024), Some(8 << 30), 0));
        assert!(!stream_prewarm_can_keep_resident_for(false, false, true, Some(512), Some(8 << 30), 0));
        assert!(!stream_prewarm_can_keep_resident_for(false, false, true, Some(1024), Some(2 << 30), 0));
        assert!(!stream_prewarm_can_keep_resident_for(false, false, true, Some(1024), Some(8 << 30), STREAM_PREWARM_RESIDENT_CAP));

        // `merge_map` preserves early live registrations alongside catalog entries without dups.
        let mut rev = ShaderReverseIndex::from_map(crate::host::FastMap::default());
        let s = test_shader("mesh", "1122334455667788");
        let h = u64::from_str_radix(&s.hash, 16).unwrap();
        let early_key = [0x11u8; 16];
        let cat_key = [0x22u8; 16];
        rev.insert_pipeline(early_key, &[s.clone()]);
        assert!(rev.has_pipeline(early_key, &[s.clone()]));
        let mut catalog_map = crate::host::FastMap::default();
        catalog_map.insert(h, vec![early_key, cat_key]);
        rev.merge_map(catalog_map);
        assert_eq!(rev.map.get(&h).map(Vec::as_slice), Some(&[early_key, cat_key][..]));

        // `cap_used_keys_with_filter` integrates `LARP_RECENT_RUNS` while preserving recency tail.
        let listed = "aaaa\nbbbb\ncccc\ndddd\neeee\n";
        let allowed: HashSet<String> = ["aaaa", "cccc", "eeee"].into_iter().map(str::to_owned).collect();
        let (kept, total, dropped) = cap_used_keys_with_filter(listed, 2, Some(&allowed));
        assert_eq!(total, 3);
        assert_eq!(dropped, 1);
        assert_eq!(kept, HashSet::from(["cccc".to_owned(), "eeee".to_owned()]));
    }

    #[test]
    fn grave_requires_both_frame_count_and_wall_age() {
        let t0 = Instant::now();
        assert!(!grave_ready_to_bury(10, 10 + GRAVE_FRAMES - 1, t0, t0 + GRAVE_MIN_AGE));
        assert!(!grave_ready_to_bury(10, 10 + GRAVE_FRAMES, t0, t0 + Duration::from_secs(4)));
        assert!(grave_ready_to_bury(10, 10 + GRAVE_FRAMES, t0, t0 + GRAVE_MIN_AGE));
    }

    #[test]
    fn a09_compile_room_enforces_commit_physical_reserves_and_in_flight_weights() {
        const GIB: u64 = 1 << 30;
        let intel = compile_peak_bytes(Some(crate::vendor::INTEL));
        let other = compile_peak_bytes(Some(crate::vendor::NVIDIA));
        assert_eq!((intel, other), (2 * GIB, 600 << 20));

        for (commit, physical, each, running, begun, fits) in [
            // 12 concurrent compiles on 32 GiB with 13 GiB free.
            (13 * GIB, 13 * GIB, other, 11, 0, true),
            (13 * GIB, 13 * GIB, other, 11, 11, true),
            // 4 at once on 16 GiB with 5 GiB commit left, not with 4 GiB.
            (5 * GIB, 2 * GIB, other, 3, 0, true),
            (4 * GIB, 2 * GIB, other, 3, 0, false),
            (4 * GIB, 2 * GIB, other, 0, 0, true),
            // Compiles begun since last reading count whole against commit and physical RAM.
            (5 * GIB, 8 * GIB, other, 3, 3, false),
            (5 * GIB, 8 * GIB, other, 3, 1, true),
            // Begun count is clamped to still-running count.
            (5 * GIB, 8 * GIB, other, 1, 3, true),
            // Physical RAM reserve (1 GiB) cannot be bypassed by huge page-file growth.
            (40 * GIB, GIB - 1, other, 0, 0, false),
            (40 * GIB, GIB + (100 << 20), other, 1, 1, false),
            // Intel 2 GiB compile weight.
            (7 * GIB, 4 * GIB, intel, 2, 0, true),
            (7 * GIB, 4 * GIB, intel, 3, 0, false),
            // Overflow safety.
            (0, 0, other, usize::MAX >> 40, 0, false),
        ] {
            let room = CompileRoom { commit, physical, each };
            assert_eq!(room.fits(running, begun), fits, "{room:?} running={running} begun={begun}");
        }
    }

    #[test]
    fn a09_queue_memory_admission_runs_one_when_short_never_blocks_requests_and_wakes() {
        use crate::commit_pressure::CommitPressure::Normal;
        const GIB: u64 = 1 << 30;
        let roomy = CompileRoom { commit: 20 * GIB, physical: 8 * GIB, each: 600 << 20 };
        let short = CompileRoom { commit: 0, physical: 0, each: 600 << 20 };
        let queue = Mutex::new(Queue::new());
        let available = Condvar::new();
        let jobs = ["a", "b", "c"].map(|k| Arc::new(Pending::new(vec![test_shader("compute", k)], None)));
        {
            let mut q = queue.lock().unwrap();
            for p in &jobs {
                assert_eq!(q.push(p, QUEUED), Some(true));
            }
        }
        let now = Instant::now();
        // Unread allows exactly 1 queued compile until the first reading arrives.
        assert_eq!(set_compile_memory_in(&queue, &available, CompileMemory::Unread), None);
        assert!(queue.lock().unwrap().pop_with_policy_for(0, true, 6, false, false, Normal, 0, now).is_some());
        assert!(queue.lock().unwrap().pop_with_policy_for(1, true, 6, false, false, Normal, 0, now).is_none());
        // Urgent live REQUESTED work is never held back by tight/unread compile memory.
        let urgent = Arc::new(Pending::new(vec![test_shader("pixel", "urgent_draw")], None));
        queue.lock().unwrap().push_urgent(&urgent);
        let (popped_req, is_req) = queue
            .lock()
            .unwrap()
            .pop_with_policy_for(1, true, 6, false, false, Normal, 0, now)
            .expect("REQUESTED bypasses compile memory gate");
        assert!(is_req && Arc::ptr_eq(&popped_req, &urgent));
        // Updating with a roomy reading returns the previous holding state once and admits worker 2.
        assert_eq!(
            set_compile_memory_in(&queue, &available, CompileMemory::Read(roomy)),
            Some(CompileMemory::Unread)
        );
        assert_eq!(set_compile_memory_in(&queue, &available, CompileMemory::Read(roomy)), None);
        assert!(queue.lock().unwrap().pop_with_policy_for(2, true, 6, false, false, Normal, 0, now).is_some());
        // Even under 0 commit/RAM, completing all active compiles still lets the last item drain.
        set_compile_memory_in(&queue, &available, CompileMemory::Read(short));
        {
            let mut q = queue.lock().unwrap();
            for w in 0..3 {
                q.done(w);
            }
            assert!(q.pop_with_policy_for(0, true, 6, false, false, Normal, 0, now).is_some());
        }
    }

    #[test]
    fn a09_compile_started_during_unlocked_memory_read_counts_whole_after_publish() {
        const GIB: u64 = 1 << 30;
        let queue = Mutex::new(Queue::new());
        let available = Condvar::new();
        let tight_5g = CompileRoom { commit: 5 * GIB, physical: 8 * GIB, each: 600 << 20 };
        let jobs = ["d0", "d1", "d2", "d3"]
            .map(|k| Arc::new(Pending::new(vec![test_shader("compute", k)], None)));
        {
            let mut q = queue.lock().unwrap();
            for p in &jobs {
                q.push(p, QUEUED);
            }
        }
        let now = Instant::now();
        // While `read` runs without the queue lock, 3 compiles begin -> all 3 must count whole.
        read_compile_memory_in(&queue, &available, || {
            let mut q = queue.try_lock().expect("queue must be unlocked while OS memory is queried");
            for w in 0..3 {
                assert!(
                    q.pop_with_policy_for(
                        w,
                        true,
                        12,
                        false,
                        false,
                        crate::commit_pressure::CommitPressure::Normal,
                        0,
                        now,
                    )
                    .is_some()
                );
            }
            CompileMemory::Read(tight_5g)
        });
        let mut q = queue.lock().unwrap();
        assert_eq!((q.active_compiles(0), q.compile_begun()), (3, 3));
        // 5 GiB - 3 GiB reserve = 2 GiB -> 4 * 600 MiB = 2.4 GiB does NOT fit.
        assert!(
            q.pop_with_policy_for(
                3,
                true,
                12,
                false,
                false,
                crate::commit_pressure::CommitPressure::Normal,
                0,
                now,
            )
            .is_none()
        );
    }

    #[test]
    fn a09_urgent_reserve_lending_and_uma_32gib_scaling() {
        use crate::commit_pressure::CommitPressure::{Critical, Normal, Tight};
        let t0 = Instant::now();
        let almost = t0 + RESERVE_CALM - Duration::from_millis(1);
        let calm = t0 + RESERVE_CALM;

        // ReserveLending rules: never in play; menu waits 30 s; loading lends immediately; ask revokes 30 s.
        assert!(!ReserveLending::new().lends(calm));
        let menu = ReserveLending { menu: Some(t0), loading: false, asked: None };
        assert!(!menu.lends(t0));
        assert!(!menu.lends(almost));
        assert!(menu.lends(calm));
        let loading = ReserveLending { menu: None, loading: true, asked: None };
        assert!(loading.lends(t0));
        let asked_loading = ReserveLending { menu: None, loading: true, asked: Some(calm) };
        assert!(!asked_loading.lends(calm));
        assert!(!asked_loading.lends(calm + RESERVE_CALM - Duration::from_millis(1)));
        assert!(asked_loading.lends(calm + RESERVE_CALM));

        // Burst slot budget: reserves 2 slots while uncalm, lends all 12 when calm + Normal, revokes on Tight/Critical.
        assert_eq!(bg_limit_for(12, true, false, Normal, &menu, t0), 10);
        assert_eq!(bg_limit_for(12, true, false, Normal, &menu, calm), 12);
        assert_eq!(bg_limit_for(12, true, false, Normal, &loading, t0), 12);
        assert_eq!(bg_limit_for(12, true, false, Tight, &loading, t0), 5);
        assert_eq!(bg_limit_for(12, true, false, Critical, &loading, t0), 1);
        assert_eq!(bg_limit_for(4, true, false, Normal, &menu, t0), 2);
        assert_eq!(bg_limit_for(4, true, false, Normal, &loading, t0), 4);
        assert_eq!(bg_limit_for(12, true, true, Normal, &ReserveLending::new(), t0), 12);

        // UMA >32 GiB scaling vs <=32 GiB handheld/APU cap.
        const GIB_MIB: u64 = 1024;
        assert_eq!(apply_uma_worker_cap(12, 24, Some(32 * GIB_MIB), false), 12); // discrete untouched
        assert_eq!(apply_uma_worker_cap(12, 16, Some(16 * GIB_MIB), true), 2); // 16 GiB UMA handheld
        assert_eq!(apply_uma_worker_cap(12, 16, Some(32 * GIB_MIB), true), 3); // 32 GiB UMA stays <=4
        assert_eq!(apply_uma_worker_cap(12, 24, Some(48 * GIB_MIB), true), 9); // 48 GiB UMA scales >4!
        assert_eq!(apply_uma_worker_cap(16, 32, Some(64 * GIB_MIB), true), 16); // 64 GiB UMA scales cleanly!

        // Burst worker lifecycle while PHASES_HOOKED && !PHASES_DONE && !WORLD_ENTERED.
        assert!(burst_workers_active(false, false, false, true, false, false));
        assert!(!burst_workers_active(false, false, false, true, true, false));
        assert!(!burst_workers_active(false, false, false, true, false, true));
    }

    #[test]
    fn wla07_demand_sibling_lookahead_covers_mesh_pixel_and_64_to_128_scaling() {
        const GIB: u64 = 1 << 30;
        assert_eq!(demand_sibling_lookahead_for(Some(16 * GIB), false), 128);
        assert_eq!(demand_sibling_lookahead_for(Some(4 * GIB), false), 64);
        assert_eq!(demand_sibling_lookahead_for(Some(16 * GIB), true), 64);

        let mut idx = family_index::FamilyIndex::new(family_index::MAX_SIBLINGS);
        let ms = test_shader("mesh", "1111222233334444");
        let ps_shared = test_shader("pixel", "aaaa5555bbbb6666");
        let trigger = Arc::new(Pending::new(vec![ms.clone(), ps_shared.clone()], None));
        let (g_key, p_key) = family_index::stage_keys(&trigger.shaders);
        assert_ne!(g_key, 0);
        assert_ne!(p_key, 0);
        assert!(idx.record_pipeline(g_key, p_key, &trigger));

        let mut keep = vec![trigger.clone()];
        // 40 mesh-stage siblings (same mesh shader, distinct pixel shaders).
        for i in 0..40 {
            let sib = Arc::new(Pending::new(
                vec![ms.clone(), test_shader("pixel", &format!("00000000000000{i:02x}"))],
                None,
            ));
            let (sg, sp) = family_index::stage_keys(&sib.shaders);
            assert!(idx.record_pipeline(sg, sp, &sib));
            keep.push(sib);
        }
        // 50 pixel-stage siblings (distinct mesh shaders, same interior material pixel shader).
        for i in 0..50 {
            let sib = Arc::new(Pending::new(
                vec![
                    test_shader("mesh", &format!("ff000000000000{i:02x}")),
                    ps_shared.clone(),
                ],
                None,
            ));
            let (sg, sp) = family_index::stage_keys(&sib.shaders);
            assert!(idx.record_pipeline(sg, sp, &sib));
            keep.push(sib);
        }

        // Roomy lookahead (128) collects all 90 deduplicated mesh + pixel siblings in one shot.
        let taken = idx.take_siblings_for_pipeline(g_key, p_key, &trigger, DEMAND_LOOKAHEAD_MAX);
        assert_eq!(taken.len(), 90);
        assert!(taken.iter().all(|s| !Arc::ptr_eq(s, &trigger)));
        assert!(idx.take_siblings_for_pipeline(g_key, p_key, &trigger, DEMAND_LOOKAHEAD_MAX).is_empty());

        // Tight lookahead (64) caps returned batch at 64.
        let mut idx_tight = family_index::FamilyIndex::new(family_index::MAX_SIBLINGS);
        let trig2 = Arc::new(Pending::new(vec![ms.clone(), ps_shared.clone()], None));
        idx_tight.record_pipeline(g_key, p_key, &trig2);
        for sib in &keep[1..] {
            let (sg, sp) = family_index::stage_keys(&sib.shaders);
            idx_tight.record_pipeline(sg, sp, sib);
        }
        let taken64 = idx_tight.take_siblings_for_pipeline(g_key, p_key, &trig2, DEMAND_LOOKAHEAD_MIN);
        assert_eq!(taken64.len(), 64);
    }

    #[test]
    fn wla07_mid_session_checkpoint_gating_and_stage_dxil_interner() {
        const MIB: u64 = 1 << 20;
        let min_work = CHECKPOINT_MIN_WORK.as_nanos() as u64;
        // All 3 thresholds satisfied (>= 10 s work, >= 2 min interval, >= 1.5 GiB RAM) -> true.
        assert!(checkpoint_due(
            false,
            false,
            false,
            false,
            false,
            Duration::from_secs(120),
            min_work,
            Some(1536 * MIB),
        ));
        // Failing any single threshold -> false.
        assert!(!checkpoint_due(false, false, false, false, false, Duration::from_secs(119), min_work, Some(2048 * MIB)));
        assert!(!checkpoint_due(false, false, false, false, false, Duration::from_secs(120), min_work - 1, Some(2048 * MIB)));
        assert!(!checkpoint_due(false, false, false, false, false, Duration::from_secs(120), min_work, Some(1535 * MIB)));
        assert!(!checkpoint_due(false, false, false, false, false, Duration::from_secs(120), min_work, None));
        assert!(!checkpoint_due(true, false, false, false, false, Duration::from_secs(180), min_work * 2, Some(4096 * MIB)));
        assert!(!checkpoint_due(false, true, false, false, false, Duration::from_secs(180), min_work * 2, Some(4096 * MIB)));
        assert!(!checkpoint_due(false, false, true, false, false, Duration::from_secs(180), min_work * 2, Some(4096 * MIB)));
        assert!(!checkpoint_due(false, false, false, true, false, Duration::from_secs(180), min_work * 2, Some(4096 * MIB)));
        assert!(!checkpoint_due(false, false, false, false, true, Duration::from_secs(180), min_work * 2, Some(4096 * MIB)));

        // Stage DXIL interner shares one Arc<[u8]> across identical payloads and auto-sweeps on drop.
        let interner = StageDxilInterner::new();
        let payload = vec![0x44, 0x58, 0x42, 0x43, 1, 2, 3, 4, 5, 6, 7, 8];
        let a: Arc<[u8]> = Arc::from(payload.clone());
        let b: Arc<[u8]> = Arc::from(payload.clone());
        assert!(!Arc::ptr_eq(&a, &b));
        let (a_int, a_hit) = interner.intern_arc(a);
        assert!(!a_hit);
        let (b_int, b_hit) = interner.intern_arc(b);
        assert!(b_hit);
        assert!(Arc::ptr_eq(&a_int, &b_int));
        let (c_int, c_hit) = interner.intern_bytes(&payload);
        assert!(c_hit);
        assert!(Arc::ptr_eq(&a_int, &c_int));

        let other = vec![0xAAu8; 16];
        let (o_int, o_hit) = interner.intern_bytes(&other);
        assert!(!o_hit);
        assert!(!Arc::ptr_eq(&a_int, &o_int));

        drop(a_int);
        drop(b_int);
        drop(c_int);
        drop(o_int);
        assert_eq!(interner.sweep_dead(), 2);
        let (_, after_drop_hit) = interner.intern_bytes(&payload);
        assert!(!after_drop_hit);
    }
}
