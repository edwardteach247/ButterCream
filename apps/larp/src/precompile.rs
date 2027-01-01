//! Multiprocess LPT pipeline precompiler scheduler & single-ordinal fault
//! isolation (`ShardRun`, `57-larp-more-better` `apps/larp/src/precompile.rs`).
//!
//! Groups pipeline ordinals by primary shader, packs groups across worker
//! processes via Longest-Processing-Time (LPT) bin packing, encodes binary
//! worker manifests (`LARPPCM1`), parses `@pc ` worker progress lines, and
//! tracks in-flight ordinals inside [`ShardRun`] so a worker crash isolates
//! each suspect ordinal one-at-a-time before permanently marking it faulty (or
//! leaving a hung ordinal abandoned for the next run).
//!
//! Connects directly to `larp_hle::precompile` (`larp_gpu::pipeline::precompile`)
//! for parent planning/translation/scope locking/merging and worker D3D12
//! compilation.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

pub(crate) const STARTUP_FAILURES: u32 = 3;
pub(crate) const LINE_PREFIX: &str = "@pc ";
const DEFAULT_RECIPE_TIMEOUT_SECS: u64 = 180;
const FAULT_STALL_TIMEOUT_SECS: u64 = 120;
const PROGRESS_POLL_INTERVAL: Duration = Duration::from_secs(1);
/// Matches `larp_gpu::pipeline::precompile::DEVICE_REMOVED_EXIT_CODE`.
const DEVICE_REMOVED_EXIT_CODE: i32 = 4;
/// Purge exe-owned files in `%LOCALAPPDATA%\AMD\DxcCache` before a fresh AMD
/// compile when their combined size strictly exceeds 4 GiB.
pub(crate) const AMD_DXC_CACHE_PURGE_BYTES: u64 = 4u64 << 30;

/// Returns only the executable basename (never full filesystem path or username)
/// for privacy-safe diagnostics.
pub(crate) fn exe_basename_only(exe: Option<&Path>) -> String {
    exe.and_then(|p| {
        let raw = p.to_string_lossy();
        raw.rsplit(['\\', '/'])
            .next()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    })
    .unwrap_or_else(|| "unknown.exe".to_owned())
}

/// Formats a privacy-safe warning using only the exe basename when an AMD
/// cache lookup or retained-cache teardown observes a 0% hit rate.
pub(crate) fn format_amd_zero_hit_warning(
    exe: Option<&Path>,
    phase: &str,
    selected: usize,
    hits: usize,
) -> Option<String> {
    if selected == 0 || hits > 0 {
        return None;
    }
    let name = exe_basename_only(exe);
    Some(format!(
        "precompile: AMD shader cache {phase} hit 0% hit rate for {name} (0/{selected} hits)"
    ))
}

/// Matches files/folders inside `%LOCALAPPDATA%\AMD\DxcCache` that are clearly
/// scoped to `exe_stem` so unrelated titles' cached shaders are never deleted.
pub(crate) fn amd_cache_file_owned_by_exe(file_name: &str, exe_stem: &str) -> bool {
    let stem = exe_stem.trim();
    if stem.len() < 3 {
        return false;
    }
    let lower_name = file_name.to_ascii_lowercase();
    let lower_stem = stem.to_ascii_lowercase();
    lower_name == lower_stem
        || lower_name.starts_with(&format!("{lower_stem}."))
        || lower_name.starts_with(&format!("{lower_stem}_"))
        || lower_name.starts_with(&format!("{lower_stem}-"))
}

/// Returns `true` if another process (excluding `self_pid` and direct
/// `parent_pid`, such as `auto::maybe_run`) shares `exe_basename`.
pub(crate) fn has_other_instance(
    entries: &[(u32, String)],
    self_pid: u32,
    parent_pid: u32,
    exe_basename: &str,
) -> bool {
    if exe_basename.is_empty() {
        return false;
    }
    entries.iter().any(|(pid, name)| {
        *pid != self_pid && *pid != parent_pid && name.eq_ignore_ascii_case(exe_basename)
    })
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Removes exe-owned entries inside `cache_dir` when their total size strictly
/// exceeds `threshold_bytes` and no other game instance is open.
pub(crate) fn maybe_purge_amd_dxc_cache_with_threshold(
    cache_dir: &Path,
    exe: Option<&Path>,
    other_instance_open: bool,
    threshold_bytes: u64,
) -> (u64, usize) {
    let exe_name = exe_basename_only(exe);
    if other_instance_open {
        tracing::info!(
            exe = %exe_name,
            "precompile: skipping AMD DxcCache >4 GiB purge because another game instance is open"
        );
        return (0, 0);
    }
    let exe_stem = exe_name
        .rsplit_once('.')
        .map_or(exe_name.as_str(), |(stem, _)| stem);
    let Ok(rd) = std::fs::read_dir(cache_dir) else {
        return (0, 0);
    };
    let mut owned: Vec<(PathBuf, u64, bool)> = Vec::new();
    let mut total_bytes = 0u64;
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !crate::dxccache::matches_exe_parc(&name, &exe_name)
            && !amd_cache_file_owned_by_exe(&name, exe_stem)
        {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        if !is_dir && crate::dxccache::is_file_locked(&path) {
            continue;
        }
        let size = if is_dir {
            dir_size_bytes(&path)
        } else {
            meta.len()
        };
        total_bytes = total_bytes.saturating_add(size);
        owned.push((path, size, is_dir));
    }
    if total_bytes <= threshold_bytes {
        return (0, 0);
    }
    let mut removed_bytes = 0u64;
    let mut removed_count = 0usize;
    for (path, size, is_dir) in owned {
        let res = if is_dir {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
        if res.is_ok() {
            removed_bytes = removed_bytes.saturating_add(size);
            removed_count += 1;
        }
    }
    tracing::warn!(
        exe = %exe_name,
        found_mib = total_bytes >> 20,
        removed_mib = removed_bytes >> 20,
        removed_count,
        "precompile: purged oversized (>4 GiB) exe-owned AMD DxcCache entries before fresh compile"
    );
    (removed_bytes, removed_count)
}

#[cfg(windows)]
fn primary_gpu_is_amd() -> bool {
    use std::sync::OnceLock;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter3, IDXGIFactory6,
    };
    const AMD_VENDOR_ID: u32 = 0x1002;
    static IS_AMD: OnceLock<bool> = OnceLock::new();
    *IS_AMD.get_or_init(|| unsafe {
        let Ok(factory): std::result::Result<IDXGIFactory6, _> =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
        else {
            return false;
        };
        let mut index = 0u32;
        while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(
            index,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        ) {
            index += 1;
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            return desc.VendorId == AMD_VENDOR_ID;
        }
        false
    })
}

#[cfg(not(windows))]
fn primary_gpu_is_amd() -> bool {
    false
}

#[cfg(windows)]
pub(crate) fn other_game_instance_open(exe: Option<&Path>) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;

    #[repr(C)]
    #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
    struct PROCESSENTRY32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<PROCESSENTRY32W>() == 568);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> HANDLE;
        fn Process32FirstW(h_snapshot: HANDLE, lppe: *mut PROCESSENTRY32W) -> i32;
        fn Process32NextW(h_snapshot: HANDLE, lppe: *mut PROCESSENTRY32W) -> i32;
    }

    let self_pid = std::process::id();
    let exe_name = exe_basename_only(exe);
    // SAFETY: read-only process snapshot; handle closed before returning.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snap == INVALID_HANDLE_VALUE {
        // Fail safe: if process enumeration fails, assume another instance may be open.
        return true;
    }
    // SAFETY: zeroed is a valid PROCESSENTRY32W; `dw_size` is initialized below.
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dw_size = std::mem::size_of::<PROCESSENTRY32W>() as u32;
    let mut entries: Vec<(u32, String)> = Vec::new();
    let mut parent_pid = 0u32;
    // SAFETY: `snap` is open and `entry` is initialized with its exact size.
    let mut ok = unsafe { Process32FirstW(snap, &mut entry) } != 0;
    while ok {
        let len = entry
            .sz_exe_file
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(entry.sz_exe_file.len());
        let name = String::from_utf16_lossy(&entry.sz_exe_file[..len]);
        if entry.th32_process_id == self_pid {
            // Exclude direct parent when spawned by `auto::maybe_run` before D3D12 init.
            parent_pid = entry.th32_parent_process_id;
        }
        entries.push((entry.th32_process_id, name));
        // SAFETY: as above.
        ok = unsafe { Process32NextW(snap, &mut entry) } != 0;
    }
    // SAFETY: we opened `snap`.
    unsafe { CloseHandle(snap) };
    has_other_instance(&entries, self_pid, parent_pid, &exe_name)
}

#[cfg(not(windows))]
pub(crate) fn other_game_instance_open(_exe: Option<&Path>) -> bool {
    false
}

/// Identifies an AMD shader-compiler / device refusal exit requiring worker
/// throttling and batch requeue.
pub(crate) fn is_amd_device_refusal(
    is_amd: bool,
    exit_code: Option<i32>,
    saw_end: bool,
    in_flight_empty: bool,
    progressed: bool,
) -> bool {
    is_amd
        && !saw_end
        && (exit_code == Some(DEVICE_REMOVED_EXIT_CODE)
            || (in_flight_empty && !progressed && matches!(exit_code, Some(c) if c != 0)))
}

/// Allows one solo retry of an isolated crashed/hung ordinal before poisoning
/// `precompile-poisoned.txt` or permanently abandoning it.
pub(crate) fn should_retry_solo_before_poison(retried: &mut HashSet<u32>, ordinal: u32) -> bool {
    retried.insert(ordinal)
}

/// Returns `Err` if any pipeline ordinals remain uncompiled or shader
/// translations failed.
pub(crate) fn check_uncompiled_ordinals(
    total: usize,
    completed: usize,
    translate_failed: usize,
) -> Result<()> {
    let uncompiled = total.saturating_sub(completed);
    if uncompiled > 0 || translate_failed > 0 {
        bail!(
            "precompile: {uncompiled} pipeline ordinal(s) remain uncompiled ({translate_failed} shader translation failure(s))"
        );
    }
    Ok(())
}

/// Admission gate for concurrent compiler shard processes so AMD device
/// refusal can decrement the live worker cap cleanly down to `1`.
pub(crate) struct WorkerPool {
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

pub(crate) struct WorkerSlot<'a>(&'a WorkerPool);

impl WorkerPool {
    pub(crate) fn new(initial_cap: usize) -> Self {
        Self {
            state: Mutex::new((initial_cap.max(1), 0)),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn acquire(&self) -> WorkerSlot<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.1 >= st.0 {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.1 += 1;
        WorkerSlot(self)
    }

    pub(crate) fn decrement_cap(&self) -> usize {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 > 1 {
            st.0 -= 1;
            self.cv.notify_all();
        }
        st.0
    }

    #[cfg(test)]
    pub(crate) fn cap(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0
    }
}

impl Drop for WorkerSlot<'_> {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        self.0.cv.notify_all();
    }
}

#[cfg(windows)]
mod shard_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE};

    pub(super) const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    pub(super) const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
    pub(super) struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        pub(super) per_process_user_time_limit: i64,
        pub(super) per_job_user_time_limit: i64,
        pub(super) limit_flags: u32,
        pub(super) minimum_working_set_size: usize,
        pub(super) maximum_working_set_size: usize,
        pub(super) active_process_limit: u32,
        pub(super) affinity: usize,
        pub(super) priority_class: u32,
        pub(super) scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
    pub(super) struct IO_COUNTERS {
        pub(super) read_operation_count: u64,
        pub(super) write_operation_count: u64,
        pub(super) other_operation_count: u64,
        pub(super) read_transfer_count: u64,
        pub(super) write_transfer_count: u64,
        pub(super) other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
    pub(super) struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        pub(super) basic_limit_information: JOBOBJECT_BASIC_LIMIT_INFORMATION,
        pub(super) io_info: IO_COUNTERS,
        pub(super) process_memory_limit: usize,
        pub(super) job_memory_limit: usize,
        pub(super) peak_process_memory_used: usize,
        pub(super) peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> HANDLE;
        fn SetInformationJobObject(
            h_job: HANDLE,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: HANDLE, h_process: HANDLE) -> i32;
    }

    /// Anonymous Win32 Job Object configured with
    /// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so parent crashes or Ctrl-C never
    /// orphan compiler shard processes.
    pub(super) struct ShardJob(HANDLE);

    // SAFETY: Win32 kernel job handles are safe to share across threads for
    // `AssignProcessToJobObject`, and `Drop` runs once after `thread::scope`.
    unsafe impl Send for ShardJob {}
    unsafe impl Sync for ShardJob {}

    impl ShardJob {
        pub(super) fn new() -> Option<Self> {
            // SAFETY: anonymous job object with default security attributes.
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if handle.is_null() {
                let err = unsafe { GetLastError() };
                tracing::warn!(
                    error = err,
                    "precompile: CreateJobObjectW failed; continuing without kill-on-close job"
                );
                return None;
            }
            // SAFETY: all-integer `#[repr(C)]` struct; zeroed is valid.
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: valid handle and initialized struct matching Win32 ABI size.
            let ok = unsafe {
                SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw const info).cast(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                tracing::warn!(
                    error = err,
                    "precompile: SetInformationJobObject failed; continuing without kill-on-close job"
                );
                unsafe { CloseHandle(handle) };
                return None;
            }
            Some(Self(handle))
        }

        pub(super) fn assign(&self, child: &Child, tag: &str) {
            let process = child.as_raw_handle() as HANDLE;
            // SAFETY: both kernel handles are valid and owned while `child` is live.
            let ok = unsafe { AssignProcessToJobObject(self.0, process) };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                // Graceful handling for nested-job / restricted-job environments on Windows.
                tracing::warn!(
                    shard = %tag,
                    error = err,
                    "precompile: AssignProcessToJobObject failed (nested job?); continuing"
                );
            }
        }
    }

    impl Drop for ShardJob {
        fn drop(&mut self) {
            // SAFETY: owned job handle closed once on drop.
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(not(windows))]
mod shard_job {
    use std::process::Child;

    pub(super) struct ShardJob;

    impl ShardJob {
        pub(super) fn new() -> Option<Self> {
            None
        }

        pub(super) fn assign(&self, _child: &Child, _tag: &str) {}
    }
}

/// Tracks stalled-tail idle time across worker progress updates (`W15E-1`,
/// `102-radeonturbo` `399845c`), resetting the timer whenever `(done, queued)`
/// changes so remaining workers blocked after an AMD compiler fault time out cleanly.
pub(crate) struct ProgressWatch {
    previous: (u64, u64),
    last_progress: Instant,
}

impl ProgressWatch {
    pub(crate) fn new(now: Instant, done: u64, queued: u64) -> Self {
        Self {
            previous: (done, queued),
            last_progress: now,
        }
    }

    pub(crate) fn observe(&mut self, now: Instant, done: u64, queued: u64) -> Duration {
        if self.previous != (done, queued) {
            self.previous = (done, queued);
            self.last_progress = now;
        }
        now.saturating_duration_since(self.last_progress)
    }
}

pub(crate) fn progress_stalled(
    in_flight: usize,
    idle: Duration,
    fault_seen: bool,
    idle_limit: Duration,
    fault_limit: Duration,
) -> bool {
    in_flight > 0 && idle >= if fault_seen { fault_limit } else { idle_limit }
}
/// Maximum recipes compiled per `larp_hle::precompile::work` call inside a single
/// worker process so resolved shader/job/marker buffers and pending offline blob
/// writes are dropped and flushed between chunks instead of accumulating across
/// the full shard.
const WORKER_BATCH_SIZE: usize = 2048;
const STAMP_PREFIX: &str = "v3";
const STAMP_FILE: &str = "precompiled-current.stamp";
const FAST_STAMP_FILE: &str = "translated-current.stamp";
const STAMP_DOMAIN: &[u8] = b"larp-precompile-stamp-v3\0";

/// Offline precompile work tier (`NS3-7.2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum PrepareMode {
    /// Translate shaders and compile D3D12 driver PSOs via LPT worker processes.
    #[default]
    Full,
    /// Translate missing shaders and quad variants into the disk shader cache
    /// only, skipping LPT driver PSO worker bake, marker merge, and tail rewarm.
    Fast,
}

impl PrepareMode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Fast => "fast",
        }
    }
}

/// Parent-side `larp precompile` options.
#[derive(Clone, Debug)]
pub(crate) struct Options {
    pub(crate) used_only: bool,
    pub(crate) if_needed: bool,
    pub(crate) check: bool,
    pub(crate) exact: bool,
    pub(crate) prepare_mode: PrepareMode,
    pub(crate) progress: bool,
    pub(crate) procs: Option<usize>,
    pub(crate) threads: Option<usize>,
    pub(crate) limit: Option<usize>,
    pub(crate) keep_disk_cache: bool,
    pub(crate) timeout_secs: Option<u64>,
}

/// Hidden child-worker `larp precompile --worker-manifest ...` options.
#[derive(Clone, Debug)]
pub(crate) struct WorkerOptions {
    pub(crate) manifest: PathBuf,
    pub(crate) shard: String,
    pub(crate) threads: usize,
    pub(crate) pipelines: PathBuf,
    pub(crate) keep_disk_cache: bool,
}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: zeroed struct with `dwLength` initialized.
    let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys.div_ceil(1 << 30))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

/// Runs a single precompile worker child process, compiling the ordinals from
/// `opts.manifest` in bounded batches and emitting `@pc ` line-protocol events
/// to stdout.
pub(crate) fn run_worker(opts: WorkerOptions) -> Result<()> {
    // Prevent headless precompile worker processes from being parked on E-cores
    // under Windows 11 EcoQoS (`FN2-P0.6`).
    let _ = larp_hle::runtime::disable_power_throttling();
    larp_hle::precompile::set_expected_sdk_version(
        crate::agility::D3D12SDKVersion.load(Ordering::Relaxed),
    );
    let cfg = larp_core::Config::load()?;
    let shaders_dir = cfg.cache_subdir("shaders")?;
    // Configure `pipelines` BEFORE `use_shader_cache` so `OnceLock` keeps `opts.pipelines`.
    larp_hle::modules::d3d12x::use_pipeline_cache(opts.pipelines.clone());
    larp_hle::modules::d3d12x::use_shader_cache(shaders_dir);
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;

    let bytes = std::fs::read(&opts.manifest)
        .with_context(|| format!("reading worker manifest {}", opts.manifest.display()))?;
    let mut ordinals = decode_manifest(&bytes)
        .ok_or_else(|| anyhow::anyhow!("damaged precompile manifest {}", opts.manifest.display()))?;
    drop(bytes);

    let total_batches = ordinals.len().div_ceil(WORKER_BATCH_SIZE).max(1);
    let mut failed_writes = 0u64;
    for batch_idx in 0..total_batches {
        let take = ordinals.len().min(WORKER_BATCH_SIZE);
        let mut chunk: Vec<u32> = ordinals.drain(..take).collect();
        ordinals.shrink_to_fit();
        let shard_tag = worker_batch_tag(&opts.shard, batch_idx, total_batches);
        let worker = larp_hle::precompile::Worker {
            pipelines: &opts.pipelines,
            shard: &shard_tag,
            threads: opts.threads.max(1),
            disable_disk_cache: !opts.keep_disk_cache && batch_idx == 0,
        };
        let summary = larp_hle::precompile::work(&worker, &chunk, &|event| {
            let line = larp_hle::precompile::format_event(&event);
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        })
        .map_err(anyhow::Error::msg)?;
        failed_writes = failed_writes.saturating_add(summary.failed_writes);
        chunk.clear();
        chunk.shrink_to_fit();
    }
    ordinals.clear();
    ordinals.shrink_to_fit();

    if failed_writes > 0 {
        bail!(
            "precompile worker shard {} failed to publish {} marker write(s)",
            opts.shard,
            failed_writes
        );
    }

    let mut out = std::io::stdout().lock();
    writeln!(out, "@pc end ok")?;
    out.flush()?;
    Ok(())
}

/// Runs the parent multiprocess LPT precompile orchestrator (`Command::Precompile`).
pub(crate) fn run(opts: Options) -> Result<()> {
    // Prevent headless precompile parent process from being parked on E-cores
    // under Windows 11 EcoQoS (`FN2-P0.6`).
    let _ = larp_hle::runtime::disable_power_throttling();
    larp_hle::precompile::set_expected_sdk_version(
        crate::agility::D3D12SDKVersion.load(Ordering::Relaxed),
    );
    let cfg = larp_core::Config::load()?;
    let shaders_dir = cfg.cache_subdir("shaders")?;
    let pipelines_dir = crate::run::resolve_pipelines_dir(&cfg, &shaders_dir);
    let probed_scope = larp_hle::precompile::probe_scope(&pipelines_dir);
    let probed_scope_name = probed_scope
        .as_deref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned());
    let (_, replace_digest_hex) = crate::shader::replace_digest();
    let probed_stamp = compute_stamp_components(
        env!("BC_BUILD_ID"),
        larp_shader::SOURCES,
        larp_shader::SCOPED_DIGESTS,
        larp_shader::RULES_TABLES_DIGEST,
        larp_shader::emit::amd::source(),
        &pipelines_dir,
        probed_scope_name.as_deref(),
        &replace_digest_hex,
        std::env::vars_os(),
    );
    let stamp = shaders_dir.join(STAMP_FILE);
    let fast_stamp = shaders_dir.join(FAST_STAMP_FILE);
    let prev_stamp_text = std::fs::read_to_string(&stamp).ok();
    let prev_fast_stamp_text = (opts.prepare_mode == PrepareMode::Fast)
        .then(|| std::fs::read_to_string(&fast_stamp).ok())
        .flatten();
    let mode_str = if opts.used_only { "used" } else { "all" };
    let prepare_str = opts.prepare_mode.as_str();
    let probed_cache_present = probed_scope
        .as_deref()
        .is_some_and(larp_hle::precompile::scope_has_cache);
    if opts.limit.is_none()
        && !opts.exact
        && let Some((warm_tier, warm_text)) = select_warm_stamp(
            opts.prepare_mode,
            prev_stamp_text.as_deref(),
            probed_cache_present,
            prev_fast_stamp_text.as_deref(),
            &probed_stamp.digest,
            opts.used_only,
        )
    {
        let (total, listed) = parse_stamp_counts(warm_text);
        if opts.check {
            println!(
                "PRECOMPILE_CHECK listed={listed} selected={total} cached={total} to_compile=0 unresolved=0 needs_rebuild=false mode={mode_str} prepare_mode={prepare_str} fast_stamp=true reasons=none"
            );
            let _ = std::io::stdout().flush();
            return Ok(());
        }
        if opts.if_needed {
            if opts.progress {
                println!("progress 1/1 up-to-date 100");
                let _ = std::io::stdout().flush();
            }
            println!(
                "precompile: cache already warm for build {} ({}, mode={mode_str}, prepare_mode={prepare_str}, stamp={warm_tier})",
                env!("BC_BUILD_ID"),
                &probed_stamp.digest[..12]
            );
            let _ = std::io::stdout().flush();
            return Ok(());
        }
    }

    if !opts.check && opts.progress {
        println!("progress 0/1 checking 0");
        let _ = std::io::stdout().flush();
    }

    // Configure `pipelines` BEFORE `use_shader_cache` so `OnceLock` keeps `LARP_PIPELINE_CACHE_DIR`.
    larp_hle::modules::d3d12x::use_pipeline_cache(pipelines_dir.clone());
    larp_hle::modules::d3d12x::use_shader_cache(shaders_dir);
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;

    let started = Instant::now();
    // Always lock, read, and merge the EXACT active scope workers write into (`sdk<N>[-compatXX]`).
    let scope = larp_hle::precompile::active_scope(&pipelines_dir).map_err(anyhow::Error::msg)?;
    let scope_name = scope.file_name().map(|n| n.to_string_lossy().into_owned());
    let stamp_inputs = compute_stamp_components(
        env!("BC_BUILD_ID"),
        larp_shader::SOURCES,
        larp_shader::SCOPED_DIGESTS,
        larp_shader::RULES_TABLES_DIGEST,
        larp_shader::emit::amd::source(),
        &pipelines_dir,
        scope_name.as_deref(),
        &replace_digest_hex,
        std::env::vars_os(),
    );
    let mut reasons = if opts.prepare_mode == PrepareMode::Fast && prev_fast_stamp_text.is_some() {
        diff_stamp_reasons_for(
            prev_fast_stamp_text.as_deref(),
            &stamp_inputs,
            opts.used_only,
            PrepareMode::Fast,
        )
    } else {
        diff_stamp_reasons_for(
            prev_stamp_text.as_deref(),
            &stamp_inputs,
            opts.used_only,
            opts.prepare_mode,
        )
    };
    if opts.exact && !reasons.iter().any(|r| r == "forced_exact") {
        reasons.push("forced_exact".to_owned());
    }
    if opts.prepare_mode == PrepareMode::Full
        && !probed_cache_present
        && !larp_hle::precompile::scope_has_cache(&scope)
        && !reasons.iter().any(|r| r == "cache_empty")
    {
        reasons.push("cache_empty".to_owned());
    }
    let hold = larp_hle::precompile::hold_scope(&scope).map_err(anyhow::Error::msg)?;
    let plan = larp_hle::precompile::plan(opts.used_only, opts.limit).map_err(anyhow::Error::msg)?;
    if plan.listed == 0 {
        if opts.check {
            println!(
                "PRECOMPILE_CHECK listed=0 selected=0 cached=0 to_compile=0 unresolved=0 needs_rebuild=false mode={mode_str} prepare_mode={prepare_str} fast_stamp=false reasons=no_catalog"
            );
            let _ = std::io::stdout().flush();
            return Ok(());
        }
        bail!("no recorded pipeline catalog; launch the title once to collect its pipeline recipes");
    }

    let compiled = hold.compiled(&plan).map_err(anyhow::Error::msg)?;
    let poison_state = poison::enabled().then(|| poison::PoisonState::open_in(&scope));
    let mut poison_skipped = 0usize;
    let todo_indices: Vec<usize> = compiled
        .iter()
        .enumerate()
        .filter_map(|(i, &done)| {
            if done {
                return None;
            }
            if poison_state
                .as_ref()
                .is_some_and(|p| p.is_poisoned(&plan.records[i].key))
            {
                poison_skipped += 1;
                return None;
            }
            Some(i)
        })
        .collect();
    if let Some(p) = poison_state.as_ref() {
        tracing::info!(
            poison_loaded = p.loaded_count(),
            poison_promoted = p.promoted_count(),
            poison_skipped,
            "precompile: crash-poison guard status (LARP_PRECOMPILE_POISON_GUARD)"
        );
        if poison_skipped > 0 {
            println!(
                "precompile     poison_guard: skipped {poison_skipped} quarantined pipeline(s) (loaded={}, promoted={})",
                p.loaded_count(),
                p.promoted_count()
            );
            let _ = std::io::stdout().flush();
        }
    }
    let total = plan.records.len();
    let already = total.saturating_sub(todo_indices.len());
    if !todo_indices.is_empty() && reasons.is_empty() {
        reasons.push("markers_missing".to_owned());
    }
    let reasons_str = if reasons.is_empty() {
        "none".to_owned()
    } else {
        reasons.join(",")
    };
    if opts.check {
        let to_compile = todo_indices.len();
        let needs_rebuild = to_compile > 0;
        println!(
            "PRECOMPILE_CHECK listed={} selected={} cached={} to_compile={} unresolved={} needs_rebuild={} mode={} prepare_mode={} fast_stamp=false reasons={}",
            plan.listed, total, already, to_compile, plan.unresolved, needs_rebuild, mode_str, prepare_str, reasons_str
        );
        let _ = std::io::stdout().flush();
        return Ok(());
    }
    println!(
        "precompile     {} listed, {} selected ({} cached, {} to compile, {} unresolved) prepare_mode={} reasons={}",
        plan.listed,
        total,
        already,
        todo_indices.len(),
        plan.unresolved,
        prepare_str,
        reasons_str
    );
    let _ = std::io::stdout().flush();

    let own_exe = std::env::current_exe().ok();
    let is_amd = primary_gpu_is_amd();
    if is_amd
        && !opts.check
        && (probed_cache_present || larp_hle::precompile::scope_has_cache(&scope))
        && let Some(msg) = format_amd_zero_hit_warning(own_exe.as_deref(), "lookup", total, already)
    {
        tracing::warn!("{msg}");
        eprintln!("{msg}");
    }
    if todo_indices.is_empty() {
        if opts.prepare_mode == PrepareMode::Fast {
            if opts.limit.is_none() {
                write_fast_stamp(&fast_stamp, &stamp_inputs, opts.used_only, total, plan.listed);
            }
            if opts.progress {
                println!("progress {total}/{total} done 100");
                let _ = std::io::stdout().flush();
            }
            println!(
                "precompile: fast translate-only skipped (all {total} pipelines already cached, {:.1}s)",
                started.elapsed().as_secs_f64()
            );
            let _ = std::io::stdout().flush();
            return Ok(());
        }
        if opts.progress {
            println!("progress {total}/{total} merging 99");
            let _ = std::io::stdout().flush();
        }
        let merged = hold.merge().map_err(anyhow::Error::msg)?;
        verdict(&[], &[], merged.unmerged_shards)?;
        if opts.limit.is_none() {
            write_stamp(&stamp, &stamp_inputs, opts.used_only, total, plan.listed);
        }
        driver_blobs::record_outcome(&pipelines_dir, own_exe.as_deref(), opts.used_only, Ok(()));
        if opts.progress {
            println!("progress {total}/{total} done 100");
            let _ = std::io::stdout().flush();
        }
        println!(
            "precompile: all {total} pipelines already cached ({:.1}s)",
            started.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
        return Ok(());
    }

    let logical = larp_hle::cpus::usable();
    let ram_gib = total_ram_gib();
    // Track consecutive interrupted foreground compiles (`A-24`, `47-clancy-larp 32016cb2`).
    let interrupt_cap = if !opts.check && opts.limit.is_none() {
        begin_compiling_marker(&pipelines_dir, logical)
    } else {
        None
    };
    let auto_cap = interrupt_cap.filter(|_| opts.procs.is_none() && opts.threads.is_none());
    let mut t_threads = translate_threads(logical, ram_gib);
    if let Some(cap) = auto_cap {
        t_threads = t_threads.min(cap);
        tracing::warn!(
            cap,
            "precompile: previous 2 foreground compiles were interrupted; capping worker threads ({COMPILING_MARKER_FILE})"
        );
        println!(
            "precompile     safe cap: previous foreground compiles were interrupted; limiting to {cap} thread(s)"
        );
        let _ = std::io::stdout().flush();
    }
    if opts.progress {
        let pct = if total > 0 { (already * 100) / total } else { 0 };
        println!("progress {already}/{total} translating {pct}");
    }
    println!(
        "precompile     translating uncached shaders for {} pipeline(s) on {t_threads} threads...",
        todo_indices.len()
    );
    let _ = std::io::stdout().flush();
    let tr = plan
        .translate(&todo_indices, t_threads)
        .map_err(anyhow::Error::msg)?;
    println!(
        "precompile     translated {}/{} unique shaders ({} quad variants, {} failed) on {t_threads} threads in {:.1}s",
        tr.translated,
        tr.shaders,
        tr.quad_variants,
        tr.failed,
        started.elapsed().as_secs_f64()
    );
    {
        let (flm3_guards, flm3_fmads) = larp_shader::emit::flm3_stage0_stats();
        let (sm120_picks, use_recompute) = larp_shader::emit::b2_blackwell_stage0_stats();
        let (wavec_barriers, wavec_lds, cbuffer_rows_fused, loop_guard_breaks) =
            larp_shader::emit::wavec_ir_stage0_stats();
        let bvh = larp_shader::emit::bvh_lift_stats();
        println!(
            "precompile     stage0 wave_b: flm3_guards={flm3_guards} flm3_fmads={flm3_fmads} sm120_picks={sm120_picks} use_recompute={use_recompute} wavec_barriers={wavec_barriers} wavec_lds={wavec_lds} cbuffer_rows_fused={cbuffer_rows_fused} loop_guard_breaks={loop_guard_breaks} bvh_lifted={}",
            bvh.lifted
        );
    }
    let _ = std::io::stdout().flush();

    if opts.prepare_mode == PrepareMode::Fast {
        // Translate-only tier (`NS3-7.2`): skip LPT driver PSO workers,
        // `hold.merge()`, `driver_blobs::record_outcome()`, tail rewarm, and
        // `precompiled-current.stamp`; record only `translated-current.stamp`.
        if opts.limit.is_none() {
            if tr.failed == 0 {
                write_fast_stamp(&fast_stamp, &stamp_inputs, opts.used_only, total, plan.listed);
                clear_compiling_marker(&pipelines_dir);
            } else {
                tracing::warn!(
                    failed = tr.failed,
                    shaders = tr.shaders,
                    "precompile: refusing to stamp translated-current.stamp; next start will retry"
                );
            }
        }
        if opts.progress && tr.failed == 0 {
            println!("progress {total}/{total} done 100");
            let _ = std::io::stdout().flush();
        }
        println!(
            "precompile: fast translate-only complete ({}/{} shaders, {} quad variants, {} failed, {} cached, {} poison-skipped) in {:.1}s (driver PSO bake skipped)",
            tr.translated,
            tr.shaders,
            tr.quad_variants,
            tr.failed,
            already,
            poison_skipped,
            started.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
        if tr.failed > 0 {
            bail!("precompile: {} shader translation(s) failed in fast mode", tr.failed);
        }
        return Ok(());
    }

    if is_amd
        && let Some(local_appdata) = std::env::var_os("LOCALAPPDATA")
    {
        let amd_root = PathBuf::from(local_appdata).join("AMD");
        let amd_dxc_cache = amd_root.join("DxcCache");
        let amd_dx_cache = amd_root.join("DxCache");
        // Diagnostic only (`WL30-A07b`): warn on broken junctions/symlinks without touching them.
        for cache_dir in [&amd_dxc_cache, &amd_dx_cache] {
            if let Ok(sym) = std::fs::symlink_metadata(cache_dir) {
                #[cfg(windows)]
                let is_reparse = {
                    use std::os::windows::fs::MetadataExt;
                    (sym.file_attributes() & 0x0400) != 0
                };
                #[cfg(not(windows))]
                let is_reparse = sym.file_type().is_symlink();
                if is_reparse && std::fs::metadata(cache_dir).is_err() {
                    tracing::warn!(
                        path = %cache_dir.display(),
                        "precompile: AMD shader cache directory is a broken junction/symlink"
                    );
                }
            }
        }
        let other_open = other_game_instance_open(own_exe.as_deref());
        let _ = maybe_purge_amd_dxc_cache_with_threshold(
            &amd_dxc_cache,
            own_exe.as_deref(),
            other_open,
            AMD_DXC_CACHE_PURGE_BYTES,
        );
    }

    let (def_procs, def_threads) = default_split(logical, ram_gib);
    let (def_procs, def_threads) = match auto_cap {
        Some(cap) => apply_interrupt_cap(def_procs, def_threads, cap),
        None => (def_procs, def_threads),
    };
    let procs = opts.procs.unwrap_or(def_procs).clamp(1, todo_indices.len().max(1));
    let worker_threads = opts.threads.unwrap_or(def_threads).max(1);
    let recipe_timeout = Duration::from_secs(opts.timeout_secs.unwrap_or(DEFAULT_RECIPE_TIMEOUT_SECS).max(5));

    let by_ordinal: HashMap<u32, usize> = plan
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.ordinal, i))
        .collect();
    let groups = group_by_primary(todo_indices.iter().map(|&i| {
        let r = &plan.records[i];
        (r.ordinal, r.primary.as_str(), r.weight)
    }));
    let packed: Vec<Vec<u32>> = lpt_pack(groups, procs)
        .into_iter()
        .map(|(_, ordinals)| ordinals)
        .filter(|o| !o.is_empty())
        .collect();
    println!(
        "precompile     dispatching {} recipes across {} worker process(es) x {} thread(s) (keep_disk_cache={})",
        todo_indices.len(),
        packed.len(),
        worker_threads,
        opts.keep_disk_cache
    );
    let _ = std::io::stdout().flush();

    let exe = own_exe
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("precompile: current executable path unavailable"))?;
    let pid = std::process::id();
    let done_count = AtomicUsize::new(already);
    let made_count = AtomicUsize::new(0);
    let driver_loaded_count = AtomicUsize::new(0);
    let faulty_count = AtomicUsize::new(0);
    let transient_oom_count = AtomicU64::new(0);
    let io_err_count = AtomicU64::new(0);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let abandoned: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let last_emit: Mutex<Instant> = Mutex::new(
        Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now),
    );

    let compile_started = Instant::now();
    let emit_progress = |done: usize, force: bool| {
        if !opts.progress {
            return;
        }
        let mut prev = last_emit.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if !force && now.duration_since(*prev) < Duration::from_millis(200) {
            return;
        }
        *prev = now;
        let pct = if total > 0 { (done * 100) / total } else { 100 };
        let elapsed_s = compile_started.elapsed().as_secs_f64();
        let completed_now = done.saturating_sub(already);
        if completed_now >= 4 && done < total && elapsed_s >= 3.0 {
            let rem_s = ((total - done) as f64 * elapsed_s / completed_now as f64).ceil() as u64;
            println!("progress {done}/{total} compiling {pct} eta={rem_s}s");
        } else {
            println!("progress {done}/{total} compiling {pct}");
        }
        let _ = std::io::stdout().flush();
    };
    emit_progress(already, true);

    let poison_ref = poison_state.as_ref();
    let shard_job = shard_job::ShardJob::new();
    let shard_job_ref = shard_job.as_ref();
    let worker_pool = WorkerPool::new(packed.len());
    let worker_pool_ref = &worker_pool;
    let solo_retried: Mutex<HashSet<u32>> = Mutex::new(HashSet::new());
    let solo_retried_ref = &solo_retried;
    std::thread::scope(|s| {
        for (bin, ordinals) in packed.iter().enumerate() {
            let plan = &plan;
            let by_ordinal = &by_ordinal;
            let scope = &scope;
            let pipelines_dir = &pipelines_dir;
            let poison_ref = poison_ref;
            let shard_job_ref = shard_job_ref;
            let worker_pool_ref = worker_pool_ref;
            let solo_retried_ref = solo_retried_ref;
            let done_count = &done_count;
            let made_count = &made_count;
            let driver_loaded_count = &driver_loaded_count;
            let faulty_count = &faulty_count;
            let transient_oom_count = &transient_oom_count;
            let io_err_count = &io_err_count;
            let failures = &failures;
            let abandoned = &abandoned;
            let emit_progress = &emit_progress;

            s.spawn(move || {
                let mut shard_run = ShardRun::new(ordinals.clone());
                let mut attempt = 0u32;
                loop {
                    let (batch, threads, tag) = match shard_run.next() {
                        Next::Finished => break,
                        Next::GaveUp => {
                            failures.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
                                "worker shard {bin} gave up after {STARTUP_FAILURES} startup failures"
                            ));
                            break;
                        }
                        Next::Normal(batch) => {
                            (batch, worker_threads, format!("w{bin}-{pid}-{attempt}"))
                        }
                        Next::Isolated(ordinal) => {
                            (vec![ordinal], 1, format!("w{bin}-iso-{pid}-{attempt}"))
                        }
                    };
                    attempt = attempt.wrapping_add(1);

                    let manifest_path = scope.join(format!("precompile-manifest-{tag}.bin"));
                    let encoded = encode_manifest(&batch);
                    drop(batch);
                    let write_res = std::fs::write(&manifest_path, &encoded);
                    drop(encoded);
                    if let Err(e) = write_res {
                        failures.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
                            "worker shard {bin} could not write manifest: {e}"
                        ));
                        break;
                    }

                    let mut cmd = Command::new(exe);
                    cmd.arg("precompile")
                        .arg("--worker-manifest")
                        .arg(&manifest_path)
                        .arg("--worker-shard")
                        .arg(&tag)
                        .arg("--worker-threads")
                        .arg(threads.to_string())
                        .arg("--worker-pipelines")
                        .arg(pipelines_dir)
                        .stdout(Stdio::piped())
                        .stderr(Stdio::inherit());
                    if !opts.keep_disk_cache {
                        cmd.arg("--no-keep-disk-cache");
                    }

                    let mut inflight_log =
                        poison_ref.and_then(|p| p.open_inflight(&tag));
                    let mut saw_end = false;
                    let mut hung = false;
                    // `W15E-1` (`102-radeonturbo` `399845c`): tighten stalled-tail timeout after
                    // any prior fault/isolation inside this shard (e.g. AMD compiler crash).
                    let fault_seen = !shard_run.faulty().is_empty()
                        || !shard_run.abandoned().is_empty()
                        || matches!(threads, 1 if attempt > 1);
                    let fault_limit = recipe_timeout.min(Duration::from_secs(FAULT_STALL_TIMEOUT_SECS));
                    let worker_slot = worker_pool_ref.acquire();
                    let (success, exit_code) = match cmd.spawn() {
                        Ok(mut child) => {
                            if let Some(job) = shard_job_ref {
                                job.assign(&child, &tag);
                            }
                            let (tx, rx) = mpsc::channel::<String>();
                            let reader = child.stdout.take().map(|stdout| {
                                std::thread::spawn(move || {
                                    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                                        if tx.send(line).is_err() {
                                            break;
                                        }
                                    }
                                })
                            });
                            let mut watch = ProgressWatch::new(Instant::now(), 0, shard_run.in_flight_count() as u64);
                            let mut shard_done = 0u64;
                            loop {
                                match rx.recv_timeout(PROGRESS_POLL_INTERVAL) {
                                    Ok(line) => {
                                        match parse_line(&line) {
                                            Some(Line::Start(ordinal)) => {
                                                shard_run.started(ordinal);
                                                if let (Some(log), Some(&idx)) = (inflight_log.as_mut(), by_ordinal.get(&ordinal)) {
                                                    log.record("+", &plan.records[idx].key);
                                                }
                                            }
                                            Some(Line::Done(ordinal, made, driver_loaded)) => {
                                                if let (Some(log), Some(&idx)) = (inflight_log.as_mut(), by_ordinal.get(&ordinal)) {
                                                    log.record("-", &plan.records[idx].key);
                                                }
                                                shard_run.finished(ordinal, made, driver_loaded);
                                                shard_done = shard_done.saturating_add(1);
                                                if driver_loaded {
                                                    driver_loaded_count.fetch_add(1, Ordering::Relaxed);
                                                } else if made {
                                                    made_count.fetch_add(1, Ordering::Relaxed);
                                                }
                                                let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                                                if opts.progress {
                                                    emit_progress(done, done == total || done % 8 == 0);
                                                }
                                            }
                                            Some(Line::End) => saw_end = true,
                                            Some(Line::DiskCache(info)) => {
                                                tracing::debug!(shard = %tag, %info, "precompile worker dxcache");
                                            }
                                            Some(Line::Scope(path)) => {
                                                tracing::debug!(shard = %tag, scope = %path.display(), "precompile worker scope");
                                            }
                                            Some(Line::Shaders(found, translated)) => {
                                                tracing::debug!(shard = %tag, found, translated, "precompile worker shaders");
                                            }
                                            Some(Line::Eta(took_ms, left_ms)) => {
                                                tracing::debug!(shard = %tag, took_ms, left_ms, "precompile worker calibrated eta");
                                            }
                                            Some(Line::Oom(count)) => {
                                                transient_oom_count.fetch_add(count, Ordering::Relaxed);
                                            }
                                            Some(Line::IoErr(count)) => {
                                                io_err_count.fetch_add(count, Ordering::Relaxed);
                                            }
                                            None => {}
                                        }
                                        // Reset stalled-tail clock whenever worker progress or active queue changes.
                                        let _ = watch.observe(
                                            Instant::now(),
                                            shard_done,
                                            shard_run.in_flight_count() as u64,
                                        );
                                    }
                                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                                    Err(mpsc::RecvTimeoutError::Timeout) => {
                                        let idle = watch.observe(
                                            Instant::now(),
                                            shard_done,
                                            shard_run.in_flight_count() as u64,
                                        );
                                        let in_flight = shard_run.in_flight_count();
                                        let limit = if fault_seen { fault_limit } else { recipe_timeout };
                                        if progress_stalled(in_flight, idle, fault_seen, recipe_timeout, fault_limit)
                                            || (in_flight == 0 && idle >= limit)
                                        {
                                            hung = true;
                                            tracing::warn!(
                                                shard = %tag,
                                                idle_s = idle.as_secs(),
                                                fault_seen,
                                                in_flight,
                                                timeout_s = limit.as_secs(),
                                                "precompile worker timed out; terminating"
                                            );
                                            let _ = child.kill();
                                            break;
                                        }
                                    }
                                }
                            }
                            let (ok, code) = match child.wait() {
                                Ok(st) => (st.success(), st.code()),
                                Err(_) => (false, None),
                            };
                            if let Some(handle) = reader {
                                let _ = handle.join();
                            }
                            (ok, code)
                        }
                        Err(e) => {
                            tracing::warn!(shard = %tag, error = %e, "precompile worker failed to spawn");
                            (false, None)
                        }
                    };
                    drop(worker_slot);
                    let _ = std::fs::remove_file(&manifest_path);

                    let in_flight_empty = !shard_run.in_flight();
                    let progressed_before_exit = shard_run.progressed();
                    let device_refusal = !hung
                        && is_amd_device_refusal(
                            is_amd,
                            exit_code,
                            saw_end,
                            in_flight_empty,
                            progressed_before_exit,
                        );
                    if device_refusal {
                        let new_cap = worker_pool_ref.decrement_cap();
                        tracing::warn!(
                            shard = %tag,
                            exit_code = ?exit_code,
                            new_cap,
                            "precompile: AMD device refusal; decremented active worker cap and requeuing"
                        );
                    }
                    let exit = exit_of(success, saw_end, hung, shard_run.in_flight());
                    let mut exited = shard_run.exited_with_options(exit, device_refusal);
                    if !exited.requeued.is_empty() {
                        let req_made = exited.requeued.iter().filter(|(_, m, d)| *m && !*d).count();
                        let req_drv = exited.requeued.iter().filter(|(_, _, d)| *d).count();
                        done_count.fetch_sub(exited.requeued.len(), Ordering::Relaxed);
                        made_count.fetch_sub(req_made, Ordering::Relaxed);
                        driver_loaded_count.fetch_sub(req_drv, Ordering::Relaxed);
                    }
                    if let Some(log) = inflight_log.take() {
                        log.finish_and_remove();
                    }
                    for ord in exited.abandoned.drain(..) {
                        let retry = should_retry_solo_before_poison(
                            &mut solo_retried_ref.lock().unwrap_or_else(|e| e.into_inner()),
                            ord,
                        );
                        if retry {
                            tracing::info!(
                                shard = %tag,
                                ordinal = ord,
                                "precompile: retrying isolated hung ordinal once alone before abandoning"
                            );
                            shard_run.requeue_solo(ord);
                        } else {
                            tracing::warn!(
                                shard = %tag,
                                ordinal = ord,
                                "precompile: isolated ordinal hung again after solo retry; leaving abandoned"
                            );
                        }
                    }
                    let mut final_faulty = Vec::new();
                    for ord in exited.faulty.drain(..) {
                        let retry = should_retry_solo_before_poison(
                            &mut solo_retried_ref.lock().unwrap_or_else(|e| e.into_inner()),
                            ord,
                        );
                        if retry {
                            tracing::info!(
                                shard = %tag,
                                ordinal = ord,
                                "precompile: retrying isolated crashed ordinal once alone before poisoning"
                            );
                            shard_run.requeue_solo(ord);
                        } else {
                            final_faulty.push(ord);
                        }
                    }
                    if !final_faulty.is_empty() {
                        let faulty_records: Vec<&larp_hle::precompile::Planned> = final_faulty
                            .iter()
                            .filter_map(|o| by_ordinal.get(o).and_then(|&idx| plan.records.get(idx)))
                            .collect();
                        if !faulty_records.is_empty() {
                            if let Some(p) = poison_ref {
                                let keys: Vec<String> = faulty_records.iter().map(|r| r.key.clone()).collect();
                                p.promote_keys(&keys);
                            }
                            let faulty_tag = format!("faulty-{tag}");
                            if let Err(e) =
                                larp_hle::precompile::mark_faulty(scope, &faulty_tag, &faulty_records)
                            {
                                failures.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
                                    "could not mark faulty ordinals {:?}: {e}",
                                    final_faulty
                                ));
                            } else {
                                faulty_count.fetch_add(faulty_records.len(), Ordering::Relaxed);
                                done_count.fetch_add(faulty_records.len(), Ordering::Relaxed);
                            }
                        }
                    }
                }
                if !shard_run.faulty().is_empty() {
                    tracing::warn!(
                        bin,
                        faulty = ?shard_run.faulty(),
                        "precompile shard isolated and skipped faulty recipe(s)"
                    );
                }
                if !shard_run.abandoned().is_empty() {
                    abandoned
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend_from_slice(shard_run.abandoned());
                }
            });
        }
    });

    drop(shard_job);
    if opts.progress {
        println!("progress {total}/{total} merging 99");
        let _ = std::io::stdout().flush();
    }
    let merged = hold.merge().map_err(anyhow::Error::msg)?;
    let failures = failures.into_inner().unwrap_or_else(|e| e.into_inner());
    let abandoned = abandoned.into_inner().unwrap_or_else(|e| e.into_inner());
    let completed = done_count.into_inner();
    let outcome = verdict(&failures, &abandoned, merged.unmerged_shards)
        .and_then(|()| check_uncompiled_ordinals(total, completed, tr.failed));
    driver_blobs::record_outcome(
        &pipelines_dir,
        own_exe.as_deref(),
        opts.used_only,
        outcome.as_ref().map(|()| ()).map_err(|e| format!("{e:#}")),
    );
    outcome?;

    let made = made_count.into_inner();
    let driver_loaded = driver_loaded_count.into_inner();
    let faulty = faulty_count.into_inner();
    let transient_oom = transient_oom_count.into_inner();
    let io_errs = io_err_count.into_inner();
    if is_amd
        && made > 0
        && let Some(msg) = format_amd_zero_hit_warning(
            own_exe.as_deref(),
            "retained-cache teardown",
            todo_indices.len(),
            driver_loaded,
        )
    {
        tracing::warn!("{msg}");
        eprintln!("{msg}");
    }
    let through = failures.is_empty() && abandoned.is_empty() && merged.unmerged_shards == 0;
    let whole = is_whole(through, transient_oom, io_errs);
    // Persist the completed compile stamp ONLY when `is_whole` confirms zero
    // transient OOM (`ERROR_COMMITMENT_LIMIT`/`E_OUTOFMEMORY`) and zero disk I/O
    // errors (`FN2-P0.9` #2).
    if opts.limit.is_none() {
        if whole {
            write_stamp(&stamp, &stamp_inputs, opts.used_only, total, plan.listed);
            clear_compiling_marker(&pipelines_dir);
        } else {
            tracing::warn!(
                through,
                transient_oom,
                io_errs,
                "precompile: refusing to stamp precompiled-current.stamp; next start will retry"
            );
        }
    }
    // Re-open the active `used` / `dispatched` / `quad` set LAST only after a
    // substantial full-catalog compile so trailing ~86k permutations do not
    // leave the playing set evicted from NVIDIA's LRU driver cache (`ReVIctory
    // ca7681d`). Small/repeat runs (`made < REWARM_MIN_NEW_PIPELINES`) skip it.
    if should_rewarm_tail(
        opts.used_only,
        opts.limit.is_some(),
        opts.keep_disk_cache,
        made,
        todo_indices.len(),
    ) {
        println!("precompile     rewarming early set for NVIDIA driver cache...");
        let _ = std::io::stdout().flush();
        let rw_threads = worker_threads.clamp(2, 8);
        let emit_progress = opts.progress;
        let last_pct = Mutex::new(usize::MAX);
        match larp_hle::precompile::rewarm_used_with_stats(rw_threads, |p| {
            if !emit_progress || p.total == 0 {
                return;
            }
            let pct = p.done.saturating_mul(100) / p.total;
            let mut guard = last_pct.lock().unwrap_or_else(|e| e.into_inner());
            if *guard != pct || p.done == p.total {
                *guard = pct;
                println!(
                    "progress {}/{} rewarming {pct} loaded={} compiled={} missing={}",
                    p.done, p.total, p.loaded, p.compiled, p.missing
                );
                let _ = std::io::stdout().flush();
            }
        }) {
            Ok(rw) if !rw.skipped_non_nvidia && rw.selected > 0 => {
                println!(
                    "precompile     rewarmed early set last: {} loaded, {} compiled, {} missing of {} in {:.1}s",
                    rw.loaded,
                    rw.compiled,
                    rw.missing,
                    rw.selected,
                    rw.elapsed_ms as f64 / 1000.0
                );
                let _ = std::io::stdout().flush();
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(error = %e, "precompile: post-full early-set tail rewarm failed (non-fatal)");
            }
        }
    } else if !opts.used_only
        && opts.limit.is_none()
        && opts.keep_disk_cache
        && !todo_indices.is_empty()
    {
        println!(
            "precompile     skipping active-set tail rewarm ({made} newly compiled < {REWARM_MIN_NEW_PIPELINES} threshold)"
        );
        let _ = std::io::stdout().flush();
    }
    // Keep `forget_app_nvph()` AFTER rewarm: `K32GetMappedFileNameW` scans the
    // parent process's mapped views, so calling it here removes any multi-GiB
    // `NVIDIA\DXCache\<hex>.nvph` mapped during the run while leaving Windows
    // `D3DSCache` (warmed above) intact (`B1` / `121-cointosser`).
    let _ = larp_hle::precompile::forget_app_nvph();
    if opts.progress {
        println!("progress {total}/{total} done 100");
        let _ = std::io::stdout().flush();
    }
    println!(
        "precompile: {made} newly compiled, {driver_loaded} driver-loaded, {already} cached, {faulty} faulty-skipped, {poison_skipped} poison-skipped ({} markers merged) in {:.1}s",
        merged.entries,
        started.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    Ok(())
}

/// Merges a worker's private `root-signatures.bin` into `main` atomically.
#[allow(dead_code)]
pub(crate) fn merge_worker_roots(private: &Path, main: &Path) -> Result<usize> {
    larp_hle::precompile::merge_roots(private, main).with_context(|| {
        format!(
            "merging root signatures from {} into {}",
            private.display(),
            main.display()
        )
    })
}

/// Minimum newly compiled pipelines in a full-catalog pass before running
/// the ~7k active-set `D3DSCache` tail rewarm. Repeat runs that only see a
/// handful of new or unmarkable (`Made::Nothing` / `WithoutQuadVariant`)
/// recipes cannot evict the active playing set from the driver LRU cache, so
/// skipping the tail rewarm avoids re-opening ~7k pipelines on every click.
pub(crate) const REWARM_MIN_NEW_PIPELINES: usize = 512;

pub(crate) fn should_rewarm_tail(
    used_only: bool,
    has_limit: bool,
    keep_disk_cache: bool,
    made: usize,
    todo_count: usize,
) -> bool {
    !used_only
        && !has_limit
        && keep_disk_cache
        && todo_count >= REWARM_MIN_NEW_PIPELINES
        && made >= REWARM_MIN_NEW_PIPELINES
}

/// Default `(worker_procs, threads_per_proc)` split.
///
/// Caps default worker processes at `2` on `<= 36 GiB` RAM hosts to prevent the
/// `~9.2 GiB` peak working-set spike observed with 4 concurrent D3D12/driver
/// compiler processes on 32 GiB systems.
/// Tracks consecutive interrupted foreground compiles so a third attempt caps
/// total worker threads to `(cpus / 2).clamp(2, 8)` (`A-24`, `47-clancy-larp 32016cb2`).
const COMPILING_MARKER_FILE: &str = "compiling.txt";

fn compiling_cap(prev_interrupts: u32, cpus: usize) -> Option<usize> {
    (prev_interrupts >= 2).then(|| (cpus / 2).clamp(2, 8))
}

fn apply_interrupt_cap(procs: usize, threads: usize, cap: usize) -> (usize, usize) {
    let p = procs.clamp(1, cap.max(1));
    let t = threads.clamp(1, (cap.max(1) / p).max(1));
    (p, t)
}

fn begin_compiling_marker(dir: &Path, cpus: usize) -> Option<usize> {
    let path = dir.join(COMPILING_MARKER_FILE);
    let prev: u32 = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let next = format!("{}\n", prev.saturating_add(1));
    if let Ok(mut file) = std::fs::File::create(&path) {
        let _ = file.write_all(next.as_bytes());
        let _ = file.sync_all();
    }
    compiling_cap(prev, cpus)
}

fn clear_compiling_marker(dir: &Path) {
    let _ = std::fs::remove_file(dir.join(COMPILING_MARKER_FILE));
}

pub(crate) fn default_split(logical: usize, ram_gib: Option<u64>) -> (usize, usize) {
    match ram_gib {
        // Keep <= 2 processes on <= 36 GiB RAM (avoids 4-proc ~9.2 GiB WS spike),
        // while allowing up to 8 threads/proc on 16-24T laptops (#30: 10.3 min -> ~5 min).
        Some(ram) if ram <= 36 => (2, (logical / 2).clamp(2, 8)),
        _ => {
            let procs = (logical / 4).clamp(2, 8);
            (procs, (logical / procs).clamp(2, 4))
        }
    }
}

pub(crate) fn worker_batch_tag(shard: &str, batch_idx: usize, total_batches: usize) -> String {
    if total_batches <= 1 {
        shard.to_owned()
    } else {
        format!("{shard}-b{batch_idx}")
    }
}

/// Returns the single authoritative runtime-only slice shared identically with
/// `larp_gpu::pipeline::manifest` (NS3-0.6).
#[cfg(test)]
pub(crate) fn stamp_runtime_only_slice() -> &'static [&'static str] {
    larp_game::flags::RUNTIME_ONLY_ENV_VARS
}

pub(crate) fn stamp_env_affects_blobs(upper_key: &str) -> bool {
    if larp_shader::SWITCHES.contains(&upper_key) {
        return true;
    }
    (upper_key.starts_with("LARP_") || upper_key.starts_with("VKD3D_"))
        && !larp_game::flags::is_runtime_only(upper_key)
}

/// Component-wise inputs to the fast `--if-needed` / `--check` precompile stamp.
/// Deliberately excludes `build_id` from `digest` (recording it only for diagnostics)
/// so CPU/HLE/UI commits that leave shader sources, rules, switches, and scope
/// unchanged match the fast stamp cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StampComponents {
    pub(crate) digest: String,
    pub(crate) build_id: String,
    pub(crate) translator_sources: String,
    pub(crate) scoped: String,
    pub(crate) rules_tables: String,
    pub(crate) amd_source: String,
    pub(crate) scope: String,
    pub(crate) diagnostics: String,
    pub(crate) switches: String,
    pub(crate) switch_names: String,
    pub(crate) env: String,
    pub(crate) env_names: String,
    pub(crate) replace: String,
    pub(crate) tune: String,
}

fn tune_json_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn compute_tune_digest(tune_env: Option<&std::ffi::OsStr>, exe_dir: Option<&Path>) -> String {
    let mut h = blake3::Hasher::new();
    let mut any = false;
    let feed = |hash: &mut blake3::Hasher, bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };

    if tune_json_disabled(tune_env) {
        any = true;
        feed(&mut h, b"LARP_SHADER_TUNE_JSON=off");
    } else {
        let explicit_tune = tune_env.and_then(|raw| match raw.to_str().map(str::trim) {
            Some("") => None,
            Some(trimmed) => Some(PathBuf::from(trimmed)),
            None => Some(PathBuf::from(raw)),
        });
        if let Some(tune_path) = explicit_tune {
            any = true;
            feed(&mut h, b"LARP_SHADER_TUNE_JSON");
            match std::fs::read(&tune_path) {
                Ok(bytes) => {
                    h.update(&[1]);
                    feed(&mut h, blake3::hash(&bytes).as_bytes());
                    h.update(&(bytes.len() as u64).to_le_bytes());
                }
                Err(_) => {
                    h.update(&[0]);
                    feed(&mut h, tune_path.as_os_str().as_encoded_bytes());
                }
            }
        } else if let Some(dir) = exe_dir {
            let adj = dir.join("shader_tune_table.json");
            if adj.is_file() {
                any = true;
                feed(&mut h, b"shader_tune_table.json");
                match std::fs::read(&adj) {
                    Ok(bytes) => {
                        h.update(&[1]);
                        feed(&mut h, blake3::hash(&bytes).as_bytes());
                        h.update(&(bytes.len() as u64).to_le_bytes());
                    }
                    Err(_) => {
                        h.update(&[0]);
                    }
                }
            }
        }
    }

    if let Some(dir) = exe_dir
        && let Ok(entries) = std::fs::read_dir(dir.join("shader_overrides"))
    {
        let mut files: Vec<(String, PathBuf)> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
            .filter_map(|p| {
                let name = p.file_name()?.to_string_lossy().into_owned();
                Some((name, p))
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in files {
            any = true;
            feed(&mut h, b"shader_overrides/");
            feed(&mut h, name.as_bytes());
            match std::fs::read(&path) {
                Ok(bytes) => {
                    h.update(&[1]);
                    feed(&mut h, blake3::hash(&bytes).as_bytes());
                    h.update(&(bytes.len() as u64).to_le_bytes());
                }
                Err(_) => {
                    h.update(&[0]);
                }
            }
        }
    }

    if any {
        h.finalize().to_hex().to_string()
    } else {
        String::new()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_stamp_components_with_exe_dir(
    build_id: &str,
    shader_sources: &str,
    scoped_digests: &[(&str, [u8; 32])],
    rules_tables_digest: &str,
    amd_source: &str,
    pipelines_dir: &Path,
    scope_name: Option<&str>,
    replace_digest: &str,
    exe_dir: Option<&Path>,
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> StampComponents {
    let raw_vars: Vec<(OsString, OsString)> = vars.into_iter().collect();
    let tune_env = raw_vars
        .iter()
        .rev()
        .find(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case("LARP_SHADER_TUNE_JSON"))
        .map(|(_, v)| v.as_os_str());
    let tune = compute_tune_digest(tune_env, exe_dir);

    let mut normalized: Vec<(String, Vec<u8>)> = raw_vars
        .into_iter()
        .map(|(k, v)| (k.to_string_lossy().to_ascii_uppercase(), v.as_encoded_bytes().to_vec()))
        .collect();
    normalized.sort();

    let feed = |hash: &mut blake3::Hasher, bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };

    let mut scoped_h = blake3::Hasher::new();
    let mut sorted_scoped: Vec<(&str, [u8; 32])> = scoped_digests.to_vec();
    sorted_scoped.sort_by_key(|(name, _)| *name);
    for (name, dig) in &sorted_scoped {
        feed(&mut scoped_h, name.as_bytes());
        feed(&mut scoped_h, dig);
    }
    let scoped = scoped_h.finalize().to_hex().to_string();

    let amd_hex = blake3::hash(amd_source.as_bytes()).to_hex().to_string();

    let mut scope_h = blake3::Hasher::new();
    feed(&mut scope_h, pipelines_dir.as_os_str().as_encoded_bytes());
    match scope_name {
        Some(name) => {
            scope_h.update(&[1]);
            feed(&mut scope_h, name.as_bytes());
        }
        None => {
            scope_h.update(&[0]);
        }
    }
    let scope = scope_h.finalize().to_hex().to_string();

    let diagnostics = if cfg!(feature = "diagnostics") { "1" } else { "0" }.to_owned();

    // Hash only set, non-empty `SWITCHES` values so adding a new default-OFF switch
    // to `larp_shader::SWITCHES` never invalidates existing precompile stamps.
    let mut active_switches: Vec<(&str, &[u8])> = larp_shader::SWITCHES
        .iter()
        .copied()
        .filter(|&name| name != "LARP_HOST_NATIVE16")
        .filter_map(|name| {
            normalized
                .iter()
                .rev()
                .find(|(k, _)| k == name)
                .filter(|(_, val)| !val.is_empty())
                .map(|(_, val)| (name, val.as_slice()))
        })
        .collect();
    active_switches.sort_by_key(|(name, _)| *name);
    let mut sw_h = blake3::Hasher::new();
    sw_h.update(&(active_switches.len() as u64).to_le_bytes());
    let mut sw_names = Vec::with_capacity(active_switches.len());
    for (name, val) in active_switches {
        feed(&mut sw_h, name.as_bytes());
        feed(&mut sw_h, val);
        sw_names.push(name);
    }
    let switches = sw_h.finalize().to_hex().to_string();
    let switch_names = sw_names.join(",");

    let mut extras: Vec<(&str, &[u8])> = normalized
        .iter()
        .filter(|(k, val)| {
            !val.is_empty()
                && !larp_shader::SWITCHES.contains(&k.as_str())
                && stamp_env_affects_blobs(k)
        })
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    extras.sort_by_key(|(k, _)| *k);
    extras.dedup_by(|a, b| a.0 == b.0);
    let mut env_h = blake3::Hasher::new();
    env_h.update(&(extras.len() as u64).to_le_bytes());
    let mut env_name_list = Vec::with_capacity(extras.len());
    for (k, v) in extras {
        feed(&mut env_h, k.as_bytes());
        feed(&mut env_h, v);
        env_name_list.push(k);
    }
    let env = env_h.finalize().to_hex().to_string();
    let env_names = env_name_list.join(",");

    let mut hash = blake3::Hasher::new();
    feed(&mut hash, STAMP_DOMAIN);
    feed(&mut hash, shader_sources.as_bytes());
    feed(&mut hash, scoped.as_bytes());
    feed(&mut hash, rules_tables_digest.as_bytes());
    feed(&mut hash, amd_hex.as_bytes());
    feed(&mut hash, scope.as_bytes());
    feed(&mut hash, diagnostics.as_bytes());
    feed(&mut hash, switches.as_bytes());
    feed(&mut hash, env.as_bytes());
    feed(&mut hash, replace_digest.as_bytes());
    if !tune.is_empty() {
        feed(&mut hash, tune.as_bytes());
    }
    let digest = hash.finalize().to_hex().to_string();

    StampComponents {
        digest,
        build_id: build_id.to_owned(),
        translator_sources: shader_sources.to_owned(),
        scoped,
        rules_tables: rules_tables_digest.to_owned(),
        amd_source: amd_hex,
        scope,
        diagnostics,
        switches,
        switch_names,
        env,
        env_names,
        replace: replace_digest.to_owned(),
        tune,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_stamp_components(
    build_id: &str,
    shader_sources: &str,
    scoped_digests: &[(&str, [u8; 32])],
    rules_tables_digest: &str,
    amd_source: &str,
    pipelines_dir: &Path,
    scope_name: Option<&str>,
    replace_digest: &str,
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> StampComponents {
    let exe = std::env::current_exe().ok();
    compute_stamp_components_with_exe_dir(
        build_id,
        shader_sources,
        scoped_digests,
        rules_tables_digest,
        amd_source,
        pipelines_dir,
        scope_name,
        replace_digest,
        exe.as_deref().and_then(Path::parent),
        vars,
    )
}

fn parse_stamp_kv(contents: &str) -> Option<HashMap<&str, &str>> {
    let mut map = HashMap::new();
    for line in contents.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let (k, v) = line.split_once('=')?;
        map.insert(k, v);
    }
    (map.get("version").copied() == Some(STAMP_PREFIX)).then_some(map)
}

fn symmetric_csv_diff(prev: &str, cur: &str) -> Vec<String> {
    let a: BTreeSet<&str> = prev.split(',').filter(|s| !s.is_empty()).collect();
    let b: BTreeSet<&str> = cur.split(',').filter(|s| !s.is_empty()).collect();
    a.symmetric_difference(&b).copied().map(str::to_owned).collect()
}

#[cfg(test)]
pub(crate) fn diff_stamp_reasons(
    prev_contents: Option<&str>,
    cur: &StampComponents,
    used_only: bool,
) -> Vec<String> {
    diff_stamp_reasons_for(prev_contents, cur, used_only, PrepareMode::Full)
}

pub(crate) fn diff_stamp_reasons_for(
    prev_contents: Option<&str>,
    cur: &StampComponents,
    used_only: bool,
    prepare_mode: PrepareMode,
) -> Vec<String> {
    let Some(text) = prev_contents else {
        return vec!["no_stamp".to_owned()];
    };
    let Some(prev) = parse_stamp_kv(text) else {
        return vec!["legacy_stamp".to_owned()];
    };
    let mut reasons = Vec::new();
    let check = |key: &str, cur_val: &str, label: &str, out: &mut Vec<String>| {
        if prev.get(key).copied() != Some(cur_val) {
            out.push(label.to_owned());
        }
    };
    check("translator_sources", &cur.translator_sources, "translator_core", &mut reasons);
    check("scoped", &cur.scoped, "scoped_sources", &mut reasons);
    check("rules_tables", &cur.rules_tables, "rules_tables", &mut reasons);
    check("amd_source", &cur.amd_source, "amd_policy", &mut reasons);
    check("scope", &cur.scope, "hardware_scope", &mut reasons);
    check("diagnostics", &cur.diagnostics, "diagnostics_feature", &mut reasons);
    if prev.get("switches").copied() != Some(cur.switches.as_str()) {
        let diff = symmetric_csv_diff(
            prev.get("switch_names").copied().unwrap_or(""),
            &cur.switch_names,
        );
        if diff.is_empty() {
            reasons.push("switches".to_owned());
        } else {
            reasons.push(format!("switches({})", diff.join(",")));
        }
    }
    if prev.get("env").copied() != Some(cur.env.as_str()) {
        let diff = symmetric_csv_diff(
            prev.get("env_names").copied().unwrap_or(""),
            &cur.env_names,
        );
        if diff.is_empty() {
            reasons.push("env".to_owned());
        } else {
            reasons.push(format!("env({})", diff.join(",")));
        }
    }
    check("replace", &cur.replace, "shader_replace", &mut reasons);
    if prev.get("tune").copied().unwrap_or("") != cur.tune.as_str() {
        reasons.push("shader_tune".to_owned());
    }
    if !used_only && prev.get("mode").copied() == Some("used") {
        reasons.push("mode_upgrade".to_owned());
    }
    if prepare_mode == PrepareMode::Full && prev.get("prepare_mode").copied() == Some("fast") {
        reasons.push("prepare_mode_upgrade".to_owned());
    }
    reasons
}

pub(crate) fn stamp_matches_for(
    contents: &str,
    expected_digest: &str,
    used_only: bool,
    expected_prepare: PrepareMode,
) -> bool {
    let Some(map) = parse_stamp_kv(contents) else {
        return false;
    };
    let Some(mode) = map.get("mode").copied() else {
        return false;
    };
    let Some(digest) = map.get("digest").copied() else {
        return false;
    };
    let prepare_ok = match (expected_prepare, map.get("prepare_mode").copied()) {
        // Legacy v3 stamps omit `prepare_mode` and always came from full PSO runs.
        (PrepareMode::Full, None | Some("full")) => true,
        (PrepareMode::Full, Some(_)) => false,
        (PrepareMode::Fast, None | Some("full") | Some("fast")) => true,
        (PrepareMode::Fast, Some(_)) => false,
    };
    prepare_ok && digest == expected_digest && (mode == "all" || (used_only && mode == "used"))
}

pub(crate) fn stamp_matches(contents: &str, expected_digest: &str, used_only: bool) -> bool {
    stamp_matches_for(contents, expected_digest, used_only, PrepareMode::Full)
}

pub(crate) fn select_warm_stamp<'a>(
    prepare_mode: PrepareMode,
    full_stamp: Option<&'a str>,
    full_cache_present: bool,
    fast_stamp: Option<&'a str>,
    expected_digest: &str,
    used_only: bool,
) -> Option<(&'static str, &'a str)> {
    if full_cache_present
        && let Some(text) = full_stamp
        && stamp_matches_for(text, expected_digest, used_only, PrepareMode::Full)
    {
        return Some(("full", text));
    }
    if prepare_mode == PrepareMode::Fast
        && let Some(text) = fast_stamp
        && stamp_matches_for(text, expected_digest, used_only, PrepareMode::Fast)
    {
        return Some(("fast", text));
    }
    None
}

pub(crate) fn parse_stamp_counts(contents: &str) -> (usize, usize) {
    let Some(map) = parse_stamp_kv(contents) else {
        return (0, 0);
    };
    let total = map.get("total").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let listed = map.get("listed").and_then(|v| v.parse::<usize>().ok()).unwrap_or(total);
    (total, listed)
}

fn format_stamp_for(
    c: &StampComponents,
    used_only: bool,
    prepare_mode: PrepareMode,
    total: usize,
    listed: usize,
) -> String {
    let mode = if used_only { "used" } else { "all" };
    let prepare = prepare_mode.as_str();
    format!(
        "version={STAMP_PREFIX}\nmode={mode}\nprepare_mode={prepare}\ndigest={}\ntotal={total}\nlisted={listed}\nbuild_id={}\ntranslator_sources={}\nscoped={}\nrules_tables={}\namd_source={}\nscope={}\ndiagnostics={}\nswitches={}\nswitch_names={}\nenv={}\nenv_names={}\nreplace={}\ntune={}\n",
        c.digest,
        c.build_id,
        c.translator_sources,
        c.scoped,
        c.rules_tables,
        c.amd_source,
        c.scope,
        c.diagnostics,
        c.switches,
        c.switch_names,
        c.env,
        c.env_names,
        c.replace,
        c.tune,
    )
}

#[cfg(test)]
fn format_stamp(c: &StampComponents, used_only: bool, total: usize, listed: usize) -> String {
    format_stamp_for(c, used_only, PrepareMode::Full, total, listed)
}

fn write_stamp(path: &Path, c: &StampComponents, used_only: bool, total: usize, listed: usize) {
    if used_only
        && std::fs::read_to_string(path).is_ok_and(|cur| stamp_matches(&cur, &c.digest, false))
    {
        return;
    }
    let _ = std::fs::write(
        path,
        format_stamp_for(c, used_only, PrepareMode::Full, total, listed),
    );
}

fn write_fast_stamp(path: &Path, c: &StampComponents, used_only: bool, total: usize, listed: usize) {
    if used_only
        && std::fs::read_to_string(path)
            .is_ok_and(|cur| stamp_matches_for(&cur, &c.digest, false, PrepareMode::Fast))
    {
        return;
    }
    let _ = std::fs::write(
        path,
        format_stamp_for(c, used_only, PrepareMode::Fast, total, listed),
    );
}

pub(crate) fn translate_threads(logical: usize, ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(ram) if ram <= 16 => logical.min(8),
        Some(ram) if ram <= 24 => logical.min(12),
        _ => logical,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub(crate) ordinals: Vec<u32>,
    pub(crate) weight: u64,
}

pub(crate) fn group_by_primary<'a>(
    records: impl IntoIterator<Item = (u32, &'a str, u64)>,
) -> Vec<Group> {
    let mut at: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for (ordinal, primary, weight) in records {
        let index = *at.entry(primary).or_insert_with(|| {
            groups.push(Group {
                ordinals: Vec::new(),
                weight: 0,
            });
            groups.len() - 1
        });
        groups[index].ordinals.push(ordinal);
        groups[index].weight += weight.max(1);
    }
    groups
}

pub(crate) fn lpt_pack(mut groups: Vec<Group>, bins: usize) -> Vec<(u64, Vec<u32>)> {
    groups.sort_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.ordinals.cmp(&b.ordinals))
    });
    let mut packed: Vec<(u64, Vec<u32>)> =
        vec![(0, Vec::new()); bins.clamp(1, groups.len().max(1))];
    for group in groups {
        if let Some((load, ordinals)) = packed.iter_mut().min_by_key(|(load, _)| *load) {
            *load += group.weight;
            ordinals.extend(group.ordinals);
        }
    }
    packed
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Next {
    Normal(Vec<u32>),
    Isolated(u32),
    Finished,
    GaveUp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    Clean,
    Crashed,
    Hung,
    Failed,
}

pub(crate) fn exit_of(success: bool, ended: bool, hung: bool, in_flight: bool) -> Exit {
    if hung {
        Exit::Hung
    } else if success && ended {
        Exit::Clean
    } else if in_flight {
        Exit::Crashed
    } else {
        Exit::Failed
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Exited {
    pub(crate) faulty: Vec<u32>,
    pub(crate) abandoned: Vec<u32>,
    pub(crate) requeued: Vec<(u32, bool, bool)>,
}

pub(crate) struct ShardRun {
    order: Vec<u32>,
    left: HashSet<u32>,
    suspects: VecDeque<u32>,
    in_flight: BTreeSet<u32>,
    done_now: Vec<(u32, bool, bool)>,
    faulty: Vec<u32>,
    abandoned: Vec<u32>,
    failures_in_row: u32,
    progressed: bool,
}

impl ShardRun {
    pub(crate) fn new(order: Vec<u32>) -> Self {
        let left = order.iter().copied().collect();
        Self {
            order,
            left,
            suspects: VecDeque::new(),
            in_flight: BTreeSet::new(),
            done_now: Vec::new(),
            faulty: Vec::new(),
            abandoned: Vec::new(),
            failures_in_row: 0,
            progressed: false,
        }
    }

    pub(crate) fn next(&self) -> Next {
        if self.failures_in_row >= STARTUP_FAILURES {
            return Next::GaveUp;
        }
        if let Some(&suspect) = self.suspects.front() {
            return Next::Isolated(suspect);
        }
        let normal: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|o| self.left.contains(o))
            .collect();
        if normal.is_empty() {
            Next::Finished
        } else {
            Next::Normal(normal)
        }
    }

    pub(crate) fn started(&mut self, ordinal: u32) {
        self.in_flight.insert(ordinal);
        self.progressed = true;
    }

    pub(crate) fn finished(&mut self, ordinal: u32, made: bool, driver_loaded: bool) {
        self.in_flight.remove(&ordinal);
        self.left.remove(&ordinal);
        self.suspects.retain(|&s| s != ordinal);
        self.done_now.push((ordinal, made, driver_loaded));
        self.progressed = true;
    }

    pub(crate) fn in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub(crate) fn progressed(&self) -> bool {
        self.progressed
    }

    pub(crate) fn requeue_solo(&mut self, ordinal: u32) {
        self.faulty.retain(|&o| o != ordinal);
        self.abandoned.retain(|&o| o != ordinal);
        self.left.insert(ordinal);
        if !self.suspects.contains(&ordinal) {
            self.suspects.push_front(ordinal);
        }
    }

    #[cfg(test)]
    pub(crate) fn exited(&mut self, exit: Exit) -> Exited {
        self.exited_with_options(exit, false)
    }

    pub(crate) fn exited_with_options(
        &mut self,
        exit: Exit,
        requeue_done_on_crash: bool,
    ) -> Exited {
        let progressed = std::mem::take(&mut self.progressed);
        let done = std::mem::take(&mut self.done_now);
        let in_flight: Vec<u32> = std::mem::take(&mut self.in_flight).into_iter().collect();
        if exit == Exit::Failed || (exit == Exit::Hung && in_flight.is_empty()) {
            self.failures_in_row += 1;
            self.left.extend(done.iter().map(|&(ordinal, _, _)| ordinal));
            return Exited {
                requeued: done,
                ..Exited::default()
            };
        }
        let requeued = if exit == Exit::Hung || (requeue_done_on_crash && exit == Exit::Crashed) {
            self.left.extend(done.iter().map(|&(ordinal, _, _)| ordinal));
            done
        } else {
            Vec::new()
        };
        if progressed {
            self.failures_in_row = 0;
        } else {
            self.failures_in_row += 1;
        }
        for ordinal in &in_flight {
            self.left.remove(ordinal);
        }
        if let [only] = in_flight[..] {
            let isolated = self.suspects.front() == Some(&only);
            if exit == Exit::Hung {
                self.suspects.retain(|&s| s != only);
                self.abandoned.push(only);
                return Exited {
                    abandoned: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
            if isolated {
                self.suspects.pop_front();
                self.faulty.push(only);
                return Exited {
                    faulty: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
        }
        for ordinal in in_flight {
            if !self.suspects.contains(&ordinal) {
                self.suspects.push_back(ordinal);
            }
        }
        Exited {
            requeued,
            ..Exited::default()
        }
    }

    pub(crate) fn faulty(&self) -> &[u32] {
        &self.faulty
    }

    pub(crate) fn abandoned(&self) -> &[u32] {
        &self.abandoned
    }
}

/// Whether the precompile finished cleanly enough to stamp (`121-cointosser` `is_whole`).
pub(crate) fn is_whole(through: bool, another_time: u64, not_kept: u64) -> bool {
    through && another_time == 0 && not_kept == 0
}

pub(crate) fn verdict(failures: &[String], abandoned: &[u32], unmerged_shards: usize) -> Result<()> {
    let mut problems = failures.to_vec();
    if !abandoned.is_empty() {
        problems.push(format!(
            "{} recipes hung their worker and were left for the next run: {abandoned:?}",
            abandoned.len()
        ));
    }
    if unmerged_shards > 0 {
        problems.push(format!(
            "{unmerged_shards} worker shards were left beside the pack unmerged; run precompile again"
        ));
    }
    if !problems.is_empty() {
        bail!("precompile: {}", problems.join("; "));
    }
    Ok(())
}

pub(crate) fn encode_manifest(ordinals: &[u32]) -> Vec<u8> {
    larp_hle::precompile::encode_manifest(ordinals)
}

pub(crate) fn decode_manifest(bytes: &[u8]) -> Option<Vec<u32>> {
    larp_hle::precompile::decode_manifest(bytes)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Line {
    Scope(PathBuf),
    DiskCache(String),
    Start(u32),
    /// `(ordinal, made, driver_loaded)` — `driver_loaded` is true when a cached
    /// blob was validated/loaded by the driver rather than freshly compiled.
    Done(u32, bool, bool),
    Shaders(u64, u64),
    Eta(u32, u32),
    Oom(u64),
    IoErr(u64),
    End,
}

pub(crate) fn parse_line(line: &str) -> Option<Line> {
    let rest = line.trim_end().strip_prefix(LINE_PREFIX)?;
    let (word, value) = rest.split_once(' ')?;
    match word {
        "scope" => Some(Line::Scope(PathBuf::from(value))),
        "dxcache" => Some(Line::DiskCache(value.to_owned())),
        "start" => value.parse().ok().map(Line::Start),
        "done" => {
            let mut parts = value.split_whitespace();
            let ordinal = parts.next()?.parse().ok()?;
            let made_tok = parts.next()?;
            let extra = parts.next();
            let driver_loaded = matches!(extra, Some("d" | "driver" | "1")) || made_tok == "d";
            let made = made_tok == "1" || driver_loaded;
            Some(Line::Done(ordinal, made, driver_loaded))
        }
        "shaders" => {
            let (found, translated) = value.split_once(' ')?;
            Some(Line::Shaders(found.parse().ok()?, translated.parse().ok()?))
        }
        "eta" => {
            let (took, left) = value.split_once(' ')?;
            Some(Line::Eta(took.parse().ok()?, left.parse().ok()?))
        }
        "oom" => value.parse().ok().map(Line::Oom),
        "ioerr" => value.parse().ok().map(Line::IoErr),
        "end" => (value == "ok").then_some(Line::End),
        _ => None,
    }
}

/// Crash-poison guard (`120-redline` `7b482db`, `FN2-GFX.4` Part 2).
///
/// Writes `+ <key>` before risky worker driver compiles into per-shard
/// `precompile-inflight-<tag>.log` and `- <key>` after completion. On clean exit
/// or parent-handled timeout/isolation the log is removed. If the process or PC
/// dies mid-compile, the next run replays leftover inflight logs, promotes any
/// unfinished keys to `precompile-poisoned.txt`, and skips them instead of
/// boot-looping. Confirmed isolated single-ordinal crashes are promoted too.
/// `LARP_PRECOMPILE_POISON_GUARD=0` disables.
mod poison {
    use std::collections::{BTreeSet, HashMap};
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    pub(super) const POISONED_FILE: &str = "precompile-poisoned.txt";
    pub(super) const INFLIGHT_PREFIX: &str = "precompile-inflight-";
    pub(super) const INFLIGHT_SUFFIX: &str = ".log";

    pub(super) fn parse_enabled(raw: Option<&str>) -> bool {
        !raw.is_some_and(|v| {
            ["0", "off", "false", "no"]
                .iter()
                .any(|w| v.trim().eq_ignore_ascii_case(w))
        })
    }

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            parse_enabled(
                std::env::var("LARP_PRECOMPILE_POISON_GUARD")
                    .ok()
                    .as_deref(),
            )
        })
    }

    fn write_poison_list(path: &Path, keys: &BTreeSet<String>) -> std::io::Result<()> {
        let mut text = String::from("# Pipelines quarantined after a driver crash during precompile\n");
        for k in keys {
            text.push_str(k);
            text.push('\n');
        }
        let tmp = path.with_extension(format!("txt.{}.tmp", std::process::id()));
        let res = File::create(&tmp)
            .and_then(|mut f| {
                f.write_all(text.as_bytes())?;
                f.sync_data()
            })
            .and_then(|()| fs::rename(&tmp, path));
        if res.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        res
    }

    pub(super) struct InflightLog {
        path: PathBuf,
        file: Option<File>,
    }

    impl InflightLog {
        pub(super) fn record(&mut self, prefix: &str, key: &str) {
            if let Some(f) = self.file.as_mut() {
                let _ = writeln!(f, "{prefix} {key}");
                let _ = f.flush();
            }
        }

        pub(super) fn finish_and_remove(mut self) {
            self.file.take();
            let _ = fs::remove_file(&self.path);
        }
    }

    pub(super) struct PoisonState {
        dir: PathBuf,
        poisoned: Mutex<BTreeSet<String>>,
        loaded: usize,
        promoted: usize,
    }

    impl PoisonState {
        pub(super) fn open_in(dir: &Path) -> Self {
            let poisoned_path = dir.join(POISONED_FILE);
            let mut poisoned = BTreeSet::new();
            if let Ok(text) = fs::read_to_string(&poisoned_path) {
                for line in text.lines() {
                    let key = line.trim();
                    if !key.is_empty() && !key.starts_with('#') {
                        poisoned.insert(key.to_owned());
                    }
                }
            }
            let loaded = poisoned.len();
            let mut promoted = 0usize;
            let mut stale_logs = Vec::new();
            let mut open_counts: HashMap<String, i64> = HashMap::new();
            if let Ok(rd) = fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let Ok(name) = entry.file_name().into_string() else {
                        continue;
                    };
                    if name.starts_with(INFLIGHT_PREFIX) && name.ends_with(INFLIGHT_SUFFIX) {
                        let path = entry.path();
                        if let Ok(text) = fs::read_to_string(&path) {
                            for line in text.lines() {
                                let Some((op, key)) = line.trim().split_once(' ') else {
                                    continue;
                                };
                                let key = key.trim();
                                if key.is_empty() {
                                    continue;
                                }
                                let entry = open_counts.entry(key.to_owned()).or_insert(0);
                                match op {
                                    "+" => *entry += 1,
                                    "-" => *entry -= 1,
                                    _ => {}
                                }
                            }
                        }
                        stale_logs.push(path);
                    }
                }
            }
            for (key, balance) in open_counts {
                if balance > 0 && poisoned.insert(key) {
                    promoted += 1;
                }
            }
            if promoted > 0 {
                let _ = fs::create_dir_all(dir);
                if let Err(e) = write_poison_list(&poisoned_path, &poisoned) {
                    tracing::warn!(error = %e, "precompile: could not persist precompile-poisoned.txt");
                }
            }
            for path in stale_logs {
                let _ = fs::remove_file(path);
            }
            Self {
                dir: dir.to_path_buf(),
                poisoned: Mutex::new(poisoned),
                loaded,
                promoted,
            }
        }

        pub(super) fn is_poisoned(&self, key: &str) -> bool {
            self.poisoned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(key)
        }

        pub(super) fn loaded_count(&self) -> usize {
            self.loaded
        }

        pub(super) fn promoted_count(&self) -> usize {
            self.promoted
        }

        pub(super) fn open_inflight(&self, tag: &str) -> Option<InflightLog> {
            let _ = fs::create_dir_all(&self.dir);
            let path = self
                .dir
                .join(format!("{INFLIGHT_PREFIX}{tag}{INFLIGHT_SUFFIX}"));
            let file = File::create(&path).ok()?;
            Some(InflightLog {
                path,
                file: Some(file),
            })
        }

        pub(super) fn promote_keys(&self, keys: &[String]) {
            if keys.is_empty() {
                return;
            }
            let mut guard = self.poisoned.lock().unwrap_or_else(|e| e.into_inner());
            let mut changed = false;
            for k in keys {
                if !k.is_empty() && guard.insert(k.clone()) {
                    changed = true;
                }
            }
            if changed {
                let _ = fs::create_dir_all(&self.dir);
                if let Err(e) = write_poison_list(&self.dir.join(POISONED_FILE), &guard) {
                    tracing::warn!(error = %e, "precompile: could not update precompile-poisoned.txt");
                }
            }
        }
    }
}

#[cfg(test)]
mod poison_tests {
    use super::poison;

    #[test]
    fn poison_guard_promotes_unclosed_inflight_logs_and_clears_clean_shards() {
        assert!(poison::parse_enabled(None));
        assert!(poison::parse_enabled(Some("1")));
        for off in ["0", " OFF ", "false", "no"] {
            assert!(!poison::parse_enabled(Some(off)));
        }

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bc-poison-test-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(poison::POISONED_FILE),
            "# prior entry\n\npreexisting_key\n",
        )
        .unwrap();

        {
            let s1 = poison::PoisonState::open_in(&dir);
            assert!(s1.is_poisoned("preexisting_key"));
            assert!(!s1.is_poisoned("clean_key"));
            assert!(!s1.is_poisoned("crash_key"));

            // Clean shard removes its inflight log.
            let mut clean = s1.open_inflight("w0-clean").unwrap();
            clean.record("+", "clean_key");
            clean.record("-", "clean_key");
            clean.finish_and_remove();

            // Simulated hard crash leaves `+ crash_key` unclosed on disk.
            let mut crashed = s1.open_inflight("w1-crash").unwrap();
            crashed.record("+", "ok_before_crash");
            crashed.record("-", "ok_before_crash");
            crashed.record("+", "crash_key");
            drop(crashed);
        }

        let s2 = poison::PoisonState::open_in(&dir);
        assert_eq!(s2.loaded_count(), 1);
        assert_eq!(s2.promoted_count(), 1);
        assert!(s2.is_poisoned("preexisting_key"));
        assert!(s2.is_poisoned("crash_key"));
        assert!(!s2.is_poisoned("clean_key"));
        assert!(!s2.is_poisoned("ok_before_crash"));

        // Explicit promotion deduplicates cleanly.
        s2.promote_keys(&["crash_key".to_owned(), "isolated_key".to_owned()]);
        let persisted = std::fs::read_to_string(dir.join(poison::POISONED_FILE)).unwrap();
        assert_eq!(persisted.lines().filter(|l| l.trim() == "crash_key").count(), 1);
        assert_eq!(persisted.lines().filter(|l| l.trim() == "isolated_key").count(), 1);

        // Next session sees all 3 persisted and 0 stale inflight logs.
        let s3 = poison::PoisonState::open_in(&dir);
        assert_eq!(s3.loaded_count(), 3);
        assert_eq!(s3.promoted_count(), 0);
        assert!(s3.is_poisoned("isolated_key"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_split_follows_ram_then_cores() {
        assert_eq!(default_split(16, Some(16)), (2, 8));
        assert_eq!(default_split(32, Some(24)), (2, 8));
        assert_eq!(default_split(16, Some(32)), (2, 8));
        assert_eq!(default_split(12, Some(32)), (2, 6));
        assert_eq!(default_split(32, Some(36)), (2, 8));
        assert_eq!(default_split(4, Some(32)), (2, 2));
        assert_eq!(default_split(16, Some(48)), (4, 4));
        assert_eq!(default_split(32, Some(64)), (8, 4));
        assert_eq!(default_split(4, None), (2, 2));
        assert_eq!(default_split(64, Some(128)), (8, 4));
    }

    #[test]
    fn compiling_marker_caps_threads_after_two_interrupts_and_clears_cleanly() {
        let dir = std::env::temp_dir().join(format!("larp-precompile-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert_eq!(begin_compiling_marker(&dir, 20), None);
        assert_eq!(begin_compiling_marker(&dir, 20), None);
        assert_eq!(begin_compiling_marker(&dir, 20), Some(8));
        assert_eq!(compiling_cap(2, 4), Some(2));
        assert_eq!(compiling_cap(2, 16), Some(8));
        assert_eq!(compiling_cap(2, 64), Some(8));
        assert_eq!(apply_interrupt_cap(2, 8, 8), (2, 4));
        assert_eq!(apply_interrupt_cap(4, 4, 2), (2, 1));

        clear_compiling_marker(&dir);
        assert_eq!(begin_compiling_marker(&dir, 20), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stamp_digest_tracks_shader_env_scope_mode_and_reports_reasons() {
        let dir = Path::new(r"C:\cache\pipelines");
        let scoped = [("emit/sites.rs", [0x11u8; 32])];
        let env = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect()
        };
        let make = |build: &str, src: &str, rules: &str, scope: &str, rep: &str, pairs: &[(&str, &str)]| {
            compute_stamp_components(build, src, &scoped, rules, "amd1", dir, Some(scope), rep, env(pairs))
        };
        let base = make("abc12345", "src1", "rules1", "blobs-a", "rep1", &[]);
        // Pure CPU/UI commit (`build_id` change) and runtime-only env vars keep the stamp valid.
        let other_commit = make("def67890", "src1", "rules1", "blobs-a", "rep1", &[
            ("LARP_WARM", "used_only"),
            ("LARP_D3D_BG_CORES", "2"),
            ("LARP_LOG", "debug"),
            ("LARP_FRAME_CAP", "60"),
            ("UNRELATED_VAR", "1"),
        ]);
        assert_eq!(base.digest, other_commit.digest);

        // Shader switches, rules, scope, sources, and non-runtime-only env vars DO invalidate it.
        let switch_changed = make("abc12345", "src1", "rules1", "blobs-a", "rep1", &[("LARP_INDIRECTION_TABLE", "0")]);
        assert_ne!(base.digest, switch_changed.digest);
        // `LARP_HEAT_HAZE` is now handled live by `effects.rs` (`FN2-INP.3`, zero recompile).
        let heat_haze = make("abc12345", "src1", "rules1", "blobs-a", "rep1", &[("LARP_HEAT_HAZE", "0")]);
        assert_eq!(base.digest, heat_haze.digest);
        let distant_rt = make("abc12345", "src1", "rules1", "blobs-a", "rep1", &[("LARP_DISTANT_RT_SHADOWS", "0")]);
        assert_ne!(base.digest, distant_rt.digest);
        let scope_changed = make("abc12345", "src1", "rules1", "blobs-b", "rep1", &[]);
        assert_ne!(base.digest, scope_changed.digest);
        let src_changed = make("abc12345", "src2", "rules1", "blobs-a", "rep1", &[]);
        assert_ne!(base.digest, src_changed.digest);
        let rules_changed = make("abc12345", "src1", "rules2", "blobs-a", "rep1", &[]);
        assert_ne!(base.digest, rules_changed.digest);
        let rep_changed = make("abc12345", "src1", "rules1", "blobs-a", "rep2", &[]);
        assert_ne!(base.digest, rep_changed.digest);

        let all_text = format_stamp(&base, false, 500, 500);
        let used_text = format_stamp(&base, true, 7302, 93895);
        assert!(!stamp_matches("v2 all deadbeef 500\n", &base.digest, true));
        assert!(stamp_matches(&all_text, &base.digest, false));
        assert!(stamp_matches(&all_text, &base.digest, true));
        assert_eq!(parse_stamp_counts(&all_text), (500, 500));
        assert_eq!(parse_stamp_counts(&used_text), (7302, 93895));
        assert!(stamp_matches(&used_text, &base.digest, true));
        assert!(!stamp_matches(&used_text, &base.digest, false));
        assert!(!stamp_matches(&format_stamp(&switch_changed, false, 500, 500), &base.digest, true));

        // Reason diff identifies the exact invalidated component(s).
        assert_eq!(diff_stamp_reasons(None, &base, true), vec!["no_stamp"]);
        assert_eq!(diff_stamp_reasons(Some("v2 all x 1\n"), &base, true), vec!["legacy_stamp"]);
        assert!(diff_stamp_reasons(Some(&all_text), &other_commit, true).is_empty());
        assert_eq!(diff_stamp_reasons(Some(&used_text), &base, false), vec!["mode_upgrade"]);
        assert_eq!(
            diff_stamp_reasons(Some(&all_text), &switch_changed, true),
            vec!["switches(LARP_INDIRECTION_TABLE)"]
        );
        assert!(diff_stamp_reasons(Some(&all_text), &heat_haze, true).is_empty());
        assert_eq!(
            diff_stamp_reasons(Some(&all_text), &distant_rt, true),
            vec!["env(LARP_DISTANT_RT_SHADOWS)"]
        );
        assert_eq!(diff_stamp_reasons(Some(&all_text), &src_changed, true), vec!["translator_core"]);
        assert_eq!(diff_stamp_reasons(Some(&all_text), &rules_changed, true), vec!["rules_tables"]);
        assert_eq!(diff_stamp_reasons(Some(&all_text), &scope_changed, true), vec!["hardware_scope"]);
        assert_eq!(diff_stamp_reasons(Some(&all_text), &rep_changed, true), vec!["shader_replace"]);

        // Worker batch tag stays unchanged for single-batch shards and unique for multi-batch.
        assert_eq!(worker_batch_tag("w0-1-0", 0, 1), "w0-1-0");
        assert_eq!(worker_batch_tag("w0-1-0", 0, 3), "w0-1-0-b0");
        assert_eq!(worker_batch_tag("w0-1-0", 2, 3), "w0-1-0-b2");
    }

    #[test]
    fn prepare_mode_parse_and_stamp_isolation() {
        use clap::ValueEnum;
        assert_eq!(PrepareMode::default(), PrepareMode::Full);
        assert_eq!(PrepareMode::from_str("full", false), Ok(PrepareMode::Full));
        assert_eq!(PrepareMode::from_str("fast", false), Ok(PrepareMode::Fast));
        assert_eq!(PrepareMode::from_str("FAST", true), Ok(PrepareMode::Fast));
        assert!(PrepareMode::from_str("fast", true).is_ok());
        assert!(PrepareMode::from_str("turbo", false).is_err());
        assert!(PrepareMode::from_str("", true).is_err());
        assert_eq!(PrepareMode::Full.as_str(), "full");
        assert_eq!(PrepareMode::Fast.as_str(), "fast");
        assert_ne!(STAMP_FILE, FAST_STAMP_FILE);

        let dir = Path::new(r"C:\cache\pipelines");
        let base = compute_stamp_components(
            "abc12345",
            "src1",
            &[],
            "rules1",
            "amd1",
            dir,
            Some("blobs-a"),
            "rep1",
            Vec::<(OsString, OsString)>::new(),
        );
        let full_all = format_stamp_for(&base, false, PrepareMode::Full, 500, 500);
        let full_used = format_stamp_for(&base, true, PrepareMode::Full, 120, 500);
        let fast_all = format_stamp_for(&base, false, PrepareMode::Fast, 500, 500);
        let fast_used = format_stamp_for(&base, true, PrepareMode::Fast, 120, 500);
        let legacy_full_used = format!(
            "version={STAMP_PREFIX}\nmode=used\ndigest={}\ntotal=120\nlisted=500\n",
            base.digest
        );
        let bogus_prepare = format!(
            "version={STAMP_PREFIX}\nmode=all\nprepare_mode=bogus\ndigest={}\ntotal=500\nlisted=500\n",
            base.digest
        );

        // Fast stamp must NEVER satisfy Full checks (even if copied onto STAMP_FILE).
        assert!(!stamp_matches(&fast_all, &base.digest, false));
        assert!(!stamp_matches(&fast_all, &base.digest, true));
        assert!(!stamp_matches(&fast_used, &base.digest, true));
        assert_eq!(
            diff_stamp_reasons(Some(&fast_all), &base, true),
            vec!["prepare_mode_upgrade"]
        );
        assert!(diff_stamp_reasons_for(Some(&fast_all), &base, true, PrepareMode::Fast).is_empty());
        assert_eq!(
            select_warm_stamp(PrepareMode::Full, Some(&fast_all), true, Some(&fast_all), &base.digest, true),
            None
        );

        // Full stamp (including legacy v3 without prepare_mode) satisfies both Full and Fast.
        assert!(stamp_matches(&legacy_full_used, &base.digest, true));
        assert!(stamp_matches_for(&legacy_full_used, &base.digest, true, PrepareMode::Fast));
        assert!(stamp_matches(&full_all, &base.digest, false));
        assert!(stamp_matches_for(&full_all, &base.digest, false, PrepareMode::Fast));
        assert_eq!(
            select_warm_stamp(PrepareMode::Full, Some(&full_used), true, None, &base.digest, true),
            Some(("full", full_used.as_str()))
        );
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, Some(&full_used), true, None, &base.digest, true),
            Some(("full", full_used.as_str()))
        );
        // Full `used` stamp does not satisfy `all` (full or fast).
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, Some(&full_used), true, None, &base.digest, false),
            None
        );

        // Matching fast stamp satisfies Fast `--if-needed` even without pipeline blob cache.
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, None, false, Some(&fast_used), &base.digest, true),
            Some(("fast", fast_used.as_str()))
        );
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, None, false, Some(&fast_all), &base.digest, false),
            Some(("fast", fast_all.as_str()))
        );
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, None, false, Some(&fast_used), &base.digest, false),
            None
        );
        // Full stamp with empty pipeline cache does not satisfy Full or Fast without fast stamp.
        assert_eq!(
            select_warm_stamp(PrepareMode::Fast, Some(&full_all), false, None, &base.digest, true),
            None
        );
        // Unknown prepare_mode is rejected for both Full and Fast.
        assert!(!stamp_matches_for(&bogus_prepare, &base.digest, true, PrepareMode::Full));
        assert!(!stamp_matches_for(&bogus_prepare, &base.digest, true, PrepareMode::Fast));

        // write_fast_stamp writes FAST_STAMP_FILE cleanly and refuses to downgrade all -> used.
        let tmp = std::env::temp_dir().join(format!(
            "larp-fast-stamp-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let fast_path = tmp.join(FAST_STAMP_FILE);
        write_fast_stamp(&fast_path, &base, false, 500, 500);
        let written_all = std::fs::read_to_string(&fast_path).unwrap();
        assert!(!tmp.join(STAMP_FILE).exists());
        assert!(written_all.contains("prepare_mode=fast"));
        assert!(written_all.contains("mode=all"));
        write_fast_stamp(&fast_path, &base, true, 120, 500);
        let after_used = std::fs::read_to_string(&fast_path).unwrap();
        assert!(after_used.contains("mode=all"));
        assert!(!stamp_matches(&after_used, &base.digest, true));
        assert!(stamp_matches_for(&after_used, &base.digest, true, PrepareMode::Fast));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stamp_digest_tracks_tune_json_and_override_file_contents() {
        let dir = std::env::temp_dir().join(format!(
            "larp-precompile-tune-stamp-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let make = |exe_dir: Option<&Path>, pairs: &[(&str, &str)]| {
            compute_stamp_components_with_exe_dir(
                "abc12345",
                "src1",
                &[],
                "rules1",
                "amd1",
                Path::new(r"C:\cache\pipelines"),
                Some("blobs-a"),
                "rep1",
                exe_dir,
                pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))),
            )
        };
        let baseline = make(None, &[]);
        assert!(baseline.tune.is_empty());
        assert_eq!(make(Some(&dir), &[]).digest, baseline.digest);

        // Explicit LARP_SHADER_TUNE_JSON edits at the SAME path must invalidate the stamp.
        let explicit = dir.join("custom_tune.json");
        std::fs::write(&explicit, b"{\"0000000000000001\":{}}").unwrap();
        let explicit_str = explicit.to_string_lossy().into_owned();
        let exp_a = make(Some(&dir), &[("LARP_SHADER_TUNE_JSON", &explicit_str)]);
        assert!(!exp_a.tune.is_empty());
        let exp_a_text = format_stamp(&exp_a, false, 10, 10);
        std::fs::write(&explicit, b"{\"0000000000000002\":{}}").unwrap();
        let exp_b = make(Some(&dir), &[("LARP_SHADER_TUNE_JSON", &explicit_str)]);
        assert_ne!(exp_a.digest, exp_b.digest);
        assert_eq!(diff_stamp_reasons(Some(&exp_a_text), &exp_b, true), vec!["shader_tune"]);

        // Exe-adjacent shader_tune_table.json is tracked when env is unset, skipped when =0.
        let adj = dir.join("shader_tune_table.json");
        std::fs::write(&adj, b"{\"a\":1}").unwrap();
        let adj_a = make(Some(&dir), &[]);
        assert_ne!(adj_a.digest, baseline.digest);
        std::fs::write(&adj, b"{\"a\":2}").unwrap();
        let adj_b = make(Some(&dir), &[]);
        assert_ne!(adj_b.digest, adj_a.digest);
        let adj_off = make(Some(&dir), &[("LARP_SHADER_TUNE_JSON", "0")]);
        assert_ne!(adj_off.digest, adj_b.digest);
        std::fs::remove_file(&adj).unwrap();
        assert_eq!(make(Some(&dir), &[]).digest, baseline.digest);

        // Sorted shader_overrides/*.json invalidates when added or edited.
        let ov = dir.join("shader_overrides");
        std::fs::create_dir_all(&ov).unwrap();
        std::fs::write(ov.join("notes.txt"), b"ignored").unwrap();
        assert_eq!(make(Some(&dir), &[]).digest, baseline.digest);
        std::fs::write(ov.join("pack.json"), b"{\"p\":1}").unwrap();
        let ov_a = make(Some(&dir), &[]);
        assert_ne!(ov_a.digest, baseline.digest);
        let ov_a_text = format_stamp(&ov_a, false, 10, 10);
        std::fs::write(ov.join("pack.json"), b"{\"p\":2}").unwrap();
        let ov_b = make(Some(&dir), &[]);
        assert_ne!(ov_b.digest, ov_a.digest);
        assert_eq!(diff_stamp_reasons(Some(&ov_a_text), &ov_b, true), vec!["shader_tune"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn groups_keep_first_seen_order_and_sum_weights() {
        let groups = group_by_primary([
            (0, "a", 5),
            (1, "b", 3),
            (2, "a", 0),
            (3, "c", 9),
            (4, "b", 1),
        ]);
        assert_eq!(
            groups,
            [
                Group { ordinals: vec![0, 2], weight: 6 },
                Group { ordinals: vec![1, 4], weight: 4 },
                Group { ordinals: vec![3], weight: 9 },
            ]
        );
    }

    #[test]
    fn lpt_balances_bins_without_splitting_a_group() {
        let records: Vec<(u32, String, u64)> = (0..200u32)
            .map(|o| (o, format!("s{}", o % 37), u64::from(1 + (o * 7919) % 101)))
            .collect();
        let groups = group_by_primary(records.iter().map(|(o, p, w)| (*o, p.as_str(), *w)));
        let group_of: HashMap<u32, usize> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, group)| group.ordinals.iter().map(move |&o| (o, g)))
            .collect();
        let total: u64 = groups.iter().map(|g| g.weight).sum();
        let heaviest = groups.iter().map(|g| g.weight).max().unwrap();
        let packed = lpt_pack(groups, 4);
        assert_eq!(packed.len(), 4);
        let mut seen: Vec<u32> = packed.iter().flat_map(|(_, o)| o.iter().copied()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..200).collect::<Vec<_>>());
        let mut bin_of_group: HashMap<usize, usize> = HashMap::new();
        for (bin, (_, ordinals)) in packed.iter().enumerate() {
            for o in ordinals {
                assert_eq!(*bin_of_group.entry(group_of[o]).or_insert(bin), bin);
            }
        }
        let loads: Vec<u64> = packed.iter().map(|(load, _)| *load).collect();
        assert_eq!(loads.iter().sum::<u64>(), total);
        assert!(loads.iter().max().unwrap() - loads.iter().min().unwrap() <= heaviest);
    }

    #[test]
    fn a_single_in_flight_crash_is_confirmed_alone_before_its_record_is_marked_faulty() {
        let mut run = ShardRun::new(vec![10, 11, 12, 13]);
        assert_eq!(run.next(), Next::Normal(vec![10, 11, 12, 13]));
        run.started(10);
        run.finished(10, true, false);
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert!(run.faulty().is_empty());
        assert_eq!(run.next(), Next::Isolated(11));
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed).faulty, [11]);
        assert_eq!(run.next(), Next::Normal(vec![12, 13]));
        run.started(12);
        run.finished(12, true, false);
        run.started(13);
        run.finished(13, true, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [11]);
    }

    #[test]
    fn shard_run_isolates_several_in_flight_records_one_thread_at_a_time() {
        let mut run = ShardRun::new(vec![1, 2, 3, 4]);
        run.started(1);
        run.started(2);
        run.started(3);
        run.finished(1, true, false);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(2));
        run.started(2);
        run.finished(2, true, false);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(3));
        run.started(3);
        assert_eq!(run.exited(Exit::Crashed).faulty, [3]);
        assert_eq!(run.next(), Next::Normal(vec![4]));
        run.started(4);
        run.finished(4, true, false);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [3]);
    }

    #[test]
    fn shard_run_gives_up_after_repeated_exits_without_progress() {
        let mut run = ShardRun::new(vec![5, 6]);
        for _ in 0..STARTUP_FAILURES - 1 {
            assert_eq!(run.exited(Exit::Crashed), Exited::default());
            assert_eq!(run.next(), Next::Normal(vec![5, 6]));
        }
        run.started(5);
        run.finished(5, true, false);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Normal(vec![6]));
        for _ in 0..STARTUP_FAILURES {
            run.exited(Exit::Crashed);
        }
        assert_eq!(run.next(), Next::GaveUp);
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_hung_single_record_is_left_for_the_next_run_instead_of_marked_faulty() {
        let mut run = ShardRun::new(vec![1, 2, 3]);
        run.started(1);
        run.finished(1, true, false);
        run.started(2);
        let exited = run.exited(Exit::Hung);
        assert_eq!(exited.abandoned, [2]);
        assert_eq!(exited.requeued, [(1, true, false)]);
        assert!(exited.faulty.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![1, 3]));
        assert!(verdict(&[], run.abandoned(), 0).is_err());
    }

    #[test]
    fn manifest_round_trips_and_rejects_damage() {
        let ordinals = vec![0, 7, u32::MAX, 3];
        let bytes = encode_manifest(&ordinals);
        assert_eq!(decode_manifest(&bytes), Some(ordinals));
        assert_eq!(decode_manifest(&encode_manifest(&[])), Some(Vec::new()));
        assert_eq!(decode_manifest(&bytes[..bytes.len() - 1]), None);
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert_eq!(decode_manifest(&wrong), None);
    }

    #[test]
    fn worker_lines_parse_and_other_output_is_ignored() {
        assert_eq!(parse_line("@pc start 42\r\n"), Some(Line::Start(42)));
        assert_eq!(parse_line("@pc done 42 1"), Some(Line::Done(42, true, false)));
        assert_eq!(parse_line("@pc done 43 0"), Some(Line::Done(43, false, false)));
        assert_eq!(parse_line("@pc done 44 1 d"), Some(Line::Done(44, true, true)));
        assert_eq!(parse_line("@pc done 45 d"), Some(Line::Done(45, true, true)));
        assert_eq!(
            parse_line("@pc scope C:\\c\\p d\\blobs-x"),
            Some(Line::Scope(PathBuf::from("C:\\c\\p d\\blobs-x")))
        );
        assert_eq!(
            parse_line("@pc dxcache status 0"),
            Some(Line::DiskCache("status 0".to_owned()))
        );
        assert_eq!(parse_line("@pc shaders 120 3"), Some(Line::Shaders(120, 3)));
        assert_eq!(parse_line("@pc eta 1200 3400"), Some(Line::Eta(1200, 3400)));
        assert_eq!(parse_line("@pc oom 4"), Some(Line::Oom(4)));
        assert_eq!(parse_line("@pc ioerr 2"), Some(Line::IoErr(2)));
        assert_eq!(parse_line("@pc end ok"), Some(Line::End));
        assert_eq!(parse_line("@pc end failed"), None);
        assert_eq!(parse_line("INFO larp: start 1"), None);
        assert!(is_whole(true, 0, 0));
        assert!(!is_whole(false, 0, 0));
        assert!(!is_whole(true, 1, 0));
        assert!(!is_whole(true, 0, 1));
    }

    #[test]
    fn progress_watch_resets_after_progress_and_tightens_after_fault() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let mut watch = ProgressWatch::new(start, 77_130, 0);
        assert_eq!(watch.observe(at(90), 84_600, 4), Duration::ZERO);
        assert_eq!(watch.observe(at(95), 84_600, 0), Duration::ZERO);
        let normal = Duration::from_secs(180);
        let fault = Duration::from_secs(120);
        assert!(!progress_stalled(3, watch.observe(at(214), 84_600, 0), true, normal, fault));
        let idle = watch.observe(at(215), 84_600, 0);
        assert!(progress_stalled(3, idle, true, normal, fault));
        assert!(!progress_stalled(3, idle, false, normal, fault));
        assert!(progress_stalled(3, watch.observe(at(275), 84_600, 0), false, normal, fault));
        assert!(!progress_stalled(0, idle, true, normal, fault));
    }

    #[test]
    fn worker_exit_and_translation_threads() {
        assert_eq!(exit_of(true, true, false, false), Exit::Clean);
        assert_eq!(exit_of(true, false, false, false), Exit::Failed);
        assert_eq!(exit_of(false, false, false, true), Exit::Crashed);
        assert_eq!(exit_of(false, false, true, true), Exit::Hung);
        assert_eq!(translate_threads(32, Some(16)), 8);
        assert_eq!(translate_threads(32, Some(24)), 12);
        assert_eq!(translate_threads(32, Some(64)), 32);
    }

    #[test]
    fn amd_dxc_cache_threshold_ownership_and_instance_check() {
        assert!(amd_cache_file_owned_by_exe("larp.1234abcd.parc", "larp"));
        assert!(amd_cache_file_owned_by_exe("LARP_cache.bin", "larp"));
        assert!(amd_cache_file_owned_by_exe("larp-dx12.bin", "larp"));
        assert!(!amd_cache_file_owned_by_exe("othergame.larp.bin", "larp"));
        assert!(!amd_cache_file_owned_by_exe("la.bin", "larp"));
        assert!(!amd_cache_file_owned_by_exe("ab.bin", "ab"));

        let procs = [
            (100u32, "larp.exe".to_owned()),
            (200u32, "larp.exe".to_owned()),
            (300u32, "explorer.exe".to_owned()),
        ];
        assert!(!has_other_instance(&procs, 200, 100, "larp.exe"));
        assert!(has_other_instance(&procs, 200, 999, "larp.exe"));
        assert!(has_other_instance(
            &[
                (100u32, "LARP.EXE".to_owned()),
                (200u32, "larp.exe".to_owned()),
                (400u32, "larp.exe".to_owned()),
            ],
            200,
            100,
            "larp.exe"
        ));

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bc-amd-dxc-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let owned_file = dir.join("larp.001.parc");
        let other_file = dir.join("other.001.parc");
        std::fs::write(&owned_file, vec![0u8; 32]).unwrap();
        std::fs::write(&other_file, vec![0u8; 64]).unwrap();
        let exe = Path::new(r"C:\Users\Secret\Games\larp.exe");

        // Skip when another game instance is open or size <= threshold.
        assert_eq!(maybe_purge_amd_dxc_cache_with_threshold(&dir, Some(exe), true, 16), (0, 0));
        assert!(owned_file.exists());
        assert_eq!(maybe_purge_amd_dxc_cache_with_threshold(&dir, Some(exe), false, 32), (0, 0));
        assert!(owned_file.exists());

        // Purge only exe-owned files when size > threshold.
        assert_eq!(maybe_purge_amd_dxc_cache_with_threshold(&dir, Some(exe), false, 16), (32, 1));
        assert!(!owned_file.exists());
        assert!(other_file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn amd_device_refusal_retry_once_before_poison_and_uncompiled_check() {
        assert!(is_amd_device_refusal(true, Some(DEVICE_REMOVED_EXIT_CODE), false, false, true));
        assert!(is_amd_device_refusal(true, Some(1), false, true, false));
        assert!(!is_amd_device_refusal(false, Some(DEVICE_REMOVED_EXIT_CODE), false, false, true));
        assert!(!is_amd_device_refusal(true, Some(DEVICE_REMOVED_EXIT_CODE), true, false, true));
        assert!(!is_amd_device_refusal(true, Some(-1073741819), false, false, true));

        let pool = WorkerPool::new(3);
        assert_eq!(pool.cap(), 3);
        assert_eq!(pool.decrement_cap(), 2);
        assert_eq!(pool.decrement_cap(), 1);
        assert_eq!(pool.decrement_cap(), 1);

        // AMD device refusal requeues completed-but-unflushed records on crash.
        let mut amd_run = ShardRun::new(vec![10, 11, 12]);
        assert_eq!(amd_run.next(), Next::Normal(vec![10, 11, 12]));
        amd_run.started(10);
        amd_run.finished(10, true, false);
        amd_run.started(11);
        let exited = amd_run.exited_with_options(Exit::Crashed, true);
        assert_eq!(exited.requeued, [(10, true, false)]);
        assert_eq!(amd_run.next(), Next::Isolated(11));

        // First isolated crash/hang retries once alone before poisoning/abandoning.
        let mut retried = HashSet::new();
        amd_run.started(11);
        let first_iso = amd_run.exited(Exit::Crashed);
        assert_eq!(first_iso.faulty, [11]);
        assert!(should_retry_solo_before_poison(&mut retried, 11));
        amd_run.requeue_solo(11);
        assert!(amd_run.faulty().is_empty());
        assert_eq!(amd_run.next(), Next::Isolated(11));
        amd_run.started(11);
        let second_iso = amd_run.exited(Exit::Crashed);
        assert_eq!(second_iso.faulty, [11]);
        assert!(!should_retry_solo_before_poison(&mut retried, 11));

        let mut hang_run = ShardRun::new(vec![20]);
        let mut hang_retried = HashSet::new();
        hang_run.started(20);
        assert_eq!(hang_run.exited(Exit::Hung).abandoned, [20]);
        assert!(should_retry_solo_before_poison(&mut hang_retried, 20));
        hang_run.requeue_solo(20);
        assert!(hang_run.abandoned().is_empty());
        assert_eq!(hang_run.next(), Next::Isolated(20));
        hang_run.started(20);
        assert_eq!(hang_run.exited(Exit::Hung).abandoned, [20]);
        assert!(!should_retry_solo_before_poison(&mut hang_retried, 20));

        assert!(check_uncompiled_ordinals(10, 10, 0).is_ok());
        assert!(check_uncompiled_ordinals(10, 9, 0).is_err());
        assert!(check_uncompiled_ordinals(10, 10, 1).is_err());
    }

    #[test]
    fn amd_zero_hit_warning_redacts_full_path_to_basename_only() {
        let win_exe = Path::new(r"C:\Users\SecretUser\Games\larp.exe");
        let unix_exe = Path::new("/home/secret/games/larp.exe");
        assert_eq!(exe_basename_only(Some(win_exe)), "larp.exe");
        assert_eq!(exe_basename_only(Some(unix_exe)), "larp.exe");
        assert_eq!(exe_basename_only(None), "unknown.exe");

        assert_eq!(format_amd_zero_hit_warning(Some(win_exe), "lookup", 0, 0), None);
        assert_eq!(format_amd_zero_hit_warning(Some(win_exe), "lookup", 10, 1), None);
        let msg = format_amd_zero_hit_warning(Some(win_exe), "lookup", 10, 0).unwrap();
        assert!(msg.contains("larp.exe"));
        assert!(msg.contains("0%"));
        assert!(msg.contains("(0/10 hits)"));
        assert!(!msg.contains("SecretUser"));
        assert!(!msg.contains("Users"));
        assert!(!msg.contains("Games"));
        assert!(!msg.contains("C:"));
        assert!(!msg.contains('\\'));
        let unix_msg = format_amd_zero_hit_warning(Some(unix_exe), "lookup", 10, 0).unwrap();
        assert!(unix_msg.contains("larp.exe"));
        assert!(!unix_msg.contains("/home"));
        assert!(!unix_msg.contains("secret"));
    }

    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn win32_job_struct_abi_sizes_match_windows_sdk() {
        assert_eq!(std::mem::size_of::<shard_job::JOBOBJECT_BASIC_LIMIT_INFORMATION>(), 64);
        assert_eq!(std::mem::size_of::<shard_job::IO_COUNTERS>(), 48);
        assert_eq!(std::mem::size_of::<shard_job::JOBOBJECT_EXTENDED_LIMIT_INFORMATION>(), 144);
    }
}

/// Driver-blobs pre-warm state ledger & ordering helpers (`W9C+-2` / `26-mandy 532e68d6c`).
///
/// Tracks `warm-driver-blobs.txt` completion marks per `(exe, driver blobs folder)`,
/// abandons a mark after two non-interrupt failures, and orders kept blobs as
/// `early -> slow (longest first) -> rest`, skipping `warm-bad.txt` exclusions.
///
/// Note: `WarmDriverBlobsMode` / `parse_mode` / `mark` match
/// `larp_gpu::pipeline::blobs::{WarmDriverBlobsMode, parse_warm_driver_blobs_mode, warm_driver_blobs_mark}`
/// byte-for-byte until `crates/larp-gpu/src/pipeline.rs` re-exports `blobs::*`.
pub(crate) mod driver_blobs {
    use std::collections::{HashMap, HashSet};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    pub(crate) const MARK_FILE: &str = "warm-driver-blobs.txt";
    const INTERRUPT_STATUS: &str = "0xc000013a";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Mode {
        Off,
        Early,
        All,
    }

    pub(crate) fn parse_mode(raw: Option<&str>) -> Mode {
        match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false" | "no") => Mode::Off,
            Some("all" | "full") => Mode::All,
            _ => Mode::Early,
        }
    }

    pub(crate) fn mode() -> Mode {
        parse_mode(
            std::env::var("LARP_WARM_DRIVER_BLOBS")
                .or_else(|_| std::env::var("LEONIDA_WARM_DRIVER_BLOBS"))
                .ok()
                .as_deref(),
        )
    }

    /// Computes the deterministic 16-hex mark written to `warm-driver-blobs.txt`
    /// (matches `larp_gpu::pipeline::blobs::warm_driver_blobs_mark`).
    pub(crate) fn mark(exe_path: &Path, exe_len: u64, exe_mtime_secs: u64, blobs_folder: &str) -> String {
        let mut h = blake3::Hasher::new();
        h.update(exe_path.to_string_lossy().as_bytes());
        h.update(&[0]);
        h.update(&exe_len.to_le_bytes());
        h.update(&exe_mtime_secs.to_le_bytes());
        h.update(blobs_folder.as_bytes());
        h.finalize().to_hex()[..16].to_owned()
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Scope {
        Listed,
        All,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Due {
        Due,
        Done(&'static str),
        GaveUp,
    }

    /// Reads `(canonical_lowercase_path, len, mtime_secs)` for `exe`.
    pub(crate) fn exe_identity(exe: &Path) -> Option<(PathBuf, u64, u64)> {
        let meta = std::fs::metadata(exe).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let norm = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
        Some((PathBuf::from(norm.to_string_lossy().to_ascii_lowercase()), meta.len(), mtime))
    }

    /// Evaluates the current `warm-driver-blobs.txt` mark status for `exe` and the
    /// active hardware adapter scope under `pipelines_dir`.
    pub(crate) fn check_due(pipelines_dir: &Path, exe: Option<&Path>) -> Option<(String, Scope, Due)> {
        let scope = match mode() {
            Mode::Off => return None,
            Mode::Early => Scope::Listed,
            Mode::All => Scope::All,
        };
        let exe = exe?;
        let (norm_exe, len, mtime) = exe_identity(exe)?;
        let scope_dir = larp_hle::precompile::probe_scope(pipelines_dir)?;
        let folder = scope_dir.file_name()?.to_string_lossy();
        let m = mark(&norm_exe, len, mtime, &folder);
        let text = std::fs::read_to_string(pipelines_dir.join(MARK_FILE)).unwrap_or_default();
        let status = due(&text, &m, scope);
        Some((m, scope, status))
    }

    /// Logs lightweight read-only `LARP_WARM_DRIVER_BLOBS` mark status at startup.
    pub(crate) fn log_startup_status(pipelines_dir: &Path, exe: Option<&Path>) {
        if let Some((mark, scope, status)) = check_due(pipelines_dir, exe) {
            tracing::debug!(
                %mark,
                ?scope,
                ?status,
                "driver blobs: startup warm-driver-blobs.txt mark status"
            );
        }
    }

    /// Appends a completion or failure entry to `<pipelines_dir>/warm-driver-blobs.txt`.
    pub(crate) fn append_mark(pipelines_dir: &Path, mark: &str, entry: &str) -> std::io::Result<()> {
        std::fs::create_dir_all(pipelines_dir)?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(pipelines_dir.join(MARK_FILE))?;
        writeln!(f, "{mark} {entry}")
    }

    /// Records the result of an offline `precompile` run into `warm-driver-blobs.txt`.
    pub(crate) fn record_outcome(
        pipelines_dir: &Path,
        exe: Option<&Path>,
        used_only: bool,
        outcome: std::result::Result<(), String>,
    ) {
        let Some(exe) = exe else { return };
        let Some((norm_exe, len, mtime)) = exe_identity(exe) else { return };
        let Some(scope_dir) = larp_hle::precompile::probe_scope(pipelines_dir) else { return };
        let Some(folder) = scope_dir.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            return;
        };
        let m = mark(&norm_exe, len, mtime, &folder);
        let entry = match outcome {
            Ok(()) => if used_only { "early".to_owned() } else { "all".to_owned() },
            Err(why) => format!("failed {}", why.replace(['\r', '\n'], " ")),
        };
        if let Err(e) = append_mark(pipelines_dir, &m, &entry) {
            tracing::debug!(error = %e, "driver blobs: could not append warm-driver-blobs.txt mark");
        }
    }

    /// Evaluates whether the driver-blobs warm step is due for `mark` under `scope`
    /// given the contents of `warm-driver-blobs.txt`.
    pub(crate) fn due(text: &str, mark: &str, scope: Scope) -> Due {
        let mut failures = 0u32;
        let mut done: Option<&'static str> = None;
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            let Some((line_mark, rest)) = line.split_once(char::is_whitespace) else {
                continue;
            };
            if line_mark != mark {
                continue;
            }
            let rest = rest.trim();
            if rest == "all" {
                done = Some("all");
            } else if rest == "early" && done.is_none() {
                done = Some("early");
            } else if rest.starts_with("failed") && !rest.contains(INTERRUPT_STATUS) {
                failures = failures.saturating_add(1);
            }
        }
        match (done, scope) {
            (Some("all"), _) => Due::Done("all"),
            (Some("early"), Scope::Listed) => Due::Done("early"),
            _ if failures >= 2 => Due::GaveUp,
            _ => Due::Due,
        }
    }

    /// Orders pipeline book indices as: early (longest slow time first, then key),
    /// slow (longest first, then key), then optionally the remaining entries (`all`),
    /// skipping excluded/suspect keys and deduplicating duplicate keys.
    #[allow(dead_code)]
    pub(crate) fn order(
        keys: &[String],
        early: &HashSet<&str>,
        slow: &HashMap<&str, f64>,
        excluded: &HashSet<&str>,
        suspect: &HashSet<&str>,
        all: bool,
    ) -> (Vec<usize>, [usize; 3]) {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut e_list: Vec<usize> = Vec::new();
        let mut s_list: Vec<usize> = Vec::new();
        let mut r_list: Vec<usize> = Vec::new();
        for (idx, key) in keys.iter().enumerate() {
            let k = key.as_str();
            if excluded.contains(k) || suspect.contains(k) || !seen.insert(k) {
                continue;
            }
            if early.contains(k) {
                e_list.push(idx);
            } else if slow.contains_key(k) {
                s_list.push(idx);
            } else if all {
                r_list.push(idx);
            }
        }
        let sort_bucket = |bucket: &mut Vec<usize>| {
            bucket.sort_by(|&a, &b| {
                let ta = slow.get(keys[a].as_str()).copied().unwrap_or(0.0);
                let tb = slow.get(keys[b].as_str()).copied().unwrap_or(0.0);
                tb.total_cmp(&ta).then_with(|| keys[a].cmp(&keys[b]))
            });
        };
        sort_bucket(&mut e_list);
        sort_bucket(&mut s_list);
        sort_bucket(&mut r_list);
        let counts = [e_list.len(), s_list.len(), r_list.len()];
        let mut out = Vec::with_capacity(e_list.len() + s_list.len() + r_list.len());
        out.extend(e_list);
        out.extend(s_list);
        out.extend(r_list);
        (out, counts)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn driver_blobs_mode_mark_due_and_ordering() {
            assert_eq!(parse_mode(None), Mode::Early);
            assert_eq!(parse_mode(Some("all")), Mode::All);
            assert_eq!(parse_mode(Some("full")), Mode::All);
            assert_eq!(parse_mode(Some("0")), Mode::Off);
            assert_eq!(parse_mode(Some("off")), Mode::Off);

            let m1 = mark(Path::new("larp.exe"), 1024, 100, "blobs-a");
            let m2 = mark(Path::new("larp.exe"), 1024, 101, "blobs-a");
            assert_eq!(m1.len(), 16);
            assert_ne!(m1, m2);

            let (a, b) = ("aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb");
            assert_eq!(due("", a, Scope::Listed), Due::Due);
            assert_eq!(due(&format!("{b} all # other\n"), b, Scope::All), Due::Done("all"));
            assert_eq!(due(&format!("{a} early\n"), a, Scope::Listed), Due::Done("early"));
            assert_eq!(due(&format!("{a} early\n"), a, Scope::All), Due::Due);
            let once = format!("{a} failed exit code: 0xc0000005\n");
            assert_eq!(due(&once, a, Scope::Listed), Due::Due);
            assert_eq!(due(&format!("{once}{once}"), a, Scope::Listed), Due::GaveUp);
            assert_eq!(
                due(&format!("{once}{a} failed exit code: 0xc000013a\n"), a, Scope::Listed),
                Due::Due
            );

            let dir = std::env::temp_dir().join(format!(
                "larp-driver-blobs-test-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            append_mark(&dir, &m1, "early").unwrap();
            let ledger = std::fs::read_to_string(dir.join(MARK_FILE)).unwrap();
            assert_eq!(due(&ledger, &m1, Scope::Listed), Due::Done("early"));
            assert_eq!(due(&ledger, &m1, Scope::All), Due::Due);
            let _ = std::fs::remove_dir_all(&dir);

            let keys: Vec<String> = ["r2", "s1", "e2", "x", "e1", "s2", "r1", "e3", "q", "e1"]
                .iter()
                .map(|k| (*k).to_owned())
                .collect();
            let early: HashSet<&str> = ["e1", "e2", "e3", "gone"].into_iter().collect();
            let slow: HashMap<&str, f64> =
                [("s1", 1200.0), ("s2", 4000.0), ("e3", 2500.0), ("x", 9000.0), ("q", 1500.0)].into_iter().collect();
            let out: HashSet<&str> = ["x"].into_iter().collect();
            let suspect: HashSet<&str> = ["q"].into_iter().collect();
            let (ord, counts) = order(&keys, &early, &slow, &out, &suspect, false);
            let named: Vec<&str> = ord.iter().map(|&n| keys[n].as_str()).collect();
            assert_eq!(named, ["e3", "e1", "e2", "s2", "s1"]);
            assert_eq!(counts, [3, 2, 0]);
        }

        #[test]
        fn stamp_runtime_only_slice_shares_pointer_and_preserves_digest() {
            let slice = super::super::stamp_runtime_only_slice();
            assert_eq!(slice.as_ptr(), larp_game::flags::RUNTIME_ONLY_ENV_VARS.as_ptr());
            assert!(std::ptr::eq(slice, larp_game::flags::RUNTIME_ONLY_ENV_VARS));
            for &var in slice {
                if !larp_shader::SWITCHES.contains(&var) {
                    assert!(
                        !super::super::stamp_env_affects_blobs(var),
                        "stamp_env_affects_blobs({var}) must be false"
                    );
                }
            }
            for &place in larp_game::flags::PLACE_ENV_VARS {
                assert!(
                    !super::super::stamp_env_affects_blobs(place),
                    "stamp_env_affects_blobs({place}) must be false"
                );
            }
            let base = super::super::compute_stamp_components(
                "build",
                "src",
                &[],
                "rules",
                "amd",
                std::path::Path::new("pipelines"),
                Some("scope"),
                "replace",
                Vec::<(std::ffi::OsString, std::ffi::OsString)>::new(),
            );
            let with_rt = super::super::compute_stamp_components(
                "build",
                "src",
                &[],
                "rules",
                "amd",
                std::path::Path::new("pipelines"),
                Some("scope"),
                "replace",
                slice
                    .iter()
                    .map(|&k| (std::ffi::OsString::from(k), std::ffi::OsString::from("1"))),
            );
            assert_eq!(base.digest, with_rt.digest, "runtime-only flags must not bust stamp digest");
            assert_eq!(base.env, with_rt.env);
        }

        #[test]
        fn should_rewarm_tail_skips_small_repeat_compiles() {
            let min = super::super::REWARM_MIN_NEW_PIPELINES;
            assert!(!super::super::should_rewarm_tail(false, false, true, 0, 1));
            assert!(!super::super::should_rewarm_tail(false, false, true, 0, min));
            assert!(!super::super::should_rewarm_tail(false, false, true, 12, 12));
            assert!(!super::super::should_rewarm_tail(false, false, true, min - 1, min));
            assert!(!super::super::should_rewarm_tail(false, false, true, min, min - 1));
            assert!(super::super::should_rewarm_tail(false, false, true, min, min));
            assert!(super::super::should_rewarm_tail(false, false, true, 80_000, 80_000));
            assert!(!super::super::should_rewarm_tail(true, false, true, 80_000, 80_000));
            assert!(!super::super::should_rewarm_tail(false, true, true, 80_000, 80_000));
            assert!(!super::super::should_rewarm_tail(false, false, false, 80_000, 80_000));
        }
    }
}

/// Interactive boot-time auto-precompile gate & child-process launcher.
///
/// Runs before `mods::load_all`, `host_name::apply`, or D3D12 device setup so
/// the game process keeps clean `OnceLock` state and never touches NVIDIA's
/// disk-cache disable API directly. Warm stamps return immediately (0 s wait,
/// 0 child spawn); missing catalogs, benchmarks, Safe Mode, diagnostics,
/// non-interactive stdin/stdout, `--no-precompile`, `LARP_AUTO_PRECOMPILE=0`,
/// and legacy `LARP_FAST_PLAY=1` all bypass silently.
pub(crate) mod auto {
    use std::io::{IsTerminal, Write};
    use std::process::{Command, Stdio};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use super::{STAMP_FILE, compute_stamp_components, stamp_matches};

    const COUNTDOWN_SECS: u64 = 3;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum AutoMode {
        Off,
        Used,
        All,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct GateInput {
        pub(crate) execute: bool,
        pub(crate) no_precompile_flag: bool,
        pub(crate) env_mode: AutoMode,
        pub(crate) legacy_fast_play: bool,
        pub(crate) is_bench: bool,
        pub(crate) is_safe_mode: bool,
        pub(crate) is_diagnostics_build: bool,
        pub(crate) diag_env_active: bool,
        pub(crate) is_interactive_tty: bool,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct CheckSummary {
        pub(crate) listed: usize,
        pub(crate) selected: usize,
        pub(crate) cached: usize,
        pub(crate) to_compile: usize,
        pub(crate) needs_rebuild: bool,
        pub(crate) mode: String,
        pub(crate) reasons: String,
    }

    pub(crate) fn parse_auto_mode(raw: Option<&str>) -> AutoMode {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("" | "1" | "true" | "on" | "yes" | "auto" | "used" | "used_only") => {
                AutoMode::Used
            }
            Some("all" | "full") => AutoMode::All,
            Some("0" | "false" | "off" | "no" | "skip") => AutoMode::Off,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "LARP_AUTO_PRECOMPILE: expected 0/off, used, or all; using used"
                );
                AutoMode::Used
            }
        }
    }

    pub(crate) fn decide_auto_mode(g: GateInput) -> Option<AutoMode> {
        if !g.execute
            || g.no_precompile_flag
            || g.legacy_fast_play
            || g.is_bench
            || g.is_safe_mode
            || g.is_diagnostics_build
            || g.diag_env_active
            || !g.is_interactive_tty
        {
            return None;
        }
        match g.env_mode {
            AutoMode::Off => None,
            AutoMode::Used => Some(AutoMode::Used),
            AutoMode::All => Some(AutoMode::All),
        }
    }

    pub(crate) fn parse_check_line(stdout: &str) -> Option<CheckSummary> {
        let line = stdout.lines().rev().find(|l| l.starts_with("PRECOMPILE_CHECK "))?;
        let mut listed = None;
        let mut selected = None;
        let mut cached = None;
        let mut to_compile = None;
        let mut needs_rebuild = None;
        let mut mode = None;
        let mut reasons = None;
        for tok in line.split_whitespace().skip(1) {
            let Some((k, v)) = tok.split_once('=') else {
                continue;
            };
            match k {
                "listed" => listed = v.parse::<usize>().ok(),
                "selected" => selected = v.parse::<usize>().ok(),
                "cached" => cached = v.parse::<usize>().ok(),
                "to_compile" => to_compile = v.parse::<usize>().ok(),
                "needs_rebuild" => needs_rebuild = v.parse::<bool>().ok(),
                "mode" => mode = Some(v.to_owned()),
                "reasons" => reasons = Some(v.to_owned()),
                _ => {}
            }
        }
        Some(CheckSummary {
            listed: listed?,
            selected: selected?,
            cached: cached?,
            to_compile: to_compile?,
            needs_rebuild: needs_rebuild?,
            mode: mode.unwrap_or_else(|| "used".to_owned()),
            reasons: reasons.unwrap_or_else(|| "unknown".to_owned()),
        })
    }

    fn env_truthy(name: &str) -> bool {
        std::env::var(name)
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
    }

    fn diag_env_active() -> bool {
        env_truthy("LARP_D3D12_DEBUG") || env_truthy("LARP_CARD_TIMES")
    }

    fn fast_stamp_is_warm(used_only: bool) -> bool {
        let Ok(cfg) = larp_core::Config::load() else {
            return false;
        };
        let Ok(shaders_dir) = cfg.cache_subdir("shaders") else {
            return false;
        };
        let pipelines_dir = crate::run::resolve_pipelines_dir(&cfg, &shaders_dir);
        larp_hle::precompile::set_expected_sdk_version(
            crate::agility::D3D12SDKVersion.load(Ordering::Relaxed),
        );
        let probed_scope = larp_hle::precompile::probe_scope(&pipelines_dir);
        let Some(scope_path) = probed_scope.as_deref() else {
            return false;
        };
        if !larp_hle::precompile::scope_has_cache(scope_path) {
            return false;
        }
        let scope_name = scope_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        let (_, replace_digest_hex) = crate::shader::replace_digest();
        let probed_stamp = compute_stamp_components(
            env!("BC_BUILD_ID"),
            larp_shader::SOURCES,
            larp_shader::SCOPED_DIGESTS,
            larp_shader::RULES_TABLES_DIGEST,
            larp_shader::emit::amd::source(),
            &pipelines_dir,
            scope_name.as_deref(),
            &replace_digest_hex,
            std::env::vars_os(),
        );
        let stamp_path = shaders_dir.join(STAMP_FILE);
        std::fs::read_to_string(&stamp_path)
            .ok()
            .is_some_and(|text| stamp_matches(&text, &probed_stamp.digest, used_only))
    }

    fn run_check_child(exe: &std::path::Path, used_only: bool) -> Option<CheckSummary> {
        let mut cmd = Command::new(exe);
        cmd.arg("precompile");
        if used_only {
            cmd.arg("--used-only");
        }
        cmd.arg("--check")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let out = cmd.output().ok()?;
        if !out.status.success() {
            tracing::warn!(status = %out.status, "auto-precompile: check child exited non-zero; skipping");
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        parse_check_line(&text)
    }

    #[cfg(windows)]
    fn wait_for_skip_key(total: Duration) -> bool {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Console::{
            GetStdHandle, INPUT_RECORD, KEY_EVENT, ReadConsoleInputW, STD_INPUT_HANDLE,
        };
        use windows_sys::Win32::System::Threading::WaitForSingleObject;

        const VK_RETURN: u16 = 0x0D;
        const VK_ESCAPE: u16 = 0x1B;

        // SAFETY: reading standard input console handle returned by Win32.
        let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
        if handle.is_null() || handle == (-1isize as _) {
            std::thread::sleep(total);
            return false;
        }
        let deadline = Instant::now() + total;
        let mut last_secs = u64::MAX;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            let secs_left = remaining.as_secs() + u64::from(remaining.subsec_nanos() > 0);
            if secs_left != last_secs {
                last_secs = secs_left;
                print!("\rprecompile     press Enter (or Esc) to skip in {secs_left}s... ");
                let _ = std::io::stdout().flush();
            }
            let wait_ms = remaining.as_millis().clamp(1, 200) as u32;
            // SAFETY: valid console handle, bounded timeout.
            if unsafe { WaitForSingleObject(handle, wait_ms) } != WAIT_OBJECT_0 {
                continue;
            }
            let mut rec: INPUT_RECORD = unsafe { std::mem::zeroed() };
            let mut read = 0u32;
            // SAFETY: valid handle & initialized single-record buffer.
            if unsafe { ReadConsoleInputW(handle, &mut rec, 1, &mut read) } == 0 || read == 0 {
                continue;
            }
            if rec.EventType == KEY_EVENT as u16 {
                // SAFETY: `EventType == KEY_EVENT`.
                let key = unsafe { rec.Event.KeyEvent };
                if key.bKeyDown != 0 && (key.wVirtualKeyCode == VK_RETURN || key.wVirtualKeyCode == VK_ESCAPE) {
                    return true;
                }
            }
        }
    }

    #[cfg(not(windows))]
    fn wait_for_skip_key(total: Duration) -> bool {
        let _ = total;
        false
    }

    /// Checks whether the shader/PSO cache is stale and, on interactive runs,
    /// offers a 3-second Enter-to-skip countdown before spawning a clean child
    /// `larp precompile` process. Never aborts game launch on precompile failure.
    pub(crate) fn maybe_run(execute: bool, no_precompile_flag: bool, is_safe_mode: bool) {
        let env_mode = parse_auto_mode(std::env::var("LARP_AUTO_PRECOMPILE").ok().as_deref());
        let gate = GateInput {
            execute,
            no_precompile_flag,
            env_mode,
            legacy_fast_play: env_truthy("LARP_FAST_PLAY"),
            is_bench: std::env::var_os("LARP_BENCH").is_some_and(|v| !v.is_empty()),
            is_safe_mode,
            is_diagnostics_build: cfg!(feature = "diagnostics"),
            diag_env_active: diag_env_active(),
            is_interactive_tty: std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
        };
        let Some(mode) = decide_auto_mode(gate) else {
            return;
        };
        let used_only = mode == AutoMode::Used;
        if fast_stamp_is_warm(used_only) {
            return;
        }
        let Ok(exe) = std::env::current_exe() else {
            return;
        };
        let Some(check) = run_check_child(&exe, used_only) else {
            return;
        };
        if check.listed == 0 || check.reasons == "no_catalog" {
            println!("precompile     first launch (no recorded pipeline catalog yet); skipping offline precompile.");
            let _ = std::io::stdout().flush();
            return;
        }
        if !check.needs_rebuild || check.to_compile == 0 {
            return;
        }
        println!(
            "precompile     {} of {} pipeline(s) need compiling (mode={}, reasons={}).",
            check.to_compile, check.selected, check.mode, check.reasons
        );
        let _ = std::io::stdout().flush();
        if wait_for_skip_key(Duration::from_secs(COUNTDOWN_SECS)) {
            println!();
            println!(
                "precompile     skipped; continuing with in-game warmup (pass --no-precompile or LARP_AUTO_PRECOMPILE=0 to skip automatically)."
            );
            let _ = std::io::stdout().flush();
            return;
        }
        println!();
        println!("precompile     starting offline precompiler...");
        let _ = std::io::stdout().flush();
        let mut cmd = Command::new(&exe);
        cmd.arg("precompile");
        if used_only {
            cmd.arg("--used-only");
        }
        cmd.arg("--progress")
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        match cmd.status() {
            Ok(st) if st.success() => {
                println!("precompile     complete; launching game...");
                let _ = std::io::stdout().flush();
            }
            Ok(st) => {
                eprintln!(
                    "precompile     warning: offline precompiler exited with {st}; continuing with in-game warmup."
                );
            }
            Err(e) => {
                eprintln!(
                    "precompile     warning: failed to start offline precompiler ({e}); continuing with in-game warmup."
                );
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn base_gate() -> GateInput {
            GateInput {
                execute: true,
                no_precompile_flag: false,
                env_mode: AutoMode::Used,
                legacy_fast_play: false,
                is_bench: false,
                is_safe_mode: false,
                is_diagnostics_build: false,
                diag_env_active: false,
                is_interactive_tty: true,
            }
        }

        #[test]
        fn parse_auto_mode_defaults_to_used_and_honors_off_and_all() {
            assert_eq!(parse_auto_mode(None), AutoMode::Used);
            assert_eq!(parse_auto_mode(Some("")), AutoMode::Used);
            assert_eq!(parse_auto_mode(Some("1")), AutoMode::Used);
            assert_eq!(parse_auto_mode(Some("used_only")), AutoMode::Used);
            assert_eq!(parse_auto_mode(Some("all")), AutoMode::All);
            assert_eq!(parse_auto_mode(Some("FULL")), AutoMode::All);
            assert_eq!(parse_auto_mode(Some("0")), AutoMode::Off);
            assert_eq!(parse_auto_mode(Some("off")), AutoMode::Off);
            assert_eq!(parse_auto_mode(Some("false")), AutoMode::Off);
        }

        #[test]
        fn decide_auto_mode_bypasses_every_unsafe_or_noninteractive_case() {
            assert_eq!(decide_auto_mode(base_gate()), Some(AutoMode::Used));
            let mut g = base_gate();
            g.env_mode = AutoMode::All;
            assert_eq!(decide_auto_mode(g), Some(AutoMode::All));

            for mutate in [
                (|x: &mut GateInput| x.execute = false) as fn(&mut GateInput),
                |x| x.no_precompile_flag = true,
                |x| x.env_mode = AutoMode::Off,
                |x| x.legacy_fast_play = true,
                |x| x.is_bench = true,
                |x| x.is_safe_mode = true,
                |x| x.is_diagnostics_build = true,
                |x| x.diag_env_active = true,
                |x| x.is_interactive_tty = false,
            ] {
                let mut blocked = base_gate();
                mutate(&mut blocked);
                assert_eq!(decide_auto_mode(blocked), None);
            }
        }

        #[test]
        fn parse_check_line_reads_rebuild_and_no_catalog() {
            let need = "noise\nPRECOMPILE_CHECK listed=94000 selected=7859 cached=7000 to_compile=859 unresolved=0 needs_rebuild=true mode=used fast_stamp=false reasons=translator_sources\n";
            let s = parse_check_line(need).unwrap();
            assert_eq!(s.listed, 94000);
            assert_eq!(s.selected, 7859);
            assert_eq!(s.cached, 7000);
            assert_eq!(s.to_compile, 859);
            assert!(s.needs_rebuild);
            assert_eq!(s.mode, "used");
            assert_eq!(s.reasons, "translator_sources");

            let empty = "PRECOMPILE_CHECK listed=0 selected=0 cached=0 to_compile=0 unresolved=0 needs_rebuild=false mode=used fast_stamp=false reasons=no_catalog\n";
            let e = parse_check_line(empty).unwrap();
            assert_eq!(e.listed, 0);
            assert!(!e.needs_rebuild);
            assert_eq!(e.reasons, "no_catalog");
            assert!(parse_check_line("unrelated output").is_none());
        }
    }
}
