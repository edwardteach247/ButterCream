//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

#[allow(unused_macros)]
macro_rules! println {
    () => { ::larp_core::out::stdout(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stdout(format_args!($($arg)*)) };
}
#[allow(unused_macros)]
macro_rules! eprintln {
    () => { ::larp_core::out::stderr(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stderr(format_args!($($arg)*)) };
}

mod advisor;
mod agility;
mod audio_ring;
mod audio_slots;

/// Exported title static TLS slot index for native script hosts (VISE 0.6.0,
/// `50-larp-nerr a122699`). Returns `u32::MAX` before the title image is mapped.
/// Exported under both `NerrTitleTlsIndex` (VISE `Prepare-ViseCore.py` name)
/// and `LarpTitleTlsIndex`.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "system" fn NerrTitleTlsIndex() -> u32 {
    larp_loader::title_tls_index().unwrap_or(u32::MAX)
}

#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "system" fn LarpTitleTlsIndex() -> u32 {
    larp_loader::title_tls_index().unwrap_or(u32::MAX)
}
#[cfg(not(feature = "diagnostics"))]
mod bigalloc;
mod census;
mod check_files;
mod copyback;
#[cfg(all(windows, target_arch = "x86_64"))]
mod cpu_guard;
mod display_awake;
mod dxccache;
mod effects;
mod hair;
mod heap_events;
mod hooks;
mod host_name;
mod hud_virtual;
mod inspect;
mod instance_list;
mod jobpool;
mod letterbox;
mod loading_frame;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
#[cfg(all(windows, target_arch = "x86_64"))]
mod occlusion;
mod on256_turns;
#[cfg(all(windows, target_arch = "x86_64"))]
mod p78_parallel;
mod pieces;
mod play_log;
mod poolfix;
mod poolfull;
mod precompile;
mod ps5_pro;
mod queue_turn;
mod rr_reflections;
mod rage_opt;
mod ramhooks;
mod recguard;
mod record_queue;
mod record_room;
mod reverb_free;
mod run;
mod safe_mode;
mod script_play;
mod shader;
mod startup_report;
mod steady_reflections;
mod stream_speed;
mod subrender;
mod subrender_lpt;
mod subrender_order;
mod subrender_room;
mod texture_api;
mod thread_policy;
#[cfg(windows)]
mod tdr_cmd;
mod tintfix;
mod titlefixes;
mod translate;
mod vehfree;
mod vehlock;
mod w22_fixes;
mod watchdog_table;
mod water_order;
mod weather;
mod wl3_guards;
mod wl7_safety;
mod zeroing;
mod ziplogs;
mod viper_load;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// Global allocator wrapper reporting allocation refusals (e.g. Windows commit-limit
/// exhaustion, `os error 1455`) without heap allocation before Rust's `handle_alloc_error`
/// fast-fails past VEH (`47-clancy-larp 61f1260` + `f1c2799`).
///
/// Under `--features diagnostics`, `larp_gpu::copystat::HEAP` installs the process
/// `#[global_allocator]` instead.
#[cfg(not(feature = "diagnostics"))]
struct OomGuardAlloc;

#[cfg(not(feature = "diagnostics"))]
unsafe impl std::alloc::GlobalAlloc for OomGuardAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: delegated to `bigalloc::Direct` with caller's invariants.
        let ptr = unsafe { bigalloc::Direct.alloc(layout) };
        oom_hook::refused_if_null(ptr, layout.size())
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: delegated to `bigalloc::Direct` with caller's invariants.
        let ptr = unsafe { bigalloc::Direct.alloc_zeroed(layout) };
        oom_hook::refused_if_null(ptr, layout.size())
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: delegated to `bigalloc::Direct` with caller's invariants.
        unsafe { bigalloc::Direct.dealloc(ptr, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        // SAFETY: delegated to `bigalloc::Direct` with caller's invariants.
        let out = unsafe { bigalloc::Direct.realloc(ptr, layout, new_size) };
        oom_hook::refused_if_null(out, new_size)
    }
}

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static GLOBAL: OomGuardAlloc = OomGuardAlloc;

/// Publishes the `crashes.log` path as a pre-encoded NUL-terminated UTF-16 buffer
/// so [`oom_hook`] can append an allocation-free Win32 1455 report if memory runs out.
pub(crate) fn set_oom_crash_log(path: &std::path::Path) {
    oom_hook::set_crash_log(path);
}

#[cfg_attr(feature = "diagnostics", allow(dead_code))]
mod oom_hook {
    use std::fmt::Write as _;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    static LOG_WIDE: OnceLock<Vec<u16>> = OnceLock::new();

    pub(crate) fn set_crash_log(path: &std::path::Path) {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let _ = LOG_WIDE.set(path.as_os_str().encode_wide().chain([0]).collect());
        }
        #[cfg(not(windows))]
        let _ = path;
    }

    #[inline(always)]
    pub(crate) fn refused_if_null(ptr: *mut u8, size: usize) -> *mut u8 {
        if ptr.is_null() {
            refused(size);
        }
        ptr
    }

    #[cold]
    #[inline(never)]
    fn refused(size: usize) {
        log_out_of_memory(size);
    }

    pub(crate) fn at_commit_limit(size: usize, used: u64, limit: u64) -> bool {
        limit.saturating_sub(used) < (size as u64).saturating_add(1 << 30)
    }

    /// Only report fatal refusals: under 1 MiB, or within `size + 1 GiB` of Windows'
    /// commit limit (skipping survivable large reservation probes; `47-clancy-larp f1c2799`).
    pub(crate) fn said_as_fatal(size: usize, figures: Option<(u64, u64, u64)>) -> bool {
        size < (1 << 20) || figures.is_none_or(|(used, limit, _)| at_commit_limit(size, used, limit))
    }

    struct FixedBuf<'a> {
        buf: &'a mut [u8],
        len: usize,
    }

    impl std::fmt::Write for FixedBuf<'_> {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let bytes = s.as_bytes();
            let take = bytes.len().min(self.buf.len().saturating_sub(self.len));
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            Ok(())
        }
    }

    pub(crate) fn format_oom_line(
        out: &mut impl std::fmt::Write,
        size: usize,
        last_err: u32,
        figures: Option<(u64, u64, u64)>,
    ) -> std::fmt::Result {
        write!(
            out,
            "larp: out of memory: allocation of {size} bytes was refused (Win32 error {last_err})"
        )?;
        let Some((used, limit, private)) = figures else {
            return Ok(());
        };
        let mb = |b: u64| b >> 20;
        if at_commit_limit(size, used, limit) || last_err == 1455 {
            write!(out, "; Windows commit limit reached (os error 1455 — enlarge page file / close apps)")?;
        }
        write!(
            out,
            " [commit {} / {} MiB, process private {} MiB]",
            mb(used),
            mb(limit),
            mb(private)
        )
    }

    #[cfg(windows)]
    #[repr(C)]
    struct PerformanceInformation {
        cb: u32,
        commit_total: usize,
        commit_limit: usize,
        commit_peak: usize,
        physical_total: usize,
        physical_available: usize,
        system_cache: usize,
        kernel_total: usize,
        kernel_paged: usize,
        kernel_nonpaged: usize,
        page_size: usize,
        handle_count: u32,
        process_count: u32,
        thread_count: u32,
    }

    #[cfg(windows)]
    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetPerformanceInfo(info: *mut PerformanceInformation, cb: u32) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            security: *const core::ffi::c_void,
            disposition: u32,
            flags: u32,
            template: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void;
        fn WriteFile(
            file: isize,
            buf: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut u8,
        ) -> i32;
    }

    #[cfg(windows)]
    fn commit_figures() -> Option<(u64, u64, u64)> {
        let mut perf: PerformanceInformation = unsafe { std::mem::zeroed() };
        perf.cb = size_of::<PerformanceInformation>() as u32;
        if unsafe { K32GetPerformanceInfo(&mut perf, perf.cb) } == 0 {
            return None;
        }
        let page = perf.page_size as u64;
        let used = (perf.commit_total as u64).saturating_mul(page);
        let limit = (perf.commit_limit as u64).saturating_mul(page);
        let mut mem: ProcessMemoryCountersEx = unsafe { std::mem::zeroed() };
        mem.cb = size_of::<ProcessMemoryCountersEx>() as u32;
        let private = if unsafe {
            K32GetProcessMemoryInfo(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                &mut mem,
                mem.cb,
            )
        } != 0
        {
            mem.private_usage as u64
        } else {
            0
        };
        Some((used, limit, private))
    }

    #[cfg(not(windows))]
    fn commit_figures() -> Option<(u64, u64, u64)> {
        None
    }

    pub(crate) fn log_out_of_memory(size: usize) {
        static SAID: AtomicBool = AtomicBool::new(false);
        #[cfg(windows)]
        let last_err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        #[cfg(not(windows))]
        let last_err = 0u32;
        let figures = commit_figures();
        if !said_as_fatal(size, figures) || SAID.swap(true, Ordering::Relaxed) {
            return;
        }
        let mut buf = [0u8; 512];
        let mut out = FixedBuf { buf: &mut buf, len: 0 };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let _ = writeln!(out, "unix time {now}, process {}", std::process::id());
        let head = out.len;
        let _ = format_oom_line(&mut out, size, last_err, figures);
        let _ = writeln!(out);
        let len = out.len;
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
            const FILE_APPEND_DATA: u32 = 0x0004;
            const FILE_SHARE_READ_WRITE_DELETE: u32 = 0x0007;
            const OPEN_ALWAYS: u32 = 4;
            const FILE_ATTRIBUTE_NORMAL: u32 = 0x0080;

            let write_all = |handle: *mut core::ffi::c_void, bytes: &[u8]| {
                if !handle.is_null() && handle != INVALID_HANDLE_VALUE {
                    let mut written = 0u32;
                    WriteFile(
                        handle as isize,
                        bytes.as_ptr(),
                        bytes.len() as u32,
                        &mut written,
                        std::ptr::null_mut(),
                    );
                }
            };
            let stderr = GetStdHandle(STD_ERROR_HANDLE);
            write_all(stderr, &buf[head..len]);
            if let Some(wide) = LOG_WIDE.get() {
                let h = CreateFileW(
                    wide.as_ptr(),
                    FILE_APPEND_DATA,
                    FILE_SHARE_READ_WRITE_DELETE,
                    std::ptr::null(),
                    OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    std::ptr::null_mut(),
                );
                if !h.is_null() && h != INVALID_HANDLE_VALUE {
                    write_all(h, &buf[..len]);
                    CloseHandle(h);
                }
            }
        }
        #[cfg(not(windows))]
        let _ = (head, len);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn oom_hook_reports_only_fatal_refusals_and_formats_win32_1455_without_allocating() {
            const G: u64 = 1 << 30;
            assert!(said_as_fatal(116_736, Some((10 * G, 40 * G, 5 * G))));
            assert!(said_as_fatal(256 << 20, Some((39 * G + G / 2, 40 * G, 5 * G))));
            assert!(!said_as_fatal(256 << 20, Some((10 * G, 40 * G, 5 * G))));
            assert!(said_as_fatal(256 << 20, None));

            let mut buf = [0u8; 256];
            let mut fixed = FixedBuf { buf: &mut buf, len: 0 };
            format_oom_line(&mut fixed, 65_536, 1455, Some((39 * G + G / 2, 40 * G, 8 * G))).unwrap();
            let len = fixed.len;
            let s = std::str::from_utf8(&buf[..len]).unwrap();
            assert!(s.contains("1455"), "{s}");
            assert!(s.contains("commit limit reached"), "{s}");
            assert!(s.contains("65536 bytes"), "{s}");
        }
    }
}

#[derive(Parser)]
#[command(
    name = "larp",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Print this binary's deterministic shader-cache ABI digest without touching the GPU or title.
    ShaderAbi {
        /// Output a single-line JSON object instead of `key=value` lines.
        #[arg(long)]
        json: bool,
    },
    /// Print the single-source `SETTINGS_SCHEMA` JSON without initializing D3D12 or loading the title.
    DumpSettingsSchema,
    /// Verify or write the 2-pass deterministic shader output-digest manifest.
    ShaderManifest(translate::shader_manifest::ManifestArgs),
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Compile recorded shaders and pipelines into the cache without opening the game.
    Precompile {
        /// Compile previously drawn graphics pipelines and all compute pipelines.
        #[arg(long)]
        used_only: bool,
        /// Skip precompilation if a matching stamp file already exists in the shader cache.
        #[arg(long)]
        if_needed: bool,
        /// Check how many pipelines still need compiling without translating or compiling.
        #[arg(long)]
        check: bool,
        /// Force a full catalog recount on `--check` (or full scan on `--if-needed`), bypassing the fast stamp.
        #[arg(long)]
        exact: bool,
        /// Precompile work tier (`full` bakes driver PSOs; `fast` translates shaders only).
        #[arg(long, value_enum, default_value_t = precompile::PrepareMode::Full)]
        prepare_mode: precompile::PrepareMode,
        /// Print machine-readable progress lines (`progress <done>/<total> ...`).
        #[arg(long)]
        progress: bool,
        /// Number of parallel worker processes (default: RAM/CPU heuristic).
        #[arg(long)]
        procs: Option<usize>,
        /// Compilation threads per worker process (default: RAM/CPU heuristic).
        #[arg(long)]
        threads: Option<usize>,
        /// Optional cap on the number of recipes selected from the catalog.
        #[arg(long)]
        limit: Option<usize>,
        /// Disable NVIDIA's shader disk cache inside worker processes (kept enabled by default).
        #[arg(long)]
        no_keep_disk_cache: bool,
        /// Deprecated compatibility flag; NVIDIA's shader disk cache is now kept enabled by default.
        #[arg(long, hide = true)]
        keep_disk_cache: bool,
        /// Per-recipe worker hang timeout in seconds (default: 180).
        #[arg(long, value_name = "SECS")]
        timeout: Option<u64>,
        /// Internal worker mode: binary `LARPPCM1` manifest file.
        #[arg(long, hide = true)]
        worker_manifest: Option<PathBuf>,
        /// Internal worker mode: marker shard tag.
        #[arg(long, hide = true)]
        worker_shard: Option<String>,
        /// Internal worker mode: threads inside this worker process.
        #[arg(long, hide = true)]
        worker_threads: Option<usize>,
        /// Internal worker mode: parent pipelines directory.
        #[arg(long, hide = true)]
        worker_pipelines: Option<PathBuf>,
    },
    /// Direct play shortcut: locates Game.exe via LARP_GAME_DIR (or cwd) and runs with --execute.
    Play {
        /// Optional explicit path to Game.exe (defaults to $LARP_GAME_DIR/Game.exe).
        exe: Option<PathBuf>,
        #[arg(long, value_enum)]
        console: Option<Console>,
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Start in Safe Mode (crash-recovery overrides for this run only).
        #[arg(long)]
        safe: bool,
        /// Start in strict Safe Mode (also disables upscaler and replacement shaders).
        #[arg(long)]
        safe_strict: bool,
        /// Enable FN2-GFX.3 dry-run shadow equivalence verification for `grcContext::Flush` and `table_fill`.
        #[arg(long)]
        verify_flush: bool,
        /// Skip the automatic stale-cache precompiler prompt before launching.
        #[arg(long)]
        no_precompile: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Start in Safe Mode (crash-recovery overrides for this run only).
        #[arg(long)]
        safe: bool,
        /// Start in strict Safe Mode (also disables upscaler and replacement shaders).
        #[arg(long)]
        safe_strict: bool,
        /// Enable FN2-GFX.3 dry-run shadow equivalence verification for `grcContext::Flush` and `table_fill`.
        #[arg(long)]
        verify_flush: bool,
        /// Skip the automatic stale-cache precompiler prompt before launching.
        #[arg(long)]
        no_precompile: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Read-only `.rpf` (`9FPR` / RPF9) archive integrity verifier (`NS3-6.1`).
    CheckFiles {
        /// Optional game directory containing `.rpf` archives (defaults to `LARP_GAME_DIR`).
        folder: Option<PathBuf>,
        /// Scan every byte of every archive for zero holes or read errors.
        #[arg(long)]
        full: bool,
    },
    /// List connected gamepads (SDL3, XInput, PlayStation HID, Switch HID) and optionally test rumble/LED.
    Pads {
        /// Run a short rumble & DualSense lightbar test on each detected pad.
        #[arg(long)]
        test: bool,
    },
    /// Bundle the latest logs and settings into a `.zip` with the Windows
    /// username stripped out for safe bug reports.
    ZipLogs,
    /// Summarize startup milestones and pipeline cache stats from a launcher or play log.
    StartupReport {
        /// Path to a specific log file (default: newest `logs/play.log` or `logs/larp-play-*.log`).
        #[arg(long, value_name = "FILE")]
        log: Option<PathBuf>,
    },
    /// Check or enable Windows Developer Mode so D3D12 can disable background shader re-compilation.
    #[cfg(windows)]
    WindowsDevMode,
    /// Inspect or raise Windows' GPU timeout (`TdrDelay`, `TdrDdiDelay`) for slow frames.
    #[cfg(windows)]
    Tdr {
        /// Raise `TdrDelay` (and `TdrDdiDelay` if lower) to N seconds (5..=60, requires Administrator).
        #[arg(long, value_name = "SECONDS", conflicts_with = "reset")]
        delay: Option<u32>,
        /// Delete `TdrDelay` and `TdrDdiDelay` back to Windows defaults (requires Administrator).
        #[arg(long, conflicts_with = "delay")]
        reset: bool,
    },
    /// Inspect or configure NVIDIA's shader heap (`0x001ABC0F`) and isolated
    /// DXCache (`0x00199FFF`, `0x00AC8497`) for `larp.exe`.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Isolate NVIDIA's DXCache to `<cache_dir>/nv-dxcache` (requires Administrator).
        #[arg(long, conflicts_with = "dxcache_dir")]
        isolate_dxcache: bool,
        /// Set an explicit local fixed-drive NVIDIA DXCache directory (requires Administrator).
        #[arg(long, value_name = "DIR")]
        dxcache_dir: Option<PathBuf>,
        /// Set NVIDIA's shader disk-cache cap (`4096..=1048576` MiB or `unlimited`).
        #[arg(long, value_name = "MB|unlimited", value_parser = nvprofile::parse_dxcache_mb)]
        dxcache_mb: Option<u32>,
        /// Allow updating an existing non-LARP NVIDIA profile (e.g. NVIDIA App full-path profile).
        #[arg(long)]
        allow_existing_profile: bool,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(
            long,
            conflicts_with_all = ["mb", "isolate_dxcache", "dxcache_dir", "dxcache_mb", "allow_existing_profile"]
        )]
        remove: bool,
        /// Force removal of a profile that also contains non-LARP executables or settings (requires `--remove`).
        #[arg(long, requires = "remove")]
        force: bool,
        /// Extra executable names to include alongside `larp.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Console {
    SeriesX,
    SeriesS,
}

#[cfg(windows)]
fn dpi_aware() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetProcessDpiAwarenessContext(context: isize) -> i32;
    }
    const PER_MONITOR_V2: isize = -4;
    // SAFETY: constant context, called once before any window creation.
    unsafe { SetProcessDpiAwarenessContext(PER_MONITOR_V2) != 0 }
}

fn is_shader_abi_argv(args: &[String]) -> bool {
    match args.get(1).map(String::as_str) {
        Some("shader-abi") => true,
        Some("--lang") => args.get(3).map(String::as_str) == Some("shader-abi"),
        _ => false,
    }
}

fn is_dump_settings_schema_argv(args: &[String]) -> bool {
    match args.get(1).map(String::as_str) {
        Some("dump-settings-schema" | "--dump-settings-schema") => true,
        Some("--lang") => matches!(
            args.get(3).map(String::as_str),
            Some("dump-settings-schema" | "--dump-settings-schema")
        ),
        _ => false,
    }
}

fn rewrite_cli_args(raw_args: &[String]) -> Vec<String> {
    if raw_args.len() == 1 {
        vec![raw_args[0].clone(), "play".to_owned()]
    } else if raw_args.get(1).is_some_and(|a| a == "--play" || a == "-p") {
        let mut rewritten = vec![raw_args[0].clone(), "play".to_owned()];
        rewritten.extend(raw_args.iter().skip(2).cloned());
        rewritten
    } else if raw_args.get(1).is_some_and(|a| a == "--dump-settings-schema") {
        let mut rewritten = vec![raw_args[0].clone(), "dump-settings-schema".to_owned()];
        rewritten.extend(raw_args.iter().skip(2).cloned());
        rewritten
    } else if raw_args.get(1).is_some_and(|a| a == "--lang")
        && raw_args.get(3).is_some_and(|a| a == "--dump-settings-schema")
    {
        let mut rewritten = raw_args.to_vec();
        rewritten[3] = "dump-settings-schema".to_owned();
        rewritten
    } else {
        raw_args.to_vec()
    }
}

#[cfg(windows)]
fn restrict_dll_search() {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LOAD_LIBRARY_SEARCH_USER_DIRS, SetDefaultDllDirectories,
    };
    // SAFETY: documented process-local flag (`V7-A7d`, `85-vodka-slim` `1b58668` + `b6eba2c`).
    // Removes CWD hijacking without breaking exe-adjacent runtime DLLs (`SDL3.dll`, `dxil.dll`,
    // `sl.interposer.dll`, `nvngx_*.dll`) or `AddDllDirectory` user dirs.
    unsafe {
        let _ = SetDefaultDllDirectories(
            LOAD_LIBRARY_SEARCH_APPLICATION_DIR
                | LOAD_LIBRARY_SEARCH_SYSTEM32
                | LOAD_LIBRARY_SEARCH_USER_DIRS,
        );
    }
}

fn main() -> Result<()> {
    // Before any dynamic DLL load: restrict unqualified searches to System32.
    #[cfg(windows)]
    restrict_dll_search();
    // SAFETY: no other thread runs yet. First: every switch read after it sees trimmed values.
    unsafe { larp_core::sense::trim_env() };
    // Support `--play` / `-p` convenience flag before clap subcommand parsing.
    let raw_args: Vec<String> = std::env::args().collect();
    let fast_cli = is_shader_abi_argv(&raw_args) || is_dump_settings_schema_argv(&raw_args);
    let is_game_run = !fast_cli
        && (raw_args.len() == 1
            || raw_args
                .iter()
                .skip(1)
                .any(|a| matches!(a.as_str(), "run" | "play" | "--play" | "-p")));
    // NS3-1.5 (`W23E-1(c)`): disable Wine UseXIM before anything creates a window or loads X11.
    let input_method = is_game_run.then(larp_hle::modules::lifecycle::input_method::settle);
    if !fast_cli {
        agility::choose();
        #[cfg(windows)]
        let dpi_aware = dpi_aware();
        larp_core::logging::init();
        if let Some(settled) = input_method {
            settled.log();
        }
        agility::log_choice();
        #[cfg(windows)]
        tracing::info!(
            per_monitor_v2 = dpi_aware,
            "start: DPI awareness (false: already set or refused)"
        );
        // SAFETY: startup single-threaded environment check (`LARP_DEV=1` overrides).
        unsafe { larp_core::sense::scrub_env() };
        larp_tracy::thread_name("larp-main");
        larp_tracy::wait_for_profiler();
        tracing::info!(build_id = env!("BC_BUILD_ID"), "ButterCream starting");
    }
    let cli = Cli::parse_from(rewrite_cli_args(&raw_args));
    if !fast_cli {
        larp_core::i18n::initialize(cli.lang.as_deref());
    }
    // Request GPU upload heaps on Windows 10 / pre-24H2 before any D3D12 device exists (`W16A-2`).
    #[cfg(windows)]
    if matches!(
        cli.command,
        Command::Run { execute: true, .. }
            | Command::Play { .. }
            | Command::Precompile { .. }
            | Command::Translate { pipelines: true, .. }
    ) {
        agility::ask_for_upload_heaps();
    }
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::ShaderAbi { json } => shader::print_abi(json),
        Command::DumpSettingsSchema => {
            println!("{}", larp_game::settings::dump_settings_schema_json());
            Ok(())
        }
        Command::ShaderManifest(args) => translate::shader_manifest::run_args(args),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = std::env::var("LARP_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Precompile {
            used_only,
            if_needed,
            check,
            exact,
            prepare_mode,
            progress,
            procs,
            threads,
            limit,
            no_keep_disk_cache,
            keep_disk_cache,
            timeout,
            worker_manifest,
            worker_shard,
            worker_threads,
            worker_pipelines,
        } => {
            let _ = keep_disk_cache;
            let keep_disk_cache = !no_keep_disk_cache;
            if let Some(manifest) = worker_manifest {
                let pipelines = worker_pipelines.ok_or_else(|| {
                    anyhow::anyhow!("precompile worker: --worker-pipelines is required")
                })?;
                precompile::run_worker(precompile::WorkerOptions {
                    manifest,
                    shard: worker_shard.unwrap_or_else(|| "w0".to_owned()),
                    threads: worker_threads.unwrap_or(1),
                    pipelines,
                    keep_disk_cache,
                })
            } else {
                precompile::run(precompile::Options {
                    used_only,
                    if_needed,
                    check,
                    exact,
                    prepare_mode,
                    progress,
                    procs,
                    threads,
                    limit,
                    keep_disk_cache,
                    timeout_secs: timeout,
                })
            }
        }
        Command::Play {
            exe,
            console,
            stream_budget,
            card_budget,
            safe,
            safe_strict,
            verify_flush,
            no_precompile,
        } => {
            if verify_flush {
                // SAFETY: single-threaded startup before spawning any worker or title threads.
                unsafe { std::env::set_var("LARP_VERIFY_FLUSH", "1") };
                tracing::info!("grc_flush: --verify-flush enabled (dry-run shadow equivalence mode)");
            }
            let exe = match exe {
                Some(p) => p,
                None => resolve_default_game_exe()?,
            };
            let stream_budget = larp_core::sense::budget_mb("--stream-budget", stream_budget);
            let card_budget = larp_core::sense::budget_mb("--card-budget", card_budget);
            let (console, stream_budget, card_budget, marker, safe_active) =
                prepare_safe_mode(true, &exe, safe, safe_strict, console, stream_budget, card_budget)?;
            // Auto-precompile stale caches in a clean child process before loading mods/driver DLLs.
            precompile::auto::maybe_run(true, no_precompile, safe_active);
            // SAFETY: single-threaded startup before spawning worker threads; auto-skips if stdout is redirected.
            if let Some(log_path) = unsafe { play_log::start() } {
                println!("play log       {}", log_path.display());
            }
            let own_exe = std::env::current_exe().ok();
            let (stream_budget, card_budget) =
                run::menu_choices(&exe, own_exe.as_deref(), stream_budget, card_budget);
            // Opt-in `LARP_RAM=count|trim` syscall hooks (default `off` = no-op).
            ramhooks::install();
            // Reserve 32-bit placeholder window + low-4G VA cushion BEFORE driver DLLs/mods load
            // (`27-cnf-kittygasm d73298e`: `advisor::check` loads nvapi64/winmm and `mods::load_all` loads DLLs).
            larp_hle::modules::xmem::reserve_low_window();
            larp_hle::modules::xmem::low_room::hold();
            texture_api::install();
            let host = host_name::apply();
            advisor::check(own_exe.as_deref());
            if viper_load::requested() {
                // SAFETY: single-threaded startup before any DLL/mod/title thread starts.
                unsafe { std::env::set_var("VIPER_OFF", "1") };
            }
            mods::load_all(host);
            if let Some(marker) = &marker {
                marker.arm_for_run();
            }
            let result = run::run(
                &exe,
                Unimplemented::Trap,
                false,
                true,
                console,
                stream_budget,
                card_budget,
                &[],
            );
            if let Some(marker) = &marker {
                marker.clear();
            }
            result
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            safe,
            safe_strict,
            verify_flush,
            no_precompile,
            title_args,
        } => {
            if verify_flush {
                // SAFETY: single-threaded startup before spawning any worker or title threads.
                unsafe { std::env::set_var("LARP_VERIFY_FLUSH", "1") };
                tracing::info!("grc_flush: --verify-flush enabled (dry-run shadow equivalence mode)");
            }
            let stream_budget = larp_core::sense::budget_mb("--stream-budget", stream_budget);
            let card_budget = larp_core::sense::budget_mb("--card-budget", card_budget);
            let (console, stream_budget, card_budget, marker, safe_active) =
                prepare_safe_mode(execute, &exe, safe, safe_strict, console, stream_budget, card_budget)?;
            // Auto-precompile stale caches in a clean child process before reserving VA or loading mods/driver DLLs.
            precompile::auto::maybe_run(execute, no_precompile, safe_active);
            if execute {
                // Reserve 32-bit placeholder window + low-4G VA cushion BEFORE play_log/driver DLLs/mods load.
                larp_hle::modules::xmem::reserve_low_window();
                larp_hle::modules::xmem::low_room::hold();
                // SAFETY: single-threaded startup before spawning worker threads; auto-skips if stdout is redirected.
                if let Some(log_path) = unsafe { play_log::start() } {
                    println!("play log       {}", log_path.display());
                }
            }
            // Capture the real executable path before `host_name::apply` masks PEB ImagePathName.
            let own_exe = std::env::current_exe().ok();
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let (stream_budget, card_budget) =
                run::menu_choices(&exe, own_exe.as_deref(), stream_budget, card_budget);
            if execute {
                // Opt-in `LARP_RAM=count|trim` syscall hooks (default `off` = no-op).
                ramhooks::install();
                texture_api::install();
                // Before anything that can pull a mod in (see `host_name::apply`).
                let host = host_name::apply();
                advisor::check(own_exe.as_deref());
                if viper_load::requested() {
                    // SAFETY: single-threaded startup before any DLL/mod/title thread starts.
                    unsafe { std::env::set_var("VIPER_OFF", "1") };
                }
                mods::load_all(host);
            }
            if let Some(marker) = &marker {
                marker.arm_for_run();
            }
            let result = run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
            );
            if let Some(marker) = &marker {
                marker.clear();
            }
            result
        }
        Command::Config => show_config(),
        Command::CheckFiles { folder, full } => {
            let code = check_files::run(folder, full);
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Command::Pads { test } => {
            larp_hle::modules::gameinput::list_pads(test, &mut |line| println!("{line}"));
            Ok(())
        }
        Command::ZipLogs => ziplogs::run(),
        Command::StartupReport { log } => startup_report::run(log),
        #[cfg(windows)]
        Command::WindowsDevMode => {
            let code = larp_hle::modules::d3d12x::windows_dev_mode();
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        #[cfg(windows)]
        Command::Tdr { delay, reset } => tdr_cmd::command(delay, reset),
        #[cfg(windows)]
        Command::NvProfile {
            mb,
            isolate_dxcache,
            dxcache_dir,
            dxcache_mb,
            allow_existing_profile,
            remove,
            force,
            exes,
        } => {
            let own = std::env::current_exe()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
            let names = nvprofile::exe_names(own.as_deref(), &exes);
            if remove {
                nvprofile::remove_with_force(force)
            } else if mb.is_some() || isolate_dxcache || dxcache_dir.is_some() || dxcache_mb.is_some() {
                let dir = if let Some(dir) = dxcache_dir {
                    Some(nvprofile::prepare_dxcache_dir(&dir)?)
                } else if isolate_dxcache {
                    Some(nvprofile::prepare_dxcache_dir(&nvprofile::default_dxcache_dir()?)?)
                } else {
                    None
                };
                let opts = nvprofile::InstallOptions {
                    heap_mb: mb,
                    dxcache_dir: dir,
                    dxcache_mb,
                    allow_existing_profile,
                };
                nvprofile::install(&opts, &names)
            } else {
                nvprofile::status(&exes)
            }
        }
    }
}

/// Resolves Safe Mode flags and previous crash marker (`02-larpcity #1879/#6214`).
/// Automated benchmarks (`LARP_BENCH`) and explicit `LARP_SAFE_MODE=0` skip auto-arming
/// and crash-marker auto-recovery so benchmark harnesses never accidentally enter Safe Mode.
fn resolve_default_game_exe() -> Result<PathBuf> {
    const NAMES: &[&str] = &["game_scarlett_master.exe", "Game.exe"];
    let cfg = larp_core::Config::load()?;
    if let Some(dir) = cfg.game_dir.as_deref() {
        for name in NAMES {
            let cand = dir.join(name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    for name in NAMES {
        let local = PathBuf::from(name);
        if local.is_file() {
            return Ok(local);
        }
    }
    anyhow::bail!(
        "play: game executable not found (checked game_scarlett_master.exe and Game.exe in LARP_GAME_DIR and cwd). Launch via ButterCream-Launcher.bat, pass a path to `play`, or run with `--help`."
    )
}

fn prepare_safe_mode(
    execute: bool,
    exe: &std::path::Path,
    safe: bool,
    safe_strict: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
) -> Result<(Option<Console>, Option<u64>, Option<u64>, Option<safe_mode::CrashMarker>, bool)> {
    let cache_dir = larp_core::Config::load()?.cache_dir;
    let bench = std::env::var_os("LARP_BENCH").is_some_and(|v| !v.is_empty());
    let explicit_off = std::env::var("LARP_SAFE_MODE").ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    });
    let allow_marker = execute && !bench && !explicit_off;
    let marker = allow_marker
        .then(|| safe_mode::CrashMarker::new(&cache_dir, exe))
        .flatten();
    let previous_crash = marker
        .as_ref()
        .is_some_and(safe_mode::CrashMarker::take_previous);
    let (crash_streak, breaker_tripped) = marker
        .as_ref()
        .map_or((0, false), |m| m.note_launch_outcome(previous_crash));
    if breaker_tripped {
        tracing::warn!(
            crash_streak,
            limit = safe_mode::CIRCUIT_BREAKER_LIMIT,
            "safe mode: 3-launch hang/crash circuit breaker tripped; escalating to strict Safe Mode"
        );
    }
    let (env_safe, env_strict) = safe_mode::from_env();
    let safe_requested = safe || safe_strict || env_safe || env_strict || previous_crash;
    let strict_requested = safe_strict || env_strict || breaker_tripped;
    if safe_requested {
        let dedicated_vram_mb = (stream_budget.is_none() || card_budget.is_none())
            .then(safe_mode::probe_primary_vram_mb)
            .flatten();
        let mut plan = safe_mode::plan_with_vram(
            true,
            strict_requested,
            &cache_dir,
            safe_mode::Given { console, stream_budget, card_budget },
            dedicated_vram_mb,
        );
        if previous_crash {
            plan = plan.from_previous_crash();
        }
        safe_mode::apply(&plan);
        // GitHub #4: "Safe Mode is asked for once" (safe_mode.rs:215). Never re-arm
        // `CrashMarker` when already running from a previous crash, otherwise a crash
        // inside Safe Mode traps the user in an infinite instant-CTD loop.
        let next_marker = if previous_crash { None } else { marker };
        Ok((plan.console, plan.stream_budget, plan.card_budget, next_marker, true))
    } else {
        Ok((console, stream_budget, card_budget, marker, false))
    }
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    let tag = larp_core::i18n::language();
    let lang_name = larp_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = larp_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and LARP_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}

#[cfg(test)]
mod precompile_cli_tests {
    use super::{Cli, Command, Parser};

    #[test]
    fn precompile_keep_disk_cache_defaults_on_and_accepts_compat_and_opt_out() {
        let parse = |args: &[&str]| -> bool {
            let cli = Cli::try_parse_from(args).unwrap_or_else(|e| panic!("failed {args:?}: {e}"));
            match cli.command {
                Command::Precompile { no_keep_disk_cache, keep_disk_cache, .. } => {
                    let _ = keep_disk_cache;
                    !no_keep_disk_cache
                }
                _ => panic!("expected Precompile"),
            }
        };
        assert!(parse(&["larp", "precompile"]));
        assert!(parse(&["larp", "precompile", "--keep-disk-cache"]));
        assert!(!parse(&["larp", "precompile", "--no-keep-disk-cache"]));
        assert!(parse(&["larp", "precompile", "--worker-manifest", "m", "--worker-pipelines", "p"]));
        assert!(!parse(&[
            "larp",
            "precompile",
            "--worker-manifest",
            "m",
            "--worker-pipelines",
            "p",
            "--no-keep-disk-cache",
        ]));
    }

    #[test]
    fn precompile_prepare_mode_cli_parses_default_full_fast_and_rejects_invalid() {
        use clap::CommandFactory;
        let parse_mode = |args: &[&str]| -> super::precompile::PrepareMode {
            let cli = Cli::try_parse_from(args).unwrap_or_else(|e| panic!("failed {args:?}: {e}"));
            match cli.command {
                Command::Precompile { prepare_mode, .. } => prepare_mode,
                _ => panic!("expected Precompile"),
            }
        };
        assert_eq!(parse_mode(&["larp", "precompile"]), super::precompile::PrepareMode::Full);
        assert_eq!(
            parse_mode(&["larp", "precompile", "--prepare-mode", "full"]),
            super::precompile::PrepareMode::Full
        );
        assert_eq!(
            parse_mode(&["larp", "precompile", "--prepare-mode", "fast"]),
            super::precompile::PrepareMode::Fast
        );
        assert_eq!(
            parse_mode(&["larp", "precompile", "--used-only", "--if-needed", "--prepare-mode=fast"]),
            super::precompile::PrepareMode::Fast
        );
        assert!(Cli::try_parse_from(["larp", "precompile", "--prepare-mode", "invalid"]).is_err());

        let mut cmd = Cli::command();
        let sub = cmd
            .find_subcommand_mut("precompile")
            .expect("precompile subcommand must exist");
        let help = sub.render_help().to_string();
        assert!(help.contains("--prepare-mode"), "missing --prepare-mode in help: {help}");
        assert!(help.contains("full") && help.contains("fast"), "missing enum values in help: {help}");
    }

    #[test]
    fn shader_abi_cli_parses_default_and_json() {
        let plain = Cli::try_parse_from(["larp", "shader-abi"]).unwrap();
        assert!(matches!(plain.command, Command::ShaderAbi { json: false }));
        let json = Cli::try_parse_from(["larp", "shader-abi", "--json"]).unwrap();
        assert!(matches!(json.command, Command::ShaderAbi { json: true }));
        assert!(super::is_shader_abi_argv(&["larp".into(), "shader-abi".into()]));
        assert!(super::is_shader_abi_argv(&["larp".into(), "--lang".into(), "en".into(), "shader-abi".into()]));
        assert!(!super::is_shader_abi_argv(&["larp".into(), "inspect".into(), "shader-abi".into()]));
    }

    #[test]
    fn shader_manifest_cli_parses() {
        let cli = Cli::try_parse_from(["larp", "shader-manifest", "--check", "--out", "out_dir"]).unwrap();
        assert!(matches!(cli.command, Command::ShaderManifest(ref args) if args.check && !args.write));
    }

    #[test]
    fn verify_flush_cli_parses_on_play_and_run() {
        let play = Cli::try_parse_from(["larp", "play", "--verify-flush"]).unwrap();
        assert!(matches!(play.command, Command::Play { verify_flush: true, .. }));
        let run = Cli::try_parse_from(["larp", "run", "Game.exe", "--verify-flush"]).unwrap();
        assert!(matches!(run.command, Command::Run { verify_flush: true, .. }));
        let default_play = Cli::try_parse_from(["larp", "play"]).unwrap();
        assert!(matches!(default_play.command, Command::Play { verify_flush: false, no_precompile: false, .. }));
        let no_pc_play = Cli::try_parse_from(["larp", "play", "--no-precompile"]).unwrap();
        assert!(matches!(no_pc_play.command, Command::Play { no_precompile: true, .. }));
        let no_pc_run = Cli::try_parse_from(["larp", "run", "Game.exe", "--execute", "--no-precompile"]).unwrap();
        assert!(matches!(no_pc_run.command, Command::Run { no_precompile: true, .. }));
        let bare = Cli::try_parse_from(super::rewrite_cli_args(&["larp".to_owned()])).unwrap();
        assert!(matches!(bare.command, Command::Play { no_precompile: false, .. }));
    }

    #[test]
    fn dump_settings_schema_cli_parses_flag_and_subcommand() {
        let sub = Cli::try_parse_from(["larp", "dump-settings-schema"]).unwrap();
        assert!(matches!(sub.command, Command::DumpSettingsSchema));

        let flag_args = vec!["larp".to_owned(), "--dump-settings-schema".to_owned()];
        assert!(super::is_dump_settings_schema_argv(&flag_args));
        let flag = Cli::try_parse_from(super::rewrite_cli_args(&flag_args)).unwrap();
        assert!(matches!(flag.command, Command::DumpSettingsSchema));

        let lang_flag = vec![
            "larp".to_owned(),
            "--lang".to_owned(),
            "en".to_owned(),
            "--dump-settings-schema".to_owned(),
        ];
        assert!(super::is_dump_settings_schema_argv(&lang_flag));
        let lang_parsed = Cli::try_parse_from(super::rewrite_cli_args(&lang_flag)).unwrap();
        assert!(matches!(lang_parsed.command, Command::DumpSettingsSchema));

        let sub_args = vec!["larp".to_owned(), "dump-settings-schema".to_owned()];
        assert!(super::is_dump_settings_schema_argv(&sub_args));
        assert!(!super::is_dump_settings_schema_argv(&[
            "larp".to_owned(),
            "inspect".to_owned(),
            "dump-settings-schema".to_owned(),
        ]));

        let json = larp_game::settings::dump_settings_schema_json();
        assert!(json.starts_with("{\n  \"schema_version\": 1,"));
        assert!(json.contains("\"key\": \"raw_reflections\""));
    }

    #[test]
    fn check_files_cli_parses() {
        let quick = Cli::try_parse_from(["larp", "check-files"]).unwrap();
        assert!(matches!(quick.command, Command::CheckFiles { folder: None, full: false }));
        let full = Cli::try_parse_from(["larp", "check-files", "D:\\Games", "--full"]).unwrap();
        assert!(matches!(full.command, Command::CheckFiles { folder: Some(_), full: true }));
    }
}
