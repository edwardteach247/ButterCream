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
mod copyback;
#[cfg(all(windows, target_arch = "x86_64"))]
mod cpu_guard;
mod effects;
mod hair;
mod heap_events;
mod hooks;
mod host_name;
mod hud_virtual;
mod inspect;
mod jobpool;
mod letterbox;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
#[cfg(all(windows, target_arch = "x86_64"))]
mod p78_parallel;
mod pieces;
mod play_log;
mod poolfix;
mod poolfull;
mod precompile;
mod rr_reflections;
mod rage_opt;
mod ramhooks;
mod run;
mod safe_mode;
mod shader;
mod startup_report;
mod subrender;
mod subrender_lpt;
mod subrender_order;
mod texture_api;
mod thread_policy;
#[cfg(windows)]
mod tdr_cmd;
mod tintfix;
mod titlefixes;
mod translate;
mod vehfree;
mod vehlock;
mod water_order;
mod weather;
mod zeroing;
mod ziplogs;
mod zrox_load;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static GLOBAL: bigalloc::Direct = bigalloc::Direct;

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
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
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

fn main() -> Result<()> {
    // SAFETY: no other thread runs yet. First: every switch read after it sees trimmed values.
    unsafe { larp_core::sense::trim_env() };
    agility::choose();
    #[cfg(windows)]
    let dpi_aware = dpi_aware();
    larp_core::logging::init();
    #[cfg(windows)]
    tracing::info!(
        per_monitor_v2 = dpi_aware,
        "start: DPI awareness (false: already set or refused)"
    );
    // SAFETY: startup single-threaded environment check (`LARP_DEV=1` overrides).
    unsafe { larp_core::sense::scrub_env() };
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    tracing::info!(build_id = env!("BC_BUILD_ID"), "ButterCreme-FullNative starting");
    // Support `--play` / `-p` convenience flag before clap subcommand parsing.
    let raw_args: Vec<String> = std::env::args().collect();
    let cli = if raw_args.get(1).is_some_and(|a| a == "--play" || a == "-p") {
        let mut rewritten = vec![raw_args[0].clone(), "play".to_owned()];
        rewritten.extend(raw_args.iter().skip(2).cloned());
        Cli::parse_from(rewritten)
    } else {
        Cli::parse()
    };
    larp_core::i18n::initialize(cli.lang.as_deref());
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
        } => {
            // SAFETY: single-threaded startup before spawning worker threads; auto-skips if stdout is redirected.
            if let Some(log_path) = unsafe { play_log::start() } {
                println!("play log       {}", log_path.display());
            }
            let exe = match exe {
                Some(p) => p,
                None => {
                    let cfg = larp_core::Config::load()?;
                    cfg.game_dir
                        .as_deref()
                        .map(|d| d.join("Game.exe"))
                        .filter(|p| p.is_file())
                        .or_else(|| {
                            let local = PathBuf::from("Game.exe");
                            local.is_file().then_some(local)
                        })
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "play: Game.exe not found (pass a path or set LARP_GAME_DIR)"
                            )
                        })?
                }
            };
            let stream_budget = larp_core::sense::budget_mb("--stream-budget", stream_budget);
            let card_budget = larp_core::sense::budget_mb("--card-budget", card_budget);
            let (console, stream_budget, card_budget, marker) =
                prepare_safe_mode(true, &exe, safe, safe_strict, console, stream_budget, card_budget)?;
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
            if zrox_load::requested() {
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
            title_args,
        } => {
            if execute {
                // SAFETY: single-threaded startup before spawning worker threads; auto-skips if stdout is redirected.
                if let Some(log_path) = unsafe { play_log::start() } {
                    println!("play log       {}", log_path.display());
                }
            }
            let stream_budget = larp_core::sense::budget_mb("--stream-budget", stream_budget);
            let card_budget = larp_core::sense::budget_mb("--card-budget", card_budget);
            let (console, stream_budget, card_budget, marker) =
                prepare_safe_mode(execute, &exe, safe, safe_strict, console, stream_budget, card_budget)?;
            // Capture the real executable path before `host_name::apply` masks PEB ImagePathName.
            let own_exe = std::env::current_exe().ok();
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let (stream_budget, card_budget) =
                run::menu_choices(&exe, own_exe.as_deref(), stream_budget, card_budget);
            if execute {
                // Opt-in `LARP_RAM=count|trim` syscall hooks (default `off` = no-op).
                ramhooks::install();
                // Reserve 32-bit placeholder window + low-4G VA cushion BEFORE driver DLLs/mods load.
                larp_hle::modules::xmem::reserve_low_window();
                larp_hle::modules::xmem::low_room::hold();
                texture_api::install();
                // Before anything that can pull a mod in (see `host_name::apply`).
                let host = host_name::apply();
                advisor::check(own_exe.as_deref());
                if zrox_load::requested() {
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
fn prepare_safe_mode(
    execute: bool,
    exe: &std::path::Path,
    safe: bool,
    safe_strict: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
) -> Result<(Option<Console>, Option<u64>, Option<u64>, Option<safe_mode::CrashMarker>)> {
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
    let (env_safe, env_strict) = safe_mode::from_env();
    let safe_requested = safe || safe_strict || env_safe || env_strict || previous_crash;
    let strict_requested = safe_strict || env_strict;
    if safe_requested {
        let mut plan = safe_mode::plan(
            true,
            strict_requested,
            &cache_dir,
            safe_mode::Given { console, stream_budget, card_budget },
        );
        if previous_crash {
            plan = plan.from_previous_crash();
        }
        safe_mode::apply(&plan);
        // GitHub #4: "Safe Mode is asked for once" (safe_mode.rs:215). Never re-arm
        // `CrashMarker` when already running from a previous crash, otherwise a crash
        // inside Safe Mode traps the user in an infinite instant-CTD loop.
        let next_marker = if previous_crash { None } else { marker };
        Ok((plan.console, plan.stream_budget, plan.card_budget, next_marker))
    } else {
        Ok((console, stream_budget, card_budget, marker))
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
}
