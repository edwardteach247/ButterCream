use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

mod cull_area;
#[path = "low_probes.rs"]
mod low_probes;

static OWN_EXE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

fn is_bench_mode() -> bool {
    ["LARP_BENCH", "LARP_BENCH_TOUR", "LARP_TOUR", "LARP_HEADLESS"]
        .into_iter()
        .any(|k| {
            std::env::var(k)
                .ok()
                .is_some_and(|v| !v.trim().is_empty() && v.trim() != "0")
        })
}

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use larp_hle::{HleResolver, HostPolicy};
    use larp_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    larp_hle::modules::lifecycle::wait_for_previous();
    // Opt out of Windows 11 EcoQoS throttling early (before shader/pipeline warmup).
    larp_hle::modules::placement::opt_out_ecoqos();
    // Pin hot `.text` pages of `larp.exe` and `D3D12Core.dll` when physical RAM has ample headroom.
    #[cfg(windows)]
    lock_hot_code_pages();
    // In `pgo-generate` training builds, reset LLVM counters when warmup hold ends.
    larp_hle::modules::lifecycle::register_pgo_warm_reset();
    // Hold virtual-address room under 4 GiB before driver DLLs/caches map there (LARP_LOW_ROOM_MB).
    larp_hle::modules::xmem::low_room::hold();
    println!("ButterCream    a performance fork of larp (by EdwardTeach, build {})", env!("BC_BUILD_ID"));
    tracing::info!(build_id = env!("BC_BUILD_ID"), "ButterCream: a performance fork of larp");
    // Wire live texture-override C ABI (`W9E-2`) and bug-bundle diagnostics (`W9E+-1`).
    crate::texture_api::install();
    // Register F11 profile capture trigger unconditionally so `LARP_BENCH_PROFILE_SCENE`
    // works during non-VIper tours too (`V7-A0b #3`).
    larp_hle::bench_ipc::set_profile_trigger(larp_hle::profile::key);
    larp_hle::bug_bundle::set_commit(env!("BC_BUILD_ID"));
    larp_hle::bug_bundle::set_bench_mode(is_bench_mode());
    larp_hle::bug_bundle::set_save_guard(larp_hle::with_save_guard);
    larp_hle::bug_bundle::set_summary_provider(larp_hle::settings::bug_bundle_summary);
    let cfg = larp_core::Config::load()?;
    if let Ok(shots) = cfg.data_subdir("screenshots") {
        larp_hle::screenshot::save_in(shots);
    }
    if let Ok(pt_dir) = cfg.data_subdir("playtime") {
        larp_hle::overlay::playtime::start_in(pt_dir.join("playtime.txt"));
    }
    let images = cfg.cache_subdir("images")?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let source_hash = blake3::hash(&original);
    #[cfg(windows)]
    let retail_size_of_image = extract_pe_size_of_image(&original);
    let auto_bolt_path = images.join(format!("larp-bolt-{}.exe", &source_hash.to_hex()[..16]));
    let bolt_disabled = matches!(
        std::env::var("LARP_BOLT").ok().as_deref().map(str::trim),
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO")
    );
    let bolt_candidate = if bolt_disabled {
        tracing::info!("V3-2.5 BOLT skipped: disabled via LARP_BOLT=0");
        None
    } else if let Ok(p) = std::env::var("LARP_BOLT_IMAGE") {
        let p = p.trim();
        if p.is_empty() {
            auto_bolt_path.is_file().then(|| auto_bolt_path.clone()).or_else(|| {
                tracing::info!(
                    expected_path = %auto_bolt_path.display(),
                    "V3-2.5 BOLT skipped: no larp-bolt image found (stock guest PE loaded)"
                );
                None
            })
        } else {
            Some(std::path::PathBuf::from(p))
        }
    } else if auto_bolt_path.is_file() {
        Some(auto_bolt_path.clone())
    } else {
        tracing::info!(
            expected_path = %auto_bolt_path.display(),
            "V3-2.5 BOLT skipped: no larp-bolt image found (stock guest PE loaded)"
        );
        None
    };
    // Prepare the startup executable in place (`02-larpcity #6868`), avoiding a
    // 115 MiB duplicate buffer copy on normal launches; `hud_virtual` and `viper_load`
    // re-read & verify the original exe on demand only when enabled.
    #[cfg(windows)]
    let mut bolt_image_loaded = false;
    let mut prepared = if let Some(bolt_path) = bolt_candidate {
        match std::fs::read(&bolt_path) {
            Ok(bolt_bytes) => match larp_bolt::read_provenance(&bolt_bytes) {
                Some(prov) if prov.source_hash == *source_hash.as_bytes() => {
                    drop(original);
                    let mut p = larp_loader::prepare::prepare_owned(bolt_bytes)
                        .with_context(|| format!("preparing BOLT image {}", bolt_path.display()))?;
                    p.original_hash = source_hash;
                    #[cfg(windows)]
                    {
                        bolt_image_loaded = true;
                    }
                    tracing::info!(
                        moved_funcs = prov.moved_count,
                        hot_kib = prov.hot_bytes >> 10,
                        hot_rva = format_args!("{:#x}", prov.hot_section_rva),
                        path = %bolt_path.display(),
                        "V3-2.5 BOLT-optimized guest PE active (LARP_BOLT=0 disables)"
                    );
                    println!(
                        "bolt           {} hot funcs ({} KiB at +{:#x}) from {}",
                        prov.moved_count,
                        prov.hot_bytes >> 10,
                        prov.hot_section_rva,
                        bolt_path.display()
                    );
                    p
                }
                _ => {
                    tracing::warn!(
                        path = %bolt_path.display(),
                        "V3-2.5 BOLT image hash mismatch or missing provenance; falling back to stock exe"
                    );
                    larp_loader::prepare::prepare_owned(original)?
                }
            },
            Err(e) => {
                tracing::warn!(path = %bolt_path.display(), error = %e, "V3-2.5 failed to read BOLT image; falling back to stock exe");
                larp_loader::prepare::prepare_owned(original)?
            }
        }
    } else {
        larp_loader::prepare::prepare_owned(original)?
    };
    prepared.original_hash = source_hash;
    let hash = prepared.original_hash.to_hex();
    // §7.0 Retail Binary Immutability Contract: verify cache output paths stay
    // strictly separated from the read-only retail PE and preserve source_blake3.
    larp_title_api::immutability::ensure_artifact_dir_distinct(exe, &images)
        .context("retail PE immutability guard rejected cache images directory")?;
    let prepared_artifact_path = images.join(prepared.file_name());
    larp_title_api::immutability::ensure_artifact_path_safe(exe, &prepared_artifact_path)
        .context("retail PE immutability guard rejected prepared image path")?;
    larp_title_api::immutability::verify_source_blake3(
        *source_hash.as_bytes(),
        *prepared.original_hash.as_bytes(),
    )
    .context("retail PE source_blake3 mismatch")?;
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    #[cfg(windows)]
    let identity_size_of_image = retail_size_of_image.unwrap_or(prepared.info.size_of_image);
    #[cfg(not(windows))]
    let identity_size_of_image = prepared.info.size_of_image;
    let image_identity = larp_title_api::ImageIdentity::new(
        prepared.info.timestamp,
        identity_size_of_image,
        *source_hash.as_bytes(),
        exe_name.as_ref(),
    );
    let title_registry = larp_title_gtavi::default_registry();
    let resolved_cartridge =
        resolve_title_cartridge(&title_registry, &prepared.info, &image_identity);
    let active_profile = resolved_cartridge.profile;
    let active_match = resolved_cartridge.matched;
    let matched_known_title = resolved_cartridge.matched_known_title;
    let cartridge_kind = resolved_cartridge.cartridge_kind;
    let mut title_host_policy = larp_title_api::HostPolicy::stock();
    active_profile.configure_hle_quirks(&mut title_host_policy);
    tracing::info!(
        title_profile_id = active_profile.id(),
        cartridge_kind,
        matched_known_title,
        retail_pe_immutable = true,
        build_label = active_match.build_label,
        confidence = ?active_match.confidence,
        shader_patch_provider = active_profile.shader_patch_provider().provider_id(),
        frame_ahead_cap = title_host_policy.frame_ahead_cap,
        "NS4-5 title_cartridge_stage0"
    );
    let build = if matched_known_title {
        larp_game::identify(&hash)
    } else {
        None
    };
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => {
            tracing::warn!(
                blake3 = %hash,
                "unrecognized retail game executable hash; verify you are on supported retail build 1.0.2.1"
            );
            println!("build          unknown ({hash})");
        }
    }

    let shaders_dir = cfg.cache_subdir("shaders")?;
    let pipelines_dir = resolve_pipelines_dir(&cfg, &shaders_dir);
    crate::precompile::driver_blobs::log_startup_status(
        &pipelines_dir,
        OWN_EXE.get().map(std::path::PathBuf::as_path),
    );
    // Default-ON 5 GiB safety cap on exe-owned AMD DxcCache `.parc` archives.
    crate::dxccache::enforce_startup_cap(OWN_EXE.get().map(std::path::PathBuf::as_path));
    // GH #13: keep `dred-next-start` under the Safe-Mode-invariant `cache\pipelines`
    // root so a TDR arm from Safe Mode (`cache\safe-pipelines`) still activates on
    // the next normal launch (and vice versa).
    let dred_base = cfg.cache_subdir("pipelines")?;
    // `Q-2.2` (`[CLEAN-ROOM]`, ref `38-neon-tequila be647bd`): 1-session consume of
    // `dred-next-run.txt` post-crash auto-arm marker.
    consume_dred_next_run_marker(&dred_base);
    let user_dred = std::env::var_os(larp_hle::gpu_details::SWITCH);
    let gpu_details_cfg = larp_hle::gpu_details::GpuDetailsConfig::default();
    if let Some(dred_val) = larp_hle::gpu_details::desired_dred_env(
        &dred_base,
        gpu_details_cfg,
        user_dred.as_deref(),
    ) {
        // SAFETY: single-threaded startup before D3D12 device creation or title threads.
        unsafe { std::env::set_var(larp_hle::gpu_details::SWITCH, dred_val) };
        tracing::info!(
            value = dred_val,
            clean_exits_left = larp_hle::gpu_details::clean_exits_remaining(&dred_base),
            "gpu_details: auto light-DRED armed for this launch"
        );
    }
    larp_hle::modules::d3d12x::set_dred_mark_folder(dred_base.clone());
    // Set `pipelines` BEFORE `use_shader_cache` so `OnceLock` honors `LARP_PIPELINE_CACHE_DIR`.
    larp_hle::modules::d3d12x::use_pipeline_cache(pipelines_dir);
    larp_hle::modules::d3d12x::use_shader_cache(shaders_dir);
    // Our replacement shaders, before the title starts.
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    larp_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = larp_loader::load(&prepared, &images)?;
    #[cfg(windows)]
    {
        if !image.is_full_large_page() {
            prefetch_and_lock_guest_text(image.base());
        }
        let texthot = larp_bolt::large_pages::map_or_lock_texthot_with_span(
            image.base(),
            image.large_page_span(),
            image.placeholder_mapped_bytes(),
        );
        tracing::info!("{}", texthot.stage0_status());
        let size_of_image_restored = restore_bolt_size_of_image_if_needed(
            bolt_image_loaded,
            retail_size_of_image,
            image.base(),
        );
        let bolt_large_pages_active = texthot.bolt_large_pages_active || image.is_large_page();
        let bolt_placeholder_mapped_bytes = image
            .placeholder_mapped_bytes()
            .max(texthot.bolt_placeholder_mapped_bytes);
        let large_page_map_flags = image.large_page_map_flags().unwrap_or(0);
        let bolt_unprivileged_vlock_fallback = texthot.bolt_unprivileged_vlock_fallback;
        let stage0_backing_base = texthot.backing_ptr().map_or(0usize, |p| p as usize);
        let stage0_source_va = texthot.source_va();
        let stage0_locked_bytes = texthot.locked_bytes;
        let stage0_texthot_lp = texthot.texthot_large_pages;
        let stage0_fallback_reason = texthot
            .fallback_reason
            .clone()
            .unwrap_or_else(|| "none".to_owned());
        if texthot.virtual_locked || texthot.backing_ptr().is_some() {
            texthot.leak();
        }
        tracing::info!(
            bolt_large_pages_active,
            bolt_placeholder_mapped_bytes,
            large_page_map_flags = format_args!("{large_page_map_flags:#x}"),
            bolt_unprivileged_vlock_fallback,
            texthot_large_pages = stage0_texthot_lp,
            backing_base = format_args!("{stage0_backing_base:#x}"),
            source_va = format_args!("{stage0_source_va:#x}"),
            locked_bytes = stage0_locked_bytes,
            fallback_reason = %stage0_fallback_reason,
            size_of_image_restored,
            "NS3-4.1 bolt_stage0"
        );
    }
    let want_bench = crate::viper_load::requested();
    let bench_res = if want_bench {
        crate::viper_load::reserve_near(image.base(), image.info().size_of_image, 8 << 20)
    } else {
        None
    };
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`larp_gpu::pipeline`) or during long layer waits (`stallfeed`).
    if matched_known_title {
        if let Some(heartbeat) =
            larp_loader::watchdog_heartbeat(image.base(), &prepared.original_hash)
        {
            larp_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
            larp_hle::stallfeed::our_waits_from(larp_hle::stallfeed::layer_waits);
            larp_hle::stallfeed::start(heartbeat);
        }
        quiet_title_watchdog(image.base(), &prepared.original_hash);
    }
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    larp_hle::runtime::set_main_image(image.base());
    larp_hle::runtime::set_image_path(image.base(), exe);
    larp_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota, which hits the
    // title's startup int3 (`09-darner`, `W15A-3` #1158). Fall back to retail defaults.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let mut title = larp_hle::runtime::Title::from_manifest(&manifest);
    if title.id == 0 {
        if matched_known_title {
            title.id = 0x7952_987A;
            if title.storage_bytes == 0 {
                title.storage_bytes = 2048 << 20;
            }
            tracing::warn!(
                title_id = format_args!("{:08X}", title.id),
                storage_mb = title.storage_bytes >> 20,
                "MicrosoftGame.config missing or empty; using retail defaults"
            );
        } else {
            if title.storage_bytes == 0 {
                title.storage_bytes = 2048 << 20;
            }
            tracing::warn!(
                title_id = format_args!("{:08X}", title.id),
                storage_mb = title.storage_bytes >> 20,
                "MicrosoftGame.config missing or empty; leaving generic Scarlett title_id=0"
            );
        }
    }
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    larp_hle::settings::mend_async_compute_xml(&storage, title_dir);
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    larp_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    larp_hle::modules::files::mount_at('T', &temp);
    larp_hle::runtime::set_title(larp_hle::runtime::Title { storage, ..title });
    // The command line's console, else the one chosen in the settings menu
    // (kept beside the settings file), else Series X.
    let chosen = larp_hle::settings::chosen_console(&larp_hle::runtime::title().settings_file());
    larp_hle::settings::console_from_command_line(console.is_some());
    let console = console.unwrap_or(if chosen == Some(true) { Console::SeriesS } else { Console::SeriesX });
    larp_hle::console::set(match console {
        Console::SeriesX => larp_hle::console::Console::SeriesX,
        Console::SeriesS => larp_hle::console::Console::SeriesS,
    });
    println!("console        {}", larp_hle::console::current().name());
    larp_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = larp_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        larp_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // Optional spare-core-gated critical-section spin floor (`LARP_CS_SPIN_FLOOR`)
    // must be configured BEFORE `bind_imports` resolves `EnterCriticalSection`.
    larp_hle::spin_floor::configure();
    // The title's Bink exports go through the movie skipper when
    // LARP_SKIP_BINK / LARP_SKIP_INTRO ask for it (bound as before otherwise).
    let with_dlls = larp_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    // Native PlayStation button prompts (Cross / Circle / Square / Triangle / L1-R2 / Touchpad),
    // stock Xbox prompts, and PC Keyboard key-cap prompts:
    //   LARP_PROMPTS=auto (default), switches live mid-game as controllers connect or disconnect:
    //     LARP_CONTROLS=mnk                      -> keyboard key caps
    //     a DualSense/DS4 pad is connected       -> PlayStation prompts
    //     LARP_CONTROLS=pad, or an XInput pad    -> Xbox prompts
    //     no controller at all                   -> keyboard key caps
    //   LARP_PROMPTS=playstation|ps|dualsense: force PlayStation prompts
    //   LARP_PROMPTS=keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   LARP_PROMPTS=xbox: keep stock Xbox prompts (no prompt hook placed)
    if matched_known_title {
        use larp_game::prompts::{PromptMode, Style};
        let prompts_env = std::env::var("LARP_PROMPTS").ok();
        let env_lc = prompts_env.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let plan = match env_lc.as_deref() {
            Some("xbox") => None,
            Some("playstation" | "ps" | "dualsense") => {
                Some((PromptMode::Fixed(Style::PlayStation), Style::PlayStation))
            }
            Some("nintendo" | "switch") => {
                Some((PromptMode::Fixed(Style::Nintendo), Style::Nintendo))
            }
            Some("keys" | "keycaps" | "keyboard" | "kb") => {
                Some((PromptMode::Fixed(Style::KeyCaps), Style::KeyCaps))
            }
            _ => Some((PromptMode::Auto, auto_prompt_style())),
        };
        if let Some((mode, initial)) = plan {
            // Always register MnK controls.ini bindings when MnK is enabled so
            // disconnecting a controller mid-game displays the player's real keybinds.
            if larp_hle::modules::gameinput::mouse::mnk_enabled() {
                if larp_hle::native::requested() {
                    larp_game::prompts::add_icons_for_every_key();
                }
                larp_game::prompts::use_bound_keys(
                    larp_hle::modules::gameinput::mouse::bound_keys(),
                );
            }
            let mode_tag = match mode {
                PromptMode::Auto => " (auto live-switching)",
                PromptMode::Fixed(_) => "",
            };
            if let Some(b) = build {
                match unsafe { larp_game::prompts::hook::install(&image, b.key_prompts, mode, initial) } {
                    Ok(()) => println!("prompts        {}{mode_tag}: hook placed", initial.label()),
                    Err(refused) => println!("prompts        {}{mode_tag}: {refused}", initial.label()),
                }
            }
        }
        larp_hle::modules::gameinput::install_dualsense_triggers(&hash, image.base());
    }
    // Which processors title threads run on, before anything starts one.
    larp_hle::modules::placement::start();
    // SysDependency render-half phase-aware spin tracking.
    crate::thread_policy::start();
    // The settings file and pad remapping config before the hooks that read them.
    let settings_file = larp_hle::runtime::title().settings_file();
    let effective_settings = larp_hle::settings::effective_settings_path(&settings_file);
    larp_hle::bug_bundle::set_settings_file(effective_settings.clone());
    larp_hle::modules::gameinput::padcfg::load(&settings_file);
    crate::ps5_pro::apply_if_requested(&effective_settings);
    larp_hle::settings::load(settings_file);
    // Opt-in Reflex 2 Frame Warp (`LARP_FRAME_WARP=1`, default OFF).
    larp_hle::framewarp::init_from_env();
    let mut original_cache: Option<Vec<u8>> = None;
    fn load_verified_original<'a>(
        cache: &'a mut Option<Vec<u8>>,
        exe: &Path,
        source_hash: blake3::Hash,
    ) -> Result<&'a [u8]> {
        if cache.is_none() {
            let bytes = std::fs::read(exe).with_context(|| format!("re-reading {}", exe.display()))?;
            anyhow::ensure!(
                blake3::hash(&bytes) == source_hash,
                "executable changed on disk since startup: {}",
                exe.display()
            );
            *cache = Some(bytes);
        }
        Ok(cache.as_deref().unwrap())
    }
    if matched_known_title {
        if let Some(res) = larp_hle::settings::requested_resolution() {
            let series_s = matches!(console, Console::SeriesS);
            if !larp_game::settings::title_lists(res.0, res.1) {
                let want_virtual_hud =
                    std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() == Ok("1");
                if want_virtual_hud && series_s {
                    // `W11A++-16` (`L7-slaktarnvi fc59215`): warn and fall back to
                    // centered HUD instead of aborting on Series S + ultrawide.
                    tracing::warn!(
                        width = res.0,
                        height = res.1,
                        "ultrawide HUD: LARP_EXPERIMENTAL_VIRTUAL_HUD requires Series X; falling back to centered HUD"
                    );
                    println!("resolution     ultrawide HUD: needs Series X profile; falling back to centered HUD");
                }
                let legacy = if want_virtual_hud && !series_s {
                    let size = larp_hle::modules::d3d12x::selected_virtual_size(res)
                        .context("HUD dimensions exceed supported texture limits")?;
                    let orig_bytes = load_verified_original(&mut original_cache, exe, source_hash)?;
                    crate::hud_virtual::install(image.base(), &hash, orig_bytes, res)?;
                    size
                } else {
                    (3840, 2160)
                };
                // SAFETY: the mapped image is live and no title thread has started.
                unsafe { crate::hooks::ultrawide_output(&hash, image.base(), series_s, res, legacy)? };
                let _ = larp_core::NATIVE_OUTPUT.set(res);
                println!("resolution     native SDR display mode {}x{}", res.0, res.1);
            } else {
                crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
            }
        } else if matches!(console, Console::SeriesS) {
            // Stock Series S default (1920x1080) requires no pool enlargement for DLAA.
            larp_hle::dlss::render_pools_ready(1920, 1080);
        } else if larp_hle::settings::low_preset() {
            // Series X default 4K with Low preset: enforce the 82 MiB UI pool floor (W10D-2).
            crate::hooks::ui_pool_for_resolution(&hash, image.base(), false, (3840, 2160));
        }
    }
    let original_for_bench = if matched_known_title && want_bench {
        let _ = load_verified_original(&mut original_cache, exe, source_hash)?;
        original_cache.take()
    } else {
        drop(original_cache);
        None
    };
    larp_loader::report_crashes();
    if matched_known_title {
        larp_loader::report_fixup_misses(image.base(), &source_hash);
        if larp_loader::enable_parachute_guard(&hash, image.base()) {
            if std::env::var_os("LARP_PARACHUTE_GUARD").is_some_and(|v| v == "1") {
                tracing::info!("parachute mission guard armed (LARP_PARACHUTE_GUARD=1)");
            }
        } else if std::env::var_os("LARP_PARACHUTE_GUARD").is_some_and(|v| v == "1") {
            tracing::warn!("parachute mission guard unavailable for this title image");
        }
        // On unless 0. The handler only counts; the stall observer's thread asks for what to log.
        if std::env::var("LARP_SCRIPT_GUARD").is_ok_and(|value| value.trim() == "0") {
            tracing::info!("script guard off (LARP_SCRIPT_GUARD=0)");
        } else if larp_loader::enable_script_guard(&hash, image.base()) {
            larp_hle::modules::d3d12x::notices_from(larp_loader::script_guard_notice);
            tracing::info!("script guard on (handle-release +0x3de5030, entity-search +0x4aad563)");
        } else {
            tracing::info!("script guard off: not the title image it knows");
        }
        larp_loader::report_script_faults(&hash, image.base(), || None);
    }
    // Prevent Windows D3DSCache.dll from NTFS-compressing newly written shader
    // cache files in this process (`W15A-1`, 95-butucas-build f053dc1).
    larp_hle::driver_store::keep_plain();
    // Clear any display keep-awake request on exit or early error return (`W12E-4b`).
    let _display_awake_guard = crate::display_awake::ExitGuard::new();
    // Restore in-memory accessibility shortcut flags on any exit/error/unwind (`fWinIni == 0`).
    struct ShortcutsExitGuard;
    impl Drop for ShortcutsExitGuard {
        fn drop(&mut self) {
            larp_hle::shortcuts::restore();
        }
    }
    let _shortcuts_exit_guard = ShortcutsExitGuard;
    let crash_log = temp.with_file_name("crashes.log");
    crate::set_oom_crash_log(&crash_log);
    larp_hle::set_card_lost_marker(temp.with_file_name("card-lost.txt"));
    larp_loader::log_crashes_to(crash_log);
    // Ensure StickyKeys/ToggleKeys/FilterKeys are restored immediately even on panic
    // (non-blocking, in-memory session flags only; never touches registry).
    {
        static SHORTCUT_PANIC_HOOK: std::sync::Once = std::sync::Once::new();
        SHORTCUT_PANIC_HOOK.call_once(|| {
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                larp_hle::shortcuts::restore_now();
                prev(info);
            }));
        });
    }
    larp_hle::modules::kernel::report_host_aborts();
    larp_hle::modules::kernel::install_console_ctrl_handler();
    larp_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    larp_hle::modules::d3d12x::stacks_at_stall(larp_loader::dump_stacks);
    #[cfg(feature = "diagnostics")]
    diagnostics();
    larp_core::phase::init();
    larp_core::flight::init();
    // Title-agnostic runtime callbacks stay active for every Scarlett PE32+ cartridge.
    larp_hle::pager::stops_with(larp_loader::stream_stop_passed);
    larp_loader::describe_arena_with(larp_hle::pager::describe_arena);
    larp_hle::register_drag_cancel_hook(larp_hle::settings::cancel_mouse_drag_on_message);
    larp_hle::register_menu_input_hook(larp_hle::settings::handle_menu_window_message);
    larp_hle::register_display_mode_sync_hook(larp_hle::settings::on_display_mode_changed);
    crate::mips::set_world_mip_bias_probe(larp_hle::world_mip_bias);
    // NS4-5 Option B cartridge hook seam: verify/install through the active
    // `TitleProfile` on the copy-on-write RAM image (`retail_pe_immutable=true`).
    {
        let img_size = larp_loader::mapped_image_size(image.base())
            .unwrap_or(image.info().size_of_image as usize);
        // SAFETY: `image` is our mapped copy-on-write guest image (`MEM_PRIVATE`
        // or hash-stamped cache DLL copy, never a shared writable retail PE mapping)
        // and stays live for the entire lifetime of `title_ctx`.
        let title_ctx = unsafe {
            larp_title_api::TitleContext::with_mapped_image(
                &image_identity,
                exe,
                &images,
                image.base(),
                img_size,
                true,
            )
        }
        .context("building TitleContext for active cartridge")?;
        let hook_report = active_profile
            .install_memory_hooks(&title_ctx)
            .context("active TitleProfile hook verification failed")?;
        for note in &hook_report.notes {
            if note.starts_with("mismatch ") || note.starts_with("out of bounds:") {
                tracing::warn!(
                    title_profile_id = active_profile.id(),
                    note = %note,
                    "title_cartridge: hook verification note"
                );
            } else {
                tracing::info!(
                    title_profile_id = active_profile.id(),
                    note = %note,
                    "title_cartridge: hook verification summary"
                );
            }
        }
        if matched_known_title {
            larp_loader::larp_titledb::TitleDb::retail_1_0_2_1()
                .stats()
                .log_snapshot("startup");
            larp_loader::log_relay_stats("startup");
        }
    }
    if matched_known_title {
    // Cutscene letterbox bar removal (`title+0x1914942`, auto on ultrawide >16:9 or `LARP_NO_LETTERBOX=1`).
    crate::letterbox::install(&hash, image.base(), image.info().size_of_image as usize);
    // Dynamic UI pool load stub + `HudRecreateUiCompare` pulse + retail listener-readiness gate
    // so F10 Apply changes `resolution`, `upscaler`, and `upscaler_mode` live without restart.
    crate::hooks::install_live_output(
        &hash,
        image.base(),
        matches!(console, Console::SeriesS),
        image.info().size_of_image as usize,
    );
    // NS3-1.5 (`W23A-4` #1405): pack-entry null-type guard (`EntryTypeRead` -> NO_TYPE).
    larp_loader::entry_type::install(&hash, image.base());
    // NS3-1.5 (`W23A-9(d)` clean-room): 128-task recording ring wait cap symbol verification.
    let _ = crate::record_queue::install(&hash, image.base());
    // FN2-P0.3: f64 far-frustum cull corners (`title+0xa1c6c9..0xa1c914` -> `0x55ca220`; baked ON).
    // SAFETY: mapped image; no title thread runs yet; verifies prologue and all 8 call sites.
    unsafe { cull_area::install(&hash, image.base(), image.info().size_of_image as usize) };
    // Check untouched MADE bytes before subrender::recording_threads patches rank bounds,
    // then install longest-first recording order right after (P2: LARP_RECORD_ORDER).
    crate::subrender_order::check(image.base());
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    if let Some(cap) = crate::poolfix::pre_subrender_recorder_lift(&hash, image.base()) {
        larp_hle::cpus::set_max_recording_threads(cap);
    }
    let subrender_threads =
        crate::subrender::recording_threads(&hash, image.base()).map_err(anyhow::Error::msg)?;
    larp_hle::spin_floor::set_recorders(subrender_threads as u32, true);
    // SAFETY: image bytes verified by `check` above; no title thread runs yet.
    let order_active = unsafe { crate::subrender_order::install(image.base()) };
    // NS3-4.2: Install deferred record_queue put-site guards only when
    // `LARP_RECORD_ORDER != 0 && LARP_LF_RING == 0` (never override default LF_RING).
    {
        let env_off = |name: &str| {
            std::env::var(name).is_ok_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                )
            })
        };
        if crate::record_queue::put_hook_mode(
            env_off("LARP_RECORD_ORDER"),
            env_off("LARP_LF_RING"),
        ) == crate::record_queue::PutHookMode::DeferAfterSubrenderOrder
        {
            // SAFETY: single-threaded before title threads start; `subrender_order::install` finished.
            unsafe { crate::record_queue::install_deferred(image.base()) };
        }
    }
    // S-05 (`02-larpcity 3a4f5ef43` #1636): wait for room in the retail 128-slot
    // recording-job ring when `LF_RING` is inactive (no collision with `subrender_order`
    // or `record_queue`; `.pdata`-safe SEH thunk).
    {
        let img_size = larp_loader::mapped_image_size(image.base())
            .unwrap_or(image.info().size_of_image as usize);
        // SAFETY: `subrender_order::install` finished and no title thread runs yet.
        unsafe {
            crate::subrender_room::install(
                &hash,
                image.base(),
                img_size,
                crate::subrender_order::lf_ring_active(),
            );
        }
    }
    // Install LarpCeption Waves 1-7 phase splits (4-way lighting, P11, RT phase=78 boost, dynamic ready-aware pop).
    crate::subrender_lpt::install(&hash, image.base(), subrender_threads, order_active);
    // Scale frame task graph parallel-for batch contexts (default 4x via LARP_JOBPOOL_SCALE, 45-larp-frontier),
    // expand 48B/32B GPU record pools (poolfix), convert full element-pool trap to empty return (poolfull),
    // and guard vehicle GPU buffer pool free-list walks & double-allocs (vehfree + vehlock).
    crate::jobpool::install(&hash, image.base());
    crate::poolfix::install(&hash, image.base());
    // SAFETY: mapped title image; no title thread runs yet. Expands the stock
    // 18 MiB material-constant heap into R3's unused ~9 MiB tail when poolfix's
    // +46 MiB matcb growth is inactive (`W37-A21`, 0 extra alloc).
    unsafe { crate::record_room::install_constant_room(&hash, image.base()) };
    if build.is_some() {
        let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
        if let (Some(made), Some(maker)) = (
            db.rva(larp_loader::larp_titledb::SymbolId::TextureRoomMade),
            db.rva(larp_loader::larp_titledb::SymbolId::TextureRoomMaker),
        ) {
            let spec = crate::poolfix::TexturePoolSpec {
                made: made as usize,
                maker: maker as usize,
                stock: larp_loader::larp_titledb::w22::TEXTURE_ROOM_STOCK,
                most: larp_loader::larp_titledb::w22::TEXTURE_ROOM_MOST,
                table_more: larp_loader::larp_titledb::w22::TEXTURE_ROOM_TABLE_MORE,
            };
            // SAFETY: mapped verified retail 1.0.2.1 image; no title thread runs yet.
            let is_series_s = matches!(console, Console::SeriesS);
            if let Err(why) =
                unsafe { crate::poolfix::install_texture_room(spec, image.base(), is_series_s) }
            {
                tracing::warn!(why, "texture records: 60k pool expansion skipped");
            }
        }
    }
    crate::on256_turns::install(&hash, image.base());
    // Tombstone (R3-Lists Bucket-4 delete): `baphomet::install` (`BAPHOMET_PROGRESS`)
    // recorded 0 suppressions across >1.5M labels (static + 4x A-B-A-B + 12-scene tour).
    crate::poolfull::install(&hash, image.base());
    crate::vehfree::install(&hash, image.base(), image.info().size_of_image as usize);
    // Opt-in water disturber generation ordering and intra-pass count-tear guard
    // (`LARP_WATER_DISTURBER_ORDER=1|probe`; `49-sousa-larp dfd9733`, `02-larpcity ccc1262b`).
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { crate::water_order::install(&hash, image.base(), image.info().size_of_image as usize) };
    // Install RAGE 9 CPU micro-arch optimizations (LARP_PSO_CACHE, LARP_CAS_TO_LOCK_ADD,
    // LARP_DIV4_PATCH, LARP_FAST_TANF, LARP_FAST_SCAN_4DA9EC0) on byte-verified retail build.
    if larp_game::hooks::hooks(&hash).and_then(|h| h.subrender).is_some() {
        // SAFETY: mapped title image; no title thread runs yet; each hook byte-verifies its site.
        unsafe {
            crate::rage_opt::install(image.base(), image.info());
            #[cfg(all(windows, target_arch = "x86_64"))]
            crate::zeroing::install(image.base(), image.info());
        }
        #[cfg(all(windows, target_arch = "x86_64"))]
        if build.is_some() {
            let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
            if let (
                Some(mesh),
                Some(small),
                Some(large),
                Some(c0),
                Some(c1),
                Some(c2),
                Some(c3),
                Some(c4),
            ) = (
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionMesh),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionSmall),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionLarge),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionCutter0),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionCutter1),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionCutter2),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionCutter3),
                db.rva(larp_loader::larp_titledb::SymbolId::OcclusionCutter4),
            ) {
                let spec = crate::occlusion::OcclusionSpec {
                    mesh: larp_game::hooks::Function {
                        rva: mesh as usize,
                        entry: larp_loader::larp_titledb::w22::OCCLUSION_MESH_ENTRY,
                        rip_relative: &[],
                    },
                    small: larp_game::hooks::Function {
                        rva: small as usize,
                        entry: larp_loader::larp_titledb::w22::OCCLUSION_SMALL_ENTRY,
                        rip_relative: &[],
                    },
                    large: larp_game::hooks::Function {
                        rva: large as usize,
                        entry: larp_loader::larp_titledb::w22::OCCLUSION_LARGE_ENTRY,
                        rip_relative: &[],
                    },
                    cutters: [
                        c0 as usize,
                        c1 as usize,
                        c2 as usize,
                        c3 as usize,
                        c4 as usize,
                    ],
                };
                // SAFETY: mapped verified retail 1.0.2.1 image; no title thread runs yet.
                let true_img_size = larp_loader::mapped_image_size(image.base())
                    .unwrap_or(image.info().size_of_image as usize);
                if let Err(why) =
                    unsafe { crate::occlusion::install(&spec, image.base(), true_img_size) }
                {
                    tracing::warn!(why, "occlusion: AVX-512 install failed; leaving title occlusion active");
                }
            }
        }
    }
    // RtBvhHeap expansion (`LARP_RT_BVH_HEAP_MB=auto|0|501..=1536`; auto-scales to
    // 1024 MiB on >=24 GB VRAM and 1536 MiB on >=32 GB RTX 5090, stock 500 MiB on <=16 GB).
    // SAFETY: mapped image; single-threaded before title entry.
    let vram_bytes = larp_hle::modules::d3d12x::probe_max_vram_bytes();
    unsafe {
        larp_loader::rt_bvh_heap::apply_asked_for_vram(
            image.base(),
            image.info().size_of_image as usize,
            vram_bytes,
        )
    };
    // Tree 3D far-LOD distance lockstep (default ON; LARP_TREE_LOD_SYNC=0 disables).
    // SAFETY: mapped image; single-threaded before title entry.
    #[cfg(windows)]
    unsafe { larp_loader::detail::install_tree_lod_sync(&hash, image.base(), image.info().size_of_image as usize) };
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::fence_wait(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::audio_ring::install(&hash, image.base());
    {
        let img_size = larp_loader::mapped_image_size(image.base())
            .unwrap_or(image.info().size_of_image as usize);
        crate::audio_slots::install(&hash, image.base(), img_size);
    }
    crate::hooks::spatial_audio_init(&hash, image.base());
    crate::hooks::capacities(&hash, image.base()).map_err(anyhow::Error::msg)?;
    // Preserve `hooks::capacities`'s 3,840 MiB expansion while enforcing the 2,199 MiB
    // Series X floor on Series S retail images running with >= 16 GiB host RAM.
    crate::poolfix::ensure_series_s_graphics_heap_floor(
        &hash,
        image.base(),
        image.info().size_of_image as usize,
        matches!(console, Console::SeriesS),
        host_total_ram_gib(),
    );
    // `view_guard` (baked ON; `LARP_VIEW_PROBE_BOUND` retired in NS3-4.4) patches the full
    // SwissTable probe loop at `+0x50EB7FB..+0x50EB9D8` (bounding even full-tombstone/zero-group
    // tables), which overlaps `tintfix`'s 7-byte jump at `+0x50EB9D1`.
    tracing::info!(
        "hook: LARP_TINT_FIX deferred to view_guard bounded SwissTable probe at title+0x50eb7fb"
    );
    crate::effects::install(image.base(), image.info().size_of_image as usize);
    // Zero-shader-recompile runtime toggles for vignette/film grain/lens flares (defaults ON).
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { larp_hle::screenfx::install(&hash, image.base()) };
    crate::hair::install(image.base(), image.info().size_of_image as usize);
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::mip_level_pace(&hash, image.base());
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::global_cbuf_upload(&hash, image.base());
    crate::hooks::fw_pool_guard(&hash, image.base(), image.info().size_of_image as usize);
    crate::hooks::frame_batch_take(&hash, image.base());
    crate::hooks::wave17_title_hooks(&hash, image.base());
    crate::hooks::vtable_guard(&hash, image.base(), image.info().size_of_image as usize);
    // NS3-9.5: Clean-room retail 1.0.2.1 patches (`larp-titledb` symbols; `asked.rs` is
    // Bucket 4 — subsumed by ButterCream's lazy `copyback::buffers` which only copies
    // textures after an explicit CPU ask).
    let _ = larp_hle::tequila_retail::apply_tree_crossfade_10m(image.base(), &hash);
    let _ = larp_hle::tequila_retail::apply_crisp_sun_shadows(
        image.base(),
        &hash,
        vram_bytes.unwrap_or(0) >> 30,
    );
    crate::hooks::underwater_glass(&hash, image.base());
    crate::hooks::phone_exposure(&hash, image.base());
    crate::hooks::hdr_calibration_delay(&hash, image.base());
    crate::hooks::weather_cycle_day0(&hash, image.base());
    crate::hooks::constant_heap::watch(&hash, image.base());
    crate::hooks::interior_pool_aabb(&hash, image.base(), image.info().size_of_image as usize);
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::turn_limit(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    crate::w22_fixes::install(&hash, image.base(), image.info().size_of_image as usize);
    crate::wl7_safety::install(
        &hash,
        image.base(),
        image.info().size_of_image as usize,
        matches!(console, Console::SeriesS),
    );
    // Hold `[8 GiB + 16 MiB, 128 GiB)` on AMD GPUs across the first lazy host
    // D3D12 device init triggered inside `dlss`/`fsr`/`xess` prepare (before
    // `spawn_main` and `d3d12x::create_device`; clean-room `L16 0404e9e`).
    larp_hle::modules::d3d12x::with_high_va_init_guard(|| dlss(&hash, &image))?;
    if std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").as_deref() == Ok("1")
        && crate::hud_virtual::stage_address().is_some()
        && let Some(mode) = larp_game::hooks::hooks(&hash).and_then(|hooks| hooks.upscaler_mode)
        && let Some(&output) = larp_core::NATIVE_OUTPUT.get()
        && crate::hooks::frame_reset_for_hud(image.base(), &mode)
    {
        crate::hud_virtual::configure_live(image.base(), image.base() + mode.reset_request, output);
    }
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::reflection_tiles(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::motion_demote_choice(&hash, image.base(), vram_bytes);
    let settings_hooked = crate::hooks::settings(&hash, image.base());
    // Sync `raw_reflections` with `larp_gpu::rrraw` and arm Beer BEFORE
    // `rr_reflections::install` so `rr_reflections` skips bypass/car-paint patches
    // when Beer owns reflection globals while keeping the `DESTROY` guard active.
    let menu_raw_refl = larp_hle::settings::raw_reflections();
    let env_raw_refl = std::env::var("LARP_RR_RAW").ok();
    let env_dlss_rr_low_vram = std::env::var("LARP_DLSS_RR_ALLOW_LOW_VRAM").ok();
    let dlss_rr_vram_ok =
        larp_hle::dlss::dlss_rr_vram_ok(vram_bytes, env_dlss_rr_low_vram.as_deref());
    let rr_at_start = larp_hle::dlss::live()
        && larp_hle::dlss::asked_dlss_rr()
        && dlss_rr_vram_ok
        && larp_hle::rr::active_backend().is_none();
    let raw_refl_vram_ok =
        larp_hle::settings::raw_reflections_vram_ok(vram_bytes, env_raw_refl.as_deref());
    if !raw_refl_vram_ok && rr_at_start {
        tracing::info!(
            vram_mib = vram_bytes.unwrap_or(0) >> 20,
            min_mib = larp_hle::settings::RAW_REFLECTIONS_MIN_VRAM_BYTES >> 20,
            "raw reflections auto-disabled on <=6 GiB GPU (+380 MB VRAM headroom guard, BNT-187); set LARP_RR_RAW=1 to force"
        );
    }
    if !raw_refl_vram_ok
        || !larp_hle::settings::raw_reflections_active(
            larp_hle::dlss::live(),
            rr_at_start,
            env_raw_refl.as_deref(),
            menu_raw_refl,
        )
    {
        larp_hle::rrraw::ask(false);
    }
    if build.is_some() {
        // SAFETY: mapped retail image; no title thread runs yet; bytes verified inside `arm_at_boot`.
        unsafe { larp_hle::beer::arm_at_boot(image.base(), rr_at_start) }
            .map_err(anyhow::Error::msg)?;
    } else {
        larp_hle::rrraw::decline();
    }
    // SAFETY: mapped retail image; no title thread runs yet; verifies prologue and bounds.
    unsafe {
        low_probes::install(
            &hash,
            image.base(),
            image.info().size_of_image as usize,
            larp_hle::settings::rt_expected_active(),
        );
    }
    // SAFETY: mapped retail image; no title thread runs yet; bytes verified inside `install`.
    unsafe { crate::rr_reflections::install(&hash, image.base(), image.info().size_of_image as usize, settings_hooked) };
    // SAFETY: mapped retail image; no title thread runs yet; bytes verified inside `install`.
    unsafe { crate::steady_reflections::install(&hash, image.base(), image.info().size_of_image as usize) };
    crate::hooks::ultra_reflection_ranges(&hash, image.base());
    crate::hooks::rt_clarity(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    crate::hooks::first_person(&hash, image.base());
    // Null-vtable child entity guard (0xC0000005 read 0x28 at title+0xdab0ee/+0xdab157; LARP_CHILD_GUARD=0 disables).
    // SAFETY: mapped title image; no title thread runs yet.
    unsafe { larp_hle::crashguard::install(&hash, image.base()) };
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::fov::install(&hash, image.base()) };
    larp_hle::modules::gameinput::install_minigame(&hash, image.base());
    crate::hooks::population(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    crate::hooks::install_instance_list_guard(&hash, image.base(), image.info().size_of_image as usize);
    crate::weather::install(&hash, image.base(), image.info().size_of_image as usize);
    // 13 non-weather retail 1.0.2.1 logic fixes (default ON; LARP_TITLEFIXES=0 disables).
    crate::titlefixes::install(&hash, image.base(), image.info().size_of_image as usize);
    // Retail 1.0.2.1 NULL-pointer crash-guard detours (`+0x542fc00`, `+0x4bebb5b`; LARP_NULL_GUARDS=0 disables).
    crate::titlefixes::install_null_pointer_guards(&hash, image.base(), image.info().size_of_image as usize);
    // The mouse on the world map (build 1.0.2.1 only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mapmouse::install(image.base()) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    // Opt-in `W11C-10c` live Heap 0/2 alloc/free hooks feeding `larp-gpu::host::recomp_mem`
    // (`LARP_RECOMP_READBACK=1|2`, default OFF; verifies exact 61-byte retail 1.0.2.1 sites).
    // SAFETY: mapped title image; single-threaded before title entry.
    unsafe {
        crate::ramhooks::install_recomp_mem(&hash, image.base(), image.info().size_of_image as usize);
    }
    crate::heap_events::heap_events(&hash, image.base());
    // Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mousehook::install(image.base()) };
    larp_hle::mousehook::set_turn_callback(crate::hooks::note_mouse_camera_turn_u32);
    // Wire frontend/pause probe into stream pager for bounded pause-menu / map-tile loan (`38-neon-tequila 1fcbf04`).
    larp_hle::pager::set_paused_probe(larp_hle::mousehook::is_paused_or_frontend);
    if build.is_some()
        && let Some(watch_addr) = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1()
            .resolve(image.base(), larp_loader::larp_titledb::SymbolId::PagerWatch)
    {
        larp_hle::pager::set_watch(watch_addr);
    }
    // Keyboard driving and the vehicle camera auto-center switch (both opt-in).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::vehicle::install(&hash, image.base()) };
    // Syncable `jfmmm/jf-pc-native-controls` integration (default ON; `LARP_NATIVE_INPUT=0` disables; `LARP_PHONE_TOUCH=1` enables phone-only).
    larp_native::install(&hash, image.base());
    // Shared script-event dispatcher, native pause-menu `<Settings> PC` entry (#2530),
    // and opt-in pause-menu Exit Game clean shutdown (`exit_game = on` or `LARP_EXIT_GAME=1`).
    if build.is_some() {
        // SAFETY: mapped build 1.0.2.1 image, no title thread runs yet.
        match unsafe { larp_hle::scriptevents::install(&image) } {
            Ok(()) => {
                // SAFETY: mapped build 1.0.2.1 image, shared dispatcher installed.
                if let Err(why) = unsafe { larp_hle::settings::pause::install(&image) } {
                    tracing::warn!(why, "pause menu: `<Settings> PC` entry not installed");
                }
            }
            Err(why) => tracing::warn!(why, "script events: shared dispatcher not installed"),
        }
    }
    // SAFETY: mapped title image, no title thread runs yet.
    unsafe { larp_hle::exitgame::install(&hash, &image) };
    // Opt-in `LARP_RECGUARD=report|1` (`W12A-23c`, default OFF) vs default `LARP_RECSET_GUARD`.
    // Both target type-0x1a pusher `+0x04e4e010`, so when `LARP_RECGUARD` is explicitly armed
    // we install `crate::recguard` alone and skip `larp_hle::recguard` to avoid double-hooking.
    // SAFETY: mapped title image; no title thread runs yet; bytes verified before patching.
    if !unsafe { crate::recguard::install(&hash, image.base(), image.info().size_of_image as usize) } {
        // YMM-safe 16-bit record-set overflow guard (`LARP_RECSET_GUARD`, default ON).
        // SAFETY: mapped title image; no title thread runs yet; bytes checked before patching.
        unsafe { larp_hle::recguard::install(image.base(), image.info().size_of_image as usize, build.is_some()) };
    }
    // Task-graph join worker wake (`LARP_JOIN_WAKE`, default ON; 0/off disables).
    // SAFETY: mapped title image; no title thread runs yet; hash & all sites byte-checked.
    unsafe { larp_hle::joinwake::install(&hash, image.base()) };
    // Job-worker sleep-order repair (`+0x221C381`, 51 B in-place, `S-04` / `BNT-031` / `BNT-073`):
    // mark asleep before both helped-pool and own-pool checks (disjoint from `+0x221C3B9`).
    crate::hooks::install_job_wake(&hash, image.base());
    // SysDependency worker WaitOnAddress futex + Dekker exact wake + linked-pool recheck
    // (installed AFTER joinwake verifies 0x4da4240 bytes; `LARP_JOB_FUTEX=0` disables).
    crate::hooks::install_sysdep_futex(&hash, image.base());
    } else {
        larp_hle::rrraw::decline();
        tracing::info!(
            title_profile_id = active_profile.id(),
            cartridge_kind,
            "NS4-5 DefaultScarlettProfile active: skipped GTA-VI-only hooks and TitleDb RVAs"
        );
    }
    // Atomic `clzero` loop & `monitorx`/`mwaitx` patching on Intel CPUs (`LARP_PATCH_CLZERO`/`LARP_PATCH_WAITS`).
    #[cfg(windows)]
    larp_loader::patches_start(image.base());
    if matched_known_title {
    if let Some(original_exe) = original_for_bench {
        crate::viper_load::install(&image, &original_exe, bench_res)?;
        drop(original_exe);
    }
    // NS3-9.5: MIT Faster Startup (Zlizz3R); strictly zero-patch no-op under `bench_ipc` / `viper_load`.
    if let Err(err) = larp_hle::tequila_retail::FasterStartup::install(
        image.base(),
        &hash,
        image.info().size_of_image as usize,
        want_bench || larp_hle::bench_ipc::is_active(),
    ) {
        tracing::warn!(error = %err, "tequila_retail: fast_startup install failed");
    }
    // W37-B05: return-address Sleep(1|2) loading-screen tick handover (0 binary patches, bench_ipc neutral).
    // SAFETY: `image` is our live mapped copy-on-write title image; no title threads run yet.
    unsafe {
        larp_hle::install_loadwait(&hash, image.base(), want_bench || larp_hle::bench_ipc::is_active());
    }
    // W37-B04: .pdata-safe ordered spin-queue backoff (64 pauses -> 16 yields -> 2 ms WaitOnAddress).
    // SAFETY: as above.
    unsafe {
        crate::queue_turn::install(&hash, image.base());
    }
    // Surgical native-Rust recompilation of verified 1.0.2.1 hot title functions
    // (installed AFTER `joinwake::install` and `viper_load::install`, before `spawn_main`;
    // `LARP_RECOMP=0` or per-module `LARP_RECOMP_<MOD>=0` disables).
    #[cfg(windows)]
    if build.is_some() {
        // SAFETY: mapped title image, all earlier prologue-checking hooks already installed,
        // no title thread running yet; `cbv_min_align = 1` because `hooks::constant_uploads`
        // already patches CBV alignment at the 6 callers.
        unsafe {
            let dl = larp_hle::direct_list_hooks();
            let orig_fills = crate::hooks::orig_table_fills();
            larp_recomp::render::set_direct_list_hooks(larp_recomp::render::DirectListHooks {
                vtable_std: dl.vtable_std,
                vtable_newer: dl.vtable_newer,
                set_pipeline: dl.set_pipeline,
                set_cmp_table: dl.set_cmp_table,
                set_gfx_table: dl.set_gfx_table,
                set_cmp_tables_batch: dl.set_cmp_tables_batch,
                set_gfx_tables_batch: dl.set_gfx_tables_batch,
                orig_gfx_fill: orig_fills[0],
                orig_cmp_fill: orig_fills[1],
                set_cmp_constants: dl.set_cmp_constants,
                set_gfx_constants: dl.set_gfx_constants,
                set_cmp_srv: dl.set_cmp_srv,
                set_gfx_srv: dl.set_gfx_srv,
                set_cmp_uav: dl.set_cmp_uav,
                set_gfx_uav: dl.set_gfx_uav,
                execute_indirect: dl.execute_indirect,
                execute_indirect_gfx_va: dl.execute_indirect_gfx_va,
                execute_indirect_gfx_buf: dl.execute_indirect_gfx_buf,
            });
            larp_recomp::render::set_flush_relays_mask(crate::hooks::flush_relays_hooked_mask());
            let recomp_applied = larp_recomp::apply_asked(
                image.base(),
                image.info().size_of_image as usize,
                1,
                Some(larp_hle::rootsize::learned),
                crate::subrender::wait_semaphores_info(),
            );
            if recomp_applied.render_replaced > 0 {
                crate::hooks::register_recomp_flush_fallbacks(
                    larp_recomp::render::recomp_bind_gfx_descriptor_tables_alt as *const () as usize,
                    larp_recomp::render::recomp_bind_gfx_descriptor_tables as *const () as usize,
                    larp_recomp::render::recomp_bind_cmp_descriptor_tables as *const () as usize,
                );
            }
            // BLAKE3-verified pre-render record prefetch (baked ON; `LARP_RECOMP_TUPDATE_OPT` retired in NS3-4.4).
            larp_recomp::tupdate::install(
                image.base(),
                image.info().size_of_image as usize,
            );
            // Clean-room WL-S08 7 AVX2 Guest RAGE 1.0.2.1 recompilations (NS3-4.1 #4).
            let wl_s08_installed = larp_recomp::wl_s08::install(
                image.base(),
                image.info().size_of_image as usize,
            );
            tracing::info!(wl_s08_installed, "wl_s08: clean-room 1.0.2.1 AVX2 recompilations installed");
        }
        #[cfg(target_arch = "x86_64")]
        let _ = crate::p78_parallel::install(&hash, image.base());
    }
    }
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    larp_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // Finalize 2 MiB (or 4 KiB manual-test) section protections + stub slab right
    // after all pre-launch detours/hooks are placed and right before `spawn_main`.
    image.finalize_large_page_protections();
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls, larp_hle::modules::placement::title_thread)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    larp_hle::overlay::playtime::checkpoint();
    larp_hle::bench_ipc::flush_on_exit();
    larp_hle::joinwake::at_exit();
    larp_hle::mips::viewkeep::log_summary();
    larp_hle::modules::d3d12x::grc_flush::log_stats_shutdown();
    crate::poolfix::log_arena4_shutdown_stats();
    crate::hooks::log_motion_demote_shutdown_stats();
    larp_hle::shortcuts::restore();
    if larp_hle::legacy::is_active() {
        let s = larp_hle::legacy::mesh_expand::tier_b_stats();
        tracing::info!(
            draws = s.draws,
            indirect = s.indirect_draws,
            wraps = s.wraps,
            barriers_saved = s.barriers_saved,
            direct_batches = s.direct_batches,
            "legacy Tier-B mesh_expand shutdown summary"
        );
    }
    crate::subrender_order::at_exit();
    crate::audio_slots::at_exit();
    let gc_skips = crate::titlefixes::gc_mark_null_skips();
    if gc_skips != 0 {
        tracing::warn!(
            skips = gc_skips,
            "null_guards: skipped null/low/tagged GC cell headers at title+0x6e03d8 (GH #71/#72)"
        );
    }
    let _ = larp_hle::gpu_details::record_run_outcome(
        &dred_base,
        gpu_details_cfg,
        user_dred.as_deref(),
        None,
    );
    println!("title exited with {code}");
    Ok(())
}

pub(crate) fn resolve_pipelines_dir(cfg: &larp_core::Config, shaders_dir: &Path) -> std::path::PathBuf {
    let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
    if let Some((dir, _)) = larp_core::config::pipelines_override(env.as_deref(), None) {
        match larp_core::config::cache_dir_at(&dir) {
            Ok(valid) => {
                println!("pipelines      kept in {} (from LARP_PIPELINE_CACHE_DIR)", valid.display());
                return valid;
            }
            Err(e) => tracing::warn!(
                "pipeline cache: {} (from LARP_PIPELINE_CACHE_DIR) cannot be used ({e:#}); using default",
                dir.display()
            ),
        }
    }
    cfg.cache_subdir("pipelines").unwrap_or_else(|_| shaders_dir.with_file_name("pipelines"))
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `larp_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &larp_loader::LoadedImage, hash: &str) -> Result<()> {
    use larp_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

fn should_round_own_sizes_on_grid(
    dlss_wanted: bool,
    upscaler_env: Option<&str>,
) -> bool {
    if !dlss_wanted {
        return false;
    }
    !upscaler_env.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false")
    })
}

/// Unless `LARP_UPSCALER=off`: the title's FidelityFX upscaler is answered
/// by DLSS, FSR or DittoSR (`larp_gpu::dlss`, `larp_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX, AMD's runtime and DittoSR's on the host device);
/// each one missing is said, and with none the title is left as it is.
fn dlss(hash: &str, image: &larp_loader::LoadedImage) -> Result<()> {
    use larp_hle::dlss;
    let mode = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    let wanted = dlss::wanted();
    let upscaler_env = std::env::var("LARP_UPSCALER").ok();
    if let Some(mode) = mode {
        if should_round_own_sizes_on_grid(wanted, upscaler_env.as_deref()) {
            // Also when DLSS/FSR are active: user may switch back to native TAAU in-game.
            crate::hooks::own_sizes_on_grid(image.base(), &mode);
        } else if !wanted {
            tracing::info!("upscaler: own_sizes_on_grid skipped (!dlss::wanted)");
        } else if upscaler_env.is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false")
        }) {
            tracing::info!("upscaler: own_sizes_on_grid skipped (LARP_UPSCALER=off)");
        }
    }
    if !wanted {
        if let Some(mode) = mode {
            crate::hooks::upscaler_fallback(image.base(), &mode);
        }
        return Ok(());
    }
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
    };
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let Some(mode) = mode else {
        not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    let (amd, ditto) = (larp_hle::ffx::Library::Amd, larp_hle::ffx::Library::Ditto);
    for (upscaler, name, prepared) in [
        (dlss::DLSS, "DLSS", dlss::prepare()),
        (dlss::FSR, "FSR", larp_hle::fsr::prepare(amd)),
        (dlss::DITTO, "DittoSR", larp_hle::fsr::prepare(ditto)),
        (dlss::XESS, "XeSS", larp_hle::xess::prepare()),
    ] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        crate::hooks::upscaler_fallback(image.base(), &mode);
        not_used("neither DLSS, FSR nor DittoSR is there");
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (LARP_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`larp_hle::ffx::prepare`).
        for line in larp_hle::dlssfg::prepare() {
            println!("dlss           {line}");
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    larp_loader::dump_stacks_on_schedule();
    larp_hle::modules::audio::timing_probe();
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &larp_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !larp_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: larp_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: larp_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, larp_loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, larp_loader::BindReport),
    ) -> Result<Option<usize>> {
        use larp_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = larp_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = larp_hle::HleResolver::new(self.host.clone());
                let old = larp_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = larp_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too.
                let resolver = larp_hle::modules::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

/// The initial prompt style `LARP_PROMPTS=auto` picks at start: key caps when
/// mouse & keyboard is asked for (`LARP_CONTROLS=mnk`) or no controller is
/// connected, PlayStation symbols for a DualSense/DS4, else Xbox prompts.
/// Switches live mid-game via `gameinput` as controllers connect or disconnect.
fn auto_prompt_style() -> larp_game::prompts::Style {
    use larp_hle::modules::gameinput::{self, ConnectedPad, mouse::ControlsMode};
    let mode = gameinput::mouse::controls_mode();
    let sdl_pad = gameinput::prompt_pad();
    let ps_present = || sdl_pad == ConnectedPad::PlayStation || gameinput::playstation_pad_present();
    let style = if mode != ControlsMode::Mnk
        && !ps_present()
        && (sdl_pad == ConnectedPad::Nintendo || gameinput::switch_pad_present())
    {
        larp_game::prompts::Style::Nintendo
    } else {
        pick_prompt_style(
            mode,
            ps_present,
            || sdl_pad == ConnectedPad::Xbox || gameinput::xinput_pad_present(),
        )
    };
    tracing::info!(
        controls = match mode {
            ControlsMode::Mnk => "mnk",
            ControlsMode::Pad => "pad",
            ControlsMode::Auto => "auto",
        },
        style = style.label(),
        "prompts: LARP_PROMPTS=auto picked the initial button style"
    );
    style
}

/// [`auto_prompt_style`]'s choice; the pad checks are asked only when needed
/// (an empty XInput slot is slow to answer).
fn pick_prompt_style(
    mode: larp_hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
    xinput_pad: impl FnOnce() -> bool,
) -> larp_game::prompts::Style {
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;
    if mode == ControlsMode::Mnk {
        Style::KeyCaps
    } else if playstation_pad() {
        Style::PlayStation
    } else if mode == ControlsMode::Pad || xinput_pad() {
        Style::Xbox
    } else {
        Style::KeyCaps
    }
}

struct ResolvedCartridge<'a> {
    profile: &'a dyn larp_title_api::TitleProfile,
    matched: larp_title_api::TitleMatch,
    matched_known_title: bool,
    cartridge_kind: &'static str,
}

fn resolve_title_cartridge<'a>(
    registry: &'a larp_title_api::TitleRegistry,
    info: &larp_pe::ImageInfo,
    identity: &larp_title_api::ImageIdentity,
) -> ResolvedCartridge<'a> {
    let (profile, matched) = registry.resolve_or_default(info, identity);
    let matched_known_title =
        !profile.is_fallback() && matched.confidence != larp_title_api::MatchConfidence::Fallback;
    let cartridge_kind = if matched_known_title
        && profile.id() == larp_title_gtavi::GtaViRetailProfile::PROFILE_ID
        && matched.build_label == "1.0.2.1"
    {
        "gtavi-1.0.2.1"
    } else if matched_known_title {
        profile.id()
    } else {
        larp_title_api::DefaultScarlettProfile::PROFILE_ID
    };
    ResolvedCartridge {
        profile,
        matched,
        matched_known_title,
        cartridge_kind,
    }
}

#[cfg(test)]
mod title_cartridge_tests {
    use super::resolve_title_cartridge;
    use larp_title_api::{
        DefaultScarlettProfile, HookInstallReport, HostPolicy, ImageIdentity, MatchConfidence,
        TitleContext, TitleRegistry, parse_blake3_hex, verify_retail_file_blake3,
    };
    use larp_title_gtavi::GtaViRetailProfile;

    fn synthetic_scarlett_pe64(pe_timestamp: u32, size_of_image: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 0x400];
        let e_lfanew: usize = 0x80;
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&(e_lfanew as u32).to_le_bytes());
        buf[e_lfanew..e_lfanew + 4].copy_from_slice(b"PE\0\0");

        let fh = e_lfanew + 4;
        buf[fh..fh + 2].copy_from_slice(&larp_pe::MACHINE_AMD64.to_le_bytes());
        buf[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes());
        buf[fh + 4..fh + 8].copy_from_slice(&pe_timestamp.to_le_bytes());
        buf[fh + 16..fh + 18].copy_from_slice(&0xF0u16.to_le_bytes());
        buf[fh + 18..fh + 20].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = fh + 20;
        buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        buf[opt + 4..opt + 8].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 24..opt + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 40..opt + 42].copy_from_slice(&10u16.to_le_bytes());
        buf[opt + 48..opt + 50].copy_from_slice(&10u16.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 68..opt + 70].copy_from_slice(&larp_pe::layout::subsystem::XBOX.to_le_bytes());
        buf[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes());
        buf[opt + 72..opt + 80].copy_from_slice(&0x10_0000u64.to_le_bytes());
        buf[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[opt + 88..opt + 96].copy_from_slice(&0x10_0000u64.to_le_bytes());
        buf[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let sec = opt + 0xF0;
        buf[sec..sec + 8].copy_from_slice(b".text\0\0\0");
        buf[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes());
        buf[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes());
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        buf[0x200] = 0xC3;
        buf
    }

    #[test]
    fn resolves_gtavi_1021_and_falls_back_cleanly_for_other_scarlett_pe() {
        let registry: TitleRegistry = larp_title_gtavi::default_registry();

        let retail_pe = synthetic_scarlett_pe64(0x7952_987A, 0x2000);
        let retail_info = larp_pe::ImageInfo::parse(&retail_pe).expect("parse retail stub");
        let retail_digest = parse_blake3_hex(larp_loader::larp_titledb::RETAIL_1_0_2_1_BLAKE3)
            .expect("valid retail BLAKE3 digest");
        let retail_id =
            ImageIdentity::from_image_info("game_scarlett_master.exe", &retail_info, retail_digest);
        let resolved_gtavi = resolve_title_cartridge(&registry, &retail_info, &retail_id);
        assert!(resolved_gtavi.matched_known_title);
        assert_eq!(resolved_gtavi.profile.id(), GtaViRetailProfile::PROFILE_ID);
        assert_eq!(resolved_gtavi.cartridge_kind, "gtavi-1.0.2.1");
        assert_eq!(resolved_gtavi.matched.confidence, MatchConfidence::ExactDigest);
        assert!(!resolved_gtavi.profile.is_fallback());

        let other_pe = synthetic_scarlett_pe64(0x6912_3456, 0x2000);
        let (other_info, other_id) =
            ImageIdentity::from_pe_bytes("synthetic_non_gtavi.exe", &other_pe)
                .expect("parse synthetic non-GTA-VI Scarlett PE64");
        let resolved_other = resolve_title_cartridge(&registry, &other_info, &other_id);
        assert!(!resolved_other.matched_known_title);
        assert_eq!(resolved_other.profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(resolved_other.cartridge_kind, "default-scarlett");
        assert_eq!(resolved_other.matched.confidence, MatchConfidence::Fallback);
        assert!(resolved_other.profile.is_fallback());

        let retail_dir =
            std::env::temp_dir().join(format!("larp-run-ro-retail-{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("larp-run-ro-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&retail_dir);
        std::fs::create_dir_all(&retail_dir).expect("create temp retail dir");
        let retail_path = retail_dir.join("synthetic_non_gtavi.exe");
        std::fs::write(&retail_path, &other_pe).expect("write temp synthetic PE");

        verify_retail_file_blake3(&retail_path, other_id.source_blake3)
            .expect("initial read-only BLAKE3 verification must pass");
        let ctx = unsafe {
            TitleContext::with_mapped_image(
                &other_id,
                &retail_path,
                &cache_dir,
                other_pe.as_ptr() as usize,
                other_pe.len(),
                true,
            )
        }
        .expect("valid COW TitleContext");
        let report = resolved_other
            .profile
            .install_memory_hooks(&ctx)
            .expect("fallback hook install must be a clean no-op");
        assert_eq!(report, HookInstallReport::empty());
        let mut policy = HostPolicy::stock();
        resolved_other.profile.configure_hle_quirks(&mut policy);
        assert_eq!(policy, HostPolicy::stock());
        verify_retail_file_blake3(&retail_path, other_id.source_blake3)
            .expect("synthetic retail PE must remain immutable on disk (§7.0)");
        let _ = std::fs::remove_dir_all(&retail_dir);
    }
}

#[cfg(test)]
mod prompt_style_tests {
    use super::pick_prompt_style;
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;

    #[test]
    fn mouse_and_keyboard_asked_for_shows_key_caps_even_with_pads() {
        assert_eq!(pick_prompt_style(ControlsMode::Mnk, || true, || true), Style::KeyCaps);
    }

    #[test]
    fn playstation_pad_shows_playstation_symbols() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || true, || false), Style::PlayStation);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || true, || false), Style::PlayStation);
    }

    #[test]
    fn xbox_pad_or_pad_mode_keeps_xbox_prompts() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || true), Style::Xbox);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || false, || false), Style::Xbox);
    }

    #[test]
    fn no_controller_shows_key_caps() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || false), Style::KeyCaps);
    }

    #[test]
    fn mnk_never_asks_about_pads() {
        let style = pick_prompt_style(
            ControlsMode::Mnk,
            || panic!("PlayStation check asked"),
            || panic!("XInput check asked"),
        );
        assert_eq!(style, Style::KeyCaps);
    }
}

/// NVIDIA's D3D12 driver defaults its GPU shader code heap to 512 MiB when no
/// per-app or global DRS override (`0x001ABC0F`) is set. Passing `Some(512)` to
/// `pipeline::make` lets the engine avoid flooding the default heap with extra
/// prebound/resident PSOs (`ButterCream#32`/`#34`), while non-NVIDIA hosts pass `None`.
#[cfg(any(windows, test))]
const NV_DEFAULT_SHADER_HEAP_MB: u32 = 512;

#[cfg(any(windows, test))]
fn effective_nv_shader_heap_mb(mb: Option<u32>) -> u32 {
    mb.unwrap_or(NV_DEFAULT_SHADER_HEAP_MB)
}

#[cfg(test)]
mod nv_shader_heap_tests {
    use super::{NV_DEFAULT_SHADER_HEAP_MB, effective_nv_shader_heap_mb};

    #[test]
    fn effective_nv_shader_heap_defaults_to_512_on_nvidia() {
        assert_eq!(effective_nv_shader_heap_mb(None), NV_DEFAULT_SHADER_HEAP_MB);
        assert_eq!(effective_nv_shader_heap_mb(Some(512)), 512);
        assert_eq!(effective_nv_shader_heap_mb(Some(1024)), 1024);
        assert_eq!(effective_nv_shader_heap_mb(Some(2048)), 2048);
        let non_nvidia: Option<Option<u32>> = None;
        let nv_default: Option<Option<u32>> = Some(None);
        let nv_raised: Option<Option<u32>> = Some(Some(1024));
        assert_eq!(non_nvidia.map(effective_nv_shader_heap_mb), None);
        assert_eq!(nv_default.map(effective_nv_shader_heap_mb), Some(512));
        assert_eq!(nv_raised.map(effective_nv_shader_heap_mb), Some(1024));
    }
}

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `larp_hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Also reads NVIDIA's shader heap for the
/// menu. Run before anything reads them (the advisor, the mods, the title).
pub fn menu_choices(
    exe: &Path,
    own_exe: Option<&Path>,
    stream: Option<u64>,
    card: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    if let Some(p) = own_exe {
        let _ = OWN_EXE.set(p.to_path_buf());
    }
    #[cfg(windows)]
    {
        if let Some(info) = crate::nvprofile::startup_heap(own_exe) {
            larp_hle::settings::shader_heap_is(Some(info.mb));
            larp_hle::set_nv_shader_heap_mb(Some(effective_nv_shader_heap_mb(info.mb)));
            let target = match &info.target {
                crate::nvprofile::HeapTarget::Ours(cmd) => larp_hle::NvHeapTarget::Ours(cmd.clone()),
                crate::nvprofile::HeapTarget::Existing(name) => {
                    larp_hle::NvHeapTarget::Existing(name.clone())
                }
                crate::nvprofile::HeapTarget::ByPath => larp_hle::NvHeapTarget::ByPath,
            };
            larp_hle::note_nv_shader_heap(info.mb, target);
            tracing::info!(
                mb = ?info.mb,
                effective_mb = effective_nv_shader_heap_mb(info.mb),
                target = ?info.target,
                "nvprofile: startup shader heap reported to device-removed advice"
            );
        } else {
            let key = crate::nvprofile::own_path().unwrap_or_else(|_| "larp.exe".to_owned());
            let heap_mb = crate::nvprofile::query_heap_mb(&key);
            larp_hle::settings::shader_heap_is(heap_mb);
            larp_hle::set_nv_shader_heap_mb(heap_mb.map(effective_nv_shader_heap_mb));
        }
    }
    let Ok(cfg) = larp_core::Config::load() else { return (stream, card) };
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title.id)) else { return (stream, card) };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| larp_hle::settings::menu_value(&settings, key);
    for entry in larp_game::settings::restart_forwarded_env_vars() {
        if std::env::var_os(entry.env).is_some() {
            continue;
        }
        if let Some(to) = value(entry.key)
            .as_deref()
            .and_then(|v| larp_game::settings::map_menu_ini_value(entry.key, v))
        {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(entry.env, to) };
            larp_hle::settings::set_by_menu(entry.env);
            println!("settings       menu: {}={to}", entry.env);
        }
    }
    let budget = |key: &str| value(key).and_then(|v| v.parse::<u64>().ok()).filter(|&mb| mb > 0);
    (stream.or_else(|| budget("stream_budget")), card.or_else(|| budget("card_budget")))
}
/// `LARP_TITLE_WATCHDOG=0`: the title's watchdog is told to quit. It ends
/// the process when its heartbeat has not changed for 30 one-second ticks,
/// by writing to address 0 (`+0x23cf683`, which reads as a crash); larp
/// feeds the heartbeat while a draw waits for its pipeline, but a stall
/// elsewhere (stream-in, a long driver call) still trips it. In
/// VIctory-NVIDIA every run on an RTX 5060 Laptop that ended at
/// `+0x23cf683` had stood 30 s with its frames stopped first. The flag is
/// set again every half second, as the title may clear it while it starts.
/// Off by default: with it a real hang stays a hang instead of ending.
fn quiet_title_watchdog(base: usize, hash: &blake3::Hash) {
    if !std::env::var("LARP_TITLE_WATCHDOG").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    let Some(flag) = larp_loader::watchdog_quit_flag(base, hash) else {
        eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog is not where it is in 1.0.2.1; left alone");
        return;
    };
    eprintln!("LARP_TITLE_WATCHDOG=0: the title's 30 s watchdog is told to quit");
    let started = std::thread::Builder::new().name("larp-watchdog-off".to_owned()).spawn(move || loop {
        // SAFETY: a byte of the image's writable data (the flag the
        // watchdog reads), found by `watchdog_quit_flag`.
        let byte = unsafe { &*(flag as *const std::sync::atomic::AtomicU8) };
        byte.fetch_or(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(500));
    });
    if let Err(error) = started {
        eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog could not be told to quit: {error}");
    }
}

/// Extracts `OptionalHeader.SizeOfImage` from raw PE32+ bytes so retail
/// `SizeOfImage` can be restored in memory after loading a BOLT-expanded PE.
#[cfg(any(windows, test))]
fn extract_pe_size_of_image(pe: &[u8]) -> Option<u32> {
    larp_pe::layout::optional_header_offset(pe)
        .and_then(|opt| larp_pe::layout::read_u32(pe, opt + 56))
}

/// Total physical host RAM rounded up to GiB (0 on non-Windows or query failure).
#[cfg(windows)]
fn host_total_ram_gib() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: zeroed POD struct with `dwLength` initialized.
    let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: valid writable `MEMORYSTATUSEX` buffer on the stack.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        mem.ullTotalPhys.div_ceil(1 << 30)
    } else {
        0
    }
}

#[cfg(not(windows))]
fn host_total_ram_gib() -> u64 {
    0
}

/// Restores retail `OptionalHeader.SizeOfImage` in memory before `set_main_image`,
/// `viper_load`, or `.asi`/`VISE` plugin scans run (clean-room `NS3-4.1` invariant).
#[cfg(windows)]
fn restore_bolt_size_of_image_if_needed(
    bolt_image_loaded: bool,
    retail_size_of_image: Option<u32>,
    image_base: usize,
) -> bool {
    if !bolt_image_loaded {
        return false;
    }
    let Some(retail_soi) = retail_size_of_image else {
        return false;
    };
    // SAFETY: `image_base` is the mapped guest PE image header in our process.
    unsafe { larp_loader::restore_size_of_image_at_base(image_base, retail_soi) }
}

/// Pins hot `.text` pages of `larp.exe` and `D3D12Core.dll` into the process
/// working set (`LARP_LOCK_HOT_CODE`, default ON; `0|off|false|no` disables)
/// when `>= 4 GiB` of physical RAM is available, preventing Windows from paging
/// out hot emulator or D3D12 runtime code during streaming bursts.
#[cfg(windows)]
fn lock_hot_code_pages() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Memory::VirtualLock;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessWorkingSetSize, SetProcessWorkingSetSize,
    };

    if matches!(
        std::env::var("LARP_LOCK_HOT_CODE").ok().as_deref().map(str::trim),
        Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
    ) {
        return;
    }
    const MIN_AVAIL_RAM: u64 = 4 << 30;
    const MAX_LOCK_BYTES: usize = 32 << 20;
    // SAFETY: zeroed struct with `dwLength` set.
    let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut mem) } == 0 || mem.ullAvailPhys < MIN_AVAIL_RAM {
        return;
    }

    let collect_text_ranges = |module: *mut std::ffi::c_void| -> Vec<(usize, usize)> {
        if module.is_null() {
            return Vec::new();
        }
        let base = module as usize;
        // SAFETY: loaded PE module header in our process.
        unsafe {
            if *(base as *const u16) != 0x5A4D {
                return Vec::new();
            }
            let e_lfanew = *((base + 0x3C) as *const u32) as usize;
            let nt = base + e_lfanew;
            if *(nt as *const u32) != 0x0000_4550 {
                return Vec::new();
            }
            let n_sections = *((nt + 6) as *const u16) as usize;
            let opt_size = *((nt + 20) as *const u16) as usize;
            let sec_table = nt + 24 + opt_size;
            let mut ranges = Vec::new();
            for i in 0..n_sections {
                let sec = sec_table + i * 40;
                let name = std::slice::from_raw_parts(sec as *const u8, 8);
                let vsize = *((sec + 8) as *const u32) as usize;
                let rva = *((sec + 12) as *const u32) as usize;
                let chars = *((sec + 36) as *const u32);
                // Executable code section (`IMAGE_SCN_MEM_EXECUTE`) or `.text`.
                if vsize > 0 && (name.starts_with(b".text") || (chars & 0x2000_0000) != 0) {
                    ranges.push((base + rva, vsize));
                }
            }
            ranges
        }
    };

    let mut ranges = Vec::new();
    // SAFETY: null retrieves the main executable module handle.
    let self_mod = unsafe { GetModuleHandleW(std::ptr::null()) };
    let host_texthot = if !self_mod.is_null() {
        // SAFETY: `self_mod` is our own mapped PE32+ executable header.
        unsafe { larp_bolt::large_pages::detect_texthot_in_mapped_image(self_mod as usize) }
    } else {
        None
    };
    ranges.extend(collect_text_ranges(self_mod));
    let d3d12core: [u16; 14] = [
        b'D' as u16, b'3' as u16, b'D' as u16, b'1' as u16, b'2' as u16, b'C' as u16, b'o' as u16,
        b'r' as u16, b'e' as u16, b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
    ];
    // SAFETY: NUL-terminated wide string.
    let d3d_mod = unsafe { GetModuleHandleW(d3d12core.as_ptr()) };
    ranges.extend(collect_text_ranges(d3d_mod));

    let wanted: usize = ranges.iter().map(|&(_, len)| len).sum::<usize>().min(MAX_LOCK_BYTES);
    if wanted == 0 {
        return;
    }
    // Expand soft working-set minimum so `VirtualLock` has headroom without imposing hard limits.
    // SAFETY: current process pseudo-handle and plain out pointers.
    unsafe {
        let proc = GetCurrentProcess();
        let (mut min_ws, mut max_ws) = (0usize, 0usize);
        if GetProcessWorkingSetSize(proc, &mut min_ws, &mut max_ws) != 0 {
            let need_min = min_ws.saturating_add(wanted).saturating_add(8 << 20);
            let need_max = max_ws.max(need_min.saturating_add(64 << 20));
            let _ = SetProcessWorkingSetSize(proc, need_min, need_max);
        }
    }
    let mut locked = 0usize;
    for (addr, len) in ranges {
        let room = MAX_LOCK_BYTES.saturating_sub(locked);
        if room == 0 {
            break;
        }
        let take = len.min(room);
        // SAFETY: mapped code section in current process.
        if unsafe { VirtualLock(addr as *const _, take) } != 0 {
            locked += take;
        }
    }
    if let Some(sec) = host_texthot {
        use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
        let entry = WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: sec.va() as *mut _,
            NumberOfBytes: sec.virtual_size,
        };
        let prefetched = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) != 0 };
        tracing::info!(
            host_texthot_rva = format_args!("{:#x}", sec.rva),
            host_texthot_bytes = sec.virtual_size,
            host_texthot_source_va = format_args!("{:#x}", sec.va()),
            host_texthot_two_mib_aligned = sec.two_mib_aligned,
            host_texthot_prefetched = prefetched,
            "NS3-4.1 host_texthot_stage0"
        );
    }
    if locked > 0 {
        tracing::info!(
            locked_kib = locked >> 10,
            "pinned hot runtime code pages (LARP_LOCK_HOT_CODE=0 disables)"
        );
    }
}

/// Wave C.3 (Wall V2-3): Prefetches the guest `larp-image` `.text` section (`~95 MiB`)
/// via `PrefetchVirtualMemory` so code pages fault in once sequentially at load time
/// (`-5.1 s` boot, zero working-set bloat). Working-set pinning (`SetProcessWorkingSetSize`
/// + `VirtualLock`) is strictly opt-in via `LARP_LOCK_GUEST_TEXT=1` on ALL RAM sizes
/// (auto-locking on `>= 48 GiB` hosts prevented Windows from balancing the working set
/// and bloated Peak WS by `+3.8–5.0 GB`).
#[cfg(any(windows, test))]
fn should_lock_guest_text(env: Option<&str>) -> bool {
    matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

#[cfg(windows)]
fn prefetch_and_lock_guest_text(base: usize) {
    use windows_sys::Win32::System::Memory::{
        PrefetchVirtualMemory, VirtualLock, WIN32_MEMORY_RANGE_ENTRY,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessWorkingSetSize, SetProcessWorkingSetSize,
    };

    if matches!(
        std::env::var("LARP_LOCK_HOT_CODE").ok().as_deref().map(str::trim),
        Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
    ) {
        return;
    }
    // Parse guest PE `.text` (and optional V3-2.5 `.texthot`) bounds directly from mapped header.
    let (text_range, hot_range): (Option<(usize, usize)>, Option<(usize, usize)>) = unsafe {
        if *(base as *const u16) != 0x5A4D {
            (None, None)
        } else {
            let e_lfanew = *((base + 0x3C) as *const u32) as usize;
            let nt = base + e_lfanew;
            if *(nt as *const u32) != 0x0000_4550 {
                (None, None)
            } else {
                let n_sections = *((nt + 6) as *const u16) as usize;
                let opt_size = *((nt + 20) as *const u16) as usize;
                let sec_table = nt + 24 + opt_size;
                let mut found_text = None;
                let mut found_hot = None;
                for i in 0..n_sections {
                    let sec = sec_table + i * 40;
                    let name = std::slice::from_raw_parts(sec as *const u8, 8);
                    let vsize = *((sec + 8) as *const u32) as usize;
                    let rva = *((sec + 12) as *const u32) as usize;
                    if vsize > 0 && name == b".texthot" {
                        found_hot = Some((base + rva, vsize));
                    } else if vsize > 0 && name.starts_with(b".text\0") && found_text.is_none() {
                        found_text = Some((base + rva, vsize));
                    }
                }
                (found_text, found_hot)
            }
        }
    };
    let Some((text_addr, text_len)) = text_range else {
        return;
    };

    // 1. Bulk sequential prefetch of the entire guest `.text` (and `.texthot` if BOLT-optimized).
    let proc = unsafe { GetCurrentProcess() };
    let mut entries = [
        WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: text_addr as *mut _,
            NumberOfBytes: text_len,
        },
        WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: hot_range.map_or(std::ptr::null_mut(), |(a, _)| a as *mut _),
            NumberOfBytes: hot_range.map_or(0, |(_, l)| l),
        },
    ];
    let n_entries = if hot_range.is_some() { 2 } else { 1 };
    let prefetched = unsafe { PrefetchVirtualMemory(proc, n_entries, entries.as_mut_ptr(), 0) != 0 };

    // 2. Pin guest `.text` into the working set ONLY when explicitly requested via
    //    `LARP_LOCK_GUEST_TEXT=1` (default OFF on ALL RAM sizes, including >= 48 GiB).
    //    Calling `SetProcessWorkingSetSize` + `VirtualLock(97.5 MiB)` prevents Windows
    //    from balancing the process working set, bloating Peak WS by +3.8-5.0 GB even
    //    on 64 GB hosts. `PrefetchVirtualMemory` above remains always ON.
    const MAX_GUEST_LOCK_BYTES: usize = 112 << 20;
    let lock_requested =
        should_lock_guest_text(std::env::var("LARP_LOCK_GUEST_TEXT").ok().as_deref());
    let mut locked_kib = 0usize;
    if lock_requested {
        let lock_len = text_len.min(MAX_GUEST_LOCK_BYTES);
        unsafe {
            let (mut min_ws, mut max_ws) = (0usize, 0usize);
            if GetProcessWorkingSetSize(proc, &mut min_ws, &mut max_ws) != 0 {
                let need_min = min_ws.saturating_add(lock_len).saturating_add(16 << 20);
                let need_max = max_ws.max(need_min.saturating_add(128 << 20));
                let _ = SetProcessWorkingSetSize(proc, need_min, need_max);
            }
            if VirtualLock(text_addr as *const _, lock_len) != 0 {
                locked_kib = lock_len >> 10;
            }
        }
    }
    tracing::info!(
        text_kib = text_len >> 10,
        prefetched,
        locked_kib,
        lock_requested,
        "guest .text residency: prefetched (working-set pin opt-in via LARP_LOCK_GUEST_TEXT=1)"
    );
}

#[cfg(test)]
mod guest_text_lock_tests {
    use super::{extract_pe_size_of_image, should_lock_guest_text, should_round_own_sizes_on_grid};
    use larp_game::settings::{map_menu_ini_value, restart_forwarded_env_vars};

    #[test]
    fn extract_pe_size_of_image_reads_pe32plus_header_and_rejects_bad_inputs() {
        let mut pe = vec![0u8; 0x200];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        let opt = 0x80 + 24;
        pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        pe[opt + 56..opt + 60].copy_from_slice(&0x0B06_D000u32.to_le_bytes());
        assert_eq!(extract_pe_size_of_image(&pe), Some(0x0B06_D000));
        assert_eq!(extract_pe_size_of_image(&[0u8; 32]), None);
    }

    #[cfg(windows)]
    #[test]
    fn restore_bolt_size_of_image_restores_retail_soi_in_memory_and_preserves_protection() {
        use super::restore_bolt_size_of_image_if_needed;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
            PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };

        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!page.is_null(), "VirtualAlloc failed");
        let base = page as usize;
        let opt = 0x80usize + 24;
        let sec_sentinel_off = opt + 0xF0;
        unsafe {
            let hdr = std::slice::from_raw_parts_mut(base as *mut u8, 0x1000);
            hdr[0..2].copy_from_slice(b"MZ");
            hdr[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
            hdr[0x80..0x84].copy_from_slice(b"PE\0\0");
            hdr[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
            hdr[opt + 56..opt + 60].copy_from_slice(&0x0B60_0000u32.to_le_bytes());
            hdr[opt + 60..opt + 64].copy_from_slice(&0x1000u32.to_le_bytes());
            hdr[sec_sentinel_off..sec_sentinel_off + 8].copy_from_slice(b".texthot");

            let mut old = 0u32;
            assert_ne!(VirtualProtect(page, 0x1000, PAGE_READONLY, &mut old), 0);

            // Non-BOLT launch must leave SizeOfImage untouched.
            assert!(!restore_bolt_size_of_image_if_needed(false, Some(0x0B06_D000), base));
            assert_eq!(((base + opt + 56) as *const u32).read_unaligned(), 0x0B60_0000);

            // BOLT launch restores retail SizeOfImage in memory before mod/.asi scans.
            assert!(restore_bolt_size_of_image_if_needed(true, Some(0x0B06_D000), base));
            assert_eq!(((base + opt + 56) as *const u32).read_unaligned(), 0x0B06_D000);
            // Adjacent `.texthot` section header bytes remain completely intact.
            assert_eq!(
                std::slice::from_raw_parts((base + sec_sentinel_off) as *const u8, 8),
                b".texthot"
            );
            // Read-only PE header protection is restored cleanly.
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(
                VirtualQuery(page, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.Protect & 0xFF, PAGE_READONLY);

            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn guest_text_lock_is_opt_in_only() {
        for off in [
            None,
            Some(""),
            Some("  "),
            Some("0"),
            Some("off"),
            Some("OFF"),
            Some("false"),
            Some("no"),
            Some("auto"),
            Some("2"),
        ] {
            assert!(!should_lock_guest_text(off), "expected false for {off:?}");
        }
        for on in [
            Some("1"),
            Some(" 1 "),
            Some("on"),
            Some("ON"),
            Some("true"),
            Some("True"),
            Some("yes"),
            Some("YES"),
        ] {
            assert!(should_lock_guest_text(on), "expected true for {on:?}");
        }
    }

    #[test]
    fn own_sizes_on_grid_respects_dlss_wanted_and_upscaler_off() {
        assert!(!should_round_own_sizes_on_grid(false, None));
        assert!(!should_round_own_sizes_on_grid(false, Some("dlss")));
        assert!(should_round_own_sizes_on_grid(true, None));
        assert!(should_round_own_sizes_on_grid(true, Some("dlss")));
        assert!(!should_round_own_sizes_on_grid(true, Some("off")));
        assert!(!should_round_own_sizes_on_grid(true, Some(" OFF ")));
        assert!(!should_round_own_sizes_on_grid(true, Some("0")));
    }

    #[test]
    fn menu_vars_forward_all_six_previously_drifted_keys_from_schema() {
        let vars = restart_forwarded_env_vars();
        let lookup = |key: &str| {
            vars.iter()
                .find(|entry| entry.key == key)
                .map(|entry| entry.env)
                .unwrap_or_else(|| panic!("menu var `{key}` not forwarded from SETTINGS_SCHEMA"))
        };

        let mut seen = std::collections::HashSet::new();
        for entry in &vars {
            assert!(seen.insert(entry.key), "duplicate menu key: {}", entry.key);
            assert!(!entry.env.is_empty(), "empty env for {}", entry.key);
        }

        assert_eq!(lookup("mfg_unlocker"), "LARP_MFG_UNLOCKER");
        assert_eq!(map_menu_ini_value("mfg_unlocker", "1"), Some("1"));
        assert_eq!(map_menu_ini_value("mfg_unlocker", "0"), None);

        assert_eq!(lookup("upscaler_sharpener"), "LARP_SHARPEN_MODE");
        assert_eq!(map_menu_ini_value("upscaler_sharpener", "rcas"), Some("rcas"));
        assert_eq!(map_menu_ini_value("upscaler_sharpener", "cas"), Some("cas"));
        assert_eq!(map_menu_ini_value("upscaler_sharpener", "nis"), Some("nis"));
        assert_eq!(map_menu_ini_value("upscaler_sharpener", "fsr"), None);

        assert_eq!(lookup("raw_reflections"), "LARP_RR_RAW");
        assert_eq!(map_menu_ini_value("raw_reflections", "1"), Some("1"));
        assert_eq!(map_menu_ini_value("raw_reflections", "0"), None);

        assert_eq!(lookup("texture_sharpness"), "LARP_TEXTURE_SHARPNESS");
        assert_eq!(map_menu_ini_value("texture_sharpness", "sharp"), Some("sharp"));
        assert_eq!(map_menu_ini_value("texture_sharpness", "soft"), Some("soft"));
        assert_eq!(map_menu_ini_value("texture_sharpness", "off"), Some("off"));
        assert_eq!(map_menu_ini_value("texture_sharpness", "ultra"), None);

        assert_eq!(lookup("color_filter"), "LARP_COLOR_FILTER");
        for pct in ["0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100"] {
            assert_eq!(map_menu_ini_value("color_filter", pct), Some(pct));
        }
        assert_eq!(map_menu_ini_value("color_filter", "15"), None);

        assert_eq!(lookup("phone_touch"), "LARP_PHONE_TOUCH");
        assert_eq!(map_menu_ini_value("phone_touch", "1"), Some("1"));
        assert_eq!(map_menu_ini_value("phone_touch", "0"), None);

        assert_eq!(lookup("panel_advanced_info"), "LARP_PANEL_ADVANCED_INFO");
        assert_eq!(map_menu_ini_value("panel_advanced_info", "1"), Some("1"));
        assert_eq!(map_menu_ini_value("panel_advanced_info", "0"), None);

        assert_eq!(lookup("shot_debug_info"), "LARP_SHOT_DEBUG_INFO");
        assert_eq!(map_menu_ini_value("shot_debug_info", "compact"), Some("compact"));
        assert_eq!(map_menu_ini_value("shot_debug_info", "f9"), Some("f9"));
        assert_eq!(map_menu_ini_value("shot_debug_info", "off"), Some("off"));
        assert_eq!(map_menu_ini_value("shot_debug_info", "invalid"), None);
    }

    #[test]
    fn dred_next_run_marker_arms_once_and_removes_file() {
        let dir = std::env::temp_dir().join(format!("bc_dred_marker_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("dred-next-run.txt");
        std::fs::write(&marker, "1\n").unwrap();
        assert_eq!(super::take_dred_next_run_marker(&dir), Some("1".to_owned()));
        assert!(!marker.exists(), "marker must be consumed after one session");
        assert_eq!(super::take_dred_next_run_marker(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Reads and deletes `dred-next-run.txt` (1-session post-crash auto-arm marker, `Q-2.2`).
fn take_dred_next_run_marker(dred_base: &std::path::Path) -> Option<String> {
    let marker = dred_base.join("dred-next-run.txt");
    let raw = std::fs::read_to_string(&marker).ok()?;
    let _ = std::fs::remove_file(&marker);
    let val = raw.trim();
    if val.is_empty() || val == "0" {
        None
    } else {
        Some(val.to_owned())
    }
}

fn consume_dred_next_run_marker(dred_base: &std::path::Path) {
    let Some(val) = take_dred_next_run_marker(dred_base) else {
        return;
    };
    if std::env::var_os("LARP_DRED").is_none() {
        // SAFETY: single-threaded startup before D3D12 device creation or title threads.
        unsafe { std::env::set_var("LARP_DRED", &val) };
    }
    tracing::info!(
        value = %val,
        "dred: consumed 1-session dred-next-run.txt post-crash marker (Q-2.2)"
    );
}
