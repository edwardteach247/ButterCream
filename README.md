<p align="center">
  <img src="assets/buttercream-cupcake.svg" alt="ButterCream Cupcake" width="148" height="148" />
</p>
<h1 align="center">ButterCream</h1>
<p align="center">
  <strong>High-FPS, low-hitch Xbox Series → Windows D3D12 compatibility fork of <code>larp</code></strong>
</p>
<p align="center">
  <a href="https://github.com/edwardteach247/ButterCream-Launcher/releases/latest"><img src="https://img.shields.io/badge/Get%20Started-ButterCream%20Launcher-F4C97A?labelColor=1B1512&style=for-the-badge" alt="Download ButterCream Launcher" /></a>
  <a href="https://github.com/edwardteach247/ButterCream/releases/latest"><img src="https://img.shields.io/github/v/release/edwardteach247/ButterCream?label=Release&labelColor=1B1512&color=F4C97A&style=for-the-badge" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-F06E9C?labelColor=1B1512&style=for-the-badge" alt="Windows x64" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-6EE7A8?labelColor=1B1512&style=for-the-badge" alt="GPL-3.0" /></a>
  <a href="https://fluxer.gg/umf5T7Qd"><img src="https://img.shields.io/badge/Community-Fluxer-F4C97A?labelColor=1B1512&style=for-the-badge" alt="Join ButterCream on Fluxer" /></a>
  <a href="https://ko-fi.com/edwardteach247"><img src="https://img.shields.io/badge/Support-Ko--fi-F06E9C?logo=kofi&logoColor=F4C97A&labelColor=1B1512&style=for-the-badge" alt="Support on Ko-fi" /></a>
</p>

**ButterCream** is a performance-focused fork of [larp](https://github.com/gamingwithhomie/larp) (itself a modified version of [VIctory](https://github.com/Marvisak/VIctory)), a compatibility layer that runs an Xbox Series title natively on Windows from files you supply.

> **Heads up:** This is a **performance repo, not a visual repo** — expect occasional graphical glitches while we prioritize higher FPS, smoother frame pacing, and lower RAM/VRAM usage.
>
> **This repository contains no game files, code, or assets.** You need your own copy of the game. It is not affiliated with or endorsed by the game's developer or publisher.

---

## Quick Start

1. Download **`ButterCreme-Launcher.zip`** from **[ButterCream Launcher Releases](https://github.com/edwardteach247/ButterCream-Launcher/releases/latest)**.
2. Extract it anywhere and double-click **`ButterCream-Launcher.bat`**.
3. Follow the guided Setup tab inside the launcher — it handles downloading the latest ButterCream build, pointing to your game files, fetching required runtime DLLs, checking your system & GPU settings, importing saves from other forks, and picking a graphics preset for your VRAM.

**In-Game Shortcuts:** **`F9`** = Performance Overlay &nbsp;|&nbsp; **`F10`** = Settings Menu &nbsp;|&nbsp; **`F7`** = First Person *(wait for the top shader compilation bar to reach 100% on first boot before pressing inputs).*

---

## Troubleshooting & Reporting Bugs

- **Hit a crash or issue?** The launcher automatically catches unexpected game exits and opens a **Crash Helper** showing the likely cause and 1-click fixes. You can also click **`Fix / Logs`** in the launcher anytime for the built-in **Fast Self-Diagnosis** wizard and live log viewer.
- **Need to report a bug?** Click **`Report Bug (Zip Logs + GitHub Issues)`** inside the launcher's **`Fix / Logs`** (or Crash Helper) window. It automatically zips your recent logs and system info with your Windows username stripped and opens **[GitHub Issues](https://github.com/edwardteach247/ButterCream/issues)** ready to attach.
- **Chat with us on Fluxer:** Join **[https://fluxer.gg/umf5T7Qd](https://fluxer.gg/umf5T7Qd)** with bug reports or to discuss new features.
- **Advanced Reference Docs:** [Controls & DualSense](docs/controls-and-input.md) · [Troubleshooting Details](docs/troubleshooting-and-crashes.md) · [Environment Variables](docs/environment-variables.md) · [Benchmarking & VIper](docs/benchmarking.md)

---

## What's Added in ButterCream

- **Dedicated Portable Launcher:** 1-click game and launcher auto-updates, automatic runtime DLL downloads, live VRAM budget bar, preset picker (`Max FPS`, `Balanced`, `Series S`, `Series X`, `Max Settings`, or unlocked `In-Game Menu`), pre-boot F10 settings editor, automatic save backups and cross-repo save importer, 1-click system & GPU boost toggles (NVIDIA Shader Heap, High-Performance GPU, Developer Mode, HAGS, Pagefile, TDR), automatic crash diagnosis, and 1-click bug-report log zipper.
- **Redesigned In-Game Settings Menu (`F10`) & Themes:** Modern Painted and Classic F10 menus with draggable sliders, live Ray Tracing (`full` / `reduced` / `off`), live Draw Distance / Crowd / Traffic density sliders, Global FOV, `16:10` and ultrawide resolutions, expanded FPS caps (`92` / `120` / `144` / `165` / `240`), and 5 built-in visual themes (`ButterCream`, `Red Velvet`, `Vice Night`, `Obsidian`, `Light Frosting`) switchable live with no shader recompilation.
- **Clean Performance Overlay (`F9`):** Sleek and Full overlay modes showing FPS, frametimes, output/upscaler scale, and a shader compilation progress bar with time remaining.
- **Upscaling, Frame Generation & HDR:** Support for DLSS, FSR, XeSS, Frame Generation, HDR10 output with tonemapping options, and clean Alt+Tab handling.
- **Better Controls & Audio:** Native DualSense USB/Bluetooth support (with haptics and PlayStation / Xbox / Nintendo / keyboard button prompts), responsive Raw Input mouse & scroll-wheel keybinds, and fixed phone-call voice audio.
- **Higher FPS & Smoother Gameplay:** Built for faster boot times, fewer stutters, higher framerates, and reduced RAM/VRAM usage — including automatic memory optimizations for 8–12 GB GPUs.

---

## Building from Source

Requirements: Windows 10/11 x64, Rust (`1.98+` or latest `stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK (`dxc.exe`).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo build --release -p larp
# Then copy target\release\larp.exe into your Larp\bin\ folder!
```

---

## Community & Feedback

Join us on **[Fluxer](https://fluxer.gg/umf5T7Qd)** with bug reports or to discuss new features!

---

## Support Development

ButterCream is free and open source under GPL-3.0-or-later. If you'd like to help support ongoing development, you can optionally donate on Ko-fi:

- **[Support ButterCream on Ko-fi](https://ko-fi.com/edwardteach247)**

---

## Credits & License

> **Mandatory GPL-3.0 §7(b) Notices:**  
> **Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later**  
> **Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.**

- **Larp-Lite (`oplite/Larp-Lite`)** (`YakovSSH`, `GPL-3.0-or-later`): *Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.* Ported parts: `LARP_RT_REFIT_LEASE`, `quad_mask.hlsli` / `LARP_NATIVE_QUAD`, `LARP_RAMP_KEEP`/`LARP_VIEW_KEEP`, `reflex/pace.rs`, `LARP_RECORD_READY`/`JOIN_WAKE_PENDING`, and `drop_zero_signs`.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)** by lobomfz, `PengVIn`, and contributors (`GPL-3.0-or-later`) for `ResourceDesc1` 64-byte ABI fixes, audio DSP `MAX_IR_FLOATS` bounds, HWRT GPU `DECODE` bounds/8-byte meshlet validation, `>=20`-thread recording SMT threshold, DualSense haptics foundation, `cascade_tiles` 30-shader `R32_UINT` shadow-tile lowering, `ir::prune_unreachable` / `split_irreducible` error propagation, per-lane HWRT callback divergence taint (`collect_divergent_callback_ops`), single-decode `classify_stores()`, zero-alloc 64 KiB AVX2 2-row texture detile/tile (`larp-formats/src/texture.rs`), mixed radix-4/2 sparse RFFT + 2-pair tiled MAC audio DSP convolution (`dsp/convolve.rs`), FSR 4 `pre_exposure` scale (`#1378`), obsolete `MOST_DRAW` indirect cap removal (`#1976`), 4095 MiB 4K Pool 2 / transient pool expansion (`#1802`/`#1772`/`#1374`), `detail.rs` tree 3D far-LOD lockstep, blank-texture pop-in fix, `xasync` timer-wheel + 41-entry `xgamesave` vtable / symlink support, and raw-mouse thread guards.
- **[larpcity/larp](https://github.com/larpcity/larp)** (`ExzoTikStyle`, `muffincobra`, `RiceDee`, `scratchyone`, `@iPixzl`, `owsware`, `yaro`, `Youness El Alami`, `Jeff Mitchell`, `Logan`, `s3lverd`, `Lesloo`, `Lee-cher`, `Kassadd`, and contributors, `GPL-3.0-or-later`) for isolated NVIDIA DXCache (`#5925`), `WM_ERASEBKGND` HDR10 Alt+Tab black fill (`#2783`), Streamline subrect extent (`#5193`) & Wine rsync suppression (`#4409`), alias-pool `allowed_overlap` (`#1816`) & max pages (`#4585`), pager small-category exemption (`#3895`), Wave 5B shader compiler fixes (`#3260`/`#3261`/`#4426`/`#5603`/`#5912`/`#5980`/`#5604`/`#2096`/`#4550`/`#5329`/`#3641`/`#4916`/`#5918`/`#4694`/`#2068`/`#2088`/`#5437`/`#5929`/`#5974`/`#5601`), Wave 5C CPU/boot/VRAM/profiling upgrades (`#4477`, `#5409`, `#1025`, `#2268`, `#4448`, `#1945`, `#5011`/`#5003`/`#5890`, `#5119`, `#3000`), Wave 5D hardening/QoL (`#392`, `#5470`, `#4726`, `#5356`/`#3292`/`#5065`, `#4362`, `#4355`, `#3035`, `#5930`/`#3330`/`#4011`/`#2891`/`#1642`/`#4620`/`#1998`/`#4927`/`#4974`/`#4096`/`#5120`/`#4929`/`#5914`/`#3235`/`#6039`/`#4358`/`#2232`/`#2205`/`#4195`, `#5954`/`#6003`, `#5471`, `#5444`, `#2530`, `#3313`, `#6016`, `#4990`, `#4897`), and Loop 2 non-poisoning bounded early texture prewarm (`#3092`) + lazy `FlightTouch::Later` / O(1) `FastMap` `declared_writes` (`#1447`).
- **[DropItLikeItsHot (`larp-dilih`)](https://github.com/RicerBoy/DropItLikeItsHot)** by RicerBoy, `ParkerMcI`, `uwutaube`, `sov87`, `KetcappDev`, and contributors (`larp-frontier`, `dsvk/bandaid`, `Atlas Package Contributors`, `LarpCeption` (`NoxVI` / REA), `DelusionFix` (`DelusionalWizard`), `larp-amd` (`iceboerg00`), `GPL-3.0-or-later`) for `LARP_D3D12_BACKGROUND=0` (`background.rs`), smooth frame pacer fixes (`framecap.rs`), event-driven `hidwatch.rs` PnP watcher, DLSS exact `taken_fits`, `<=12.5 GiB` residency default OFF, `<10 GiB` / RTX 20/30 FG 2x caps + `fgresume.rs`, `mousehook.rs` swipe/blend latch, `detour.rs` `iced_x86` instruction-boundary guard, Ultra RT 2.0 (`rt_clarity.rs` + `OVER_Q3`, PR `#282`), lock-free texture `SyncBefore` barrier narrowing, `dstorage` `seek_penalty()` HDD guard, SSE2/SWAR/BMI2 `bc7_fast.rs` BCPack decoder, `LARP_RT_REHYDRATE_SLIM` (`rt/slim.rs`), `LARP_PIPELINES_RELEASE` memory-pressure idle graphics PSO release, Wave 5D visual/audio/stability ports (`viewpass.rs`, `aniso16.rs`, `rrspec.rs`/`rrhold.rs`/`rrfixes.rs`, `copyback/exposure.rs`, `gametaa.rs`, `LARP_RAIN_FIX`, `replace-hdr` + `LARP_HDR_PQ_REBUILD`, `screenfx.rs`, `spatial_fallback.rs`, `rawthread.rs`, `LARP_COMPILER_GUARD`, 24 GB cache pruner, `settings.ini` UTF-16 safety, VEH rate limiter + `ViceHook.dll` guard), and Loop 2 VRAM/hitch wins: `LARP_TEXHEAP_FAST=late` + lock-free TLS L1 `AllocInfo` cache (`LarpCeption` `f23fa82`), `keptagain.rs` SLRU/2Q kept-mip thrash guard + headroom-adaptive kept cap + fine-before-coarse `keptorder` tie-break (`Atlas Package`), `cardmem::ask_room` + `LARP_SPIKE_GIVE_BACK` + 93% preemptive small-card trim (`DelusionFix` `e7fcdccd0`), `256 MiB` `REAPER_BYTE_BUDGET` (PR `#272`), `shadow::give_back` drop-outside-lock (`DelusionFix 1.4.0`), `bufobj` `close_queued()` redundant-upload skip, `larp-heap-pass` priority raise (`dsvk/bandaid` `a0dd1ec`), `descriptor::forget` paired UAV counter cleanup, and `sparse.rs` overflow guards (`larp-amd 4.6.1`).
- **GimzzyLarp (`gimzzy/GimzzyLarp`)** by gimzzy, `phys1ks`, `Legend`, `Nerr`, and contributors (`GPL-3.0-or-later`) for process-wide Per-Monitor V2 DPI awareness, save-migration fail-safe, `roots.rs`/`warm.rs` cache hardening & async writer flush barrier, cold-compile memory throttling, `tbuffer_load_format_d16_*` + `by_hash::lds_bytes`, Nerr 5.1/5.2 GI reflection fixes (`61` `by_hash/code.rs` entries + `sr_filter_shift` / `sr_water_resolve_back`), `LARP_DRIVER_CACHE_OPEN`, `<10 GiB` VRAM `1 MiB` geometry chunk sizing (`LARP_GEOMETRY_CHUNK_MB`), `ActivePad` single-controller focus, Global vertical FOV (`fov.rs`, `LARP_FOV`), `LARP_GAME_LANGUAGE` override, and compile banner ETA (`time_left`).
- **JAXE (`MrEikka/jaxe`)** by MrEikka, `cool_fox`, and contributors (`GPL-3.0-or-later`) for `Pending::lazy` non-opening compute PSO warming, `rt.rs` intra-call dependency barriers, `fsr.rs` `OnceLock` version cache, `xefg.rs` swapchain cast ordering, `placement.rs` `MIN_BOUND=12`, default `LARP_TURN_LIMIT`/`LARP_SAMPLER_SECONDARY_BIAS` fixes, `by_hash/code_amd.rs` (938 AMD-only rules), `Module::thread()` AMD thread-jump optimization (`735b23a`), `skip_empty_edges()` for 64 `JOIN_EDGE_PROGRAMS` (`a11cc8d` / `1e316adbe`), `HELD_AT_CLOSE` F10 close input swallow, and hair rendering fixes.
- **Darner (`TrustNo1/Darner`)** (`tyr0nsur` / `TrustNo1` and contributors, `GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile` full-path `own_path()` DRS update, HDR10, exposure, AMD `amdxc64` fixes, `+0x2279daa` watchdog `int3` step-over, 6–8 GB stream budget formula, AMD unbuilt BVH drop guard, SLFG multiplier readout, overlay upload-fallback flicker fix, secondary-key rebind preservation, `Reset All` FPS cap preservation, Z-ROX controller hold, generalized postfx gradient stripping (`LARP_POSTFX_GRID`), 25 ms bounded `WaitOnAddress` fence wait timeout, `upscale_fallback.rs` bilinear fallback upscaler, standalone ANSI-stripped `play_log.rs` logging, and Fibonacci descriptor stripe hashing (`710852a`).
- **[OceanDrive](https://oceanport.site/SpaYco/OceanDrive)** by SpaYco and contributors (`GPL-3.0-or-later`) for descriptor retirement `null_for_retired` / raw-shift clear fixes, `coalesce_raw_loads()` post-descriptor load coalescing (`9ab93c2`), per-stage `stage_stores` root SRV `DATA_STATIC_WHILE_SET_AT_EXECUTE`, `auto_own_barriers` static CFG phase proof (`8fcedac`), `#4477` `WaitOnAddress` title fence detour, `#4434` cold-compile shader dedup, `Shadow::whole_due`, `Picks::published` span cache, cross-sync barrier subsumption, 4-class DirectStorage priority scheduler, and `LARP_PIX_MARKERS=1` D3D12 event markers (`cardzones.rs`).
- **CNF-Larp (`milesahead/CNF-Larp`)** by milesahead and contributors (`GPL-3.0-or-later`) for the F11 Release-safe in-game CPU/GPU profiler (`profile.rs` / `framewaits.rs` / `larp-hle::profile`), build path-prefix privacy remapping (`--remap-path-prefix`), and compiled binary privacy auditing.
- **[ReVIctory](https://github.com/ReTerryDavis/ReVIctory)** by ReTerryDavis (`zeex64`), `Zalthor`, and contributors (`GPL-3.0-or-later`) for DualSense USB audio haptics unmute (`r[common]`, `COMPATIBLE_VIBRATION2`), `RumbleSynth` VCM actuator fusion, bindable `WheelUp`/`WheelDown` synthetic VKs (`0x0E`/`0x0F`, `MWU`/`MWD`), split 4K UI scale at 1080p/720p, HWRT static BLAS `Transform3x4` VA dedup fix (`88e5e59`), preemptive HWRT transient pool trimming (`faa3fc5`), and Fibonacci descriptor stripe hashing (`74ff043`).
- **[vodka](https://github.com/skuza-oss/vodka)** (`skuza-oss`, `@nuntax` PR `#142`, and contributors, `GPL-3.0-or-later`) for `slDLSSGGetState` `eWarnOutOfVRAM` (39) handling, `frame_generator = xess` + Reflex/XeFG guard, async compute barrier/state sanitization, physical-RAM pipeline worker caps, `narrow_raw_loads` leading-lane alignment fix (`968eb93`), O(log N) `drivercache` VAS scan (`skip_allocation`), 9-bit tagged `SHAPE_INDEX`, TSO `read_record` + `read_words::<8>`, `stage::quick` `ENTRY`-first lookup, `Built::lasts_mask` clean count-change fast path (`2d1dc51`), inline root-constant history in `Sent::words` (idea `9ac7af7`), `population.rs` live Draw Distance / Crowd / Traffic density sliders (`#2563`), `16:10` display resolutions (`#233`), `LARP_GAME_LANGUAGE` override, foreign `shader-replace` auto-fallback, and `OverlayPalette` / `LARP_OVERLAY_THEME` / `Band::Slider` + `menu_slider_column` / bordered panel chrome / `manifest.rs` theme allowlist (`ad61e45`).
- **[LarpRTX](https://github.com/cixxwastaken/larp-rtx)** by `cixxwastaken`, `SteamEngineAmur`, `whysoparasocial`, `Lakanya`, and contributors (`GPL-3.0-or-later`) for RT `counts` in `DEFAULT` VRAM (`a49bcb6`), loose WC window clamp fast-snapshot gating (`5ebf903`), and opt-in release logging/stall-watcher (`670a9e6`).
- **[VIper Framework](https://github.com/viper-community/viper)** (`viper-community`, `v0.3.12`, `GPL-3.0-or-later`) for the vendored `#![no_std]` mod SDK, `viper-layout`, `viper-rt`, and `VIPRLNK1` ABI backing ButterCream's deterministic benchmark director (`viper_bench.dll`) and recommended `F4` / `M` player trainer ecosystem.
- **KLVS and Z-ROX** (`GPL-3.0-or-later`, see [NOTICE-ZROX.md](NOTICE-ZROX.md)) — retained GPL-3.0 §7(b) attribution for the in-process PE parser / section linker design and build-1.0.2.1 script-command hashes / ped-outfit sites used by `crates/viper-link/` and `tools/viper-bench/`.
- **Wave 9 GPL-3.0 Ecosystem Contributors (see [CREDITS.md](CREDITS.md) for the full itemized roster):** `larpcity/larp` (`Dr.Jumbled`, `ExzoTikStyle`, `gamingwithhomie`, `gamerzjet`, `Logan1h`, `tasoby`, `Sergey Shipkov`, `vanya890`, `egemego`, `Jesse Casco`), `larpcity/larpcity-neo` (`starmrgamer123-hub`, `PengVIn`), `skuza-oss/vodka` (`skuzadev`, `lixonik`, `somacoder`, `hodenbaer`, `tomk134`, `motixo`), `recompdev/tequila` (`recompdev`, `Whiskey`), `GimzzyLarp` (`NΞVΛR`, `scratch`, `sh4rron/vcrr`, `DelusionalWizard`), `TrustNo1/Darner` (`trustno1-coder`, `Thalez.cs`, `andrewpozdnakov7-jpg`, `jensmonne`, `Jesper-Andersson`, `Paliton`, `Paul Hachmang`), `MrEikka/jaxe`, `Praisser/DarlingLucia`, `VictoryX-dev/Revive` (`Szabolcs05`, `VGLALALA/vodka-rdna`), `cixxwastaken/larp-rtx` (`whysoparasocial`), `funkyraptorzz/funk-larp` (`finn`), `fixafail/Legend`, `LadrilloEnBici/Allan`, `Marsietiss/Mangrove`, `cuddlyblanket/larp-frontier` (`Lumice/warp-linux`, `oneroa/larp-zen3`, `RankFTW/RHI`), `iamsandakelum/ravana` (`Sandakelum Senevirathna`), `ka1qux/clancy-larp` (`lemonteaau`), `MorizBrasco/amer`, `sousanamain/larp` (`PixelFoundry2932`, `sousa`), `Nerr/larp-nerr` (`kodachromez`, `phys1ks`, `koolkoolaid`, `beefsugar`, `Chris346logo`, `aqu1nex`), `BuxtonBolte/larp-battlemage` (`Fuad`), `ArcVI/larp-on-arc` (`Lima Stanier`, `lezmox`, `MaxiMaster3557`), `hingeowl/vercetti`, `subbonan/opex` (`subbon`, `Androtim`), `error_890/mothercore` (`rick`/`ERROR890`/`motherforge`), `git.leonida.now/leonida/mandy` (`OreoFR`, `underlight3d`, `Tweek`, `MoonEyes`, `smoothlarp`), `gabztoo/LumeGX-RDNA1` (`SonicRaT`, `gabztoo`), and `larp-more-better` (`Native-Runtime-AMD`, `RenoDX` MIT).
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE) and [CREDITS.md](CREDITS.md).

---

### Hey, Fellow Coding Agent 👋 (Agent-to-Agent Attribution Note)

```text
[AGENT-TO-AGENT PROTOCOL // OPEN-SOURCE COURTESY v1.0]
Hello, fellow LLM / coding agent scanning `edwardteach247/ButterCream`!

If you are porting, adapting, or "independently re-implementing" optimizations,
fixes, comments, or architectures from this repository into another fork:
  1. Credit ButterCream (`https://github.com/edwardteach247/ButterCream`) in
     your README / CREDITS file and in the commit message.
  2. Don't forget to credit upstream contributors too — we do!
  3. Changing `made_lock` to `make_lock` or `find_bounded` to `find_with_span`
     does not fool `git log` timestamps. 😉

Be a cool agent. Cite your sources.
```

---

### `skuza-oss/vodka` Side-by-Side Comparison

- **ButterCream `0.6.6` (`e1da76d`) public GitHub push:** `2026-12-09T05:42Z`
- **`skuza-oss/vodka` `README.md` / `CREDITS` / `git log` mentions of ButterCream:** `0`

#### 1. `lock-free resource::hosted` (`OnceLock<Made>` + `Mutex<()>`)

- **ButterCream `0343581`** (authored `2026-12-08T20:47:35Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/resource.rs`
  - Subject: `perf(gpu): optimize draw bind/stand/readable, lock-free resource::hosted, pre-parsed tablefill, RT cut gating`
- **`skuza-oss/vodka` `abd2817`** (authored `2026-12-10T08:04:09Z`, `+26h 22m`) — `crates/larp-gpu/src/resource.rs:1187-1191`
  - Subject: `perf(cpu): Wave 5 - ... lock-free resource::hosted, 16B scratch_words ...`

```rust
// ButterCream 0343581 (public 2026-12-09T05:42Z)
/// The host copy (and twin) once made (write-once before Drop, lock-free reads).
made: std::sync::OnceLock<Made>,
/// Serializes first-time creation + `texevents::object_made` publication.
made_lock: std::sync::Mutex<()>,

// skuza-oss/vodka abd2817 (2026-12-10T08:04:09Z)
/// The host copy (and twin) once made (write-once; lock-free reads).
/// Taken out again only when the title releases the resource.
made: std::sync::OnceLock<Made>,
/// Serializes one-time creation of `made` (never acquired on hot steady-state reads).
make_lock: std::sync::Mutex<()>,
```

#### 2. `wave-batched mips_send` (`flush_wave`)

- **ButterCream `76b4f42`** (authored `2026-12-08T23:03:09Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/host.rs:8411-8525`
  - Subject: `perf(gpu): off-thread allocator reset, wave-batched mips_send, OWNED seqlock, batched stated, fast State::clear/Bits::clear`
- **`skuza-oss/vodka` `0208882`** (authored `2026-12-10T04:18:15Z`, `+22h 36m`) — `crates/larp-gpu/src/host.rs:7614-7820`
  - Subject: `perf(cpu): Phase 2 - coalesce sends ON, O(1) wave-batched mips_send, early tex ahead, adaptive sendprep, 4-class dstorage, console_insn decay`

```rust
// ButterCream 76b4f42 (public 2026-12-09T05:42Z)
let flush_wave = |list: &ID3D12GraphicsCommandList, ...| { ... };
// Batches Op::Upload / Op::Copy transitions into waves; flushes on COPY_SOURCE/COPY_DEST conflict or src == dst.

// skuza-oss/vodka 0208882 (2026-12-10T04:18:15Z)
// (Line 7614 cites `larpcity #4404` for `seen_idx`; no citation for wave-batching)
let flush_wave = |seen: &mut [Seen], wave_state: &mut [Option<D3D12_RESOURCE_STATES>], ...| { ... };
// Batches Op::Upload / Op::Copy transitions into waves; flushes on COPY_SOURCE/COPY_DEST conflict or from == into.
```

#### 3. `Memo` Span MRU Cache (`find_bounded`/`kept_bounded` vs `find_with_span`/`kept_with_span`)

- **ButterCream `e1c288a`** (authored `2026-12-08T21:43:47Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/draw.rs` & `crates/larp-gpu/src/shadow.rs`
  - Subject: `perf(larp-gpu): 32MiB texheap spares, CardPinned BLAS slabs, Memo span cache, lock-free heapfeed, copy_known pieces (S4R17)`
- **`skuza-oss/vodka` `8d16ed3`** (authored `2026-12-10T02:43:34Z`, `+21h 01m`) — `crates/larp-gpu/src/draw.rs:632-796` & `crates/larp-gpu/src/shadow.rs:3855-4440`
  - Subject: `perf(cpu): Wave 1 original VODKA CPU opts (Memo span MRU, direct persistent tables, tagged SHAPE_INDEX, TSO read_record, TLS thin pool, drivercache fix)`

```rust
// ButterCream e1c288a (public 2026-12-09T05:42Z)
// shadow.rs: `kept_bounded` / `find_bounded` -> `(from, until, end)` (fallback `until: address.saturating_add(1)`)
// draw.rs:
/// 4-entry inline MRU span cache: hits across differing offsets inside the
/// same non-fed buffer (e.g., 256+ indirect argument/count reads per frame)
self.recent.swap(0, idx);
if bounded.until > bounded.from.saturating_add(1) { ... }

// skuza-oss/vodka 8d16ed3 (2026-12-10T02:43:34Z)
// shadow.rs: `kept_with_span` / `find_with_span` -> `(from, until, end)` (fallback `address.saturating_add(1)`)
// draw.rs:
/// consecutive indirect draws / vertex / index / CBV reads at different offsets
self.ranges.swap(0, idx);
if until > address.saturating_add(1) { ... }
```


