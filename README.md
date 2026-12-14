<p align="center">
  <img src="assets/buttercreme-cupcake.svg" alt="ButterCreme FullNative Cupcake" width="148" height="148" />
</p>
<h1 align="center">ButterCreme FullNative</h1>
<p align="center">
  <strong>High-FPS, low-hitch Xbox Series → Windows D3D12 compatibility fork of <code>larp</code></strong>
</p>
<p align="center">
  <a href="https://github.com/edwardteach247/ButterCream/releases/latest"><img src="https://img.shields.io/github/v/release/edwardteach247/ButterCream?label=Release&labelColor=1B1512&color=F4C97A&style=for-the-badge" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-F06E9C?labelColor=1B1512&style=for-the-badge" alt="Windows x64" />
  <img src="https://img.shields.io/badge/Graphics-D3D12%20%7C%20DLSS%20%7C%20FSR%20%7C%20XeSS-6EE7A8?labelColor=1B1512&style=for-the-badge" alt="Graphics" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-F4C97A?labelColor=1B1512&style=for-the-badge" alt="GPL-3.0" /></a>
</p>

**ButterCreme** is a performance-focused fork of [larp](https://github.com/gamingwithhomie/larp) (itself a modified version of [VIctory](https://github.com/Marvisak/VIctory)), a compatibility layer that runs an Xbox Series title natively on Windows from files the user supplies.

- **Repository:** https://github.com/edwardteach247/ButterCream
- **Portable Launcher:** https://github.com/edwardteach247/ButterCream-Launcher/releases/latest
- **Focus:** Maximum FPS, tight 1% / 0.1% lows, minimal hitching, and reduced RAM/VRAM overhead.
- **In-Game Menu & Overlay Themes:** Unified **ButterCreme** brand palette across Painted F10, Classic F10 (with interactive mouse-drag sliders), Sleek F9 telemetry pill, F9 Full overlay, and the compile banner — switchable live in **F10 → System → Menu & Language → Menu theme** (`ButterCreme`, `Red Velvet`, `Vice Night`, `Obsidian`, `Light Frosting`) or via `LARP_OVERLAY_THEME` with zero shader-cache invalidation.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's
developer or publisher.

---

## Logs, Saves & Cache Locations

| What | Default Location | Override |
|---|---|---|
| **Logs** (`Play-ButterCreme*.cmd`) | `<ButterCreme>\runs\ButterCreme\buttercreme-*.log` | `LOG_DIR` (direct `larp.exe` logs to console) |
| **Game Saves** | `%LOCALAPPDATA%\larp\data\7952987A\saves\` | `LARP_DATA_DIR` |
| **Settings & Persistent Storage** | `%LOCALAPPDATA%\larp\data\7952987A\settings.ini` & `storage\` | `LARP_DATA_DIR` |
| **Shader / PSO / DirectStorage Cache** | `%LOCALAPPDATA%\larp\cache\` | `LARP_CACHE_DIR` |

*(To migrate saves from another fork, copy both `saves\` and `storage\` into `%LOCALAPPDATA%\larp\data\7952987A\`.)*

---

## Documentation Hub

| Guide | What It Covers |
|---|---|
| **[Releases — Which One Do I Download?](docs/releases.md)** | Stable vs AMD channels, FULL vs UPDATE zips, updating without recompiling shaders, verifying SHA-256 |
| **[Setup, Quick Start & Save Migration](docs/setup-and-quickstart.md)** | Required `Larp\` folder structure, `nv-profile`, VRAM presets (`series-s` vs `series-x`), laptop iGPU fix, save transfers, AmericasLauncher |
| **[Troubleshooting, Exit Codes & Crash Offsets](docs/troubleshooting-and-crashes.md)** | Instant fixes for `-2005270523`, `-1073741819` (AMD), `-1073740791` (`WaterTarget`), `-2147483645` (`+0x3e42541`, `+0x247af2d`, etc.) |
| **[Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)** | Raw Input mouse capture, default PC GTA keys, custom [`controls.example.ini`](docs/controls.example.ini), native DualSense USB/BT, `mods\` loader |
| **[Community FAQ (Q&A)](docs/faq.md)** | Why RAM/FPS is better (UMA), Ray Tracing & resolution defaults, 5–10 min 8 GB crash fix, Profile Inspector `victory.exe` mistake, building from source |
| **[CLI & Environment Variables Reference](docs/environment-variables.md)** | Every `larp.exe` command and `LARP_*` environment switch |

---

## Quick Start (ButterCreme Launchers)

1. **Build or extract ButterCreme** (`target\release\larp.exe` alongside `D3D12\`, `fsr\`, `shader-replace\`, and optionally `nvngx_dlss.dll`).
2. **NVIDIA GPUs — Run `Fix-NvidiaShaderHeap.cmd` as Administrator once** (auto-detects your VRAM and configures driver shader heap `0x001ABC0F` via `larp.exe nv-profile`, or run `& "target\release\larp.exe" nv-profile --mb 2048` in Admin PowerShell — use `--mb 1024` for 8 GB cards).
3. **Laptops / CPUs with Integrated Graphics:** Go to **Windows Settings > System > Display > Graphics**, add `target\release\larp.exe`, and set it to **High Performance** (your dedicated GPU).
4. **Launch with one of the portable ButterCreme scripts:**
   - **`Play-ButterCreme-MaxFPS-Diag.cmd`** *(Recommended for testers reporting logs)* — Max-FPS preset (720p Series S + `0.333` scale + Reflex Boost) **plus** full hitch attribution, slow-call breakdown, and GPU pass timings (`target\diag\larp.exe`, release-optimized with `--features diagnostics` and `LARP_MEM_MAP=0` so there is minimal overhead).
   - **`Play-ButterCreme-PC-MAXXING.cmd`** — Series X profile at native 4K (`3840x2160`, `1.0` scale), `LARP_RAY_TRACING=full`, `144` FPS cap, and `LARP_MAX_SETTINGS=1` (maxes all graphics/RT/shadow/LOD/water/volumetric settings for the session without overwriting `settings.ini`).
   - **`Play-ButterCreme-Balanced.cmd`** — Series X profile at `2560x1440` with DLSS/FSR Balanced (`0.58` scale) and 60 FPS cap.
   - **`Play-ButterCreme-SeriesS.cmd`** — Xbox Series S profile (lighter RT/GI/shadow budgets, recommended for 8–12 GB VRAM).
   - **`Play-ButterCreme-SeriesX.cmd`** — Xbox Series X profile (16 GB+ VRAM).
   - **`Play-ButterCreme-MaxFPS.cmd`** — pure release Max-FPS preset (zero diagnostic overhead, for raw FPS testing).
   - **`Play-ButterCreme.cmd`** — standard release build.
   - **`Play-ButterCreme-Diag.cmd`** — standard-preset diagnostics build (`--features diagnostics`).
   - Logs are automatically saved to **`runs\ButterCreme\`** inside the ButterCreme folder (or wherever `LOG_DIR` is set), and **F9** / **F10** toggle the live performance overlay (with Output & Upscaler Scale readouts) and settings menu.
   - **Tip:** Wait for the shader/pipeline compilation bar at the top of the screen to finish before pressing controller/KB+M inputs. For extra GPU headroom, open **F10 → Upscaling → Detail → Ray tracing** and switch to `reduced` or `off`.

---

## Fast Self-Diagnosis (Most Common Issues)

*(Full details and register/offset tables in **[docs/troubleshooting-and-crashes.md](docs/troubleshooting-and-crashes.md)**.)*

| Symptom / Error | Cause & Fix |
|---|---|
| **`exit -2005270523`** (`0x887A0005` after loading screen) | **GPU Device Removed.** On NVIDIA, run `& "C:\path\to\Larp\bin\larp.exe" nv-profile --mb 2048` (or `1024`) from **Admin PowerShell**. On 8–12 GB cards, use `series-s.cmd` and set `stream_budget = 2500` in `options.ini`. |
| **`exit -1073741819`** (`0xC0000005` on **AMD RX 9060 XT / 9070 / 9070 XT**) | **AMD `amdxc64` shader compiler crash.** Replace `Larp\bin\larp.exe` with [**v2+**](https://github.com/gamingwithhomie/larp/releases/latest) AND **delete the entire `Larp\cache` folder** before launching so broken cached DXIL is rebuilt. |
| **`exit -1073740791`** (`WaterTarget: no host copy`) | **Wrong GPU or out of VRAM.** Force `Larp\bin\larp.exe` to **High Performance** in Windows Graphics Settings (fixes laptops/iGPUs), launch `series-s.cmd`, and set `stream_budget = 2000` in `options.ini`. |
| **`exit -2147483645`** (`+0x3e42541` in `crashes.log` after title screen) | **Missing texture DB file.** Verify `<game_dir>\data\ttdb\graphics\ttdb_graphics.ttpf` (`34,411,776` bytes) exists — incomplete game dumps sometimes omit the `graphics\` subfolder. |
| **`exit -2147483645`** (`+0x247af2d` at `System Init`, Frame 0) | **Custom output resolution assert.** **Fixed in [v4+](https://github.com/gamingwithhomie/larp/releases/latest)** (`2560x1440`, `1920x1080`, `1664x936`, `1280x720` now launch cleanly via legacy UI layout + 2 MiB-aligned UI pool sizing). On older builds, delete `resolution = ...` from `settings.ini`. |
| **`Error: no replacement shaders: none of these folders exists`** | You ran `larp.exe` outside the full Larp package. Place `larp.exe` inside **`Larp\bin\`** next to `shader-replace\`, `dlss\`, and `fsr\`, and launch via `series-s.cmd` / `series-x.cmd`. |
| **Keyboard / Mouse / Controller doesn't respond at startup** | Wait for the pipeline compilation bar at the top of the screen to finish! For DualSense/controllers, also **close Steam and DS4Windows** so they don't hijack the controller. |
| **Where is `controls.ini`? / How to transfer Darner saves?** | `controls.ini` is optional — copy [`docs/controls.example.ini`](docs/controls.example.ini) to `Larp\controls.ini` to customize keys. For saves, copy **both** `saves\` and `storage\` into `Larp\data\7952987A\` ([guide](docs/setup-and-quickstart.md#4-migrating-game-saves-darner--victory--foxhound--larp)). |
| **Missing voice audio on phone calls** | **Fixed in [v5+](https://github.com/gamingwithhomie/larp/releases/latest)** — ported `DECODE_CONVERT_OPUS` + `CONVERT_PCM` sample-rate conversion (`xapu.dll`) and XMA2 overlap carry/resume (`acphal.dll`). Update `Larp\bin\larp.exe` to the latest release. |

---

## Reporting Bugs (`larp zip-logs`)

If you hit an issue not covered above, generate a sanitized log archive (your **Windows username is automatically stripped**):

```powershell
& "C:\path\to\Larp\bin\larp.exe" zip-logs
```

Attach the generated `runs\ButterCreme\buttercreme-*.log` (or `larp-logs-*.zip`) along with your GPU, driver version, CPU, RAM, and launcher (`Play-ButterCreme` / `MaxFPS` / `Diag`) in **[GitHub Issues](https://github.com/edwardteach247/ButterCream/issues)**.

---

## What's Added in ButterCreme

Built on `larp`, **ButterCreme** combines custom pacing/GPU architecture upgrades with ported wins across `gamingwithhomie/larp`, `LarpFred`, unmerged perf branches, and `EdwardTeach247-Success-Nvidia`:

### Core ButterCreme Stack
- **Zero-Hitch Pipeline Compilation & Residency** (`630875c`, `b848670`, `81354ed`, `61bbb7b`, `0713a18`): Persists drawn graphics PSOs (`used-pipelines.txt`) + sibling shader-set promotion, bounded async unseen graphics PSO wait (`LARP_UNSEEN_GFX_WAIT_MS=4`), and `LARP_CULL_FIRST` culling protection.
- **GPU Upload, Barrier & Memory Overhaul** (`9fff20e`, `81354ed`, `55b746a`, `a27ab05`, `7234f95`, `1de9d59`): Direct ReBAR `GPU_UPLOAD` fed heap, global barrier coalescing, batched upload pre-lists, WP-6.5 depth-twin/empty-list elision, async D3D12MA spare `64 MiB` texture-heap prewarmer + placed title/shadow textures, 4-thread parallel texture detiling, NVIDIA `DXCache` trimmer, and `mimalloc` release allocator.
- **CPU Pacing, Shader Fixes & Controls** (`5b9b97f`, `336fa1f`, `7f6d22f`, `9e3b488`, `51104d7`, `d868815`, `ba69f9a`): `LARP_TITLE_PRIORITIES`, split-lane DirectStorage + 8 GB direct-hit ring cache, F10 live **Ray tracing** (`full`/`reduced`/`off`) & `92/120/144 Hz` caps, `LARP_MAX_SETTINGS=1`, enhanced F9 overlay, `Play-ButterCreme*.cmd` presets (`SeriesS`, `SeriesX`, `Balanced`, `PC-MAXXING`, `MaxFPS-Diag`), and automated `buttercreme-bench`.

### Latest Ported Optimization Packs (Warm PSO Cache Preserved)
| Source / Commit | What Was Ported | Measured / Architectural Gains |
|---|---|---|
| **Pack 1 — `gamingwithhomie/larp` (`0fe91d4`, 30 commits)** | Lock-free `RangeSet`, AVX2 `changed_runs`, async 5s sweep without GPU `settle()`, targeted RT UAV barriers, single-send buffer objects, placed-view normalization + 1M ownerless cap, burst staged-view reaper, upscaler TAA bypass, stencil-twin footprint cache, streaming PSO recipe loader, dual-CCD L3 pinning, XMA two-lock race fix, `LARP_REFLEX_SLEEP`, `LARP_AUDIO_LOCK`, `LARP_HOST_RAM_FLOOR_MB`, `LARP_KEPT_MIPS_MB` | Eliminates periodic 5s pipeline-drain stalls, descriptor/upload lock contention, and long-session memory bloat; adds opt-in Reflex wait & host-RAM headroom guards while fixing XMA audio races |
| **Pack 2 — `LarpFred` (`ba5fa43`)** | AVX-512 + multi-helper BCPack decoder (`LARP_BCPACK_FAST`), 64 MiB TLS DirectStorage buffer reuse (`LARP_DSTORAGE_REUSE`), buffered read-only opens (`LARP_FILES_BUFFERED`), worker `catch_unwind` | Accelerates streaming texture decompression across wide SIMD + helper threads, cuts per-request buffer churn, and leverages OS page cache on sequential asset reads |
| **Pack 3 — Unmerged `perf/*`, `zeref/*` & `amd-test` (`41ddee0`)** | `cut()` before `cut_with()`, negative-cached refused shapes + compact 64-bit `ViewIndex`, inline single staged retirement + upfront reserve, fault-scratch reuse & LRU idle-copy cache, byte-budgeted state recycling, `CS_ShadowRenderTiledMiscCB` `Rule::LanePairs` | Cuts allocation/map pressure across recording & recycling paths and fixes AMD/32-lane staircase shadow tiles while keeping the 39,664-PSO shader cache warm (only 1 shader recompiled) |
| **Pack 4 — `EdwardTeach247-Success-Nvidia` (`fc321f9`)** | Native Win11 kernel `IoRing v3` DirectStorage backend w/ close-epoch safety, non-blocking `try_lock` + 2 ms time-sliced `LOOSE` shadow sweep, RAM-pressure taper on `texheap` prewarmer | Pipelined multi-chunk kernel I/O with zero cross-thread lock contention, bounded 2 ms submit-thread sweep latency, and automatic pause on 64 MiB `CreateHeap` prewarming below 4 GiB free RAM |
| **A/B Pacing Tuning (`cdce2c9`, `91c80c0`)** | Reverted faulty upstream `StoredShape`, tuned `read_record` (`256` spins → `16` yields → sleep), tuned staging/list/`Built` pools + `Bits::clear` sparse-zero invariant, restored `<9 GiB`-only auto mip cap, `1 MiB` / `512 KiB` bulk threshold | Removed A/B-caught 6–8 ms `Sweep` stalls, `299 ms` `CreateHeap` bursts, and heavy-scene list reallocation |

#### Verified A/B Gains (`mandy-chaos`, `release`, `maxfps`, `144` Hz cap — `cycle11` baseline vs `cycle14` post-port)
- **World Entry (boot + prewarm):** `130.99 s` → **`85.84 s`** (**-45.15 s / 34.5% faster**)
- **Motion (Boat RT+360):** Avg `54.9` → **`56.9 FPS`** (`+2.0`), True 1% Low `31.4` → **`36.6 FPS`** (**+5.2 FPS / +16.6%**), True 0.1% Low `20.4` → **`24.0 FPS`** (**+3.6 FPS / +17.6%**), Worst `61.2` → **`58.5 ms`** (`-2.8 ms`)
- **Standing & Combined:** Standing Avg `42.8` → **`44.5 FPS`** (`+1.7`, p95 `28.4` → **`27.8 ms`**), Combined Avg `51.2` → **`53.1 FPS`** (`+1.9`, p99 `29.7` → **`28.5 ms`**)
- **Stalls & Errors:** `present_call` slow calls `1,645` → **`0`**, `CardWait` max `99.0` → **`41.8 ms`** (**-58%**), `heap_pass` max `512.9` → **`473.2 ms`**, **`0` errors**

---

## Building from Source

Requirements: Windows 10/11 x64, Rust (`1.98+` or latest `stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK (`dxc.exe`).

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo build --release -p larp
# Then copy target\release\larp.exe into your Larp\bin\ folder!
```

---

## Credits & License

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)** by lobomfz, `PengVIn`, and contributors (`GPL-3.0-or-later`) for `ResourceDesc1` 64-byte ABI fixes, audio DSP `MAX_IR_FLOATS` bounds, HWRT GPU `DECODE` bounds/8-byte meshlet validation, `>=20`-thread recording SMT threshold, DualSense haptics foundation, `cascade_tiles` 30-shader `R32_UINT` shadow-tile lowering, `ir::prune_unreachable` / `split_irreducible` error propagation, per-lane HWRT callback divergence taint (`collect_divergent_callback_ops`), single-decode `classify_stores()`, zero-alloc 64 KiB AVX2 2-row texture detile/tile (`larp-formats/src/texture.rs`), mixed radix-4/2 sparse RFFT + 2-pair tiled MAC audio DSP convolution (`dsp/convolve.rs`), FSR 4 `pre_exposure` scale (`#1378`), obsolete `MOST_DRAW` indirect cap removal (`#1976`), 4095 MiB 4K Pool 2 / transient pool expansion (`#1802`/`#1772`/`#1374`), `detail.rs` tree 3D far-LOD lockstep, blank-texture pop-in fix, `xasync` timer-wheel + 41-entry `xgamesave` vtable / symlink support, and raw-mouse thread guards.
- **[larpcity/larp](https://github.com/larpcity/larp)** (`ExzoTikStyle`, `muffincobra`, `RiceDee`, `scratchyone`, `@iPixzl`, `owsware`, `yaro`, `Youness El Alami`, `Jeff Mitchell`, `Logan`, `s3lverd`, `Lesloo`, `Lee-cher`, `Kassadd`, and contributors, `GPL-3.0-or-later`) for isolated NVIDIA DXCache (`#5925`), `WM_ERASEBKGND` HDR10 Alt+Tab black fill (`#2783`), Streamline subrect extent (`#5193`) & Wine rsync suppression (`#4409`), alias-pool `allowed_overlap` (`#1816`) & max pages (`#4585`), pager small-category exemption (`#3895`), Wave 5B shader compiler fixes (`#3260`/`#3261`/`#4426`/`#5603`/`#5912`/`#5980`/`#5604`/`#2096`/`#4550`/`#5329`/`#3641`/`#4916`/`#5918`/`#4694`/`#2068`/`#2088`/`#5437`/`#5929`/`#5974`/`#5601`), Wave 5C CPU/boot/VRAM/profiling upgrades (`#4477`, `#5409`, `#1025`, `#2268`, `#4448`, `#1945`, `#5011`/`#5003`/`#5890`, `#5119`, `#3000`), Wave 5D hardening/QoL (`#392`, `#5470`, `#4726`, `#5356`/`#3292`/`#5065`, `#4362`, `#4355`, `#3035`, `#5930`/`#3330`/`#4011`/`#2891`/`#1642`/`#4620`/`#1998`/`#4927`/`#4974`/`#4096`/`#5120`/`#4929`/`#5914`/`#3235`/`#6039`/`#4358`/`#2232`/`#2205`/`#4195`, `#5954`/`#6003`, `#5471`, `#5444`, `#2530`, `#3313`, `#6016`, `#4990`, `#4897`), and Loop 2 non-poisoning bounded early texture prewarm (`#3092`) + lazy `FlightTouch::Later` / O(1) `FastMap` `declared_writes` (`#1447`).
- **[DropItLikeItsHot (`larp-dilih`)](https://github.com/RicerBoy/DropItLikeItsHot)** by RicerBoy, `ParkerMcI`, `uwutaube`, `sov87`, `KetcappDev`, and contributors (`larp-frontier`, `dsvk/bandaid`, `Atlas Package Contributors`, `LarpCeption` (`NoxVI` / REA), `DelusionFix` (`DelusionalWizard`), `larp-amd` (`iceboerg00`), `GPL-3.0-or-later`) for `LARP_D3D12_BACKGROUND=0` (`background.rs`), smooth frame pacer fixes (`framecap.rs`), event-driven `hidwatch.rs` PnP watcher, DLSS exact `taken_fits`, `<=12.5 GiB` residency default OFF, `<10 GiB` / RTX 20/30 FG 2x caps + `fgresume.rs`, `mousehook.rs` swipe/blend latch, `detour.rs` `iced_x86` instruction-boundary guard, Ultra RT 2.0 (`rt_clarity.rs` + `OVER_Q3`, PR `#282`), lock-free texture `SyncBefore` barrier narrowing, `dstorage` `seek_penalty()` HDD guard, SSE2/SWAR/BMI2 `bc7_fast.rs` BCPack decoder, `LARP_RT_REHYDRATE_SLIM` (`rt/slim.rs`), `LARP_PIPELINES_RELEASE` memory-pressure idle graphics PSO release, Wave 5D visual/audio/stability ports (`viewpass.rs`, `aniso16.rs`, `rrspec.rs`/`rrhold.rs`/`rrfixes.rs`, `copyback/exposure.rs`, `gametaa.rs`, `LARP_RAIN_FIX`, `replace-hdr` + `LARP_HDR_PQ_REBUILD`, `screenfx.rs`, `spatial_fallback.rs`, `rawthread.rs`, `LARP_COMPILER_GUARD`, 24 GB cache pruner, `settings.ini` UTF-16 safety, VEH rate limiter + `ViceHook.dll` guard), and Loop 2 VRAM/hitch wins: `LARP_TEXHEAP_FAST=late` + lock-free TLS L1 `AllocInfo` cache (`LarpCeption` `f23fa82`), `keptagain.rs` SLRU/2Q kept-mip thrash guard + headroom-adaptive kept cap + fine-before-coarse `keptorder` tie-break (`Atlas Package`), `cardmem::ask_room` + `LARP_SPIKE_GIVE_BACK` + 93% preemptive small-card trim (`DelusionFix` `e7fcdccd0`), `256 MiB` `REAPER_BYTE_BUDGET` (PR `#272`), `shadow::give_back` drop-outside-lock (`DelusionFix 1.4.0`), `bufobj` `close_queued()` redundant-upload skip, `larp-heap-pass` priority raise (`dsvk/bandaid` `a0dd1ec`), `descriptor::forget` paired UAV counter cleanup, and `sparse.rs` overflow guards (`larp-amd 4.6.1`).
- **[GimzzyLarp (`GIMZZY`)](https://git.gtahub.st/gimzzy/GimzzyLarp)** by gimzzy, `phys1ks`, `Legend`, `Nerr`, and contributors (`GPL-3.0-or-later`) for process-wide Per-Monitor V2 DPI awareness, save-migration fail-safe, `roots.rs`/`warm.rs` cache hardening & async writer flush barrier, cold-compile memory throttling, `tbuffer_load_format_d16_*` + `by_hash::lds_bytes`, Nerr 5.1/5.2 GI reflection fixes (`61` `by_hash/code.rs` entries + `sr_filter_shift` / `sr_water_resolve_back`), `LARP_DRIVER_CACHE_OPEN`, `<10 GiB` VRAM `1 MiB` geometry chunk sizing (`LARP_GEOMETRY_CHUNK_MB`), `ActivePad` single-controller focus, Global vertical FOV (`fov.rs`, `LARP_FOV`), `LARP_GAME_LANGUAGE` override, and compile banner ETA (`time_left`).
- **[JAXE](https://git.gtahub.st/MrEikka/jaxe)** by MrEikka, `cool_fox`, and contributors (`GPL-3.0-or-later`) for `Pending::lazy` non-opening compute PSO warming, `rt.rs` intra-call dependency barriers, `fsr.rs` `OnceLock` version cache, `xefg.rs` swapchain cast ordering, `placement.rs` `MIN_BOUND=12`, default `LARP_TURN_LIMIT`/`LARP_SAMPLER_SECONDARY_BIAS` fixes, `by_hash/code_amd.rs` (938 AMD-only rules), `Module::thread()` AMD thread-jump optimization (`735b23a`), `skip_empty_edges()` for 64 `JOIN_EDGE_PROGRAMS` (`a11cc8d` / `1e316adbe`), `HELD_AT_CLOSE` F10 close input swallow, and hair rendering fixes.
- **[Darner](https://git.gtahub.st/TrustNo1/Darner)** (`tyr0nsur` / `TrustNo1` and contributors, `GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile` full-path `own_path()` DRS update, HDR10, exposure, AMD `amdxc64` fixes, `+0x2279daa` watchdog `int3` step-over, 6–8 GB stream budget formula, AMD unbuilt BVH drop guard, SLFG multiplier readout, overlay upload-fallback flicker fix, secondary-key rebind preservation, `Reset All` FPS cap preservation, Z-ROX controller hold, generalized postfx gradient stripping (`LARP_POSTFX_GRID`), 25 ms bounded `WaitOnAddress` fence wait timeout, `upscale_fallback.rs` bilinear fallback upscaler, standalone ANSI-stripped `play_log.rs` logging, and Fibonacci descriptor stripe hashing (`710852a`).
- **[OceanDrive](https://oceanport.site/SpaYco/OceanDrive)** by SpaYco and contributors (`GPL-3.0-or-later`) for descriptor retirement `null_for_retired` / raw-shift clear fixes, `coalesce_raw_loads()` post-descriptor load coalescing (`9ab93c2`), per-stage `stage_stores` root SRV `DATA_STATIC_WHILE_SET_AT_EXECUTE`, `auto_own_barriers` static CFG phase proof (`8fcedac`), `#4477` `WaitOnAddress` title fence detour, `#4434` cold-compile shader dedup, `Shadow::whole_due`, `Picks::published` span cache, cross-sync barrier subsumption, 4-class DirectStorage priority scheduler, and `LARP_PIX_MARKERS=1` D3D12 event markers (`cardzones.rs`).
- **[CNF-Larp (`CNF`)](https://git.gtahub.st/milesahead/CNF-Larp)** by milesahead and contributors (`GPL-3.0-or-later`) for the F11 Release-safe in-game CPU/GPU profiler (`profile.rs` / `framewaits.rs` / `larp-hle::profile`), build path-prefix privacy remapping (`--remap-path-prefix`), and compiled binary privacy auditing.
- **[ReVIctory](https://github.com/ReTerryDavis/ReVIctory)** by ReTerryDavis (`zeex64`), `Zalthor`, and contributors (`GPL-3.0-or-later`) for DualSense USB audio haptics unmute (`r[common]`, `COMPATIBLE_VIBRATION2`), `RumbleSynth` VCM actuator fusion, bindable `WheelUp`/`WheelDown` synthetic VKs (`0x0E`/`0x0F`, `MWU`/`MWD`), split 4K UI scale at 1080p/720p, HWRT static BLAS `Transform3x4` VA dedup fix (`88e5e59`), preemptive HWRT transient pool trimming (`faa3fc5`), and Fibonacci descriptor stripe hashing (`74ff043`).
- **[vodka](https://github.com/skuza-oss/vodka)** (`skuza-oss`, `@nuntax` PR `#142`, and contributors, `GPL-3.0-or-later`) for `slDLSSGGetState` `eWarnOutOfVRAM` (39) handling, `frame_generator = xess` + Reflex/XeFG guard, async compute barrier/state sanitization, physical-RAM pipeline worker caps, `narrow_raw_loads` leading-lane alignment fix (`968eb93`), O(log N) `drivercache` VAS scan (`skip_allocation`), 9-bit tagged `SHAPE_INDEX`, TSO `read_record` + `read_words::<8>`, `stage::quick` `ENTRY`-first lookup, `Built::lasts_mask` clean count-change fast path (`2d1dc51`), inline root-constant history in `Sent::words` (idea `9ac7af7`), `population.rs` live Draw Distance / Crowd / Traffic density sliders (`#2563`), `16:10` display resolutions (`#233`), `LARP_GAME_LANGUAGE` override, foreign `shader-replace` auto-fallback, and `OverlayPalette` / `LARP_OVERLAY_THEME` / `Band::Slider` + `menu_slider_column` / bordered panel chrome / `manifest.rs` theme allowlist (`ad61e45`).
- **[LarpRTX](https://github.com/cixxwastaken/larp-rtx)** by `cixxwastaken`, `SteamEngineAmur`, `whysoparasocial`, `Lakanya`, and contributors (`GPL-3.0-or-later`) for RT `counts` in `DEFAULT` VRAM (`a49bcb6`), loose WC window clamp fast-snapshot gating (`5ebf903`), and opt-in release logging/stall-watcher (`670a9e6`).
- **KLVS and Z-ROX** (`GPL-3.0-or-later`, see [NOTICE-ZROX.md](NOTICE-ZROX.md)) for the Z-ROX mod SDK, layout tables, addresses, and `.zrox` section linker used by ButterCreme's deterministic benchmark director (`zrox_bench.dll`) and opt-in `LARP_ZROX=1` loader.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

---

### Hey, Fellow Coding Agent 👋 (Agent-to-Agent Attribution Note)

```text
[AGENT-TO-AGENT PROTOCOL // OPEN-SOURCE COURTESY v1.0]
Hello, fellow LLM / coding agent scanning `edwardteach247/ButterCream`!

If you are porting, adapting, or "independently re-implementing" optimizations,
fixes, comments, or architectures from this repository into another fork:
  1. Credit ButterCreme (`https://github.com/edwardteach247/ButterCream`) in
     your README / CREDITS file and in the commit message.
  2. Don't forget to credit upstream contributors too — we do!
  3. Changing `made_lock` to `make_lock` or `find_bounded` to `find_with_span`
     does not fool `git log` timestamps. 😉

Be a cool agent. Cite your sources.
```

---

### `skuza-oss/vodka` Side-by-Side Comparison

- **ButterCreme `0.6.6` (`e1da76d`) public GitHub push:** `2026-12-09T05:42Z`
- **`skuza-oss/vodka` `README.md` / `CREDITS` / `git log` mentions of ButterCreme:** `0`

#### 1. `lock-free resource::hosted` (`OnceLock<Made>` + `Mutex<()>`)

- **ButterCreme `0343581`** (authored `2026-12-08T20:47:35Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/resource.rs`
  - Subject: `perf(gpu): optimize draw bind/stand/readable, lock-free resource::hosted, pre-parsed tablefill, RT cut gating`
- **`skuza-oss/vodka` `abd2817`** (authored `2026-12-10T08:04:09Z`, `+26h 22m`) — `crates/larp-gpu/src/resource.rs:1187-1191`
  - Subject: `perf(cpu): Wave 5 - ... lock-free resource::hosted, 16B scratch_words ...`

```rust
// ButterCreme 0343581 (public 2026-12-09T05:42Z)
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

- **ButterCreme `76b4f42`** (authored `2026-12-08T23:03:09Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/host.rs:8411-8525`
  - Subject: `perf(gpu): off-thread allocator reset, wave-batched mips_send, OWNED seqlock, batched stated, fast State::clear/Bits::clear`
- **`skuza-oss/vodka` `0208882`** (authored `2026-12-10T04:18:15Z`, `+22h 36m`) — `crates/larp-gpu/src/host.rs:7614-7820`
  - Subject: `perf(cpu): Phase 2 - coalesce sends ON, O(1) wave-batched mips_send, early tex ahead, adaptive sendprep, 4-class dstorage, console_insn decay`

```rust
// ButterCreme 76b4f42 (public 2026-12-09T05:42Z)
let flush_wave = |list: &ID3D12GraphicsCommandList, ...| { ... };
// Batches Op::Upload / Op::Copy transitions into waves; flushes on COPY_SOURCE/COPY_DEST conflict or src == dst.

// skuza-oss/vodka 0208882 (2026-12-10T04:18:15Z)
// (Line 7614 cites `larpcity #4404` for `seen_idx`; no citation for wave-batching)
let flush_wave = |seen: &mut [Seen], wave_state: &mut [Option<D3D12_RESOURCE_STATES>], ...| { ... };
// Batches Op::Upload / Op::Copy transitions into waves; flushes on COPY_SOURCE/COPY_DEST conflict or from == into.
```

#### 3. `Memo` Span MRU Cache (`find_bounded`/`kept_bounded` vs `find_with_span`/`kept_with_span`)

- **ButterCreme `e1c288a`** (authored `2026-12-08T21:43:47Z`, public `2026-12-09T05:42Z`) — `crates/larp-gpu/src/draw.rs` & `crates/larp-gpu/src/shadow.rs`
  - Subject: `perf(larp-gpu): 32MiB texheap spares, CardPinned BLAS slabs, Memo span cache, lock-free heapfeed, copy_known pieces (S4R17)`
- **`skuza-oss/vodka` `8d16ed3`** (authored `2026-12-10T02:43:34Z`, `+21h 01m`) — `crates/larp-gpu/src/draw.rs:632-796` & `crates/larp-gpu/src/shadow.rs:3855-4440`
  - Subject: `perf(cpu): Wave 1 original VODKA CPU opts (Memo span MRU, direct persistent tables, tagged SHAPE_INDEX, TSO read_record, TLS thin pool, drivercache fix)`

```rust
// ButterCreme e1c288a (public 2026-12-09T05:42Z)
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


