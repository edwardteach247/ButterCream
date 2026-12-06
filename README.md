# ButterCreme (a performance fork of larp)

**ButterCreme** is a performance-focused fork of [larp](https://github.com/gamingwithhomie/larp) (itself a modified version of [VIctory](https://github.com/Marvisak/VIctory)), a compatibility layer that runs an Xbox Series title natively on Windows from files the user supplies.

- **Repository:** https://github.com/edwardteach247/ButterCream
- **Focus:** Maximum FPS, tight 1% / 0.1% lows, minimal hitching, and reduced RAM/VRAM overhead.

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
| **[Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)** | Raw Input mouse capture, default PC the game keys, custom [`controls.example.ini`](docs/controls.example.ini), native DualSense USB/BT, `mods\` loader |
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

Built on `larp`, **ButterCreme** adds focused performance, pacing, memory, and diagnostic wins:

- **Zero-Hitch Pipeline Compilation & Residency** (`630875c`, `b848670`, `81354ed`, `61bbb7b`, `0713a18`)
  - Persists drawn graphics PSOs (`used-pipelines.txt`) and promotes shader-set siblings for warm boot residency, cutting 638 ms+ PSO hitches down to ~30 ms worst-frame times.
  - Bounded async unseen graphics PSO wait (`LARP_UNSEEN_GFX_WAIT_MS=4`) prevents multi-second freezes during warm gameplay and first runs, while `cullfirst` (`LARP_CULL_FIRST`) protects depth-pyramid/meshlet-cull chains from dropping or flickering.
- **GPU Upload, Barrier & Memory Stack Overhaul** (`9fff20e`, `81354ed`, `55b746a`, `a27ab05`, `7234f95`, `1de9d59`, `0713a18`)
  - Direct `GPU_UPLOAD` ReBAR fed heap (`LARP_FED_HEAP_DIRECT=1`), global barrier coalescing, batched upload pre-lists (`ExecuteCommandLists`), and WP-6.5 depth-twin & empty command-list elision.
  - Async D3D12MA heap prewarmer, `CreatePlacedResource2` sub-allocated title/shadow/spare textures, single-flight `CREATING` heap lock, 4-thread parallel texture detiling, and `mimalloc` release allocator (`439cc80`).
  - Persistent descriptor-table pruning (`IDLE_RESETS=16`) and NVIDIA `DXCache` working-set trimmer (`drivercache`) cut RAM growth and prevent paging stalls.
- **CPU Pacing, Streaming & Stability** (`5b9b97f`, `336fa1f`, `7f6d22f`, `0713a18`)
  - Thread-priority reshaping (`LARP_TITLE_PRIORITIES`), split-lane DirectStorage (`fast`/`bulk` workers) + zero-copy direct-hit bounded 8 GB ring cache (`LARP_DSTORAGE_HIT_DIRECT`), and two-lock XMA audio with 60 ms PCM lookahead + AVX2 SIMD audio.
  - `RangeAllocator` lock & `-1` index crash/spin-hang fix (Victory PR #466 / #395), `LICM`/`BARRIERS`/`SINK` pure-IR shader passes, `TV_GenerateTiles` water fix, and `v_interp_p2_f16` (`omod`/`clamp`/`opsel`) smoke/fire/car-window fix.
- **High-FPS Controls, Ray Tracing & Launchers** (`eee2b08`, `b6b01d4`, `9e3b488`, `51104d7`)
  - Live **Ray tracing** preset in F10 (`full` / `reduced` / `off`, `LARP_RAY_TRACING`) for major GPU headroom.
  - **`92 / 120 / 144 Hz`** F10 frame-rate caps with 120/144 Hz DXGI modes and `frame.rs` pacing override.
  - **F9 overlay** shows live `Output`, `Scale` (DLSS/FSR/DittoSR render resolution & %), and `CPU prep`.
  - Portable `Play-ButterCreme*.cmd` launchers (including `Play-ButterCreme-MaxFPS-Diag.cmd` for testers), `Fix-NvidiaShaderHeap.cmd`, async stderr logging, and automated `buttercreme-bench` (`8c0e5a1`).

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
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile`, HDR10, exposure, AMD `amdxc64` fixes, and Z-ROX controller hold.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

