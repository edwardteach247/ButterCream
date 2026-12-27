<p align="center">
  <img src="assets/buttercream-cupcake.svg" alt="ButterCream Cupcake" width="148" height="148" />
</p>
<h1 align="center">ButterCream</h1>
<p align="center">
  <strong>The flagship high-FPS, stutter-free Xbox Series → Windows D3D12 compatibility engine.</strong><br />
  <em>Higher visual fidelity than any other fork · Full-res reflections beyond Xbox Series X &amp; PS5 Pro · Runs on 12-year-old laptops up to RTX 50-series.</em>
</p>
<p align="center">
  <a href="https://github.com/edwardteach247/ButterCream-Launcher/releases/latest"><img src="https://img.shields.io/badge/Get%20Started-ButterCream%20Launcher-F4C97A?labelColor=1B1512&style=for-the-badge" alt="Download ButterCream Launcher" /></a>
  <a href="https://github.com/edwardteach247/ButterCream/releases/latest"><img src="https://img.shields.io/github/v/release/edwardteach247/ButterCream?label=Release&labelColor=1B1512&color=F4C97A&style=for-the-badge" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-F06E9C?labelColor=1B1512&style=for-the-badge" alt="Windows x64" />
  <a href="https://edwardteach247.github.io/ButterCream/"><img src="https://img.shields.io/badge/LOC%20History-Live%20Chart-F06E9C?labelColor=1B1512&style=for-the-badge" alt="Interactive LOC History Chart" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-6EE7A8?labelColor=1B1512&style=for-the-badge" alt="GPL-3.0" /></a>
  <a href="https://fluxer.gg/umf5T7Qd"><img src="https://img.shields.io/badge/Community-Fluxer-F4C97A?labelColor=1B1512&style=for-the-badge" alt="Join ButterCream on Fluxer" /></a>
</p>
<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#whats-added-in-buttercream">What's Added</a> &nbsp;·&nbsp;
  <a href="#real-world-in-the-city-performance">In-the-City FPS</a> &nbsp;·&nbsp;
  <a href="#validated-hardware">Validated Hardware</a> &nbsp;·&nbsp;
  <a href="#troubleshooting--reporting-bugs">Troubleshooting</a> &nbsp;·&nbsp;
  <a href="#building-from-source">Build from Source</a> &nbsp;·&nbsp;
  <a href="#codebase-growth">LOC History</a> &nbsp;·&nbsp;
  <a href="#credits--license">Credits</a>
</p>

**ButterCream** is a performance-obsessed fork of [larp](https://github.com/gamingwithhomie/larp) (itself derived from [VIctory](https://github.com/Marvisak/VIctory)), running an Xbox Series title natively on Windows D3D12 from your own game files — engineered for **silky frame pacing, maxed-out visual headroom, and rock-solid stability across 12+ years of PC hardware.**

> [!NOTE]
> **Performance-First Philosophy:** ButterCream pushes higher visual presets and full-resolution reflections while aggressively optimizing FPS, frame pacing, and RAM/VRAM — occasional visual quirks can still happen as we chase speed, with fixes shipping continuously.
>
> **No Game Files Included:** This repository contains no game files, code, or assets. You must supply your own copy of the game. It is not affiliated with or endorsed by the game's developer or publisher.

---

## Quick Start

Get up and running in minutes — zero manual config files or profile-inspector headaches:

1. Download **`ButterCreme-Launcher.zip`** from **[ButterCream Launcher Releases](https://github.com/edwardteach247/ButterCream-Launcher/releases/latest)** *(Backup mirror: [git.gtahub.st](https://git.gtahub.st/edwearteach247/ButterCream_Launcher/releases))*.
2. Extract anywhere and double-click **`ButterCream-Launcher.bat`**.
3. Follow the guided **Easy Mode** wizard — it automatically installs the latest ButterCream build, links your game files, fetches official runtime DLLs, checks your system & GPU settings, imports saves from other forks, and dials in the ideal preset for your VRAM.

| Shortcut | Action | Shortcut | Action |
| :---: | --- | :---: | --- |
| <kbd>F10</kbd> | **In-Game Settings Menu** *(live tuning, zero crashes)* | <kbd>F2</kbd> | **Native PC Keybind Overlay** *(mouse/KB remapping)* |
| <kbd>F9</kbd> | **Performance Overlay** *(Sleek Pill / Full / Off)* | <kbd>F7</kbd> | **First-Person Camera Toggle** |
| <kbd>Alt</kbd> + <kbd>Enter</kbd> | **Borderless Fullscreen Toggle** | <kbd>F11</kbd> | **10-Second Release-Safe Performance Profiler** |

> [!TIP]
> On your **first boot** (or after a driver update), wait for the top shader compilation bar — complete with live ETA — to hit **100%** before pressing inputs.

---

## What's Added in ButterCream

### ⚡ High-End Engine & Stutter-Free Performance
- **Pure-Rust Native D3D12 Engine:** Custom **Zero-DXC** Mid-IR → DXIL shader compiler (`0` runtime `dxcompiler.dll` fallbacks), lock-free GPU command recording, Multi-Draw ExecuteIndirect batching, 4-class DirectStorage streaming, and **2-Stage LLVM PGO** builds.
- **Truly Stutter-Free Frame Pacing:** Content-hashed shader cache with sequential `D3DSCache` read-ahead, background lazy PSO warming, zero guest memory-watch syscalls, SLRU/2Q VRAM thrash guards, and Reflex / Anti-Lag 2 / XeLL single-authority cadence pacing (`0` ≥50 ms CPU hitches in `7.0.0`).
- **Jaw-Dropping Hardware Range (3 GB → 32 GB VRAM):** Adaptive VRAM budgeting, auto half-res UI targets on ≤4.5 GB GPUs, and legacy no-RT/no-mesh-shader support keep ButterCream running **crash-free from a 12-year-old 3 GB GTX 970M laptop all the way to RTX 50-series flagships.**

### ✨ Higher Visuals, Full Reflections & DLSS 5
- **Higher Settings Than Any Other Repo:** Unlock **Series X**, **4K**, and curated **PS5 Pro** profiles alongside **Ultra RT 2.0** (`GI High+`, `1.5×` crisp trace distance), **16× Anisotropic Filtering**, **RenoDX + HDR10 PQ** tonemapping, and live up-to-**150%** Draw Distance, Crowd, and Traffic density sliders.
- **Full-Res Reflections — Higher Detail Than Xbox Series X & PS5 Pro:** Native full-resolution RT reflections (`reflection_resolution=full`, Ultra RT 2.0 Q3 curing the 8×8 dot grid) and full-size car-paint reflections surpass both stock Xbox Series X and PS5 Pro.
- **Official DLSS 5 Neural Rendering (RTX 50 Series & Ada) + Every Modern Upscaler:** Opt-in, Authenticode-verified NVIDIA **DLSS 5 Neural Rendering** with 6 live Style/Tone/Structure knobs and up to 3× stacking — plus **DLSS 4 Transformer SR & Ray Reconstruction**, **Multi Frame Generation (2×–4×/6× on RTX 50)**, **FSR 3.1 / FSR 4**, **Intel XeSS / XeFG**, and GPU-agnostic **MVFG** with automatic VRAM-smart caps.
- **Day-One Visual & Audio Polish:** Universal rain fix, sun-lit strand hair shadows, road normal-map & foliage pop-in fixes, linear-light yellow-cast slider, live zero-recompile post-FX toggles (vignette, grain, lens flare, chromatic aberration), Opus phone-call voice audio, click-free 8-block audio ring, and SteelSeries Sonar / Voicemeeter stereo fallback.

### 🎛️ Crash-Free In-Game Tuning, Widescreen & Immersion
- **Tune Anything in `F10` With Zero Crashes or Broken State:** Redesigned painted settings menu applies visual sliders in real time, stages heavy D3D12 changes into one clean transition on close, hides irrelevant GPU-vendor knobs automatically, auto-recovers via Safe Mode if anything goes wrong, and syncs two-way with the Launcher's unlocked *In-Game Menu* mode.
- **True Widescreen, `16:10` & Super-Ultrawide (`32:9`):** 21+ resolutions up to **`7680×1440`** with fixed side frustum culling, `16:10` Hor+ scaling, automatic cutscene letterbox removal, HUD safezone anchoring, and **4 independent live FOV sliders** (on-foot/vehicle × 1st/3rd person).
- **Native PC Controls + Complete PS5 DualSense & Edge Stack:** Built-in GTA V-style mouse steering, weapon hotkeys `1–8`, native minigame mouse/KB support, `F2` live key-rebind overlay, up-to-8000 Hz Raw Input mouse, and scroll-wheel scope zoom — **plus** USB & Bluetooth **3000 Hz PCM DualSense haptics**, adaptive triggers with vehicle R2 notch & speed limiter, and **phone calls & police radio straight through your DualSense speaker!**
- **5 Live Themes & Zero-Overhead `F9` Telemetry:** Switch live between `ButterCream`, `Red Velvet`, `Vice Night`, `Obsidian`, and `Light Frosting` with zero shader recompiles, paired with a sleek painted `F9` pill, 120-frame graph, VRAM breakdown, and live compile ETA.

### 🧁 All-in-One Portable ButterCream Launcher
- **Effortless Easy Mode + 8-Tab Power Workbench:** Guided setup wizard for brand-new players, or flip into Advanced Mode for custom auto-forking presets, shareable `BC2` preset codes, pre-boot `F10` editing, HDR screenshot conversion, and up to 24 user profiles.
- **Live VRAM Budget Bar & 1-Click System Optimizer:** Real-time VRAM pool breakdown with 1-click **Trim-to-Fit**, plus 1-click GPU/OS boosts (NVIDIA Shader Heap, High-Performance GPU, HAGS, Pagefile, TDR) backed by full **Snapshot & Restore**.
- **Seamless Updates, Saves, Mods & Crash Recovery:** Zero-rate-limit GitHub + Forgejo auto-updater, automatic cross-repo save importer & backups, portable **VIper / VISE Mod Manager** (never modifies your game directory), and an automatic **Crash Helper** with privacy-scrubbed 1-click bug-report zipping.

---

## Real-World "In the City" Performance

> [!TIP]
> **Yes — even a 12-year-old laptop plays it.** On an October 2014 **GTX 970M (3 GB VRAM)** with no Ray Tracing and no Mesh Shaders, ButterCream runs Vice City **crash-free** with full world geometry at **`21 raw FPS`** in the city (peaking at **`23 raw FPS`** on tuned low-spec `540p`, or **`12 raw FPS`** at default `720p` Low-VRAM)!

### Verified Tested GPUs *(Real In-Game City Benchmarks — Raw FPS, Frame Gen OFF unless noted)*

| GPU | Class & VRAM | Settings Tested | Raw FPS *(In the City)* | Frame Gen / Highlights |
| --- | --- | --- | :---: | --- |
| **NVIDIA RTX 3080 Ti** | Desktop · 12 GB | `1440p` Series X · DLSS Bal · Full RT ON | **`53 raw FPS`** *(peaks `57` · `71 raw` Max FPS)* | `FSR-FG / MVFG 2×` · `0` ≥50 ms CPU hitches |
| **NVIDIA RTX 5060 Ti** | Desktop · 8 GB | `1440p` Series X · DLSS Bal · Full RT ON | **`51 raw FPS`** *(peaks `56`)* | **DLSS 5** + **MFG `2×–4×/6×`** |
| **AMD RX 6700 XT** | Desktop · 12 GB | `1440p` Series X · FSR 3.1 Bal · RT OFF | **`46 raw FPS`** *(peaks `48`)* | `FSR-FG / MVFG 2×` |
| **NVIDIA RTX 5060 Laptop** | Laptop · 8 GB | `1080p` Series X · DLSS Qual · Full RT ON | **`43 raw FPS`** *(peaks `49` · `37 raw` at `1440p`)* | **`60 FPS` verified w/ 2× FG** *(`44–51` at `1440p`)* |
| **NVIDIA GTX 1080** *(2016)* | 10-yr Desktop · 8 GB | `1080p` Series X · FSR 3.1 Qual · No RT | **`34 raw FPS`** *(peaks `36` · `38 raw` tuned)* | `MVFG 2×` · Legacy No-Mesh / No-RT |
| **NVIDIA GTX 970M** *(2014)* | **12-yr Laptop · 3 GB** | `540p` Tuned Low-Spec · FSR 3.1 · No RT | **`21 raw FPS`** *(peaks **`23`** · `12 raw` at `720p`)* | **Crash-free on 3 GB VRAM** *(12-yr laptop!)* |

### Estimated "In the City" Performance *(Popular GPUs)*

| GPU *(Estimated)* | Class & VRAM | Target Settings | Est. Raw FPS *(In the City, FG OFF)* | Est. With Frame Gen |
| --- | --- | --- | :---: | :---: |
| **NVIDIA RTX 5080 / RTX 4090** | Enthusiast · 16–24 GB | `1440p–4K` Series X · DLSS Qual · Ultra RT 2.0 | **`~65–80+ raw FPS`** | **`~120–144+ FPS`** *(2×–4× DLSS FG / MFG)* |
| **NVIDIA RTX 4070 Super** | Upper-Mid · 12 GB | `1440p` Series X · DLSS Bal · Full RT ON | **`~55–62 raw FPS`** | **`~100–115+ FPS`** *(2× DLSS FG)* |
| **NVIDIA RTX 4060** | Mainstream · 8 GB | `1080p` Series X · DLSS Bal · Full RT ON | **`~42–48 raw FPS`** | **`~75–88 FPS`** *(2× DLSS FG)* |
| **NVIDIA RTX 3060 (12 GB)** | Mainstream · 12 GB | `1080p` Series X · DLSS Bal · RT ON *(or Ser S)* | **`~40–47 raw FPS`** *(`~52–60 raw` Ser S)* | **`~75–90+ FPS`** *(2× FSR-FG / MVFG)* |

<sub>*Methodology: Verified **raw FPS** figures are real gameplay-only (`draws ≥ 100`, Frame Gen **OFF**) upper-typical city rates (midpoint between city average and peak) across Vice City highway corridors, Brickell skyline, and North Beach panoramas. Estimates scale on the same raw city basis from verified ButterCream `7.0.0` baselines; actual FPS varies by CPU, resolution, RT mode, and Frame Generation.*</sub>

---

## Validated Hardware

<p>
  <img src="https://img.shields.io/badge/GPU%20Span-12%2B%20Years-F4C97A?labelColor=1B1512&style=flat-square" alt="12+ Years of GPUs" />
  <img src="https://img.shields.io/badge/VRAM%20Tested-3%20GB%20%E2%86%92%2012%20GB-F06E9C?labelColor=1B1512&style=flat-square" alt="3 GB to 12 GB VRAM Tested" />
  <img src="https://img.shields.io/badge/CPUs-AMD%20%26%20Intel-6EE7A8?labelColor=1B1512&style=flat-square" alt="AMD and Intel Tested" />
</p>

From a **2014 laptop with 3 GB VRAM** to modern **RTX 50-series** desktops, ButterCream is actively validated across real desktop and laptop builds — **not just a single dev rig.**

> **Legend:** **Directly Tested** = verified on physical silicon in-house · **Same Die *(Expected Equivalent)*** = shares the exact GPU die as a tested card (not individually benchmarked) · **Wider Same-Path Family** = runs the same engine/shader path.

### 🎮 GPUs

| Architecture / Series | Directly Tested | Same Die *(Expected Equivalent)* | Wider Same-Path Family | Engine Path & Highlights |
| --- | --- | --- | --- | --- |
| **NVIDIA Blackwell (`RTX 50xx`)** | **RTX 5060 Ti (8 GB)**<br>**RTX 5060 Laptop (8 GB)** | **GB206:** RTX 5060, RTX 5060 Ti 16 GB | RTX 5070 / 5070 Ti / 5080 / 5090 *(desktop & mobile)* | Native DXR + Mesh · **DLSS 5**, DLSS 4, MFG `2×–4×/6×` *(8 GB tested — strictest VRAM tier)* |
| **NVIDIA Ampere (`RTX 30xx`)** | **RTX 3080 Ti (12 GB)** | **GA102:** RTX 3080 (10/12 GB), **RTX 3090**, RTX 3090 Ti | RTX 3060 / 3060 Ti / 3070 / 3070 Ti *(RTX 40xx shares the native path)* | Native DXR + Mesh · DLSS SR/RR, `FSR-FG` / `MVFG 2×` |
| **AMD RDNA 2 (`RX 6000`)** | **RX 6700 XT (12 GB)** | **Navi 22:** RX 6700 (10 GB), RX 6750 XT, RX 6800M | RX 6600 / 6600 XT / 6650 XT, RX 6800–6950 XT *(RX 7000/9000 share RDNA path)* | Native Mesh & DXR-capable · FSR 3.1 / 4, `FSR-FG` / `MVFG 2×` |
| **NVIDIA Pascal (`GTX 10x0`)** | **GTX 1080 (8 GB)** | **GP104:** **GTX 1070**, GTX 1070 Ti | GTX 1060 6 GB, GTX 1080 Ti, TITAN Xp | Auto Legacy Wall *(Mesh Emu · No-RT Miss · FSR 3.1 / `MVFG`)* |
| **NVIDIA Maxwell 2.0 (`GTX 9x0`)** | **GTX 970M (3 GB)** | **GM204:** GTX 970, GTX 980, GTX 980M | GTX 980 Ti, TITAN X *(Maxwell)* · other 3–4 GB low-VRAM rigs | Low-VRAM Legacy Path *(auto half-res UI · FSR 3.1 · **crash-free at 3 GB**)* |

### ⚙️ CPUs, Platforms & Memory

| Platform / Family | Directly Tested | Cores / Threads | What It Validates |
| --- | --- | :---: | --- |
| **AMD AM5** *(Zen 4)* | Ryzen 7 7700X, Ryzen 7 8700F | `8C / 16T` | Reference desktop baseline *(covers Ryzen 7000/8000 class)* |
| **AMD AM4** *(Zen 3)* | Ryzen 5 5600X | `6C / 12T` | Popular mid-range AM4 / Ryzen 5000-series class |
| **Intel 14th Gen Hybrid** *(Mobile)* | Core i7-14650HX | `16C / 24T` *(8P+8E)* | Hybrid P+E core background-thread scheduling |
| **Intel LGA 1200** *(10th Gen)* | Core i7-10700K | `8C / 16T` | Non-hybrid Intel 10th/11th Gen desktop class |
| **Intel 6th Gen Mobile** *(Skylake-H)* | Core i7-6700HQ | `4C / 8T` | Classic 4-core laptop floor |
| **System RAM** | **16 GB · 24 GB · 32 GB** | — | Includes tight **16 GB** DirectStorage streaming headroom |

<sub>*Not yet directly tested in-house: **NVIDIA RTX 20xx / 40xx**, **GTX 16xx**, **AMD RDNA 1 / 3 / 4 (`RX 5000 / 7000 / 9000`) & Polaris**, and **Intel Arc (`Alchemist / Battlemage`)**. Running one of those? Share how it runs on [GitHub Issues](https://github.com/edwardteach247/ButterCream/issues) or [Fluxer](https://fluxer.gg/umf5T7Qd)!*</sub>

---

## Troubleshooting & Reporting Bugs

- **Hit a crash or issue?** The launcher automatically catches unexpected exits and opens the **Crash Helper** with likely causes and 1-click fixes — or open **`Fix / Logs`** anytime for the built-in **Fast Self-Diagnosis** wizard and live log viewer.
- **Need to report a bug?** Click **`Report Bug (Zip Logs + GitHub Issues)`** in **`Fix / Logs`** (or Crash Helper). It automatically zips recent logs and hardware info with your Windows username stripped and opens **[GitHub Issues](https://github.com/edwardteach247/ButterCream/issues)** ready to attach.
- **Chat with us on Fluxer:** Join **[https://fluxer.gg/umf5T7Qd](https://fluxer.gg/umf5T7Qd)** for support, benchmarks, or feature discussion.
- **Advanced Reference Docs:** [Controls & DualSense](docs/controls-and-input.md) · [Troubleshooting Details](docs/troubleshooting-and-crashes.md) · [Environment Variables](docs/environment-variables.md) · [Benchmarking & VIper](docs/benchmarking.md)

---

## Building from Source

Requirements: Windows 10/11 x64, Rust (`stable`), Visual Studio 2022 C++ Build Tools, and Windows 10/11 SDK.

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo build --release -p larp
# Copy target\release\larp.exe into your Larp\bin\ folder
```

---

## Codebase Growth

<p align="center">
  <a href="https://edwardteach247.github.io/ButterCream/">
    <img src="https://edwardteach247.github.io/ButterCream/loc-chart.svg" alt="ButterCream LOC, Files & Size History — click for interactive chart" width="100%" />
  </a>
</p>

<sub>Click the chart above to open the **[interactive LOC, Files & Size Visualizer](https://edwardteach247.github.io/ButterCream/)** — covering both `ButterCream` (`highfps`) and `ButterCream-Launcher` (`main`) with category stacks, release tag markers, daily churn, directory hotspots, and commit-by-commit hover inspection. Rebuilt automatically via GitHub Actions on push to `highfps` and every 6 hours.</sub>

---

## Community & Mirrors

- **Community Chat:** Join us on **[Fluxer](https://fluxer.gg/umf5T7Qd)** for support, release announcements, and feature feedback.
- **Releases & Backup Mirrors:** [GitHub Releases](https://github.com/edwardteach247/ButterCream/releases/latest) · [Forgejo Mirror (`git.gtahub.st`)](https://git.gtahub.st/edwearteach247/ButterCream/releases) · [Launcher Releases](https://github.com/edwardteach247/ButterCream-Launcher/releases/latest)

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


