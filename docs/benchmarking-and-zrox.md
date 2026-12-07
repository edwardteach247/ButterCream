# ButterCreme Built-In Benchmark & Optional Z-ROX Mod Menu Guide

This guide explains how to install, run, and submit standardized **ButterCreme** performance benchmarks, as well as how to optionally enable the **Z-ROX Mod Menu** for free-roam testing and scouting benchmark locations.

---

## 1. How the Three Modes Work

ButterCreme keeps normal gameplay, benchmarking, and modding **strictly separate** so you never lose FPS or taint benchmark data:

| Mode | Launcher | What Loads | Performance Impact | When to Use |
|---|---|---|---|---|
| **Normal Play** *(Default)* | `Play-ButterCreme.cmd`, `Play-ButterCreme-Balanced.cmd`, `Play-ButterCreme-SeriesS.cmd`, etc. | Plain ButterCreme only (no mod hooks) | **Zero (`0.00 ms`)** | Everyday gameplay & bug reproduction |
| **Built-In Benchmark** | `Play-ButterCreme-Bench.cmd` / `Play-ButterCreme-Bench-Diag.cmd` | Lightweight `zrox_bench.dll` scene director (no menu UI, no trainer bloat) | **Negligible (`<0.05 ms`)** | Standardized multi-location FPS, 1%/0.1% low, and hitch testing |
| **Optional Z-ROX Mod Menu** | `Play-ButterCreme-ZROX.cmd` *(opt-in)* | Drop-in `zrox_trainer.dll` + auto controller hold + safe keybinds | Small trainer overhead | Free-roam testing, spawning, scouting new benchmark coordinates |

> [!IMPORTANT]
> **Never run the full Z-ROX mod menu during a benchmark run.** Benchmark launchers automatically ignore `zrox_trainer.dll` so every tester's numbers stay apples-to-apples.

---

## 2. Installation & Folder Layout

### Prerequisites
Make sure you have already completed the standard ButterCreme first-time setup ([Setup & Quick Start](setup-and-quickstart.md)):
1. **Unpacked game folder** containing `game_scarlett_master.exe` (Xbox Series build **1.0.2.1** — required for both benchmarking and Z-ROX).
2. **NVIDIA GPUs only:** Run `Fix-NvidiaShaderHeap.cmd` **as Administrator** once to prevent `exit -2005270523` (`0x887A0005`).
3. **Laptops / Dual-GPU PCs:** Set `larp.exe` to **High Performance** (dedicated GPU) in *Windows Settings > System > Display > Graphics*.
4. **Python 3** installed and on `PATH` (used by `analyze_run.py` to generate your Markdown report and cycle ledger at the end of a benchmark).

### Expected Folder Structure
Extract ButterCreme as usual. The benchmark director (`zrox_bench.dll`) is already included under `zrox\`. The full Z-ROX trainer (`zrox_trainer.dll`) is **optional** — only add it if you want the in-game mod menu:

```text
ButterCreme\
├── Play-ButterCreme.cmd                (Normal play — default, zero mod hooks)
├── Play-ButterCreme-Bench.cmd          (One-click standardized benchmark — release)
├── Play-ButterCreme-Bench-Diag.cmd     (Diagnostic benchmark w/ hitch & GPU pass breakdown)
├── Play-ButterCreme-ZROX.cmd           (Optional: normal play + Z-ROX mod menu)
├── scripts\
│   └── bench\
│       ├── buttercreme-bench.ps1       (Automated runner)
│       ├── analyze_run.py              (Report & ledger generator)
│       └── tours\
│           └── standard.txt            (Standard multi-location benchmark tour)
├── target\release\                     (or bin\ in release zips)
│   ├── larp.exe
│   ├── D3D12\
│   ├── fsr\
│   ├── shader-replace\
│   └── zrox\
│       ├── zrox_bench.dll              <-- Included: lightweight benchmark director
│       └── zrox_trainer.dll            <-- OPTIONAL drop-in: full Z-ROX mod menu
└── runs\
    └── buttercreme-bench\              <-- Benchmark reports & CSVs saved here
```

> [!NOTE]
> **Do I need external `Z-ROX.exe`?**
> No! ButterCreme loads `zrox_bench.dll` (for benchmarks) or `zrox_trainer.dll` (when you opt in via `Play-ButterCreme-ZROX.cmd`) directly in-process before the game starts — no separate injector window, no antivirus warnings, and no timing guesswork.
> *(If you prefer running an external `Z-ROX.exe` manually, use plain `Play-ButterCreme.cmd` with `LARP_TRAINER=1` — do not use both at the same time.)*

---

## 3. Running the Built-In Benchmark (For Testers)

### Golden Rules for Clean, Comparable Results
Before clicking start, check these 5 items so your numbers can be trusted for A/B comparisons:
1. **Warm your shader cache first!** The very first time your PC visits the benchmark locations (or right after updating GPU drivers / deleting `cache\`), the game compiles new shaders/PSOs, which causes temporary stutters. **Run the benchmark once as a warm-up, then record your real test on Run #2.**
2. **Hands off during the run:** Do not move the mouse, press keys, bump a connected controller, or Alt-Tab until the game closes automatically.
3. **Close background apps:** Close Steam, DS4Windows, browser video tabs, recording/capture overlays (OBS, GeForce Experience/ShadowPlay instant replay, RivaTuner), and anything competing for CPU/GPU/VRAM.
4. **Stay consistent across A/B tests:** Keep the exact same Windows power plan, resolution/mode, `options.ini`, and free-roam save file when comparing two ButterCreme builds.
5. **Use a free-roam save:** Make sure your active save in `%LOCALAPPDATA%\larp\data\7952987A\` loads into free roam (not an unskippable intro cutscene or locked interior mission).

### Quick Start (One-Click)
- **Raw FPS / Standard Comparison (Recommended):** Double-click **`Play-ButterCreme-Bench.cmd`**.
- **Stutter / Hitch Investigation (When Devs Ask for Diag Logs):** Double-click **`Play-ButterCreme-Bench-Diag.cmd`**.

### Advanced CLI Usage (PowerShell)
You can customize mode, labels, and automatic A/B baseline diffs directly from PowerShell inside your ButterCreme folder:

```powershell
# Standard 1440p Series X Balanced tour (labeled "cycle15-new-build")
.\scripts\bench\buttercreme-bench.ps1 -Tour standard -Profile release -Mode 1440p -Cycle 15 -Label my-test

# Max-FPS 720p Series S CPU-bound stress test
.\scripts\bench\buttercreme-bench.ps1 -Tour standard -Profile release -Mode maxfps -Cycle 15 -Label cpu-test

# Diagnostic run with automatic delta comparison against an earlier baseline folder
.\scripts\bench\buttercreme-bench.ps1 -Tour standard -Profile diag -Mode 1440p -Cycle 15 -Label candidate `
    -BaselineDir "C:\projects\GTAVI CL\runs\buttercreme-bench\cycle14-standard-baseline-20261207-120000"
```

### What You Will See During a Benchmark Run
The entire run is **100% hands-free** and typically takes **4–6 minutes**:
1. **Boot & Shader Prewarm:** ButterCreme starts the game and waits for the top-of-screen pipeline compilation bar to hit 100%, then automatically presses `A` to enter the world.
2. **Automated Multi-Location Tour:** For each benchmark scene in `tours\standard.txt`, ButterCreme automatically:
   - Locks the **exact time of day** (frozen so shadows never drift) and **exact weather** (clear, heavy rain, fog, etc.).
   - Enables invincibility and disables police interference so nothing interrupts the test.
   - Teleports to the exact coordinate and holds until ground collision streams in.
   - Records **three separate windows** per scene:
     - **Streaming Burst** *(first ~8 s)* — captures asset/texture decompression and DirectStorage streaming recovery right after arrival.
     - **Steady Hold** *(~20 s after a brief settle)* — locks a fixed camera angle to measure pure steady-state FPS and frametime pacing.
     - **Camera Pan** *(~15 s)* — performs a smooth, mathematically identical 360° camera sweep to stress frustum culling, draw submission, and RT BVH updates.
3. **Clean Exit & Report Generation:** After the final scene finishes, the game closes automatically and `analyze_run.py` prints a summary in the terminal and writes your full report.

### Reading Your Output Files
Every run creates its own timestamped folder under `runs\buttercreme-bench\cycle<N>-<tour>-<label>-<timestamp>\`:

| File | What's Inside |
|---|---|
| **`report.md`** | Human-readable summary with per-scene tables (Avg FPS, Med FPS, True 1% Low, True 0.1% Low, Worst ms, hitch counts, GPU util/VRAM, entity counts, and top hitch culprits). |
| **`summary.json`** | Machine-readable version of `report.md` (used for automated A/B diffs). |
| **`frame_times.csv`** | Raw microsecond frametime log (`unix_ms,dt_us,draws`) for every single presented frame. |
| **`phases.json`** | Exact timestamps, world coordinates, clock/weather verification, and Ped/Vehicle/Object pool counts for every scene. |
| **`buttercreme.log`** | Full runtime log (plus hitch & GPU pass breakdowns in `-Profile diag`). |
| **`..\cycle_ledger.md`** | Running comparison table tracking all of your benchmark cycles side-by-side. |

> [!TIP]
> **Quick guide to the numbers:**
> - **Avg FPS** shows overall throughput; **True 1% Low / 0.1% Low** show how smooth the game *feels* (higher & closer to Avg = smoother).
> - **Streaming Burst** isolates DirectStorage/texture/PSO hitching; **Steady Hold & Pan** isolate raw CPU/GPU rendering speed.
> - **Check the `PSO Making` / `Cold Cache` column:** If any scene shows pipelines compiling mid-test, discard that run and re-run once warm!

### Submitting Benchmark Results to the Team
When sharing results on Discord or GitHub, attach:
1. **`report.md`** and **`summary.json`** from your run folder.
2. If submitting a **Diag** run for stutter/hitch analysis, also run `& ".\target\release\larp.exe" zip-logs` (automatically strips your Windows username) or attach **`buttercreme.log`**.
3. Copy-paste this quick hardware block with your post:
   ```text
   - GPU & Driver: (e.g., RTX 4080 16GB / Driver 572.xx)
   - CPU & RAM:    (e.g., Ryzen 7 9800X3D / 32GB DDR5-6000)
   - Launcher/Mode:(e.g., Play-ButterCreme-Bench.cmd / 1440p Series X / Warm Run #2)
   - ButterCreme:  (commit hash or release version shown at top of report.md)
   ```

---

## 4. Optional: Using the Z-ROX Mod Menu (`Play-ButterCreme-ZROX.cmd`)

If you want to use the full **Z-ROX** trainer for free-roam testing or scouting new benchmark spots:

### Installing & Enabling
1. Obtain **`zrox_trainer.dll`** (built for game build `1.0.2.1`) and place it at:
   `ButterCreme\target\release\zrox\zrox_trainer.dll` *(or `Larp\bin\zrox\zrox_trainer.dll` in release zips)*.
2. Launch via **`Play-ButterCreme-ZROX.cmd`** (or set `LARP_ZROX=1` in your environment).
3. ButterCreme automatically enables `LARP_TRAINER=1` (shared controller hold so D-pad/A/B drive the menu without opening the phone/map) and applies a ButterCreme-safe keymap.

### Controls & Keybinds (Conflict-Free Layout)
Stock Z-ROX binds `F7`, `F9`, and `F10` to trainer actions that collide with ButterCreme. When loaded through ButterCreme, those colliding trainer hotkeys are **unbound by default**:

| Key | ButterCreme Function | Z-ROX Function |
|---|---|---|
| **`F4`** | — | **Open / Close Z-ROX Menu** |
| **`F5`** | — | Spawn configured vehicle |
| **`F6`** | — | Give configured weapons |
| **`F7`** | **Toggle First-Person View** | *(Unbound — use menu)* |
| **`F8`** | — | Toggle Never Wanted |
| **`F9`** | **Toggle Performance Overlay** | *(Unbound — use menu)* |
| **`F10`** | **Open / Close ButterCreme Settings** | *(Unbound — use menu)* |
| **`F11`** | — | Place prop |
| **`F12`** | — | Log nearby entities / pool stats (`Shift+F12`: Look) |
| **`Home`** | — | Toggle Free Camera (`T/F/G/H` move, `I/J/K/L` look, `PgUp/PgDn` height) |

- **Navigating the Z-ROX menu:** Arrow keys (or Numpad / `Ctrl+W/S/A/D`), `Enter` select, `Backspace`/`Esc` back, `Caps Lock` / `/` / `F3` search. Controller D-pad + `A`/`B` also work automatically.
- **Keep menus separate:** Close ButterCreme's `F10` settings menu before opening Z-ROX (`F4`), and close `F4` before opening `F10`, so mouse cursor capture stays clean.

### Scouting New Benchmark Locations for the Team
Want to propose a great new benchmark location (e.g., a heavy RT or stutter hotspot)?
1. Launch **`Play-ButterCreme-ZROX.cmd`**.
2. Travel to the spot and face the exact direction you want the benchmark camera to start looking.
3. Open Z-ROX (`F4`) → **Camera & screen** → toggle **Position and FPS** ON.
4. Read the coordinates at the bottom of the screen:
   `X 1234.5  Y -678.9  Z 12.3   heading 90   12:00`
5. Test your chosen time (**World > Time of day > Freeze time**) and weather (**World > Weather**), and optionally save it under **Teleport > Saved places**.
6. Send the team your spot line:
   ```text
   Name:    (e.g., Downtown Rain Intersection)
   Coords:  X=..., Y=..., Z=..., Heading=...
   Time:    HH:MM (e.g., 23:30)
   Weather: (e.g., Heavy Rain / Clear / Fog)
   Why:     (e.g., heavy RT reflections + dense traffic stutter)
   ```

> [!WARNING]
> **Reporting crashes while using Z-ROX:**
> Z-ROX includes many experimental memory-patching features. If your game crashes while running `Play-ButterCreme-ZROX.cmd`, **re-test on plain `Play-ButterCreme.cmd` (without Z-ROX)** before opening a ButterCreme crash issue, and always mention if Z-ROX was enabled.

---

## 5. Troubleshooting & FAQ

| Issue | Cause & Fix |
|---|---|
| **`zrox: unsupported build` in log** | Both `zrox_bench.dll` and `zrox_trainer.dll` verify exact byte signatures for Xbox Series build **1.0.2.1** (`game_scarlett_master.exe`). Other game builds are safely skipped. |
| **Benchmark stays on title screen** | On a cold cache, ButterCreme holds all input until shader compilation reaches 100%. Wait for the top progress bar to finish; the runner automatically presses `A` once compilation completes. |
| **Run #1 had terrible 1% lows / huge hitches** | Normal on a cold shader cache! Re-run `Play-ButterCreme-Bench.cmd` a second time without deleting `cache\` — Run #2 is your valid warm benchmark. |
| **`zrox_trainer.dll not found` when launching Z-ROX mode** | The full trainer DLL is an optional drop-in and is not shipped inside plain ButterCreme builds. Place `zrox_trainer.dll` into `<ButterCreme>\target\release\zrox\` (or `bin\zrox\`). |
| **Mouse cursor gets stuck after closing Z-ROX (`F4`)** | Avoid opening `F10` and `F4` simultaneously. If cursor capture feels odd on your setup, open `F4` → **Settings** → turn on **Menu without the mouse** (keyboard & controller navigation only). |
| **My FPS looks different with Z-ROX open** | Expected: the full Z-ROX trainer runs background hooks/timers (and by default in standalone Z-ROX raises process priority). Always use `Play-ButterCreme-Bench.cmd` (which runs only `zrox_bench.dll`) for valid performance numbers. |
| **`analyze_run.py` failed at the end** | Verify Python 3 is installed (`python --version`). Your raw `frame_times.csv` and `phases.json` are still saved — you can re-run the analyzer manually anytime: `python scripts\bench\analyze_run.py --run-dir "<run_folder>" --out-root "C:\projects\GTAVI CL\runs\buttercreme-bench"`. |

---

## 6. Credits & License

- **ButterCreme** (fork of [larp](https://github.com/gamingwithhomie/larp), based on [VIctory](https://github.com/Marvisak/VIctory) & [Darner](https://github.com/tyr0nsur/Darner)) — licensed under **GPL-3.0-or-later**.
- **Z-ROX** (mod framework, linker, trainer, game addresses/tables, and shared controller-hold design) — by **KLVS and Z-ROX** contributors, licensed under **GPL-3.0-or-later** (preserving GPL-3.0 Section 7(b) author attribution).
