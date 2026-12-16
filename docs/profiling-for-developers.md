# ButterCreme Developer & AI-Agent Profiling Playbook

> **Rule #1 (`AGENTS.md`):** *Profile FIRST, hypothesize SECOND.* Never disable a feature or optimize blindly without first proving the exact bottleneck with the right tool for the exact question.

---

## 1. Quick Decision Tree: "Which Tool Do I Run Right Now?"

| What Question Are You Trying to Answer? | Best Tool | Admin? | Exact Command |
|---|---|---|---|
| **0. Quick sanity check: am I GPU-bound, CPU-title-bound, CPU-larp-bound, or pacing-bound?** | **Built-in `F11` Capture** (`larp-hle/src/profile.rs`) | No | Launch any `release` / `fast-rel` build, press **`F11`** (or `Shift+F11`) in-world for 10 s → writes `profile-<ts>.md` + `.csv` with per-thread `QueryThreadCycleTime` & GPU busy % verdict. |
| **1. Which module & function burns CPU across Guest RAGE (`larp-image`), `larp.exe`, `D3D12Core`, `nvwgf2umx`, and Windows kernel — PLUS WDDM GPU scheduling & offline PresentMon?** | **Windows ETW (`wpr -start CPU -start GPU` + `xperf` + `WPA` / `GPUView` / `PerfView`)** | **Yes** | `.\scripts\profile\buttercreme-profile.ps1 -Tool etw -Profile fast-rel -Mode ultrahighfps -Tour explosion -Label cpu-etw` → auto-generates PID-filtered `profile_summary.md` + `presentmon.csv`; open `trace.etl` in `wpa.exe`, `GPUView.exe`, or `PerfView.exe`. |
| **2. Why is a thread stalling / waiting on a mutex, condvar, or frame fence (microsecond timeline across CPU threads + GPU `CardRow` queues)?** | **Tracy 0.14.1 (`larp-tracy`)** | No | `.\scripts\profile\buttercreme-profile.ps1 -Tool tracy -Mode ultrahighfps -Tour explosion -Label timeline` (add `-TracyFine` for per-draw `draw: bind` breakdown). |
| **3. Why is a hot function slow per-instruction? (L1/L2/L3 cache misses, IPC/CPI, branch mispredicts, RFO lock-line bouncing, iTLB misses on Ryzen Zen 4)** | **AMD uProf 6.0 (`AMDuProfCLI.exe`)** | **Yes** | `.\scripts\profile\buttercreme-profile.ps1 -Tool uprof -UProfConfig assess -Profile release -Mode ultrahighfps -Label zen4-pmc` (configs: `assess`, `assess_ext`, `cpi`, `pipeline_util`, `data_access`, `inst_access`, `branch`, `hotspots`, `tbp`). |
| **4. What are my REAL OS/WDDM/DWM frame times, display flip pacing, `PresentMode` (Independent Flip vs Composed), `CPUBusy` vs `CPUWait`, `GPUBusy` vs `DisplayLatency`?** | **Intel PresentMon v2.6.1** | Yes *(live)* / **No** *(offline `.etl`)* | Live: `.\scripts\profile\buttercreme-profile.ps1 -Tool presentmon -Profile release -Mode maxfps -Tour explosion -Label pacing` • Offline on any ETW trace: automatically run by `-Tool etw`, or `PresentMon.exe --etl_file trace.etl --process_name larp.exe --v2_metrics --output_file pm.csv`. |
| **5. What are the top GPU passes/shaders, GPU idle gaps (`between lists`), `drawstat` descriptor/lock counters, and `slow_call` hitch culprits?** | **Built-in `CardTimes` (`diag-fast` / `diag`)** | No | `.\scripts\profile\buttercreme-profile.ps1 -Tool cardtimes -Profile diag-fast -Mode 1440p -Tour explosion -Label gpu-passes` *(Never use `diag` to judge Release CPU FPS ceilings!)* |
| **6. Hardware GPU utilization, SM Active %, SM Issue %, Async Compute %, WDDM VRAM paging & context switches (injection-free NVIDIA)?** | **NVIDIA Nsight Systems (`nsys`)** | **Yes** *(Admin ready)* | `.\scripts\profile\buttercreme-profile.ps1 -Tool nsys -Profile release -Mode maxfps -Tour explosion -DurationSeconds 12 -Label nsys-hw` *(Uses `--trace=wddm --cpuctxsw=process-tree --gpu-metrics-devices=all`; NEVER pass `--trace=dx12`! Keep `-DurationSeconds 6..15` so `.qdstrm` conversion finishes cleanly.)* |
| **7. WHY is GPU `SM Issue` low (warp stall reasons: barrier wait vs scoreboard vs register spill vs RT core utilization) on NVIDIA?** | **NVIDIA Nsight Graphics 2026.4 (`ngfx` / `ngfx-ui` / `ngfx-mcp.exe`) — GPU Trace Profiler** | No | Unattended CLI: `.\scripts\profile\buttercreme-profile.ps1 -Tool ngfx -Profile release -Mode 1440p -DelaySeconds 55 -Label ngfx-1440p` • Hotkey CLI (`F11` in-world): `-NgfxHotkey` • Interactive GUI fallback: `-NgfxUi` *(sets `LARP_PIX_MARKERS=1`; also opens Aftermath `.nv-gpudmp` dumps).* |
| **8. Inspect exact D3D12 Enhanced Barriers, command-list execution order, descriptor heaps, resource aliasing (`poolheap`), and CPU↔GPU timing without DLL crash?** | **Microsoft PIX (`pixtool` / `WinPix`)** | No | Timing capture: `.\scripts\profile\buttercreme-profile.ps1 -Tool pix -PixCapture timing -Profile release -Mode 1440p` • GPU frame capture: `-PixCapture gpu` (auto-sets `LARP_PIX=1` + `LARP_PIX_MARKERS=1`). |
| **9. Debug visual corruption, black pixels, broken RT/normals, or verify zero visual regression after a shader/barrier/aliasing edit?** | **RenderDoc 1.47 + Built-in `LARP_CAPTURE`** | No | `.\scripts\profile\buttercreme-profile.ps1 -Tool renderdoc -Profile fast-rel -Mode 1440p` (press `F12` in-world → inspect `.rdc` pixel history in `qrenderdoc.exe`), or fast PNGs via `LARP_CAPTURE` (run separately from perf benchmarks!). |
| **10. Deep compute shader roofline (register spills, shared memory bank conflicts, memory throughput) or GPU TDR crash dump?** | **Nsight Compute (`ncu`)** & **Nsight Aftermath** | Varies | `ncu` for individual compute kernels; set `LARP_AFTERMATH=<dir>` (+ `LARP_D3D12_DRED=1`) for GPU fault dumps. |
| **11. AMD GPU equivalent (wavefront occupancy, barriers, VRAM residency/aliasing, DXR BVH SAH, offline RDNA ISA)?** | **AMD RDTS (`RGP` / `RMV` / `RRA` / `RGA`)** | No | Start `RadeonDeveloperPanel`, launch `larp.exe`, press `Ctrl+Shift+C` in-world for `.rgp` / `.rmv` / `.rra`; run `rga.exe` on translated DXIL. |

---

## 2. Installed Tool Inventory & Setup

Run once per session to see every installed vs. missing tool:

```powershell
.\scripts\profile\buttercreme-profile.ps1 -Tool inventory
```

> **Admin Terminals Enabled:** Agent and developer terminals on this workstation run **elevated (Administrator)** (`Elevated (Admin) : True` in `-Tool inventory`), unlocking **ETW (`-Tool etw`)**, live **PresentMon (`-Tool presentmon`)**, **AMD uProf (`-Tool uprof`)**, and **injection-free Nsight Systems (`-Tool nsys`)**. Do **not** skip Admin profilers when they are the right tool for the bottleneck.

### Portable Tools (Zero Admin Required — Under `C:\projects\GTAVI CL\tools\`)
- **Tracy 0.14.1:** `C:\projects\GTAVI CL\tools\tracy-0.14.1\` (`tracy-capture.exe`, `tracy-profiler.exe`, `tracy-csvexport.exe`) — matches `tracy-client = 0.19.0`.
- **Intel PresentMon 2.6.1:** `C:\projects\GTAVI CL\tools\presentmon-2.6.1\PresentMon.exe` — live WDDM/DWM capture + offline `--etl_file` analyzer.
- **RenderDoc 1.47:** `C:\projects\GTAVI CL\tools\renderdoc-1.47\` (`renderdoccmd.exe`, `qrenderdoc.exe`).
- **Microsoft PerfView 4.0.2:** `C:\projects\GTAVI CL\tools\perfview-4.0.2\PerfView.exe` — fast `.etl` CPU flamegraphs & wait-chain analysis.

### System / Elevated Tools
- **Windows Performance Toolkit (`wpr`, `xperf`, `wpa`, `GPUView`):** `C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\` (already installed).
- **NVIDIA Nsight Systems & Nsight Compute:** `C:\Program Files\NVIDIA Corporation\Nsight Systems *\` & `Nsight Compute *\`.
- **Microsoft PIX 2612.02 (`pixtool.exe`, `WinPix.exe`, `WinPixGpuCapturer.dll`, `WinPixTimingCapturer.dll`, `PixTimingCapturesMcp.exe`):** `C:\Program Files\Microsoft PIX\2612.02\` (installed).
- **AMD uProf 6.0.1520 (`AMDuProfCLI.exe`, `AMDuProf.exe`, `AMDProfilerLoadService`):** `C:\Program Files\AMD\AMDuProf\bin\` (installed).
- **NVIDIA Nsight Graphics 2026.4.1 (`ngfx.exe`, `ngfx-ui.exe`, `ngfx-mcp.exe`):** `C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1\host\windows-desktop-nomad-x64\` (installed).
- *(For fresh workstations, run **`C:\projects\GTAVI CL\tools\Install-Profiling-Tools-Admin.cmd`** as Administrator to auto-install PIX + any `AMDuProf*.exe` / `*Nsight_Graphics*.msi|.exe` dropped in `tools\`, `tools\installers\`, or `Downloads\`.)*

---

## 3. Standalone Re-Analysis Commands (`analyze_profile.py`)

Any existing trace or log can be re-analyzed into a clean Markdown report at any time:

```powershell
# ETW CPU profile (strictly filtered to larp.exe PID: Guest RAGE vs Host vs Driver vs Kernel) + offline PresentMon:
python .\scripts\profile\analyze_profile.py --title "ETW Analysis" --xperf-txt <etw_cpu_summary.txt> --presentmon-csv <presentmon.csv> --out summary.md

# Live PresentMon v2.6 display-pacing CSV:
python .\scripts\profile\analyze_profile.py --title "PresentMon Pacing" --presentmon-csv <presentmon.csv> --out summary.md

# AMD uProf Zen 4 hardware PMC CSV:
python .\scripts\profile\analyze_profile.py --title "Zen 4 PMCs" --uprof-csv <uprof_report.csv> --out summary.md

# Built-in CardTimes / drawstat / slow_call / hitch log:
python .\scripts\profile\analyze_profile.py --title "CardTimes" --cardtimes-log <stderr.log> --out summary.md

# Nsight Systems SQLite (PID-filtered to larp.exe + hardware GPU metrics):
python .\scripts\profile\analyze_profile.py --title "Nsight Systems" --nsys-sqlite <trace.sqlite> --out summary.md

# Tracy CSV zone summary:
python .\scripts\profile\analyze_profile.py --title "Tracy Zones" --tracy-csv <tracy_zones.csv> --out summary.md
```

---

## 4. Critical Measurement Pitfalls (Never Get Fooled!)

1. **Never measure Release CPU FPS ceilings with `diag` or `diag-fast`:** `--features diagnostics` + `LARP_CARD_TIMES=1` adds ~35–45% CPU overhead and disables `opt_skip_empty_lists`. Always use `fast-rel` (inner loop), `release` (final), or `tracy` (`--features tracy`) for CPU ceilings.
2. **Never trust 1%/0.1% lows from a run with `-CaptureWorld` (`LARP_CAPTURE_WORLD=1`) enabled:** `capture.rs` triggers a synchronous full-GPU pipeline drain (`relay_wait(WHY_SYNC)` → `LineWait`/`settle:sync`/`present_copy`) every 8th frame (`every = 8`), injecting 125–223 ms artificial spikes! Keep visual PNG capture runs separate from performance benchmarks.
3. **Never pass `--trace=dx12` to `nsys`:** NVIDIA Nsight Systems' user-mode D3D12 DLL hook crashes `larp.exe` before `main()` (`0xC0000005`). Always use injection-free `--trace=wddm --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all` (handled automatically by `-Tool nsys`).
4. **Watch out for ETW stackwalk observer overhead:** `xperf` shows `~2.4–3.4%` inside `ntoskrnl.exe` (`RtlpUnwindPrologue`, `RtlpLookupFunctionEntryForStackWalks`, `RtlpxVirtualUnwind`, `RtlpWalkFrameChain`) — `analyze_profile.py` reports and excludes this from the top-25 function list automatically.
5. **Close background GPU apps before measuring 1%/0.1% lows:** RustDesk, OBS, ShadowPlay, RivaTuner, and Discord hardware stream previews preempt WDDM queues and inflate `CardWait` / `PresentMon` `MsUntilDisplayed`.
6. **Know your bottleneck regime:**
   - **GPU-bound (`1440p`, ~95–99% GPU util):** Use `CardTimes`, **Nsight Graphics GPU Trace** (`ngfx` / `ngfx-mcp.exe`), **PIX** (`pixtool` / `PixTimingCapturesMcp.exe`), `nsys` GPU metrics, or AMD `RGP`/`RMV`/`RRA`.
   - **CPU / 144 FPS ceiling (`maxfps` / `infgpu` `NullExec v2`):** Use **ETW (`CPU+GPU`)**, **Tracy**, **AMD uProf 6.0** (Zen 4 PMCs), **PresentMon v2.6**, and **`F11`** built-in captures.

---

## 5. Balanced Multi-Tool Profiling Cadence (Fast Loops + Zero Blindness)

To keep daily iteration fast (**3–4 min/loop**) while never drifting 10+ releases without hardware telemetry:

1. **Level 1 — Fast Inner Loop (Every Commit / Loop; ~3–4 min):** `Fast-Iter.cmd` (`fast-rel` + targeted tests + single-regime `Tour-Explosion`), plus zero-overhead Auto `F11`. Run **1 targeted profiler** whenever triaging a regression or proving a specific hypothesis (`-Tool cardtimes` for GPU passes, `-Tool tracy`/`etw` for CPU/sync/locks, `-Tool uprof` for Zen 4 IPC/cache, `-Tool presentmon` for pacing, `-Tool ngfx`/`pix` for GPU/RT/barrier regressions).
2. **Level 2 — Focused Mini-Profiler Checkpoint (Every 3–4 Loops or Sub-Wave Boundary; ~8–12 min):**
   - *CPU/Sync/Guest/Streaming arc:* **Tracy (`25s`)** + **ETW (`CPU+GPU` + offline PresentMon v2.6)** + **AMD uProf 6.0 (`assess`)** + **Auto `F11`**.
   - *GPU/Shader/RT/Barrier arc:* **`diag-fast` CardTimes** + **Nsight Graphics GPU Trace (`ngfx` 1-frame Downtown)** + **PIX (`timing`/`gpu`)** + **Checkpoint PNG visual check**.
   - Log the 5–10 line delta into the active handoff's Checkpoint Ledger before starting the next 3–4 loops.
3. **Level 3 — Complete Multi-Tool Baseline & Closeout Suite (BEFORE & AFTER Every Large Handoff or Major Milestone; ~20–25 min):**
   - Run **all applicable installed tools** on the exact same `release` build (`maxfps`/`1440p`/`infgpu` clean `Tour-Explosion`, `ETW CPU+GPU` + offline `PresentMon v2.6`, live borderless `PresentMon v2.6`, `AMD uProf 6.0` `assess`/`inst_access`/`data_access`, `Tracy 0.14.1`, Auto `F11`, `diag-fast CardTimes`, **Nsight Systems (`nsys`, 6–15s injection-free)**, **Nsight Graphics GPU Trace (`ngfx`)**, `PIX` Timing + GPU Capture, and `RenderDoc`/PNG visual verification) and save into `C:\projects\GTAVI CL\runs\buttercreme-profiles\baselines\<tag>-<before|after>\`.
4. **Robust-Feature Regression Triage Rule:** Never blindly revert a more architecturally sound feature on a single lower FPS run — profile WHY it regressed (Bucket 1: implementation bug/overhead, Bucket 2: shifted bottleneck, Bucket 3: hardware/regime tradeoff, Bucket 4: net-negative), fix or gate accordingly, and record the evidence & decision permanently in the active handoff's Decision Log.

---

## 6. NVIDIA Nsight Profiling: Automation & Manual Fallback Guide

All three NVIDIA Nsight tools (`nsys`, `ngfx`, `ncu`) are installed on this workstation. Use **`nsys`** for system-wide CPU + WDDM + 1 kHz hardware GPU metrics, **`ngfx` (GPU Trace Profiler)** for per-pass warp stall reasons / RT cores / SM Issue / shader sampling, and **`ncu`** only when zooming into a specific compute shader kernel flagged by `ngfx`.

### A. Nsight Systems (`nsys` — Admin Required, Automated)
1. **Automated command (Admin terminal):**
   ```powershell
   cd "C:\projects\GTAVI CL\ButterCreme-FullNative"
   .\scripts\profile\buttercreme-profile.ps1 -Tool nsys -Profile release -Mode maxfps -DelaySeconds 55 -DurationSeconds 12 -Label maxfps-nsys
   ```
   - Runs **injection-free** (`--trace=wddm --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all --gpu-metrics-frequency=1000`), exports `trace.sqlite`, and runs `analyze_profile.py --nsys-sqlite` to produce `profile_summary.md`.
   - **NEVER pass `--trace=dx12`** (user-mode D3D12 injection crashes `larp.exe` at startup with `0xC0000005`).
   - Keep `-DurationSeconds` short (`6–15`s) and omit `-WddmMemTrace` on routine runs so `.qdstrm` → `.nsys-rep` conversion does not stall around ~48%.
2. **Manual / Recovery Fallback (if `.qdstrm` → `.nsys-rep` stalls or exports `0` bytes):**
   - Inspect/convert a saved `trace.qdstrm` directly with Nsight Systems GUI (`nsys-ui.exe`) or `nsys stats --report wddm_queue_sum <trace.nsys-rep>`.
   - Or launch `larp.exe` interactively from Nsight Systems GUI (run as Admin) with **WDDM trace + GPU Metrics** enabled and **DX12 API trace OFF**, wait until in-world, and click **Start / Stop**.

### B. Nsight Graphics (`ngfx` GPU Trace Profiler — Automated CLI + GUI Fallback)
1. **Automated Unattended CLI (1-frame capture after delay):**
   ```powershell
   cd "C:\projects\GTAVI CL\ButterCreme-FullNative"
   .\scripts\profile\buttercreme-profile.ps1 -Tool ngfx -Profile release -Mode 1440p -DelaySeconds 55 -Label gpu-ngfx
   ```
   - Launches `ngfx.exe --activity "GPU Trace Profiler"` with `LARP_PIX_MARKERS=1`, `--limit-to-frames 1`, `--set-gpu-clocks unaltered`, `--disable-collect-shader-pipelines`, and `--auto-export`.
2. **Semi-Automated Hotkey CLI (best for targeting a specific scene/explosion):**
   ```powershell
   .\scripts\profile\buttercreme-profile.ps1 -Tool ngfx -Profile release -Mode 1440p -NgfxHotkey -Label gpu-ngfx
   ```
   - Navigate to the exact hotspot (e.g. Downtown Vice City chaos) and press **`F11`** in-world to trigger the trace.
3. **Shader-Sample / Timeout Tuning (when invoking `ngfx.exe` directly):**
   - Pass `--no-timeout`, `--limit-to-frames 1`, `--max-duration-ms 2000`, `--real-time-shader-profiler`, and `--pm-bandwidth-limit 1000` (prevents PM sample buffer drops at 1440p), and keep `larp.exe` alive until trace transfer finishes.
   - Query captured traces programmatically with `C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1\host\windows-desktop-nomad-x64\ngfx-mcp.exe`.
4. **Interactive GUI Fallback (if unattended CLI drops frames or leaves empty logs):**
   ```powershell
   .\scripts\profile\buttercreme-profile.ps1 -Tool ngfx -Profile release -Mode 1440p -NgfxUi
   ```
   - Launches `ngfx-ui.exe` with `LARP_PIX_MARKERS=1` and prints the exact `Target exe`, `Work dir`, and `Args`.
   - Select **GPU Trace Profiler** (or **Graphics Capture** for frame debugging), launch `larp.exe`, enter the target scene in-world, and press **`F11`** to capture 1 frame. (`ngfx-ui.exe` also opens Nsight Aftermath `.nv-gpudmp` dumps captured with `LARP_AFTERMATH=<dir>` + `LARP_D3D12_DRED=1`.)

### C. Nsight Compute (`ncu` — Targeted Single-Kernel Roofline)
- When `ngfx` GPU Trace shows a single translated compute shader dominating frame time (e.g. register spills, bank conflicts, memory throughput), profile that kernel offline/targeted with `C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\target\windows-desktop-win7-x64\ncu.exe` (not part of `buttercreme-profile.ps1`).
