# ButterCreme Performance & Stutter Profiling Guide (For Testers)

Thank you for helping test ButterCreme! Instead of guessing why FPS dropped or why a scene stuttered, you can collect a clean performance bundle in ~1 minute with **zero extra software installs** on any Windows 10/11 PC (NVIDIA, AMD, or Intel).

---

## Quick Start (Zero Installs Required)

### Before You Start (Important!)
1. **Close background GPU apps**: close OBS, ShadowPlay/Instant Replay, Discord hardware-accelerated stream previews, RustDesk/Parsec, RivaTuner overlays, and browser video tabs. Background GPU preemption can look like game stutter.
2. **Warm your shader cache first**: if this is your very first run on a new build or GPU driver, play for 1–2 minutes first so initial shader compilation settles, then record your trace.

### Option A — Standard Trace (No Admin Needed, ~1–5 MB zip)
Best for **GPU bottlenecks, FPS drops, VRAM pressure, hitch causes, and slow-call diagnostics**.
1. Double-click **`Collect-Perf-Trace.cmd`** in your ButterCreme folder.
2. Choose your preset (`1` = Default/1440p, `2` = MaxFPS/720p, `3` = Current settings).
3. Play normally for **30–60 seconds** in the area where you see low FPS or stutters, then close the game normally.

### Option B — Deep CPU + GPU Trace (Right-Click → Run as Administrator, ~30–150 MB zip)
Best when a developer asks for a **deep CPU hotspot, lock-contention, or severe stutter trace** (uses Windows' built-in `wpr.exe` ETW recorder — nothing to install!).
1. Right-click **`Collect-Perf-Trace.cmd`** → **Run as Administrator**.
2. Choose your preset and load into the world.
3. Go to the exact spot/scene you want to profile, Alt-Tab to the black console window, and press **ENTER**.
4. Immediately Alt-Tab back to the game and **keep playing for 20 seconds** while it records.
5. Once the console says **`ETW trace saved!`**, close the game normally.

---

## Exactly What File to Send

When the game closes, `Collect-Perf-Trace.cmd` automatically redacts your Windows username (`C:\Users\<USER>\...`) and creates **one single `.zip` file**:

```text
runs\profiles\ButterCreme-PerfTrace-<YYYYMMDD-HHMMSS>-<mode>.zip
```

**Send that single `.zip` file** (plus a 1-sentence note describing what you were doing when the stutter/FPS drop happened — e.g. *"driving boat near mangroves at 1440p"* or *"walking in counselor room"*).

- **Standard zip (~1–5 MB):** upload straight to Discord / GitHub.
- **Admin ETW zip (~30–150 MB):** upload to Google Drive / Gofile / Mega and share the link.

### What Is Inside Your Zip (Privacy & Transparency)
| File | What It Contains |
| --- | --- |
| `system_info.txt` | CPU model, RAM size, GPU model + driver version, Windows build, ButterCreme build ID (no username). |
| `stderr.log` | ButterCreme runtime log: per-pass GPU timestamps (`LARP_CARD_TIMES=1`), top 40 heaviest shaders, hitch culprits (`>= 40 ms`), slow calls (`>= 20 ms`), and VRAM/memory stats. |
| `frame_times.csv` | Exact microsecond frametime (`unix_ms, dt_us, draws`) for every frame (used to compute true Avg, 1% Low, and 0.1% Low FPS). |
| `gpu_samples.csv` | *(NVIDIA only)* 1 Hz GPU utilization %, clock MHz, VRAM used, and GPU temp. |
| `trace.etl` | *(Admin Option B only)* 20-second Windows ETW CPU call-stack + GPU scheduling trace (the dev symbolizes this locally using matching `larp.pdb`). |
| `profile_summary.md` | *(Only if Python is installed)* Auto-generated Markdown summary of top GPU passes and slow calls. |

### If Reporting a Visual Bug Instead (Bad Colors, Flickering, Artifacts)
Also attach:
- **1–2 screenshots** (with the `F9` overlay visible so we can see resolution, upscaler, VRAM, and whether `alias pool, shared` is active).
- Tell us **which `.cmd` launcher** you used (`Play-ButterCreme.cmd`, `Play-ButterCreme-MaxFPS.cmd`, `series-x.cmd`, etc.) and your GPU model.

---

## Optional: Volunteer Power-Tester Tools (Only If Requested by Devs)

If a developer asks for vendor-specific GPU hardware traces on your hardware:

- **AMD Radeon GPUs (AMD's equivalent of NVIDIA Nsight) — [AMD Radeon Developer Tool Suite (RDTS)](https://gpuopen.com/tools/)**:
  - **RGP (`.rgp`)**: Start `RadeonDeveloperPanel`, enable RGP profiling, launch ButterCreme, and press `Ctrl+Shift+C` in-world to capture a hardware wavefront/barrier trace. Send the `.rgp` file.
  - **RMV (`.rmv`)**: Same panel, captures VRAM/heap aliasing and fragmentation. Send the `.rmv` file.
  - **RRA (`.rra`)**: Captures DXR ray-tracing BVH/TLAS/BLAS costs. Send the `.rra` file.
- **Tracy CPU+GPU Timeline (Cross-Vendor, No Admin)**:
  - If given a `tracy` build of `larp.exe` + `tracy-capture.exe` (v0.14.1), run `Profile-ButterCreme-Tracy.cmd` and send the resulting `.tracy` file.
- **Microsoft PIX (`.wpix`) / RenderDoc (`.rdc`)**:
  - Only needed when debugging a specific D3D12 barrier or broken render target on a single frame.

---

## For Developers: Analyzing a Tester's `.zip`

Extract the tester's zip to `<dir>` and run:

```powershell
# 1. Instant GPU pass ranking, idle gaps, hitch culprits, and slow calls:
python .\scripts\profile\analyze_profile.py --title "Tester <name>" --cardtimes-log "<dir>\stderr.log" --out "<dir>\profile_summary.md"

# 2. If trace.etl is present (Admin run), symbolicate against the matching release larp.pdb:
$env:_NT_SYMBOL_PATH = "C:\projects\GTAVI CL\ButterCreme\target\release;srv*C:\Symbols*https://msdl.microsoft.com/download/symbols"
& "C:\Program Files (x86)\Windows Kits\10\Windows Performance Toolkit\xperf.exe" -i "<dir>\trace.etl" -symbols -o "<dir>\etw_cpu.txt" -a profile -detail
python .\scripts\profile\analyze_profile.py --title "Tester <name> ETW" --xperf-txt "<dir>\etw_cpu.txt" --cardtimes-log "<dir>\stderr.log" --out "<dir>\profile_summary.md"
```
*(Or open `<dir>\trace.etl` directly in **Windows Performance Analyzer (`wpa.exe`)** / **GPUView** for full interactive wait-chains and WDDM queue timelines!)*
