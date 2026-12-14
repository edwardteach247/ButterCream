# ButterCreme Engineering & Profiling Rules (`AGENTS.md`)

This file governs **all** AI agents and developers working on ButterCreme (an Xbox Series → D3D12 compatibility layer / fork of `larp`). Follow this paradigm on every optimization, port, and bug-fix round.

---

## 1. Core Mandate: Profile-First Architectural Efficiency (No Blind A/B Toggle-Switching)

We are building the **fastest, cleanest, most efficient architecture possible** — not accumulating env-var workarounds or blindly disabling features when a single FPS number dips.

### Non-Negotiable Rules
1. **Profile FIRST, hypothesize SECOND.** Never port a feature or propose a performance change without first identifying the actual #1–#3 measured bottlenecks on the target regime (`MaxFPS` CPU-bound vs `1440p` GPU-bound).
2. **Never disable/revert a feature on a single lower FPS run without diagnosing WHY it lost.** Every regression must be triaged into one of **4 buckets** before deciding its fate:
   - **Bucket 1 — Implementation Overhead / Bug** *(e.g. duplicate guest-memory reads + heap `Box<dyn Any>` allocations in `viewhold`, or stale VRAM bleeding on unwritten RT pixels in `poolheap`)*: **Fix the hot path or semantics**, then re-profile. Do not discard a sound architecture because a first draft was sloppy.
   - **Bucket 2 — Shifted Bottleneck** *(speeding up Stage A causes threads to slam into Mutex B harder)*: **Profile lock contention** (`Lock`, `LineWait`, `drawstat`, Tracy/ETW wait-chains) and fix Mutex B too.
   - **Bucket 3 — Regime-Specific Tradeoff** *(e.g. saves 600 MB VRAM / helps `1440p` or 8 GB GPUs, slightly costs CPU-bound `MaxFPS`)*: **Gate cleanly by hardware/regime** (VRAM budget, resolution, GPU vendor) rather than disabling globally.
   - **Bucket 4 — Genuinely Net-Negative** *(redundant with an existing optimization or synchronization cost exceeds saved work)*: **Delete the dead code cleanly** — do not leave flag-soup branches rotting on hot paths.
3. **Know which bottleneck regime you are optimizing:**
   - **`1440p` (`Series X`, ~99% GPU util):** GPU-bound. CPU optimizations will **not** raise average FPS here — only GPU work reduction (shader/DXIL efficiency, RT/BVH cost, fewer copies/barriers, eliminating VRAM→RAM spill) raises `1440p` avg FPS. CPU work on `1440p` targets **1% / 0.1% lows and hitches**.
   - **`MaxFPS` (`Series S 1280x720 / 432x240`, ~85–92% GPU util):** CPU-bound. Target the critical path holding back submission (recording threads, descriptor bind tables, `Host::submit`, `heap_pass`, D3D12 command recording, thread priority / lock waits).
4. **Never measure Release CPU ceilings or FPS with `diag` or `diag-fast`!** `--features diagnostics` + `LARP_CARD_TIMES=1` adds ~35–45% CPU overhead and forcibly disables `opt_skip_empty_lists`. Use `diag-fast` / `diag` **only** for GPU pass ranking (`cardzones`), lock counters (`drawstat`), and hitch/stall attribution. Always profile CPU hotspots on `target\fast-rel\larp.exe` (inner loop), `target\release\larp.exe` (final numbers), or `target\tracy\larp.exe`.

---

## 2. Mandatory 3-Tier Development & Verification Cadence

To iterate rapidly against fast-moving upstream/peer repos **without** sacrificing bug detection or final binary speed, **strictly separate inner-loop verification from ship-gate qualification**.

> **DEFAULT RULE FOR ALL AGENTS:** Unless the user explicitly asks for a Tier 2 or Tier 3 build, **ALWAYS use Tier 1** after implementing a feature, port, optimization, or bug fix. **NEVER** run Fat-LTO (`release`/`diag`), LLVM PGO (`scripts\build-pgo.ps1`), cold full-cache warms, or dual-regime `tour-city` suites on individual design phases.

### Tier 1 — Fast Inner Loop (DEFAULT per feature / port / phase: ~3–4 min)
Use this for **every** small optimization, feature port, or sub-phase of a big architectural change:

1. **Profile the target bottleneck once before coding** (reuse the existing baseline trace across related sub-phases in the same arc; use `-Profile diag-fast` for quick `cardtimes` or `-Profile fast-rel` for quick CPU checks):
   ```powershell
   # Quick non-elevated GPU pass ranking / lock / hitch baseline (uses fast diag-fast):
   .\scripts\profile\buttercreme-profile.ps1 -Tool cardtimes -Profile diag-fast -Mode 1440p -Label before-gpu
   # CPU / submission baseline (uses existing release or fast-rel):
   .\scripts\profile\buttercreme-profile.ps1 -Tool auto -Profile fast-rel -Mode maxfps -Label before-cpu
   ```
2. **Implement cleanly, commit per logical phase, and run the 1-command Tier 1 runner (`scripts\fast-iter.ps1` / `Fast-Iter.cmd`):**
   - Uses incremental non-LTO Cargo profiles **`fast-rel`** (`target\fast-rel\`) and/or **`diag-fast`** (`target\diag-fast\`) — **never evicts** `target\release\` or `target\diag\`, compiles in seconds.
   - Runs **only targeted crate unit tests** (auto-detected from `git status`, or pass `-Crates larp-gpu,larp-shader`).
   - Runs **only ONE regime** matching the change (`-Mode maxfps` for CPU/HLE/locks; `-Mode 1440p -CaptureWorld` for GPU/shaders/RT/aliasing) on the full **`Tour-Explosion`** stress test (`scripts\bench\tours\explosion.txt`: Keys + Downtown Vice City Z-ROX 16-car spawn & 14-wave explosion chaos + Vice Beach wet neon night 14-car explosion glide + Brickell glide + panorama) with `LARP_WARM=used_only` against an isolated cache (`runs\fast-iter-cache`).
   ```powershell
   # Pure compile + targeted unit tests (~10-20s, for rapid refactoring steps):
   .\Fast-Iter.cmd -TestOnly

   # CPU / HLE / lock edit -> fast-rel + maxfps Tour-Explosion (~3 min):
   .\Fast-Iter.cmd -Mode maxfps -Label my-cpu-fix

   # Shader / RT / barrier / VRAM edit -> diag-fast + 1440p Tour-Explosion + CardTimes summary + PNG capture (~3-4 min):
   .\Fast-Iter.cmd -Mode 1440p -Diag -CaptureWorld -Label my-gpu-fix

   # Quick fast-rel + diag-fast back-to-back check on Tour-Explosion:
   .\Fast-Iter.cmd -Mode 1440p -Both -Label combo-check
   ```
3. **Inspect visual PNGs** whenever touching shaders, barriers, render targets, descriptors, upscalers, or memory aliasing (`poolheap`, `cardmem`).
4. **Keep commits small & bisectable:** Batch 3–6 Tier-1-verified commits before paying for a Tier 2 gate — if the combined batch ever regresses, `git bisect` finds the exact commit in 1–2 steps.
5. **Batch shader-cache-invalidating edits together:** Group `larp-shader` / `SWITCHES` changes into their own pass rather than interleaving them between CPU edits so you don't pay repeated ~87k PSO cache rebuilds.

### Tier 2 — Batch / Arc Verification (once per 3–6 phases or before merging a branch: ~5–8 min)
Run once after a cohesive set of changes is complete:
1. Full workspace tests + lints:
   ```powershell
   cargo test --workspace --lib
   cargo clippy --workspace --all-targets
   ```
2. **One single Fat-LTO `release` build (NO PGO yet!** Fat-LTO alone gives deterministic A/B comparisons without PGO profile drift skewing deltas):
   ```powershell
   cargo build --release -p larp
   ```
3. Benchmark primary affected regime (`-Tour explosion`) + quick `-Tour smoke` on the other regime via `.\scripts\bench\buttercreme-bench.ps1`, plus visual PNG check (`-CaptureWorld`) if rendering was touched.

### Tier 3 — Full Ship / Milestone Gate (ONLY at the end of a major work arc, larger handoff `.md`, or before shipping a release: ~20–30 min)
Run **only** when closing a larger handoff `.md` / port, when explicitly requested, or before tagging a release:
1. Full 2-stage LLVM PGO (trained on `Tour-Explosion`) + Fat-LTO `release` + Fat-LTO `diag`:
   ```powershell
   .\scripts\build-pgo.ps1 -AlsoBuildDiag
   ```
2. Full noise-aware dual-regime benchmarks (`-Mode maxfps` AND `-Mode 1440p` on `-Tour explosion`, comparing against `C:\projects\GTAVI CL\runs\buttercreme-bench\cycle_ledger.md`).
   - **Noise Discipline:** Single runs have ~2–3 FPS variance from menu-load drift and ~30 MHz GPU clock drift. Always verify **subsystem metrics** (`submit_ms`, `CPU Prep`, `create_heap`, `heap_pass`, `TextureSend`, `CardWait`, `GPU Util %`, `Peak VRAM`, `Private RAM`) alongside FPS, and re-run 2+ warm passes for deltas under 3%.
3. Visual verification via `LARP_CAPTURE` PNGs.
4. Commit any final changes, create an **annotated local semver tag** (`X.Y.Z`, matching `git tag --sort=-v:refname`), and package upload-ready release assets (`ButterCreme-Launcher.zip`, `buttercreme-release.zip`, `buttercreme-diag.zip`, `buttercreme-symbols-*.zip`, `manifest.json`) via `C:\projects\GTAVI CL\Package-ButterCreme-Release.bat -Tag <tag>`.

### Handoff / Port `.md` Lifecycle (Phase Loop → Commit + Tag + Package Closeout)
When working through a larger multi-phase handoff `.md` (e.g. `*_HANDOFF.md` or a multi-item port from another repo):
1. **Per Phase inside the handoff:** Iterate fast using **Tier 1** (`.\Fast-Iter.cmd -Mode <maxfps|1440p> ...`) and make a clean local `git commit` after each verified phase.
2. **At the end of the entire handoff / port:** Run the automated closeout gate (defaults to **Tier 3** with PGO; pass `-Tier 2` for a faster non-PGO Fat-LTO closeout):
   ```powershell
   # Full Tier 3 closeout (tests + clippy + PGO/Fat-LTO release & diag + city benchmarks + commit + local tag + release zips):
   .\Finish-Handoff.cmd -HandoffName "<HANDOFF_NAME>" -Notes "<concise summary of wins/changes>"

   # Faster Tier 2 closeout (tests + clippy + Fat-LTO release & diag without PGO + standard/smoke + commit + patch tag + release zips):
   .\Finish-Handoff.cmd -Tier 2 -Bump patch -HandoffName "<HANDOFF_NAME>" -Notes "<concise summary>"
   ```
3. Visually inspect the captured PNGs from the closeout run, and report the commit SHA, new local tag, benchmark deltas, and `C:\projects\GTAVI CL\ButterCreme-Release-Packages\<Tag>\` folder path. Do **not** `git push` unless the user explicitly asks to push.

### Profiling Reference Commands
- **Check installed tools (once per session):** `.\scripts\profile\buttercreme-profile.ps1 -Tool inventory`
- **Inspect generated Markdown report:** `C:\projects\GTAVI CL\runs\buttercreme-profiles\<timestamp>-...\profile_summary.md` (auto-built by `scripts\profile\analyze_profile.py`), or re-analyze any log/trace directly:
  ```powershell
  python .\scripts\profile\analyze_profile.py --cardtimes-log <path.log> --out summary.md
  python .\scripts\profile\analyze_profile.py --nsys-sqlite <trace.sqlite> --out summary.md
  python .\scripts\profile\analyze_profile.py --xperf-txt <etw_cpu.txt> --out summary.md
  python .\scripts\profile\analyze_profile.py --tracy-csv <zones.csv> --out summary.md
  ```

---

## 3. Profiling Tool Matrix (Cross-Vendor, NVIDIA & AMD)

Agents must select the right profiler for the exact question being asked:

| Question / Bottleneck | Best Tool(s) | Vendor | Admin Needed? | How to Run / Extract Data |
| --- | --- | --- | --- | --- |
| **Top GPU passes/shaders + GPU idle gaps + descriptor lock waits** | **Built-in `CardTimes` (`diag`)** | All (NV / AMD / Intel) | No | `.\scripts\profile\buttercreme-profile.ps1 -Tool cardtimes -Mode 1440p` → `profile_summary.md` (`LARP_CARD_TIMES=1`, `drawstat`, `slow_call`). |
| **CPU zone timeline + GPU `CardRow` queue timeline (microsecond precision)** | **Tracy 0.14.1 (`larp-tracy`)** | All | No | Build once: `cargo build --profile tracy -p larp --features tracy`. Run `.\scripts\profile\buttercreme-profile.ps1 -Tool tracy` (`LARP_TRACY_WAIT=15`, add `-TracyFine` for `LARP_TRACY_FINE=1`). Listens on `127.0.0.1:8086`. Export headless via `tracy-capture` + `tracy-csvexport`. |
| **Release CPU call-stack sampling + thread wait-chains + DirectStorage I/O** | **Windows ETW (`wpr` / `xperf` / `wpa` / `GPUView`)** | All | Yes | `.\scripts\profile\buttercreme-profile.ps1 -Tool etw -Mode maxfps` (uses `target\release\larp.pdb` via `xperf -symbols -a profile -detail` → `profile_summary.md`; open `.etl` in `wpa.exe` or `GPUView` for deep wait-chain & WDDM queue inspection). |
| **CPU stacks + WDDM GPU queues + VRAM paging + hardware GPU metrics (injection-free)** | **NVIDIA Nsight Systems (`nsys`)** | NVIDIA | Yes | `.\scripts\profile\buttercreme-profile.ps1 -Tool nsys -Mode maxfps` → runs injection-free (`--trace=wddm --wddm-memory-trace=true --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all`), exports `.sqlite` + `profile_summary.md`. **Never pass `--trace=dx12`** (user-mode DLL hook crashes `larp.exe` at startup with `0xC0000005`). |
| **Unit-level GPU throughput, SM occupancy, RT cores, barrier bubbles (NVIDIA)** | **NVIDIA Nsight Graphics (`ngfx`)** | NVIDIA | No | Launch `target\release\larp.exe` under Nsight Graphics **GPU Trace** (throughput/occupancy/RT bottlenecks) or **Frame Debugger** (shader/RT state). |
| **Compute shader roofline / GPU crash dumps (NVIDIA)** | **Nsight Compute (`ncu`)** & **Nsight Aftermath** | NVIDIA | Varies | `ncu` for deep kernel analysis; Aftermath crash dump hooks are built into `crates/larp-gpu/src/aftermath.rs` (plus `LARP_D3D12_DRED=1`). |
| **AMD equivalent of Nsight Graphics GPU Trace (wavefront occupancy, async compute, barriers)** | **AMD Radeon GPU Profiler (`RGP`)** *(in AMD RDTS)* | AMD | No | Start `RadeonDeveloperPanel` / `RadeonDeveloperServiceCLI`, enable RGP profiling, launch `target\release\larp.exe`, press `Ctrl+Shift+C` in-world to capture `.rgp` SQTT thread trace. |
| **AMD VRAM / heap aliasing (`poolheap` / `texheap`) & paging analysis** | **AMD Radeon Memory Visualizer (`RMV`)** *(in AMD RDTS)* | AMD | No | Capture `.rmv` via Radeon Developer Panel to inspect D3D12 heap residency, placed-resource aliasing, fragmentation, and VRAM eviction. |
| **AMD DXR Raytracing BVH / TLAS / BLAS inspection** | **AMD Radeon Raytracing Analyzer (`RRA`)** *(in AMD RDTS)* | AMD | No | Capture `.rra` via Radeon Developer Panel to measure SAH cost, AABB overlap, and ray traversal hotspots. |
| **AMD offline shader ISA / VGPR / register spill analysis** | **AMD Radeon GPU Analyzer (`RGA` / `rga.exe`)** | AMD | No | Compile translated DXIL shaders from `larp-shader` offline to target RDNA ISA to catch VGPR spills and low wave occupancy. |
| **AMD Ryzen CPU hardware-PMC profiling (L3/CCD cache misses, IPC)** | **AMD uProf (`AMDuProfCLI.exe`)** | AMD CPU | Yes | `AMDuProfCLI collect --config assess --output-dir <dir> -- target\release\larp.exe ...` then `AMDuProfCLI report` for hardware cache/branch counters. |
| **Cross-vendor D3D12 GPU timing, Enhanced Barriers, descriptor & aliasing debugger** | **Microsoft PIX for Windows (`pixtool` / `WinPix`)** | All | No | `.\scripts\profile\buttercreme-profile.ps1 -Tool pix` (when installed) or launch in PIX GUI for `.wpix` Timing Captures & GPU Captures (best tool for D3D12 barrier/aliasing validation). |
| **Visual corruption / pixel history / RT inspection** | **RenderDoc** & **Built-in `LARP_CAPTURE`** | All | No | Use `LARP_CAPTURE=<dir>` + `LARP_CAPTURE_WORLD=1` (or `F7` / `LARP_DUMP_TARGETS` in `diag`) for fast frame/RT dumps; use RenderDoc for pixel-history shader debugging. |

> **Important Tracy Version Note:** `crates/larp-tracy` pins `tracy-client = 0.19.0` (**Tracy protocol 0.14.1**). When installing `tracy-profiler.exe` / `tracy-capture.exe` / `tracy-csvexport.exe`, match **v0.14.1** (or set `LARP_TRACY_DIR` to its folder).

---

## 4. Repo-Specific Pitfalls & Conventions

- **Shell:** Windows PowerShell 5.1 — use `;` and `$LASTEXITCODE` (never `&&` or `||`), no POSIX utilities (`grep`/`head`/`rm -rf`).
- **Line Endings:** Keep all `.cmd` / `.bat` files as **CRLF**.
- **Shader Cache Safety:** Toggling shader-translation switches (`LARP_MESH_EXACT`, `LARP_TILE_ALLOC_PATCH`, `larp_shader::SWITCHES`) invalidates the ~87k on-disk PSO/shader cache and forces multi-minute recompilation. Keep bisect/A-B tests of runtime flags separate from shader switches.
- **Alias Pool (`poolheap.rs`) Caution:** On NVIDIA D3D12, `LAYOUT_UNDEFINED + DISCARD` does **not** zero aliased VRAM; any partially-written RT/UAV (like depth-masked water/translucency passes) will bleed stale data (`#8080FF` normals) from aliased siblings unless explicitly cleared or excluded.
- **Background GPU Apps:** Before trusting stutter/1%-low data, ensure remote-desktop/overlay apps (RustDesk, OBS, ShadowPlay, RivaTuner) are closed — external GPU preemption inflates `CardWait` and `no_wait` gaps.
- **No User-Mode DLL Injection in `nsys`:** Never pass `--trace=dx12` to `nsys profile` on `larp.exe` — Nsight Systems' user-mode D3D12 hook crashes `larp.exe` before `main()` (`0xC0000005`). Always use injection-free kernel/ETW collection (`--trace=wddm --sample=process-tree --cpuctxsw=process-tree --gpu-metrics-devices=all` via an Admin shell), Tracy (`larp-tracy`, compiled-in), or built-in `CardTimes`.
- **Clean Workspace & Git Hygiene:** Put scratch scripts outside git; write benchmark/profile outputs under `C:\projects\GTAVI CL\runs\`. Commit per Tier-1 phase and create a local annotated tag + packaged release via `Finish-Handoff.cmd` when completing a larger port/handoff `.md`; never `git push` to remote unless explicitly asked.
