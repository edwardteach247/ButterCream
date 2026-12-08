# Deterministic Benchmarking & Opt-In Z-ROX Integration

> **Attribution (GPL-3.0 Section 7(b)):** ButterCreme's in-process `.zrox` linker (`crates/zrox-link/`),
> benchmark director (`tools/zrox-bench/`), and opt-in trainer loader (`apps/larp/src/zrox_load.rs`)
> are built on **KLVS and Z-ROX** (`GPL-3.0-or-later`). See [NOTICE-ZROX.md](../NOTICE-ZROX.md).

## Overview

ButterCreme ships a **pure-Rust, zero-default-overhead in-process `.zrox` linker** that enables
deterministic multi-scene benchmarking (`zrox_bench.dll`) and optional opt-in free-roam trainer
loading (`LARP_ZROX=1`) with **zero impact when disabled**:

- **Default gameplay (`LARP_BENCH` and `LARP_ZROX` unset):** `zrox_load::requested()` returns `false`.
  Zero VA probes, zero allocations, zero patches, and `BenchShare` is never mapped (`bench_ipc::on_frame_end`
  executes a single relaxed atomic load).
- **Deterministic benchmark tour (`LARP_BENCH=<tour>`):** Maps `BenchShare` at `0x5A52_4F59_0000`,
  links freestanding `no_std` `zrox_bench.dll` into a ±2 GiB RWX region above the game image,
  and executes fixed-weather, frozen-clock, framerate-independent 360° script-camera scenes with exact
  per-frame `mono_unix_ms()` phase alignment (`phases.json` `schema: "tour-v1"`).

## Quick Start (Deterministic Benchmark)

1. Build `zrox_bench.dll` once (staged automatically into `target\{release,diag,tracy}\zrox\`):
   ```powershell
   .\scripts\build-zrox-bench.ps1
   ```
2. Run a deterministic tour via launcher or PowerShell:
   ```powershell
   .\Play-ButterCreme-Bench.cmd
   # Or directly:
   .\scripts\bench\buttercreme-bench.ps1 -Tour standard -Profile release -Mode maxfps -Cycle 1 -Label my-test
   ```
3. **Warm-up pass rule:** Always run one warm-up pass if visiting new map locations so PSO/shader caches
   are populated. `analyze_run.py` flags any scene with `making_pso > 0` as `COLD CACHE` in `report.md`.

## Tour Format (`scripts/bench/tours/*.txt`)

Pipe-delimited plain text (parsed allocation-free in `no_std`):

```ini
# id | x,y,z (or CURRENT / REL:dx,dy,dz) | heading_deg | HH:MM | weather_hex | rain | clear | traffic | parked | burst_s | settle_s | steady_s | pan_s | cam_fov | cam_dz | cam_mode
```

## Opt-In Z-ROX Trainer (`LARP_ZROX=1`)

Place a user-supplied `zrox_trainer.dll` in `target\release\zrox\` (or set `LARP_ZROX_DLL=<path>`) and
launch `Play-ButterCreme-ZROX.cmd`. ButterCreme automatically:
- Maps `menu_share` (`0x5A52_4F58_0000`, implicitly enabling `LARP_TRAINER=1`).
- Embeds a ButterCreme-safe `zrox.toml` keeping `F7` (First Person), `F9` (Perf Overlay), and `F10`
  (Settings Menu) unbound in Z-ROX.
- Pre-seeds `sw.game_priority = 0` when no trainer store file exists so ButterCreme retains priority control.
- Tags crash logs with `zrox_mode=trainer`.

> **Tip:** Close ButterCreme's `F10` menu before opening Z-ROX's `F4` menu (and vice versa) so mouse capture
> does not compete between menus.
