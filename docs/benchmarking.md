# Deterministic Benchmarking & VIper Framework Integration

> **Attribution (GPL-3.0 Section 7(b)):** ButterCream's in-process `.viper` linker
> (`crates/viper-link/`) and benchmark director (`tools/viper-bench/`) are built on the
> vendored **VIper Framework v0.3.12** SDK (`third-party/viper/`, `viper-community/viper`,
> `GPL-3.0-or-later`). The in-process PE parser / section linker and several build-1.0.2.1
> script-command hashes and ped-outfit sites/methods retain attribution to **KLVS and Z-ROX**.
> See [CREDITS.md](../CREDITS.md) and [NOTICE-ZROX.md](../NOTICE-ZROX.md).

## Overview

ButterCream ships a **pure-Rust, zero-default-overhead in-process `.viper` linker** that
enables deterministic multi-scene benchmarking (`viper_bench.dll`) with **zero impact when
disabled**:

- **Default gameplay (`LARP_BENCH` unset):** `viper_load::requested()` returns `false`.
  Zero VA reservations, zero allocations, and zero code patches occur.
- **Deterministic benchmark tour (`LARP_BENCH=<tour>`):** Maps `BenchShare` at
  `0x5A52_4F59_0000`, links freestanding `#![no_std]` `viper_bench.dll` into a `+2 GiB`
  RWX region above the game image, hooks `0x01BA_E8B0` (plus the per-frame
  `camManager::PreUpdate` glide hook at `0x0073_7734`), and automatically sets
  `VIPER_OFF=1` so user mods never pollute benchmark timings.

## Running a Deterministic Tour

1. Build `viper_bench.dll` once (staged into `target\{release,diag,tracy,fast-rel,diag-fast}\viper\`):
   ```powershell
   .\scripts\build-viper-bench.ps1
   ```
2. Run a tour with `Play-ButterCreme-Bench.cmd` (or `Play-ButterCreme-Bench-Diag.cmd`), or
   directly through `scripts\bench\buttercreme-bench.ps1`:
   - `Tour-Explosion` (`scripts\bench\tours\explosion.txt`): stress benchmark used across Tier 1/2/3.
   - `standard.txt`, `smoke.txt`, `city.txt`, `street_city.txt`.
3. Outputs are written to `C:\projects\GTAVI CL\runs\buttercreme-bench\<run>\` (`phases.json`
   `tour-v1` schema, `summary.json`, `report.md`, and frame-time CSV).

### Environment Variables
- `LARP_BENCH=<tour name or path>` — enables `viper_bench.dll` and `BenchShare`.
- `LARP_BENCH_DLL=<path>` — overrides the default `<exe_dir>\viper\viper_bench.dll` path.
- `LARP_BENCH_PHASES_OUT=<path>` — overrides output location for `phases.json`.
- `LARP_BENCH_AUTO_EXIT=1` — flushes CSV, PSO cache, and screenshots, then exits on `TourComplete`.
- `LARP_BENCH_PROFILE_SCENE=<scene_id|*>` — auto-triggers built-in `F11` capture during `SteadyHold`.

## Player Trainers & Mods (`VIper Framework`)

For free-roam gameplay trainers, install **VIper Framework + VIper Trainer (`F4` / `M` /
`View + D-pad down`)** directly from **ButterCream Launcher Tab 4 (Mods)**:

- Open-source, actively maintained (`viper-community/viper`, `GPL-3.0-or-later`).
- Portable inside the launcher folder with `VIPER_OFFLINE=1` privacy defaults (base game files untouched).
- ButterCream automatically activates surgical v0.3.12 compatibility (`6` cold recomp detours +
  `6` TLS signature thunks) only when `viper_asi.dll` actually loads (`0%` default cost).
- Legacy `LARP_ZROX` / `Play-ButterCreme-ZROX.cmd` has been retired in favor of VIper.
