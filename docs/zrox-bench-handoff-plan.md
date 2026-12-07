# ButterCreme Native Benchmark & Z-ROX Integration — Engineering Handoff Plan

> **Scope:** Architectural blueprint for integrating a zero-default-overhead in-process Z-ROX mod loader into ButterCreme (`larp.exe`), shipping a native Tier-3 benchmark director (`zrox_bench.dll`), and supporting the full Z-ROX trainer (`zrox_trainer.dll`) cleanly as an **opt-in / drop-in** mode.
>
> **License & Attribution (Mandatory):** Both ButterCreme and Z-ROX are **GPL-3.0-or-later**. Z-ROX carries an explicit GPL-3.0 Section 7(b) attribution notice ([`Z-ROX/Source/loader/crates/zrox-inject/NOTICE.md`](../../Z-ROX/Source/loader/crates/zrox-inject/NOTICE.md)). Any crate, binary, doc, or runtime banner reusing Z-ROX code, RVAs, tables, or methods **must preserve the notice and visibly credit "KLVS and Z-ROX"**.

---

## 1. Design Goals & Non-Goals

### Goals
1. **Zero overhead when unused (`0.00 ms`):** Plain `Play-ButterCreme*.cmd` runs never allocate a `.zrox` section, never patch `CHEAT_PROCESS_PAD_INPUT`, and never map trainer/bench IPC pages.
2. **True Tier-3 native benchmarking (`<0.05 ms` overhead):** Built-in `zrox_bench.dll` gives every ButterCreme user/tester deterministic, multi-location, locked-time, locked-weather, scripted-camera benchmarking without external `Z-ROX.exe` injection, manual save juggling, or trainer bloat.
3. **Exact host ↔ guest telemetry sync:** Share a 4 KiB atomic IPC page (`BenchShare` at `0x5A52_4F59_0000`) between `larp.exe` and `zrox_bench.dll` so ButterCreme stamps every scene/phase transition using the exact same `mono_unix_ms()` clock as `LARP_FRAME_TIMES_FILE` (`frame_times.csv`).
4. **Clean opt-in Z-ROX trainer:** Users who want the full Z-ROX mod menu can drop `zrox_trainer.dll` into `bin\zrox\` (or run `Play-ButterCreme-ZROX.cmd`) with automatic `LARP_TRAINER=1` controller hold, ButterCreme-safe keybinds (`F7`/`F9`/`F10` unbound), `sw.game_priority = 0`, and explicit crash-log tagging.
5. **Warm PSO/shader cache preservation:** Never mutate `original` PE bytes before `larp_loader::prepare(&original)` so the `blake3` build hash (`b99f876b74d4a77f...`) and existing DXIL/PSO caches remain 100% valid.

### Explicit Non-Goals
- **Do NOT enable the full Z-ROX trainer by default.** Its background timers (`330 ms`/`1 s`/`5 s`), delayed scans (`lists.rs` at ~12 s, `customise.rs` 52k parts scan at t+30 s), default `Above normal` priority hijack (`priority.rs`), `safety.rs` ped-health detour, and experimental `[built]`/`[not working]` patches would compromise ButterCreme's performance baseline and pollute crash reports.
- **Do NOT vendor the full Z-ROX trainer source tree into ButterCreme.** Keep ButterCreme's public repo lean, maintainable against upstream Z-ROX updates, and free of Z-ROX's unrelated adult/wardrobe/body-shape assets.
- **Do NOT measure FPS via Z-ROX's subtitle readout (`readout.rs`).** Z-ROX directs the world; ButterCreme measures performance (`LARP_FRAME_TIMES_FILE`, `LARP_HITCH_MS`, `LARP_CARD_TIMES=1`, `nvidia-smi`).

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    A["larp.exe run game_scarlett_master.exe --execute"] --> B["Read original PE bytes"]
    B --> C["larp_loader::prepare(&original) -> blake3 hash & build ID"]
    C --> D["larp_loader::load + bind_imports + ButterCreme hooks"]
    D --> E{"Mod Mode Check"}

    E -- "Default (neither set)" --> F["No-op: 0 bytes patched, 0.00 ms overhead"]
    E -- "LARP_BENCH set (takes precedence)" --> G["Map BenchShare IPC page (0x5A52_4F59_0000)<br/>In-process link zrox_bench.dll via zrox_load.rs"]
    E -- "LARP_ZROX=1 (opt-in trainer)" --> H["Auto-enable LARP_TRAINER=1 (0x5A52_4F58_0000)<br/>In-process link zrox_trainer.dll + safe zrox.toml"]

    F --> I["image.spawn_main()"]
    G --> I
    H --> I

    I --> J["Title runs; 0x01BA_E8B0 calls active .zrox hook (~30 Hz)"]
    G -. "Atomic phase_seq + pool_stats" .-> K["larp_gpu::hitch frame_end() stamps exact mono_unix_ms()"]
    K --> L["frame_times.csv + phases.json + buttercreme.log"]
    L --> M["scripts/bench/analyze_run.py -> per-scene report.md & cycle_ledger.md"]
```

### Mode Precedence & Mutual Exclusion
| Priority | Trigger | Loaded Mod | Shared Pages | Process Priority | Crash Log Tag |
|---|---|---|---|---|---|
| 1 (Highest) | `LARP_BENCH=<tour_or_preset>` or `larp.exe bench` | `zrox_bench.dll` (**never** loads `zrox_trainer.dll`) | `BenchShare` (`0x5A52_4F59_0000`) | Untouched (ButterCreme native) | `zrox_mode=bench` |
| 2 | `LARP_ZROX=1` (or `LARP_ZROX_DLL=<path>`) | `zrox_trainer.dll` (drop-in) | `menu_share` (`0x5A52_4F58_0000`) auto-enabled | `sw.game_priority = 0` default | `zrox_mode=trainer (unsupported for perf/crash baselines)` |
| 3 (Default) | Neither set | None | None (unless user sets `LARP_TRAINER=1` for external `Z-ROX.exe`) | Untouched | `zrox_mode=off` |

---

## 3. Component-by-Component Implementation Spec

### Component A — Minimal In-Process Linker (`apps/larp/src/zrox_load.rs`)

**Where to hook in [`apps/larp/src/run.rs`](../apps/larp/src/run.rs):**
- **CRITICAL ORDERING NOTE:** Currently [`apps/larp/src/run.rs`](../apps/larp/src/run.rs#L199) calls `drop(original);` on line 199 (right after resolution hooks) to free the 114.7 MB raw exe buffer before spawning the title.
- Keep `original` alive (only when `zrox_load::requested()` is `true`, otherwise `drop(original)` immediately at line 199 as today!) until right after `larp_hle::vehicle::install(&hash, image.base())` (~line 253) and **immediately before `image.spawn_main(...)`** (~line 266), then drop `original` right after linking so zero extra RAM stays resident during gameplay.

**Why right before `spawn_main()`:**
- Every title DLL is loaded and every IAT slot in `game_scarlett_master.exe` is already bound (`image.bind_imports(...)` ran at line 128).
- Zero title threads have started yet, so **no `SuspendThread` / `OpenProcess` / thread-context scanning is needed**.
- Every ButterCreme hook (`first_person`, `mousehook`, `mapmouse`, `vehicle`, `pieces`, `stream_pager`) is already placed, so `zrox-patch` verifies against `original` and our live patch check verifies `hook_old` bytes at `image.base() + 0x01BA_E8B0` haven't been touched by any ButterCreme hook.

**Linking steps inside `zrox_load::install(&original, image.base(), image.info().size_of_image, mode)`:**
1. **Build guard:** Confirm `hash == "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"` (retail Xbox Series `1.0.2.1`, `TIMESTAMP = 0x6AF7_83D4`, `SIZE_OF_IMAGE = 0x0B06_D000`). On mismatch, log warning and skip cleanly without aborting launch.
2. **Resolve mod DLL & config:**
   - **Bench mode:** Load `zrox_bench.dll` from `<exe_dir>\zrox\zrox_bench.dll` (or embedded via `include_bytes!` behind a Cargo feature `embed-bench`). Embed minimal `zrox.toml` (`log_file = true`, `model_wait_ms = 5000`, zero keybindings).
   - **Trainer mode:** Search `LARP_ZROX_DLL`, `<exe_dir>\zrox\zrox_trainer.dll`, `<larp_root>\zrox\zrox_trainer.dll`, `%LOCALAPPDATA%\larp\zrox\zrox_trainer.dll`. Embed ButterCreme-safe default `zrox.toml` (see Component E). Pass `mod.release_folder` pointing to `<larp_root>\zrox` (or `<exe_dir>\zrox`) so Z-ROX's `Data\` folder stays cleanly self-contained.
3. **Reuse `zrox-patch` (pure Rust, zero Win32 injection code):**
   - Bring in `zrox-layout`, `zrox-patch`, and `zrox-rt::config` from `Z-ROX/Source/loader/crates/` (or add them under `crates/zrox-link/` with full GPL-3.0 + `KLVS and Z-ROX` attribution).
   - First pass: `let first = zrox_patch::patch_mods_at(&original, &inputs, &SUPPORTED, None)?;` to learn `section.len()`.
   - Allocate RWX memory within ±2 GiB of `image.base()` using `VirtualAlloc` (scan upward from `(image.base() + size_of_image)` aligned to 64 KiB, fallback scanning downward from `image.base()` — identical range math to `zrox-inject/src/main.rs::place()`).
   - Compute `rva = (alloc_addr - image.base()) as u32` (note: if allocated below `image.base()`, verify signed 32-bit `jmp rel32` reachability or restrict to above `image.base()` as `zrox-patch`'s `section_rva: u32` expects `alloc >= image.base()`).
   - If `rva != first.section_rva`, re-run `zrox_patch::patch_mods_at(&original, &inputs, &SUPPORTED, Some(rva))` so internal relative displacements match the actual allocation offset.
   - Rebase every RVA in `report.new_relocs` by `delta = (image.base() as i64).wrapping_sub(pe.image_base as i64)` (same math as `zrox-inject::inject()`).
   - Copy `.zrox` section bytes into `alloc_addr` and call `FlushInstructionCache`.
4. **Install the single 7-byte prologue detour:**
   - Verify live bytes at `image.base() + report.hook_site` (`0x01BA_E8B0`) equal `hook_old` (7 bytes: `56 57 53 48 83 ec 30`).
   - Write `hook_new` via `larp_loader::patch(image.base() + report.hook_site as usize, &hook_old, &hook_new)`!
   - Call `FlushInstructionCache`.
5. **Drop `original`** immediately after `zrox_load::install` returns.

> **Verification Checkpoint:** Verify `larp_loader::crash` stack traces / crash header include `zrox_mode` so any crash report immediately reveals whether `off`, `bench`, or `trainer` was active.

---

### Component B — Host ↔ Guest Benchmark IPC Page (`BenchShare`)

Model directly after ButterCreme's existing `menu_share` page in [`crates/larp-hle/src/modules/gameinput.rs`](../crates/larp-hle/src/modules/gameinput.rs#L2069-L2130).

- **Fixed Address:** `0x5A52_4F59_0000` (immediately adjacent to `0x5A52_4F58_0000`, 64 KiB aligned, 1 committed 4 KiB `PAGE_READWRITE` page mapped only when `LARP_BENCH` is active).
- **Magic / ABI Version:** `MAGIC = 0x4243_424D` (`"BCBM"`), `VERSION = 1`.

```rust
#[repr(C)]
pub struct BenchShare {
    pub magic: AtomicU32,          // 0x4243_424D ("BCBM")
    pub version: AtomicU32,        // 1
    pub heartbeat: AtomicU32,      // incremented by zrox_bench every hook step
    pub phase_seq: AtomicU32,      // bumped monotonically on every state transition (Release)

    // Current scene & phase (written before bumping phase_seq)
    pub scene_index: AtomicU32,    // 0..N-1
    pub scene_count: AtomicU32,    // total scenes in tour
    pub phase: AtomicU32,          // BenchPhase repr(u32)
    pub flags: AtomicU32,          // bit 0: ground_loaded, bit 1: clock_frozen, bit 2: cam_active

    // Scene equivalence & diagnostic telemetry (updated at phase boundaries)
    pub ped_count: AtomicU32,
    pub ped_cap: AtomicU32,
    pub veh_count: AtomicU32,
    pub veh_cap: AtomicU32,
    pub obj_count: AtomicU32,
    pub obj_cap: AtomicU32,
    pub clock_hm: AtomicU32,       // (hour << 8) | minute
    pub weather_hash: AtomicU32,
    pub pos_x_bits: AtomicU32,     // f32::to_bits()
    pub pos_y_bits: AtomicU32,
    pub pos_z_bits: AtomicU32,
    pub hook_mean_us: AtomicU32,   // self-profiled mean hook overhead (us)
    pub hook_max_us: AtomicU32,    // self-profiled max hook overhead (us)

    // Host -> Guest commands
    pub host_cmd: AtomicU32,       // 0=none, 1=start_tour, 2=abort
    pub host_ready: AtomicU32,     // set to 1 by larp.exe once world draws >= threshold & prewarm done

    // UTF-8 null-terminated scene label (up to 64 bytes) & tour file path (up to 512 bytes)
    pub scene_id: [u8; 64],
    pub tour_path: [u8; 512],
}
```

```rust
#[repr(u32)]
pub enum BenchPhase {
    Idle = 0,
    WaitingForWorld = 1,
    SetupEnv = 2,
    Teleporting = 3,       // moving + waiting for raycast(MAP) ground confirmation
    StreamingBurst = 4,    // post-TP streaming shock window (e.g. 8 s)
    Settle = 5,            // brief stabilization buffer before steady measurement (e.g. 2 s)
    SteadyHold = 6,        // fixed script camera steady-state measurement (e.g. 20 s)
    CameraPan = 7,         // deterministic linear 360° pan or glide (e.g. 15 s)
    TourComplete = 8,      // all scenes done; larp.exe flushes CSV & triggers clean exit
    Error = 9,
}
```

**Host-side phase recorder (`crates/larp-gpu/src/hitch.rs`):**
- On every `frame_end()`, if `BenchShare` is mapped, perform **one** `AtomicU32::load(Ordering::Acquire)` on `phase_seq`.
- Only when `seq != last_seq` (a handful of times per minute!): record `{ unix_ms: now_unix_ms, scene_index, scene_id, phase, ped_count, veh_count, obj_count, clock_hm, weather_hash, pos, hook_mean_us, hook_max_us }` into an in-memory `Vec<PhaseEvent>`.
- On `TourComplete` (or process exit), write `phases.json` beside `LARP_FRAME_TIMES_FILE` and optionally signal clean window close (`WM_CLOSE`) when `LARP_BENCH_AUTO_EXIT=1`.
- **Result:** Zero polling threads, zero disk I/O during measurement, exact frame-level `mono_unix_ms()` alignment with `frame_times.csv`.

---

### Component C — Minimal `zrox_bench.dll` Mod (`crates/zrox-bench` / separate Cargo workspace)

Because Z-ROX mods compile as freestanding `no_std` Windows `cdylib` DLLs with `rust-lld` and `/NOENTRY /NODEFAULTLIB /DYNAMICBASE` (matching [`Z-ROX/Source/base/mods/examples/trainer/.cargo/config.toml`](../../Z-ROX/Source/base/mods/examples/trainer/.cargo/config.toml)), keep `zrox-bench` as a small standalone Cargo package under `tools/zrox-bench/` (not a member of ButterCreme's `std` workspace) with a build helper script (`scripts/build-zrox-bench.ps1`).

**Only link what benchmarking actually needs from `crates/zrox`:**
- `Game::set_clock`, `freeze_clock`, `is_clock_frozen`, `clock`, `set_weather`, `set_rain_level` ([`world.rs`](../../Z-ROX/Source/base/crates/zrox/src/world.rs))
- `Game::create_camera`, `Camera::set_view`, `Camera::look_at`, `Game::move_camera`, `Game::blend_cameras`, `Game::render_cameras`, `Game::stop_rendering_cameras`, `Camera::destroy` ([`camera.rs`](../../Z-ROX/Source/base/crates/zrox/src/camera.rs))
- `Game::set_streaming_focus`, `Game::request_collision_at`, `Game::raycast(Hits::MAP)` ([`streaming.rs`](../../Z-ROX/Source/base/crates/zrox/src/streaming.rs), [`query.rs`](../../Z-ROX/Source/base/crates/zrox/src/query.rs))
- `Player::teleport`, `set_heading`, `set_velocity`, `clear_tasks`, `set_invincible`, `never_wanted`, `set_ignored_by_everyone`, `set_traffic_density`, `set_parked_vehicle_density`, `clear_area` ([`game.rs`](../../Z-ROX/Source/overlay/crates/zrox/src/game.rs))
- `SET_ENTITY_COORDS` fallback for escaping interiors (ported from [`more.rs`](../../Z-ROX/Source/overlay/mods/examples/trainer/src/more.rs#L428-L431))
- `Game::pool_stats()` + `Game::profile()` ([`profile.rs`](../../Z-ROX/Source/base/crates/zrox/src/profile.rs))

**Explicitly excluded from `zrox_bench.dll`:**
- No Scaleform `menu.gfx` loading, no `input_gate.rs`, no `cursor_filter.rs`, no `mouse_menu.rs`, no `esp`, no `customise.rs` 52k library scan, no `lists.rs` menu walk, no `learn_outfits`, no `priority.rs` priority change, no `safety.rs` detour, no `backup.rs` save zipping.

**Per-Scene Execution State Machine (in `zrox_bench.dll`):**
1. **Wait for host ready:** Do nothing until `BenchShare.host_ready == 1` AND `g.player().is_ok()` (guarantees shader prewarm + title screen press + world load are 100% done).
2. **Parse tour config:** Read simple line-based `tour.txt` from `BenchShare.tour_path` (lightweight `no_std` parser — zero `serde` bloat!). Example format:
   ```ini
   # id | x,y,z | heading_deg | HH:MM | weather_hex | rain | clear | traffic | parked | burst_s | settle_s | steady_s | pan_s | cam_fov | cam_dz | cam_mode
   vice_beach_noon | 1234.5,-678.9,12.3 | 90.0 | 12:00 | 0x36A83D84 | -1 | 1 | 0.5 | 0.5 | 8 | 3 | 20 | 15 | 55.0 | 2.5 | pan360
   downtown_rain_night | ... | 180.0 | 23:30 | 0xC989B7CA | 1.0 | 0 | 1.0 | 1.0 | 8 | 3 | 20 | 15 | 55.0 | 2.5 | pan360
   ```
   *(Note: Capture exact coordinates in-game using the Coordinate Scout workflow — never hardcode unverified coordinates.)*
3. **For each scene:**
   - **Phase `SetupEnv`:**
     - `me.set_invincible(true)`, `me.never_wanted(true)`, `me.set_ignored_by_everyone(true)`.
     - `g.set_clock(h, m)` + `g.freeze_clock(true)` (and re-pin every 500 ms throughout the scene, per `freeze.rs`, because the game's stop flag alone can drift).
     - `g.set_weather(weather_hash)` + `g.set_rain_level(rain)` (if `rain >= 0.0` else `None`).
     - `g.set_traffic_density(traffic)` + `g.set_parked_vehicle_density(parked)`.
     - If `clear == 1`: single-shot `g.clear_area(150.0)` (do **not** run a 1 s repeating clear loop during measurement!).
   - **Phase `Teleporting`:**
     - `g.set_streaming_focus(Some(pos), 5000)` + `g.request_collision_at(pos)`.
     - Clear player tasks, teleport player (or vehicle) to `pos` + `heading`, zero velocity.
     - Poll every 100 ms: if snapped back >5 m after 300 ms, call `SET_ENTITY_COORDS` (escapes interiors); stop waiting once `g.raycast(pos + (0,0,1.5), pos - (0,0,3.0), Hits::MAP, None)` returns `Ok(Some(_))` and player is within 5 m (minimum 2 s, max 10 s timeout). Clear streaming focus back to `None`.
   - **Phase `StreamingBurst` (`burst_s`):**
     - Immediately create fixed script camera at `pos + (0, 0, cam_dz)` looking along `heading` (`fov = cam_fov`), `g.render_cameras(&cam, 0)`.
     - Hold for `burst_s` (default `8 s`) to measure post-teleport DirectStorage / BCPack / `texheap` / PSO burst recovery.
   - **Phase `Settle` (`settle_s`):**
     - Hold `settle_s` (default `3 s`) un-scored buffer so tail streaming noise doesn't contaminate steady-state numbers.
   - **Phase `SteadyHold` (`steady_s`):**
     - Snapshot `g.pool_stats()` into `BenchShare`.
     - Hold camera completely still for `steady_s` (default `20 s`). Only work running in hook: 500 ms clock pin check.
   - **Phase `CameraPan` (`pan_s`):**
     - Smooth, deterministic 360° yaw rotation (computed directly from `elapsed_ms / (pan_s * 1000.0) * TAU` — 100% framerate-independent!) or `blend_cameras` linear flyover between two waypoints.
     - Destroy script camera (`g.stop_rendering_cameras(0); cam.destroy();`) at end of scene.
4. **Phase `TourComplete`:**
   - Write self-profiler `mean_us` / `max_us` into `BenchShare`, unfreeze clock / restore player flags, bump `phase_seq` with `BenchPhase::TourComplete`.

**Target Benchmark Scene Suite (5–6 Scouted Spots):**
Capture exact `(x, y, z, heading)` on a clean free-roam save using Z-ROX's `Position and FPS` readout for a balanced workload mix:
1. **Dense Urban Noon (Clear, `12:00`, `CLEAR`)** — High draw-call count, CPU command-list recording, shadow cascades, building LODs.
2. **Wet Neon Night (Heavy Rain, `23:30`, `HEAVY_RAIN` + `rain=1.0`)** — Worst-case GPU RT reflections, dynamic artificial lighting, rain particles, wet specular surfaces.
3. **Beach / Ocean Horizon (Golden Hour, `17:30`, `SUNNY`)** — Water shaders (`WaterTarget`), long grazing RT shadows, wide draw distance.
4. **Foliage / Swamp / Overcast (`09:00`, `FOG` or `OVERCAST`)** — Alpha-tested foliage overdraw + volumetric fog passes.
5. **High-Traffic Intersection (`14:00`, `CLOUDS`, traffic `1.0`, no clear)** — Live AI/physics/animation + vehicle BVH updates.
6. **Optional: Fast Aerial Streaming Flyover (`12:00`, `CLEAR`)** — Sustained high-speed `cam` glide / `fly` across city blocks to stress DirectStorage `IoRing v3` + BCPack + `texheap` prewarming.

---

### Component D — Harness & Analyzer Upgrades (`buttercreme-bench.ps1` + `analyze_run.py`)

1. **`scripts/bench/buttercreme-bench.ps1`:**
   - Add `-Tour <name>` (e.g. `-Tour standard`, pointing to `scripts/bench/tours/standard.txt`).
   - When `-Tour` is specified:
     - Set `LARP_BENCH=<tour_path>`, `LARP_BENCH_PHASES_OUT=<runDir>\phases.json`, `LARP_BENCH_AUTO_EXIT=1`, `LARP_SKIP_INTRO=1`, `LARP_SKIP_BINK=1` (speeds up boot cleanly).
     - Boot `larp.exe` and wait for world entry (`draws >= worldDraws`, `making == 0`) using the existing `LARP_PAD_FILE` `A`-press loop.
     - Once world entered (or directly inside `larp.exe` once `WORLD_FRAMES >= 30` and `making == 0`!), `BenchShare.host_ready` flips to `1` and `zrox_bench.dll` runs the entire tour hands-free.
     - PowerShell just polls `Sample-Process` + `nvidia-smi` until `larp.exe` exits cleanly on `TourComplete`, then invokes `analyze_run.py`.
   - Keep existing `-Preset counselor-5m` / `-Preset mandy-chaos` paths 100% unchanged for historical baseline continuity!

2. **`scripts/bench/analyze_run.py`:**
   - Detect `"schema": "tour-v1"` (presence of `"scenes"` array in `phases.json`) vs legacy `"stand_start_ms"`/`"motion_start_ms"`.
   - For tour runs, compute `compute_frame_stats()` and `summarize_hitches()` for:
     - Every scene's `streaming_burst`, `steady_hold`, and `camera_pan` phases individually.
     - Aggregate rollups: **All Steady Combined**, **All Pan Combined**, **All Streaming Burst Combined**, and **Overall Tour**.
     - **Scene Equivalence Check table:** Print `ped_count`, `veh_count`, `obj_count`, `clock_hm`, `weather_hash`, and `hook_mean_us`/`hook_max_us` per scene (and flag a warning in `report.md` if `hook_mean_us > 100` or if entity counts diverge >25% vs `--baseline-dir`!).
   - Append a clean summary row to `cycle_ledger.md` and `cycle_ledger.json`.

3. **One-Click Tester Launchers (Repo Root):**
   - `Play-ButterCreme-Bench.cmd` — Runs `buttercreme-bench.ps1 -Tour standard -Profile release -Mode 1440p` (or `maxfps`), pauses at end showing `report.md` path.
   - `Play-ButterCreme-Bench-Diag.cmd` — Same with `-Profile diag` (`LARP_CARD_TIMES=1`, full hitch attribution).
   - `Play-ButterCreme-ZROX.cmd` — Optional opt-in free-roam launcher setting `LARP_ZROX=1` (auto-enables `LARP_TRAINER=1`).

---

### Component E — Opt-In Full Z-ROX Trainer Safety Profile

When `LARP_ZROX=1` loads a user-supplied `zrox\zrox_trainer.dll`:
1. **Auto-map `menu_share` (`0x5A52_4F58_0000`):** Treat `LARP_ZROX=1` as implicitly enabling `LARP_TRAINER=1` inside [`crates/larp-hle/src/modules/mod.rs`](../crates/larp-hle/src/modules/mod.rs#L66-L71).
2. **ButterCreme-safe default embedded `zrox.toml`:**
   ```toml
   [zrox]
   log_file = true
   model_wait_ms = 5000

   [keys]
   menu = "F4"
   spawn_vehicle = "F5"
   give_weapons = "F6"
   clear_wanted = "none"       # Avoids ButterCreme F7 (First Person)
   never_wanted = "F8"
   invincible = "none"         # Avoids ButterCreme F9 (Perf Overlay)
   spawn_companion = "none"    # Avoids ButterCreme F10 (Settings Menu)
   spawn_prop = "F11"
   inspect = "F12"
   look = "Shift+F12"
   ```
3. **Priority & UX safeguards:**
   - Pre-seed `Data\store.txt` (if absent) with `sw.game_priority = 0` so Z-ROX does not override ButterCreme's thread/process priority management.
   - Note in docs/UI: close `F10` before opening `F4` (and vice versa) so Raw Input mouse capture and Z-ROX's `mouse_menu.rs` cursor filter don't compete for focus.
   - Print a loud startup banner line:
     `zrox           OPT-IN TRAINER LOADED (KLVS and Z-ROX) — F4 opens menu; disable for perf/crash reports`

---

## 4. Phased Implementation Roadmap & Acceptance Criteria

| Phase | Deliverable | Files Touched / Created | Exit / Verification Criteria |
|---|---|---|---|
| **M1: In-Process Loader** | Pure-Rust in-process `.zrox` linker in `larp.exe` | `crates/zrox-link/` (from `zrox-patch` + `zrox-layout`), `apps/larp/src/zrox_load.rs`, `apps/larp/src/run.rs`, `apps/larp/Cargo.toml` | `cargo test` passes; plain `larp.exe` (`LARP_BENCH` & `LARP_ZROX` unset) does 0 allocations/patches; `LARP_ZROX=1` loads `zrox_trainer.dll` cleanly without `Z-ROX.exe` and opens menu on `F4` without `F9`/`F10` collision. |
| **M2: `BenchShare` IPC & Host Phase Logger** | Shared page at `0x5A52_4F59_0000` + `frame_end()` phase stamper | `crates/larp-hle/src/bench_ipc.rs`, `crates/larp-gpu/src/hitch.rs`, `apps/larp/src/run.rs` | Unit test verifies atomic sequence transitions; `phases.json` written with exact `mono_unix_ms()` matching `frame_times.csv`. |
| **M3: `zrox_bench.dll` Director** | Freestanding `no_std` benchmark mod + build script | `tools/zrox-bench/` (`Cargo.toml`, `.cargo/config.toml`, `src/lib.rs`, `src/tour.rs`, `src/teleport.rs`, `src/camera.rs`), `scripts/build-zrox-bench.ps1` | Builds cleanly with `rust-lld`; runs a 2-scene smoke tour end-to-end; `Game::profile` confirms hook `mean_us < 50`, `max_us < 500`; camera pan is pixel-identical across two back-to-back runs. |
| **M4: Scouted Tour + Analyzer + Launchers** | 5-scene tour preset, `analyze_run.py` tour schema, `.cmd` launchers | `scripts/bench/tours/standard.txt`, `scripts/bench/buttercreme-bench.ps1`, `scripts/bench/analyze_run.py`, `Play-ButterCreme-Bench*.cmd`, `Play-ButterCreme-ZROX.cmd` | Two back-to-back warm runs of `Play-ButterCreme-Bench.cmd` reproduce Avg FPS within ±1.5% and report per-scene Burst/Steady/Pan metrics + pool counts. |
| **M5: Purity & Regression Gate** | A/B check vs stock ButterCreme + attribution audit | `README.md`, `docs/environment-variables.md`, `docs/benchmarking-and-zrox.md`, `NOTICE-ZROX.md` | Stock ButterCreme vs `LARP_BENCH=0` shows 0.0% delta on `mandy-chaos`; `KLVS and Z-ROX` credit verified in `README.md`, docs, and runtime banner. |

---

## 5. Key Risks & Mitigations

| Risk | Why It Matters | Mitigation |
|---|---|---|
| **`drop(original)` at `run.rs:199`** | `zrox-patch` reads original PE headers, sections, and IATs from `original`. | Conditionally retain `original` only when `zrox_load::requested()` is true; drop immediately after `zrox_load::install()` before `spawn_main()`. |
| **±2 GiB RWX placement failure** | `jmp rel32` from `0x01BA_E8B0` requires `.zrox` within signed 32-bit range of `image.base()`. | Reserve/probe right above `image.base() + size_of_image` immediately after `larp_loader::load()` (or before DLLs/heaps fragment VA space), then fill bytes right before `spawn_main()`. |
| **Game build updates** | Z-ROX RVAs are pinned to retail build `1.0.2.1` (`0x6AF7_83D4`). | Check both ButterCreme's `blake3` build ID and `zrox-patch::check_game` byte signatures; refuse cleanly with a clear message rather than crashing. |
| **NPC density `0` doesn't hold** | Per Z-ROX [`density.rs`](../../Z-ROX/Source/overlay/mods/examples/trainer/src/density.rs#L173), vehicle caps hold at `0`, but an unknown game writer resets NPC density back to `1.0`. | Use single-shot `clear_area` before `SteadyHold` on static scenes AND always log `ped_count`/`veh_count` from `pool_stats()` in `phases.json` to detect variance automatically. |
| **Cold vs. Warm PSO cache skew** | First visit to a new map spot compiles unseen graphics PSOs, wrecking 1%/0.1% lows. | Document mandatory warm-up pass in tester guide and record `dropped_pso_total` + `making_pso` per scene in `analyze_run.py` (flagging any scene with `making_pso > 0` as "COLD CACHE"). |
| **GPL-3.0 7(b) attribution** | Z-ROX requires visible credit to "KLVS and Z-ROX" for code, tables, addresses, or methods. | Ship `NOTICE-ZROX.md`, add credit line in `README.md`, `docs/benchmarking-and-zrox.md`, and `larp.exe` startup log when `zrox_load` runs. |
