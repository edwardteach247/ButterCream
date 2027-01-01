# ButterCream — Methodology & Native Evaluation

- **HEAD audited:** `ae54b86c` (2026-12-31, `merge opt/ns3-42-rt-jobhdr r8`), `highfps`, in sync with `origin/highfps` (`HEAD..origin/highfps = 0`).
- **Initial sync:** `be37b288` after fast-forwarding 1,556 commits from `356c1f27`; `origin/highfps` advanced a further 75 commits (NS3-4.2 / NS3-9.2 round-trips) during the audit and was re-pulled before this report was written. All counts below are at `ae54b86c` unless stated.
- **Working tree:** clean throughout. No files were edited during the audit; these two reports are the only additions.
- **Companion report:** [`northstarv3-native-and-144hz-report.md`](northstarv3-native-and-144hz-report.md) — assesses NorthStar V3 (NS3) against the expectations set here, and what 144 Hz would additionally require.

## 1. Methodology

### 1.1 Sync procedure

```bash
git fetch origin highfps
git log -n 5 --oneline origin/highfps        # confirm target before pulling
git pull --ff-only origin highfps            # refuse a merge; fast-forward only
git rev-parse HEAD; git rev-list --count HEAD..origin/highfps   # expect 0
```

Per `AGENTS.md` §0: develop on `highfps`, never on stale `main`. Verified consequences:

- `main` (`e7e7ccde`) has **no merge-base** with `highfps`; 934 commits on `main` are divergent.
- 14 local patch branches / `fork/*` duplicates live on the old `main` history, 1,575–1,648 behind `highfps`, including stranded safety fixes (malformed-PE panic in `larp-bolt`, untrusted-capacity `Vec` in `larp-pipeline`, detour disp guard in `larp-loader`).
- Parent-workspace artefacts referenced by `AGENTS.md` (`../runs/agent-board.md`, `../.agents/skills/`) do not exist in this checkout; the audit used only this repo.

### 1.2 Definition of "native"

The user set the definition; the audit applied it literally and refused to treat "runs on PC" as native.

> *Native = the subsystem handles its output directly and elegantly on the host, rather than translating, emulating, or shimming it.*

"Not a full recomp" was treated as a scope constraint, not a loophole: surgical reimplementation of selected functions counts as **transpilation**, not native, even when the replacement code is idiomatic Rust.

### 1.3 Taxonomy (applied per subsystem, not per crate)

| Class | Criterion |
|---|---|
| **NATIVE** | Original code/output executes or is produced directly on the host (x86-64 CPU, D3D12, Win32) with no ISA translation, emulation, or API fake. |
| **TRANSPILATION** | Xbox binary/shader is decoded and re-emitted in host form (GFX10 → DXIL; hot function → Rust). A *native compiler* producing transpiled output is still transpilation. |
| **HLE / SHIM** | The API surface is faked in Rust over host services (threads, files, WASAPI, D3D12 entry points, Xbox Live). |
| **WRAPPER** | Thin Rust over a bundled/external DLL or static C/C++ (DLSS, FSR, libopus, libdeflate, D3D12MA). |
| **GAME-HACK** | Native Rust, but gated to one title build by BLAKE3 hash / RVA / byte-prologue tables. |
| **EMULATION (fallback)** | Software path used only when the native host path is unavailable (mesh VS+GS expansion, software BVH walk, empty TLAS). |

A subsystem may be **HYBRID** (native primary + emulation/shim fallback). Nativeness and *elegance* were scored separately: elegance = direct, fail-closed, well-layered, measurable — native code can be inelegant and vice versa.

### 1.4 Evidence gathering

1. **Inventory pass** — per-crate LOC, `#[test]` counts, file sizes, env-var census (`grep -rhoE 'LARP_[A-Z0-9_]+'`), `unsafe` density, TODO/panic/unwrap counts, CI and toolchain config, git history (authors, dates, churn per file).
2. **Five parallel deep-dives** (research-only subagents, no edits), one per area: shader transpilation; HLE/loader/host; `larp-gpu` D3D12 host; PC-native subsystems (game/formats/input/audio/UI); code-quality metrics. Each returned `file:line` evidence and a per-area verdict.
3. **Spot verification by the main auditor** — re-read the load-bearing claims directly: `crates/larp-loader/src/lib.rs:1-22`, `crates/larp-shader/src/emit/dxc_opt.rs:1-10`, `crates/larp-gpu/src/lib.rs:4-8`, `crates/larp-hle/src/lib.rs:5-24`, plus git counts above. Where subagent numbers differed slightly (e.g. `larp-gpu` 657,808 vs 662,302 LOC), the discrepancy is HEAD drift between `be37b288` and `ae54b86c`; the `ae54b86c` figures in §2 govern.
4. **NorthStar V3 pass** — see companion report. Headline finding: there is **no standalone plan document**; the plan was reconstructed from 455 NS3-tagged commits, `CREDITS.md:71,77`, `scripts/finish-handoff.ps1:13-15`, and `shaders/replace/README.md:3-7`.

### 1.5 What was *not* verified (limitations)

- **No build, test, or run.** This host has no `cargo`/`rustc`; `rust-toolchain.toml` pins only `x86_64-pc-windows-msvc` and `.cargo/config.toml` is Windows-only. Workspace-wide `cargo test` is therefore not runnable here (several crates have unconditional `windows*` dependencies). All findings are static.
- **No game files, GPU, or Windows host.** README performance tables are **project claims**, quoted as claims only. No FPS, hitch, or shader-cache figure in this report was measured.
- **No live profiling.** Stage-0 counters (`hits > 0, fallback == 0`), `CardTimes`, `uprof`/`etw` — the mechanisms `AGENTS.md` §1 requires before judging any switch — are not available on this host. Performance ratings are therefore architecture judgments, not measurements.
- **Tests were counted, not run.** `#[test]` density is evidence of intent, not of passing tests.

### 1.6 Scoring rubric

Each dimension is scored 1–10 against an explicit ideal:

- **Architecture/layering** — crate boundaries, pure vs impure separation, single-responsibility files.
- **Shader compiler** — correctness surface, fallback discipline, generality vs per-title patching.
- **CPU execution model** — directness of native execution, loader safety.
- **GPU host translation** — directness of D3D12 emission, state-remapping complexity.
- **HLE completeness** — breadth and honesty of the Xbox API surface.
- **PC-native features** — directness of input/audio/UI, vendor dependence.
- **Maintainability** — file sizes, flag sprawl, duplication, churn concentration.
- **Safety** — `unsafe` discipline, checked arithmetic, guards on untrusted input.
- **Testing/CI** — coverage breadth, integration tests, enforced gates.
- **Portability/generality** — Windows-only, single-title dependence.

## 2. Inventory at `ae54b86c`

| Crate | LOC | `#[test]` | Crate | LOC | `#[test]` |
|---|---:|---:|---|---:|---:|
| `larp-gpu` | 662,302 | ~3,004 | `larp-hle` | 143,178 | ~925 |
| `larp-shader` | 281,389 | ~1,078 | `apps/larp` | 89,174 | ~521 |
| `larp-formats` | 18,167 | 91 | `larp-loader` | 25,284 | 137 |
| `larp-recomp` | 27,505 | 109 | `larp-game` | 15,255 | 104 |
| `larp-native` | 11,976 | 148 | `larp-rendergraph` | 11,283 | 38 |
| `larp-titledb` | 8,344 | 48 | `larp-bolt` | 6,010 | 28 |
| `larp-bindless` | 5,942 | 22 | `larp-core` | 4,989 | 43 |
| `larp-d3d12-exec` | 2,496 | 15 | `larp-pipeline` | 1,485 | 14 |
| `larp-vram` | 1,332 | 7 | `larp-title-api` | 1,570 | 10 |
| `larp-title-gtavi` | 1,097 | 6 | `larp-pe` | 697 | **0** |
| `viper-link` | 922 | 2 | `larp-simd` | 821 | 9 |
| `larp-opus` | 370 | **0** | `larp-deflate` | 269 | 3 |
| `larp-tracy` | 601 | **0** | — | — | **6,382 total** |

- 24 crates + `apps/larp`; 2,980 commits (2026-12-06 → 2026-12-31), 2,979 by `edwardteach247`, 1 by `rohonsrage-jpg`.
- Giant files: `larp-gpu/src/host.rs` 53,060; `larp-shader/src/emit/lower.rs` 38,474; `larp-shader/src/emit/bitcode/opt.rs` 32,381; `larp-gpu/src/rt.rs` 26,853; `larp-gpu/src/draw.rs` 23,700. Top-20 files ≈ 27% of all Rust.
- 1,776 unique `LARP_*` env vars (606 registered in `larp-game/src/flags.rs`, ~156 in `larp-shader/src/meta.rs` `SWITCHES`, **80 documented** in `docs/environment-variables.md` — 95.8% undocumented).
- ~11,225 `unsafe {` blocks; `larp-gpu` alone has 4,691 and 422 `unsafe impl Send/Sync`. Zero `unsafe` in `larp-pe`, `larp-pipeline`, `viper-link`.
- 0 `TODO`/`FIXME`/`HACK` markers, 0 `todo!`/`unimplemented!` in first-party Rust. Production-only (tests stripped): ~983 `unwrap()`, 93 `panic!`, 591 `expect(`.
- CI: **one workflow only** — `.github/workflows/loc-visualizer.yml` (publishes a LOC chart). No `cargo test`, `clippy`, `fmt --check`, or Windows runner anywhere. Only 27 integration-test files / 62 integration tests; the suite is overwhelmingly inline `#[cfg(test)]`.

## 3. Subsystem verdicts

| Subsystem | Class | Native? | Elegance | Key evidence |
|---|---|---|---|---|
| **CPU execution** | Native | **Yes (9/10)** | 9 | Original Zen-2 x86-64 PE32+ runs in-process; `crates/larp-loader/src/lib.rs:1-22`. No JIT/emulator in workspace. Only VEH emulation for `clzero`/`rdpru`/`monitorx`: `crates/larp-loader/src/console_insn.rs:1-25` |
| **PE parsing / loader** | Native map + shim binding | Mostly | 8 | Manual map, DIR64 relocs, `.pdata` registration, import rebinding: `crates/larp-loader/src/windows.rs:1399-1482,1904-1956`. Fallbacks manual → placeholder → `LoadLibraryExW` |
| **HLE (kernel/files/XMem/Xbox.\*)** | HLE shim | No — API fake | 6 | Host pass-through first, then narrow Rust impls: `crates/larp-hle/src/lib.rs:183-199`. Networking loopback-only; Xbox Live offline; `XGameRuntime` = 8 exports + stub vtables |
| **Shader compiler** | Transpilation (native compiler) | Direct output, no DXC | 8 | GFX10 decode → SSA Mid-IR → hand-written DXIL bitcode: `crates/larp-shader/src/emit/mod.rs:1333-1376`. Input DXIL bitcode not reused: `crates/larp-shader/src/dxil.rs:85-119`. DXC fallback retired: `crates/larp-shader/src/emit/dxc_opt.rs:1-10,171-184` |
| **D3D12.X → D3D12 host** | Translation + COM shim | Direct D3D12, fake API | 5 | Fake device/vtables, put-limits forced to 0 so commands arrive as calls: `crates/larp-gpu/src/lib.rs:4-8`; real `D3D12CreateDevice(12_0)`: `crates/larp-gpu/src/host.rs:9525`. Shadow heaps, descriptor-as-address, enhanced barriers; no software rasterizer |
| **Ray tracing / BVH** | Hybrid | Partial | 6 | Host `RayQuery` / `BuildRaytracingAccelerationStructure` where proven; software `image_bvh` otherwise; empty-TLAS fallback: `crates/larp-shader/src/emit/sites.rs:7562-7593`, `crates/larp-shader/src/bvh.rs:1-30` |
| **Mesh shaders** | Native + legacy emulation | Mostly | 6 | Native `ms_6_6` primary; VS+GS corner/expand emulation below; draws dropped < SM 6.6: `crates/larp-shader/src/emit/legacy/mod.rs:134-172` |
| **Bindless** | Hybrid | Partial | 6 | SM 6.6 descriptor heaps + `t252` indirection shim; direct-heap variant fail-closed: `crates/larp-shader/src/emit/mod.rs:494-526` |
| **Upscaling / frame generation** | Wrapper | **No** | 5 | DLSS/FSR/XeSS-FG via runtime `LoadLibrary` of vendor DLLs (`crates/larp-gpu/src/dlss.rs`, `crates/larp-gpu/src/ffx.rs:801`); XeSS compute shader is the exception. D3D12MA = static C++ via `cc` |
| **`larp-recomp`** | Surgical transpilation | Hot funcs only | 6 | Hand-written Rust replacements for verified hot functions of build `1.0.2.1`, byte-checked detours, original runs on mismatch: `crates/larp-recomp/src/lib.rs:519-544` |
| **`larp-bolt`** | Offline layout only | Yes (bytes verbatim) | 7 | PGO reorders hot functions into 2 MiB-aligned `.texthot`, recomputes `rel32` only: `crates/larp-bolt/src/lib.rs:424-891` |
| **Formats (tile / BCpack / XMA / Scaleform)** | Native decoders | **Yes (9/10)** | 8 | Pure Rust, game-agnostic, AVX-512/AVX2: `crates/larp-formats/src/texture.rs:1-19`, `bcpack.rs:1-12`, `xma.rs:1-10` |
| **Input (KB / mouse / pads / DualSense)** | Native Win32 | **Yes** | 7 | Raw Input + `GetAsyncKeyState`, XInput, direct HID for DualSense; SDL3.dll optional wrapper: `crates/larp-hle/src/modules/gameinput/mouse.rs:2983`, `playstation.rs:1174` |
| **Audio** | Native WASAPI + wrapper codec | Partial | 7 | Native XMA2; Opus = static libopus with pure-Rust `opus-pure` fallback: `crates/larp-hle/src/modules/apu.rs:185-216` |
| **UI / settings / overlay** | Native Rust/D3D12 | **Yes** | 6 | Painted F9/F10/F2, no DLL: `crates/larp-gpu/src/overlay.rs`, `crates/larp-hle/src/settings/menu.rs:328-372`. Settings schema is game-offset data: `crates/larp-game/src/settings.rs:542` |
| **Render-graph / bindless / vram / d3d12-exec / pipeline** | Native planners | **Yes** | 7–8 | Pure-Rust DAG/barrier/alias planners; `unsafe`-free in `larp-vram`, `larp-pipeline`, `larp-rendergraph`. Thin test evidence (7–38 each) |
| **Deflate** | Wrapper (static C) | No | 6 | libdeflate via `cc`, `zlib-rs` fallback: `crates/larp-deflate/src/lib.rs` |
| **`larp-game` / `larp-native` / `larp-titledb` / `viper-link`** | Game-hack | Native code, brittle | 4 | 437 refs to `1.0.2.1`; single BLAKE3 `b99f876b…`; RVA/detour tables: `crates/larp-game/src/lib.rs:27-63`, `crates/larp-native/src/lib.rs:59` |
| **HLSL replacement shaders** | Shim, now empty | — | — | DXC-compiled user overrides only; 0 shipped after sync: `crates/larp-gpu/src/shader_replace.rs:1297-1312` |

## 4. Overall verdict

> **ButterCream is not a full recomp and not a CPU emulator.** It is a **native-CPU, transpiled-GPU, HLE-shim, single-title compatibility engine**. The CPU story is genuinely elegant; the GPU story is a large, direct D3D12 translation layer; the PC-feature layer is mostly native Rust but welded to one game build. It *handles outputs directly* in the shader compiler, loader, formats, and input layers — and *indirectly* (vendor DLLs, per-hash patches, software fallbacks) everywhere else.

## 5. Ratings

| Dimension | Score | Basis |
|---|---:|---|
| Architecture / layering | **8/10** | Clean crate boundaries (PE → loader → HLE → shader → GPU); pure planner crates; `crates/larp-loader/src/prepare.rs` deliberately pure/testable |
| Shader compiler | **8.5/10** | Zero-DXC GFX10→Mid-IR→DXIL, 1,078 tests; but 38k-line `lower.rs`, 32k-line `opt.rs`, 61 `by_hash` + 64 `sites/table` per-title patch files |
| CPU execution model | **9/10** | Native Zen-2 trick + byte-verified detours + checked arithmetic in `prepare.rs`/`detour.rs`. Best design in the repo |
| GPU host translation | **6.5/10** | Fail-closed, fence/retire discipline buried in `host.rs` (53,060 lines, 5 `impl Host`, 434 churn touches) and `draw.rs` (23,700) |
| HLE completeness | **6/10** | Broad but shallow: 18 registered modules, offline-only Live, loopback-only networking. Honest stubs, not silent wrongness |
| PC-native features | **7.5/10** | Input/audio/UI genuinely native; settings data and native-controls are single-build hacks |
| Maintainability | **4/10** | Top-20 files = 27% of codebase; 1,776 env vars, 95.8% undocumented; 753 `allow(dead_code)`, 382 `allow(too_many_arguments)` |
| Safety | **5.5/10** | `unsafe_op_in_unsafe_fn = deny`, 8,159 `// SAFETY:` comments, checked-add guards — but ~11,225 `unsafe {`, 422 `unsafe impl Send/Sync` in `larp-gpu`, `undocumented_unsafe_blocks = allow`, stranded panic-fix branches |
| Testing / CI | **3.5/10** | 6,382 tests, mostly inline pure-function; only 27 integration files / 62 tests; `larp-pe`, `larp-opus`, `larp-tracy` have 0 tests; **only CI workflow is a LOC visualizer** |
| Portability / generality | **4/10** | Windows-MSVC-only, one game build (`1.0.2.1`), one author (2,979/2,980 commits in 25 days) |

| Lens | Rating |
|---|---|
| As a specialist single-title compatibility engine | **7.5/10** |
| As a generic, maintainable platform | **4.5/10** |
| **Weighted overall** | **~6.8/10** |

## 6. What would raise the score

1. **Rust CI** (Windows runner: `cargo test` on portable crates, `clippy -D warnings`, `fmt --check`) — the single biggest credibility gap.
2. **Split `host.rs` / `draw.rs` / `lower.rs` / `opt.rs`** along the `host/` submodule seams that already exist; `AGENTS.md` currently forbids this "while V7 is in flight" — that prohibition costs more than it saves.
3. **Merge the stranded safety branches** (bolt PE guard, pipeline capacity bound, detour disp guard) onto `highfps`; add tests for `larp-pe` / `detour.rs` / `prepare.rs`.
4. **Centralize env vars**: generate `docs/environment-variables.md` from `crates/larp-game/src/flags.rs` + `crates/larp-shader/src/meta.rs` `SWITCHES`; retire ad-hoc `env::var` reads.
5. **Deprecate per-hash `by_hash`/`sites` patches** in favour of generic lowering where the pattern is understood — 125 patch files is the clearest sign the "native/elegant" shader story is still incomplete.

## 7. Cross-reference

Expectations carried into the NorthStar V3 assessment (companion report):

- **E1** — No runtime DXC / HLSL for title shaders (native compiler output only).
- **E2** — Native host output for CPU, D3D12 emission, input, audio, UI; vendor wrappers must be explicit, not disguised as native.
- **E3** — Fallbacks must be fail-closed and *counted* (Stage 0: `hits > 0, fallback == 0` per `AGENTS.md` §1), not silent.
- **E4** — General lowering preferred over per-hash/per-site patches; patches are debt with a retirement path.
- **E5** — Claims must be verifiable in-tree (named types, default-on behaviour, tests) — not only in `CREDITS.md`.
- **E6** — Performance work must be regime-correct (1440p = GPU-bound, MaxFPS = CPU-bound) and measured with mechanism metrics before FPS deltas.
