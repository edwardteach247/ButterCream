# NorthStar V3 — Native & 144 Hz Assessment

- **HEAD assessed:** `ae54b86c` (2026-12-31), `highfps`, in sync with `origin/highfps`.
- **Prerequisite report:** [`native-audit-methodology-and-evaluation.md`](native-audit-methodology-and-evaluation.md) — definitions, taxonomy, evidence method, and expectations **E1–E6** carried into this assessment.
- **NorthStar V3 = release `8.0.0`** (tag `dbcb407e`, 2026-12-27, 777 commits behind `HEAD`). The NS3 wave series continued after the tag (through `8.5.0`); both states are assessed below, and they are not the same thing.

## 1. What "NorthStar V3" actually is — and what it is not

### 1.1 There is no plan document

Confirmed by exhaustive search at `ae54b86c`:

- No `roadmap/`, no `*northstar*` / `*NS3*` file in any ref; `git log --all -- roadmap/` is empty.
- `crates/larp-titledb/tests/architecture_lint.rs:1` cites `roadmap/northstarV3.md` — a path **never committed**. The only dangling reference.
- `.gitignore` excludes `*[Hh][Aa][Nn][Dd][Oo][Ff][Ff]*.md` — handoff/plan markdown is kept out of git by design.
- `docs/` contains no mention of NorthStar or NS3.

NorthStar V3 is therefore **reconstructable, not readable**: 455 NS3-tagged commits in `HEAD` (2026-12-25 → 2026-12-31) plus three prose anchors:

| Anchor | What it actually says |
|---|---|
| `CREDITS.md:71` | The V3 architecture claim list (pure-Rust 0-HLSL compiler, `397/397 bvh_lift`, `BoundaryBridgeLists`, `DirectSegmentedRecorder`, SM 6.6 `grcContext::Flush`, 2 MiB `.texthot`, pager decommit, AVX2 `LASTING`, `VirtualMipPool` v2, 4 MiB IoRing ZLIB) |
| `scripts/finish-handoff.ps1:13-15` | Example only: `-Tag 8.0.0 -HandoffName "NORTHSTAR_V3_8_0" -Themes "NorthStar V3 single-path engine; 2 MiB BOLT + PGO"` — the script itself is a generic gate (tests/clippy → Tier 2/3 build → Tour-Explosion → 11/11 suite → tag/package/publish) |
| `shaders/replace/README.md:3-7` | NS3-5.1 status: all shipped HLSL retired to pure-Rust `larp-shader`; user-supplied replacement hooks remain |

**Consequence:** a plan that exists only as commit subjects cannot be audited as a plan. There is no stated 144 Hz target, no exit criteria per wave beyond commit messages, and no recorded baseline→after deltas for NS3 in-tree. This report judges the *landed code*, and flags the missing plan as a first-order defect (see §5.6).

### 1.2 Wave reconstruction (commit-subject evidence only)

Counts use a normalized first-token classifier (`NS3-x.y` > compact `NS3-xy` > `ns3-w8…` > bare `NS3 Wave`); plain `grep NS3-8` undercounts because of prefix collisions. All 455 NS3 commits in `--all` are ancestors of `ae54b86c` after the final re-pull (at the earlier `be37b288`, NS3-4.2 and NS3-9.2 were the only partial waves — 18 + 20 commits landed in the final 75-commit sync).

| Wave | Commits | Dates | Intent (evidence-bound) | Representative commits |
|---|---:|---|---|---|
| NS3-0 | 20 | 12-25 | Foundation: harvest FN2-7, prune 112 flags, TitleDB prologue ratchet (49/49), `BG_GFX` bench barrier, 2-plane UI/FG | `9ac59a55`, `4b955daa`, `507bd15b`, `200ecdad` |
| NS3-1 | 16 | 12-25→27 | FN2 P0 safety closure: hold-freed, hit-record bounds, ray splits, FirstBind/lifetime, RR/oldshadows, Wave-23 D3D12-spec closure | `32b81761`, `001bfdb5`, `b8d01161` |
| NS3-2 | 35 | 12-25→28 | Memory/VRAM/streaming: heapfeed/ReBAR/TLS epochs, `VirtualMipPool` v2, MasterPiece dedup, <10 GiB streaming hysteresis, `gpu_decomp`/`gpu_detile`/IoRing | `033f95ff`, `8c4ba649`, `8eb4a81f` |
| NS3-3 | 33 | 12-25→30 | Submission/render-graph: `DirectSegmentedRecorder` (3.1), barrier/WFI/async `BESIDE` (3.2), SM 6.6 bindless capped-heap (3.3) | `72037d5c`, `063bed8c`, `3fc4bc2f` |
| NS3-4 | 107 | 12-25→31 | CPU/RT hot path + ship tooling + flag retirement: BOLT/PGO/large pages (4.1), `build_b`/P78/OMM (4.2), job-wait (4.3), BurnIn flag sunset (4.4; 35 retired for 8.0, 14 for 8.5) | `8d0a5bae`, `5963f250`, `e967ae50`, `344df7ed` |
| NS3-5 | 46 | 12-25→27 | Shader migration: 5.1 retires all HLSL to pure-Rust `larp-shader` (43 of 46 commits); 5.2 pure-IR core/scoped passes | `4e80cf10`, `7300d1fb`, `2618fcc7` |
| NS3-6 | 4 | 12-25→26 | Thin input/QA: DualSense BT/LED, SDL hotplug, KBM throttle, DXIL conformance | `8da3b3c7` |
| NS3-7 | 5 | 12-28 | Thin QoL + shader `pack.rs` pure-IR (7.3) | `7b8ee876`, `126cc1ef` |
| NS3-8 | 129 | 12-28→29 | Broadest catch-all, **no single theme evidenced**: 8.1 FG/pacer/present, 8.2 heap/PCIe/`DxcCache`, 8.3 pure-IR lanes A–E, then `w8.2`–`w8.14` sweeps (P78, stacks, SLFG, FSR, x87 recomp, CPU cuts) | `add62db6`, `56ac9a05`, `2e79ec7e` |
| NS3-9 | 44 | 12-29→31 | "Tequila v0.8.2 convergence" (`CREDITS.md:77`): 9.1 upscaler/pacing, 9.2 cross-frame `TailQueue` overlap (Phase A/B, 1/2), 9.3 `compact_pair_dxil`, 9.4 memory/DStorage/audio/startup, 9.5 retail TitleDB/Faster Startup | `6198d9bd`, `35197c2c`, `11397792` |
| NS3-10 | 2 | 12-30 | Single-day tail: 10.1 `SYNC_SPLIT`/empty-TLAS BLAS/small SRV; one bundle for 10.2/10.3 (Dynamic Disk SSD, ViceRPF, async HID/F10 painter) | `6d83e502`, `b6d8271c` |

Two structural observations:

1. **NS3-4 (107) + NS3-8 (129) = 236 of 455 commits** are CPU/RT hot-path and catch-all sweeps; NS3-6 and NS3-7 (9 commits combined) are not waves, they are days. The "plan" is really two large optimisation programmes plus a shader migration plus flag retirement.
2. **The final rounds were fix loops, not features:** `opt/ns3-42-rt-jobhdr` r2–r8 and `fix/ns3-92-rr-eval-reset` r2–r8. NS3-9.2 was explicitly fail-closed until the fixes landed (`2362b296`: "fail-close TailQueue `LARP_TAIL_OVERLAP` opt-in … until NS3-9.2 fixes cross-queue/NGX safety"). That is good discipline, but it means the most ambitious overlap work was *unproven at ship time* and converged only in the last 75 commits.

## 2. Does NorthStar V3 meet the native expectations?

Expectations E1–E6 are from the prerequisite report, §7. Verdicts are against **landed code at `ae54b86c`**, not against `CREDITS.md` prose.

### 2.1 Expectation-by-expectation

| # | Expectation | Verdict | Evidence |
|---|---|---|---|
| **E1** | No runtime DXC / HLSL for title shaders | ✅ **Met (scoped)** | `larp-shader` has 0 `.hlsl`/`.hlsli`, `build.rs` does no `dxc`/`D3DCompile`; runtime `IDxcOptimizer` hardcoded off: `crates/larp-shader/src/emit/dxc_opt.rs:171-184`. **Scope caveat:** repo-wide 0-HLSL is false — `larp-gpu` still compiles `mvfg.hlsl`, `rr/motion.hlsl`, `rt/megakernel/*.hlsl`, `nis/NIS_Main.hlsl`, `gpu_decomp.hlsl` via `crates/larp-gpu/build.rs:189-191`. NS3-5.1 retired *title-shader* HLSL, not all HLSL |
| **E2** | Native host output; vendor wrappers explicit | ⚠️ **Partial** | CPU, loader, formats, input, audio, UI are native (see prerequisite §3). But upscaling/frame-gen remain `LoadLibrary` vendor wrappers (`crates/larp-gpu/src/dlss.rs`, `crates/larp-gpu/src/ffx.rs:801`) and NS3 adds no native upscaler — it tunes vendor paths (9.1, 8.1). Native in the CPU sense, wrapper in the GPU-output sense |
| **E3** | Fallbacks fail-closed and *counted* | ⚠️ **Partial** | Fail-closed is genuinely present: mesh/RT/bindless gates, `LARP_TAIL_OVERLAP` fail-close, `DirectFallbackReason`. But NS3 introduces no unified Stage-0 hit/fallback ledger, and the `397/397` `bvh_lift` claim is only a doc comment (see §3). `AGENTS.md` §1's funnel is process, not code |
| **E4** | General lowering over per-hash patches | ❌ **Not met** | 61 `emit/by_hash/` + 64 `sites/table/` files persist after NS3. NS3-5.2/8.3 added pure-IR passes but did not retire patch tables; NS3-9.3 `compact_pair_dxil` is a per-program compaction. The claim "397/397 autonomous" is contradicted by the surviving 64-entry site table in release builds |
| **E5** | Claims verifiable in-tree | ⚠️ **Partial** | 3 of 9 `CREDITS.md:71` claims fully verified, 6 partial (name/default/test gaps) — §3. Several claim names do not exist as symbols (`DirectSegmentedRecorder`, `BoundaryBridgeLists` plural, `VirtualMipPool`) |
| **E6** | Regime-correct, mechanism-first performance | ⚠️ **Partial** | NS3-4.2 (P78/`build_b`), NS3-9.2 (TailQueue overlap), NS3-2 (VRAM/streaming) target the right regimes, and `finish-handoff.ps1` requires an 11/11 single-binary gate with `BG_GFX == 0` and `VG_PENDING == 0`. But no baseline→after deltas are committed, and no NS3 commit records a Stage-0 `hits > 0, fallback == 0` result. The gate proves *no regression on the author's rig*, not *the mechanism fires* |

**Overall on native:** NorthStar V3 **meets the letter** of "no DXC, no HLSL title shaders, native CPU, native SM 6.6 bindless, direct segmented recording" and **does not meet the spirit** of "native meaning elegant and direct" — the GPU path still routes through a `t252` indirection shim, software BVH/legacy-mesh fallbacks, vendor upscalers, and 125 per-title patch files. If "completed" means *the 8.0.0 tag as shipped on 2026-12-27*, the verdict is weaker still: NS3-4.2/9.2, the two most 144-relevant waves, were not yet landed; they arrived with `ae54b86c`.

### 2.2 Claim-by-claim verification of `CREDITS.md:71`

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | 100% pure-Rust, 0-HLSL `larp-shader`, **397/397** autonomous `bvh_lift` | ⚠️ Partial | 0 HLSL in crate ✅; `bvh_lift` default-on ✅ (`crates/larp-shader/src/emit/bvh_lift.rs:65-100`); **397/397 unproven in-tree** — only a doc comment (`crates/larp-shader/src/emit/sites.rs:823-825`) and a test-only golden table (64 programs / 397 sites); runtime corpus test early-returns without external retail bins (`bvh_lift.rs:10347`) |
| 2 | `larp-rendergraph` `BoundaryBridgeLists` | ⚠️ Partial | No such symbol; real type is singular `BoundaryBridgePlan` (`crates/larp-rendergraph/src/types.rs:769`), built unconditionally at `src/lib.rs:310-316` and lowered in `crates/larp-gpu/src/barriers/graph.rs:5217-5223`. Function real, name wrong |
| 3 | `larp-d3d12-exec` `DirectSegmentedRecorder` | ⚠️ Partial | No such type anywhere. Equivalent: `SegmentPool`/`MultiWorkerSegmentPlanner` (`crates/larp-d3d12-exec/src/segment_pool.rs:299`) + host bridge `crates/larp-gpu/src/host/direct_recorder.rs:1`, default-on (`direct_recorder.rs:347-349`) |
| 4 | `larp-bindless` native SM 6.6 `grcContext::Flush` | ✅ Verified | All 4 `Flush` decoders (`crates/larp-bindless/src/flush.rs:1640,1762,…`), default `FlushMode::Native` on SM 6.6, fail-closed otherwise (`flush.rs:58-80`); production wiring `crates/larp-gpu/src/grc_flush.rs:521-533` |
| 5 | `larp-bolt` Guest/Host 2 MiB `.texthot` | ⚠️ Partial | Guest/Host ✅ (`crates/larp-bolt/src/main.rs:64`, `apps/larp/src/run.rs:71,85-97`). But `.texthot` is **2 MiB-aligned, not 2 MiB-sized**: default hot budget is 3 MiB (`crates/larp-bolt/src/lib.rs:28-31`), and BOLT is opt-in/offline, not always-on |
| 6 | `pager` GPU-only decommit | ✅ Verified | Eligibility = GPU binds only (`crates/larp-vram/src/geometry_slab.rs:51-53`); default-on unless kill-switch/canary (`crates/larp-gpu/src/pager.rs:1460-1479`) |
| 7 | VEH-safe AVX2 `LASTING` diff scanner | ⚠️ Partial | AVX2 diff default-on ✅ (`crates/larp-gpu/src/heapfeed.rs:4355`); VEH safety is *indirect* via `safecopy::diff_scan_avx2` (`crates/larp-gpu/src/safecopy.rs:5455-5484`), with chunk-diff fallback on fault |
| 8 | `VirtualMipPool` v2 | ⚠️ Partial | No such type; real types `VirtualMipLedger`/`VirtualMipsPolicy` (`crates/larp-vram/src/virtual_mip.rs:379`). Tiered v2 policy exists, but `Auto` enables only High tier (≥10 GiB) and is vendor-gated **OFF on AMD** (`crates/larp-gpu/src/sparse.rs:1040-1065`) |
| 9 | 4 MiB Win11 IoRing ZLIB store | ✅ Verified | IoRing v3, default-on, 4 MiB registered slab (`crates/larp-hle/src/modules/dstorage/ioring.rs:275,396-415`); 4 MiB threshold on IoRing (`crates/larp-hle/src/modules/dstorage/store.rs:134`) |

**Score: 3 verified, 6 partial, 0 refuted, 0 unverified.** The pattern is consistent: the *subsystems* are real; the *names, sizes, defaults, and proof* are overstated. That is a documentation/claim discipline problem, not a missing-feature problem — except claim 1's `397/397`, which is an unproven correctness claim about the shader compiler's most safety-critical path.

## 3. Does NorthStar V3 deliver 144 Hz?

**No — and, on the evidence, it was never designed to.** NorthStar V3's evidenced target is a shippable `8.0.0` (11/11 gate), not 144 Hz. The 144 Hz question must therefore be answered from the whole codebase, not from NS3 alone. Frame budget at 144 Hz: **6.944 ms**.

### 3.1 The honest gap

| Metric | Claimed (README, FG OFF unless noted) | Frame time | × needed for 144 raw |
|---|---|---|---|
| RTX 3080 Ti, 1440p Series X, DLSS Balanced, Full RT | **53** (peak 57; 71 raw MaxFPS) | 18.87 ms (14.08 MaxFPS) | **2.72×** (2.03× MaxFPS) |
| RTX 5060 Ti, 1440p, DLSS Balanced, Full RT | **51** (peak 56) | 19.61 ms | **2.83×** |
| RX 6700 XT, 1440p, FSR 3.1 Balanced, RT OFF | **46** (peak 48) | 21.74 ms | **3.13×** |
| RTX 5060 Laptop, 1080p / 1440p | **43 / 37** | 23.26 / 27.03 ms | **3.35× / 3.89×** |
| RTX 5080 / 4090 (estimate) | ~65–80+ raw | ~12.5–15.4 ms | **1.8–2.2×** |

- **Raw 144 Hz is claimed nowhere.** Best verified raw is 71 FPS. Even the optimistic 5080/4090 estimate is 1.8× short.
- Synthetic pacing windows in-code confirm the gap: ~22.2 ms/frame at 1440p (96.1% GPU busy), ~9.5 ms/frame at MaxFPS (88% busy) — both above budget (`crates/larp-gpu/src/pacing.rs:294-304,464-472`).
- The pacing machinery itself is correct but is a *latency* tool, not a throughput tool: `framecap::pace()` targets `due − 150 µs` (`crates/larp-gpu/src/framecap.rs:303-315`), auto-VRR caps at **138.24 Hz**, not 144 (`framecap.rs:34-36`), and Reflex Auto *decays* its trim when the GPU is saturated (`crates/larp-gpu/src/reflex/pace.rs:124-151`). Nothing in `framecap`/`pacing`/`reflex` raises raw FPS when a frame takes 19 ms.

### 3.2 Displayed 144 Hz via frame generation: possible on paper, unproven in practice

Base FPS required to *display* 144: **72 @ 2×, 48 @ 3×, 36 @ 4×, 28.8 @ 5×, 24 @ 6×**.

- The code supports up to 6× (`MOST_GENERATED = 5` generated: `crates/larp-gpu/src/dlssfg.rs:122-123`), so 51–53 raw FPS is arithmetically enough at 3× — **but the default caps block exactly the verified cards**: `<10 GiB` VRAM → 2× (`dlssfg.rs:226-249`); RTX 20/30 DLSS/Skodar → 2× (`dlssfg.rs:251-268`); FSR-FG/Ditto → 2× only (`dlssfg.rs:143-145`); XeSS-FG → 2× on non-Intel. The 5060 Ti (8 GiB) and 3080 Ti (RTX 30) therefore cap at 102 / 106 displayed FPS by default.
- Frame generation is **default OFF** (`crates/larp-game/src/settings.rs:1629`).
- `scripts/bench/buttercream-bench.ps1` has **no FG mode at all** (modes `maxfps`/`1440p`/`infgpu` set no `LARP_FRAME_GENERATION`), so displayed rates have never been measured by the harness. The README's only FG verification ("60 FPS verified w/ 2× FG" on a 43-raw card) is arithmetically inconsistent with its own raw number.
- GPU cost of generated frames on an already-saturated 19 ms base frame is unmeasured; the code has late-drop/catch-up paths (`crates/larp-gpu/src/dlssfg.rs:2829-2845`), which is a symptom, not a measurement.
- The present queue is disabled in `auto` on hybrid/laptop GPUs (`crates/larp-gpu/src/host/presentq.rs:134-136`) — precisely the class where displayed-144 claims would matter.

### 3.3 What NS3 *did* contribute toward 144 Hz

Credit where due — these are real mechanisms, not just claims:

- **NS3-3/9.2 overlap**: cross-frame `TailQueue` + `DirectSegmentedRecorder` attack CPU/GPU serialisation on the MaxFPS (CPU-bound) side — the right regime per `AGENTS.md` §2.
- **NS3-4.2**: `build_b` zero-barrier direct host batching, P78 job-header workers — the right regime for RT-heavy 1440p.
- **NS3-2**: `gpu_decomp`/`gpu_detile`, `VirtualMipPool` tiers, <10 GiB streaming hysteresis — attacks VRAM-spill stalls that dominate 1% lows.
- **NS3-4.1/4.4**: 2-stage LLVM PGO + BOLT `.texthot` + flag sunset (49 flags retired) — reduces code footprint and removes dead switch evaluation.
- **NS3-5**: zero-DXC shader path removes a whole class of first-boot stalls and cache misses.

None of these, singly or together, is shown to close a 2.0–3.9× raw gap, because **no baseline→after deltas are committed anywhere**. The 11/11 gate (`scripts/finish-handoff.ps1`) enforces freshness and `VG_PENDING == 0`, not speed.

## 4. What NorthStar would need to become 144 Hz — elegant, efficient, perfect-speed

"Perfect code speed" is not a property code can have absolutely; it is a *measurable budget*. The definition below is therefore operational. Anything short of it is a claim, not a result.

### 4.1 Define "perfect" as budgets, per regime

| Regime | Perfect-speed budget (measured, `release` PGO+BOLT, never `diag`/`-CaptureWorld`) |
|---|---|
| **1440p, GPU-bound** | GPU frame ≤ 6.94 ms at p50 **and** p99; 1% low ≥ 120, 0.1% low ≥ 100; zero ≥20 ms frames in a 3× Tour-Explosion run; shader/PSO cache fully warm before measurement |
| **MaxFPS, CPU-bound** | CPU record + submit ≤ 4.9 ms (6.94 − 2.0 ms headroom for pacing/present); `infgpu`/NullExec ceiling ≥ 200 FPS (headroom ×1.4 over target); parallel-encode `hits > 0, fallback == 0` in Stage-0 telemetry |
| **Displayed 144 via FG** | Base ≥ 48 @ 3× or ≥ 36 @ 4× at the *shipped default* (no undocumented opt-ins); generated-frame drop rate = 0; display cadence locked to 144.00 Hz (not 138.24 auto-VRR) under FG; FG GPU cost measured via `CardTimes`/`ngfx`, not assumed free |
| **All regimes** | 0 `LARP_*` switches read on the hot path after first use; `host.rs` submit path lock-free or single-owner; no per-frame `env::var`, `Instant::now()` in hot loops (NS3-4.2 already removed one such timer — generalise it) |

If a regime cannot meet its budget on a given card, the honest outcome is a **cap with a reason** (e.g. 2× FG on 8 GiB cards), not an unmeasured claim.

### 4.2 The work, in dependency order

**P0 — Make 144 Hz measurable (no speed work until this lands).**
1. Add an FG bench mode to `scripts/bench/buttercream-bench.ps1` (`LARP_FRAME_GENERATION`, explicit multiplier, `LARP_PRESENT_QUEUE`, `LARP_FRAME_CAP=144`) and a `144hz` mode alongside `maxfps`/`1440p`.
2. Publish per-frame CPU ms (record/bind/submit) and GPU ms (CardTimes/ngfx) for Tour-Explosion on at least two hardware tiers, in the release build. `docs/profiling-for-developers.md` currently specifies *method* and contains **no measured numbers** — that gap is the root cause of every unverifiable claim in this report.
3. Commit baseline→after deltas per wave (the `finish-handoff.ps1` delta table exists as a template; nothing is filled in).

**P1 — CPU ceiling (MaxFPS side; unlocks raw 144 at lower resolutions).**
4. Publish the `infgpu` CPU ceiling first. Without it, NS3-9.2's TailQueue overlap cannot be shown to help — only that it does not crash.
5. Finish what NS3-9.2 started: TailQueue Phase 2 (`TailGraphics`) default-on *only after* Stage-0 proof on `release`, with the fail-closed switch retained as a kill-switch, not as the default.
6. Split `host.rs` (53,060 lines) along the existing `host/` seams. A submit path that cannot be read cannot be made fast safely; this is the prerequisite for every later CPU win.

**P2 — GPU throughput (1440p side; the only path to raw 144 at 1440p).**
7. Quantify shader/RT cost per pass (`CardTimes` on `release`) before touching a switch, per `AGENTS.md` §1. NS3-4.2's `build_b` batching is the template; the BVH/RT share of the 19 ms frame is currently unknown.
8. Retire the 64-entry `sites/table` + 61 `by_hash` patches in favour of generic `bvh_lift`/lowering — and *prove* `397/397` with an in-tree, game-independent corpus test (the current corpus test early-returns without external retail bins, `crates/larp-shader/src/emit/bvh_lift.rs:10347`). Until then, "397/397" must be removed from `CREDITS.md`.
9. Generalise the `t252` indirection shim: direct SM 6.6 heap binding (`LARP_DIRECT_SM66_BINDLESS`) is fail-closed today; making it default-on where hardware supports it removes a per-access indirection on the hottest GPU path.

**P3 — Displayed 144 (FG, honestly).**
10. Lift the `<10 GiB` → 2× and RTX 20/30 → 2× caps **only where measured** (quality + drop rate), or document them as shipped limits. Do not ship `LARP_FG_SMALL_CARD_ANY=1` as a hidden requirement for a headline number.
11. Make the present queue default-on under FG on hybrid GPUs (fix the `0x887A002B` guard by fencing, not by disabling), and cap display at 144.00 Hz under FG instead of the 138.24 Hz auto-VRR target.
12. Measure FG's GPU cost at 1440p; if generated frames exceed budget, degrade gracefully (3× → 2× with a logged reason) rather than silently dropping.

**P4 — Elegance (the part "perfect" actually means).**
13. **Write the plan down.** Commit `docs/northstar-v4.md` (or revive `roadmap/northstarV3.md`) with per-wave exit criteria, budgets from §4.1, and the Stage 0→3 funnel from `AGENTS.md` §1 as a *blocking* gate. NS3's missing plan document is why this report had to reverse-engineer intent from commit subjects.
14. Fix claim discipline: every `CREDITS.md` architecture claim must name a real symbol, state its default, and link a test. The 3 verified / 6 partial split in §2.2 is the baseline; target 9/9 verified.
15. Reduce env-var sprawl from 1,776 toward the 606 registered (generate docs from `larp-game/src/flags.rs` + `larp-shader/src/meta.rs` `SWITCHES`); NS3-4.4 retired 49 flags — continue until every surviving flag has a Stage-0 counter.
16. Add Rust CI (Windows runner: `cargo test` on portable crates, `clippy`, `fmt --check`) and merge the stranded safety branches. A 144 Hz claim from a repo with no test CI will not be believed, however good the code.

### 4.3 What *not* to do

- Do not chase raw 144 at 1440p with CPU optimisations — `AGENTS.md` §2 is correct: at ~99% GPU util only shader/RT/barrier/VRAM work counts. NS3-9.2-style overlap work helps MaxFPS, not 1440p.
- Do not claim displayed 144 from `raw × multiplier` arithmetic. The 43-raw → "60 FPS w/ 2× FG" line in `README.md:94` shows exactly how that goes wrong.
- Do not measure with `diag`/`diag-fast` (+35–45% CPU) or `-CaptureWorld` (125–223 ms spikes) and extrapolate to release — `AGENTS.md` §1 already forbids this; enforce it in the bench script, not in prose.
- Do not default-on `LARP_TAIL_OVERLAP`-class features on the strength of unit tests. The r2–r8 fix loops in NS3-9.2 are the cautionary tale.

## 5. Verdict

| Question | Answer |
|---|---|
| Is NorthStar V3 a real plan? | **Partially.** A coherent programme (shader migration + memory tiering + submission overlap + PGO/BOLT + flag sunset) reconstructed from 455 commits — but no committed plan document, no exit criteria, no recorded deltas |
| Will it meet the native expectations when completed? | **Mostly, at the letter; not at the spirit.** E1 met (scoped), E2/E3/E5 partial, E4/E6 not met. At `ae54b86c` all waves are landed; at the `8.0.0` tag, NS3-4.2/9.2 were not yet |
| Is it 144 Hz? | **No.** Raw best verified: 71 FPS. Displayed 144 is arithmetically possible at 3×+ on ≥10 GiB non-RTX-20/30 cards, but default caps, default-OFF FG, and the absence of any FG bench mode make it unproven |
| What makes it perfect? | The P0–P4 programme in §4.2: measurable budgets first, then CPU ceiling, GPU throughput, honest FG, and a written plan with verified claims |

**Bottom line:** NorthStar V3 was a credible *8.0.0 shipping* programme that made the engine faster and more native in the shader/loader/memory layers. It was not a 144 Hz programme, and its claims outran its evidence in exactly the places (397/397, named recorders, 2 MiB, FG rates) where a 144 Hz claim would need the opposite. The path to elegant, efficient, perfect-speed 144 Hz exists — the mechanisms are mostly present — but it runs through measurement first, god-file surgery second, and FG honesty third. Until P0 lands, "144 Hz" should be written as a target, not a feature.
