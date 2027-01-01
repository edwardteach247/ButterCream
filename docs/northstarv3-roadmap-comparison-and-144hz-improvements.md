# NorthStar V3 Roadmap — Comparison Against My Best Design

- **Roadmap under review:** `edwardteach247/buttercream-workflow` @ `c2581b9` (2026-12-31), cloned **read-only** to `/tmp/opencode/buttercream-workflow` — no file in that repo was edited, committed, or pushed. `roadmap/northstarV3.md` (438,236 B, 1,442 lines, 49 checkboxes across NS3-0…NS3-10 + §7 NorthStar V4).
- **My best design:** the two reports in this repo — [`native-audit-methodology-and-evaluation.md`](native-audit-methodology-and-evaluation.md) (native taxonomy, E1–E6 expectations, ratings) and [`northstarv3-native-and-144hz-report.md`](northstarv3-native-and-144hz-report.md) (initial, code-only assessment before this roadmap was seen).
- **Code spot-checks:** `buttercream` @ `ae54b86c` (still `origin/highfps` tip when re-fetched). Note: the workflow repo's `STATUS.md` claims base `highfps/8896fa38` — a commit **not present** in this clone's `origin/highfps`. The workflow repo is therefore *ahead of, or diverged from,* the code I can verify locally; plan-text claims are judged on their own evidence, code claims on `ae54b86c`.
- **Correction to my earlier report:** I previously reported "no standalone NorthStar V3 plan document exists". That was true *in the `buttercream` repo only*. The plan exists — here, in `buttercream-workflow`. The split itself (plan in a private AI-workflow repo, code in `buttercream`, launcher in a third repo) is a real risk, discussed in §4.6.

## 1. What the roadmap gets right (and my reports under-credited)

1. **Amdahl physics, quantified (§3).** This is the strongest part of the whole programme and better than my static audit, which could only cite `AGENTS.md` utilisation percentages. Guest RAGE = 6.85–7.68 ms/f (44.9–50.3%) on 7700X, 11.7–13.1 ms/f in Downtown Chaos; host 4.87 ms/f; driver 2.07 ms/f; kernel 1.35 ms/f. The conclusion is correct and I adopt it: *even a zero-cost host caps 7700X below 152 FPS (76–85 Downtown)* — so 144 Hz **requires** guest acceleration, not just host optimisation. My P1/P2 split (CPU ceiling first, GPU second) was right in direction; the roadmap proves it with numbers.
2. **The paper-crates diagnosis (§2, anti-pattern 1).** `larp-rendergraph` built a `FrameGraph`, ran `fg.compile()`, extracted 2 counters, and **dropped `CompiledSchedule`**; `ShardedPersistentBindlessTable` had 0 non-test callers; `larp-ir-cmd` had 0 default hits. This confirms my §3 GPU rating (6.5/10) and E3/E4 failures from the inside — and NS3-3.1's deletion of `pod_replay.rs`/`frame_arena.rs`/`frame_compiler.rs` (−18,829 LOC, `.bcpod` CI 8 ms) is exactly the single-path sunset I recommended.
3. **The 4-proof anti-rubberstamp gate (§0)** — Stage 0 `hits > 0, fallback == 0` → Stage 1 real profiler artifact (never a grepped log line) → visual `VG_PENDING = 0` → Stage 2 interleaved A-B-A-B with `CONFOUNDED` runs invalidated. This is a *better* version of my Stage 0→3 funnel, and it already caught real mirages (the `grc_flush_verified=156.4M` log that never called `decode_flush_*`). My E3/E6 critique should be downgraded: the *process* exists and has teeth; the gap is that NS3-3.2/3.3/4.2 are still `[~]` under it.
4. **The two bottleneck plans (§7.2) are correctly targeted.** (A) The `draw::State::*` tax (~1.5–2.5 ms/f) is traced to a named root cause — `LARP_DIRECT_SM66_BINDLESS` defaulting `false` at `crates/larp-shader/src/emit/mod.rs:502` (verified at `ae54b86c`: `Some(false) | None => false`), keeping the 4.75 MiB `IndirectionTable` alive — with a 4-stage kill plan ending in deletion (−35,000+ LOC). (B) GPU WFI 46.82% is decomposed into exact `GPUTRACE_REGIMES` culprits (fullscreen deferred `#1506` 9.81% of WFI; BLAS builds 6.84%; a 384-dispatch serial compute regime), not hand-waved as "GPU-bound". This also corrects my framing: Task Manager GPU ~99% masks `SM Issue` ~20% and 46.82% active WFI — the bottleneck is queue-sync, not raw shader throughput alone.
5. **VRAM-tiered `VirtualMipPool` v2 (§3.3)** — the 64 KiB sparse-tile win on 12 GB (−579 MB RAM) and 18/18-metric regression on 8 GB GTX 1080 is exactly the Bucket-3 hardware-tradeoff discipline I rated as missing. Tiering by VRAM is the right shape.
6. **Flag governance that actually shrinks:** NS3-0.6 unified `define_larp_flags!` and pruned 112 dead flags; NS3-4.4 retired 49 BurnIn flags. My "1,776 env vars, 95.8% undocumented" complaint is real but the *direction* in the roadmap is correct and measured.
7. **Retail-binary immutability (§7.0)** and the `TitleProfile` cartridge idea (NS4-5): never patch `game_scarlett_master.exe` in place; emit hash-stamped renamed artifacts with stock fallback; isolate all 1.0.2.1 RVAs/`by_hash` rules behind a profile keyed by `(pe_timestamp, source_blake3)`. This is the only credible route to "not single-build forever" and I endorse it — with the ordering change in §5.3.
8. **Honest hardware scoreboard (§3, table).** NS3 targets are stated per tier (7700X 105–122, 7800X3D 132–150, 9950X3D 165–195, 3080 Ti 51–57, 5080/5090 105–155+), and §7.1 grades itself `B-` on 144 Hz and `C` on elegance. That self-assessment matches my independent ratings within half a point.

## 2. What it gets wrong

### 2.1 Its own status claims don't agree with each other

The roadmap's anti-rubberstamp discipline applies to code, not to its header:

| Claim | Where | Actual |
|---|---|---|
| `33/49 [x]`, 15 `[~]`, 1 `[ ]`, synced to `8.3.0+ @ 28e75c19` | `northstarV3.md:3` | **35/49 [x], 13 `[~]`, 1 `[ ]`** in both `STATUS.md` and §5 recount; NS3-9.1/9.4 already claim 4-proof closure at `8.4.0 @ 0735c1e4` |
| `46/46` finish target | §7.4 Week 1 | Denominator is 49, not 46 |
| §6 crosswalk rows claim `33/49` (12 `[~]` / 4 `[ ]`) and `30/46` | `northstarV3.md:1310-1311` | Two stale snapshots, neither current |
| `checkpoints.md` "Next Tier 3 Checkpoint" queued atop `8.3.0` | `checkpoints.md` footer | An `8.4.0` row sits above it; many later rows retain `(deferred to Tier 3 PGO ship gate)` / `(Retained from 6.0.0)` placeholders |

A plan whose headline counts are wrong by 2 and whose ship-gate ledger contains retained placeholders cannot be the single source of truth for a 144 Hz claim. Fix: generate the header and `STATUS.md` from the §5 checkboxes mechanically (the workflow repo already has `test_hooks.py` — add a status-consistency test), and forbid retained placeholders in `checkpoints.md` rows that claim "11/11".

### 2.2 "Native" is defined too narrowly

The roadmap's native claim is scoped to the shader compiler (`0 HLSL / 0 DXC / 397/397 bvh_lift`). Under my taxonomy (which the roadmap's own §2 partially endorses), that leaves:

- **HLE never named** (0 hits for the word in `northstarV3.md`; only `larp-hle` crate mentions). No completion claim exists for the Xbox API surface — my E2 gap stands.
- **Vendor upscalers accepted as native-adjacent**: `_nvngx.dll`, `amd_fidelityfx_framegeneration_dx12.dll`, Streamline are hardened, not replaced. Fine engineering, but §7.1's `A` grade for "Pure-Rust Zero-DXC Compiler" must not bleed into an engine-wide "native" claim.
- **`397/397` is still unproven in-tree**: the roadmap itself admits the `21.3k`-LOC `sites/table/*.rs` reference is `#[cfg(test)]`-gated. A test-table comparison is not a retail-corpus proof; the runtime corpus test early-returns without external bins. Remove the number from `CREDITS.md` and §7.1 until an in-tree, game-independent corpus test exists.
- **Zero-DXC is a default-path claim, not code-wide**: `NS3-4.2` itself notes `compile_mesh_node_dxil` still shells out to `dxc.exe` when `LARP_WORK_GRAPHS` is enabled (default-off), and `NS3-7.5` still lists `mvfg.hlsl`. NS3-5.1's "[x]" is defensible for the title-shader default path; it is not "0 dxc" in the tree.
- **Named recorders still don't exist as symbols**: `DirectSegmentedRecorder` and `BoundaryBridgeLists` (plural) appear only in comments at `ae54b86c`; the real types are `SegmentPool`/`BoundaryBridgePlan`/`VirtualMipLedger`. NS3-3.1 is `[x]` on the *deletion* of `pod_replay.rs` but the replacement's identity is still a comment. Rename the code or fix the plan — one of them is lying.
- **`LARP_DIRECT_SM66_BINDLESS` flip is the whole ballgame and it is still `[~]`** (NS3-3.3, with `BNT-105`: `=1` rendering 24/24 pitch-black frames on some path). Every §7.2A gain depends on it; the plan correctly gates deletion on one release of burn-in, but the Week 1 "single coordinated flip" in §7.2A Stage 2 is scheduled *before* that evidence exists.

### 2.3 NS3 is not a 144 Hz plan; NS4 is — and NS4's targets are inconsistent

In NS3-0…NS3-5 bodies, `144 Hz` appears substantively only twice (pause-safety range 144–240 Hz; NS3-4.1 heading). NS3-6…NS3-10 contain **no** `144 Hz` target at all — only `1440p` test regimes. NS3's scoreboard target for 3080 Ti 1440p is **51–57 FPS native** — a 2.7× shortfall from 144 that the plan itself acknowledges. So: completing NS3 as written does *not* deliver 144 Hz at 1440p, on any card except possibly 5090. My earlier report said the same; the roadmap confirms it by omission.

NS4 (§7) is where 144 Hz lives, and it is internally inconsistent:

- §3 target: **7800X3D 132–150 FPS native**; NS4-4 Done Gate: **9800X3D ≥ 144 FPS**. Different CPUs, no explanation (9800X3D is the 8-core X3D successor; if that is the intent, say so and drop the 7800X3D row, or keep both with separate gates).
- §3 target: **9950X3D 165–195 FPS**; NS4-4 gate only mentions 7700X ≥105–120 and 9800X3D ≥144. The 9950X3D gate vanished.
- **Downtown Chaos is quietly excluded**: §3.1 proves Guest RAGE alone caps Downtown at 76–85 FPS even with a zero-cost host. The 105–122 (7700X) target is therefore a Tour-Explosion number, not a city number. The plan must state the target scene per gate, or every A-B-A-B will be "won" by picking the scene.
- **FG claims are multiplier arithmetic**: `240+ Hz` on X3D = 132–150 × 2. No base-FPS requirement (48 @ 3×, 36 @ 4×), no FG bench mode, no drop-rate gate, no display-cap target (138.24 Hz auto-VRR vs 144.00). Week 4's "locked FG on midrange" is a slogan, not a gate.

### 2.4 The two riskiest NS4 bets are under-de-risked

1. **NS4-4 recomp v2 lifting above `d3d12_xs`** (Week 3, −2.5–3.5 ms/f): lifting RAGE's inner draw/compute submission loops via `.pdata` hooks so the guest never writes fake packets. This is the largest, least-prototyped change in the plan — `WL-S08`'s 7 recomps are still "0 hits in BC today" (NS3-4.2). No single-loop prototype gate exists before the Week-3 commitment; a failure here sinks the whole 144 Hz CPU story. My design would prototype *one* draw loop with Stage-0 hit/fallback + visual gate, and only then generalise.
2. **144 Hz render / 72 Hz sim decoupling** (NS4-4): camera/transform at 144, AI/script at 72. The plan asserts `+2.71 FPS` in `cpu144` but gives no determinism, input-latency, save-pacing, or script-timing gate. A title that assumes render==sim tick can desync visibly. This needs a prototype with an input-latency measurement (PresentMon + DualSense timestamp) before it is a Week-3 milestone, not a Week-4 ship gate.
3. **NS4-3 decomposition in Week 2** (extract `larp-upscale` ~140k LOC, `larp-rt` ~40k, locks 981→<80, IC <32 PTI): none of `larp-upscale`, `larp-rt`, `larp-shader-core`, `larp-shader-patches` exists at `ae54b86c`. Extracting ~180k LOC of the hottest code in the same week as the WFI/draw gates is how §2's "dual-stack bloat" was created last time. Decomposition should follow, not accompany, the perf gates.

### 2.5 Smaller but real gaps

- **No Rust CI anywhere** (workflow repo or `buttercream`): hooks run locally via PowerShell; nothing enforces `cargo test`/`clippy`/`fmt` on push. My P4 point stands unaddressed.
- **Checkpoints ledger is not fresh-proof**: `checkpoints.md` rows after 6.0.0/8.1.0 retain placeholders; "11/11" is claimed for specific ships only. The 4-proof gate is per-item, but the *ship* gate evidence is partly inherited.
- **`[~]` items are load-bearing**: NS3-3.2 (rendergraph/WFI gate), NS3-3.3 (SM 6.6 flip), NS3-4.1 (BOLT/IC <38), NS3-4.2 (phase 78 ≤0.55 ms), NS3-4.4 (IC 58.9 PTI at 8.3.0 vs <40 gate), NS3-9.2/9.3 — i.e. all six mechanisms that matter for 144 Hz are still open. `35/49 [x]` overstates "done" for the *performance* story, because the closed 35 are disproportionately safety/QoL/governance.
- **Audio cap (~107 FPS, `S-03`)** is treated as a guest-side fix, but §7.1 also lists it as a NS4-4 recomp item — it is a single semaphore, not a recomp programme; do it first, cheaply, separately.

## 3. Where my design and the roadmap agree (keep both)

| Point | Roadmap evidence | My report |
|---|---|---|
| Single-path sunset over dual-stack | §0 rule; NS3-3.1 deletions; NS4-1/NS4-2 | §5.2, §6.2 |
| Mechanism metrics before FPS deltas | 4-proof gate §0 | E6, `AGENTS.md` §1 funnel |
| Regime split: 1440p GPU/WFI vs MaxFPS CPU | §3.1/§3.2, §7.2 A/B | E6, §3 table |
| Fail-closed + counted fallbacks | Stage 0 `hits > 0, fallback == 0` | E3 |
| VRAM-tiered behaviour, Bucket 3/4 discipline | §3.3, NS3-2.2/2.3 | §3 (VirtualMipPool partial) |
| PGO + BOLT as ship gate, not inner loop | NS3-6.2, `finish-handoff.ps1` | §6.1 (CI still missing) |
| Retail binary immutability; profile cartridge | §7.0, NS4-5 | §6.5 (endorse, reorder) |

The roadmap is, in short, a *better-evidenced* version of my design on measurement and bottlenecks — and a *worse* one on status honesty, native-claim discipline, and the 144 Hz gate itself.

## 4. What I would improve to get 144 Hz

"Perfect code speed" is not a property; it is a budget. The roadmap's mechanism targets (WFI <20%, IC <38→32 PTI, phase 78 ≤0.55 ms, `SwapContext` <3.5%) are good but scattered. Consolidate them into one gate table, split 144 Hz into three honest claims, and sequence the work so the riskiest bet is prototyped before it is scheduled.

### 4.1 Split "144 Hz" into three claims (never one number)

| Claim | Target (release PGO+BOLT only, never `diag`/`-CaptureWorld`) | Gate |
|---|---|---|
| **144-CPU** (infgpu, NullExec headroom) | 7700X ≥105–122, 7800X3D ≥132–150, 9800X3D ≥144, 9950X3D ≥165 — **Tour-Explosion only**; Downtown Chaos reported separately with its own ≥85 gate (the §3.1 Amdahl cap) | `infgpu` ETW A-B-A-B, `IC < 38 PTI`, phase 78 ≤0.55 ms |
| **144-GPU** (1440p raw) | 3080 Ti: **do not promise 144** — target 51–57 native per §3 (WFI <20% buys +20–35%, i.e. ~60 FPS at best; physics). 5080: ≥105; 5090: ≥144 @ DLSS Quality, RT settings stated | `ngfx` 1440p: `fe__cycles_stalled_cmd_wfi_queue_sync < 20%`, `subchsw < 100` |
| **144-DISP** (FG displayed) | Base ≥48 @ 3× or ≥36 @ 4× **at shipped defaults**; generated-frame drop rate = 0; display locked at 144.00 Hz under FG (not 138.24 auto-VRR) | FG bench mode (below), PresentMon `100% IndFlip`, `CardTimes` FG cost measured |

### 4.2 Phase 0 — measurement lock (before any NS4 work)

1. Add an FG mode to `scripts/bench/buttercream-bench.ps1` (explicit `LARP_FRAME_GENERATION` multiplier, `LARP_PRESENT_QUEUE`, `LARP_FRAME_CAP=144`) and publish, per hardware tier, CPU ms/f (record/bind/submit) and GPU ms/f (`CardTimes`/`ngfx`) in the release build. Today `checkpoints.md` and the README contain no measured CPU/GPU ms/f table — every 144 claim is therefore uncheckable.
2. Resolve the 7800X3D vs 9800X3D gate conflict into one hardware matrix; state the target scene (Tour-Explosion vs Downtown Chaos) on every gate.
3. Add Rust CI (Windows runner: `cargo test --profile fast-rel` on portable crates, `clippy`, `fmt --check`) and a status-consistency test (§2.1). Generate `northstarV3.md` header + `STATUS.md` from §5 checkboxes mechanically.

### 4.3 Phase 1 — host tax first, deletion second (§7.2A, but gated)

Do Stage 1 (W25-L1, W26-L2, `S-08` −0.74–1.39 ms/f, `A-18`) and Stage 2 (capped-heap bypass, `heap_views` `SLOT_HEAP_VIEWS=246`, `B-12`) with the existing NS3-3.3 Done Gate (`>100k` draws, 0 mismatches, `stand*`/`stage_lists`/`bind_*` −>75%). Only then default-on `LARP_DIRECT_SM66_BINDLESS=1` + `LARP_NATIVE_GRC_FLUSH=1` on SM 6.6, and only after **one release** of burn-in delete `IndirectionTable`. The Week-1 "single coordinated flip" in §7.2A Stage 2 should be split: flip *after* the `BNT-105` pitch-black failure is root-caused, not alongside it.

### 4.4 Phase 2 — WFI first, decomposition never in the same week (§7.2B)

1. Async BLAS (`rt::buildq`, `B-13` snapshot) + dispatch fusion of the 384-dispatch regime (`NS3-8.3` Core #5) — the two largest named culprits (6.84% + 3.61% of WFI) — each with an `ngfx` A-B-A-B before the next.
2. Cross-frame tail/head overlap (NS3-9.2 Phase B) only after Phase 1, since overlap proof needs the CPU tax gone to see GPU effect.
3. Hi-Z recovery on ~674 loop-capped pixel shaders (`WL-S04`) + `PairCompactionPlan` (NS3-9.3) — shader work with `shader_ab ~b` per shader, never bytecode size (§3 law, correctly stated in the roadmap).
4. **Then** NS4-3 decomposition (`larp-upscale`/`larp-rt`) against green gates. If a crate extraction regresses IC or WFI, it waits — the Week-2 parallel schedule in §7.4 is the one change I would most strongly reject.

### 4.5 Phase 3 — guest acceleration, de-risked (§7.2A Stage 4 / NS4-4)

1. **Audio uncap first, alone** (`S-03`, 2-slot semaphore at `+0x3A_80B0`): single small change, removes the ~107 FPS ceiling that masks everything else. Do it before recomp work.
2. **One draw-loop prototype** of recomp v2 above `d3d12_xs` (not all loops): Stage-0 `hits > 0, fallback == 0`, `D3D12_DEBUG` 0 errors, visual-guard 0 FAIL, then generalise. Keep the stock fallback path permanently — a guest loop that can silently diverge is worse than the packet tax.
3. **Render/sim decoupling as a prototype with an input-latency gate** (PresentMon + DualSense timestamp, script/save pacing check), not a Week-3 milestone. If the title assumes render==sim, drop decoupling and spend the effort on `phase 78` dirty-entity deltas instead (NS3-4.2, already partially landed).

### 4.6 Phase 4 — generality and elegance (after 144 is real)

1. **NS4-5 `TitleProfile` before NS4-4 generalisation**: move `by_hash` rules into `larp-title-gtavi` first, so recomp lifting is scoped per build from day one (the roadmap schedules them in the same week; the cartridge must land first).
2. Retire `sites/table` + `by_hash` into generic `bvh_lift`/lowering, with the in-tree corpus proof that makes `397/397` true; until then, delete the number from `CREDITS.md` and §7.1.
3. Claim discipline: rename or fix every `DirectSegmentedRecorder` / `BoundaryBridgeLists` / `VirtualMipPool` reference to the real symbol (`SegmentPool`, `BoundaryBridgePlan`, `VirtualMipLedger`); state defaults next to every native claim; add the missing `larp-upscale`/`larp-rt`/`larp-shader-core` crates to the plan only when they exist.
4. Unify the plan's home: keep the authoritative plan in `buttercream-workflow` (it is the only place it exists) but mirror `STATUS.md` into `buttercream/docs/` at each release tag, so a code-only clone can see the plan's status. The current split is how my first report missed the roadmap entirely.
5. Keep the `<5` unpromoted `=0` flags rule and the 49→fewer checkbox discipline — NS3-4.4's sunset work is the model; NS4-3's `111 → ≤5` BurnIn target is right, but it must be enforced by the same mechanical check as §2.1, not by inspection.

## 5. Bottom line

The NorthStar V3 roadmap is a **genuinely strong engineering programme** — its Amdahl calibration, paper-crates diagnosis, 4-proof gate, and §7.2 bottleneck plans are better than anything my static audit could produce, and I adopt its §3 physics wholesale. It gets **native right** where it matters most (zero-DXC pure-Rust shader compiler, native CPU execution, VRAM-tiered memory) and **wrong** in the places a 144 Hz claim cannot afford: status numbers that disagree with each other, "native" used as a compiler-only claim, and a Week-4 gate that promises "144 Hz native on X3D / locked FG on midrange" without a single measured CPU/GPU ms/f table or FG bench mode to prove it.

**Completing NS3 as written will not give 144 Hz.** It will give a cleaner, faster, more honest 8.4/9.0 engine at ~105–122 FPS (7700X, Tour-Explosion) and ~51–57 FPS (3080 Ti 1440p). 144 Hz requires NS4 — and NS4 as scheduled is too ambitious in parallel (decomposition + recomp lifting + decoupling in Weeks 2–3, flip before evidence). Re-sequenced as Phase 0 measurement → Phase 1 host tax → Phase 2 WFI → Phase 3 de-risked guest lifting → Phase 4 generality, with 144 split into CPU/GPU/DISPLAY claims, it is achievable on X3D-class CPUs and on 5080/5090 at 1440p — and honestly unachievable, on this plan's own physics, on a 3080 Ti at 1440p raw.
