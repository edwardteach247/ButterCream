# Speeding Up Guest RAGE — Full Writeup: Ideas, Expected Performance, Side Effects

- **Code base:** `buttercream` @ `595b3acb` (`origin/highfps`, audited in detached worktree `/tmp/opencode/buttercream-latest`).
- **Plan base:** `buttercream-workflow` @ `c2581b9`, `roadmap/northstarV3.md` (§3 physics, §7.1 scorecard, §7.2 bottleneck plans, NS3-4.1/4.2, NS4-4).
- **Status key:** **LANDED** = present in `595b3acb` and default-on unless stated · **PLANNED** = in the roadmap, not yet landed/default · **PROPOSED** = new idea in this writeup, not in the roadmap.
- **Honesty rule used throughout:** expected gains are stated with their basis (measured in-tree comment, roadmap Done Gate, or arithmetic from a measured share). Where a gain is an *upper bound* (serial critical path assumption) it is labelled as such. Savings are **not additive** — several ideas attack the same milliseconds.
- **Conversion used for estimates:** at the 7700X `infgpu` baseline of **15.27 ms/f (65.5 FPS)**, 1.0 ms/f saved = **+3.9 FPS**; at 1440p (3080 Ti, **22.52 ms/f, 44.4 FPS**), 1.0 ms/f = **+2.1 FPS**. Halving all guest RAGE (7.5 ms/f) would give 86.8 FPS `infgpu` — the theoretical guest-only ceiling.

## 1. Why guest RAGE is the wall

Guest RAGE is the original Xbox Series `game_scarlett_master.exe` (1.0.2.1, BLAKE3 `b99f876b…`) running natively as x86-64 inside `larp.exe` — no CPU emulation, no JIT. Its cost is therefore *real work done by the title*, not interpreter overhead, and it cannot be "optimised away" by a better backend. The measured split (`northstarV3.md` §3.1, 7700X, 7.0.0, 65.5 FPS):

| Component | ms/f | Share |
|---|---:|---:|
| Guest RAGE (`larp-image`) | **6.85–7.68** (11.7–13.1 Downtown Chaos) | **44.9–50.3%** |
| Host `larp` + CRT | 4.87 | 31.9% |
| Driver + D3D12 | 2.07 | 13.6% |
| Real Kernel + `ntdll` | 1.35 | 8.9% |
| **Total** | **15.27** | 100% |

The Amdahl consequence is the whole story: **even if host, driver and kernel cost dropped to 0.00 ms/f, unaccelerated guest RAGE caps 7700X below 152 FPS (76–85 FPS in Downtown)**. Conversely, guest work is *not* the 1440p bottleneck in the same way — there, GPU WFI is 46.82% (§7.2B). So guest acceleration buys `infgpu`/`MaxFPS` headroom and phase-78-related GPU idle; it does not by itself buy 1440p 144 Hz. Every idea below is tagged with which regime it actually helps.

At `595b3acb` the guest is already being accelerated on many fronts (§3). This writeup therefore answers both questions: what is already happening, and what remains — plus new ideas the roadmap does not contain.

## 2. Invariants (non-negotiable for every idea)

Taken from `northstarV3.md` §7.0 / §0 and `larp-recomp` headers; violating any of these has already produced a regression once:

1. **Retail binary is read-only forever.** All changes land in COW RAM or renamed, hash-stamped cache artifacts (`larp-bolt-<hash>.exe`, `BCBOLT01` footer) verified against `source_hash`, with lossless stock fallback.
2. **Fail-closed.** Every detour/recomp verifies exact retail bytes (prologue, jump-table entries, epilogue) and returns `Differs`/`Without` on mismatch — the original function runs. `larp-recomp/src/lib.rs:520-544`, `install_detour`.
3. **`.pdata` + TitleDb only.** RVAs, prologue masks and struct offsets live in `crates/larp-titledb/src/rvadb/`; no raw hex RVAs in `apps/`/`crates/` hot code (`architecture_lint 0/0/0` gate).
4. **Bit-exact or ULP-bounded for audio/math** (scalar reference tests, 0 audio pops/clipping). Performance tricks that change float behaviour are disqualified, however fast.
5. **Stage 0 → 1 → 2 → visual gate, in that order:** live default-on `hits > 0, fallback == 0` → real profiler artifact (`uProf`/`ETW`/`Tracy`, never a grepped log line) → interleaved A-B-A-B → `visual-guard VG_PENDING = 0`. No FPS-only sweeps; no `diag` builds for CPU ceilings.
6. **Default-on or deleted.** A flag with 0 live callers, or an off-by-default optimisation, is debt. NS3-4.4's flag sunset is the model.

## 3. What is already landed (the current baseline)

`larp-recomp` is default-ON (`LARP_RECOMP=0` disables all; per-subsystem `LARP_RECOMP_<X>=0` bisect switches; 6 cold cross-module lock/list detours default **OFF** after going net-negative — `crates/larp-recomp/src/lib.rs:4-10, 449-487`). Modules present at `595b3acb`:

| Module | Guest target(s) | Mechanism | Measured? |
|---|---|---|---|
| `sync.rs` (2,900 LOC) | `CriticalSectionLock` +0x4b40 (#2 hottest, 14,586 call sites), MPMC priority pop | Inline TTAS + `pause`, `WaitOnAddress` futex | No per-module number in code |
| `ns4_4c.rs` (1,200) | `CRIT_SECTION_LOCK` #1 hottest, `MATH_BestAxisSelect`, `STREAM_TestResidencyBit` | 43-byte **in-place** TTAS patch (no detour, preserves `.pdata`) | No |
| `render.rs` (5,016) | `BindShaderMaterialParams` +0x4da8bd0 (#4 hottest on render threads), `ClearBoundDescriptorSlots` (908 self) | Inline texture/root-constant/CBV-record chains | No |
| `lookup.rs` (3,542) | `LookupShaderParamSet` (#18), `OpenHashLookupU32` (#29) | Inline call chains, power-of-two probing | No |
| `alloc.rs` (1,062) | `AllocLcmBump` +0x31e30 (#5 hottest self) | `lcm(a,b)=a.max(b)` for power-of-two, remove `DIV`s | No |
| `ring.rs` (843) | Constant-ring bump alloc (4 entry points) | Remove nested calls + `div` | No |
| `spatial.rs` (1,403) | `SpatialRadiusCullAvx2` (#18) | Hoist SoA pointers, AVX2 | No |
| `core_rt.rs` (911) | Bitset plane helpers (3,423 / 2,075 / 1,299 xrefs) | Collapse 4–5 nested calls into one leaf | No |
| `wl_s08.rs` (2,979) | 7 functions: 4 audio DSP (biquad AVX2, cascade TDF-II, PCM f32→i16), `SYSDEP_BitPlaneDispatch`, `ENTITY_BucketPartition` (47,500 records), `RENDER_SubmitSubresourceBarriers` | AVX2, single-pass partition, zero-copy fast path | No — `code-no-build` landing (`c9214c6e`) |
| `rt_build.rs` (2,273) | `build_b` 0x3260DB0–0x3261FAD (4,606 B, phase 78) | Memoised SwissTable, TLS `Vec`, prefetch | **Yes: +0.7 FPS avg / +1.8 1% low / −1.6 ms p99** (ThinLTO PGO `infgpu`) |
| `jobs.rs`, `title_jobs.rs`, `stream_gc.rs`, `lod.rs`, `bucket_filter.rs`, `ext_find.rs`, `rt_ring.rs`, `tupdate.rs` | Job ring, hash lookups, GC handle release, LOD, draw-bucket dispatch, ext-list find, RT instance ring, pre-render bucket loop | Remove `DIV`s, inline thunks, batch-4 CAS claims, AVX2/AVX-512 release | No |
| `apps/larp/src/p78_parallel.rs` | `title+0x3261FD0` bucket builder | 8/4-worker slicing, `prefetcht0` 4-ahead (baseline ~5.4 ms/f, CPI 29.10) | **Yes: dt_us −24%** (860–1002 → 700–710 µs, `CHUNK=48`) |
| `crates/larp-gpu/src/rt/scene_graph.rs` | Retained SoA for phase 78 | Baked ON; dirty-entity delta patch (≤12.5% mutated), static/dynamic hysteresis | No FPS number; Stage-0 counters exist |
| `apps/larp/src/audio_slots.rs` | Audio mixer 2-slot handoff `+0x3A_80B0` | Buffer 6 FIFO slots atop retail 2 (8 total), default-ON, installed `run.rs:851` | No FPS number — it is a *ceiling* removal, see §4.1 |
| `crates/larp-bolt` | Guest (default) + host (`--target-module larp.exe`) | `.texthot` 2 MiB-aligned, 1–16 MiB budget (default 3, PGO script 4), `disp32`/`rel32`-only relocator, large-page placeholder remap | **Yes: 4 MiB guest BOLT +0.96% static `infgpu`** (NS3-4.1 partial) |
| `apps/larp/src/jobpool_look.rs`, `sync.rs` `WaitOnAddress` | Job wake | `spin → WaitOnAddress`/`WakeByAddressAll` | NS3-4.3: `WaitOnAddress` winner 56.7 vs `futex` 49.9 FPS, `SwapContext` 0.32% |

**Honest summary:** ~20 recomp modules exist, but only two have a measured FPS claim in-tree. The rest are plausible hotspot whacking whose aggregate effect has never been published as a single A-B-A-B delta. That measurement gap is Phase 0 of the plan in §7.

## 4. Idea catalogue

### A. Governors and ceilings — cheap, do first (remove caps before optimising averages)

#### A1. Audio mixer 2-slot → 8-slot handoff — **LANDED** (`S-03`)
`apps/larp/src/audio_slots.rs` detours the `WAIT` (+0x3A_80B0) and `TAKE` (+0x043A_6B40) functions so 6 FIFO slots buffer ahead of retail's 2. This removes the ~107 FPS semaphore ceiling that masked every other CPU win on `cpu144`-class runs.
- **Expected:** ~0 ms/f average; **unblocks >107 FPS** when audio-bound. It is a ceiling, not a speedup — do not count it in ms/f arithmetic.
- **Side effects:** extra buffering can add audio latency if the mixer thread is ever demoted (explicitly hard-excluded in `wl_s08.rs` — the `75-jinx` Ring-E demotion caused 0.4× slow-mo audio and was self-reverted upstream). Risk is low while `audio_slots` is the only change; re-verify with a latency probe, not just FPS, if it is ever combined with mixer-thread changes.

#### A2. Job-worker lost wakeup, ring-full wait, `Sleep` sites — **LANDED / PARTIAL** (`S-04`, `S-05`, `NS4-4` audit)
`S-04` (+0x221C381 lost wakeup) and `S-05` (+0x43c_3b46 / +0x43c_3c7c subrender 128-slot ring) are closed in NS3-8.1. Three guest `Sleep` sites in `cpu144` runs (+0xb789919, +0xb739bdc, +0x43ae2ad) are still only *audited*, not fixed.
- **Expected:** 0.1–0.3 ms/f on wake-heavy scenes; eliminates tail hitches (worse than average FPS). Each site is a ≤0.1 ms/f fix — the value is variance, not mean.
- **Side effects:** exact-wake semantics are fragile; a lost-wakeup "fix" that wakes spuriously burns the CPU it saves. Gate with `ETW SwapContext` (current: 0.32%) and `WaitOnAddress` counts, not FPS alone.

#### A3. `WaitOnAddress` everywhere, spin-look only briefly — **LANDED**
`sync.rs` writer futex and `jobpool_look.rs` striped beds use `spin → WaitOnAddress`. NS3-4.3 measured the winner clearly (56.7 vs 49.9 FPS vs `futex`; `spinlook` tombstoned at 50.8).
- **Expected:** already banked; remaining work is *not* revisiting spin lengths, which the data says loses.
- **Side effects:** `WakeByAddressAll` storms if the wake predicate is wrong; keep the exponential `1..=64` `spin_loop` backoff and audit any new waiter against the `SwapContext <3.5%` gate.

### B. Surgical recomp — hotspot whacking (the long tail)

The pattern that works: pick a function with a high self-time share and a call chain, inline the chain, remove hardware `DIV`s and thunk hops, keep byte-for-byte semantics. `wl_s08.rs`'s audio targets are the cleanest example (biquad #1 guest at 1.22% of guest CPU, cascade #2 at 1.12%).
- **Expected, honestly:** a 1.22% guest function that gets 2× faster saves **0.6% of guest = ~0.045 ms/f ≈ +0.2 FPS `infgpu`**. Hotspot whacking is a *long tail*: 20 such wins ≈ 0.2–0.4 ms/f ≈ **+1–2 FPS**. It is worth doing (cheap, safe, compounding), but anyone claiming 144 Hz from recomp whacking alone is doing arithmetic on hopes. Its real value is that it is the *only* guest technique that is provably safe.
- **Side effects:** each detour is a single-build (1.0.2.1) liability; a title update invalidates all of them at once (mitigated by `TitleProfile`, §F). In-place patches (`ns4_4c.rs`) avoid trampoline/iTLB cost but touch `.text` in COW RAM — they must never write the retail file. Audio DSP recomp must stay bit-exact/ULP-bounded or it ships pops.
- **What remains:** NS4-4C's intentionally deferred #9 (`+0x0538_3290..0x0538_3BA0`, 2,320 B OBB/AABB merge) — deferred for lack of full cold-path disassembly and live A-B-A-B. Do not force it; the deferral is the correct decision.

### C. Layout: BOLT + large pages (I-cache / TLB, not code speed)

Guest BOLT reorders hot functions into a 2 MiB-aligned `.texthot` (default budget 3 MiB, PGO script 4 MiB, max 16 MiB) and rewrites only `disp32`/`rel32`. Function bytes are otherwise untouched; moved slots become `E9 rel32` + `0xCC` poison; `.pdata2` is re-sorted.
- **Expected:** measured **+0.96% static `infgpu`** for 4 MiB guest BOLT; the NS3-4.1 gate (host IC miss <38 PTI from 53.22) is **not yet met** (8.3.0 shipped 58.91 PTI). Guest CPI/iTLB drop is the real target — unmeasured in-tree.
- **Side effects:** trampoline cost for unmoved callers (hence *pin* TitleDb/recomp RVAs — `pinned.rs`); `rel32` headroom clamps the budget; large-page VA alignment only materialises ~1/32 of ASLR loads without privilege (the placeholder `SEC_LARGE_PAGES` remap is the real fix, NS3-0.10/4.1); `SizeOfImage`/checksum must be restored or the loader refuses. Never combine guest BOLT with host BOLT in one A-B-A-B — they confound each other.

### D. Phase 78 / RT scene graph — the biggest guest-adjacent pole

Phase 78 (`title+0x3261FD0` bucket builder + `build_b` `0x3260DB0`) was **5.05 ms/f (6.0.0) → 3.87 ms/f (8.1.0)**; the Done Gate is **≤0.55 ms** (NS3-4.2). Whole-call memoisation was tried and failed (99.94% of frames mutate ≥1 dynamic entity) — but **<4% of ~12,000 TLAS instances change per frame**, which is what the landed retained-SoA delta patch exploits.
- **Expected:** if phase 78 is on the serial critical path, 3.87 → 0.55 ms saves **up to 3.32 ms/f ≈ +13 FPS `infgpu`** (upper bound). In practice part of it overlaps GPU work via the async `larp-rt-record` queue (`LARP_RT_ASYNC_RECORD`/`_ASYNC_TLAS`, default ON, measured `+1.2 FPS infgpu / +0.7 1440p`), so plan on **+5–10 FPS** from completing the pole, not +13.
- **Remaining work:** (1) `DEFAULT`-VRAM `build_b` `loop1/5` `ExecuteIndirect` (0.73 → <0.08 ms CPU claimed) — currently **default OFF, Bucket 4**: `UPLOAD`-heap version costs +0.87–1.17 ms downtown, so the DEFAULT-heap variant must prove it does not; (2) upstream dirty-entity delta hook at the guest transform/visibility sites with 1:1 parity against `p78_retained_soa` over 100k instances; (3) `record_queue.rs` inline put-site hook (superseded in part by the 256-slot wait-free `LF_RING`).
- **Side effects:** a stale TLAS delta is a *visual* bug (missing/misplaced geometry, ray-traced lighting), not a perf bug — hence the parity gate and `sx2k` visual-guard. Delta-patch correctness depends on the static/dynamic hysteresis (promote after 32 unchanged frames); a too-aggressive demote thrashes, a too-conservative one silently degrades to full rescan (safe, just slow — Stage-0 `p78_delta_patched`/`_skipped` counters must be watched).

### E. Lifting above `d3d12_xs` — the big bet (NS4-4 Stage 4) — **PLANNED, unproven**

Today the guest writes packets into command lists while `put < limit`, and the host forces `limit = 0`, so **every command arrives as a function call** (`crates/larp-gpu/src/lib.rs:4-8`). The guest therefore pays packet-formatting cost *and* the host pays per-call staging cost. The NS4-4 plan: build an `iced_x86` + `.pdata`-verified basic-block/loop lifter that rewrites the guest's hot draw-packet and compute-dispatch submission loops to emit **directly into `DirectSegmentedRecorder`** (`larp-d3d12-exec::SegmentPool`), never building fake `d3d12_xs` packets.
- **Expected (roadmap claim):** **−2.5–3.5 ms/f combined guest + host** (this is *combined* — do not attribute all of it to the guest; the host `draw::State::*` tax of 1.5–2.5 ms/f is the host half). At 15.27 ms/f that is **+11–15 FPS `infgpu`** if the claim holds. This is the only idea large enough to matter for 144-CPU, and it is also the only one with no prototype.
- **Side effects (the risk register):** packet semantics are subtle (root constants, descriptor tables, barriers, put/limit semantics); a lifter that drops one barrier class ships a *visual* regression that unit tests will not catch — only `D3D12_DEBUG` + `sx2k` + `explosions` visual-guard will. Fallback must be **per-loop** (lifted loop or original, never half-lifted). A lifter slower than the guest's own code is a net loss with extra steps. Debugability drops: the guest's stack no longer matches the retail binary.
- **Recommendation:** prototype **one** draw loop end-to-end (Stage-0 hits/fallback, `D3D12_DEBUG` 0 errors, visual-guard 0 FAIL, ETW A-B-A-B) before committing Week 3. If the prototype does not show ≥0.5 ms/f, stop — the rest of the catalogue is safer.

### F. Host-facing guest benefits (guest pays less because the host asks less)

- **Direct SM 6.6 bindless + native `grcContext::Flush`** — `LARP_NATIVE_GRC_FLUSH` is default-ON on SM 6.6 (`larp-bindless/src/flush.rs:58-80`, fail-closed otherwise), but `LARP_DIRECT_SM66_BINDLESS` still defaults **OFF** (`emit/mod.rs:518`), keeping the 4.75 MiB `IndirectionTable` and per-draw table staging. Flipping it is the NS3-3.3 Done Gate: >100k draws, 0 mismatches, `stand*`/`stage_lists`/`bind_*` **−>75%**, **+8–14% `infgpu`**. This is a *host* win (1.5–2.5 ms/f), but it removes work the guest's `grcContext::Flush` calls used to provoke — so it belongs in a guest-speedup writeup as the single largest *lever adjacent* to the guest.
- **`TitleProfile` cartridge (NS4-5)** — moving all 1.0.2.1 RVAs/`by_hash` rules into `larp-title-gtavi` (already in progress: Wave 43 migrated 33 hook/quirk descriptors) does not speed anything up directly. It makes every other idea in this writeup *survivable* across title updates instead of a one-build fossil. Do it **before** generalising recomp lifting, not alongside it.

### G. Render/sim decoupling 144/72 — **PLANNED, speculative**

Decouple 144 Hz camera + transform interpolation + D3D12 submission from 72 Hz heavy ped-AI/script ticks (`NS4-4`). `LARP_FRAME_AHEAD=2` (default is 1; `queue/ahead.rs`) is claimed at **+2.71 FPS** in `cpu144` R4 — but that is a *latency/pacing* effect, not guest throughput, and `render_sim_decouple` is still `false` in `larp-title-gtavi` (`hooks.rs:164`) and `larp-title-api` (`default_profile.rs` marks it `true` only for the generic profile).
- **Expected:** unproven; plan on **0–2 FPS** until a prototype proves otherwise, plus input-latency benefits if it works.
- **Side effects (the danger):** mission timers, physics, script pacing (`script_rate` at `+0x3E8_7E6E`), audio sync and save determinism all assume render == sim tick in places. A 2:1 sub-step that drifts visibly is a worse bug than 65 FPS. Prototype with an input-latency gate (PresentMon + DualSense timestamp) and a physics-drift check before any ship gate. **Last, not first.**

### H. New ideas not in the roadmap — **PROPOSED**

1. **Rank, then lift.** NS4-4's `.pdata` symbolication (resolve ETW/uProf RIPs against the 157k-entry `.pdata` table to rank the top 50 guest functions) should be built *first* and used as a hard budget: lift only functions whose measured self-time justifies the risk. The current catalogue has ~20 recomp modules with no ranking evidence; several may be worth <0.05 ms/f each. Expected: avoids wasted lifting; cost: one profiling wave.
2. **AVX-512/AVX2 tiering as a standard recomp pattern.** The occlusion AVX-512 rasteriser claims **−1.1 ms CPU/f** on 9800X3D (NS3-4.2, `d6162e7c`) and `S-13` adds an AVX2+FMA tier for Intel/Zen 2–3. Generalise: every scalar guest loop recomp gets `AVX-512 → AVX2+FMA → scalar` runtime dispatch with bit-exact reference tests. Expected: 0.3–1.0 ms/f on vector-heavy scenes (culling, bucket partition, transforms); side effect: register-pressure bugs and `vzeroupper` thrash if dispatch is per-call instead of per-function — dispatch once, cache the tier.
3. **Batch atomics everywhere `lock xadd` appears.** `tupdate.rs` already converts per-item `lock xadd` into batch-4 CAS claims. Audit the guest for other `lock xadd`/`lock cmp xchg` hot loops and apply the same batching with the same clamped-cursor proof. Expected: 0.1–0.3 ms/f on contended scenes; side effect: claim overshoot must be clamped exactly as `tupdate` does, or entities double-claim.
4. **Prefetch the pointer chase, don't just vectorise it.** Phase 78's CPI was **29.10** — a memory-latency problem, fixed by `prefetcht0` 4-ahead. Apply the same measurement (uProf CPI per function) to the next top-10 guest functions before vectorising anything; a prefetch hint is a 5-line change, a recomp is 500 lines. Expected: 0.1–0.5 ms/f per function if CPI > 10; side effect: prefetching wrong lines pollutes L1 — gate on CPI, not intuition.
5. **Move pure guest CPU off the render thread where dependency-proven.** `p78_parallel` already does this for the bucket builder (8/4 workers). The same treatment applies to spatial culling and bucket partition *only* where the RAGE dependency graph proves the work is independent of the render thread's next read. Expected: 0.5–1.5 ms/f of render-thread relief on multi-core hosts; side effect: **thread-safety assumptions in retail code are undocumented** — a race here is intermittent and scene-dependent. Require a dependency proof (not a test pass) per function.
6. **Sleep/yield audit beyond the 3 `cpu144` sites.** `grep` the guest for `Sleep`/`SwitchToThread` on hot paths (via `.pdata` symbolication, idea 1) and replace with `WaitOnAddress` where the wait predicate is a flag. Expected: hitch elimination, ~0 ms/f average; side effect: exact-wake correctness, as in A2.
7. **Guest working-set diet.** Keep the hot guest `.text` footprint inside Zen L2 via BOLT C3 clustering (already the design: max 256 KiB clusters) and measure *guest* IC miss separately from host. The host gate is <38 PTI; no guest PTI gate exists. Expected: 0.2–0.5 ms/f if guest IC miss is >40 PTI; side effect: none beyond BOLT's existing pinning discipline.

## 5. Expected-performance summary

| Idea | Status | Guest saving (basis) | `infgpu` effect @ 65.5 FPS | 1440p effect | Confidence |
|---|---|---|---|---|---|
| A1 Audio 2→8 slots | LANDED | Ceiling only (~107 FPS) | 0 avg; unblocks >107 | None | High (ceiling is real) |
| A2/A3 Wake fixes, `WaitOnAddress` | LANDED | 0.1–0.3 ms/f (hitches) | +0–1 FPS mean, big 1% low | None | High |
| B Hotspot recomp tail (~20 modules) | LANDED, mostly unmeasured | 0.2–0.4 ms/f (long-tail arithmetic) | **+1–2 FPS** (aggregate, unproven) | None | Medium |
| C Guest BOLT + large pages | LANDED | +0.96% measured | **+0.6 FPS** | None | High (measured) |
| D Phase 78 pole 3.87 → ≤0.55 ms | PARTIAL | ≤3.32 ms/f upper bound; plan on 1.5–2.5 | **+5–10 FPS** | GPU-idle relief, indirect | Medium (pole measured, overlap unknown) |
| E Lifting above `d3d12_xs` | PLANNED | −2.5–3.5 ms/f *combined* guest+host (roadmap) | **+11–15 FPS if claim holds** | Small (host staging) | **Low — no prototype** |
| F Direct SM 6.6 bindless flip | PLANNED ([~]) | Host: 1.5–2.5 ms/f (roadmap §7.2A) | **+8–14%** (Done Gate) | Small | Medium |
| G 144/72 decoupling, `FRAME_AHEAD=2` | PLANNED | +2.71 FPS claimed for `FRAME_AHEAD=2` (pacing) | **0–2 FPS** | None | Low |
| H1–H7 New proposals | PROPOSED | 0.2–1.5 ms/f aggregate (idea-dependent) | **+1–6 FPS** | None | Low–Medium |
| **Realistic aggregate (B+C+D+F, E excluded)** | | **~2.5–4.5 ms/f** | **~70–80 FPS `infgpu`** | ~44–47 FPS | — |
| **Aggregate with E (if prototype proves it)** | | **~5–7 ms/f** | **~82–100 FPS `infgpu`** | ~44–48 FPS | — |

**What this means for 144 Hz:** even the optimistic aggregate does not reach 144 FPS `infgpu` on a 7700X (that needs ≥9.27 ms/f saved, i.e. guest RAGE cut by ~75%). The roadmap's own numbers agree: 7700X target is 105–122 FPS, and native 144 needs an X3D part (132–150 on 7800X3D) *plus* everything above landing. Guest acceleration is necessary for 144-CPU; it is nowhere near sufficient alone, and it does almost nothing for 1440p raw (GPU WFI does). Anyone selling guest recomp as the 144 Hz answer is overselling by 2×.

## 6. Side-effects register (what can go wrong, and the guard)

| Risk | Triggered by | Guard (already in plan?) |
|---|---|---|
| Visual regression (stale TLAS, wrong packet) | D, E | Parity tests + `D3D12_DEBUG` 0 errors + `sx2k`/`explosions` visual-guard — **yes** |
| Audio pops / slow-mo | B (DSP), A1 | Bit-exact reference tests; demotion hard-excluded — **yes** |
| Float drift | B, H2 | ULP-bounded tests, `rcpps` + 2 NR steps — **partial** (per-module) |
| Intermittent race | H5 (thread move), A3 | Dependency proof per function — **no** (add it) |
| Single-build fossilisation | All recomp | `TitleProfile` + fail-closed byte checks — **in progress** (NS4-5) |
| I-cache / trampoline regression | C, B (cross-module detours) | Pin RVAs; in-place patches preferred (`ns4_4c`) — **yes** |
| I-cache bloat from dead code | B (cold detours) | Cold locks default OFF after going net-negative — **yes** |
| Title-update breakage | All | Fail-closed `Differs` → stock runs — **yes** |
| Debugability loss | E (lifter) | `.pdata` symbolication (NS4-4 item 1) — **planned, do first** |
| `dxc.exe` / HLSL creep | E (workgraphs) | Sunset `host/workgraphs.rs` or pure-Rust DXIL — **open** (NS3-4.2 §4) |
| Flag soup | All | `<=5` unpromoted `=0` flags; kill-switches for 1 release only — **yes** |

## 7. Sequencing — what we will actually do

1. **Phase 0 — Measure the guest (1 wave).** Build `.pdata` symbolication (NS4-4 item 1); publish the top-50 guest function ranking with CPI and self-time on `infgpu` + Downtown; publish the aggregate A-B-A-B delta of *all* current recomp modules on/off. Without this, every later claim is anecdote.
2. **Phase 1 — Governors.** Audio slots are landed; finish the `Sleep` audit (A2/H6) and `WaitOnAddress` hygiene. Cheap, low risk.
3. **Phase 2 — Phase 78 + layout.** Complete the pole (D: DEFAULT-heap `build_b` + upstream delta hook), ship guest BOLT as the default PGO Stage 3 (not opt-in), add a guest IC-miss gate (H7). Target: Tracy pole ≤0.55 ms with 0 GPU regression.
4. **Phase 3 — One lifting prototype (E).** One draw loop, full Stage 0–2 gate. Pass (≥0.5 ms/f, 0 visual failures) → generalise loop by loop; fail → abandon lifting, spend the effort on H1–H4.
5. **Phase 4 — Direct SM 6.6 flip (F).** NS3-3.3 Done Gate first; one release of burn-in; then delete `IndirectionTable`.
6. **Phase 5 — Genericity, then speculation.** `TitleProfile` extraction (F) before any recomp generalisation; 144/72 decoupling (G) last, only with an input-latency + physics-drift gate.

## 8. Bottom line

Guest RAGE is 45–50% of the CPU frame and the only component whose cost is real work rather than translation overhead — so it *must* be accelerated for any 144-CPU claim, and the roadmap is right to make it the centre of NS4-4. But the honest arithmetic is unglamorous: the landed recomp tail is worth ~1–2 FPS, BOLT ~0.6, phase 78 completion ~5–10, and the only idea large enough to matter (lifting above `d3d12_xs`, −2.5–3.5 ms/f combined) is the one with no prototype. Speed the guest up in that order, measure each step against the Phase-0 ranking, and 7700X `infgpu` plausibly reaches the 70–100 FPS band. 144 Hz itself needs X3D silicon and the host/GPU work alongside it — guest acceleration alone, however well executed, does not get there.
