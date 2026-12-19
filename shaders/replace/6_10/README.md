# SM 6.10 Triangle Position Fetch (`shaders/replace/6_10/`)

No duplicate `.hlsl` sources or placeholder `.dxil` binaries are stored in this folder:
`apps/larp/build.rs` (`queue_6_10`, lines 986–1014) already dual-compiles every
position-reading replacement shader directly from `shaders/replace/` when an SM 6.10
DXC (`DXC_6_10`, `%LOCALAPPDATA%\dilih\sm610-preview\dxc\bin\x64\dxc.exe`, or a
Windows Kits SM 6.10 DXC) is available.

## Verified Dual-Targeted Shaders (6 / 6 Position-Pool Readers)

Every shader declaring `positions` in its `.views` file already guards its pool
reads with:

```hlsl
#define RT_FETCH (__SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 10))
```

When compiled with `-T cs_6_10`, `RT_FETCH` resolves to `1`, replacing
`u254` (`rt_pool`) / `u248+` (`rt_instances*`) / `u252` (`rt_counts`) reads with
`RayQuery::CommittedTriangleObjectPositions()` (`BuiltInTrianglePositions`):

1. `08e50a381bf0a55d.compute.hlsl` (view 0 `positions`)
2. `0fa0a1fcb90a8d21.compute.hlsl` (view 0 `positions`)
3. `381ef16494cc782d.compute.hlsl` (views 0, 1 `positions`)
4. `41d9434155880e8a.compute.hlsl` (view 0 `positions`)
5. `6d7fe7745ab9c6d8.compute.hlsl` (views 0, 1 `positions`)
6. `8e5d070d8d4793ea.compute.hlsl` (views 0, 1 `positions`)

## Build Outputs & Runtime Gates

- **Build outputs:** `target/shader-replace/6_10/`, `heap-2097152/6_10/`,
  `indirection/6_10/`, and `indirection/heap-2097152/6_10/`.
- **Loader:** `crates/larp-gpu/src/shader_replace.rs` (`AT_6_10 = "6_10"`).
  `reads_positions()` checks the compiled DXIL bindings for `u254 space1`; once
  all active replacements omit `u254`, `crate::posfetch::skip_copies()` turns `true`
  and `crate::rt` skips `RtTrianglesNode` position-pool copies while adding
  `ALLOW_DATA_ACCESS` (`0x100`) to BLAS builds.
- **Activation (`crates/larp-gpu/src/posfetch.rs`):**
  - Native GA (Agility SDK 1.621+ / SM 6.10 drivers): auto-ON when `SM >= 0x6a` and
    `rt_tier >= 11` (`LARP_SM_6_10=0` disables).
  - Preview bootstrap: opt-in `LARP_RT_POSITION_FETCH=1` loads Agility
    `1.722.0-preview` (`D3D12-sm610\D3D12Core.dll`, requires Developer Mode).
