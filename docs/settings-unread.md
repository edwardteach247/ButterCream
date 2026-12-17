# Unread Settings & `FORMER_LEVELS` Reference (Build 1.0.2.1)

This document records the 15 `Page::Unread` (no runtime reader) settings and the
15 `FORMER_LEVELS` level-equivalence mappings identified by the static trace of
build `1.0.2.1` (`game_scarlett_master.exe`) in
`13-larp-rt` (`github.com/zeldapkmn/larp-RT`, commit `f42667c1`, GPL-3.0-or-later,
tracked as `W8E-1`), compared against ButterCreme's current
`crates/larp-game/src/settings.rs` and `crates/larp-hle/src/settings.rs`.

## Current Status in ButterCreme

- `crates/larp-game/src/settings.rs` currently defines only `Page::Picture` and
  `Page::Untested` — **`Page::Unread` and `FORMER_LEVELS` are not yet
  implemented** in code.
- The three newly discovered **live** fields from `13-larp-rt` `f42667c1` are
  already exposed on `Page::Untested` (`When::Reset`, `Kind::I32`, `QUALITY`):
  - `ambient_lighting_quality` (`+0x494`)
  - `particle_lighting_quality` (`+0x578`)
  - `volumetrics_raymarch_quality` (`+0x5E4`)
- All 15 unread fields remain registered on `Page::Untested` in `SETTINGS`. Every
  title-block field returns `Target::layer_default() == None` (the title's own
  block value is the default unless overridden in `settings.ini`, an env var, or
  a host preset).
- Four of the 15 are currently hidden from the F10 Graphics menu by
  `hidden_untested()` in `crates/larp-hle/src/settings/look.rs`, though still
  accepted in `settings.ini`.
- Several of the 15 remain referenced in ButterCreme's host preset value tables
  (`crates/larp-hle/src/settings.rs`) and `GFX_ULTRA` override; see notes below
  for two fields (`graphics_quality_preset`, `grass_lod`) that still have
  host-side consumers.

## The 15 Confirmed-Unread Settings (`Page::Unread`)

`QUALITY` denotes `low (0)`, `medium (1)`, `high (2)`, `ultra (3)`.
`SWITCH` denotes `off (0)`, `on (1)`.
All 15 entries use `Target::Field`, `env: None`, `When::Now`, and have no
runtime reader in the build `1.0.2.1` trace.

| # | ButterCreme Key | Offset | `Kind` | Default | Offered Choices in `SETTINGS` | Current ButterCreme Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `desired_fps` | `+0x49C` | `U32` | Title block (`None`) | `30`, `40`, `60`, `92`, `120`, `144` | `Page::Untested`; hidden in F10 by `hidden_untested()`; host presets write `144` |
| 2 | `graphics_quality_preset` | `+0x4AC` | `F32` | Title block (`None`) | `0`, `1`, `2`, `3` | `Page::Untested`; hidden in F10 by `hidden_untested()`; **still read on host** by `low_preset()` (`< 0.5`) |
| 3 | `texture_quality` | `+0x4D4` | `I32` | Title block (`None`) | `QUALITY` (`0..=3`) | `Page::Untested`; hidden in F10 by `hidden_untested()`; still referenced in preset tables |
| 4 | `volumetrics_quality` | `+0x4D8` | `I32` | Title block (`None`) | `QUALITY` (`0..=3`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 5 | `water_quality` | `+0x4DC` | `I32` | Title block (`None`) | `QUALITY` (`0..=3`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 6 | `async_compute_enabled` | `+0x4F0` | `Bool` | Title block (`None`) | `SWITCH` (`0`, `1`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 7 | `grass_lod` | `+0x518` | `F32` | Title block (`None`) | `0.25`, `0.5`, `0.75`, `1`, `1.5`, `2`, `4` | `Page::Untested`; shown in F10; **still written on host** by `LARP_DRAW_SCALE` (`Target::DrawScale`) |
| 8 | `ped_max_texture_quality` *(upstream: `people_texture_limit`)* | `+0x57C` | `I32` | Title block (`None`) | `QUALITY` (`0..=3`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 9 | `pom_quality` | `+0x584` | `I32` | Title block (`None`) | `QUALITY` (`0..=3`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 10 | `shadow_long_shadows` | `+0x5A8` | `Bool` | Title block (`None`) | `SWITCH` (`0`, `1`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 11 | `sharpen_intensity` | `+0x5B4` | `F32` | Title block (`None`) | `0`, `0.25`, `0.5`, `0.75`, `1`, `1.25`, `1.5`, `2` | `Page::Untested`; hidden in F10 by `hidden_untested()` |
| 12 | `ssro_sample_count` | `+0x5B8` | `I32` | Title block (`None`) | `1`, `2`, `4`, `8` | `Page::Untested`; shown in F10; still referenced in preset tables |
| 13 | `transfer_queues_enabled` | `+0x5C4` | `Bool` | Title block (`None`) | `SWITCH` (`0`, `1`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 14 | `water_reflection_ssr` | `+0x5F8` | `Bool` | Title block (`None`) | `SWITCH` (`0`, `1`) | `Page::Untested`; shown in F10; still referenced in preset tables |
| 15 | `map_msaa` | `+0x618` | `Bool` | Title block (`None`) | `SWITCH` (`0`, `1`) | `Page::Untested`; shown in F10; still referenced in preset tables |

### Related Excluded / Verified Fields

- `sharpenEnabled` (`+0x5B0`): intentionally omitted from `SETTINGS` (not one of
  the 15 `Page::Unread` entries). Its reader guards a sharpening pass skipped at
  upscaling modes `>= 2`, and build `1.0.2.1` selects only mode `6` or `7`.
- `hair_gpu_memory_budget` (`+0x51C`): **not** unread — the trace confirmed it
  has a live reader that sizes hair GPU pools.

## `FORMER_LEVELS` (15 Merged or Reordered Options)

In `13-larp-rt` `f42667c1`, options whose levels collapse to identical engine
behavior were deduplicated to the lowest representative value, with
`FORMER_LEVELS` mapping legacy `settings.ini` names/numbers `(was -> now)` onto
the collapsed choices.

**Not yet wired in ButterCreme:** all 15 options below remain on `Page::Untested`
with their unmerged choices (except `rt_directional_shadows`, which already
omits `low` via `QUALITY_MEDIUM_UP`).

| # | Key | Offset | `Kind` | `When` | Current ButterCreme Choices | Traced Merged Choices (`13-larp-rt`) | `same` (`was -> now`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `directional_shadow_quality` | `+0x4A0` | `I32` | `Reset` | `QUALITY` (`0..=3`) | `1280 (1)`, `1536 (0)`, `2048 (2)`, `4096 (3)` | none (reordered: `medium=1280 < low=1536`) |
| 2 | `lighting_quality` | `+0x4B4` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 3 | `reflection_quality` | `+0x4C4` | `I32` | `Reset` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` *(low halves size 128 vs 256)* | `2 -> 1`, `3 -> 1` |
| 4 | `subsurface_scatter_quality` | `+0x4C8` | `I32` | `Reset` | `QUALITY` (`0..=3`) | `low (0)`, `full (2)` | `1 -> 0`, `3 -> 2` |
| 5 | `alpha_transmission` | `+0x4F4` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 6 | `decal_quality` | `+0x500` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (2)` | `1 -> 0`, `3 -> 2` |
| 7 | `directional_screen_space_shadow_quality` | `+0x50C` | `F32` | `Now` | `0`, `1`, `2`, `3` | `0`, `0.25`, `0.5`, `0.75`, `1` *(title clamps `> 1` to `1`)* | `2 -> 1`, `3 -> 1` |
| 8 | `fur_display_quality` | `+0x514` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (2)` | `1 -> 0`, `3 -> 2` |
| 9 | `rt_directional_shadows` | `+0x588` | `I32` | `Now` | `QUALITY_MEDIUM_UP` (`1..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 10 | `rt_local_shadows` | `+0x58C` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 11 | `shadow_alpha_shadow_quality` | `+0x59C` | `I32` | `Now` | `QUALITY` (`0..=3`) | `1/4 (0)`, `1/2 (1)`, `full (2)` *(`ultra=3` is half-res)* | `3 -> 1` |
| 12 | `shadow_grass_shadows` | `+0x5A4` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 13 | `imposter_quality` | `+0x5D0` | `I32` | `Now` | `QUALITY` (`0..=3`) | `low (0)`, `high (2)`, `ultra (3)` | `1 -> 0` |
| 14 | `water_lighting_quality` | `+0x5EC` | `I32` | `Reset` | `QUALITY` (`0..=3`) | `low (0)`, `full (1)` | `2 -> 1`, `3 -> 1` |
| 15 | `world_height_shadow_quality` | `+0x614` | `F32` | `Now` | `0`, `1`, `2`, `3` | `0`, `0.25`, `0.5`, `0.75`, `1` *(title clamps `> 1` to `1`)* | `2 -> 1`, `3 -> 1` |
