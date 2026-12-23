# Upstream Sync Guide (`jfmmm/jf-pc-native-controls`)

- **Upstream repo:** `https://git.gtahub.st/jfmmm/jf-pc-native-controls` (Forgejo)
- **Tracked clone:** `runs/buildwatch-audit/repos/109-jf-pc-native-controls` (entry #107 in `repo_manifest.json`)
- **Synced commit:** `d0c7879` (`v1.3.3`, `2026-12-22`) — recorded in `SYNC_COMMIT`
- **License:** `GPL-3.0-or-later` (credits: `Night6767` build 22p, `FiveNine/truekeys`, `meonline42` PR #3860, Darner/`TrustNo1`, `nicolasferreiraxn` `larpcity/larp#1469/#2092`, `ch3bastian`/`eitchtee` #2)

## File Mapping

| Upstream (`109-jf-pc-native-controls`) | ButterCream (`ButterCream/`) | Adaptation |
| --- | --- | --- |
| `apps/native-mod/src/{analog_sdk,chords,item_use,middle_finger,migrate,native_dial,native_gym,native_input,native_live,native_meditation,native_pool,native_rev,native_steer,nitrous,phone_overlay,photo,presets,prompt_rebind,vehicle_menu,wardrobe,wheel_keys}.rs` + `*.tsv` + `last_release_bindings.ini` | `crates/larp-native/src/*` | Kept verbatim; `lib.rs` replaces DLL glue (`DllMain`/`setup`/`image`/`overlay`/`phone_mouse`/`phone_only`/`window`) with direct in-process `larp_native::install()` |
| `crates/larp-hle/src/mouselook/phone.rs` | `crates/larp-hle/src/mouselook/phone.rs` | Default dot rethemed to Berry Rose `#F06E9C`; `standalone::phone_only` -> `native::phone_only` |
| `crates/larp-hle/src/native.rs` | `crates/larp-hle/src/native.rs` | `standalone::dir` -> `native::config_dir`; `LARP_PHONE_TOUCH` standalone toggle; `mnk::enabled` -> `mouse::mnk_enabled` |
| `crates/larp-hle/src/steering.rs` | `crates/larp-hle/src/steering.rs` | Verbatim (`vehicle::driven_type()` added to ButterCream `vehicle.rs`) |
| `crates/larp-game/src/prompts/{mouse,added}.rs` | `crates/larp-game/src/prompts/{mouse,added}.rs` | Verbatim; wired into ButterCream `prompts.rs` + `prompts/hook.rs` (SVG mouse icons also benefit default KBM mode!) |
| `crates/larp-hle/src/settings/{binds,gamesettings,i18n,keychanges,panel}.rs` + `panel/*` + `i18n/*` + `i18n.toml` | `crates/larp-hle/src/settings/*` + `crates/larp-hle/i18n/*` | `panel/paint.rs` rethemed to **Whipped ButterCream & Berry Espresso** (`#120E0C..#342922`, `#F4C97A` Gold + `#1A110C` ink, `#F06E9C` Berry Rose, `#FFF5E4` Cream); `panel.rs` uses `native_prefs as mnk` instead of mutating `gameinput/mouse.rs` |

## Sync Recipe

```powershell
$jf = "C:\projects\GTAVI CL\runs\buildwatch-audit\repos\109-jf-pc-native-controls"
git -C $jf fetch origin
$base = (Get-Content "crates\larp-native\SYNC_COMMIT").Trim()
git -C $jf diff "$base..origin/main" -- `
  apps/native-mod/src `
  crates/larp-hle/src/mouselook/phone.rs `
  crates/larp-hle/src/native.rs `
  crates/larp-hle/src/steering.rs `
  crates/larp-game/src/prompts/mouse.rs `
  crates/larp-game/src/prompts/added.rs `
  crates/larp-hle/src/settings/binds.rs `
  crates/larp-hle/src/settings/gamesettings.rs `
  crates/larp-hle/src/settings/i18n.rs `
  crates/larp-hle/src/settings/keychanges.rs `
  crates/larp-hle/src/settings/panel.rs `
  crates/larp-hle/src/settings/panel `
  crates/larp-hle/i18n
```
Apply clean deltas, keep `paint.rs` ButterCream colors and `phone.rs` `#F06E9C` default, run `cargo test -p larp-game -p larp-hle -p larp-native --lib`, bump `SYNC_COMMIT`.
