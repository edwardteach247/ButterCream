# Translating the menu

The menu's text is in one file for each language: `<language>/menu.ftl`, in the [Fluent](https://projectfluent.org/fluent/guide/) format. English (`en/menu.ftl`) is the source: the `#` lines above its messages say where each one shows, what it is in the game and how much room it has. Read them: a word such as "Focus" or "Smoke" has several meanings, and only one is right.

## Trying it without building the mod

1. Put your file at `mods\native-input\i18n\<language>\menu.ftl` (for example `i18n\de\menu.ftl`).
2. Open the menu (F2) and choose it with the arrows in the Settings tab. `language-name` in your file is what it is called there.
3. Open the menu with F2. After a change to the file, close the menu and open it again.

Messages you leave out show in English. A line with a mistake in it is left out as well; with `Log = 1` in the same file, `native-input.log` says which. Save the file as UTF-8.

## Rules

- Change only what is after the `=`. The id before it stays.
- Keep what is in braces, such as `{ $action }`, and put it where your language wants it.
- Counts have a form for each plural your language has, as in `changes-title`: `[one]`, `[few]`, `[many]`, and `*[other]`, which is always there.
- Names of keys (`Ctrl`, `Space`, `Esc`) stay as the keyboard picture in the menu has them. Names of files, WAINK, Zombix, JF NATIVE INPUT and VODKA are not translated.
- When a line names a button, a tab or a setting of this menu, use the same words as that button, tab or setting has in your file.
- The game's own settings (Interact, Aiming, Hold, Press, and the way to them) are to be as the game shows them in your language. If you have not seen them there, leave them in English.
- The width is in the menu's own measure. Shorter is better than smaller: only the tabs, the category buttons and the choices get smaller letters when they do not fit; anything else is cut with "…".
- A space where a line must not end (before `:` in French, for example) is U+00A0.
- Say it as a player would, not word by word.

## Adding it to the mod

Put the file in `crates/larp-hle/i18n/<language>/` and add a line to `LANGUAGES` in `crates/larp-hle/src/settings/i18n.rs`, with `checked: false`. It then shows only for who chooses it in the Settings tab. `checked` becomes `true` once someone who speaks it has read the whole menu in the game: from then on it shows by itself where Windows is in that language.

`cargo test -p larp-hle --lib -- settings::` says what has other arguments than English and what does not fit; `PANEL_LANGUAGES` set to `de it` keeps the slow part of it, `every_language_fits`, to those. With `PANEL_PICTURES` set to a folder, `every_language_fits` also saves a picture of every page there (`fr-*.ppm`).

## The languages there are

Those the game has. **None but English has been checked by someone who speaks it**: corrections are welcome, a single line too.

| Folder | Language |
|---|---|
| `en` | English, the source |
| `fr` | French |
| `de` | German |
| `it` | Italian |
| `es-ES` | Spanish (Spain) |
| `es-MX` | Spanish (Latin America): only what differs from `es-ES`, the rest comes from there |
| `pt-BR` | Portuguese (Brazil) |
| `pl` | Polish |
| `ru` | Russian |
| `ja` | Japanese |
| `ko` | Korean |
| `zh-Hans`, `zh-Hant` | Chinese, simplified and traditional |

## Words

One word for one thing, everywhere. The French below is ours: it has not been compared with the game's own French text.

| English | What it is | French |
|---|---|---|
| key binding, key | which key does what | touche |
| default | as the mod came | par défaut, défaut |
| hold | keep the key down | maintenir |
| toggle | press once for on, again for off | sans maintenir |
| aim | point a weapon | viser, visée |
| steady aim | slower mouse through a scope | visée stable |
| scope | a rifle's | lunette |
| cover | behind a wall | à couvert |
| focus | the camera turns to something of interest | regarder le point d'intérêt |
| special ability | the character's power | capacité spéciale |
| sidearm | pistol | arme de poing |
| long gun | rifle, shotgun | arme longue |
| melee weapon | knife, bat | arme de corps à corps |
| weapon wheel | the round menu | roue des armes |
| flashlight | in hand or on a weapon | lampe de poche, lampe |
| steering | with the mouse | conduite (tab), direction (sensitivity) |
| throttle | an aircraft's engine power | gaz |
| yaw | the nose turns left or right | lacet |
| roll | the wings tilt | roulis |
| pitch | the nose goes up or down | piquer du nez, lever le nez |
| phone dot | where the finger is on the phone | point |
| trackball | the phone moved step by step | Trackball |
| LAB | experiments | Labo |
