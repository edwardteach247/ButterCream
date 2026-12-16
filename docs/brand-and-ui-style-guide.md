# ButterCreme Official Brand & UI Style Guide

> **Canonical Design Source of Truth** for all AI agents and contributors across **`ButterCreme-FullNative`** (in-game overlays, menus, banners, README/docs) and **`ButterCreme-Launcher`** (WinForms GUI, icons, console output, README/docs).
>
> **Core Rule:** Whenever you add or modify any UI surface, menu, overlay, telemetry bar, launcher panel, badge, icon, or documentation hero, **always use these official ButterCreme tokens and principles** — never introduce generic blue/slate defaults or carry over upstream fork colors (Darner plum/lilac/hot-pink, Vodka orange, KittyGasm cyan/pink, stock `larp` slate-blue).

---

## 1. Official Brand Color Palette ("Whipped Buttercreme & Berry Espresso")

All surfaces across both repos standardize on this single warm dark-cocoa + whipped-gold + berry-rose palette:

### Core Tokens
| Role | Token Name | Hex | RGB (`u8`) | Primary Usage |
| --- | --- | --- | --- | --- |
| **Main Brand Color** | `--accent` *(Whipped Buttercreme Gold)* | **`#F4C97A`** | `(244, 201, 122)` | Primary brand accent, active values, slider fills, top gradient start, primary Launch/CTA fill, active borders, shader compile bar |
| **Main Brand Hover / Light** | `--accent-bright` *(Warm Vanilla Cream)* | **`#FFDE9E`** | `(255, 222, 158)` | Launch button hover, selected row gradient end |
| **Secondary Accent** | `--accent-2` *(Berry Frosting Rose)* | **`#F06E9C`** | `(240, 110, 156)` | Top/left gradient end-stop, active edit/rebind bar, pending staged-change dot, right-panel accent highlight, cupcake cherry/glaze, badge secondary |
| **Secondary Accent Deep** | `--accent-2-deep` *(Raspberry Glaze)* | **`#C84B7A`** | `(200, 75, 122)` | Shading, berry gradients, modal dividers |
| **Primary Canvas** | `--bg` *(Dark Espresso)* | **`#120E0C`** | `(18, 14, 12)` | Base panel background, Launcher window canvas, dark badge base |
| **Elevated Surface** | `--bg-elevated` *(Mocha Roast)* | **`#1B1512`** | `(27, 21, 18)` | Title bars, Launcher cards, elevated headers, shields.io `labelColor` |
| **Interactive Surface** | `--surface` *(Cocoa Velvet)* | **`#261E19`** | `(38, 30, 25)` | Secondary buttons, input fields, meter tracks, inactive tabs |
| **Hover / Selected Base** | `--surface-hover` *(Warm Cocoa)* | **`#342922`** | `(52, 41, 34)` | Selected row base (blended 20% toward `--accent`), hovered cards |
| **Selected Card Tint** | `--card-sel` *(Warm Selected Cocoa)* | **`#30241D`** | `(48, 36, 29)` | Active Launcher preset card fill |
| **Primary Action Soft Fill** | `--btn-pri` *(Caramel Mocha)* | **`#402E23`** | `(64, 46, 35)` | Secondary highlighted Launcher buttons (paired with `#F4C97A` border) |
| **Structural Divider** | `--border` *(Toasted Cocoa)* | **`#3E3129`** | `(62, 49, 41)` | 1px hairlines, horizontal rules, inactive card borders |
| **Strong Frame** | `--border-strong` *(Caramel Edge)* | **`#665142`** | `(102, 81, 66)` | Panel outer frames, slider tracks, focused control borders |
| **Primary Ink** | `--fg` *(Vanilla Frosting)* | **`#FFF5E4`** | `(255, 245, 228)` | Primary text, headings, slider thumb, active numbers (`>16:1` on `#120E0C`) |
| **Muted Ink** | `--fg-muted` *(Warm Oat)* | **`#CBB9A6`** | `(203, 185, 166)` | Subtitles, hints, secondary F9 labels, Launcher descriptions |
| **Subtle Ink** | `--fg-subtle` *(Cinnamon Mist)* | **`#8C7868`** | `(140, 120, 104)` | Disabled items, placeholders, inactive glyphs |
| **Ink on Gold Accents** | `--accent-fg` *(Deep Espresso Ink)* | **`#1A110C`** | `(26, 17, 12)` | Bold text ON `#F4C97A` / `#FFDE9E` buttons, active tabs, and selected rows (`11.4:1` WCAG AAA) |
| **Status: OK / Cool** | `--ok` *(Mint Cream)* | **`#6EE7A8`** | `(110, 231, 168)` | `"now"` immediate tags, ready checks, Frame Gen FPS, cool GPU temp |
| **Status: Warn / Warm** | `--warn` *(Salted Caramel)* | **`#F5B942`** | `(245, 185, 66)` | `"next start"` / `"environment"` tags, warm GPU temp, shader-stutter warning |
| **Status: Danger / Hot** | `--danger` *(Cherry Glaze)* | **`#F26D7D`** | `(242, 109, 125)` | Error cards, critical FPS drop bars, hot GPU temp |

### Built-In Selectable In-Game Themes (`LARP_OVERLAY_THEME` & F10 `Menu theme`)
Default is **`buttercreme`**. Always route new in-game colors through `larp_gpu::overlay::palette()` / helpers rather than hardcoding raw RGB arrays:
1. **`buttercreme`** *(Default)* — Dark Espresso `#120E0C`, Whipped Buttercreme Gold `#F4C97A`, Berry Frosting Rose `#F06E9C`, Vanilla `#FFF5E4`.
2. **`velvet`** *(Red Velvet)* — Dark Cocoa `#140C0F`, Berry Rose `#F06E9C`, Buttercreme Gold `#F4C97A`, Vanilla `#FFF5E4`.
3. **`midnight`** *(Vice Night)* — Deep Night `#0E111B`, Buttercreme Gold `#F4C97A`, Neon Berry `#F06E9C`, Crisp Ice `#F4F7FF`.
4. **`obsidian`** *(Minimal Dark)* — Pure Charcoal `#0C0C0C`, White `#F5F5F5`, Muted Slate `#A3A3A3`.
5. **`frosting`** *(Light Mode)* — Warm Cream `#FAF4EC`, Caramel Gold `#B87A1E`, Deep Berry `#C84B7A`, Deep Espresso Ink `#1A110C`.

---

## 2. Core UI & Visual Design Principles

1. **Contrast & Readability First (Bright Sky & Dark Night Safe):**
   - **Never put white text on `#F4C97A` Buttercreme Gold or `#FFDE9E` Cream.** Always use **Deep Espresso Ink (`#1A110C`)** on gold buttons, active tabs, and selected rows (`11.4:1` contrast).
   - Keep in-game overlays readable over both sunlit Vice Beach skies and dark neon Vice City nights via warm dark-espresso backdrops (`#120E0C` / `#1B1512`) and crisp `1px` frames (`#665142` or warm oat glass outline).
2. **Signature Dual-Stop Accent Chrome (`#F4C97A → #F06E9C`):**
   - Our visual signature across both the game and launcher is a crisp **Whipped Buttercreme Gold → Berry Frosting Rose** gradient accent bar:
     - `2px` horizontal top gradient stripe on bordered in-game text panels (`overlay.rs`: Classic F10, F9 Full/Medium, Top Shader Compile Banner).
     - `2px` vertical left gradient accent bar on the Sleek F9 Painted Telemetry Pill (`overlay/painted/small.rs`).
     - `3px` horizontal top gradient stripe on the WinForms Launcher window (`launcher.ps1`).
   - Use **Buttercreme Gold (`#F4C97A`)** for primary focus/selection/progress, and **Berry Frosting Rose (`#F06E9C`)** for secondary emphasis (active edit/rebind indicator, pending staged-change dots, modal highlights, warnings/accent tags).
3. **Single Source of Truth for Colors (No Hardcoded Upstream Leftovers):**
   - In `ButterCreme-FullNative`, every overlay/banner/panel (`overlay.rs`, `overlay/perf.rs`, `overlay/painted/*`, `pipeline/make.rs`, `settings/look.rs`, `settings/menu.rs`) must read from the centralized `OverlayPalette` / `LookPalette` / ButterCreme `paint.rs` tokens.
   - Changing any UI theme or env var (`LARP_OVERLAY_THEME`, `LARP_PANEL_*`) must have **0% shader-cache impact** (`manifest.rs` allowlist) and **0% gameplay FPS overhead** when overlays are hidden (`overlay::shown() == false` single atomic check).
4. **Cupcake Mascot Emblem (`assets/buttercreme-cupcake.svg` & Vector Header Badges):**
   - **Silhouette:** Circular Dark Espresso badge (`#120E0C → #261E19`) framed by a `#F4C97A → #F06E9C` gradient ring (pops cleanly on both GitHub Light and Dark themes), fluted cocoa-caramel wrapper cup (`#5C4334` / `#8C664C`), 3-tier swirled Whipped Buttercreme frosting (`#F4C97A → #FFF5E4`), glossy Berry Frosting cherry on top (`#F06E9C → #C84B7A`), and tasteful pastel sprinkles (`#F06E9C`, `#F4C97A`, `#6EE7A8`, `#FFF5E4`).
   - **In-App Rendering:** Use zero-dependency vector/GDI drawing (`look.rs` `Canvas` in-game beside `BUTTERCREME SETTINGS`; cached `Format32bppPArgb` GDI+ bitmap + `32×32` dynamic window icon in `launcher.ps1`) so release zips stay tiny and flicker-free.
5. **GitHub `README.md` & Badge Conventions:**
   - Top of `README.md` uses a centered `<p align="center">` Cupcake hero (`assets/buttercreme-cupcake.svg`) + centered `<h1>` + `for-the-badge` shields.io badges using `labelColor=1B1512` and brand fills `F4C97A`, `F06E9C`, `6EE7A8`.
6. **ButterCreme-Launcher UX Principles:**
   - **Flicker-free dark WinForms:** `Enable-DarkTitleBar`, `Set-DoubleBuffered`, `Invoke-LockedRedraw` (`WM_SETREDRAW`), and cached `Format32bppPArgb` decor bitmap.
   - **Scrollable Graphics Presets (Step 4):** Keep presets in progression order (`Max FPS` → `Balanced (1440p)` → `Standard Series S` → `Standard Series X` → `Max Settings (1440p → 4K)` → `Use In-Game Menu Selections`) inside a bordered `AutoScroll` container with working mouse-wheel forwarding and `ScrollControlIntoView`.
   - **Respect `"Use In-Game Menu Selections"` (`ingame`):** Never pass `--console` or graphics `LARP_*` env locks in `ingame` mode (and don't re-import `f10-sync.json` into env locks) so every F10 setting stays editable and persists across **F10 → System → Restart** and Launcher relaunches.
7. **Safety Guardrails:**
   - **Do NOT rename the raw Win32 game window title `"larp"`** without updating `scripts/bench/buttercreme-bench.ps1` and profiling scripts that match window title `"larp"`.
   - **Visual Verification:** Whenever modifying UI, overlays, SVG assets, or launcher layout, always capture PNG screenshots (via `-CaptureWorld`, `DrawToBitmap`, or SVG rasterization) and inspect them directly with `read_file` before committing.
   - **GPL-3.0 Attribution:** Credit upstream UI inspirations/ports (e.g., `skuza-oss/vodka` for `OverlayPalette` / `LARP_OVERLAY_THEME` / `Band::Slider`, `TrustNo1/Darner` for painted F10 layout foundation, `hawttawtyprincess/CNF-KittyGasm` for sleek F9 pill foundation) in commits, `CREDITS.md`, and `README.md`.
