# Vendored VIper Framework SDK (`v0.3.12`)

This directory contains an unmodified snapshot (except making each `Cargo.toml`
standalone without a parent workspace) of the `#![no_std]` Rust SDK crates from
**VIper Framework**:

- **Repository:** `https://github.com/viper-community/viper`
- **Tag:** `v0.3.12`
- **Commit SHA:** `360035e9f8290f2b0677ea3a04cc0ff3d4c976a7`
- **License:** `GPL-3.0-or-later` (see [`LICENSE`](LICENSE))
- **Crates included:**
  - `crates/viper-layout` (build signatures, RVAs, struct offsets, `VIPRLNK1` ABI v2, `GameTable`)
  - `crates/viper-rt` (`#![no_std]` runtime helpers over game IAT slots)
  - `crates/viper` (`#![no_std]` typed mod SDK used by `tools/viper-bench`)

Keeping these three crates vendored allows `ButterCream` (`crates/viper-link` and
`tools/viper-bench`) to build offline and reproducibly with zero dependency on any
external sibling folder (replacing the legacy local `Z-ROX` snapshot).
