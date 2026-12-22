# Retained Z-ROX Attribution Notice (GPL-3.0 §7(b))

ButterCream's benchmark director and in-process section linker now run on the
vendored **VIper Framework v0.3.12** SDK (`third-party/viper/`,
`https://github.com/viper-community/viper`, `GPL-3.0-or-later`). The legacy
`Z-ROX` SDK dependency, `Play-ButterCreme-ZROX.cmd`, `LARP_ZROX`, and
`zrox_trainer.dll` loader have been removed.

In accordance with **GPL-3.0 Section 7(b)**, this notice is preserved because
the following components retain derived code, RVAs, hashes, or methods from
**Z-ROX**, created by **KLVS and the Z-ROX contributors**:

- **In-process PE32+ parser & section linker (`crates/viper-link/src/pe.rs`, `src/lib.rs`):** derived from `zrox-patch`.
- **Benchmark director (`tools/viper-bench/src/director.rs`, `src/character.rs`):** retains the `SET_ENTITY_COORDS` command hash, explosion kind table, and four prologue-verified build-1.0.2.1 ped-outfit sites/helpers.

Every copy, port, translation, adaptation, or derivative work that reuses these
components, tables, addresses, or methods must keep this notice and visibly
credit **"KLVS and Z-ROX"** in its documentation and runtime/about text.
