//! Targeted Big-5 wave-mode overrides (`FN2-4E-BIG5`).
//!
//! Offline DXIL forensics on the real retail containers in `created-shaders.bin`
//! (all validated with `dxil.dll`, 0 warnings) proved that three of the five
//! remaining large `shaders/replace/*.compute.hlsl` files were slowed down by
//! suboptimal `by_hash/whole.rs` wave rules rather than missing native codegen:
//!
//! - `2561af9577c47289` (`ptfx_CS_lightAtlas_Sprite`, 10,018 LOC, `vgprs=129`):
//!   `Rule::LanePairs` doubled every varying register across 129 VGPRs (Intel Arc
//!   `+540 MiB` GRF spill scratch) and doubled all 75 texture samples to 150
//!   (`222,932 B / 28,286 insts / 319 wave / 5,233 sel`, `+0.0538 ms/f`).
//!   Switching back to `Rule::WaveWideMade` yields `114,160 B (-48.8%) / 13,654
//!   insts (-51.7%) / 76 samp (-49.3%) / 47 wave (-85.3%) / 1,925 sel (-63.2%)`
//!   (16.4% smaller DXIL than `.hlsl`'s `136,472 B / 16,304 insts`), with all 3
//!   loops verified bounded (no runaway loop at `0x3978`).
//! - `f0c91b4d2578f5bf` (`CS_GenerateMaterialMasks`, 1,027 LOC, `vgprs=71`):
//!   `Rule::LanePairs` doubled 14 `textureLoad`s -> 28, 1 `sample` -> 2, and
//!   inflated `wave` ops `6 -> 180` (`122,060 B / 15,684 insts`, `+0.039 ms/f`).
//!   Switching to `Rule::WaveWideMade` yields `49,720 B (-59.3%) / 5,533 insts
//!   (-64.7%) / 14 tload (-50%) / 1 samp (-50%) / 4 wave (-97.8%)` with only
//!   `8 B LDS` and `1` cross-half barrier (plus 4 native Wave32 `quadOp`s).
//! - `2620618869072a85` (`CS_RTConstantCostShadowsTileClassificationNormalCones`,
//!   2,633 LOC, `vgprs=117`): switching `Rule::WaveWide` -> `Rule::WaveWideMade`
//!   drops `72,408 B -> 70,828 B`, `8,858 -> 8,610 insts`, `632 B -> 592 B LDS`,
//!   and `47 -> 41` barriers (`-6`). (Note: `.hlsl` also lifts 16 -> 64 lights/tile
//!   via 8 KiB LDS; keep `.hlsl` until owner decides on that cap lift.)
//!
//! Runtime kill-switch: `LARP_BIG5_RULE_FIX=0` restores the prior `by_hash/whole.rs`
//! rules (and distinct cache digests) for alternating-frame `shader_ab ~b` bisection.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use super::Rule;

pub(crate) const LIGHT_ATLAS_SPRITE: u64 = 0x2561_af95_77c4_7289;
pub(crate) const GENERATE_MATERIAL_MASKS: u64 = 0xf0c9_1b4d_2578_f5bf;
pub(crate) const SHADOW_TILE_NORMAL_CONES: u64 = 0x2620_6188_6907_2a85;

static BIG5_RULE_OVERRIDES_APPLIED: AtomicU64 = AtomicU64::new(0);
static BIG5_STAGE0_LOGGED: Once = Once::new();

#[cfg(test)]
thread_local! {
    static TEST_BIG5_RULE_FIX: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `LARP_BIG5_RULE_FIX` forced on or off inside unit tests.
#[cfg(test)]
pub(crate) fn with_big5_rule_fix<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_BIG5_RULE_FIX.set(self.0);
        }
    }
    let _restore = Restore(TEST_BIG5_RULE_FIX.replace(Some(on)));
    f()
}

/// Whether `LARP_BIG5_RULE_FIX` is active (default ON; `0`/`off`/`false`/`no` disables).
pub(crate) fn big5_rule_fix_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BIG5_RULE_FIX.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_BIG5_RULE_FIX")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Stage 0 activation counter: number of times a Big-5 rule override was returned.
#[allow(dead_code)]
pub(crate) fn rule_overrides_applied() -> u64 {
    BIG5_RULE_OVERRIDES_APPLIED.load(Ordering::Relaxed)
}

/// Returns the targeted `Rule` override for the Big-5 shaders when enabled.
pub(super) fn rule_override(h: u64) -> Option<Rule> {
    if !big5_rule_fix_enabled() {
        return None;
    }
    let rule = match h {
        LIGHT_ATLAS_SPRITE => Rule::WaveWideMade,
        GENERATE_MATERIAL_MASKS => Rule::WaveWideMade,
        SHADOW_TILE_NORMAL_CONES => Rule::WaveWideMade,
        _ => return None,
    };
    let hits = BIG5_RULE_OVERRIDES_APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
    BIG5_STAGE0_LOGGED.call_once(|| {
        eprintln!(
            "larp-shader: stage0 fn2_4e_big5 rule_overrides_applied={hits} first={h:016x}->{rule:?} (LARP_BIG5_RULE_FIX=0 reverts)"
        );
    });
    Some(rule)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::by_hash::{NO_RULES, Rules, rule_for_host, rules_for_with_phone};

    #[test]
    fn big5_overrides_apply_and_revert_cleanly_with_kill_switch() {
        let targets = [
            (LIGHT_ATLAS_SPRITE, Rule::LanePairs),
            (GENERATE_MATERIAL_MASKS, Rule::LanePairs),
            (SHADOW_TILE_NORMAL_CONES, Rule::WaveWide),
        ];
        for (h, prior) in targets {
            let before_hits = rule_overrides_applied();
            let (on_rule, on_digest) = with_big5_rule_fix(true, || {
                (
                    rule_for_host(h, true),
                    rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                )
            });
            assert_eq!(on_rule, Some(Rule::WaveWideMade), "{h:016x}");
            assert!(rule_overrides_applied() > before_hits, "Stage 0 counter did not advance for {h:016x}");
            assert_ne!(on_digest, NO_RULES, "{h:016x}");

            let (off_rule, off_digest) = with_big5_rule_fix(false, || {
                (
                    rule_for_host(h, true),
                    rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                )
            });
            assert_eq!(off_rule, Some(prior), "{h:016x}");
            assert_ne!(on_digest, off_digest, "kill-switch must yield distinct cache key for {h:016x}");
        }
        // Unrelated hashes stay untouched (including c06aa621 already WaveWideMade and 191ecaed None).
        with_big5_rule_fix(true, || {
            assert_eq!(rule_for_host(0xc06a_a621_12ff_ba4c, true), Some(Rule::WaveWideMade));
            assert_eq!(rule_for_host(0x191e_caed_66ee_a3b1, true), None);
        });
    }
}

#[cfg(test)]
mod forensic {
    use std::path::PathBuf;

    const BIG5: &[(&str, u64)] = &[
        ("c06aa62112ffba4c", 0xc06a_a621_12ff_ba4c),
        ("2561af9577c47289", 0x2561_af95_77c4_7289),
        ("2620618869072a85", 0x2620_6188_6907_2a85),
        ("191ecaed66eea3b1", 0x191e_caed_66ee_a3b1),
        ("f0c91b4d2578f5bf", 0xf0c9_1b4d_2578_f5bf),
    ];

    fn scratch_dir() -> PathBuf {
        PathBuf::from(r"C:\Users\Edward\.gemini\antigravity-cli\brain\63b5b75b-cbaf-4e1c-b96b-0c19f1325034\scratch")
    }

    fn load_containers() -> Vec<(String, Vec<u8>)> {
        let scratch = scratch_dir();
        let mut found = Vec::new();
        let mut missing = Vec::new();
        for &(name, _) in BIG5 {
            let cached = scratch.join(format!("{name}.retail.bin"));
            if cached.exists() {
                found.push((name.to_owned(), std::fs::read(&cached).expect("read cached retail bin")));
            } else {
                missing.push(name);
            }
        }
        if !missing.is_empty() {
            let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
            let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
            let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
            let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
            let mut need: std::collections::HashSet<&str> = missing.into_iter().collect();
            let mut seen = std::collections::HashSet::new();
            while let Some((len, tail)) = rest.split_first_chunk::<4>() {
                let n = u32::from_le_bytes(*len) as usize;
                let Some((c, tail)) = tail.split_at_checked(n) else { break };
                let h = blake3::hash(c).to_hex();
                let short = &h[..16];
                if need.contains(short) && seen.insert(short.to_owned()) {
                    let _ = std::fs::create_dir_all(&scratch);
                    let _ = std::fs::write(scratch.join(format!("{short}.retail.bin")), c);
                    found.push((short.to_owned(), c.to_vec()));
                    need.remove(short);
                    if need.is_empty() {
                        break;
                    }
                }
                rest = tail;
            }
            if !need.is_empty() {
                eprintln!("MISSING FROM created-shaders.bin: {need:?}");
            }
        }
        found
    }

    #[test]
    #[ignore = "offline retail container extraction & DXIL validation for Big 5"]
    fn big5_dump_and_validate() {
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::validator::Validator;
        use crate::dxbc::Container;

        let scratch = scratch_dir();
        let _ = std::fs::create_dir_all(&scratch);
        let mut validator = Validator::load(Validator::default_path().as_deref());
        let containers = load_containers();
        println!("Found {}/{} retail containers", containers.len(), BIG5.len());

        for (name, raw) in &containers {
            let parsed = Container::parse(raw).expect("parse container");
            let prog = crate::emit::translated_program(&parsed).ok();
            if let Some(p) = &prog {
                let cs_info = match &p.io {
                    crate::native::StageIo::Cs(cs) => format!(
                        "threads={:?} lds={}B wave64={} vgprs={} code={}B",
                        cs.threads,
                        cs.lds_bytes(),
                        p.wave64,
                        p.vgprs,
                        p.code.len()
                    ),
                    other => format!("{other:?}"),
                };
                println!("\n=== {name} ({cs_info}, raw={}B, rule={:?}) ===", raw.len(), crate::emit::by_hash::rule(&parsed));
                println!(
                    "  stripped_gone={} keep_lds_size_hash={:016x} idle_lds_reads={}",
                    crate::emit::by_hash::stripped_gone(&parsed),
                    crate::emit::by_hash::hash(&parsed),
                    crate::emit::by_hash::idle_lds_reads(&parsed)
                );
            }

            for (mode, w32) in [("w32", true), ("w64", false)] {
                let prev = TEST_HOST_WAVE32.replace(Some(w32));
                let res = crate::emit::translate(raw);
                TEST_HOST_WAVE32.set(prev);
                match res {
                    Ok(mut hs) => {
                        let out = scratch.join(format!("{name}.native_{mode}.dxil"));
                        std::fs::write(&out, &hs.dxil).expect("write dxil");
                        let val = match validator.as_mut() {
                            Ok(v) => match v.validate(&mut hs.dxil) {
                                Ok(()) => "OK".to_owned(),
                                Err(e) => format!("FAIL({e})"),
                            },
                            Err(e) => format!("NO_DXIL_DLL({e})"),
                        };
                        println!(
                            "  [{mode}] OK dxil={}B lds_meetings={:?} root_srvs={:?} root_uavs={:?} samplers={} val={val}",
                            hs.dxil.len(),
                            hs.lds_meetings,
                            hs.root_srvs,
                            hs.root_uavs,
                            hs.samplers.len(),
                        );
                    }
                    Err(e) => {
                        println!("  [{mode}] ERR: {e}");
                    }
                }
            }
        }
    }
}
