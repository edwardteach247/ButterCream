//! Verifies that `larp_shader::SWITCHES` matches the switch names read by
//! `larp-shader`'s sources (ported from `04-jaxe` `0401b6b`,
//! `switches_tests::switches_are_what_the_translator_reads`).

use std::collections::BTreeMap;

/// Switches the translator reads that are keyed per program by
/// `larp_shader::emit::by_hash::rules_for` instead of `larp_shader::SWITCHES`.
const KEYED_PER_PROGRAM: &[&str] = &[
    "LARP_BIG5_RULE_FIX",
    "LARP_GONE_ALL",
    "LARP_HAZE_BLUR_INVARIANT",
    "LARP_MIP_BIAS",
    "LARP_NO_VIGNETTE",
    "LARP_PHONE_SCREEN",
    "LARP_PROBE_TEMPORAL_32F",
    "LARP_SAMPLER_SECONDARY_BIAS",
    "LARP_ULTRA_GI_REFLECTIONS",
    "LARP_VIEW_BASES",
    "LARP_W3_FOLIAGE_HIST",
    "LARP_WHOLE_PLACES",
];

/// Switches the crate reads that do not change standard translation output:
/// adapter/host/debug/validator/DXC locators, non-mutating audits and pass
/// instrumentation, build-time source digests, and offline/test-only inputs.
const NOT_TRANSLATION: &[&str] = &[
    "LARP_ADAPTER",
    "LARP_AUDIT_DIR",
    "LARP_AUDIT_MAX_WAVE",
    "LARP_AUDIT_OUT",
    "LARP_BIG5_OUT_DIR",
    "LARP_CACHE_DIR",
    "LARP_CORPUS",
    "LARP_D3D12_ADAPTER",
    "LARP_D3D12_DEBUG",
    "LARP_DIAG_BDD",
    "LARP_DUMP_BVH_SITE",
    "LARP_DUMP_OFFSETS",
    "LARP_DUMP_SUN_DXIL",
    "LARP_DUMP_UNK",
    "LARP_DXC_DIR",
    "LARP_DXC_DLL",
    "LARP_DXC_TEST_DXIL",
    "LARP_DXIL",
    "LARP_HDR_TEST_CORPUS",
    "LARP_HDR_TEST_MODE",
    "LARP_HDR_TEST_OUTPUT",
    "LARP_INSPECT_SHADERS",
    "LARP_MAX_PAIRS",
    "LARP_PASS_STATS",
    "LARP_PRINT_AFTER",
    "LARP_PROBE_ALL",
    "LARP_PROFILE_SUN_HASH",
    "LARP_REPLAY_DIR",
    "LARP_SHADER_RULES_TABLES_DIGEST",
    "LARP_SHADER_SOURCES",
    "LARP_SHADER_SOURCE_FILES",
    "LARP_TEST_HEATHAZE_DIR",
    "LARP_TEST_SINK_LCA_EXPECT",
    "LARP_TEST_STATIC_TUNE_MODE",
    "LARP_TEST_TOP_CS_DIR",
    "LARP_TEST_TOP_CS_OUT",
    "LARP_TEST_W14D8_EXPECT",
    "LARP_VERIFY",
    "LARP_VERIFY_BVH_CATALOG",
    "LARP_VERIFY_BVH_CORPUS_DIR",
    "LARP_VERIFY_BVH_ONLY",
    "LARP_VERIFY_BVH_VERBOSE",
    "LARP_VERIFY_SUN_DXBC_DIR",
    "LARP_WARP",
];

/// Pre-existing switches read by the translator that are not yet registered in
/// `larp_shader::SWITCHES` or `emit::by_hash::rules_for`. Tracked separately
/// from `NOT_TRANSLATION` so they stay visible; remove each entry when
/// `src/lib.rs` (or `rules_for`) covers it.
const KNOWN_UNKEYED: &[&str] = &[
    "LARP_OPT_BISECT",
    "LARP_SHADER_SPECIALIZE",
];

/// Every `"LARP_..."` / `"RAVANA_..."` string literal in `src/**/*.rs`, with
/// how often it appears.
fn named() -> BTreeMap<String, usize> {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut names = BTreeMap::new();
    let mut dirs = vec![src];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for prefix in ["LARP_", "RAVANA_", "VCRR_"] {
                let needle = format!("\"{prefix}");
                for (at, _) in text.match_indices(&needle) {
                    let rest = &text[at + 1..];
                    let len = rest
                        .find(|c: char| {
                            !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                        })
                        .unwrap_or(rest.len());
                    if len > prefix.len() && rest[len..].starts_with('"') {
                        *names.entry(rest[..len].to_owned()).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    names
}

/// The shader cache keys translations on `larp_shader::SWITCHES`: a switch
/// that changes a translation and is missing there serves translations cached
/// without it; an entry nothing reads only churns the key when set.
#[test]
fn switches_are_what_the_translator_reads() {
    let named = named();
    let unkeyed: Vec<_> = named
        .keys()
        .map(String::as_str)
        .filter(|n| {
            !larp_shader::SWITCHES.contains(n)
                && !KEYED_PER_PROGRAM.contains(n)
                && !NOT_TRANSLATION.contains(n)
                && !KNOWN_UNKEYED.contains(n)
        })
        .collect();
    assert!(
        unkeyed.is_empty(),
        "switches the translator reads, not in SWITCHES: {unkeyed:?}"
    );
    // Named once: only in SWITCHES itself.
    let unread: Vec<_> = larp_shader::SWITCHES
        .iter()
        .filter(|n| named.get(**n).copied().unwrap_or(0) < 2)
        .collect();
    assert!(
        unread.is_empty(),
        "SWITCHES entries nothing reads: {unread:?}"
    );
}
