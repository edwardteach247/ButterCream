//! Ratchet architecture lint for `NS3-0.7` (`roadmap/northstarV3.md`).
//!
//! Scans every `.rs` file under `apps/` and `crates/` (skipping `target/` and
//! `crates/larp-titledb/`) for:
//! 1. Raw retail image virtual addresses: `0x14[0-9a-fA-F_]{7,}`
//! 2. Raw base-plus-offset arithmetic: `(?:image_base|base)\s*\+\s*0x[0-9a-fA-F_]{4,}`
//! 3. Unwind-less naked detours: `#[unsafe(naked)]` / `#[naked]`
//!
//! Any new file introducing a match, or any legacy file exceeding its recorded
//! baseline count, fails `cargo test -p larp-titledb`. Lower baseline counts
//! toward `0` as sites migrate into `larp-titledb` (target: `0` by `NS3-4.4`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Current baseline for raw `0x14[0-9a-fA-F_]{7,}` literals (76 files, 761 hits).
const RAW_IMAGE_VA_ALLOWLIST: &[(&str, usize)] = &[
    ("apps/larp/src/copyback.rs", 8),
    ("apps/larp/src/heap_events.rs", 7),
    ("apps/larp/src/hooks.rs", 7),
    ("apps/larp/src/mips.rs", 178),
    ("apps/larp/src/p78_parallel.rs", 109),
    ("apps/larp/src/poolfix.rs", 25),
    ("apps/larp/src/recguard.rs", 1),
    ("apps/larp/src/rr_reflections.rs", 5),
    ("apps/larp/src/subrender.rs", 11),
    ("apps/larp/src/subrender_lpt.rs", 5),
    ("apps/larp/src/subrender_order/ready.rs", 6),
    ("apps/larp/src/subrender_order.rs", 10),
    ("apps/larp/src/titlefixes.rs", 5),
    ("apps/larp/src/vehfree.rs", 6),
    ("crates/larp-bolt/src/profile.rs", 25),
    ("crates/larp-game/src/hooks.rs", 2),
    ("crates/larp-game/src/mips.rs", 1),
    ("crates/larp-game/src/settings.rs", 1),
    ("crates/larp-gpu/src/barriers.rs", 2),
    ("crates/larp-gpu/src/bufobj/rings.rs", 4),
    ("crates/larp-gpu/src/bufobj.rs", 2),
    ("crates/larp-gpu/src/copyback/readbacks.rs", 1),
    ("crates/larp-gpu/src/copyback.rs", 2),
    ("crates/larp-gpu/src/cpus.rs", 3),
    ("crates/larp-gpu/src/mips.rs", 4),
    ("crates/larp-gpu/src/rampkeep.rs", 3),
    ("crates/larp-gpu/src/regions.rs", 2),
    ("crates/larp-gpu/src/resource.rs", 1),
    ("crates/larp-gpu/src/shadow.rs", 3),
    ("crates/larp-gpu/src/streamed.rs", 6),
    ("crates/larp-gpu/src/texevents.rs", 4),
    ("crates/larp-gpu/src/wcheap.rs", 7),
    ("crates/larp-hle/src/crashguard.rs", 1),
    ("crates/larp-hle/src/firstperson.rs", 2),
    ("crates/larp-hle/src/fov.rs", 2),
    ("crates/larp-hle/src/joinpending.rs", 4),
    ("crates/larp-hle/src/joinwake.rs", 19),
    ("crates/larp-hle/src/mapmouse.rs", 9),
    ("crates/larp-hle/src/modules/dstorage.rs", 4),
    ("crates/larp-hle/src/modules/gameinput/dualsense/haptics.rs", 3),
    ("crates/larp-hle/src/modules/gameinput/dualsense/limiter.rs", 5),
    ("crates/larp-hle/src/modules/gameinput/dualsense/mod.rs", 1),
    ("crates/larp-hle/src/modules/gameinput/dualsense/notch.rs", 3),
    ("crates/larp-hle/src/modules/gameinput/dualsense/rumble.rs", 9),
    ("crates/larp-hle/src/modules/gameinput/dualsense/speaker.rs", 11),
    ("crates/larp-hle/src/modules/gameinput/dualsense/vehicle.rs", 3),
    ("crates/larp-hle/src/modules/gameinput/dualsense/watch.rs", 7),
    ("crates/larp-hle/src/modules/gameinput/haptics.rs", 2),
    ("crates/larp-hle/src/modules/gameinput/minigame.rs", 2),
    ("crates/larp-hle/src/mousehook/linearlook.rs", 9),
    ("crates/larp-hle/src/mousehook.rs", 2),
    ("crates/larp-hle/src/mouselook/phone.rs", 7),
    ("crates/larp-hle/src/recguard.rs", 8),
    ("crates/larp-hle/src/screenfx.rs", 10),
    ("crates/larp-hle/src/settings/pause.rs", 1),
    ("crates/larp-hle/src/timecycle.rs", 1),
    ("crates/larp-hle/src/ultrawide.rs", 8),
    ("crates/larp-hle/src/vehicle.rs", 15),
    ("crates/larp-loader/src/console_insn.rs", 8),
    ("crates/larp-loader/src/fwpool.rs", 19),
    ("crates/larp-loader/src/ps5_rumble.rs", 3),
    ("crates/larp-loader/src/vehicle_notch.rs", 3),
    ("crates/larp-native/src/native_input.rs", 1),
    ("crates/larp-native/src/wardrobe.rs", 1),
    ("crates/larp-recomp/src/alloc.rs", 4),
    ("crates/larp-recomp/src/lookup.rs", 16),
    ("crates/larp-recomp/src/render.rs", 9),
    ("crates/larp-recomp/src/rt_build.rs", 48),
    ("crates/larp-recomp/src/rt_ring.rs", 25),
    ("crates/larp-recomp/src/spatial.rs", 8),
    ("crates/larp-recomp/src/sync.rs", 2),
    ("crates/larp-shader/src/emit/by_hash/code.rs", 4),
    ("crates/larp-shader/src/emit/by_hash/code_amd.rs", 3),
    ("crates/larp-shader/src/emit/by_hash/stripped_gone.rs", 1),
    ("crates/larp-shader/src/emit/by_hash/tune_table.rs", 1),
    ("crates/larp-shader/src/emit/fp16_probe.rs", 1),
];

/// Current baseline for `(?:image_base|base)\s*\+\s*0x[0-9a-fA-F_]{4,}` (24 files, 225 hits).
const BASE_PLUS_RVA_ALLOWLIST: &[(&str, usize)] = &[
    ("apps/larp/src/hooks.rs", 8),
    ("apps/larp/src/hud_virtual.rs", 3),
    ("apps/larp/src/p78_parallel.rs", 17),
    ("apps/larp/src/rage_opt.rs", 6),
    ("apps/larp/src/reverb_free.rs", 1),
    ("apps/larp/src/subrender_lpt.rs", 103),
    ("apps/larp/src/zeroing.rs", 1),
    ("crates/larp-bolt/src/rewrite.rs", 6),
    ("crates/larp-gpu/src/heapfeed.rs", 1),
    ("crates/larp-gpu/src/pieces.rs", 3),
    ("crates/larp-gpu/src/regions.rs", 15),
    ("crates/larp-gpu/src/rt.rs", 1),
    ("crates/larp-gpu/src/safecopy.rs", 1),
    ("crates/larp-gpu/src/shadow/radix.rs", 2),
    ("crates/larp-gpu/src/shadow.rs", 26),
    ("crates/larp-gpu/src/texevents.rs", 4),
    ("crates/larp-gpu/src/watch.rs", 1),
    ("crates/larp-hle/src/mapmouse.rs", 2),
    ("crates/larp-loader/src/fwpool.rs", 13),
    ("crates/larp-loader/src/hooks.rs", 2),
    ("crates/larp-recomp/src/render.rs", 2),
    ("crates/larp-recomp/src/rt_build.rs", 3),
    ("crates/larp-recomp/src/rt_ring.rs", 1),
    ("crates/larp-recomp/src/sync.rs", 3),
];

/// Current baseline for `#[unsafe(naked)]` / `#[naked]` (9 files, 10 hits).
const NAKED_ATTR_ALLOWLIST: &[(&str, usize)] = &[
    ("apps/larp/src/baphomet.rs", 1),
    ("apps/larp/src/hooks.rs", 2),
    ("apps/larp/src/watchdog_table.rs", 1),
    ("crates/larp-gpu/src/xepacing.rs", 1),
    ("crates/larp-hle/src/joinwake.rs", 1),
    ("crates/larp-hle/src/modules/gameinput/dualsense/limiter.rs", 1),
    ("crates/larp-hle/src/modules/gameinput/dualsense/speaker.rs", 1),
    ("crates/larp-hle/src/modules/gameinput/dualsense/watch.rs", 1),
    ("crates/larp-hle/src/modules/waits.rs", 1),
];

#[inline]
fn is_hex_or_underscore(b: u8) -> bool {
    b.is_ascii_hexdigit() || b == b'_'
}

fn consume_hex_run(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() && is_hex_or_underscore(bytes[i]) {
        i += 1;
    }
    i - start
}

/// Counts non-overlapping occurrences of `0x14[0-9a-fA-F_]{7,}`.
fn count_raw_image_va(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i + 4 <= bytes.len() {
        if &bytes[i..i + 4] == b"0x14" {
            let run = consume_hex_run(bytes, i + 4);
            if run >= 7 {
                count += 1;
                i += 4 + run;
                continue;
            }
        }
        i += 1;
    }
    count
}

/// Counts non-overlapping occurrences of `(?:image_base|base)\s*\+\s*0x[0-9a-fA-F_]{4,}`.
fn count_base_plus_rva(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        let prefix_len = if bytes[i..].starts_with(b"image_base") {
            Some(10)
        } else if bytes[i..].starts_with(b"base") {
            Some(4)
        } else {
            None
        };
        if let Some(plen) = prefix_len {
            let mut j = i + plen;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'+' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if bytes[j..].starts_with(b"0x") {
                    let run = consume_hex_run(bytes, j + 2);
                    if run >= 4 {
                        count += 1;
                        i = j + 2 + run;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    count
}

/// Counts non-overlapping occurrences of `#[unsafe(naked)]` and `#[naked]`.
fn count_naked_attrs(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"#[unsafe(naked)]") {
            count += 1;
            i += b"#[unsafe(naked)]".len();
        } else if bytes[i..].starts_with(b"#[naked]") {
            count += 1;
            i += b"#[naked]".len();
        } else {
            i += 1;
        }
    }
    count
}

#[derive(Debug, Default, PartialEq, Eq)]
struct FileCounts {
    raw_image_va: usize,
    base_plus_rva: usize,
    naked_attr: usize,
}

fn scan_text(text: &str) -> FileCounts {
    FileCounts {
        raw_image_va: count_raw_image_va(text),
        base_plus_rva: count_base_plus_rva(text),
        naked_attr: count_naked_attrs(text),
    }
}

fn collect_rs_files(dir: &Path, root: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name();
        if path.is_dir() {
            if file_name == "target" {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .expect("walked path must stay under workspace root")
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "crates/larp-titledb" || rel.starts_with("crates/larp-titledb/") {
                continue;
            }
            collect_rs_files(&path, root, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let rel = path
                .strip_prefix(root)
                .expect("walked file must stay under workspace root")
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn build_allowlist_map(category: &str, entries: &[(&'static str, usize)]) -> BTreeMap<&'static str, usize> {
    let mut map = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for &(path, max_allowed) in entries {
        assert!(
            seen.insert(path),
            "duplicate path `{path}` in {category} allowlist"
        );
        map.insert(path, max_allowed);
    }
    map
}

fn check_ratchet(
    category: &str,
    observed: &BTreeMap<String, usize>,
    allowlist: &BTreeMap<&'static str, usize>,
) -> Vec<String> {
    let mut violations = Vec::new();
    for (path, &actual) in observed {
        if actual == 0 {
            continue;
        }
        let max_allowed = allowlist.get(path.as_str()).copied().unwrap_or(0);
        if actual > max_allowed {
            violations.push(format!(
                "[{category}] {path}: found {actual} (max allowed {max_allowed}). \
                 Register the symbol/prologue in `crates/larp-titledb` instead of adding raw RVAs \
                 or naked detours, and lower legacy allowlist baselines toward 0 by NS3-4.4."
            ));
        }
    }
    violations
}

#[test]
fn architecture_lint_ratchet() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .join("..")
        .join("..")
        .canonicalize()
        .expect("workspace root must exist");

    let mut files = Vec::new();
    for top in ["apps", "crates"] {
        let dir = workspace_root.join(top);
        assert!(dir.is_dir(), "expected workspace dir `{}`", dir.display());
        collect_rs_files(&dir, &workspace_root, &mut files);
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!files.is_empty(), "expected Rust source files under apps/ and crates/");

    let mut raw_obs = BTreeMap::new();
    let mut base_obs = BTreeMap::new();
    let mut naked_obs = BTreeMap::new();

    for (rel, path) in files {
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        let text = String::from_utf8_lossy(&bytes);
        let c = scan_text(&text);
        if c.raw_image_va > 0 {
            raw_obs.insert(rel.clone(), c.raw_image_va);
        }
        if c.base_plus_rva > 0 {
            base_obs.insert(rel.clone(), c.base_plus_rva);
        }
        if c.naked_attr > 0 {
            naked_obs.insert(rel, c.naked_attr);
        }
    }

    let raw_allow = build_allowlist_map("raw_image_va", RAW_IMAGE_VA_ALLOWLIST);
    let base_allow = build_allowlist_map("base_plus_rva", BASE_PLUS_RVA_ALLOWLIST);
    let naked_allow = build_allowlist_map("naked_attr", NAKED_ATTR_ALLOWLIST);

    let mut violations = Vec::new();
    violations.extend(check_ratchet("raw_image_va", &raw_obs, &raw_allow));
    violations.extend(check_ratchet("base_plus_rva", &base_obs, &base_allow));
    violations.extend(check_ratchet("naked_attr", &naked_obs, &naked_allow));

    assert!(
        violations.is_empty(),
        "architecture_lint ratchet FAILED ({} violation(s)):\n{}\n",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn scanner_catches_synthetic_violations_and_enforces_ratchet() {
    let synthetic = r#"
        fn bad(image_base: usize, base: usize) -> usize {
            let a = 0x143261FD0usize;
            let b = 0x1432_61FD0usize;
            let c = image_base + 0x1A2B;
            let d = base + 0x055C_A220;
            let ok = 0x1432usize + 0x150000000usize + (base + 0x10);
            a ^ b ^ c ^ d ^ ok
        }
        #[unsafe(naked)]
        extern "C" fn detour_a() {}
        #[naked]
        extern "C" fn detour_b() {}
        #[inline]
        fn benign() {}
    "#;

    let counts = scan_text(synthetic);
    assert_eq!(counts.raw_image_va, 2);
    assert_eq!(counts.base_plus_rva, 2);
    assert_eq!(counts.naked_attr, 2);

    let allow = build_allowlist_map("raw_image_va", &[("apps/larp/src/legacy.rs", 2)]);
    let mut obs = BTreeMap::new();
    obs.insert("apps/larp/src/legacy.rs".to_string(), 2);
    assert!(check_ratchet("raw_image_va", &obs, &allow).is_empty(), "at baseline passes");

    obs.insert("apps/larp/src/legacy.rs".to_string(), 1);
    assert!(check_ratchet("raw_image_va", &obs, &allow).is_empty(), "below baseline passes");

    obs.insert("apps/larp/src/legacy.rs".to_string(), 3);
    let bump = check_ratchet("raw_image_va", &obs, &allow);
    assert_eq!(bump.len(), 1);
    assert!(bump[0].contains("larp-titledb") && bump[0].contains("NS3-4.4"));

    let mut new_file = BTreeMap::new();
    new_file.insert("crates/new-crate/src/lib.rs".to_string(), 1);
    let added = check_ratchet("naked_attr", &new_file, &BTreeMap::new());
    assert_eq!(added.len(), 1);
    assert!(added[0].contains("crates/new-crate/src/lib.rs"));
    assert!(added[0].contains("max allowed 0"));
}
