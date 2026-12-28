// Adapted from zeldapkmn/larp-RT (60d5d4a16, GPL-3.0-or-later) via 05-larp-dilih:
// verifies the 20 unified spatial-filter rules (`63381c3250b287fa`, `ff6fdf23ce0b9048`)
// inside `src/emit/by_hash/code.rs` (`s90 = 2 - s6` on all 4 stores + 4-passes-in-1-group).

use std::path::Path;

const STD: &str = "0x5760_82ff_a6c8_171c"; // 63381c3250b287fa
const FULL: &str = "0x0af3_8db4_05c5_9ec3"; // ff6fdf23ce0b9048

fn rules(fnv: &str) -> Vec<(usize, usize, Vec<u32>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/code.rs");
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for rule in text.split("Code {").skip(1) {
        if !rule.contains(&format!("fnv: {fnv},")) {
            continue;
        }
        let from = usize::from_str_radix(
            rule.split("from: 0x").nth(1).unwrap().split(',').next().unwrap(),
            16,
        )
        .unwrap();
        let to = usize::from_str_radix(
            rule.split("to: 0x").nth(1).unwrap().split(',').next().unwrap(),
            16,
        )
        .unwrap();
        let mut words = Vec::new();
        let list = rule.split("words: &[").nth(1).unwrap();
        for line in list.lines().map(|l| l.split("//").next().unwrap().trim()) {
            let (line, end) = match line.split_once(']') {
                Some((line, _)) => (line, true),
                None => (line, false),
            };
            for word in line.split(',').map(str::trim).filter(|w| !w.is_empty()) {
                words.push(u32::from_str_radix(&word.trim_start_matches("0x").replace('_', ""), 16).unwrap());
            }
            if end {
                break;
            }
        }
        out.push((from, to, words));
    }
    assert_eq!(out.len(), 10, "expected 10 rules (5 store + 5 tile) for {fnv}");
    out
}

fn text_at(at: usize, words: &[u32]) -> Vec<String> {
    const S_NOP: u32 = 0xBF80_0000;
    let is_branch = |w: u32| matches!(w >> 16, 0xBF81 | 0xBF82 | 0xBF84 | 0xBF85);
    let plain: Vec<u32> = words.iter().map(|&w| if is_branch(w) { S_NOP } else { w }).collect();
    let mut bytes: Vec<u8> = plain.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes());
    let insts = larp_shader::gfx10::decode(&bytes).unwrap();
    let mut out: Vec<String> = insts[..insts.len() - 1].iter().map(|i| i.text(true)).collect();
    if words.iter().any(|&w| is_branch(w)) {
        assert_eq!(out.len(), words.len());
        for (k, &w) in words.iter().enumerate().filter(|(_, w)| is_branch(**w)) {
            let to = (at + 4 * k + 4).wrapping_add_signed(4 * isize::from(w as u16 as i16));
            out[k] = match w >> 16 {
                0xBF81 => "s_endpgm".to_owned(),
                0xBF82 => format!("s_branch {to:#x}"),
                0xBF84 => format!("s_cbranch_scc0 {to:#x}"),
                _ => format!("s_cbranch_scc1 {to:#x}"),
            };
        }
    }
    out
}

fn coordinates(rule: &[String], s: u32, v0: u32, v1: u32) -> Vec<(String, u32)> {
    let val = |op: &str| match op {
        "v0" => v0,
        "v1" => v1,
        "s90" => s,
        _ => panic!("unexpected operand {op}"),
    };
    rule.iter()
        .filter(|t| !t.starts_with("s_sub_i32"))
        .map(|t| {
            let (name, ops) = t.split_once(' ').unwrap();
            let ops: Vec<&str> = ops.split(", ").collect();
            let r = match name {
                "v_lshl_or_b32" => (val(ops[1]) << val(ops[2])) | val(ops[3]),
                "v_lshlrev_b32" => val(ops[2]) << val(ops[1]),
                _ => panic!("unexpected instruction {t}"),
            };
            (ops[0].to_owned(), r)
        })
        .collect()
}

#[test]
fn spatial_filters_store_all_four_taps_at_texel_when_full_and_subpixels_when_half() {
    for fnv in [STD, FULL] {
        let all = rules(fnv);
        // Ensure zero overlapping byte ranges and every rule fits within its `from..to`.
        for (i, &(f, t, ref w)) in all.iter().enumerate() {
            assert!(f < t && f % 4 == 0 && t % 4 == 0 && w.len() * 4 <= t - f, "{fnv} {f:#x}..{t:#x}");
            for &(of, ot, _) in &all[i + 1..] {
                assert!(t <= of || ot <= f, "{fnv} overlap {f:#x}..{t:#x} vs {of:#x}..{ot:#x}");
            }
        }
        let store_words: Vec<u32> = all[..5].iter().flat_map(|r| r.2.iter().copied()).collect();
        let store_text = text_at(0, &store_words);
        assert_eq!(store_text[0], "s_sub_i32 s90, 2, s6");
        for (x, y) in [(0, 0), (1, 0), (257, 129), (640, 352), (1920, 1080), (2655, 1103)] {
            let pairs = |s| -> Vec<(u32, u32)> {
                let c = coordinates(&store_text, s, x, y);
                assert_eq!(c.len(), 8);
                c.chunks(2).map(|p| (p[1].1, p[0].1)).collect()
            };
            assert_eq!(
                pairs(1),
                [(2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1), (2 * x + 1, 2 * y), (2 * x, 2 * y)],
                "{fnv} half"
            );
            assert_eq!(pairs(0), [(x, y); 4], "{fnv} full");
        }
    }
}

#[test]
fn spatial_filters_loop_four_passes_per_group_with_exact_branch_targets() {
    for (fnv, table, early, last) in [(STD, 64, 0x29c, 0x14dc), (FULL, 76, 0x2a8, 0x376c)] {
        let all = rules(fnv);
        let tile = &all[5..];
        let at: Vec<usize> = tile.iter().map(|r| r.0).collect();
        assert_eq!(at, [0x0, 0x64, 0xf0, early, last], "{fnv}");
        assert_eq!(text_at(tile[0].0, &tile[0].2)[0], format!("s_mov_b32 s{table}, s5"));
        let body = text_at(tile[1].0, &tile[1].2);
        assert_eq!(
            body,
            [
                "s_mul_i32 s93, s6, s6",
                "s_mov_b32 s9, s92",
                "s_branch 0xc0",
                "s_add_i32 s91, s91, 1",
                "s_cmp_lt_u32 s91, s93",
                "s_cbranch_scc0 0x94",
                "s_mov_b64 exec, s[94:95]",
                "v_and_b32 v0, 7, v0",
                "v_and_b32 v1, 7, v1",
                "s_mov_b32 s4, s96",
                "s_mov_b32 s5, 0",
                "s_branch 0x28",
                "s_endpgm",
            ]
        );
        assert_eq!(tile[1].0 + 4 * 3, 0x70);
        assert_eq!(tile[1].0 + 4 * 12, 0x94);
        assert_eq!(
            text_at(tile[2].0, &tile[2].2),
            [
                "s_mov_b32 s0, s91",
                "s_add_i32 s6, s6, -1",
                "s_lshl_b32 s3, s3, s6",
                "s_lshl_b32 s2, s2, s6",
            ]
        );
        assert_eq!(text_at(tile[3].0, &tile[3].2), ["s_branch 0x70"]);
        assert_eq!(text_at(tile[4].0, &tile[4].2), ["s_branch 0x70"]);
    }
}
