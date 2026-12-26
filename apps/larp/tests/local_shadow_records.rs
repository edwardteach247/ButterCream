//! The four local-light shadow ray programs that append to shared lists (`CS_TraceShadowRays_Half`,
//! `_Quarter`, `_Eighth` and `TraceShadowRays_FullAdaptive`, in `shaders/replace/`) count a
//! reservation's slots on one ballot.
//!
//! A wave's lanes that write an entry take a ballot; the first of them adds their number to the
//! list's count, and each lane stores at that base plus the number of the ballot's lanes below it.
//! With a second ballot of the same predicate standing after the branch that holds the add, the
//! compiled program loses entries: dxc at `-O3` copies that ballot into both arms of the branch,
//! the arm without the first lane counts one lane too few, two lanes store one slot, and the last
//! slot the wave reserved keeps an older frame's entry. `_Quarter` gives a group two tiles and
//! `_Eighth` four, so a tile that asked for the denoiser is left out of its list (upstream #3958:
//! every second 8-pixel column of a soft local-light shadow stays as the rays made it). So these
//! sources ballot each such predicate once and count on that.

use std::path::Path;

/// `CS_TraceShadowRays_Half`, `_Quarter`, `_Eighth` and `TraceShadowRays_FullAdaptive`.
const PROGRAMS: [&str; 4] = [
    "002e93a6cc2aa355",
    "0e64f14fae060d04",
    "96ccb14ef981fd85",
    "dbdbf36298727135",
];

/// The predicates of a source's statements `uint4 _a = WaveActiveBallot(_p);`, in its order.
fn balloted(source: &str) -> Vec<&str> {
    source
        .lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix("uint4 _")?;
            let (_, call) = rest.split_once(" = WaveActiveBallot(")?;
            let predicate = call.trim_end().strip_suffix(");")?;
            let digits = predicate.strip_prefix('_')?;
            (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(predicate)
        })
        .collect()
}

#[test]
fn each_reservation_is_counted_on_one_ballot() {
    let sources = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("shaders")
        .join("replace-rt-miss-only");
    if !sources.is_dir() {
        // NS3-5.1 retired all 4 local-light shadow ray `.hlsl` replacements to pure-Rust
        // `emit/atlas.rs` + `emit/rayquery.rs` (`0` `.hlsl` files under `shaders/`).
        let replace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("replace");
        for hash in PROGRAMS {
            assert!(
                !replace.join(format!("{hash}.compute.hlsl")).is_file(),
                "{hash}.compute.hlsl unexpectedly restored under shaders/replace/"
            );
        }
        return;
    }
    for hash in PROGRAMS {
        let path = sources.join(format!("{hash}.compute.hlsl"));
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let predicates = balloted(&source);
        // Two reservations a program: its space in the atlas, then its entry for the denoiser.
        assert_eq!(predicates.len(), 2, "{hash}: {predicates:?}");
        assert_ne!(
            predicates[0], predicates[1],
            "{hash}: one predicate is balloted twice"
        );
    }
}

#[test]
fn the_reader_sees_a_second_ballot() {
    // The shape the programs had. Were it not read, the test above would pass on it.
    let was = concat!(
        "    uint4 _10 = WaveActiveBallot(_9);\n",
        "    if (_11)\n    {\n    }\n",
        "    uint4 _12 = WaveActiveBallot(_9);\r\n",
        "    uint4 _13 = _10;\n",
        "    uint4 _14 = WaveActiveBallot(4294967295u == _8);\n",
    );
    assert_eq!(balloted(was), ["_9", "_9"]);
}
