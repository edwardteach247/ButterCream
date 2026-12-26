use std::path::Path;

/// Ported from `01-vodka 2d978926` (`#1601` / `#2460`): the 32-lane local shadow
/// tracers must guard `WaveReadLaneAt` in `shadow_rays_tile_entry` against an
/// inactive writer lane, and each tile's writer must be lane `tile << 3`.
#[test]
fn local_shadow_tiles_read_the_entry_from_their_own_writer() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    let helper_path = dir.join("trace_shadow_rays.hlsli");
    if helper_path.is_file() {
        let helper = std::fs::read_to_string(&helper_path).unwrap();
        assert!(helper.contains("WaveActiveBallot(true).x & (1u << leader)"));
        assert!(helper.contains("WaveReadLaneAt(entry, live ? leader : WaveGetLaneIndex())"));
        assert!(helper.contains("return live ? value : 0u;"));

        // Preserve ButterCream's SM 6.6 / clean-miss / view-heap invariants.
        assert!(helper.contains("finite_f32("));
        assert!(helper.contains("#ifdef LARP_RT_MISS"));
        assert!(helper.contains("tmax_bad"));
        assert!(helper.contains("#include \"view_heap_layout.hlsli\""));
        assert!(!helper.contains("606782"));
        assert!(!helper.contains("606783"));
        assert!(!helper.contains("999999"));
    }

    // Reconstruct the existing writer predicates from the lane swizzles.
    // Quarter interleaves its two tiles in rows 0,2 and 1,3. Eighth has
    // four independent rows. Each must read its own slot even if an earlier
    // row got a constant visibility instead of an allocation.
    let miss_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace-rt-miss-only");
    for (hash, tiles, call, before_check, after_check, old) in [
        (
            "002e93a6cc2aa355",
            1,
            "shadow_rays_tile_entry(_17861, 0u)",
            "4294967040u + shadow_rays_tile_entry(_17861, 0u)",
            "255u < shadow_rays_tile_entry(_17861, 0u)",
            "_79[512u]",
        ),
        (
            "dbdbf36298727135",
            1,
            "shadow_rays_tile_entry(tileEntry, 0u)",
            "4294967040u + _33683_entry",
            "255u < _33683_entry",
            "_77[512u]",
        ),
        (
            "0e64f14fae060d04",
            2,
            "shadow_rays_tile_entry(_19544, _261 << 3u)",
            "4294967040u + _19578",
            "255u < _19578",
            "_91[_19578]",
        ),
        (
            "96ccb14ef981fd85",
            4,
            "shadow_rays_tile_entry(_22614, _237 << 3u)",
            "4294967040u + _22651",
            "255u < _22651",
            "_92[_22651]",
        ),
    ] {
        // Under NS3-5.1 all 4 legacy `.compute.hlsl` files were retired to pure-Rust
        // `emit/atlas.rs` + `emit/rayquery.rs`; check source invariants only if an override
        // file is present, and always verify the writer-lane swizzle math below.
        let p = dir.join(format!("{hash}.compute.hlsl"));
        let path = if p.is_file() { p } else { miss_dir.join(format!("{hash}.compute.hlsl")) };
        if path.is_file() {
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains("[WaveSize(32)]") && text.contains("[numthreads(32, 1, 1)]"), "{hash}");
            assert!(text.contains(call), "{hash} missing {call}");
            assert!(text.contains(before_check), "{hash} missing {before_check}");
            assert!(text.contains(after_check), "{hash} missing {after_check}");
            assert!(!text.contains(old), "{hash} still contains {old}");
        }

        let mut writers = vec![vec![]; tiles];
        for lane in 0..32 {
            let x = lane % 8;
            let y = lane / 8;
            let col = (((y << 2) & 4) | (x & 1)) + ((x >> 1) & 2);
            let row = (x >> 1) & 1;
            let (tile, writes) = match tiles {
                1 => (0, ((lane / 4) << 2) + (lane % 4) == 0),
                2 => (col >> 2, ((col & 3) | (((y & 2) | row) << 2)) == 0),
                _ => ((col >> 2) + (y & 2), ((col & 3) | (row << 2)) == 0),
            };
            if writes {
                writers[tile].push(lane);
            }
        }
        for (tile, lanes) in writers.iter().enumerate() {
            assert_eq!(lanes, &[tile << 3], "{hash} tile {tile}");
        }
    }
}
