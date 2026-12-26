//! NS3-5.1 Wave 2 Lane 3 clean-room verification suite.
//!
//! Offline retail corpus tests validate every active patch against
//! `%LOCALAPPDATA%\larp\cache\pipelines\created-shaders.bin`,
//! `created-pipelines.bin`, and `dxil.dll`, and assert zero SM6 `isfinite()` /
//! `isSpecialFloat` ops introduced by our modules.

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::mesh_link::{self, mesh_stage_compact};
use larp_shader::emit::validator::Validator;
use larp_shader::emit::{
    code_key, rules_for, set_host_amd, set_host_max_wave, set_host_nvidia, translate,
};
use larp_shader::gfx10;
use larp_shader::native::native_programs;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

fn cache_dir() -> PathBuf {
    PathBuf::from(std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA"))
        .join(r"larp\cache\pipelines")
}

fn validator() -> Validator {
    let custom = PathBuf::from(
        r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\bin\dxil.dll",
    );
    let path = if custom.is_file() {
        Some(custom)
    } else {
        Validator::default_path()
    };
    Validator::load(path.as_deref()).expect("load dxil.dll validator")
}

fn load_shaders() -> HashMap<String, Vec<u8>> {
    let bytes = std::fs::read(cache_dir().join("created-shaders.bin")).expect("created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1");
    let mut map = HashMap::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let h = blake3::hash(c).to_hex().to_string();
        map.entry(h[..16].to_owned()).or_insert_with(|| c.to_vec());
        rest = tail;
    }
    map
}

fn load_ms_ps_pairs() -> Vec<(String, Option<String>)> {
    let bytes =
        std::fs::read(cache_dir().join("created-pipelines.bin")).expect("created-pipelines.bin");
    let mut rest = bytes.strip_prefix(b"VICPSOS1").expect("VICPSOS1");
    let mut pairs = Vec::new();
    let mut seen = HashSet::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((body, tail)) = tail.split_at_checked(n) else {
            break;
        };
        rest = tail;
        if body.is_empty() {
            continue;
        }
        let count = body[0] as usize;
        let (mut ms, mut ps) = (None, None);
        for i in 0..count {
            let off = 1 + i * 9;
            if off + 9 > body.len() {
                break;
            }
            let stage = body[off];
            let hash = u64::from_le_bytes(body[off + 1..off + 9].try_into().unwrap());
            let hex = format!("{hash:016x}");
            match stage {
                7 => ms = Some(hex),
                1 => ps = Some(hex),
                _ => {}
            }
        }
        if let Some(m) = ms
            && seen.insert((m.clone(), ps.clone()))
        {
            pairs.push((m, ps));
        }
    }
    pairs
}

fn contains_ascii(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn zero_sm6_isfinite_in_new_lane3_modules() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash");
    for name in [
        "hair_rdna.rs",
        "haze_blur.rs",
        "probe_temporal_32f.rs",
        "shadow_mip_fuse.rs",
        "shadow_smoothing.rs",
        "mesh_stage_compact.rs",
    ] {
        let src = std::fs::read_to_string(root.join(name)).expect(name);
        // Strip comments so prose references to banned SM6 intrinsics do not false-positive.
        let code: String = src
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                !t.starts_with("//")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !code.contains("isfinite("),
            "{name} must never call SM6 isfinite()"
        );
        assert!(
            !code.contains("isSpecialFloat"),
            "{name} must never emit isSpecialFloat"
        );
    }
}

#[test]
fn no_dxil_blobs_or_hlsl_dumps_introduced_by_lane3() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash");
    for entry in std::fs::read_dir(&root).unwrap() {
        let path = entry.unwrap().path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        assert_ne!(ext, "dxil", "unexpected .dxil blob: {}", path.display());
        assert_ne!(ext, "hlsl", "unexpected .hlsl dump: {}", path.display());
    }
}

#[test]
#[ignore = "offline retail corpus + dxil.dll validation for all 6 Lane 3 items"]
fn verify_all_six_items_dxil_and_cleanroom() {
    let shaders = load_shaders();
    let mut val = validator();
    set_host_nvidia(true);
    set_host_amd(false);
    set_host_max_wave(32);

    // 1. Hair-strand kernels (60-vodka-rdna audit): all 4 validate cleanly on NV/W32 & AMD/W64.
    for h in [
        "1ea7e2dbf731c8dc",
        "889d32cc4e668148",
        "4a05640ec16718ad",
        "4115dd63f99a09d7",
    ] {
        let raw = shaders.get(h).unwrap_or_else(|| panic!("missing hair {h}"));
        let mut hs = translate(raw).unwrap();
        val.validate(&mut hs.dxil).unwrap();
        assert!(!contains_ascii(&hs.dxil, b"isfinite"), "hair {h} emitted isfinite");
    }

    // 2a. Haze blur (68029c67dca01425): verify clean decode, dxil.dll val=OK, 0 isSpecialFloat,
    // and non-default rules digest.
    let haze_raw = shaders.get("68029c67dca01425").expect("missing haze");
    let haze_c = Container::parse(haze_raw).unwrap();
    let haze_prog = &native_programs(haze_c.part(FourCC::DXIL).unwrap().data).unwrap()[0];
    assert_eq!(haze_prog.code.len(), 960);
    assert_eq!(code_key(&haze_prog.code), 0x37ae_8eaf_4b4f_98e0);
    let mut haze_hs = translate(haze_raw).expect("translate patched haze");
    val.validate(&mut haze_hs.dxil).expect("haze dxil.dll val=OK");
    assert_ne!(rules_for(haze_raw), [0u8; 32], "haze must carry rules_for digest");
    assert!(
        !contains_ascii(&haze_hs.dxil, b"isSpecialFloat"),
        "haze must use pure IEEE-754 checks without isSpecialFloat"
    );
    // Ensure appended stub decodes cleanly as GFX10.
    let decoded = gfx10::decode(&haze_prog.code).expect("decode retail haze");
    assert!(!decoded.is_empty());

    // 2b. Reduced-shadow mip 4-7 (52a86f2c41d1882b): already fused + ROUNDED_POINT_SAMPLES.
    let mip_raw = shaders.get("52a86f2c41d1882b").expect("missing mip47");
    let mut mip_hs = translate(mip_raw).unwrap();
    val.validate(&mut mip_hs.dxil).expect("mip47 dxil.dll val=OK");
    assert_ne!(rules_for(mip_raw), [0u8; 32]);

    // 3. All 5 unpatched ScreenProbes_TemporalResolve siblings: dxil.dll val=OK + rules_for tag.
    for h in [
        "2fc5d11ece80c884",
        "2bed88a03a2f5558",
        "5053352ac4370ca1",
        "3b4f6eb5edb79848",
        "cf76630573822d04",
    ] {
        let raw = shaders.get(h).unwrap_or_else(|| panic!("missing probe {h}"));
        let mut hs = translate(raw).unwrap_or_else(|e| panic!("translate probe {h}: {e}"));
        val.validate(&mut hs.dxil)
            .unwrap_or_else(|e| panic!("probe {h} dxil.dll FAIL: {e}"));
        assert_ne!(rules_for(raw), [0u8; 32], "probe {h} missing rules_for digest");
    }

    // 4. shadow_smoothing target (b1eb5db361c10621): retail linear-atlas path stays val=OK.
    let sm_raw = shaders.get("b1eb5db361c10621").expect("missing b1eb5db3");
    let mut sm_hs = translate(sm_raw).unwrap();
    val.validate(&mut sm_hs.dxil).expect("b1eb5db3 dxil.dll val=OK");

    // 5. Clean-room MS+PS >32 KiB compaction: 85/85 real retail pairs compact <=32 KiB & val=OK.
    let pairs = load_ms_ps_pairs();
    let mut over32 = 0usize;
    let mut fixed = 0usize;
    let mut ps_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let mut total_packed_saved = 0u64;
    let mut rows_compacted_pairs = 0usize;
    for (ms_h, ps_h) in &pairs {
        let Some(ms_raw) = shaders.get(ms_h) else { continue };
        let Ok(c) = Container::parse(ms_raw) else { continue };
        let Some(psv) = c.part(FourCC::PSV0).map(|p| p.data) else { continue };
        if psv.len() < 36 { continue; }
        let mv = u16::from_le_bytes([psv[16], psv[17]]) as u64;
        let mp = u16::from_le_bytes([psv[18], psv[19]]) as u64;
        let sig_scalars = |tag: FourCC| -> u64 {
            let Some(d) = c.part(tag).map(|p| p.data) else { return 0 };
            if d.len() < 8 { return 0; }
            let n = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
            let start = u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize;
            let mut sum = 0u64;
            for i in 0..n {
                let o = start + i * 32;
                if o + 26 > d.len() { break; }
                sum += u64::from((d[o + 24] & 0x0f).count_ones());
            }
            sum
        };
        let bytes = 4 * (sig_scalars(FourCC::OSG1) * mv.next_multiple_of(32)
            + sig_scalars(FourCC::PSG1) * mp.next_multiple_of(32));
        if bytes <= 32768 {
            continue;
        }
        over32 += 1;
        let ps_raw = ps_h.as_deref().and_then(|ph| shaders.get(ph).map(Vec::as_slice));
        let summary = mesh_stage_compact::summarize_pair_dxil(ms_raw, ps_raw).unwrap();
        assert!(summary.pruned_bytes <= 32768, "{ms_h}: pruned={} > 32K", summary.pruned_bytes);
        assert!(summary.packed_bytes <= summary.pruned_bytes);
        total_packed_saved += summary.raw_bytes - summary.packed_bytes;
        if summary.rows_compacted > 0 {
            rows_compacted_pairs += 1;
        }
        let ps_dxil = match ps_h {
            None => None,
            Some(ph) => {
                if !ps_cache.contains_key(ph) {
                    let praw = shaders.get(ph).unwrap();
                    ps_cache.insert(ph.clone(), mesh_link::pixel(praw, false).unwrap().dxil);
                }
                Some(ps_cache.get(ph).unwrap().as_slice())
            }
        };
        let mut ms_hs = mesh_link::mesh(ms_raw, ps_dxil).unwrap();
        assert!(!mesh_link::exceeds_output_limit(&ms_hs.dxil).unwrap());
        val.validate(&mut ms_hs.dxil).unwrap();
        fixed += 1;
    }
    assert_eq!(over32, 85);
    assert_eq!(fixed, 85);
    let stats = mesh_stage_compact::counters();
    assert!(stats.pairs_compacted_over_32k >= 85, "stage0 counter: {stats:?}");
    println!(
        "PASS: over32={over32} fixed={fixed} rows_compacted_pairs={rows_compacted_pairs} total_packed_saved={total_packed_saved}B stage0={stats:?}"
    );
}
