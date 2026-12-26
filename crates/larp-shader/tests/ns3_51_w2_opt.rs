//! Offline corpus hit-count audit & validation tests for NS3-5.1 Wave 2 Lane 2.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use larp_shader::emit::validator::Validator;
use larp_shader::{Container, FourCC, HwStage};

fn corpus_path() -> PathBuf {
    let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    if p.exists() {
        return p;
    }
    PathBuf::from(r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\cache\pipelines\created-shaders.bin")
}

fn load_dxil_validator() -> Validator {
    let explicit = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxil.dll");
    let path = Validator::default_path().unwrap_or_else(|| explicit.to_path_buf());
    Validator::load(Some(&path)).unwrap_or_else(|e| panic!("failed to load dxil.dll at {}: {e}", path.display()))
}

fn setup_host(amd: bool, wave: u32) {
    larp_shader::emit::set_host_nvidia(!amd);
    larp_shader::emit::set_host_amd(amd);
    larp_shader::emit::set_host_rdna2(false);
    larp_shader::emit::set_host_rdna4(false);
    larp_shader::emit::set_host_max_wave(wave);
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);
}

#[test]
#[ignore = "offline corpus scan against created-shaders.bin"]
fn audit_wave2_corpus_targets() {
    let path = corpus_path();
    let bytes = std::fs::read(&path).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");

    let packed_groups: &[u64] = &[
        0x01e0_0844_d8ae_6819,
        0x17e7_3620_4a05_a105,
        0x2dc3_64df_5d32_78b8,
        0x34fb_51b8_a031_2e82,
        0x39f0_e9ae_b156_a61c,
        0x3cf3_9f44_95b9_08d0,
        0x4fcf_2601_5f70_eecf,
        0x66d8_f8f6_a74f_eddb,
        0x690e_2883_f9dd_25d8,
        0x8f9e_b68d_0c6d_d5cf,
        0x940c_2635_dc13_12f4,
        0xbad0_1f53_f532_48e5,
        0xcb6a_dcc6_da26_13ff,
        0xd2f4_f8e0_e261_0d8c,
        0xda2f_dff4_709c_3189,
        0xffdb_4344_5541_c981,
        0xa3d1_a26a_d0c8_c2cd,
    ];
    let young_light: &[u64] = &[
        0x34fb_51b8_a031_2e82,
        0x7188_3e40_620a_567a,
        0x4031_c6c0_5fa7_ec48,
    ];
    let own_light: &[u64] = &[0x5a51_983c_7d66_607b];
    let glass_opt: &[u64] = &[0xb375_6505_5f2f_7d3b, 0xc5d4_ff74_b695_d1f2];
    let quad_edges: &[(u64, usize, usize)] = &[
        (0x59b1_ba49_4f18_c894, 0x3a8, 12),
        (0xb8ca_32a6_899b_87fb, 0x3b0, 12),
        (0x1640_0b2f_082a_2006, 0xb8, 1),
        (0x1a2d_33fc_acdd_8389, 0xb8, 1),
        (0x4921_6da6_a6b1_8a20, 0xb8, 1),
        (0x777e_24cf_dcf9_fe92, 0xb8, 1),
        (0x790b_97cc_ee50_deee, 0xb8, 1),
        (0x915b_880f_058c_9d6f, 0xb8, 1),
        (0x9a82_6980_c056_8e8c, 0xb8, 1),
        (0xa94d_ef4e_8f31_66b6, 0xb8, 1),
        (0xb3c8_d5bd_b2d6_f4cd, 0xb8, 1),
        (0xcd27_047f_3cc5_f9f8, 0xb8, 1),
        (0xd1d7_dfe5_4adf_d53e, 0xb8, 1),
        (0xebb1_7823_7a20_59dc, 0xb8, 1),
    ];

    let mut want: HashSet<u64> = HashSet::new();
    for list in [packed_groups, young_light, own_light, glass_opt] {
        want.extend(list.iter().copied());
    }
    for &(h, _, _) in quad_edges {
        want.insert(h);
    }

    let mut total = 0usize;
    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut found: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut cs_samples: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut seen_all = HashSet::new();

    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        rest = tail;
        let digest = blake3::hash(c);
        let h = u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap());
        if !seen_all.insert(h) {
            continue;
        }
        total += 1;
        if let Ok(parsed) = Container::parse(c)
            && let Some(dxil_part) = parsed.part(FourCC::DXIL)
            && let Ok(natives) = larp_shader::native_programs(dxil_part.data)
            && let Some(native) = natives.first()
        {
            *stage_counts.entry(format!("{:?}", native.stage)).or_default() += 1;
            if native.stage == HwStage::Cs
                && let larp_shader::native::StageIo::Cs(cs) = &native.io
                && cs.lds_bytes() > 0
            {
                cs_samples.push((h, c.to_vec()));
            }
        }
        if want.contains(&h) {
            found.insert(h, c.to_vec());
        }
    }

    println!(
        "CORPUS: {} -> unique={total}, stages={stage_counts:?}, cs_with_lds={}",
        path.display(),
        cs_samples.len()
    );
    let report_group = |label: &str, list: &[u64]| {
        let hits: Vec<String> = list
            .iter()
            .filter(|h| found.contains_key(h))
            .map(|h| format!("{h:016x}"))
            .collect();
        let miss: Vec<String> = list
            .iter()
            .filter(|h| !found.contains_key(h))
            .map(|h| format!("{h:016x}"))
            .collect();
        println!("GROUP {label}: {}/{} found", hits.len(), list.len());
        if !hits.is_empty() {
            println!("  hits: {}", hits.join(" "));
        }
        if !miss.is_empty() {
            println!("  miss: {}", miss.join(" "));
        }
    };
    let qe_hashes: Vec<u64> = quad_edges.iter().map(|e| e.0).collect();
    report_group("packed_groups(WL3-D1.1)", packed_groups);
    report_group("young_light(W20D-5b)", young_light);
    report_group("own_light(W20D-5a)", own_light);
    report_group("glass_opt(W20D-5d)", glass_opt);
    report_group("quad_edges(W20D-5d)", &qe_hashes);

    let mut val = load_dxil_validator();
    setup_host(false, 32);
    for (label, list) in [
        ("young_light", young_light),
        ("own_light", own_light),
        ("glass_opt", glass_opt),
    ] {
        for &h in list {
            if let Some(raw) = found.get(&h) {
                match larp_shader::emit::translate(raw) {
                    Ok(mut hs) => {
                        let v = val.validate(&mut hs.dxil);
                        println!(
                            "  NV {label} {h:016x}: dxil={}B val={}",
                            hs.dxil.len(),
                            if v.is_ok() {
                                "OK".to_owned()
                            } else {
                                format!("ERR({})", v.unwrap_err())
                            }
                        );
                    }
                    Err(e) => println!("  NV {label} {h:016x}: TRANSLATE_ERR({e})"),
                }
            }
        }
    }

    setup_host(true, 64);
    if let Some(raw) = found.get(&0x39f0_e9ae_b156_a61c) {
        match larp_shader::emit::translate(raw) {
            Ok(mut hs) => {
                let v = val.validate(&mut hs.dxil);
                println!(
                    "  AMD-W64 probe 39f0e9aeb156a61c (PLACE_VALUES={}): dxil={}B val={}",
                    std::env::var("LARP_PLACE_VALUES").unwrap_or_else(|_| "default".into()),
                    hs.dxil.len(),
                    if v.is_ok() {
                        "OK".to_owned()
                    } else {
                        format!("ERR({})", v.unwrap_err())
                    }
                );
            }
            Err(e) => println!("  AMD-W64 probe 39f0e9aeb156a61c: TRANSLATE_ERR({e})"),
        }
    }
    for &h in glass_opt {
        if let Some(raw) = found.get(&h) {
            match larp_shader::emit::translate(raw) {
                Ok(mut hs) => {
                    let v = val.validate(&mut hs.dxil);
                    println!(
                        "  AMD-W64 glass_opt {h:016x}: dxil={}B val={}",
                        hs.dxil.len(),
                        if v.is_ok() {
                            "OK".to_owned()
                        } else {
                            format!("ERR({})", v.unwrap_err())
                        }
                    );
                }
                Err(e) => println!("  AMD-W64 glass_opt {h:016x}: TRANSLATE_ERR({e})"),
            }
        }
    }
    for &(h, at, count) in quad_edges {
        if let Some(raw) = found.get(&h) {
            let parsed = Container::parse(raw).expect("parse qe");
            let dxil_part = parsed.part(FourCC::DXIL).expect("dxil part");
            let natives = larp_shader::native_programs(dxil_part.data).expect("native qe");
            let native = &natives[0];
            let word_at = |bytes: &[u8], off: usize| -> Option<u32> {
                Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
            };
            let prev = word_at(&native.code, at.saturating_sub(4));
            let wqm = word_at(&native.code, at);
            let next = word_at(&native.code, at + 4);
            let tr = larp_shader::emit::translate(raw).map(|mut hs| {
                let v = val.validate(&mut hs.dxil);
                (hs.dxil.len(), v.is_ok())
            });
            println!(
                "  AMD-W64 quad_edge {h:016x} @{at:#x}(c={count}): prev={prev:#x?} wqm={wqm:#x?} next={next:#x?} tr={tr:?}"
            );
        }
    }
}
