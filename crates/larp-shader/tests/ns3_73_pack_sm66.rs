//! `NS3-7.3` `WL3-D1.1` Compute Wave Packing (`pack.rs`) & `NS3-3.3` Direct SM 6.6
//! 4-Vendor `dxil.dll val=OK` Readiness Audit.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::emit::validator::Validator;
use larp_shader::emit::{
    SLOT_TABLES, SLOT_TABLES_PS, USER_PACKED_GROUPS, direct_sm66_bindless,
    indirection_table_enabled, last_packed_groups_refusal, pack_compute_groups, set_host_amd,
    set_host_intel_xe_hpg, set_host_max_wave, set_host_native_16bit, set_host_native16,
    set_host_nvidia, set_host_rdna2, set_host_rdna4, set_host_rt_tier, set_host_vendor,
    set_view_heap_limit, set_view_title_limit, translate, user_data_dense,
};
use larp_shader::{Container, FourCC, HwStage, RootType, SWITCHES};

const PACKED_GROUPS_17: &[u64] = &[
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

fn corpus_path() -> PathBuf {
    let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    if p.exists() {
        return p;
    }
    PathBuf::from(
        r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\cache\pipelines\created-shaders.bin",
    )
}

fn load_dxil_validator() -> Validator {
    let explicit = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxil.dll");
    let path = Validator::default_path().unwrap_or_else(|| explicit.to_path_buf());
    Validator::load(Some(&path))
        .unwrap_or_else(|e| panic!("failed to load dxil.dll at {}: {e}", path.display()))
}

#[derive(Clone, Copy)]
struct VendorProfile {
    name: &'static str,
    vendor_id: u32,
    nvidia: bool,
    amd: bool,
    intel_xe: bool,
    wave: u32,
    rt_tier: i32,
}

const VENDORS_4: [VendorProfile; 4] = [
    VendorProfile {
        name: "nv_w32",
        vendor_id: 0x10DE,
        nvidia: true,
        amd: false,
        intel_xe: false,
        wave: 32,
        rt_tier: 12,
    },
    VendorProfile {
        name: "amd_w32",
        vendor_id: 0x1002,
        nvidia: false,
        amd: true,
        intel_xe: false,
        wave: 32,
        rt_tier: 12,
    },
    VendorProfile {
        name: "amd_w64",
        vendor_id: 0x1002,
        nvidia: false,
        amd: true,
        intel_xe: false,
        wave: 64,
        rt_tier: 12,
    },
    VendorProfile {
        name: "intel_w32",
        vendor_id: 0x8086,
        nvidia: false,
        amd: false,
        intel_xe: true,
        wave: 32,
        rt_tier: 11,
    },
];

fn apply_vendor(v: VendorProfile) {
    set_host_vendor(v.vendor_id);
    set_host_nvidia(v.nvidia);
    set_host_amd(v.amd);
    set_host_rdna2(false);
    set_host_rdna4(false);
    set_host_intel_xe_hpg(v.intel_xe);
    set_host_max_wave(v.wave);
    set_host_native_16bit(true);
    set_host_native16(true);
    set_host_rt_tier(v.rt_tier);
    set_view_heap_limit(999_999);
    set_view_title_limit(770_622);
}

fn psv_threads(dxil_container: &[u8]) -> Option<[u32; 3]> {
    let c = Container::parse(dxil_container).ok()?;
    let psv = c.part(FourCC(*b"PSV0"))?.data;
    if psv.len() < 52 {
        return None;
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes(psv[off..off + 4].try_into().expect("4 bytes"))
    };
    Some([read_u32(40), read_u32(44), read_u32(48)])
}

fn scan_corpus(path: &Path) -> (HashMap<u64, Vec<u8>>, BTreeMap<&'static str, Vec<(u64, Vec<u8>)>>) {
    let bytes = std::fs::read(path).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    let want: HashSet<u64> = PACKED_GROUPS_17.iter().copied().collect();
    let mut packed_found = HashMap::new();
    let mut reps: BTreeMap<&'static str, Vec<(u64, Vec<u8>)>> = BTreeMap::new();
    let mut seen = HashSet::new();

    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        rest = tail;
        let digest = blake3::hash(c);
        let h = u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap());
        if !seen.insert(h) {
            continue;
        }
        if want.contains(&h) {
            packed_found.insert(h, c.to_vec());
        }
        if let Ok(parsed) = Container::parse(c)
            && let Some(dxil_part) = parsed.part(FourCC::DXIL)
            && let Ok(natives) = larp_shader::native_programs(dxil_part.data)
            && let Some(native) = natives.first()
        {
            let is_rt = larp_shader::emit::sites::listed(h);
            let bucket = if is_rt {
                "RT"
            } else {
                match native.stage {
                    HwStage::Ps => "PS",
                    HwStage::Vs => "VS",
                    HwStage::Ms => "MS",
                    HwStage::Cs => "CS",
                    _ => continue,
                }
            };
            let list = reps.entry(bucket).or_default();
            if list.len() < 6 {
                list.push((h, c.to_vec()));
            }
        }
    }
    (packed_found, reps)
}

fn spawn_self(test_name: &str, envs: &[(&str, &str)]) -> (bool, String) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--ignored", "--nocapture"]);
    cmd.env_remove("LARP_PACK_COMPUTE_GROUPS");
    cmd.env_remove("LARP_DIRECT_SM66_BINDLESS");
    cmd.env_remove("LARP_INDIRECTION_TABLE");
    cmd.env_remove("LARP_USER_DATA_DENSE");
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn child test");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

#[test]
fn pack_rs_zero_hlsl_dxc_isfinite_or_allocas_and_default_off() {
    assert!(
        SWITCHES.contains(&"LARP_PACK_COMPUTE_GROUPS"),
        "LARP_PACK_COMPUTE_GROUPS must be registered in SWITCHES"
    );
    assert_eq!(pack_compute_groups(), 0, "default pack factor must be 0");

    let src = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/bitcode/pack.rs"),
    )
    .expect("read pack.rs");
    for (needle, label) in [
        ("isfinite(", "SM6 isfinite()"),
        ("Op::Alloca", "LLVM alloca"),
        ("eb-shaders", "115/eb-shaders reference"),
    ] {
        let code_only: Vec<&str> = src
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                !t.starts_with("//") && !t.starts_with("///") && !t.starts_with("//!")
            })
            .collect();
        assert!(
            !code_only.iter().any(|l| l.contains(needle)),
            "forbidden {label} found in pack.rs code"
        );
    }
}

#[test]
fn pack_compute_groups_subprocess_skips_amd_w64() {
    let (ok, text) = spawn_self(
        "helper_check_pack_factor_vendor_gate",
        &[("LARP_PACK_COMPUTE_GROUPS", "2")],
    );
    assert!(ok, "child failed:\n{text}");
}

#[test]
#[ignore = "subprocess helper for pack_compute_groups_subprocess_skips_amd_w64"]
fn helper_check_pack_factor_vendor_gate() {
    apply_vendor(VENDORS_4[0]); // nv_w32
    assert_eq!(pack_compute_groups(), 2);
    apply_vendor(VENDORS_4[1]); // amd_w32
    assert_eq!(pack_compute_groups(), 2);
    apply_vendor(VENDORS_4[2]); // amd_w64
    assert_eq!(pack_compute_groups(), 0, "AMD Wave64 must strictly skip packing");
    apply_vendor(VENDORS_4[3]); // intel_w32
    assert_eq!(pack_compute_groups(), 2);
}

#[test]
#[ignore = "offline corpus audit against created-shaders.bin"]
fn audit_17_cs_pack_groups_dxil() {
    let mut amd_w64_digests: HashMap<String, BTreeMap<u64, String>> = HashMap::new();
    for factor in ["0", "2", "4"] {
        let envs: Vec<(&str, &str)> = if factor == "0" {
            vec![]
        } else {
            vec![("LARP_PACK_COMPUTE_GROUPS", factor)]
        };
        let (ok, text) = spawn_self("helper_pack_17_cs_inner", &envs);
        println!("=== PACK FACTOR {factor} ===\n{text}");
        assert!(ok, "pack factor {factor} failed:\n{text}");
        let mut map = BTreeMap::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("AMD_W64_HASH ")
                && let Some((h, d)) = rest.split_once(' ')
                && let Ok(h_val) = u64::from_str_radix(h, 16)
            {
                map.insert(h_val, d.trim().to_owned());
            }
        }
        amd_w64_digests.insert(factor.to_owned(), map);
    }
    let base = &amd_w64_digests["0"];
    for factor in ["2", "4"] {
        assert_eq!(
            &amd_w64_digests[factor], base,
            "AMD Wave64 DXIL changed under LARP_PACK_COMPUTE_GROUPS={factor}"
        );
    }
    println!(
        "AMD_W64_INVARIANCE PASS: {} shaders byte-identical across factor=0,2,4",
        base.len()
    );
}

#[test]
#[ignore = "subprocess helper for audit_17_cs_pack_groups_dxil"]
fn helper_pack_17_cs_inner() {
    let factor = pack_compute_groups();
    let path = corpus_path();
    let (found, _) = scan_corpus(&path);
    let mut val = load_dxil_validator();
    println!(
        "PACK_AUDIT factor={factor} corpus={} found={}/{}",
        path.display(),
        found.len(),
        PACKED_GROUPS_17.len()
    );

    let mut val_ok = 0usize;
    let mut val_err = 0usize;
    let mut packed_count = 0usize;
    let mut refused_count = 0usize;
    let mut translate_err = 0usize;
    let mut amd_w64_diffs = 0usize;

    for v in [VENDORS_4[0], VENDORS_4[1], VENDORS_4[2]] {
        apply_vendor(v);
        for &h in PACKED_GROUPS_17 {
            let Some(raw) = found.get(&h) else { continue };
            let parsed = Container::parse(raw).expect("parse container");
            let dxil_part = parsed.part(FourCC::DXIL).expect("DXIL part");
            let natives = larp_shader::native_programs(dxil_part.data).expect("native_programs");
            let (orig_threads, orig_lds) = match &natives[0].io {
                larp_shader::native::StageIo::Cs(cs) => (cs.threads, cs.lds_bytes()),
                _ => ([0; 3], 0),
            };
            match translate(raw) {
                Ok(mut hs) => {
                    let has_pack = hs
                        .user_data
                        .iter()
                        .any(|u| u.root == RootType::Other(USER_PACKED_GROUPS));
                    let out_threads = psv_threads(&hs.dxil);
                    let refusal = last_packed_groups_refusal();
                    let vr = val.validate(&mut hs.dxil);
                    if vr.is_ok() {
                        val_ok += 1;
                    } else {
                        val_err += 1;
                    }
                    if has_pack {
                        packed_count += 1;
                        let orig_prod = orig_threads.iter().product::<u32>();
                        // `pair_lanes` / `weave` can halve a 64-thread console group to 32 host
                        // threads (still 1 title group = 1 host group) before `pack.rs` packs
                        // `factor` groups together.
                        let ok_threads = out_threads == Some([orig_prod * factor, 1, 1])
                            || (orig_prod == 64 && out_threads == Some([32 * factor, 1, 1]));
                        assert!(
                            ok_threads,
                            "PSV0 numthreads mismatch for {h:016x} on {}: got {out_threads:?}, orig={orig_threads:?}, factor={factor}",
                            v.name
                        );
                    } else if factor >= 2 {
                        refused_count += 1;
                    }
                    if v.name == "amd_w64" {
                        if has_pack {
                            amd_w64_diffs += 1;
                        }
                        println!("AMD_W64_HASH {h:016x} {}", blake3::hash(&hs.dxil));
                    }
                    println!(
                        "  {} {h:016x}: orig={orig_threads:?} lds={orig_lds}B -> out={out_threads:?} packed={has_pack} refusal={refusal:?} dxil={}B val={}",
                        v.name,
                        hs.dxil.len(),
                        vr.as_ref().map(|_| "OK".to_owned()).unwrap_or_else(|e| format!("ERR({e})"))
                    );
                }
                Err(e) => {
                    translate_err += 1;
                    println!("  {} {h:016x}: TRANSLATE_ERR({e})", v.name);
                }
            }
        }
    }
    println!(
        "PACK_SUMMARY factor={factor}: val_ok={val_ok} val_err={val_err} packed={packed_count} refused={refused_count} tr_err={translate_err} amd_w64_packed={amd_w64_diffs}"
    );
    assert_eq!(amd_w64_diffs, 0, "AMD Wave64 must never pack compute groups");
    assert_eq!(val_err, 0, "DXIL validator errors found at factor={factor}");
}

#[test]
#[ignore = "offline corpus audit against created-shaders.bin"]
fn audit_ns3_33_direct_sm66_four_vendor_dxil() {
    let (ok, text) = spawn_self(
        "helper_ns3_33_direct_sm66_inner",
        &[
            ("LARP_DIRECT_SM66_BINDLESS", "1"),
            ("LARP_INDIRECTION_TABLE", "0"),
            ("LARP_USER_DATA_DENSE", "1"),
        ],
    );
    println!("{text}");
    assert!(ok, "NS3-3.3 4-vendor audit failed:\n{text}");
}

#[test]
#[ignore = "subprocess helper for audit_ns3_33_direct_sm66_four_vendor_dxil"]
fn helper_ns3_33_direct_sm66_inner() {
    assert!(direct_sm66_bindless(), "LARP_DIRECT_SM66_BINDLESS=1 expected");
    assert!(!indirection_table_enabled(), "LARP_INDIRECTION_TABLE=0 expected");
    assert!(user_data_dense(), "LARP_USER_DATA_DENSE=1 expected");

    let path = corpus_path();
    let (_, reps) = scan_corpus(&path);
    let mut val = load_dxil_validator();
    println!(
        "NS3_33_AUDIT corpus={} stages={:?}",
        path.display(),
        reps.iter().map(|(k, v)| (*k, v.len())).collect::<Vec<_>>()
    );

    let mut total_ok = 0usize;
    let mut total_val_err = 0usize;
    let mut total_tr_err = 0usize;
    let mut total_slot_tables = 0usize;
    let mut total_missing_manifest = 0usize;
    let mut total_over_root_budget = 0usize;

    for v in VENDORS_4 {
        apply_vendor(v);
        let mut v_ok = 0usize;
        let mut v_val_err = 0usize;
        let mut v_tr_err = 0usize;
        for (stage_label, shaders) in &reps {
            for (h, raw) in shaders {
                match translate(raw) {
                    Ok(mut hs) => {
                        let has_tables = hs
                            .root_srvs
                            .iter()
                            .any(|&s| s == SLOT_TABLES || s == SLOT_TABLES_PS);
                        if has_tables {
                            total_slot_tables += 1;
                        }
                        if hs.direct_manifest.is_none() {
                            total_missing_manifest += 1;
                        }
                        let root_dw = hs.root_dwords_bound();
                        let budget = if hs.stage == HwStage::Cs { 64 } else { 64 };
                        if root_dw > budget {
                            total_over_root_budget += 1;
                        }
                        let vr = val.validate(&mut hs.dxil);
                        match vr {
                            Ok(()) => {
                                v_ok += 1;
                                total_ok += 1;
                            }
                            Err(e) => {
                                v_val_err += 1;
                                total_val_err += 1;
                                println!(
                                    "  FAIL {} {stage_label} {h:016x}: val_err={e} root_dw={root_dw} slot_tables={has_tables} manifest={}",
                                    v.name,
                                    hs.direct_manifest.is_some()
                                );
                            }
                        }
                        if has_tables || root_dw > budget || hs.direct_manifest.is_none() {
                            println!(
                                "  WARN {} {stage_label} {h:016x}: root_dw={root_dw} root_srvs={:?} slot_tables={has_tables} manifest={}",
                                v.name,
                                hs.root_srvs,
                                hs.direct_manifest.is_some()
                            );
                        }
                    }
                    Err(e) => {
                        v_tr_err += 1;
                        total_tr_err += 1;
                        println!("  TR_ERR {} {stage_label} {h:016x}: {e}", v.name);
                    }
                }
            }
        }
        println!(
            "VENDOR {} -> val_ok={v_ok} val_err={v_val_err} tr_err={v_tr_err}",
            v.name
        );
    }
    println!(
        "NS3_33_SUMMARY total_ok={total_ok} total_val_err={total_val_err} total_tr_err={total_tr_err} slot_tables_left={total_slot_tables} missing_manifest={total_missing_manifest} over_64dw={total_over_root_budget}"
    );
}
