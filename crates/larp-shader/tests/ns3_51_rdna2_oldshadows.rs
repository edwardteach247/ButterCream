use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::legacy::{self, LegacyShaderConfig, SFI0_RAYTRACING_1_1};
use larp_shader::emit::sites::{self, TrianglePositions};
use larp_shader::emit::validator::Validator;
use larp_shader::emit;

const TRACERS_5: &[&str] = &[
    "002e93a6cc2aa355", // CS_TraceShadowRays_Half
    "07c93bfb77fecebb", // CS_TraceShadowRays_Full
    "0e64f14fae060d04", // CS_TraceShadowRays_Quarter
    "96ccb14ef981fd85", // CS_TraceShadowRays_Eighth
    "dbdbf36298727135", // CS_TraceShadowRays_FullAdaptive
];

const MISS_18: &[&str] = &[
    "002e93a6cc2aa355",
    "07c93bfb77fecebb",
    "0873f80dd84a3c5c",
    "0e64f14fae060d04",
    "17829ac71aab4e8d",
    "32ed072b9f845048",
    "3592426e3e9142d8",
    "36f04a4ed0ad1d9b",
    "6d7fe7745ab9c6d8",
    "96ccb14ef981fd85",
    "a1b20bc47e3c9597",
    "afeea48bbb9913ad",
    "b58eb3ca6ee46427",
    "caf96a3229145fa6",
    "dbdbf36298727135",
    "e8c962358d862e3f",
    "f22a76fcb967ee59",
    "f607780aa8e502d0",
];

fn locate_catalog() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        if p.exists() {
            return p;
        }
    }
    let fallback = PathBuf::from(
        r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\cache\pipelines\created-shaders.bin",
    );
    if fallback.exists() {
        return fallback;
    }
    panic!("created-shaders.bin not found");
}

fn load_containers(hashes: &[&str]) -> BTreeMap<String, Vec<u8>> {
    let bytes = std::fs::read(locate_catalog()).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    let mut need: HashSet<&str> = hashes.iter().copied().collect();
    let mut out = BTreeMap::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let h = blake3::hash(c).to_hex();
        let short = &h[..16];
        if need.remove(short) {
            out.insert(short.to_owned(), c.to_vec());
            if need.is_empty() {
                break;
            }
        }
        rest = tail;
    }
    assert!(need.is_empty(), "Missing containers: {need:?}");
    out
}

fn read_sfi0(dxil: &[u8]) -> u64 {
    let Ok(c) = Container::parse(dxil) else {
        return 0;
    };
    let Some(p) = c.part(FourCC::SFI0) else {
        return 0;
    };
    if p.data.len() < 8 {
        return 0;
    }
    u64::from_le_bytes(p.data[..8].try_into().unwrap())
}

fn psv0_structure_count(dxil: &[u8]) -> usize {
    let Ok(c) = Container::parse(dxil) else {
        return 0;
    };
    let Some(psv) = c.part(FourCC::PSV0) else {
        return 0;
    };
    let d = psv.data;
    let u32_at = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap()) as usize;
    if d.len() < 16 {
        return 0;
    }
    let info = u32_at(0);
    if d.len() < info + 12 {
        return 0;
    }
    let count = u32_at(info + 4);
    let stride = u32_at(info + 8);
    let table_at = info + 12;
    if stride < 24 {
        return 0;
    }
    (0..count)
        .filter(|&k| {
            let at = table_at + k * stride;
            at + 20 <= d.len() && u32_at(at + 16) == 16
        })
        .count()
}

fn dump_dxil_ir(dxil: &[u8], tag: &str) -> String {
    let tmp = std::env::temp_dir().join(format!("ns3-51-w2-{tag}-{}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).expect("write temp dxil");
    let dxc = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe";
    let out = std::process::Command::new(dxc)
        .args(["-dumpbin"])
        .arg(&tmp)
        .output()
        .expect("run dxc -dumpbin");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "dxc -dumpbin failed for {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[derive(Clone, Copy)]
struct MatrixMode {
    name: &'static str,
    amd: bool,
    rdna2: bool,
    max_wave: u32,
    rt_tier: i32,
    no_rt: bool,
    queries: bool,
    committed_guard: bool,
}

#[test]
#[ignore = "NS3-5.1 Wave 2 Lane 1: real-corpus RDNA2/no_rt/NV matrix across 5 oldshadows TRACERS + 18 miss-only"]
fn ns3_51_w2_rdna2_oldshadows_matrix() {
    let containers = load_containers(MISS_18);
    let val_path = Validator::default_path().expect("dxil.dll not found");
    let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");

    let modes = [
        MatrixMode {
            name: "amd_rdna2_no_rt_w64",
            amd: true,
            rdna2: true,
            max_wave: 64,
            rt_tier: 0,
            no_rt: true,
            queries: false,
            committed_guard: false,
        },
        MatrixMode {
            name: "amd_rdna2_rt_on_w64",
            amd: true,
            rdna2: true,
            max_wave: 64,
            rt_tier: 11,
            no_rt: false,
            queries: true,
            committed_guard: true,
        },
        MatrixMode {
            name: "amd_rdna2_rt_on_w32",
            amd: true,
            rdna2: true,
            max_wave: 32,
            rt_tier: 11,
            no_rt: false,
            queries: true,
            committed_guard: true,
        },
        MatrixMode {
            name: "nv_no_rt_w32",
            amd: false,
            rdna2: false,
            max_wave: 32,
            rt_tier: 0,
            no_rt: true,
            queries: false,
            committed_guard: false,
        },
        MatrixMode {
            name: "nv_rt_on_w32",
            amd: false,
            rdna2: false,
            max_wave: 32,
            rt_tier: 11,
            no_rt: false,
            queries: true,
            committed_guard: true,
        },
    ];

    let mut all_failures = Vec::new();

    for m in modes {
        println!("\n=== MODE: {} ===", m.name);
        emit::set_host_amd(m.amd);
        emit::set_host_rdna2(m.rdna2);
        emit::set_host_nvidia(!m.amd);
        emit::set_host_max_wave(m.max_wave);
        emit::set_host_rt_tier(m.rt_tier);
        sites::set_host_no_rt(m.no_rt);
        sites::set_host_rt_mode(m.queries, TrianglePositions::Pool, m.committed_guard);

        let cfg = LegacyShaderConfig {
            no_rt_miss: m.no_rt,
            ..Default::default()
        };

        legacy::configure(cfg);
        sites::set_host_no_rt(m.no_rt);
        sites::set_host_rt_mode(m.queries, TrianglePositions::Pool, m.committed_guard);

        let mut ok_count = 0usize;
        for &h in MISS_18 {
            let is_tracer = TRACERS_5.contains(&h);
            let raw = containers.get(h).unwrap();
            match emit::translate(raw) {
                Ok(mut hs) => {
                    let val_res = validator.validate(&mut hs.dxil);
                    let sfi0 = read_sfi0(&hs.dxil);
                    let rt_flag = (sfi0 & SFI0_RAYTRACING_1_1) != 0;
                    let structs = psv0_structure_count(&hs.dxil);
                    let disasm = dump_dxil_ir(&hs.dxil, &format!("{}-{h}", m.name));
                    let rq_alloc = disasm.matches("call i32 @dx.op.allocateRayQuery").count();
                    let rq_ops = disasm.matches("@dx.op.rayQuery_").count();
                    let isfin = disasm.matches("isfinite").count();
                    let rtas_decl = disasm.matches("RaytracingAccelerationStructure").count();
                    let raw_loads = disasm.matches("@dx.op.rawBufferLoad").count();
                    let tex_samples = disasm.matches("@dx.op.sample").count();
                    let get_dims = disasm.matches("@dx.op.getDimensions").count();
                    let undef_count = disasm.matches("undef").count();
                    let rtas_srvs: Vec<u8> = hs
                        .root_srvs
                        .iter()
                        .copied()
                        .filter(|&s| sites::is_rtas_slot(s))
                        .collect();
                    let ok = val_res.is_ok()
                        && isfin == 0
                        && if m.no_rt {
                            !rt_flag
                                && structs == 0
                                && rtas_srvs.is_empty()
                                && rq_alloc == 0
                                && rq_ops == 0
                                && rtas_decl == 0
                        } else {
                            rq_alloc > 0
                        };
                    println!(
                        "  {} {h}{}: val={} bytes={} sfi0_rt={} structs={} rtas_srvs={rtas_srvs:?} rq_alloc={rq_alloc} rq_ops={rq_ops} rtas={rtas_decl} raw_ld={raw_loads} sample={tex_samples} dims={get_dims} undef={undef_count} isfin={isfin}",
                        if ok { "OK  " } else { "FAIL" },
                        if is_tracer { "*" } else { " " },
                        if val_res.is_ok() { "OK" } else { "ERR" },
                        hs.dxil.len(),
                        rt_flag,
                        structs,
                    );
                    if !ok {
                        all_failures.push(format!(
                            "{} {h}: val={val_res:?} rt={rt_flag} structs={structs} rtas_srvs={rtas_srvs:?} rq={rq_alloc}/{rq_ops} isfin={isfin}",
                            m.name
                        ));
                    } else {
                        ok_count += 1;
                    }
                    if is_tracer
                        && std::env::var_os("DUMP_TRACER_IR").is_some()
                    {
                        let out_p = std::env::temp_dir()
                            .join(format!("dump-{}-{h}.ll", m.name));
                        let _ = std::fs::write(&out_p, &disasm);
                    }
                }
                Err(e) => {
                    println!(
                        "  FAIL {h}{}: ERR: {e}",
                        if is_tracer { "*" } else { " " }
                    );
                    all_failures.push(format!("{} {h}: err: {e}", m.name));
                }
            }
        }
        println!("--- {} SUMMARY: {ok_count}/{} ---", m.name, MISS_18.len());
    }

    assert!(
        all_failures.is_empty(),
        "Matrix failures ({}):\n{}",
        all_failures.len(),
        all_failures.join("\n")
    );
}
