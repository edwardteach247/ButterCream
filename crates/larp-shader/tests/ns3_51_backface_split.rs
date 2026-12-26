//! NS3-5.1 Wave 2 Lane 5: pure-HW 2-trace `FORCE_OPAQUE` backface-split integration checks,
//! candidate-body disassembly audit (proving zero back-face side effects across all 26
//! `Commit::Ne(0xfe)` sites), `dxil.dll val=OK` matrix across `nv_w32`/`amd_w32`/`amd_w64`,
//! `LARP_RQ_BACKFACE_SPLIT=0` vs `=1` comparison, and `shader-ab` DXIL dump harness.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::validator::Validator;
use larp_shader::emit::{self, HostShader};
use larp_shader::gfx10::{self, Instruction};
use larp_shader::native::{self, HwStage};

const SHADERS_18: &[&str] = &[
    "08e50a381bf0a55d",
    "0f9382de73901605",
    "0fa0a1fcb90a8d21",
    "306e8053bb5c7b83",
    "3592426e3e9142d8",
    "381ef16494cc782d",
    "3adb6fc86da11a5b",
    "41d9434155880e8a",
    "6d7fe7745ab9c6d8",
    "8e5d070d8d4793ea",
    "9ac4b1d124bf5473",
    "a74a0746279f960d",
    "aeb93e0888250bd3",
    "b58eb3ca6ee46427",
    "ca91c1392fd098a4",
    "d5f6125b52723fc9",
    "f22a76fcb967ee59",
    "f76abe011ea678b3",
];

const DUMP_3: &[&str] = &[
    "f22a76fcb967ee59",
    "3592426e3e9142d8",
    "b58eb3ca6ee46427",
];

/// `(hash16, site_index, body_c, body_j)` for all 26 `Commit::Ne(0xfe)` sites.
const BODY_SITES_26: &[(&str, usize, usize, usize)] = &[
    ("08e50a381bf0a55d", 2, 0x6078, 0x60a8),
    ("0f9382de73901605", 1, 0x1c9c, 0x1cb0),
    ("0f9382de73901605", 2, 0x25ec, 0x2600),
    ("0fa0a1fcb90a8d21", 2, 0x6158, 0x6188),
    ("306e8053bb5c7b83", 3, 0x46f0, 0x4720),
    ("306e8053bb5c7b83", 4, 0x5468, 0x5498),
    ("3592426e3e9142d8", 6, 0x7e04, 0x7e18),
    ("381ef16494cc782d", 6, 0xc910, 0xc940),
    ("3adb6fc86da11a5b", 1, 0x2508, 0x2538),
    ("3adb6fc86da11a5b", 2, 0x3278, 0x32a8),
    ("41d9434155880e8a", 2, 0x533c, 0x5350),
    ("6d7fe7745ab9c6d8", 6, 0xa954, 0xa968),
    ("8e5d070d8d4793ea", 6, 0xc818, 0xc848),
    ("9ac4b1d124bf5473", 1, 0x1eac, 0x1ec8),
    ("9ac4b1d124bf5473", 2, 0x281c, 0x2830),
    ("a74a0746279f960d", 2, 0x3eec, 0x3f00),
    ("aeb93e0888250bd3", 2, 0x468c, 0x46a0),
    ("b58eb3ca6ee46427", 6, 0x766c, 0x7680),
    ("ca91c1392fd098a4", 3, 0x35cc, 0x35e0),
    ("ca91c1392fd098a4", 4, 0x3f14, 0x3f28),
    ("d5f6125b52723fc9", 3, 0x35cc, 0x35e0),
    ("d5f6125b52723fc9", 4, 0x3f14, 0x3f28),
    ("f22a76fcb967ee59", 3, 0x3694, 0x36b0),
    ("f22a76fcb967ee59", 4, 0x409c, 0x40b8),
    ("f76abe011ea678b3", 1, 0x1c9c, 0x1cb0),
    ("f76abe011ea678b3", 2, 0x25ec, 0x2600),
];

fn load_containers() -> BTreeMap<String, Vec<u8>> {
    let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
    let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    let mut need: HashSet<&str> = SHADERS_18.iter().copied().collect();
    let mut containers: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let h = blake3::hash(c).to_hex();
        let short = &h[..16];
        if need.remove(short) {
            containers.insert(short.to_owned(), c.to_vec());
            if need.is_empty() {
                break;
            }
        }
        rest = tail;
    }
    assert!(need.is_empty(), "Missing retail containers: {need:?}");
    containers
}

fn decode_code(raw: &[u8]) -> Vec<u8> {
    let c = Container::parse(raw).expect("parse DXBC");
    let dxil = c.part(FourCC::DXIL).expect("DXIL part");
    let p = native::native_programs(dxil.data)
        .expect("native_programs")
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .expect("native shader program");
    p.code
}

fn has_side_effect_op(inst: &Instruction) -> bool {
    let n = inst.name().unwrap_or("");
    n.contains("store")
        || n.contains("atomic")
        || n.contains("ds_")
        || n.contains("exp")
        || n.contains("sendmsg")
        || n.contains("image_bvh")
        || n.contains("image_store")
        || n.contains("buffer_store")
        || n.contains("global_store")
        || n.contains("flat_store")
        || n.contains("scratch_store")
}

fn fmt_inst(inst: &Instruction) -> String {
    let name = inst.name().unwrap_or("<unknown>");
    let words: Vec<String> = inst.words.as_slice().iter().map(|w| format!("{w:08x}")).collect();
    format!("{name} [{}]", words.join(" "))
}

#[test]
#[ignore = "NS3-5.1 body disassembly audit on created-shaders.bin"]
fn ns3_51_disassemble_all_26_backface_bodies() {
    let containers = load_containers();
    let mut checked = 0usize;
    for &(h, site_idx, c_off, j_off) in BODY_SITES_26 {
        let raw = containers.get(h).expect("container");
        let code = decode_code(raw);
        let insts = gfx10::decode(&code).expect("gfx10 decode");
        let body: Vec<&Instruction> = insts
            .iter()
            .filter(|i| i.offset >= c_off && i.offset < j_off)
            .collect();
        assert!(
            !body.is_empty(),
            "{h} site#{site_idx} [{c_off:#x}..{j_off:#x}]: no matching instructions"
        );
        assert!(
            body.first().unwrap().offset == c_off,
            "{h} site#{site_idx}: expected first offset {c_off:#x}, got {:#x}",
            body.first().unwrap().offset
        );
        for i in &body {
            assert!(
                !has_side_effect_op(i),
                "{h} site#{site_idx} at {:#x}: unexpected side-effect op {:?}",
                i.offset,
                i.name()
            );
        }
        if matches!(h, "f22a76fcb967ee59" | "3592426e3e9142d8" | "b58eb3ca6ee46427") {
            println!("=== {h} site#{site_idx} body [{c_off:#x}..{j_off:#x}) ===");
            for i in &body {
                println!("  {:#06x}: {}", i.offset, fmt_inst(i));
            }
            if let Some(j_inst) = insts.iter().find(|i| i.offset == j_off) {
                println!("  {:#06x}: {}  <-- j (commit point)", j_inst.offset, fmt_inst(j_inst));
            }
        }
        checked += 1;
    }
    println!("=== BODY AUDIT: {checked}/{} checked, 0 side-effect ops ===", BODY_SITES_26.len());
}

fn translate_one(raw: &[u8]) -> Result<HostShader, String> {
    emit::translate(raw).map_err(|e| format!("{e}"))
}

fn dump_dxil_ir(dxil: &[u8], tag: &str) -> String {
    let tmp = std::env::temp_dir().join(format!("ns3-51-it-{tag}-{}.dxil", std::process::id()));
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

/// Validates all 18 shaders via public `emit::translate` + `dxil.dll` for the host env
/// (`LARP_RQ_BACKFACE_SPLIT=0` or `=1`), dumping `DUMP_3` when split is active on `nv_w32`.
#[test]
#[ignore = "NS3-5.1 integration validation + DXIL dump on created-shaders.bin"]
fn ns3_51_backface_split_validate_and_dump() {
    let split_on = !matches!(
        std::env::var("LARP_RQ_BACKFACE_SPLIT")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    );
    let target = std::env::var("NS3_51_TARGET").unwrap_or_else(|_| "nv_w32".to_owned());
    emit::set_host_rt_tier(11);
    emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::Pool, false);
    match target.as_str() {
        "nv_w32" => {
            emit::set_host_nvidia(true);
            emit::set_host_amd(false);
            emit::set_host_max_wave(32);
        }
        "amd_w32" => {
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_max_wave(32);
        }
        "amd_w64" => {
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_max_wave(64);
        }
        other => panic!("unknown NS3_51_TARGET={other}"),
    }

    let containers = load_containers();
    let val_path = Validator::default_path().expect("dxil.dll not found");
    let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");
    let dump_dir = PathBuf::from(r"C:\projects\GTAVI CL\runs\replace-bisect\ns3-51-w2-backface-dxil");
    if split_on && target == "nv_w32" {
        std::fs::create_dir_all(&dump_dir).expect("create dump dir");
    }

    let mut ok_count = 0usize;
    let mut fails = Vec::new();
    for &h in SHADERS_18 {
        let raw = containers.get(h).expect("container");
        let mut hs = match translate_one(raw) {
            Ok(hs) => hs,
            Err(e) => {
                fails.push(format!("{target} {h}: translate err {e}"));
                continue;
            }
        };
        let val_res = validator.validate(&mut hs.dxil);
        let ir = dump_dxil_ir(&hs.dxil, &format!("{target}-{}-{h}", if split_on { "on" } else { "off" }));
        let allocas = ir.matches(" alloca ").count();
        let isfin = ir.matches("isfinite").count();
        let rq_alloc = ir.matches("call i32 @dx.op.allocateRayQuery").count();
        let rq_trace = ir.matches("@dx.op.rayQuery_TraceRayInline").count();
        let rq_proc = ir.matches("call i1 @dx.op.rayQuery_Proceed.i1").count();
        let blocks = ir.matches("; <label>:").count();
        let ok = val_res.is_ok() && allocas == 0 && isfin == 0;
        println!(
            "IT {target:7} split={} {h}: val={} bytes={} blks={blocks} rq_alloc={rq_alloc} trace={rq_trace} proc={rq_proc} allocas={allocas} isfin={isfin}",
            u8::from(split_on),
            if val_res.is_ok() { "OK" } else { "ERR" },
            hs.dxil.len(),
        );
        if ok {
            ok_count += 1;
        } else {
            fails.push(format!("{target} {h}: val={val_res:?} allocas={allocas} isfin={isfin}"));
        }
        if split_on && target == "nv_w32" && DUMP_3.contains(&h) {
            let out_path = dump_dir.join(format!("{h}.compute.dxil"));
            std::fs::write(&out_path, &hs.dxil).expect("write dumped dxil");
            println!("  DUMPED {}", out_path.display());
        }
    }
    println!("=== IT {target} split={}: {ok_count}/{} val=OK ===", u8::from(split_on), SHADERS_18.len());
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
}
