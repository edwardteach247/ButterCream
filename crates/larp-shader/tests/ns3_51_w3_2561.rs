//! Wave 3 Big-2 particle light-atlas shaders verification & forensics (`NS3-5.1`).
//!
//! Targets:
//! - `2561af9577c47289` (`ptfx_CS_lightAtlas_Sprite`, 10,018 LOC `.hlsl`)
//! - `c06aa62112ffba4c` (`ptfx_CS_lightAtlas_Trail`, 7,473 LOC `.hlsl`)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGETS: &[(&str, &str)] = &[
    ("2561af9577c47289", "ptfx_CS_lightAtlas_Sprite"),
    ("c06aa62112ffba4c", "ptfx_CS_lightAtlas_Trail"),
];

const PROFILES: &[&str] = &["nv_w32", "amd_w32", "amd_w64", "intel_w32"];

fn find_created_shaders_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_CREATED_SHADERS")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
    {
        if p.is_file() {
            return p;
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        if p.is_file() {
            return p;
        }
    }
    let fallback = PathBuf::from(
        r"C:\Users\Edward\AppData\Local\larp\cache\pipelines\created-shaders.bin",
    );
    assert!(fallback.is_file(), "created-shaders.bin not found");
    fallback
}

fn load_target_containers() -> BTreeMap<String, Vec<u8>> {
    let cache_dir = std::env::temp_dir().join("ns3-51-w3-2561-bins");
    let _ = std::fs::create_dir_all(&cache_dir);
    let mut found = BTreeMap::new();
    let mut missing = std::collections::BTreeSet::new();
    for &(h, _) in TARGETS {
        let p = cache_dir.join(format!("{h}.retail.bin"));
        if p.is_file() {
            if let Ok(bytes) = std::fs::read(&p) {
                found.insert(h.to_owned(), bytes);
                continue;
            }
        }
        missing.insert(h);
    }
    if !missing.is_empty() {
        let catalog = find_created_shaders_bin();
        let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
        let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
        while let Some((len, tail)) = rest.split_first_chunk::<4>() {
            let n = u32::from_le_bytes(*len) as usize;
            let Some((c, tail)) = tail.split_at_checked(n) else {
                break;
            };
            let h = blake3::hash(c).to_hex();
            let short = &h[..16];
            if missing.remove(short) {
                let _ = std::fs::write(cache_dir.join(format!("{short}.retail.bin")), c);
                found.insert(short.to_owned(), c.to_vec());
                if missing.is_empty() {
                    break;
                }
            }
            rest = tail;
        }
    }
    assert_eq!(found.len(), TARGETS.len(), "missing target containers from created-shaders.bin");
    found
}

fn find_dxc_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
    {
        if p.is_file() {
            return Some(p);
        }
    }
    let mut found = Vec::new();
    for root in [
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ] {
        if let Ok(entries) = std::fs::read_dir(root) {
            for e in entries.flatten() {
                let exe = e.path().join("x64").join("dxc.exe");
                if exe.is_file() {
                    found.push(exe);
                }
            }
        }
    }
    found.sort();
    found.pop()
}

#[derive(Default, Debug)]
struct IrStats {
    disasm_ok: bool,
    ir_insts: usize,
    bars: usize,
    lds_bytes: usize,
    allocas: usize,
    isfinite: bool,
    wave_ops: usize,
    wfirst: usize,
    tloads: usize,
    samps: usize,
    atomics: usize,
    md_ws: bool,
    ir_text: String,
}

fn disassemble_and_stats(dxc: Option<&Path>, dxil: &[u8], tag: &str) -> IrStats {
    let Some(dxc_exe) = dxc else {
        return IrStats::default();
    };
    let tmp = std::env::temp_dir().join(format!("ns3-51-w3-dis-{}-{tag}.dxil", std::process::id()));
    if std::fs::write(&tmp, dxil).is_err() {
        return IrStats::default();
    }
    let output = Command::new(dxc_exe).args(["-dumpbin"]).arg(&tmp).output();
    let _ = std::fs::remove_file(&tmp);
    let Ok(out) = output else {
        return IrStats::default();
    };
    if !out.status.success() {
        return IrStats::default();
    }
    let ir = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut s = IrStats {
        disasm_ok: true,
        ..Default::default()
    };
    let mut in_fn = false;
    for line in ir.lines() {
        let t = line.trim();
        if t.starts_with("define ") {
            in_fn = true;
            continue;
        }
        if in_fn && t == "}" {
            in_fn = false;
            continue;
        }
        if t.contains("addrspace(3) global") {
            if let Some(start) = t.find('[').map(|i| i + 1) {
                if let Some(end) = t[start..].find(" x ").map(|i| start + i) {
                    if let Ok(n) = t[start..end].trim().parse::<usize>() {
                        let elem_b = if t[end..].starts_with(" x i64") || t[end..].starts_with(" x double") {
                            8
                        } else if t[end..].starts_with(" x i16") || t[end..].starts_with(" x half") {
                            2
                        } else {
                            4
                        };
                        s.lds_bytes += n * elem_b;
                    }
                }
            }
        }
        if t.contains("; WaveSize=") || t.contains(", i32 11, !") || t.contains(", i32 23, !") {
            s.md_ws = true;
        }
        if !in_fn || t.is_empty() || t.starts_with(';') || t.ends_with(':') {
            continue;
        }
        s.ir_insts += 1;
        if t.contains(" = alloca ") {
            s.allocas += 1;
        }
        if t.contains("isfinite") {
            s.isfinite = true;
        }
        if t.contains("atomicrmw ") || t.contains("@dx.op.atomic") {
            s.atomics += 1;
        }
        if t.contains("call ") {
            if t.contains("@dx.op.barrier(") {
                s.bars += 1;
            }
            if t.contains("@dx.op.wave") {
                s.wave_ops += 1;
            }
            if t.contains("@dx.op.waveIsFirstLane") {
                s.wfirst += 1;
            }
            if t.contains("@dx.op.textureLoad") {
                s.tloads += 1;
            }
            if t.contains("@dx.op.sample") {
                s.samps += 1;
            }
        }
    }
    s.ir_text = ir;
    s
}

fn psv_wave_minmax(dxil: &[u8]) -> (u32, u32) {
    let Ok(c) = larp_shader::Container::parse(dxil) else {
        return (0, 0);
    };
    let Some(psv) = c.part(larp_shader::FourCC::PSV0) else {
        return (0, 0);
    };
    let d = psv.data;
    if d.len() < 28 {
        return (0, 0);
    }
    let info_sz = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
    if info_sz >= 24 && 4 + 24 <= d.len() {
        (
            u32::from_le_bytes(d[20..24].try_into().unwrap()),
            u32::from_le_bytes(d[24..28].try_into().unwrap()),
        )
    } else {
        (0, 0)
    }
}

fn run_profile_worker(profile: &str) {
    use larp_shader::emit::validator::Validator;

    match profile {
        "nv_w32" => {
            larp_shader::emit::set_host_vendor(0x10DE);
            larp_shader::emit::set_host_nvidia(true);
            larp_shader::emit::set_host_amd(false);
            larp_shader::emit::set_host_max_wave(32);
        }
        "amd_w32" => {
            larp_shader::emit::set_host_vendor(0x1002);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(true);
            larp_shader::emit::set_host_max_wave(32);
        }
        "amd_w64" => {
            larp_shader::emit::set_host_vendor(0x1002);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(true);
            larp_shader::emit::set_host_max_wave(64);
        }
        "intel_w32" => {
            larp_shader::emit::set_host_vendor(0x8086);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(false);
            larp_shader::emit::set_host_max_wave(32);
        }
        other => panic!("unknown profile {other}"),
    }
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);

    let bins = load_target_containers();
    let dxc = find_dxc_exe();
    let mut validator = Validator::load(Validator::default_path().as_deref());
    let dump_dir = std::env::var_os("W3_DUMP_DIR").map(PathBuf::from);
    if let Some(ref dir) = dump_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    for &(hash, label) in TARGETS {
        let raw = &bins[hash];
        if profile == "nv_w32" {
            if let Some(ref dir) = dump_dir {
                let c = larp_shader::Container::parse(raw).expect("parse");
                let dxil = c.part(larp_shader::FourCC::DXIL).expect("DXIL");
                let progs = larp_shader::native_programs(dxil.data).expect("native_programs");
                let prog = progs.iter().find(|p| p.stage == larp_shader::HwStage::Cs).expect("CS");
                let fnv = larp_shader::emit::code_key(&prog.code);
                let insns = larp_shader::gfx10::decode(&prog.code).expect("decode gfx10");
                let mut asm = String::new();
                for ins in &insns {
                    use std::fmt::Write;
                    let _ = writeln!(asm, "{:06x}: {:08x?}  {}", ins.offset, &ins.words[..], ins.text(true));
                }
                let _ = std::fs::write(dir.join(format!("{hash}.gfx10.txt")), asm);
                println!(
                    "GFX10 {hash} ({label}): code_len={} fnv={fnv:#018x} insns={} vgprs={} wave64={}",
                    prog.code.len(),
                    insns.len(),
                    prog.vgprs,
                    prog.wave64
                );
            }
        }

        let mut hs = larp_shader::emit::translate(raw)
            .unwrap_or_else(|e| panic!("[{profile}] {hash} translate failed: {e}"));
        let val = match validator.as_mut() {
            Ok(v) => match v.validate(&mut hs.dxil) {
                Ok(()) => "OK".to_owned(),
                Err(e) => panic!("[{profile}] {hash} dxil.dll validation failed: {e}"),
            },
            Err(e) => panic!("dxil.dll unavailable: {e}"),
        };
        let digest = larp_shader::emit::container_digest(&hs.dxil);
        assert_eq!(&hs.dxil[4..20], &digest, "[{profile}] {hash} bad DXBC digest");
        let stats = disassemble_and_stats(dxc.as_deref(), &hs.dxil, &format!("{profile}-{hash}"));
        assert!(stats.disasm_ok, "[{profile}] {hash} dxc -dumpbin failed");
        assert_eq!(stats.allocas, 0, "[{profile}] {hash} emitted allocas={}", stats.allocas);
        assert!(!stats.isfinite, "[{profile}] {hash} emitted SM6 isfinite");
        let (wmin, wmax) = psv_wave_minmax(&hs.dxil);
        if profile == "intel_w32" {
            assert!(!stats.md_ws, "[intel_w32] {hash} emitted WaveSize metadata");
            assert_eq!(
                (wmin, wmax),
                (0, u32::MAX),
                "[intel_w32] {hash} unexpected PSV0 wave min/max ({wmin}, {wmax})"
            );
        }
        // Tight Wave 3 regression gates matching/beating `.hlsl` across all 4 targets:
        // - `2561af95`: <= 105K B, <= 12.5k insts, <= 80 samps, 0 bars, 0 B LDS
        // - `c06aa621`: < 99K B, <= 12.5k insts, <= 80 samps, 0 bars, 0 B LDS
        let max_bytes = if hash == "2561af9577c47289" { 105_000 } else { 99_000 };
        assert!(
            hs.dxil.len() <= max_bytes,
            "[{profile}] {hash} DXIL bytes {} > {max_bytes}",
            hs.dxil.len()
        );
        assert!(
            stats.ir_insts <= 12_500,
            "[{profile}] {hash} IR insts {} > 12500",
            stats.ir_insts
        );
        assert!(
            stats.samps <= 80,
            "[{profile}] {hash} samples {} > 80",
            stats.samps
        );
        assert_eq!(stats.bars, 0, "[{profile}] {hash} emitted {} barriers", stats.bars);
        assert_eq!(
            stats.lds_bytes, 0,
            "[{profile}] {hash} emitted {} B LDS",
            stats.lds_bytes
        );
        if let Some(ref dir) = dump_dir {
            let _ = std::fs::write(dir.join(format!("{hash}.{profile}.ll")), &stats.ir_text);
        }
        let line = format!(
            "PROFILE={profile:9} HASH={hash} ({label}) bytes={:7} insts={:6} bars={:2} lds={:4}B samps={:3} tload={:2} wave={:3} wfirst={:2} atom={:2} allocas={} isf={} md_ws={:<5} psv_w=({},{}) val={val}",
            hs.dxil.len(),
            stats.ir_insts,
            stats.bars,
            stats.lds_bytes,
            stats.samps,
            stats.tloads,
            stats.wave_ops,
            stats.wfirst,
            stats.atomics,
            stats.allocas,
            stats.isfinite,
            stats.md_ws,
            wmin,
            wmax,
        );
        println!("{line}");
        eprintln!("{line}");
        if let Some(ref dir) = dump_dir {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("summary.txt"))
            {
                let _ = writeln!(f, "{line}");
            }
        }
    }
    let (_, dxc_fallback, _) = larp_shader::emit::dxc_finalize_stats();
    assert_eq!(dxc_fallback, 0, "[{profile}] unexpected dxc_fallback={dxc_fallback}");
}

#[test]
fn big2_light_atlas_all_four_profiles() {
    if let Ok(profile) = std::env::var("W3_2561_PROFILE") {
        run_profile_worker(&profile);
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for &profile in PROFILES {
        let mut cmd = Command::new(&exe);
        cmd.arg("--exact")
            .arg("big2_light_atlas_all_four_profiles")
            .arg("--nocapture")
            .env("W3_2561_PROFILE", profile);
        if profile == "intel_w32" {
            cmd.env("LARP_INTEL_WAVE_NONE", "1");
        } else {
            cmd.env("LARP_INTEL_WAVE_NONE", "0");
        }
        let out = cmd.output().expect("spawn profile child");
        print!("{}", String::from_utf8_lossy(&out.stdout));
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
        assert!(
            out.status.success(),
            "profile {profile} child failed with {:?}",
            out.status
        );
    }
}
