//! Offline audit & `shader_ab ~b` DXIL prep harness for all 41 top-level files
//! (`26` `.hlsl` + `15` `.hlsli`) in `shaders/replace/` (`NS3-5.1` Wave 2 Lane 4).
//!
//! - Non-ignored tests verify manifest completeness, uniqueness, live `#include`
//!   dependency accounting across `shaders/replace/`, `shaders/replace/6_9/`,
//!   `shaders/replace/intel/`, and `shaders/native/`, and the `PSV0` parser.
//! - Ignored test `audit_and_dump_tophlsl_native_dxil` translates all 26 top-level
//!   `.hlsl` programs from `created-shaders.bin` across 4 isolated child-process
//!   vendor profiles (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32`), validates every
//!   emitted container with `dxil.dll`, disassembles both native and current
//!   `.hlsl`-compiled DXILs with `dxc.exe -dumpbin`, compares bindings/barriers/
//!   LDS/allocas/instructions/`isfinite`, and dumps `nv_w32` `val=OK` DXILs straight
//!   into `runs/replace-bisect/ns3-51-w2-dxil/<hash>.<stage>.dxil` for `shader_ab ~b`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug)]
struct HlslEntry {
    hash: &'static str,
    stage: &'static str,
    file: &'static str,
    group: &'static str,
}

const TOP_HLSL: &[HlslEntry] = &[
    // Big 4 (21,791 LOC)
    HlslEntry { hash: "2561af9577c47289", stage: "compute", file: "2561af9577c47289.compute.hlsl", group: "big4" },
    HlslEntry { hash: "c06aa62112ffba4c", stage: "compute", file: "c06aa62112ffba4c.compute.hlsl", group: "big4" },
    HlslEntry { hash: "2620618869072a85", stage: "compute", file: "2620618869072a85.compute.hlsl", group: "big4" },
    HlslEntry { hash: "191ecaed66eea3b1", stage: "compute", file: "191ecaed66eea3b1.compute.hlsl", group: "big4" },
    // Compute: raster classification, hair PBD, exposure, anim, cloud, ray bins, fog, water
    HlslEntry { hash: "b8f3f7979d6bbc50", stage: "compute", file: "b8f3f7979d6bbc50.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "4e0a71f8c27a9b74", stage: "compute", file: "4e0a71f8c27a9b74.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "5da83868971acee9", stage: "compute", file: "5da83868971acee9.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "fd46520032208bed", stage: "compute", file: "fd46520032208bed.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "0aa7934094794dbf", stage: "compute", file: "0aa7934094794dbf.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "0908c3a85098c08c", stage: "compute", file: "0908c3a85098c08c.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "eae3498e6553afa8", stage: "compute", file: "eae3498e6553afa8.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "2809db6c31de483d", stage: "compute", file: "2809db6c31de483d.compute.hlsl", group: "cat_bc_cs" },
    HlslEntry { hash: "6871d6e4b3ac9a10", stage: "compute", file: "6871d6e4b3ac9a10.compute.hlsl", group: "water_cs" },
    HlslEntry { hash: "6f225b641c5b0708", stage: "compute", file: "6f225b641c5b0708.compute.hlsl", group: "water_cs" },
    HlslEntry { hash: "577248728544d74b", stage: "compute", file: "577248728544d74b.compute.hlsl", group: "fog_cs" },
    HlslEntry { hash: "e9f044cc2135ac16", stage: "compute", file: "e9f044cc2135ac16.compute.hlsl", group: "fog_cs" },
    // Pixel: hair VBuffer + prop foliage GBuffer
    HlslEntry { hash: "2d0cace65bc05bb2", stage: "pixel", file: "2d0cace65bc05bb2.pixel.hlsl", group: "cat_bc_ps" },
    HlslEntry { hash: "6539386abadf88c7", stage: "pixel", file: "6539386abadf88c7.pixel.hlsl", group: "foliage_ps" },
    HlslEntry { hash: "64ea0f3428db6a24", stage: "pixel", file: "64ea0f3428db6a24.pixel.hlsl", group: "foliage_ps" },
    // Mesh: prop foliage rigid & skinned
    HlslEntry { hash: "89a622617919c92a", stage: "mesh", file: "89a622617919c92a.mesh.hlsl", group: "foliage_ms" },
    HlslEntry { hash: "adc5c689b0552cc2", stage: "mesh", file: "adc5c689b0552cc2.mesh.hlsl", group: "foliage_ms" },
    // Vertex: 5 TOPO(19) zero-GS rect-expansion vertex shaders
    HlslEntry { hash: "e732a8b4bea4c0dd", stage: "vertex", file: "e732a8b4bea4c0dd.vertex.hlsl", group: "topo19_vs" },
    HlslEntry { hash: "1d7b30217b395cd8", stage: "vertex", file: "1d7b30217b395cd8.vertex.hlsl", group: "topo19_vs" },
    HlslEntry { hash: "23f70fe3863757dc", stage: "vertex", file: "23f70fe3863757dc.vertex.hlsl", group: "topo19_vs" },
    HlslEntry { hash: "25ebc92075b62822", stage: "vertex", file: "25ebc92075b62822.vertex.hlsl", group: "topo19_vs" },
    HlslEntry { hash: "72c739b61097456d", stage: "vertex", file: "72c739b61097456d.vertex.hlsl", group: "topo19_vs" },
];

const TOP_HLSLI: &[&str] = &[
    "bc_table_abi.hlsli",
    "foliage_mesh_common.hlsli",
    "intel_table_atomics.hlsli",
    "noise_shuffle.hlsli",
    "p9_wave_binning.hlsli",
    "prop_foliage_gbuffer.hlsli",
    "quad_mask.hlsli",
    "ser_common.hlsli",
    "shadow_history.hlsli",
    "tile_wave.hlsli",
    "tiled_light_rect.hlsli",
    "trace_shadow_rays.hlsli",
    "view_heap_layout.hlsli",
    "volumetric_fog_upsample.hlsli",
    "water_transmission.hlsli",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn parse_includes(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.trim_start().strip_prefix("#include") else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix('"') else {
            continue;
        };
        if let Some((inc, _)) = rest.split_once('"') {
            out.push(inc.to_owned());
        }
    }
    out
}

fn collect_shader_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_shader_files(root, &p, out);
        } else if matches!(p.extension().and_then(|e| e.to_str()), Some("hlsl" | "hlsli")) {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
}

fn build_include_callers(shaders_root: &Path) -> BTreeMap<String, Vec<String>> {
    let mut files = Vec::new();
    collect_shader_files(shaders_root, shaders_root, &mut files);
    let mut callers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for &hdr in TOP_HLSLI {
        callers.insert(hdr.to_owned(), Vec::new());
    }
    for (rel, path) in files {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for inc in parse_includes(&text) {
            let base = inc.rsplit('/').next().unwrap_or(&inc);
            if let Some(list) = callers.get_mut(base) {
                list.push(rel.clone());
            }
        }
    }
    for list in callers.values_mut() {
        list.sort();
        list.dedup();
    }
    callers
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PsvBinding {
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    structure: bool,
}

impl PsvBinding {
    fn fmt_short(&self) -> String {
        let c = match self.kind {
            4 if self.structure => "RTAS",
            1 => "s",
            2 => "b",
            3 => "tT",
            4 => "tR",
            5 => "tS",
            6 => "uT",
            7 => "uR",
            8 => "uS",
            9 => "uC",
            _ => "?",
        };
        if self.lower == self.upper {
            format!("{c}{}@sp{}", self.lower, self.space)
        } else {
            format!("{c}{}..{}@sp{}", self.lower, self.upper, self.space)
        }
    }
}

fn psv0_parse(dxil: &[u8]) -> (Vec<PsvBinding>, (u32, u32)) {
    let Ok(c) = larp_shader::Container::parse(dxil) else {
        return (Vec::new(), (0, 0));
    };
    let Some(psv) = c.part(larp_shader::FourCC::PSV0) else {
        return (Vec::new(), (0, 0));
    };
    let d = psv.data;
    let word = |at: usize| -> Option<u32> {
        d.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(info_sz) = word(0).map(|v| v as usize) else {
        return (Vec::new(), (0, 0));
    };
    let wave = if info_sz >= 24 {
        (word(4 + 16).unwrap_or(0), word(4 + 20).unwrap_or(0))
    } else {
        (0, 0)
    };
    let Some(count) = word(info_sz + 4).map(|v| v as usize) else {
        return (Vec::new(), wave);
    };
    if count == 0 {
        return (Vec::new(), wave);
    }
    let Some(stride) = word(info_sz + 8).map(|v| v as usize) else {
        return (Vec::new(), wave);
    };
    if stride < 16 {
        return (Vec::new(), wave);
    }
    let table_at = info_sz + 12;
    let mut out = Vec::new();
    for i in 0..count {
        let at = table_at + i * stride;
        if at + stride > d.len() {
            break;
        }
        let kind = word(at).unwrap_or(0);
        let space = word(at + 4).unwrap_or(0);
        let lower = word(at + 8).unwrap_or(0);
        let upper = word(at + 12).unwrap_or(0);
        let structure = stride >= 24 && word(at + 16) == Some(16);
        out.push(PsvBinding { kind, space, lower, upper, structure });
    }
    out.sort();
    out.dedup();
    (out, wave)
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
    i64_ops: usize,
    md_ws: bool,
}

fn find_dxc_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC").filter(|s| !s.is_empty()).map(PathBuf::from) {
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

fn analyze_dxil_with_dxc(dxc: Option<&Path>, dxil: &[u8], tag: &str) -> IrStats {
    let Some(dxc_exe) = dxc else {
        return IrStats::default();
    };
    let tmp = std::env::temp_dir().join(format!("ns3-51-w2-dis-{}-{tag}.dxil", std::process::id()));
    if std::fs::write(&tmp, dxil).is_err() {
        return IrStats::default();
    }
    let output = std::process::Command::new(dxc_exe)
        .args(["-dumpbin"])
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    let Ok(out) = output else {
        return IrStats::default();
    };
    if !out.status.success() {
        return IrStats::default();
    }
    let ir = String::from_utf8_lossy(&out.stdout);
    let mut s = IrStats { disasm_ok: true, ..Default::default() };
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
        if t.contains("!{i32 11,") || t.contains("!{i32 23,") {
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
        if t.contains(" i64 ") || t.contains("i64,") {
            s.i64_ops += 1;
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
    s
}

#[test]
fn tophlsl_manifest_and_include_graph_are_complete() {
    assert_eq!(TOP_HLSL.len(), 26, "expected 26 top-level .hlsl manifest entries");
    assert_eq!(TOP_HLSLI.len(), 15, "expected 15 top-level .hlsli manifest entries");

    let mut seen_hashes = BTreeSet::new();
    let mut seen_files = BTreeSet::new();
    for e in TOP_HLSL {
        assert_eq!(e.hash.len(), 16, "{}", e.file);
        assert!(e.hash.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{}", e.file);
        assert!(matches!(e.stage, "compute" | "pixel" | "vertex" | "mesh"), "{}", e.file);
        assert_eq!(e.file, format!("{}.{}.hlsl", e.hash, e.stage));
        assert!(seen_hashes.insert(e.hash), "duplicate hash {}", e.hash);
        assert!(seen_files.insert(e.file), "duplicate file {}", e.file);
    }
    for &hdr in TOP_HLSLI {
        assert!(hdr.ends_with(".hlsli"), "{hdr}");
        assert!(seen_files.insert(hdr), "duplicate header {hdr}");
    }

    let shaders_root = repo_root().join("shaders");
    let replace_dir = shaders_root.join("replace");
    assert!(replace_dir.is_dir(), "missing {}", replace_dir.display());
    for entry in std::fs::read_dir(&replace_dir).expect("read shaders/replace").flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if matches!(ext, "hlsl" | "hlsli") {
            let name = p.file_name().unwrap().to_str().unwrap();
            assert!(
                seen_files.contains(name),
                "untracked top-level file in shaders/replace/: {name} (update ns3_51_tophlsl_audit.rs)"
            );
        }
    }

    let callers = build_include_callers(&shaders_root);
    assert_eq!(callers.len(), TOP_HLSLI.len());
    // Existing 0-caller orphaned headers on 13c91933 stay visible in the graph check.
    for orphan in [
        "trace_shadow_rays.hlsli",
        "shadow_history.hlsli",
        "noise_shuffle.hlsli",
        "intel_table_atomics.hlsli",
        "tile_wave.hlsli",
        "p9_wave_binning.hlsli",
    ] {
        assert!(
            callers[orphan].is_empty(),
            "{orphan} unexpectedly gained #include callers: {:?}",
            callers[orphan]
        );
    }
    assert!(
        callers["ser_common.hlsli"].iter().all(|c| c.starts_with("replace/6_9/")),
        "ser_common.hlsli should only be used by replace/6_9/: {:?}",
        callers["ser_common.hlsli"]
    );
}

#[test]
fn psv0_binding_parser_handles_synthetic_dxbc() {
    let info_sz = 24u32;
    let mut psv = Vec::new();
    psv.extend_from_slice(&info_sz.to_le_bytes());
    let mut info = [0u8; 24];
    info[16..20].copy_from_slice(&32u32.to_le_bytes()); // min_wave
    info[20..24].copy_from_slice(&64u32.to_le_bytes()); // max_wave
    psv.extend_from_slice(&info);
    psv.extend_from_slice(&2u32.to_le_bytes()); // count
    psv.extend_from_slice(&24u32.to_le_bytes()); // stride
    // Record 0: CBV b0 space0
    for w in [2u32, 0, 0, 0, 13, 0] {
        psv.extend_from_slice(&w.to_le_bytes());
    }
    // Record 1: RTAS t248 space1 (kind=4, structure=16)
    for w in [4u32, 1, 248, 248, 16, 0] {
        psv.extend_from_slice(&w.to_le_bytes());
    }

    let part_off = 0x24u32;
    let total = part_off + 8 + psv.len() as u32;
    let mut dxbc = Vec::with_capacity(total as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u16.to_le_bytes());
    dxbc.extend_from_slice(&0u16.to_le_bytes());
    dxbc.extend_from_slice(&total.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&part_off.to_le_bytes());
    dxbc.extend_from_slice(&larp_shader::FourCC::PSV0.0);
    dxbc.extend_from_slice(&(psv.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&psv);

    let (bs, wave) = psv0_parse(&dxbc);
    assert_eq!(wave, (32, 64));
    assert_eq!(bs.len(), 2);
    assert_eq!(bs[0].fmt_short(), "b0@sp0");
    assert_eq!(bs[1].fmt_short(), "RTAS248@sp1");
}

fn find_created_shaders_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_CREATED_SHADERS").filter(|s| !s.is_empty()).map(PathBuf::from) {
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
    let fallback = PathBuf::from(r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\cache\pipelines\created-shaders.bin");
    if fallback.is_file() {
        return fallback;
    }
    panic!("created-shaders.bin not found (set LARP_CREATED_SHADERS)");
}

fn load_retail_containers() -> BTreeMap<String, Vec<u8>> {
    let cache_dir = std::env::temp_dir().join("ns3-51-w2-bins");
    let _ = std::fs::create_dir_all(&cache_dir);
    let mut found = BTreeMap::new();
    let mut missing = BTreeSet::new();
    for e in TOP_HLSL {
        let p = cache_dir.join(format!("{}.retail.bin", e.hash));
        if p.is_file() {
            if let Ok(bytes) = std::fs::read(&p) {
                found.insert(e.hash.to_owned(), bytes);
                continue;
            }
        }
        missing.insert(e.hash);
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
    found
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn run_single_profile(profile: &str) {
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
        other => panic!("unknown LARP_AUDIT_PROFILE={other}"),
    }
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);

    let out_dir = std::env::var_os("LARP_AUDIT_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\projects\GTAVI CL\runs\replace-bisect\ns3-51-w2-dxil"));
    if profile == "nv_w32" {
        std::fs::create_dir_all(&out_dir).expect("create ns3-51-w2-dxil");
    }
    let hlsl_dxil_dir = std::env::var_os("LARP_HLSL_DXIL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\projects\GTAVI CL\ButterCream\target\shader-replace"));
    let jsonl_path = std::env::var_os("LARP_AUDIT_OUT_JSONL")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("ns3-51-w2-audit-{profile}.jsonl")));

    let bins = load_retail_containers();
    let dxc = find_dxc_exe();
    let mut validator = Validator::load(Validator::default_path().as_deref());
    let mut lines = Vec::new();

    println!(
        "\n=== PROFILE {profile} (found {}/{} retail containers, dxc={:?}) ===",
        bins.len(),
        TOP_HLSL.len(),
        dxc
    );

    for e in TOP_HLSL {
        let hlsl_path = hlsl_dxil_dir.join(format!("{}.{}.dxil", e.hash, e.stage));
        let hlsl_bytes = std::fs::read(&hlsl_path).ok();
        let (hlsl_bs, hlsl_wave, hlsl_ir, hlsl_sz) = if let Some(ref hb) = hlsl_bytes {
            let (bs, wv) = psv0_parse(hb);
            let ir = if profile == "nv_w32" {
                analyze_dxil_with_dxc(dxc.as_deref(), hb, &format!("{}-hlsl-{}", profile, e.hash))
            } else {
                IrStats::default()
            };
            (bs, wv, ir, hb.len())
        } else {
            (Vec::new(), (0, 0), IrStats::default(), 0)
        };

        let Some(raw) = bins.get(e.hash) else {
            println!("  {} ({}): MISSING from created-shaders.bin", e.hash, e.stage);
            lines.push(format!(
                "{{\"profile\":\"{profile}\",\"hash\":\"{}\",\"stage\":\"{}\",\"group\":\"{}\",\"status\":\"MISSING\"}}",
                e.hash, e.stage, e.group
            ));
            continue;
        };

        let res = larp_shader::emit::translate(raw);
        match res {
            Ok(mut hs) => {
                let digest = larp_shader::emit::container_digest(&hs.dxil);
                let digest_ok = hs.dxil.len() >= 20 && hs.dxil[4..20] == digest;
                let val = match validator.as_mut() {
                    Ok(v) => match v.validate(&mut hs.dxil) {
                        Ok(()) => "OK".to_owned(),
                        Err(err) => format!("FAIL: {err}"),
                    },
                    Err(err) => format!("NO_DXIL_DLL: {err}"),
                };
                let (nat_bs, nat_wave) = psv0_parse(&hs.dxil);
                let ir = analyze_dxil_with_dxc(dxc.as_deref(), &hs.dxil, &format!("{}-nat-{}", profile, e.hash));

                let nat_set: BTreeSet<String> = nat_bs.iter().map(PsvBinding::fmt_short).collect();
                let hlsl_set: BTreeSet<String> = hlsl_bs.iter().map(PsvBinding::fmt_short).collect();
                let only_hlsl: Vec<String> = hlsl_set.difference(&nat_set).cloned().collect();
                let only_nat: Vec<String> = nat_set.difference(&hlsl_set).cloned().collect();
                let ud_max = hs.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
                let dumped = if profile == "nv_w32" && val == "OK" {
                    let dst = out_dir.join(format!("{}.{}.dxil", e.hash, e.stage));
                    std::fs::write(&dst, &hs.dxil).expect("write native dxil");
                    true
                } else {
                    false
                };

                println!(
                    "  {} {:7} [{}] val={} dig={} dxil={}B (hlsl={}B) insts={} (hlsl={}) bars={} (hlsl={}) lds={}B (hlsl={}B) allocas={} (hlsl={}) isf={} wave_psv={:?} md_ws={} lds_mt={:?} only_hlsl={:?} dumped={}",
                    e.hash,
                    e.stage,
                    e.group,
                    val,
                    digest_ok,
                    hs.dxil.len(),
                    hlsl_sz,
                    ir.ir_insts,
                    hlsl_ir.ir_insts,
                    ir.bars,
                    hlsl_ir.bars,
                    ir.lds_bytes,
                    hlsl_ir.lds_bytes,
                    ir.allocas,
                    hlsl_ir.allocas,
                    ir.isfinite,
                    nat_wave,
                    ir.md_ws,
                    hs.lds_meetings,
                    only_hlsl,
                    dumped,
                );

                lines.push(format!(
                    "{{\"profile\":\"{profile}\",\"hash\":\"{}\",\"stage\":\"{}\",\"group\":\"{}\",\"status\":\"OK\",\"val\":\"{}\",\"digest_ok\":{},\"dumped\":{},\"raw_b\":{},\"nat_dxil_b\":{},\"hlsl_dxil_b\":{},\"nat_insts\":{},\"hlsl_insts\":{},\"nat_bars\":{},\"hlsl_bars\":{},\"nat_lds_b\":{},\"hlsl_lds_b\":{},\"nat_allocas\":{},\"hlsl_allocas\":{},\"nat_isfinite\":{},\"hlsl_isfinite\":{},\"nat_wave_ops\":{},\"hlsl_wave_ops\":{},\"nat_wfirst\":{},\"nat_tloads\":{},\"hlsl_tloads\":{},\"nat_samps\":{},\"hlsl_samps\":{},\"nat_atomics\":{},\"hlsl_atomics\":{},\"nat_i64\":{},\"hlsl_i64\":{},\"nat_md_ws\":{},\"nat_wave_psv\":[{},{}],\"hlsl_wave_psv\":[{},{}],\"lds_meetings\":[{},{}],\"ud_len\":{},\"ud_max\":{},\"root_cbvs\":{:?},\"root_srvs\":{:?},\"root_uavs\":{:?},\"samplers\":{},\"gsamp_mask\":{},\"packed_t252\":{},\"only_hlsl\":\"{}\",\"only_nat\":\"{}\"}}",
                    e.hash,
                    e.stage,
                    e.group,
                    json_esc(&val),
                    digest_ok,
                    dumped,
                    raw.len(),
                    hs.dxil.len(),
                    hlsl_sz,
                    ir.ir_insts,
                    hlsl_ir.ir_insts,
                    ir.bars,
                    hlsl_ir.bars,
                    ir.lds_bytes,
                    hlsl_ir.lds_bytes,
                    ir.allocas,
                    hlsl_ir.allocas,
                    ir.isfinite,
                    hlsl_ir.isfinite,
                    ir.wave_ops,
                    hlsl_ir.wave_ops,
                    ir.wfirst,
                    ir.tloads,
                    hlsl_ir.tloads,
                    ir.samps,
                    hlsl_ir.samps,
                    ir.atomics,
                    hlsl_ir.atomics,
                    ir.i64_ops,
                    hlsl_ir.i64_ops,
                    ir.md_ws,
                    nat_wave.0,
                    nat_wave.1,
                    hlsl_wave.0,
                    hlsl_wave.1,
                    hs.lds_meetings[0],
                    hs.lds_meetings[1],
                    hs.user_data.len(),
                    ud_max,
                    hs.root_cbvs,
                    hs.root_srvs,
                    hs.root_uavs,
                    hs.samplers.len(),
                    hs.global_samplers_mask,
                    hs.packed_t252,
                    json_esc(&only_hlsl.join(",")),
                    json_esc(&only_nat.join(",")),
                ));
            }
            Err(err) => {
                println!(
                    "  {} {:7} [{}] TRANSLATE_ERR: {err} (hlsl={}B)",
                    e.hash, e.stage, e.group, hlsl_sz
                );
                lines.push(format!(
                    "{{\"profile\":\"{profile}\",\"hash\":\"{}\",\"stage\":\"{}\",\"group\":\"{}\",\"status\":\"ERR\",\"err\":\"{}\",\"raw_b\":{},\"hlsl_dxil_b\":{}}}",
                    e.hash,
                    e.stage,
                    e.group,
                    json_esc(&err.to_string()),
                    raw.len(),
                    hlsl_sz,
                ));
            }
        }
    }

    std::fs::write(&jsonl_path, lines.join("\n") + "\n").expect("write audit jsonl");
    println!("Wrote {}", jsonl_path.display());
}

#[test]
#[ignore = "real-corpus 26-shader x 4-vendor audit + nv_w32 DXIL dump for shader_ab ~b"]
fn audit_and_dump_tophlsl_native_dxil() {
    if let Ok(profile) = std::env::var("LARP_AUDIT_PROFILE") {
        run_single_profile(&profile);
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for (profile, iwn) in [
        ("nv_w32", "0"),
        ("amd_w32", "0"),
        ("amd_w64", "0"),
        ("intel_w32", "1"),
    ] {
        let status = std::process::Command::new(&exe)
            .args([
                "--exact",
                "audit_and_dump_tophlsl_native_dxil",
                "--ignored",
                "--nocapture",
            ])
            .env("LARP_AUDIT_PROFILE", profile)
            .env("LARP_INTEL_WAVE_NONE", iwn)
            .env("LARP_WAVEC_BARRIERS", "1")
            .status()
            .expect("spawn child profile");
        assert!(status.success(), "child audit profile {profile} failed: {status}");
    }
}
