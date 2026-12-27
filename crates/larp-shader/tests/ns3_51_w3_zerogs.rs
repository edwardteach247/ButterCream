//! End-to-end validation for `NS3-5.1` Wave 3: pure-Rust `TOPO(19)` zero-GS
//! vertex shader emission (`crates/larp-shader/src/emit/rect_vs.rs`) replacing
//! all 5 remaining `.vertex.hlsl` files (`0 dxc.exe` build dependency).
//!
//! Validates all 5 real console containers from `created-shaders.bin` across
//! `nv_w32`, `amd_w32`, `amd_w64`, and `intel_w32` (plus both 1M and 2M heap
//! layouts): `translate_with_stores() == Ok`, `dxil.dll` validation == Ok,
//! `dxc_fallback == 0`, `0` allocas, `0` `isfinite`, exact `ISG1`/`OSG1`/`PSV0`
//! parity vs the `.hlsl`-compiled reference `.dxil`, and zero UAV stores.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::emit::{
    HostShader, SLOT_TABLES, UserData, dxc_finalize_stats, dxc_opt_stats, rect_vs, set_host_amd,
    set_host_max_wave, set_host_native_16bit, set_host_nvidia, set_host_rdna2, set_host_vendor,
    set_view_heap_limit, set_view_title_limit, translate_with_stores, user_data_dense,
    validator::Validator,
};
use larp_shader::{Container, FourCC, HwStage, RootType};

const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const SHADERS_IDX_MAGIC: &[u8; 8] = b"BCSHIDX1";

const TARGET_HASHES: &[u64] = &[
    0x1d7b_3021_7b39_5cd8,
    0x23f7_0fe3_8637_57dc,
    0x25eb_c920_75b6_2822,
    0x72c7_39b6_1097_456d,
    0xe732_a8b4_bea4_c0dd,
];

#[derive(Clone, Copy)]
struct HostProfile {
    name: &'static str,
    vendor: u32,
    nvidia: bool,
    amd: bool,
    max_wave: u32,
    native_16bit: bool,
}

const PROFILES: &[HostProfile] = &[
    HostProfile {
        name: "nv_w32",
        vendor: 0x10DE,
        nvidia: true,
        amd: false,
        max_wave: 32,
        native_16bit: true,
    },
    HostProfile {
        name: "amd_w32",
        vendor: 0x1002,
        nvidia: false,
        amd: true,
        max_wave: 32,
        native_16bit: true,
    },
    HostProfile {
        name: "amd_w64",
        vendor: 0x1002,
        nvidia: false,
        amd: true,
        max_wave: 64,
        native_16bit: true,
    },
    HostProfile {
        name: "intel_w32",
        vendor: 0x8086,
        nvidia: false,
        amd: false,
        max_wave: 32,
        native_16bit: true,
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct SigRow {
    name: String,
    index: u32,
    sys_val: u32,
    comp: u32,
    reg: u32,
    mask: u8,
    rw_mask: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PsvBinding {
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    dxil_kind: u32,
}

fn parse_sig_part(part: &[u8]) -> Vec<SigRow> {
    let u32_at = |at: usize| u32::from_le_bytes(part[at..at + 4].try_into().unwrap());
    let count = u32_at(0) as usize;
    let base = u32_at(4) as usize;
    let mut rows = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(at + 4) as usize;
        let name_end = part[name_at..].iter().position(|&b| b == 0).unwrap();
        let name = String::from_utf8_lossy(&part[name_at..name_at + name_end]).into_owned();
        rows.push(SigRow {
            name,
            index: u32_at(at + 8),
            sys_val: u32_at(at + 12),
            comp: u32_at(at + 16),
            reg: u32_at(at + 20),
            mask: part[at + 24],
            rw_mask: part[at + 25],
        });
    }
    rows
}

fn parse_psv_bindings(psv: &[u8]) -> Vec<PsvBinding> {
    let u32_at = |at: usize| u32::from_le_bytes(psv[at..at + 4].try_into().unwrap());
    let info_sz = u32_at(0) as usize;
    let res_cnt = u32_at(4 + info_sz) as usize;
    if res_cnt == 0 {
        return Vec::new();
    }
    let res_sz = u32_at(8 + info_sz) as usize;
    let start = 12 + info_sz;
    (0..res_cnt)
        .map(|i| {
            let at = start + i * res_sz;
            PsvBinding {
                kind: u32_at(at),
                space: u32_at(at + 4),
                lower: u32_at(at + 8),
                upper: u32_at(at + 12),
                dxil_kind: if res_sz >= 24 { u32_at(at + 16) } else { 0 },
            }
        })
        .collect()
}

fn pipelines_cache_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("larp").join("cache").join("pipelines");
        if p.join("created-shaders.bin").is_file() {
            return p;
        }
    }
    PathBuf::from(r"C:\Users\Edward\AppData\Local\larp\cache\pipelines")
}

fn load_target_containers(dir: &Path) -> HashMap<u64, Vec<u8>> {
    let bin_path = dir.join("created-shaders.bin");
    let bin_bytes = std::fs::read(&bin_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", bin_path.display()));
    assert!(bin_bytes.starts_with(SHADERS_TAG), "invalid created-shaders.bin magic");

    let mut found = HashMap::new();
    let idx_path = dir.join("created-shaders.idx");
    if let Ok(idx_bytes) = std::fs::read(&idx_path)
        && idx_bytes.starts_with(SHADERS_IDX_MAGIC)
        && idx_bytes.len() >= 88 + 16
    {
        let mut off = 88usize;
        let end = idx_bytes.len() - 16;
        while off + 56 <= end {
            let sh = u64::from_le_bytes(idx_bytes[off..off + 8].try_into().unwrap());
            if TARGET_HASHES.contains(&sh) {
                let foff = u64::from_le_bytes(idx_bytes[off + 40..off + 48].try_into().unwrap()) as usize;
                let flen = u32::from_le_bytes(idx_bytes[off + 48..off + 52].try_into().unwrap()) as usize;
                let slice = &bin_bytes[foff..foff + flen];
                let check = blake3::hash(slice);
                let actual = u64::from_be_bytes(check.as_bytes()[..8].try_into().unwrap());
                assert_eq!(actual, sh, "idx hash mismatch for {sh:016x}");
                found.insert(sh, slice.to_vec());
            }
            off += 56;
        }
    }
    if found.len() < TARGET_HASHES.len() {
        let mut pos = SHADERS_TAG.len();
        while pos + 4 <= bin_bytes.len() && found.len() < TARGET_HASHES.len() {
            let len = u32::from_le_bytes(bin_bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > bin_bytes.len() {
                break;
            }
            let slice = &bin_bytes[pos..pos + len];
            let h = blake3::hash(slice);
            let sh = u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap());
            if TARGET_HASHES.contains(&sh) {
                found.entry(sh).or_insert_with(|| slice.to_vec());
            }
            pos += len;
        }
    }
    found
}

fn find_dxc_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let mut found = Vec::new();
    for root in [
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ] {
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let exe = entry.path().join("x64").join("dxc.exe");
                if exe.is_file() {
                    found.push(exe);
                }
            }
        }
    }
    found.sort();
    found.pop()
}

fn dumpbin_dxil(dxc: &Path, tag: &str, bytes: &[u8]) -> String {
    let tmp = std::env::temp_dir().join(format!("bc-zerogs-{tag}-{}.dxil", std::process::id()));
    std::fs::write(&tmp, bytes).expect("write temp dxil");
    let out = Command::new(dxc).arg("-dumpbin").arg(&tmp).output().expect("run dxc -dumpbin");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "dxc -dumpbin failed for {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn count_llvm_ir_insts(disasm: &str) -> (usize, usize, usize) {
    let mut in_fn = false;
    let mut insts = 0usize;
    let mut allocas = 0usize;
    let mut isfinites = 0usize;
    for line in disasm.lines() {
        let t = line.trim();
        if t.starts_with("define void @main()") {
            in_fn = true;
            continue;
        }
        if in_fn {
            if t == "}" {
                break;
            }
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            insts += 1;
            if t.contains(" alloca ") {
                allocas += 1;
            }
            if t.contains("isSpecialFloat") || t.contains("isfinite") {
                isfinites += 1;
            }
        }
    }
    (insts, allocas, isfinites)
}

fn reference_hlsl_dxil(hash: u64) -> Option<Vec<u8>> {
    let name = format!("{hash:016x}.vertex.dxil");
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/shader-replace")
            .join(&name),
        PathBuf::from(r"C:\projects\GTAVI CL\ButterCream\target\shader-replace").join(&name),
    ];
    candidates.into_iter().find_map(|p| std::fs::read(p).ok())
}

fn assert_host_interface(hash: u64, host: &HostShader) {
    let dense = user_data_dense();
    assert_eq!(host.stage, HwStage::Vs);
    assert_eq!(host.user_data_reg, 0);
    assert_eq!(host.user_data_dwords(), if dense { 4 } else { 12 });
    assert_eq!(host.root_srvs, vec![SLOT_TABLES]);
    assert!(host.root_cbvs.is_empty());
    assert!(host.root_uavs.is_empty());
    assert!(host.samplers.is_empty());
    assert!(host.static_samplers.is_empty());
    assert_eq!(host.global_samplers_mask, 0);
    assert!(host.direct_constants.is_empty());

    if hash == 0xe732_a8b4_bea4_c0dd {
        assert_eq!(
            host.user_data,
            vec![UserData {
                index: if dense { 0 } else { 9 },
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }]
        );
        assert_eq!(host.slot_views, vec![(1, 1)]);
        assert_eq!(host.constant_reads, vec![(1, 56, 24, 0)]);
    } else {
        let base = if dense { 0 } else { 8 };
        assert_eq!(
            host.user_data,
            vec![
                UserData { index: base, slot: 0, root: RootType::Table, dword: 0 },
                UserData { index: base + 1, slot: 1, root: RootType::Table, dword: 0 },
                UserData { index: base + 2, slot: 2, root: RootType::Constants, dword: 0 },
                UserData { index: base + 3, slot: 2, root: RootType::Constants, dword: 1 },
            ]
        );
        assert_eq!(host.slot_views, vec![(1, 6), (1, 7), (1, 8)]);
        assert_eq!(host.constant_reads, vec![(0, 1424, 64, 0)]);
    }
}

fn assert_signatures_and_bindings(hash: u64, dxil: &[u8], ref_dxil: Option<&[u8]>) {
    let c = Container::parse(dxil).expect("parse emitted DXIL");
    let isg = parse_sig_part(c.part(FourCC::ISG1).expect("ISG1").data);
    let osg = parse_sig_part(c.part(FourCC::OSG1).expect("OSG1").data);
    let psv = parse_psv_bindings(c.part(FourCC::PSV0).expect("PSV0").data);

    // Zero vertex-buffer inputs (all inputs must be system values, sys_val != 0).
    assert!(
        isg.iter().all(|r| r.sys_val != 0),
        "{hash:016x}: unexpected non-SV input in ISG1: {isg:?}"
    );
    // Must export SV_Position (sys_val == 1, xyzw).
    assert!(
        osg.iter().any(|r| r.sys_val == 1 && r.mask == 0xf && r.rw_mask == 0),
        "{hash:016x}: missing full SV_Position in OSG1: {osg:?}"
    );

    if hash == 0xe732_a8b4_bea4_c0dd {
        assert_eq!(
            isg,
            vec![
                SigRow {
                    name: "SV_VertexID".into(),
                    index: 0,
                    sys_val: 6,
                    comp: 1,
                    reg: 0,
                    mask: 0x1,
                    rw_mask: 0x1,
                },
                SigRow {
                    name: "SV_InstanceID".into(),
                    index: 0,
                    sys_val: 8,
                    comp: 1,
                    reg: 1,
                    mask: 0x1,
                    rw_mask: 0x1,
                },
            ]
        );
        assert_eq!(
            osg,
            vec![
                SigRow {
                    name: "SV_Position".into(),
                    index: 0,
                    sys_val: 1,
                    comp: 3,
                    reg: 0,
                    mask: 0xf,
                    rw_mask: 0x0,
                },
                SigRow {
                    name: "TEXCOORD".into(),
                    index: 0,
                    sys_val: 0,
                    comp: 3,
                    reg: 1,
                    mask: 0x3,
                    rw_mask: 0xc,
                },
            ]
        );
    } else {
        assert_eq!(
            isg,
            vec![SigRow {
                name: "SV_VertexID".into(),
                index: 0,
                sys_val: 6,
                comp: 1,
                reg: 0,
                mask: 0x1,
                rw_mask: 0x1,
            }]
        );
        assert_eq!(
            osg,
            vec![SigRow {
                name: "SV_Position".into(),
                index: 0,
                sys_val: 1,
                comp: 3,
                reg: 0,
                mask: 0xf,
                rw_mask: 0x0,
            }]
        );
    }

    assert_eq!(
        psv,
        vec![
            PsvBinding { kind: 2, space: 0, lower: 0, upper: 0, dxil_kind: 13 },
            PsvBinding { kind: 4, space: 1, lower: 252, upper: 252, dxil_kind: 11 },
        ]
    );

    if let Some(ref_bytes) = ref_dxil {
        let rc = Container::parse(ref_bytes).expect("parse ref HLSL DXIL");
        let ref_isg = parse_sig_part(rc.part(FourCC::ISG1).expect("ref ISG1").data);
        let ref_osg = parse_sig_part(rc.part(FourCC::OSG1).expect("ref OSG1").data);
        let ref_psv = parse_psv_bindings(rc.part(FourCC::PSV0).expect("ref PSV0").data);
        assert_eq!(isg, ref_isg, "{hash:016x}: ISG1 mismatch vs HLSL reference");
        assert_eq!(osg, ref_osg, "{hash:016x}: OSG1 mismatch vs HLSL reference");
        assert_eq!(psv, ref_psv, "{hash:016x}: PSV0 bindings mismatch vs HLSL reference");
    }
}

#[test]
fn ns3_51_w3_all_five_zero_gs_rect_vs_validate_across_all_profiles() {
    let cache_dir = pipelines_cache_dir();
    let containers = load_target_containers(&cache_dir);
    assert_eq!(
        containers.len(),
        TARGET_HASHES.len(),
        "expected all 5 ZERO_GS_RECT_VS hashes in {}",
        cache_dir.display()
    );

    let val_path = Validator::default_path().expect("dxil.dll must be available on Windows SDK");
    let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");
    let dxc = find_dxc_exe();

    // Standard portable 1M heap layout matching view_heap_layout.hlsli (NULL=999999, TITLE=770622).
    const HEAP_1M_NULL: u32 = 1_000_000 - 1;
    const HEAP_1M_TITLE: u32 = HEAP_1M_NULL - 1 - (1 << 15) - (3 << 16);
    const HEAP_2M_NULL: u32 = 2_097_152 - 1;
    const HEAP_2M_TITLE: u32 = HEAP_2M_NULL - 1 - (1 << 15) - (3 << 16);

    let (tl_before, dof_before) = rect_vs::stage0_stats();
    let (rf_before, fin_fb_before, _) = dxc_finalize_stats();
    let (opt_ok_before, opt_fb_before) = dxc_opt_stats();

    for &(heap_label, null_slot, title_limit) in &[
        ("1M", HEAP_1M_NULL, HEAP_1M_TITLE),
        ("2M", HEAP_2M_NULL, HEAP_2M_TITLE),
    ] {
        set_view_heap_limit(null_slot);
        set_view_title_limit(title_limit);

        for profile in PROFILES {
            set_host_vendor(profile.vendor);
            set_host_nvidia(profile.nvidia);
            set_host_amd(profile.amd);
            set_host_rdna2(false);
            set_host_max_wave(profile.max_wave);
            set_host_native_16bit(profile.native_16bit);

            for &hash in TARGET_HASHES {
                let raw = &containers[&hash];
                let (mut host, stores) = translate_with_stores(raw)
                    .unwrap_or_else(|e| panic!("{hash:016x} ({}/{}): translate failed: {e}", profile.name, heap_label));

                assert!(stores.is_read_only(), "{hash:016x}: VS must be read-only (0 UAV stores)");
                assert_host_interface(hash, &host);

                validator.validate(&mut host.dxil).unwrap_or_else(|e| {
                    panic!("{hash:016x} ({}/{}): dxil.dll validation failed: {e}", profile.name, heap_label)
                });

                let ref_dxil = (heap_label == "1M").then(|| reference_hlsl_dxil(hash)).flatten();
                assert_signatures_and_bindings(hash, &host.dxil, ref_dxil.as_deref());

                if profile.name == "nv_w32" && heap_label == "1M" {
                    if let Some(ref dxc_exe) = dxc {
                        let rust_dis = dumpbin_dxil(dxc_exe, &format!("rust-{hash:016x}"), &host.dxil);
                        let (r_insts, r_allocas, r_isfinite) = count_llvm_ir_insts(&rust_dis);
                        assert_eq!(r_allocas, 0, "{hash:016x}: expected 0 allocas");
                        assert_eq!(r_isfinite, 0, "{hash:016x}: expected 0 isfinite/isSpecialFloat");
                        if let Some(ref ref_bytes) = ref_dxil {
                            let hlsl_dis = dumpbin_dxil(dxc_exe, &format!("hlsl-{hash:016x}"), ref_bytes);
                            let (h_insts, _, _) = count_llvm_ir_insts(&hlsl_dis);
                            eprintln!(
                                "PARITY {hash:016x}: rust={}B/{}insts vs hlsl={}B/{}insts (allocas=0 isfinite=0 val=OK)",
                                host.dxil.len(),
                                r_insts,
                                ref_bytes.len(),
                                h_insts,
                            );
                        } else {
                            eprintln!(
                                "VALID {hash:016x}: rust={}B/{}insts (allocas=0 isfinite=0 val=OK)",
                                host.dxil.len(),
                                r_insts,
                            );
                        }
                    }
                }
            }
        }
    }

    let (tl_after, dof_after) = rect_vs::stage0_stats();
    let (rf_after, fin_fb_after, _) = dxc_finalize_stats();
    let (opt_ok_after, opt_fb_after) = dxc_opt_stats();
    let total_runs = (TARGET_HASHES.len() * PROFILES.len() * 2) as u64;
    assert_eq!(
        tl_after - tl_before,
        (4 * PROFILES.len() * 2) as u64,
        "expected all 4 tiled-light VSs across 4 profiles x 2 heap sizes"
    );
    assert_eq!(
        dof_after - dof_before,
        (PROFILES.len() * 2) as u64,
        "expected DoF VS across 4 profiles x 2 heap sizes"
    );
    assert_eq!(
        rf_after - rf_before,
        total_runs,
        "expected 100% pure-Rust DXIL finalization across all runs"
    );
    assert_eq!(
        fin_fb_after - fin_fb_before,
        0,
        "expected 0 dxc_finalize fallback"
    );
    assert_eq!(
        (opt_ok_after - opt_ok_before, opt_fb_after - opt_fb_before),
        (0, 0),
        "expected 0 IDxcOptimizer invocations / fallbacks"
    );
}
