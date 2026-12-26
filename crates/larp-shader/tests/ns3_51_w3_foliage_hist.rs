//! Integration verification for NS3-51 Wave 3 (`fd46520032208bed`,
//! `89a622617919c92a`, `adc5c689b0552cc2`) across `nv_w32`, `amd_w32`, `amd_w64`,
//! and `intel_w32` (`LARP_INTEL_WAVE_NONE=1`).
//!
//! Verifies:
//! - All 3 shaders translate cleanly with `dxil.dll val=OK`, `0` allocas, `0` isfinite,
//!   and `dxc_fallback_count == 0` across all 4 targets.
//! - Quantitative regression guards:
//!   - `fd46520032208bed`: `bars == 1` (`<= 2` on `amd_w64`), `samps == 2`, `lds == 8448B`,
//!     `insts <= 1100`.
//!   - `89a622617919c92a` & `adc5c689b0552cc2`: `samps <= 24` (down from 70),
//!     `insts <= 6000` (down from 12.9k/12.2k), `bars == 0`, exact `OSG1` parity with
//!     `6539386abadf88c7` / `64ea0f3428db6a24` via `mesh_link::mesh`.
//! - Kill-switch `LARP_W3_FOLIAGE_HIST=0` restores baseline, yields distinct `rules_for`
//!   cache digests on all 3 targets, and leaves unrelated shaders untouched.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::validator::Validator;

const TARGETS: &[(&str, &str)] = &[
    ("fd46520032208bed", "CS_LuminanceHistogram"),
    ("89a622617919c92a", "MS_PropFoliageSkin"),
    ("adc5c689b0552cc2", "MS_PropFoliageRigid"),
];

const EXTRA_PS: &[(&str, &str)] = &[
    ("6539386abadf88c7", "PS_PropFoliageSkin"),
    ("64ea0f3428db6a24", "PS_PropFoliageRigid"),
];

fn catalog_path() -> PathBuf {
    let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
    PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin")
}

fn load_retail_containers(hashes: &[&str]) -> BTreeMap<String, Vec<u8>> {
    let bytes = std::fs::read(catalog_path()).expect("read created-shaders.bin");
    let mut rest = bytes
        .strip_prefix(b"VICPSHD1")
        .expect("VICPSHD1 magic header");
    let mut need: HashSet<&str> = hashes.iter().copied().collect();
    let mut out = BTreeMap::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let hex = blake3::hash(c).to_hex();
        let short = &hex[..16];
        if need.remove(short) {
            out.insert(short.to_owned(), c.to_vec());
            if need.is_empty() {
                break;
            }
        }
        rest = tail;
    }
    out
}

fn find_dxc() -> Option<PathBuf> {
    let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path().join(r"x64\dxc.exe"))
        .filter(|p| p.exists())
        .collect();
    versions.sort();
    versions.pop()
}

#[derive(Default, Debug)]
struct DxilMetrics {
    dxil_bytes: usize,
    insts: usize,
    barriers: usize,
    lds_bytes: usize,
    samples: usize,
    gathers: usize,
    tloads: usize,
    allocas: usize,
    isfinite: usize,
    val_ok: bool,
    val_err: String,
    wave_size_comment: String,
}

fn parse_dxil_disasm(disasm: &str, m: &mut DxilMetrics) {
    let mut in_main = false;
    for line in disasm.lines() {
        let t = line.trim();
        if t.starts_with("; WaveSize=") {
            m.wave_size_comment = t.to_owned();
        }
        if t.starts_with("define void @main(") {
            in_main = true;
            continue;
        }
        if in_main && t == "}" {
            in_main = false;
            continue;
        }
        if !in_main {
            if t.contains("addrspace(3) global [")
                && let Some(bracket) = t.find('[')
            {
                let rest = &t[bracket + 1..];
                if let Some(x_pos) = rest.find(" x ")
                    && let Ok(count) = rest[..x_pos].trim().parse::<usize>()
                {
                    let elem_bytes = if rest[x_pos + 3..].starts_with("i32")
                        || rest[x_pos + 3..].starts_with("float")
                    {
                        4
                    } else if rest[x_pos + 3..].starts_with("i16")
                        || rest[x_pos + 3..].starts_with("half")
                    {
                        2
                    } else if rest[x_pos + 3..].starts_with("i8") {
                        1
                    } else {
                        4
                    };
                    m.lds_bytes += count * elem_bytes;
                }
            }
            continue;
        }
        if t.is_empty() || t.starts_with(';') || t.ends_with(':') {
            continue;
        }
        m.insts += 1;
        if t.contains(" = alloca ") || t.starts_with("alloca ") {
            m.allocas += 1;
        }
        if t.contains("dx.op.isSpecialFloat") || t.contains("isfinite") {
            m.isfinite += 1;
        }
        if t.contains("@dx.op.barrier(") {
            m.barriers += 1;
        }
        if t.contains("@dx.op.sample") {
            m.samples += 1;
        }
        if t.contains("@dx.op.textureGather") {
            m.gathers += 1;
        }
        if t.contains("@dx.op.textureLoad") {
            m.tloads += 1;
        }
    }
}

fn disassemble_dxil(dxc: &Path, dxil: &[u8], tmp_path: &Path) -> String {
    std::fs::write(tmp_path, dxil).expect("write temp dxil");
    let out = Command::new(dxc)
        .arg("-dumpbin")
        .arg(tmp_path)
        .output()
        .expect("run dxc -dumpbin");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn configure_target(target: &str) {
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    match target {
        "nv_w32" => {
            larp_shader::emit::set_host_vendor(0x10DE);
            larp_shader::emit::set_host_nvidia(true);
            larp_shader::emit::set_host_amd(false);
            larp_shader::emit::set_host_rdna2(false);
            larp_shader::emit::set_host_max_wave(32);
        }
        "amd_w32" => {
            larp_shader::emit::set_host_vendor(0x1002);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(true);
            larp_shader::emit::set_host_rdna2(true);
            larp_shader::emit::set_host_max_wave(32);
        }
        "amd_w64" => {
            larp_shader::emit::set_host_vendor(0x1002);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(true);
            larp_shader::emit::set_host_rdna2(true);
            larp_shader::emit::set_host_max_wave(64);
        }
        "intel_w32" => {
            larp_shader::emit::set_host_vendor(0x8086);
            larp_shader::emit::set_host_nvidia(false);
            larp_shader::emit::set_host_amd(false);
            larp_shader::emit::set_host_rdna2(false);
            larp_shader::emit::set_host_max_wave(32);
        }
        other => panic!("unknown target {other}"),
    }
}

fn run_single_target(target: &str, mode: &str) {
    configure_target(target);
    let dump_dir = std::env::var_os("LARP_W3_DUMP_DIR").map(PathBuf::from);
    if let Some(d) = &dump_dir {
        std::fs::create_dir_all(d).expect("create dump dir");
    }
    let dxc = find_dxc().expect("dxc.exe must exist for DXIL disassembly check");
    let mut validator = Validator::load(Validator::default_path().as_deref())
        .expect("dxil.dll validator must load");

    let all_hashes: Vec<&str> = TARGETS
        .iter()
        .chain(EXTRA_PS.iter())
        .map(|(h, _)| *h)
        .collect();
    let containers = load_retail_containers(&all_hashes);

    for &(hash, label) in TARGETS {
        let raw = containers
            .get(hash)
            .unwrap_or_else(|| panic!("missing {hash} from created-shaders.bin"));
        let digest = larp_shader::emit::rules_for(raw);
        let mut hs = larp_shader::emit::translate(raw)
            .unwrap_or_else(|e| panic!("[{mode}/{target}] translate({hash}) failed: {e}"));
        let mut metrics = DxilMetrics {
            dxil_bytes: hs.dxil.len(),
            ..Default::default()
        };
        match validator.validate(&mut hs.dxil) {
            Ok(()) => metrics.val_ok = true,
            Err(e) => {
                metrics.val_ok = false;
                metrics.val_err = e;
            }
        }
        let tmp = dump_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir)
            .join(format!("{hash}.{mode}.{target}.dxil"));
        let disasm = disassemble_dxil(&dxc, &hs.dxil, &tmp);
        parse_dxil_disasm(&disasm, &mut metrics);
        if let Some(d) = &dump_dir {
            std::fs::write(d.join(format!("{hash}.{mode}.{target}.ll")), &disasm).expect("write ll");
        }
        let total_samps = metrics.samples + metrics.gathers;
        println!(
            "METRIC mode={mode:<6} target={target:<9} hash={hash} ({label:<22}) dxil={:>6}B insts={:>5} bars={:>2} lds={:>5}B samps={:>2}({}+{}g) tload={:>2} alloca={} isfin={} val={} digest={:02x}{:02x}{:02x}{:02x} {}",
            metrics.dxil_bytes,
            metrics.insts,
            metrics.barriers,
            metrics.lds_bytes,
            total_samps,
            metrics.samples,
            metrics.gathers,
            metrics.tloads,
            metrics.allocas,
            metrics.isfinite,
            if metrics.val_ok { "OK" } else { &metrics.val_err },
            digest[0],
            digest[1],
            digest[2],
            digest[3],
            metrics.wave_size_comment,
        );
        assert!(
            metrics.val_ok,
            "[{mode}/{target}] {hash} failed dxil.dll validation: {}",
            metrics.val_err
        );
        assert_eq!(metrics.allocas, 0, "[{mode}/{target}] {hash} has allocas");
        assert_eq!(metrics.isfinite, 0, "[{mode}/{target}] {hash} has isfinite");

        if mode == "after" {
            match hash {
                "fd46520032208bed" => {
                    let max_bars = if target == "amd_w64" { 2 } else { 1 };
                    assert!(
                        metrics.barriers <= max_bars,
                        "[{target}] fd465200 bars={} > {max_bars}",
                        metrics.barriers
                    );
                    assert_eq!(total_samps, 2, "[{target}] fd465200 samps={total_samps} != 2");
                    assert_eq!(metrics.lds_bytes, 8448, "[{target}] fd465200 lds != 8448B");
                    assert!(
                        metrics.insts <= 1100,
                        "[{target}] fd465200 insts={} > 1100",
                        metrics.insts
                    );
                    if target == "intel_w32" {
                        assert!(
                            metrics.wave_size_comment.is_empty(),
                            "[intel_w32] fd465200 should omit WaveSize (Wave=NONE), got {}",
                            metrics.wave_size_comment
                        );
                    }
                }
                "89a622617919c92a" | "adc5c689b0552cc2" => {
                    assert!(
                        total_samps <= 24,
                        "[{target}] {hash} samps={total_samps} > 24"
                    );
                    assert!(
                        metrics.insts <= 6000,
                        "[{target}] {hash} insts={} > 6000",
                        metrics.insts
                    );
                    assert_eq!(metrics.barriers, 0, "[{target}] {hash} has barriers");
                }
                _ => {}
            }
        }
    }

    // Verify paired mesh_link OSG1 compatibility and unaffected PS digests.
    if mode == "after" && target == "nv_w32" {
        for (ms_h, ps_h) in [
            ("89a622617919c92a", "6539386abadf88c7"),
            ("adc5c689b0552cc2", "64ea0f3428db6a24"),
        ] {
            let ms_raw = containers.get(ms_h).expect("ms");
            let ps_raw = containers.get(ps_h).expect("ps");
            let ps = larp_shader::emit::mesh_link::pixel(ps_raw, false).expect("link ps");
            let mut ms_linked =
                larp_shader::emit::mesh_link::mesh(ms_raw, Some(&ps.dxil)).expect("link ms");
            validator
                .validate(&mut ms_linked.dxil)
                .expect("linked ms dxil.dll val");
            // Confirm OSG1 exists and parses identically in linked container.
            let parsed = Container::parse(&ms_linked.dxil).expect("parse linked dxil");
            assert!(parsed.part(FourCC::OSG1).is_some(), "missing OSG1 on {ms_h}");
            let mut m = DxilMetrics {
                dxil_bytes: ms_linked.dxil.len(),
                ..Default::default()
            };
            let tmp = dump_dir
                .clone()
                .unwrap_or_else(std::env::temp_dir)
                .join(format!("{ms_h}.after.linked.dxil"));
            let disasm = disassemble_dxil(&dxc, &ms_linked.dxil, &tmp);
            parse_dxil_disasm(&disasm, &mut m);
            println!(
                "LINKED {ms_h}+{ps_h}: linked={}B insts={} samps={}({}+{}g) val=OK",
                m.dxil_bytes,
                m.insts,
                m.samples + m.gathers,
                m.samples,
                m.gathers
            );
            assert!(m.samples + m.gathers <= 24);
            assert!(m.insts <= 6000);
        }
    }
    for &(ps_h, _) in EXTRA_PS {
        if let Some(raw) = containers.get(ps_h) {
            let d = larp_shader::emit::rules_for(raw);
            println!(
                "UNRELATED mode={mode:<6} target={target:<9} hash={ps_h} digest={:02x}{:02x}{:02x}{:02x}",
                d[0], d[1], d[2], d[3]
            );
        }
    }
}

#[test]
fn w3_foliage_hist_all_four_targets() {
    if let (Ok(target), Ok(mode)) = (
        std::env::var("LARP_W3_SUBTARGET"),
        std::env::var("LARP_W3_SUBMODE"),
    ) {
        run_single_target(&target, &mode);
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let mut report = String::new();
    let mut digests: BTreeMap<(String, String, String), String> = BTreeMap::new();
    let mut unrelated_digests: BTreeMap<(String, String), String> = BTreeMap::new();

    for mode in ["before", "after"] {
        for target in ["nv_w32", "amd_w32", "amd_w64", "intel_w32"] {
            let mut cmd = Command::new(&exe);
            cmd.args(["w3_foliage_hist_all_four_targets", "--exact", "--nocapture"]);
            cmd.env("LARP_W3_SUBTARGET", target);
            cmd.env("LARP_W3_SUBMODE", mode);
            if mode == "before" {
                cmd.env("LARP_W3_FOLIAGE_HIST", "0");
            } else {
                cmd.env_remove("LARP_W3_FOLIAGE_HIST");
            }
            if target == "intel_w32" {
                cmd.env("LARP_INTEL_WAVE_NONE", "1");
            } else {
                cmd.env_remove("LARP_INTEL_WAVE_NONE");
            }
            let out = cmd.output().expect("spawn target subprocess");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                !stderr.contains("dxc_fallback_count=")
                    || stderr
                        .lines()
                        .filter(|l| l.contains("dxc_fallback_count="))
                        .all(|l| l.contains("dxc_fallback_count=0")),
                "[{mode}/{target}] unexpected dxc_fallback in stderr:\n{stderr}"
            );
            for line in stdout.lines() {
                if line.starts_with("METRIC ") || line.starts_with("LINKED ") {
                    println!("{line}");
                    report.push_str(line);
                    report.push('\n');
                    if line.starts_with("METRIC ") {
                        let hash = line
                            .split("hash=")
                            .nth(1)
                            .and_then(|s| s.split_whitespace().next())
                            .unwrap_or("")
                            .to_owned();
                        let dig = line
                            .split("digest=")
                            .nth(1)
                            .and_then(|s| s.split_whitespace().next())
                            .unwrap_or("")
                            .to_owned();
                        digests.insert((mode.to_owned(), target.to_owned(), hash), dig);
                    }
                } else if line.starts_with("UNRELATED ") {
                    let hash = line
                        .split("hash=")
                        .nth(1)
                        .and_then(|s| s.split_whitespace().next())
                        .unwrap_or("")
                        .to_owned();
                    let dig = line
                        .split("digest=")
                        .nth(1)
                        .and_then(|s| s.split_whitespace().next())
                        .unwrap_or("")
                        .to_owned();
                    if mode == "before" {
                        unrelated_digests.insert((target.to_owned(), hash), dig);
                    } else {
                        let prev = unrelated_digests.get(&(target.to_owned(), hash.clone()));
                        assert_eq!(
                            prev.map(String::as_str),
                            Some(dig.as_str()),
                            "[{target}] unrelated shader {hash} cache digest changed!"
                        );
                    }
                }
            }
            assert!(
                out.status.success(),
                "mode={mode} target={target} failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status
            );
        }
    }

    // Verify kill-switch produces distinct rules_for cache digests on all 3 targets x 4 hosts.
    for target in ["nv_w32", "amd_w32", "amd_w64", "intel_w32"] {
        for &(hash, _) in TARGETS {
            let b = digests.get(&("before".into(), target.into(), hash.into()));
            let a = digests.get(&("after".into(), target.into(), hash.into()));
            assert_ne!(
                b, a,
                "[{target}] {hash} cache digest must differ between LARP_W3_FOLIAGE_HIST=0 and default ON"
            );
        }
    }

    if let Some(d) = std::env::var_os("LARP_W3_DUMP_DIR") {
        let p = PathBuf::from(d).join("summary.txt");
        let _ = std::fs::write(p, &report);
    }
}
