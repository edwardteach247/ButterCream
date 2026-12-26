//! NS3-5.1 Wave 3 Lane F (`f22a76fc` / `36f04a4e` / `6d7fe774` + all 18 `Commit::Ne(0xfe)` shaders):
//! multi-target (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32`) `translate()=OK`, `dxil.dll val=OK`,
//! `0` allocas, `0` `isfinite`, `dxc_fallback=0`, V7-A3 committed-getter guard audit, and exact
//! BEFORE (`6e24d28f`) vs AFTER (`W3`) instruction counts, live values across `Proceed()`,
//! `AllocateRayQuery` handles, barriers, and texture/buffer loads per site.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use larp_shader::emit::validator::Validator;
use larp_shader::emit::{self, HostShader};

const TOP3: &[&str] = &[
    "f22a76fcb967ee59",
    "36f04a4ed0ad1d9b",
    "6d7fe7745ab9c6d8",
];

/// All 18 `Commit::Ne(0xfe)` shaders plus `36f04a4ed0ad1d9b` (19 unique shaders).
const SHADERS_19: &[&str] = &[
    "08e50a381bf0a55d",
    "0f9382de73901605",
    "0fa0a1fcb90a8d21",
    "306e8053bb5c7b83",
    "3592426e3e9142d8",
    "36f04a4ed0ad1d9b",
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

fn load_containers(hashes: &[&str]) -> BTreeMap<String, Vec<u8>> {
    let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
    let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    let mut need: HashSet<&str> = hashes.iter().copied().collect();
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

fn dump_dxil_ir(dxil: &[u8], tag: &str) -> String {
    let tmp = std::env::temp_dir().join(format!("ns3-51-w3-{tag}-{}.dxil", std::process::id()));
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

fn extract_ssa_refs(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let start = i + 1;
            let mut end = start;
            while end < b.len() && b[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(id) = s[start..end].parse::<u32>() {
                    out.push(id);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

fn check_committed_getters_guarded(disasm: &str) -> Result<(), String> {
    for block in disasm.split("\n; <label>:") {
        let calls_status = block.contains("call i32 @dx.op.rayQuery_StateScalar.i32(i32 184,");
        if !calls_status {
            continue;
        }
        for op in [188, 192, 194, 200, 207, 208, 209, 210, 211, 215] {
            let needle = format!("(i32 {op},");
            if block
                .lines()
                .any(|l| l.contains("@dx.op.rayQuery_State") && l.contains(&needle))
            {
                return Err(format!(
                    "V7-A3 violation: committed getter op {op} shares block with CommittedStatus(184)"
                ));
            }
        }
    }
    Ok(())
}

struct IrMetrics {
    insts: usize,
    blocks: usize,
    rq_allocs: Vec<u32>,
    rq_traces: usize,
    rq_proceeds: usize,
    rq_commits: usize,
    rq_getters: usize,
    barriers: usize,
    raw_loads: usize,
    buf_loads: usize,
    tex_loads: usize,
    samples: usize,
    allocas: usize,
    isfinite: usize,
    proceed_live: Vec<(u32, usize, String)>,
}

fn analyze_ir(ir: &str) -> IrMetrics {
    let mut in_main = false;
    struct Bb {
        id: u32,
        succs: Vec<u32>,
        lines: Vec<String>,
        defs: Vec<Option<u32>>,
        uses: Vec<Vec<u32>>,
        phi_uses: Vec<(u32, u32)>,
    }
    let mut bbs: Vec<Bb> = Vec::new();
    let mut cur: Option<Bb> = None;

    let mut insts = 0usize;
    let mut rq_allocs = Vec::new();
    let mut rq_traces = 0usize;
    let mut rq_proceeds = 0usize;
    let mut rq_commits = 0usize;
    let mut rq_getters = 0usize;
    let mut barriers = 0usize;
    let mut raw_loads = 0usize;
    let mut buf_loads = 0usize;
    let mut tex_loads = 0usize;
    let mut samples = 0usize;
    let mut allocas = 0usize;
    let mut isfinite = 0usize;

    for raw_line in ir.lines() {
        let line = raw_line.trim();
        if line.starts_with("define void @main()") {
            in_main = true;
            cur = Some(Bb {
                id: 0,
                succs: Vec::new(),
                lines: Vec::new(),
                defs: Vec::new(),
                uses: Vec::new(),
                phi_uses: Vec::new(),
            });
            continue;
        }
        if !in_main {
            continue;
        }
        if line == "}" {
            if let Some(bb) = cur.take() {
                bbs.push(bb);
            }
            break;
        }
        if let Some(rest) = line.strip_prefix("; <label>:") {
            if let Some(bb) = cur.take() {
                bbs.push(bb);
            }
            let id_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let id = id_str.parse::<u32>().unwrap_or(0);
            cur = Some(Bb {
                id,
                succs: Vec::new(),
                lines: Vec::new(),
                defs: Vec::new(),
                uses: Vec::new(),
                phi_uses: Vec::new(),
            });
            continue;
        }
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        let code = line.split(';').next().unwrap_or(line).trim();
        if code.is_empty() {
            continue;
        }
        insts += 1;
        if code.contains(" alloca ") {
            allocas += 1;
        }
        if code.contains("isfinite") {
            isfinite += 1;
        }
        if code.contains("@dx.op.allocateRayQuery(") {
            if let Some(p) = code.rfind("i32 ") {
                let num: String = code[p + 4..].chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(v) = num.parse::<u32>() {
                    rq_allocs.push(v);
                }
            }
        }
        if code.contains("@dx.op.rayQuery_TraceRayInline(") {
            rq_traces += 1;
        }
        if code.contains("@dx.op.rayQuery_Proceed") {
            rq_proceeds += 1;
        }
        if code.contains("@dx.op.rayQuery_CommitNonOpaqueTriangleHit") {
            rq_commits += 1;
        }
        if code.contains("@dx.op.rayQuery_State") {
            rq_getters += 1;
        }
        if code.contains("@dx.op.barrier(") {
            barriers += 1;
        }
        if code.contains("@dx.op.rawBufferLoad") {
            raw_loads += 1;
        }
        if code.contains("@dx.op.bufferLoad") {
            buf_loads += 1;
        }
        if code.contains("@dx.op.textureLoad") {
            tex_loads += 1;
        }
        if code.contains("@dx.op.sample") {
            samples += 1;
        }

        let Some(bb) = cur.as_mut() else { continue };
        let (def, rhs) = if let Some((lhs, r)) = code.split_once(" = ") {
            let d = lhs.trim().strip_prefix('%').and_then(|s| s.parse::<u32>().ok());
            (d, r.trim())
        } else {
            (None, code)
        };
        if rhs.starts_with("phi ") {
            let mut rest = rhs;
            while let Some(open) = rest.find('[') {
                let after = &rest[open + 1..];
                let Some(close) = after.find(']') else { break };
                let pair = &after[..close];
                if let Some((v_part, p_part)) = pair.split_once(',') {
                    let pred_id = p_part
                        .trim()
                        .strip_prefix('%')
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0);
                    for v in extract_ssa_refs(v_part) {
                        bb.phi_uses.push((pred_id, v));
                    }
                }
                rest = &after[close + 1..];
            }
            bb.lines.push(code.to_owned());
            bb.defs.push(def);
            bb.uses.push(Vec::new());
            continue;
        }
        if rhs.starts_with("br ") {
            let mut u = Vec::new();
            let mut rem = rhs;
            while let Some(lbl) = rem.find("label %") {
                let after = &rem[lbl + 7..];
                let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(sid) = digits.parse::<u32>() {
                    bb.succs.push(sid);
                }
                rem = after;
            }
            if let Some(before_lbl) = rhs.split("label %").next() {
                u.extend(extract_ssa_refs(before_lbl));
            }
            bb.lines.push(code.to_owned());
            bb.defs.push(None);
            bb.uses.push(u);
            continue;
        }
        let u = extract_ssa_refs(rhs);
        bb.lines.push(code.to_owned());
        bb.defs.push(def);
        bb.uses.push(u);
    }

    let id_to_idx: HashMap<u32, usize> = bbs.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let n = bbs.len();
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            let mut out_set: HashSet<u32> = HashSet::new();
            let my_id = bbs[bi].id;
            for &sid in &bbs[bi].succs {
                if let Some(&si) = id_to_idx.get(&sid) {
                    out_set.extend(&live_in[si]);
                    for &(pred_id, val_id) in &bbs[si].phi_uses {
                        if pred_id == my_id {
                            out_set.insert(val_id);
                        }
                    }
                }
            }
            let mut cur_live = out_set.clone();
            for li in (0..bbs[bi].lines.len()).rev() {
                if let Some(d) = bbs[bi].defs[li] {
                    cur_live.remove(&d);
                }
                for &u in &bbs[bi].uses[li] {
                    cur_live.insert(u);
                }
            }
            if out_set != live_out[bi] || cur_live != live_in[bi] {
                live_out[bi] = out_set;
                live_in[bi] = cur_live;
                changed = true;
            }
        }
    }

    let mut proceed_live = Vec::new();
    for bi in 0..n {
        let mut cur_live = live_out[bi].clone();
        for li in (0..bbs[bi].lines.len()).rev() {
            let line = &bbs[bi].lines[li];
            if line.contains("@dx.op.rayQuery_Proceed") {
                let mut across = cur_live.clone();
                if let Some(d) = bbs[bi].defs[li] {
                    across.remove(&d);
                }
                proceed_live.push((bbs[bi].id, across.len(), line.clone()));
            }
            if let Some(d) = bbs[bi].defs[li] {
                cur_live.remove(&d);
            }
            for &u in &bbs[bi].uses[li] {
                cur_live.insert(u);
            }
        }
    }
    proceed_live.reverse();

    IrMetrics {
        insts,
        blocks: n,
        rq_allocs,
        rq_traces,
        rq_proceeds,
        rq_commits,
        rq_getters,
        barriers,
        raw_loads,
        buf_loads,
        tex_loads,
        samples,
        allocas,
        isfinite,
        proceed_live,
    }
}

fn translate_one(raw: &[u8]) -> Result<HostShader, String> {
    emit::translate(raw).map_err(|e| format!("{e}"))
}

fn configure_target(target: &str) {
    emit::set_host_rt_tier(11);
    match target {
        "nv_w32" => {
            emit::set_host_vendor(0x10DE);
            emit::set_host_nvidia(true);
            emit::set_host_amd(false);
            emit::set_host_max_wave(32);
            emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::Pool, false);
        }
        "amd_w32" => {
            emit::set_host_vendor(0x1002);
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_max_wave(32);
            emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::Pool, false);
        }
        "amd_w64" => {
            emit::set_host_vendor(0x1002);
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_max_wave(64);
            emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::Pool, false);
        }
        "intel_w32" => {
            emit::set_host_vendor(0x8086);
            emit::set_host_nvidia(false);
            emit::set_host_amd(false);
            emit::set_host_max_wave(32);
            emit::sites::set_host_rt_mode(true, emit::sites::TrianglePositions::Pool, true);
        }
        other => panic!("unknown NS3_51_W3_TARGET={other}"),
    }
}

/// Worker entry invoked in fresh child processes so `OnceLock` env switches
/// (`LARP_RQ_BACKFACE_1TRACE`, `LARP_RQ_COALESCE_STATIC`) and target vendor flags
/// are evaluated cleanly per mode.
#[test]
#[ignore = "invoked by ns3_51_w3_f22a_opt_matrix child runner"]
fn ns3_51_w3_worker() {
    let target = std::env::var("NS3_51_W3_TARGET").unwrap_or_else(|_| "nv_w32".to_owned());
    let mode = std::env::var("NS3_51_W3_MODE").unwrap_or_else(|_| "w3".to_owned());
    let dump_dir = std::env::var("NS3_51_W3_DUMP_DIR").ok().map(PathBuf::from);
    let only_top3 = std::env::var("NS3_51_W3_ONLY_TOP3").is_ok_and(|v| v == "1");
    configure_target(&target);

    let hashes = if only_top3 { TOP3 } else { SHADERS_19 };
    let containers = load_containers(hashes);
    let val_path = Validator::default_path().expect("dxil.dll not found");
    let mut validator = Validator::load(Some(&val_path)).expect("load dxil.dll");
    let (_, fb_before) = emit::dxc_opt_stats();

    let mut ok_count = 0usize;
    let mut fails = Vec::new();
    for &h in hashes {
        let raw = containers.get(h).expect("container");
        let mut hs = match translate_one(raw) {
            Ok(hs) => hs,
            Err(e) => {
                fails.push(format!("{target}/{mode} {h}: translate err {e}"));
                continue;
            }
        };
        let val = validator.validate(&mut hs.dxil);
        let ir = dump_dxil_ir(&hs.dxil, &format!("{target}-{mode}-{h}"));
        if let Some(dir) = &dump_dir {
            if target == "nv_w32" && TOP3.contains(&h) {
                let _ = std::fs::create_dir_all(dir);
                std::fs::write(dir.join(format!("{h}_{mode}.ll")), &ir).expect("write ll");
            }
        }
        let m = analyze_ir(&ir);
        let guard_res = check_committed_getters_guarded(&ir);
        let max_live = m.proceed_live.iter().map(|p| p.1).max().unwrap_or(0);
        let avg_live = if m.proceed_live.is_empty() {
            0
        } else {
            m.proceed_live.iter().map(|p| p.1).sum::<usize>() / m.proceed_live.len()
        };
        let ok = val.is_ok() && m.allocas == 0 && m.isfinite == 0 && guard_res.is_ok();
        println!(
            "W3 {target:9} {mode:4} {h}: val={} guard={} bytes={} insts={} blks={} rq={:?} tr={} pr={} cm={} gt={} bar={} raw={} buf={} tex={} smp={} live_max={} live_avg={} allocas={} isfin={}",
            if val.is_ok() { "OK" } else { "ERR" },
            if guard_res.is_ok() { "OK" } else { "ERR" },
            hs.dxil.len(),
            m.insts,
            m.blocks,
            m.rq_allocs,
            m.rq_traces,
            m.rq_proceeds,
            m.rq_commits,
            m.rq_getters,
            m.barriers,
            m.raw_loads,
            m.buf_loads,
            m.tex_loads,
            m.samples,
            max_live,
            avg_live,
            m.allocas,
            m.isfinite,
        );
        if TOP3.contains(&h) && target == "nv_w32" {
            for (bb, live, call) in &m.proceed_live {
                println!("    SITE {h} [{mode}] bb={bb:4} live_across={live:3} | {call}");
            }
        }
        if mode == "w3" && target == "nv_w32" {
            match h {
                "f22a76fcb967ee59" => {
                    assert_eq!(m.rq_allocs.len(), 2, "f22a nv_w32 expected 2 coalesced RQ handles, got {:?}", m.rq_allocs);
                    assert!(!m.rq_allocs.contains(&529), "f22a must eliminate rq_front(529)");
                    assert!(!m.rq_allocs.contains(&545), "f22a must reuse single rq_op(513)");
                }
                "36f04a4ed0ad1d9b" => {
                    assert_eq!(m.rq_allocs.len(), 1, "36f0 nv_w32 expected 1 coalesced RQ handle, got {:?}", m.rq_allocs);
                }
                "6d7fe7745ab9c6d8" => {
                    assert_eq!(m.rq_allocs.len(), 2, "6d7f nv_w32 expected 2 coalesced RQ handles, got {:?}", m.rq_allocs);
                }
                _ => {}
            }
        }
        if ok {
            ok_count += 1;
        } else {
            fails.push(format!(
                "{target}/{mode} {h}: val={val:?} guard={guard_res:?} allocas={} isfin={}",
                m.allocas, m.isfinite
            ));
        }
    }
    let (_, fb_after) = emit::dxc_opt_stats();
    let dxc_fallbacks = fb_after - fb_before;
    println!(
        "=== SUMMARY {target:9} {mode:4}: {ok_count}/{} val=OK dxc_fallback={dxc_fallbacks} ===",
        hashes.len()
    );
    assert_eq!(dxc_fallbacks, 0, "{target}/{mode}: unexpected dxc_fallback={dxc_fallbacks}");
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
}

/// Full 4-target matrix (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32`):
/// - Compares `base` (`6e24d28f` mode: `LARP_RQ_BACKFACE_1TRACE=0 LARP_RQ_COALESCE_STATIC=0`)
///   against `w3` (default-ON) on the Top 3 GPU shaders (`nv_w32`) and validates all 19 shaders
///   (Top 3 + all 18 `Commit::Ne(0xfe)` shaders) across all 4 targets under `w3` default-ON.
#[test]
fn ns3_51_w3_f22a_opt_matrix() {
    let exe = std::env::current_exe().expect("current_exe");
    let dump_dir = std::env::var("NS3_51_W3_DUMP_DIR").ok();
    let runs: &[(&str, &str, bool, bool)] = &[
        // (target, mode, opt_on, only_top3)
        ("nv_w32", "base", false, true),
        ("nv_w32", "w3", true, false),
        ("amd_w32", "w3", true, false),
        ("amd_w64", "w3", true, false),
        ("intel_w32", "w3", true, false),
    ];
    for &(target, mode, opt_on, only_top3) in runs {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", "ns3_51_w3_worker", "--ignored", "--nocapture"])
            .env("NS3_51_W3_TARGET", target)
            .env("NS3_51_W3_MODE", mode)
            .env("LARP_RQ_BACKFACE_SPLIT", "1")
            .env("LARP_RQ_BACKFACE_1TRACE", if opt_on { "1" } else { "0" })
            .env("LARP_RQ_COALESCE_STATIC", if opt_on { "1" } else { "0" });
        if only_top3 {
            cmd.env("NS3_51_W3_ONLY_TOP3", "1");
        }
        if let Some(d) = &dump_dir {
            cmd.env("NS3_51_W3_DUMP_DIR", d);
        }
        let out = cmd.output().expect("spawn worker");
        print!("{}", String::from_utf8_lossy(&out.stdout));
        if !out.status.success() {
            eprintln!("{}", String::from_utf8_lossy(&out.stderr));
            panic!("worker failed for {target}/{mode}");
        }
    }
}
