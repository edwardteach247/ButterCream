//! NorthStar V3 `NS3-5.1` Wave 3: Raster Classification Barrier-Explosion Cure
//! (`b8f3f7979d6bbc50` `CS_WriteRasterClassificationResults` &
//!  `eae3498e6553afa8` `CS_CalcRasterClassificationListCounts`).
//!
//! Verifies BOTH hashes from `created-shaders.bin` across ALL 4 profiles
//! (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32` with `LARP_INTEL_WAVE_NONE=1`):
//!   - `translate() = OK`
//!   - `dxil.dll` validation = OK
//!   - `0` allocas, `0` SM6 `isfinite`, `dxc_fallback == 0`
//!   - `b8f3f7979d6bbc50`: `<= 8` barriers (`0` LDS fences) & 9-bit wide-tile packing preserved
//!   - `eae3498e6553afa8`: `<= 4` barriers (`0` LDS fences)

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const PRIMARY: &[(&str, &str, usize, usize)] = &[
    // (hash, name, max_barriers, max_dxil_bytes)
    ("b8f3f7979d6bbc50", "CS_WriteRasterClassificationResults", 8, 25_000),
    ("eae3498e6553afa8", "CS_CalcRasterClassificationListCounts", 4, 12_000),
];

const SIBLINGS: &[(&str, &str)] = &[
    ("4e9b58cc637d9272", "CS_WriteRasterClassificationResults_sib"),
    ("67353810417f6c19", "CS_CalcRasterClassificationListCounts_sib"),
];

const PROFILES: &[&str] = &["nv_w32", "amd_w32", "amd_w64", "intel_w32"];

fn find_created_shaders_bin() -> PathBuf {
    if let Some(p) = std::env::var_os("LARP_CREATED_SHADERS")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        && p.is_file()
    {
        return p;
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from(r"C:\Users\Edward\AppData\Local\larp\cache\pipelines\created-shaders.bin")
}

fn load_containers(hashes: &[&str]) -> BTreeMap<String, Vec<u8>> {
    let catalog = find_created_shaders_bin();
    let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    let mut missing: BTreeSet<&str> = hashes.iter().copied().collect();
    let mut found = BTreeMap::new();
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let h = blake3::hash(c).to_hex();
        let short = &h[..16];
        if missing.remove(short) {
            found.insert(short.to_owned(), c.to_vec());
            if missing.is_empty() {
                break;
            }
        }
        rest = tail;
    }
    found
}

fn find_dxc_exe() -> Option<PathBuf> {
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
struct DxilMetrics {
    dxil_bytes: usize,
    ir_insts: usize,
    bars_total: usize,
    bars_sync: usize,
    bars_fence: usize,
    lds_bytes: usize,
    lds_stores: usize,
    lds_zero_stores: usize,
    lds_atomics: usize,
    buffer_stores: usize,
    raw_buffer_stores: usize,
    wave_ballots: usize,
    allocas: usize,
    isfinite: bool,
    has_shl_9: bool,
    has_shl_16: bool,
    has_word_sub_1: bool,
    ir: String,
}

fn analyze_dxil(dxc: &Path, dxil: &[u8], tag: &str) -> DxilMetrics {
    let tmp = std::env::temp_dir().join(format!("w3-raster-{}-{tag}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).expect("write tmp dxil");
    let out = std::process::Command::new(dxc)
        .args(["-dumpbin"])
        .arg(&tmp)
        .output()
        .expect("run dxc -dumpbin");
    let _ = std::fs::remove_file(&tmp);
    assert!(out.status.success(), "dxc -dumpbin failed for {tag}");
    let ir = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut m = DxilMetrics {
        dxil_bytes: dxil.len(),
        ..DxilMetrics::default()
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
        if t.contains("addrspace(3) global")
            && let Some(s) = t.find('[').map(|i| i + 1)
            && let Some(e) = t[s..].find(" x ").map(|i| s + i)
            && let Ok(n) = t[s..e].trim().parse::<usize>()
        {
            m.lds_bytes += n * 4;
        }
        if !in_fn || t.is_empty() || t.starts_with(';') || t.ends_with(':') {
            continue;
        }
        m.ir_insts += 1;
        if t.contains(" = alloca ") {
            m.allocas += 1;
        }
        if t.starts_with("store i32 ") && t.contains("addrspace(3)*") {
            m.lds_stores += 1;
            if t.starts_with("store i32 0, ") {
                m.lds_zero_stores += 1;
            }
        }
        if t.contains("atomicrmw add i32 addrspace(3)*") {
            m.lds_atomics += 1;
        }
        if t.contains("@dx.op.bufferStore.") {
            m.buffer_stores += 1;
        }
        if t.contains("@dx.op.rawBufferStore.") {
            m.raw_buffer_stores += 1;
        }
        if t.contains("@dx.op.waveActiveBallot(") {
            m.wave_ballots += 1;
        }
        if t.contains("isfinite") {
            m.isfinite = true;
        }
        if t.contains("shl i32 ") && t.ends_with(", 9") {
            m.has_shl_9 = true;
        }
        if t.contains("shl i32 ") && t.ends_with(", 16") {
            m.has_shl_16 = true;
        }
        if t.contains("add i32 -1,") || (t.contains("add i32 ") && t.ends_with(", -1")) {
            m.has_word_sub_1 = true;
        }
        if t.contains("@dx.op.barrier(") {
            m.bars_total += 1;
            if t.contains("i32 80, i32 8)") {
                m.bars_fence += 1;
            } else {
                m.bars_sync += 1;
            }
        }
    }
    m.ir = ir;
    m
}

#[test]
fn profile_worker() {
    let Ok(profile) = std::env::var("W3_PROFILE") else {
        return;
    };
    use larp_shader::emit::validator::Validator;
    match profile.as_str() {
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
        other => panic!("unknown W3_PROFILE={other}"),
    }
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);

    let all_hashes: Vec<&str> = PRIMARY
        .iter()
        .map(|&(h, ..)| h)
        .chain(SIBLINGS.iter().map(|&(h, _)| h))
        .collect();
    let bins = load_containers(&all_hashes);

    if profile == "nv_w32" {
        for &(h, name) in SIBLINGS {
            println!(
                "SIBLING {h} ({name}): {}",
                if bins.contains_key(h) { "PRESENT" } else { "absent" }
            );
        }
    }

    let dxc = find_dxc_exe().expect("dxc.exe");
    let mut validator = Validator::load(Validator::default_path().as_deref()).expect("dxil.dll");
    let (_, fb_before, _) = larp_shader::emit::dxc_finalize_stats();

    let dump_dir = std::env::var_os("W3_DUMP_DIR").map(PathBuf::from);
    if let Some(dir) = &dump_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    for &(h, name, max_bars, max_bytes) in PRIMARY {
        let raw = bins
            .get(h)
            .unwrap_or_else(|| panic!("missing {h} ({name}) in created-shaders.bin"));
        let mut shader = larp_shader::emit::translate(raw)
            .unwrap_or_else(|e| panic!("[{profile}] translate({h}) failed: {e}"));
        let val = validator.validate(&mut shader.dxil);
        assert!(
            val.is_ok(),
            "[{profile}] dxil.dll validation failed for {h}: {val:?}"
        );
        let m = analyze_dxil(&dxc, &shader.dxil, &format!("{profile}-{h}"));
        if let Some(dir) = &dump_dir {
            let _ = std::fs::write(dir.join(format!("{h}.{profile}.ll")), &m.ir);
        }
        println!(
            "RESULT | {profile:<9} | {h} | {:>7} B | {:>5} insts | {:>2} bars ({} sync, {} fence) | {:>5} B LDS | lds_st={} (z={}) atm={} | alloca={} | isfinite={} | 9bit=({},{},{})",
            m.dxil_bytes,
            m.ir_insts,
            m.bars_total,
            m.bars_sync,
            m.bars_fence,
            m.lds_bytes,
            m.lds_stores,
            m.lds_zero_stores,
            m.lds_atomics,
            m.allocas,
            m.isfinite,
            m.has_shl_9,
            m.has_shl_16,
            m.has_word_sub_1,
        );
        assert_eq!(m.allocas, 0, "[{profile}] {h}: unexpected allocas");
        assert!(!m.isfinite, "[{profile}] {h}: unexpected SM6 isfinite");
        assert_eq!(
            m.bars_fence, 0,
            "[{profile}] {h}: expected 0 LDS fence barriers, got {}",
            m.bars_fence
        );
        assert!(
            m.bars_total <= max_bars,
            "[{profile}] {h}: barriers {} > limit {max_bars}",
            m.bars_total
        );
        assert!(
            m.dxil_bytes <= max_bytes,
            "[{profile}] {h}: dxil_bytes {} > soft target {max_bytes}",
            m.dxil_bytes
        );
        if h == "b8f3f7979d6bbc50" {
            assert!(
                m.lds_stores >= 2 && m.lds_atomics >= 1 && m.buffer_stores >= 1,
                "[{profile}] b8f3f797 missing required LDS/UAV ops: lds_stores={} atomics={} buf_stores={}",
                m.lds_stores,
                m.lds_atomics,
                m.buffer_stores
            );
            // Confirm 9-bit wide-tile packing (`WIDE_TILES` at `0x1068..0x1080`) survives intact:
            // `x | (y << 9) | ((word - 1) << 16)` (equivalent to `(word << 16) & 0xfffe0000` when bit 0 == 1).
            assert!(
                m.has_shl_9 && m.has_shl_16 && m.has_word_sub_1,
                "[{profile}] b8f3f797 missing 9-bit wide-tile packing ops: shl9={} shl16={} sub1={}",
                m.has_shl_9,
                m.has_shl_16,
                m.has_word_sub_1
            );
        }
        if h == "eae3498e6553afa8" {
            // Anti-rubberstamp soundness checks: Phase 1 clear (`lds[0..25] = 0`) + barrier #1
            // must survive lowering (not swallowed by `wave::sections`), Phase 2 must emit all
            // 3 commutative `ds_add_u32` atomics (`any_live`, `c0`, `c1`) + barrier #2 with
            // ZERO cross-lane wave ballots (no wave-divergent barriers or exchange LDS), and
            // Phase 3 must emit the UAV output store.
            assert_eq!(
                m.bars_total, 2,
                "[{profile}] eae3498e expected exactly 2 unconditional sync barriers, got {}",
                m.bars_total
            );
            assert_eq!(
                m.lds_zero_stores, 1,
                "[{profile}] eae3498e expected exactly 1 Phase 1 LDS zero-clear store, got {}",
                m.lds_zero_stores
            );
            assert_eq!(
                m.lds_atomics, 3,
                "[{profile}] eae3498e expected 3 Phase 2 LDS atomics (any_live + c0 + c1), got {}",
                m.lds_atomics
            );
            assert_eq!(
                m.wave_ballots, 0,
                "[{profile}] eae3498e expected 0 wave ballots (zero cross-half exchanges), got {}",
                m.wave_ballots
            );
            assert_eq!(
                m.lds_bytes, 3584,
                "[{profile}] eae3498e expected 3584 B LDS (0 exchange slots), got {}",
                m.lds_bytes
            );
            assert_eq!(
                m.raw_buffer_stores, 1,
                "[{profile}] eae3498e expected 1 Phase 3 UAV store, got {}",
                m.raw_buffer_stores
            );
        }
    }

    let (_, fb_after, _) = larp_shader::emit::dxc_finalize_stats();
    assert_eq!(
        fb_after - fb_before,
        0,
        "[{profile}] dxc_fallback must be 0, got {}",
        fb_after - fb_before
    );
}

#[test]
fn w3_raster_class_bars_all_four_profiles() {
    if std::env::var_os("W3_PROFILE").is_some() {
        return;
    }
    let exe = std::env::current_exe().expect("current test exe");
    println!("=== NS3-5.1 Wave 3 Raster Classification Barrier Cure (4-Profile Verification) ===");
    println!("BEFORE (baseline native):");
    println!("  b8f3f7979d6bbc50: nv_w32 111,436 B | 15,859 insts | 408 bars (407 amd_w64) | 3,588 B LDS");
    println!("  eae3498e6553afa8: nv_w32  95,496 B | 12,917 insts | 422 bars (421 amd_w64) | 3,588 B LDS");
    println!("AFTER (pure-Rust native, all 4 profiles, dxil.dll val=OK, dxc_fallback=0):");
    for &profile in PROFILES {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", "profile_worker", "--nocapture"])
            .env("W3_PROFILE", profile);
        if profile == "intel_w32" {
            cmd.env("LARP_INTEL_WAVE_NONE", "1");
        }
        let out = cmd.output().expect("spawn profile worker");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for line in stdout.lines() {
            if line.starts_with("RESULT |") || line.starts_with("SIBLING ") {
                println!("  {line}");
            }
        }
        assert!(
            out.status.success(),
            "profile {profile} failed!\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        );
    }
}
