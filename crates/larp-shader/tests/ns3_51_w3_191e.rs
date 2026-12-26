//! NS3-5.1 Wave 3 verification & forensics for `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`).
//!
//! Translates the real retail container from `created-shaders.bin` across all 4 host profiles
//! (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32` with `LARP_INTEL_WAVE_NONE=1`), validates via
//! `dxil.dll`, and audits DXIL metrics + ABI parity.

use std::ffi::c_void;
use std::path::PathBuf;

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::validator::Validator;
use larp_shader::native::{StageIo, native_programs};
use larp_shader::{HwStage, emit};

const TARGET_HASH: &str = "191ecaed66eea3b1";

fn load_retail_container() -> Vec<u8> {
    let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA must be set");
    let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    let bytes = std::fs::read(&catalog)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", catalog.display()));
    let mut rest = bytes
        .strip_prefix(b"VICPSHD1")
        .expect("created-shaders.bin missing VICPSHD1 header");
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((chunk, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let hex = blake3::hash(chunk).to_hex();
        if &hex[..16] == TARGET_HASH {
            return chunk.to_vec();
        }
        rest = tail;
    }
    panic!("container {TARGET_HASH} not found in {}", catalog.display());
}

// Minimal COM wrapper around `dxcompiler.dll` `IDxcCompiler3::Disassemble` (read-only metrics, 0 dxc.exe).
mod dxil_disasm {
    use super::*;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };

    type Hresult = i32;
    type Object = *mut *const usize;

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    #[repr(C)]
    struct DxcBuffer {
        ptr: *const c_void,
        size: usize,
        encoding: u32,
    }

    type CreateInstance =
        unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

    unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
        unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
    }

    unsafe fn release(obj: Object) {
        if !obj.is_null() {
            unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
        }
    }

    fn find_dxcompiler() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("LARP_DXCOMPILER") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        if let Some(dxil) = Validator::default_path() {
            if let Some(dir) = dxil.parent() {
                let cand = dir.join("dxcompiler.dll");
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
        let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxcompiler.dll"))
            .filter(|p| p.exists())
            .collect();
        versions.sort();
        versions.pop()
    }

    pub fn disassemble(dxil: &[u8]) -> Option<String> {
        const CLSID_DXC_COMPILER: Guid = Guid(
            0x73e2_2d93,
            0xe6ce,
            0x47f3,
            [0xb5, 0xbf, 0xf0, 0x66, 0x4f, 0x39, 0xc1, 0xb0],
        );
        const IID_IDXC_COMPILER3: Guid = Guid(
            0x228b_4687,
            0x5a6a,
            0x4730,
            [0x90, 0x0c, 0x97, 0x02, 0xb2, 0x20, 0x3f, 0x54],
        );
        const IID_IDXC_OP_RESULT: Guid = Guid(
            0xcedb_484a,
            0xd4e9,
            0x445a,
            [0xb9, 0x91, 0xca, 0x21, 0xca, 0x15, 0x7d, 0xc2],
        );
        let path = find_dxcompiler()?;
        let wide: Vec<u16> = path
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        unsafe {
            let hmod = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
            if hmod.is_null() {
                return None;
            }
            let proc = GetProcAddress(hmod, c"DxcCreateInstance".as_ptr().cast())?;
            let create: CreateInstance = std::mem::transmute(proc);
            let mut compiler = std::ptr::null_mut();
            if create(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER3, &mut compiler) < 0
                || compiler.is_null()
            {
                return None;
            }
            let compiler: Object = compiler.cast();
            let buf = DxcBuffer {
                ptr: dxil.as_ptr().cast(),
                size: dxil.len(),
                encoding: 0,
            };
            let disasm: unsafe extern "system" fn(
                Object,
                *const DxcBuffer,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = method(compiler, 4);
            let mut res = std::ptr::null_mut();
            let hr = disasm(compiler, &buf, &IID_IDXC_OP_RESULT, &mut res);
            release(compiler);
            if hr < 0 || res.is_null() {
                return None;
            }
            let res: Object = res.cast();
            let get_result: unsafe extern "system" fn(Object, *mut Object) -> Hresult = method(res, 4);
            let mut blob: Object = std::ptr::null_mut();
            let hr2 = get_result(res, &mut blob);
            release(res);
            if hr2 < 0 || blob.is_null() {
                return None;
            }
            let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(blob, 3);
            let len: unsafe extern "system" fn(Object) -> usize = method(blob, 4);
            let n = len(blob);
            let p = ptr(blob);
            let out = if p.is_null() || n == 0 {
                None
            } else {
                Some(String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned())
            };
            release(blob);
            out
        }
    }
}

#[derive(Debug, Default)]
struct DxilMetrics {
    dxil_b: usize,
    insts: usize,
    bars: usize,
    lds_b: usize,
    samps: usize,
    tloads: usize,
    wave_ops: usize,
    atomics: usize,
    allocas: usize,
    isfinite: bool,
}

fn measure_dxil(dxil: &[u8]) -> DxilMetrics {
    let ir = dxil_disasm::disassemble(dxil).expect("dxcompiler.dll disassemble failed");
    let mut m = DxilMetrics {
        dxil_b: dxil.len(),
        ..Default::default()
    };
    let mut in_fn = false;
    for line in ir.lines() {
        let t = line.trim();
        if t.starts_with("define ") {
            in_fn = true;
            continue;
        }
        if t == "}" {
            in_fn = false;
            continue;
        }
        if !in_fn {
            if line.contains("addrspace(3) global") {
                if let Some(s) = line.find('[') {
                    if let Some(e) = line[s + 1..].find(" x ") {
                        if let Ok(n) = line[s + 1..s + 1 + e].trim().parse::<usize>() {
                            m.lds_b += n * 4;
                        }
                    }
                }
            }
            continue;
        }
        if t.is_empty() || t.starts_with(';') || t.ends_with(':') {
            continue;
        }
        m.insts += 1;
        if t.contains("@dx.op.barrier") {
            m.bars += 1;
        }
        if t.contains("@dx.op.sample") {
            m.samps += 1;
        }
        if t.contains("@dx.op.textureLoad") {
            m.tloads += 1;
        }
        if t.contains("@dx.op.wave") {
            m.wave_ops += 1;
        }
        if t.contains("atomicrmw ") || t.contains("@dx.op.atomicBinOp") {
            m.atomics += 1;
        }
        if t.contains(" = alloca ") {
            m.allocas += 1;
        }
        if t.contains("isfinite") || t.contains("@dx.op.isSpecialFloat") {
            if t.contains("isfinite") {
                m.isfinite = true;
            }
        }
    }
    m
}

fn configure_profile(profile: &str) {
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(770_622);
    emit::set_host_native_16bit(true);
    emit::set_host_native16(true);
    emit::set_host_rt_tier(12);
    match profile {
        "nv_w32" => {
            emit::set_host_vendor(0x10DE);
            emit::set_host_nvidia(true);
            emit::set_host_amd(false);
            emit::set_host_rdna2(false);
            emit::set_host_max_wave(32);
        }
        "amd_w32" => {
            emit::set_host_vendor(0x1002);
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_rdna2(false);
            emit::set_host_max_wave(32);
        }
        "amd_w64" => {
            emit::set_host_vendor(0x1002);
            emit::set_host_nvidia(false);
            emit::set_host_amd(true);
            emit::set_host_rdna2(false);
            emit::set_host_max_wave(64);
        }
        "intel_w32" => {
            emit::set_host_vendor(0x8086);
            emit::set_host_nvidia(false);
            emit::set_host_amd(false);
            emit::set_host_rdna2(false);
            emit::set_host_max_wave(32);
        }
        other => panic!("unknown profile {other}"),
    }
}

#[test]
fn inspect_and_verify_191ecaed_all_profiles() {
    let raw = load_retail_container();
    let parsed = Container::parse(&raw).expect("parse container");
    let dxil_part = parsed.part(FourCC::DXIL).expect("DXIL part");
    let progs = native_programs(dxil_part.data).expect("native_programs");
    let cs = progs
        .iter()
        .find(|p| p.stage == HwStage::Cs)
        .expect("CS program");
    let code_fnv = emit::code_key(&cs.code);
    println!(
        "191ecaed NativeProgram: stage={:?} wave64={} vgprs={} code_len={} code_fnv={:#018x} io={:?}",
        cs.stage,
        cs.wave64,
        cs.vgprs,
        cs.code.len(),
        code_fnv,
        cs.io
    );
    if let StageIo::Cs(cio) = cs.io {
        println!(
            "  Cs: threads={:?} user_sgprs={} sys_sgprs={:?} tid_vgprs={} lds={}B rsrc2={:#x}",
            cio.threads,
            cio.user_sgprs(),
            cio.system_sgprs(),
            cio.thread_id_vgprs(),
            cio.lds_bytes(),
            cio.rsrc2
        );
    }

    if let Ok(dump_path) = std::env::var("DUMP_191E_ASM") {
        let patched = cs.patched_code();
        let insts = larp_shader::gfx10::decode(&patched).expect("decode patched gfx10");
        let mut text = String::with_capacity(insts.len() * 64);
        for inst in &insts {
            use std::fmt::Write;
            write!(text, "{:06x}: ", inst.offset).unwrap();
            for w in inst.words.as_slice() {
                write!(text, "{w:08x} ").unwrap();
            }
            for _ in inst.words.len()..3 {
                text.push_str("         ");
            }
            writeln!(text, "{}", inst.text(true)).unwrap();
        }
        std::fs::write(&dump_path, text).expect("write asm dump");
        println!("Dumped {} GFX10 insts to {dump_path}", insts.len());
    }

    let mut validator = Validator::load(Validator::default_path().as_deref())
        .expect("dxil.dll validator must load");

    println!(
        "\n=== NS3-5.1 Wave 3: 191ecaed66eea3b1 (CS_ShadowRenderTiledCascades) ==="
    );
    println!(
        "Baseline native (nv_w32): 111,608 B DXIL | 14,987 insts | 17 bars | 1,024 B LDS | 95 samps | 36 tload | 46 wave"
    );
    println!(
        "Reference .hlsl         :  30,256 B DXIL |  3,288 insts |  2 bars |    32 B LDS | 16 samps | 22 tload |  2 wave"
    );
    println!(
        "\n{:<10} {:>8} {:>7} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5} {:>4}",
        "profile", "dxil_b", "insts", "bars", "lds_b", "samps", "tload", "wave", "atom", "alca", "val"
    );
    for profile in ["nv_w32", "amd_w32", "amd_w64", "intel_w32"] {
        configure_profile(profile);
        let (_, fb_before) = emit::dxc_opt_stats();
        let mut hs = emit::translate(&raw)
            .unwrap_or_else(|e| panic!("translate failed on {profile}: {e}"));
        let (_, fb_after) = emit::dxc_opt_stats();
        let dxc_fb = fb_after - fb_before;
        validator
            .validate(&mut hs.dxil)
            .unwrap_or_else(|e| panic!("dxil.dll val failed on {profile}: {e}"));
        let m = measure_dxil(&hs.dxil);
        if profile == "nv_w32"
            && let Ok(dump_path) = std::env::var("DUMP_191E_DXIL")
        {
            if let Some(ir) = dxil_disasm::disassemble(&hs.dxil) {
                std::fs::write(&dump_path, ir).expect("write dxil dump");
            }
        }
        println!(
            "{:<10} {:>8} {:>7} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5} {:>4}  fb={} cbvs={:?} srvs={:?} uavs={:?} gsamp={:#x} ud={:?}",
            profile,
            m.dxil_b,
            m.insts,
            m.bars,
            m.lds_b,
            m.samps,
            m.tloads,
            m.wave_ops,
            m.atomics,
            m.allocas,
            "OK",
            dxc_fb,
            hs.root_cbvs,
            hs.root_srvs,
            hs.root_uavs,
            hs.global_samplers_mask,
            hs.user_data,
        );
        // Soundness & hygiene gates across all 4 profiles.
        assert_eq!(m.allocas, 0, "{profile}: allocas != 0");
        assert!(!m.isfinite, "{profile}: isfinite found");
        assert_eq!(dxc_fb, 0, "{profile}: dxc_fallback != 0");
        // Wave 3 performance & size targets.
        assert!(m.bars <= 4, "{profile}: bars {} > 4", m.bars);
        assert!(m.lds_b <= 256, "{profile}: lds_b {} > 256", m.lds_b);
        assert!(m.samps <= 24, "{profile}: samps {} > 24", m.samps);
        assert!(m.dxil_b <= 45_000, "{profile}: dxil_b {} > 45000", m.dxil_b);
        // Exact native ABI preservation (canonical samplers + view/root bindings).
        assert_eq!(
            hs.global_samplers_mask, 0x90e,
            "{profile}: global_samplers_mask mismatch"
        );
        assert_eq!(
            hs.user_data.len(),
            3,
            "{profile}: user_data len mismatch ({:?})",
            hs.user_data
        );
        let mut cbvs = hs.root_cbvs.clone();
        cbvs.sort_unstable();
        let mut srvs = hs.root_srvs.clone();
        srvs.sort_unstable();
        if profile == "nv_w32" {
            assert_eq!(
                cbvs,
                vec![128, 129, 130, 131, 132, 133],
                "{profile}: root_cbvs mismatch"
            );
            assert_eq!(srvs, vec![252], "{profile}: root_srvs (packed_t252) mismatch");
        } else {
            assert!(cbvs.is_empty(), "{profile}: unexpected root_cbvs on {profile}");
            assert_eq!(
                srvs,
                vec![128, 129, 130, 131, 132, 133, 252],
                "{profile}: root_srvs mismatch on {profile}"
            );
        }
        assert!(hs.root_uavs.is_empty(), "{profile}: unexpected root_uavs");
    }
}
