//! NS3-5.1 Wave 3 verification suite for `2620618869072a85`
//! (`CS_RTConstantCostShadowsTileClassificationNormalCones`, retiring 2,633-LOC `.hlsl`).
//!
//! Verifies pure-Rust `larp-shader` emission across all 4 GPU targets
//! (`nv_w32`, `amd_w32`, `amd_w64`, `intel_w32` incl. `LARP_INTEL_WAVE_NONE=1`):
//! - `translate() = OK` and `dxil.dll val = OK`
//! - `0` allocas, `0` SM6 `isfinite`, `0` `dxc.exe` fallbacks
//! - Exact 3 threadgroup sync barriers (`dx.op.barrier(80, 9)`) across all 4 targets
//!   (down from `34` on `nv_w32`/`amd_w32` and `144` on `intel_w32`)
//! - Live `11,264 B` (`2,816` dwords) SOA LDS (`g_weights[32][64]` + `g_masks[12][64]`)
//!   with 16 -> 64/48 conservative group-demand capacity check proven in emitted DXIL IR
//! - `WaveSize = None` (`ws_md = false`) on `intel_w32` with `LARP_INTEL_WAVE_NONE`

use std::ffi::c_void;
use std::path::PathBuf;

use larp_shader::dxbc::{Container, FourCC};
use larp_shader::emit::validator::Validator;
use larp_shader::native::StageIo;

const TARGET_HASH: &str = "2620618869072a85";
const EXPECTED_LDS_BYTES: usize = 11_264;

fn load_2620_container() -> Vec<u8> {
    let cache = std::env::temp_dir().join("ns3-51-bins");
    let cached = cache.join(format!("{TARGET_HASH}.retail.bin"));
    if cached.exists() {
        return std::fs::read(&cached).expect("read cached 2620 retail bin");
    }
    let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
    let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let Some((c, tail)) = tail.split_at_checked(n) else {
            break;
        };
        let h = blake3::hash(c).to_hex();
        if &h[..16] == TARGET_HASH {
            let _ = std::fs::create_dir_all(&cache);
            let _ = std::fs::write(&cached, c);
            return c.to_vec();
        }
        rest = tail;
    }
    panic!("container {TARGET_HASH} not found in created-shaders.bin");
}

#[cfg(windows)]
fn disassemble_dxil(dxil: &[u8]) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);
    #[repr(C)]
    struct DxcBuffer {
        ptr: *const c_void,
        size: usize,
        encoding: u32,
    }
    type Object = *mut *const *const c_void;
    type CreateFn = unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;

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

    let dll = Validator::default_path()?.with_file_name("dxcompiler.dll");
    let wide: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
    unsafe {
        let module = LoadLibraryW(wide.as_ptr());
        if module.is_null() {
            return None;
        }
        let proc = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast())?;
        let create_fn: CreateFn = std::mem::transmute(proc);
        let mut compiler = std::ptr::null_mut();
        if create_fn(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER3, &mut compiler) < 0
            || compiler.is_null()
        {
            return None;
        }
        let compiler: Object = compiler.cast();
        let release = |o: Object| {
            let f: unsafe extern "system" fn(Object) -> u32 =
                std::mem::transmute(*(*o).add(2));
            f(o);
        };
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
        ) -> i32 = std::mem::transmute(*(*compiler).add(4));
        let mut res = std::ptr::null_mut();
        let hr = disasm(compiler, &buf, &IID_IDXC_OP_RESULT, &mut res);
        release(compiler);
        if hr < 0 || res.is_null() {
            return None;
        }
        let res: Object = res.cast();
        let get_result: unsafe extern "system" fn(Object, *mut Object) -> i32 =
            std::mem::transmute(*(*res).add(4));
        let mut blob: Object = std::ptr::null_mut();
        let hr2 = get_result(res, &mut blob);
        release(res);
        if hr2 < 0 || blob.is_null() {
            return None;
        }
        let ptr_fn: unsafe extern "system" fn(Object) -> *const u8 =
            std::mem::transmute(*(*blob).add(3));
        let len_fn: unsafe extern "system" fn(Object) -> usize =
            std::mem::transmute(*(*blob).add(4));
        let n = len_fn(blob);
        let p = ptr_fn(blob);
        let out = if p.is_null() || n == 0 {
            None
        } else {
            Some(String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned())
        };
        release(blob);
        out
    }
}

#[derive(Debug)]
struct Metrics {
    dxil_bytes: usize,
    insts: usize,
    sync_barriers: usize,
    fence_barriers: usize,
    lds_bytes: usize,
    samples: usize,
    wave_ops: usize,
    allocas: usize,
    isfinite: bool,
    wave_size_md: Option<u32>,
    has_lds_atomic_add: bool,
    has_cap_48_mul: bool,
    has_limit_64_48_select: bool,
    has_countbits: bool,
}

fn measure_dxil(dxil: &[u8]) -> (Metrics, String) {
    let ir = disassemble_dxil(dxil).expect("dxcompiler.dll disassemble_dxil");
    let mut insts = 0usize;
    let mut in_main = false;
    let mut sync_barriers = 0usize;
    let mut fence_barriers = 0usize;
    let mut samples = 0usize;
    let mut wave_ops = 0usize;
    let mut allocas = 0usize;
    for line in ir.lines() {
        let t = line.trim();
        if t.starts_with("define void @main(") {
            in_main = true;
            continue;
        }
        if in_main && t == "}" {
            in_main = false;
            continue;
        }
        if in_main && !t.is_empty() && !t.ends_with(':') && !t.starts_with(';') {
            insts += 1;
            if t.contains("@dx.op.barrier(") {
                if t.contains("i32 80, i32 8)") {
                    fence_barriers += 1;
                } else {
                    sync_barriers += 1;
                }
            }
            if t.contains("@dx.op.sample") {
                samples += 1;
            }
            if t.contains("@dx.op.wave") || t.contains("@dx.op.quad") {
                wave_ops += 1;
            }
            if t.contains(" = alloca ") {
                allocas += 1;
            }
        }
    }
    let lds_bytes = ir
        .lines()
        .filter(|l| l.contains("addrspace(3) global"))
        .map(|l| {
            let Some(start) = l.find('[') else { return 0 };
            let Some(end) = l[start + 1..].find(" x ") else { return 0 };
            let count = l[start + 1..start + 1 + end]
                .trim()
                .parse::<usize>()
                .unwrap_or(0);
            count * 4
        })
        .sum();
    let isfinite = ir.contains("isfinite") || ir.contains("@dx.op.isSpecialFloat");
    let wave_size_md = if let Some((_, rest)) = ir
        .lines()
        .find_map(|l| l.split_once(", i32 11, !"))
    {
        let node_id = rest.split([',', '}']).next().unwrap_or("").trim();
        let prefix = format!("!{node_id} = !{{i32 ");
        ir.lines().find_map(|l| {
            let tail = l.strip_prefix(&prefix)?;
            tail.split([',', '}']).next()?.trim().parse::<u32>().ok()
        })
    } else {
        None
    };
    let has_lds_atomic_add = ir.contains("atomicrmw add i32 addrspace(3)*");
    let has_cap_48_mul = ir.contains("mul i32 48,") || ir.contains(", 48\n");
    let has_limit_64_48_select =
        ir.contains(", i32 64, i32 48") || ir.contains(", i32 48, i32 64");
    let has_countbits = ir.contains("@dx.op.unaryBits.i32(i32 31,");
    (
        Metrics {
            dxil_bytes: dxil.len(),
            insts,
            sync_barriers,
            fence_barriers,
            lds_bytes,
            samples,
            wave_ops,
            allocas,
            isfinite,
            wave_size_md,
            has_lds_atomic_add,
            has_cap_48_mul,
            has_limit_64_48_select,
            has_countbits,
        },
        ir,
    )
}

#[test]
fn verify_2620_pure_rust_64_light_all_four_targets() {
    let raw = load_2620_container();
    let c = Container::parse(&raw).expect("parse container");
    let dxil_part = c.part(FourCC::DXIL).expect("DXIL part");
    let progs = larp_shader::native_programs(dxil_part.data).expect("native_programs");
    let p = &progs[0];
    let cs = match &p.io {
        StageIo::Cs(cs) => cs,
        other => panic!("expected Cs, got {other:?}"),
    };
    assert_eq!(cs.threads, [8, 8, 1]);
    assert_eq!(p.code.len(), 12_544);
    assert_eq!(larp_shader::emit::code_key(&p.code), 0xb65c_23c4_01d0_60aa);

    let mut validator =
        Validator::load(Validator::default_path().as_deref()).expect("dxil.dll validator");

    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_rt_tier(12);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(770_622);

    let forced_iwn = std::env::var("LARP_INTEL_WAVE_NONE")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));

    // Baseline pre-patch metrics on post-S2 a94440fe for direct before/after reporting.
    let baselines = [
        ("nv_w32", (69_316usize, 8_223usize, 34usize, 592usize, 78usize)),
        ("amd_w32", (69_296, 8_704, 34, 592, 79)),
        ("amd_w64", (55_524, 6_772, 0, 0, 50)),
        ("intel_w32", (75_152, 8_974, 144, 36, 125)),
    ];
    let profiles = [
        ("nv_w32", 0x10DEu32, true, false, 32u32),
        ("amd_w32", 0x1002, false, true, 32),
        ("amd_w64", 0x1002, false, true, 64),
        ("intel_w32", 0x8086, false, false, 32),
    ];

    let mut digests = Vec::new();
    println!(
        "\n=== NS3-5.1 W3 `2620618869072a85` (16 -> 64 lights/tile pure-Rust) ==="
    );
    println!(
        "{:<10} | {:>17} | {:>13} | {:>11} | {:>12} | {:>5} | {:>9} | {:>7} | {:>6}",
        "target", "dxil B (old->new)", "insts", "sync_bars", "lds B", "samps", "wave_ops", "ws_md", "val"
    );

    for ((name, vendor, nv, amd, max_wave), (_, base)) in profiles.iter().zip(baselines.iter()) {
        larp_shader::emit::set_host_vendor(*vendor);
        larp_shader::emit::set_host_nvidia(*nv);
        larp_shader::emit::set_host_amd(*amd);
        larp_shader::emit::set_host_max_wave(*max_wave);

        let digest = larp_shader::emit::rules_for(&raw);
        assert_ne!(digest, [0u8; 32], "{name}: rules_for must be keyed");
        digests.push((*name, digest));

        let (_, fb_before) = larp_shader::emit::dxc_opt_stats();
        let iwn_before = larp_shader::emit::intel_wave_none_applied();
        let mut hs = larp_shader::emit::translate(&raw)
            .unwrap_or_else(|e| panic!("{name}: translate failed: {e}"));
        validator
            .validate(&mut hs.dxil)
            .unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
        let (_, fb_after) = larp_shader::emit::dxc_opt_stats();
        let iwn_after = larp_shader::emit::intel_wave_none_applied();
        let (m, _ir) = measure_dxil(&hs.dxil);

        println!(
            "{:<10} | {:>6} -> {:>6} B | {:>5} -> {:>4} | {:>3} -> {:>2} (+{}f) | {:>4} -> {:>5} | {:>5} | {:>3} -> {:>3} | {:>7} | OK (allocas={} isfin={} dxc_fb={} iwn={})",
            name,
            base.0,
            m.dxil_bytes,
            base.1,
            m.insts,
            base.2,
            m.sync_barriers,
            m.fence_barriers,
            base.3,
            m.lds_bytes,
            m.samples,
            base.4,
            m.wave_ops,
            m.wave_size_md.map_or_else(|| "None".to_string(), |w| format!("W{w}")),
            m.allocas,
            m.isfinite,
            fb_after - fb_before,
            iwn_after - iwn_before,
        );

        // Mandatory hard gates across ALL 4 targets:
        assert_eq!(m.allocas, 0, "{name}: must emit 0 allocas");
        assert!(!m.isfinite, "{name}: must emit 0 SM6 isfinite");
        assert_eq!(fb_after - fb_before, 0, "{name}: must have 0 dxc fallbacks");
        assert_eq!(m.samples, 5, "{name}: must preserve all 5 gobo samples");
        assert_eq!(
            m.sync_barriers, 3,
            "{name}: must emit exactly 3 threadgroup sync barriers"
        );
        if *name != "amd_w64" {
            assert_eq!(
                m.fence_barriers, 0,
                "{name}: expected 0 extra TGSM-only fences on Wave32/Intel"
            );
        }
        assert_eq!(
            m.lds_bytes, EXPECTED_LDS_BYTES,
            "{name}: must allocate exact 11,264 B SOA LDS (8,192 B weights + 3,072 B masks)"
        );

        // Anti-rubberstamp IR proof of live 16 -> 64/48 capacity check:
        assert!(
            m.has_lds_atomic_add,
            "{name}: missing atomicrmw add on addrspace(3) for group demand sum"
        );
        assert!(
            m.has_cap_48_mul,
            "{name}: missing 48 * tileCount.x * tileCount.y bound in emitted DXIL"
        );
        assert!(
            m.has_limit_64_48_select,
            "{name}: missing dynamic 64/48 shadow-light cap select in emitted DXIL"
        );
        assert!(
            m.has_countbits,
            "{name}: missing per-lane mask Countbits demand sum in emitted DXIL"
        );

        // Target-specific WaveSize & Intel Wave=NONE proof:
        if *name == "intel_w32" {
            assert_eq!(
                m.wave_size_md, None,
                "intel_w32 must emit WaveSize=None for IGC SIMD16/SIMD32 freedom"
            );
            assert_eq!(
                iwn_after - iwn_before,
                1,
                "intel_w32 must record Stage 0 intel_wave_none_applied"
            );
            assert!(
                m.wave_ops <= 4,
                "intel_w32 must eliminate epilogue wave compaction ops (got {})",
                m.wave_ops
            );
        } else if !forced_iwn {
            let want_ws = if *name == "amd_w64" { 64 } else { 32 };
            assert_eq!(
                m.wave_size_md,
                Some(want_ws),
                "{name}: expected WaveSize({want_ws}) metadata"
            );
        }
    }

    // Verify per-hash cache key isolation: Intel Wave=NONE queue patch yields a distinct digest
    // from NV Wave32 (when LARP_INTEL_WAVE_NONE is not forced globally).
    if !forced_iwn {
        let nv_d = digests.iter().find(|d| d.0 == "nv_w32").unwrap().1;
        let intel_d = digests.iter().find(|d| d.0 == "intel_w32").unwrap().1;
        assert_ne!(
            nv_d, intel_d,
            "nv_w32 (wave-compacted queues) and intel_w32 (per-lane queues) must have distinct cache digests"
        );
    }
    assert_eq!(larp_shader::emit::rules_for(b"not-a-dxbc"), [0u8; 32]);
}
