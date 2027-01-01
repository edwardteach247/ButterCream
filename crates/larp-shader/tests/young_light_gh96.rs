//! Offline retail-corpus translation + `dxil.dll` validation test for
//! `young_light` on `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`
//! (`34fb51b8a0312e82`, GH #96 / `BNT-206`).

use larp_shader::emit::validator::Validator;
use larp_shader::emit::{
    set_host_amd, set_host_max_wave, set_host_nvidia, set_host_vendor, translate,
};
use larp_shader::native::native_programs;
use std::path::PathBuf;

fn cache_file() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA")?;
    let p = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
    p.is_file().then_some(p)
}

fn load_shader(prefix: &str) -> Option<Vec<u8>> {
    let bytes = std::fs::read(cache_file()?).ok()?;
    let mut rest = bytes.strip_prefix(b"VICPSHD1")?;
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*len) as usize;
        let (c, tail) = tail.split_at_checked(n)?;
        if blake3::hash(c).to_hex().starts_with(prefix) {
            return Some(c.to_vec());
        }
        rest = tail;
    }
    None
}

fn load_validator() -> Option<Validator> {
    let custom = PathBuf::from(
        r"C:\projects\GTAVI CL\GTAVI XboxCL\ButterCreme-Launcher\bin\dxil.dll",
    );
    let path = if custom.is_file() {
        Some(custom)
    } else {
        Validator::default_path()
    };
    Validator::load(path.as_deref()).ok()
}

#[test]
fn young_light_34fb51b8_translates_and_validates_dxil() {
    let Some(raw) = load_shader("34fb51b8a0312e82") else {
        eprintln!("skip: 34fb51b8a0312e82 not in local created-shaders.bin");
        return;
    };
    let Some(mut validator) = load_validator() else {
        eprintln!("skip: dxil.dll not found");
        return;
    };

    // Confirm raw native program matches our exact (len, fnv) & expected original ops.
    let c = larp_shader::dxbc::Container::parse(&raw).expect("Container::parse");
    let progs = native_programs(
        c.part(larp_shader::dxbc::FourCC::DXIL).expect("DXIL part").data,
    )
    .expect("native_programs");
    assert_eq!(progs.len(), 1);
    let orig = &progs[0].code;
    assert_eq!(orig.len(), 7808);
    let fnv = larp_shader::emit::code_key(orig);
    assert_eq!(fnv, 0xe36f_ad00_adf6_e332);

    let orig_insts = larp_shader::gfx10::decode(orig).expect("decode original");
    let op_at = |off: usize| -> String {
        orig_insts
            .iter()
            .find(|i| i.offset == off)
            .map(|i| format!("{:?}", i.name()))
            .unwrap_or_else(|| "<none>".to_owned())
    };
    eprintln!(
        "orig ops: 0x1138={} 0x11d8={} 0x11dc={} 0x11e0={} 0x14d4={}",
        op_at(0x1138),
        op_at(0x11d8),
        op_at(0x11dc),
        op_at(0x11e0),
        op_at(0x14d4)
    );
    assert!(op_at(0x1138).contains("v_cvt_f32_i32"));
    assert!(op_at(0x11d8).contains("v_mul_legacy_f32"));
    assert!(op_at(0x11dc).contains("v_mul_legacy_f32"));
    assert!(op_at(0x11e0).contains("v_mul_legacy_f32"));
    assert!(op_at(0x14d4).contains("v_mul_legacy_f32"));

    // Translate and validate DXIL on NVIDIA Wave32.
    set_host_vendor(0x10DE);
    set_host_nvidia(true);
    set_host_amd(false);
    set_host_max_wave(32);
    let mut out = translate(&raw).expect("translate 34fb51b8a0312e82 with young_light");
    validator
        .validate(&mut out.dxil)
        .expect("dxil.dll validation failed for 34fb51b8a0312e82 with young_light");
    assert!(!out.dxil.windows(b"isSpecialFloat".len()).any(|w| w == b"isSpecialFloat"));
    eprintln!("PASS: 34fb51b8a0312e82 translated ({} B) and passed dxil.dll!", out.dxil.len());
}
