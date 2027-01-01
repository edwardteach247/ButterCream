//! Offline retail-corpus inspection + `dxil.dll` validation test for
//! `rim_reflections` (`few_rays` + `young_light::reflections()`) on
//! `CS_TemporalResolve2_Opaque_FrameStatistics` (`71883e40620a567a`).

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
fn rim_reflections_71883e40_inspect_and_validate_dxil() {
    let Some(raw) = load_shader("71883e40620a567a") else {
        eprintln!("skip: 71883e40620a567a not in local created-shaders.bin");
        return;
    };
    let Some(mut validator) = load_validator() else {
        eprintln!("skip: dxil.dll not found");
        return;
    };

    let c = larp_shader::dxbc::Container::parse(&raw).expect("Container::parse");
    let progs = native_programs(
        c.part(larp_shader::dxbc::FourCC::DXIL).expect("DXIL part").data,
    )
    .expect("native_programs");
    assert_eq!(progs.len(), 1);
    let orig = &progs[0].code;
    let fnv = larp_shader::emit::code_key(orig);
    eprintln!(
        "71883e40620a567a: len={} fnv={:#018x} vgprs={} wave64={}",
        orig.len(),
        fnv,
        progs[0].vgprs,
        progs[0].wave64
    );
    assert_eq!(orig.len(), 8512);
    assert_eq!(fnv, 0x425f_4f8e_ab8c_7578);

    let orig_insts = larp_shader::gfx10::decode(orig).expect("decode original");
    let dump_range = |lo: usize, hi: usize| {
        for i in orig_insts.iter().filter(|i| i.offset >= lo && i.offset < hi) {
            eprintln!(
                "  {:#06x}: {:08x?}  {}",
                i.offset,
                i.words,
                i.text(true)
            );
        }
    };
    eprintln!("--- few_rays window 0x0cc0..0x0cf0 ---");
    dump_range(0x0cc0, 0x0cf0);
    eprintln!("--- reflections depth window 0x17f8..0x1814 ---");
    dump_range(0x17f8, 0x1814);
    eprintln!("--- reflections mean window 0x1b44..0x1b60 ---");
    dump_range(0x1b44, 0x1b60);
    eprintln!("--- reflections weight window 0x1c64..0x1c84 ---");
    dump_range(0x1c64, 0x1c84);
    eprintln!("--- tail window 0x2100..0x2140 ---");
    dump_range(0x2100, 0x2140);

    // Check original instructions match expected sites.
    let op_at = |off: usize| -> String {
        orig_insts
            .iter()
            .find(|i| i.offset == off)
            .map(|i| i.text(true))
            .unwrap_or_else(|| "<none>".to_owned())
    };
    assert!(op_at(0x0cd4).contains("v_sqrt_f32") || op_at(0x0cd4).contains("abs"), "0x0cd4: {}", op_at(0x0cd4));
    assert!(op_at(0x1800).contains("s_load_dwordx8"), "0x1800: {}", op_at(0x1800));
    assert!(op_at(0x1b4c).contains("v_mul_legacy_f32"), "0x1b4c: {}", op_at(0x1b4c));
    assert!(op_at(0x1c6c).contains("v_cndmask_b32"), "0x1c6c: {}", op_at(0x1c6c));

    // Translate and validate DXIL on NVIDIA Wave32.
    set_host_vendor(0x10DE);
    set_host_nvidia(true);
    set_host_amd(false);
    set_host_max_wave(32);
    let mut out = translate(&raw).expect("translate 71883e40620a567a");
    validator
        .validate(&mut out.dxil)
        .expect("dxil.dll validation failed for 71883e40620a567a");
    assert!(!out.dxil.windows(b"isSpecialFloat".len()).any(|w| w == b"isSpecialFloat"));
    eprintln!("PASS: 71883e40620a567a translated ({} B) and passed dxil.dll!", out.dxil.len());
}
