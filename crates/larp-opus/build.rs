//! Builds libopus (the reference library of Xiph.Org, BSD-3-Clause; its COPYING beside its sources) from the source
//! folder `LARP_OPUS_SRC` names, by default `third-party/opus-1.5.2` of this workspace (the sources this build
//! compiles, their headers and their licence, as Xiph.Org released them). The float build, as its own CMake makes it, without its DNN parts (no deep PLC, no DRED,
//! no OSCE): the CELT, SILK and Opus sources its `*_sources.mk` name, the x86 fast paths with run-time detection
//! (`OPUS_HAVE_RTCD`, `CPU_INFO_BY_C`): SSE and SSE2 presumed on x86-64 as its CMake does, SSE4.1 and AVX2 asked of
//! the processor at the decoder's making, the AVX2 files compiled with their own flags (MSVC `/arch:AVX2`, else
//! `-mavx2 -mfma -mavx`). On `x86_64-pc-windows-msvc`, workspace `.cargo/config.toml` already targets `x86-64-v3`,
//! so `clang-cl` (`LARP_OPUS_CC` override, else `clang-cl` on `PATH`, else default `cl.exe`) and `/arch:AVX2` +
//! `/Ob3` + `/Gw` + `/Gy` are enabled across all Opus TUs (matching `crates/larp-deflate/build.rs`). Other targets:
//! the plain C build.

use std::path::{Path, PathBuf};
use std::process::Command;

fn clang() -> Option<PathBuf> {
    if let Some(named) = std::env::var_os("LARP_OPUS_CC") {
        let p = PathBuf::from(named);
        return (!p.as_os_str().is_empty()).then_some(p);
    }
    Command::new("clang-cl")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
        .then(|| PathBuf::from("clang-cl"))
}

/// A make line's continuation mark.
const BACKSLASH: char = 92 as char;

/// The source names a `*_sources.mk` lists under `var` (`VAR = \ a.c \ b.c`).
fn listed(root: &Path, mk: &str, var: &str) -> Vec<PathBuf> {
    let text = std::fs::read_to_string(root.join(mk)).unwrap_or_else(|e| panic!("libopus: {mk}: {e}"));
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        let line = line.trim();
        if !inside {
            if let Some(rest) = line.strip_prefix(var) {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('=') {
                    inside = true;
                    for word in rest.split_whitespace().filter(|w| *w != "\\") {
                        out.push(root.join(word));
                    }
                    if !line.ends_with(BACKSLASH) {
                        inside = false;
                    }
                }
            }
            continue;
        }
        for word in line.split_whitespace().filter(|w| *w != "\\") {
            out.push(root.join(word));
        }
        if !line.ends_with(BACKSLASH) {
            inside = false;
        }
    }
    out
}

fn main() {
    let root = std::env::var_os("LARP_OPUS_SRC").map(PathBuf::from).unwrap_or_else(|| {
        println!("cargo:rerun-if-env-changed=CARGO_MANIFEST_DIR");
        let manifest_dir =
            PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
        manifest_dir.join("..").join("..").join("third-party").join("opus-1.5.2")
    });
    println!("cargo:rerun-if-env-changed=LARP_OPUS_SRC");
    println!("cargo:rerun-if-env-changed=LARP_OPUS_CC");
    println!("cargo:rerun-if-changed={}", root.display());
    if !root.join("include").join("opus.h").exists() {
        panic!("libopus: no sources at {} (set LARP_OPUS_SRC)", root.display());
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let x86 = arch == "x86_64";

    let mut common: Vec<PathBuf> = Vec::new();
    common.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES"));
    common.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES"));
    common.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES_FLOAT"));
    common.extend(listed(&root, "opus_sources.mk", "OPUS_SOURCES"));
    common.extend(listed(&root, "opus_sources.mk", "OPUS_SOURCES_FLOAT"));
    let mut avx2: Vec<PathBuf> = Vec::new();
    let mut sse41: Vec<PathBuf> = Vec::new();
    if x86 {
        common.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES_X86_RTCD"));
        common.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES_SSE"));
        common.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES_SSE2"));
        common.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES_X86_RTCD"));
        sse41.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES_SSE4_1"));
        sse41.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES_SSE4_1"));
        avx2.extend(listed(&root, "celt_sources.mk", "CELT_SOURCES_AVX2"));
        avx2.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES_AVX2"));
        avx2.extend(listed(&root, "silk_sources.mk", "SILK_SOURCES_FLOAT_AVX2"));
    }
    let release = matches!(std::env::var("PROFILE").as_deref(), Ok("release" | "fast-rel"));
    if x86 && msvc {
        add_cpu_probe(&mut common);
        if release {
            add_mdct_dispatch(&mut common, &mut avx2);
        }
    }
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let root_canon = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let out_canon = std::fs::canonicalize(&out_dir).unwrap_or_else(|_| out_dir.clone());
    let strip_verbatim = |p: &Path| -> String {
        let s = p.display().to_string();
        s.strip_prefix(r"\\?\").unwrap_or(&s).to_owned()
    };
    let cc = msvc.then(clang).flatten();
    let setup = |b: &mut cc::Build| {
        if let Some(cc) = &cc {
            b.compiler(cc);
        }
        b.include(root.join("include"))
            .include(&root)
            .include(root.join("celt"))
            .include(root.join("silk"))
            .include(root.join("silk").join("float"))
            .include(root.join("src"))
            .define("OPUS_BUILD", None)
            .define("USE_ALLOCA", None)
            .define("HAVE_LRINTF", None)
            .define("HAVE_LRINT", None)
            .warnings(false)
            .opt_level(3);
        // Scrub local developer workspace paths from `libopus` C assert / `__FILE__`
        // strings (`W11E++-2`) so zero `C:\Users\...` paths leak into release binaries.
        if msvc && !b.get_compiler().is_like_clang_cl() {
            for prefix in [
                strip_verbatim(&root),
                strip_verbatim(&root_canon),
                strip_verbatim(&out_dir),
                strip_verbatim(&out_canon),
            ] {
                if !prefix.is_empty() {
                    b.flag_if_supported(format!("/d1trimfile:{prefix}"));
                }
            }
        } else {
            for (prefix, mapped) in [
                (strip_verbatim(&root), "opus"),
                (strip_verbatim(&root_canon), "opus"),
                (strip_verbatim(&out_dir), "opus-gen"),
                (strip_verbatim(&out_canon), "opus-gen"),
            ] {
                if !prefix.is_empty() {
                    b.flag_if_supported(format!("-ffile-prefix-map={prefix}={mapped}"));
                    b.flag_if_supported(format!("-fmacro-prefix-map={prefix}={mapped}"));
                }
            }
        }
        if !release {
            b.define("ENABLE_HARDENING", None);
        }
        if x86 && msvc {
            // Workspace `.cargo/config.toml` sets `target-cpu=x86-64-v3` on Windows x64 MSVC,
            // so AVX2/BMI2/FMA is available across all Opus TUs (incl. SILK & resampler).
            // Mirror `crates/larp-deflate/build.rs` with `/arch:AVX2` + `/Ob3` + `/Gw` + `/Gy`,
            // keeping reference float math in release builds.
            b.flag("/arch:AVX2")
                .flag_if_supported("/Ob3")
                .flag_if_supported("/Gw")
                .flag_if_supported("/Gy");
            if release {
                if b.get_compiler().is_like_clang_cl() {
                    b.flag("/clang:-ffp-contract=off");
                } else {
                    b.flag("/fp:precise");
                }
            }
        }
        if x86 {
            b.define("OPUS_HAVE_RTCD", None)
                .define("CPU_INFO_BY_C", None)
                .define("OPUS_X86_MAY_HAVE_SSE", None)
                .define("OPUS_X86_MAY_HAVE_SSE2", None)
                .define("OPUS_X86_PRESUME_SSE", None)
                .define("OPUS_X86_PRESUME_SSE2", None)
                .define("OPUS_X86_MAY_HAVE_SSE4_1", None)
                .define("OPUS_X86_MAY_HAVE_AVX2", None);
        }
    };
    // SSE4.1: MSVC compiles the intrinsics with no flag (they run only where the processor has them, by the run-time
    // check); other compilers need `-msse4.1`, on those files only.
    if !sse41.is_empty() {
        if msvc {
            common.extend(sse41);
        } else {
            let mut b = cc::Build::new();
            setup(&mut b);
            b.flag("-msse4.1").files(&sse41).compile("larp_opus_sse41");
        }
    }
    if !avx2.is_empty() {
        let mut b = cc::Build::new();
        setup(&mut b);
        if !msvc {
            b.flag("-mavx2").flag("-mfma").flag("-mavx");
        }
        b.files(&avx2).compile("larp_opus_avx2");
    }
    let mut b = cc::Build::new();
    setup(&mut b);
    b.files(&common).compile("larp_opus");
}

/// Wraps `opus_select_arch()` in `OUT_DIR` to verify `OSXSAVE` and `XCR0 & 6`
/// before returning arch 4 (AVX2 + FMA). Upstream `libopus 1.5.2` omits both
/// checks (adapted from `skuza-oss/vodka` `2b49376`, GPL-3.0-or-later).
fn add_cpu_probe(common: &mut Vec<PathBuf>) {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let probe = out.join("cpu_probe.c");
    std::fs::write(
        &probe,
        r#"
#define opus_select_arch larp_cpu_arch
#include "celt/x86/x86cpu.c"
#undef opus_select_arch
int opus_select_arch(void) {
    int arch = larp_cpu_arch();
    if (arch == 4) {
        int regs[4];
        __cpuid(regs, 1);
        if (!(regs[2] & (1 << 27)) || (_xgetbv(0) & 6) != 6)
            return 3;
    }
    return arch;
}
"#,
    )
    .expect("libopus: write cpu_probe.c");
    common.retain(|src| !src.ends_with("celt/x86/x86cpu.c"));
    common.push(probe);
}

/// Adds a release-only runtime AVX2 dispatch for `clt_mdct_backward_c` in
/// `OUT_DIR` (adapted from `skuza-oss/vodka` `2b49376`, GPL-3.0-or-later).
fn add_mdct_dispatch(common: &mut Vec<PathBuf>, avx2: &mut Vec<PathBuf>) {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let dispatch = out.join("mdct_dispatch.c");
    std::fs::write(
        &dispatch,
        r#"
#define clt_mdct_backward_c larp_mdct_base
#include "celt/mdct.c"
#undef clt_mdct_backward_c
#define ARGS const mdct_lookup *l, kiss_fft_scalar *in, kiss_fft_scalar *out, \
             const opus_val16 *window, int overlap, int shift, int stride, int arch
void larp_mdct_avx2(ARGS);
void clt_mdct_backward_c(ARGS) {
    if (arch == 4)
        larp_mdct_avx2(l, in, out, window, overlap, shift, stride, arch);
    else
        larp_mdct_base(l, in, out, window, overlap, shift, stride, arch);
}
"#,
    )
    .expect("libopus: write mdct_dispatch.c");
    common.retain(|src| !src.ends_with("celt/mdct.c"));
    common.push(dispatch);

    let transform = out.join("mdct_avx2.c");
    std::fs::write(
        &transform,
        r#"
#define clt_mdct_backward_c larp_mdct_avx2
#define clt_mdct_forward_c larp_mdct_forward_avx2
#define opus_fft_impl larp_fft_impl_avx2
#define opus_fft_c larp_fft_avx2
#define opus_ifft_c larp_ifft_avx2
#include "celt/kiss_fft.c"
#include "celt/mdct.c"
"#,
    )
    .expect("libopus: write mdct_avx2.c");
    avx2.push(transform);
}
