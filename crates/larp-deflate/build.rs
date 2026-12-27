//! Builds libdeflate's decompression (Eric Biggers, MIT; its COPYING beside its sources) from the source folder
//! `LARP_DEFLATE_SRC` names, by default `third-party/libdeflate-1.27` of this workspace: the DEFLATE
//! and zlib decompressors, Adler-32, its utilities and its processors' feature detection (x86 and ARM; the fast paths
//! are chosen at run time, so one binary suits every processor). No compression, no gzip, no CRC-32.
//!
//! Prefers `clang-cl` when available (`LARP_DEFLATE_CC` overrides, else `clang-cl` on `PATH`, else
//! the toolchain's default C compiler — libdeflate's decoder is tuned for clang/gcc; `119-tempo c8dd90d`).

use std::path::PathBuf;
use std::process::Command;

fn clang() -> Option<PathBuf> {
    if let Some(named) = std::env::var_os("LARP_DEFLATE_CC") {
        let p = PathBuf::from(named);
        return (!p.as_os_str().is_empty()).then_some(p);
    }
    Command::new("clang-cl")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
        .then(|| PathBuf::from("clang-cl"))
}

fn main() {
    let root = std::env::var_os("LARP_DEFLATE_SRC").map(PathBuf::from).unwrap_or_else(|| {
        println!("cargo:rerun-if-env-changed=CARGO_MANIFEST_DIR");
        let manifest_dir =
            PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
        manifest_dir.join("..").join("..").join("third-party").join("libdeflate-1.27")
    });
    println!("cargo:rerun-if-env-changed=LARP_DEFLATE_SRC");
    println!("cargo:rerun-if-env-changed=LARP_DEFLATE_CC");
    println!("cargo:rerun-if-changed={}", root.display());
    if !root.join("libdeflate.h").exists() {
        panic!("libdeflate: no sources at {} (set LARP_DEFLATE_SRC)", root.display());
    }
    let lib = root.join("lib");
    let mut build = cc::Build::new();
    if let Some(cc) = clang() {
        build.compiler(cc);
    }
    build
        .include(&root)
        // (Its atomics, `stdatomic.h`, need C11: `/std:c11` under MSVC.)
        .std("c11")
        .files([
            lib.join("utils.c"),
            lib.join("x86").join("cpu_features.c"),
            lib.join("arm").join("cpu_features.c"),
            lib.join("deflate_decompress.c"),
            lib.join("zlib_decompress.c"),
            lib.join("adler32.c"),
        ])
        .warnings(false)
        .opt_level(3);
    // MSVC leaves `_target_attribute("bmi2,bmi,lzcnt,ssse3")` empty unless
    // `/arch:AVX2` is passed, disabling BMI2 `shrx`/VEX in `deflate_decompress_bmi2`.
    // `/Ob3` enables more aggressive inlining for `decompress_fastloop_unchecked_bmi2`;
    // `/Gw` and `/Gy` emit per-item COMDATs for clean static-lib dead-stripping.
    if build.get_compiler().is_like_msvc() {
        build
            .flag_if_supported("/arch:AVX2")
            .flag_if_supported("/Ob3")
            .flag_if_supported("/Gw")
            .flag_if_supported("/Gy");
    }
    build.compile("larp_deflate");
}
