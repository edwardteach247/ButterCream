//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, the plain-C SEH compiler guard (`d3d12ma/seh_guard.c`) for `pipeline/blobs.rs`,
//! and Mangrove's native compute programs (`shaders/native/*.hlsl`) into `OUT_DIR/native_programs.rs`,
//! plus batched RT megakernels (`src/rt/megakernel/*.hlsl`) into `OUT_DIR/rt_megakernels.rs`
//! and optional Work Graphs (`src/host/workgraphs.hlsl`) into `OUT_DIR/workgraphs_dxil.rs`.
//! Only a Windows target has D3D12.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[path = "../larp-shader/src_hash.rs"]
mod src_hash;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(larp_pgo_gen)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=d3d12ma");
    println!("cargo:rerun-if-changed=../larp-shader/src_hash.rs");
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let root = here
        .parent()
        .and_then(Path::parent)
        .expect("larp-gpu workspace root")
        .to_path_buf();
    emit_bc_version(&root);
    emit_pipeline_fingerprint(&here, &root);
    natives(&root);
    fgcar_passes(&here);
    rt_megakernels(&here);
    workgraphs_dxil(&here);
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        // Prevent crash at MSVCP140+0x12f70 when larp.exe runs beside the game's
        // older MSVCP140.dll (14.29), whose _Mtx_lock reads null on a constexpr mutex.
        .define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None)
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");
    // Plain C (no .cpp(true)): MSVC __try/__except cannot mix with /EHsc.
    cc::Build::new()
        .file("d3d12ma/seh_guard.c")
        .warnings(false)
        .compile("larp_seh_guard");
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}

fn write_if_changed(path: &Path, content: &str, label: &str) {
    if std::fs::read_to_string(path).ok().as_deref() != Some(content) {
        std::fs::write(path, content).expect(label);
    }
}

fn verify_signed_dxbc(bytes: &[u8], label: &str, compiler: &Path) -> Result<(), String> {
    if bytes.get(..4) != Some(b"DXBC") {
        return Err(format!("{label}: not a DXBC container"));
    }
    if bytes.len() < 28 || bytes[4..20].iter().all(|&b| b == 0) {
        return Err(format!(
            "{label}: unsigned (zero checksum): no dxil.dll beside {}",
            compiler.display()
        ));
    }
    Ok(())
}

fn hlsl_uses_native_16bit(source: &str) -> bool {
    (source.contains("uint16_t") || source.contains("int16_t") || source.contains("float16_t"))
        && !source.contains("min16")
}

/// DC-NATIVE-1..3: compiles `shaders/native/<hash>.compute.hlsl` variants for both
/// view-heap sizes in parallel (with mtime caching) into `OUT_DIR/native/`, and emits
/// `OUT_DIR/native_programs.rs` (`PROGRAMS: &[(&str, &str, u32, &[u8])]`).
fn natives(root: &Path) {
    const VARIANTS: [(&str, &[&str]); 6] = [
        ("fused", &[]),
        ("exact", &["NATIVE_EXACT"]),
        ("check", &["NATIVE_CHECK"]),
        ("check-exact", &["NATIVE_CHECK", "NATIVE_EXACT"]),
        ("compare", &["NATIVE_COMPARE", "NATIVE_TOL=8u"]),
        ("compare-exact", &["NATIVE_COMPARE", "NATIVE_TOL=0u"]),
    ];
    const TEXEL_VARIANTS: [(&str, &[&str]); 4] = [
        ("fused", &[]),
        ("exact", &["NATIVE_EXACT"]),
        ("check", &["NATIVE_CHECK"]),
        ("check-exact", &["NATIVE_CHECK", "NATIVE_EXACT"]),
    ];
    const GRAPHICS_VARIANTS: [(&str, &[&str]); 2] = [("fused", &[]), ("exact", &["NATIVE_EXACT"])];
    const HEAPS: [u32; 2] = [1_000_000, 2_097_152];

    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let table = out.join("native_programs.rs");
    let src = root.join("shaders").join("native");
    let check_hdr = src.join("native_check.hlsli");
    let heap_hdr = root.join("shaders").join("replace").join("view_heap_layout.hlsli");
    if src.is_dir() {
        println!("cargo:rerun-if-changed={}", src.display());
    }
    if check_hdr.is_file() {
        println!("cargo:rerun-if-changed={}", check_hdr.display());
    }
    if heap_hdr.is_file() {
        println!("cargo:rerun-if-changed={}", heap_hdr.display());
    }
    println!("cargo:rerun-if-env-changed=DXC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        std::fs::write(&table, "pub(crate) static PROGRAMS: &[(&str, &str, u32, &[u8])] = &[];\n").expect("native table");
        return;
    }
    let dir = out.join("native");
    std::fs::create_dir_all(&dir).expect("OUT_DIR/native");
    let mut names: Vec<PathBuf> = std::fs::read_dir(&src)
        .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "hlsl")).collect())
        .unwrap_or_default();
    names.sort();

    let hdr_mtime = [mtime(&check_hdr), mtime(&heap_hdr)].into_iter().flatten().max();

    struct Job {
        hash: String,
        variant: &'static str,
        heap: u32,
        target: &'static str,
        path: PathBuf,
        to: PathBuf,
        gis: bool,
        defines: Vec<&'static str>,
    }

    let mut jobs = Vec::new();
    for path in &names {
        println!("cargo:rerun-if-changed={}", path.display());
        let stem = path.file_stem().and_then(|s| s.to_str()).expect("a native source's name");
        let (hash, stage) = stem.split_once('.').expect("<hash>.compute.hlsl");
        let target = match stage {
            "compute" => "cs_6_6",
            "pixel" => "ps_6_6",
            "mesh" => "ms_6_6",
            _ => "",
        };
        assert!(
            !target.is_empty() && hash.len() == 16,
            "{}: native programs are <16 hex>.<compute|pixel|mesh>.hlsl",
            path.display()
        );
        let src_text = std::fs::read_to_string(path).unwrap_or_default();
        let variants: &[(&str, &[&str])] = if stage != "compute" {
            &GRAPHICS_VARIANTS
        } else if src_text.contains("// native: texel-check") {
            &TEXEL_VARIANTS
        } else {
            &VARIANTS
        };
        let prepass: &[(&str, &[&str])] =
            if stage == "compute" && src_text.contains("// native: prepass") {
                &[("prepass", &["NATIVE_PREPASS"])]
            } else {
                &[]
            };
        let all_gis = src_text.contains("// native: all-gis");
        let exact_gis = src_text.contains("// native: exact-gis");
        let need_mtime = [mtime(path), hdr_mtime].into_iter().flatten().max();
        for &(variant, defines) in variants.iter().chain(prepass) {
            for heap in HEAPS {
                let to = dir.join(format!("{hash}-{variant}-{heap}.dxil"));
                let fresh = mtime(&to).is_some_and(|out_t| {
                    std::fs::metadata(&to).is_ok_and(|m| m.len() > 0)
                        && need_mtime.is_none_or(|src_t| out_t >= src_t)
                });
                let gis = all_gis || (exact_gis && defines.contains(&"NATIVE_EXACT"));
                jobs.push((
                    fresh,
                    Job {
                        hash: hash.to_owned(),
                        variant,
                        heap,
                        target,
                        path: path.clone(),
                        to,
                        gis,
                        defines: defines.to_vec(),
                    },
                ));
            }
        }
    }

    let to_build: Vec<&Job> = jobs.iter().filter(|(fresh, _)| !*fresh).map(|(_, j)| j).collect();
    if !to_build.is_empty() {
        let dxc = native_dxc();
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(to_build.len()).max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(job) = to_build.get(idx) else { break };
                        let mut command = std::process::Command::new(&dxc);
                        command.args([
                            "-nologo",
                            "-T",
                            job.target,
                            "-E",
                            "main",
                            "-HV",
                            "2021",
                            "-enable-16bit-types",
                            "-O3",
                            "-Qstrip_reflect",
                            "-Qstrip_debug",
                        ]);
                        if job.gis {
                            command.arg("-Gis");
                        }
                        command.arg(format!("-DLARP_VIEW_HEAP_SIZE={}u", job.heap));
                        for d in &job.defines {
                            command.arg(format!("-D{d}"));
                        }
                        let run = command
                            .arg(&job.path)
                            .arg("-Fo")
                            .arg(&job.to)
                            .output()
                            .unwrap_or_else(|e| {
                                panic!("dxc ({}) did not start: {e}; name it in DXC", dxc.display())
                            });
                        assert!(
                            run.status.success(),
                            "{} ({}, {}):\n{}",
                            job.path.display(),
                            job.variant,
                            job.heap,
                            String::from_utf8_lossy(&run.stderr)
                        );
                    }
                });
            }
        });
    }

    let mut text = String::from("pub(crate) static PROGRAMS: &[(&str, &str, u32, &[u8])] = &[\n");
    for (_, job) in &jobs {
        text.push_str(&format!(
            "    ({:?}, {:?}, {}, include_bytes!({:?})),\n",
            job.hash,
            job.variant,
            job.heap,
            job.to.display().to_string()
        ));
    }
    text.push_str("];\n");
    std::fs::write(&table, text).expect("native table");
}

/// Compiles the 4 patched FidelityFX SDK v2.4.0 (MIT) frame-interpolation passes
/// swapped by `src/fgcar/swap.rs` (`39-larp-amd`) into `OUT_DIR` with mtime caching.
/// 0% impact on core `larp-shader` cache.
fn fgcar_passes(here: &Path) {
    const PASSES: [(&str, &str, Option<&str>); 4] = [
        ("disocclusion.dxil", "disocclusion_mask_pass", None),
        (
            "disocclusion-inverted.dxil",
            "disocclusion_mask_pass",
            Some("FFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH=1"),
        ),
        ("interpolation.dxil", "pass", None),
        ("interpolation-no-edge.dxil", "pass", Some("LARP_NO_EDGE_FADE=1")),
    ];
    let ffx_root = here.join("ffx");
    let fsr3 = ffx_root.join("Kits/FidelityFX/framegeneration/fsr3");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=ffx");
    println!("cargo:rerun-if-env-changed=DXC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        for &(name, _, _) in &PASSES {
            let to = out.join(name);
            if !to.is_file() {
                std::fs::write(&to, b"").expect("fgcar placeholder");
            }
        }
        return;
    }
    fn max_mtime(dir: &Path) -> Option<SystemTime> {
        let mut latest = None;
        let Ok(rd) = std::fs::read_dir(dir) else { return None };
        for entry in rd.flatten() {
            let p = entry.path();
            let t = if p.is_dir() { max_mtime(&p) } else { mtime(&p) };
            latest = [latest, t].into_iter().flatten().max();
        }
        latest
    }
    let src_mtime = max_mtime(&ffx_root);
    let to_build: Vec<_> = PASSES
        .iter()
        .filter(|&&(name, _, _)| {
            let to = out.join(name);
            let fresh = mtime(&to).is_some_and(|out_t| {
                std::fs::metadata(&to).is_ok_and(|m| m.len() >= 28)
                    && src_mtime.is_none_or(|src_t| out_t >= src_t)
            });
            !fresh
        })
        .copied()
        .collect();
    if to_build.is_empty() {
        return;
    }
    let compiler = native_dxc();
    let failed: Vec<String> = std::thread::scope(|scope| {
        let jobs: Vec<_> = to_build
            .into_iter()
            .map(|(name, shader, define)| {
                let (fsr3, to, compiler) = (&fsr3, out.join(name), &compiler);
                scope.spawn(move || {
                    let mut command = std::process::Command::new(compiler);
                    command.args([
                        "-nologo",
                        "-T",
                        "cs_6_2",
                        "-E",
                        "CS",
                        "-O3",
                        "-HV",
                        "2018",
                        "-Qstrip_rootsignature",
                        "-DFFX_GPU=1",
                        "-DFFX_HLSL=1",
                        "-DFFX_HALF=0",
                    ]);
                    if let Some(define) = define {
                        command.arg(format!("-D{define}"));
                    }
                    let run = command
                        .arg("-I")
                        .arg(fsr3.join("include/gpu"))
                        .arg("-Fo")
                        .arg(&to)
                        .arg(fsr3.join(format!("internal/shaders/ffx_frameinterpolation_{shader}.hlsl")))
                        .output()
                        .map_err(|e| format!("{name}: dxc ({}) did not start: {e}", compiler.display()))?;
                    if !run.status.success() {
                        return Err(format!("{name}:\n{}", String::from_utf8_lossy(&run.stderr)));
                    }
                    let bytes = std::fs::read(&to).map_err(|e| format!("{name}: {e}"))?;
                    if bytes.get(..4) != Some(b"DXBC") {
                        return Err(format!("{name}: not a DXBC container"));
                    }
                    if bytes.len() < 20 || bytes[4..20].iter().all(|&b| b == 0) {
                        return Err(format!(
                            "{name}: unsigned (zero checksum): no dxil.dll beside {}",
                            compiler.display()
                        ));
                    }
                    Ok(())
                })
            })
            .collect();
        jobs.into_iter().filter_map(|j| j.join().unwrap().err()).collect()
    });
    assert!(failed.is_empty(), "fgcar frame-interpolation passes:\n{}", failed.join("\n"));
}

/// `V4-D2`: compiles the batched RT input-prep megakernels (`src/rt/megakernel/*.hlsl`)
/// to SM 6.6 DXIL (`cs_6_6`) with mtime caching into `OUT_DIR/rt_megakernel/` and emits
/// `OUT_DIR/rt_megakernels.rs` (zero runtime `dxc.exe` / FXC `cs_5_1` dependency).
fn rt_megakernels(here: &Path) {
    const KERNELS: [(&str, &str, &str, &str); 3] = [
        ("DECODE_MEGA_DXIL", "src/rt/megakernel/decode.hlsl", "main", "decode.dxil"),
        ("POSITIONS_MEGA_DXIL", "src/rt/megakernel/positions.hlsl", "main", "positions.dxil"),
        ("TRIANGLES_MEGA_DXIL", "src/rt/megakernel/triangles.hlsl", "main", "triangles.dxil"),
    ];
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let table = out.join("rt_megakernels.rs");
    for &(_, rel_hlsl, _, _) in &KERNELS {
        println!("cargo:rerun-if-changed={}", here.join(rel_hlsl).display());
    }
    println!("cargo:rerun-if-env-changed=DXC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        let mut text = String::new();
        for &(const_name, _, _, _) in &KERNELS {
            text.push_str(&format!("const {const_name}: &[u8] = &[];\n"));
        }
        write_if_changed(&table, &text, "rt_megakernels table");
        return;
    }
    let dir = out.join("rt_megakernel");
    std::fs::create_dir_all(&dir).expect("OUT_DIR/rt_megakernel");
    let build_mtime = mtime(&here.join("build.rs"));
    let to_build: Vec<_> = KERNELS
        .iter()
        .filter(|&&(_, rel_hlsl, _, out_name)| {
            let src = here.join(rel_hlsl);
            let to = dir.join(out_name);
            let need_mtime = [mtime(&src), build_mtime].into_iter().flatten().max();
            let fresh = mtime(&to).is_some_and(|out_t| {
                std::fs::metadata(&to).is_ok_and(|m| m.len() >= 28)
                    && need_mtime.is_none_or(|src_t| out_t >= src_t)
            });
            !fresh
        })
        .copied()
        .collect();
    if !to_build.is_empty() {
        let compiler = native_dxc();
        let failed: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = to_build
                .into_iter()
                .map(|(_, rel_hlsl, entry, out_name)| {
                    let (to, compiler) = (dir.join(out_name), &compiler);
                    scope.spawn(move || {
                        let src = here.join(rel_hlsl);
                        let source = std::fs::read_to_string(&src)
                            .map_err(|e| format!("{rel_hlsl}: {e}"))?;
                        let part = to.with_extension("dxil.part");
                        let mut command = std::process::Command::new(compiler);
                        command.current_dir(here).args([
                            "-nologo",
                            "-T",
                            "cs_6_6",
                            "-E",
                            entry,
                            "-HV",
                            "2021",
                            "-O3",
                            "-Qstrip_reflect",
                            "-Qstrip_debug",
                        ]);
                        if hlsl_uses_native_16bit(&source) {
                            command.arg("-enable-16bit-types");
                        }
                        let run = command
                            .arg(rel_hlsl)
                            .arg("-Fo")
                            .arg(&part)
                            .output()
                            .map_err(|e| {
                                format!("{rel_hlsl}: dxc ({}) did not start: {e}; name it in DXC", compiler.display())
                            })?;
                        if !run.status.success() {
                            let _ = std::fs::remove_file(&part);
                            let stderr = String::from_utf8_lossy(&run.stderr);
                            let stdout = String::from_utf8_lossy(&run.stdout);
                            let detail = if stderr.trim().is_empty() { stdout } else { stderr };
                            return Err(format!("{rel_hlsl} ({entry}):\n{detail}"));
                        }
                        let bytes = std::fs::read(&part).map_err(|e| format!("{out_name}: {e}"))?;
                        if let Err(err) = verify_signed_dxbc(&bytes, out_name, compiler) {
                            let _ = std::fs::remove_file(&part);
                            return Err(err);
                        }
                        std::fs::rename(&part, &to).map_err(|e| format!("{out_name}: {e}"))?;
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().unwrap().err()).collect()
        });
        assert!(failed.is_empty(), "rt megakernels:\n{}", failed.join("\n"));
    }
    let mut text = String::new();
    for &(const_name, _, _, out_name) in &KERNELS {
        text.push_str(&format!(
            "const {const_name}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/rt_megakernel/{out_name}\"));\n"
        ));
    }
    write_if_changed(&table, &text, "rt_megakernels table");
}

fn parse_sdk_version(name: &str) -> Option<[u32; 4]> {
    let mut parts = name.split('.');
    let ver = [
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    ];
    parts.next().is_none().then_some(ver)
}

fn supports_lib_6_8(dxc: &Path, probe_dir: &Path) -> bool {
    const PROBE_HLSL: &str = "struct R { uint3 g : SV_DispatchGrid; };\n\
[Shader(\"node\")]\n\
[NodeLaunch(\"broadcasting\")]\n\
[NodeMaxDispatchGrid(1, 1, 1)]\n\
[NumThreads(1, 1, 1)]\n\
void main(DispatchNodeInputRecord<R> input) {}\n";
    let pid = std::process::id();
    let probe = probe_dir.join(format!("probe_lib_6_8_{pid}.hlsl"));
    let out = probe_dir.join(format!("probe_lib_6_8_{pid}.dxil"));
    if std::fs::write(&probe, PROBE_HLSL).is_err() {
        return false;
    }
    let ok = std::process::Command::new(dxc)
        .args([
            "-nologo",
            "-T",
            "lib_6_8",
            "-HV",
            "2021",
            "-Qstrip_reflect",
            "-Qstrip_debug",
        ])
        .arg(&probe)
        .arg("-Fo")
        .arg(&out)
        .output()
        .is_ok_and(|run| run.status.success())
        && std::fs::read(&out).is_ok_and(|bytes| verify_signed_dxbc(&bytes, "probe_lib_6_8.dxil", dxc).is_ok());
    let _ = std::fs::remove_file(&probe);
    let _ = std::fs::remove_file(&out);
    ok
}

fn find_dxc_lib_6_8(probe_dir: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut push_unique = |cand: PathBuf| {
        if !candidates.contains(&cand) {
            candidates.push(cand);
        }
    };
    for var in ["DXC_6_8", "DXC_6_9"] {
        if let Some(p) = std::env::var_os(var)
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
        {
            push_unique(p);
        }
    }
    push_unique(native_dxc());
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|d| !d.is_empty()) {
        let preview = PathBuf::from(local).join(r"dilih\sm610-preview\dxc\bin\x64\dxc.exe");
        if preview.is_file() {
            push_unique(preview);
        }
    }
    let mut kits: Vec<([u32; 4], PathBuf)> = Vec::new();
    for root in [
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ] {
        for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
            let Some(name) = entry.file_name().into_string().ok() else { continue };
            let Some(ver) = parse_sdk_version(&name) else { continue };
            if ver < [10, 0, 26100, 0] {
                continue;
            }
            let exe = entry.path().join("x64").join("dxc.exe");
            if exe.is_file() {
                kits.push((ver, exe));
            }
        }
    }
    kits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, exe) in kits {
        push_unique(exe);
    }
    candidates.into_iter().find(|cand| supports_lib_6_8(cand, probe_dir))
}

/// `V4-D2`: compiles `src/host/workgraphs.hlsl` (when present) to SM 6.8 Work Graphs
/// DXIL library (`lib_6_8`) with mtime caching into `OUT_DIR/workgraphs/workgraphs_6_8.dxil`
/// and always emits `OUT_DIR/workgraphs_dxil.rs`.
fn workgraphs_dxil(here: &Path) {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let table = out.join("workgraphs_dxil.rs");
    let wg = here.join("src").join("host").join("workgraphs.hlsl");
    println!("cargo:rerun-if-changed={}", wg.display());
    println!("cargo:rerun-if-env-changed=DXC_6_8");
    println!("cargo:rerun-if-env-changed=DXC_6_9");
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=LOCALAPPDATA");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") || !wg.is_file() {
        write_if_changed(
            &table,
            "pub(crate) const PRECOMPILED_LIB_6_8: Option<&[u8]> = None;\n",
            "workgraphs_dxil table",
        );
        return;
    }
    let dir = out.join("workgraphs");
    std::fs::create_dir_all(&dir).expect("OUT_DIR/workgraphs");
    let to = dir.join("workgraphs_6_8.dxil");
    let need_mtime = [mtime(&wg), mtime(&here.join("build.rs"))].into_iter().flatten().max();
    let fresh = mtime(&to).is_some_and(|out_t| {
        std::fs::metadata(&to).is_ok_and(|m| m.len() >= 28)
            && need_mtime.is_none_or(|src_t| out_t >= src_t)
    });
    if !fresh {
        let Some(compiler) = find_dxc_lib_6_8(&dir) else {
            println!(
                "cargo:warning=No lib_6_8-capable DXC found (DXC_6_8, DXC_6_9, DXC, sm610-preview, or Windows Kits 10.0.26100.0+); skipping precompiled Work Graphs lib_6_8 DXIL"
            );
            write_if_changed(
                &table,
                "pub(crate) const PRECOMPILED_LIB_6_8: Option<&[u8]> = None;\n",
                "workgraphs_dxil table",
            );
            return;
        };
        let source = std::fs::read_to_string(&wg)
            .unwrap_or_else(|e| panic!("src/host/workgraphs.hlsl: {e}"));
        let part = to.with_extension("dxil.part");
        let mut command = std::process::Command::new(&compiler);
        command.current_dir(here).args([
            "-nologo",
            "-T",
            "lib_6_8",
            "-HV",
            "2021",
            "-O3",
            "-Qstrip_reflect",
            "-Qstrip_debug",
        ]);
        if hlsl_uses_native_16bit(&source) {
            command.arg("-enable-16bit-types");
        }
        let run = command
            .arg("src/host/workgraphs.hlsl")
            .arg("-Fo")
            .arg(&part)
            .output()
            .unwrap_or_else(|e| {
                panic!(
                    "src/host/workgraphs.hlsl: dxc ({}) did not start: {e}",
                    compiler.display()
                )
            });
        if !run.status.success() {
            let _ = std::fs::remove_file(&part);
            let stderr = String::from_utf8_lossy(&run.stderr);
            let stdout = String::from_utf8_lossy(&run.stdout);
            let detail = if stderr.trim().is_empty() { stdout } else { stderr };
            panic!("src/host/workgraphs.hlsl (lib_6_8):\n{detail}");
        }
        let bytes = std::fs::read(&part).expect("read workgraphs_6_8.dxil.part");
        if let Err(err) = verify_signed_dxbc(&bytes, "workgraphs_6_8.dxil", &compiler) {
            let _ = std::fs::remove_file(&part);
            panic!("{err}");
        }
        std::fs::rename(&part, &to).expect("rename workgraphs_6_8.dxil");
    }
    write_if_changed(
        &table,
        "pub(crate) const PRECOMPILED_LIB_6_8: Option<&[u8]> = Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/workgraphs/workgraphs_6_8.dxil\")));\n",
        "workgraphs_dxil table",
    );
}

/// dxc: `DXC`, else the newest of the Windows Kits, else `dxc` on PATH.
fn native_dxc() -> PathBuf {
    if let Some(d) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return d.into();
    }
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|v| v.path().join("x64").join("dxc.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().unwrap_or_else(|| "dxc".into())
}

fn collect_rs_files(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, root, out);
        } else if path.extension().is_some_and(|e| e == "rs")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_path_buf());
        }
    }
}

/// Parses `larp_shader::sources()` from `crates/larp-shader/src/lib.rs` so
/// `LARP_PIPELINE_SOURCES` tracks only core translator sources (excluding
/// `SCOPED_SOURCES`, `emit/by_hash/`, `emit/sites/`, and `emit/amd.rs`, which
/// are already verified per pipeline by `entry_scope_for` / `rules_for` and
/// `translation_settings_for`).
fn shader_core_sources(root: &Path) -> Vec<PathBuf> {
    let lib_path = root.join("crates").join("larp-shader").join("src").join("lib.rs");
    println!("cargo:rerun-if-changed={}", lib_path.display());
    let lib = std::fs::read_to_string(&lib_path).expect("larp-shader src/lib.rs");
    let start = lib.find("pub fn sources()").expect("larp_shader::sources() in src/lib.rs");
    let body = &lib[start..];
    let end = body.find("\n}").expect("end of larp_shader::sources()");
    let files: Vec<PathBuf> = body[..end]
        .split("include_str!(\"")
        .skip(1)
        .map(|rest| {
            let name = &rest[..rest.find('"').expect("closing quote in larp_shader::sources()")];
            PathBuf::from("crates").join("larp-shader").join("src").join(name)
        })
        .collect();
    assert!(!files.is_empty(), "larp_shader::sources() returned empty list");
    files
}

/// Computes a deterministic BLAKE3 digest over the `Cargo.lock` dependency
/// closure reachable from `roots` (so unrelated crates such as UI/menu, audio,
/// or CLI dependencies never invalidate `warm-manifest-v2.bin`).
fn pipeline_lock_digest(lock_text: &str, roots: &[&str]) -> String {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    #[derive(Default)]
    struct Pkg {
        name: String,
        version: String,
        source: String,
        checksum: String,
        deps: Vec<String>,
    }

    fn parse_str_value(line: &str) -> Option<String> {
        let (_, rhs) = line.split_once('=')?;
        let trimmed = rhs.trim();
        let inner = trimmed.strip_prefix('"')?.strip_suffix('"')?;
        Some(inner.to_owned())
    }

    let mut pkgs: Vec<Pkg> = Vec::new();
    let mut cur: Option<Pkg> = None;
    let mut in_deps = false;
    for raw in lock_text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            if let Some(p) = cur.take() {
                pkgs.push(p);
            }
            cur = Some(Pkg::default());
            in_deps = false;
            continue;
        }
        let Some(p) = cur.as_mut() else { continue };
        if in_deps {
            if line == "]" {
                in_deps = false;
                continue;
            }
            if let Some(inner) = line.strip_prefix('"').and_then(|s| s.split('"').next())
                && !inner.is_empty()
            {
                p.deps.push(inner.to_owned());
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("name") && rest.trim_start().starts_with('=') {
            if let Some(v) = parse_str_value(line) {
                p.name = v;
            }
        } else if let Some(rest) = line.strip_prefix("version") && rest.trim_start().starts_with('=') {
            if let Some(v) = parse_str_value(line) {
                p.version = v;
            }
        } else if let Some(rest) = line.strip_prefix("source") && rest.trim_start().starts_with('=') {
            if let Some(v) = parse_str_value(line) {
                p.source = v;
            }
        } else if let Some(rest) = line.strip_prefix("checksum") && rest.trim_start().starts_with('=') {
            if let Some(v) = parse_str_value(line) {
                p.checksum = v;
            }
        } else if let Some(rest) = line.strip_prefix("dependencies") && rest.trim_start().starts_with('=') {
            if let Some(bracket) = rest.find('[') {
                let after = &rest[bracket + 1..];
                if let Some(close) = after.find(']') {
                    for part in after[..close].split(',') {
                        let t = part.trim();
                        if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
                            && !inner.is_empty()
                        {
                            p.deps.push(inner.to_owned());
                        }
                    }
                } else {
                    in_deps = true;
                }
            }
        }
    }
    if let Some(p) = cur.take() {
        pkgs.push(p);
    }

    let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, p) in pkgs.iter().enumerate() {
        by_name.entry(p.name.clone()).or_default().push(idx);
    }

    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    for &root_name in roots {
        if let Some(idxs) = by_name.get(root_name) {
            for &idx in idxs {
                if visited.insert(idx) {
                    queue.push_back(idx);
                }
            }
        }
    }
    while let Some(idx) = queue.pop_front() {
        let deps = pkgs[idx].deps.clone();
        for dep in deps {
            let mut parts = dep.split_whitespace();
            let Some(dep_name) = parts.next() else { continue };
            let dep_ver = parts.next();
            let Some(cands) = by_name.get(dep_name) else { continue };
            for &cand in cands {
                if dep_ver.is_none_or(|v| pkgs[cand].version == v) && visited.insert(cand) {
                    queue.push_back(cand);
                }
            }
        }
    }

    let mut entries: Vec<(&str, &str, &str, &str)> = visited
        .into_iter()
        .map(|i| {
            let p = &pkgs[i];
            (p.name.as_str(), p.version.as_str(), p.source.as_str(), p.checksum.as_str())
        })
        .collect();
    entries.sort_unstable();

    let mut h = blake3::Hasher::new();
    h.update(b"larp-pipeline-lock-v1\0");
    h.update(&(entries.len() as u64).to_le_bytes());
    for (name, ver, src, sum) in entries {
        for part in [name.as_bytes(), ver.as_bytes(), src.as_bytes(), sum.as_bytes()] {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
    }
    h.finalize().to_hex().to_string()
}

/// Emits deterministic build-time source-closure fingerprints (`LARP_PIPELINE_SOURCES`,
/// `LARP_PIPELINE_SOURCE_FILES`, `LARP_PIPELINE_LOCK_DIGEST`, `LARP_BUILD_CONFIG`,
/// `LARP_RUSTC_VERSION`) for `pipeline/manifest.rs` (`warm-manifest-v2.bin`).
/// Allows CPU/HLE/loader/UI/dependency edits and scoped/by_hash shader rule edits
/// to keep unaffected `warm-manifest-v2.bin` entries valid across builds.
fn emit_pipeline_fingerprint(here: &Path, root: &Path) {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTC");

    let rustc_bin = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let rustc_version = std::process::Command::new(&rustc_bin)
        .args(["--version", "--verbose"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join("; ")
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=LARP_RUSTC_VERSION={rustc_version}");

    // Build configuration that can affect pipeline/shader codegen (features, target,
    // target_feature, and any `--cfg` rustflags; intentionally excludes profile/opt-level/PGO
    // flags so switching between fast-rel / release / PGO preserves warm-manifest-v2.bin).
    let mut cfg_parts: Vec<String> = Vec::new();
    if let Ok(target) = std::env::var("TARGET") {
        cfg_parts.push(format!("target={target}"));
    }
    let mut features: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("CARGO_FEATURE_"))
        .map(|(k, _)| k)
        .collect();
    features.sort();
    for f in features {
        cfg_parts.push(f);
    }
    if let Ok(tf) = std::env::var("CARGO_CFG_TARGET_FEATURE") {
        let mut feats: Vec<&str> = tf.split(',').filter(|s| !s.is_empty()).collect();
        feats.sort_unstable();
        cfg_parts.push(format!("target_feature={}", feats.join(",")));
    }
    if let Ok(flags) = std::env::var("CARGO_ENCODED_RUSTFLAGS") {
        let mut cfgs: Vec<String> = Vec::new();
        let parts: Vec<&str> = flags.split('\x1f').collect();
        let mut i = 0;
        while i < parts.len() {
            if parts[i] == "--cfg" && i + 1 < parts.len() {
                cfgs.push(parts[i + 1].to_owned());
                i += 2;
                continue;
            } else if let Some(rest) = parts[i].strip_prefix("--cfg=") {
                cfgs.push(rest.to_owned());
            }
            i += 1;
        }
        cfgs.sort();
        if !cfgs.is_empty() {
            cfg_parts.push(format!("cfg={}", cfgs.join(",")));
        }
    }
    let build_config = cfg_parts.join("|");
    println!("cargo:rustc-env=LARP_BUILD_CONFIG={build_config}");

    let mut files: Vec<PathBuf> = Vec::new();
    collect_rs_files(&here.join("src").join("pipeline"), root, &mut files);
    collect_rs_files(&here.join("src").join("ambient"), root, &mut files);
    files.extend(shader_core_sources(root));

    const EXTRA_GPU_FILES: &[&str] = &[
        "src/pipeline.rs",
        "src/shader_cache.rs",
        "src/shader_replace.rs",
        "src/root.rs",
        "src/rootsize.rs",
        "src/sampler.rs",
        "src/descriptor.rs",
        "src/descriptor/host.rs",
        "src/postfx.rs",
        "src/native.rs",
        "src/ambient.rs",
        "src/hostcaps.rs",
        "src/vendor.rs",
        "src/cullfirst.rs",
        "src/gametaa.rs",
        "src/halves.rs",
    ];
    for rel_gpu in EXTRA_GPU_FILES {
        let full = here.join(rel_gpu);
        if full.is_file()
            && let Ok(rel) = full.strip_prefix(root)
        {
            files.push(rel.to_path_buf());
        }
    }
    files.sort();
    files.dedup();

    for rel in &files {
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }
    let lock_path = root.join("Cargo.lock");
    if lock_path.is_file() {
        println!("cargo:rerun-if-changed={}", lock_path.display());
    }

    let lock_digest = std::fs::read_to_string(&lock_path)
        .map(|text| pipeline_lock_digest(&text, &["larp-gpu", "larp-shader", "larp-pipeline"]))
        .unwrap_or_else(|_| "none".to_owned());

    let rust_digest = src_hash::digest(root, &files).expect("pipeline source closure digest");
    let mut final_hash = blake3::Hasher::new();
    final_hash.update(b"larp-pipeline-sources-v3\0");
    final_hash.update(rust_digest.as_bytes());
    final_hash.update(b"\0");
    final_hash.update(rustc_version.as_bytes());
    final_hash.update(b"\0lock\0");
    final_hash.update(lock_digest.as_bytes());
    let sources_hex = final_hash.finalize().to_hex().to_string();
    let file_list = files
        .iter()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .collect::<Vec<_>>()
        .join(";");
    println!("cargo:rustc-env=LARP_PIPELINE_LOCK_DIGEST={lock_digest}");
    println!("cargo:rustc-env=LARP_PIPELINE_SOURCES={sources_hex}");
    println!("cargo:rustc-env=LARP_PIPELINE_SOURCE_FILES={file_list}");
}

/// Emits `BC_VERSION` for UI branding (e.g. F9 overlay header `"ButterCream v6.11.1"`).
/// Reads `BC_VERSION` env var first (set by `finish-handoff.ps1` before tagging), else
/// `git describe --tags --abbrev=0`, else `git tag --sort=-v:refname`, else `CARGO_PKG_VERSION`.
/// Intentionally excluded from `LARP_PIPELINE_SOURCES` so version bumps never invalidate shaders.
fn emit_bc_version(root: &Path) {
    println!("cargo:rerun-if-env-changed=BC_VERSION");
    let git_out = |args: &[&str]| -> Option<String> {
        std::process::Command::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    if let Some(git_dir_raw) = git_out(&["rev-parse", "--git-dir"]) {
        let git_dir = PathBuf::from(&git_dir_raw);
        let head = if git_dir.is_absolute() {
            git_dir.join("HEAD")
        } else {
            root.join(&git_dir).join("HEAD")
        };
        if head.is_file() {
            println!("cargo:rerun-if-changed={}", head.display());
        }
    }
    if let Some(common_raw) = git_out(&["rev-parse", "--git-common-dir"]) {
        let common = PathBuf::from(&common_raw);
        let common = if common.is_absolute() {
            common
        } else {
            root.join(common)
        };
        let tags_dir = common.join("refs").join("tags");
        if tags_dir.is_dir() {
            println!("cargo:rerun-if-changed={}", tags_dir.display());
        }
        let packed_refs = common.join("packed-refs");
        if packed_refs.is_file() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }
    let normalize = |raw: String| -> Option<String> {
        let t = raw.trim();
        let clean = match t.strip_prefix(['v', 'V']) {
            Some(rest) if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) => rest,
            _ => t,
        };
        (!clean.is_empty()).then(|| clean.to_owned())
    };
    let version = std::env::var("BC_VERSION")
        .ok()
        .and_then(normalize)
        .or_else(|| git_out(&["describe", "--tags", "--abbrev=0"]).and_then(normalize))
        .or_else(|| {
            git_out(&["tag", "--sort=-v:refname"])
                .and_then(|s| s.lines().next().map(str::to_owned))
                .and_then(normalize)
        })
        .or_else(|| std::env::var("CARGO_PKG_VERSION").ok().and_then(normalize))
        .unwrap_or_else(|| "0.0.0".to_owned());
    println!("cargo:rustc-env=BC_VERSION={version}");
}
