//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // V3-1.0.3: Track `.git/HEAD` + its resolved ref + `packed-refs` so `BC_BUILD_ID`
    // in `stdout.log` never prints a stale commit SHA after new commits.
    let git_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join(".git");
    let head_path = git_dir.join("HEAD");
    if head_path.is_file() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head_text) = std::fs::read_to_string(&head_path) {
            if let Some(ref_rel) = head_text.trim().strip_prefix("ref:") {
                let ref_path = git_dir.join(ref_rel.trim());
                if ref_path.is_file() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
        let packed_refs = git_dir.join("packed-refs");
        if packed_refs.is_file() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }
    let rev = Command::new("git")
        .args(["rev-parse", "--short=8", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=BC_BUILD_ID={rev}");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    replacements();
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    heap_size: Option<u32>,
    ieee_strict: bool,
    enable_16bit: bool,
    defines: &[&str],
) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut command = Command::new(dxc);
    // `-Gis` (IEEE strictness) prevents dxc `-O3` from attaching LLVM `fast`
    // flags that break NaN guards (`isnan` / `!(a < b)`) and float precision.
    // Skipped for shaders using `min16*` types because DXIL validation forbids
    // `-Gis` alongside min-precision types (`15-larpception 3b956ca`).
    // `-enable-16bit-types` enables native SM 6.2+ `float16_t`/`uint16_t` (`#5475`).
    command.args([
        "-nologo",
        "-T",
        profile,
        "-E",
        "main",
        "-HV",
        "2021",
        "-O3",
        "-Qstrip_reflect",
        "-Qstrip_debug",
    ]);
    if ieee_strict {
        command.arg("-Gis");
    }
    if enable_16bit {
        command.arg("-enable-16bit-types");
    }
    if let Some(size) = heap_size {
        // No -validator-version pin: dxc 1.8 (the current Windows SDK) rejects
        // 1.9, and the DXIL it emits is what every existing replacement uses.
        command.arg(format!("-DLARP_VIEW_HEAP_SIZE={size}u"));
    }
    for define in defines {
        command.arg(format!("-D{define}"));
    }
    let run = command
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn needs_ieee_strict(profile: &str, source: &str) -> bool {
    if matches!(profile, "ms_6_6" | "vs_6_6") {
        return true;
    }
    source.lines().any(|line| {
        let code = line.split("//").next().unwrap_or("");
        code.contains("isnan(") || code.contains("precise ") || code.contains("mul_legacy")
    })
}

fn uses_view_heap_layout(path: &Path, visited: &mut std::collections::HashSet<PathBuf>) -> bool {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return false;
    }
    let Ok(source) = std::fs::read_to_string(path) else {
        return false;
    };
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("#include") else {
            continue;
        };
        let rest = rest.trim();
        let Some(rest) = rest.strip_prefix('"') else {
            continue;
        };
        let Some((inc, _)) = rest.split_once('"') else {
            continue;
        };
        if inc == "view_heap_layout.hlsli" || inc.ends_with("/view_heap_layout.hlsli") || inc.ends_with("\\view_heap_layout.hlsli") {
            return true;
        }
        let child = parent.join(inc);
        if child.is_file() && uses_view_heap_layout(&child, visited) {
            return true;
        }
    }
    false
}

fn supports_cs_6_10(dxc: &Path) -> bool {
    let probe = std::env::temp_dir().join(format!("larp-probe-610-{}.hlsl", std::process::id()));
    let out = probe.with_extension("dxil");
    if std::fs::write(&probe, "[numthreads(1,1,1)] void main() {}\n").is_err() {
        return false;
    }
    let ok = Command::new(dxc)
        .args(["-nologo", "-T", "cs_6_10", "-E", "main", "-HV", "2021"])
        .arg(&probe)
        .arg("-Fo")
        .arg(&out)
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = std::fs::remove_file(&probe);
    let _ = std::fs::remove_file(&out);
    ok
}

fn dxc_6_10(primary: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC_6_10")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
    {
        return Some(p);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let preview = PathBuf::from(local).join(r"dilih\sm610-preview\dxc\bin\x64\dxc.exe");
        if preview.is_file() {
            return Some(preview);
        }
    }
    supports_cs_6_10(primary).then(|| primary.to_path_buf())
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let sources_hdr = shaders.join("replace-hdr");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=DXC_6_10");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = modified(&Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs"));
    newest_include(&shaders, &mut include);
    let primary_dxc = dxc();
    let compiler_6_10 = dxc_6_10(&primary_dxc);
    let mut compiler: Option<PathBuf> = Some(primary_dxc);
    let mut warned_no_6_10 = false;
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<(PathBuf, PathBuf, &'static str, Option<u32>, bool, bool, bool, &'static [&'static str])> = Vec::new();
    let mut expected_by_dir: std::collections::BTreeMap<PathBuf, std::collections::HashSet<String>> =
        std::collections::BTreeMap::new();
    for rel in [
        "",
        "heap-2097152",
        "6_10",
        "heap-2097152/6_10",
        "intel",
        "intel/heap-2097152",
        "shadow-history",
        "shadow-history/heap-2097152",
        "shadow-history-strong",
        "shadow-history-strong/heap-2097152",
        "noise-shuffle",
        "noise-shuffle/heap-2097152",
        "tile64",
        "tile64/heap-2097152",
    ] {
        let dir = if rel.is_empty() { out.clone() } else { out.join(rel) };
        expected_by_dir.insert(dir, std::collections::HashSet::new());
    }
    const NONE_DEFINES: &[&str] = &[];
    const INTEL_DEFINES: &[&str] = &["LARP_COMMITTED_GUARD"];
    const SHADOW_HIST_1: &[&str] = &["LARP_SHADOW_HISTORY=1"];
    const SHADOW_HIST_2: &[&str] = &["LARP_SHADOW_HISTORY=2"];
    const NOISE_SHUFFLE_DEF: &[&str] = &["LARP_NOISE_SHUFFLE=1"];
    const TILE_64_DEF: &[&str] = &["LARP_TILE_64=1"];
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let file_name = format!("{name}.{kind}");
            expected_by_dir.entry(out.clone()).or_default().insert(file_name.clone());
            let to = out.join(&file_name);
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let uses_min16 = source.contains("min16");
        let ieee_strict = !uses_min16 && needs_ieee_strict(profile, &source);
        let enable_16bit = !uses_min16;
        let uses_layout = uses_view_heap_layout(path, &mut std::collections::HashSet::new());
        let file_name = format!("{name}.dxil");
        let mut queue_variant = |base_dir: PathBuf, target_profile: &'static str, use_6_10: bool, defs: &'static [&'static str]| {
            for (dir, wide) in [(base_dir.clone(), false), (base_dir.join("heap-2097152"), true)] {
                if wide && !uses_layout {
                    continue;
                }
                expected_by_dir.entry(dir.clone()).or_default().insert(file_name.clone());
                std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                let to = dir.join(&file_name);
                if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                    continue;
                }
                jobs.push((
                    path.clone(),
                    to,
                    target_profile,
                    uses_layout.then_some(if wide { 2_097_152 } else { 1_000_000 }),
                    use_6_10,
                    ieee_strict,
                    enable_16bit,
                    defs,
                ));
            }
        };
        // Default SM 6.6 output (+ heap-2097152 when view_heap_layout.hlsli is used).
        queue_variant(out.clone(), profile, false, NONE_DEFINES);
        // W8B-6 (02-larpcity #6591): Intel Arc Windows guarded variants (`intel/`).
        if source.contains("LARP_COMMITTED_GUARD") {
            queue_variant(out.join("intel"), profile, false, INTEL_DEFINES);
        }
        // W8B-4 (Mangrove origin/vir): opt-in distant shadow history, blue-noise shuffle, and Wave64 tile variants.
        if source.contains("#include \"shadow_history.hlsli\"") {
            queue_variant(out.join("shadow-history"), profile, false, SHADOW_HIST_1);
            queue_variant(out.join("shadow-history-strong"), profile, false, SHADOW_HIST_2);
        }
        if source.contains("LARP_NOISE_AT(") {
            queue_variant(out.join("noise-shuffle"), profile, false, NOISE_SHUFFLE_DEF);
        }
        if source.contains("#include \"tile_wave.hlsli\"") {
            queue_variant(out.join("tile64"), profile, false, TILE_64_DEF);
        }
        // P7: optional SM 6.10 dual-target build for RT shaders using CommittedTriangleObjectPositions.
        if profile == "cs_6_6" && source.contains("CommittedTriangleObjectPositions") {
            if compiler_6_10.is_some() {
                for (dir, wide) in [(out.join("6_10"), false), (out.join("heap-2097152").join("6_10"), true)] {
                    if wide && !uses_layout {
                        continue;
                    }
                    expected_by_dir.entry(dir.clone()).or_default().insert(file_name.clone());
                    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                    let to = dir.join(&file_name);
                    if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                        continue;
                    }
                    jobs.push((
                        path.clone(),
                        to,
                        "cs_6_10",
                        uses_layout.then_some(if wide { 2_097_152 } else { 1_000_000 }),
                        true,
                        ieee_strict,
                        enable_16bit,
                        NONE_DEFINES,
                    ));
                }
            } else if !warned_no_6_10 {
                warned_no_6_10 = true;
                println!("cargo:warning=DXC_6_10 not set; skipping optional SM 6.10 RT position-fetch shader variants (SM 6.6 defaults built normally)");
            }
        }
    }
    // V2: optional RenoDX HDR tone-map replacements under shaders/replace-hdr/<16 hex>.<stage>.hdr.hlsl.
    if let Ok(hdr_entries) = std::fs::read_dir(&sources_hdr) {
        let mut hdr_files: Vec<PathBuf> = hdr_entries.flatten().map(|e| e.path()).collect();
        hdr_files.sort();
        for path in &hdr_files {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(base) = fname.strip_suffix(".hdr.hlsl") else {
                continue;
            };
            let Some(profile) = profile(base) else {
                failed.push(format!("{}: not named <16 hex digits>.<stage>.hdr.hlsl", path.display()));
                continue;
            };
            let from = modified(path);
            let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let uses_min16 = source.contains("min16");
            let ieee_strict = !uses_min16 && needs_ieee_strict(profile, &source);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &mut std::collections::HashSet::new());
            let out_name = format!("{base}.hdr.dxil");
            for (dir, wide) in [(out.clone(), false), (out.join("heap-2097152"), true)] {
                if wide && !uses_layout {
                    continue;
                }
                expected_by_dir.entry(dir.clone()).or_default().insert(out_name.clone());
                std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                let to = dir.join(&out_name);
                if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                    continue;
                }
                jobs.push((
                    path.clone(),
                    to,
                    profile,
                    uses_layout.then_some(if wide { 2_097_152 } else { 1_000_000 }),
                    false,
                    ieee_strict,
                    enable_16bit,
                    NONE_DEFINES,
                ));
            }
        }
    }
    for (dir, expected) in &expected_by_dir {
        if let Ok(existing) = std::fs::read_dir(dir) {
            for entry in existing.flatten() {
                let path = entry.path();
                if path.is_file()
                    && let Some(file_name) = path.file_name().and_then(|s| s.to_str())
                    && !expected.contains(file_name)
                {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }
    if !jobs.is_empty() {
        let dxc_path = compiler.get_or_insert_with(dxc).clone();
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len()).clamp(1, 8);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let errs = std::sync::Mutex::new(Vec::<String>::new());
        std::thread::scope(|s| {
            for _ in 0..workers {
                let dxc_path = &dxc_path;
                let compiler_6_10 = &compiler_6_10;
                let jobs = &jobs;
                let next = &next;
                let errs = &errs;
                s.spawn(move || loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((from, to, profile, heap_size, use_6_10, ieee_strict, enable_16bit, defines)) = jobs.get(i) else { break };
                    let tool = if *use_6_10 {
                        compiler_6_10.as_deref().unwrap_or(dxc_path.as_path())
                    } else {
                        dxc_path.as_path()
                    };
                    if let Err(e) = compile(tool, from, to, profile, *heap_size, *ieee_strict, *enable_16bit, defines) {
                        errs.lock().unwrap_or_else(|e| e.into_inner()).push(e);
                    }
                });
            }
        });
        failed.extend(errs.into_inner().unwrap_or_else(|e| e.into_inner()));
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}
