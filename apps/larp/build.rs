//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! (Native pixel replacement quad-mask variant synthesis: `quad_variant`, `expand`,
//! `strip_comments`, and `tokens`.)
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

/// GH #47: Ray-query compute replacements whose dropped UAV buffers are left
/// un-cleared under `LARP_EMPTY_TLAS_FALLBACK=0` (default on native Windows AMD),
/// producing crushed dark shadows/water, white palm/car sparkles, and blown-out
/// night haze. Compiled into pure-compute `cs_6_6` `.compute.miss.dxil` variants
/// with zero DXR 1.1 / `RaytracingAccelerationStructure` bindings.
/// (`6d7fe7745ab9c6d8` and `caf96a3229145fa6` moved to `shaders/replace-rt-miss-only/`.)
const RT_MISS_STUB_HASHES: &[&str] = &[];

const RT_MISS_QUERY_STUB: &str = r#"// Auto-generated pure-compute clean-miss stub (GH #47, zero DXR 1.1 / RTAS bindings).
template<uint _LarpMissFlags>
struct _LarpMissRayQuery {
    void TraceRayInline(uint _s, uint _f, uint _m, RayDesc _r) {}
    bool Proceed() { return false; }
    void Abort() {}
    uint CommittedStatus() { return 0u; }
    float CommittedRayT() { return 0.0f; }
    uint CommittedGeometryIndex() { return 0u; }
    uint CommittedInstanceContributionToHitGroupIndex() { return 0u; }
    uint CommittedInstanceID() { return 0u; }
    uint CommittedInstanceIndex() { return 0u; }
    uint CommittedPrimitiveIndex() { return 0u; }
    float2 CommittedTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    bool CommittedTriangleFrontFace() { return false; }
    float3x4 CommittedObjectToWorld3x4() { return (float3x4)0; }
    uint CandidateType() { return 0u; }
    float CandidateTriangleRayT() { return 0.0f; }
    float2 CandidateTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    bool CandidateTriangleFrontFace() { return false; }
    uint CandidateGeometryIndex() { return 0u; }
    uint CandidateInstanceContributionToHitGroupIndex() { return 0u; }
    uint CandidateInstanceID() { return 0u; }
    uint CandidatePrimitiveIndex() { return 0u; }
    void CommitNonOpaqueTriangleHit() {}
};
"#;

fn replace_ray_query_token(code: &str) -> String {
    const NEEDLE: &str = "RayQuery<";
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    while let Some(pos) = rest.find(NEEDLE) {
        let prev = rest[..pos].chars().next_back();
        let word_boundary = !prev.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if word_boundary {
            out.push_str(&rest[..pos]);
            out.push_str("_LarpMissRayQuery<");
        } else {
            out.push_str(&rest[..pos + NEEDLE.len()]);
        }
        rest = &rest[pos + NEEDLE.len()..];
    }
    out.push_str(rest);
    out
}

fn make_rt_miss_hlsl(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + RT_MISS_QUERY_STUB.len() + 64);
    out.push_str(RT_MISS_QUERY_STUB);
    out.push('\n');
    for line in source.lines() {
        let (code, comment) = match line.find("//") {
            Some(i) => (&line[..i], Some(&line[i..])),
            None => (line, None),
        };
        let trimmed = code.trim();
        let rtas_rest = trimmed
            .strip_prefix("uniform RaytracingAccelerationStructure ")
            .or_else(|| trimmed.strip_prefix("RaytracingAccelerationStructure "));
        if let Some(rest) = rtas_rest
            && let Some((name, _)) = rest.split_once(':')
            && trimmed.ends_with(';')
        {
            let ident = name.trim();
            if !ident.is_empty() && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                out.push_str("static const uint ");
                out.push_str(ident);
                out.push_str(" = 0u;");
                if let Some(c) = comment {
                    out.push(' ');
                    out.push_str(c);
                }
                out.push('\n');
                continue;
            }
        }
        out.push_str(&replace_ray_query_token(code));
        if let Some(c) = comment {
            out.push_str(c);
        }
        out.push('\n');
    }
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_MANIFEST_DIR");
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .expect("CARGO_MANIFEST_DIR must be set by Cargo");
    // V3-1.0.3: Track `.git/HEAD` + its resolved ref + `packed-refs` so `BC_BUILD_ID`
    // in `stdout.log` never prints a stale commit SHA after new commits.
    let git_dir = manifest_dir.join("..").join("..").join(".git");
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
        // Title static TLS slot index exports for native script hosts (50-larp-nerr / VISE).
        println!("cargo:rustc-link-arg-bins=/EXPORT:NerrTitleTlsIndex");
        println!("cargo:rustc-link-arg-bins=/EXPORT:LarpTitleTlsIndex");
        // C ABI texture-override plugin surface (`src/texture_api.rs`).
        println!("cargo:rustc-link-arg-bins=/EXPORT:larp_texture_api_version");
        println!("cargo:rustc-link-arg-bins=/EXPORT:larp_texture_list");
        println!("cargo:rustc-link-arg-bins=/EXPORT:larp_texture_override");
        println!("cargo:rustc-link-arg-bins=/EXPORT:larp_texture_clear");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `LARP_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        // Load all static imports from System32 only (`V7-A7d`, `85-vodka-slim` `1b58668`):
        // blocks rogue `winmm.dll`/`dxgi.dll`/`d3d12.dll`/`version.dll` proxies beside `larp.exe`
        // before `main` runs (`winmm.dll` and `d3d12.dll` are delay-loaded above).
        println!("cargo:rustc-link-arg-bins=/DEPENDENTLOADFLAG:0x800");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    replacements();
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 5] = [
    ("compute", "cs_6_6"),
    ("pixel", "ps_6_6"),
    ("vertex", "vs_6_6"),
    ("mesh", "ms_6_6"),
    ("raygen", "lib_6_9"),
];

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

/// Installed Windows Kits `x64\dxc.exe` candidates, newest SDK version first
/// (e.g. `10.0.26100.0` shipping DXC 1.9 for SM 6.9 / DXR 1.2 SER).
fn windows_kits_dxc_candidates() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        let mut found: Vec<PathBuf> = Vec::new();
        for root in [
            r"C:\Program Files (x86)\Windows Kits\10\bin",
            r"C:\Program Files\Windows Kits\10\bin",
        ] {
            let kits = Path::new(root);
            for entry in std::fs::read_dir(kits).into_iter().flatten().flatten() {
                let exe = entry.path().join("x64").join("dxc.exe");
                if exe.is_file() {
                    found.push(exe);
                }
            }
        }
        found.sort();
        found.reverse();
        found
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    if let Some(newest) = windows_kits_dxc_candidates().into_iter().next() {
        return newest;
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
#[allow(clippy::too_many_arguments)]
fn compile(
    dxc: &Path,
    include_dir: &Path,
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
    command.args(["-nologo", "-T", profile]);
    if !profile.starts_with("lib_") {
        command.args(["-E", "main"]);
    }
    command.args(["-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"]);
    command.arg("-I").arg(include_dir);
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

fn source_needs_ieee_strict(source: &str) -> bool {
    source.lines().any(|line| {
        let code = line.split("//").next().unwrap_or("");
        code.contains("isnan(")
            || code.contains("isinf(")
            || code.contains("precise ")
            || (code.contains("mul_legacy") && code.contains("== 0.0f"))
    })
}

fn tree_needs_ieee_strict(
    path: &Path,
    source: &str,
    root: &Path,
    visited: &mut std::collections::HashSet<PathBuf>,
) -> bool {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return false;
    }
    if source_needs_ieee_strict(source) {
        return true;
    }
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("#include") else {
            continue;
        };
        let Some(rest) = rest.trim().strip_prefix('"') else {
            continue;
        };
        let Some((inc, _)) = rest.split_once('"') else {
            continue;
        };
        if let Some(child) = resolve_include(path, inc, root)
            && let Ok(child_src) = std::fs::read_to_string(&child)
            && tree_needs_ieee_strict(&child, &child_src, root, visited)
        {
            return true;
        }
    }
    false
}

fn needs_ieee_strict(profile: &str, path: &Path, source: &str, root: &Path) -> bool {
    if matches!(profile, "ms_6_6" | "vs_6_6") {
        return true;
    }
    tree_needs_ieee_strict(path, source, root, &mut std::collections::HashSet::new())
}

fn resolve_include(from: &Path, inc: &str, root: &Path) -> Option<PathBuf> {
    let local = from.parent().unwrap_or_else(|| Path::new(".")).join(inc);
    if local.is_file() {
        return Some(local);
    }
    let shared = root.join(inc);
    shared.is_file().then_some(shared)
}

fn uses_view_heap_layout(path: &Path, root: &Path, visited: &mut std::collections::HashSet<PathBuf>) -> bool {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return false;
    }
    let Ok(source) = std::fs::read_to_string(path) else {
        return false;
    };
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
        if inc == "view_heap_layout.hlsli"
            || inc.ends_with("/view_heap_layout.hlsli")
            || inc.ends_with("\\view_heap_layout.hlsli")
        {
            return true;
        }
        if let Some(child) = resolve_include(path, inc, root)
            && uses_view_heap_layout(&child, root, visited)
        {
            return true;
        }
    }
    false
}

/// V3-5.1: True when `path` or any recursively included header (other than
/// `view_heap_layout.hlsli` itself) calls `resolve_virt_slot(`.
fn uses_resolve_virt_slot(path: &Path, root: &Path, visited: &mut std::collections::HashSet<PathBuf>) -> bool {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return false;
    }
    if path.file_name().and_then(|n| n.to_str()) == Some("view_heap_layout.hlsli") {
        return false;
    }
    let Ok(source) = std::fs::read_to_string(path) else {
        return false;
    };
    if source.contains("resolve_virt_slot(") {
        return true;
    }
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
        if let Some(child) = resolve_include(path, inc, root)
            && uses_resolve_virt_slot(&child, root, visited)
        {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompilerTier {
    Default,
    Sm6_9,
    Sm6_10,
}

fn probe_dxc(dxc: &Path, tag: &str, profile: &str, hlsl: &str) -> bool {
    let probe = std::env::temp_dir().join(format!("larp-probe-{tag}-{}.hlsl", std::process::id()));
    let out = probe.with_extension("dxil");
    if std::fs::write(&probe, hlsl).is_err() {
        return false;
    }
    let mut cmd = Command::new(dxc);
    cmd.args(["-nologo", "-T", profile]);
    if !profile.starts_with("lib_") {
        cmd.args(["-E", "main"]);
    }
    let ok = cmd
        .args(["-HV", "2021"])
        .arg(&probe)
        .arg("-Fo")
        .arg(&out)
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = std::fs::remove_file(&probe);
    let _ = std::fs::remove_file(&out);
    ok
}

fn supports_lib_6_9(dxc: &Path) -> bool {
    probe_dxc(
        dxc,
        "69",
        "lib_6_9",
        "[shader(\"raygeneration\")] void main() { dx::HitObject h = dx::HitObject::MakeNop(); dx::MaybeReorderThread(h, 0u, 1u); }\n",
    )
}

fn supports_cs_6_10(dxc: &Path) -> bool {
    probe_dxc(dxc, "610", "cs_6_10", "[numthreads(1,1,1)] void main() {}\n")
}

/// Auto-discovers a DXC 1.9+ compiler capable of `lib_6_9` DXR 1.2 SER
/// (`DXC_6_9` env -> primary DXC -> Windows Kits `10.0.26100.0+`).
fn dxc_6_9(primary: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC_6_9")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
    {
        return supports_lib_6_9(&p).then_some(p);
    }
    if supports_lib_6_9(primary) {
        return Some(primary.to_path_buf());
    }
    windows_kits_dxc_candidates()
        .into_iter()
        .find(|cand| cand.as_path() != primary && supports_lib_6_9(cand))
}

/// Auto-discovers an SM 6.10 DXC compiler (`DXC_6_10` env -> `%LOCALAPPDATA%\dilih\sm610-preview`
/// -> primary DXC -> installed Windows Kits `10.0.26100.0+` SDKs).
fn dxc_6_10(primary: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DXC_6_10")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
    {
        return supports_cs_6_10(&p).then_some(p);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|d| !d.is_empty()) {
        let preview = PathBuf::from(local).join(r"dilih\sm610-preview\dxc\bin\x64\dxc.exe");
        if preview.is_file() && supports_cs_6_10(&preview) {
            return Some(preview);
        }
    }
    if supports_cs_6_10(primary) {
        return Some(primary.to_path_buf());
    }
    windows_kits_dxc_candidates()
        .into_iter()
        .find(|cand| cand.as_path() != primary && supports_cs_6_10(cand))
}

// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
/// `RootType::Other` code of the user-data dword the host sets to 0 (`larp_shader::emit::USER_ZERO`),
/// as a `.interface` file writes it.
const USER_ZERO: &str = "other:266";

/// A pixel replacement's quad mask variant ([`quad_variant`]).
struct QuadVariant {
    /// Its source, compiled into `<name>.quad.dxil`.
    text: String,
    /// The user-data dword it reads the quad sample mask from (`USER_QUAD_MASK`).
    mask_dword: u32,
}

/// The quad mask variant of the pixel replacement at `path`, as the translation's
/// (`larp_shader::emit::translate_quad_masked`): the program as it is, its includes put in and
/// comments left out, its `main` renamed `larp_native_main` without its early depth test, and
/// a `main` of the same signature that first kills every pixel whose bit of the mask is clear
/// (`quad_mask.hlsli`) and then runs it. The mask is a user-data dword in a row of its own
/// after every row the program declares or its `.interface` names; the program's user-data
/// array is made one row longer for it, and the row read adds the dword the host sets to 0
/// where the interface has one, as the translation's reads do. Why not, for a program that is
/// not of that form.
fn quad_variant(path: &Path, sources: &Path) -> Result<QuadVariant, String> {
    let text = strip_comments(&expand(path, 0, sources)?);
    let toks = tokens(&text);
    let t = |i: usize| toks.get(i).map_or("", |&(a, b)| &text[a..b]);
    // The user data: `cbuffer X : register(b0|b1[, space0]) { <float4|uint4|int4> NAME[N] [: packoffset(c0)]; }`.
    let cb = (0..toks.len())
        .find(|&i| {
            t(i) == "cbuffer"
                && t(i + 2) == ":"
                && t(i + 3) == "register"
                && t(i + 4) == "("
                && matches!(t(i + 5), "b0" | "b1")
                && (t(i + 6) == ")" || (t(i + 6) == "," && t(i + 7) == "space0" && t(i + 8) == ")"))
        })
        .ok_or("no user-data constant buffer at b0 or b1 space0")?;
    let body = (cb..toks.len()).find(|&i| t(i) == "{").ok_or("a constant buffer without a body")?;
    let (ty, array, count_at) = (t(body + 1), t(body + 2), body + 4);
    if !matches!(ty, "float4" | "uint4" | "int4") || t(body + 3) != "[" || t(body + 5) != "]" {
        return Err("its user data is not one array of 4-vectors".to_owned());
    }
    let rows: u32 = t(count_at).trim_end_matches(['u', 'U']).parse().map_err(|_| "an array of no constant size")?;
    let mut end = body + 6;
    if t(end) == ":" {
        if [t(end + 1), t(end + 2), t(end + 3), t(end + 4)] != ["packoffset", "(", "c0", ")"] {
            return Err("its user-data array is not at c0".to_owned());
        }
        end += 5;
    }
    if t(end) != ";" || t(end + 1) != "}" {
        return Err("its user data has more than one member".to_owned());
    }
    // The dwords its interface names, and the one the host sets to 0.
    let (mut named, mut zero) = (0u32, None);
    if let Ok(interface) = std::fs::read_to_string(path.with_extension("interface")) {
        for line in interface.lines() {
            let words: Vec<&str> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
            if words.first() == Some(&"user") {
                let index: u32 = words
                    .get(1)
                    .and_then(|w| w.parse().ok())
                    .ok_or("a .interface user line without an index")?;
                named = named.max(index + 1);
                if words.get(3) == Some(&USER_ZERO) {
                    zero = Some(index);
                }
            }
        }
    }
    let row = rows.max(named.div_ceil(4));
    // `main`: its attributes, return type, parameters and return semantic.
    let mains: Vec<usize> = (1..toks.len()).filter(|&i| t(i) == "main" && t(i + 1) == "(").collect();
    let &[main] = mains.as_slice() else {
        return Err(format!("{} functions named main", mains.len()));
    };
    let ret = t(main - 1);
    let mut attrs = Vec::new();
    let mut first = main - 1;
    while first >= 1 && t(first - 1) == "]" {
        let mut depth = 0;
        let mut open = first - 1;
        loop {
            match t(open) {
                "]" => depth += 1,
                "[" => depth -= 1,
                _ => {}
            }
            if depth == 0 || open == 0 {
                break;
            }
            open -= 1;
        }
        attrs.push((toks[open].0, toks[first - 1].1));
        first = open;
    }
    let open = main + 1;
    let mut close = open;
    let mut depth = 0;
    loop {
        match t(close) {
            "(" => depth += 1,
            ")" => depth -= 1,
            "" => return Err("main's parameters do not close".to_owned()),
            _ => {}
        }
        if depth == 0 {
            break;
        }
        close += 1;
    }
    let brace = (close..toks.len()).find(|&i| t(i) == "{").ok_or("main without a body")?;
    let params = &text[toks[open].1..toks[close].0];
    let returns = text[toks[close].1..toks[brace].0].trim();
    // The parameters' names, and where the pixel's window position is.
    let idents = |s: &str| -> Vec<String> {
        let s: String = {
            let mut depth = 0;
            s.chars()
                .filter(|&c| {
                    match c {
                        '[' => depth += 1,
                        ']' => depth -= 1,
                        _ => return depth == 0,
                    }
                    false
                })
                .collect()
        };
        s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let is_position = |sem: Option<&str>| {
        sem.is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "sv_position" | "sv_position0"))
    };
    let mut args = Vec::new();
    let mut position = None;
    for p in params.split(',').filter(|p| !p.trim().is_empty()) {
        let (decl, sem) = match p.split_once(':') {
            Some((d, s)) => (d, Some(s)),
            None => (p, None),
        };
        let words = idents(decl);
        let [.., ty, name] = words.as_slice() else {
            return Err(format!("main's parameter {p:?}"));
        };
        args.push(name.clone());
        if is_position(sem) {
            position = Some(name.clone());
            continue;
        }
        if position.is_some() {
            continue;
        }
        // A structure of inputs: its member at SV_Position.
        let Some(s) = (0..toks.len()).find(|&i| t(i) == "struct" && t(i + 1) == ty.as_str() && t(i + 2) == "{") else {
            continue;
        };
        let end = (s..toks.len()).find(|&i| t(i) == "}").ok_or("a structure that does not close")?;
        for member in text[toks[s + 2].1..toks[end].0].split(';') {
            if let Some((decl, sem)) = member.split_once(':')
                && is_position(Some(sem))
                && let Some(m) = idents(decl).pop()
            {
                position = Some(format!("{name}.{m}"));
            }
        }
    }
    let position = position.ok_or("main reads no SV_Position")?;
    // The program: its array a row longer, its early depth test and other attributes off its
    // `main` (the others go on the new one), `main` renamed.
    let mut edits: Vec<(usize, usize, String)> = vec![
        (toks[count_at].0, toks[count_at].1, format!("{}", row + 1)),
        (toks[main].0, toks[main].1, "larp_native_main".to_owned()),
    ];
    let mut kept = Vec::new();
    for &(a, b) in &attrs {
        let attr = &text[a..b];
        if !attr.trim_start_matches('[').trim_end_matches(']').trim().eq_ignore_ascii_case("earlydepthstencil") {
            kept.push(attr.to_owned());
        }
        edits.push((a, b, String::new()));
    }
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut out = text.clone();
    for (a, b, with) in edits {
        out.replace_range(a..b, &with);
    }
    let helper = sources.join("quad_mask.hlsli");
    out.push_str(&strip_comments(&expand(&helper, 0, sources)?));
    let base = match zero {
        Some(z) => format!("{row}u + asuint({array}[{}u].{})", z / 4, ["x", "y", "z", "w"][(z % 4) as usize]),
        None => format!("{row}u"),
    };
    let returns = if returns.is_empty() { String::new() } else { format!(" {returns}") };
    let call = format!("larp_native_main({})", args.join(", "));
    let call = if ret == "void" { format!("{call};") } else { format!("return {call};") };
    out.push_str(&format!(
        "\n{}\n{ret} main({}){returns}\n{{\n    larp_quad_kill({position}, asuint({array}[{base}].x));\n    {call}\n}}\n",
        kept.join("\n"),
        params.trim(),
    ));
    Ok(QuadVariant { text: out, mask_dword: row * 4 })
}

/// The source at `path` with each `#include "<file>"` (beside the including file or under
/// `sources`, as dxc finds it) put in its place.
fn expand(path: &Path, depth: usize, sources: &Path) -> Result<String, String> {
    if depth > 16 {
        return Err(format!("{}: includes nested past 16", path.display()));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        match line.trim_start().strip_prefix("#include") {
            Some(rest) => {
                let name = rest
                    .trim()
                    .strip_prefix('"')
                    .and_then(|r| r.split('"').next())
                    .ok_or_else(|| format!("{}: an include not in quotes", path.display()))?;
                let found = resolve_include(path, name, sources)
                    .ok_or_else(|| format!("{}: missing include {name:?}", path.display()))?;
                out.push_str(&expand(&found, depth + 1, sources)?);
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    Ok(out)
}

/// `text` without its comments (each `/* */` a space, each `//` to the end of its line).
fn strip_comments(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut i, mut from) = (0, 0);
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\n' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                out.push_str(&text[from..i]);
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                from = i;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                out.push_str(&text[from..i]);
                out.push(' ');
                i = text[i + 2..].find("*/").map_or(b.len(), |e| i + 2 + e + 2);
                from = i;
            }
            _ => i += 1,
        }
    }
    out.push_str(&text[from.min(b.len())..]);
    out
}

/// The tokens of `text` (words of letters, digits and `_`; each other character not a space),
/// by their byte ranges.
fn tokens(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut toks = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if word(b[i]) {
            let s = i;
            while i < b.len() && word(b[i]) {
                i += 1;
            }
            toks.push((s, i));
        } else {
            let n = text[i..].chars().next().map_or(1, char::len_utf8);
            toks.push((i, i + n));
            i += n;
        }
    }
    toks
}

type CompileJob = (PathBuf, PathBuf, &'static str, Option<u32>, CompilerTier, bool, bool, &'static [&'static str]);

fn replacements() {
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .expect("CARGO_MANIFEST_DIR must be set by Cargo");
    let repo = manifest_dir.join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let sources_6_9 = sources.join("6_9");
    let sources_intel = sources.join("intel");
    let sources_bmg = sources.join("battlemage");
    let sources_hdr = shaders.join("replace-hdr");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=DXC_6_9");
    println!("cargo:rerun-if-env-changed=DXC_6_10");
    println!("cargo:rerun-if-env-changed=LOCALAPPDATA");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = modified(&manifest_dir.join("build.rs"));
    newest_include(&shaders, &mut include);
    let primary_dxc = dxc();
    let compiler_6_9 = dxc_6_9(&primary_dxc);
    let compiler_6_10 = dxc_6_10(&primary_dxc);
    let mut compiler: Option<PathBuf> = Some(primary_dxc);
    let mut warned_no_6_9 = false;
    let mut warned_no_6_10 = false;
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<CompileJob> = Vec::new();
    let mut expected_by_dir: std::collections::BTreeMap<PathBuf, std::collections::HashSet<String>> =
        std::collections::BTreeMap::new();
    for rel in [
        "",
        "heap-2097152",
        "6_9",
        "heap-2097152/6_9",
        "6_10",
        "heap-2097152/6_10",
        "indirection",
        "indirection/heap-2097152",
        "indirection/6_9",
        "indirection/heap-2097152/6_9",
        "indirection/6_10",
        "indirection/heap-2097152/6_10",
        "intel",
        "intel/heap-2097152",
        "intel/indirection",
        "intel/indirection/heap-2097152",
        "battlemage",
        "battlemage/heap-2097152",
        "battlemage/indirection",
        "battlemage/indirection/heap-2097152",
        "shadow-history",
        "shadow-history/heap-2097152",
        "shadow-history/indirection",
        "shadow-history/indirection/heap-2097152",
        "shadow-history-strong",
        "shadow-history-strong/heap-2097152",
        "shadow-history-strong/indirection",
        "shadow-history-strong/indirection/heap-2097152",
        "noise-shuffle",
        "noise-shuffle/heap-2097152",
        "noise-shuffle/indirection",
        "noise-shuffle/indirection/heap-2097152",
        "tile64",
        "tile64/heap-2097152",
        "tile64/indirection",
        "tile64/indirection/heap-2097152",
    ] {
        let dir = if rel.is_empty() { out.clone() } else { out.join(rel) };
        expected_by_dir.insert(dir, std::collections::HashSet::new());
    }
    const NONE_DEFINES: &[&str] = &[];
    const INTEL_DEFINES: &[&str] = &["LARP_COMMITTED_GUARD"];
    const INDIRECTION_DEFINES: &[&str] = &["LARP_INDIRECTION_TABLE=1"];
    const RT_MISS_DEFINES: &[&str] = &["LARP_RT_MISS=1"];
    const RT_MISS_INDIRECTION_DEFINES: &[&str] = &["LARP_RT_MISS=1", "LARP_INDIRECTION_TABLE=1"];
    const INTEL_INDIRECTION_DEFINES: &[&str] = &["LARP_COMMITTED_GUARD", "LARP_INDIRECTION_TABLE=1"];
    const SHADOW_HIST_1: &[&str] = &["LARP_SHADOW_HISTORY=1"];
    const SHADOW_HIST_1_IND: &[&str] = &["LARP_SHADOW_HISTORY=1", "LARP_INDIRECTION_TABLE=1"];
    const SHADOW_HIST_2: &[&str] = &["LARP_SHADOW_HISTORY=2"];
    const SHADOW_HIST_2_IND: &[&str] = &["LARP_SHADOW_HISTORY=2", "LARP_INDIRECTION_TABLE=1"];
    const NOISE_SHUFFLE_DEF: &[&str] = &["LARP_NOISE_SHUFFLE=1"];
    const NOISE_SHUFFLE_IND: &[&str] = &["LARP_NOISE_SHUFFLE=1", "LARP_INDIRECTION_TABLE=1"];
    const TILE_64_DEF: &[&str] = &["LARP_TILE_64=1"];
    const TILE_64_IND: &[&str] = &["LARP_TILE_64=1", "LARP_INDIRECTION_TABLE=1"];
    const WAVE64_DEF: &[&str] = &["LARP_WAVE64=1"];
    const WAVE64_IND: &[&str] = &["LARP_WAVE64=1", "LARP_INDIRECTION_TABLE=1"];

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
        let ieee_strict = !uses_min16 && needs_ieee_strict(profile, path, &source, &sources);
        let enable_16bit = !uses_min16;
        let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
        let uses_indirection = uses_resolve_virt_slot(path, &sources, &mut std::collections::HashSet::new());
        let file_name = format!("{name}.dxil");
        // W9B-6 (Larp-Lite bf51c70f): synthesize pixel quad-mask source + metadata before borrowing
        // `expected_by_dir` inside `queue_file`.
        let quad_job = if profile == "ps_6_6" {
            let quad_hlsl_name = format!("{name}.quad.hlsl");
            let quad_meta_name = format!("{name}.quad");
            let quad_dxil_name = format!("{name}.quad.dxil");
            let quad_hlsl = out.join(&quad_hlsl_name);
            let quad_meta = out.join(&quad_meta_name);
            match quad_variant(path, &sources) {
                Ok(made) => {
                    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
                    expected_by_dir.entry(out.clone()).or_default().insert(quad_hlsl_name);
                    expected_by_dir.entry(out.clone()).or_default().insert(quad_meta_name);
                    let same = std::fs::read_to_string(&quad_hlsl).is_ok_and(|t| t == made.text);
                    if !same && let Err(e) = std::fs::write(&quad_hlsl, &made.text) {
                        failed.push(format!("{}: {e}", quad_hlsl.display()));
                    }
                    let dword_str = made.mask_dword.to_string();
                    if std::fs::read_to_string(&quad_meta).ok().as_deref() != Some(dword_str.as_str())
                        && let Err(e) = std::fs::write(&quad_meta, &dword_str)
                    {
                        failed.push(format!("{}: {e}", quad_meta.display()));
                    }
                    let quad_mtime = modified(&quad_hlsl).max(from);
                    Some((quad_hlsl, quad_mtime, quad_dxil_name))
                }
                Err(why) => {
                    println!(
                        "cargo:warning={name}: no quad mask variant ({why}); its draws with a quad sample mask are drawn whole"
                    );
                    None
                }
            }
        } else {
            None
        };
        let mut queue_file = |src_path: &Path,
                              src_mtime: Option<SystemTime>,
                              base_dir: PathBuf,
                              out_file: &str,
                              target_profile: &'static str,
                              tier: CompilerTier,
                              defs: &'static [&'static str]| {
            for (dir, wide) in [(base_dir.clone(), false), (base_dir.join("heap-2097152"), true)] {
                if wide && !uses_layout {
                    continue;
                }
                expected_by_dir.entry(dir.clone()).or_default().insert(out_file.to_owned());
                std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                let to = dir.join(out_file);
                if modified(&to).is_some_and(|made| Some(made) >= src_mtime && Some(made) >= include) {
                    continue;
                }
                jobs.push((
                    src_path.to_path_buf(),
                    to,
                    target_profile,
                    uses_layout.then_some(if wide { 2_097_152 } else { 1_000_000 }),
                    tier,
                    ieee_strict,
                    enable_16bit,
                    defs,
                ));
            }
        };
        // Default SM 6.6 output (+ heap-2097152 when view_heap_layout.hlsli is used).
        queue_file(path, from, out.clone(), &file_name, profile, CompilerTier::Default, NONE_DEFINES);
        // V3-5.1: IndirectionTable variant (`indirection/`) for replacements reading virtual slots.
        if uses_indirection {
            queue_file(
                path,
                from,
                out.join("indirection"),
                &file_name,
                profile,
                CompilerTier::Default,
                INDIRECTION_DEFINES,
            );
        }
        // W9B-6 (Larp-Lite bf51c70f): Native pixel replacement quad-mask variant (`.quad.dxil`).
        if let Some((quad_hlsl, quad_mtime, quad_dxil_name)) = quad_job {
            queue_file(&quad_hlsl, quad_mtime, out.clone(), &quad_dxil_name, profile, CompilerTier::Default, NONE_DEFINES);
            if uses_indirection {
                queue_file(
                    &quad_hlsl,
                    quad_mtime,
                    out.join("indirection"),
                    &quad_dxil_name,
                    profile,
                    CompilerTier::Default,
                    INDIRECTION_DEFINES,
                );
            }
        }
        // NM-0c (clean-room after cicicitroen/pascal-gtx10 & CheatoOfficial/pascalvodka,
        // GPL-3.0-or-later): compile `<hash>.compute.miss.dxil` clean-miss variants alongside
        // normal `.dxil` for every compute shader including `trace_shadow_rays.hlsli`, plus
        // GH #47 pure-compute clean-miss stubs for the 10 un-cleared ray-query dispatches so
        // AMD RT-off (`LARP_EMPTY_TLAS_FALLBACK=0`) and non-DXR GPUs run every exact miss
        // epilogue across all buffer/texture UAVs with zero DXR 1.1 / RTAS calls.
        if profile == "cs_6_6" && source.contains("#include \"trace_shadow_rays.hlsli\"") {
            let miss_file_name = format!("{name}.miss.dxil");
            queue_file(path, from, out.clone(), &miss_file_name, profile, CompilerTier::Default, RT_MISS_DEFINES);
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("indirection"),
                    &miss_file_name,
                    profile,
                    CompilerTier::Default,
                    RT_MISS_INDIRECTION_DEFINES,
                );
            }
        } else if profile == "cs_6_6"
            && let Some(hash) = name.strip_suffix(".compute")
            && RT_MISS_STUB_HASHES.contains(&hash)
        {
            let miss_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("rt_miss");
            std::fs::create_dir_all(&miss_dir).unwrap_or_else(|e| panic!("{}: {e}", miss_dir.display()));
            let miss_hlsl = miss_dir.join(format!("{name}.miss.hlsl"));
            let miss_src = make_rt_miss_hlsl(&source);
            let same = std::fs::read_to_string(&miss_hlsl).is_ok_and(|t| t == miss_src);
            if !same && let Err(e) = std::fs::write(&miss_hlsl, &miss_src) {
                failed.push(format!("{}: {e}", miss_hlsl.display()));
            } else {
                let miss_mtime = modified(&miss_hlsl).max(from);
                let miss_file_name = format!("{name}.miss.dxil");
                queue_file(
                    &miss_hlsl,
                    miss_mtime,
                    out.clone(),
                    &miss_file_name,
                    profile,
                    CompilerTier::Default,
                    RT_MISS_DEFINES,
                );
                if uses_indirection {
                    queue_file(
                        &miss_hlsl,
                        miss_mtime,
                        out.join("indirection"),
                        &miss_file_name,
                        profile,
                        CompilerTier::Default,
                        RT_MISS_INDIRECTION_DEFINES,
                    );
                }
            }
        }
        // W8B-6 (02-larpcity #6591) & W11B-3 (51-larp-battlemage b28bbe2, bf77580):
        // Intel Arc Windows guarded variants (`intel/`), plus AMD-guarded RTGI gathers (W11B-6a).
        if source.contains("LARP_COMMITTED_GUARD") || source.contains("intel_table_atomics.hlsli") {
            queue_file(path, from, out.join("intel"), &file_name, profile, CompilerTier::Default, INTEL_DEFINES);
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("intel").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    INTEL_INDIRECTION_DEFINES,
                );
            }
        }
        // W8B-4 (Mangrove origin/vir): opt-in distant shadow history, blue-noise shuffle, and Wave64 tile variants.
        if source.contains("#include \"shadow_history.hlsli\"") {
            queue_file(
                path,
                from,
                out.join("shadow-history"),
                &file_name,
                profile,
                CompilerTier::Default,
                SHADOW_HIST_1,
            );
            queue_file(
                path,
                from,
                out.join("shadow-history-strong"),
                &file_name,
                profile,
                CompilerTier::Default,
                SHADOW_HIST_2,
            );
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("shadow-history").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    SHADOW_HIST_1_IND,
                );
                queue_file(
                    path,
                    from,
                    out.join("shadow-history-strong").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    SHADOW_HIST_2_IND,
                );
            }
        }
        if source.contains("LARP_NOISE_AT(") {
            queue_file(
                path,
                from,
                out.join("noise-shuffle"),
                &file_name,
                profile,
                CompilerTier::Default,
                NOISE_SHUFFLE_DEF,
            );
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("noise-shuffle").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    NOISE_SHUFFLE_IND,
                );
            }
        }
        if source.contains("#include \"tile_wave.hlsli\"") {
            queue_file(path, from, out.join("tile64"), &file_name, profile, CompilerTier::Default, TILE_64_DEF);
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("tile64").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    TILE_64_IND,
                );
            }
        }
        // Native [WaveSize(64)] barrier-free variants (e.g. 2561af9577c47289) emitted into `tile64/`.
        if profile == "cs_6_6" && source.contains("LARP_WAVE64") {
            queue_file(path, from, out.join("tile64"), &file_name, profile, CompilerTier::Default, WAVE64_DEF);
            if uses_indirection {
                queue_file(
                    path,
                    from,
                    out.join("tile64").join("indirection"),
                    &file_name,
                    profile,
                    CompilerTier::Default,
                    WAVE64_IND,
                );
            }
        }
        // P7: optional SM 6.10 dual-target build for RT shaders using CommittedTriangleObjectPositions.
        if profile == "cs_6_6" && source.contains("CommittedTriangleObjectPositions") {
            if compiler_6_10.is_some() {
                let mut queue_6_10 = |base_out: PathBuf, defs: &'static [&'static str]| {
                    for (dir, wide) in [(base_out.join("6_10"), false), (base_out.join("heap-2097152").join("6_10"), true)] {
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
                            CompilerTier::Sm6_10,
                            ieee_strict,
                            enable_16bit,
                            defs,
                        ));
                    }
                };
                queue_6_10(out.clone(), NONE_DEFINES);
                if uses_indirection {
                    queue_6_10(out.join("indirection"), INDIRECTION_DEFINES);
                }
            } else if !warned_no_6_10 {
                warned_no_6_10 = true;
                println!("cargo:warning=DXC_6_10 not set and no SM 6.10 Windows SDK DXC found; skipping optional SM 6.10 RT position-fetch shader variants (SM 6.6 defaults built normally)");
            }
        }
    }

    // V3-6.1: DXR 1.2 RayGen SER (`lib_6_9`) replacements under `shaders/replace/6_9/`.
    if let Ok(ser_entries) = std::fs::read_dir(&sources_6_9) {
        let mut ser_files: Vec<PathBuf> = ser_entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        ser_files.sort();
        for path in &ser_files {
            let (Some(name), Some(kind)) =
                (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
            else {
                continue;
            };
            if kind == "views" || kind == "interface" {
                let Some(_) = profile(name) else {
                    failed.push(format!("{}: not named <16 hex digits>.<raygen|compute>.{kind}", path.display()));
                    continue;
                };
                if compiler_6_9.is_none() {
                    continue;
                }
                let file_name = format!("{name}.{kind}");
                let dir_6_9 = out.join("6_9");
                expected_by_dir.entry(dir_6_9.clone()).or_default().insert(file_name.clone());
                std::fs::create_dir_all(&dir_6_9).unwrap_or_else(|e| panic!("{}: {e}", dir_6_9.display()));
                let to = dir_6_9.join(&file_name);
                if modified(&to) < modified(path)
                    && let Err(e) = std::fs::copy(path, &to)
                {
                    failed.push(format!("{}: {e}", to.display()));
                }
                continue;
            }
            if kind != "hlsl" {
                continue;
            }
            let Some(profile) = profile(name) else {
                failed.push(format!("{}: not named <16 hex digits>.<raygen|compute>.hlsl", path.display()));
                continue;
            };
            if compiler_6_9.is_none() {
                if !warned_no_6_9 {
                    warned_no_6_9 = true;
                    println!("cargo:warning=No SM 6.9 DXC (DXC_6_9 or Windows Kits 10.0.26100.0+) found; skipping optional DXR 1.2 SER lib_6_9 variants");
                }
                continue;
            }
            let from = modified(path);
            let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let uses_min16 = source.contains("min16");
            let ieee_strict = !uses_min16 && needs_ieee_strict(profile, path, &source, &sources);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
            let uses_indirection = uses_resolve_virt_slot(path, &sources, &mut std::collections::HashSet::new());
            let out_name = format!("{name}.dxil");
            let mut queue_6_9 = |base_out: PathBuf, defs: &'static [&'static str]| {
                for (dir, wide) in [(base_out.join("6_9"), false), (base_out.join("heap-2097152").join("6_9"), true)] {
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
                        CompilerTier::Sm6_9,
                        ieee_strict,
                        enable_16bit,
                        defs,
                    ));
                }
            };
            queue_6_9(out.clone(), NONE_DEFINES);
            if uses_indirection {
                queue_6_9(out.join("indirection"), INDIRECTION_DEFINES);
            }
        }
    }

    // W9B-7 (52-larp-on-arc): Intel Arc-only low-scratch compute shaders (`shaders/replace/intel/`).
    if let Ok(intel_entries) = std::fs::read_dir(&sources_intel) {
        let mut intel_files: Vec<PathBuf> = intel_entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        intel_files.sort();
        for path in &intel_files {
            let (Some(name), Some(kind)) =
                (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
            else {
                continue;
            };
            if kind == "views" || kind == "interface" {
                let Some(_) = profile(name) else {
                    failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
                    continue;
                };
                let file_name = format!("{name}.{kind}");
                let dir_intel = out.join("intel");
                expected_by_dir.entry(dir_intel.clone()).or_default().insert(file_name.clone());
                std::fs::create_dir_all(&dir_intel).unwrap_or_else(|e| panic!("{}: {e}", dir_intel.display()));
                let to = dir_intel.join(&file_name);
                if modified(&to) < modified(path)
                    && let Err(e) = std::fs::copy(path, &to)
                {
                    failed.push(format!("{}: {e}", to.display()));
                }
                continue;
            }
            if kind != "hlsl" {
                continue;
            }
            let Some(profile) = profile(name) else {
                failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.hlsl", path.display()));
                continue;
            };
            let from = modified(path);
            let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let uses_min16 = source.contains("min16");
            let ieee_strict = !uses_min16 && needs_ieee_strict(profile, path, &source, &sources);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
            let defs = if source.contains("LARP_COMMITTED_GUARD") { INTEL_DEFINES } else { NONE_DEFINES };
            let out_name = format!("{name}.dxil");
            let base_dir = out.join("intel");
            for (dir, wide) in [(base_dir.clone(), false), (base_dir.join("heap-2097152"), true)] {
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
                    CompilerTier::Default,
                    ieee_strict,
                    enable_16bit,
                    defs,
                ));
            }
        }
    }

    // W9B-7 (52-larp-on-arc): Intel Arc Battlemage 32-lane guarded RT shaders (`shaders/replace/battlemage/`).
    if let Ok(bmg_entries) = std::fs::read_dir(&sources_bmg) {
        let mut bmg_files: Vec<PathBuf> = bmg_entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        bmg_files.sort();
        for path in &bmg_files {
            let (Some(name), Some(kind)) =
                (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
            else {
                continue;
            };
            if kind == "views" || kind == "interface" {
                let Some(_) = profile(name) else {
                    failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
                    continue;
                };
                let file_name = format!("{name}.{kind}");
                let dir_bmg = out.join("battlemage");
                expected_by_dir.entry(dir_bmg.clone()).or_default().insert(file_name.clone());
                std::fs::create_dir_all(&dir_bmg).unwrap_or_else(|e| panic!("{}: {e}", dir_bmg.display()));
                let to = dir_bmg.join(&file_name);
                if modified(&to) < modified(path)
                    && let Err(e) = std::fs::copy(path, &to)
                {
                    failed.push(format!("{}: {e}", to.display()));
                }
                continue;
            }
            if kind != "hlsl" {
                continue;
            }
            let Some(profile) = profile(name) else {
                failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.hlsl", path.display()));
                continue;
            };
            let from = modified(path);
            let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let uses_min16 = source.contains("min16");
            let ieee_strict = !uses_min16 && needs_ieee_strict(profile, path, &source, &sources);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
            let uses_indirection = uses_resolve_virt_slot(path, &sources, &mut std::collections::HashSet::new());
            let out_name = format!("{name}.dxil");
            let mut queue_bmg = |base_dir: PathBuf, defs: &'static [&'static str]| {
                for (dir, wide) in [(base_dir.clone(), false), (base_dir.join("heap-2097152"), true)] {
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
                        CompilerTier::Default,
                        ieee_strict,
                        enable_16bit,
                        defs,
                    ));
                }
            };
            queue_bmg(out.join("battlemage"), INTEL_DEFINES);
            if uses_indirection {
                queue_bmg(out.join("battlemage").join("indirection"), INTEL_INDIRECTION_DEFINES);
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
            let ieee_strict = !uses_min16 && needs_ieee_strict(profile, path, &source, &sources);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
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
                    CompilerTier::Default,
                    ieee_strict,
                    enable_16bit,
                    NONE_DEFINES,
                ));
            }
        }
    }
    // GH #47: standalone miss-only RT shaders (e.g. `b58eb3ca6ee46427`, whose base RT shader
    // was removed in `ba1903e` for coastal condo balcony flicker on RT-ON). Emits ONLY
    // `<hash>.compute.miss.dxil` (+ `heap-2097152/` and `indirection/`) so RT-ON never loads it.
    let sources_miss_only = shaders.join("replace-rt-miss-only");
    if let Ok(miss_entries) = std::fs::read_dir(&sources_miss_only) {
        let mut miss_files: Vec<PathBuf> = miss_entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        miss_files.sort();
        let miss_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("rt_miss");
        std::fs::create_dir_all(&miss_dir).unwrap_or_else(|e| panic!("{}: {e}", miss_dir.display()));
        for path in &miss_files {
            let (Some(name), Some(kind)) =
                (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
            else {
                continue;
            };
            if kind != "hlsl" || profile(name) != Some("cs_6_6") {
                continue;
            }
            let from = modified(path);
            let source = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let uses_min16 = source.contains("min16");
            let ieee_strict = !uses_min16 && needs_ieee_strict("cs_6_6", path, &source, &sources);
            let enable_16bit = !uses_min16;
            let uses_layout = uses_view_heap_layout(path, &sources, &mut std::collections::HashSet::new());
            let uses_indirection = uses_resolve_virt_slot(path, &sources, &mut std::collections::HashSet::new());
            let (miss_hlsl, miss_mtime) =
                if source.contains("#include \"trace_shadow_rays.hlsli\"") {
                    // `trace_shadow_rays.hlsli` handles `#ifdef LARP_RT_MISS` directly while
                    // keeping `RaytracingAccelerationStructure` parameter types intact.
                    (path.clone(), from)
                } else {
                    let miss_hlsl = miss_dir.join(format!("{name}.miss.hlsl"));
                    let miss_src = make_rt_miss_hlsl(&source);
                    let same = std::fs::read_to_string(&miss_hlsl).is_ok_and(|t| t == miss_src);
                    if !same && let Err(e) = std::fs::write(&miss_hlsl, &miss_src) {
                        failed.push(format!("{}: {e}", miss_hlsl.display()));
                        continue;
                    }
                    (miss_hlsl.clone(), modified(&miss_hlsl).max(from))
                };
            let miss_file_name = format!("{name}.miss.dxil");
            for (base_dir, defs) in [
                (out.clone(), RT_MISS_DEFINES),
                (out.join("indirection"), RT_MISS_INDIRECTION_DEFINES),
            ] {
                if defs == RT_MISS_INDIRECTION_DEFINES && !uses_indirection {
                    continue;
                }
                for (dir, wide) in [(base_dir.clone(), false), (base_dir.join("heap-2097152"), true)] {
                    if wide && !uses_layout {
                        continue;
                    }
                    expected_by_dir.entry(dir.clone()).or_default().insert(miss_file_name.clone());
                    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                    let to = dir.join(&miss_file_name);
                    if modified(&to).is_some_and(|made| Some(made) >= miss_mtime && Some(made) >= include) {
                        continue;
                    }
                    jobs.push((
                        miss_hlsl.clone(),
                        to,
                        "cs_6_6",
                        uses_layout.then_some(if wide { 2_097_152 } else { 1_000_000 }),
                        CompilerTier::Default,
                        ieee_strict,
                        enable_16bit,
                        defs,
                    ));
                }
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
                let compiler_6_9 = &compiler_6_9;
                let compiler_6_10 = &compiler_6_10;
                let sources = &sources;
                let jobs = &jobs;
                let next = &next;
                let errs = &errs;
                s.spawn(move || loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((from, to, profile, heap_size, tier, ieee_strict, enable_16bit, defines)) = jobs.get(i) else { break };
                    let tool = match tier {
                        CompilerTier::Sm6_9 => compiler_6_9.as_deref().unwrap_or(dxc_path.as_path()),
                        CompilerTier::Sm6_10 => compiler_6_10.as_deref().unwrap_or(dxc_path.as_path()),
                        CompilerTier::Default => dxc_path.as_path(),
                    };
                    if let Err(e) = compile(tool, sources, from, to, profile, *heap_size, *ieee_strict, *enable_16bit, defines) {
                        errs.lock().unwrap_or_else(|e| e.into_inner()).push(e);
                    }
                });
            }
        });
        failed.extend(errs.into_inner().unwrap_or_else(|e| e.into_inner()));
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}
