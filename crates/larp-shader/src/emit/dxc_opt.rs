//! Pure-Rust DXIL finalizer metadata, `SFI0` feature derivation, and Stage 0
//! counters (post-`NS3-5.1` zero-DXC).
//!
//! Runtime `IDxcOptimizer` (`dxcompiler.dll`) pass pipelines and fallback flags
//! (`LARP_DXC_OPT`, `LARP_DXC_POST_REMAT`, `LARP_ALLOW_DXC_FALLBACK`) were retired
//! once `opt::rust_dxil_finalize()` finalized 100% of shaders with `0` fallbacks.
//! `LARP_RUST_DXC_OPT` remains active for pure-Rust pre-remat IR passes in
//! `emit::bitcode::opt`, and `LARP_RUST_FINALIZE` remains registered for test
//! compatibility. `#[cfg(test)] disassemble_dxil` stays available for offline IR
//! inspection in unit tests.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
use std::ffi::c_void;
#[cfg(test)]
use std::path::{Path, PathBuf};
#[cfg(test)]
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
};

/// Pure-Rust finalizer mode (post-zero-DXC).
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DxcOptMode {
    /// Shader ran `sink_and_rematerialize()`; finalize cleanly in pure Rust.
    SkipPostRemat,
    /// Run `opt::rust_dxil_finalize()` in pure Rust (ADCE + GlobalDCE + dead
    /// `dx.resources` pruning + exact `SFI0` bit derivation).
    RustFinalize,
}

#[cfg(test)]
impl DxcOptMode {
    pub(crate) fn pass_names(self) -> &'static [&'static str] {
        match self {
            Self::SkipPostRemat | Self::RustFinalize => &[],
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RUST_DXC_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_RUST_FINALIZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_TLS_RUST_FINALIZE_OK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_MESH_LDS_ZEROED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_MESH_ROWS_PRUNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn tls_phase4_stats() -> FinalizeSummary {
    FinalizeSummary {
        rust_finalize_ok: TEST_TLS_RUST_FINALIZE_OK.get(),
        dxc_fallback_count: 0,
        mesh_lds_psv0_zeroed: TEST_TLS_MESH_LDS_ZEROED.get(),
        mesh_rows_pruned: TEST_TLS_MESH_ROWS_PRUNED.get(),
    }
}

/// Runtime gate `LARP_RUST_DXC_OPT` (`V7-D2`, default ON; gates pure-Rust
/// `-sccp`, `-bdce`, `-dse`, and `-instcombine` pre-remat passes in `bitcode::opt`).
pub(crate) fn rust_dxc_opt_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RUST_DXC_OPT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::bitcode::opt::env_switch_default_on("LARP_RUST_DXC_OPT"))
}

/// Legacy burn-in switch `LARP_RUST_FINALIZE` (`V7-D2b`, default ON). Runtime
/// `dxcompiler.dll` fallback was retired post-`NS3-5.1`; pure-Rust finalization
/// is now unconditional.
#[allow(dead_code)]
pub(crate) fn rust_finalize_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RUST_FINALIZE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::bitcode::opt::env_switch_default_on("LARP_RUST_FINALIZE"))
}

#[cfg(test)]
pub(crate) fn with_rust_dxc_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_RUST_DXC_OPT.replace(Some(on));
    let out = f();
    TEST_RUST_DXC_OPT.set(prev);
    out
}

#[cfg(test)]
pub(crate) fn with_rust_finalize<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_RUST_FINALIZE.replace(Some(on));
    let out = f();
    TEST_RUST_FINALIZE.set(prev);
    out
}

/// Derives the exact `SFI0` `FeatureInfo` bitmask from finalized `ShaderFlags`.
pub(crate) fn sfi0_from_flags(shader_flags: u64, atomic_groupshared64: bool) -> u64 {
    use super::shader::flags;
    let mut features = 0u64;
    if shader_flags & flags::DOUBLES != 0 {
        features |= 0x1;
    }
    if shader_flags & flags::UAVS_EVERY_STAGE != 0 {
        features |= 0x4;
    }
    if shader_flags & flags::SHADER_EXTENSIONS_11_1 != 0 {
        features |= 0x40;
    }
    if shader_flags & flags::STENCIL_REF != 0 {
        features |= 0x200;
    }
    if shader_flags & flags::TYPED_UAV_LOADS != 0 {
        features |= 0x800;
    }
    if shader_flags & flags::ROVS != 0 {
        features |= 0x1000;
    }
    if shader_flags & flags::WAVE_OPS != 0 {
        features |= 0x4000;
    }
    if shader_flags & flags::INT64 != 0 {
        features |= 0x8000;
    }
    if shader_flags & flags::BARYCENTRICS != 0 {
        features |= 0x2_0000;
    }
    if shader_flags & flags::NATIVE_16BIT != 0 {
        // `flags::NATIVE_16BIT` maps to `SHADER_FEATURE_NATIVE_16BIT_OPS` (`0x4_0000`,
        // matching `legacy::SFI0_NATIVE_16BIT`); `0x10` is legacy min-precision only and
        // fails `dxil.dll` `Feature Info` validation on native SM 6.2+ `half`/`i16` modules.
        features |= 0x4_0000;
    }
    if shader_flags & flags::RESOURCE_HEAP != 0 {
        features |= 0x200_0000;
    }
    if shader_flags & flags::SAMPLER_HEAP != 0 {
        features |= 0x400_0000;
    }
    if shader_flags & flags::ATOMIC_TYPED64 != 0 {
        features |= 0x40_0000;
    }
    if atomic_groupshared64 {
        features |= 0x80_0000;
    }
    if shader_flags & flags::ATOMIC_HEAP64 != 0 {
        features |= 0x1000_0000;
    }
    if shader_flags & flags::RAYTRACING_TIER_1_1 != 0 {
        features |= 0x10_0000;
    }
    features
}

/// Selects the pure-Rust finalization mode (zero runtime `dxcompiler.dll` fallback).
#[cfg(test)]
pub(crate) fn select_mode(used_sink_remat: bool) -> DxcOptMode {
    if used_sink_remat {
        DxcOptMode::SkipPostRemat
    } else {
        DxcOptMode::RustFinalize
    }
}

/// Always `None`: runtime `dxcompiler.dll` optimization was retired post-`NS3-5.1`.
pub fn dll_fingerprint() -> Option<[u8; 32]> {
    None
}

/// Always `false`: runtime `IDxcOptimizer` was retired post-`NS3-5.1`.
pub fn enabled() -> bool {
    false
}

/// Always `false`: runtime `IDxcOptimizer` was retired post-`NS3-5.1`.
pub fn active() -> bool {
    false
}

/// Always-on Stage 0 summary counters for Phase 4 (`FN2-SHD.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FinalizeSummary {
    pub rust_finalize_ok: u64,
    pub dxc_fallback_count: u64,
    pub mesh_lds_psv0_zeroed: u64,
    pub mesh_rows_pruned: u64,
}

static STATS_RUST_FINALIZED: AtomicU64 = AtomicU64::new(0);
static STATS_MESH_LDS_PSV0_ZEROED: AtomicU64 = AtomicU64::new(0);
static STATS_MESH_ROWS_PRUNED: AtomicU64 = AtomicU64::new(0);

#[cfg(all(not(test), target_os = "windows"))]
fn ensure_shutdown_log() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        extern "C" fn on_process_exit() {
            let s = finalize_summary();
            if s.rust_finalize_ok > 0
                || s.dxc_fallback_count > 0
                || s.mesh_lds_psv0_zeroed > 0
                || s.mesh_rows_pruned > 0
            {
                let _ = std::panic::catch_unwind(log_finalize_summary);
            }
        }
        unsafe extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        // SAFETY: `on_process_exit` is a static `extern "C"` function that never unwinds.
        unsafe {
            let _ = atexit(on_process_exit);
        }
    });
}

#[cfg(not(all(not(test), target_os = "windows")))]
fn ensure_shutdown_log() {}

/// Logs the Stage 0 Phase 4 finalizer & mesh-pruning summary line to stderr.
pub fn log_finalize_summary() {
    let s = finalize_summary();
    let (inv_sel, cbuf_dw, half_ind, own_part, cons_d, mesh_nu, rect_skip) =
        super::bitcode::opt::fn2_4e_ir_stage0_stats();
    let big5 = super::by_hash::big5::rule_overrides_applied();
    larp_core::out::stderr(format_args!(
        "larp-shader: finalize_summary rust_finalize_ok={} dxc_fallback_count={} mesh_lds_psv0_zeroed={} mesh_rows_pruned={} step_bias={} wave_scans={} amd_nu_vgpr={} sm66_ops={} fn2_4e(inv_sel={} cbuf_dw={} half_ind={} own_part={} cons_d={} mesh_nu={} rect_skip={} big5={})\n",
        s.rust_finalize_ok,
        s.dxc_fallback_count,
        s.mesh_lds_psv0_zeroed,
        s.mesh_rows_pruned,
        super::lower::step_bias_applied(),
        super::lower::wave_scans_lowered(),
        super::lower::amd_nonuniform_vgpr_marked(),
        super::lower::sm66_direct_heap_ops(),
        inv_sel,
        cbuf_dw,
        half_ind,
        own_part,
        cons_d,
        mesh_nu,
        rect_skip,
        big5,
    ));
}

pub(crate) fn note_rust_finalized() {
    ensure_shutdown_log();
    #[cfg(test)]
    TEST_TLS_RUST_FINALIZE_OK.with(|c| c.set(c.get() + 1));
    let n = STATS_RUST_FINALIZED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1024) {
        log_finalize_summary();
    }
}

pub(crate) fn note_mesh_lds_psv0_zeroed() {
    ensure_shutdown_log();
    #[cfg(test)]
    TEST_TLS_MESH_LDS_ZEROED.with(|c| c.set(c.get() + 1));
    let n = STATS_MESH_LDS_PSV0_ZEROED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(256) {
        log_finalize_summary();
    }
}

pub(crate) fn note_mesh_rows_pruned(rows: u64) {
    if rows == 0 {
        return;
    }
    ensure_shutdown_log();
    #[cfg(test)]
    TEST_TLS_MESH_ROWS_PRUNED.with(|c| c.set(c.get() + rows));
    let prev = STATS_MESH_ROWS_PRUNED.fetch_add(rows, Ordering::Relaxed);
    let next = prev + rows;
    if prev == 0 || prev / 256 != next / 256 {
        log_finalize_summary();
    }
}

/// Public Stage 0 summary getter for Phase 4 pure-Rust finalization & mesh pruning.
pub fn finalize_summary() -> FinalizeSummary {
    FinalizeSummary {
        rust_finalize_ok: STATS_RUST_FINALIZED.load(Ordering::Relaxed),
        dxc_fallback_count: 0,
        mesh_lds_psv0_zeroed: STATS_MESH_LDS_PSV0_ZEROED.load(Ordering::Relaxed),
        mesh_rows_pruned: STATS_MESH_ROWS_PRUNED.load(Ordering::Relaxed),
    }
}

/// Stage 0 counters `(rust_finalized, dxc_fallback, double_write_saved)` for `V7-D2a`/`V7-D2b`.
pub fn finalize_stats() -> (u64, u64, u64) {
    (STATS_RUST_FINALIZED.load(Ordering::Relaxed), 0, 0)
}

/// Legacy `IDxcOptimizer` counters `(optimized, fallbacks)`: always `(0, 0)` post-`NS3-5.1`.
pub fn stats() -> (u64, u64) {
    (0, 0)
}

#[cfg(test)]
type Hresult = i32;
#[cfg(test)]
type Object = *mut *const usize;

#[cfg(test)]
#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

#[cfg(test)]
type CreateInstance =
    unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

#[cfg(test)]
unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
    // SAFETY: caller names a valid COM vtable slot on `obj`.
    unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
}

#[cfg(test)]
unsafe fn release(obj: Object) {
    if !obj.is_null() {
        // SAFETY: slot 2 of IUnknown is Release.
        unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
    }
}

/// Offline test-only locator for `dxcompiler.dll` used by [`disassemble_dxil`].
#[cfg(test)]
fn default_dll_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LARP_DXC_DLL").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = std::env::var_os("LARP_DXC_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir).join("dxcompiler.dll");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("dxcompiler.dll");
        if beside.is_file() {
            return Some(beside);
        }
    }
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(kits) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxcompiler.dll"))
            .filter(|p| p.is_file())
            .collect();
        versions.sort();
        if let Some(newest) = versions.pop() {
            return Some(newest);
        }
    }
    None
}

#[cfg(test)]
fn load_create_instance() -> Option<CreateInstance> {
    static CREATE: OnceLock<Option<CreateInstance>> = OnceLock::new();
    *CREATE.get_or_init(|| {
        let path = default_dll_path()?;
        let name: Vec<u16> = path
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: NUL-terminated absolute path passed to LoadLibraryExW with
        // LOAD_WITH_ALTERED_SEARCH_PATH so companion DLLs resolve beside it;
        // module handle is intentionally leaked for process lifetime.
        unsafe {
            let module = LoadLibraryExW(
                name.as_ptr(),
                std::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            );
            if module.is_null() {
                return None;
            }
            let sym = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast())?;
            Some(std::mem::transmute::<_, CreateInstance>(sym))
        }
    })
}

#[cfg(test)]
pub(crate) fn disassemble_dxil(dxil: &[u8]) -> Option<String> {
    #[repr(C)]
    struct DxcBuffer {
        ptr: *const c_void,
        size: usize,
        encoding: u32,
    }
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
    let create_fn = load_create_instance()?;
    unsafe {
        let mut compiler = std::ptr::null_mut();
        if create_fn(&CLSID_DXC_COMPILER, &IID_IDXC_COMPILER3, &mut compiler) < 0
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;

    #[test]
    fn default_pure_rust_finalizer_zero_dxc_fallback_all_profiles() {
        assert!(!enabled(), "dxc_opt::enabled() must be false post-NS3-5.1");
        assert!(!active(), "dxc_opt::active() must be false post-NS3-5.1");
        assert!(dll_fingerprint().is_none(), "dll_fingerprint() must be None post-NS3-5.1");
        assert_eq!(stats(), (0, 0));
        assert_eq!(select_mode(false), DxcOptMode::RustFinalize);
        assert_eq!(select_mode(true), DxcOptMode::SkipPostRemat);
        assert!(DxcOptMode::RustFinalize.pass_names().is_empty());
        assert!(DxcOptMode::SkipPostRemat.pass_names().is_empty());

        let before = tls_phase4_stats();
        let before_global = finalize_summary();
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let a = s.m.i32(7);
        let c = s.m.i32(9);
        let _ = s.m.bin(b, crate::emit::bitcode::Bin::Add, a, c);
        s.m.terminate(b, crate::emit::bitcode::Term::Ret);
        let mut dxil = s.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("default pure-Rust finalizer output failed dxil.dll validation");
        }

        let after = tls_phase4_stats();
        assert_eq!(after.dxc_fallback_count, 0, "dxc_fallback_count must stay 0");
        assert_eq!(after.rust_finalize_ok, before.rust_finalize_ok + 1, "rust_finalize_ok must increment");
        assert!(finalize_summary().rust_finalize_ok > before_global.rust_finalize_ok);
    }
}
