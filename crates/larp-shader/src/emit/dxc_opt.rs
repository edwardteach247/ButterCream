//! Optional `IDxcOptimizer` (`dxcompiler.dll`) LLVM pass pipeline over emitted
//! DXIL bitcode (`LARP_DXC_OPT`).
//!
//! As of `V7-D2b` (Wave D1: `671/671`, `0` fallback), default-ON
//! `LARP_RUST_FINALIZE=1` + `LARP_RUST_DXC_OPT=1` finalize shaders in pure Rust
//! (`opt::rust_dxil_finalize()`) and bypass `dxcompiler.dll` completely.
//! The `LARP_RUST_FINALIZE=0` kill-switch remains intact for burn-in soak,
//! falling back to `DxcOptMode::RustPreRematEmit` via `IDxcOptimizer`.
//!
//! When invoked, runs DXC's native LLVM 3.7 optimization passes on the LLVM
//! bitcode emitted by `Module::write()`, before wrapping in the DXBC container.
//!
//! Fail-closed: if `dxcompiler.dll` is absent, fails to load, rejects any
//! module, or produces output without valid LLVM bitcode magic (`BC\xC0\xDE`),
//! the original unoptimized bitcode is returned seamlessly and logged once.

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
};

type Hresult = i32;
type Object = *mut *const usize;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

// {AE2CD79F-CC22-453F-9B6B-B124E7A5204C}
const CLSID_DXC_OPTIMIZER: Guid = Guid(
    0xae2c_d79f,
    0xcc22,
    0x453f,
    [0x9b, 0x6b, 0xb1, 0x24, 0xe7, 0xa5, 0x20, 0x4c],
);
// {25740E2E-9CBA-401B-9119-4FB42F39F270}
const IID_IDXC_OPTIMIZER: Guid = Guid(
    0x2574_0e2e,
    0x9cba,
    0x401b,
    [0x91, 0x19, 0x4f, 0xb4, 0x2f, 0x39, 0xf2, 0x70],
);
// {b9f54489-55b8-400c-ba3a-1675e4728b91}
const CLSID_DXC_CONTAINER_REFLECTION: Guid = Guid(
    0xb9f5_4489,
    0x55b8,
    0x400c,
    [0xba, 0x3a, 0x16, 0x75, 0xe4, 0x72, 0x8b, 0x91],
);
// {d2c21b26-8350-4bdc-976a-331ce6f4c54c}
const IID_IDXC_CONTAINER_REFLECTION: Guid = Guid(
    0xd2c2_1b26,
    0x8350,
    0x4bdc,
    [0x97, 0x6a, 0x33, 0x1c, 0xe6, 0xf4, 0xc5, 0x4c],
);
// {5A58797D-A72C-478D-8BA2-EFC6B0EFE88E}
const IID_ID3D12_SHADER_REFLECTION: Guid = Guid(
    0x5a58_797d,
    0xa72c,
    0x478d,
    [0x8b, 0xa2, 0xef, 0xc6, 0xb0, 0xef, 0xe8, 0x8e],
);

type CreateInstance =
    unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
    // SAFETY: caller names a valid COM vtable slot on `obj`.
    unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
}

unsafe fn release(obj: Object) {
    if !obj.is_null() {
        // SAFETY: slot 2 of IUnknown is Release.
        unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
    }
}

/// Minimal stack-allocated read-only `IDxcBlob` wrapping our bitcode slice.
#[repr(C)]
struct ReadBlob {
    vtable: *const ReadBlobVtable,
    data: *const u8,
    len: usize,
}

const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
const IDXC_BLOB: [u8; 16] = [
    0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02,
];

unsafe extern "system" fn blob_qi(
    this: *mut ReadBlob,
    iid: *const [u8; 16],
    out: *mut *mut c_void,
) -> Hresult {
    // SAFETY: valid COM caller pointers.
    unsafe {
        if *iid == IUNKNOWN || *iid == IDXC_BLOB {
            *out = this.cast();
            0
        } else {
            *out = std::ptr::null_mut();
            0x8000_4002_u32 as i32 // E_NOINTERFACE
        }
    }
}
unsafe extern "system" fn blob_ref(_: *mut ReadBlob) -> u32 {
    1
}
unsafe extern "system" fn blob_ptr(this: *mut ReadBlob) -> *const u8 {
    // SAFETY: `this` is our live stack blob.
    unsafe { (*this).data }
}
unsafe extern "system" fn blob_len(this: *mut ReadBlob) -> usize {
    // SAFETY: `this` is our live stack blob.
    unsafe { (*this).len }
}

#[repr(C)]
struct ReadBlobVtable {
    qi: unsafe extern "system" fn(*mut ReadBlob, *const [u8; 16], *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut ReadBlob) -> u32,
    release: unsafe extern "system" fn(*mut ReadBlob) -> u32,
    ptr: unsafe extern "system" fn(*mut ReadBlob) -> *const u8,
    len: unsafe extern "system" fn(*mut ReadBlob) -> usize,
}

static READ_BLOB_VTABLE: ReadBlobVtable = ReadBlobVtable {
    qi: blob_qi,
    add_ref: blob_ref,
    release: blob_ref,
    ptr: blob_ptr,
    len: blob_len,
};

struct Optimizer {
    object: Object,
    reflect: Object,
}

impl Optimizer {
    fn create(create_fn: CreateInstance) -> Option<Self> {
        let mut object = std::ptr::null_mut();
        // SAFETY: valid DxcCreateInstance entrypoint from loaded dxcompiler.dll.
        let hr = unsafe { create_fn(&CLSID_DXC_OPTIMIZER, &IID_IDXC_OPTIMIZER, &mut object) };
        if hr < 0 || object.is_null() {
            return None;
        }
        let mut reflect = std::ptr::null_mut();
        let hr2 = unsafe {
            create_fn(
                &CLSID_DXC_CONTAINER_REFLECTION,
                &IID_IDXC_CONTAINER_REFLECTION,
                &mut reflect,
            )
        };
        let reflect = if hr2 >= 0 { reflect.cast() } else { std::ptr::null_mut() };
        Some(Self {
            object: object.cast(),
            reflect,
        })
    }

    /// Queries the exact `SFI0` `FeatureInfo` bitmask for a `DXIL` part via
    /// `IDxcContainerReflection` + `ID3D12ShaderReflection::GetRequiresFlags`.
    fn reflect_sfi0(&self, dxil_part: &[u8]) -> Option<u64> {
        if self.reflect.is_null() {
            return None;
        }
        // Minimal 1-part unhashed DXBC container holding only the DXIL part.
        let total = 0x20 + 4 + 8 + dxil_part.len();
        let mut container = Vec::with_capacity(total);
        container.extend_from_slice(b"DXBC");
        container.extend_from_slice(&[0u8; 16]);
        container.extend_from_slice(&1u16.to_le_bytes());
        container.extend_from_slice(&0u16.to_le_bytes());
        container.extend_from_slice(&(total as u32).to_le_bytes());
        container.extend_from_slice(&1u32.to_le_bytes());
        container.extend_from_slice(&0x24u32.to_le_bytes());
        container.extend_from_slice(b"DXIL");
        container.extend_from_slice(&(dxil_part.len() as u32).to_le_bytes());
        container.extend_from_slice(dxil_part);

        let mut blob = ReadBlob {
            vtable: &READ_BLOB_VTABLE,
            data: container.as_ptr(),
            len: container.len(),
        };
        unsafe {
            let load: unsafe extern "system" fn(Object, *mut ReadBlob) -> Hresult =
                method(self.reflect, 3);
            if load(self.reflect, &mut blob) < 0 {
                return None;
            }
            let get_refl: unsafe extern "system" fn(
                Object,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = method(self.reflect, 8);
            let mut shader_refl = std::ptr::null_mut();
            let hr = get_refl(
                self.reflect,
                0,
                &IID_ID3D12_SHADER_REFLECTION,
                &mut shader_refl,
            );
            // Release held container reference inside IDxcContainerReflection.
            let _ = load(self.reflect, std::ptr::null_mut());
            if hr < 0 || shader_refl.is_null() {
                return None;
            }
            let shader_refl: Object = shader_refl.cast();
            // ID3D12ShaderReflection::GetRequiresFlags is vtable slot 21.
            // `D3D_SHADER_REQUIRES_*` matches `SFI0` (`D3D_SHADER_FEATURE_*`)
            // bit-for-bit EXCEPT bit 1 (`0x2`): `GetRequiresFlags` reports
            // `D3D_SHADER_REQUIRES_EARLY_DEPTH_STENCIL = 0x2`, while `SFI0`
            // reserves `0x2` for SM 4/5 CS-with-raw-buffers (never set on SM 6.x).
            let get_req: unsafe extern "system" fn(Object) -> u64 = method(shader_refl, 21);
            let flags = get_req(shader_refl) & !0x2;
            release(shader_refl);
            Some(flags)
        }
    }

    fn run(&self, bitcode: &[u8], options: &[*const u16]) -> Result<Vec<u8>, i32> {
        let mut input = ReadBlob {
            vtable: &READ_BLOB_VTABLE,
            data: bitcode.as_ptr(),
            len: bitcode.len(),
        };
        let mut out_mod: Object = std::ptr::null_mut();
        // SAFETY: IDxcOptimizer::RunOptimizer is vtable slot 5.
        // Passing null for ppOutputText skips expensive LLVM IR text disassembly.
        unsafe {
            let run: unsafe extern "system" fn(
                Object,
                *mut ReadBlob,
                *const *const u16,
                u32,
                *mut Object,
                *mut Object,
            ) -> Hresult = method(self.object, 5);
            let hr = run(
                self.object,
                &mut input,
                options.as_ptr(),
                options.len() as u32,
                &mut out_mod,
                std::ptr::null_mut(),
            );
            if hr < 0 || out_mod.is_null() {
                if !out_mod.is_null() {
                    release(out_mod);
                }
                return Err(hr);
            }
            let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(out_mod, 3);
            let len: unsafe extern "system" fn(Object) -> usize = method(out_mod, 4);
            let n = len(out_mod);
            let p = ptr(out_mod);
            let out = if p.is_null() || n < 4 {
                Err(-1)
            } else {
                Ok(std::slice::from_raw_parts(p, n).to_vec())
            };
            release(out_mod);
            out
        }
    }

    #[cfg(test)]
    fn run_with_text(&self, bitcode: &[u8], options: &[*const u16]) -> Result<(Vec<u8>, String), i32> {
        let mut input = ReadBlob {
            vtable: &READ_BLOB_VTABLE,
            data: bitcode.as_ptr(),
            len: bitcode.len(),
        };
        let mut out_mod: Object = std::ptr::null_mut();
        let mut out_text: Object = std::ptr::null_mut();
        // SAFETY: IDxcOptimizer::RunOptimizer is vtable slot 5.
        unsafe {
            let run: unsafe extern "system" fn(
                Object,
                *mut ReadBlob,
                *const *const u16,
                u32,
                *mut Object,
                *mut Object,
            ) -> Hresult = method(self.object, 5);
            let hr = run(
                self.object,
                &mut input,
                options.as_ptr(),
                options.len() as u32,
                &mut out_mod,
                &mut out_text,
            );
            let text = if !out_text.is_null() {
                let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(out_text, 3);
                let len: unsafe extern "system" fn(Object) -> usize = method(out_text, 4);
                let n = len(out_text);
                let p = ptr(out_text);
                let s = if p.is_null() || n == 0 {
                    String::new()
                } else {
                    String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned()
                };
                release(out_text);
                s
            } else {
                String::new()
            };
            if hr < 0 || out_mod.is_null() {
                if !out_mod.is_null() {
                    release(out_mod);
                }
                return Err(hr);
            }
            let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(out_mod, 3);
            let len: unsafe extern "system" fn(Object) -> usize = method(out_mod, 4);
            let n = len(out_mod);
            let p = ptr(out_mod);
            let out = if p.is_null() || n < 4 {
                Err(-1)
            } else {
                Ok((std::slice::from_raw_parts(p, n).to_vec(), text))
            };
            release(out_mod);
            out
        }
    }

    #[cfg(test)]
    fn available_passes(&self) -> Vec<String> {
        let mut count = 0u32;
        let mut out = Vec::new();
        // SAFETY: GetAvailablePassCount = slot 3, GetAvailablePass = slot 4.
        unsafe {
            let get_count: unsafe extern "system" fn(Object, *mut u32) -> Hresult =
                method(self.object, 3);
            if get_count(self.object, &mut count) < 0 {
                return out;
            }
            let get_pass: unsafe extern "system" fn(Object, u32, *mut Object) -> Hresult =
                method(self.object, 4);
            for i in 0..count {
                let mut pass: Object = std::ptr::null_mut();
                if get_pass(self.object, i, &mut pass) >= 0 && !pass.is_null() {
                    let get_name: unsafe extern "system" fn(Object, *mut *mut u16) -> Hresult =
                        method(pass, 3);
                    let mut name_ptr: *mut u16 = std::ptr::null_mut();
                    if get_name(pass, &mut name_ptr) >= 0 && !name_ptr.is_null() {
                        let mut len = 0usize;
                        while *name_ptr.add(len) != 0 {
                            len += 1;
                        }
                        out.push(String::from_utf16_lossy(std::slice::from_raw_parts(
                            name_ptr, len,
                        )));
                    }
                    release(pass);
                }
            }
        }
        out
    }
}

impl Drop for Optimizer {
    fn drop(&mut self) {
        // SAFETY: we own one COM reference each.
        unsafe {
            release(self.reflect);
            release(self.object);
        }
    }
}

/// Safe, Blackwell/Ampere-tuned DXIL-preserving LLVM 3.7 pass lists executed by
/// `IDxcOptimizer`. Preserves DXIL metadata (`dx.entryPoints`, `dx.resources`,
/// `dx.viewIdState`) and never introduces illegal DXIL types or calls.
///
/// Deliberately excludes `-loop-simplify`, `-licm`, `-gvn`, and `-reassociate`:
/// DXC loop rotation/LICM regresses NVIDIA RT `Proceed` loops (+73%, 3.7 -> 6.4 ms;
/// `funk-larp` `a0ccc41`).
///
/// Wave E.1 (Wall V2-23) Scoped `IDxcOptimizer` modes:
/// - `Standard`: proven Blackwell/Ampere pass list (includes `-early-cse`; empirical
///   E-MID F11 profiling proved omitting `-early-cse` in `IDxcOptimizer` regressed
///   `compute a76402b7158613cf` 8x from 0.181 -> 1.447 ms/f and bloated DXIL p50 +31%!).
/// - `LowPressure`: adds `-bdce` (bit-tracking DCE) on low-pressure non-RT-`Proceed`
///   shaders (`est_vgprs < 48`) without touching RT `Proceed` loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DxcOptMode {
    Standard,
    LowPressure,
    /// `V3-5.2` / `V4-C5` (`LARP_DXC_POST_REMAT=1`): runs AFTER `Module::write()`
    /// (and therefore after Rust `sink_and_rematerialize()`, since `bitcode::Module`
    /// is write-only and DXC exposes no `-sink` pass). Executes only non-hoisting
    /// dead-code/dead-store/CFG cleanup passes — omitting `-early-cse`, `-instcombine`,
    /// and `-sccp` so `IDxcOptimizer` neither re-hoists rematerialized expressions nor
    /// synthesizes un-CSE'd duplicates after remat. Paired with a pre-remat Rust
    /// algebraic/CFG simplification stage in `Shader::prepare_with`.
    PostRemat,
    /// `V4-C5` (`LARP_DXC_POST_REMAT=strict`): like `PostRemat`, and replaces
    /// `-simplifycfg` with `-dxil-remove-dead-blocks` so LLVM 3.7's
    /// `SimplifyCFG::HoistThenElseCodeToIf` cannot hoist rematerialized expressions
    /// across sibling branches.
    PostRematStrict,
    /// `V7-D2` (`LARP_RUST_DXC_OPT=1`, default ON): Rust `opt.rs` has already run
    /// `-sccp`, `-bdce`, `-dse`, and `-instcombine` pre-remat; run only minimal
    /// DXIL finalization/emission without redundant optimization passes.
    RustPreRematEmit,
    /// `V7-D2` (`LARP_RUST_DXC_OPT=1`, default ON): shader ran `sink_and_rematerialize()`,
    /// so skip post-remat `IDxcOptimizer` completely to avoid re-hoisting or
    /// register-pressure blowup, finalizing cleanly in pure Rust.
    SkipPostRemat,
    /// `V7-D2b` (`LARP_RUST_FINALIZE=1`, default ON): run `opt::rust_dxil_finalize()`
    /// in pure Rust (ADCE + GlobalDCE + dead `dx.resources` pruning + exact `SFI0`
    /// bit derivation) and bypass `dxcompiler.dll` completely.
    RustFinalize,
}

impl DxcOptMode {
    pub(crate) fn pass_names(self) -> &'static [&'static str] {
        match self {
            Self::Standard => PASS_NAMES,
            Self::LowPressure => LOW_PRESSURE_PASS_NAMES,
            Self::PostRemat => POST_REMAT_PASS_NAMES,
            Self::PostRematStrict => POST_REMAT_STRICT_PASS_NAMES,
            Self::RustPreRematEmit => RUST_PRE_REMAT_EMIT_PASS_NAMES,
            Self::SkipPostRemat | Self::RustFinalize => &[],
        }
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RUST_DXC_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_RUST_FINALIZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_ALLOW_DXC_FALLBACK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_TLS_DXC_RUNS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_RUST_FINALIZE_OK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_DXC_FALLBACK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_MESH_LDS_ZEROED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_TLS_MESH_ROWS_PRUNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Strictly opt-in diagnostic escape hatch `LARP_ALLOW_DXC_FALLBACK=1` (default OFF).
///
/// Under Phase 4 pure-Rust DXIL finalization (`FN2-SHD.1`), 100% of optimization
/// profiles finalize in pure Rust with zero runtime `dxcompiler.dll` fallback unless
/// this diagnostic switch is explicitly enabled.
pub(crate) fn allow_dxc_fallback() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALLOW_DXC_FALLBACK.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_ALLOW_DXC_FALLBACK")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

#[cfg(test)]
pub(crate) fn with_allow_dxc_fallback<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_ALLOW_DXC_FALLBACK.replace(Some(on));
    let out = f();
    TEST_ALLOW_DXC_FALLBACK.set(prev);
    out
}

#[cfg(test)]
pub(crate) fn tls_phase4_stats() -> FinalizeSummary {
    FinalizeSummary {
        rust_finalize_ok: TEST_TLS_RUST_FINALIZE_OK.get(),
        dxc_fallback_count: TEST_TLS_DXC_FALLBACK.get(),
        mesh_lds_psv0_zeroed: TEST_TLS_MESH_LDS_ZEROED.get(),
        mesh_rows_pruned: TEST_TLS_MESH_ROWS_PRUNED.get(),
    }
}

/// Runtime gate `LARP_RUST_DXC_OPT` (`V7-D2`, default ON; `=0` reverts to legacy
/// `IDxcOptimizer` pass pipeline for clean A/B comparison).
pub(crate) fn rust_dxc_opt_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RUST_DXC_OPT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::bitcode::opt::env_switch_default_on("LARP_RUST_DXC_OPT"))
}

/// Burn-in kill-switch `LARP_RUST_FINALIZE` (`V7-D2b`, default ON; `=0` falls back
/// to `dxcompiler.dll` `RustPreRematEmit` for non-remat shaders).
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

/// Opt-in `LARP_DXC_POST_REMAT` policy (default `Off`).
///
/// Wave 5E `CardTimes` proved merely deleting `-early-cse` while leaving `-instcombine`
/// and `-sccp` after `sink_and_rematerialize()` regressed `c7feccae` +83%, `940c2635`
/// +41%, and `f8f50ab8` +21%. `Cleanup` (`1`/`on`/`true`/`cleanup`) and `Strict`
/// (`strict`/`no-cfg`) instead pair a pre-remat Rust algebraic/CFG simplification stage
/// in `Shader::prepare_with` with strictly non-hoisting DXC cleanup after `Module::write()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PostRematPolicy {
    Off,
    Cleanup,
    Strict,
}

impl PostRematPolicy {
    fn tag(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Cleanup => "cleanup",
            Self::Strict => "strict",
        }
    }
}

fn parse_post_remat_policy(value: Option<&str>) -> PostRematPolicy {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes" | "cleanup") => PostRematPolicy::Cleanup,
        Some("strict" | "nocfg" | "no_cfg" | "no-cfg") => PostRematPolicy::Strict,
        _ => PostRematPolicy::Off,
    }
}

pub(crate) fn post_remat_policy() -> PostRematPolicy {
    static POLICY: OnceLock<PostRematPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        parse_post_remat_policy(std::env::var("LARP_DXC_POST_REMAT").ok().as_deref())
    })
}

pub(crate) fn post_remat_enabled() -> bool {
    post_remat_policy() != PostRematPolicy::Off
}

/// Selects the post-emission `IDxcOptimizer` pass pipeline from `OptSummary` and policy.
///
/// Unless diagnostic escape hatch `LARP_ALLOW_DXC_FALLBACK=1` is explicitly enabled,
/// 100% of optimization profiles (`Standard`, `LowPressure`, `PostRemat*`,
/// `RustPreRematEmit`, etc.) finalize purely in Rust (`SkipPostRemat` / `RustFinalize`)
/// with zero runtime `dxcompiler.dll` fallback.
pub(crate) fn select_mode(
    used_sink_remat: bool,
    has_rt_proceed: bool,
    est_vgprs: usize,
    policy: PostRematPolicy,
) -> DxcOptMode {
    if !allow_dxc_fallback() {
        return if used_sink_remat {
            DxcOptMode::SkipPostRemat
        } else {
            DxcOptMode::RustFinalize
        };
    }
    if rust_dxc_opt_enabled() {
        return if used_sink_remat {
            DxcOptMode::SkipPostRemat
        } else if rust_finalize_enabled() {
            DxcOptMode::RustFinalize
        } else {
            DxcOptMode::RustPreRematEmit
        };
    }
    if used_sink_remat {
        match policy {
            PostRematPolicy::Cleanup => return DxcOptMode::PostRemat,
            PostRematPolicy::Strict => return DxcOptMode::PostRematStrict,
            PostRematPolicy::Off => {}
        }
    }
    if !has_rt_proceed && est_vgprs < 48 {
        DxcOptMode::LowPressure
    } else {
        DxcOptMode::Standard
    }
}

const PASS_NAMES: &[&str] = &[
    "-opt-mod-passes",
    "-hlsl-dxilload",
    "-simplifycfg",
    "-early-cse",
    "-sccp",
    "-instcombine",
    "-adce",
    "-simplifycfg",
    "-early-cse",
    "-dse",
    "-dce",
    "-globaldce",
    "-hlsl-dxilfinalize",
    "-hlsl-dxilemit",
];

const POST_REMAT_PASS_NAMES: &[&str] = &[
    "-opt-mod-passes",
    "-hlsl-dxilload",
    "-adce",
    "-dse",
    "-dce",
    "-simplifycfg",
    "-dce",
    "-globaldce",
    "-hlsl-dxilfinalize",
    "-hlsl-dxilemit",
];

const POST_REMAT_STRICT_PASS_NAMES: &[&str] = &[
    "-opt-mod-passes",
    "-hlsl-dxilload",
    "-adce",
    "-dse",
    "-dxil-remove-dead-blocks",
    "-dce",
    "-globaldce",
    "-hlsl-dxilfinalize",
    "-hlsl-dxilemit",
];

const RUST_PRE_REMAT_EMIT_PASS_NAMES: &[&str] = &[
    "-opt-mod-passes",
    "-hlsl-dxilload",
    "-dce",
    "-globaldce",
    "-hlsl-dxilfinalize",
    "-hlsl-dxilemit",
];

const LOW_PRESSURE_PASS_NAMES: &[&str] = &[
    "-opt-mod-passes",
    "-hlsl-dxilload",
    "-simplifycfg",
    "-early-cse",
    "-sccp",
    "-instcombine",
    "-bdce",
    "-adce",
    "-simplifycfg",
    "-early-cse",
    "-dse",
    "-dce",
    "-globaldce",
    "-hlsl-dxilfinalize",
    "-hlsl-dxilemit",
];

/// Fail-closed growth ceiling: reject optimized bitcode that grew by more than 1/`MAX_GROWTH` (25%).
const MAX_GROWTH: usize = 4;

struct EncodedPasses {
    _storage: Vec<Vec<u16>>,
    ptrs: Vec<*const u16>,
}

// SAFETY: `_storage` is immutable once built inside `OnceLock` and `ptrs`
// exclusively point into `_storage`.
unsafe impl Sync for EncodedPasses {}
unsafe impl Send for EncodedPasses {}

fn encode_pass_list(names: &[&str]) -> EncodedPasses {
    let storage: Vec<Vec<u16>> = names
        .iter()
        .map(|s| s.encode_utf16().chain([0]).collect())
        .collect();
    let ptrs: Vec<*const u16> = storage.iter().map(|w| w.as_ptr()).collect();
    EncodedPasses { _storage: storage, ptrs }
}

fn encoded_passes(mode: DxcOptMode) -> &'static EncodedPasses {
    static STANDARD: OnceLock<EncodedPasses> = OnceLock::new();
    static LOW_PRESSURE: OnceLock<EncodedPasses> = OnceLock::new();
    static POST_REMAT: OnceLock<EncodedPasses> = OnceLock::new();
    static POST_REMAT_STRICT: OnceLock<EncodedPasses> = OnceLock::new();
    static RUST_PRE_REMAT_EMIT: OnceLock<EncodedPasses> = OnceLock::new();
    match mode {
        DxcOptMode::Standard => STANDARD.get_or_init(|| encode_pass_list(PASS_NAMES)),
        DxcOptMode::LowPressure => {
            LOW_PRESSURE.get_or_init(|| encode_pass_list(LOW_PRESSURE_PASS_NAMES))
        }
        DxcOptMode::PostRemat => {
            POST_REMAT.get_or_init(|| encode_pass_list(POST_REMAT_PASS_NAMES))
        }
        DxcOptMode::PostRematStrict => {
            POST_REMAT_STRICT.get_or_init(|| encode_pass_list(POST_REMAT_STRICT_PASS_NAMES))
        }
        DxcOptMode::RustPreRematEmit => {
            RUST_PRE_REMAT_EMIT.get_or_init(|| encode_pass_list(RUST_PRE_REMAT_EMIT_PASS_NAMES))
        }
        DxcOptMode::SkipPostRemat | DxcOptMode::RustFinalize => {
            static EMPTY: OnceLock<EncodedPasses> = OnceLock::new();
            EMPTY.get_or_init(|| encode_pass_list(&[]))
        }
    }
}

/// Locates `dxcompiler.dll` strictly from `LARP_DXC_DLL` -> `LARP_DXC_DIR\dxcompiler.dll` ->
/// beside `larp.exe`. Never falls back to Windows 10 SDK or system PATH at runtime (`12-funk-larp`
/// `b6ce990`: older Windows SDK `dxcompiler.dll` / `dxil.dll` builds crash with `0xC0000005` on
/// SM 6.6 validation). Under `#[cfg(test)]`, Windows Kits 10 SDK is still scanned for offline
/// developer unit tests.
pub fn default_dll_path() -> Option<PathBuf> {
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
    #[cfg(test)]
    {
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
    }
    None
}

/// Fingerprints the active `dxcompiler.dll` (and companion `dxil.dll` beside it) by file
/// size and modification time, together with the active `LARP_DXC_POST_REMAT` policy and
/// pass-list definitions, using BLAKE3 without loading either DLL (`12-funk-larp` `e0e770e3`,
/// `V4-C5`). Keying the shader cache, manifest, and warm-cache on this ensures replacing a
/// DLL in place or switching `LARP_DXC_POST_REMAT` modes invalidates stale outputs cleanly.
pub fn dll_fingerprint() -> Option<[u8; 32]> {
    static FP: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    *FP.get_or_init(|| {
        let dll = default_dll_path()?;
        Some(fingerprint_for_policy(&dll, post_remat_policy()))
    })
}

fn fingerprint_for_policy(dxcompiler_path: &Path, policy: PostRematPolicy) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&fingerprint_dll_pair(dxcompiler_path));
    h.update(b"post_remat_policy=");
    h.update(policy.tag().as_bytes());
    h.update(&[0]);
    h.update(b"rust_dxc_opt=");
    h.update(&[u8::from(rust_dxc_opt_enabled())]);
    h.update(&[0]);
    h.update(b"rust_finalize=");
    h.update(&[u8::from(rust_finalize_enabled())]);
    h.update(&[0]);
    h.update(b"allow_dxc_fallback=");
    h.update(&[u8::from(allow_dxc_fallback())]);
    h.update(&[0]);
    for mode in [
        DxcOptMode::Standard,
        DxcOptMode::LowPressure,
        DxcOptMode::PostRemat,
        DxcOptMode::PostRematStrict,
        DxcOptMode::RustPreRematEmit,
    ] {
        for pass in mode.pass_names() {
            h.update(pass.as_bytes());
            h.update(&[0]);
        }
        h.update(&[0xff]);
    }
    *h.finalize().as_bytes()
}

fn fingerprint_dll_pair(dxcompiler_path: &Path) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let companion_dxil = dxcompiler_path.parent().map(|d| d.join("dxil.dll"));
    let pairs: [(&str, Option<&Path>); 2] = [
        ("dxcompiler.dll", Some(dxcompiler_path)),
        ("dxil.dll", companion_dxil.as_deref()),
    ];
    for (name, path) in pairs {
        h.update(name.as_bytes());
        h.update(&[0]);
        match path.and_then(|p| std::fs::metadata(p).ok()) {
            Some(m) => {
                let modified = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                h.update(&[1]);
                h.update(&m.len().to_le_bytes());
                h.update(&modified.to_le_bytes());
            }
            None => {
                h.update(&[0]);
            }
        }
    }
    *h.finalize().as_bytes()
}

fn load_create_instance() -> Option<CreateInstance> {
    static CREATE: OnceLock<Option<CreateInstance>> = OnceLock::new();
    *CREATE.get_or_init(|| {
        // Never fall back to bare `"dxcompiler.dll"` on the system DLL search path.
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

fn parse_explicit_switch(value: Option<&str>) -> Option<bool> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn enabled_for(explicit: Option<bool>, vendor: u32, wine: bool) -> bool {
    match explicit {
        Some(on) => on,
        // On Windows AMD (`0x1002`) and Intel (`0x8086`), LLVM `-early-cse` undoes
        // `#1723` `heap_index_kinds` guards in `amdxc64.dll` (`+0x861b9f`, `funk-larp` `bf274d2`).
        // Under Wine, vkd3d-proton's `dxil-spirv` structurizer prefers our emitted CFG intact.
        None => !wine && !matches!(vendor, 0x1002 | 0x8086),
    }
}

/// Whether `IDxcOptimizer` is explicitly opted in via `LARP_ALLOW_DXC_FALLBACK=1`
/// and `LARP_DXC_OPT` policy (default OFF: pure-Rust finalization handles 100% of
/// shaders without loading `dxcompiler.dll` at runtime).
pub fn enabled() -> bool {
    if !allow_dxc_fallback() {
        return false;
    }
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        parse_explicit_switch(std::env::var("LARP_DXC_OPT").ok().as_deref())
    });
    enabled_for(explicit, super::host_vendor(), super::on_wine())
}

/// Whether `IDxcOptimizer` is enabled (via `LARP_ALLOW_DXC_FALLBACK=1`) and backed
/// by a loadable `dxcompiler.dll`.
pub fn active() -> bool {
    enabled() && load_create_instance().is_some()
}

/// Always-on Stage 0 summary counters for Phase 4 (`FN2-SHD.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FinalizeSummary {
    pub rust_finalize_ok: u64,
    pub dxc_fallback_count: u64,
    pub mesh_lds_psv0_zeroed: u64,
    pub mesh_rows_pruned: u64,
}

static STATS_OK: AtomicU64 = AtomicU64::new(0);
static STATS_FALLBACK: AtomicU64 = AtomicU64::new(0);
static STATS_RUST_FINALIZED: AtomicU64 = AtomicU64::new(0);
static STATS_DXC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static STATS_DOUBLE_WRITE_SAVED: AtomicU64 = AtomicU64::new(0);
static STATS_MESH_LDS_PSV0_ZEROED: AtomicU64 = AtomicU64::new(0);
static STATS_MESH_ROWS_PRUNED: AtomicU64 = AtomicU64::new(0);
static LOGGED_FALLBACK: AtomicBool = AtomicBool::new(false);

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

pub(crate) fn note_dxc_fallback() {
    ensure_shutdown_log();
    #[cfg(test)]
    TEST_TLS_DXC_FALLBACK.with(|c| c.set(c.get() + 1));
    let n = STATS_DXC_FALLBACK.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(256) {
        log_finalize_summary();
    }
}

pub(crate) fn note_double_write_saved() {
    STATS_DOUBLE_WRITE_SAVED.fetch_add(1, Ordering::Relaxed);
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
        dxc_fallback_count: STATS_DXC_FALLBACK.load(Ordering::Relaxed),
        mesh_lds_psv0_zeroed: STATS_MESH_LDS_PSV0_ZEROED.load(Ordering::Relaxed),
        mesh_rows_pruned: STATS_MESH_ROWS_PRUNED.load(Ordering::Relaxed),
    }
}

/// Stage 0 counters `(rust_finalized, dxc_fallback, double_write_saved)` for `V7-D2a`/`V7-D2b`.
pub fn finalize_stats() -> (u64, u64, u64) {
    (
        STATS_RUST_FINALIZED.load(Ordering::Relaxed),
        STATS_DXC_FALLBACK.load(Ordering::Relaxed),
        STATS_DOUBLE_WRITE_SAVED.load(Ordering::Relaxed),
    )
}

thread_local! {
    static TLS_OPT: RefCell<Option<Option<Optimizer>>> = const { RefCell::new(None) };
}

/// Mode-scoped `IDxcOptimizer` pass runner (Wave E.1): strictly gated behind the
/// opt-in diagnostic escape hatch `LARP_ALLOW_DXC_FALLBACK=1`. Under default
/// settings, returns `None` immediately without loading `dxcompiler.dll`.
pub(crate) fn optimize_with_sfi0_mode(
    bitcode: &[u8],
    dxil_header: &[u8; 24],
    mode: DxcOptMode,
) -> Option<(Vec<u8>, Option<u64>)> {
    if matches!(mode, DxcOptMode::SkipPostRemat | DxcOptMode::RustFinalize) {
        return None;
    }
    if !allow_dxc_fallback() || !enabled() || !bitcode.starts_with(b"BC\xC0\xDE") {
        return None;
    }
    let create_fn = load_create_instance()?;
    note_dxc_fallback();
    #[cfg(test)]
    TEST_TLS_DXC_RUNS.with(|c| c.set(c.get() + 1));
    let passes = encoded_passes(mode);
    let res = TLS_OPT.with(|cell| {
        let mut slot = cell.borrow_mut();
        let opt = slot.get_or_insert_with(|| Optimizer::create(create_fn));
        let Some(opt) = opt.as_ref() else {
            return Err(-2);
        };
        let out = opt.run(bitcode, &passes.ptrs)?;
        if !out.starts_with(b"BC\xC0\xDE") {
            return Err(-3);
        }
        if out.len() > bitcode.len().saturating_add(bitcode.len() / MAX_GROWTH) {
            return Err(-4);
        }
        let mut dxil_part = Vec::with_capacity(24 + out.len());
        dxil_part.extend_from_slice(&dxil_header[..4]);
        dxil_part.extend_from_slice(&(((24 + out.len()) / 4) as u32).to_le_bytes());
        dxil_part.extend_from_slice(&dxil_header[8..20]);
        dxil_part.extend_from_slice(&(out.len() as u32).to_le_bytes());
        dxil_part.extend_from_slice(&out);
        let sfi0 = opt.reflect_sfi0(&dxil_part);
        Ok((out, sfi0))
    });
    match res {
        Ok(pair) => {
            STATS_OK.fetch_add(1, Ordering::Relaxed);
            Some(pair)
        }
        Err(hr) => {
            STATS_FALLBACK.fetch_add(1, Ordering::Relaxed);
            if !LOGGED_FALLBACK.swap(true, Ordering::Relaxed) {
                larp_core::out::stderr(format_args!(
                    "larp-shader: IDxcOptimizer fallback on a module (hr={hr:#x}); using built-in DXIL optimizer\n"
                ));
            }
            None
        }
    }
}

/// Counters `(optimized, fallbacks)` for diagnostics/testing.
pub fn stats() -> (u64, u64) {
    (
        STATS_OK.load(Ordering::Relaxed),
        STATS_FALLBACK.load(Ordering::Relaxed),
    )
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
    use crate::dxbc::{Container, FourCC};
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;

    #[test]
    fn dxc_optimizer_runs_and_passes_dxil_validator() {
        let Some(create_fn) = load_create_instance() else {
            eprintln!("skipping dxc_opt test: dxcompiler.dll not found");
            return;
        };
        let opt = Optimizer::create(create_fn).expect("create IDxcOptimizer");
        let avail = opt.available_passes();
        assert!(!avail.is_empty(), "IDxcOptimizer reported 0 available passes");

        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let c = s.entry;
        let a = s.m.i32(42);
        let b = s.m.i32(10);
        let sum = s.m.bin(c, crate::emit::bitcode::Bin::Add, a, b);
        let zero = s.m.i32(0);
        let _dead = s.m.bin(c, crate::emit::bitcode::Bin::Add, sum, zero);
        s.m.terminate(c, crate::emit::bitcode::Term::Ret);
        let mut container =
            with_allow_dxc_fallback(true, || with_rust_finalize(false, || s.finish()));
        assert!(STATS_OK.load(Ordering::Relaxed) >= 1, "expected IDxcOptimizer to run");
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut container).expect("IDxcOptimizer output failed dxil.dll validation!");
        }

        // 2. Shader with surviving i64 arithmetic: IDxcOptimizer + reflect_sfi0 must keep INT64 valid!
        let mut s2 = Shader::new(false);
        s2.threads = Some([64, 1, 1]);
        let c2 = s2.entry;
        let h_srv = s2.root_srv_handle(0);
        let h_uav = s2.root_uav_handle(1);
        let zero = s2.m.i32(0);
        let undef = s2.m.undef(s2.t.i32);
        let four = s2.m.i32(4);
        let mask1 = s2.m.i8(1);
        let i32t = s2.t.i32;
        let i64t = s2.m.int(64);
        let res_i32 = s2.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let ld = s2.op(c2, "rawBufferLoad.i32", crate::emit::bitcode::Attr::ReadOnly, res_i32, 139, &[h_srv, zero, undef, mask1, four]);
        let x32 = s2.m.extract(c2, ld, 0);
        let x64 = s2.m.cast(c2, crate::emit::bitcode::Cast::ZExt, x32, i64t);
        let mul_k = s2.m.int_const(i64t, 0x1_0000_0003);
        let prod64 = s2.m.bin(c2, crate::emit::bitcode::Bin::Mul, x64, mul_k);
        let sh32 = s2.m.int_const(i64t, 32);
        let hi64 = s2.m.bin(c2, crate::emit::bitcode::Bin::LShr, prod64, sh32);
        let out32 = s2.m.cast(c2, crate::emit::bitcode::Cast::Trunc, hi64, i32t);
        let voidt = s2.t.void;
        s2.op(c2, "rawBufferStore.i32", crate::emit::bitcode::Attr::NoUnwind, voidt, 140, &[h_uav, zero, undef, out32, undef, undef, undef, mask1, four]);
        s2.m.terminate(c2, crate::emit::bitcode::Term::Ret);
        s2.flags = 0x10 | crate::emit::shader::flags::INT64;
        let mut c_survive = s2.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut c_survive).expect("surviving i64 shader failed dxil.dll validation");
        }

        // 3. Shader with eliminable i64 (zext + shl 2 + trunc): IDxcOptimizer narrows to i32 AND drops INT64 cleanly!
        let mut s3 = Shader::new(false);
        s3.threads = Some([64, 1, 1]);
        let c3 = s3.entry;
        let h_srv3 = s3.root_srv_handle(0);
        let h_uav3 = s3.root_uav_handle(1);
        let zero3 = s3.m.i32(0);
        let undef3 = s3.m.undef(s3.t.i32);
        let four3 = s3.m.i32(4);
        let mask3 = s3.m.i8(1);
        let i32t3 = s3.t.i32;
        let i64t3 = s3.m.int(64);
        let res_i32_3 = s3.m.named_struct("dx.types.ResRet.i32", vec![i32t3; 5]);
        let ld3 = s3.op(c3, "rawBufferLoad.i32", crate::emit::bitcode::Attr::ReadOnly, res_i32_3, 139, &[h_srv3, zero3, undef3, mask3, four3]);
        let x32_3 = s3.m.extract(c3, ld3, 0);
        let x64_3 = s3.m.cast(c3, crate::emit::bitcode::Cast::ZExt, x32_3, i64t3);
        let sh2 = s3.m.int_const(i64t3, 2);
        let shifted64 = s3.m.bin(c3, crate::emit::bitcode::Bin::Shl, x64_3, sh2);
        let out32_3 = s3.m.cast(c3, crate::emit::bitcode::Cast::Trunc, shifted64, i32t3);
        let voidt3 = s3.t.void;
        s3.op(c3, "rawBufferStore.i32", crate::emit::bitcode::Attr::NoUnwind, voidt3, 140, &[h_uav3, zero3, undef3, out32_3, undef3, undef3, undef3, mask3, four3]);
        s3.m.terminate(c3, crate::emit::bitcode::Term::Ret);
        s3.flags = 0x10 | crate::emit::shader::flags::INT64;
        let mut c_elim = s3.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut c_elim).expect("eliminated i64 shader failed dxil.dll validation");
        }

        // 4. Native SM 6.2/6.6 `half` shader: test bitcast i16 <-> half, fadd/fmul/fdiv half,
        //    dx.op.unary.f16 / binary.f16 / tertiary.f16, fptrunc, fpext through IDxcOptimizer + dxil.dll!
        let mut s4 = Shader::new(false);
        s4.threads = Some([64, 1, 1]);
        let c4 = s4.entry;
        let h_srv4 = s4.root_srv_handle(0);
        let h_uav4 = s4.root_uav_handle(1);
        let zero4 = s4.m.i32(0);
        let undef4 = s4.m.undef(s4.t.i32);
        let four4 = s4.m.i32(4);
        let mask4 = s4.m.i8(1);
        let i32t4 = s4.t.i32;
        let i16t4 = s4.m.int(16);
        let f16t4 = s4.m.half();
        let f32t4 = s4.t.f32;
        let res_i32_4 = s4.m.named_struct("dx.types.ResRet.i32", vec![i32t4; 5]);
        let ld4 = s4.op(c4, "rawBufferLoad.i32", crate::emit::bitcode::Attr::ReadOnly, res_i32_4, 139, &[h_srv4, zero4, undef4, mask4, four4]);
        let raw32 = s4.m.extract(c4, ld4, 0);
        let lo16 = s4.m.cast(c4, crate::emit::bitcode::Cast::Trunc, raw32, i16t4);
        let ha = s4.m.cast(c4, crate::emit::bitcode::Cast::Bitcast, lo16, f16t4);
        let k16 = s4.m.i32(16);
        let hi32 = s4.m.bin(c4, crate::emit::bitcode::Bin::LShr, raw32, k16);
        let hi16 = s4.m.cast(c4, crate::emit::bitcode::Cast::Trunc, hi32, i16t4);
        let hb = s4.m.cast(c4, crate::emit::bitcode::Cast::Bitcast, hi16, f16t4);
        let one_h = s4.m.f16(0x3C00);
        let fma_h = s4.op(c4, "tertiary.f16", crate::emit::bitcode::Attr::ReadNone, f16t4, 46, &[ha, hb, one_h]);
        let max_h = s4.op(c4, "binary.f16", crate::emit::bitcode::Attr::ReadNone, f16t4, 35, &[fma_h, hb]);
        let sat_h = s4.op(c4, "unary.f16", crate::emit::bitcode::Attr::ReadNone, f16t4, 7, &[max_h]);
        let f32_v = s4.m.cast(c4, crate::emit::bitcode::Cast::FpExt, sat_h, f32t4);
        let back_h = s4.m.cast(c4, crate::emit::bitcode::Cast::FpTrunc, f32_v, f16t4);
        let sum_h = s4.m.bin(c4, crate::emit::bitcode::Bin::Add, back_h, ha);
        let out_i16 = s4.m.cast(c4, crate::emit::bitcode::Cast::Bitcast, sum_h, i16t4);
        let out_i32 = s4.m.cast(c4, crate::emit::bitcode::Cast::ZExt, out_i16, i32t4);
        let voidt4 = s4.t.void;
        s4.op(c4, "rawBufferStore.i32", crate::emit::bitcode::Attr::NoUnwind, voidt4, 140, &[h_uav4, zero4, undef4, out_i32, undef4, undef4, undef4, mask4, four4]);
        s4.m.terminate(c4, crate::emit::bitcode::Term::Ret);
        s4.flags = 0x10;
        let mut c_half = s4.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut c_half).expect("native half shader failed dxil.dll validation");
        }
        if let Some(ir) = disassemble_dxil(&c_half) {
            assert!(ir.contains("dx.op.tertiary.f16"), "expected tertiary.f16:\n{ir}");
            assert!(ir.contains("fadd fast half") || ir.contains("fadd half"), "expected native fadd half:\n{ir}");
        }

        // 5. Pixel shader with `EARLY_DEPTH` (`ForceEarlyDepthStencil`) and a stale
        //    `SAMPLER_HEAP` bit: `reflect_sfi0` must mask out `D3D_SHADER_REQUIRES_EARLY_DEPTH_STENCIL`
        //    (`0x2`, not a valid SM 6.x `SFI0` bit) and `DXC_DERIVABLE_FLAGS` must let
        //    `-hlsl-dxilfinalize` drop unused `SAMPLER_HEAP`.
        let mut s5 = Shader::new(true);
        let c5 = s5.entry;
        s5.outputs.push(crate::emit::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        });
        let zero_i32 = s5.m.i32(0);
        let one_f32 = s5.m.f32(1.0f32.to_bits());
        let voidt5 = s5.t.void;
        for col in 0..4u8 {
            let c = s5.m.i8(col);
            s5.op(
                c5,
                "storeOutput.f32",
                crate::emit::bitcode::Attr::NoUnwind,
                voidt5,
                5,
                &[zero_i32, zero_i32, c, one_f32],
            );
        }
        s5.m.terminate(c5, crate::emit::bitcode::Term::Ret);
        s5.flags = crate::emit::shader::flags::EARLY_DEPTH | crate::emit::shader::flags::SAMPLER_HEAP;
        let mut c_ps = s5.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut c_ps)
                .expect("EARLY_DEPTH + dead SAMPLER_HEAP PS failed dxil.dll validation");
        }

        // 6. Compute shader whose `lds_dwords` grows AFTER `Shader::lds()` was materialized
        //    (e.g., `alloc_exchange_slot` in `LARP_EXCHANGE_OPT`): `sync_lds_size()` must resize
        //    `@lds` and all prior GEPs so dedicated exchange slots stay strictly in bounds.
        let mut s6 = Shader::new(false);
        s6.threads = Some([64, 1, 1]);
        s6.lds_dwords = 8;
        let c6 = s6.entry;
        let lds6 = s6.lds();
        let idx0 = s6.m.i32(0);
        let p0 = s6.m.element(c6, lds6, idx0);
        let val0 = s6.m.i32(42);
        s6.m.store(c6, p0, val0);
        // Grow LDS after `@lds` was already created with [8 x i32].
        s6.lds_dwords = 24;
        let idx20 = s6.m.i32(20);
        let p20 = s6.m.element(c6, lds6, idx20);
        s6.m.store(c6, p20, val0);
        let mode6 = s6.m.i32(9);
        let voidt6 = s6.t.void;
        s6.op(c6, "barrier", crate::emit::bitcode::Attr::NoDuplicate, voidt6, 80, &[mode6]);
        let _r0 = s6.m.load(c6, p0);
        let _r20 = s6.m.load(c6, p20);
        s6.m.terminate(c6, crate::emit::bitcode::Term::Ret);
        s6.sync_lds_size();
        let mut c_lds = s6.finish();
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut c_lds)
                .expect("resized @lds compute shader failed dxil.dll validation");
        }
        if let Some(ir) = disassemble_dxil(&c_lds) {
            assert!(
                ir.contains("[24 x i32]"),
                "expected resized [24 x i32] @lds in DXIL:\n{ir}"
            );
            assert!(
                !ir.contains("[8 x i32]"),
                "stale [8 x i32] GEP remained after sync_lds_size:\n{ir}"
            );
        }

        // 7. Wave E.1 / V4-C5: verify all `DxcOptMode` pass lists run cleanly in
        //    `IDxcOptimizer`, preserve valid DXIL bitcode, and pass `dxil.dll` validation.
        assert!(LOW_PRESSURE_PASS_NAMES.contains(&"-bdce"));
        let c7 = Container::parse(&c_lds).expect("parse c_lds");
        let dxil_part7 = c7.part(FourCC::DXIL).expect("DXIL").data;
        let mut hdr7 = [0u8; 24];
        hdr7.copy_from_slice(&dxil_part7[..24]);
        let bc7 = &dxil_part7[24..];
        let mut val7 = Validator::load(Validator::default_path().as_deref()).ok();
        with_allow_dxc_fallback(true, || {
            assert!(
                matches!(with_rust_dxc_opt(true, || select_mode(true, false, 90, PostRematPolicy::Off)), DxcOptMode::SkipPostRemat)
            );
            assert!(
                matches!(
                    with_rust_dxc_opt(true, || with_rust_finalize(true, || select_mode(false, false, 32, PostRematPolicy::Off))),
                    DxcOptMode::RustFinalize
                )
            );
            assert!(
                matches!(
                    with_rust_dxc_opt(true, || with_rust_finalize(false, || select_mode(false, false, 32, PostRematPolicy::Off))),
                    DxcOptMode::RustPreRematEmit
                )
            );
            assert!(
                matches!(with_rust_dxc_opt(false, || select_mode(true, false, 90, PostRematPolicy::Strict)), DxcOptMode::PostRematStrict)
            );
            assert!(
                matches!(with_rust_dxc_opt(false, || select_mode(false, false, 32, PostRematPolicy::Off)), DxcOptMode::LowPressure)
            );
            assert!(
                !RUST_PRE_REMAT_EMIT_PASS_NAMES
                    .iter()
                    .any(|&p| matches!(p, "-instcombine" | "-sccp" | "-bdce" | "-dse" | "-early-cse"))
            );
            for mode in [
                DxcOptMode::Standard,
                DxcOptMode::LowPressure,
                DxcOptMode::PostRemat,
                DxcOptMode::PostRematStrict,
                DxcOptMode::RustPreRematEmit,
            ] {
                let (opt_bc, sfi0) = optimize_with_sfi0_mode(bc7, &hdr7, mode)
                    .unwrap_or_else(|| panic!("DXC mode {mode:?} pass list failed"));
                assert!(opt_bc.starts_with(b"BC\xC0\xDE"));
                let sfi0 = sfi0.expect("reflected SFI0");
                if let Some(ref mut v) = val7 {
                    let mut new_dxil = Vec::with_capacity(24 + opt_bc.len());
                    new_dxil.extend_from_slice(&dxil_part7[..4]);
                    new_dxil.extend_from_slice(&(((24 + opt_bc.len()) / 4) as u32).to_le_bytes());
                    new_dxil.extend_from_slice(&dxil_part7[8..20]);
                    new_dxil.extend_from_slice(&(opt_bc.len() as u32).to_le_bytes());
                    new_dxil.extend_from_slice(&opt_bc);
                    let sfi_bytes = sfi0.to_le_bytes();
                    let owned: Vec<([u8; 4], Vec<u8>)> = c7
                        .parts
                        .iter()
                        .map(|p| {
                            let d = if p.fourcc == FourCC::DXIL {
                                new_dxil.clone()
                            } else if p.fourcc.0 == *b"SFI0" {
                                sfi_bytes.to_vec()
                            } else {
                                p.data.to_vec()
                            };
                            (p.fourcc.0, d)
                        })
                        .collect();
                    let refs: Vec<(&[u8; 4], &[u8])> =
                        owned.iter().map(|(cc, d)| (cc, d.as_slice())).collect();
                    let mut rebuilt = crate::emit::container::build(&refs);
                    v.validate(&mut rebuilt)
                        .unwrap_or_else(|e| panic!("DXC mode {mode:?} failed dxil.dll validation: {e}"));
                }
            }
        });
    }

    #[test]
    #[ignore = "inspect IDxcOptimizer IR reduction and flags on real shaders"]
    fn inspect_dxc_opt_effect() {
        let create_fn = load_create_instance().expect("dxcompiler.dll");
        let opt = Optimizer::create(create_fn).expect("create IDxcOptimizer");
        let mut avail = opt.available_passes();
        avail.sort();
        eprintln!("ALL {} PASSES: {:?}", avail.len(), avail);

        let scratch = PathBuf::from(
            std::env::var_os("LARP_DXC_TEST_DXIL")
                .expect("set LARP_DXC_TEST_DXIL to a .dxil file path"),
        );
        let data = std::fs::read(&scratch).expect("read LARP_DXC_TEST_DXIL");
        let c = Container::parse(&data).expect("parse container");
        let dxil_part = c.part(FourCC::DXIL).expect("DXIL").data;
        let bc = &dxil_part[24..];
        let passes = encoded_passes(DxcOptMode::Standard);
        let new_bc = opt.run(bc, &passes.ptrs).expect("opt.run");
        let mut new_dxil = Vec::with_capacity(24 + new_bc.len());
        new_dxil.extend_from_slice(&dxil_part[..4]);
        new_dxil.extend((((24 + new_bc.len()) / 4) as u32).to_le_bytes());
        new_dxil.extend_from_slice(&dxil_part[8..20]);
        new_dxil.extend((new_bc.len() as u32).to_le_bytes());
        new_dxil.extend_from_slice(&new_bc);
        let mut owned_parts: Vec<([u8; 4], Vec<u8>)> = Vec::new();
        for p in &c.parts {
            if p.fourcc == FourCC::DXIL {
                owned_parts.push((p.fourcc.0, new_dxil.clone()));
            } else {
                owned_parts.push((p.fourcc.0, p.data.to_vec()));
            }
        }
        let refs: Vec<(&[u8; 4], &[u8])> = owned_parts.iter().map(|(cc, d)| (cc, d.as_slice())).collect();
        let rebuilt = crate::emit::container::build(&refs);
        let out_path = scratch.with_file_name("test_1bb_opt.dxil");
        std::fs::write(&out_path, &rebuilt).expect("write test_1bb_opt.dxil");
        eprintln!("Wrote {} ({} -> {} bytes)", out_path.display(), data.len(), rebuilt.len());
    }

    #[test]
    #[ignore = "read-only stress test against local shader cache"]
    fn corpus_validate_real_shaders() {
        let create_fn = load_create_instance().expect("dxcompiler.dll");
        let opt = Optimizer::create(create_fn).expect("create IDxcOptimizer");
        let mut v = Validator::load(Validator::default_path().as_deref()).expect("dxil.dll");
        let local = std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA");
        let root = PathBuf::from(local).join(r"larp\cache\shaders");
        let passes = encoded_passes(DxcOptMode::Standard);
        let mut tested = 0usize;
        let mut orig_valid = 0usize;
        let mut opt_ok = 0usize;
        let mut opt_valid = 0usize;
        let mut opt_fail = 0usize;
        let mut val_fail = 0usize;
        let mut in_bytes = 0usize;
        let mut out_bytes = 0usize;
        let mut in_lines = 0usize;
        let mut out_lines = 0usize;
        let t0 = std::time::Instant::now();
        let mut first_errors: Vec<String> = Vec::new();

        'outer: for sub in std::fs::read_dir(&root).expect("read shaders dir").flatten() {
            let Ok(files) = std::fs::read_dir(sub.path()) else { continue };
            for f in files.flatten() {
                if tested >= 300 {
                    break 'outer;
                }
                let Ok(data) = std::fs::read(f.path()) else { continue };
                if data.len() < 16 || &data[0..4] != b"VSH1" {
                    continue;
                }
                let dxil_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
                if 12 + dxil_len > data.len() {
                    continue;
                }
                let container_bytes = &data[12..12 + dxil_len];
                let Ok(c) = Container::parse(container_bytes) else { continue };
                let Some(dxil_part) = c.part(FourCC::DXIL).map(|p| p.data) else { continue };
                if dxil_part.len() < 28 || &dxil_part[24..28] != b"BC\xc0\xde" {
                    continue;
                }
                let mut orig_copy = container_bytes.to_vec();
                if v.validate(&mut orig_copy).is_err() {
                    continue;
                }
                orig_valid += 1;
                tested += 1;
                let bc = &dxil_part[24..];
                in_bytes += bc.len();
                if tested <= 50 {
                    if let Ok((_, txt)) = opt.run_with_text(bc, &[]) {
                        if tested == 1 {
                            eprintln!("SAMPLE IN TXT (len={}): {:?}", txt.len(), &txt[..txt.len().min(300)]);
                        }
                        in_lines += txt.lines().filter(|l| l.starts_with("  ") && !l.trim_start().starts_with(';')).count();
                    }
                }
                let res = if tested <= 50 {
                    opt.run_with_text(bc, &passes.ptrs).map(|(b, txt)| {
                        if tested == 1 {
                            eprintln!("SAMPLE OUT TXT (len={}): {:?}", txt.len(), &txt[..txt.len().min(300)]);
                        }
                        out_lines += txt.lines().filter(|l| l.starts_with("  ") && !l.trim_start().starts_with(';')).count();
                        b
                    })
                } else {
                    opt.run(bc, &passes.ptrs)
                };
                match res {
                    Ok(new_bc) => {
                        opt_ok += 1;
                        out_bytes += new_bc.len();
                        let mut new_dxil = Vec::with_capacity(24 + new_bc.len());
                        new_dxil.extend_from_slice(&dxil_part[..4]);
                        new_dxil.extend((((24 + new_bc.len()) / 4) as u32).to_le_bytes());
                        new_dxil.extend_from_slice(&dxil_part[8..20]);
                        new_dxil.extend((new_bc.len() as u32).to_le_bytes());
                        new_dxil.extend_from_slice(&new_bc);
                        let mut owned_parts: Vec<([u8; 4], Vec<u8>)> = Vec::new();
                        for p in &c.parts {
                            if p.fourcc == FourCC::DXIL {
                                owned_parts.push((p.fourcc.0, new_dxil.clone()));
                            } else {
                                owned_parts.push((p.fourcc.0, p.data.to_vec()));
                            }
                        }
                        let refs: Vec<(&[u8; 4], &[u8])> = owned_parts
                            .iter()
                            .map(|(cc, d)| (cc, d.as_slice()))
                            .collect();
                        let mut rebuilt = crate::emit::container::build(&refs);
                        match v.validate(&mut rebuilt) {
                            Ok(()) => opt_valid += 1,
                            Err(e) => {
                                val_fail += 1;
                                if first_errors.len() < 10 {
                                    first_errors.push(format!("{}: {}", f.file_name().to_string_lossy(), e.trim()));
                                }
                            }
                        }
                    }
                    Err(hr) => {
                        opt_fail += 1;
                        if first_errors.len() < 10 {
                            first_errors.push(format!("{}: opt hr={hr:#x}", f.file_name().to_string_lossy()));
                        }
                    }
                }
            }
        }
        let elapsed = t0.elapsed();
        eprintln!(
            "CORPUS: tested={tested} orig_valid={orig_valid} opt_ok={opt_ok} opt_valid={opt_valid} opt_fail={opt_fail} val_fail={val_fail} in={in_bytes}B out={out_bytes}B ({:.1}%) ir_insts(first 50): {in_lines} -> {out_lines} ({:.1}%) elapsed={:.2}s ({:.2} ms/shader)",
            (out_bytes as f64 / in_bytes.max(1) as f64) * 100.0,
            (out_lines as f64 / in_lines.max(1) as f64) * 100.0,
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1000.0 / tested.max(1) as f64
        );
        for err in &first_errors {
            eprintln!("  ERR: {err}");
        }
        assert_eq!(val_fail, 0, "IDxcOptimizer produced DXIL rejected by dxil.dll!");
    }

    #[test]
    fn blackwell_pass_list_and_vendor_defaults() {
        for forbidden in ["-licm", "-gvn", "-loop-simplify", "-reassociate", "-bdce"] {
            assert!(
                !PASS_NAMES.contains(&forbidden),
                "PASS_NAMES must not contain Blackwell-regressing or high-cost pass {forbidden}"
            );
        }
        assert!(enabled_for(None, 0x10DE, false), "NVIDIA native default ON");
        assert!(enabled_for(None, 0, false), "unknown/test default ON");
        assert!(!enabled_for(None, 0x1002, false), "AMD native default OFF (#1723)");
        assert!(!enabled_for(None, 0x8086, false), "Intel native default OFF");
        assert!(!enabled_for(None, 0x10DE, true), "Wine default OFF");
        assert!(enabled_for(Some(true), 0x1002, false), "explicit override ON");
        assert!(!enabled_for(Some(false), 0x10DE, false), "explicit override OFF");
    }

    #[test]
    fn post_remat_pass_lists_policy_and_fingerprints() {
        assert_eq!(parse_post_remat_policy(None), PostRematPolicy::Off);
        assert_eq!(parse_post_remat_policy(Some("")), PostRematPolicy::Off);
        assert_eq!(parse_post_remat_policy(Some("0")), PostRematPolicy::Off);
        assert_eq!(parse_post_remat_policy(Some("off")), PostRematPolicy::Off);
        assert_eq!(parse_post_remat_policy(Some("bogus")), PostRematPolicy::Off);
        for v in ["1", "on", "true", "yes", "cleanup", " TRUE "] {
            assert_eq!(parse_post_remat_policy(Some(v)), PostRematPolicy::Cleanup, "{v:?}");
        }
        for v in ["strict", "nocfg", "no_cfg", "no-cfg", " STRICT "] {
            assert_eq!(parse_post_remat_policy(Some(v)), PostRematPolicy::Strict, "{v:?}");
        }

        // Legacy `IDxcOptimizer` mode (`LARP_ALLOW_DXC_FALLBACK=1` + `LARP_RUST_DXC_OPT=0`)
        // keeps LowPressure/Standard/PostRemat strictly as an explicit diagnostic escape hatch.
        with_allow_dxc_fallback(true, || {
            with_rust_dxc_opt(false, || {
                assert_eq!(select_mode(true, false, 32, PostRematPolicy::Off), DxcOptMode::LowPressure);
                assert_eq!(select_mode(true, true, 32, PostRematPolicy::Off), DxcOptMode::Standard);
                assert_eq!(select_mode(false, false, 32, PostRematPolicy::Cleanup), DxcOptMode::LowPressure);
                assert_eq!(select_mode(false, false, 64, PostRematPolicy::Strict), DxcOptMode::Standard);
                assert_eq!(select_mode(true, false, 32, PostRematPolicy::Cleanup), DxcOptMode::PostRemat);
                assert_eq!(select_mode(true, true, 96, PostRematPolicy::Cleanup), DxcOptMode::PostRemat);
                assert_eq!(select_mode(true, true, 96, PostRematPolicy::Strict), DxcOptMode::PostRematStrict);
            });
            with_rust_dxc_opt(true, || {
                assert_eq!(select_mode(true, false, 32, PostRematPolicy::Off), DxcOptMode::SkipPostRemat);
                assert_eq!(select_mode(true, true, 96, PostRematPolicy::Strict), DxcOptMode::SkipPostRemat);
                with_rust_finalize(true, || {
                    assert_eq!(select_mode(false, false, 32, PostRematPolicy::Off), DxcOptMode::RustFinalize);
                    assert_eq!(select_mode(false, true, 64, PostRematPolicy::Off), DxcOptMode::RustFinalize);
                });
                with_rust_finalize(false, || {
                    assert_eq!(select_mode(false, false, 32, PostRematPolicy::Off), DxcOptMode::RustPreRematEmit);
                    assert_eq!(select_mode(false, true, 64, PostRematPolicy::Off), DxcOptMode::RustPreRematEmit);
                });
            });
        });
        assert_eq!(DxcOptMode::RustFinalize.pass_names(), &[] as &[&str]);
        let before_stats = finalize_stats();
        let before_tls_runs = TEST_TLS_DXC_RUNS.get();
        let mut s_rf = Shader::new(false);
        s_rf.threads = Some([64, 1, 1]);
        let b_rf = s_rf.entry;
        let h_srv = s_rf.root_srv_handle(0);
        let h_uav = s_rf.root_uav_handle(1);
        let _dead_cbv = s_rf.root_cbv_handle(2);
        let z = s_rf.m.i32(0);
        let u = s_rf.m.undef(s_rf.t.i32);
        let four = s_rf.m.i32(4);
        let m1 = s_rf.m.i8(1);
        let res_i32 = s_rf.m.named_struct("dx.types.ResRet.i32", vec![s_rf.t.i32; 5]);
        let ld = s_rf.op(b_rf, "rawBufferLoad.i32", crate::emit::bitcode::Attr::ReadOnly, res_i32, 139, &[h_srv, z, u, m1, four]);
        let x32 = s_rf.m.extract(b_rf, ld, 0);
        let voidt = s_rf.t.void;
        s_rf.op(b_rf, "rawBufferStore.i32", crate::emit::bitcode::Attr::NoUnwind, voidt, 140, &[h_uav, z, u, x32, u, u, u, m1, four]);
        s_rf.m.terminate(b_rf, crate::emit::bitcode::Term::Ret);
        let mut rf_dxil = with_rust_dxc_opt(true, || with_rust_finalize(true, || s_rf.finish()));
        let after_stats = finalize_stats();
        assert_eq!(TEST_TLS_DXC_RUNS.get(), before_tls_runs, "RustFinalize must bypass dxcompiler.dll");
        assert!(after_stats.0 > before_stats.0, "rust_finalized counter must increment");
        if active() {
            assert!(after_stats.2 > before_stats.2, "double_write_saved counter must increment when dxc_active");
        }
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            v.validate(&mut rf_dxil).expect("RustFinalize output with dead CBV failed dxil.dll validation");
        }
        // Fingerprint must also change when `LARP_RUST_FINALIZE` or `LARP_ALLOW_DXC_FALLBACK` toggles.
        let dummy_rf = Path::new("nonexistent-dxcompiler.dll");
        let fp_rf_on = with_rust_finalize(true, || fingerprint_for_policy(dummy_rf, PostRematPolicy::Off));
        let fp_rf_off = with_rust_finalize(false, || fingerprint_for_policy(dummy_rf, PostRematPolicy::Off));
        assert_ne!(fp_rf_on, fp_rf_off);
        let fp_fb_off = with_allow_dxc_fallback(false, || fingerprint_for_policy(dummy_rf, PostRematPolicy::Off));
        let fp_fb_on = with_allow_dxc_fallback(true, || fingerprint_for_policy(dummy_rf, PostRematPolicy::Off));
        assert_ne!(fp_fb_off, fp_fb_on);

        let forbidden_post_remat = [
            "-early-cse",
            "-instcombine",
            "-sccp",
            "-ipsccp",
            "-licm",
            "-gvn",
            "-dxil-gvn-hoist",
            "-reassociate",
            "-mldst-motion",
            "-loop-simplify",
        ];
        for mode in [DxcOptMode::PostRemat, DxcOptMode::PostRematStrict] {
            let passes = mode.pass_names();
            assert_eq!(passes.first(), Some(&"-opt-mod-passes"));
            assert_eq!(passes.get(1), Some(&"-hlsl-dxilload"));
            assert_eq!(passes.get(passes.len() - 2), Some(&"-hlsl-dxilfinalize"));
            assert_eq!(passes.last(), Some(&"-hlsl-dxilemit"));
            assert!(passes.contains(&"-adce"), "{mode:?} needs -adce");
            assert!(passes.contains(&"-dce"), "{mode:?} needs -dce");
            for bad in forbidden_post_remat {
                assert!(
                    !passes.contains(&bad),
                    "{mode:?} must omit hoisting/re-combining pass {bad}"
                );
            }
        }
        assert!(DxcOptMode::PostRemat.pass_names().contains(&"-simplifycfg"));
        assert!(!DxcOptMode::PostRematStrict.pass_names().contains(&"-simplifycfg"));
        assert!(DxcOptMode::PostRematStrict.pass_names().contains(&"-dxil-remove-dead-blocks"));

        // Fingerprints must be deterministic and pairwise-distinct across all policies.
        let dummy = Path::new("nonexistent-dxcompiler.dll");
        let fp_off = fingerprint_for_policy(dummy, PostRematPolicy::Off);
        let fp_off_2 = fingerprint_for_policy(dummy, PostRematPolicy::Off);
        let fp_clean = fingerprint_for_policy(dummy, PostRematPolicy::Cleanup);
        let fp_strict = fingerprint_for_policy(dummy, PostRematPolicy::Strict);
        assert_eq!(fp_off, fp_off_2);
        assert_ne!(fp_off, fp_clean);
        assert_ne!(fp_off, fp_strict);
        assert_ne!(fp_clean, fp_strict);
    }

    #[test]
    fn default_pure_rust_finalizer_zero_dxc_fallback_all_profiles() {
        assert!(!allow_dxc_fallback(), "LARP_ALLOW_DXC_FALLBACK must default OFF");
        assert!(!enabled(), "dxc_opt::enabled() must be false without LARP_ALLOW_DXC_FALLBACK=1");
        assert!(!active(), "dxc_opt::active() must be false without LARP_ALLOW_DXC_FALLBACK=1");

        // Every combination of switches, policies, remat, RT Proceed, and VGPR pressure
        // must route purely to Rust (`SkipPostRemat` / `RustFinalize`) by default.
        for rust_opt in [false, true] {
            for rust_fin in [false, true] {
                for policy in [PostRematPolicy::Off, PostRematPolicy::Cleanup, PostRematPolicy::Strict] {
                    for has_rt in [false, true] {
                        for vgprs in [16usize, 96usize] {
                            let mode_no_remat = with_rust_dxc_opt(rust_opt, || {
                                with_rust_finalize(rust_fin, || {
                                    select_mode(false, has_rt, vgprs, policy)
                                })
                            });
                            assert_eq!(mode_no_remat, DxcOptMode::RustFinalize);
                            let mode_remat = with_rust_dxc_opt(rust_opt, || {
                                with_rust_finalize(rust_fin, || {
                                    select_mode(true, has_rt, vgprs, policy)
                                })
                            });
                            assert_eq!(mode_remat, DxcOptMode::SkipPostRemat);
                        }
                    }
                }
            }
        }

        let before = tls_phase4_stats();
        let before_runs = TEST_TLS_DXC_RUNS.get();
        let before_global = finalize_summary();
        let dummy_hdr = [0u8; 24];
        for mode in [
            DxcOptMode::Standard,
            DxcOptMode::LowPressure,
            DxcOptMode::PostRemat,
            DxcOptMode::PostRematStrict,
            DxcOptMode::RustPreRematEmit,
            DxcOptMode::SkipPostRemat,
            DxcOptMode::RustFinalize,
        ] {
            assert!(
                optimize_with_sfi0_mode(b"BC\xC0\xDE\0\0\0\0", &dummy_hdr, mode).is_none(),
                "mode {mode:?} must not invoke dxcompiler.dll when LARP_ALLOW_DXC_FALLBACK is off"
            );
        }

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
        assert_eq!(TEST_TLS_DXC_RUNS.get(), before_runs, "dxcompiler.dll must never execute by default");
        assert_eq!(after.dxc_fallback_count, before.dxc_fallback_count, "dxc_fallback_count must stay 0");
        assert_eq!(after.rust_finalize_ok, before.rust_finalize_ok + 1, "rust_finalize_ok must increment");
        assert!(finalize_summary().rust_finalize_ok > before_global.rust_finalize_ok);
    }
}
