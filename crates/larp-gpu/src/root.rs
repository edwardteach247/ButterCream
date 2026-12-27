//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
const EXCEPTION_EXECUTE_HANDLER: i32 = 1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

static SERIALIZE_FAULTS: AtomicU64 = AtomicU64::new(0);

/// Stage 0 count of access violations caught by the `root.rs` SEH serializer guard (`W20E-2`).
pub fn serialize_fault_count() -> u64 {
    SERIALIZE_FAULTS.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RootSerializeFault {
    caught: bool,
    exception_code: u32,
    instruction: usize,
    fault_address: usize,
}

impl RootSerializeFault {
    const NONE: Self = Self {
        caught: false,
        exception_code: 0,
        instruction: 0,
        fault_address: 0,
    };
}

thread_local! {
    static LAST_SERIALIZE_FAULT: std::cell::Cell<RootSerializeFault> =
        const { std::cell::Cell::new(RootSerializeFault::NONE) };
}

#[repr(C)]
struct RawExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *const RawExceptionRecord,
    exception_address: *const c_void,
    number_parameters: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct RawExceptionPointers {
    exception_record: *const RawExceptionRecord,
    context_record: *mut c_void,
}

#[inline]
const fn should_catch_root_exception(exception_code: u32, exception_flags: u32) -> bool {
    exception_code == EXCEPTION_ACCESS_VIOLATION && exception_flags == 0
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[unsafe(no_mangle)]
extern "system" fn larp_root_seh_filter(
    ep: *const RawExceptionPointers,
    _establisher_frame: *mut c_void,
) -> i32 {
    if ep.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Windows SEH passes valid `EXCEPTION_POINTERS` while dispatching.
    let rec = unsafe { (*ep).exception_record };
    if rec.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: non-null exception record for active fault.
    let r = unsafe { &*rec };
    if !should_catch_root_exception(r.exception_code, r.exception_flags) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_address = if r.number_parameters >= 2 {
        r.exception_information[1]
    } else {
        0
    };
    LAST_SERIALIZE_FAULT.set(RootSerializeFault {
        caught: true,
        exception_code: r.exception_code,
        instruction: r.exception_address as usize,
        fault_address,
    });
    EXCEPTION_EXECUTE_HANDLER
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl larp_root_guard_serialize",
    "larp_root_guard_serialize:",
    ".seh_proc larp_root_guard_serialize",
    ".seh_handler __C_specific_handler, @except",
    "sub rsp, 0x28",
    ".seh_stackalloc 0x28",
    ".seh_endprologue",
    "mov r10, rcx",
    "mov rcx, rdx",
    "mov edx, r8d",
    "mov r8, r9",
    "mov r9, qword ptr [rsp + 0x50]",
    ".Llarp_root_s_begin:",
    "call r10",
    "jmp .Llarp_root_s_done",
    ".Llarp_root_s_end:",
    ".Llarp_root_s_handler:",
    "mov eax, 0x80004005",
    ".Llarp_root_s_done:",
    "add rsp, 0x28",
    "ret",
    ".seh_handlerdata",
    ".long 1",
    ".long .Llarp_root_s_begin@IMGREL",
    ".long .Llarp_root_s_end@IMGREL",
    ".long larp_root_seh_filter@IMGREL",
    ".long .Llarp_root_s_handler@IMGREL",
    ".text",
    ".seh_endproc",
    "",
    ".p2align 4",
    ".globl larp_root_guard_serialize_versioned",
    "larp_root_guard_serialize_versioned:",
    ".seh_proc larp_root_guard_serialize_versioned",
    ".seh_handler __C_specific_handler, @except",
    "sub rsp, 0x28",
    ".seh_stackalloc 0x28",
    ".seh_endprologue",
    "mov r10, rcx",
    "mov rcx, rdx",
    "mov rdx, r8",
    "mov r8, r9",
    ".Llarp_root_sv_begin:",
    "call r10",
    "jmp .Llarp_root_sv_done",
    ".Llarp_root_sv_end:",
    ".Llarp_root_sv_handler:",
    "mov eax, 0x80004005",
    ".Llarp_root_sv_done:",
    "add rsp, 0x28",
    "ret",
    ".seh_handlerdata",
    ".long 1",
    ".long .Llarp_root_sv_begin@IMGREL",
    ".long .Llarp_root_sv_end@IMGREL",
    ".long larp_root_seh_filter@IMGREL",
    ".long .Llarp_root_sv_handler@IMGREL",
    ".text",
    ".seh_endproc",
);

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe extern "system" {
    fn larp_root_guard_serialize(
        func: Serialize,
        desc: *const Desc,
        version: u32,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_root_guard_serialize_versioned(
        func: SerializeVersioned,
        desc: *const VersionedDesc,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT;
}

/// Calls `D3D12SerializeRootSignature` inside an x64 SEH frame so driver or
/// malformed-descriptor AVs return `E_FAIL` instead of crashing the process (`W20E-2`).
unsafe fn call_serialize_guarded(
    func: Serialize,
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> (HRESULT, Option<RootSerializeFault>) {
    LAST_SERIALIZE_FAULT.set(RootSerializeFault::NONE);
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let hr = unsafe { larp_root_guard_serialize(func, desc, version, blob, error) };
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let hr = unsafe { func(desc, version, blob, error) };
    let fault = LAST_SERIALIZE_FAULT.get();
    if fault.caught {
        SERIALIZE_FAULTS.fetch_add(1, Ordering::Relaxed);
        (E_FAIL, Some(fault))
    } else {
        (hr, None)
    }
}

/// Calls `D3D12SerializeVersionedRootSignature` inside an x64 SEH frame so
/// driver or malformed-descriptor AVs return `E_FAIL` instead of crashing (`W20E-2`).
unsafe fn call_serialize_versioned_guarded(
    func: SerializeVersioned,
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> (HRESULT, Option<RootSerializeFault>) {
    LAST_SERIALIZE_FAULT.set(RootSerializeFault::NONE);
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let hr = unsafe { larp_root_guard_serialize_versioned(func, desc, blob, error) };
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let hr = unsafe { func(desc, blob, error) };
    let fault = LAST_SERIALIZE_FAULT.get();
    if fault.caught {
        SERIALIZE_FAULTS.fetch_add(1, Ordering::Relaxed);
        (E_FAIL, Some(fault))
    } else {
        (hr, None)
    }
}

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;
const ROOT_SIG_VERSION_1_1: u32 = 2;
const ROOT_SIG_VERSION_1_2: u32 = 3;

#[inline]
fn can_fallback_v1_2_to_v1_1(desc: &VersionedDesc) -> bool {
    desc.version == ROOT_SIG_VERSION_1_2 && desc.desc.sampler_count == 0
}

/// Extracts UTF-8 error text from a raw `ID3DBlob` pointer without taking ownership.
unsafe fn error_blob_text(raw: *mut c_void) -> Option<String> {
    if raw.is_null() {
        return None;
    }
    // SAFETY: caller guarantees `raw` is a live `ID3DBlob` returned by D3D12.
    let blob = unsafe {
        <windows::Win32::Graphics::Direct3D::ID3DBlob as windows::core::Interface>::from_raw_borrowed(&raw)
    }?;
    // SAFETY: valid live `ID3DBlob`.
    let ptr = unsafe { blob.GetBufferPointer() }.cast::<u8>();
    let len = unsafe { blob.GetBufferSize() };
    if ptr.is_null() || len == 0 {
        return None;
    }
    // SAFETY: `GetBufferPointer` returns `len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let msg = String::from_utf8_lossy(bytes)
        .trim_end_matches(['\0', '\r', '\n', ' '])
        .to_owned();
    (!msg.is_empty()).then_some(msg)
}

/// Releases one COM reference on a raw `ID3DBlob` pointer.
unsafe fn release_raw_blob(raw: *mut c_void) {
    if !raw.is_null() {
        // SAFETY: takes ownership of one COM reference and drops it (`Release`).
        let _ = unsafe {
            <windows::Win32::Graphics::Direct3D::ID3DBlob as windows::core::Interface>::from_raw(raw)
        };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

type Serialize =
    unsafe extern "system" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "system" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; System32 only.
        let module = unsafe {
            LoadLibraryExW(
                dll.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "root signature: the console's flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
        tracing::warn!("root signatures: no host d3d12.dll to serialize them");
        return E_NOTIMPL;
    };
    let cleaned = without_console_flags(desc);
    // SAFETY: the export has this signature; SEH guard converts driver/descriptor AVs to E_FAIL.
    let func = unsafe { std::mem::transmute::<usize, Serialize>(address) };
    let (hr, fault) = unsafe { call_serialize_guarded(func, &cleaned, version, blob, error) };
    if let Some(f) = fault {
        if !blob.is_null() {
            // SAFETY: caller supplied a writable out-pointer.
            unsafe { *blob = std::ptr::null_mut() };
        }
        if !error.is_null() {
            // SAFETY: caller supplied a writable out-pointer.
            unsafe { *error = std::ptr::null_mut() };
        }
        tracing::warn!(
            version,
            params = cleaned.parameter_count,
            samplers = cleaned.sampler_count,
            flags = format_args!("{:#x}", cleaned.flags),
            exception = format_args!("{:#x}", f.exception_code),
            instruction = format_args!("{:#x}", f.instruction),
            fault_address = format_args!("{:#x}", f.fault_address),
            total_faults = serialize_fault_count(),
            "root signatures: D3D12SerializeRootSignature AV caught by SEH guard (W20E-2)"
        );
    }
    hr
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
        tracing::warn!("root signatures: no host d3d12.dll to serialize them");
        return E_NOTIMPL;
    };
    let cleaned = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    let func = unsafe { std::mem::transmute::<usize, SerializeVersioned>(address) };
    let mut err_blob: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid description and out pointers; SEH guard converts driver/descriptor AVs to E_FAIL.
    let (mut hr, first_fault) =
        unsafe { call_serialize_versioned_guarded(func, &cleaned, blob, &mut err_blob) };
    if let Some(f) = first_fault {
        if !blob.is_null() {
            // SAFETY: caller supplied a writable out-pointer.
            unsafe { *blob = std::ptr::null_mut() };
        }
        if !error.is_null() {
            // SAFETY: caller supplied a writable out-pointer.
            unsafe { *error = std::ptr::null_mut() };
        }
        tracing::warn!(
            version = cleaned.version,
            params = cleaned.desc.parameter_count,
            samplers = cleaned.desc.sampler_count,
            flags = format_args!("{:#x}", cleaned.desc.flags),
            exception = format_args!("{:#x}", f.exception_code),
            instruction = format_args!("{:#x}", f.instruction),
            fault_address = format_args!("{:#x}", f.fault_address),
            total_faults = serialize_fault_count(),
            "root signatures: D3D12SerializeVersionedRootSignature AV caught by SEH guard (W20E-2)"
        );
        return hr;
    }
    let mut reported_version = cleaned.version;
    if hr < 0 && can_fallback_v1_2_to_v1_1(&cleaned) {
        // Older Win10 installs without Agility SDK reject Root Signature v1.2 (`version == 3`);
        // when `sampler_count == 0`, v1.2 and v1.1 (`version == 2`) layouts are identical (`L5 02b71a8`).
        let first_msg = unsafe { error_blob_text(err_blob) };
        let mut retry_err: *mut c_void = std::ptr::null_mut();
        let fallback = VersionedDesc {
            version: ROOT_SIG_VERSION_1_1,
            ..cleaned
        };
        // SAFETY: `sampler_count == 0`, so v1.1 layout matches v1.2; guarded by SEH.
        let (retry_hr, retry_fault) =
            unsafe { call_serialize_versioned_guarded(func, &fallback, blob, &mut retry_err) };
        if let Some(f) = retry_fault {
            // SAFETY: release original error blob; null out-pointers on caught AV.
            unsafe { release_raw_blob(err_blob) };
            if !blob.is_null() {
                unsafe { *blob = std::ptr::null_mut() };
            }
            if !error.is_null() {
                unsafe { *error = std::ptr::null_mut() };
            }
            tracing::warn!(
                version = fallback.version,
                exception = format_args!("{:#x}", f.exception_code),
                instruction = format_args!("{:#x}", f.instruction),
                fault_address = format_args!("{:#x}", f.fault_address),
                total_faults = serialize_fault_count(),
                "root signatures: D3D12SerializeVersionedRootSignature v1.1 retry AV caught by SEH guard (W20E-2)"
            );
            return retry_hr;
        }
        if retry_hr >= 0 {
            tracing::info!(
                initial_hr = format_args!("{:#x}", hr as u32),
                initial_error = first_msg.as_deref().unwrap_or(""),
                "root signatures: D3D12SerializeVersionedRootSignature v1.2 failed; fell back to v1.1"
            );
            // SAFETY: release both temporary COM error blobs before returning success.
            unsafe {
                release_raw_blob(err_blob);
                release_raw_blob(retry_err);
            }
            if !error.is_null() {
                // SAFETY: caller provided a writable out-pointer.
                unsafe { *error = std::ptr::null_mut() };
            }
            return retry_hr;
        }
        if !retry_err.is_null() {
            // SAFETY: replace original error blob with retry's error blob without leaking.
            unsafe { release_raw_blob(err_blob) };
            err_blob = retry_err;
            hr = retry_hr;
            reported_version = fallback.version;
        }
    }
    if hr < 0 {
        let msg = unsafe { error_blob_text(err_blob) };
        tracing::warn!(
            version = reported_version,
            params = cleaned.desc.parameter_count,
            samplers = cleaned.desc.sampler_count,
            flags = format_args!("{:#x}", cleaned.desc.flags),
            hr = format_args!("{:#x}", hr as u32),
            error = msg.as_deref().unwrap_or("<no error blob>"),
            "root signatures: D3D12SerializeVersionedRootSignature failed"
        );
    }
    if !error.is_null() {
        // SAFETY: caller takes ownership of `err_blob`.
        unsafe { *error = err_blob };
    } else {
        // SAFETY: caller passed null `error`; release our temporary COM blob.
        unsafe { release_raw_blob(err_blob) };
    }
    hr
}

type Deserialize =
    unsafe extern "system" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "system" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
        tracing::warn!("root signatures: no host d3d12.dll to deserialize them");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature: created");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_versioned(version: u32, sampler_count: u32, flags: u32) -> VersionedDesc {
        VersionedDesc {
            version,
            desc: Desc {
                parameter_count: 2,
                parameters: std::ptr::null(),
                sampler_count,
                samplers: std::ptr::null(),
                flags,
            },
        }
    }

    #[test]
    fn v1_2_to_v1_1_fallback_requires_version_3_and_zero_samplers() {
        assert!(can_fallback_v1_2_to_v1_1(&dummy_versioned(ROOT_SIG_VERSION_1_2, 0, 0)));
        assert!(!can_fallback_v1_2_to_v1_1(&dummy_versioned(ROOT_SIG_VERSION_1_2, 1, 0)));
        assert!(!can_fallback_v1_2_to_v1_1(&dummy_versioned(ROOT_SIG_VERSION_1_1, 0, 0)));
        assert!(!can_fallback_v1_2_to_v1_1(&dummy_versioned(1, 0, 0)));
    }

    #[test]
    fn without_console_flags_clears_top_byte_only() {
        let d = without_console_flags(dummy_versioned(ROOT_SIG_VERSION_1_2, 0, 0xab00_0035).desc);
        assert_eq!(d.flags, 0x0000_0035);
        // Step B SM 6.6 directly-indexed heap flags (`0x400 | 0x800`) must survive intact.
        const SM66_HEAP_FLAGS: u32 = 0x400 | 0x800;
        let sm66 = without_console_flags(
            dummy_versioned(ROOT_SIG_VERSION_1_2, 0, 0xcd00_0000 | SM66_HEAP_FLAGS | 0x1).desc,
        );
        assert_eq!(sm66.flags, SM66_HEAP_FLAGS | 0x1);
    }

    #[test]
    fn seh_filter_only_catches_non_unwinding_access_violations() {
        assert!(should_catch_root_exception(EXCEPTION_ACCESS_VIOLATION, 0));
        assert!(!should_catch_root_exception(EXCEPTION_ACCESS_VIOLATION, 2)); // EXCEPTION_UNWINDING
        assert!(!should_catch_root_exception(0x8000_0003, 0)); // STATUS_BREAKPOINT
    }

    #[test]
    fn seh_guard_passes_normal_calls_and_catches_access_violation() {
        extern "system" fn ok_versioned(
            _desc: *const VersionedDesc,
            blob: *mut *mut c_void,
            error: *mut *mut c_void,
        ) -> HRESULT {
            unsafe {
                *blob = 0x1234usize as *mut c_void;
                *error = std::ptr::null_mut();
            }
            0
        }
        let d = dummy_versioned(ROOT_SIG_VERSION_1_2, 0, 0);
        let mut blob: *mut c_void = std::ptr::null_mut();
        let mut err: *mut c_void = std::ptr::null_mut();
        let (hr, fault) =
            unsafe { call_serialize_versioned_guarded(ok_versioned, &d, &mut blob, &mut err) };
        assert_eq!(hr, 0);
        assert!(fault.is_none());
        assert_eq!(blob as usize, 0x1234);

        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            extern "system" fn faulting_versioned(
                _desc: *const VersionedDesc,
                _blob: *mut *mut c_void,
                _error: *mut *mut c_void,
            ) -> HRESULT {
                let bad = std::hint::black_box(0x10usize as *const u8);
                // SAFETY: intentionally triggers AV inside SEH guard test.
                unsafe { std::ptr::read_volatile(bad) as HRESULT }
            }
            let before = serialize_fault_count();
            let (fhr, ffault) = unsafe {
                call_serialize_versioned_guarded(faulting_versioned, &d, &mut blob, &mut err)
            };
            assert_eq!(fhr, E_FAIL);
            let f = ffault.expect("SEH guard must catch AV");
            assert_eq!(f.exception_code, EXCEPTION_ACCESS_VIOLATION);
            assert_eq!(f.fault_address, 0x10);
            assert!(serialize_fault_count() > before);

            extern "system" fn faulting_unversioned(
                _desc: *const Desc,
                _version: u32,
                _blob: *mut *mut c_void,
                _error: *mut *mut c_void,
            ) -> HRESULT {
                let bad = std::hint::black_box(0x20usize as *const u8);
                // SAFETY: intentionally triggers AV inside SEH guard test.
                unsafe { std::ptr::read_volatile(bad) as HRESULT }
            }
            let (uhr, ufault) = unsafe {
                call_serialize_guarded(faulting_unversioned, &d.desc, 1, &mut blob, &mut err)
            };
            assert_eq!(uhr, E_FAIL);
            let uf = ufault.expect("SEH guard must catch unversioned AV");
            assert_eq!(uf.fault_address, 0x20);
        }
    }
}
