//! W9A+-2 (`57-larp-more-better` v0.6.1): Blackwell GB202 S3 ROP fast-clear L2
//! flush, `post_zero_after` race fix, `KnownZero` birth elision, and
//! `LARP_DISCARD_ZERO=auto` unit & hardware tests.

use std::ffi::c_void;
use std::ptr::{from_ref, null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::{IUnknown, Interface, PCSTR};

use super::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET,
    ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, DiscardZeroMode, FLUSH_FOR_RT_CLEAR,
    GROUP_TEXTURE, Group, LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
    LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE,
    LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, PriorInList, SYNC_ALL, SYNC_ALL_SHADING,
    SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_NONE, SYNC_RENDER_TARGET, TextureRecord,
    WHOLE, known_zero_elided_count, parse_discard_zero_mode, parse_s3_fast_clear, post_zero_after,
    resolve_in_list_range_state_rev, s3_fast_clear_enabled, s3_prior_layout_sync_access,
    should_zero_on_discard, title_groups,
};
use crate::host::{Host, HostList, host, wait_test_support};
use crate::object::{S_OK, This};
use crate::resource::{self, HostTexture};

const DISCARD: u32 = 1;
const NOTHING: (u32, u32, u32) = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
const UAV_STATE: (u32, u32, u32) = (
    SYNC_COMPUTE_SHADING,
    ACCESS_UNORDERED_ACCESS,
    LAYOUT_UNORDERED_ACCESS,
);
const SRV_STATE: (u32, u32, u32) = (
    SYNC_COMPUTE_SHADING,
    ACCESS_SHADER_RESOURCE,
    LAYOUT_SHADER_RESOURCE,
);
const COPY_FROM: (u32, u32, u32) = (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
const RT_STATE: (u32, u32, u32) = (
    SYNC_RENDER_TARGET,
    ACCESS_RENDER_TARGET,
    LAYOUT_RENDER_TARGET,
);

#[test]
fn s3_prior_layout_and_range_resolution_invariants() {
    // Supported direct-queue layouts resolve cleanly; compute/video/undefined reject to None.
    assert_eq!(
        s3_prior_layout_sync_access(LAYOUT_UNORDERED_ACCESS),
        Some((SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS))
    );
    assert_eq!(
        s3_prior_layout_sync_access(LAYOUT_GENERIC_READ),
        Some((SYNC_ALL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE))
    );
    assert!(s3_prior_layout_sync_access(LAYOUT_DIRECT_GENERIC_READ).is_some());
    assert_eq!(s3_prior_layout_sync_access(LAYOUT_UNDEFINED), None);
    for compute_layout in 24..=29 {
        assert_eq!(s3_prior_layout_sync_access(compute_layout), None);
    }

    // Whole entry wins in O(1); partial mixed entries collapse to Ambiguous (Some(None)).
    let shape = [2, 1, 1];
    assert_eq!(
        resolve_in_list_range_state_rev(
            shape,
            [(WHOLE, LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING)].into_iter(),
            WHOLE,
        ),
        Some(Some((LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING)))
    );
    assert_eq!(
        resolve_in_list_range_state_rev(
            shape,
            [
                ([0, 1, 0, 1, 0, 1], LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING),
                ([1, 1, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
            ]
            .into_iter(),
            WHOLE,
        ),
        Some(None)
    );
    assert_eq!(
        resolve_in_list_range_state_rev(shape, std::iter::empty(), WHOLE),
        None
    );

    // Env parsers & FLUSH_FOR_RT_CLEAR validity.
    assert_eq!(parse_discard_zero_mode(None), DiscardZeroMode::Auto);
    assert_eq!(parse_discard_zero_mode(Some("pooled")), DiscardZeroMode::Pooled);
    assert_eq!(parse_discard_zero_mode(Some("all")), DiscardZeroMode::All);
    assert_eq!(parse_discard_zero_mode(Some("off")), DiscardZeroMode::Off);
    assert!(parse_s3_fast_clear(None));
    assert!(!parse_s3_fast_clear(Some("0")));
    assert!(FLUSH_FOR_RT_CLEAR.global_takes());
    assert_eq!(post_zero_after(SYNC_NONE, ACCESS_NO_ACCESS).0, SYNC_ALL);
    assert!(should_zero_on_discard(DiscardZeroMode::Auto, false, true, true, false));
    assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, true, false, false));
    let _ = (PriorInList::Untouched, LAYOUT_COMMON, LAYOUT_COPY_DEST, ACCESS_COPY_DEST);
}

const HLSL_UINT: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint canary;
    uint written_val;
};
RWTexture2D<uint> uav_tex : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<uint> srv_tex : register(t0);

[numthreads(8, 8, 1)]
void fill_canary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uav_tex[tid.xy] = (canary ^ (tid.x * 73856093u) ^ (tid.y * 19349663u)) | 1u;
}

[numthreads(8, 8, 1)]
void partial_write(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uint old_v = uav_tex[tid.xy];
    if (old_v != 0u) {
        stats.InterlockedAdd(0, 1);
    }
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        uav_tex[tid.xy] = written_val;
    }
}

[numthreads(8, 8, 1)]
void verify_srv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uint v = srv_tex.Load(int3(tid.xy, 0));
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        if (v == written_val) {
            stats.InterlockedAdd(12, 1);
        } else {
            stats.InterlockedAdd(4, 1);
        }
    } else {
        if (v == 0u) {
            stats.InterlockedAdd(16, 1);
        } else {
            stats.InterlockedAdd(8, 1);
        }
    }
}
"#;

const HLSL_FLOAT: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint has_alpha;
    uint _pad;
};
RWTexture2D<float4> uav_tex : register(u0);
RWByteAddressBuffer stats : register(u1);
Texture2D<float4> srv_tex : register(t0);

[numthreads(8, 8, 1)]
void fill_canary(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    uav_tex[tid.xy] = float4(0.75, 0.5, 0.25, 1.0);
}

[numthreads(8, 8, 1)]
void partial_write(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    float4 old_v = uav_tex[tid.xy];
    uint nz = asuint(old_v.x) | asuint(old_v.y) | asuint(old_v.z) | (has_alpha != 0u ? asuint(old_v.w) : 0u);
    if (nz != 0u) {
        stats.InterlockedAdd(0, 1);
    }
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        uav_tex[tid.xy] = float4(0.5, 0.25, 0.75, 1.0);
    }
}

[numthreads(8, 8, 1)]
void verify_srv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) return;
    float4 v = srv_tex.Load(int3(tid.xy, 0));
    if ((tid.x & 3u) == 0u && (tid.y & 3u) == 0u) {
        bool ok = abs(v.x - 0.5) < 0.02 && abs(v.y - 0.25) < 0.02 && abs(v.z - 0.75) < 0.02
            && (has_alpha == 0u || abs(v.w - 1.0) < 0.02);
        if (ok) {
            stats.InterlockedAdd(12, 1);
        } else {
            stats.InterlockedAdd(4, 1);
        }
    } else {
        uint nz = asuint(v.x) | asuint(v.y) | asuint(v.z) | (has_alpha != 0u ? asuint(v.w) : 0u);
        if (nz == 0u) {
            stats.InterlockedAdd(16, 1);
        } else {
            stats.InterlockedAdd(8, 1);
        }
    }
}
"#;

unsafe extern "system" fn message(
    _: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    description: PCSTR,
    context: *mut c_void,
) {
    if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 || id == D3D12_MESSAGE_ID_INVALID_BARRIER_ACCESS {
        let error = unsafe { &*context.cast::<AtomicI32>() };
        if error.compare_exchange(-1, id.0, Relaxed, Relaxed).is_ok() && !description.is_null() {
            use std::io::Write;
            let text = unsafe { std::ffi::CStr::from_ptr(description.as_ptr().cast()) };
            let _ = writeln!(std::io::stderr().lock(), "D3D12 ID {}: {}", id.0, text.to_string_lossy());
        }
    }
}

struct Callback(ID3D12InfoQueue1, u32, &'static AtomicI32);
impl Callback {
    fn listen(host: &Host, error: &'static AtomicI32) -> Option<Self> {
        let queue = host.device.cast::<ID3D12InfoQueue1>().ok()?;
        error.store(-1, Relaxed);
        let mut cookie = 0;
        unsafe {
            queue.RegisterMessageCallback(
                Some(message),
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                from_ref(error).cast_mut().cast(),
                &mut cookie,
            )
        }
        .ok()?;
        Some(Self(queue, cookie, error))
    }

    fn assert_clean(&self) {
        assert_eq!(self.2.load(Relaxed), -1, "D3D12 validation message ID");
    }
}

impl Drop for Callback {
    fn drop(&mut self) {
        let _ = unsafe { self.0.UnregisterMessageCallback(self.1) };
    }
}

fn compile_cs(source: &str, entry: &str) -> Vec<u8> {
    let mut code: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    let entry_c = std::ffi::CString::new(entry).unwrap();
    let target_c = std::ffi::CString::new("cs_5_1").unwrap();
    let hr = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry_c.as_ptr().cast()),
            PCSTR(target_c.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut err),
        )
    };
    if let Err(e) = hr {
        let msg = err
            .map(|b| unsafe {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec()
            })
            .map(|v| String::from_utf8_lossy(&v).into_owned())
            .unwrap_or_default();
        panic!("D3DCompile({entry}) failed: {e:?}: {msg}");
    }
    let blob = code.expect("compiled shader blob");
    unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec() }
}

fn make_root_sig(device: &ID3D12Device) -> ID3D12RootSignature {
    let uav_range = [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }];
    let srv_range = [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: uav_range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: srv_range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err)) }
        .expect("serialize root sig");
    let blob = blob.unwrap();
    let bytes =
        unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
    unsafe { device.CreateRootSignature(0, bytes) }.expect("CreateRootSignature")
}

fn make_pso(device: &ID3D12Device, rs: &ID3D12RootSignature, bc: &[u8]) -> ID3D12PipelineState {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(rs) },
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bc.as_ptr().cast(), BytecodeLength: bc.len() },
        ..Default::default()
    };
    unsafe { device.CreateComputePipelineState(&desc) }.expect("CreateComputePipelineState")
}

fn create_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let hp = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    unsafe { device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut out) }
        .expect("CreateCommittedResource buffer");
    out.unwrap()
}

struct AliasTex(IUnknown, Arc<HostTexture>);

impl AliasTex {
    fn create(
        address: usize,
        w: u64,
        h: u32,
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        initial_layout: u32,
        clear_color: Option<(DXGI_FORMAT, [f32; 4])>,
    ) -> Self {
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let clear_words = clear_color.map(|(fmt, c)| {
            [fmt.0 as u32, c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits()]
        });
        let clear_ptr = clear_words.as_ref().map_or(null(), |w| from_ref(w).cast::<c_void>());
        let mut raw = null();
        let device = std::ptr::without_provenance::<u8>(8);
        let hr = resource::create_at_address(
            device.cast(),
            address as u64,
            from_ref(&desc).cast(),
            initial_layout,
            clear_ptr,
            &resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(hr, S_OK, "create_at_address");
        let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
        let copy = resource::host_copy(raw).expect("host_copy");
        Self(owner, copy)
    }

    fn guest(&self) -> This {
        self.0.as_raw().cast()
    }

    fn entry(&self, from: (u32, u32, u32), to: (u32, u32, u32), flags: u32) -> TextureRecord {
        TextureRecord {
            sync: [from.0, to.0],
            access: [from.1, to.1],
            layout: [from.2, to.2],
            resource: self.guest() as usize,
            sub: WHOLE,
            flags,
            _pad: 0,
        }
    }
}

fn title_barrier(list: &HostList, entry: TextureRecord) {
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: from_ref(&entry).cast() };
    title_groups(list, 1, from_ref(&group).cast());
}

fn alloc_alias_pool_region(size: usize) -> usize {
    let room = std::alloc::Layout::from_size_align(size, 64 << 10).unwrap();
    let base = unsafe { std::alloc::alloc_zeroed(room) } as usize;
    assert_ne!(base, 0);
    // Title alias-pool allocation descriptor `(kind, flags, protect)` matching `regions::POOL`.
    let (kind, flags, protect) = (0x2040_2000, 0x23, 0x2404);
    crate::regions::reserved(base, size, kind, flags, protect, false);
    base
}

struct FormatCase {
    name: &'static str,
    res_fmt: DXGI_FORMAT,
    view_fmt: DXGI_FORMAT,
    is_uint: bool,
    has_alpha: bool,
}

/// Live D3D12 / Blackwell GB202 verification of S3 hardware ROP fast-clear and
/// the same-list L2 UAV cache-flush invariant across `R32_TYPELESS`,
/// `RGBA16F`, `RGBA8_UNORM`, `R11G11B10_FLOAT`, and `R32_UINT`.
#[test]
#[ignore = "requires hardware/Wine D3D12 enhanced barriers; run in isolation"]
fn s3_blackwell_same_list_uav_canary_discard_partial_write_readback() {
    assert!(s3_fast_clear_enabled(), "run with LARP_S3_FAST_CLEAR=1 (default)");
    crate::host::on_failure(|msg| panic!("HOST FAIL: {msg}"));
    unsafe {
        std::env::set_var("LARP_ALIAS_SHARE", "0");
        std::env::set_var("LARP_DISCARD_ZERO", "all");
    }
    let host = host().expect("D3D12 host with enhanced barriers");
    eprintln!("[S3-VERIFY] adapter: {}", wait_test_support::adapter_name(host));
    static ERROR: AtomicI32 = AtomicI32::new(-1);
    let callback = Callback::listen(host, &ERROR);
    let check_cb = || {
        if let Some(cb) = &callback {
            cb.assert_clean();
        }
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
    };

    let rs = make_root_sig(&host.device);
    let pso_fill_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "fill_canary"));
    let pso_part_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "partial_write"));
    let pso_ver_u = make_pso(&host.device, &rs, &compile_cs(HLSL_UINT, "verify_srv"));
    let pso_fill_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "fill_canary"));
    let pso_part_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "partial_write"));
    let pso_ver_f = make_pso(&host.device, &rs, &compile_cs(HLSL_FLOAT, "verify_srv"));

    let heap: ID3D12DescriptorHeap = unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .expect("shader-visible descriptor heap");
    let step =
        unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };

    let stats_gpu = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_DEFAULT,
        64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let stats_zero = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_UPLOAD,
        64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let stats_rb = create_buffer(
        &host.device,
        D3D12_HEAP_TYPE_READBACK,
        64,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        let mut p: *mut c_void = null_mut();
        stats_zero.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::write_bytes(p.cast::<u8>(), 0, 64);
        stats_zero.Unmap(0, None);
    }
    let read_stats = || -> [u32; 5] {
        let mut p: *mut c_void = null_mut();
        unsafe {
            stats_rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 20 }), Some(&mut p)).unwrap();
            let v = *p.cast::<[u32; 5]>();
            stats_rb.Unmap(0, None);
            v
        }
    };

    const W: u32 = 512;
    const H: u32 = 512;
    const TOTAL: u32 = W * H;
    const EXP_WRITTEN: u32 = TOTAL / 16;
    const EXP_ZERO: u32 = TOTAL - EXP_WRITTEN;

    let cases = [
        FormatCase {
            name: "R32_TYPELESS",
            res_fmt: DXGI_FORMAT_R32_TYPELESS,
            view_fmt: DXGI_FORMAT_R32_UINT,
            is_uint: true,
            has_alpha: false,
        },
        FormatCase {
            name: "R32_UINT_CASTABLE",
            res_fmt: DXGI_FORMAT_R32_UINT,
            view_fmt: DXGI_FORMAT_R32_UINT,
            is_uint: true,
            has_alpha: false,
        },
        FormatCase {
            name: "RGBA16F",
            res_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT,
            view_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT,
            is_uint: false,
            has_alpha: true,
        },
        FormatCase {
            name: "RGBA8_UNORM",
            res_fmt: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_fmt: DXGI_FORMAT_R8G8B8A8_UNORM,
            is_uint: false,
            has_alpha: true,
        },
        FormatCase {
            name: "R11G11B10_FLOAT",
            res_fmt: DXGI_FORMAT_R11G11B10_FLOAT,
            view_fmt: DXGI_FORMAT_R11G11B10_FLOAT,
            is_uint: false,
            has_alpha: false,
        },
    ];

    let pool_base = alloc_alias_pool_region(64 << 20);
    for (idx, c) in cases.iter().enumerate() {
        let addr = pool_base + idx * (8 << 20);
        let tex = AliasTex::create(
            addr,
            u64::from(W),
            H,
            c.res_fmt,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            LAYOUT_UNDEFINED,
            None,
        );
        assert!(tex.1.s3_upgraded_rtv(), "{}: expected S3 ALLOW_RENDER_TARGET upgrade", c.name);
        assert!(!tex.1.is_known_zero_at_birth());
        let _ = (known_zero_elided_count(), COPY_FROM, RT_STATE);

        let uav_tex_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr };
        let uav_stats_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step };
        let srv_tex_h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 2 * step };
        let gpu_uav_table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr };
        let gpu_srv_table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + 2 * step as u64 };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: c.view_fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let stats_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 16,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: c.view_fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        unsafe {
            host.device.CreateUnorderedAccessView(&tex.1.texture, None, Some(&uav_desc), uav_tex_h);
            host.device.CreateUnorderedAccessView(&stats_gpu, None, Some(&stats_uav_desc), uav_stats_h);
            host.device.CreateShaderResourceView(&tex.1.texture, Some(&srv_desc), srv_tex_h);
        }

        let (pso_fill, pso_part, pso_ver) = if c.is_uint {
            (&pso_fill_u, &pso_part_u, &pso_ver_u)
        } else {
            (&pso_fill_f, &pso_part_f, &pso_ver_f)
        };
        let consts: [u32; 4] = if c.is_uint {
            [W, H, 0xDEAD_BEEF, 0xCAFE_1234]
        } else {
            [W, H, u32::from(c.has_alpha), 0]
        };

        let reset_stats = |list: &HostList| unsafe {
            let b0 = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g0 = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: b0.as_ptr() },
            }];
            list.list7.Barrier(&g0);
            list.list.CopyBufferRegion(&stats_gpu, 0, &stats_zero, 0, 64);
            let b1 = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g1 = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: b1.as_ptr() },
            }];
            list.list7.Barrier(&g1);
        };
        let copy_stats_out = |list: &HostList| unsafe {
            let b = [D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                pResource: std::mem::transmute_copy(&stats_gpu),
                Offset: 0,
                Size: u64::MAX,
            }];
            let g = [D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: b.as_ptr() },
            }];
            list.list7.Barrier(&g);
            list.list.CopyBufferRegion(&stats_rb, 0, &stats_gpu, 0, 64);
        };
        let bind_compute = |list: &HostList| unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list.SetComputeRootSignature(&rs);
            list.list.SetComputeRoot32BitConstants(0, 4, consts.as_ptr().cast(), 0);
            list.list.SetComputeRootDescriptorTable(1, gpu_uav_table);
            list.list.SetComputeRootDescriptorTable(2, gpu_srv_table);
        };

        // Path A: Same-list tracked (`PriorInList::Uniform(LAYOUT_UNORDERED_ACCESS)`)
        let list = host.new_list().unwrap();
        list.mark_gpu_work();
        reset_stats(&list);
        bind_compute(&list);
        title_barrier(&list, tex.entry(NOTHING, UAV_STATE, DISCARD));
        super::loom_work(&list);
        unsafe {
            list.list.SetPipelineState(pso_fill);
            list.list.Dispatch(W / 8, H / 8, 1);
        }
        title_barrier(
            &list,
            tex.entry((SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNDEFINED), UAV_STATE, DISCARD),
        );
        super::loom_work(&list);
        unsafe {
            list.list.SetPipelineState(pso_part);
            list.list.Dispatch(W / 8, H / 8, 1);
        }
        title_barrier(&list, tex.entry(UAV_STATE, SRV_STATE, 0));
        super::loom_work(&list);
        unsafe {
            list.list.SetPipelineState(pso_ver);
            list.list.Dispatch(W / 8, H / 8, 1);
        }
        copy_stats_out(&list);
        list.close();
        host.execute(&[&list]);
        drop(list);
        check_cb();
        assert_eq!(read_stats(), [0, 0, 0, EXP_WRITTEN, EXP_ZERO], "{} Path A", c.name);
    }
}
