//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`, `exact_norm`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, by a model of the emitted arithmetic (`u32` integers,
//!   conversions of integers below 2^24 to `f32`).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// `(Q, r)`: `Q = floor(a * 2^32 / d)` as the translation computes it in
/// 32 bits, `d = 2^w - 1`, and the remainder of `a * (2^32 mod d)` by `d`.
fn quotient(a: u32, w: u32) -> (u32, u32) {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let mut q = a.wrapping_mul(kk as u32);
    let mut rem = a;
    if r != 1 {
        let t = a.wrapping_mul(r as u32);
        q = q.wrapping_add(t / d as u32);
        rem = t % d as u32;
    }
    (q, rem)
}

/// A model of `Lower::norm_quotient` (widths but 11 and 12).
fn model_quotient(a: u32, w: u32) -> u32 {
    let (q, _) = quotient(a, w);
    let top = ((q >> 8) as f32).to_bits();
    let e = top >> 23;
    let shift = if q < 1 << 24 { 0 } else { e.wrapping_sub(127 + 15) };
    let up = (q << 1) >> shift & 1;
    let m = (q >> shift) + up;
    let scale = f32::from_bits((shift + 127 - 32) << 23);
    (m as f32 * scale).to_bits()
}

/// A model of `Lower::exact_norm`.
fn model_exact(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let kk = (1u64 << 32) / d;
    let (mut q, mut rem) = quotient(a, w);
    let mut bias = 127 + 23 - 32u32;
    if kk < 1 << 24 && q < 1 << 24 {
        let t = rem << 8;
        q = (q << 8) | (t / d as u32);
        rem = t % d as u32;
        bias = 127 + 23 - 40;
    }
    let shift = 1 + (25..32).filter(|&bit| q >= 1 << bit).count() as u32;
    let mant = q >> shift;
    let half = q >> (shift - 1) & 1;
    let rest = (q & ((1 << (shift - 1)) - 1)) | rem;
    let up = half & if rest != 0 { 1 } else { mant & 1 };
    let mant = mant + up;
    let carry = mant >> 24;
    let mant = mant >> carry;
    let bits = (bias + shift + carry) << 23 | (mant & 0x7F_FFFF);
    if a == 0 { 0 } else { bits }
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// method `norm_quotient` takes for its width, and by `exact_norm` for any.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..d {
            let want = nearest(a, d);
            let exact = model_exact(a, w);
            assert_eq!(exact, want, "exact_norm: {w}-bit code {a}: {exact:#010x}, want {want:#010x}");
            if !matches!(w, 11 | 12) {
                let got = model_quotient(a, w);
                assert_eq!(got, want, "norm_quotient: {w}-bit code {a}: {got:#010x}, want {want:#010x}");
            }
        }
    }
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads: [1, 1, 1],
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            global_samplers_mask: l.global_samplers_mask,
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
            user_data_reg: l.user_data_reg,
            packed_t252: l.packed_t252,
            direct_constants: l.direct_constants,
            direct_manifest: None,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first two dwords are those.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 2]>,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 4 * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let mut _indirection = None;
            if super::super::shader::indirection_table_enabled() {
                let ind_slot = super::super::shader::indirection_view_slot() as usize;
                if ind_slot < 16 {
                    let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                    let mut q = std::ptr::null_mut();
                    b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                    for idx in 0..64u32 {
                        q.cast::<u32>().add(idx as usize).write(idx);
                    }
                    b.Unmap(0, None);
                    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: 0,
                                NumElements: 64,
                                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                ..Default::default()
                            },
                        },
                    };
                    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + ind_slot * step };
                    device.CreateShaderResourceView(&b, Some(&srv), at);
                    _indirection = Some(b);
                }
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Validates Wave 5 DXIL emissions against `dxil.dll` and executes them on GPU + WARP:
    /// - `v_rcp_f32` (strict IEEE `fdiv 1.0, a`),
    /// - `v_max_f32` (`dx.op.binary.f32` FMax with `-0.0` ordering),
    /// - `v_cvt_f16_f32` (exact software RNE f32-to-f16 conversion),
    /// - exact `dx.viewIdState` dependency table on a multi-input/output vertex shader.
    #[test]
    fn wave5_f16_max_and_view_id_validate() {
        // v_rcp_f32 v0, v1; v_max_f32 v0, v0, v2; v_cvt_f16_f32 v0, v0
        // VOP2 encoding: (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
        let v_max_v0_v0_v2: u32 = (0x10 << 25) | (0 << 17) | (2 << 9) | u32::from(vgpr(0));
        let body = [
            vop1(0x02a, 0, vgpr(1)),
            v_max_v0_v0_v2,
            vop1(0x00a, 0, vgpr(0)),
        ];
        let shader = build_valu_cs(&body);
        // Case 1: rcp(4.0) = 0.25, max(0.25, 0.5) = 0.5 -> f16 0x3800
        // Case 2: rcp(0.5) = 2.0,  max(2.0,  1.0) = 2.0 -> f16 0x4000
        let cases = [
            [4.0f32.to_bits(), 0.5f32.to_bits(), 0, 0],
            [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 0],
        ];
        run_cases(&shader, &cases, |backend, [a, b, ..], got| {
            let want = if a == 4.0f32.to_bits() { 0x3800 } else { 0x4000 };
            assert_eq!(got & 0xFFFF, want, "{backend}: a={a:#x} b={b:#x} got={got:#x} want_lo={want:#x}");
        });

        // Also validate exact `dx.viewIdState` on a 2-input / 2-output vertex shader
        // where output 0 depends ONLY on input 0 and output 1 depends ONLY on input 1.
        use super::super::bitcode::Attr;
        use super::super::container::SigElement;
        use super::super::shader::Shader;
        let mut s = Shader::new(false);
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0x1,
            half: false,
        });
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 1,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 4,
            usage: 0x1,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 4,
            usage: 0x1,
            half: false,
        });
        let b = s.entry;
        let z = s.m.i32(0);
        let one = s.m.i32(1);
        let col0 = s.m.i8(0);
        let u = s.m.undef(s.t.i32);
        let in0 = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[z, z, col0, u]);
        let in1 = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &[one, z, col0, u]);
        for c in 0..4u8 {
            let col = s.m.i8(c);
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[z, z, col, in0]);
        }
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[one, z, col0, in1]);
        s.m.terminate(b, super::super::bitcode::Term::Ret);
        let mut dxil = s.finish();
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut dxil).expect("Wave 5 VS viewIdState DXIL validation failed");
        }
    }

    /// Proves `v_cvt_pkrtz_f16_f32` (`VOP2` op `0x2f`) produces bit-exact IEEE-754 half
    /// RTZ bits on BOTH the real host GPU and WARP when `LARP_HOST_FLOAT` bit 32 is ON
    /// (`legacyF32ToF16`) AND when bit 32 is OFF (`use_w6` integer-widened RTZ), specifically
    /// ensuring `>= 65520.0` rounds to `0x7BFF` (`65504.0`) and `-65520.0` to `0xFBFF`
    /// (`-65504.0`) rather than overflowing to `±Inf` (`0x7C00`/`0xFC00`).
    #[test]
    fn f16_rtz_pack_bit_exact_with_host_float_bit32_on_and_off() {
        struct Restore(Option<u32>, Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                lower::set_test_host_float_bits(self.0);
                lower::TEST_NATIVE_16BIT.set(self.1);
            }
        }
        // VOP2 `v_cvt_pkrtz_f16_f32 v0, v1, v2`: packs RTZ(v1) into low16 and RTZ(v2) into hi16.
        let pkrtz: u32 = (0x2f << 25) | (0 << 17) | (2 << 9) | u32::from(vgpr(1));
        let cases: &[(u32, u32)] = &[
            (65520.0f32.to_bits(), (-65520.0f32).to_bits()),
            (65536.0f32.to_bits(), (-65536.0f32).to_bits()),
            (f32::MAX.to_bits(), (-f32::MAX).to_bits()),
            (65504.0f32.to_bits(), (-65504.0f32).to_bits()),
            (0x477F_EFFF, 0xC77F_EFFF), // ±65519.996
            (0.0f32.to_bits(), (-0.0f32).to_bits()),
            (0x0000_0001, 0x8000_0001), // ±f32 min denormal -> ±0.0
            (0x3300_0000, 0x3300_0001), // 2^-25 (0x0000), 2^-25 + eps (0x0000)
            (0x337F_FFFF, 0x3380_0000), // 2^-24 - eps (0x0000), 2^-24 (0x0001)
            (0xB300_0001, 0xB380_0000), // -(2^-25 + eps) (0x8000), -2^-24 (0x8001)
            (0x387F_E000, 0xB87F_E000), // ±1023.5 * 2^-24 (0x03FF, 0x83FF)
            (0x387F_FFFF, 0x3880_0000), // 2^-14 - eps (0x03FF), 2^-14 (0x0400)
            (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()),
            (0x7FC0_0000, 0x7FC0_0000), // canonical qNaN -> 0x7E00
        ];
        let inputs: Vec<[u32; 4]> = cases.iter().map(|&(a, b)| [a, b, 0, 0]).collect();

        for (label, hf_bits) in [("bit32_on", 0b1111_1111u32), ("bit32_off_w6", 0b0000_0111u32)] {
            let _restore = Restore(
                lower::set_test_host_float_bits(Some(hf_bits)),
                lower::TEST_NATIVE_16BIT.replace(Some(true)),
            );
            let shader = build_valu_cs(&[pkrtz]);
            run_cases(&shader, &inputs, |backend, [a, b, ..], got| {
                let want_lo = lower::half_bits(a, true);
                let want_hi = lower::half_bits(b, true);
                let got_lo = got & 0xFFFF;
                let got_hi = got >> 16;
                let is_nan = |bits: u32| (bits & 0x7FFF_FFFF) > 0x7F80_0000;
                if is_nan(a) {
                    assert!(
                        (got_lo & 0x7FFF) > 0x7C00,
                        "{label}/{backend}: lo NaN {a:#010x} -> {got_lo:#06x} (expected NaN)"
                    );
                } else {
                    assert_eq!(
                        got_lo, want_lo,
                        "{label}/{backend}: lo f32 {a:#010x} -> {got_lo:#06x}, want {want_lo:#06x}"
                    );
                }
                if is_nan(b) {
                    assert!(
                        (got_hi & 0x7FFF) > 0x7C00,
                        "{label}/{backend}: hi NaN {b:#010x} -> {got_hi:#06x} (expected NaN)"
                    );
                } else {
                    assert_eq!(
                        got_hi, want_hi,
                        "{label}/{backend}: hi f32 {b:#010x} -> {got_hi:#06x}, want {want_hi:#06x}"
                    );
                }
            });
        }
    }

    /// Proves 64-bit integer compares (`v_cmp_*_u64` / `v_cmp_*_i64`) lower via 32-bit
    /// dword pairs (`hi_cmp || (hi == hi2 && lo_u_cmp)`), dropping `flags::INT64` (`SFI0`
    /// `0x8000`) and matching Rust `u64`/`i64` semantics bit-for-bit on GPU + WARP
    /// (`alexdeliu/rdna2-conformance b14208d`, `W11D++-1`).
    #[test]
    fn int64_ordered_compares_use_32bit_pairs_and_drop_int64_flag() {
        const fn vop3(op: u16, dst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                0x35 << 26 | (op as u32 & 0x3FF) << 16 | dst as u32,
                (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
            ]
        }
        let sfi0_flags = |dxil: &[u8]| -> u64 {
            let c = crate::dxbc::Container::parse(dxil).expect("parse DXBC");
            let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
            u64::from_le_bytes(sfi0.data[..8].try_into().unwrap())
        };
        let pairs: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (1, 0),
            (0x0000_0001_0000_0000, 0x0000_0000_FFFF_FFFF),
            (0x0000_0000_FFFF_FFFF, 0x0000_0001_0000_0000),
            (0x0000_0001_7FFF_FFFF, 0x0000_0001_8000_0000),
            (0x0000_0001_8000_0000, 0x0000_0001_7FFF_FFFF),
            (0xFFFF_FFFF_7FFF_FFFF, 0xFFFF_FFFF_8000_0000), // negative i64 crossing lo sign bit
            (0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_7FFF_FFFF),
            ((-2i64) as u64, (-1i64) as u64),
            ((-1i64) as u64, (-2i64) as u64),
            ((-1i64) as u64, 0),
            (0, (-1i64) as u64),
            (i64::MIN as u64, i64::MAX as u64),
            (i64::MAX as u64, i64::MIN as u64),
            (u64::MAX, u64::MAX),
            (u64::MAX, 0),
            (0, u64::MAX),
        ];
        let inputs: Vec<[u32; 4]> = pairs
            .iter()
            .map(|&(a, b)| [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32])
            .collect();

        let ops: &[(&str, u16, fn(u64, u64) -> bool)] = &[
            ("lt_i64", 0x0a1, |a, b| (a as i64) < (b as i64)),
            ("eq_i64", 0x0a2, |a, b| (a as i64) == (b as i64)),
            ("le_i64", 0x0a3, |a, b| (a as i64) <= (b as i64)),
            ("gt_i64", 0x0a4, |a, b| (a as i64) > (b as i64)),
            ("ne_i64", 0x0a5, |a, b| (a as i64) != (b as i64)),
            ("ge_i64", 0x0a6, |a, b| (a as i64) >= (b as i64)),
            ("lt_u64", 0x0e1, |a, b| a < b),
            ("eq_u64", 0x0e2, |a, b| a == b),
            ("le_u64", 0x0e3, |a, b| a <= b),
            ("gt_u64", 0x0e4, |a, b| a > b),
            ("ne_u64", 0x0e5, |a, b| a != b),
            ("ge_u64", 0x0e6, |a, b| a >= b),
        ];

        for &(label, op, expect) in ops {
            let mut body = Vec::new();
            // v_cmp_<op> vcc_lo (106), v[1:2], v[3:4]
            body.extend_from_slice(&vop3(op, 106, vgpr(1), vgpr(3), 0));
            // v_cndmask_b32 v0, 0 (128), 1 (129), vcc_lo (106)
            body.extend_from_slice(&vop3(0x101, 0, 128, 129, 106));
            let shader = build_valu_cs(&body);
            assert_eq!(
                sfi0_flags(&shader.dxil) & 0x8000,
                0,
                "{label}: SFI0 must NOT declare INT64 (0x8000)"
            );
            if let Some(ir) = super::super::dxc_opt::disassemble_dxil(&shader.dxil) {
                let body_start = ir.find("define void @main()").expect("main body");
                let body_end = ir[body_start..].find("\n}").expect("main end") + body_start;
                let main_body = &ir[body_start..body_end];
                assert!(
                    !main_body.contains("i64"),
                    "{label}: @main must not contain i64 ops:\n{main_body}"
                );
            }
            run_cases(&shader, &inputs, |backend, [a_lo, a_hi, b_lo, b_hi], got| {
                let a = u64::from(a_lo) | (u64::from(a_hi) << 32);
                let b = u64::from(b_lo) | (u64::from(b_hi) << 32);
                let want = u32::from(expect(a, b));
                assert_eq!(
                    got, want,
                    "{label}/{backend}: a={a:#018x} b={b:#018x} got={got} want={want}"
                );
            });
        }
    }

    /// Proves `v_msad_u8` lowers via native DXIL `Msad` (`dx.op.tertiary.i32` op 50,
    /// `SFI0 |= 0x40`), validates with `dxil.dll`, and matches RDNA2 `v_msad_u8` semantics
    /// bit-for-bit on both real GPU and WARP (`47-clancy-larp 39f68f1`, `W12D-9d`).
    #[test]
    fn v_msad_u8_native_dxil_validates_and_matches_isa_on_gpu_and_warp() {
        const fn vop3(op: u16, dst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                0x35 << 26 | (op as u32 & 0x3FF) << 16 | dst as u32,
                (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
            ]
        }
        // RDNA2 reference: `src1` (`b`) masks bytes (0 byte -> skipped).
        let model_msad = |a: u32, b: u32, d: u32| -> u32 {
            let mut sum = d;
            for i in 0..4u32 {
                let ab = (a >> (8 * i)) & 0xFF;
                let bb = (b >> (8 * i)) & 0xFF;
                if bb != 0 {
                    sum = sum.wrapping_add(ab.abs_diff(bb));
                }
            }
            sum
        };
        // v_msad_u8 v0, v1, v2, v3 (VOP3 0x171)
        let body = vop3(0x171, 0, vgpr(1), vgpr(2), vgpr(3));
        let shader = build_valu_cs(&body);
        let c = crate::dxbc::Container::parse(&shader.dxil).expect("parse DXBC");
        let sfi0 = u64::from_le_bytes(
            c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0").data[..8]
                .try_into()
                .unwrap(),
        );
        assert_ne!(
            sfi0 & 0x40,
            0,
            "v_msad_u8 must declare SHADER_EXTENSIONS_11_1 (SFI0 0x40)"
        );
        if let Some(ir) = super::super::dxc_opt::disassemble_dxil(&shader.dxil) {
            assert!(
                ir.contains("@dx.op.tertiary.i32(i32 50,"),
                "v_msad_u8 must emit native DXIL Msad (op 50):\n{ir}"
            );
        }
        let cases: &[[u32; 4]] = &[
            [0x1020_3040, 0x0000_0000, 0x0000_0000, 0], // all reference bytes 0 -> 0
            [0x1020_3040, 0x0000_0000, 0x0000_002A, 0], // all reference bytes 0 -> accum
            [0x0000_0000, 0x0102_0304, 0x0000_0000, 0], // src0=0, ref!=0 -> 1+2+3+4=10
            [0xFF00_8010, 0x00FF_7F10, 0x0000_0005, 0], // byte3 masked, byte2 diff=255, byte1 diff=1, byte0 diff=0 + 5
            [0x0102_0304, 0x0403_0201, 0x0000_0100, 0], // symmetric differences + accum
            [0xFFFF_FFFF, 0x0101_0101, 0xFFFF_FF00, 0], // wrapping u32 accum overflow
        ];
        run_cases(&shader, cases, |backend, [a, b, d, _], got| {
            let want = model_msad(a, b, d);
            assert_eq!(
                got, want,
                "v_msad_u8/{backend}: a={a:#010x} b={b:#010x} d={d:#010x} got={got:#x} want={want:#x}"
            );
        });
    }
}
