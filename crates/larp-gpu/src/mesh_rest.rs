//! Intel Arc B580 (Battlemage) mesh-pipeline rest-state workaround (`52-larp-on-arc`
//! / `cnf-larp-arc-b580`).
//!
//! Strictly gated to native Windows Intel Arc (`crate::vendor::is_intel_native()`):
//! zero cost (`Mode::Off`) on NVIDIA, AMD, and Wine unless explicitly forced via
//! `LARP_MESH_REST=bind|draw`.
//!
//! On Intel Arc B580, leaving a mesh pipeline bound on a command list while copies,
//! clears, dispatches, barriers, or list close are recorded after it can trigger
//! `DXGI_ERROR_DEVICE_HUNG` GPU page faults. Binding a minimal vertex "rest"
//! pipeline before non-mesh work eliminates the fault.

#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_POINTLIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::s;

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A mesh pipeline was bound on a host list.
pub(crate) fn note_mesh_bind() {
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
}

/// Logs per-frame mesh and rest bind counts alongside the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [mesh, rests, draws] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if mode() != Mode::Off && mesh + rests > 0.0 {
        tracing::info!(
            "mesh pipelines per frame (LARP_MESH_REST={:?}): {mesh:.1} bound, {rests:.1} rest pipelines bound ({draws:.1} with a draw)",
            mode()
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Bind,
    Draw,
}

fn mode_for(env: Option<&str>, is_intel_native: bool) -> Mode {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "0" | "false") => Mode::Off,
        Some("bind" | "1" | "on" | "true") => Mode::Bind,
        Some("draw" | "2") => Mode::Draw,
        _ if is_intel_native => Mode::Bind,
        _ => Mode::Off,
    }
}

/// Active rest-pipeline mode: `Mode::Bind` on native Windows Intel Arc, `Mode::Off`
/// on NVIDIA, AMD, and Wine (unless explicitly overridden by `LARP_MESH_REST`).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = mode_for(
            std::env::var("LARP_MESH_REST").ok().as_deref(),
            crate::vendor::is_intel_native(),
        );
        if mode != Mode::Off {
            tracing::info!(?mode, "mesh pipelines are unbound before other work (LARP_MESH_REST)");
        }
        mode
    })
}

const SOURCE: &str = r#"
[RootSignature("")]
float4 vs(uint id : SV_VertexID) : SV_Position { return float4(2, 2, 2, 1); }
"#;

pub(crate) struct Rest {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Rest {}
unsafe impl Sync for Rest {}

pub(crate) fn rest() -> Option<&'static Rest> {
    static REST: OnceLock<Option<Rest>> = OnceLock::new();
    REST.get_or_init(|| {
        let made = crate::host::host()
            .ok_or_else(windows::core::Error::empty)
            .and_then(|h| make(&h.device));
        match made {
            Ok(rest) => Some(rest),
            Err(e) => {
                tracing::warn!(error = %e, "no rest pipeline: mesh pipelines stay bound");
                None
            }
        }
    })
    .as_ref()
}

fn make(device: &ID3D12Device) -> windows::core::Result<Rest> {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: source and entry strings live through compilation; blob stays alive while read.
    unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("mesh_rest"),
            None,
            None,
            s!("vs"),
            s!("vs_5_1"),
            0,
            0,
            &mut code,
            None,
        )?;
        let vs = code.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.GetBufferPointer(),
                BytecodeLength: vs.GetBufferSize(),
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            NumRenderTargets: 0,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let pso = device.CreateGraphicsPipelineState(&desc)?;
        Ok(Rest { root, pso })
    }
}

/// Records the rest pipeline into `list` (and with [`Mode::Draw`] its clipped
/// point). Returns `false` immediately on non-Intel hosts.
pub(crate) fn record(list: &ID3D12GraphicsCommandList) -> bool {
    let mode = mode();
    if mode == Mode::Off {
        return false;
    }
    let Some(rest) = rest() else { return false };
    // SAFETY: open list and live COM objects.
    unsafe {
        if mode == Mode::Draw {
            list.SetGraphicsRootSignature(&rest.root);
        }
        list.SetPipelineState(&rest.pso);
        if mode == Mode::Draw {
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            list.DrawInstanced(1, 1, 0, 0);
        }
    }
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    if mode == Mode::Draw {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }
    true
}

/// `LARP_MESH_FENCE=1`: emit an empty UAV barrier after every rest transition.
pub(crate) fn fenced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = mode() != Mode::Off && std::env::var("LARP_MESH_FENCE").as_deref() == Ok("1");
        if on {
            tracing::warn!("LARP_MESH_FENCE: a UAV barrier follows every mesh draw");
        }
        on
    })
}

/// `LARP_MESH_REST_DIRECT=1`: leave the mesh pipeline immediately after every mesh draw.
pub(crate) fn rest_direct() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = mode() != Mode::Off && std::env::var("LARP_MESH_REST_DIRECT").as_deref() == Ok("1");
        if on {
            tracing::info!("LARP_MESH_REST_DIRECT: the rest pipeline follows every mesh draw");
        }
        on
    })
}

/// Records an empty UAV barrier after the rest pipeline when [`fenced`] is active.
pub(crate) fn fence(list: &ID3D12GraphicsCommandList) {
    if !fenced() {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: open list and valid global UAV barrier.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_rest_defaults_bind_only_on_native_intel_and_off_on_nvidia_amd() {
        assert_eq!(mode_for(None, false), Mode::Off);
        assert_eq!(mode_for(None, true), Mode::Bind);
        assert_eq!(mode_for(Some("0"), true), Mode::Off);
        assert_eq!(mode_for(Some("off"), true), Mode::Off);
        assert_eq!(mode_for(Some("bind"), false), Mode::Bind);
        assert_eq!(mode_for(Some("draw"), false), Mode::Draw);
        assert_eq!(mode_for(Some("2"), false), Mode::Draw);
    }
}
