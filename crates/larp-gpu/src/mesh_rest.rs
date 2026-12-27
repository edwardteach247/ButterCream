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
    let alone = ALONE.swap(0, Ordering::Relaxed);
    if alone > 0 {
        tracing::info!(
            "mesh draws between two barriers per frame (LARP_MESH_FENCE): {:.1}",
            alone as f64 / frames
        );
    }
    let [mesh, rests, draws] = [0, 1, 2].map(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if mode() != Mode::Off && mesh + rests > 0.0 {
        tracing::info!(
            kept = kept_slots(),
            "mesh pipelines per frame (LARP_MESH_REST={:?}): {mesh:.1} bound, {rests:.1} rest pipelines bound ({draws:.1} with a draw)",
            mode()
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Bind,
    /// Restores the rest root signature + PSO without emitting a clipped draw (Battlemage `0xE2xx`).
    Sig,
    Draw,
}

/// Clean-room Intel Arc split (`W18A-7 #9`): Alchemist (`0x56xx`) defaults to
/// `Mode::Off` with `kept = 12`, Battlemage (`0xE2xx`) defaults to `Mode::Sig`
/// with `kept = 4`, and unknown native Intel defaults to `Mode::Bind` (`kept = 4`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Policy {
    mode: Mode,
    kept: usize,
}

fn policy_for(env: Option<&str>, is_intel_native: bool, intel_gen: crate::vendor::IntelGen) -> Policy {
    use crate::vendor::IntelGen;
    let default_kept = match (is_intel_native, intel_gen) {
        (true, IntelGen::Alchemist) => 12,
        (true, IntelGen::Battlemage | IntelGen::Other) => 4,
        (false, _) => 0,
    };
    let mode = match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "0" | "false") => Mode::Off,
        Some("bind" | "1" | "on" | "true") => Mode::Bind,
        Some("sig" | "3") => Mode::Sig,
        Some("draw" | "2") => Mode::Draw,
        _ if is_intel_native => match intel_gen {
            IntelGen::Alchemist => Mode::Off,
            IntelGen::Battlemage => Mode::Sig,
            IntelGen::Other => Mode::Bind,
        },
        _ => Mode::Off,
    };
    Policy { mode, kept: default_kept }
}

fn policy() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let intel_gen = crate::vendor::intel_gen();
        let is_intel = crate::vendor::is_intel_native();
        let p = policy_for(std::env::var("LARP_MESH_REST").ok().as_deref(), is_intel, intel_gen);
        if is_intel || p.mode != Mode::Off {
            tracing::info!(
                mode = ?p.mode,
                kept = p.kept,
                ?intel_gen,
                "mesh pipelines rest policy (LARP_MESH_REST)"
            );
        }
        p
    })
}

/// Active rest-pipeline mode (`Mode::Off` on NVIDIA, AMD, Wine, and Intel Arc
/// Alchemist `0x56xx`; `Mode::Sig` on Battlemage `0xE2xx`; `LARP_MESH_REST` overrides).
pub(crate) fn mode() -> Mode {
    policy().mode
}

/// Kept pipeline slots reported for the active Intel Arc generation (`Alchemist=12`, `Battlemage=4`).
pub(crate) fn kept_slots() -> usize {
    policy().kept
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
        if matches!(mode, Mode::Sig | Mode::Draw) {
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

/// What `LARP_MESH_FENCE` asks for (`02-larpcity 97fbba73f` `#1481`, `Q-2.2` / `W23E-1`).
/// Keeps `LARP_MESH_FENCE` runtime-only (excluded from shader/PSO cache identity).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Fence {
    Off,
    /// `"1"` / `"on"` / `"true"`: emit a UAV barrier after every rest transition.
    Every,
    /// Comma-separated 16-hex-digit program hashes: isolate matching direct mesh draws
    /// between two UAV barriers so hang reports name the exact offending draw.
    Of(Vec<String>),
}

impl Fence {
    fn parse_program_hashes(raw: &str) -> (Vec<String>, Vec<String>) {
        let mut valid = Vec::new();
        let mut unread = Vec::new();
        for tok in raw.split([',', ';', ' ', '\t']).map(str::trim).filter(|t| !t.is_empty()) {
            let clean = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(tok);
            if clean.len() == 16 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                let lower = clean.to_ascii_lowercase();
                if !valid.contains(&lower) {
                    valid.push(lower);
                }
            } else {
                unread.push(tok.to_owned());
            }
        }
        (valid, unread)
    }

    fn read(value: Option<&str>) -> (Self, Vec<String>) {
        let said = value.unwrap_or_default().trim();
        if said.is_empty() {
            return (Self::Off, Vec::new());
        }
        match said.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => (Self::Every, Vec::new()),
            "0" | "off" | "false" | "no" => (Self::Off, Vec::new()),
            _ => {
                let (programs, unread) = Self::parse_program_hashes(said);
                if programs.is_empty() {
                    (Self::Off, unread)
                } else {
                    (Self::Of(programs), unread)
                }
            }
        }
    }

    fn names<'a>(&self, mut programs: impl Iterator<Item = &'a str>) -> bool {
        let Self::Of(named) = self else { return false };
        programs.any(|program| named.iter().any(|n| n.eq_ignore_ascii_case(program)))
    }
}

fn fence_asked() -> &'static Fence {
    static ASKED: OnceLock<Fence> = OnceLock::new();
    ASKED.get_or_init(|| {
        let (fence, unread) = Fence::read(std::env::var("LARP_MESH_FENCE").ok().as_deref());
        if !unread.is_empty() {
            tracing::warn!(
                ?unread,
                "LARP_MESH_FENCE: ignored tokens that are neither switch words nor 16-digit hex program hashes"
            );
        }
        match &fence {
            Fence::Every if mode() != Mode::Off => {
                tracing::warn!("LARP_MESH_FENCE: a UAV barrier follows every mesh draw");
            }
            Fence::Of(programs) => {
                tracing::warn!(
                    ?programs,
                    "LARP_MESH_FENCE: each mesh draw of these programs runs between two UAV barriers"
                );
            }
            _ => {}
        }
        fence
    })
}

/// Mesh draws isolated between two UAV barriers since the last [`line`].
static ALONE: AtomicU64 = AtomicU64::new(0);

/// `LARP_MESH_FENCE=1`: emit an empty UAV barrier after every rest transition.
pub(crate) fn fenced() -> bool {
    mode() != Mode::Off && matches!(fence_asked(), Fence::Every)
}

/// Returns `true` when `LARP_MESH_FENCE=<hash,...>` matches any shader hash in `stage_hashes`.
/// Increments [`ALONE`] when matched so [`line`] reports per-frame isolated draws.
pub(crate) fn alone_hashes<'a>(stage_hashes: impl FnOnce() -> &'a [&'a str]) -> bool {
    let fence = fence_asked();
    if !matches!(fence, Fence::Of(_)) {
        return false;
    }
    let hit = fence.names(stage_hashes().iter().copied());
    if hit {
        ALONE.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

/// Records an empty UAV barrier around an isolated mesh draw (`LARP_MESH_FENCE=<hash,...>`).
pub(crate) fn barrier(list: &ID3D12GraphicsCommandList) {
    crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_CLEAR_UAV);
}

/// Records an empty UAV barrier after the rest pipeline when [`fenced`] is active.
pub(crate) fn fence(list: &ID3D12GraphicsCommandList) {
    if !fenced() {
        return;
    }
    barrier(list);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_rest_splits_intel_alchemist_and_battlemage_and_stays_off_elsewhere() {
        use crate::vendor::IntelGen;
        assert_eq!(
            policy_for(None, false, IntelGen::Other),
            Policy { mode: Mode::Off, kept: 0 }
        );
        assert_eq!(
            policy_for(None, true, IntelGen::Alchemist),
            Policy { mode: Mode::Off, kept: 12 }
        );
        assert_eq!(
            policy_for(None, true, IntelGen::Battlemage),
            Policy { mode: Mode::Sig, kept: 4 }
        );
        assert_eq!(
            policy_for(None, true, IntelGen::Other),
            Policy { mode: Mode::Bind, kept: 4 }
        );
        assert_eq!(policy_for(Some("0"), true, IntelGen::Battlemage).mode, Mode::Off);
        assert_eq!(policy_for(Some("off"), true, IntelGen::Battlemage).mode, Mode::Off);
        assert_eq!(policy_for(Some("bind"), false, IntelGen::Other).mode, Mode::Bind);
        assert_eq!(policy_for(Some("sig"), false, IntelGen::Other).mode, Mode::Sig);
        assert_eq!(policy_for(Some("3"), true, IntelGen::Alchemist).mode, Mode::Sig);
        assert_eq!(policy_for(Some("draw"), false, IntelGen::Other).mode, Mode::Draw);
        assert_eq!(policy_for(Some("2"), false, IntelGen::Other).mode, Mode::Draw);
    }

    #[test]
    fn mesh_fence_parses_switch_words_and_16_hex_program_hashes() {
        assert_eq!(Fence::read(None), (Fence::Off, vec![]));
        assert_eq!(Fence::read(Some("0")), (Fence::Off, vec![]));
        assert_eq!(Fence::read(Some("1")), (Fence::Every, vec![]));
        assert_eq!(Fence::read(Some("on")), (Fence::Every, vec![]));
        let (f, bad) = Fence::read(Some("0123456789ABCDEF, bogus, 0xabcdef0123456789, 0123456789abcdef"));
        assert_eq!(
            f,
            Fence::Of(vec![
                "0123456789abcdef".to_owned(),
                "abcdef0123456789".to_owned(),
            ])
        );
        assert_eq!(bad, vec!["bogus"]);
        assert!(f.names(["deadbeef00000000", "ABCDEF0123456789"].into_iter()));
        assert!(!f.names(["deadbeef00000000"].into_iter()));
    }
}
