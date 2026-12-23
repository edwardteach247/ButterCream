//! One compute scatter dispatch for a prelude's fed snapshots ([`FedSnapshots`])
//! in place of thousands of per-snapshot `CopyBufferRegion` + zero-pad calls
//! (`W17C-2`, adapted from `01-vodka` `#5258` / `f1f32ecc`, GPL-3.0-or-later).
//!
//! `LARP_SNAPSHOT_SCATTER=0` disables the scatter dispatch and falls back to
//! the caller's per-snapshot copies.
//!
//! The CPU writes 16 bytes per snapshot into the list's own scratch memory
//! (which stays alive with the slabs), and the shader fills each slot with both
//! its payload and zero tail in one write per dword, so the two need no order.
//! Barriers around the batch are recorded via Enhanced Barriers
//! ([`crate::barriers::fed_snapshots`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE, ID3D12GraphicsCommandList7,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

use crate::barriers::Capture;
use crate::host::{
    Host, HostList, compile, host, root_param_constants, root_param_descriptor,
    root_signature_from_params,
};
use crate::shadow::Shadow;

const SCATTER_HLSL: &str = r#"
cbuffer Params : register(b0) { uint first; };
ByteAddressBuffer entries : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    // Source and destination offsets, dwords to copy, dwords in all.
    uint4 e = entries.Load4((first + group.x) * 16);
    for (uint i = thread; i < e.w; i += 64) {
        uint value = 0;
        // Nothing past the payload is read, not even to be thrown away.
        [branch] if (i < e.z) {
            value = src.Load(e.x + i * 4);
        }
        dst.Store(e.y + i * 4, value);
    }
}
"#;

/// Fewer snapshots than this are copied: a dispatch has state to set.
pub(crate) const LEAST: usize = 8;
/// More runs than this are copied: batches read one heap into a slab or two.
const MOST_RUNS: usize = 8;
/// The most thread groups of one dispatch along one axis.
const MOST_GROUPS: u32 = 65_535;

/// One snapshot copy + zero-pad slot inside a [`FedSnapshots`] batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FedSnapshot {
    pub(crate) src_offset: u64,
    pub(crate) slab_idx: u32,
    pub(crate) dst_offset: u32,
    pub(crate) src_idx: u32,
    pub(crate) copy_len: u32,
    pub(crate) pad_len: u32,
}

/// Prelude batch of fed snapshots ready to flush via scatter dispatch or copy fallback.
#[derive(Default)]
pub(crate) struct FedSnapshots {
    pub(crate) sources: Vec<Arc<Shadow>>,
    pub(crate) copies: Vec<FedSnapshot>,
    pub(crate) zeros: Option<&'static ID3D12Resource>,
    /// One reference per destination slab, acquired only at submission.
    pub(crate) destinations: Vec<ID3D12Resource>,
    /// Scatter dispatch plan written into list scratch memory at submission.
    pub(crate) table: Option<Table>,
}

impl FedSnapshots {
    /// Emits Enhanced Barrier bracketing around either the scatter dispatch
    /// (`self.table.is_some()`) or the caller's per-snapshot `fallback_copy`.
    pub(crate) fn flush(&self, list: &ID3D12GraphicsCommandList7, fallback_copy: impl FnOnce()) {
        if self.copies.is_empty() || self.destinations.is_empty() {
            return;
        }
        if let Some(table) = &self.table {
            crate::barriers::fed_snapshots(
                list,
                Capture::Dispatch,
                self.sources.iter().map(|s| &s.buffer),
                &self.destinations,
                || table.record(list, self),
            );
        } else {
            crate::barriers::fed_snapshots(
                list,
                Capture::Copy,
                self.sources.iter().map(|s| &s.buffer),
                &self.destinations,
                fallback_copy,
            );
        }
    }
}

/// Snapshots next to each other in the table with one source and one slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    /// Index of the source, `None` while the run has only zeros to write.
    src: Option<u32>,
    slab: u32,
    first: u32,
    count: u32,
}

type Runs = Vec<Run>;

pub(crate) struct Table {
    gpu: u64,
    runs: Runs,
    shader: &'static Shader,
}

struct Shader {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_SNAPSHOT_SCATTER").is_ok_and(|v| v.trim() == "0"))
}

/// The shader, made at the first call. `None` if off or it cannot be made.
fn shader(host: &Host) -> Option<&'static Shader> {
    static SHADER: OnceLock<Option<Shader>> = OnceLock::new();
    if !on() {
        return None;
    }
    SHADER
        .get_or_init(|| match Shader::new(host) {
            Ok(shader) => {
                tracing::info!("fed snapshots: one dispatch a batch");
                Some(shader)
            }
            Err(e) => {
                tracing::warn!(error = %e, "fed snapshots: no shader, copying each");
                None
            }
        })
        .as_ref()
}

/// Makes the shader ahead of the first frame.
#[allow(dead_code)] // Called by `host.rs` once wired.
pub(crate) fn prewarm(host: &Host) {
    let _ = shader(host);
}

impl Shader {
    fn new(host: &Host) -> windows::core::Result<Self> {
        use windows::core::s;
        let code = compile(SCATTER_HLSL, s!("main"), s!("cs_5_1"))?;
        let root = root_signature_from_params(
            &host.device,
            &[
                root_param_constants(0, 1),
                root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ],
        )?;
        // SAFETY: the bytecode and root signature live through the call, and
        // the description borrows the signature without a count of its own.
        let pso = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?
        };
        Ok(Self { root, pso })
    }
}

/// The table's entry for `copy`: what the shader reads. `None` if a dword
/// access cannot do it: the shader moves whole dwords at 32-bit offsets.
fn entry(copy: &FedSnapshot) -> Option<[u32; 4]> {
    let src = if copy.copy_len == 0 {
        0
    } else {
        u32::try_from(copy.src_offset).ok()?
    };
    src.checked_add(copy.copy_len)?;
    let all = copy.copy_len.checked_add(copy.pad_len)?;
    copy.dst_offset.checked_add(all)?;
    ((src | copy.dst_offset | copy.copy_len | copy.pad_len) & 3 == 0)
        .then_some([src, copy.dst_offset, copy.copy_len / 4, all / 4])
}

/// The dispatches for `copies`, or `None` if they are to be copied.
fn plan(copies: &[FedSnapshot]) -> Option<Runs> {
    if copies.len() < LEAST {
        return None;
    }
    let mut runs: Runs = Vec::with_capacity(2);
    for (i, copy) in copies.iter().enumerate() {
        entry(copy)?;
        let src = (copy.copy_len != 0).then_some(copy.src_idx);
        if let Some(run) = runs.last_mut()
            && run.slab == copy.slab_idx
            && run.count < MOST_GROUPS
            && (src.is_none() || run.src.is_none() || run.src == src)
        {
            run.src = run.src.or(src);
            run.count += 1;
            continue;
        }
        if runs.len() == MOST_RUNS {
            return None;
        }
        runs.push(Run {
            src,
            slab: copy.slab_idx,
            first: u32::try_from(i).ok()?,
            count: 1,
        });
    }
    Some(runs)
}

/// The table for `copies` in `list`'s scratch memory, or `None` if they are
/// to be copied. At submission, once a batch.
#[allow(dead_code)] // Called by `host.rs` once wired.
pub(crate) fn table(list: &HostList, copies: &[FedSnapshot]) -> Option<Table> {
    if !on() {
        return None;
    }
    let table = make(list, copies);
    count(table.is_some());
    table
}

/// Logs periodically how many batches took the dispatch path.
fn count(dispatched: bool) {
    static BATCHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    BATCHES[usize::from(dispatched)].fetch_add(1, Ordering::Relaxed);
    let [copied, dispatched] = BATCHES.each_ref().map(|n| n.load(Ordering::Relaxed));
    if (copied + dispatched).is_power_of_two() {
        tracing::info!(dispatched, copied, "fed snapshots: batches so far");
    }
}

fn make(list: &HostList, copies: &[FedSnapshot]) -> Option<Table> {
    let runs = plan(copies)?;
    let shader = shader(host()?)?;
    let (gpu, data) = list.scratch(copies.len() as u64 * 16)?;
    let data = data.cast::<[u32; 4]>();
    for (i, copy) in copies.iter().enumerate() {
        let entry = entry(copy).expect("planned snapshot");
        // SAFETY: the scratch range has 16 bytes a snapshot, on 256 bytes,
        // is this caller's alone, and is only written.
        unsafe { data.add(i).write(entry) };
    }
    Some(Table { gpu, runs, shader })
}

impl Table {
    /// Records the dispatches. The Enhanced Barriers around them are emitted by
    /// the caller ([`crate::barriers::fed_snapshots`] or [`FedSnapshots::flush`]).
    /// The slots are disjoint, so no barrier is needed between runs.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList7, batch: &FedSnapshots) {
        // SAFETY: an open list. The title list holds the table's scratch,
        // the slabs, and the sources until the flight lands.
        unsafe {
            list.SetComputeRootSignature(&self.shader.root);
            list.SetPipelineState(&self.shader.pso);
            list.SetComputeRootShaderResourceView(1, self.gpu);
            for run in &self.runs {
                // A run of zeros reads no source. The table stands in for it.
                let src = run
                    .src
                    .map_or(self.gpu, |i| batch.sources[i as usize].buffer.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(2, src);
                list.SetComputeRootUnorderedAccessView(
                    3,
                    batch.destinations[run.slab as usize].GetGPUVirtualAddress(),
                );
                list.SetComputeRoot32BitConstant(0, run.first, 0);
                list.Dispatch(run.count, 1, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(src_idx: u32, slab_idx: u32, src_offset: u64, copy_len: u32, pad_len: u32) -> FedSnapshot {
        FedSnapshot { src_offset, slab_idx, dst_offset: 256, src_idx, copy_len, pad_len }
    }

    #[test]
    fn only_whole_dwords_at_32_bit_offsets_go_to_the_shader() {
        assert_eq!(entry(&slot(0, 0, 20, 12, 244)), Some([20, 256, 3, 64]));
        // Zeros only: the source offset means nothing.
        assert_eq!(entry(&slot(0, 0, u64::MAX, 0, 256)), Some([0, 256, 0, 64]));
        for odd in [
            slot(0, 0, 21, 12, 244),
            slot(0, 0, 20, 13, 243),
            slot(0, 0, 1 << 32, 12, 244),
            slot(0, 0, u64::from(u32::MAX) - 3, 12, 244),
        ] {
            assert_eq!(entry(&odd), None);
            let mut copies = [slot(0, 0, 20, 12, 244); LEAST];
            assert!(plan(&copies).is_some());
            // One such snapshot leaves the whole batch to the copies.
            copies[3] = odd;
            assert_eq!(plan(&copies), None);
        }
        assert_eq!(plan(&[slot(0, 0, 20, 12, 244); LEAST - 1]), None);
    }

    #[test]
    fn a_run_has_one_source_and_one_slab_and_every_snapshot_is_in_one() {
        let zeros = |slab| slot(0, slab, 0, 0, 256);
        let read = |src, slab| slot(src, slab, 20, 12, 244);
        // Zeros join any source, and take that of the run behind them.
        let copies = [
            zeros(0),
            read(1, 0),
            zeros(0),
            read(1, 0),
            read(2, 0),
            read(2, 1),
            zeros(1),
            read(2, 1),
        ];
        let runs = plan(&copies).unwrap();
        let run = |src, slab, first, count| Run { src: Some(src), slab, first, count };
        assert_eq!(runs.as_slice(), [run(1, 0, 0, 4), run(2, 0, 4, 1), run(2, 1, 5, 3)]);
        assert_eq!(plan(&[zeros(0); LEAST]).unwrap()[0].src, None);
        let mixed: Vec<_> = (0..=MOST_RUNS as u32).map(|i| read(i, 0)).collect();
        assert_eq!(plan(&mixed), None);
        let long = plan(&vec![read(0, 0); MOST_GROUPS as usize + 1]).unwrap();
        assert_eq!(long.as_slice(), [run(0, 0, 0, MOST_GROUPS), run(0, 0, MOST_GROUPS, 1)]);
    }

    #[test]
    fn scatter_shader_contains_no_isfinite_or_legacy_barrier() {
        assert!(!SCATTER_HLSL.contains("isfinite("));
        assert!(SCATTER_HLSL.contains("[numthreads(64, 1, 1)]"));
    }
}
