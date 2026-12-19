//! Per-thread scratch vector reuse for `rt::record_jobs` (`LARP_RT_RECORD_SCRATCH`,
//! default ON; `0`/`off`/`false`/`no` disables; `W9C+-3` / `57-larp-more-better v0.6.1`).
//!
//! Lifetimes: `ScratchGuard` drops all vectors in reverse order before returning
//! their heap allocations to TLS, guaranteeing that no `ID3D12Resource`, `Arc<Holds>`,
//! `Arc<Range>`, `Arc<Span>`, `Arc<Lease>`, or `Structure` ever outlives a `record_jobs`
//! call — including on early-return paths. Re-entrant calls on the same thread cleanly
//! allocate fresh lists without panicking.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{BatchWrites, CachedDecodes, DecodeKey, Holds, Lease, PostBuild, Range, RecycledRtIo, Structure};
use super::megakernel::{DecodeSpec, PositionSpec, TriangleSpec};
use crate::sparse::Span;

/// Whether `LARP_RT_RECORD_SCRATCH` is enabled (on by default; `0`/`off`/`false`/`no` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_RECORD_SCRATCH")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// `(job_index, instance_descs_gpu_va, holds, ranges)`.
pub(super) type Table = (usize, u64, Arc<Holds>, Arc<Vec<Arc<Range>>>);
/// `(desc, job_index, Option<(post_buf_index, slot)>)`.
pub(super) type Desc = (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<(u32, u32)>);
pub(super) type BuildMem = (Result<u64, u64>, u64, u64);
pub(super) type Top = (u64, ID3D12Resource, u64, Option<Arc<Span>>, Option<Arc<Holds>>);

/// `record_jobs`' reusable scratch vectors.
#[derive(Default)]
pub(super) struct Lists {
    pub(super) written: Vec<(ID3D12Resource, RecycledRtIo)>,
    pub(super) tables: Vec<Table>,
    pub(super) descs: Vec<Desc>,
    pub(super) post_bufs: Vec<(Arc<PostBuild>, u64)>,
    pub(super) scratch_at: Vec<BuildMem>,
    pub(super) writes: Vec<(usize, Arc<Range>)>,
    pub(super) tops: Vec<Top>,
    pub(super) built_resources: Vec<ID3D12Resource>,
    pub(super) built_ptrs: Vec<*mut core::ffi::c_void>,
    pub(super) slab_res: Vec<ID3D12Resource>,
    pub(super) slab_ptrs: Vec<*mut core::ffi::c_void>,
    pub(super) dropped_structures: Vec<Structure>,
    pub(super) held_leases: Vec<Arc<Lease>>,
    pub(super) held_tlas_ranges: Vec<Arc<Vec<Arc<Range>>>>,
    pub(super) job_decoded: Vec<Option<Arc<CachedDecodes>>>,
    pub(super) populate_indices: Vec<usize>,
    pub(super) decode_offsets: Vec<(u64, bool)>,
    pub(super) decode_seen: crate::host::FastMap<DecodeKey, u64>,
    pub(super) decode_specs: Vec<DecodeSpec>,
    pub(super) pos_specs: Vec<PositionSpec>,
    pub(super) tri_specs: Vec<TriangleSpec>,
    pub(super) copy_lens: Vec<(u64, u64)>,
    pub(super) prealloc_ranges: Vec<Option<Arc<Range>>>,
    pub(super) prealloc_leases: Vec<Option<Arc<Lease>>>,
    pub(super) slim_waits: Vec<(u64, Arc<Lease>, (Arc<PostBuild>, u32))>,
    pub(super) ranges: Vec<(u64, u64)>,
    pub(super) active_scratch: BatchWrites,
    pub(super) active_dest: BatchWrites,
}

thread_local! {
    static KEPT: RefCell<Lists> = RefCell::new(Lists::default());
}

/// RAII guard returning cleared vector capacities to TLS on drop (even on early return).
pub(super) struct Guard(Option<Lists>);

impl Deref for Guard {
    type Target = Lists;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("scratch guard active")
    }
}

impl DerefMut for Guard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("scratch guard active")
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let Some(mut lists) = self.0.take() else { return };
        // Clear in reverse order so no GPU resource or Arc lives past `record_jobs`.
        lists.active_dest.clear();
        lists.active_scratch.clear();
        lists.ranges.clear();
        lists.slim_waits.clear();
        lists.prealloc_leases.clear();
        lists.prealloc_ranges.clear();
        lists.copy_lens.clear();
        lists.tri_specs.clear();
        lists.pos_specs.clear();
        lists.decode_specs.clear();
        lists.decode_seen.clear();
        if lists.decode_seen.capacity() > 1024 {
            lists.decode_seen.shrink_to(256);
        }
        lists.decode_offsets.clear();
        lists.populate_indices.clear();
        lists.job_decoded.clear();
        lists.held_tlas_ranges.clear();
        lists.held_leases.clear();
        lists.dropped_structures.clear();
        lists.slab_ptrs.clear();
        lists.slab_res.clear();
        lists.built_ptrs.clear();
        lists.built_resources.clear();
        lists.tops.clear();
        lists.writes.clear();
        lists.scratch_at.clear();
        lists.post_bufs.clear();
        lists.descs.clear();
        lists.tables.clear();
        lists.written.clear();
        if on() {
            let _ = KEPT.try_with(|k| {
                if let Ok(mut g) = k.try_borrow_mut() {
                    *g = lists;
                }
            });
        }
    }
}

/// Takes this thread's cached lists from its last call (or fresh ones if off / re-entrant).
pub(super) fn take() -> Guard {
    let lists = if !on() {
        Lists::default()
    } else {
        KEPT.try_with(|k| k.try_borrow_mut().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default())
            .unwrap_or_default()
    };
    Guard(Some(lists))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_guard_clears_and_reuses_capacity_across_calls() {
        {
            let mut g = take();
            g.descs.reserve(32);
            g.scratch_at.push((Ok(0x1000), 256, 512));
            assert!(g.descs.capacity() >= 32);
            assert_eq!(g.scratch_at.len(), 1);
        }
        {
            let g = take();
            assert!(g.scratch_at.is_empty());
            if on() {
                assert!(g.descs.capacity() >= 32);
            }
        }
    }
}
