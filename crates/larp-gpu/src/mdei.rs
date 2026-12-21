//! Pass-boundary multi-PSO MDEI indirect draw collector (`V7-E2`).
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Complements `crate::indirect::PassGatherBatch` (which remains unchanged while
//!   `indirect.rs` is owned outside this slice) with cross-PSO pass-boundary batching
//!   specifically targeting `skip_prior_write` fallbacks (`53.6%` / `4.09M` indirect
//!   draws that fell back when per-PSO gather ran mid-pass after prior draws wrote
//!   indirect, vertex, or RT buffers).
//!
//! # Gating & Telemetry
//! - `LARP_MDEI_PASS_BOUNDARY=0|1` (strictly default `0` for clean A/B!).
//! - Counters:
//!   - `pass_boundary_batched`: indirect draw records folded into pre-pass batches.
//!   - `skip_prior_write_saved`: indirect draw records that would have fallen back
//!     to solo `skip_prior_write` under per-PSO mid-pass gathering.
//!   - `pass_boundary_dispatches`: single pre-pass `gather_cs` dispatches emitted.
//!   - `pass_boundary_rejected`: runs rejected fail-closed (mid-pass write, overlap,
//!     self-alias, invalid layout/alignment, or `u32` dword overflow).
//!
//! # Coordinator Hook
//! `lib.rs` and `draw.rs` are outside this worktree slice; to activate in `larp-gpu`:
//! 1. Add `pub(crate) mod mdei;` in `crates/larp-gpu/src/lib.rs`.
//! 2. In `crates/larp-gpu/src/draw.rs` at pass start, call `mdei::PassBoundaryMdei::begin_pass(epoch)`,
//!    push each eligible indirect draw descriptor via `push_draw(...)`, and flush once before
//!    draw #0 via `build_plan(is_compute)` feeding `indirect::record_mdei_gather_inline` /
//!    `PassGatherBatch`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Relaxed, Release}};

// D3D12 Enhanced Barrier constants matching `d3d12.h` (`barriers.rs`).
pub(crate) const BARRIER_SYNC_ALL_SHADING: u32 = 0x1000;
pub(crate) const BARRIER_SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const BARRIER_SYNC_COPY: u32 = 0x200;
pub(crate) const BARRIER_SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const BARRIER_SYNC_CLEAR_UAV: u32 = 0x8000;

pub(crate) const BARRIER_ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const BARRIER_ACCESS_UNORDERED_ACCESS: u32 = 0x10;
pub(crate) const BARRIER_ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;

const THREADGROUP_SIZE: u32 = 64;
const JOB_HEADER_WORDS: usize = 5;

/// Packed opt-in gate for `LARP_MDEI_PASS_BOUNDARY` (`0` = uninit, `1` = off, `2` = on).
static GATE_STATE: AtomicU8 = AtomicU8::new(0);

static PASS_BOUNDARY_BATCHED: AtomicU64 = AtomicU64::new(0);
static SKIP_PRIOR_WRITE_SAVED: AtomicU64 = AtomicU64::new(0);
static PASS_BOUNDARY_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static PASS_BOUNDARY_REJECTED: AtomicU64 = AtomicU64::new(0);

/// Returns whether `LARP_MDEI_PASS_BOUNDARY=1` is enabled (strictly default `0`).
#[inline(always)]
pub(crate) fn pass_boundary_enabled() -> bool {
    let s = GATE_STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("LARP_MDEI_PASS_BOUNDARY").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
            })
        })
    }
    let on = init();
    GATE_STATE.store(if on { 2 } else { 1 }, Release);
    on
}

/// Snapshot of cumulative or delta pass-boundary MDEI telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PassBoundaryStats {
    pub(crate) pass_boundary_batched: u64,
    pub(crate) skip_prior_write_saved: u64,
    pub(crate) pass_boundary_dispatches: u64,
    pub(crate) pass_boundary_rejected: u64,
}

/// Reads and resets telemetry counters (for periodic 30 s `log` summaries).
#[allow(dead_code)]
pub(crate) fn take_stats() -> PassBoundaryStats {
    PassBoundaryStats {
        pass_boundary_batched: PASS_BOUNDARY_BATCHED.swap(0, Relaxed),
        skip_prior_write_saved: SKIP_PRIOR_WRITE_SAVED.swap(0, Relaxed),
        pass_boundary_dispatches: PASS_BOUNDARY_DISPATCHES.swap(0, Relaxed),
        pass_boundary_rejected: PASS_BOUNDARY_REJECTED.swap(0, Relaxed),
    }
}

/// Formats a compact per-frame telemetry line when non-zero activity occurred.
#[allow(dead_code)]
pub(crate) fn take_report_line(frames: f64) -> Option<String> {
    let s = take_stats();
    let total = s.pass_boundary_batched
        + s.skip_prior_write_saved
        + s.pass_boundary_dispatches
        + s.pass_boundary_rejected;
    if total == 0 {
        return None;
    }
    let f = frames.max(1.0);
    Some(format!(
        "mdei pass-boundary (LARP_MDEI_PASS_BOUNDARY=1): batched {:.1}/f skip_prior_write_saved {:.1}/f dispatches {:.1}/f rejected {:.1}/f",
        s.pass_boundary_batched as f64 / f,
        s.skip_prior_write_saved as f64 / f,
        s.pass_boundary_dispatches as f64 / f,
        s.pass_boundary_rejected as f64 / f,
    ))
}

/// Fail-closed rejection reason when an indirect draw descriptor cannot join the
/// pre-pass `gather_cs` batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassBoundaryReject {
    /// Indirect source buffer was written after `pass_boundary_epoch`.
    MidPassWrite,
    /// Descriptor list is empty or destination/source buffer pointer is null.
    Empty,
    /// `src_buf_raw == dst_buf_raw` (read/write self-alias hazard in `gather_cs`).
    AliasHazard,
    /// Misaligned offset, unsupported `args_len` (must be `4` or `5`), invalid stride,
    /// or `prefix_words.len() != prefix_dw`.
    InvalidLayout,
    /// Destination byte span overlaps an earlier slice in the same pass batch.
    DstOverlap,
    /// Byte offset exceeds `u32` dword index range required by `gather_cs`.
    Overflow,
}

/// Descriptor for one indirect draw run belonging to `pso_key` collected at pass start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassBoundaryDrawDesc<'a> {
    pub(crate) pso_key: u64,
    pub(crate) src_buf_raw: usize,
    pub(crate) dst_buf_raw: usize,
    pub(crate) dst_off: u64,
    pub(crate) stride_dw: u32,
    pub(crate) prefix_dw: u32,
    pub(crate) args_len: u32,
    pub(crate) src_write_epoch: u64,
    /// True when prior per-PSO mid-pass gathering would have hit `skip_prior_write`.
    pub(crate) would_skip_prior_write: bool,
    pub(crate) src_offsets: &'a [u64],
    pub(crate) prefix_words: &'a [u32],
}

/// One scoped buffer barrier emitted around the coalesced pre-pass `gather_cs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassBoundaryBarrier {
    pub(crate) buf_raw: usize,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) is_dst: bool,
}

/// One coalesced `gather_cs` dispatch covering every collected PSO sharing `(src, dst)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassBoundaryDispatch {
    pub(crate) src_buf_raw: usize,
    pub(crate) dst_buf_raw: usize,
    pub(crate) jobs_offset_dw: u32,
    pub(crate) job_count: u32,
    pub(crate) groups_x: u32,
}

/// Per-PSO `ExecuteIndirect` slice referencing its pre-gathered slot inside `dst_buf_raw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassBoundarySlice {
    pub(crate) pso_key: u64,
    pub(crate) dst_buf_raw: usize,
    pub(crate) dst_off: u64,
    pub(crate) stride_dw: u32,
    pub(crate) draw_count: u32,
}

/// Compiled pre-pass gather plan ready to be recorded before Draw #0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassBoundaryPlan {
    pub(crate) upload_words: Vec<u32>,
    pub(crate) pre_barriers: Vec<PassBoundaryBarrier>,
    pub(crate) dispatches: Vec<PassBoundaryDispatch>,
    pub(crate) post_barriers: Vec<PassBoundaryBarrier>,
    pub(crate) slices: Vec<PassBoundarySlice>,
    pub(crate) total_jobs: usize,
    pub(crate) prior_write_saved: usize,
    pub(crate) distinct_psos: usize,
}

#[derive(Clone, Copy, Debug)]
struct JobEntry {
    src_buf_raw: usize,
    dst_buf_raw: usize,
    dst_dw: u32,
    src_dw: u32,
    pre_dw: u32,
    pre_len: u32,
    arg_len: u32,
}

#[derive(Clone, Copy, Debug)]
struct DstRange {
    buf_raw: usize,
    start: u64,
    end: u64,
}

/// Pass-boundary multi-PSO indirect batch collector (`V7-E2`).
#[derive(Default)]
pub(crate) struct PassBoundaryMdei {
    pass_epoch: u64,
    prefix_words: Vec<u32>,
    jobs: Vec<JobEntry>,
    slices: Vec<PassBoundarySlice>,
    dst_ranges: Vec<DstRange>,
    prior_write_saved: usize,
    distinct_psos: Vec<u64>,
}

impl PassBoundaryMdei {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Resets collector state at render-pass start for `pass_boundary_epoch`.
    #[inline]
    pub(crate) fn begin_pass(&mut self, pass_boundary_epoch: u64) {
        self.pass_epoch = pass_boundary_epoch;
        self.prefix_words.clear();
        self.jobs.clear();
        self.slices.clear();
        self.dst_ranges.clear();
        self.prior_write_saved = 0;
        self.distinct_psos.clear();
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    #[inline]
    pub(crate) fn pass_boundary_epoch(&self) -> u64 {
        self.pass_epoch
    }

    #[inline]
    pub(crate) fn job_count(&self) -> usize {
        self.jobs.len()
    }

    #[inline]
    pub(crate) fn prior_write_saved(&self) -> usize {
        self.prior_write_saved
    }

    /// Collects one eligible multi-draw indirect run for `desc.pso_key` at pass start.
    /// Returns the number of jobs appended on success, or rejects fail-closed.
    pub(crate) fn push_run(
        &mut self,
        desc: PassBoundaryDrawDesc<'_>,
    ) -> Result<usize, PassBoundaryReject> {
        let reject = |reason: PassBoundaryReject| {
            PASS_BOUNDARY_REJECTED.fetch_add(1, Relaxed);
            Err(reason)
        };
        if desc.src_write_epoch > self.pass_epoch {
            return reject(PassBoundaryReject::MidPassWrite);
        }
        if desc.src_offsets.is_empty() || desc.src_buf_raw == 0 || desc.dst_buf_raw == 0 {
            return reject(PassBoundaryReject::Empty);
        }
        if desc.src_buf_raw == desc.dst_buf_raw {
            return reject(PassBoundaryReject::AliasHazard);
        }
        let min_stride = desc.prefix_dw.saturating_add(desc.args_len);
        if (desc.args_len != 4 && desc.args_len != 5)
            || desc.stride_dw < min_stride
            || desc.prefix_words.len() != desc.prefix_dw as usize
            || (desc.dst_off & 3) != 0
        {
            return reject(PassBoundaryReject::InvalidLayout);
        }
        let stride_bytes = u64::from(desc.stride_dw) * 4;
        let total_dst_bytes = match (desc.src_offsets.len() as u64).checked_mul(stride_bytes) {
            Some(b) if b > 0 => b,
            _ => return reject(PassBoundaryReject::Overflow),
        };
        let dst_end = match desc.dst_off.checked_add(total_dst_bytes) {
            Some(e) => e,
            None => return reject(PassBoundaryReject::Overflow),
        };
        let dst_end_dw = dst_end / 4;
        if dst_end_dw > u64::from(u32::MAX) {
            return reject(PassBoundaryReject::Overflow);
        }
        // Reject overlapping destination ranges across PSOs in the same pass batch.
        if self
            .dst_ranges
            .iter()
            .any(|r| r.buf_raw == desc.dst_buf_raw && desc.dst_off < r.end && r.start < dst_end)
        {
            return reject(PassBoundaryReject::DstOverlap);
        }
        // Validate all source offsets before mutating collector state.
        let mut src_dws = Vec::with_capacity(desc.src_offsets.len());
        for &src_off in desc.src_offsets {
            if (src_off & 3) != 0 {
                return reject(PassBoundaryReject::InvalidLayout);
            }
            let src_end = match src_off.checked_add(u64::from(desc.args_len) * 4) {
                Some(e) => e,
                None => return reject(PassBoundaryReject::Overflow),
            };
            if src_end / 4 > u64::from(u32::MAX) {
                return reject(PassBoundaryReject::Overflow);
            }
            src_dws.push((src_off / 4) as u32);
        }
        let pre_dw = match u32::try_from(self.prefix_words.len()) {
            Ok(v) => v,
            Err(_) => return reject(PassBoundaryReject::Overflow),
        };
        self.prefix_words.extend_from_slice(desc.prefix_words);
        let dst_base_dw = (desc.dst_off / 4) as u32;
        for (i, src_dw) in src_dws.into_iter().enumerate() {
            let dst_dw = dst_base_dw + (i as u32) * desc.stride_dw;
            self.jobs.push(JobEntry {
                src_buf_raw: desc.src_buf_raw,
                dst_buf_raw: desc.dst_buf_raw,
                dst_dw,
                src_dw,
                pre_dw,
                pre_len: desc.prefix_dw,
                arg_len: desc.args_len,
            });
        }
        self.dst_ranges.push(DstRange {
            buf_raw: desc.dst_buf_raw,
            start: desc.dst_off,
            end: dst_end,
        });
        let added = desc.src_offsets.len();
        self.slices.push(PassBoundarySlice {
            pso_key: desc.pso_key,
            dst_buf_raw: desc.dst_buf_raw,
            dst_off: desc.dst_off,
            stride_dw: desc.stride_dw,
            draw_count: added as u32,
        });
        if desc.would_skip_prior_write {
            self.prior_write_saved += added;
        }
        if !self.distinct_psos.contains(&desc.pso_key) {
            self.distinct_psos.push(desc.pso_key);
        }
        Ok(added)
    }

    /// Compiles every collected multi-PSO run into minimal coalesced pre-pass
    /// `gather_cs` dispatches (1 dispatch per unique `(src_buf_raw, dst_buf_raw)` pair)
    /// and updates global `pass_boundary_*` counters.
    pub(crate) fn build_plan(&self, is_compute_queue: bool) -> Option<PassBoundaryPlan> {
        if self.jobs.is_empty() {
            return None;
        }
        // Group jobs by `(src_buf_raw, dst_buf_raw)` preserving deterministic insertion order.
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for job in &self.jobs {
            let key = (job.src_buf_raw, job.dst_buf_raw);
            if !pairs.contains(&key) {
                pairs.push(key);
            }
        }
        let mut upload_words = Vec::with_capacity(
            self.prefix_words.len() + self.jobs.len() * JOB_HEADER_WORDS,
        );
        upload_words.extend_from_slice(&self.prefix_words);

        let mut dispatches = Vec::with_capacity(pairs.len());
        let mut seen_src = Vec::with_capacity(pairs.len());
        let mut seen_dst = Vec::with_capacity(pairs.len());
        let mut pre_barriers = Vec::with_capacity(pairs.len() * 2);
        let mut post_barriers = Vec::with_capacity(pairs.len());

        let src_sync_before = if is_compute_queue {
            BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY | BARRIER_SYNC_CLEAR_UAV
        } else {
            BARRIER_SYNC_ALL_SHADING | BARRIER_SYNC_COPY | BARRIER_SYNC_CLEAR_UAV
        };

        for (src, dst) in pairs {
            let jobs_offset_dw = u32::try_from(upload_words.len()).ok()?;
            let mut job_count = 0u32;
            for job in &self.jobs {
                if job.src_buf_raw == src && job.dst_buf_raw == dst {
                    upload_words.extend_from_slice(&[
                        job.dst_dw,
                        job.src_dw,
                        job.pre_dw,
                        job.pre_len,
                        job.arg_len,
                    ]);
                    job_count += 1;
                }
            }
            let groups_x = job_count.div_ceil(THREADGROUP_SIZE);
            dispatches.push(PassBoundaryDispatch {
                src_buf_raw: src,
                dst_buf_raw: dst,
                jobs_offset_dw,
                job_count,
                groups_x,
            });
            if !seen_src.contains(&src) {
                seen_src.push(src);
                pre_barriers.push(PassBoundaryBarrier {
                    buf_raw: src,
                    sync_before: src_sync_before,
                    sync_after: BARRIER_SYNC_COMPUTE_SHADING,
                    access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                    access_after: BARRIER_ACCESS_SHADER_RESOURCE,
                    is_dst: false,
                });
            }
            if !seen_dst.contains(&dst) {
                seen_dst.push(dst);
                pre_barriers.push(PassBoundaryBarrier {
                    buf_raw: dst,
                    sync_before: BARRIER_SYNC_EXECUTE_INDIRECT,
                    sync_after: BARRIER_SYNC_COMPUTE_SHADING,
                    access_before: BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    access_after: BARRIER_ACCESS_UNORDERED_ACCESS,
                    is_dst: true,
                });
                post_barriers.push(PassBoundaryBarrier {
                    buf_raw: dst,
                    sync_before: BARRIER_SYNC_COMPUTE_SHADING,
                    sync_after: BARRIER_SYNC_EXECUTE_INDIRECT,
                    access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                    access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    is_dst: true,
                });
            }
        }

        PASS_BOUNDARY_BATCHED.fetch_add(self.jobs.len() as u64, Relaxed);
        SKIP_PRIOR_WRITE_SAVED.fetch_add(self.prior_write_saved as u64, Relaxed);
        PASS_BOUNDARY_DISPATCHES.fetch_add(dispatches.len() as u64, Relaxed);

        Some(PassBoundaryPlan {
            upload_words,
            pre_barriers,
            dispatches,
            post_barriers,
            slices: self.slices.clone(),
            total_jobs: self.jobs.len(),
            prior_write_saved: self.prior_write_saved,
            distinct_psos: self.distinct_psos.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_boundary_defaults_off() {
        if std::env::var_os("LARP_MDEI_PASS_BOUNDARY").is_none() {
            assert!(!pass_boundary_enabled());
        }
    }

    #[test]
    fn pass_boundary_coalesces_multiple_psos_into_single_prepass_gather() {
        let _ = take_stats();
        let mut collector = PassBoundaryMdei::new();
        collector.begin_pass(42);
        assert!(collector.is_empty());
        assert_eq!(collector.pass_boundary_epoch(), 42);

        let pre_a = [0x11u32, 0x22];
        let pre_b = [0x33u32, 0x44, 0x55];
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc {
                pso_key: 1001,
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 0,
                stride_dw: 8,
                prefix_dw: 2,
                args_len: 4,
                src_write_epoch: 40,
                would_skip_prior_write: true,
                src_offsets: &[0, 64, 128, 192],
                prefix_words: &pre_a,
            }),
            Ok(4)
        );
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc {
                pso_key: 2002,
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 128,
                stride_dw: 8,
                prefix_dw: 3,
                args_len: 5,
                src_write_epoch: 42,
                would_skip_prior_write: true,
                src_offsets: &[256, 320],
                prefix_words: &pre_b,
            }),
            Ok(2)
        );
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc {
                pso_key: 3003,
                src_buf_raw: 0x1000,
                dst_buf_raw: 0x9000,
                dst_off: 192,
                stride_dw: 8,
                prefix_dw: 2,
                args_len: 4,
                src_write_epoch: 42,
                would_skip_prior_write: false,
                src_offsets: &[384],
                prefix_words: &pre_a,
            }),
            Ok(1)
        );

        assert_eq!(collector.prior_write_saved(), 6);
        let plan = collector.build_plan(false).expect("non-empty plan");
        assert_eq!(plan.distinct_psos, 3);
        assert_eq!(plan.total_jobs, 7);
        assert_eq!(plan.prior_write_saved, 6);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].job_count, 7);
        assert_eq!(plan.dispatches[0].groups_x, 1);
        assert_eq!(plan.pre_barriers.len(), 2);
        assert_eq!(plan.post_barriers.len(), 1);
        assert_eq!(plan.slices.len(), 3);
        assert_eq!(
            plan.pre_barriers[0].sync_before,
            BARRIER_SYNC_ALL_SHADING | BARRIER_SYNC_COPY | BARRIER_SYNC_CLEAR_UAV
        );
        // Packed job headers: `[dst_dw, src_dw, pre_dw, pre_len, arg_len]`.
        let j0 = plan.dispatches[0].jobs_offset_dw as usize;
        assert_eq!(&plan.upload_words[j0..j0 + 5], &[0, 0, 0, 2, 4]);
        let j4 = j0 + 4 * 5;
        assert_eq!(&plan.upload_words[j4..j4 + 5], &[32, 64, 2, 3, 5]);

        // Compute-queue variant never sets ALL_SHADING.
        let cmp = collector.build_plan(true).expect("compute plan");
        assert_eq!(cmp.pre_barriers[0].sync_before & BARRIER_SYNC_ALL_SHADING, 0);
        assert_ne!(cmp.pre_barriers[0].sync_before & BARRIER_SYNC_COMPUTE_SHADING, 0);

        let stats = take_stats();
        assert_eq!(stats.pass_boundary_batched, 14);
        assert_eq!(stats.skip_prior_write_saved, 12);
        assert_eq!(stats.pass_boundary_dispatches, 2);
    }

    #[test]
    fn pass_boundary_rejects_hazards_overlaps_and_overflows() {
        let mut collector = PassBoundaryMdei::new();
        collector.begin_pass(10);
        let pre = [1u32, 2];
        let base = PassBoundaryDrawDesc {
            pso_key: 1,
            src_buf_raw: 0x1000,
            dst_buf_raw: 0x9000,
            dst_off: 0,
            stride_dw: 8,
            prefix_dw: 2,
            args_len: 4,
            src_write_epoch: 10,
            would_skip_prior_write: true,
            src_offsets: &[0, 64],
            prefix_words: &pre,
        };
        assert_eq!(collector.push_run(base), Ok(2));
        // Mid-pass write after boundary epoch.
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { src_write_epoch: 11, dst_off: 128, ..base }),
            Err(PassBoundaryReject::MidPassWrite)
        );
        // Overlapping dst slice across PSOs.
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { pso_key: 2, dst_off: 32, ..base }),
            Err(PassBoundaryReject::DstOverlap)
        );
        // Self-alias src == dst.
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { dst_buf_raw: 0x1000, dst_off: 128, ..base }),
            Err(PassBoundaryReject::AliasHazard)
        );
        // Misaligned / bad args_len / prefix length mismatch.
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { dst_off: 130, ..base }),
            Err(PassBoundaryReject::InvalidLayout)
        );
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { args_len: 6, dst_off: 128, ..base }),
            Err(PassBoundaryReject::InvalidLayout)
        );
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { prefix_words: &[1], dst_off: 128, ..base }),
            Err(PassBoundaryReject::InvalidLayout)
        );
        // u32 dword index overflow.
        assert_eq!(
            collector.push_run(PassBoundaryDrawDesc { dst_off: (u64::from(u32::MAX) + 1) * 4, ..base }),
            Err(PassBoundaryReject::Overflow)
        );
        assert_eq!(collector.job_count(), 2);
    }
}
