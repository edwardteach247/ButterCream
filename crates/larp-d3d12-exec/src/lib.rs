//! Zero-global-lock execution planning, cadence state machines, and direct
//! D3D12 segmented command-list execution (`FN2-ARC.2` / `NS3-3.1`).
//!
//! - [`cadence`]: `FrameCadenceEngine` Mode A/B/C/D pacing authority & `TwoStageState`
//! - [`exec_plan`]: `ListBatchPlan` / `PodExecPlan` batch coalescer & `FenceRetirementTracker`
//! - [`mpo`]: Pure-Rust DXGI/MPO hardware-composition evaluation & transition debouncing
//! - [`segment_pool`]: Platform-neutral 64-byte [`PassSummary`] and inline
//!   Baphomet absorption planner, plus `#[cfg(windows)]` [`SegmentPool`] owning
//!   pooled `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments
//!   with cached `CommandList2/4/6/7/10` interfaces.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod cadence;
mod exec_plan;
pub mod mpo;
mod segment_pool;

pub use cadence::*;
pub use exec_plan::*;
pub use mpo::*;
pub use segment_pool::*;
