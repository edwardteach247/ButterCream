//! Pure-Rust, zero-global-lock execution planning & cadence state machines (`FN2-ARC.2`).
//!
//! Zero `windows` / D3D12 COM dependencies, zero global mutexes, zero `unsafe`:
//! - [`cadence`]: `FrameCadenceEngine` Mode A/B/C/D pacing authority & `TwoStageState`
//! - [`exec_plan`]: `ListBatchPlan` / `PodExecPlan` batch coalescer & `FenceRetirementTracker`

#![forbid(unsafe_code)]

pub mod cadence;
pub mod exec_plan;

pub use cadence::*;
pub use exec_plan::*;
