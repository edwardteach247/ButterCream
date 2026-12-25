//! Pure-Rust persistent 1:1 SM 6.6 bindless slot allocator and RAGE
//! `grcContext::Flush` / `table_fill` decoder + shadow verifier (`FN2-ARC.2`).
//!
//! Zero `windows` / D3D12 COM dependencies. Runtime global locks, telemetry
//! logging, and `descriptor::stage` epoch wiring live in `larp-gpu`.

pub mod flush;
pub mod slots;

pub use flush::*;
pub use slots::{BindlessHeapKind, PersistentBindlessSlot, PersistentBindlessTable};
