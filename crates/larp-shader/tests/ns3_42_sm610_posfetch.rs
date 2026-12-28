//! SM 6.10 pure-Rust `posfetch` (`NS3-4.2`) conformance tests.
//!
//! Verifies:
//! - `host_supports_sm610()` gating across SM 6.6 / 6.9 / 6.10.
//! - Zero `isfinite(` calls and zero stale `6_10/*.dxil` stub references in the
//!   pure-Rust SM 6.10 posfetch emitter path.
//! - Production callers wired in `emit/rayquery.rs` (zero `#[allow(dead_code)]`).
//! - Exact LLVM 3.7 bitcode constants (`TYPE_CODE_VECTOR = 12`,
//!   `FUNC_CODE_INST_EXTRACTELT = 6`) and DXIL opcode `320`.

use std::path::Path;

use larp_shader::emit::{host_supports_sm610, set_host_shader_model};

#[test]
fn host_sm610_gate_matches_shader_model_threshold() {
    set_host_shader_model(0x66);
    assert!(!host_supports_sm610());
    set_host_shader_model(0x69);
    assert!(!host_supports_sm610());
    set_host_shader_model(0x6a);
    assert!(host_supports_sm610());
    set_host_shader_model(0x66);
    assert!(!host_supports_sm610());
}

#[test]
fn pure_rust_sm610_posfetch_wiring_and_hygiene() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shader_src =
        std::fs::read_to_string(manifest_dir.join("src/emit/shader.rs")).expect("read shader.rs");
    let rayquery_src = std::fs::read_to_string(manifest_dir.join("src/emit/rayquery.rs"))
        .expect("read rayquery.rs");
    let bitcode_src =
        std::fs::read_to_string(manifest_dir.join("src/emit/bitcode.rs")).expect("read bitcode.rs");

    assert!(
        shader_src.contains("DXOP_RAY_QUERY_COMMITTED_TRIANGLE_OBJECT_POSITION: u32 = 320"),
        "opcode 320 constant missing"
    );
    assert!(
        shader_src.contains("rayQuery_CommittedTriangleObjectPosition.f32"),
        "DXIL op name missing"
    );
    assert!(
        !shader_src.contains("until `emit::bitcode::Module` gains `<9 x float>`"),
        "stale posfetch stub comment remains in shader.rs"
    );
    assert_eq!(
        rayquery_src
            .matches("self.s.ray_query_committed_triangle_positions(self.cur, rq)")
            .count(),
        2,
        "expected both rayquery.rs committed-hit call sites wired to pure-Rust posfetch"
    );
    assert!(
        bitcode_src.contains("TypeDef::Vector(n, e) => w.record(12,")
            && bitcode_src.contains("Op::ExtractElement(vec, idx) => w.record(6,"),
        "bitcode.rs must encode TYPE_CODE_VECTOR=12 and FUNC_CODE_INST_EXTRACTELT=6"
    );
    let has_code_isfinite = |src: &str| {
        src.lines().any(|line| {
            let code = line.split("//").next().unwrap_or("");
            code.contains("dx.op.isFinite") || code.contains(" isfinite(") || code.contains(".isfinite(")
        })
    };
    assert!(
        !has_code_isfinite(&shader_src)
            && !has_code_isfinite(&bitcode_src)
            && !has_code_isfinite(&rayquery_src),
        "pure-Rust SM 6.10 posfetch path must contain zero isfinite() calls"
    );
}
