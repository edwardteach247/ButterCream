//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, plus the plain-C SEH compiler guard (`d3d12ma/seh_guard.c`) for `pipeline/blobs.rs`.
//! Only a Windows target has D3D12.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(larp_pgo_gen)");
    println!("cargo:rerun-if-changed=d3d12ma");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        // Prevent crash at MSVCP140+0x12f70 when larp.exe runs beside the game's
        // older MSVCP140.dll (14.29), whose _Mtx_lock reads null on a constexpr mutex.
        .define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None)
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");
    // Plain C (no .cpp(true)): MSVC __try/__except cannot mix with /EHsc.
    cc::Build::new()
        .file("d3d12ma/seh_guard.c")
        .warnings(false)
        .compile("larp_seh_guard");
}
