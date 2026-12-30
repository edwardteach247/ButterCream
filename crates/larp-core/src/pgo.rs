//! Profile-guided optimisation helpers: flushing and resetting counters in an
//! instrumented build (`-Cprofile-generate`) without toggling any Cargo feature
//! or `--cfg` flag (`S-11`, `20-tequila 696157d8`, GPL-3.0-or-later).
//!
//! LLVM matches a function's counts using symbols that embed the crate's
//! metadata hash and codegen unit. Enabling a Cargo feature only during Stage 1
//! alters crate hashes and silently drops profile counts in Stage 2. Compiling
//! this module into every build lets the linker select compiler-rt's real
//! `__llvm_profile_*` functions when instrumented and zero-cost stand-ins
//! otherwise.

/// Sentinel returned by the stand-in when not linked against LLVM's profile
/// runtime (the real runtime returns `0` on success or `-1` on failure).
#[cfg(all(windows, target_env = "msvc"))]
const NOT_INSTRUMENTED: i32 = -77;

// Emit COFF `/ALTERNATENAME` linker directives directly into `.drectve` via
// `global_asm!` rather than `#[used] #[link_section = ".drectve"] static`,
// because `#[used]` emits an `/INCLUDE:` reference to the static symbol inside
// a discarded `IMAGE_SCN_LNK_INFO` section and fails `rust-lld` (`lld-link`)
// builds with `undefined symbol: ...STAND_IN`.
#[cfg(all(windows, target_env = "msvc"))]
core::arch::global_asm!(
    ".pushsection .drectve,\"yn\"",
    ".ascii \" /ALTERNATENAME:__llvm_profile_write_file=larp_no_llvm_profile_write\"",
    ".ascii \" /ALTERNATENAME:__llvm_profile_reset_counters=larp_no_llvm_profile_reset\"",
    ".popsection",
);

#[cfg(all(windows, target_env = "msvc"))]
#[unsafe(no_mangle)]
extern "C" fn larp_no_llvm_profile_write() -> i32 {
    NOT_INSTRUMENTED
}

#[cfg(all(windows, target_env = "msvc"))]
#[unsafe(no_mangle)]
extern "C" fn larp_no_llvm_profile_reset() {}

/// Writes the profile counters collected so far. Returns `Some(0)` on success,
/// `Some(rc)` on runtime failure, or `None` in non-instrumented builds.
#[cfg(all(windows, target_env = "msvc"))]
pub fn write_profile() -> Option<i32> {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> i32;
    }
    // SAFETY: LLVM's profile runtime or `larp_no_llvm_profile_write`, both
    // `extern "C" fn() -> i32`.
    let rc = unsafe { __llvm_profile_write_file() };
    (rc != NOT_INSTRUMENTED).then_some(rc)
}

/// Resets LLVM profile counters in instrumented builds; returns `true` when
/// linked against LLVM's profile runtime and `false` otherwise.
#[cfg(all(windows, target_env = "msvc"))]
pub fn reset_counters() -> bool {
    if !is_instrumented() {
        return false;
    }
    unsafe extern "C" {
        fn __llvm_profile_reset_counters();
    }
    // SAFETY: verified above that this binary is linked with LLVM's profile runtime.
    unsafe { __llvm_profile_reset_counters() };
    true
}

/// True when this binary was linked with LLVM's profile runtime
/// (`-Cprofile-generate`).
#[cfg(all(windows, target_env = "msvc"))]
pub fn is_instrumented() -> bool {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> i32;
    }
    // Compare function pointer addresses rather than invoking a file write.
    (__llvm_profile_write_file as *const () as usize)
        != (larp_no_llvm_profile_write as *const () as usize)
}

#[cfg(not(all(windows, target_env = "msvc")))]
pub fn write_profile() -> Option<i32> {
    None
}

#[cfg(not(all(windows, target_env = "msvc")))]
pub fn reset_counters() -> bool {
    false
}

#[cfg(not(all(windows, target_env = "msvc")))]
pub fn is_instrumented() -> bool {
    false
}

#[cfg(test)]
mod tests {
    /// Linking successfully proves the `/ALTERNATENAME` stand-ins resolve cleanly
    /// in non-instrumented MSVC builds.
    #[test]
    fn non_instrumented_build_reports_no_profile() {
        assert!(!super::is_instrumented());
        assert_eq!(super::write_profile(), None);
        assert!(!super::reset_counters());
    }
}
