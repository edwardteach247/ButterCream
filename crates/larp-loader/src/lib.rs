//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it);
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`larp-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

#[cfg(not(test))]
#[allow(unused_macros)]
macro_rules! println {
    () => { ::larp_core::out::stdout(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stdout(format_args!($($arg)*)) };
}
#[cfg(not(test))]
#[allow(unused_macros)]
macro_rules! eprintln {
    () => { ::larp_core::out::stderr(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stderr(format_args!($($arg)*)) };
}
#[cfg(not(test))]
#[allow(unused_macros)]
macro_rules! eprint {
    ($($arg:tt)*) => { ::larp_core::out::stderr_text(format_args!($($arg)*)) };
}

mod console_insn;
mod crash;
pub use crash::{describe_active_pso_with, describe_arena_with, stream_stop_passed};
mod crash_dump;
pub mod detail;
mod detour;
pub mod entry_type;
mod fixup_miss;
pub mod frame_batch_take;
pub mod fwpool;
mod hooks;
mod parachute_guard;
mod script_guard;
mod script_report;
pub mod prepare;
pub mod ps5_rumble;
mod relay;
pub mod rt_bvh_heap;
pub mod vehicle_notch;
pub mod vtable_guard;
mod after;
pub mod callhook;
mod relocate;
mod replay;
pub mod resolve;
mod stacks;
mod threads;
mod thunks;
#[cfg(test)]
mod title_image;
mod tls;
#[cfg(feature = "diagnostics")]
mod tls_watch;
mod windows;
pub mod zeroloops;

pub use crash::{
    locate, log_crash, log_crashes_to, note_title_output, report_crashes, report_unhandled,
    set_bench_mode,
};
pub use fixup_miss::report_fixup_misses;
pub use parachute_guard::enable_parachute_guard;
pub use script_guard::{enable_script_guard, script_guard_notice};
pub use script_report::report_script_faults;
pub use after::{after_routine_panics, after_unpaired, call_after};
#[cfg(windows)]
pub use console_insn::patches_start;
pub use detour::{
    AtomicRelayHook, DetourError, RelayPatchPlan, RelayStats, RelayZone, call_site, call_stub,
    detour, log_relay_stats, near_data, patch, plan_relay_patch, plan_relay_patch_bytes,
    record_verify_mismatch, relay_stats, replace, whole_instructions,
};
pub use larp_titledb::{self, HookMode};
pub use prepare::{PrepareError, PreparedImage, prepare, prepare_owned};
pub use relocate::{MoveError, Moved, function_ends, move_data};
pub use replay::{MAX_ADDED, detour_found, replay_bytes, replay_dirty, replay_for, replay_install, replayed};
pub use hooks::{watchdog_heartbeat, watchdog_quit_flag};
pub use resolve::{ImportResolver, Provenance, Resolution};
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
pub use threads::{
    disable_thread_calls, for_each_process_thread_id, process_thread_ids, thread_enum_counts,
};
pub use thunks::UnimplementedPolicy;
pub use tls::{
    current_title_tls_block, direct_tls_block_offset,
    init_current_thread as init_title_tls_current_thread, title_tls_index,
};
#[cfg(feature = "diagnostics")]
pub use tls_watch::{TlsWatchCounts, tls_watch_counts};
pub use windows::{
    BindReport, LoadedImage, MissingImport, SlotError, WithTitleDlls, alloc_from_stub_slab,
    is_large_page_image, load, load_title_dll, load_title_dlls, mapped_image_size,
    protect_for_patch, restore_after_patch, restore_size_of_image_at_base,
};

use std::sync::atomic::{AtomicBool, Ordering};

/// Set to `true` by `apps/larp` only when `viper_asi.dll` actually loads at startup.
/// When `false` (default, `VIPER_OFF=1`, or `LARP_NO_MODS=1`), zero compatibility skips run.
static VIPER_COMPAT: AtomicBool = AtomicBool::new(false);

/// Marks whether `viper_asi.dll` was loaded during startup.
pub fn set_viper_compat(active: bool) {
    VIPER_COMPAT.store(active, Ordering::Release);
}

/// Returns whether `viper_asi.dll` was actually loaded during startup
/// (ignoring any `LARP_VIPER_COMPAT=0` override).
pub fn viper_loaded() -> bool {
    VIPER_COMPAT.load(Ordering::Acquire)
}

/// Returns whether surgical VIper Framework compatibility is active:
/// - Explicit `LARP_VIPER_COMPAT=0|off|false|no` always disables it (e.g. for future
///   upstream VIper releases that natively accept ButterCream's inline TLS & large pages).
/// - Explicit `LARP_VIPER_COMPAT=1|on|true|yes` forces it on (for A/B measurement).
/// - Otherwise returns `true` iff `viper_asi.dll` was actually loaded (`0%` default cost).
pub fn viper_compat_active() -> bool {
    if let Ok(raw) = std::env::var("LARP_VIPER_COMPAT") {
        let s = raw.trim();
        if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("no") {
            return false;
        }
        if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") {
            return true;
        }
    }
    VIPER_COMPAT.load(Ordering::Acquire)
}

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
