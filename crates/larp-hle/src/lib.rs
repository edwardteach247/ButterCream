// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

/// Asserts a struct's size and field offsets against the Xbox console ABI.
#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size, "size of {}", stringify!($t));
        $(
            assert_eq!(
                ::core::mem::offset_of!($t, $field),
                $offset,
                "{}.{}",
                stringify!($t),
                stringify!($field)
            );
        )*
    }};
}

#[allow(unused_macros)]
macro_rules! println {
    () => { ::larp_core::out::stdout(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stdout(format_args!($($arg)*)) };
}
#[allow(unused_macros)]
macro_rules! eprintln {
    () => { ::larp_core::out::stderr(format_args!("")) };
    ($($arg:tt)*) => { ::larp_core::out::stderr(format_args!($($arg)*)) };
}

pub mod achievements;
pub mod beer;
pub mod crashguard;
pub mod exitgame;
pub mod firstperson;
pub mod fov;
pub mod hookguard;
mod host;
pub mod hostheap;
pub mod joinwake;
mod joinpending;
pub mod mousehook;
pub mod modules;
pub mod population;
pub mod profile;
pub mod recguard;
mod registry;
pub mod rainrange;
pub mod rt_clarity;
pub mod runtime;
pub mod mapmouse;
pub mod mouselook;
pub mod native;
pub mod native_prefs;
pub mod steering;
pub mod screenfx;
pub mod scriptevents;
pub mod settings;
pub mod spin_floor;
pub mod spatial_fallback;
pub mod stallfeed;
pub mod tequila_retail;
pub mod timecycle;
pub mod ultrawide;
pub mod vehicle;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use larp_gpu::antilag;
pub use larp_gpu::bench_ipc;
pub use larp_gpu::framecap;
pub use larp_gpu::monitor;
pub use larp_gpu::onewriter;
pub use larp_gpu::overlay;
pub use larp_gpu::screenshot;
pub use larp_gpu::tdr;
pub use larp_gpu::bvh;
pub use larp_gpu::queue::ahead;
pub use larp_gpu::cardmem;
pub use larp_gpu::set_card_lost_marker;
pub use larp_gpu::cardzones;
pub use larp_gpu::cpus;
pub use larp_gpu::driver_store;
pub use larp_gpu::dlss;
pub use larp_gpu::dlssfg;
pub use larp_gpu::framewarp;
pub use larp_gpu::gpu_details;
pub use larp_gpu::rr;
pub use larp_gpu::rrraw;
pub use larp_gpu::ffx;
pub use larp_gpu::fsr;
pub use larp_gpu::xess;
pub use larp_gpu::sharpen;
pub use larp_gpu::shortcuts;
pub use larp_gpu::console;
pub use larp_gpu::copyback;
pub use larp_gpu::descriptor::translate_as_host;
pub use larp_gpu::reflex;
pub use larp_gpu::reflex::fail_if_device_removed;
pub use larp_gpu::fence::{opt_fence_wait, wait_on_address};
pub use modules::xmem::alias_pool_pages;
pub use modules::waits::install_loadwait;
pub use larp_gpu::title_wc_heap;
pub use larp_gpu::wcdemand;
pub use larp_gpu::descriptor::view_slot_freed;
pub use larp_gpu::descriptor::view_slot_freeing;
pub use larp_gpu::host_has_async_compute_queue;
pub use larp_gpu::heapfeed;
pub use larp_gpu::set_defer_heap_pass;
pub use larp_gpu::mips;
pub use larp_gpu::slotfree;
#[cfg(feature = "diagnostics")]
pub use larp_gpu::tableslots;
pub use larp_gpu::rootsize;
pub use larp_gpu::list::{DirectListHooks, direct_list_hooks};
pub use larp_gpu::{register_display_mode_sync_hook, register_drag_cancel_hook, register_menu_input_hook};
pub use larp_gpu::mip_bias::world_mip_bias;
pub use larp_gpu::pager;
pub use larp_gpu::pieces;
pub use larp_gpu::ramcut;
pub use larp_gpu::streamed;
pub use larp_gpu::tablefill;
pub use larp_gpu::texevents;
pub use larp_gpu::{ask_heat_haze, heat_haze_stripped};
pub use larp_gpu::legacy;
pub use larp_gpu::bug_bundle;
pub use larp_gpu::hdr;
pub use larp_gpu::planes;
pub use larp_gpu::pipeline::{
    WarmDriverBlobsMode, parse_warm_driver_blobs_mode, precompile, set_nv_shader_heap_mb,
    warm_driver_blobs_mark, warm_driver_blobs_mode,
};
pub use larp_gpu::postfx;
pub use larp_gpu::texture_override;
pub use larp_gpu::set_present_size;
pub use larp_gpu::wcheap;
pub use larp_gpu::{
    NvHeapTarget, note_nv_shader_heap, pipeline_lock_digest, pipeline_sources_digest,
    primary_adapter_is_amd, shader_cache_format_version,
};

/// Runs `f` while holding the game-save writer lock so bug bundles read a consistent snapshot.
pub fn with_save_guard(f: &mut dyn FnMut()) {
    modules::xgamesave::with_save_guard(f);
}

use larp_loader::{ImportResolver, Provenance, Resolution};
use larp_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address: spin_floor::enter_override(dll, symbol).unwrap_or(address),
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}
