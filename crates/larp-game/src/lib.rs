//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod flags;
pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        live: Some(prompts::LiveSwapOffsets {
            define_shape_3_loader: prompts::PointerOffset(0x6d3_2c00),
            swf_shape_get_bounds_local: prompts::PointerOffset(0x663_6fb8),
            tree_shape_update_cache: prompts::PointerOffset(0x663_fb88),
            renderer_entry_changes: [
                prompts::PointerOffset(0x656_9198),
                prompts::PointerOffset(0x659_03b8),
                prompts::PointerOffset(0x663_1908),
            ],
            renderer_get_context_notify: [
                prompts::PointerOffset(0x656_8e88),
                prompts::PointerOffset(0x659_00a8),
                prompts::PointerOffset(0x663_1658),
            ],
            tree_node_get_read_only_data: prompts::CodeOffset(0x503_e0d0),
            entry_destroy: prompts::CodeOffset(0x18_0fb0),
            tree_cache_root_add_to_update: prompts::CodeOffset(0x503_d720),
            tree_cache_root_sort_updates: prompts::CodeOffset(0x503_d750),
            tree_cache_root_update_tree_data: prompts::CodeOffset(0x503_d800),
            vtable_tree_cache_container: 0x663_2810,
            vtable_tree_cache_root: 0x663_3e00,
            vtable_tree_cache_shape_layer: 0x663_2a00,
            vtable_tree_cache_shape: 0x663_2990,
        }),
    },
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}
