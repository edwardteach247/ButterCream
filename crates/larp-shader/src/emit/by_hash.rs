//! Rules for single programs, keyed by hash: what the general forms cannot give a program, and
//! what in its console code justifies the exception. The title is never updated, so a program's
//! code never changes and a rule here is for good. A rule belongs here when only that program
//! needs it; what many programs need is a rule of the translation itself.
//!
//! Three kinds of rule, each with the key available where it is consulted:
//!
//! - Replaced code ([`CODE`]): a stretch of the program's GFX10 code is swapped for other
//!   GFX10 code before the program is decoded (a program may have several such stretches),
//!   on a host of 32-lane waves or on every host as the rule says ([`replace_code`],
//!   consulted from [`crate::native::NativeProgram::patched_code`], which every translation
//!   path builds its IR from). What follows – IR, structurisation, lowering – then treats the
//!   program like any other. The key is the length and FNV-1a of the code, the only bytes
//!   that path holds.
//! - Lowering rules ([`Rules`], [`TABLE`]): what the lowering does differently for the
//!   program ([`rules`], entered in `emit` for every form tried). The key is the first 8
//!   bytes of the BLAKE3 hash of the container's `DXIL` part (the console code and its stage
//!   data): the 16 hex digits whose first 8 the `translate` tool prints as `~code` beside a
//!   container's `#hash`.
//!
//! - Rules by the program's own hash ([`Rule`], [`WHOLE`], [`IDLE_LDS_READS`], and the
//!   lowering lists [`ALIKE`], [`HALF_WAVE_LDS`], [`BATCHED_LANE_READS`], [`COUNTED_VIEWS`],
//!   [`CHOSEN_SAMPLERS`], [`OWN_BARRIERS`], [`ORDERED_VIEWS`], [`EXCHANGED_ADDS`],
//!   [`STRIPPED_GONE`]): a
//!   form chosen for the program in `emit`, or a lowering detail ([`rule`], [`idle_lds_reads`],
//!   [`lowering`], [`stripped_gone`]: the lists' analyses are general, the lists say for which
//!   programs they are on). The key is the hash a program is known by ([`hash`]): the first 16 hex digits of the BLAKE3 of
//!   its container, which the saved shaders, the logs and the crash reports name it with.
//!
//! Containers that differ only around the code share either of the first two keys, so such a
//! rule holds for each of them; a rule of the third kind is for the one container.

#[path = "by_hash/rr_raw.rs"]
pub(super) mod raw_sites;
pub use raw_sites::{RR_RAW, RrRaw, rr_raw};
pub(super) use raw_sites::with_rr_raw;

use crate::dxbc::{Container, FourCC};
use crate::ir::Reg;

pub(crate) mod tune_table;
pub(crate) mod w3_foliage_hist;
#[path = "by_hash/big5.rs"]
pub(crate) mod big5; // FN2-4E-BIG5
#[path = "by_hash/contact_shadows.rs"]
pub(crate) mod contact_shadows;
#[path = "by_hash/hair_rdna.rs"]
pub(crate) mod hair_rdna;
#[path = "by_hash/haze_blur.rs"]
pub(crate) mod haze_blur;
#[path = "by_hash/lens.rs"]
pub(crate) mod lens;
#[path = "by_hash/probe_temporal_32f.rs"]
pub(crate) mod probe_temporal_32f;
#[path = "by_hash/reflected_leaves.rs"]
pub(crate) mod reflected_leaves;
#[path = "by_hash/rim_reflections.rs"]
pub(crate) mod rim_reflections;
#[path = "by_hash/shadow_mip_fuse.rs"]
pub(crate) mod shadow_mip_fuse;
#[path = "by_hash/shadow_smoothing.rs"]
pub(crate) mod shadow_smoothing;
#[path = "by_hash/sun_cull.rs"]
pub(crate) mod sun_cull;
#[path = "by_hash/young_light.rs"]
pub(crate) mod young_light;
#[path = "by_hash/pengvin_rdna2.rs"]
pub(crate) mod pengvin_rdna2; // W22D-5 non-Hufflez RDNA2 bytecode patches
#[path = "by_hash/pyramid_4x3.rs"]
pub(crate) mod pyramid_4x3; // W23D-7(a) ultrawide 4x3 depth pyramid
#[path = "by_hash/w3_light_atlas_ptfx.rs"]
pub(crate) mod w3_light_atlas_ptfx; // NS3-5.1 Wave 3 Big-2 light-atlas ptfx
#[path = "by_hash/w3_raster_class_bars.rs"]
pub(crate) mod w3_raster_class_bars; // NS3-5.1 Wave 3 408/422-bar raster classifier cure
#[path = "by_hash/w3_shadow_cascades_191e.rs"]
pub(crate) mod w3_shadow_cascades_191e; // NS3-5.1 Wave 3 Big-4 #4 shadow cascades
#[path = "by_hash/w3_rt_shadow_tiles_2620.rs"]
pub(crate) mod w3_rt_shadow_tiles_2620; // NS3-5.1 Wave 3 (2620618869072a85)

/// A stretch of one program's code replaced by other code.
pub(crate) struct Code {
    /// The key: the length in bytes and the FNV-1a (64-bit) of the program's GFX10 code as
    /// stored, which is what is replaced. (Containers that differ only around the code share a
    /// rule.)
    pub len: usize,
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, then `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// Whether the rule holds on every host, or only on one of 32-lane waves (code that has
    /// no form there; a host with the console's waves runs the title's code as it is).
    pub every_host: bool,
}

/// The table.
pub(crate) const CODE: &[Code] = include!("by_hash/code.rs");

/// AMD-only code rules (`04-jaxe` `a11cc8d`): distant foliage `64ea0f3428db6a24`
/// + 333 PS `s_wqm_b64 -> s_mov_b64` waterfall fixes, gated strictly to `host_amd()`
/// so NVIDIA/Intel retain full foliage volume occlusion and alpha-edge derivatives.
const CODE_AMD: &[Code] = include!("by_hash/code_amd.rs");

/// Linear shadow-atlas writers (`37-legend 29b7cee`, W9D-11): strips `v_sqrt_f32` and
/// shifts `round(63 * v) << 2` in `eb9a057a81d18c42` and `e6ac855a4cddb16d` so the two
/// translated writers match BC's seven linear shadow-atlas replacement shaders.
const SHADOW_ATLAS_LINEAR: &[Code] = include!("by_hash/shadow_atlas_linear.rs");

/// `LARP_GLASS_RAYS` (`Mangrove origin/vir ced2818`, W9D-12): a program changed by
/// byte-exact GFX10 word patches (`all` or `spread`).
pub(crate) struct Rays {
    pub hash: &'static str,
    pub len: usize,
    pub fnv: u64,
    pub forms: [&'static [Change]; 2],
}

/// Words of a program's code swapped for as many others when `was` matches verbatim.
pub(crate) struct Change {
    pub at: usize,
    pub was: &'static [u32],
    pub now: &'static [u32],
}

const S_CODE_END: u32 = 0xBF9F_0000;
const MOST_RAYS: u32 = 1_500_000;

const fn s_branch(at: usize, to: usize) -> u32 {
    0xBF82_0000 | ((to as i64 - at as i64 - 4) / 4) as u16 as u32
}

pub(crate) const RAYS: [Rays; 2] = include!("by_hash/glass_rays.rs");
const RAYS_MODES: [&str; 2] = ["all", "spread"];

pub(crate) fn parse_rays(value: &str) -> Option<usize> {
    RAYS_MODES.iter().position(|m| value.trim().eq_ignore_ascii_case(m))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RAYS: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
}

fn rays_mode() -> Option<usize> {
    #[cfg(test)]
    if let Some(mode) = TEST_RAYS.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_GLASS_RAYS") {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "0" | "off" | "false" | "no" | "") {
                None
            } else {
                parse_rays(&s)
            }
        }
        // Default `spread`: eliminates 4/8/12-frame contiguous glass reflection dropouts at 0 extra rays.
        Err(_) => Some(1),
    })
}

/// The mode of `LARP_GLASS_RAYS` in force (`Some("spread")` / `Some("all")` / `None`).
pub fn glass_rays() -> Option<&'static str> {
    rays_mode().map(|m| RAYS_MODES[m])
}

static RAYS_REFUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether `LARP_GLASS_RAYS` refused to patch `hash` because its words differed.
pub fn glass_rays_refused(hash: &str) -> bool {
    let refused = RAYS_REFUSED.load(std::sync::atomic::Ordering::Relaxed);
    RAYS.iter().position(|r| r.hash == hash).is_some_and(|i| refused >> i & 1 == 1)
}

pub(crate) fn holds(code: &[u8], changes: &[Change]) -> bool {
    changes.iter().all(|c| {
        let was = c.was.iter().flat_map(|w| w.to_le_bytes());
        code.get(c.at..c.at + 4 * c.was.len()).is_some_and(|b| b.iter().copied().eq(was))
            && c.was.len() == c.now.len()
    })
}

/// What opt-in `LARP_REFLECTION_QUALITY` changes in a reflection program (`lower/reflections.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reflections {
    Cull,
    Masks { tests: [usize; 8] },
    OpaqueRays { table: usize, frame: (usize, u8), numbers: bool },
    WaterRays { numbers: [usize; 2] },
    Resolve(Resolve),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Resolve {
    pub samples: u32,
    pub outputs: [u32; 2],
    pub rays: u32,
    pub shift: Option<u32>,
    pub fills: bool,
}

pub(crate) struct Reflected {
    pub hash: &'static str,
    pub part: Reflections,
    pub words: &'static [(usize, &'static [u32])],
}

pub(crate) const REFLECTED: [Reflected; 9] = include!("by_hash/reflections.rs");

pub(crate) fn parse_reflection_quality(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Some(false),
        "1" | "on" | "menu" => Some(true),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_REFLECTIONS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether opt-in `LARP_REFLECTION_QUALITY` is enabled (default OFF).
pub fn reflection_quality() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REFLECTIONS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_REFLECTION_QUALITY")
            .ok()
            .and_then(|v| parse_reflection_quality(&v))
            == Some(true)
    })
}

static REFLECTED_REFUSED: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

pub fn reflection_quality_refused(hash: &str) -> bool {
    let refused = REFLECTED_REFUSED.load(std::sync::atomic::Ordering::Relaxed);
    REFLECTED.iter().position(|r| r.hash == hash).is_some_and(|i| refused >> i & 1 == 1)
}

pub(super) fn refuse_reflections(h: u64) {
    if let Some(i) = reflected(h) {
        REFLECTED_REFUSED.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn reflection_program(hash: &str) -> bool {
    REFLECTED.iter().any(|r| r.hash == hash)
}

fn reflected(h: u64) -> Option<usize> {
    REFLECTED.iter().position(|r| u64::from_str_radix(r.hash, 16) == Ok(h))
}

pub(crate) fn reflected_holds(code: &[u8], r: &Reflected) -> bool {
    r.words.iter().all(|&(at, words)| {
        let was = words.iter().flat_map(|w| w.to_le_bytes());
        code.get(at..at + 4 * words.len()).is_some_and(|b| b.iter().copied().eq(was))
    })
}

/// Reflection temporal-resolve cache (`W23D-5(d)`, `02-larpcity` `00ef22507` #1451):
/// all 5 variants widened uniformly to 16x16 entries / `4,608 B` LDS (positions at byte 3332).
const REFLECTION_CACHE_BYTES: u32 = 4608;
const REFLECTION_CACHE: &[Code] = include!("by_hash/reflection_cache.rs");

/// LDS a program takes that its console header does not give it: what a [`CODE`] /
/// [`REFLECTION_CACHE`] entry of the same program needs beyond the console's allocation.
const LDS_BYTES: &[(usize, u64, u32)] = &[
    // CS_TemporalResolve2_Opaque_FrameStatistics (71883e40620a567a)
    (8512, 0x425f_4f8e_ab8c_7578, REFLECTION_CACHE_BYTES),
    // TemporalResolve1_Alpha (34992f2b65a789a5)
    (9728, 0x4a91_3b36_d8c4_f41d, REFLECTION_CACHE_BYTES),
    // Opaque resolve build with second neighbour loop
    (8512, 0x7e3c_ed6b_269c_dc97, REFLECTION_CACHE_BYTES),
    // Build with colours at byte 256
    (7168, 0x1b47_fc62_14f0_1eab, REFLECTION_CACHE_BYTES),
    // Smallest build, two halves of neighbours with colours at byte 256
    (6272, 0x9182_a516_b505_e2ab, REFLECTION_CACHE_BYTES),
];

/// All 5 temporal-resolve reflection shaders covered by [`REFLECTION_CACHE`] (16x16 / `4,608 B`).
fn is_ultra_gi_temporal_resolve(len: usize, fnv: u64) -> bool {
    matches!(
        (len, fnv),
        (8512, 0x425f_4f8e_ab8c_7578)
            | (9728, 0x4a91_3b36_d8c4_f41d)
            | (8512, 0x7e3c_ed6b_269c_dc97)
            | (7168, 0x1b47_fc62_14f0_1eab)
            | (6272, 0x9182_a516_b505_e2ab)
    )
}

/// Extra LDS bytes [`LDS_BYTES`] gives the program whose stored GFX10 code is `code`.
pub(crate) fn lds_bytes(code: &[u8]) -> Option<u32> {
    if let Some(bytes) = w3_shadow_cascades_191e::lds_bytes(code) {
        return Some(bytes);
    }
    let (len, fnv) = (code.len(), code_key(code));
    if GI_ULTRA_LIGHT_PROBES
        .iter()
        .any(|r| r.len == len && r.fnv == fnv)
    {
        return Some(GI_ULTRA_LIGHT_PROBE_BYTES);
    }
    if let Some(bytes) = w3_rt_shadow_tiles_2620::lds_bytes(len, fnv) {
        return Some(bytes);
    }
    LDS_BYTES
        .iter()
        .find(|e| e.0 == len && e.1 == fnv)
        .map(|e| e.2)
        .or_else(|| w3_foliage_hist::lds_bytes(len, fnv))
}

/// `W23D-4(a)` (`02-larpcity` `3a4abe1f1` #1439): 17 upstream `(len, fnv)` ray-record compute
/// programs that multiply `3.0 * float(index)` (rounding odd indices past `5,592,406` — hitting
/// 4K `3840x2160 = 8,294,400` px!).
const WHOLE_RECORDS: &[(usize, u64)] = include!("by_hash/whole_records.rs");

/// The 12 native ButterCream `emit/sites/table/<hash>.rs` ray-record compute shaders, completing
/// all 29 pure-IR ray-record CS covered by [`whole_records_for`].
pub(super) const WHOLE_RECORDS_NATIVE_HASHES: &[u64] = &[
    0x0873_f80d_d84a_3c5c,
    0x08e5_0a38_1bf0_a55d,
    0x0fa0_a1fc_b90a_8d21,
    0x381e_f164_94cc_782d,
    0x41d9_4341_5588_0e8a,
    0x47c4_6db3_87f3_0d7e,
    0x51ad_a146_938b_49a2,
    0x645f_9200_02a6_a43f,
    0x6d7f_e774_5ab9_c6d8,
    0x8e5d_070d_8d47_93ea,
    0xbe1e_7049_f0bd_75d0,
    0xc446_97c4_f620_d86e,
];

/// Whether the program of `code` (its GFX10 code as stored) is one of the 17 upstream
/// [`WHOLE_RECORDS`] programs.
pub(super) fn whole_records(code: &[u8]) -> bool {
    #[cfg(test)]
    if TEST_WHOLE_RECORDS.get() {
        return true;
    }
    WHOLE_RECORDS.iter().any(|&(len, _)| len == code.len())
        && WHOLE_RECORDS.contains(&(code.len(), code_key(code)))
}

/// Whether container hash `h` or raw GFX10 `code` is one of all 29 pure-IR ray-record compute
/// shaders (17 upstream `(len, fnv)` keys + 12 native BC `emit/sites/table` hashes).
pub(super) fn whole_records_for(h: u64, code: &[u8]) -> bool {
    WHOLE_RECORDS_NATIVE_HASHES.contains(&h) || whole_records(code)
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_WHOLE_RECORDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static TEST_LOW_LIGHT_HISTORY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `W23D-4(b)` (`02-larpcity` `47007aa43` #1443): keeps bounced-light temporal history weight
/// when surface-comparison tolerance `s42 <= 0` (Low GI setting).
const LOW_LIGHT_HISTORY: &[Code] = include!("by_hash/low_light_history.rs");

fn low_light_history_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOW_LIGHT_HISTORY.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_LOW_LIGHT_HISTORY"))
}

/// `W22D-2` (`42-yotikz` `1f1711e`): NVIDIA-only multi-lane mesh interleaving table.
pub(super) const LANES: &[(u64, u8)] = include!("by_hash/lanes.rs");

/// `W22D-2` (`42-yotikz` `1f1711e`): NVIDIA-only winning mesh+pixel `PAIRED_HALVES` pairs
/// (19 winners kept from 60 measured pairs).
pub(super) const PAIRED: &[(u64, u64)] = include!("by_hash/paired.rs");

/// Whether pipeline `(mesh, pixel)` uses paired-halves variants on NVIDIA hosts.
pub fn travels_in_pairs(mesh: u64, pixel: u64) -> bool {
    super::lower::host_nvidia() && PAIRED.contains(&(mesh, pixel))
}

/// Lanes per thread for mesh program `h` on NVIDIA hosts (`1` off-NVIDIA or unlisted;
/// `LARP_MESH_LANES=0|2|4` overrides for measurement).
pub(super) fn lanes_in_one(h: u64) -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| match std::env::var("LARP_MESH_LANES").as_deref() {
        Ok("0") => Some(1),
        Ok("2") => Some(2),
        Ok("4") => Some(4),
        _ => None,
    });
    if let Some(n) = asked {
        return n;
    }
    if !super::lower::host_nvidia() {
        return 1;
    }
    LANES.iter().find(|e| e.0 == h).map_or(1, |e| usize::from(e.1))
}

/// `W22D-6` (`51-larp-battlemage` `47c5615`): Intel Alchemist Xe-HPG only — `Rule::WaveWide`
/// stalls `TV_Tiled_LocalLights` (`6f225b64`) and hangs IGC on both irradiance cache shade
/// passes (`a53a7977`, `be14e72d`). Strictly rejected `8ab6946` raw `5e3dd99e.compute.hlsl`.
const INTEL_XE_HPG_WAVE_WIDE_BYPASS: [u64; 3] = [
    0x6f22_5b64_1c5b_0708,
    0xa53a_7977_fe76_2268,
    0xbe14_e72d_8636_2031,
];

pub(super) fn intel_xe_hpg_wave_wide_bypass(h: u64) -> bool {
    INTEL_XE_HPG_WAVE_WIDE_BYPASS.contains(&h)
}

/// The replacement of CS_DefragHeap_ComputeRelocations' scan (0xcc..0x5dc), for the two builds
/// of the program in [`CODE`]: see the comment of the first.
const DEFRAG_SCAN: &[u32] = include!("by_hash/defrag_scan.rs");

/// Fog-tile bounds fix (`larpcity/larp` #2998 / Whiskey; baked unconditionally in NS3-4.4,
/// tombstone for `LARP_FOG_TILE_BOUNDS`).
const FOG_TILE_BOUNDS: &[Code] = include!("by_hash/fog_tile_bounds.rs");
const FOG_TILE_GUARD: &[u32] = include!("by_hash/fog_tile_guard.rs");

/// Sun-shadow tile pack fix (Whiskey + `S-20` `03-gimzzy 1da7d9c7` / `clemthohere` in NEAT,
/// GPL-3.0-or-later; baked unconditionally, tombstone for `LARP_SUN_TILE_PACK`): narrows the
/// upper 4-bit sun-shadow tile field before packing into `R8_UINT` for both
/// `CS_DepthProcessingHBO` (`2f03a2df10503cef`) and non-HBO `CS_DepthProcessing`
/// (`6298cb5bfeb38e94`, eliminating 16x16 dark squares on sunlit ground).
const SUN_TILE_PACK: &[Code] = &[
    Code {
        len: 7424,
        fnv: 0x7c6d_ae8c_1b0c_607b,
        every_host: true,
        from: 0x1330,
        to: 0x1334,
        words: &[0x8709_8F14], // s_and_b32 s9, s20, 15
    },
    Code {
        len: 7424,
        fnv: 0x7c6d_ae8c_1b0c_607b,
        every_host: true,
        from: 0x1354,
        to: 0x1358,
        words: &[0x98AE_0809], // s_lshl4_add_u32 s46, s9, s8
    },
    // Non-HBO `CS_DepthProcessing` (`6298cb5bfeb38e94`, `S-20`, `clemthohere` / NEAT).
    Code {
        len: 5376,
        fnv: 0xef59_5edc_73bc_edba,
        every_host: true,
        from: 0xc6c,
        to: 0xc70,
        words: &[0x870B_8F10], // s_and_b32 s11, s16, 15 (was s_lshl_b32 s11, s16, 4)
    },
    Code {
        len: 5376,
        fnv: 0xef59_5edc_73bc_edba,
        every_host: true,
        from: 0xca4,
        to: 0xca8,
        words: &[0x98AC_0A0B], // s_lshl4_add_u32 s44, s11, s10 (was s_or_b32 s44, s10, s11)
    },
];

/// AMD-only per-hash pass masks (`05-larp-dilih` / AMD `#324`): on AMD,
/// `0xc1eee35dbc50a9ef` (`CS_UpdateSkinnedAttachMeshTreeParticles`) drops
/// `REUSE | LOADS | FIXED` (mask `43 = DEAD | FOLD | FACTS | FIRST`) to avoid
/// `amdxc64` crash on mismatched uniform/non-uniform index CSE.
const OPT_PASSES_AMD: &[(u64, u32)] = &[
    (0xc1ee_e35d_bc50_a9ef, 43),
];

/// Per-shader optimization profile (`Whiskey`, `LARP_SHADER_PROFILES`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum OptProfile {
    #[default]
    Auto = 0,
    Standard = 1,
    Balanced = 2,
    Aggressive = 3,
    NoFixed = 4,
    NoHoist = 5,
    RematOnly = 6,
    BalancedRemat = 7,
    BalancedSinkRemat = 8,
    AggressiveRemat = 9,
    AggressiveSinkRemat = 10,
    NoHoistRemat = 11,
    NoFixedRemat = 12,
    WideLoads = 13,
    BalancedWide = 14,
    BalancedRematWide = 15,
    BalancedSinkRematWide = 16,
    NoHoistWide = 17,
    AggressiveSinkRematWide = 18,
    LoopOnlyDesc = 19,
    LoopOnlyDescWide = 20,
}

impl OptProfile {
    #[inline]
    fn tag(self) -> u64 {
        self as u64
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "standard" | "std" | "baseline" => Some(Self::Standard),
            "balanced" | "bal" | "exp9b" => Some(Self::Balanced),
            "aggressive" | "agg" | "exp9" => Some(Self::Aggressive),
            "nofixed" | "no_fixed" => Some(Self::NoFixed),
            "nohoist" | "no_hoist" => Some(Self::NoHoist),
            "rematonly" | "remat_only" | "remat" => Some(Self::RematOnly),
            "balancedremat" | "balanced_remat" | "balremat" => Some(Self::BalancedRemat),
            "balancedsinkremat" | "balanced_sink_remat" | "balsink" | "exp10" => {
                Some(Self::BalancedSinkRemat)
            }
            "aggressiveremat" | "aggressive_remat" | "aggremat" => Some(Self::AggressiveRemat),
            "aggressivesinkremat" | "aggressive_sink_remat" | "aggsink" => {
                Some(Self::AggressiveSinkRemat)
            }
            "nohoistremat" | "nohoist_remat" | "no_hoist_remat" => Some(Self::NoHoistRemat),
            "nofixedremat" | "nofixed_remat" | "no_fixed_remat" => Some(Self::NoFixedRemat),
            "wideloads" | "wide_loads" | "load4" => Some(Self::WideLoads),
            "balancedwide" | "balanced_wide" => Some(Self::BalancedWide),
            "balancedrematwide" | "balanced_remat_wide" => Some(Self::BalancedRematWide),
            "balancedsinkrematwide" | "balanced_sink_remat_wide" => {
                Some(Self::BalancedSinkRematWide)
            }
            "nohoistwide" | "no_hoist_wide" => Some(Self::NoHoistWide),
            "aggressivesinkrematwide" | "aggressive_sink_remat_wide" => {
                Some(Self::AggressiveSinkRematWide)
            }
            "looponlydesc" | "loop_only_desc" => Some(Self::LoopOnlyDesc),
            "looponlydescwide" | "loop_only_desc_wide" => Some(Self::LoopOnlyDescWide),
            _ => None,
        }
    }
}

const PROFILE_GROUPS: &[(OptProfile, &[u64])] = include!("by_hash/profiles.rs");

struct EnvProfiles {
    map: std::collections::HashMap<u64, OptProfile>,
    wildcard: Option<OptProfile>,
}

fn parse_profile_spec(spec: &str) -> EnvProfiles {
    let mut map = std::collections::HashMap::new();
    let mut wildcard = None;
    for raw_line in spec.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        for token in line.split([',', ';']) {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let Some((lhs, rhs)) = token.split_once('=') else {
                continue;
            };
            let Some(prof) = OptProfile::parse(rhs) else {
                continue;
            };
            let key = lhs.trim();
            if key == "*" {
                wildcard = Some(prof);
            } else {
                let hex = key
                    .strip_prefix("0x")
                    .or_else(|| key.strip_prefix("0X"))
                    .unwrap_or(key);
                if let Ok(h) = u64::from_str_radix(hex, 16) {
                    map.insert(h, prof);
                }
            }
        }
    }
    EnvProfiles { map, wildcard }
}

fn env_profiles() -> &'static EnvProfiles {
    static ENV: std::sync::OnceLock<EnvProfiles> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        let Some(val) = std::env::var("LARP_SHADER_PROFILES").ok() else {
            return EnvProfiles {
                map: std::collections::HashMap::new(),
                wildcard: None,
            };
        };
        let trimmed = val.trim();
        let text = if let Some(path) = trimmed.strip_prefix('@') {
            std::fs::read_to_string(path).unwrap_or_default()
        } else {
            trimmed.to_owned()
        };
        parse_profile_spec(&text)
    })
}

/// Sorted list of Pascal (`GTX 10xx`, `host_nvidia() && legacy::mask() != 0`) `AlphaPrepass`
/// pixel shaders that trigger an access violation in `nvgpucomp64.dll` (`0x8007000E`, driver
/// `560.94`) when compiled with `OptProfile::Auto`'s loop/remat/wide-load tiers, and compile
/// cleanly (`0` drops across boot, `visual.txt`, and `moving-shadows.txt`) under
/// `OptProfile::Standard`. Strictly gated so RTX/AMD/Intel DXIL and cache keys are untouched.
const PASCAL_STANDARD_PROFILES: [u64; 5] = [
    0x6297_43ca_4122_96d4,
    0xa150_9a88_82a8_9054,
    0xace4_9ab0_2fd5_9ea2,
    0xe52a_e174_2beb_610f,
    0xf04b_f071_260c_6dc8,
];

/// Sorted list of Pascal (`host_nvidia() && legacy::mask() != 0`) pixel shaders that trigger
/// an access violation in `nvgpucomp64.dll` (`0x8007000E`, driver `560.94`) under whole-quad
/// `live_quads` lowering and compile cleanly with `structure::without_live_quads`.
const PASCAL_NO_LIVE_QUADS: [u64; 1] = [
    0x82b7_719a_9232_280b,
];

/// Distinct `rules_for` digest tag for [`pascal_no_live_quads_of`].
const PASCAL_NO_LIVE_QUADS_TAG: u64 = 54;

#[inline]
fn is_nvidia_legacy_host() -> bool {
    super::lower::host_nvidia() && super::legacy::mask() != 0
}

/// Whether `h` requires `structure::without_live_quads` on NVIDIA Pascal/legacy GPUs.
pub(super) fn pascal_no_live_quads_of(h: u64) -> bool {
    is_nvidia_legacy_host() && PASCAL_NO_LIVE_QUADS.binary_search(&h).is_ok()
}

pub(crate) fn opt_profile_of(h: u64) -> OptProfile {
    if h == 0 {
        return OptProfile::Auto;
    }
    let env = env_profiles();
    if let Some(&prof) = env.map.get(&h) {
        return prof;
    }
    if let Some(prof) = env.wildcard {
        return prof;
    }
    if is_nvidia_legacy_host() && PASCAL_STANDARD_PROFILES.binary_search(&h).is_ok() {
        return OptProfile::Standard;
    }
    PROFILE_GROUPS
        .iter()
        .find_map(|&(prof, hashes)| hashes.contains(&h).then_some(prof))
        .unwrap_or(OptProfile::Auto)
}

pub(crate) fn current_opt_profile() -> OptProfile {
    opt_profile_of(current_hash())
}

pub(super) fn opt_passes_of(h: u64) -> Option<u32> {
    if !super::host_amd() {
        return None;
    }
    OPT_PASSES_AMD.iter().find(|e| e.0 == h).map(|e| e.1)
}

const S_NOP: u32 = 0xBF80_0000;

/// `LARP_NO_VIGNETTE=1`: opt-in entries leaving out the title's vignette.
static NO_VIGNETTE: &[Code] = include!("by_hash/no_vignette.rs");

/// `LARP_GONE_ALL=1` (`Mangrove c9bf210`, `W8D-5`): opt-in per-program keyed switch
/// applying `ir::with_gone(true)` to Wave64-on-Wave32 compute shaders (fixes hangs like
/// `9662515112a3f961` without invalidating non-CS/Wave32 shader cache entries).
pub(super) fn gone_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_GONE_ALL").ok().as_deref().map(str::trim),
            Some("1" | "on" | "ON" | "true" | "TRUE")
        )
    })
}

/// `LARP_NO_VIGNETTE` mode (V9): `0` = off, `1` = full vignette strip,
/// `2` (`"tint"`) = edge darkening only (preserves focus-mode radial color).
pub fn no_vignette_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_NO_VIGNETTE").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some(v) if v.eq_ignore_ascii_case("tint") => 2,
        _ => 0,
    })
}

/// Whether `LARP_NO_VIGNETTE=1` or `LARP_NO_VIGNETTE=tint` (opt-in; default OFF).
pub fn no_vignette() -> bool {
    no_vignette_mode() != 0
}

/// Whether `LARP_NO_VIGNETTE=tint` (edge-darkening tint strip only; focus-mode
/// radial colour behind `vignette_branch` stays intact).
pub fn no_vignette_tint_only() -> bool {
    no_vignette_mode() == 2
}

/// The rules of [`CODE`] (and, when enabled, [`NO_VIGNETTE`]) for a program's GFX10 code as
/// stored, on this host, in the table's order: a program may have several, each a stretch of
/// its own.
/// `LARP_GI_ULTRA_PROBES_16X16` (`37-legend` `c85b4d8`, default ON; `=0` disables):
/// places GI Ultra's 8x8 screen probes by the 16x16 depth min/max blocks in
/// `CS_ScreenProbes_ActivateProbes` (`b538852f58c99307`) and `CS_ScreenProbes_ActivateRays`
/// (`39f0e9aeb156a61c`), appending far-jumped code stretches behind each program's end.
const GI_ULTRA_PROBES: &[Code] = include!("by_hash/gi_ultra_probes.rs");

/// World light probes at GI Ultra (32 x 32 texels, `5ed77e9e8f084dea`, `W37-SH01`,
/// `02-larpcity 83f3af14d` #1657, GPL-3.0-or-later; default ON, zero env flags).
const GI_ULTRA_LIGHT_PROBES: &[Code] = include!("by_hash/gi_ultra_light_probes.rs");
/// LDS allocation for `GI_ULTRA_LIGHT_PROBES`: `0x1400 + 12 * 32 * 32` rounded up to 512 B.
const GI_ULTRA_LIGHT_PROBE_BYTES: u32 = 17408;
/// Container hash of `CS_Primary_PrefilterAndIntegrateIrradianceSH` (logging only).
const GI_ULTRA_LIGHT_PROGRAM: u64 = 0x5ed7_7e9e_8f08_4dea;

fn gi_ultra_light_report(stretches: Option<usize>, translated: bool) -> Option<usize> {
    stretches.filter(|&n| n == 0 || translated)
}

/// Logs `GI_ULTRA_LIGHT_PROBES` application strictly after lowering succeeds (or warns
/// immediately if `5ed77e9e8f084dea` has unexpected bytecode and matched 0 stretches).
pub(super) fn note_gi_ultra_light_probes(c: &Container, code: &[u8], translated: bool) {
    if hash(c) != GI_ULTRA_LIGHT_PROGRAM {
        return;
    }
    static LOGGED: std::sync::Once = std::sync::Once::new();
    let (len, fnv) = (code.len(), code_key(code));
    let matched = GI_ULTRA_LIGHT_PROBES
        .iter()
        .filter(|r| r.len == len && r.fnv == fnv)
        .count();
    match gi_ultra_light_report(Some(matched), translated) {
        Some(0) => LOGGED.call_once(|| {
            eprintln!(
                "larp-shader: gi_ultra_light_probes 5ed77e9e8f084dea unexpected code len={len} fnv={fnv:#018x}"
            );
        }),
        Some(n) => LOGGED.call_once(|| {
            eprintln!(
                "larp-shader: gi_ultra_light_probes 5ed77e9e8f084dea lowered with {n} stretches (lds={GI_ULTRA_LIGHT_PROBE_BYTES}B)"
            );
        }),
        None => {}
    }
}

#[cfg(test)]
thread_local! {
    static TEST_GI_ULTRA_PROBES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn gi_ultra_probes_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_GI_ULTRA_PROBES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_GI_ULTRA_PROBES_16X16"))
}

// Ported from @challi1337's #3916, adapted from fablinoo/kelvaroq (GPL-3.0-or-later).
// Lighting tiles are 16 pixels wide. An eight-bit column wraps at pixel 4096,
// leaving the right edge unlit at 5120x2160. Both the native programs and
// the replacements share the same buffer, so the nine-bit format must apply
// unconditionally on every host. See crate::wide_tiles for the layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TileRole {
    Writer,
    Reader,
}

pub(crate) struct WideTile {
    /// Used by the table audit. Translation applies both roles together.
    #[cfg_attr(not(test), allow(dead_code))]
    pub role: TileRole,
    pub code: Code,
}

const WIDE_TILES: &[WideTile] = include!("by_hash/wide_tiles.rs");

fn wide_tile_rules(len: usize, fnv: u64) -> impl Iterator<Item = &'static Code> {
    WIDE_TILES
        .iter()
        .map(|t| &t.code)
        .filter(move |r| r.len == len && r.fnv == fnv)
}

pub(super) fn code_rules(code: &[u8]) -> impl Iterator<Item = &'static Code> {
    code_rules_for(code.len(), code_key(code))
}

fn code_rules_for(len: usize, fnv: u64) -> impl Iterator<Item = &'static Code> {
    let amd: &[Code] = if super::host_amd() { CODE_AMD } else { &[] };
    let opt_in: &[Code] = if no_vignette() { NO_VIGNETTE } else { &[] };
    let probes: &[Code] = if gi_ultra_probes_enabled() {
        GI_ULTRA_PROBES
    } else {
        &[]
    };
    let probe_32f: &[Code] = probe_temporal_32f::active_rules();
    let haze: &[Code] = haze_blur::active_rules();
    let low_light: &[Code] = if low_light_history_enabled() {
        LOW_LIGHT_HISTORY
    } else {
        &[]
    };
    CODE.iter()
        .chain(REFLECTION_CACHE)
        .chain(low_light)
        .chain(SHADOW_ATLAS_LINEAR)
        .chain(w3_rt_shadow_tiles_2620::code_rules())
        .chain(w3_rt_shadow_tiles_2620::intel_queue_rules())
        .chain(FOG_TILE_BOUNDS)
        .chain(SUN_TILE_PACK)
        .chain(probes)
        .chain(GI_ULTRA_LIGHT_PROBES)
        .chain(probe_32f)
        .chain(haze)
        .chain(lens::UW_RULES)
        .chain(reflected_leaves::RULES)
        .chain(contact_shadows::active_rules())
        .chain(sun_cull::RULES)
        .chain(amd)
        .chain(opt_in)
        .chain(w3_raster_class_bars::RULES)
        .chain(wide_tile_rules(len, fnv))
        .chain(w3_foliage_hist::code_rules())
        .filter(|r| r.every_host || super::host_uses_wave32())
        .filter(move |r| r.len == len && r.fnv == fnv)
}

/// The composite's vignette comparison can coexist with the screen gradient
/// (`03-gimzzy 06f7042e`, `W8D-5`): require the exact table entry and no second rule.
pub(super) fn only_no_vignette(mut rules: impl Iterator<Item = &'static Code>) -> bool {
    matches!((rules.next(), rules.next()), (Some(rule), None)
        if NO_VIGNETTE.iter().any(|entry| std::ptr::eq(entry, rule)))
}

/// Note: `LARP_PHONE_SCREEN` (`909d7b7af414d9e0`, `44-lumegx-rdna1` `6548792`) was
/// removed after GH #89 proved it patched ALL `909d7b7af414d9e0` draws (TVs, shop
/// screens, and phones), multiplying `max3(R,G,B) < 2.0` by unclamped `1/exposure`
/// and replacing `v_med3_f32(0, v, 65408)` with `v_min_f32(v, 65408)` — blowing up
/// dark shadows and TV black letterbox bars to saturated neon colors. Stock
/// `909d7b7af414d9e0` keeps `v_med3_f32(0, v, 65408)` intact.

/// `code` (a program's GFX10 code as stored) with what [`CODE`] replaces in that program on
/// this host.
pub(crate) fn replace_code(code: &mut Vec<u8>) {
    let orig_len = code.len();
    let orig_fnv = code_key(code);
    if w3_shadow_cascades_191e::rewrite(code) {
        return;
    }
    if pyramid_4x3::apply(code) {
        return;
    }
    if pengvin_rdna2::apply(code) {
        return;
    }
    let rules: Vec<&Code> = code_rules(code).collect();
    for change in program_changes(code) {
        for (i, word) in change.now.iter().enumerate() {
            code[change.at + 4 * i..][..4].copy_from_slice(&word.to_le_bytes());
        }
    }
    for rule in rules {
        probe_temporal_32f::note_hit(rule.fnv);
        haze_blur::note_hit(rule.fnv);
        reflected_leaves::note_hit(rule.fnv);
        contact_shadows::note_hit(rule.fnv);
        sun_cull::note_hit(rule.fnv);
        if rule.to > code.len() {
            code.resize(rule.to, 0);
        }
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    young_light::apply(code, orig_len, orig_fnv);
    rim_reflections::apply(code, orig_len, orig_fnv);
}

fn program_changes(code: &[u8]) -> &'static [Change] {
    let Some(mode) = rays_mode() else { return &[] };
    let Some(i) = RAYS.iter().position(|r| r.len == code.len() && r.fnv == code_key(code)) else {
        return &[];
    };
    if (reflection_quality() && REFLECTED.iter().any(|r| r.hash == RAYS[i].hash))
        || u64::from_str_radix(RAYS[i].hash, 16)
            .ok()
            .is_some_and(|h| raw_sites::scoped_rr_raw(h).is_some())
    {
        return &[];
    }
    let changes = RAYS[i].forms[mode];
    if !holds(code, changes) {
        RAYS_REFUSED.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed);
        return &[];
    }
    changes
}

/// The FNV-1a (64-bit) of a program's code as stored: with the code's length, the key of a
/// [`Code`] rule.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What is overridden for one program. The default overrides nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rules {
    /// `ds_swizzle_b32` gives 0 for a source lane outside EXEC, as the ISA has it (the
    /// instruction reads `thread_valid[j] ? data[j] : 0`), where every lane of the wave walks
    /// the code and EXEC is each lane's guard. Without the rule a swizzle reads whatever the
    /// source lane's register holds.
    pub swizzle_exec: bool,
    /// Registers whose values coming into a join over one of its edges the console never
    /// reads ([`Unread`]): the lowering takes those edges for dead (`Lower::live_edges`), so a
    /// value without a host form there stops nothing. The entry's comment says why no lane
    /// that comes that way reads them.
    pub unread: &'static [Unread],
}

/// Registers no lane carries to a read over one edge into a join: the join's and the
/// predecessor's block, each by the offset of its first instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Unread {
    pub join: usize,
    pub from: usize,
    pub regs: &'static [Reg],
}

/// (code hash, the saved container and the program's name, what is overridden).
const TABLE: &[(u64, &str, Rules)] = include!("by_hash/rules.rs");

/// The key of the program in `c`: see the module notes. None without a `DXIL` part.
fn key(c: &Container) -> Option<u64> {
    let code = c.part(FourCC::DXIL)?.data;
    let hash = blake3::hash(code);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    Some(u64::from_be_bytes(first))
}

/// The rules of the program in `c`.
pub(super) fn rules(c: &Container) -> Rules {
    let Some(key) = key(c) else {
        return Rules::default();
    };
    let Some(row) = TABLE.iter().find(|row| row.0 == key) else {
        return Rules::default();
    };
    row.2
}

thread_local! {
    /// The rules of the program being emitted on this thread ([`enter`]).
    static CURRENT: std::cell::Cell<Rules> =
        const { std::cell::Cell::new(Rules { swizzle_exec: false, unread: &[] }) };
}

/// Restores the rules that held before [`enter`] when dropped.
pub(super) struct Entered(Rules);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

/// Makes `rules` the current ones on this thread until the result is dropped: the lowering
/// reads them ([`current`]) for every form of the program it tries.
pub(super) fn enter(rules: Rules) -> Entered {
    Entered(CURRENT.replace(rules))
}

/// The rules of the program being emitted on this thread; none outside [`enter`].
pub(super) fn current() -> Rules {
    CURRENT.get()
}

thread_local! {
    /// The hash of the program being emitted on this thread ([`enter_hash`]).
    static HASH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Restores the hash that held before [`enter_hash`] when dropped.
pub(super) struct EnteredHash(u64);

impl Drop for EnteredHash {
    fn drop(&mut self) {
        HASH.set(self.0);
    }
}

/// Makes `hash` ([`hash`]) the current program's on this thread until the result is dropped.
pub(super) fn enter_hash(hash: u64) -> EnteredHash {
    EnteredHash(HASH.replace(hash))
}

/// The hash of the program being emitted on this thread; 0 outside [`enter_hash`].
pub(super) fn current_hash() -> u64 {
    HASH.get()
}

/// What is done differently for a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form. For a program whose wave is its unit of work (a tile, a probe):
    /// each half-wave on its own would compute half-tile results.
    WaveWide,
    /// A console wave64 compute program on a host of 32-lane waves: before any other form
    /// for such a host, the program as the console runs it with every thread carrying two
    /// console lanes (`lane_pairs` in the parent module). A host wave then is a whole console
    /// wave and gives the wave-wide values itself: no group barrier, no group memory but the
    /// dword the host waves count themselves with. The entry's comment names the wave-wide
    /// values and why each half-wave's own would be wrong.
    LanePairs,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: before any approximate form, the program as the console runs it. The
    /// per-lane branches around its wave-wide values are taken by the whole console wave
    /// (`widen` in the parent module, on the program with every skip left in), and the two
    /// host waves exchange those values through group memory. The entry's comment names the
    /// wave-wide values and why each half-wave's own would be wrong.
    ///
    /// Unlike [`Rule::WaveWide`] it is tried after the exact forms, with the resources
    /// (waterfall proofs) tracked on the per-lane form of the program and with the lowering's
    /// rules for console branches (`lower::with_console_branches`: lane loops kept whole in
    /// their regions, values made of scalars read without an exchange).
    ConsoleBranches,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form – and its first-lane reads of values made of scalars alone
    /// given as what each thread's scalars make (`lower::with_made`, `made`), with no
    /// exchange. For a program whose wave is its unit of work: each half-wave on its own would
    /// compute half-wave results.
    ///
    /// Not `emit`'s own wave-wide form, which starts from the program with its skips left
    /// out: there a wave with no lane in EXEC walks into loops the console never enters with
    /// EXEC empty, and a loop left by a VCC test (`s_cbranch_vccz` back while no lane's compare
    /// holds) never ends, since no lane's compare can hold. It runs to the iteration limit
    /// with every group barrier inside it, which is what stood on the card in four runs
    /// (`ptfx_CS_lightAtlas_Sprite`, 0x3898..0x612c, entered with the skip at 0x377c gone).
    WaveWideMade,
    /// A console wave64 compute program on a host of 32-lane waves whose only wave-wide values
    /// are the allocation idiom's (`lower::wave_local` proves it, or the rule does nothing):
    /// before any other form, each host wave as a wave of its own (`lower::with_local_waves`).
    /// Each host wave counts its own lanes and reserves its own slots with its own atomic add:
    /// no group barrier and no group memory but the dword the host waves count themselves with.
    /// For a program whose first form translates, with the two host waves exchanging lane masks
    /// and the reservation's base through group memory, and loses one host wave's slots on a
    /// host: the entry's comment says what was seen.
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

/// Programs whose LDS reads stay inside the group's memory in the lanes outside EXEC
/// (`lower::with_idle_lds_reads`). Each of them runs on a host of 32-lane waves in a form that
/// leaves skips or early-outs out, so that every lane walks to the group barriers its LDS
/// accesses need; the lanes the console keeps out of a region then stand at its `ds_read`s
/// with whatever their address registers last held (the places of each program with its
/// entries).
// The same holds for every program that reads LDS under a guard; the rule is by hash only so
// that the other programs' translations stay as they are.
const IDLE_LDS_READS: &[u64] = include!("by_hash/idle_lds_reads.rs");

/// Whether the program in `c` is one of [`IDLE_LDS_READS`].
pub(super) fn idle_lds_reads(c: &Container) -> bool {
    idle_lds_reads_of(hash(c))
}

fn idle_lds_reads_of(h: u64) -> bool {
    IDLE_LDS_READS.contains(&h)
}

/// Programs whose raw buffer loads stay inside the view in lanes outside EXEC
/// (`57-larp-more-better` `W9D+-6`: `0xe07a678d8cc6929b`).
const IDLE_RAW_LOADS: &[u64] = include!("by_hash/idle_raw_loads.rs");

/// Whether the program in `c` is one of [`IDLE_RAW_LOADS`].
pub(super) fn idle_raw_loads(c: &Container) -> bool {
    idle_raw_loads_of(hash(c))
}

fn idle_raw_loads_of(h: u64) -> bool {
    IDLE_RAW_LOADS.contains(&h)
}

// CS_TemporalResolve2_Water (`9a33a94e28209a2f`, `57-larp-more-better` W9D+-6):
// fallback searches omit the depth-guided taps' ray-ID check.
const WATER_RESOLVE: u64 = 0x9a33_a94e_2820_9a2f;
const WATER_FALLBACK_LOADS: &[usize] = &[
    0x12244, 0x12294, 0x122d0, 0x12314, 0x1236c,
    0x1246c, 0x124bc, 0x124f8, 0x1253c, 0x12594,
];
const WATER_RADIANCE: (u8, u32) = (1, 13 * 8);
const WATER_RAY_ID: (u8, u32) = (1, 6 * 8);
pub(super) const WATER_REJECT_BIT: u32 = 1 << 29;
const WATER_FALLBACK_TAG: u64 = 21;

pub(super) fn water_ray_load(hash: u64, place: Option<(u8, u32)>) -> bool {
    hash == WATER_RESOLVE && place == Some(WATER_RAY_ID)
}

pub(super) fn water_fallback_load(hash: u64, offset: usize) -> bool {
    hash == WATER_RESOLVE && WATER_FALLBACK_LOADS.contains(&offset)
}

/// Reuse the ray ID only if the same table already supplies its texture SRV.
pub(super) fn water_ray_view(
    radiance: Option<(u8, u32)>,
    user_data: u8,
    used: &[crate::UsedResource],
) -> Option<(u8, u32)> {
    (radiance == Some(WATER_RADIANCE)
        && used.iter().any(|u| {
            u.root == crate::RootType::Table
                && u.kind == crate::ResourceType::Srv
                && u.user_data == user_data
                && (u.slot, u.table_offset_dwords) == WATER_RAY_ID
                && u.dwords == 8
        }))
    .then_some(WATER_RAY_ID)
}

fn feed_water_fallback(f: &mut Feed, hash: u64) -> bool {
    if hash != WATER_RESOLVE {
        return false;
    }
    f.u64(WATER_FALLBACK_TAG);
    f.u32(WATER_REJECT_BIT);
    for (slot, dword) in [WATER_RADIANCE, WATER_RAY_ID] {
        f.u8(slot);
        f.u32(dword);
    }
    f.list(WATER_FALLBACK_LOADS, |f, &offset| f.usize(offset));
    true
}

/// Programs that are one console wave per group and keep wave-uniform data in VGPRs: the
/// lowering asks [`super::alike`] what every lane of the console wave holds alike and which
/// blocks the wave reaches together, instead of the plainer `lower::lane_uniform` and
/// `lower::all_lane_blocks`. A first-lane read of a value alike in every lane is then the
/// lane's own value (no exchange), and a branch on such values is one the wave takes
/// together (the two host waves can meet behind it).
const ALIKE: &[u64] = include!("by_hash/alike.rs");

/// Programs whose LDS is read and written in one lane-branch region that only lanes of one
/// half of the console wave enter (`lower::lds_meetings` with the lane's number): one host wave
/// holds all of them, and the halves meet before and after the region.
const HALF_WAVE_LDS: &[u64] = include!("by_hash/half_wave_lds.rs");

/// Programs whose lane reads (`v_readlane_b32` at a lane of the other host wave, in a block
/// every lane runs) that stand together in one block share their two group barriers, one LDS
/// dword each (`Lower::lane_reads`).
const BATCHED_LANE_READS: &[u64] = include!("by_hash/batched_lane_reads.rs");

/// Programs that load a 4-dword buffer view from their table only to read its record count
/// (dword 2) as a number, and use the view for nothing else (`Lower::descriptor_data`): the
/// count is the host view's size over the stride of the program's used-resource entry, as for
/// a view an instruction uses.
const COUNTED_VIEWS: &[u64] = include!("by_hash/counted_views.rs");

/// Programs whose immediate sampler is one of two constants by the branch the wave took
/// (`Lower::chosen_samplers`): each constant gets a static sampler of its own, the sample is made
/// with each at the same place and coordinates, and each channel is taken from the sample of the
/// edge the wave came into the join by. The host has no sampler handle that control flow picks
/// (neither a phi nor a select of handles), so the program does not translate otherwise. What
/// the console code does, and the places of each program: with the entries.
const CHOSEN_SAMPLERS: &[u64] = include!("by_hash/chosen_samplers.rs");

/// Programs of several console waves per group, on a host of 32-lane waves, whose LDS needs no
/// barrier beyond the console's own when each host wave runs as a wave of its own (local waves,
/// `lower::with_local_waves`): between two of the console's `s_barrier`s, every LDS dword that
/// one lane writes and another lane reads is touched only by atomics, or by one lane alone. The
/// two host waves of a console wave then keep every order the program relies on without the
/// group barriers a console wave split in two otherwise gets before its LDS accesses
/// (`lower::lds_meetings`), and the wave-wide values are the allocation idiom's, whose
/// reservation may be an atomic add on a counter in LDS (`lower::wave_local`), shared by the
/// whole group as a buffer counter is by every group. These programs' local waves reserve no
/// exchange dwords. (The host waves' own count, `wave_base`, keeps its barrier in the prologue.)
///
/// The number is the LDS the program's own arrays take, in dwords (the console allocates in
/// 512-byte steps): the dword the host waves count themselves with (`wave_base`) goes after it,
/// inside the 32 KiB a host group may have. Every form of the program gets its LDS cut to that
/// number, so the program must not reach past it: say in the entry what bounds its addresses.
const OWN_BARRIERS: &[(u64, u32)] = include!("by_hash/own_barriers.rs");

/// Pixel programs whose unordered views are all rasterizer ordered on the console (its
/// primitive-ordered section, which waits for the earlier overlapping waves before it reads
/// and writes them): every UAV handle of the program is declared rasterizer ordered
/// (`Shader::heap_handle`). What in the console code shows which views the section orders:
/// with the entries.
const ORDERED_VIEWS: &[u64] = include!("by_hash/ordered_views.rs");

/// Compute programs whose LDS atomic adds (`ds_add_u32`, `ds_add_rtn_u32`) are emitted as a
/// compare-exchange loop on the dword (`lower::Lower::lds_exchanged_add`) instead of an
/// `atomicrmw add`: the same value stored, the same old value returned, for a host driver that
/// refuses the pipeline of the program with the atomic add. What the program adds and what
/// the driver refuses: with the entries.
const EXCHANGED_ADDS: &[u64] = include!("by_hash/exchanged_adds.rs");

/// Programs whose point-filtered samples need a `+1/512` texel nudge on NVIDIA (`#4426`).
const ROUNDED_POINT_SAMPLES: &[u64] = include!("by_hash/rounded_point_samples.rs");

/// Programs whose dynamic-offset scalar buffer reads require a bounded slot view (`#3261`).
const BOUNDED_SCALAR_READS: &[u64] = include!("by_hash/bounded_scalar_reads.rs");

/// Programs whose LDS meetings (`lower::meeting_mode`: a console wave run as two host waves)
/// also fence writes to buffers (`02-larpcity 50e7f89c7`, `#1129`).
const FENCED_MEETINGS: &[u64] = include!("by_hash/fenced_meetings.rs");

/// Reflection-ray programs that count the place of a pixel's words as `3 * (width * y + x)` in
/// floats (`f32` loses odd indices above `2^24`; `20-tequila 732ce362`, `W20D-1a`).
const WHOLE_PLACES: &[u64] = &[
    0x0494_59e0_c78e_0d50,
    0x06bb_6e72_8c7c_99bf,
    0x0873_f80d_d84a_3c5c,
    0x08e5_0a38_1bf0_a55d,
    0x0fa0_a1fc_b90a_8d21,
    0x130d_3d04_172e_5456,
    0x381b_0f53_73ee_35d4,
    0x381e_f164_94cc_782d,
    0x3b91_b8b7_fbd3_6f87,
    0x41d9_4341_5588_0e8a,
    0x47c4_6db3_87f3_0d7e,
    0x4be5_9685_cba3_5bdf,
    0x51ad_a146_938b_49a2,
    0x6254_3c14_e97e_7ed7,
    0x645f_9200_02a6_a43f,
    0x6d7f_e774_5ab9_c6d8,
    0x7168_dd78_1ca7_efb9,
    0x8e5d_070d_8d47_93ea,
    0xa647_8bc7_f371_1c07,
    0xbb85_ae39_b748_72a7,
    0xbe1e_7049_f0bd_75d0,
    0xc446_97c4_f620_d86e,
    0xd1dd_30f4_25ea_54d4,
    0xf8f7_1293_0c60_6707,
    0xfd83_93c7_f4e0_e3da,
];

/// [`rules_for`]'s tag for [`whole_places_of`].
const WHOLE_PLACES_TAG: u64 = u64::from_le_bytes(*b"wholeplc");

fn whole_places_of(h: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    WHOLE_PLACES.contains(&h)
        && *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_WHOLE_PLACES"))
}

pub(super) fn whole_places() -> bool {
    whole_places_of(current_hash())
}

/// `Rule::WaveWide` compute programs whose shadow-mask sampling body `[from, to)` runs wave-local
/// on Wave32 hosts while keeping exact 64-lane `WaveWide` for the epilogue (`20-tequila 6cd1ff5`,
/// VODKA PR `#1850`, W9D-5). `LARP_LOCAL_WAVE_BODY=0` turns it off.
const LOCAL_WAVE_BODY: &[(u64, usize, usize)] = include!("by_hash/local_wave_body.rs");

fn local_wave_body() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_LOCAL_WAVE_BODY").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
        })
    })
}

/// AMD RDNA 2 pixel shader whose `waveReadLaneFirst` / non-uniform heap index must be kept
/// (`80-vcrr` `11eeb7b`, `W14D-8`; already listed in `lower::RDNA2_HEAP_NONUNIFORM`).
pub(super) const RDNA2_KEEP_RLF_HASH: u64 = 0x3e28_ebd6_128b_d351;

#[cfg(test)]
thread_local! {
    pub(super) static TEST_LAMP_PROFILES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static TEST_LOCAL_VISIBILITY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(super) static TEST_DIFFUSE_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn lamp_profiles_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LAMP_PROFILES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_LAMP_PROFILES"))
}

fn local_visibility_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOCAL_VISIBILITY.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_LOCAL_VISIBILITY"))
}

fn diffuse_guard_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DIFFUSE_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::lower::parse_switch_default_on("LARP_DIFFUSE_GUARD"))
}

/// True for AMD RDNA 2 pixel shader `0x3e28_ebd6_128b_d351` that must preserve
/// `waveReadLaneFirst` and non-uniform heap indexing (`80-vcrr` `11eeb7b`, `W14D-8`).
pub(super) fn keep_rlf_of(h: u64) -> bool {
    h == RDNA2_KEEP_RLF_HASH && super::host_amd()
}

/// Step in a single-program IR weight splice (`67-moist-larp` `0b06b117`, `W14D-6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    F32 { at: usize, reg: crate::ir::Reg },
    I32 { at: usize, reg: crate::ir::Reg },
    F32Const(u32),
    I32Const(u32),
    FMul(u8, u8),
    FAdd(u8, u8),
    Cmp(u8, u8, u8),
    And(u8, u8),
    Select(u8, u8, u8),
}

/// Single-program value splice descriptor (`67-moist-larp` `0b06b117`, `W14D-6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Splice {
    pub hash: u64,
    pub after: usize,
    pub steps: &'static [Step],
    pub uses: &'static [(usize, crate::ir::Reg)],
}

/// Programs that must never receive fast-math flags or `FAST_FP` (`89-larp-antigravity`
/// `75e1bf5`, `W14D-10`): 3 base NaN-sensitive compute shaders plus 18 ped-cutout,
/// character-bake, and decal-classification shaders.
const FAST_MATH_DENYLIST: &[u64] = &[
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR (PR #3251)
    0xb96880482a17f632, // CS_ProjDecalReduceClassification_Vectorized (PR #1416)
    0x0e90505eff274aa4, // CS_ProjDecalClassify
    0x1f1fbd86759b3da2, // CS_ProjDecalReduceClassification_Scalarized
    0xc4183d3cbee28e8e, // visibility-buffer shader (PR #1416)
    // PS_PedTexturedCutOutTint_Zero (10 builds): ped body ROV cutout/damage/overlay pixel shaders
    0x8c5a_e9ea_0f21_58eb,
    0xa766_19e2_dcb4_5652,
    0xaafc_f40b_30b9_df18,
    0xc1da_cd75_698a_5db8,
    0xc94f_f217_93ff_d81e,
    0xf029_6ce9_fbe4_81cb,
    0x09ce_e52e_3ebb_df51,
    0x1b1b_ee1a_b00a_82b5,
    0x5ac9_e776_9a54_e90c,
    0xbb3f_113d_13bd_2788,
    // PS_BakeDecorations_* & PS_DecorationBlend_*: one-time character skin/tattoo/decoration bakes
    0xc0a7_fe77_b186_2e10,
    0x0d15_75a3_96df_e513,
    0xb7cf_d8dd_a91e_bb6b,
    0x2809_67ad_158c_ee0b,
    0xfcee_6129_43c0_08e0,
    0xd126_bcae_5d5d_8d26,
];

/// Whether program hash `h` must never receive LLVM/DXIL fast-math flags or `FAST_FP`.
pub(super) fn fast_math_denied(h: u64) -> bool {
    FAST_MATH_DENYLIST.contains(&h)
}

/// The lowering details switched on for one program. The default switches nothing on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lowering {
    /// [`ALIKE`].
    pub alike: bool,
    /// [`HALF_WAVE_LDS`].
    pub halves: bool,
    /// [`BATCHED_LANE_READS`].
    pub batch: bool,
    /// [`COUNTED_VIEWS`].
    pub counted: bool,
    /// [`CHOSEN_SAMPLERS`].
    pub chosen_samplers: bool,
    /// [`OWN_BARRIERS`]: the dwords of LDS the program's own arrays take.
    pub own_barriers: Option<u32>,
    /// [`ORDERED_VIEWS`].
    pub ordered_views: bool,
    /// [`EXCHANGED_ADDS`].
    pub exchanged_adds: bool,
    /// [`ROUNDED_POINT_SAMPLES`] (`#4426`).
    pub rounded_point_samples: bool,
    /// [`BOUNDED_SCALAR_READS`] (`#3261`).
    pub bounded_scalar_reads: bool,
    /// [`LOCAL_WAVE_BODY`]: byte-offset range `[from, to)` kept wave-local on Wave32 hosts.
    pub local_wave_body: Option<(usize, usize)>,
    /// [`REFLECTED`] (`LARP_REFLECTION_QUALITY`, opt-in).
    pub reflections: Option<Reflections>,
    /// All 30 `R32_UINT` shadow-tile / tiled-cascade compute shaders (`08-victory-xmem` `0eb13b2`).
    pub cascade_tiles: Option<super::cascade_tiles::Kind>,
    /// Tiled shadow cascade compute shaders whose normal-reconstruction FMAs need strict
    /// split `fmul` + `fadd` under default `LARP_FMA_SPLIT=scoped` (`0xab5455fc6abb804f`
    /// and its 17 `CASCADE_SHADERS` siblings; independent of `LARP_CASCADE_TILES_U32`).
    pub fma_split: bool,
    /// Byte offset of the cube-array `image_sample_lz` in the 6 distant lamp shaders (`W14D-6`).
    pub lamp_profile: Option<usize>,
    /// Byte offset of the 8bpp visibility `1/255` multiply in the 240 PS sites (`W14D-6`).
    pub local_visibility: Option<usize>,
    /// Single-program diffuse-history dip guard splice (`0x34fb_51b8_a031_2e82`, `W14D-6`).
    pub splice: Option<&'static Splice>,
    /// Fast-math denylist flag (`89-larp-antigravity` `75e1bf5`, `W14D-10`).
    pub fast_math_denied: bool,
    /// Linear shadow-mask atlas IR lowering (`emit/atlas.rs`, 7 local-light RT shaders).
    pub shadow_atlas: bool,
    /// Finite decal roots/reciprocals (`FINITE_DECALS`, `CT-A7`, bitwise IEEE-754 checks).
    pub finite_decal: Option<FiniteDecal>,
    /// [`FENCED_MEETINGS`]: fence buffer writes at existing Wave32 LDS meetings.
    pub fenced_meetings: bool,
    /// Table view containing an unsigned image UAV accessed as bitcast floats:
    /// `(user_data, table_offset_dwords)` (`02-larpcity d35c29981`, `#1072`).
    pub uint_image: Option<(u8, u32)>,
    /// Programs that issue atomics on a table buffer view they also access by format
    /// ([`TYPED_COUNTS`], `09-darner 0e4dfeaf`): route 32-bit integer views to typed UAV atomics.
    pub typed_counts: bool,
}

/// Seven local-light RT shaders whose shadow-mask atlas bytes are lowered to ButterCream's
/// linear layout `round(63 * v) << 2 | min(class, 3)` (`emit/atlas.rs`, matching
/// `by_hash/shadow_atlas_linear.rs` for the other 2/9 writers).
/// Adapted from CoinTosser (`121-cointosser`, `GPL-3.0-or-later`).
const SHADOW_ATLAS_LINEAR_IR: &[u64] = &[
    0x002e_93a6_cc2a_a355,
    0x07c9_3bfb_77fe_cebb,
    0x0e64_f14f_ae06_0d04,
    0x96cc_b14e_f981_fd85,
    0xb1eb_5db3_61c1_0621,
    0xc078_2359_1d4c_66c0,
    0xdbdb_f362_9872_7135,
];

/// Two decal shaders whose roots (and the second's reciprocals) clamp non-finite inputs/outputs
/// to `0.0` via bitwise IEEE-754 exponent checks (`CT-A7`, CoinTosser `GPL-3.0-or-later`).
const FINITE_DECALS: &[(u64, FiniteDecal)] = &[
    (0xb968_8048_2a17_f632, FiniteDecal::Roots),
    (0xc418_3d3c_bee2_8e8e, FiniteDecal::RootsAndReciprocals),
];

/// Which operations of a [`FINITE_DECALS`] shader return `0.0` on non-finite results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FiniteDecal {
    /// `v_rsq_f32` and `v_sqrt_f32`.
    Roots,
    /// `v_rcp_f32` and `v_rcp_iflag_f32` as well.
    RootsAndReciprocals,
}

const SHADOW_ATLAS_LINEAR_IR_TAG: u64 = 61;
const FINITE_DECALS_TAG: u64 = 62;
const FENCED_MEETINGS_TAG: u64 = 63;
const UINT_IMAGE_TAG: u64 = 64;
const ROAD_SAMPLE_GRAD_BIAS_TAG: u64 = 65;
const WHOLE_RECORDS_TAG: u64 = 66;
const PYRAMID_4X3_TAG: u64 = 67;
const PENGVIN_RDNA2_TAG: u64 = 68;
/// Twenty-nine compute shaders that issue atomics in a table's 32-bit integer buffer view
/// which they also read or write by its format (`09-darner 0e4dfeaf`, `NS3-8.3`).
/// Raw atomics through a typed UAV are undefined (GPU-based validation mismatch / hangs).
const TYPED_COUNTS: [u64; 29] = [
    0x002e_93a6_cc2a_a355, 0x07c9_3bfb_77fe_cebb, 0x0a5e_cfee_6b79_e13b,
    0x0e64_f14f_ae06_0d04, 0x12b0_005a_30bc_18a9, 0x208e_39fa_fbdf_639d,
    0x2889_c213_28c6_9e58, 0x29cb_081b_31c4_db70, 0x321c_c098_721d_9ca3,
    0x3a3c_2b3f_2364_d207, 0x4760_8b6c_1315_2cd1, 0x4e81_6e1e_f600_ddcf,
    0x559d_9f01_84e1_5fe3, 0x5a51_983c_7d66_607b, 0x5cf0_0dc3_9042_edaf,
    0x5ff1_c28e_b259_04c0, 0x68c2_568a_d0d4_f2eb, 0x715d_a27a_0501_263f,
    0x888a_f37a_584a_cf98, 0x96cc_b14e_f981_fd85, 0x9db6_8c45_6da0_163f,
    0xb53d_d5ba_ea7a_c7da, 0xba8d_7e91_86d1_3c60, 0xbc76_c37f_9fa3_672b,
    0xd1cd_aec0_1e13_4e40, 0xdbdb_f362_9872_7135, 0xe4a6_014f_583d_79c2,
    0xe6ac_855a_4cdd_b16d, 0xeb9a_057a_81d1_8c42,
];

const WEAVE_LANES_TAG: u64 = 69;
const TYPED_COUNTS_TAG: u64 = 70;
const CONTACT_SHADOWS_SKIP_TAG: u64 = 71;
const YOUNG_LIGHT_TAG: u64 = 72;
const RIM_REFL_TAG: u64 = 73;

/// The lowering details of the program in `c`.
pub(super) fn lowering(c: &Container) -> Lowering {
    let h = hash(c);
    let mut l = lowering_for(h, c.raw);
    if l.reflections.is_some()
        && let Some(i) = reflected(h)
        && !super::translated_program(c).is_ok_and(|p| reflected_holds(&p.code, &REFLECTED[i]))
    {
        refuse_reflections(h);
        l.reflections = None;
    }
    l
}

fn cascade_tiles_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CASCADE_TILES_U32").map_or(true, |v| v.trim() != "0"))
}

fn lowering_for(h: u64, raw: &[u8]) -> Lowering {
    let raw_cascade = super::cascade_tiles::kind_of(raw);
    Lowering {
        alike: ALIKE.contains(&h),
        halves: HALF_WAVE_LDS.contains(&h),
        batch: BATCHED_LANE_READS.contains(&h),
        counted: COUNTED_VIEWS.contains(&h),
        chosen_samplers: CHOSEN_SAMPLERS.contains(&h),
        own_barriers: w3_rt_shadow_tiles_2620::own_barriers(h)
            .or_else(|| OWN_BARRIERS.iter().find(|e| e.0 == h).map(|e| e.1)),
        ordered_views: ORDERED_VIEWS.contains(&h),
        exchanged_adds: EXCHANGED_ADDS.contains(&h),
        rounded_point_samples: ROUNDED_POINT_SAMPLES.contains(&h),
        bounded_scalar_reads: BOUNDED_SCALAR_READS.contains(&h),
        local_wave_body: LOCAL_WAVE_BODY
            .iter()
            .find(|e| e.0 == h && local_wave_body())
            .map(|e| (e.1, e.2)),
        reflections: if reflection_quality() && raw_sites::scoped_rr_raw(h).is_none() {
            reflected(h).map(|i| REFLECTED[i].part)
        } else {
            None
        },
        cascade_tiles: cascade_tiles_enabled().then_some(raw_cascade).flatten(),
        fma_split: raw_cascade == Some(super::cascade_tiles::Kind::Cascade),
        lamp_profile: lamp_profiles_enabled()
            .then(|| super::lamp_profiles::LAMP_PROFILES.iter().find(|e| e.0 == h).map(|e| e.1))
            .flatten(),
        local_visibility: local_visibility_enabled()
            .then(|| {
                super::local_visibility::LOCAL_VISIBILITY
                    .binary_search_by_key(&h, |p| p.0)
                    .ok()
                    .map(|idx| super::local_visibility::LOCAL_VISIBILITY[idx].1)
            })
            .flatten(),
        splice: (diffuse_guard_enabled() && h == super::diffuse_guard::DIFFUSE_GUARD.hash)
            .then_some(&super::diffuse_guard::DIFFUSE_GUARD),
        fast_math_denied: fast_math_denied(h),
        shadow_atlas: SHADOW_ATLAS_LINEAR_IR.contains(&h),
        finite_decal: FINITE_DECALS.iter().find(|e| e.0 == h).map(|e| e.1),
        fenced_meetings: FENCED_MEETINGS.contains(&h),
        // Water polygon clipping LUT baker accesses its R32_UINT atomic working texture through
        // bitcast float stores/loads (asuint(1.0f) reset and asfloat() blit).
        uint_image: match h {
            0x6daa_3425_0391_4b24 => Some((4, 0)),
            0x2dc3_0032_8b06_cea3 => Some((4, 8)),
            _ => None,
        },
        typed_counts: TYPED_COUNTS.binary_search(&h).is_ok(),
    }
}

thread_local! {
    /// The lowering details of the program being emitted on this thread ([`enter_lowering`]).
    static LOWERING: std::cell::Cell<Lowering> =
        const { std::cell::Cell::new(Lowering {
            alike: false,
            halves: false,
            batch: false,
            counted: false,
            chosen_samplers: false,
            own_barriers: None,
            ordered_views: false,
            exchanged_adds: false,
            rounded_point_samples: false,
            bounded_scalar_reads: false,
            local_wave_body: None,
            reflections: None,
            cascade_tiles: None,
            fma_split: false,
            lamp_profile: None,
            local_visibility: None,
            splice: None,
            fast_math_denied: false,
            shadow_atlas: false,
            finite_decal: None,
            fenced_meetings: false,
            uint_image: None,
            typed_counts: false,
        }) };
}

/// Restores the details that held before [`enter_lowering`] when dropped.
pub(super) struct EnteredLowering(Lowering);

impl Drop for EnteredLowering {
    fn drop(&mut self) {
        LOWERING.set(self.0);
    }
}

/// Makes `l` the current details on this thread until the result is dropped: the lowering
/// reads them ([`current_lowering`]) for every form of the program it tries.
pub(super) fn enter_lowering(l: Lowering) -> EnteredLowering {
    EnteredLowering(LOWERING.replace(l))
}

/// The lowering details of the program being emitted on this thread; none outside
/// [`enter_lowering`].
pub(super) fn current_lowering() -> Lowering {
    LOWERING.get()
}

/// Programs whose stripped forms (`ir::without_early_outs`, `ir::without_skips`, alone or under
/// the wave-wide branches) keep each `s_cbranch_execz` they leave out as a mark, and keep a wave
/// that has no lane left there from what the console does not run behind it (`ir::gone_on`,
/// `lower::Lower::gone`): at an early-out it ends; behind a skip it loads and stores nothing and
/// leaves every loop at its next test. What in the console code asks for it: with the entries.
///
/// Keyed by hash so that no other program reaches the code: CS_ClusterLightsWorldSpace
/// (d3e5b737ea7cc150), whose APPROXIMATE local-waves form also leaves early-outs out, chose
/// another form with it and stays as it was.
pub(super) const STRIPPED_GONE: &[u64] = include!("by_hash/stripped_gone.rs");

/// Programs whose `v_mul_legacy_f32` / `v_mad_legacy_f32` must keep `0 * NaN/Inf = 0`
/// even when `LARP_HOST_FLOAT` bit 3 is active (`57-larp-more-better` `af6892c`, W11D+-4a).
const SOUND_LEGACY_MULS: &[u64] = include!("by_hash/sound_legacy_muls.rs");

/// Whether `c` is in [`SOUND_LEGACY_MULS`].
pub(super) fn sound_legacy_muls(c: &Container) -> bool {
    SOUND_LEGACY_MULS.contains(&hash(c))
}

/// `CS_TraceShadowRays_Checkerboard` (`67-moist-larp` `b02742a0` / Sophia `larpcity/larp`
/// `5c252054e` #313, and `67-moist-larp` `cae8bb43`, `V6-D1`).
///
/// Helpers are ready for atomic wiring in `v6-d1-d2`:
/// - `lower.rs:15906`: force `lds_barrier = true` when `checkerboard_tile_sync(offset, name)`.
/// - `rayquery.rs:96` (`Kind::Query`): when `checkerboard_needs_depth_border()`, initialize
///   LDS words `CHECKERBOARD_DEPTH_BORDER_WORD..+4` (bytes 2036..2051) with
///   `CHECKERBOARD_DEPTH_BORDER_INF` via `atomicrmw xchg` + `group_sync(entry)`.
#[allow(dead_code)]
pub(super) const CHECKERBOARD_SHADOW_HASH: u64 = 0x559d_9f01_84e1_5fe3;
#[allow(dead_code)]
pub(super) const CHECKERBOARD_TILE_READ_OFFSET: usize = 0x27f0;
#[allow(dead_code)]
pub(super) const CHECKERBOARD_DEPTH_BORDER_WORD: u32 = 2036 / 4;
#[allow(dead_code)]
pub(super) const CHECKERBOARD_DEPTH_BORDER_INF: u32 = 0x7c00_7c00;

/// True at `CS_TraceShadowRays_Checkerboard`'s first shared tile read (`0x27f0`) after the
/// allocating lane publishes the atlas entry at `0x26f4` (rejoined at `0x27d8`).
#[allow(dead_code)]
#[inline]
pub(super) fn checkerboard_tile_sync(offset: usize, name: &str) -> bool {
    offset == CHECKERBOARD_TILE_READ_OFFSET
        && name == "ds_read_b32"
        && current_hash() == CHECKERBOARD_SHADOW_HASH
}

/// True while lowering `CS_TraceShadowRays_Checkerboard`, whose removed ray-traversal loop
/// previously populated LDS bytes 2036..2051 read as depth-rejected tile-edge neighbours.
#[allow(dead_code)]
#[inline]
pub(super) fn checkerboard_needs_depth_border() -> bool {
    current_hash() == CHECKERBOARD_SHADOW_HASH
}

/// Entity fire linked-list shaders whose uncounted list walk is capped at [`FIRE_LIST_ROUNDS`]
/// instead of 4096 (`05-larp-dilih feee6b6`/`eec2485`, `W12D-3`) — prevents burning-car stalls
/// in `Tour-Explosion`.
const FIRE_LISTS: &[u64] = include!("by_hash/fire_lists.rs");
/// Round cap for [`FIRE_LISTS`]: far above real fire-volume lists while 64x below 4096.
pub(crate) const FIRE_LIST_ROUNDS: u32 = 64;

/// Compute programs whose own legitimate march bound exceeds the default compute loop cap
/// (`05-larp-dilih feee6b6`, `W12D-3`).
const LOOP_LIMITS: &[(u64, u32)] = include!("by_hash/loop_limits.rs");

/// Six particle-on-model compute shaders whose group-memory work-stealing loops stall to the
/// 4096-round cap in 1-7% of walks (`121-cointosser` `CT-B5`, `by_hash.rs:1131-1136`,
/// GPL-3.0-or-later; `LARP_CT_B5_LOOP_CAP`, default ON, `=0` kill-switch).
const CT_B5_PARTICLE_LISTS: &[u64] = &[
    0x18d9_57e6_2926_ed3e,
    0x407e_ca66_9212_d400,
    0x57f1_b81d_e55c_2842,
    0x5e3d_d99e_0f06_7aee,
    0x9fe7_1156_6bec_0d0a,
    0xae0d_eeaf_e219_c15c,
];
/// Round cap for [`CT_B5_PARTICLE_LISTS`] (`tag 51` digest).
pub(crate) const CT_B5_LOOP_ROUNDS: u32 = 256;

/// Six ray-traced reflection V-buffer programs whose post-walk loop latches stay unfolded on
/// AMD to avoid RDNA 3 `amdxc64.dll+0xe6c340` crashes (`05-larp-dilih eec2485`, `W12D-3`).
const LATCHES_KEPT: &[u64] = include!("by_hash/latches_kept.rs");

/// Compute loops nested inside an outer loop whose iteration count is provably bounded by
/// title code (`Mangrove origin/vir 557362c2e2`, credit `Marsietiss`, `W18D-3`):
/// `(program_hash, loop_header_console_offset, max_rounds)`.
/// - `CS_Visibility` (`369cbe906ea72764`): inner loop at `0x1a8` masks `round & 31` (max 32
///   views -> 64-round cap), leaving the outer `0xf8` item loop at the compute `4096` bound.
const BOUNDED_LOOPS: &[(u64, usize, u32)] = &[
    (0x369c_be90_6ea7_2764, 0x1a8, 64),
];

const FIRE_LIST_TAG: u64 = 50;
const LOOP_LIMIT_TAG: u64 = 51;
const LATCHES_KEPT_TAG: u64 = 52;
// Tombstone (NS3-4.4 Bucket 4): retired dead default-OFF `LARP_DECAL_WHOLE` (tag 53) and
// `LARP_SUBMERGED_VOLUME_COLUMNS` (tag 54, `0x926c_46ba_b3b8_6bd6`).
const LAMP_PROFILES_TAG: u64 = 56;
const LOCAL_VISIBILITY_TAG: u64 = 57;
const DIFFUSE_GUARD_TAG: u64 = 58;
const FAST_MATH_DENY_TAG: u64 = 59;
const BOUNDED_LOOP_TAG: u64 = 60;
const USE_RECOMPUTE_TAG: u64 = 0x5553_4552_4543_4f4d;

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`ct_b5_loop_cap_enabled`] whatever the environment says.
    static TEST_CT_B5_LOOP_CAP: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `LARP_CT_B5_LOOP_CAP` (default ON; `0`/`off`/`false`/`no` disables the 256-round cap on
/// [`CT_B5_PARTICLE_LISTS`] for `shader_ab ~b` / Explosion burst verification).
fn ct_b5_loop_cap_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CT_B5_LOOP_CAP.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_CT_B5_LOOP_CAP")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Particle-on-model loop round cap for program `h` (`CT-B5`, `LARP_CT_B5_LOOP_CAP`).
pub(crate) fn ct_b5_loop_cap_of(h: u64) -> Option<u32> {
    (ct_b5_loop_cap_enabled() && CT_B5_PARTICLE_LISTS.contains(&h)).then_some(CT_B5_LOOP_ROUNDS)
}

/// Fire linked-list loop round cap for program `h`, if it is in [`FIRE_LISTS`].
pub(crate) fn fire_list_limit_of(h: u64) -> Option<u32> {
    FIRE_LISTS.contains(&h).then_some(FIRE_LIST_ROUNDS)
}

/// Raised compute loop iteration cap for program `h`, if it is in [`LOOP_LIMITS`] or
/// [`CT_B5_PARTICLE_LISTS`] (when `LARP_CT_B5_LOOP_CAP` is enabled).
pub(crate) fn loop_limit_of(h: u64) -> Option<u32> {
    LOOP_LIMITS
        .iter()
        .find(|e| e.0 == h)
        .map(|e| e.1)
        .or_else(|| ct_b5_loop_cap_of(h))
}

/// Per-program loop iteration cap override for `h`: checks [`FIRE_LISTS`] (`64`) first, then
/// [`LOOP_LIMITS`] (`1 << 14`).
pub(crate) fn own_loop_limit(h: u64) -> Option<u32> {
    fire_list_limit_of(h).or_else(|| loop_limit_of(h))
}

/// Per-program loop iteration cap override for the shader currently being lowered on this thread.
pub(crate) fn current_loop_limit() -> Option<u32> {
    own_loop_limit(current_hash())
}

/// Specific nested loop `(console_offset, max_rounds)` bound for program `h`, if listed in
/// [`BOUNDED_LOOPS`] (`W18D-3`).
pub(crate) fn bound_of(h: u64) -> Option<(usize, u32)> {
    BOUNDED_LOOPS.iter().find(|e| e.0 == h).map(|e| (e.1, e.2))
}

/// Per-block loop round cap for the loop whose header resides at console byte offset `offset`
/// in the shader currently being lowered on this thread (`W18D-3`).
pub(crate) fn bound_rounds_at(offset: usize) -> Option<u32> {
    bound_of(current_hash())
        .filter(|&(at, _)| at == offset)
        .map(|(_, rounds)| rounds)
}

/// Whether program `h` keeps its loop latches unfolded on AMD (`LATCHES_KEPT`).
pub(crate) fn latches_kept_of(h: u64) -> bool {
    super::host_amd() && LATCHES_KEPT.contains(&h)
}

/// Whether the program currently being lowered keeps its loop latches unfolded on AMD.
pub(crate) fn current_latches_kept() -> bool {
    latches_kept_of(current_hash())
}

/// Programs of [`STRIPPED_GONE`] whose stripped forms also leave out the cautious half of the
/// stall guard (`ir::loops_open`): the tiled shadow programs, which keep skips to it and fall
/// to the approximate local-waves form with them (5 each in the first three). Their marks already end every loop
/// of a region for a wave with no lane left. Keyed by hash so that the water program the guard
/// was written for (CS_TransmissionVolumetrics_Tiled, dark 8 x 8 slabs without it) keeps it.
pub(super) const LOOPS_OPEN: &[u64] = &[
    0xd7db57731ada919b, // CS_ShadowRenderTiledCascadesAlphaPPPC
    0xb4b0427232707598, // CS_ShadowRenderTiledMiscHairPPPC
    0xabd7a22106898c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC
    0xf133e35efed2a48a, // CS_ShadowRenderTiledCascadesAlphaCBPPPC
    0x20b78ee12ecdb57d, // CS_ShadowRenderTiledCascadesCBPPPC
    0xce79e9eba7ae0348, // CS_ShadowRenderTiledCascadesPPPC
    0xfa0bd10a35bfef3c, // CS_ShadowRenderTiledMiscAlphaPPPC
    0x922e1d0ee1e19a85, // CS_ShadowRenderTiledCascadesAlphaCB
    0xbe6ce5d849d51127, // CS_ShadowRenderTiledCascadesCB
];

/// Whether the program in `c` is one of [`LOOPS_OPEN`].
pub(super) fn loops_open(c: &Container) -> bool {
    LOOPS_OPEN.contains(&hash(c))
}

/// Whether the program in `c` is one of [`STRIPPED_GONE`].
pub(super) fn stripped_gone(c: &Container) -> bool {
    stripped_gone_of(hash(c))
}

fn stripped_gone_of(h: u64) -> bool {
    STRIPPED_GONE.contains(&h)
}

/// The hash `c` is known by, as a number (its 16 hex digits).
pub(super) fn hash(c: &Container) -> u64 {
    let h = blake3::hash(c.raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// The rule for the program in `c`, if it has one.
pub(super) fn rule(c: &Container) -> Option<Rule> {
    rule_of(hash(c))
}

fn rule_of(h: u64) -> Option<Rule> {
    if tune_table::tune_for(h).and_then(|tv| tv.wave_mode).is_none()
        && let Some(r) = w3_rt_shadow_tiles_2620::rule_override(h)
    {
        return Some(r);
    }
    rule_for_host(h, super::host_nvidia())
}

fn rule_for_host(h: u64, nvidia: bool) -> Option<Rule> {
    rule_for_host_with_intel(
        h,
        nvidia,
        super::lower::host_intel_wave_none(),
        super::lower::host_intel_xe_hpg(),
    )
}

/// Extends [`rule_for_host`] with Alchemist Xe-HPG IGC hang bypass (`W22D-6`,
/// `51-larp-battlemage` `47c5615`).
fn rule_for_host_with_intel(
    h: u64,
    nvidia: bool,
    intel_wave_none: bool,
    intel_xe_hpg: bool,
) -> Option<Rule> {
    if let Some(wm) = tune_table::tune_for(h).and_then(|tv| tv.wave_mode) {
        return wm.to_rule();
    }
    // NS3-5.1 Wave 3: Big-2 particle light-atlas shaders (`2561af95`, `c06aa621`) lower
    // barrier-free via unstripped wave-local waves (`0` barriers, `0 B` LDS).
    if let Some(r) = w3_light_atlas_ptfx::rule_override(h) {
        return r;
    }
    // FN2-4E-BIG5: Big-5 wave-mode overrides (`LARP_BIG5_RULE_FIX=0` reverts cleanly).
    if let Some(r) = big5::rule_override(h) {
        return Some(r);
    }
    if let Some(r) = w3_foliage_hist::rule_override(h) { return r; }
    // The six #432 tiled sun-shadow writers choose a filter for the whole console wave.
    // On NVIDIA Wave32 keep both halves paired (`W37-SH05`, `20-tequila 77e6d741` / `122-pandik
    // be6ce5d8`); AMD Wave64 stays `None`. `0x922e1d0ee1e19a85` no longer carries a shadowing
    // `TUNE_WAVE_DEFAULT` entry in `tune_table.rs` / `shader_tune_table_w4.json`.
    if matches!(
        h,
        0x922e_1d0e_e1e1_9a85
            | 0xbe6c_e5d8_49d5_1127
            | 0xf133_e35e_fed2_a48a
            | 0x20b7_8ee1_2ecd_b57d
            | 0xce79_e9eb_a7ae_0348
            | 0xfa0b_d10a_35bf_ef3c
    ) && nvidia
    {
        return Some(Rule::LanePairs);
    }
    // Alchemist Xe-HPG only: bypass Rule::WaveWide on `TV_Tiled_LocalLights` (6f225b64) and
    // both irradiance cache shade passes (a53a7977, be14e72d) to prevent IGC hangs (`W22D-6`).
    if intel_wave_none && intel_xe_hpg && intel_xe_hpg_wave_wide_bypass(h) {
        return None;
    }
    // NS3-51: When Intel Arc Wave=NONE Group64 lowering is active, route the 4 Intel
    // `Rule::LanePairs` Group64 overrides through `widen()`/`Wave=NONE` instead of pairing.
    if intel_wave_none
        && matches!(
            h,
            0x2889_c213_28c6_9e58
                | 0x55d2_bce9_1ec9_abcc
                | 0xd3e5_b737_ea7c_c150
                | 0xf8f7_1293_0c60_6707
        )
    {
        return Some(Rule::WaveWide);
    }
    WHOLE.iter().find(|e| e.0 == h).map(|e| e.1)
}

/// [`rules_for`] of a program no table names.
pub const NO_RULES: [u8; 32] = [0; 32];

/// The rules by hash that apply to the program in `container`, as one digest of their values
/// (not of their source text, so that a comment or the order of a table's entries changes
/// nothing): what each lookup above gives for it, the same lookups [`super::translate`]
/// consults, and the [`super::sites`] entry ([`super::sites::feed`]), each in a canonical
/// encoding behind a tag of its own; [`NO_RULES`] when none applies. The shader cache keys
/// each translation on it (`larp-gpu` `shader_cache`), and the tables' data files
/// (`by_hash/`, `sites/`) are not among the translator's sources ([`crate::sources`]): an
/// entry edited, added or removed changes the key of the programs it applies to and of no
/// other. What an entry's fields mean is this file's and the lowering's code, which are.
pub fn rules_for(container: &[u8]) -> [u8; 32] {
    let own = rules_for_host(container);
    if !(super::lower::host_runs_wave64() && !super::host_uses_wave32()) {
        return own;
    }
    let forced = super::lower::with_forced_wave32(|| rules_for_host(container));
    if forced == own {
        return own;
    }
    let mut both = blake3::Hasher::new();
    both.update(&own);
    both.update(&forced);
    *both.finalize().as_bytes()
}

fn rules_for_host(container: &[u8]) -> [u8; 32] {
    let Ok(c) = Container::parse(container) else {
        return NO_RULES;
    };
    let h = hash(&c);
    let r = rules(&c);
    // [`CODE`], by the code of the program `translate` builds from
    // (`NativeProgram::patched_code`), on this host
    let program = super::translated_program(&c).ok();
    rules_for_with_phone(h, c.raw, r, program.as_ref(), None, 0)
}

fn rules_for_with_phone(
    h: u64,
    raw: &[u8],
    r: Rules,
    program: Option<&crate::NativeProgram>,
    _phone_key: Option<(usize, u64)>,
    _phone_k: u32,
) -> [u8; 32] {
    let mut f = Feed(blake3::Hasher::new());
    let mut any = false;
    if true {
        for rule in program.iter().flat_map(|p| code_rules(&p.code)) {
            let Code { len, fnv, from, to, words, every_host } = rule;
            f.u64(1);
            f.usize(*len);
            f.u64(*fnv);
            f.usize(*from);
            f.usize(*to);
            f.list(words, |f, &w| f.u32(w));
            f.bool(*every_host);
            any = true;
        }
        // [`RAYS`] (`LARP_GLASS_RAYS`, tag 18)
        for Change { at, was, now } in program.iter().flat_map(|p| program_changes(&p.code)) {
            f.u64(18);
            f.usize(*at);
            f.list(was, |f, &w| f.u32(w));
            f.list(now, |f, &w| f.u32(w));
            any = true;
        }
    }
    // [`TABLE`], by the code's key
    if r != Rules::default() {
        let Rules { swizzle_exec, unread } = r;
        f.u64(2);
        f.bool(swizzle_exec);
        f.list(unread, |f, u| {
            let Unread { join, from, regs } = u;
            f.usize(*join);
            f.usize(*from);
            f.list(regs, |f, &r| f.reg(r));
        });
        any = true;
    }
    // [`WHOLE`]
    if let Some(rule) = rule_of(h) {
        f.u64(3);
        f.u64(match rule {
            Rule::WaveWide => 0,
            Rule::LanePairs => 1,
            Rule::ConsoleBranches => 2,
            Rule::WaveWideMade => 3,
            Rule::LocalWaves => 4,
        });
        any = true;
    }
    // the lowering lists
    let l = lowering_for(h, raw);
    if l != Lowering::default() {
        let Lowering {
            alike,
            halves,
            batch,
            counted,
            chosen_samplers,
            own_barriers,
            ordered_views,
            exchanged_adds,
            rounded_point_samples,
            bounded_scalar_reads,
            local_wave_body,
            reflections,
            cascade_tiles,
            fma_split,
            lamp_profile,
            local_visibility,
            splice,
            fast_math_denied,
            shadow_atlas,
            finite_decal,
            fenced_meetings,
            uint_image,
            typed_counts,
        } = l;
        f.u64(4);
        for on in [alike, halves, batch, counted, chosen_samplers] {
            f.bool(on);
        }
        match own_barriers {
            None => f.u64(0),
            Some(dwords) => {
                f.u64(1);
                f.u32(dwords);
            }
        }
        f.bool(ordered_views);
        f.bool(exchanged_adds);
        if rounded_point_samples {
            f.u64(9);
        }
        if bounded_scalar_reads {
            f.u64(10);
        }
        if let Some(kind) = cascade_tiles {
            f.u64(11);
            f.u64(match kind {
                super::cascade_tiles::Kind::TileList => 0,
                super::cascade_tiles::Kind::Cascade => 1,
            });
        }
        if fma_split {
            f.u64(12);
        }
        if let Some((from, to)) = local_wave_body {
            f.u64(13);
            f.usize(from);
            f.usize(to);
        }
        if let Some(part) = reflections {
            f.u64(14);
            f.0.update(format!("{part:?}").as_bytes());
            if let Some(i) = reflected(h) {
                f.0.update(format!("{:x?}", REFLECTED[i].words).as_bytes());
            }
        }
        if let Some(byte) = lamp_profile {
            f.u64(LAMP_PROFILES_TAG);
            f.usize(byte);
        }
        if let Some(byte) = local_visibility {
            f.u64(LOCAL_VISIBILITY_TAG);
            f.usize(byte);
        }
        if splice.is_some() {
            f.u64(DIFFUSE_GUARD_TAG);
            f.bytes(super::diffuse_guard::DIGEST_SOURCE.as_bytes());
        }
        if fast_math_denied {
            f.u64(FAST_MATH_DENY_TAG);
        }
        if shadow_atlas {
            f.u64(SHADOW_ATLAS_LINEAR_IR_TAG);
        }
        if let Some(decal) = finite_decal {
            f.u64(FINITE_DECALS_TAG);
            f.u64(match decal {
                FiniteDecal::Roots => 0,
                FiniteDecal::RootsAndReciprocals => 1,
            });
        }
        if fenced_meetings {
            f.u64(FENCED_MEETINGS_TAG);
        }
        if let Some((user_data, dword)) = uint_image {
            f.u64(UINT_IMAGE_TAG);
            f.u64(u64::from(user_data));
            f.u32(dword);
        }
        if typed_counts {
            f.u64(TYPED_COUNTS_TAG);
        }
        any = true;
    }
    if contact_shadows::matches_hash(h) && contact_shadows::skip_march() {
        f.u64(CONTACT_SHADOWS_SKIP_TAG);
        any = true;
    }
    if young_light::matches_hash(h) && young_light::matches_program(program) {
        f.u64(YOUNG_LIGHT_TAG);
        any = true;
    }
    if rim_reflections::matches_hash(h) && rim_reflections::matches_program(program) {
        f.u64(RIM_REFL_TAG);
        any = true;
    }
    if whole_places_of(h) {
        f.u64(WHOLE_PLACES_TAG);
        any = true;
    }
    // (tag 66) `WHOLE_RECORDS` (`W23D-4(a)`): all 29 pure-IR ray-record compute shaders
    if WHOLE_RECORDS_NATIVE_HASHES.contains(&h)
        || program
            .as_ref()
            .is_some_and(|p| WHOLE_RECORDS.contains(&(p.code.len(), code_key(&p.code))))
    {
        f.u64(WHOLE_RECORDS_TAG);
        any = true;
    }
    // (tag 67) `PYRAMID_4X3` (`W23D-7(a)`): ultrawide 4x3 depth pyramid detour
    if pyramid_4x3::enabled()
        && program
            .as_ref()
            .is_some_and(|p| pyramid_4x3::find(p.code.len(), code_key(&p.code)).is_some())
    {
        f.u64(PYRAMID_4X3_TAG);
        any = true;
    }
    // (tag 68) `PENGVIN_RDNA2` (`W22D-5`): 4 pure console RDNA2 bytecode patches
    if let Some((pid, bias)) = program.as_ref().and_then(|p| pengvin_rdna2::match_tag(&p.code)) {
        f.u64(PENGVIN_RDNA2_TAG);
        f.u32(pid);
        f.u32(bias as i32 as u32);
        any = true;
    }
    // (tag 69) `WEAVE_LANES` (`W22D-2`): NVIDIA-only multi-lane mesh interleaving
    let ms = program.as_ref().is_none_or(|p| {
        p.stage == crate::HwStage::Ms || matches!(p.io, crate::native::StageIo::Ms(_))
    });
    if ms {
        let lanes = lanes_in_one(h);
        if lanes > 1 {
            f.u64(WEAVE_LANES_TAG);
            f.usize(lanes);
            any = true;
        }
    }
    if idle_lds_reads_of(h) {
        f.u64(5);
        any = true;
    }
    if stripped_gone_of(h) {
        f.u64(6);
        any = true;
    } else if gone_all()
        && super::host_uses_wave32()
        && program.as_ref().is_none_or(|p| p.stage == crate::HwStage::Cs && p.wave64)
    {
        f.u64(10);
        any = true;
    }
    // (tag 7)
    let sited = super::sites::feed(h, &mut f);
    any |= sited;
    // (tag 9) AMD-only per-hash opt pass mask
    if let Some(mask) = opt_passes_of(h) {
        f.u64(9);
        f.u32(mask);
        any = true;
    }
    // (tag 11) per-shader OptProfile override (`by_hash/profiles.rs` / `LARP_SHADER_PROFILES`)
    let prof = opt_profile_of(h);
    if prof != OptProfile::Auto {
        f.u64(11);
        f.u64(prof.tag());
        any = true;
    }
    // (tag 12) unified 16x16 `REFLECTION_CACHE` (`W23D-5(d)`, all 5 variants / 4,608 B LDS)
    if program
        .as_ref()
        .is_some_and(|p| is_ultra_gi_temporal_resolve(p.code.len(), code_key(&p.code)))
    {
        f.u64(12);
        f.u32(REFLECTION_CACHE_BYTES);
        any = true;
    }
    // (tag 15) `LARP_VIEW_BASES`: record base + optional LDG.128 neighbor coalescing
    let (vb_run, vb_join) = view_bases_for(h);
    if vb_run {
        f.u64(15);
        f.bool(vb_join);
        any = true;
    }
    // (tag 21) `CS_TemporalResolve2_Water` fallback ray-ID check
    any |= feed_water_fallback(&mut f, h);
    // (tag 22) `IDLE_RAW_LOADS` (`e07a678d`)
    if idle_raw_loads_of(h) {
        f.u64(22);
        any = true;
    }
    // (tag 23 / 24) `tune_table`: per-hash `ShaderTuneVec` (`Cache: PARTIAL`)
    if let Some(tv) = tune_table::tune_for(h) {
        f.u64(23);
        tv.feed(&mut f);
        any = true;
    }
    if let Some(ov) = tune_table::override_for(h) {
        f.u64(24);
        ov.feed(&mut f);
        any = true;
    }
    // (tags 41..=43) `hdr_join`: HDR-keyed composite/blit/vignette (0 SDR cache impact)
    if let Some(tag) = super::hdr_join::cache_tag(h) {
        f.u64(tag);
        if tag == 41 {
            f.list(super::hdr_join::digest(), |f, &b| f.u64(u64::from(b)));
        }
        any = true;
    }
    // (tag 47) Scoped source digests: changes to each scoped subsystem file invalidate only
    // the shaders that can invoke it (LMB `af6892c` 11 gates + `pairs.rs` for W11D-6
    // + `bvh_lift.rs` and `legacy/*` for V7-A7a + 10 patch-scoped modules for NS3-5.1;
    // `emit/postfx.rs` is fed by `larp-gpu/src/shader_cache.rs::mix_program_tags`).
    {
        let gates = scoped_gates_with_lowering(h, program, sited, &l);
        let scoped_open: Vec<&str> = gates
            .iter()
            .filter(|&&(_, on)| on)
            .map(|&(name, _)| name)
            .collect();
        if !scoped_open.is_empty() {
            f.u64(47);
            f.list(&scoped_open, |f, name| {
                f.bytes(name.as_bytes());
                f.bytes(&lookup_scoped_digest(name));
            });
            any = true;
        }
    }
    // (tag 48) `SOUND_LEGACY_MULS` per-hash exclusion for `LARP_HOST_FLOAT` bit 3
    // (tag 14 is already occupied by `LARP_WAVE_WHOLE=listed` above; W11D+-4a).
    if SOUND_LEGACY_MULS.contains(&h) {
        f.u64(48);
        any = true;
    }
    // (tag 50) `FIRE_LISTS`: 64-round cap for the 7 uncounted entity fire linked-list shaders
    if let Some(rounds) = fire_list_limit_of(h) {
        f.u64(FIRE_LIST_TAG);
        f.u32(rounds);
        any = true;
    }
    // (tag 51) `LOOP_LIMITS`: raised `1 << 14` compute march cap
    if let Some(limit) = loop_limit_of(h) {
        f.u64(LOOP_LIMIT_TAG);
        f.u32(limit);
        any = true;
    }
    // (tag 60) `BOUNDED_LOOPS`: per-header nested loop cap (`W18D-3`, `CS_Visibility` `0x1a8`)
    if let Some((at, rounds)) = bound_of(h) {
        f.u64(BOUNDED_LOOP_TAG);
        f.usize(at);
        f.u32(rounds);
        any = true;
    }
    // (tag 52) `LATCHES_KEPT`: AMD-only unfolded loop latches for the 6 RT reflection V-buffer shaders
    if latches_kept_of(h) {
        f.u64(LATCHES_KEPT_TAG);
        any = true;
    }
    // (tag 54) Pascal-only `without_live_quads` override (`nvgpucomp64.dll` 0x8007000E AV fix)
    if pascal_no_live_quads_of(h) {
        f.u64(PASCAL_NO_LIVE_QUADS_TAG);
        any = true;
    }
    // Wave B2 Blackwell `sm_120` 4K tuning (`sm120_picks`, `use_recompute`).
    // Strictly inactive on non-Blackwell hosts (`HOST_BLACKWELL=false`) and non-listed hashes.
    {
        use super::bitcode::opt::{sm120_picks, use_recompute};
        if let Some(tag) = sm120_picks::Pick::of(h).tag() {
            f.u64(tag);
            any = true;
        }
        let ps = program.as_ref().is_none_or(|p| {
            p.stage == crate::HwStage::Ps || matches!(p.io, crate::native::StageIo::Ps { .. })
        });
        if ps
            && let Some(cfg) = use_recompute::recompute_config(h)
        {
            f.u64(USE_RECOMPUTE_TAG);
            f.bool(cfg.loads);
            f.usize(cfg.max_nodes);
            f.usize(cfg.max_sites);
            f.usize(cfg.min_cross);
            f.usize(cfg.hot);
            any = true;
        }
    }
    // (tag 65) `ROAD_MATERIAL` (`d4f7cbbbf181e452`) native normal-map `sampleGrad` bias undo
    // when `LARP_SAMPLER_SECONDARY_BIAS=1` (retires 4,986-LOC `d4f7cbbbf181e452.pixel.hlsl`).
    if h == 0xd4f7_cbbb_f181_e452 && super::bitcode::opt::sample_grad_bias::enabled() {
        f.u64(ROAD_SAMPLE_GRAD_BIAS_TAG);
        f.u32(super::shader::view_heap_limit());
        f.u32(super::shader::heap_view_slot());
        any = true;
    }
    any |= w3_light_atlas_ptfx::feed_digest(h, &mut f);
    any |= raw_sites::feed_rr_raw(h, &mut f);
    any |= w3_shadow_cascades_191e::feed_digest(&mut f, program);
    if any { *f.0.finalize().as_bytes() } else { NO_RULES }
}

/// Single-program hash constants for patch-scoped modules whose constants are private
/// to their own modules (`lower::reflection_color` / `emit::tile_balance`); verified
/// against the source text by unit test in this module.
const PROBE_RESOLVE_HASH: u64 = 0x34fb_51b8_a031_2e82;
const TILE_BALANCE_HASH: u64 = 0x7b2c_3c1d_b229_8f44;

fn tile_balance_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_TILE_BALANCE_CLAMP").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_SCOPED_DIGEST_OVERRIDE: std::cell::Cell<Option<(&'static str, [u8; 32])>> =
        const { std::cell::Cell::new(None) };
}

fn lookup_scoped_digest(name: &str) -> [u8; 32] {
    #[cfg(test)]
    if let Some((target, digest)) = TEST_SCOPED_DIGEST_OVERRIDE.get()
        && target == name
    {
        return digest;
    }
    crate::scoped_digest(name).unwrap_or([0xff; 32])
}

/// Evaluates the per-shader scoped-source digest gates for tag 47.
///
/// Kept in one array so the unit test in `emit/mod.rs` verifies 1-to-1 parity with
/// `crate::SCOPED_DIGESTS` (`build.rs::SCOPED_SOURCES`).
fn scoped_gates_with_lowering(
    h: u64,
    program: Option<&crate::NativeProgram>,
    sited: bool,
    l: &Lowering,
) -> [(&'static str, bool); 49] {
    scoped_gates_eval(
        h,
        program,
        sited,
        l,
        super::bitcode::opt::scene_opt_enabled(),
        tile_balance_enabled(),
    )
}

fn scoped_gates_eval(
    h: u64,
    program: Option<&crate::NativeProgram>,
    sited: bool,
    l: &Lowering,
    scene_opt_on: bool,
    tile_balance_on: bool,
) -> [(&'static str, bool); 49] {
    let all = program.is_none() || sited;
    let ms = program.as_ref().is_none_or(|p| {
        p.stage == crate::HwStage::Ms || matches!(p.io, crate::native::StageIo::Ms(_))
    });
    let ps = program.as_ref().is_none_or(|p| {
        p.stage == crate::HwStage::Ps || matches!(p.io, crate::native::StageIo::Ps { .. })
    });
    let vs = program.as_ref().is_none_or(|p| {
        p.stage == crate::HwStage::Vs || matches!(p.io, crate::native::StageIo::Vs { .. })
    });
    let cs = program.as_ref().is_none_or(|p| {
        p.stage == crate::HwStage::Cs || matches!(p.io, crate::native::StageIo::Cs(_))
    });
    let cs64 = program
        .as_ref()
        .is_none_or(|p| matches!(p.io, crate::native::StageIo::Cs(_)) && p.wave64);
    let wave32_cs64 =
        cs64 && (super::lower::host_max_wave() == 0 || super::lower::host_uses_wave32());
    let features = program.as_ref().map_or(crate::gfx10::Features::ALL, |p| {
        crate::gfx10::scan_features(&p.code)
    });
    let needs_pairs = all
        || (wave32_cs64
            && (rule_of(h) == Some(Rule::LanePairs)
                || (program.is_some_and(super::one_console_wave)
                    && (features.backward_branch || features.multi_returning_lds_atomics))));
    let bvh_lift_on = super::bvh_lift::auto_lift_mode() != super::bvh_lift::LiftMode::Off;
    let legacy_mesh = super::legacy::mesh_emul();
    let legacy_bary = super::legacy::bary_compat();
    let legacy_bary_exact = legacy_bary && super::legacy::bary_exact();
    let legacy_no_16bit = super::legacy::no_native_16bit();
    let legacy_no_rt = super::legacy::no_rt_miss();
    let b2_picks =
        super::bitcode::opt::sm120_picks::Pick::of(h) != super::bitcode::opt::sm120_picks::Pick::Stock;
    let b2_recompute = ps && super::bitcode::opt::use_recompute::recompute_config(h).is_some();
    let b2_recompute_measured = ps && super::bitcode::opt::use_recompute::uses_measured(h);
    [
        (
            "emit/hdr_join.rs",
            all || super::hdr_join::needs_layer_constants(h)
                || super::hdr_join::finite_composite(h),
        ),
        ("emit/join.rs", all || super::hdr_join::cache_tag(h) == Some(41)),
        ("emit/alike.rs", all || l.alike || wave32_cs64),
        ("emit/atlas.rs", l.shadow_atlas),
        (
            "emit/bitcode/heap_views.rs",
            cs && super::lower::host_nvidia()
                && super::bitcode::heap_views::views_from_table(h),
        ),
        ("emit/bitcode/mesh_fold.rs", all || ms),
        ("emit/bitcode/mesh_once.rs", ms && super::lower::host_amd()),
        (
            "emit/bitcode/opt/field_rows.rs",
            super::lower::host_nvidia() && super::lower::host_max_wave() <= 32,
        ),
        (
            "emit/bitcode/opt/foliage_mesh.rs",
            scene_opt_on && super::bitcode::opt::foliage_mesh::applies(h),
        ),
        ("emit/bitcode/opt/mesh_fold_v2.rs", all || ms),
        ("emit/bitcode/opt/quad_reads.rs", ps),
        (
            "emit/bitcode/opt/scene.rs",
            scene_opt_on && h == super::bitcode::opt::scene::COMPOSITE,
        ),
        ("emit/bitcode/opt/sm120_picks.rs", b2_picks),
        ("emit/bitcode/opt/use_recompute.rs", b2_recompute),
        ("emit/bitcode/opt/use_recompute/measured.rs", b2_recompute_measured),
        ("emit/bitcode/pack.rs", cs && super::pack_compute_groups() > 1),
        ("emit/bitcode/pairs.rs", needs_pairs),
        ("emit/by_hash/contact_shadows.rs", contact_shadows::matches_program(program)),
        ("emit/by_hash/lens.rs", lens::matches_scoped(h, program)),
        ("emit/by_hash/reflected_leaves.rs", reflected_leaves::matches_program(program)),
        ("emit/by_hash/rim_reflections.rs", rim_reflections::matches_program(program)),
        ("emit/by_hash/sample_grad_bias.rs", h == 0xd4f7_cbbb_f181_e452),
        ("emit/by_hash/sun_cull.rs", sun_cull::matches_program(program)),
        ("emit/by_hash/young_light.rs", young_light::matches_program(program)),
        ("emit/cascade_tiles.rs", l.cascade_tiles.is_some() || l.fma_split),
        ("emit/diffuse_guard.rs", l.splice.is_some()),
        ("emit/exchanges.rs", all || wave32_cs64),
        ("emit/intersect.rs", all || features.bvh),
        ("emit/lamp_profiles.rs", l.lamp_profile.is_some()),
        ("emit/local_visibility.rs", l.local_visibility.is_some()),
        ("emit/lower/perm.rs", all || features.perm_or_movrel),
        ("emit/lower/prefix.rs", cs),
        ("emit/lower/reflection_color.rs", cs && h == PROBE_RESOLVE_HASH),
        ("emit/lower/reflections.rs", l.reflections.is_some()),
        ("emit/lower/rr_raw.rs", all || raw_sites::rr_raw(h)),
        ("emit/own_bits.rs", all || cs64),
        // Fed in `larp-gpu/src/shader_cache.rs::mix_program_tags` whenever `applied.any()`
        // (rules_for does not receive per-session `postfx::Strips`).
        ("emit/postfx.rs", false),
        ("emit/rayquery.rs", all),
        ("emit/rect_vs.rs", super::rect_vs::is_zero_gs_rect_vs(h)),
        ("emit/shadow_lit.rs", l.shadow_atlas),
        ("emit/sites.rs", all),
        ("emit/t2_depth_upscale.rs", super::t2_depth_upscale::is_cs_depth_upscale(h)),
        ("emit/tile_balance.rs", tile_balance_on && h == TILE_BALANCE_HASH),
        ("emit/w3_ray_bin_offsets.rs", super::w3_ray_bin_offsets::is_cs_ray_bin_offsets(h)),
        // `V7-A7a`: `bvh_lift.rs` and `legacy/*` isolated to their active regimes/stages so
        // unrelated legacy edits never invalidate modern RTX/RDNA2+/Arc shaders.
        ("emit/bvh_lift.rs", all || (features.bvh && bvh_lift_on)),
        (
            "emit/legacy/bary.rs",
            legacy_bary
                && (ps || (ms && legacy_mesh && legacy_bary_exact) || (vs && legacy_bary_exact)),
        ),
        ("emit/legacy/mesh_corner.rs", legacy_mesh && ms),
        ("emit/legacy/mesh_expand.rs", legacy_mesh && ms),
        (
            "emit/legacy/mod.rs",
            legacy_no_16bit
                || (legacy_mesh && ms)
                || (legacy_bary && (ps || (vs && legacy_bary_exact)))
                || (legacy_no_rt && (all || features.bvh)),
        ),
    ]
}

#[cfg(test)]
fn scoped_gates(
    h: u64,
    program: Option<&crate::NativeProgram>,
    sited: bool,
    alike: bool,
) -> [(&'static str, bool); 49] {
    let mut l = lowering_for(h, &[]);
    l.alike = alike;
    scoped_gates_with_lowering(h, program, sited, &l)
}

#[cfg(test)]
pub(crate) fn scoped_gate_names() -> Vec<&'static str> {
    scoped_gates(0, None, false, false)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

#[cfg(test)]
pub(crate) fn scoped_gates_for_test(
    h: u64,
    program: Option<&crate::NativeProgram>,
    sited: bool,
    alike: bool,
) -> [(&'static str, bool); 49] {
    scoped_gates(h, program, sited, alike)
}

// Tombstone (NS3-4.4 Bucket 4): retired dead default-OFF `LARP_RECOMPILE` (19-hash Mangrove
// `RECOMPILE_BEST` table) and `LARP_WAVE_WHOLE` (12-hash `WAVE_WHOLE_LISTED` table).
// Stubs kept const-0 until `opt.rs` drops its call sites in W5-1.
pub(crate) const BEST_LOAD_SPEC: u8 = 1;
pub(crate) const BEST_LOOP_READ: u8 = 2;
pub(crate) const BEST_MEETINGS: u8 = 4;

#[inline]
pub(crate) const fn recompile_best_current() -> u8 {
    0
}

/// `LARP_VIEW_BASES`: `1`/`joins` (default since Wave C: bases + LDG.128 coalescing on NVIDIA), `bases`, `0`/`off`.
pub(crate) fn view_bases_for(_h: u64) -> (bool, bool) {
    static MODE: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_VIEW_BASES") else {
            return (true, !super::lower::host_amd());
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => (false, false),
            "bases" => (true, false),
            "" | "1" | "on" | "true" | "joins" => (true, !super::lower::host_amd()),
            _ => (true, !super::lower::host_amd()),
        }
    })
}

pub(crate) fn view_bases_current() -> (bool, bool) {
    view_bases_for(current_hash())
}

/// The encoding [`rules_for`] digests: every number as 8 bytes little-endian, a list with its
/// length first, a choice by a number of its own.
pub(super) struct Feed(pub(super) blake3::Hasher);

impl Feed {
    pub(super) fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }

    pub(super) fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.u64(u64::from(v));
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.u64(u64::from(v));
    }

    pub(super) fn bool(&mut self, v: bool) {
        self.u64(u64::from(v));
    }

    pub(super) fn reg(&mut self, r: Reg) {
        match r {
            Reg::S(n) => {
                self.u64(0);
                self.u8(n);
            }
            Reg::Scc => self.u64(1),
            Reg::V(n) => {
                self.u64(2);
                self.u8(n);
            }
            Reg::ModeIeee => self.u64(3),
        }
    }

    pub(super) fn list<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.usize(items.len());
        for item in items {
            each(self, item);
        }
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        self.usize(bytes.len());
        self.0.update(bytes);
    }
}

#[cfg(test)]
mod loops_open_tests {
    use super::*;

    /// The nine tiled shadow programs that leave the cautious stall guard out.
    const SHADOWS: [u64; 9] = [
        0xd7db57731ada919b,
        0xb4b0427232707598,
        0xabd7a22106898c66,
        0xf133e35efed2a48a,
        0x20b78ee12ecdb57d,
        0xce79e9eba7ae0348,
        0xfa0bd10a35bfef3c,
        0x922e1d0ee1e19a85,
        0xbe6ce5d849d51127,
    ];

    /// CS_TV_Tiled, the water program the cautious guard was written for.
    const WATER: u64 = 0x5dc3b25986622949;

    #[test]
    fn the_table_holds_the_nine_shadow_programs_and_nothing_else() {
        let mut table = LOOPS_OPEN.to_vec();
        table.sort_unstable();
        let mut shadows = SHADOWS.to_vec();
        shadows.sort_unstable();
        assert_eq!(table, shadows);
    }

    #[test]
    fn every_shadow_program_is_also_stripped_gone() {
        // The table only narrows STRIPPED_GONE: a program outside it never reaches the guard.
        for h in SHADOWS {
            assert!(stripped_gone_of(h), "{h:#018x}");
        }
    }

    #[test]
    fn the_water_program_keeps_the_cautious_guard() {
        // It is stripped like the shadows, so only this table keeps the guard on for it.
        assert!(stripped_gone_of(WATER));
        assert!(!LOOPS_OPEN.contains(&WATER));
    }

    #[test]
    fn tables_name_each_program_once() {
        let profiles: Vec<u64> = PROFILE_GROUPS
            .iter()
            .flat_map(|&(_, hashes)| hashes.iter().copied())
            .collect();
        assert_eq!(profiles.len(), 97);
        let tables: [(&str, Vec<u64>); 21] = [
            ("TABLE", TABLE.iter().map(|e| e.0).collect()),
            ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
            ("OWN_BARRIERS", OWN_BARRIERS.iter().map(|e| e.0).collect()),
            ("IDLE_LDS_READS", IDLE_LDS_READS.to_vec()),
            ("ALIKE", ALIKE.to_vec()),
            ("HALF_WAVE_LDS", HALF_WAVE_LDS.to_vec()),
            ("BATCHED_LANE_READS", BATCHED_LANE_READS.to_vec()),
            ("COUNTED_VIEWS", COUNTED_VIEWS.to_vec()),
            ("CHOSEN_SAMPLERS", CHOSEN_SAMPLERS.to_vec()),
            ("ORDERED_VIEWS", ORDERED_VIEWS.to_vec()),
            ("EXCHANGED_ADDS", EXCHANGED_ADDS.to_vec()),
            ("FENCED_MEETINGS", FENCED_MEETINGS.to_vec()),
            ("WHOLE_PLACES", WHOLE_PLACES.to_vec()),
            ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
            ("SOUND_LEGACY_MULS", SOUND_LEGACY_MULS.to_vec()),
            ("LOOPS_OPEN", LOOPS_OPEN.to_vec()),
            ("FIRE_LISTS", FIRE_LISTS.to_vec()),
            ("LOOP_LIMITS", LOOP_LIMITS.iter().map(|e| e.0).collect()),
            ("CT_B5_PARTICLE_LISTS", CT_B5_PARTICLE_LISTS.to_vec()),
            ("LATCHES_KEPT", LATCHES_KEPT.to_vec()),
            ("PROFILES", profiles),
        ];
        for (name, table) in tables {
            let mut seen = std::collections::HashSet::new();
            let twice: Vec<String> = table
                .iter()
                .filter(|&&h| !seen.insert(h))
                .map(|h| format!("{h:016x}"))
                .collect();
            assert!(twice.is_empty(), "{name} names {twice:?} more than once");
        }
    }
}

#[cfg(test)]
mod tiled_shadow_tests {
    use super::stripped_gone_of;

    #[test]
    fn tiled_shadows_keep_distinct_routes_and_guarded_fallbacks() {
        let paired = [
            0xab5455fc6abb804f, 0x31d703207b51549a, 0x1d44a723bdebbf27,
            0x65de113e23fa4fdd, 0x466ec41d3f9d24c0, 0x56f3bf2d9388e5a7,
            0x240cb516c1af0bc3, 0xb4b0427232707598, 0xabd7a22106898c66,
            0xd7db57731ada919b, 0x804b342cb4b9d1e9, // existing MiscCB route
        ];
        for h in paired {
            assert_eq!(super::rule_of(h), Some(super::Rule::LanePairs), "{h:016x}");
            assert!(stripped_gone_of(h), "missing guarded fallback: {h:016x}");
        }
        // The six #432 tiled sun-shadow writers pair on NVIDIA Wave32, stay None on AMD Wave64,
        // keep guarded stripped_gone fallbacks, and are never shadowed by tune_table.wave_mode.
        for h in [
            0xf133e35efed2a48a,
            0x20b78ee12ecdb57d,
            0xce79e9eba7ae0348,
            0xfa0bd10a35bfef3c,
            0x922e1d0ee1e19a85,
            0xbe6ce5d849d51127,
        ] {
            assert_eq!(
                super::tune_table::tune_for(h).and_then(|tv| tv.wave_mode),
                None,
                "tune_table wave_mode must not shadow {h:016x}"
            );
            assert_eq!(
                super::rule_for_host_with_intel(h, true, false, false),
                Some(super::Rule::LanePairs),
                "NV Wave32 must pair {h:016x}"
            );
            assert_eq!(
                super::rule_for_host_with_intel(h, false, false, false),
                None,
                "AMD Wave64 must stay None for {h:016x}"
            );
            assert!(stripped_gone_of(h), "missing guarded form: {h:016x}");
        }
        assert_eq!(super::rule_of(0x191ecaed66eea3b1), None);
        assert!(stripped_gone_of(0x191ecaed66eea3b1));
    }

    #[test]
    fn typed_counts_is_sorted_and_scoped_to_29_hashes() {
        assert_eq!(super::TYPED_COUNTS.len(), 29);
        assert!(super::TYPED_COUNTS.windows(2).all(|w| w[0] < w[1]), "TYPED_COUNTS must be strictly sorted");
        let first = super::TYPED_COUNTS[0];
        let neighbor = first + 1;
        for &h in &super::TYPED_COUNTS {
            assert!(super::lowering_for(h, &[]).typed_counts, "missing typed_counts: {h:016x}");
        }
        assert!(!super::lowering_for(neighbor, &[]).typed_counts, "unexpected leak: {neighbor:016x}");
        let r_on = super::rules_for_with_phone(first, &[], super::Rules::default(), None, None, 0);
        let r_off = super::rules_for_with_phone(neighbor, &[], super::Rules::default(), None, None, 0);
        assert_ne!(r_on, r_off);
    }
}

#[cfg(test)]
mod w9d_phase3a_by_hash_tests {
    use super::*;

    #[test]
    fn local_wave_body_names_the_three_shadow_mask_programs_only() {
        let expected = [
            (0x0a5ecfee6b79e13b, 0x1138, 0x7040),
            (0xbc76_c37f_9fa3_672b, 0x1108, 0x7010),
            (0x12b0_005a_30bc_18a9, 0x12a0, 0x6fb0),
        ];
        assert_eq!(LOCAL_WAVE_BODY.len(), expected.len());
        for (h, from, to) in expected {
            assert!(from < to && from % 4 == 0 && to % 4 == 0, "{h:016x}");
            assert_eq!(rule_of(h), Some(Rule::WaveWide), "{h:016x}");
            assert_eq!(lowering_for(h, &[]).local_wave_body, Some((from, to)), "{h:016x}");
        }
        assert_eq!(lowering_for(0x0a5ecfee6b79e13c, &[]).local_wave_body, None);
    }

    #[test]
    fn runaway_wave32_programs_take_lane_pairs() {
        for h in [0xe4a9_f58e_3acf_cf7b, 0x1f1f_bd86_759b_3da2] {
            assert_eq!(rule_of(h), Some(Rule::LanePairs), "{h:016x}");
        }
        // NS3-5.1 Wave 3: `2561af9577c47289` lowered barrier-free via `w3_light_atlas_ptfx`
        // (unstripped wave-local waves, eliminating `LanePairs` 2x explosion & `0x3978` runaway loop).
        assert_eq!(big5::with_big5_rule_fix(true, || rule_of(0x2561_af95_77c4_7289)), None);
        assert_eq!(big5::with_big5_rule_fix(false, || rule_of(0x2561_af95_77c4_7289)), None);
        assert!(stripped_gone_of(0x1f1f_bd86_759b_3da2));
    }

    #[test]
    fn shadow_atlas_linear_words_decode_cleanly() {
        assert_eq!(SHADOW_ATLAS_LINEAR.len(), 4);
        for c in SHADOW_ATLAS_LINEAR {
            assert_eq!(c.words.len() * 4, c.to - c.from);
            assert!(c.every_host);
        }
    }

    #[test]
    fn shadow_atlas_linear_ir_and_finite_decals_gate_exact_hashes() {
        assert_eq!(SHADOW_ATLAS_LINEAR_IR.len(), 7);
        for &h in SHADOW_ATLAS_LINEAR_IR {
            assert!(lowering_for(h, &[]).shadow_atlas, "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "{h:016x}"
            );
        }
        assert!(!lowering_for(0x002e_93a6_cc2a_a354, &[]).shadow_atlas);

        assert_eq!(
            lowering_for(0xb968_8048_2a17_f632, &[]).finite_decal,
            Some(FiniteDecal::Roots)
        );
        assert_eq!(
            lowering_for(0xc418_3d3c_bee2_8e8e, &[]).finite_decal,
            Some(FiniteDecal::RootsAndReciprocals)
        );
        assert_eq!(lowering_for(0x1f1f_bd86_759b_3da2, &[]).finite_decal, None);
        for &(h, _) in FINITE_DECALS {
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "{h:016x}"
            );
        }
    }

    #[test]
    fn fenced_meetings_uint_image_and_whole_places_gate_exact_hashes() {
        assert_eq!(FENCED_MEETINGS.len(), 6);
        for &h in FENCED_MEETINGS {
            let l = lowering_for(h, &[]);
            assert!(l.fenced_meetings, "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "{h:016x}"
            );
        }
        assert!(!lowering_for(0x1c4b_3c05_47e3_e6fb, &[]).fenced_meetings);

        assert_eq!(lowering_for(0x6daa_3425_0391_4b24, &[]).uint_image, Some((4, 0)));
        assert_eq!(lowering_for(0x2dc3_0032_8b06_cea3, &[]).uint_image, Some((4, 8)));
        assert_eq!(lowering_for(0x6daa_3425_0391_4b25, &[]).uint_image, None);
        for h in [0x6daa_3425_0391_4b24, 0x2dc3_0032_8b06_cea3] {
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "{h:016x}"
            );
        }

        assert_eq!(WHOLE_PLACES.len(), 25);
        for &h in WHOLE_PLACES {
            assert!(whole_places_of(h), "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "{h:016x}"
            );
        }
        assert!(!whole_places_of(0x0494_59e0_c78e_0d51));
    }

    #[test]
    fn glass_rays_changes_match_and_verify_lengths() {
        assert_eq!(
            [" all", "Spread", "1", "0", ""].map(parse_rays),
            [Some(0), Some(1), None, None, None]
        );
        for r in &RAYS {
            for (mode, changes) in r.forms.iter().enumerate() {
                let mut code = vec![0u8; r.len];
                for c in *changes {
                    for (i, w) in c.was.iter().enumerate() {
                        code[c.at + 4 * i..][..4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                assert!(holds(&code, changes), "{} {mode}", r.hash);
                code[changes[0].at] ^= 1;
                assert!(!holds(&code, changes), "{} {mode}", r.hash);
            }
        }
    }
}

#[cfg(test)]
mod phone_tests {
    use super::*;

    #[test]
    fn phone_screen_patch_is_retired_for_gh89() {
        const PHONE_HASH: u64 = 0x909d_7b7a_f414_d9e0;
        const PHONE_LEN: usize = 7040;
        const PHONE_FNV: u64 = 0x9d88_3fda_e7bb_eed0;
        let base = rules_for_with_phone(PHONE_HASH, &[], Rules::default(), None, None, 0);
        for k in [0u32, 1, 2, 4] {
            assert_eq!(
                rules_for_with_phone(PHONE_HASH, &[], Rules::default(), None, Some((PHONE_LEN, PHONE_FNV)), k),
                base,
                "GH #89 regression: 909d7b7af414d9e0 rules must remain unpatched for k={k}"
            );
        }
        let mut buf = vec![0u8; PHONE_LEN];
        replace_code(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));
    }
}

#[cfg(test)]
mod w12d3_by_hash_tests {
    use super::*;

    /// Wave 12 §5 #4 anti-pattern rail (`46-ravana 932bfd33`): these 7 widened compute shaders
    /// produce corrupt GPU bytes if lowered with `Rule::LanePairs` and MUST NEVER be paired.
    const EXCLUDED_LANE_PAIRS: [u64; 7] = [
        0x2e92_491c_2ae5_472b, // firevbuffer:CS_EntityFireResolve_Scalarized
        0xda90_3250_b26c_2b55, // firevbuffer_emissive:CS_EntityFireResolve_Scalarized
        0x926c_46ba_b3b8_6bd6, // submerged water
        0xa90b_4f95_3443_a7f4, // liquid trail decal spawn 1
        0xec19_b58c_520a_dd6c, // liquid trail decal spawn 2
        0x13fe_788a_3c12_362f, // liquid trail decal spawn 3
        0x6d0d_87c9_4738_9c8d, // liquid trail decal spawn 4
    ];

    #[test]
    fn excluded_widened_compute_shaders_never_get_lane_pairs() {
        for h in EXCLUDED_LANE_PAIRS {
            assert_ne!(rule_for_host(h, true), Some(Rule::LanePairs), "NVIDIA {h:016x}");
            assert_ne!(rule_for_host(h, false), Some(Rule::LanePairs), "non-NVIDIA {h:016x}");
            assert!(
                !WHOLE.iter().any(|&(k, r)| k == h && r == Rule::LanePairs),
                "WHOLE pairs excluded shader {h:016x}"
            );
        }
    }

    #[test]
    fn w12d3_whole_and_idle_lds_rules_match_spec() {
        assert_eq!(rule_of(0xeb9a_057a_81d1_8c42), Some(Rule::LanePairs));
        assert!(idle_lds_reads_of(0xeb9a_057a_81d1_8c42));
        assert_eq!(rule_of(0x4e81_6e1e_f600_ddcf), Some(Rule::LanePairs));
        assert!(idle_lds_reads_of(0x4e81_6e1e_f600_ddcf));
        assert_eq!(rule_of(0x89ed_0b98_1f99_573c), Some(Rule::LanePairs));
        assert_eq!(rule_of(0xc06a_a621_12ff_ba4c), None);
    }

    #[test]
    fn alpha_resolve_sparse_tile_parity_rules_decode_and_recover_all_phases() {
        const ALPHA_LEN: usize = 9728;
        const ALPHA_FNV: u64 = 0x4a91_3b36_d8c4_f41d;
        let rules: Vec<&Code> = CODE
            .iter()
            .filter(|r| r.len == ALPHA_LEN && r.fnv == ALPHA_FNV)
            .collect();
        let offs: Vec<usize> = rules.iter().map(|r| r.from).collect();
        assert_eq!(offs, [0x180, 0x904, 0x928]);
        assert!(
            !offs.contains(&0x224c) && !offs.contains(&0x2320),
            "WL-S01: unclamped-history rules 0x224c/0x2320 must stay removed"
        );

        let expected_names = ["v_cmp_gt_u32", "v_add_nc_u32", "v_cmp_lt_u32"];
        for (rule, want_name) in rules.iter().zip(expected_names) {
            assert!(rule.every_host);
            assert_eq!(rule.words.len() * 4, rule.to - rule.from);
            let bytes: Vec<u8> = rule
                .words
                .iter()
                .copied()
                .chain([0xBF81_0000])
                .flat_map(u32::to_le_bytes)
                .collect();
            let decoded = crate::gfx10::decode(&bytes).unwrap();
            assert_eq!(decoded[0].name(), Some(want_name));
        }

        let word = |at: usize| {
            rules
                .iter()
                .find(|r| r.from == at)
                .unwrap()
                .words
                .last()
                .unwrap()
                & 0xff
        };
        // GFX10 inline integers: 0x80 + n is n, 0xc0 + n is -n.
        let stride_threshold = word(0x180) - 0x80;
        let start = word(0x904) - 0xc0;
        let span = word(0x928) - 0x80;
        let mut recovered = 0usize;
        for mask in 0u32..=0xffff {
            let n = mask.count_ones();
            let coarse = n < stride_threshold;
            let wide = n.wrapping_sub(start) <= span;
            assert_eq!(coarse, n == 0);
            assert_eq!(wide, (1..=8).contains(&n));
            for phase in [0x0505u32, 0x0a0a, 0x5050, 0xa0a0] {
                let original = if n < 5 { mask & phase } else { mask };
                let sampled = if coarse { mask & phase } else { mask };
                assert_eq!(sampled, mask);
                if original == 0 && sampled != 0 {
                    recovered += 1;
                }
            }
        }
        assert_eq!(recovered, 4 * (12 + 66 + 220 + 495));
    }

    #[test]
    fn fire_lists_loop_limits_and_latches_kept_expose_exact_lookups_and_keys() {
        assert_eq!(FIRE_LISTS.len(), 7);
        for &h in FIRE_LISTS {
            assert_eq!(fire_list_limit_of(h), Some(FIRE_LIST_ROUNDS), "{h:016x}");
            assert_eq!(own_loop_limit(h), Some(FIRE_LIST_ROUNDS), "{h:016x}");
            assert_eq!(loop_limit_of(h), None, "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "FIRE_LISTS shader {h:016x} must carry a distinct rules_for digest"
            );
        }
        assert_eq!(LOOP_LIMITS.len(), 2);
        for &(h, lim) in LOOP_LIMITS {
            assert_eq!(lim, 1 << 14);
            assert_eq!(loop_limit_of(h), Some(1 << 14), "{h:016x}");
            assert_eq!(own_loop_limit(h), Some(1 << 14), "{h:016x}");
            assert_eq!(fire_list_limit_of(h), None, "{h:016x}");
        }
        assert_eq!(own_loop_limit(0x1234_5678_9abc_def0), None);

        assert_eq!(LATCHES_KEPT.len(), 6);
        let expected_latches = [
            0x08e5_0a38_1bf0_a55d,
            0x8e5d_070d_8d47_93ea,
            0x41d9_4341_5588_0e8a,
            0x6d7f_e774_5ab9_c6d8,
            0x0fa0_a1fc_b90a_8d21,
            0x381e_f164_94cc_782d,
        ];
        assert_eq!(LATCHES_KEPT, expected_latches);
        // On non-AMD test host, `latches_kept_of` stays off so NVIDIA/Intel cache keys are untouched.
        if !super::super::host_amd() {
            assert!(!LATCHES_KEPT.iter().any(|&h| latches_kept_of(h)));
        }
        // `current_loop_limit` tracks thread-local `enter_hash`.
        assert_eq!(current_loop_limit(), None);
        {
            let _g = enter_hash(FIRE_LISTS[0]);
            assert_eq!(current_loop_limit(), Some(FIRE_LIST_ROUNDS));
        }
        assert_eq!(current_loop_limit(), None);
        // Verify tag 50 / 51 / 52 are mutually distinct and non-zero.
        assert_ne!(
            rules_for_with_phone(LOOP_LIMITS[0].0, &[], Rules::default(), None, None, 0),
            NO_RULES
        );
    }

    #[test]
    fn ct_b5_particle_lists_expose_256_round_cap_and_kill_switch() {
        let prev = TEST_CT_B5_LOOP_CAP.replace(Some(true));
        assert_eq!(CT_B5_PARTICLE_LISTS.len(), 6);
        for &h in CT_B5_PARTICLE_LISTS {
            assert_eq!(ct_b5_loop_cap_of(h), Some(CT_B5_LOOP_ROUNDS), "{h:016x}");
            assert_eq!(loop_limit_of(h), Some(256), "{h:016x}");
            assert_eq!(own_loop_limit(h), Some(256), "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "CT-B5 shader {h:016x} must carry tag 51 digest"
            );
            let _g = enter_hash(h);
            assert_eq!(current_loop_limit(), Some(256), "{h:016x}");
        }
        TEST_CT_B5_LOOP_CAP.set(Some(false));
        for &h in CT_B5_PARTICLE_LISTS {
            assert_eq!(ct_b5_loop_cap_of(h), None, "{h:016x}");
            assert_eq!(loop_limit_of(h), None, "{h:016x}");
            let _g = enter_hash(h);
            assert_eq!(current_loop_limit(), None, "{h:016x}");
        }
        TEST_CT_B5_LOOP_CAP.set(prev);
    }

    #[test]
    fn checkerboard_shadow_helpers_match_exact_site_and_border() {
        assert_eq!(CHECKERBOARD_DEPTH_BORDER_WORD, 509);
        assert_eq!(CHECKERBOARD_DEPTH_BORDER_INF, 0x7c00_7c00);
        assert!(!checkerboard_needs_depth_border());
        assert!(!checkerboard_tile_sync(0x27f0, "ds_read_b32"));
        {
            let _g = enter_hash(CHECKERBOARD_SHADOW_HASH);
            assert!(checkerboard_needs_depth_border());
            assert!(checkerboard_tile_sync(0x27f0, "ds_read_b32"));
            assert!(!checkerboard_tile_sync(0x27ec, "ds_read_b32"));
            assert!(!checkerboard_tile_sync(0x27f0, "ds_write_b32"));
        }
        assert!(!checkerboard_needs_depth_border());
    }

    // Tombstone (NS3-4.4 Bucket 4): deleted `decal_whole_puts_only_console_branches_decal_resolve_first`
    // and `submerged_volume_columns_gates_only_926c46ba` along with dead `LARP_DECAL_WHOLE` and
    // `LARP_SUBMERGED_VOLUME_COLUMNS`.

    #[test]
    fn lamp_profiles_are_scoped_by_program_and_sample() {
        let prev = TEST_LAMP_PROFILES.replace(Some(true));
        let table = super::super::lamp_profiles::LAMP_PROFILES;
        assert_eq!(table.len(), 6);
        for &(id, offset) in table {
            assert_eq!(lowering_for(id, &[]).lamp_profile, Some(offset));
            assert_eq!(lowering_for(id ^ 1, &[]).lamp_profile, None);
            assert_ne!(
                rules_for_with_phone(id, &[], Rules::default(), None, None, 0),
                NO_RULES
            );
        }
        TEST_LAMP_PROFILES.set(Some(false));
        for &(id, _) in table {
            assert_eq!(lowering_for(id, &[]).lamp_profile, None);
        }
        TEST_LAMP_PROFILES.set(prev);
    }

    #[test]
    fn local_visibility_is_scoped_by_program_and_instruction() {
        let prev = TEST_LOCAL_VISIBILITY.replace(Some(true));
        let table = super::super::local_visibility::LOCAL_VISIBILITY;
        assert_eq!(table.len(), 240);
        assert!(table.windows(2).all(|pair| pair[0].0 < pair[1].0));
        for &(id, offset) in table {
            assert_eq!(lowering_for(id, &[]).local_visibility, Some(offset));
            assert_eq!(offset % 4, 0);
        }
        assert_eq!(lowering_for(0, &[]).local_visibility, None);
        TEST_LOCAL_VISIBILITY.set(Some(false));
        assert_eq!(lowering_for(table[0].0, &[]).local_visibility, None);
        TEST_LOCAL_VISIBILITY.set(prev);
    }

    #[test]
    fn diffuse_guard_only_keys_its_own_program() {
        let prev = TEST_DIFFUSE_GUARD.replace(Some(false));
        let h = 0x34fb_51b8_a031_2e82;
        let off = rules_for_with_phone(h, &[], Rules::default(), None, None, 0);
        assert!(lowering_for(h, &[]).splice.is_none());
        TEST_DIFFUSE_GUARD.set(Some(true));
        let on = rules_for_with_phone(h, &[], Rules::default(), None, None, 0);
        assert_eq!(lowering_for(h, &[]).splice.unwrap().uses.len(), 3);
        assert!(lowering_for(h + 1, &[]).splice.is_none());
        assert_ne!(off, on);
        TEST_DIFFUSE_GUARD.set(prev);
    }

    #[test]
    fn fast_math_denylist_covers_all_21_hashes_and_keep_rlf_scopes_amd() {
        assert_eq!(FAST_MATH_DENYLIST.len(), 21);
        for &h in FAST_MATH_DENYLIST {
            assert!(fast_math_denied(h), "missing {h:#x}");
            assert!(lowering_for(h, &[]).fast_math_denied);
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES
            );
        }
        assert!(!fast_math_denied(0x1122_3344_5566_7788));
        assert_eq!(keep_rlf_of(RDNA2_KEEP_RLF_HASH), super::super::host_amd());
        assert!(!keep_rlf_of(RDNA2_KEEP_RLF_HASH ^ 1));
    }

    #[test]
    fn gi_ultra_probe_rules_are_for_their_two_programs() {
        let prev = TEST_GI_ULTRA_PROBES.replace(Some(true));
        let programs = [
            (488960, 0xcd23_0f7c_c5d9_725e, 6),
            (333760, 0x8631_d364_a1b0_2e46, 2),
        ];
        assert_eq!(GI_ULTRA_PROBES.len(), 8);
        for (len, fnv, n) in programs {
            let hits = GI_ULTRA_PROBES
                .iter()
                .filter(|r| r.len == len && r.fnv == fnv)
                .count();
            assert_eq!(hits, n, "{fnv:#018x}");
        }
        for (i, r) in GI_ULTRA_PROBES.iter().enumerate() {
            let at = format!("{:#018x} at {:#x}", r.fnv, r.from);
            assert!(r.every_host, "{at}");
            assert!(r.from < r.to && r.from % 4 == 0 && r.to % 4 == 0, "{at}");
            assert!(
                r.to <= r.len || r.from == r.len,
                "{at}: neither in the code nor right behind it"
            );
            assert!(r.words.len() * 4 <= r.to - r.from, "{at}: too many words");
            for b in &GI_ULTRA_PROBES[i + 1..] {
                assert!(
                    r.fnv != b.fnv || r.to <= b.from || b.to <= r.from,
                    "{at}: overlaps {:#x}",
                    b.from
                );
            }
        }
        assert!(gi_ultra_probes_enabled());
        TEST_GI_ULTRA_PROBES.set(Some(false));
        assert!(!gi_ultra_probes_enabled());
        TEST_GI_ULTRA_PROBES.set(prev);
    }

    #[test]
    fn gi_ultra_light_probe_rules_are_exact_and_lds_relocated() {
        assert_eq!(GI_ULTRA_LIGHT_PROBES.len(), 7);
        assert_eq!(
            GI_ULTRA_LIGHT_PROBE_BYTES,
            (0x1400u32 + 12 * 32 * 32).next_multiple_of(512)
        );
        assert_eq!(GI_ULTRA_LIGHT_PROBE_BYTES, 17408);
        for (i, r) in GI_ULTRA_LIGHT_PROBES.iter().enumerate() {
            assert_eq!((r.len, r.fnv), (14528, 0x6adf_0d11_6bee_b3e7));
            assert!(r.every_host && r.from < r.to && r.to <= r.len);
            assert_eq!(r.from % 4, 0);
            assert_eq!(r.to % 4, 0);
            assert!(r.words.len() * 4 <= r.to - r.from);
            if let Some(next) = GI_ULTRA_LIGHT_PROBES.get(i + 1) {
                assert!(r.to <= next.from, "unsorted/overlap at {:#x}", r.from);
            }
            let mut bytes: Vec<u8> = r.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
            crate::gfx10::decode(&bytes)
                .unwrap_or_else(|e| panic!("gi_ultra_light_probes {:#x} decode failed: {e}", r.from));
        }
        assert_eq!(code_rules_for(14528, 0x6adf_0d11_6bee_b3e7).count(), 7);
        assert_eq!(gi_ultra_light_report(Some(7), false), None);
        assert_eq!(gi_ultra_light_report(Some(7), true), Some(7));
        assert_eq!(gi_ultra_light_report(Some(0), false), Some(0));
        assert_eq!(gi_ultra_light_report(Some(0), true), Some(0));
    }

    #[test]
    fn activate_rays_loop_patches_are_disjoint_and_decode_cleanly() {
        let len = 333_760usize;
        let fnv = 0x8631_d364_a1b0_2e46u64;
        let loop_rules: Vec<&Code> = CODE
            .iter()
            .filter(|r| r.len == len && r.fnv == fnv)
            .collect();
        assert_eq!(loop_rules.len(), 2);
        assert_eq!(
            loop_rules.iter().map(|r| (r.from, r.to)).collect::<Vec<_>>(),
            vec![(0x23c8, 0x24fc), (0x2b358, 0x2b48c)]
        );
        let expected_targets = [0x2a068usize, 0x50708usize];
        for (r, want_target) in loop_rules.iter().zip(expected_targets) {
            assert!(r.every_host);
            assert_eq!(r.words.len() * 4, r.to - r.from);
            // Disjoint from `gi_ultra_probes.rs`.
            for other in GI_ULTRA_PROBES.iter() {
                if (other.len, other.fnv) == (r.len, r.fnv) {
                    assert!(
                        r.to <= other.from || other.to <= r.from,
                        "W37-SH04 {:#x}..{:#x} overlaps {:#x}..{:#x}",
                        r.from,
                        r.to,
                        other.from,
                        other.to
                    );
                }
            }
            let mut buf: Vec<u8> = std::iter::repeat(S_NOP.to_le_bytes())
                .take(len / 4)
                .flatten()
                .collect();
            buf[len - 4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            for (at, &w) in (r.from..r.to).step_by(4).zip(r.words) {
                buf[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            let list = crate::gfx10::decode(&buf).expect("W37-SH04 stretch must decode");
            let jump_idx = list
                .iter()
                .position(|i| i.offset >= r.from && i.offset < r.to && i.name() == Some("s_setpc_b64"))
                .expect("W37-SH04 stretch must exit via s_setpc_b64");
            let jump = &list[jump_idx];
            let pc_at = jump.offset - 12;
            let lit = r.words[r.words.len() - 3] as usize;
            assert_eq!(pc_at + lit, want_target, "unexpected jump target at {:#x}", r.from);
        }
    }

    #[test]
    fn power_cable_rules_are_exact_and_decode_cleanly() {
        let cases = [
            (2240, 0x9843_5f7c_a605_b139, 1),
            (2240, 0x3391_05b6_bb65_7ffe, 1),
            (2880, 0x1ad5_558d_f03f_1eee, 2),
            (4096, 0xa3b5_3569_7c89_38e3, 2),
        ];
        for (len, fnv, count) in cases {
            let hits: Vec<&Code> = CODE
                .iter()
                .filter(|r| r.len == len && r.fnv == fnv)
                .collect();
            assert_eq!(hits.len(), count, "{fnv:#018x}");
            for r in hits {
                assert!(r.every_host && r.words.len() * 4 == r.to - r.from);
                let mut bytes: Vec<u8> = r.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
                crate::gfx10::decode(&bytes).expect("power cable patch must decode");
            }
        }
    }
}

/// Shaders where trimming unused `@lds` suffix has no measured benefit or costs
/// bytes on Blackwell (`57-larp-more-better` `v0.8.1`, `GPL-3.0-or-later`).
pub(super) fn keep_lds_size() -> bool {
    matches!(
        current_hash(),
        0x21f7_ad78_6362_0328
            | 0x6b63_8f32_efd6_f858
            | 0x7c9a_6a83_826c_dfac
            | 0xda96_a811_7d87_567a
            | 0x22f4_9712_93b8_fdcc
            | 0x3d82_8e61_f0b6_bddd
            | 0x3e55_d5ea_47db_cfb1
            | 0x6608_1415_3af4_3185
            | 0xa929_1095_52ce_1e84
    )
}

#[cfg(test)]
mod wide_tiles_audit {
    use super::*;

    const WRITER: &str = "b8f3f7979d6bbc50.compute.hlsl";
    const SHADERS: [&str; 16] = [
        "1250dc0656b3c091.compute.hlsl",
        "17829ac71aab4e8d.compute.hlsl",
        "191ecaed66eea3b1.compute.hlsl",
        "221925bf9ed4e06e.compute.hlsl",
        "22f3f0f74693bff9.compute.hlsl",
        "534b3645dd344ab2.compute.hlsl",
        "693d1d787d4a22eb.compute.hlsl",
        "7ec122fc9eedf367.compute.hlsl",
        "813783478ebb80e6.compute.hlsl",
        "a1b20bc47e3c9597.compute.hlsl",
        "a41f0b553a07e79d.compute.hlsl",
        "afeea48bbb9913ad.compute.hlsl",
        WRITER,
        "e8c962358d862e3f.compute.hlsl",
        "fb515ca95d694c18.compute.hlsl",
        "ffd9788ba9fec033.compute.hlsl",
    ];

    const SITES: &[(&str, &str, &str)] = &[
        ("1250dc0656b3c091.compute.hlsl", "_236 = (_225 >> 16u) & 65535u;", "_236 = ((_225 >> 16u) & 65535u) | 1u;"),
        ("1250dc0656b3c091.compute.hlsl", "_237 = ((_225 >> 8u) & 255u) << 4u;", "_237 = ((_225 >> 9u) & 255u) << 4u;"),
        ("1250dc0656b3c091.compute.hlsl", "_238 = (_225 & 255u) << 4u;", "_238 = (_225 & 511u) << 4u;"),
        ("17829ac71aab4e8d.compute.hlsl", "uint _240 = ((_234 & 255u) << 4u) | (12u & (((_91 & 1u) | (6u & _111)) << 2u));", "uint _240 = ((_234 & 511u) << 4u) | (12u & (((_91 & 1u) | (6u & _111)) << 2u));"),
        ("17829ac71aab4e8d.compute.hlsl", "uint _242 = (((_234 >> 8u) & 255u) << 4u) | (12u & (_91 << 1u));", "uint _242 = (((_234 >> 9u) & 255u) << 4u) | (12u & (_91 << 1u));"),
        ("17829ac71aab4e8d.compute.hlsl", "uint _334 = _234 >> 16u;", "uint _334 = (_234 >> 16u) | 1u;"),
        ("191ecaed66eea3b1.compute.hlsl", "tile_x = (tile & 0xffu) << 4u;", "tile_x = (tile & 0x1ffu) << 4u;"),
        ("191ecaed66eea3b1.compute.hlsl", "tile_y = ((tile >> 8u) & 0xffu) << 4u;", "tile_y = ((tile >> 9u) & 0xffu) << 4u;"),
        ("191ecaed66eea3b1.compute.hlsl", "tile_flags = tile >> 16u;", "tile_flags = (tile >> 16u) | 1u;"),
        ("221925bf9ed4e06e.compute.hlsl", "_234 = (_223 >> 16u) & 65535u;", "_234 = ((_223 >> 16u) & 65535u) | 1u;"),
        ("221925bf9ed4e06e.compute.hlsl", "_235 = ((_223 >> 8u) & 255u) << 4u;", "_235 = ((_223 >> 9u) & 255u) << 4u;"),
        ("221925bf9ed4e06e.compute.hlsl", "_236 = (_223 & 255u) << 4u;", "_236 = (_223 & 511u) << 4u;"),
        ("22f3f0f74693bff9.compute.hlsl", "_238 = (_227 >> 16u) & 65535u;", "_238 = ((_227 >> 16u) & 65535u) | 1u;"),
        ("22f3f0f74693bff9.compute.hlsl", "_239 = (_227 & 255u) << 4u;", "_239 = (_227 & 511u) << 4u;"),
        ("22f3f0f74693bff9.compute.hlsl", "_240 = ((_227 >> 8u) & 255u) << 4u;", "_240 = ((_227 >> 9u) & 255u) << 4u;"),
        ("534b3645dd344ab2.compute.hlsl", "_231 = (_220 >> 16u) & 65535u;", "_231 = ((_220 >> 16u) & 65535u) | 1u;"),
        ("534b3645dd344ab2.compute.hlsl", "_232 = ((_220 >> 8u) & 255u) << 4u;", "_232 = ((_220 >> 9u) & 255u) << 4u;"),
        ("534b3645dd344ab2.compute.hlsl", "_233 = (_220 & 255u) << 4u;", "_233 = (_220 & 511u) << 4u;"),
        ("693d1d787d4a22eb.compute.hlsl", "_243 = (_232 >> 16u) & 65535u;", "_243 = ((_232 >> 16u) & 65535u) | 1u;"),
        ("693d1d787d4a22eb.compute.hlsl", "_244 = (_232 & 255u) << 4u;", "_244 = (_232 & 511u) << 4u;"),
        ("693d1d787d4a22eb.compute.hlsl", "_245 = ((_232 >> 8u) & 255u) << 4u;", "_245 = ((_232 >> 9u) & 255u) << 4u;"),
        ("7ec122fc9eedf367.compute.hlsl", "_238 = (_227 >> 16u) & 65535u;", "_238 = ((_227 >> 16u) & 65535u) | 1u;"),
        ("7ec122fc9eedf367.compute.hlsl", "_239 = ((_227 >> 8u) & 255u) << 4u;", "_239 = ((_227 >> 9u) & 255u) << 4u;"),
        ("7ec122fc9eedf367.compute.hlsl", "_240 = (_227 & 255u) << 4u;", "_240 = (_227 & 511u) << 4u;"),
        ("813783478ebb80e6.compute.hlsl", "_231 = (_220 >> 16u) & 65535u;", "_231 = ((_220 >> 16u) & 65535u) | 1u;"),
        ("813783478ebb80e6.compute.hlsl", "_232 = ((_220 >> 8u) & 255u) << 4u;", "_232 = ((_220 >> 9u) & 255u) << 4u;"),
        ("813783478ebb80e6.compute.hlsl", "_233 = (_220 & 255u) << 4u;", "_233 = (_220 & 511u) << 4u;"),
        ("a1b20bc47e3c9597.compute.hlsl", "uint _203 = (_192 >> 16u) & 65535u;", "uint _203 = ((_192 >> 16u) & 65535u) | 1u;"),
        ("a1b20bc47e3c9597.compute.hlsl", "uint _204 = ((_192 >> 8u) & 255u) << 4u;", "uint _204 = ((_192 >> 9u) & 255u) << 4u;"),
        ("a1b20bc47e3c9597.compute.hlsl", "uint _205 = (_192 & 255u) << 4u;", "uint _205 = (_192 & 511u) << 4u;"),
        ("a41f0b553a07e79d.compute.hlsl", "_240 = (_229 >> 16u) & 65535u;", "_240 = ((_229 >> 16u) & 65535u) | 1u;"),
        ("a41f0b553a07e79d.compute.hlsl", "_241 = ((_229 >> 8u) & 255u) << 4u;", "_241 = ((_229 >> 9u) & 255u) << 4u;"),
        ("a41f0b553a07e79d.compute.hlsl", "_242 = (_229 & 255u) << 4u;", "_242 = (_229 & 511u) << 4u;"),
        ("afeea48bbb9913ad.compute.hlsl", "uint _242 = ((_236 & 255u) << 4u) | (12u & (((_91 & 1u) | (6u & _111)) << 2u));", "uint _242 = ((_236 & 511u) << 4u) | (12u & (((_91 & 1u) | (6u & _111)) << 2u));"),
        ("afeea48bbb9913ad.compute.hlsl", "uint _244 = (((_236 >> 8u) & 255u) << 4u) | (12u & (_91 << 1u));", "uint _244 = (((_236 >> 9u) & 255u) << 4u) | (12u & (_91 << 1u));"),
        ("afeea48bbb9913ad.compute.hlsl", "uint _338 = _236 >> 16u;", "uint _338 = (_236 >> 16u) | 1u;"),
        ("b8f3f7979d6bbc50.compute.hlsl", "uint value = (y << 8u) | x | (word << 16u);", "uint value = x | (y << 9u) | ((word << 16u) & 0xfffe0000u);"),
        ("e8c962358d862e3f.compute.hlsl", "_205 = (_194 >> 16u) & 65535u;", "_205 = ((_194 >> 16u) & 65535u) | 1u;"),
        ("e8c962358d862e3f.compute.hlsl", "_206 = ((_194 >> 8u) & 255u) << 4u;", "_206 = ((_194 >> 9u) & 255u) << 4u;"),
        ("e8c962358d862e3f.compute.hlsl", "_207 = (_194 & 255u) << 4u;", "_207 = (_194 & 511u) << 4u;"),
        ("fb515ca95d694c18.compute.hlsl", "_236 = (_225 >> 16u) & 65535u;", "_236 = ((_225 >> 16u) & 65535u) | 1u;"),
        ("fb515ca95d694c18.compute.hlsl", "_237 = ((_225 >> 8u) & 255u) << 4u;", "_237 = ((_225 >> 9u) & 255u) << 4u;"),
        ("fb515ca95d694c18.compute.hlsl", "_238 = (_225 & 255u) << 4u;", "_238 = (_225 & 511u) << 4u;"),
        ("ffd9788ba9fec033.compute.hlsl", "_245 = (_234 >> 16u) & 65535u;", "_245 = ((_234 >> 16u) & 65535u) | 1u;"),
        ("ffd9788ba9fec033.compute.hlsl", "_246 = ((_234 >> 8u) & 255u) << 4u;", "_246 = ((_234 >> 9u) & 255u) << 4u;"),
        ("ffd9788ba9fec033.compute.hlsl", "_247 = (_234 & 255u) << 4u;", "_247 = (_234 & 511u) << 4u;"),
    ];

    // Two readers extract coordinates and flags in separate stretches.
    // Compare byte ranges by stored code key, including siblings in this table.
    #[test]
    fn the_wide_tiles_table_is_well_formed_and_clear_of_the_other_tables() {
        let writers = WIDE_TILES.iter().filter(|t| t.role == TileRole::Writer).count();
        assert_eq!((writers, WIDE_TILES.len() - writers), (2, 34));
        let mut programs = std::collections::HashSet::new();
        for (i, tile) in WIDE_TILES.iter().enumerate() {
            let c = &tile.code;
            programs.insert((c.len, c.fnv));
            assert!(c.every_host);
            assert!(c.from < c.to && c.to <= c.len);
            assert_eq!(c.from % 4, 0);
            assert_eq!(c.to - c.from, std::mem::size_of_val(c.words));

            for &(_, offset) in super::super::lamp_profiles::LAMP_PROFILES {
                assert!(!(c.from..c.to).contains(&offset));
            }
            for &(_, from, to) in LOCAL_WAVE_BODY {
                assert!(c.to <= from || to <= c.from);
            }

            for other in CODE
                .iter()
                .chain(CODE_AMD)
                .chain(SHADOW_ATLAS_LINEAR)
                .chain(FOG_TILE_BOUNDS)
                .chain(SUN_TILE_PACK)
                .chain(sun_cull::RULES)
                .chain(GI_ULTRA_PROBES)
                .chain(NO_VIGNETTE)
                .chain(WIDE_TILES[..i].iter().map(|t| &t.code))
            {
                if (c.len, c.fnv) == (other.len, other.fnv) {
                    assert!(
                        c.to <= other.from || other.to <= c.from,
                        "program {:#x}:{:#x}: {:#x}..{:#x} overlaps {:#x}..{:#x}",
                        c.len, c.fnv, c.from, c.to, other.from, other.to
                    );
                }
            }
        }
        assert_eq!(programs.len(), 34);
    }

    #[test]
    fn both_wave_sizes_apply_every_wide_tile_site() {
        let check = || {
            for tile in WIDE_TILES {
                let c = &tile.code;
                let active = code_rules_for(c.len, c.fnv);
                assert_eq!(active.filter(|r| r.from == c.from && r.words == c.words).count(), 1);
                assert!(wide_tile_rules(c.len, c.fnv ^ 1).next().is_none());
                assert!(wide_tile_rules(c.len + 4, c.fnv).next().is_none());
            }
        };
        super::super::lower::with_forced_wave32(check);
        super::super::lower::with_lane_pairs(check);
    }

    #[test]
    fn every_wide_tile_replacement_site_uses_the_9bit_layout() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let names: std::collections::HashSet<_> = SHADERS.into_iter().collect();
        assert_eq!(names.len(), 16);
        assert_eq!(SITES.len(), 46);
        let mut checked = 0usize;
        for name in SHADERS {
            let path = dir.join(name);
            if !path.is_file() {
                // Retired to native `WIDE_TILES` + pure-Rust miss translation (`FN2-SHD.2` / `NS3-5.1`).
                continue;
            }
            checked += 1;
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            let matching: Vec<_> = SITES.iter().filter(|(f, _, _)| *f == name).collect();
            assert_eq!(matching.len(), if name == WRITER { 1 } else { 3 }, "{name}");
            for &&(_, old, new) in &matching {
                assert!(!lines.iter().any(|&l| l == old), "{name} still carries {old:?}");
                assert_eq!(lines.iter().filter(|&&l| l == new).count(), 1, "{name} must carry {new:?} once");
            }
        }
        // NS3-5.1 retired all 16 wide-tile `.hlsl` replacements (including WRITER `b8f3f797`)
        // to native `WIDE_TILES` + `w3_raster_class_bars.rs`. Any future override file placed
        // under `shaders/replace/` is still verified above; verify WRITER's native 9-bit rule
        // (`0x1068..0x1080`) remains active in `code_rules_for`.
        let _ = checked;
        assert!(
            code_rules_for(4544, 0xd906_e19b_df67_973c)
                .any(|r| r.from == 0x1068 && r.to == 0x1080),
            "WRITER ({WRITER}) native 9-bit WIDE_TILES rule missing"
        );
    }

    #[test]
    fn amd_weather_particle_family_excluded_from_code_amd_wqm_override() {
        let prev_amd = super::super::lower::TEST_HOST_AMD.replace(Some(true));
        let excluded = [
            (8896usize, 0x6aed_f0ff_ae60_afacu64), // 175b7bea0cfc9a9c (PS_Weather_Particle_74a7a22c_Wrapped)
            (4416usize, 0x13f0_69f6_805e_466cu64), // 64974027a11daa59 (PS_Weather_Particle_Prepass_74a7a22c_Wrapped)
            (4096usize, 0xb705_4dc3_fbda_ced8u64), // 89e9ab1395b5d1c9 (PS_Weather_Particle_Transmission_74a7a22c_Wrapped)
        ];
        for (len, fnv) in excluded {
            assert_eq!(
                code_rules_for(len, fnv).count(),
                0,
                "weather particle shader (len={len}, fnv={fnv:#018x}) must not match CODE_AMD"
            );
        }
        super::super::lower::TEST_HOST_AMD.set(prev_amd);
    }

    #[test]
    fn b30b0ce52e51bc0c_dither_bypass_decodes_cleanly() {
        let rules: Vec<&Code> = code_rules_for(448, 0x75cb_95ef_e872_bb60).collect();
        assert_eq!(rules.len(), 1, "b30b0ce52e51bc0c rule must match uniquely");
        let rule = rules[0];
        assert!(rule.every_host, "b30b0ce52e51bc0c fix must apply on all GPU vendors");
        assert_eq!((rule.from, rule.to), (0xd0, 0xd8));
        let mut bytes = Vec::with_capacity(12);
        for w in rule.words.iter().copied().chain([S_NOP, 0xBF81_0000]) {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let insns = crate::gfx10::decode(&bytes).expect("patch words must decode as GFX10");
        assert_eq!(insns.len(), 3);
        assert_eq!(insns[0].name(), Some("v_mov_b32"));
        assert_eq!(insns[0].text(true), "v_mov_b32 v11, 0");
        assert_eq!(insns[1].name(), Some("s_nop"));
        assert_eq!(insns[2].name(), Some("s_endpgm"));
    }

    #[test]
    fn b2_blackwell_passes_stay_isolated_from_non_blackwell_digests() {
        use super::super::bitcode::opt::{sm120_picks, use_recompute};
        let prev_bw = super::super::TEST_HOST_BLACKWELL.replace(None);
        let prev_nv = super::super::lower::TEST_HOST_NVIDIA.replace(Some(true));
        let prev_w = super::super::lower::TEST_HOST_WAVE32.replace(Some(true));
        let prev_picks = sm120_picks::TEST_SM120_PICKS.replace(Some(true));
        let prev_rec = use_recompute::TEST_USE_RECOMPUTE.replace(Some(use_recompute::RecomputeSwitch::Measured));

        let unsunk_h = 0x6d7f_e774_5ab9_c6d8u64; // Pick::Unsunk
        let unhoist_h = 0xc418_3d3c_bee2_8e8eu64; // Pick::UnsunkUnhoisted
        let rec_h = 0x002e_93a6_cc2a_a355u64; // Reach::TablesWide
        let plain_h = 0x1234_5678_9abc_def0u64;
        let b2_files = [
            "emit/bitcode/opt/sm120_picks.rs",
            "emit/bitcode/opt/use_recompute.rs",
            "emit/bitcode/opt/use_recompute/measured.rs",
        ];

        // Non-Blackwell host: ZERO digest change vs Blackwell kill-switch-off and ZERO open B2 gates.
        // (`program = None` opens the pre-existing `all` scoped sources, never any of the 3 B2 files.)
        super::super::TEST_HOST_BLACKWELL.set(Some(false));
        let mut non_bw_digests = Vec::new();
        for h in [unsunk_h, unhoist_h, rec_h, plain_h] {
            let d = rules_for_with_phone(h, &[], Rules::default(), None, None, 0);
            non_bw_digests.push((h, d));
            assert_eq!(sm120_picks::Pick::of(h), sm120_picks::Pick::Stock);
            assert_eq!(use_recompute::recompute_config(h), None);
            let gates = scoped_gates(h, None, false, false);
            for f in b2_files {
                assert!(!gates.iter().find(|(n, _)| *n == f).unwrap().1, "{f} open off Blackwell for {h:#x}");
            }
        }
        let base_of = |h: u64| non_bw_digests.iter().find(|(k, _)| *k == h).unwrap().1;

        // Blackwell host: listed hashes get distinct tags and open only their own gates.
        super::super::TEST_HOST_BLACKWELL.set(Some(true));
        let d_unsunk = rules_for_with_phone(unsunk_h, &[], Rules::default(), None, None, 0);
        let d_unhoist = rules_for_with_phone(unhoist_h, &[], Rules::default(), None, None, 0);
        let d_rec = rules_for_with_phone(rec_h, &[], Rules::default(), None, None, 0);
        let d_plain = rules_for_with_phone(plain_h, &[], Rules::default(), None, None, 0);
        assert_eq!(d_plain, base_of(plain_h));
        assert_ne!(d_unsunk, base_of(unsunk_h));
        assert_ne!(d_unhoist, base_of(unhoist_h));
        assert_ne!(d_rec, base_of(rec_h));
        assert_ne!(d_unsunk, d_unhoist);
        let g_unsunk = scoped_gates(unsunk_h, None, false, false);
        assert!(g_unsunk.iter().find(|(n, _)| *n == "emit/bitcode/opt/sm120_picks.rs").unwrap().1);
        assert!(!g_unsunk.iter().find(|(n, _)| *n == "emit/bitcode/opt/use_recompute.rs").unwrap().1);
        let g_rec = scoped_gates(rec_h, None, false, false);
        assert!(g_rec.iter().find(|(n, _)| *n == "emit/bitcode/opt/use_recompute.rs").unwrap().1);
        assert!(g_rec.iter().find(|(n, _)| *n == "emit/bitcode/opt/use_recompute/measured.rs").unwrap().1);

        // Kill-switches restore the exact non-Blackwell digest even on Blackwell.
        sm120_picks::TEST_SM120_PICKS.set(Some(false));
        use_recompute::TEST_USE_RECOMPUTE.set(Some(use_recompute::RecomputeSwitch::Off));
        for (h, base) in non_bw_digests {
            assert_eq!(rules_for_with_phone(h, &[], Rules::default(), None, None, 0), base);
        }

        // Also check non-listed hashes stay NO_RULES with all B2 switches enabled on Blackwell.
        sm120_picks::TEST_SM120_PICKS.set(Some(true));
        use_recompute::TEST_USE_RECOMPUTE.set(Some(use_recompute::RecomputeSwitch::Measured));
        let g_plain = scoped_gates(plain_h, None, false, false);
        for f in b2_files {
            assert!(!g_plain.iter().find(|(n, _)| *n == f).unwrap().1);
        }

        super::super::TEST_HOST_BLACKWELL.set(prev_bw);
        super::super::lower::TEST_HOST_NVIDIA.set(prev_nv);
        super::super::lower::TEST_HOST_WAVE32.set(prev_w);
        sm120_picks::TEST_SM120_PICKS.set(prev_picks);
        use_recompute::TEST_USE_RECOMPUTE.set(prev_rec);
    }

    #[test]
    fn moved_patch_modules_have_active_scoped_gates_and_stay_isolated() {
        use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        // Guard private-constant parity for the two single-program modules whose hashes live outside `by_hash`.
        let rc_src = std::fs::read_to_string(root.join("src/emit/lower/reflection_color.rs")).unwrap();
        assert!(rc_src.contains("pub(super) const PROBE_RESOLVE_HASH: u64 = 0x34fb_51b8_a031_2e82;"));
        let tb_src = std::fs::read_to_string(root.join("src/emit/tile_balance.rs")).unwrap();
        assert!(tb_src.contains("const PROGRAM: &str = \"7b2c3c1db2298f44\";"));

        let prev_lp = TEST_LAMP_PROFILES.replace(Some(true));
        let prev_lv = TEST_LOCAL_VISIBILITY.replace(Some(true));
        let prev_dg = TEST_DIFFUSE_GUARD.replace(Some(true));
        let prev_rq = TEST_REFLECTIONS.replace(Some(true));

        let endpgm = 0xBF81_0000_u32.to_le_bytes().to_vec();
        let cs_prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
            code: endpgm,
        };
        let unrelated = 0x1234_5678_9abc_def0_u64;
        let fake_digest = [0xA5; 32];

        let gate = |h: u64, l: &Lowering, scene_on: bool, tb_on: bool, name: &str| -> bool {
            scoped_gates_eval(h, Some(&cs_prog), false, l, scene_on, tb_on)
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("missing gate {name}"))
                .1
        };

        let digest_cases: &[(&str, u64)] = &[
            ("emit/atlas.rs", SHADOW_ATLAS_LINEAR_IR[0]),
            ("emit/diffuse_guard.rs", super::super::diffuse_guard::DIFFUSE_GUARD.hash),
            ("emit/lamp_profiles.rs", super::super::lamp_profiles::LAMP_PROFILES[0].0),
            ("emit/local_visibility.rs", super::super::local_visibility::LOCAL_VISIBILITY[0].0),
            ("emit/lower/reflection_color.rs", PROBE_RESOLVE_HASH),
            ("emit/lower/reflections.rs", u64::from_str_radix(REFLECTED[0].hash, 16).unwrap()),
            ("emit/tile_balance.rs", TILE_BALANCE_HASH),
        ];
        for &(name, target_h) in digest_cases {
            assert!(crate::scoped_digest(name).is_some(), "{name} missing from SCOPED_DIGESTS");
            let base_target = rules_for_with_phone(target_h, &[], Rules::default(), Some(&cs_prog), None, 0);
            let base_other = rules_for_with_phone(unrelated, &[], Rules::default(), Some(&cs_prog), None, 0);
            let prev = TEST_SCOPED_DIGEST_OVERRIDE.replace(Some((name, fake_digest)));
            let mod_target = rules_for_with_phone(target_h, &[], Rules::default(), Some(&cs_prog), None, 0);
            let mod_other = rules_for_with_phone(unrelated, &[], Rules::default(), Some(&cs_prog), None, 0);
            TEST_SCOPED_DIGEST_OVERRIDE.set(prev);
            assert_ne!(base_target, mod_target, "{name} edit did not invalidate target {target_h:016x}");
            assert_eq!(base_other, mod_other, "{name} edit leaked to unrelated {unrelated:016x}");
        }

        // Verify `cascade_tiles.rs`, `foliage_mesh.rs`, and `scene.rs` gates directly.
        let l_tile = Lowering {
            cascade_tiles: Some(super::super::cascade_tiles::Kind::TileList),
            ..Lowering::default()
        };
        let l_fma = Lowering { fma_split: true, ..Lowering::default() };
        assert!(gate(unrelated, &l_tile, false, false, "emit/cascade_tiles.rs"));
        assert!(gate(unrelated, &l_fma, false, false, "emit/cascade_tiles.rs"));
        assert!(!gate(unrelated, &Lowering::default(), false, false, "emit/cascade_tiles.rs"));

        let foliage_h = 0x89a6_2261_7919_c92a_u64;
        assert!(gate(foliage_h, &Lowering::default(), true, false, "emit/bitcode/opt/foliage_mesh.rs"));
        assert!(!gate(foliage_h, &Lowering::default(), false, false, "emit/bitcode/opt/foliage_mesh.rs"));
        assert!(!gate(unrelated, &Lowering::default(), true, false, "emit/bitcode/opt/foliage_mesh.rs"));

        let composite_h = super::super::bitcode::opt::scene::COMPOSITE;
        assert!(gate(composite_h, &Lowering::default(), true, false, "emit/bitcode/opt/scene.rs"));
        assert!(!gate(composite_h, &Lowering::default(), false, false, "emit/bitcode/opt/scene.rs"));
        assert!(!gate(unrelated, &Lowering::default(), true, false, "emit/bitcode/opt/scene.rs"));

        // `emit/postfx.rs` is published in `SCOPED_DIGESTS` and fed in `shader_cache::mix_program_tags`.
        assert!(crate::scoped_digest("emit/postfx.rs").is_some());
        assert!(!gate(unrelated, &Lowering::default(), true, true, "emit/postfx.rs"));

        TEST_LAMP_PROFILES.set(prev_lp);
        TEST_LOCAL_VISIBILITY.set(prev_lv);
        TEST_DIFFUSE_GUARD.set(prev_dg);
        TEST_REFLECTIONS.set(prev_rq);
    }
}

#[cfg(test)]
mod w81b_scoped_tests {
    use super::*;

    #[test]
    fn whole_records_covers_all_29_ray_record_cs() {
        assert_eq!(WHOLE_RECORDS.len(), 17);
        assert_eq!(WHOLE_RECORDS_NATIVE_HASHES.len(), 12);
        let mut seen_code = std::collections::HashSet::new();
        for &(len, fnv) in WHOLE_RECORDS {
            assert!(len > 0 && len % 4 == 0, "unaligned len {len}");
            assert!(seen_code.insert((len, fnv)), "duplicate ({len}, {fnv:#018x})");
        }
        let mut seen_hash = std::collections::HashSet::new();
        let sites_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/emit/sites/table");
        for &h in WHOLE_RECORDS_NATIVE_HASHES {
            assert!(seen_hash.insert(h), "duplicate native hash {h:016x}");
            assert!(
                sites_dir.join(format!("{h:016x}.rs")).is_file(),
                "missing sites/table/{h:016x}.rs"
            );
            assert!(whole_records_for(h, &[]), "{h:016x}");
            assert_ne!(
                rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                NO_RULES,
                "WHOLE_RECORDS_TAG missing for {h:016x}"
            );
        }
        assert!(!whole_records_for(0xdead_beef_cafe_babe, &[0; 8]));
    }

    #[test]
    fn low_light_history_decodes_jumps_and_stays_disjoint() {
        assert_eq!(LOW_LIGHT_HISTORY.len(), 2);
        let [jump_out, detour] = [ &LOW_LIGHT_HISTORY[0], &LOW_LIGHT_HISTORY[1] ];
        assert_eq!((jump_out.len, jump_out.fnv), (7808, 0xe36f_ad00_adf6_e332));
        assert_eq!((detour.len, detour.fnv), (7808, 0xe36f_ad00_adf6_e332));
        assert_eq!((jump_out.from, jump_out.to), (0xd84, 0xd88));
        assert_eq!((detour.from, detour.to), (0x1dfc, 0x1e0c));
        assert!(jump_out.every_host && detour.every_host);

        // Verify branch targets match 0xd84 -> 0x1dfc and 0x1e08 -> 0xd88.
        let br_target = |at: usize, w: u32| -> usize {
            assert_eq!(w >> 16, 0xBF82);
            (at as i64 + 4 + 4 * i64::from(w as u16 as i16)) as usize
        };
        assert_eq!(br_target(0xd84, jump_out.words[0]), 0x1dfc);
        assert_eq!(br_target(0x1e08, detour.words[3]), 0xd88);

        // Decode detour instructions in-context at 0xd84 / 0x1dfc so `gfx10::decode` validates
        // both real branch targets (`0xd84 -> 0x1dfc` and `0x1e08 -> 0xd88`).
        let mut words = vec![S_NOP; 7808 / 4];
        words[0xd84 / 4] = jump_out.words[0];
        for (i, &w) in detour.words.iter().enumerate() {
            words[0x1dfc / 4 + i] = w;
        }
        *words.last_mut().unwrap() = 0xBF81_0000;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let insts = crate::gfx10::decode(&bytes).expect("valid GFX10");
        let names: Vec<_> = insts
            .iter()
            .filter(|i| i.offset >= 0x1dfc && i.offset < 0x1e0c)
            .map(|i| i.name().unwrap())
            .collect();
        assert_eq!(
            names,
            ["s_cmp_le_i32", "s_cbranch_scc1", "v_mul_legacy_f32", "s_branch"]
        );

        // Disjoint from all existing entries for the same program in CODE.
        for r in LOW_LIGHT_HISTORY {
            for other in CODE.iter().filter(|o| o.len == r.len && o.fnv == r.fnv) {
                assert!(
                    r.to <= other.from || other.to <= r.from,
                    "overlap {:#x}..{:#x} vs {:#x}..{:#x}",
                    r.from, r.to, other.from, other.to
                );
            }
        }

        // Toggle respects kill-switch.
        let prev = TEST_LOW_LIGHT_HISTORY.replace(Some(true));
        assert_eq!(
            code_rules_for(7808, 0xe36f_ad00_adf6_e332)
                .filter(|r| r.from == 0xd84 || r.from == 0x1dfc)
                .count(),
            2
        );
        TEST_LOW_LIGHT_HISTORY.set(Some(false));
        assert_eq!(
            code_rules_for(7808, 0xe36f_ad00_adf6_e332)
                .filter(|r| r.from == 0xd84 || r.from == 0x1dfc)
                .count(),
            0
        );
        TEST_LOW_LIGHT_HISTORY.set(prev);
    }

    #[test]
    fn reflection_cache_unifies_all_5_shaders_to_16x16_4608b() {
        let expected: [(usize, u64); 5] = [
            (8512, 0x425f_4f8e_ab8c_7578),
            (9728, 0x4a91_3b36_d8c4_f41d),
            (8512, 0x7e3c_ed6b_269c_dc97),
            (7168, 0x1b47_fc62_14f0_1eab),
            (6272, 0x9182_a516_b505_e2ab),
        ];
        assert_eq!(REFLECTION_CACHE_BYTES, 4608);
        assert!(3332 + 256 * 4 <= REFLECTION_CACHE_BYTES);
        assert_eq!(LDS_BYTES.len(), 5);
        for (len, fnv) in expected {
            assert!(is_ultra_gi_temporal_resolve(len, fnv), "{fnv:016x}");
            assert_eq!(
                LDS_BYTES.iter().find(|e| e.0 == len && e.1 == fnv).map(|e| e.2),
                Some(4608),
                "{fnv:016x}"
            );
            let entries: Vec<&Code> = REFLECTION_CACHE
                .iter()
                .filter(|r| r.len == len && r.fnv == fnv)
                .collect();
            assert!(!entries.is_empty(), "no REFLECTION_CACHE rules for {fnv:016x}");
            for (i, r) in entries.iter().enumerate() {
                assert!(r.every_host && r.from < r.to && r.to <= r.len);
                assert_eq!(r.from % 4, 0);
                assert_eq!(r.words.len() * 4, r.to - r.from);
                for b in &entries[i + 1..] {
                    assert!(r.to <= b.from || b.to <= r.from, "{fnv:016x} overlap");
                }
                for other in CODE.iter().filter(|o| o.len == len && o.fnv == fnv) {
                    assert!(
                        r.to <= other.from || other.to <= r.from,
                        "{fnv:016x} overlaps CODE {:#x}..{:#x}",
                        other.from, other.to
                    );
                }
            }
        }
    }

    #[test]
    fn fog_tile_bounds_preserves_pr2998_exits_to_0x7b4() {
        let g708 = FOG_TILE_BOUNDS
            .iter()
            .find(|r| r.from == 0x708)
            .expect("0x708 entry");
        let g750 = FOG_TILE_BOUNDS
            .iter()
            .find(|r| r.from == 0x750)
            .expect("0x750 entry");
        assert_eq!(0x708 + 4 + 4 * (g708.words[0] & 0xFFFF) as usize, 0x7b4);
        assert_eq!(0x750 + 12 + 4 * (g750.words[2] & 0xFFFF) as usize, 0x7b4);
    }

    #[test]
    fn paired_and_lanes_tables_are_well_formed_and_nvidia_gated() {
        assert_eq!(PAIRED.len(), 19);
        assert_eq!(LANES.len(), 80);
        let mut seen_pairs = std::collections::HashSet::new();
        for &(m, p) in PAIRED {
            assert!(seen_pairs.insert((m, p)), "duplicate pair ({m:016x}, {p:016x})");
        }
        let mut seen_lanes = std::collections::HashSet::new();
        for &(m, n) in LANES {
            assert!(seen_lanes.insert(m), "duplicate lane mesh {m:016x}");
            assert!(matches!(n, 2 | 4), "unexpected lane count {n} for {m:016x}");
        }
        let prev_nv = super::super::lower::TEST_HOST_NVIDIA.replace(Some(false));
        assert!(!travels_in_pairs(PAIRED[0].0, PAIRED[0].1));
        assert_eq!(lanes_in_one(LANES[0].0), 1);
        let non_nv_rules = rules_for_with_phone(LANES[0].0, &[], Rules::default(), None, None, 0);
        super::super::lower::TEST_HOST_NVIDIA.set(Some(true));
        assert!(travels_in_pairs(PAIRED[0].0, PAIRED[0].1));
        assert!(!travels_in_pairs(PAIRED[0].0 ^ 1, PAIRED[0].1));
        assert_eq!(lanes_in_one(LANES[0].0), usize::from(LANES[0].1));
        let nv_rules = rules_for_with_phone(LANES[0].0, &[], Rules::default(), None, None, 0);
        assert_ne!(nv_rules, non_nv_rules, "WEAVE_LANES_TAG must change cache key on NVIDIA");
        super::super::lower::TEST_HOST_NVIDIA.set(prev_nv);
    }

    #[test]
    fn intel_alchemist_xe_hpg_bypasses_only_three_wave_wide_rules() {
        let bypass = [
            0x6f22_5b64_1c5b_0708,
            0xa53a_7977_fe76_2268,
            0xbe14_e72d_8636_2031,
        ];
        for h in bypass {
            assert!(intel_xe_hpg_wave_wide_bypass(h));
            assert_eq!(rule_for_host_with_intel(h, false, true, true), None, "{h:016x}");
            for (nv, intel, hpg) in [
                (false, true, false),
                (true, false, false),
                (false, false, false),
                (false, false, true),
            ] {
                assert_eq!(
                    rule_for_host_with_intel(h, nv, intel, hpg),
                    Some(Rule::WaveWide),
                    "{h:016x}"
                );
            }
        }
        for &(h, _) in WHOLE {
            if !bypass.contains(&h) {
                assert_eq!(
                    rule_for_host_with_intel(h, false, true, true),
                    rule_for_host_with_intel(h, false, true, false),
                    "{h:016x}"
                );
            }
        }
        // Verify rule_for_host wires host_intel_xe_hpg() as the 4th argument.
        let prev_wn = super::super::lower::TEST_INTEL_WAVE_NONE.replace(Some(true));
        let prev_xe = super::super::lower::TEST_INTEL_XE_HPG.replace(Some(true));
        for h in bypass {
            assert_eq!(rule_for_host(h, false), None, "Xe-HPG rule_for_host {h:016x}");
        }
        super::super::lower::TEST_INTEL_XE_HPG.set(Some(false));
        for h in bypass {
            assert_eq!(
                rule_for_host(h, false),
                Some(Rule::WaveWide),
                "non-Xe-HPG rule_for_host {h:016x}"
            );
        }
        super::super::lower::TEST_INTEL_XE_HPG.set(prev_xe);
        super::super::lower::TEST_INTEL_WAVE_NONE.set(prev_wn);
    }

    #[test]
    fn sun_tile_pack_covers_both_hbo_and_non_hbo_depth_processing() {
        let edits = |len: usize, fnv: u64| -> Vec<(usize, usize, u32)> {
            code_rules_for(len, fnv)
                .map(|r| {
                    assert!(r.every_host);
                    assert_eq!(r.words.len() * 4, r.to - r.from);
                    (r.from, r.to, r.words[0])
                })
                .collect()
        };
        let hbo = edits(7424, 0x7c6d_ae8c_1b0c_607b);
        let plain = edits(5376, 0xef59_5edc_73bc_edba);
        assert_eq!(hbo, [(0x1330, 0x1334, 0x8709_8F14), (0x1354, 0x1358, 0x98AE_0809)]);
        assert_eq!(plain, [(0xc6c, 0xc70, 0x870B_8F10), (0xca4, 0xca8, 0x98AC_0A0B)]);

        let text = |word: u32| {
            let bytes: Vec<u8> = [word, 0xBF81_0000]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            crate::gfx10::decode(&bytes).unwrap()[0].text(true)
        };
        assert_eq!(
            [0x8F0B_8410, plain[0].2, 0x882C_0B0A, plain[1].2].map(text),
            [
                "s_lshl_b32 s11, s16, 4",
                "s_and_b32 s11, s16, 15",
                "s_or_b32 s44, s10, s11",
                "s_lshl4_add_u32 s44, s11, s10",
            ]
        );
    }

    #[test]
    fn w29_by_hash_wl_rules_decode_and_have_no_offset_collisions() {
        // A-02: 2889c21328c69e58 uses WaveWide + IDLE_LDS_READS; +24 (A-02) & +50 (WL-A01) unique.
        assert_eq!(rule_of(0x2889_c213_28c6_9e58), Some(Rule::WaveWide));
        assert!(idle_lds_reads_of(0x2889_c213_28c6_9e58));
        assert!(idle_lds_reads_of(0x070a_5e1b_3f1b_d670)); // A-02 first
        assert!(idle_lds_reads_of(0x926c_46ba_b3b8_6bd6)); // A-02 last
        assert!(idle_lds_reads_of(0x0494_59e0_c78e_0d50)); // WL-A01 first
        assert!(idle_lds_reads_of(0xffa3_a764_5374_474b)); // WL-A01 last
        assert_eq!(IDLE_LDS_READS.len(), 109);

        // WL-A03: ps_light_proxy_conservative (5ad3a82b1c3cc63a) true-size tile edges.
        let proxy: Vec<&Code> = code_rules_for(47232, 0xe7e7_54db_dba2_9163).collect();
        assert_eq!(proxy.len(), 1);
        assert!(proxy[0].every_host);
        assert_eq!((proxy[0].from, proxy[0].to), (0x0, 0xf4));
        assert_eq!(proxy[0].words.len() * 4, 0xf4);
        let proxy_bytes: Vec<u8> = proxy[0]
            .words
            .iter()
            .copied()
            .chain([0xBF81_0000])
            .flat_map(u32::to_le_bytes)
            .collect();
        let proxy_insns = crate::gfx10::decode(&proxy_bytes).expect("WL-A03 must decode");
        assert_eq!(proxy_insns.last().and_then(|i| i.name()), Some("s_endpgm"));

        // WL-A02: 6 Wave32-only distant-tree s_barrier shaders (12 Code rules, AMD Wave64 off).
        let trees = [
            (21376usize, 0x0d55_91d8_3a5a_8bcbu64, 0x4ee8usize, 0x4f30usize),
            (11136, 0x0454_e1ad_b35e_9aac, 0x26c8, 0x2710),
            (8832, 0x3038_4946_b5c4_c819, 0x1e74, 0x1eb0),
            (8832, 0x9b23_a084_7bc3_2624, 0x1e74, 0x1eb0),
            (19584, 0x3f88_2082_9385_7e16, 0x4808, 0x4850),
            (19584, 0xf37f_3f88_02d6_64ce, 0x4800, 0x4848),
        ];
        super::super::lower::with_forced_wave32(|| {
            for (len, fnv, first, second) in trees {
                let rules: Vec<&Code> = code_rules_for(len, fnv).collect();
                assert_eq!(rules.len(), 2, "{fnv:#018x}");
                assert!(!rules[0].every_host && !rules[1].every_host);
                assert_eq!((rules[0].from, rules[1].from), (first, second));
                for r in rules {
                    assert_eq!(r.words.len() * 4, r.to - r.from);
                    assert_eq!(r.words[0], 0xBF8A_0000); // s_barrier
                    // Verify instruction stream decodes cleanly when branch target lands at endpgm.
                    let mut buf: Vec<u8> = std::iter::repeat(S_NOP.to_le_bytes())
                        .take(r.len / 4)
                        .flatten()
                        .collect();
                    for (at, &w) in (r.from..r.to).step_by(4).zip(r.words) {
                        buf[at..at + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    buf[r.to..r.to + 4].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
                    buf[r.len - 4..r.len].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
                    let dec = crate::gfx10::decode(&buf[r.from..]).expect("WL-A02 must decode");
                    assert_eq!(dec[0].name(), Some("s_barrier"));
                }
            }
        });

        // Pairwise offset-disjoint check across all unconditional & scoped Code tables.
        let all_rules: Vec<&Code> = CODE
            .iter()
            .chain(REFLECTION_CACHE)
            .chain(SHADOW_ATLAS_LINEAR)
            .chain(FOG_TILE_BOUNDS)
            .chain(SUN_TILE_PACK)
            .chain(GI_ULTRA_PROBES)
            .chain(GI_ULTRA_LIGHT_PROBES)
            .chain(lens::UW_RULES)
            .chain(reflected_leaves::RULES)
            .chain(contact_shadows::active_rules())
            .chain(sun_cull::RULES)
            .collect();
        for (i, a) in all_rules.iter().enumerate() {
            assert!(a.from < a.to && a.from % 4 == 0 && a.to % 4 == 0);
            for b in &all_rules[i + 1..] {
                if (a.len, a.fnv) == (b.len, b.fnv) {
                    assert!(
                        a.to <= b.from || b.to <= a.from,
                        "offset collision on ({}, {:#018x}): {:#x}..{:#x} vs {:#x}..{:#x}",
                        a.len,
                        a.fnv,
                        a.from,
                        a.to,
                        b.from,
                        b.to
                    );
                }
            }
        }
    }
}
