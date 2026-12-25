//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! (Native pixel replacement quad-mask variant loading and dispatch: `native_quad`, `quad_variant`.)
//!
//! The folder ([`folder`]) is `LARP_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace` in the executable's
//! folder (a distribution's layout) and `..\..\shader-replace` from it (the
//! build tree: the executable is `target\<target>\<profile>\larp.exe`,
//! and the build compiles the replacements into `target\shader-replace`).
//! `larp run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]): the
//! interface is made from the console's layout and that file
//! ([`without_translation`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, PS_USER_DATA_REG, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, SLOT_TABLES_PS,
    StaticSampler, USER_DATA_SPACE, USER_GROUP_BASE, USER_QUAD_MASK, UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 5] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
    ("raygen", ShaderKind::Library),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A file's canonical short hash, kept inline rather than allocated at
/// every lookup, including shaders with no replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() == 16 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            u64::from_str_radix(hash, 16).ok().map(Self)
        } else {
            None
        }
    }
}

impl std::fmt::Display for ReplacementHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

type ReplacementKey = (ReplacementHash, &'static str);
type Replacements = HashMap<ReplacementKey, File>;

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// Whether the file's digest was wrong (zero: compiled without
    /// validation) and was set.
    digest_set: bool,
    bindings: Vec<Binding>,
    /// Declared size of the `b0/b1, space0` user-data cbuffer in 32-bit dwords, read from
    /// the DXIL `!dx.resources` metadata (0 when the shader does not bind `b0/b1, space0`).
    /// Checked against `HostShader::user_data_dwords()` so replacements cannot read past
    /// the bound root-constant range (GH #7/#10).
    user_data_dwords: u32,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// W8B-5: its `.views` file has `keep-translation-views` — keeps packed `t252`
    /// shifts (no `t253` `view_shifts` bind) and preserves translation `slot_views`.
    keep_translation_views: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
    /// Same program and interface compiled for the 2M-slot descriptor heap.
    wide: Option<Box<File>>,
    /// Same program compiled at shader model 6.9 (`6_9/` subdir), used where
    /// the host device runs SM 6.9 + DXR 1.2 (Shader Execution Reordering).
    at_6_9: Option<Box<File>>,
    /// V3-6.1: DXR 1.2 RayGen SER `lib_6_9` replacement (`6_9/<hash>.raygen.dxil`)
    /// paired with a compute replacement; dispatched via `ID3D12StateObject` +
    /// `DispatchRays` ONLY when `hostcaps::ser_actually_reorders()` and `LARP_RT_SER`
    /// are enabled (never fed to `CreateComputePipelineState`).
    raygen_6_9: Option<Box<File>>,
    /// Standalone 2M-heap DXR 1.2 RayGen SER `lib_6_9` replacement
    /// (`heap-2097152/6_9/<hash>.raygen.dxil`) used when no top-level
    /// `heap-2097152/<hash>.compute.dxil` parent exists.
    raygen_6_9_wide: Option<Box<File>>,
    /// V4-C3: `IndirectionTable` variant of [`Self::raygen_6_9`] (`indirection/6_9/<hash>.raygen.dxil`),
    /// loaded independently of [`Self::indirection`] so standalone indirection RayGen libraries work
    /// even when the parent compute replacement has no `indirection/` variant.
    raygen_6_9_indirection: Option<Box<File>>,
    /// V4-C3: 2M-heap `IndirectionTable` variant (`indirection/heap-2097152/6_9/<hash>.raygen.dxil`).
    raygen_6_9_indirection_wide: Option<Box<File>>,
    /// Same program compiled at shader model 6.10 (`6_10/` subdir), used where
    /// the host device runs that model with `CommittedTriangleObjectPositions()`.
    at_6_10: Option<Box<File>>,
    /// W8B-6 (`02-larpcity #6591`): compiled with `LARP_COMMITTED_GUARD` (`intel/`),
    /// selected on native Windows Intel Arc (or `LARP_COMMITTED_GUARD=1`).
    intel: Option<Box<File>>,
    /// W9B-7 (`52-larp-on-arc`): Intel Arc-only low-scratch compute shader from `intel/`
    /// with no NVIDIA/AMD base file; never selected when `!is_intel()`.
    intel_only: bool,
    /// W9B-7 (`52-larp-on-arc`): Intel Arc Battlemage 32-lane guarded RT copy (`battlemage/`),
    /// strictly gated to Intel Battlemage (`0` NVIDIA/AMD change).
    battlemage: Option<Box<File>>,
    /// V3-5.1: compiled with `-DLARP_INDIRECTION_TABLE=1` (`indirection/`), resolving
    /// virtual title view slots through `ResourceDescriptorHeap[INDIRECTION_SLOT]`.
    indirection: Option<Box<File>>,
    /// W9B-6 (Larp-Lite `bf51c70f`): pixel replacement quad-mask variant (`.quad.dxil`),
    /// its PSV0 bindings, the `USER_QUAD_MASK` user-data dword index, and its declared
    /// `b0/b1, space0` cbuffer dword count.
    quad: Option<Box<(Vec<u8>, Vec<Binding>, u32, u32)>>,
    /// W8B-4 (Mangrove `origin/vir`): opt-in distant shadow history (`LARP_SHADOW_HISTORY`).
    shadow_history: Option<Box<File>>,
    /// W8B-4 (Mangrove `origin/vir`): opt-in blue-noise shuffle (`LARP_RT_NOISE_SHUFFLE=1`).
    noise_shuffle: Option<Box<File>>,
    /// W8B-4 (Mangrove `origin/vir`): opt-in exact Wave64 XOR-tree tile reduction (`LARP_TILE_64=1`).
    tile64: Option<Box<File>>,
    /// `NM-0c`: clean-miss compute replacement (`<hash>.compute.miss.dxil`), selected
    /// strictly when `!crate::rt::expected_on()` (fixes dark cars/windows near street lamps
    /// on GTX 10xx / GTX 16xx / RDNA 1 / Polaris and `LARP_HW_RT=0` without touching RT-enabled GPUs).
    miss: Option<Box<File>>,
    /// True on the loaded clean-miss `File` itself so `apply()` strips unbound RTAS/memory
    /// root slots inherited from the original translation.
    is_miss: bool,
    /// True on synthetic parent entries created for standalone variant files
    /// (`<hash>.compute.miss.dxil`, `battlemage/<hash>.compute.dxil`, or
    /// `6_9/<hash>.raygen.dxil`) with no base `<hash>.compute.dxil` (GH #47 `b58eb3ca6ee46427`,
    /// `FN2-SHD.2`): never selected as a base replacement on RTX/RDNA when RT is active.
    miss_only: bool,
}

/// The folder of containers compiled at shader model 6.9 (DXR 1.2 SER).
const AT_6_9: &str = "6_9";
/// The folder of containers compiled at shader model 6.10.
const AT_6_10: &str = "6_10";
/// W8B-6 / W9B-7: Intel Arc Windows guarded ray-query & Intel-only low-scratch compute variants.
const INTEL_DIR: &str = "intel";
/// W9B-7: Intel Arc Battlemage 32-lane guarded RT variants (`52-larp-on-arc`).
const BATTLEMAGE_DIR: &str = "battlemage";
/// V3-5.1: `IndirectionTable`-enabled replacement variants (`LARP_INDIRECTION_TABLE=1`).
const INDIRECTION_DIR: &str = "indirection";
/// W8B-4: opt-in blue-noise decorrelation (`LARP_RT_NOISE_SHUFFLE=1`).
const NOISE_SHUFFLE_DIR: &str = "noise-shuffle";
/// W8B-4: opt-in exact Wave64 XOR-tree tile reduction (`LARP_TILE_64=1`).
const TILE64_DIR: &str = "tile64";

/// Whether the host device supports SM 6.9 + DXR 1.2 Shader Execution Reordering.
static DXR12_SER: OnceLock<bool> = OnceLock::new();
/// Whether the host device runs shader model 6.10 triangle position fetch.
static TRIANGLE_POSITIONS: OnceLock<bool> = OnceLock::new();

/// Whether any active replacement still reads the layer's position copies pool.
static POSITIONS_READ: OnceLock<bool> = OnceLock::new();

/// The programs whose replacement in use binds the layer's HDR tone-mapping constants (`b13 space50`).
static LAYER_CONSTANTS: RwLock<Option<crate::host::FastSet<ReplacementHash>>> = RwLock::new(None);

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<Replacements, String>> = OnceLock::new();
/// Content hash of the replacement folder captured at [`open`] for the warm manifest.
static READ_IDENTITY: OnceLock<[u8; 32]> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: RwLock<Option<crate::host::FastSet<ReplacementHash>>> = RwLock::new(None);

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// W11B-6a (`04-jaxe 6a57cb3`, GPL-3.0-or-later) / V6-B1c (`01-vodka d6710c4`) /
/// `W16B-2` (`02-larpcity a5f53dfc8`, #300 / #6320): all replacement shaders whose
/// triangle-only committed getters require `LARP_COMMITTED_GUARD` (`intel/` variant)
/// on AMD Windows as well. `0xb58e_b3ca_6ee4_6427` remains retired.
const AMD_COMMITTED_GUARD_HASHES: &[u64] = &[
    0x002e_93a6_cc2a_a355,
    0x0273_7aba_304c_298a,
    0x07c9_3bfb_77fe_cebb,
    0x0e64_f14f_ae06_0d04,
    0x1250_dc06_56b3_c091,
    0x1782_9ac7_1aab_4e8d,
    0x306e_8053_bb5c_7b83,
    0x32ed_072b_9f84_5048,
    0x3592_426e_3e91_42d8,
    0x36f0_4a4e_d0ad_1d9b,
    0x3adb_6fc8_6da1_1a5b,
    0x3d12_1c93_c7f9_a057,
    0x559d_9f01_84e1_5fe3,
    0x96cc_b14e_f981_fd85,
    0x9ac4_b1d1_24bf_5473,
    0xa1b2_0bc4_7e3c_9597,
    0xa74a_0746_279f_960d,
    0xaeb9_3e08_8825_0bd3,
    0xafee_a48b_bb99_13ad,
    // 0xb58e_b3ca_6ee4_6427 retired: balcony/tree single-frame GI flash (`84 <-> 185`) & 1.21x shift; translated DXIL uses host ray queries via emit/sites/table.rs.
    0xbe59_cd59_3738_e557,
    0xdbdb_f362_9872_7135,
    0xf22a_76fc_b967_ee59,
    0xfb51_5ca9_5d69_4c18,
    0xffd9_788b_a9fe_c033,
];

/// `W16A-1 #1` (`12-funk-larp 6f13867`): bypass `43e24028d4a1faef` on native Windows
/// AMD RDNA 4 (`0x75xx`) and RX 6700 XT (`0x73df`) where its replacement lacks a
/// quad-mask variant.
fn quad_fallback_adapter(native_amd: bool, device: u32) -> bool {
    native_amd && (device == 0x73df || device & 0xff00 == 0x7500)
}

fn needs_quad_translation(hash: &str, stage: &str, affected: impl FnOnce() -> bool) -> bool {
    hash.eq_ignore_ascii_case("43e24028d4a1faef") && stage == "pixel" && affected()
}

fn skip_quad_fallback(hash: &str, stage: &str) -> bool {
    if NO_HOST.load(Relaxed) {
        return false;
    }
    needs_quad_translation(hash, stage, || {
        !crate::host::on_wine()
            && crate::host::host()
                .and_then(|h| h.is_amd().then(|| h.device_id()).flatten())
                .is_some_and(|id| quad_fallback_adapter(true, id))
    })
}

/// `W17B-2` (`01-vodka 1951ae2f` + `31f7b409`, `#4431/#5267`): concrete road
/// material pixel shader (`PS_TexturedDeferred`) that takes back the title's
/// negative upscaler mip bias on its four normal-map `SampleGrad` reads only.
///
/// ButterCream builds `d4f7cbbbf181e452.pixel.hlsl` against `view_heap_layout.hlsli`
/// (`TITLE_LIMIT`/`HEAP_VIEW_SLOT`/`NULL_SLOT`), so both the 1M (`999_999` /
/// `606_783`) and 2M (`2_097_151` / `1_703_935`) heap variants are emitted.
/// It is still gated so it only runs when:
/// - the active view-heap layout matches a complete published pair (never unset
///   `(0, 1)` or half-published `(999_999, 1)` / `(999_999, 606_782)`), and
/// - the title's secondary upscaler mip bias is active without a non-zero numeric
///   `LARP_MIP_BIAS` override (`crate::sampler::secondary_bias_enabled()`, default
///   OFF in ButterCream; `manual_mip_bias` in settings is currently `untested` with
///   no runtime reader).
const ROADS: &[ReplacementKey] = &[(ReplacementHash(0xd4f7_cbbb_f181_e452), "pixel")];

fn is_packaged_road(hash: ReplacementHash, stage: &str) -> bool {
    ROADS.contains(&(hash, stage))
}

fn upscaler_bias_is_whole_for(secondary_bias: bool, mip_bias_raw: Option<&str>) -> bool {
    let by_hand = mip_bias_raw.is_some_and(|v| {
        matches!(crate::mip_bias::parse(v), crate::mip_bias::Mode::Offset(off) if off != 0.0)
    });
    secondary_bias && !by_hand
}

fn upscaler_bias_is_whole() -> bool {
    static WHOLE: OnceLock<bool> = OnceLock::new();
    *WHOLE.get_or_init(|| {
        upscaler_bias_is_whole_for(
            crate::sampler::secondary_bias_enabled(),
            std::env::var(crate::mip_bias::SWITCH).ok().as_deref(),
        )
    })
}

fn road_supported(null: u32, heap_view: u32, whole_bias: bool) -> bool {
    let known_layout =
        (null == 999_999 && heap_view == 606_783) || (null == 2_097_151 && heap_view == 1_703_935);
    known_layout && whole_bias
}

/// `W16A-11 #12` (`01-vodka 6a35f10`, #4902): reject known pre-v0.9.0 8-bit lighting-tile
/// replacement DXIL packs before gameplay or shader preparation.
const LEGACY_TILE_DXIL: &[(usize, &str)] = &[
    (300_020, "5fe06ae9c0a0377c5e9d692313bcf571d71ebe325af4b6150d550f23f230f17a"), // 1250dc0656b3c091
    (40_456, "b25889e0dae4ea5b09da4c32b3a8eb015fda98d7c4005afdcf25750d08d9c86c"), // 17829ac71aab4e8d
    (40_636, "03cea6971f8412b576b323b0c4b965f6e5ecf61cc73e3813fef27e65cd3347cb"), // 191ecaed66eea3b1
    (289_836, "1c8aa6fe2cd28629dc37f747275d893654261acb493363c663e113e4abee5158"), // 221925bf9ed4e06e
    (206_220, "0d4d4bde8430c2f8f64155a24fa78ed4834c77853af6610e9c63e4d4245cb4e5"), // 22f3f0f74693bff9
    (200_448, "0ad8cf4981adeb2674a77f2f0956c93a53972cc02dec5276d2b7fda75f855528"), // 534b3645dd344ab2
    (245_936, "90634740da783dd9c086d9894b7b5ed975f6578172e0dc5ee5c614bd60243a77"), // 693d1d787d4a22eb
    (333_200, "e76243686274626c9c66bffeced1221ae5a1a80c4d8e3bbbb16120370f513144"), // 7ec122fc9eedf367
    (219_156, "a41160ef01a098a5fdf4193136fae6da8cc9dbb6d5deb4193b6dd2ec2b52998b"), // 813783478ebb80e6
    (30_476, "2d5934c1f54dc3d05342cbff557f9ec00a45808862f93ce0261cec921cd179fa"), // a1b20bc47e3c9597
    (243_600, "0f3ee7c5a76226881e06a2c9b3eb5d86b2c3f08b6c66bade73cf3fa7c3ebf27a"), // a41f0b553a07e79d
    (42_268, "b2324d3152a35aec70ce801bae34ffdb52feb93ebbac4b4113fe7d5946c22787"), // afeea48bbb9913ad
    (12_556, "1aff90e87cb39848472d20bba7fd0a6dcb4b37c489a092626a3a2b4d4d9a614c"), // b8f3f7979d6bbc50
    (31_552, "f9490cf2c43ba8e80336bd4de589f1d0d294c3cae8d115efe54c9b52817815b6"), // e8c962358d862e3f
    (279_560, "d0b0f5d4e3003c24f989b831f47c7cf28bb7b8be35280ca871e4f6b3b1c343ab"), // fb515ca95d694c18
    (327_640, "3ff0d9f8a2da491ad60b28ee50d1464c89e0e95e8d1817621178370996a4f918"), // ffd9788ba9fec033
    (113_784, "c1c10edf3a19db0a4be9cf2f7dbe5873ebda73615196d6825b6da6119ecbef5d"), // nvidia-od/191ecaed66eea3b1
    (12_584, "3a6e1934f002089ab1c246c7460138757cd4c3989649a34a595bba84046d8eed"), // b8f3f7979d6bbc50 (larp-60fps)
    (12_540, "2327e32c3b4c18f732164daf305e0bdccce16985ef313505f31c81bcde8b61b5"), // heap-2097152/b8f3f7979d6bbc50
];

fn legacy_tile_dxil(bytes: &[u8]) -> bool {
    LEGACY_TILE_DXIL.iter().any(|&(size, digest)| {
        bytes.len() == size && blake3::hash(bytes).to_hex().as_str() == digest
    })
}

const SHADOW_OD_PATH: &str = "nvidia-od/191ecaed66eea3b1.compute.dxil";

/// W8B-6: pure predicate for `LARP_COMMITTED_GUARD` (defaults to Intel Arc on native Windows).
fn committed_guard_for(override_val: Option<&str>, is_intel_win: bool) -> bool {
    match override_val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => is_intel_win,
    }
}

/// W8B-6 / W11B-6a: pure per-program predicate for `LARP_COMMITTED_GUARD`.
/// Explicit `LARP_COMMITTED_GUARD=1/0` overrides every vendor; otherwise enabled on native
/// Windows Intel Arc (all guarded replacements) and AMD for [`AMD_COMMITTED_GUARD_HASHES`].
fn committed_guard_for_hash(
    hash: ReplacementHash,
    override_val: Option<&str>,
    is_intel_win: bool,
    is_amd: bool,
) -> bool {
    committed_guard_for(override_val, is_intel_win || (is_amd && AMD_COMMITTED_GUARD_HASHES.contains(&hash.0)))
}

/// W8B-6 / W11B-6a: true on native Windows Intel Arc, on AMD for [`AMD_COMMITTED_GUARD_HASHES`],
/// or when `LARP_COMMITTED_GUARD=1`; zero impact on NVIDIA.
fn committed_guard_for_program(hash: ReplacementHash) -> bool {
    let env = std::env::var("LARP_COMMITTED_GUARD").ok();
    if NO_HOST.load(Relaxed) {
        return committed_guard_for_hash(hash, env.as_deref(), false, false);
    }
    committed_guard_for_hash(hash, env.as_deref(), crate::host::is_intel_windows(), amd_vendor())
}

/// W9B-7 (`52-larp-on-arc`): Intel Arc architecture family used strictly to dispatch
/// Intel-only low-scratch compute (`intel/`) and Battlemage 32-lane guarded RT (`battlemage/`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntelFamily {
    Alchemist,
    Battlemage,
}

fn intel_family_for(
    override_val: Option<&str>,
    is_intel: bool,
    barycentrics: Option<bool>,
    device_id: u32,
) -> Option<IntelFamily> {
    if !is_intel {
        return None;
    }
    match override_val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("alchemist" | "a") => return Some(IntelFamily::Alchemist),
        Some("battlemage" | "b") => return Some(IntelFamily::Battlemage),
        _ => {}
    }
    if let Some(bary) = barycentrics {
        return Some(if bary { IntelFamily::Battlemage } else { IntelFamily::Alchemist });
    }
    Some(if (0xE200..=0xE2FF).contains(&device_id) {
        IntelFamily::Battlemage
    } else {
        IntelFamily::Alchemist
    })
}

fn intel_vendor() -> bool {
    !NO_HOST.load(Relaxed) && crate::host::is_intel_vendor()
}

fn intel_family() -> Option<IntelFamily> {
    if !intel_vendor() {
        return None;
    }
    let override_val = std::env::var("LARP_INTEL_FAMILY").ok();
    let bary = crate::host::initialized(crate::host::host_cell())
        .and_then(|h| crate::host::barycentrics_supported(&h.device));
    intel_family_for(override_val.as_deref(), true, bary, crate::vendor::device())
}

fn intel_low_scratch_for(override_val: Option<&str>, is_intel: bool) -> bool {
    if !is_intel {
        return false;
    }
    !override_val
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
}

/// W9B-7: strictly gated to Intel GPUs (`0` NVIDIA/AMD change); `LARP_INTEL_LOW_SCRATCH=0` opts out.
fn intel_low_scratch() -> bool {
    let env = std::env::var("LARP_INTEL_LOW_SCRATCH").ok();
    intel_low_scratch_for(env.as_deref(), intel_vendor())
}

fn battlemage_copies_for(override_val: Option<&str>, family: Option<IntelFamily>) -> bool {
    if family != Some(IntelFamily::Battlemage) {
        return false;
    }
    !override_val
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
}

/// W9B-7: Battlemage 32-lane guarded RT copies (`battlemage/`), strictly gated to Intel Battlemage.
fn battlemage_copies() -> bool {
    let env = std::env::var("LARP_BATTLEMAGE_RT_COPIES").ok();
    battlemage_copies_for(env.as_deref(), intel_family())
}

/// W9B-5 (`37-legend d3822531`, G20): extended local-shadow tile classifier (`2620618869072a85`),
/// default ON; `LARP_SHADOW_CLASSIFIER_EXT=0` falls back to the translated two-pass classifier.
const LOCAL_CLASSIFIER: &str = "2620618869072a85";

fn extended_classifier_for(val: Option<&str>) -> bool {
    !val.map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
}

fn extended_classifier() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| extended_classifier_for(std::env::var("LARP_SHADOW_CLASSIFIER_EXT").ok().as_deref()))
}

fn skip_shadow_classifier_for(hash: &str, stage: &str, extended: bool) -> bool {
    stage == "compute" && hash.eq_ignore_ascii_case(LOCAL_CLASSIFIER) && !extended
}

fn skip_shadow_classifier(hash: &str, stage: &str) -> bool {
    skip_shadow_classifier_for(hash, stage, extended_classifier())
}

/// W10B-1 / 4.0.1 (GH #7/#10, `VIBox` `e6cd302f`/`c2f138bd`, `01-vodka` `retired_shaders.rs`,
/// GPL-3.0-or-later):
/// - `6697dff15287e544` (compute, `volumetric_froxel_march.hlsli` `VOL_TILE_STRIDE = 16u`):
///   algorithmically identical to VODKA `1891845` (retired by VODKA 0.6.1 #663/#675, LarpCity
///   `08a14ff`, and VIBox `e6cd302f` for bright blocks in nightclub fog). Skipped by default;
///   set `LARP_SKIP_FROXEL_16=0` to re-enable for visual A/B.
/// - [`NVIDIA_B0_MESH_PS`]: retired (all 19 pixel replacements, including `b0e293b1b8fa5a77`,
///   `2d0cace65bc05bb2`, and `456f02b52910aabc`, are now ported to `b1, space0` to match
///   `GlobalGfx`'s pixel split). `LARP_SKIP_DEFERRED_TEXTURED` remains honored if set explicitly
///   by a future entry; no pixel replacement is currently skipped by default.
/// Both env vars use the `LARP_SKIP_` zero-cache prefix (`manifest::RUNTIME_ONLY_PREFIXES`).
const FROXEL_MARCH_16: &str = "6697dff15287e544";
const NVIDIA_B0_MESH_PS: &[&str] = &[];

fn skip_froxel_16_for(val: Option<&str>) -> bool {
    !val.map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
}

fn skip_deferred_textured_for(val: Option<&str>, is_nvidia: bool) -> bool {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => is_nvidia,
    }
}

#[cfg(test)]
fn skip_nvidia_b0_mesh_ps_for(hash: &str, stage: &str, val: Option<&str>, is_nvidia: bool) -> bool {
    stage == "pixel"
        && NVIDIA_B0_MESH_PS.iter().any(|h| h.eq_ignore_ascii_case(hash))
        && skip_deferred_textured_for(val, is_nvidia)
}

fn nvidia_vendor() -> bool {
    !NO_HOST.load(Relaxed) && crate::vendor::vendor() == crate::vendor::NVIDIA
}

fn amd_vendor() -> bool {
    !NO_HOST.load(Relaxed) && crate::vendor::vendor() == crate::vendor::AMD
}

fn skip_audited_w10b1(hash: &str, stage: &str) -> bool {
    if stage == "compute" && hash.eq_ignore_ascii_case(FROXEL_MARCH_16) {
        static SKIP: OnceLock<bool> = OnceLock::new();
        return *SKIP.get_or_init(|| skip_froxel_16_for(std::env::var("LARP_SKIP_FROXEL_16").ok().as_deref()));
    }
    if stage == "pixel" && NVIDIA_B0_MESH_PS.iter().any(|h| h.eq_ignore_ascii_case(hash)) {
        static OVERRIDE: OnceLock<Option<String>> = OnceLock::new();
        let val = OVERRIDE.get_or_init(|| std::env::var("LARP_SKIP_DEFERRED_TEXTURED").ok());
        let nvidia = nvidia_vendor();
        let skip = skip_deferred_textured_for(val.as_deref(), nvidia);
        if skip {
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, Relaxed) {
                tracing::info!(
                    nvidia,
                    count = NVIDIA_B0_MESH_PS.len(),
                    hashes = ?NVIDIA_B0_MESH_PS,
                    "shader replacements: skipping b0/space0 mesh-pipeline pixel replacements (#2811); \
                     set LARP_SKIP_DEFERRED_TEXTURED=0 to force-enable"
                );
            }
        }
        return skip;
    }
    false
}

/// W11B-6b (`47-clancy-larp a2ca94b` + `18f7b72`, after `fablinoo/kelvaroq` 0.3.1-test.46) /
/// V6-B1c (`47-clancy-larp 30603f8`, GPL-3.0-or-later): compute replacements an AMD card leaves
/// to the translation when `LARP_AMD_REPLACE_EXCLUDE` is unset. `a1bf269d5b19f025`
/// (`CS_SortRayTiles`, the scattering chain's wave32 radix sort) costs more on AMD than the
/// translation, which runs in native wave64. The remaining six are the ray-walk replacements
/// whose walks are all listed in `larp-shader::emit::sites::table` and whose console-cap loops
/// triggered AMD RX 6000/7000/9000 DRED removals. Set `LARP_AMD_REPLACE_EXCLUDE` to a list of
/// hashes (separated by spaces, commas, semicolons, or tabs) to override, or to `""` to keep
/// every replacement.
const AMD_EXCLUDED: &[&str] = &[
    "a1bf269d5b19f025",
    "0873f80dd84a3c5c",
    "32ed072b9f845048",
    "3592426e3e9142d8",
    "36f04a4ed0ad1d9b",
    "f22a76fcb967ee59",
    "f607780aa8e502d0",
];

/// `V7-D1`: opt-in pilot cohort (`LARP_BVH_LIFT_PILOT=1|on|true`, default OFF `0`) that
/// defers verified non-`positions` / non-`heap_structures` root RT compute replacements to
/// the IR-native `bvh_lift` / `sites::table` translator path for Stage 0 + `visual-guard ab`
/// + `shader_ab` parity verification.
const BVH_LIFT_PILOT_HASHES: &[&str] = &[
    // Unlisted root RT compute replacements (no `positions`, no `heap_structures`).
    "43ce3255529b200a",
    "47c46db387f30d7e",
    // Dual-covered `sites::table` / `AMD_EXCLUDED` RT compute replacements (no `positions`, no `heap_structures`).
    "32ed072b9f845048",
    "3592426e3e9142d8",
    "36f04a4ed0ad1d9b",
    "f22a76fcb967ee59",
];

fn bvh_lift_pilot_enabled_for(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn bvh_lift_pilot_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = bvh_lift_pilot_enabled_for(std::env::var("LARP_BVH_LIFT_PILOT").ok().as_deref());
        if on {
            tracing::info!(
                count = BVH_LIFT_PILOT_HASHES.len(),
                hashes = ?BVH_LIFT_PILOT_HASHES,
                "LARP_BVH_LIFT_PILOT=1: deferring {} pilot RT hashes to IR-native bvh_lift",
                BVH_LIFT_PILOT_HASHES.len()
            );
        }
        on
    })
}

fn skip_bvh_lift_pilot_for(hash: &str, stage: &str, pilot_on: bool) -> bool {
    pilot_on
        && stage == "compute"
        && BVH_LIFT_PILOT_HASHES.iter().any(|h| h.eq_ignore_ascii_case(hash))
}

fn skip_bvh_lift_pilot(hash: &str, stage: &str) -> bool {
    skip_bvh_lift_pilot_for(hash, stage, bvh_lift_pilot_enabled())
}

fn amd_excluded_for(hash: &str, stage: &str, amd: bool, asked: Option<&str>) -> bool {
    if !amd || stage != "compute" {
        return false;
    }
    match asked {
        Some(list) => list
            .split([' ', ',', ';', '\t'])
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .any(|h| h.eq_ignore_ascii_case(hash)),
        None => AMD_EXCLUDED.iter().any(|h| h.eq_ignore_ascii_case(hash)),
    }
}

fn amd_excluded(hash: &str, stage: &str) -> bool {
    static ASKED: OnceLock<Option<String>> = OnceLock::new();
    let asked = ASKED.get_or_init(|| std::env::var("LARP_AMD_REPLACE_EXCLUDE").ok());
    amd_excluded_for(hash, stage, amd_vendor(), asked.as_deref())
}

fn amd_excluded_unless_rt_off_miss_for(excluded: bool, rt_off: bool, has_miss: bool) -> bool {
    excluded && !(rt_off && has_miss)
}

/// Pure-compute `.compute.miss.dxil` variants contain zero RayQuery / console-cap
/// loops and zero RTAS bindings, so allow them on AMD when hardware RT is off
/// instead of falling through to dropped dispatches with un-cleared UAVs (GH #47).
fn amd_excluded_unless_rt_off_miss(hash: &str, stage: &str) -> bool {
    let excluded = amd_excluded(hash, stage);
    if !excluded {
        return false;
    }
    let rt_off = !NO_HOST.load(Relaxed) && !crate::rt::expected_on();
    let has_miss = rt_off
        && ReplacementHash::parse(hash)
            .and_then(|h| STAGES.iter().find(|s| s.0 == stage).map(|s| (h, s.0)))
            .and_then(|key| files().get(&key))
            .is_some_and(|f| f.miss.is_some());
    amd_excluded_unless_rt_off_miss_for(excluded, rt_off, has_miss)
}

// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
/// W9B-6: `LARP_NATIVE_QUAD` (default ON; `=0`: drawn whole), read once: replaced pixel
/// programs' draws with a quad sample mask run their `.quad.dxil` variant ([`quad_variant`]).
fn native_quad_for(val: Option<&str>) -> bool {
    !val.map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "0" | "off" | "false" | "no"))
}

pub(crate) fn native_quad() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = native_quad_for(std::env::var("LARP_NATIVE_QUAD").ok().as_deref());
        let variants = FOLDER
            .get()
            .and_then(|f| f.as_ref().ok())
            .map_or(0, |f| f.values().filter(|f| f.quad.is_some()).count());
        tracing::info!(
            on,
            variants,
            "shader replacements: replaced pixel programs' draws with a quad sample mask run their quad mask variant (LARP_NATIVE_QUAD)"
        );
        on
    })
}

/// W8B-4: `LARP_SHADOW_HISTORY` (`careful`/`1` -> `shadow-history`, `strong`/`2` -> `shadow-history-strong`).
fn shadow_history_folder_of(val: Option<&str>) -> Option<&'static str> {
    let word = val?.trim().trim_matches('"').trim().to_ascii_lowercase();
    match word.as_str() {
        "careful" | "1" | "on" | "true" | "yes" => Some("shadow-history"),
        "strong" | "2" => Some("shadow-history-strong"),
        "" | "0" | "off" | "false" | "no" => None,
        _ => {
            tracing::warn!("LARP_SHADOW_HISTORY={word}: unknown value (expected careful/1 or strong/2); off");
            None
        }
    }
}

fn shadow_history_folder() -> Option<&'static str> {
    static FOLDER: OnceLock<Option<&'static str>> = OnceLock::new();
    *FOLDER.get_or_init(|| shadow_history_folder_of(std::env::var("LARP_SHADOW_HISTORY").ok().as_deref()))
}

/// W8B-4: `LARP_RT_NOISE_SHUFFLE=1` (default OFF).
fn noise_shuffle_enabled_for(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn noise_shuffle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| noise_shuffle_enabled_for(std::env::var("LARP_RT_NOISE_SHUFFLE").ok().as_deref()))
}

/// W8B-4: `LARP_TILE_64=1` (default OFF — opt-in exact Wave64 XOR-tree tile reduction).
fn tile64_enabled_for(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn tile64_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| tile64_enabled_for(std::env::var("LARP_TILE_64").ok().as_deref()))
}

/// Cycle 13 Lane A: `2561af9577c47289` (`ptfx_CS_lightAtlas_Sprite`, RayQuery-free) and
/// Cycle 14 Lane B: `c06aa62112ffba4c` (`ptfx_CS_lightAtlas_Trail`, RayQuery-free) native
/// `[WaveSize(64)]` barrier-free `tile64/` variants. Default-ON on AMD GPUs reporting Wave64
/// support (`WaveLaneCountMin <= 64 <= WaveLaneCountMax`), with per-shader kill-switches
/// `LARP_SPRITE_WAVE64=0` and `LARP_TRAIL_WAVE64=0`.
const SPRITE_WAVE64_HASH: ReplacementHash = ReplacementHash(0x2561_af95_77c4_7289);
const TRAIL_WAVE64_HASH: ReplacementHash = ReplacementHash(0xc06a_a621_12ff_ba4c);

fn sprite_wave64_override(val: Option<&str>) -> Option<bool> {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        _ => None,
    }
}

fn sprite_wave64_allowed_by_env() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        sprite_wave64_override(std::env::var("LARP_SPRITE_WAVE64").ok().as_deref()) != Some(false)
    })
}

fn trail_wave64_allowed_by_env() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        sprite_wave64_override(std::env::var("LARP_TRAIL_WAVE64").ok().as_deref()) != Some(false)
    })
}

fn sprite_wave64_enabled_for(val: Option<&str>, is_amd: bool, waves: Option<(u32, u32)>) -> bool {
    let supports_wave64 = waves.is_some_and(|(min_w, max_w)| min_w <= 64 && max_w >= 64);
    match sprite_wave64_override(val) {
        Some(false) => false,
        Some(true) => supports_wave64,
        None => is_amd && supports_wave64,
    }
}

fn sprite_wave64_enabled() -> bool {
    if NO_HOST.load(Relaxed) {
        return false;
    }
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("LARP_SPRITE_WAVE64").ok());
    let waves = crate::host::initialized(crate::host::host_cell())
        .map(|h| crate::hostcaps::of(&h.device).waves);
    sprite_wave64_enabled_for(env.as_deref(), amd_vendor(), waves)
}

fn trail_wave64_enabled() -> bool {
    if NO_HOST.load(Relaxed) {
        return false;
    }
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("LARP_TRAIL_WAVE64").ok());
    let waves = crate::host::initialized(crate::host::host_cell())
        .map(|h| crate::hostcaps::of(&h.device).waves);
    sprite_wave64_enabled_for(env.as_deref(), amd_vendor(), waves)
}

fn is_tile64_variant_path(path: &Path) -> bool {
    let mut p = path.parent();
    for _ in 0..3 {
        let Some(dir) = p else { return false };
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else { return false };
        if name == TILE64_DIR {
            return true;
        }
        if name != INDIRECTION_DIR && name != "heap-2097152" {
            return false;
        }
        p = dir.parent();
    }
    false
}

/// Selects the overlay sub-variant of `file` given explicit flag states so unit tests
/// verify precedence across `indirection/` and opt-in overlays (`shadow-history*`,
/// `noise-shuffle`, `tile64`) without mutating process-global env state.
fn pick_overlay_for(
    file: &File,
    indirection_on: bool,
    shadow_history_on: bool,
    noise_shuffle_on: bool,
    tile64_on: bool,
) -> &File {
    let need_ind = indirection_on && file.indirection.is_some();
    fn pick_opt_in<'a>(opt: &'a File, need_ind: bool) -> Option<&'a File> {
        if need_ind { opt.indirection.as_deref() } else { Some(opt) }
    }
    if shadow_history_on
        && let Some(sh) = file.shadow_history.as_deref()
        && let Some(chosen) = pick_opt_in(sh, need_ind)
    {
        chosen
    } else if noise_shuffle_on
        && let Some(ns) = file.noise_shuffle.as_deref()
        && let Some(chosen) = pick_opt_in(ns, need_ind)
    {
        chosen
    } else if tile64_on
        && let Some(t64) = file.tile64.as_deref()
        && let Some(chosen) = pick_opt_in(t64, need_ind)
    {
        chosen
    } else if indirection_on
        && let Some(ind) = file.indirection.as_deref()
    {
        ind
    } else {
        file
    }
}

/// True when `file` binds a `RaytracingAccelerationStructure` or declares RTAS
/// structure/heap views (requires hardware DXR 1.1 ray queries when active).
fn requires_rt(file: &File) -> bool {
    !file.views.is_empty() || file.heap || file.bindings.iter().any(|b| b.structure)
}

/// Selects the active variant of `file`: rejects `intel_only` files on non-Intel GPUs
/// (`0` NVIDIA/AMD change), selects Battlemage (`battlemage/`) or guarded (`intel/`) on Intel
/// (and AMD for [`AMD_COMMITTED_GUARD_HASHES`]), active opt-in W8B-4 variants
/// (`shadow-history*`, `noise-shuffle`, `tile64`, picking their `indirection/` sub-variant
/// when `LARP_INDIRECTION_TABLE=1`), or V3-5.1 `indirection/`, then wide-heap
/// (`heap-2097152/`) on 2M-slot heaps, then SM 6.10 (`6_10/`), then SM 6.9 (`6_9/`), else base.
fn select_variant_for_env(
    hash: ReplacementHash,
    file: &File,
    rt_active: bool,
    tile64_on: bool,
    indirection_on: bool,
    battlemage_on: bool,
    wide_heap: bool,
) -> Option<&File> {
    if file.intel_only && !intel_low_scratch() {
        return None;
    }
    if !rt_active {
        let miss = if indirection_on {
            file.indirection
                .as_deref()
                .and_then(|i| i.miss.as_deref())
                .or(file.miss.as_deref())
        } else {
            file.miss.as_deref()
        };
        if let Some(miss) = miss {
            return if wide_heap {
                miss.wide.as_deref().or(Some(miss))
            } else {
                Some(miss)
            };
        }
        // When RT is off and no clean-miss variant exists, skip RTAS-dependent
        // replacements cleanly rather than handing a DXR 1.1 RayQuery shader to
        // a non-RT host (prevents 46x fallback WARNs on GTX 10xx/16xx and bogus
        // `positions_read=true` with RT off; GH #62/#65).
        if requires_rt(file) || file.miss_only {
            return None;
        }
    }
    if file.miss_only {
        if battlemage_on
            && let Some(bmg) = file.battlemage.as_deref()
        {
            let overlay = if indirection_on
                && let Some(ind) = bmg.indirection.as_deref()
            {
                ind
            } else {
                bmg
            };
            return if wide_heap {
                overlay.wide.as_deref()
            } else {
                Some(overlay)
            };
        }
        return None;
    }
    let overlay = if battlemage_on
        && let Some(bmg) = file.battlemage.as_deref()
    {
        if indirection_on && let Some(ind) = bmg.indirection.as_deref() {
            ind
        } else {
            bmg
        }
    } else if committed_guard_for_program(hash) {
        if let Some(intel) = file.intel.as_deref() {
            if indirection_on && let Some(ind) = intel.indirection.as_deref() {
                ind
            } else {
                intel
            }
        } else if AMD_COMMITTED_GUARD_HASHES.contains(&hash.0) {
            tracing::debug!(hash = %format!("{:016x}", hash.0), "shader replacement: no guarded intel/ build, using translation (#6320)");
            return None;
        } else {
            pick_overlay_for(
                file,
                indirection_on,
                shadow_history_folder().is_some(),
                noise_shuffle_enabled(),
                tile64_on,
            )
        }
    } else {
        pick_overlay_for(
            file,
            indirection_on,
            shadow_history_folder().is_some(),
            noise_shuffle_enabled(),
            tile64_on,
        )
    };
    let base = if wide_heap {
        overlay.wide.as_deref()?
    } else {
        overlay
    };
    if let Some(at) = &base.at_6_10
        && TRIANGLE_POSITIONS.get().copied().unwrap_or(false)
    {
        return Some(&**at);
    }
    if let Some(at) = &base.at_6_9
        && DXR12_SER.get().copied().unwrap_or(false)
    {
        return Some(&**at);
    }
    Some(base)
}

fn select_variant_for_tile64(
    hash: ReplacementHash,
    file: &File,
    rt_active: bool,
    tile64_on: bool,
) -> Option<&File> {
    select_variant_for_env(
        hash,
        file,
        rt_active,
        tile64_on,
        larp_shader::emit::indirection_table_enabled(),
        battlemage_copies(),
        larp_shader::emit::view_heap_limit() == (1 << 21) - 1,
    )
}

fn select_variant_for(hash: ReplacementHash, file: &File, rt_active: bool) -> Option<&File> {
    let tile64_on = tile64_enabled()
        || (hash == SPRITE_WAVE64_HASH && sprite_wave64_enabled())
        || (hash == TRAIL_WAVE64_HASH && trail_wave64_enabled());
    select_variant_for_tile64(hash, file, rt_active, tile64_on)
}

fn select_variant(hash: ReplacementHash, file: &File) -> Option<&File> {
    let rt_active = if NO_HOST.load(Relaxed) {
        true
    } else {
        crate::rt::expected_on()
    };
    select_variant_for(hash, file, rt_active)
}

/// `CS_GenerateMaterialMasks`, one of the five programs with a raw form (`crate::rrraw`).
const RAW_MATERIAL: ReplacementKey = (ReplacementHash(0xf0c9_1b4d_2578_f5bf), "compute");

/// True when `(hash, stage)` is `CS_GenerateMaterialMasks` and raw reflections
/// (`LARP_RR_RAW`) are requested, so the translated `rr_raw` sibling runs instead.
#[inline]
fn skip_raw_material(hash: ReplacementHash, stage: &str) -> bool {
    (hash, stage) == RAW_MATERIAL && crate::rrraw::requested()
}

#[inline]
fn skip_raw_material_str(hash: &str, stage: &str) -> bool {
    stage == RAW_MATERIAL.1
        && hash.eq_ignore_ascii_case("f0c91b4d2578f5bf")
        && crate::rrraw::requested()
}

/// The usable file for program `hash` of `stage`.
fn file(hash: ReplacementHash, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    if skip_raw_material(hash, stage) {
        return None;
    }
    if is_packaged_road(hash, stage)
        && !road_supported(
            larp_shader::emit::view_heap_limit(),
            larp_shader::emit::heap_view_slot(),
            upscaler_bias_is_whole(),
        )
    {
        return None;
    }
    let file = files().get(&(hash, stage))?;
    select_variant(hash, file)
}

/// True when an active replacement DXIL exists for `(hash, stage)` and binds
/// any immediate sampler in `space0` (`s<n> space0`). Those shaders must keep
/// `space0` samplers during translation so `shader_replace::apply` accepts them
/// (and fall back cleanly to a bespoke root signature).
pub(crate) fn binds_space0_sampler(hash: &str, stage: &str) -> bool {
    if FOLDER.get().and_then(|f| f.as_ref().ok()).is_none()
        || skipped_by_filter(hash)
        || skip_gated_mesh_foliage(hash, stage)
        || skip_shadow_classifier(hash, stage)
        || skip_audited_w10b1(hash, stage)
        || skip_bvh_lift_pilot(hash, stage)
        || skip_quad_fallback(hash, stage)
        || skip_raw_material_str(hash, stage)
        || amd_excluded_unless_rt_off_miss(hash, stage)
    {
        return false;
    }
    ReplacementHash::parse(hash)
        .and_then(|h| file(h, stage))
        .is_some_and(|f| f.bindings.iter().any(|b| b.kind == 1 && b.space == SAMPLER_SPACE))
}

/// Said once by the host when its device is made (`crate::vendor::at_device`).
pub(crate) fn set_dxr12_ser(supported: bool) {
    let set = *DXR12_SER.get_or_init(|| supported);
    let (at_6_9, raygen_6_9) = FOLDER
        .get()
        .and_then(|f| f.as_ref().ok())
        .map_or((0, 0), |f| {
            (
                f.values().filter(|f| f.at_6_9.is_some()).count(),
                f.values()
                    .filter(|f| f.raygen_6_9.is_some() || f.raygen_6_9_wide.is_some())
                    .count(),
            )
        });
    tracing::info!(
        supported = set,
        reorders = crate::hostcaps::ser_actually_reorders(),
        rt_ser_active = rt_ser_enabled(),
        replacements_at_6_9 = at_6_9,
        ser_raygen_pipelines = raygen_6_9,
        "host device: shader model 6.9 / DXR 1.2 (Shader Execution Reordering)"
    );
}

/// Said once by the host when its device is made (`crate::posfetch::after_device`).
pub(crate) fn set_triangle_positions(supported: bool) {
    let set = *TRIANGLE_POSITIONS.get_or_init(|| supported);
    let at_6_10 = FOLDER
        .get()
        .and_then(|f| f.as_ref().ok())
        .map_or(0, |f| f.values().filter(|f| f.at_6_10.is_some()).count());
    let read = positions_read();
    crate::posfetch::set_covered(set && !read);
    tracing::info!(
        supported = set,
        replacements_at_6_10 = at_6_10,
        positions_pool_read = read,
        "host device: shader model 6.10 (triangle corners from the structure)"
    );
}

/// Whether any active replacement (or native `sites::TABLE` `PoolQuery` shader when
/// `LARP_SHADER_REPLACE=0` on a pre-SM-6.10 RT host) reads the layer's triangle-positions pool
/// (`u<SLOT_POOL> space1`). While none does, `crate::rt` skips writing copies.
pub(crate) fn positions_read() -> bool {
    *POSITIONS_READ.get_or_init(|| {
        let read = if switched_off() {
            crate::rt::expected_on() && !triangle_positions_supported()
        } else {
            FOLDER
                .get()
                .and_then(|f| f.as_ref().ok())
                .is_none_or(|files| {
                    files.iter().any(|(&(hash, _), f)| select_variant(hash, f).is_some_and(reads_positions))
                })
        };
        tracing::info!(read, "shader replacements: the triangles' positions read from the layer's copies");
        read
    })
}

/// Whether the host device runs shader model 6.10 triangle position fetch.
pub(crate) fn triangle_positions_supported() -> bool {
    TRIANGLE_POSITIONS.get().copied().unwrap_or(false)
}

/// Whether the host device reports shader model 6.9 / DXR 1.2 SER support.
pub(crate) fn dxr12_ser_supported() -> bool {
    DXR12_SER.get().copied().unwrap_or(false)
}

/// V3-6.1 / 4.0.1 (GH #10E/#13): pure gate for `LARP_RT_SER`. Defaults to opt-in OFF when
/// unset (`None`); `auto`/`1`/`on`/`true`/`yes` = enabled ONLY when the host supports
/// SM 6.9 + DXR 1.2 AND hardware actually reorders threads via `hostcaps::ser_actually_reorders()`.
fn rt_ser_policy_for(override_val: Option<&str>, dxr12_ser: bool, actually_reorders: bool) -> bool {
    if !dxr12_ser || !actually_reorders {
        return false;
    }
    matches!(
        override_val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes" | "auto")
    )
}

/// Pure `OnceLock`-backed evaluator for [`rt_ser_enabled`]: does NOT latch
/// before `dxr12_ser` has been initialized by [`set_dxr12_ser`], and reads
/// `LARP_RT_SER` at most once once hardware capability is known.
fn rt_ser_cached_with<F: FnOnce() -> Option<String>>(
    cell: &OnceLock<bool>,
    dxr12_ser: Option<bool>,
    actually_reorders: bool,
    read_env: F,
) -> bool {
    if let Some(&cached) = cell.get() {
        return cached;
    }
    let Some(dxr12_ser) = dxr12_ser else {
        return false;
    };
    *cell.get_or_init(|| {
        if !dxr12_ser || !actually_reorders {
            return false;
        }
        let env = read_env();
        rt_ser_policy_for(env.as_deref(), dxr12_ser, actually_reorders)
    })
}

/// V3-6.1 / V4-D4: whether DXR 1.2 RayGen SER (`lib_6_9` `ID3D12StateObject` + `DispatchRays`)
/// is active for eligible RT compute shaders on this host. Cached in a `OnceLock` once
/// [`set_dxr12_ser`] publishes device support so `std::env::var("LARP_RT_SER")` and
/// ASCII lowercasing never run repeatedly on hot/lookup paths.
pub(crate) fn rt_ser_enabled() -> bool {
    if NO_HOST.load(Relaxed) {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    rt_ser_cached_with(
        &ENABLED,
        DXR12_SER.get().copied(),
        crate::hostcaps::ser_actually_reorders(),
        || std::env::var("LARP_RT_SER").ok(),
    )
}

/// Per-entry content identity for `(hash, stage)` used by `pipeline::manifest`
/// v2 (`W8C-5`, `02-larpcity #5983`): hashes ONLY the active selected variant
/// (`dxil` bytes + `.views` + `.interface`) so editing one replacement shader
/// invalidates only the pipelines that actually reference it.
pub(crate) fn entry_identity(hash: &str, stage: &str) -> [u8; 32] {
    if switched_off()
        || FOLDER.get().and_then(|f| f.as_ref().ok()).is_none()
        || skipped_by_filter(hash)
        || skip_gated_mesh_foliage(hash, stage)
        || skip_shadow_classifier(hash, stage)
        || skip_audited_w10b1(hash, stage)
        || skip_bvh_lift_pilot(hash, stage)
        || skip_quad_fallback(hash, stage)
        || skip_raw_material_str(hash, stage)
        || amd_excluded_unless_rt_off_miss(hash, stage)
    {
        return *blake3::hash(b"entry-replace:none").as_bytes();
    }
    let Some(f) = ReplacementHash::parse(hash).and_then(|h| file(h, stage)) else {
        return *blake3::hash(b"entry-replace:none").as_bytes();
    };
    let mut h = blake3::Hasher::new();
    h.update(b"entry-replace-v2");
    h.update(&(f.bytes.len() as u64).to_le_bytes());
    h.update(&f.bytes);
    h.update(&[u8::from(f.heap), u8::from(f.keep_translation_views)]);
    h.update(&(f.views.len() as u64).to_le_bytes());
    for v in &f.views {
        h.update(&[v.k, v.slot, u8::from(v.positions)]);
        h.update(&v.dword.to_le_bytes());
    }
    if let Some(iface) = &f.interface {
        h.update(&[1, u8::from(iface.group_base.is_some()), u8::from(iface.strides)]);
        h.update(&iface.group_base.unwrap_or(0).to_le_bytes());
        h.update(&(iface.samplers.len() as u64).to_le_bytes());
        for (words, comp) in &iface.samplers {
            for w in words {
                h.update(&w.to_le_bytes());
            }
            h.update(&[u8::from(*comp)]);
        }
    } else {
        h.update(&[0]);
    }
    if let Some(q) = f.quad.as_deref().filter(|_| native_quad()) {
        h.update(&[1]);
        h.update(&q.2.to_le_bytes());
        h.update(&(q.0.len() as u64).to_le_bytes());
        h.update(&q.0);
    } else {
        h.update(&[0]);
    }
    *h.finalize().as_bytes()
}

/// Content identity of the replacement shader folder for `pipeline::manifest`.
#[allow(dead_code)]
pub(crate) fn identity() -> [u8; 32] {
    if let Some(id) = READ_IDENTITY.get() {
        return *id;
    }
    if switched_off() {
        return *blake3::hash(b"shader-replace:off").as_bytes();
    }
    folder()
        .map(|dir| folder_identity(&dir))
        .unwrap_or_else(|_| *blake3::hash(b"shader-replace:missing").as_bytes())
}

fn folder_identity(dir: &Path) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"shader-replace-v2");
    hash.update(&[
        u8::from(extended_classifier()),
        u8::from(native_quad()),
        u8::from(larp_shader::emit::indirection_table_enabled()),
        u8::from(intel_low_scratch()),
        u8::from(battlemage_copies()),
        u8::from(upscaler_bias_is_whole()),
        u8::from(sprite_wave64_allowed_by_env()),
        u8::from(trail_wave64_allowed_by_env()),
    ]);
    let mut subdirs: Vec<String> = vec![
        String::new(),
        AT_6_9.to_owned(),
        AT_6_10.to_owned(),
        "heap-2097152".to_owned(),
        "heap-2097152/6_9".to_owned(),
        "heap-2097152/6_10".to_owned(),
        INDIRECTION_DIR.to_owned(),
        format!("{INDIRECTION_DIR}/heap-2097152"),
        format!("{INDIRECTION_DIR}/{AT_6_9}"),
        format!("{INDIRECTION_DIR}/heap-2097152/{AT_6_9}"),
        format!("{INDIRECTION_DIR}/{AT_6_10}"),
        format!("{INDIRECTION_DIR}/heap-2097152/{AT_6_10}"),
        INTEL_DIR.to_owned(),
        format!("{INTEL_DIR}/heap-2097152"),
        format!("{INTEL_DIR}/{INDIRECTION_DIR}"),
        format!("{INTEL_DIR}/{INDIRECTION_DIR}/heap-2097152"),
        BATTLEMAGE_DIR.to_owned(),
        format!("{BATTLEMAGE_DIR}/heap-2097152"),
        format!("{BATTLEMAGE_DIR}/{INDIRECTION_DIR}"),
        format!("{BATTLEMAGE_DIR}/{INDIRECTION_DIR}/heap-2097152"),
    ];
    if let Some(sh) = shadow_history_folder() {
        subdirs.push(sh.to_owned());
        subdirs.push(format!("{sh}/heap-2097152"));
        subdirs.push(format!("{sh}/{INDIRECTION_DIR}"));
        subdirs.push(format!("{sh}/{INDIRECTION_DIR}/heap-2097152"));
    }
    if noise_shuffle_enabled() {
        subdirs.push(NOISE_SHUFFLE_DIR.to_owned());
        subdirs.push(format!("{NOISE_SHUFFLE_DIR}/heap-2097152"));
        subdirs.push(format!("{NOISE_SHUFFLE_DIR}/{INDIRECTION_DIR}"));
        subdirs.push(format!("{NOISE_SHUFFLE_DIR}/{INDIRECTION_DIR}/heap-2097152"));
    }
    if tile64_enabled() {
        subdirs.push(TILE64_DIR.to_owned());
        subdirs.push(format!("{TILE64_DIR}/heap-2097152"));
        subdirs.push(format!("{TILE64_DIR}/{INDIRECTION_DIR}"));
        subdirs.push(format!("{TILE64_DIR}/{INDIRECTION_DIR}/heap-2097152"));
    } else {
        for (allowed, target_hash) in [
            (sprite_wave64_allowed_by_env(), SPRITE_WAVE64_HASH),
            (trail_wave64_allowed_by_env(), TRAIL_WAVE64_HASH),
        ] {
            if !allowed {
                continue;
            }
            let name = format!("{target_hash}.compute.dxil");
            for sub in [
                TILE64_DIR,
                "tile64/heap-2097152",
                "tile64/indirection",
                "tile64/indirection/heap-2097152",
            ] {
                let path = dir.join(sub).join(&name);
                hash.update(&(sub.len() as u64).to_le_bytes());
                hash.update(sub.as_bytes());
                if let Ok(bytes) = std::fs::read(&path) {
                    hash.update(&(bytes.len() as u64).to_le_bytes());
                    hash.update(&bytes);
                } else {
                    hash.update(&0u64.to_le_bytes());
                }
            }
        }
    }
    for sub in &subdirs {
        let sub_dir = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        hash.update(&(sub.len() as u64).to_le_bytes());
        hash.update(sub.as_bytes());
        let mut entries: Vec<(String, PathBuf)> = std::fs::read_dir(&sub_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                p.is_file().then(|| (e.file_name().to_string_lossy().into_owned(), p))
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        hash.update(&(entries.len() as u64).to_le_bytes());
        for (name, path) in entries {
            hash.update(&(name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            if let Ok(bytes) = std::fs::read(&path) {
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(&bytes);
            } else {
                hash.update(&0u64.to_le_bytes());
            }
        }
    }
    *hash.finalize().as_bytes()
}

/// Reads the folder, once. Called at the start of `larp run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for.
pub fn open() -> Result<(), String> {
    FOLDER
        .get_or_init(|| {
            if switched_off() {
                let _ = READ_IDENTITY.set(*blake3::hash(b"shader-replace:off").as_bytes());
                tracing::info!(
                    "shader replacements: off (LARP_SHADER_REPLACE=0), every shader is the translation's"
                );
                return Ok(HashMap::new());
            }
            folder_with_kind().and_then(|(dir, bundled)| {
                let _ = READ_IDENTITY.set(folder_identity(&dir));
                read(&dir, bundled)
            })
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

/// `LARP_SHADER_REPLACE=0` (or `off`): no replacement is read and every
/// shader is the translation's, to tell a fault that goes with a
/// replacement from one that does not without moving the folder.
pub(crate) fn switched_off() -> bool {
    std::env::var("LARP_SHADER_REPLACE").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "none"))
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static Replacements {
    FOLDER.get().and_then(|f| f.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

/// Active replacements that cannot be used with the wide descriptor heap.
pub(super) fn missing_wide_variants() -> usize {
    let intel_on = intel_low_scratch();
    FOLDER
        .get()
        .and_then(|folder| folder.as_ref().ok())
        .map_or(0, |files| {
            files
                .values()
                .filter(|file| (!file.intel_only || intel_on) && !file.miss_only && file.wide.is_none())
                .count()
        })
}

/// Candidate default `shader-replace` folders for an executable living in `at`.
/// Both 1-level-up (`target\release\larp.exe`) and 2-levels-up
/// (`target\<triple>\release\larp.exe`) ancestors count ONLY when named `target`
/// (`09-darner f98c0f45`), so a release exe never picks up an unrelated parent
/// `shader-replace/` folder further up the drive.
fn candidates(at: &Path) -> Vec<PathBuf> {
    let is_target = |d: &&Path| d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("target"));
    let up = at.parent().filter(is_target);
    let two_up = at.parent().and_then(Path::parent).filter(is_target);
    [Some(at), up, two_up]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace"))
        .collect()
}

fn dir_has_dxil(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    entries.flatten().any(|entry| {
        let path = entry.path();
        std::fs::metadata(&path).is_ok_and(|m| m.is_file())
            && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("dxil"))
    })
}

/// Skip an empty or HLSL-source-only `shader-replace` beside a Cargo exe when
/// `target/shader-replace` has compiled `.dxil` replacements (`#6839`).
fn first_folder(looked: &[PathBuf]) -> Option<PathBuf> {
    let first = looked.iter().find(|d| d.is_dir())?;
    if let [beside, output, ..] = looked
        && first == beside
        && output.parent().and_then(Path::file_name).is_some_and(|n| n.eq_ignore_ascii_case("target"))
        && !dir_has_dxil(beside)
        && dir_has_dxil(output)
    {
        return Some(output.clone());
    }
    Some(first.clone())
}

/// Whether a `LARP_SHADER_REPLACE`-named folder is the packaged folder beside `exe`
/// (including via a relative or uncanonicalized path).
fn is_packaged_folder(dir: &Path, exe: &Path) -> bool {
    let Some(parent) = exe.parent() else { return false };
    let beside = parent.join("shader-replace");
    dir == beside || matches!((dir.canonicalize(), beside.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// W11A-24c (`02-larpcity 719b7e4e`): default candidates and `<exe_dir>/shader-replace`
/// (even when explicitly named by a packaged launcher) are treated as bundled; custom
/// `LARP_SHADER_REPLACE` folders remain user-supplied so in-memory digest repair stays on.
fn is_bundled_folder(named: Option<&Path>, exe: Option<&Path>) -> bool {
    match named {
        Some(dir) => exe.is_some_and(|e| is_packaged_folder(dir, e)),
        None => true,
    }
}

/// The replacements' folder and whether it is bundled (strict DXIL digest verification)
/// rather than a user-supplied override folder (in-memory digest repair allowed).
fn folder_with_kind() -> Result<(PathBuf, bool), String> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE") {
        let dir = PathBuf::from(dir);
        let exe = std::env::current_exe().ok();
        let bundled = is_bundled_folder(Some(&dir), exe.as_deref());
        return Ok((dir, bundled));
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    let dir = first_folder(&looked).ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })?;
    Ok((dir, true))
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set (and not
/// [`switched_off`]), else the first valid candidate of [`candidates`].
pub(crate) fn folder() -> Result<PathBuf, String> {
    folder_with_kind().map(|(dir, _)| dir)
}

/// Non-shader metadata files shipped inside packaged replacement folders
/// (`shipped-shaders.txt`, `README.md`) ignored during directory scans so
/// release logs report `refused=0` without hiding misnamed `.dxil`/`.views`/`.interface` files.
#[inline]
fn is_ignored_metadata_file(name: &str) -> bool {
    name.eq_ignore_ascii_case("shipped-shaders.txt") || name.eq_ignore_ascii_case("README.md")
}

fn read(dir: &Path, bundled: bool) -> Result<Replacements, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    // W9B-6 (Larp-Lite bf51c70f): generated quad-mask sidecars (`.quad`, `.quad.hlsl`, `.quad.dxil`)
    // are attached to their parent pixel replacement below rather than loaded as standalone entries.
    let mut quad_dwords: HashMap<ReplacementKey, u32> = HashMap::new();
    let paths: Vec<PathBuf> = paths
        .into_iter()
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if is_ignored_metadata_file(name)
                || name.ends_with(".quad.hlsl")
                || name.ends_with(".quad.dxil")
                || name.ends_with(".miss.dxil")
            {
                return false;
            }
            if let Some((hash, stage, _)) = key(name, ".quad") {
                if let Ok(text) = std::fs::read_to_string(p)
                    && let Ok(dword) = text.trim().parse::<u32>()
                {
                    quad_dwords.insert((hash, stage), dword);
                }
                return false;
            }
            true
        })
        .collect();
    // `<hash>.<stage>.hdr.dxil`: native HDR tone-mapping replacement (`crate::tonemap`),
    // superseding the plain `.dxil` only when HDR tone mapping is asked for at startup.
    let tonemap = crate::tonemap::wanted();
    // On by default (`DropItLikeItsHot` #257 / larp-frontier RC7): `LARP_HDR_PQ_REBUILD=0` skips it.
    let pq_rebuild = !std::env::var("LARP_HDR_PQ_REBUILD")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
    let mut legacy = Vec::new();
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let hdr = name.ends_with(".hdr.dxil");
        if hdr && !tonemap {
            continue;
        }
        if !rebuilt_pq_taken(name, pq_rebuild) {
            tracing::info!(
                file = %path.display(),
                "shader replacement: rebuilt PQ output HDR tone mapping left out (LARP_HDR_PQ_REBUILD=0)"
            );
            continue;
        }
        if hdr && REBUILT_PQ_OUTPUT.iter().any(|h| name.starts_with(h)) {
            tracing::info!(
                file = %path.display(),
                "shader replacement: rebuilt PQ output HDR tone mapping taken (LARP_HDR_PQ_REBUILD)"
            );
        }
        match load(&path, bundled) {
            Ok((key, file)) => {
                if key.1 == "compute" && legacy_tile_dxil(&file.bytes) {
                    legacy.push(format!("{}.compute.dxil", key.0));
                }
                if hdr {
                    tracing::info!(file = %path.display(), "shader replacement: HDR tone mapping (crate::tonemap)");
                }
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    let od = dir.join(SHADOW_OD_PATH);
    if od.metadata().is_ok_and(|meta| {
        meta.is_file() && LEGACY_TILE_DXIL.iter().any(|&(size, _)| meta.len() == size as u64)
    }) && std::fs::read(&od).is_ok_and(|bytes| legacy_tile_dxil(&bytes))
    {
        legacy.push(SHADOW_OD_PATH.to_owned());
    }
    if !legacy.is_empty() {
        return Err(format!(
            "Incompatible 8-bit lighting-tile replacement shaders detected in {}. Affected files: {}",
            dir.display(),
            legacy.join(", ")
        ));
    }
    let mut unmatched_views: Vec<(ReplacementKey, PathBuf)> = Vec::new();
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let Some((hash, stage, _)) = key(name, ".views") else {
            refused += 1;
            tracing::warn!(
                file = %path.display(),
                "shader replacement refused: not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views; the translation is used"
            );
            continue;
        };
        let k = (hash, stage);
        if !files.contains_key(&k) {
            // Defer until standalone `battlemage/` and `6_9/` entries are scanned so a
            // top-level `<hash>.compute.views` can serve as fallback metadata without refusal.
            unmatched_views.push((k, path));
            continue;
        }
        match views(&path) {
            Ok((views, heap, keep_translation_views)) => {
                let file = files.get_mut(&k).expect("checked above");
                file.views = views;
                file.heap = heap;
                file.keep_translation_views = keep_translation_views;
            }
            Err(why) => {
                // The container was written to trace these views: without them it is not used.
                let name = files.remove(&k).map(|f| f.path.display().to_string()).unwrap_or_default();
                refused += 1;
                tracing::warn!(
                    file = %path.display(),
                    "shader replacement refused: {why}; the replacement {name} beside it is not used; the translation is used"
                );
            }
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    // A wide variant inherits the portable file's interface and structure views.
    // Only installed replacements qualify, so removing one also removes its variant.
    let load_child = |parent: &File, path: &Path, label: &str, refused: &mut u64| -> Option<File> {
        if !path.is_file() {
            return None;
        }
        match load(path, bundled) {
            Ok((_, mut child)) => {
                child.views.clone_from(&parent.views);
                child.interface.clone_from(&parent.interface);
                child.heap = parent.heap;
                child.keep_translation_views = parent.keep_translation_views;
                Some(child)
            }
            Err(why) => {
                *refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement ({label}) refused: {why}");
                None
            }
        }
    };
    fn apply_views_tree(target: &mut File, v: &[View], heap: bool, keep_translation_views: bool) {
        target.views = v.to_vec();
        target.heap = heap;
        target.keep_translation_views = keep_translation_views;
        if let Some(w) = target.wide.as_deref_mut() {
            w.views = v.to_vec();
            w.heap = heap;
            w.keep_translation_views = keep_translation_views;
        }
        if let Some(ind) = target.indirection.as_deref_mut() {
            apply_views_tree(ind, v, heap, keep_translation_views);
        }
    }
    fn empty_standalone_parent(path: PathBuf) -> File {
        File {
            path,
            bytes: Vec::new(),
            digest_set: false,
            bindings: Vec::new(),
            user_data_dwords: 0,
            views: Vec::new(),
            heap: false,
            keep_translation_views: false,
            interface: None,
            wide: None,
            at_6_9: None,
            raygen_6_9: None,
            raygen_6_9_wide: None,
            raygen_6_9_indirection: None,
            raygen_6_9_indirection_wide: None,
            at_6_10: None,
            intel: None,
            intel_only: false,
            battlemage: None,
            indirection: None,
            quad: None,
            shadow_history: None,
            noise_shuffle: None,
            tile64: None,
            miss: None,
            is_miss: false,
            miss_only: true,
        }
    }
    let read_sidecar_views = |path: &Path, label: &str, refused: &mut u64| -> Option<Result<(Vec<View>, bool, bool), ()>> {
        if !path.is_file() {
            return None;
        }
        match views(path) {
            Ok(parsed) => Some(Ok(parsed)),
            Err(why) => {
                *refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement ({label}) views refused: {why}");
                Some(Err(()))
            }
        }
    };
    let load_overlay = |parent: &File, sub: &Path, label: &str, refused: &mut u64| -> Option<Box<File>> {
        let fname = parent.path.file_name()?;
        let mut child = load_child(parent, &sub.join(fname), label, refused)?;
        if let Some(wide) = load_child(parent, &sub.join("heap-2097152").join(fname), &format!("{label} wide"), refused) {
            child.wide = Some(Box::new(wide));
        }
        Some(Box::new(child))
    };
    let load_overlay_named =
        |parent: &File, sub: &Path, fname: &str, label: &str, refused: &mut u64| -> Option<Box<File>> {
            let mut child = load_child(parent, &sub.join(fname), label, refused)?;
            if let Some(wide) =
                load_child(parent, &sub.join("heap-2097152").join(fname), &format!("{label} wide"), refused)
            {
                child.wide = Some(Box::new(wide));
            }
            Some(Box::new(child))
        };
    let attach_model = |parent: &mut File, sub: &Path, label: &str, is_6_10: bool, refused: &mut u64| {
        let Some(fname) = parent.path.file_name() else { return };
        let path = sub.join(fname);
        if path.is_file() {
            match load(&path, bundled) {
                Ok((_, mut at)) => {
                    at.views.clone_from(&parent.views);
                    at.interface.clone_from(&parent.interface);
                    at.heap = parent.heap;
                    at.keep_translation_views = parent.keep_translation_views;
                    if is_6_10 {
                        parent.at_6_10 = Some(Box::new(at));
                    } else {
                        parent.at_6_9 = Some(Box::new(at));
                    }
                }
                Err(why) => {
                    *refused += 1;
                    tracing::warn!(
                        file = %path.display(),
                        "shader replacement at shader model {label} refused: {why}; the 6.6 file is used"
                    );
                }
            }
        }
    };
    let attach_miss = |target: &mut File, miss_dir: &Path, key: ReplacementKey, refused: &mut u64| {
        if key.1 != "compute" {
            return;
        }
        let mpath = miss_dir.join(format!("{}.compute.miss.dxil", key.0));
        if !mpath.is_file() {
            return;
        }
        match load(&mpath, bundled) {
            Ok((_, mut m)) => {
                // Clean-miss shaders do not trace acceleration structures (`views`/`heap` stay empty).
                m.interface.clone_from(&target.interface);
                m.keep_translation_views = target.keep_translation_views;
                m.is_miss = true;
                let wpath = miss_dir
                    .join("heap-2097152")
                    .join(format!("{}.compute.miss.dxil", key.0));
                if wpath.is_file() {
                    match load(&wpath, bundled) {
                        Ok((_, mut wm)) => {
                            wm.interface.clone_from(&target.interface);
                            wm.keep_translation_views = target.keep_translation_views;
                            wm.is_miss = true;
                            m.wide = Some(Box::new(wm));
                        }
                        Err(why) => {
                            *refused += 1;
                            tracing::warn!(
                                file = %wpath.display(),
                                "wide clean-miss shader replacement refused: {why}"
                            );
                        }
                    }
                }
                target.miss = Some(Box::new(m));
            }
            Err(why) => {
                *refused += 1;
                tracing::warn!(
                    file = %mpath.display(),
                    "clean-miss shader replacement refused: {why}"
                );
            }
        }
    };
    let attach_quad = |target: &mut File, quad_dir: &Path, key: ReplacementKey, refused: &mut u64| {
        let Some(&dword) = quad_dwords.get(&key) else {
            return;
        };
        let qpath = quad_dir.join(format!("{}.{}.quad.dxil", key.0, key.1));
        if !qpath.is_file() {
            return;
        }
        match load(&qpath, bundled) {
            Ok((_, q)) => {
                target.quad = Some(Box::new((q.bytes, q.bindings, dword, q.user_data_dwords)));
            }
            Err(why) => {
                *refused += 1;
                tracing::warn!(
                    file = %qpath.display(),
                    "shader replacement's quad mask variant refused: {why}; its draws with a quad sample mask are drawn whole"
                );
            }
        }
    };
    let load_raygen = |parent: &File, sub: &Path, key: ReplacementKey, label: &str, refused: &mut u64| -> Option<Box<File>> {
        if key.1 != "compute" {
            return None;
        }
        let path = sub.join(format!("{}.raygen.dxil", key.0));
        if !path.is_file() {
            return None;
        }
        match load(&path, bundled) {
            Ok((_, mut rg)) => {
                rg.views.clone_from(&parent.views);
                rg.interface.clone_from(&parent.interface);
                rg.heap = parent.heap;
                rg.keep_translation_views = parent.keep_translation_views;
                Some(Box::new(rg))
            }
            Err(why) => {
                *refused += 1;
                tracing::warn!(
                    file = %path.display(),
                    "DXR 1.2 RayGen SER shader ({label}) refused: {why}; the compute replacement is used"
                );
                None
            }
        }
    };
    let dir_6_9 = dir.join(AT_6_9);
    let dir_6_10 = dir.join(AT_6_10);
    let wide_dir = dir.join("heap-2097152");
    let wide_6_9 = wide_dir.join(AT_6_9);
    let wide_6_10 = wide_dir.join(AT_6_10);
    let ind_dir = dir.join(INDIRECTION_DIR);
    let ind_wide_dir = ind_dir.join("heap-2097152");
    let ind_6_9 = ind_dir.join(AT_6_9);
    let ind_wide_6_9 = ind_wide_dir.join(AT_6_9);
    let ind_6_10 = ind_dir.join(AT_6_10);
    let ind_wide_6_10 = ind_wide_dir.join(AT_6_10);
    let intel_dir = dir.join(INTEL_DIR);
    let intel_ind_dir = intel_dir.join(INDIRECTION_DIR);
    let bmg_dir = dir.join(BATTLEMAGE_DIR);
    let bmg_ind_dir = bmg_dir.join(INDIRECTION_DIR);
    let sh_dir = shadow_history_folder().map(|s| dir.join(s));
    let ns_dir = noise_shuffle_enabled().then(|| dir.join(NOISE_SHUFFLE_DIR));
    let t64_dir = tile64_enabled().then(|| dir.join(TILE64_DIR));
    let sprite_t64_dir = sprite_wave64_allowed_by_env().then(|| dir.join(TILE64_DIR));
    let trail_t64_dir = trail_wave64_allowed_by_env().then(|| dir.join(TILE64_DIR));
    for (&k, file) in &mut files {
        attach_model(file, &dir_6_9, "6.9", false, &mut refused);
        file.raygen_6_9 = load_raygen(file, &dir_6_9, k, "6.9", &mut refused);
        attach_model(file, &dir_6_10, "6.10", true, &mut refused);
        attach_quad(file, dir, k, &mut refused);
        attach_miss(file, dir, k, &mut refused);
        let path = wide_dir.join(file.path.file_name().expect("loaded from the folder"));
        if path.is_file() {
            match load(&path, bundled) {
                Ok((_, mut wide)) => {
                    wide.views.clone_from(&file.views);
                    wide.interface.clone_from(&file.interface);
                    wide.heap = file.heap;
                    wide.keep_translation_views = file.keep_translation_views;
                    attach_model(&mut wide, &wide_6_9, "6.9", false, &mut refused);
                    wide.raygen_6_9 = load_raygen(&wide, &wide_6_9, k, "6.9 wide", &mut refused);
                    attach_model(&mut wide, &wide_6_10, "6.10", true, &mut refused);
                    attach_quad(&mut wide, &wide_dir, k, &mut refused);
                    file.wide = Some(Box::new(wide));
                }
                Err(why) => {
                    refused += 1;
                    tracing::warn!(file = %path.display(), "wide shader replacement refused: {why}");
                }
            }
        }
        // V3-5.1: IndirectionTable variant (`indirection/`) with wide, SM 6.10, quad, and miss sub-variants.
        if let Some(mut ind) = load_overlay(file, &ind_dir, "indirection", &mut refused) {
            attach_model(&mut ind, &ind_6_10, "6.10 indirection", true, &mut refused);
            attach_quad(&mut ind, &ind_dir, k, &mut refused);
            attach_miss(&mut ind, &ind_dir, k, &mut refused);
            if let Some(w) = ind.wide.as_deref_mut() {
                attach_model(w, &ind_wide_6_10, "6.10 indirection wide", true, &mut refused);
                attach_quad(w, &ind_wide_dir, k, &mut refused);
            }
            file.indirection = Some(ind);
        }
        // V4-C3: Load `indirection/6_9/` and `indirection/heap-2097152/6_9/` independently of
        // `file.indirection` so standalone indirection RayGen libraries load when the compute
        // parent has no `indirection/` variant.
        file.raygen_6_9_indirection = load_raygen(file, &ind_6_9, k, "6.9 indirection", &mut refused);
        file.raygen_6_9_indirection_wide = load_raygen(file, &ind_wide_6_9, k, "6.9 indirection wide", &mut refused);
        if let Some(mut intel) = load_overlay(file, &intel_dir, "Intel", &mut refused) {
            intel.indirection = load_overlay(&intel, &intel_ind_dir, "Intel indirection", &mut refused);
            file.intel = Some(intel);
        }
        if let Some(mut bmg) = load_overlay(file, &bmg_dir, "Battlemage", &mut refused) {
            bmg.indirection = load_overlay(&bmg, &bmg_ind_dir, "Battlemage indirection", &mut refused);
            let bmg_views_path = bmg_dir.join(format!("{}.{}.views", k.0, k.1));
            match read_sidecar_views(&bmg_views_path, "Battlemage", &mut refused) {
                Some(Ok((v, heap, keep))) => {
                    apply_views_tree(&mut bmg, &v, heap, keep);
                    file.battlemage = Some(bmg);
                }
                Some(Err(())) => {}
                None => file.battlemage = Some(bmg),
            }
        }
        if k.1 == "compute" {
            let rg_views_path = dir_6_9.join(format!("{}.raygen.views", k.0));
            match read_sidecar_views(&rg_views_path, "6.9 raygen", &mut refused) {
                Some(Ok((v, heap, keep))) => {
                    for slot in [
                        file.raygen_6_9.as_deref_mut(),
                        file.wide.as_deref_mut().and_then(|w| w.raygen_6_9.as_deref_mut()),
                        file.raygen_6_9_indirection.as_deref_mut(),
                        file.raygen_6_9_indirection_wide.as_deref_mut(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        apply_views_tree(slot, &v, heap, keep);
                    }
                }
                Some(Err(())) => {
                    file.raygen_6_9 = None;
                    if let Some(w) = file.wide.as_deref_mut() {
                        w.raygen_6_9 = None;
                    }
                    file.raygen_6_9_indirection = None;
                    file.raygen_6_9_indirection_wide = None;
                }
                None => {}
            }
        }
        if let Some(ref d) = sh_dir
            && let Some(mut sh) = load_overlay(file, d, "shadow-history", &mut refused)
        {
            sh.indirection = load_overlay(&sh, &d.join(INDIRECTION_DIR), "shadow-history indirection", &mut refused);
            file.shadow_history = Some(sh);
        }
        if let Some(ref d) = ns_dir
            && let Some(mut ns) = load_overlay(file, d, "noise-shuffle", &mut refused)
        {
            ns.indirection = load_overlay(&ns, &d.join(INDIRECTION_DIR), "noise-shuffle indirection", &mut refused);
            file.noise_shuffle = Some(ns);
        }
        let t64_for_file = t64_dir
            .as_ref()
            .or_else(|| (k == (SPRITE_WAVE64_HASH, "compute")).then_some(sprite_t64_dir.as_ref()).flatten())
            .or_else(|| (k == (TRAIL_WAVE64_HASH, "compute")).then_some(trail_t64_dir.as_ref()).flatten());
        if let Some(d) = t64_for_file
            && let Some(mut t64) = load_overlay(file, d, "tile64", &mut refused)
        {
            t64.indirection = load_overlay(&t64, &d.join(INDIRECTION_DIR), "tile64 indirection", &mut refused);
            file.tile64 = Some(t64);
        }
    }
    // W9B-7 (`52-larp-on-arc`): Intel Arc-only low-scratch compute shaders under `intel/`
    // (no NVIDIA/AMD base file). Loaded with `intel_only = true` so `select_variant()`
    // strictly ignores them on NVIDIA/AMD (`0` NVIDIA/AMD change).
    if let Ok(intel_entries) = std::fs::read_dir(&intel_dir) {
        let mut intel_paths: Vec<PathBuf> = intel_entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dxil")))
            .collect();
        intel_paths.sort();
        let intel_wide_dir = intel_dir.join("heap-2097152");
        for ipath in intel_paths {
            let name = ipath.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let Some((h, stage, _)) = key(name, ".dxil") else {
                continue;
            };
            let k = (h, stage);
            if files.contains_key(&k) {
                continue;
            }
            match load(&ipath, bundled) {
                Ok((_, mut f)) => {
                    f.intel_only = true;
                    let wpath = intel_wide_dir.join(name);
                    if wpath.is_file() {
                        match load(&wpath, bundled) {
                            Ok((_, mut w)) => {
                                w.intel_only = true;
                                f.wide = Some(Box::new(w));
                            }
                            Err(why) => {
                                refused += 1;
                                tracing::warn!(file = %wpath.display(), "Intel wide shader replacement refused: {why}");
                            }
                        }
                    }
                    files.insert(k, f);
                }
                Err(why) => {
                    refused += 1;
                    tracing::warn!(file = %ipath.display(), "Intel-only shader replacement refused: {why}");
                }
            }
        }
    }
    // GH #47: standalone clean-miss compute replacements (e.g. `b58eb3ca6ee46427.compute.miss.dxil`)
    // with no base `.compute.dxil`. Loaded as `miss_only = true` so RT-ON never selects them.
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut miss_paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".compute.miss.dxil"))
            })
            .collect();
        miss_paths.sort();
        for mpath in miss_paths {
            let name = mpath.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let Some((h, stage, _)) = key(name, ".miss.dxil") else {
                continue;
            };
            let k = (h, stage);
            if files.contains_key(&k) {
                continue;
            }
            match load(&mpath, bundled) {
                Ok((_, mut m)) => {
                    m.is_miss = true;
                    let wpath = wide_dir.join(name);
                    if wpath.is_file() {
                        match load(&wpath, bundled) {
                            Ok((_, mut wm)) => {
                                wm.is_miss = true;
                                m.wide = Some(Box::new(wm));
                            }
                            Err(why) => {
                                refused += 1;
                                tracing::warn!(file = %wpath.display(), "standalone wide clean-miss shader refused: {why}");
                            }
                        }
                    }
                    let mut parent = empty_standalone_parent(mpath.clone());
                    parent.miss = Some(Box::new(m));
                    let ind_mpath = ind_dir.join(name);
                    if ind_mpath.is_file() {
                        match load(&ind_mpath, bundled) {
                            Ok((_, mut im)) => {
                                im.is_miss = true;
                                let ind_wpath = ind_wide_dir.join(name);
                                if ind_wpath.is_file() {
                                    match load(&ind_wpath, bundled) {
                                        Ok((_, mut iwm)) => {
                                            iwm.is_miss = true;
                                            im.wide = Some(Box::new(iwm));
                                        }
                                        Err(why) => {
                                            refused += 1;
                                            tracing::warn!(file = %ind_wpath.display(), "standalone indirection wide clean-miss shader refused: {why}");
                                        }
                                    }
                                }
                                let mut ind_parent = empty_standalone_parent(ind_mpath);
                                ind_parent.miss = Some(Box::new(im));
                                parent.indirection = Some(Box::new(ind_parent));
                            }
                            Err(why) => {
                                refused += 1;
                                tracing::warn!(file = %ind_mpath.display(), "standalone indirection clean-miss shader refused: {why}");
                            }
                        }
                    }
                    files.insert(k, parent);
                }
                Err(why) => {
                    refused += 1;
                    tracing::warn!(file = %mpath.display(), "standalone clean-miss shader refused: {why}");
                }
            }
        }
    }
    // `FN2-SHD.2`: standalone Battlemage variants (`battlemage/<hash>.compute.dxil`) with no
    // top-level `<hash>.compute.dxil`. Loaded onto `miss_only = true` parents so RTX/RDNA
    // never select them while Battlemage dispatches them cleanly with their `.views`.
    let mut bmg_has_own_views: crate::host::FastSet<ReplacementKey> = crate::host::FastSet::default();
    if let Ok(bmg_entries) = std::fs::read_dir(&bmg_dir) {
        let mut bmg_paths: Vec<PathBuf> = bmg_entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dxil")))
            .collect();
        bmg_paths.sort();
        for bpath in bmg_paths {
            let name = bpath.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            let Some((h, stage, _)) = key(name, ".dxil") else {
                continue;
            };
            let k = (h, stage);
            if files.get(&k).is_some_and(|f| !f.miss_only || f.battlemage.is_some()) {
                continue;
            }
            let bmg_views_path = bmg_dir.join(format!("{h}.{stage}.views"));
            let own_views = match read_sidecar_views(&bmg_views_path, "Battlemage", &mut refused) {
                Some(Ok(parsed)) => Some(parsed),
                Some(Err(())) => continue,
                None => None,
            };
            let seed = empty_standalone_parent(bpath.clone());
            let Some(mut bmg) = load_overlay_named(&seed, &bmg_dir, name, "standalone Battlemage", &mut refused)
            else {
                continue;
            };
            bmg.indirection = load_overlay_named(
                &bmg,
                &bmg_ind_dir,
                name,
                "standalone Battlemage indirection",
                &mut refused,
            );
            if let Some((v, heap, keep)) = own_views {
                apply_views_tree(&mut bmg, &v, heap, keep);
                bmg_has_own_views.insert(k);
            }
            let parent = files.entry(k).or_insert_with(|| empty_standalone_parent(bpath.clone()));
            parent.battlemage = Some(bmg);
        }
    }
    // `FN2-SHD.2`: standalone DXR 1.2 RayGen SER (`6_9/<hash>.raygen.dxil` + wide/indirection)
    // with no top-level `<hash>.compute.dxil`. Loaded onto `miss_only = true` compute parents so
    // `ser_raygen()` finds them while compute replacement selection returns `None` on RTX/RDNA.
    let mut rg_has_own_views: crate::host::FastSet<ReplacementKey> = crate::host::FastSet::default();
    let mut standalone_rg_hashes: std::collections::BTreeSet<ReplacementHash> = std::collections::BTreeSet::new();
    for scan_dir in [&dir_6_9, &wide_6_9, &ind_6_9, &ind_wide_6_9] {
        if let Ok(entries) = std::fs::read_dir(scan_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if let Some((h, "raygen", _)) = key(name, ".dxil") {
                    standalone_rg_hashes.insert(h);
                }
            }
        }
    }
    for h in standalone_rg_hashes {
        let k = (h, "compute");
        if files.get(&k).is_some_and(|f| !f.miss_only) {
            continue;
        }
        let rg_views_path = dir_6_9.join(format!("{h}.raygen.views"));
        let own_views = match read_sidecar_views(&rg_views_path, "6.9 raygen", &mut refused) {
            Some(Ok(parsed)) => Some(parsed),
            Some(Err(())) => continue,
            None => None,
        };
        let seed_path = dir_6_9.join(format!("{h}.raygen.dxil"));
        let seed = empty_standalone_parent(seed_path.clone());
        let rg = load_raygen(&seed, &dir_6_9, k, "standalone 6.9", &mut refused);
        let rg_wide = load_raygen(&seed, &wide_6_9, k, "standalone 6.9 wide", &mut refused);
        let rg_ind = load_raygen(&seed, &ind_6_9, k, "standalone 6.9 indirection", &mut refused);
        let rg_ind_wide = load_raygen(&seed, &ind_wide_6_9, k, "standalone 6.9 indirection wide", &mut refused);
        if rg.is_none() && rg_wide.is_none() && rg_ind.is_none() && rg_ind_wide.is_none() {
            continue;
        }
        let parent = files.entry(k).or_insert_with(|| empty_standalone_parent(seed_path));
        if parent.raygen_6_9.is_none() {
            parent.raygen_6_9 = rg;
        }
        if parent.raygen_6_9_wide.is_none() {
            parent.raygen_6_9_wide = rg_wide;
        }
        if parent.raygen_6_9_indirection.is_none() {
            parent.raygen_6_9_indirection = rg_ind;
        }
        if parent.raygen_6_9_indirection_wide.is_none() {
            parent.raygen_6_9_indirection_wide = rg_ind_wide;
        }
        if let Some((v, heap, keep)) = own_views {
            for slot in [
                parent.raygen_6_9.as_deref_mut(),
                parent.raygen_6_9_wide.as_deref_mut(),
                parent.raygen_6_9_indirection.as_deref_mut(),
                parent.raygen_6_9_indirection_wide.as_deref_mut(),
            ]
            .into_iter()
            .flatten()
            {
                apply_views_tree(slot, &v, heap, keep);
            }
            rg_has_own_views.insert(k);
        }
    }
    // Resolve deferred top-level `.views` files: allow them as fallback metadata for standalone
    // `battlemage/` and/or `6_9/` entries that do not ship their own sidecar `.views`.
    for (k, path) in unmatched_views {
        let has_standalone_rt = files.get(&k).is_some_and(|f| {
            f.miss_only
                && (f.battlemage.is_some()
                    || f.raygen_6_9.is_some()
                    || f.raygen_6_9_wide.is_some()
                    || f.raygen_6_9_indirection.is_some()
                    || f.raygen_6_9_indirection_wide.is_some())
        });
        if !has_standalone_rt {
            refused += 1;
            tracing::warn!(
                file = %path.display(),
                "shader replacement refused: a declaration of structure views with no usable {}.{}.dxil beside it; the translation is used",
                k.0, k.1
            );
            continue;
        }
        match views(&path) {
            Ok((v, heap, keep)) => {
                let parent = files.get_mut(&k).expect("checked above");
                if !bmg_has_own_views.contains(&k)
                    && let Some(bmg) = parent.battlemage.as_deref_mut()
                {
                    apply_views_tree(bmg, &v, heap, keep);
                }
                if !rg_has_own_views.contains(&k) {
                    for slot in [
                        parent.raygen_6_9.as_deref_mut(),
                        parent.raygen_6_9_wide.as_deref_mut(),
                        parent.raygen_6_9_indirection.as_deref_mut(),
                        parent.raygen_6_9_indirection_wide.as_deref_mut(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        apply_views_tree(slot, &v, heap, keep);
                    }
                }
            }
            Err(why) => {
                let parent = files.get_mut(&k).expect("checked above");
                if !bmg_has_own_views.contains(&k) {
                    parent.battlemage = None;
                }
                if !rg_has_own_views.contains(&k) {
                    parent.raygen_6_9 = None;
                    parent.raygen_6_9_wide = None;
                    parent.raygen_6_9_indirection = None;
                    parent.raygen_6_9_indirection_wide = None;
                }
                refused += 1;
                tracing::warn!(
                    file = %path.display(),
                    "shader replacement refused: {why}; standalone variants depending on it are not used"
                );
            }
        }
    }
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        with_miss_form = files.values().filter(|f| f.miss.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    Ok(files)
}

/// Rebuilt `PS_BlitHDRACES` PQ output hash (`76cf21306691cd0c`, larp-frontier RC7 /
/// `DropItLikeItsHot` #257): loaded alongside `6c948c6e56430fb7` when HDR tone mapping is on,
/// unless `LARP_HDR_PQ_REBUILD=0`.
const REBUILT_PQ_OUTPUT: [&str; 1] = ["76cf21306691cd0c."];

fn rebuilt_pq_taken(name: &str, switch: bool) -> bool {
    switch || !(name.ends_with(".hdr.dxil") && REBUILT_PQ_OUTPUT.iter().any(|h| name.starts_with(h)))
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(ReplacementHash, &'static str, ShaderKind)> {
    let (hash, stage) = name.strip_suffix(suffix)?.split_once('.')?;
    let hash = ReplacementHash::parse(hash)?;
    let &(stage, kind) = STAGES.iter().find(|s| s.0 == stage)?;
    Some((hash, stage, kind))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); a line `heap` for a replacement that also picks structures from
/// the view heap; and `keep-translation-views` (W8B-5) for a replacement that
/// reads packed `t252` shifts directly and preserves translation `slot_views`.
fn views(path: &Path) -> Result<(Vec<View>, bool, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    parse_views(&text)
}

fn parse_views(text: &str) -> Result<(Vec<View>, bool, bool), String> {
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    let mut keep_translation_views = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        if line == "keep-translation-views" {
            keep_translation_views = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() && !keep_translation_views {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap, keep_translation_views))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// W11A-24c (`02-larpcity 719b7e4e`, after Kebab `92c17553`): returns whether a
/// user-supplied container needed an in-memory digest repair. Bundled containers
/// with a digest mismatch are rejected without mutating `bytes[4..20]`.
fn check_digest(bytes: &mut [u8], bundled: bool) -> Result<bool, String> {
    if bytes.len() < 20 {
        return Err("missing DXIL digest".to_owned());
    }
    let digest = larp_shader::emit::container_digest(bytes);
    let stored = &mut bytes[4..20];
    if stored == digest {
        return Ok(false);
    }
    if bundled {
        return Err("invalid DXIL digest, restore shader-replace from the matching release".to_owned());
    }
    stored.copy_from_slice(&digest);
    Ok(true)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path, bundled: bool) -> Result<(ReplacementKey, File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".hdr.dxil")
        .or_else(|| key(name, ".quad.dxil"))
        .or_else(|| key(name, ".miss.dxil"))
        .or_else(|| key(name, ".dxil"))
    else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    if legacy_tile_dxil(&bytes) {
        return Err("incompatible pre-v0.9.0 8-bit lighting-tile shader (#4902)".to_owned());
    }
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    let kind_ok = program.kind == kind || (stage == "raygen" && program.kind == ShaderKind::RayGeneration);
    if !kind_ok {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let user_data_dwords = dxil_user_data_dwords(program.bitcode).unwrap_or(0);
    let digest_set = check_digest(&mut bytes, bundled)?;
    let file = File {
        path: path.to_owned(),
        bytes,
        digest_set,
        bindings,
        user_data_dwords,
        views: Vec::new(),
        heap: false,
        keep_translation_views: false,
        interface: None,
        wide: None,
        at_6_9: None,
        raygen_6_9: None,
        raygen_6_9_wide: None,
        raygen_6_9_indirection: None,
        raygen_6_9_indirection_wide: None,
        at_6_10: None,
        intel: None,
        intel_only: false,
        battlemage: None,
        indirection: None,
        quad: None,
        shadow_history: None,
        noise_shuffle: None,
        tile64: None,
        miss: None,
        is_miss: false,
        miss_only: false,
    };
    Ok(((hash, stage), file))
}

/// Whether a replacement's declared `b0/b1, space0` cbuffer dword count fits inside the
/// host's bound root-constant count (`HostShader::user_data_dwords()`).
const fn user_data_fits(required_dwords: u32, bound_dwords: u32) -> bool {
    required_dwords <= bound_dwords
}

/// Reads the declared `b0/b1, space0` cbuffer size (rounded up to 32-bit dwords) from a DXIL
/// module's LLVM 3.7 `!dx.resources` metadata. Works on stripped (`-Qstrip_reflect`) DXIL
/// containers where `RDEF` is absent and `PSV0` carries only register bounds. Skips function
/// bodies (`FUNCTION_BLOCK`) and other unrelated subblocks in O(1) via their length word.
fn dxil_user_data_dwords(bitcode: &[u8]) -> Option<u32> {
    const BLOCKINFO: u64 = 0;
    const MODULE: u64 = 8;
    const CONSTANTS: u64 = 11;
    const METADATA: u64 = 15;
    const MAX_ARRAY_LEN: usize = 1 << 20;
    const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";

    #[derive(Clone, Copy)]
    enum AbbrevOp {
        Lit(u64),
        Fixed(usize),
        Vbr(usize),
        Array,
        Char6,
        Blob,
    }

    enum Md {
        Val(Option<usize>),
        Node(Vec<u64>),
        Other,
    }

    struct Cursor<'a> {
        bytes: &'a [u8],
        bit: usize,
        total: usize,
    }

    impl<'a> Cursor<'a> {
        fn read(&mut self, mut width: usize) -> Option<u64> {
            if width > 64 || self.bit.checked_add(width)? > self.total {
                return None;
            }
            let mut out = 0u64;
            let mut shift = 0usize;
            while width > 0 {
                let byte = u64::from(*self.bytes.get(self.bit >> 3)?);
                let off = self.bit & 7;
                let take = width.min(8 - off);
                let mask = (1u64 << take) - 1;
                out |= ((byte >> off) & mask) << shift;
                self.bit += take;
                shift += take;
                width -= take;
            }
            Some(out)
        }

        fn vbr(&mut self, width: usize) -> Option<u64> {
            if !(2..=32).contains(&width) {
                return None;
            }
            let low_bits = width - 1;
            let mask = (1u64 << low_bits) - 1;
            let mut out = 0u64;
            let mut shift = 0usize;
            loop {
                let chunk = self.read(width)?;
                if shift < 64 {
                    out |= (chunk & mask).wrapping_shl(shift as u32);
                } else if (chunk & mask) != 0 {
                    return None;
                }
                if (chunk >> low_bits) == 0 {
                    return Some(out);
                }
                shift = shift.checked_add(low_bits)?;
                if shift > 70 {
                    return None;
                }
            }
        }

        fn align32(&mut self) -> Option<()> {
            self.bit = self.bit.checked_add(31)? & !31;
            (self.bit <= self.total).then_some(())
        }
    }

    fn parse_abbrev(c: &mut Cursor<'_>) -> Option<Vec<AbbrevOp>> {
        let count = usize::try_from(c.vbr(5)?).ok()?;
        if count > 256 {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if c.read(1)? != 0 {
                out.push(AbbrevOp::Lit(c.vbr(8)?));
            } else {
                match c.read(3)? {
                    1 => out.push(AbbrevOp::Fixed(usize::try_from(c.vbr(5)?).ok()?)),
                    2 => out.push(AbbrevOp::Vbr(usize::try_from(c.vbr(5)?).ok()?)),
                    3 => out.push(AbbrevOp::Array),
                    4 => out.push(AbbrevOp::Char6),
                    5 => out.push(AbbrevOp::Blob),
                    _ => return None,
                }
            }
        }
        Some(out)
    }

    fn read_scalar(c: &mut Cursor<'_>, op: AbbrevOp) -> Option<u64> {
        match op {
            AbbrevOp::Lit(v) => Some(v),
            AbbrevOp::Fixed(w) => c.read(w),
            AbbrevOp::Vbr(w) => c.vbr(w),
            AbbrevOp::Char6 => Some(u64::from(CHAR6[c.read(6)? as usize])),
            AbbrevOp::Array | AbbrevOp::Blob => None,
        }
    }

    fn read_abbrev_record(c: &mut Cursor<'_>, abbrev: &[AbbrevOp], ops: &mut Vec<u64>) -> Option<u64> {
        ops.clear();
        for (i, &op) in abbrev.iter().enumerate() {
            match op {
                AbbrevOp::Array => {
                    let elem = *abbrev.get(i + 1)?;
                    let len = usize::try_from(c.vbr(6)?).ok()?;
                    if len > MAX_ARRAY_LEN {
                        return None;
                    }
                    for _ in 0..len {
                        ops.push(read_scalar(c, elem)?);
                    }
                    break;
                }
                AbbrevOp::Blob => {
                    let len = usize::try_from(c.vbr(6)?).ok()?;
                    if len > MAX_ARRAY_LEN {
                        return None;
                    }
                    c.align32()?;
                    let start = c.bit >> 3;
                    let end = start.checked_add(len)?;
                    for &b in c.bytes.get(start..end)? {
                        ops.push(u64::from(b));
                    }
                    c.bit = end.checked_mul(8)?;
                    c.align32()?;
                    break;
                }
                scalar => ops.push(read_scalar(c, scalar)?),
            }
        }
        if ops.is_empty() { None } else { Some(ops.remove(0)) }
    }

    fn enter_subblock(c: &mut Cursor<'_>) -> Option<(u64, usize, usize)> {
        let block_id = c.vbr(8)?;
        let abbrev_len = usize::try_from(c.vbr(4)?).ok()?;
        if abbrev_len == 0 || abbrev_len > 32 {
            return None;
        }
        c.align32()?;
        let words = usize::try_from(c.read(32)?).ok()?;
        let end = c.bit.checked_add(words.checked_mul(32)?)?;
        if end > c.total {
            return None;
        }
        Some((block_id, abbrev_len, end))
    }

    fn read_unabbrev(c: &mut Cursor<'_>, ops: &mut Vec<u64>) -> Option<u64> {
        let code = c.vbr(6)?;
        let count = usize::try_from(c.vbr(6)?).ok()?;
        if count > MAX_ARRAY_LEN {
            return None;
        }
        ops.clear();
        for _ in 0..count {
            ops.push(c.vbr(6)?);
        }
        Some(code)
    }

    fn scan_records(
        c: &mut Cursor<'_>,
        abbrev_len: usize,
        end: usize,
        inherited: &[Vec<AbbrevOp>],
        mut on_record: impl FnMut(u64, &[u64]),
    ) -> Option<()> {
        let mut local: Vec<Vec<AbbrevOp>> = Vec::new();
        let mut ops: Vec<u64> = Vec::new();
        while c.bit < end {
            let id = c.read(abbrev_len)?;
            match id {
                0 => {
                    c.align32()?;
                    return Some(());
                }
                1 => {
                    let (_, _, sub_end) = enter_subblock(c)?;
                    c.bit = sub_end;
                }
                2 => local.push(parse_abbrev(c)?),
                3 => {
                    let code = read_unabbrev(c, &mut ops)?;
                    on_record(code, &ops);
                }
                n => {
                    let idx = usize::try_from(n - 4).ok()?;
                    let abbrev = inherited
                        .get(idx)
                        .or_else(|| idx.checked_sub(inherited.len()).and_then(|k| local.get(k)))?;
                    let code = read_abbrev_record(c, abbrev, &mut ops)?;
                    on_record(code, &ops);
                }
            }
        }
        Some(())
    }

    if bitcode.get(0..4) != Some(&[0x42, 0x43, 0xC0, 0xDE]) {
        return None;
    }
    let total = bitcode.len().checked_mul(8)?;
    let mut c = Cursor { bytes: bitcode, bit: 32, total };
    let mut blockinfo: HashMap<u64, Vec<Vec<AbbrevOp>>> = HashMap::new();
    let mut values: Vec<Option<u64>> = Vec::new();
    let mut md_nodes: Vec<Md> = Vec::new();
    let mut pending_name: Vec<u8> = Vec::new();
    let mut dx_resources: Vec<u64> = Vec::new();
    let mut ops: Vec<u64> = Vec::new();

    while c.bit < c.total {
        if c.read(2)? != 1 {
            return None;
        }
        let (bid, abbrev_len, mod_end) = enter_subblock(&mut c)?;
        if bid != MODULE {
            c.bit = mod_end;
            continue;
        }
        let mut mod_local: Vec<Vec<AbbrevOp>> = Vec::new();
        while c.bit < mod_end {
            let id = c.read(abbrev_len)?;
            let code = match id {
                0 => {
                    c.align32()?;
                    break;
                }
                1 => {
                    let (sub_id, sub_len, sub_end) = enter_subblock(&mut c)?;
                    match sub_id {
                        BLOCKINFO => {
                            let mut cur_bid: Option<u64> = None;
                            while c.bit < sub_end {
                                match c.read(sub_len)? {
                                    0 => {
                                        c.align32()?;
                                        break;
                                    }
                                    1 => {
                                        let (_, _, nested_end) = enter_subblock(&mut c)?;
                                        c.bit = nested_end;
                                    }
                                    2 => {
                                        let ab = parse_abbrev(&mut c)?;
                                        if let Some(target) = cur_bid {
                                            blockinfo.entry(target).or_default().push(ab);
                                        }
                                    }
                                    3 => {
                                        let rcode = read_unabbrev(&mut c, &mut ops)?;
                                        if rcode == 1 {
                                            cur_bid = ops.first().copied();
                                        }
                                    }
                                    _ => return None,
                                }
                            }
                            c.bit = sub_end;
                        }
                        CONSTANTS => {
                            let inh = blockinfo.get(&CONSTANTS).map_or(&[][..], Vec::as_slice);
                            scan_records(&mut c, sub_len, sub_end, inh, |rcode, rops| match rcode {
                                1 => {} // CST_CODE_SETTYPE
                                2 => values.push(Some(0)),
                                4 => {
                                    let raw = rops.first().copied().unwrap_or(1);
                                    values.push((raw & 1 == 0).then_some(raw >> 1));
                                }
                                _ => values.push(None),
                            })?;
                            c.bit = sub_end;
                        }
                        METADATA => {
                            let inh = blockinfo.get(&METADATA).map_or(&[][..], Vec::as_slice);
                            scan_records(&mut c, sub_len, sub_end, inh, |rcode, rops| match rcode {
                                2 => md_nodes.push(Md::Val(rops.get(1).copied().and_then(|i| usize::try_from(i).ok()))),
                                3 | 5 => md_nodes.push(Md::Node(rops.to_vec())),
                                4 => {
                                    pending_name.clear();
                                    pending_name.extend(rops.iter().map(|&v| v as u8));
                                }
                                10 => {
                                    if pending_name == b"dx.resources" {
                                        dx_resources = rops.to_vec();
                                    }
                                    pending_name.clear();
                                }
                                6 | 11 => {}
                                _ => md_nodes.push(Md::Other),
                            })?;
                            c.bit = sub_end;
                        }
                        _ => c.bit = sub_end,
                    }
                    continue;
                }
                2 => {
                    mod_local.push(parse_abbrev(&mut c)?);
                    continue;
                }
                3 => read_unabbrev(&mut c, &mut ops)?,
                n => {
                    let inh = blockinfo.get(&MODULE).map_or(&[][..], Vec::as_slice);
                    let idx = usize::try_from(n - 4).ok()?;
                    let abbrev = inh
                        .get(idx)
                        .or_else(|| idx.checked_sub(inh.len()).and_then(|k| mod_local.get(k)))?;
                    read_abbrev_record(&mut c, abbrev, &mut ops)?
                }
            };
            // Module-level globals, functions, and aliases occupy value slots ahead of constants.
            if matches!(code, 7 | 8 | 9 | 14) {
                values.push(None);
            }
        }
        c.bit = mod_end;
    }

    let md_node = |op: u64| -> Option<&[u64]> {
        let idx = usize::try_from(op.checked_sub(1)?).ok()?;
        match md_nodes.get(idx)? {
            Md::Node(items) => Some(items.as_slice()),
            _ => None,
        }
    };
    let md_u64 = |op: u64| -> Option<u64> {
        let idx = usize::try_from(op.checked_sub(1)?).ok()?;
        match md_nodes.get(idx)? {
            Md::Val(Some(v_idx)) => values.get(*v_idx).copied().flatten(),
            _ => None,
        }
    };

    let mut found: Option<u32> = None;
    for &root in &dx_resources {
        let Some(Md::Node(lists)) = usize::try_from(root).ok().and_then(|i| md_nodes.get(i)) else {
            continue;
        };
        let Some(cbvs) = lists.get(2).copied().and_then(md_node) else {
            continue;
        };
        for &cbv_op in cbvs {
            let Some(fields) = md_node(cbv_op) else {
                continue;
            };
            // DXIL CBV record: [id, undef_ptr, name, space, lower, range, size_bytes, ext].
            let Some(space) = fields.get(3).copied().and_then(md_u64) else {
                continue;
            };
            let Some(lower) = fields.get(4).copied().and_then(md_u64) else {
                continue;
            };
            let Some(size_bytes) = fields.get(6).copied().and_then(md_u64) else {
                continue;
            };
            if space == u64::from(USER_DATA_SPACE) && (lower == 0 || lower == u64::from(PS_USER_DATA_REG)) {
                let dwords = u32::try_from(size_bytes.div_ceil(4)).unwrap_or(u32::MAX);
                found = Some(found.map_or(dwords, |prev| prev.max(dwords)));
            }
        }
    }
    found
}

/// The resources a container binds by register: `PSV0` for single-stage
/// shaders, or `RDAT` (`ResourceTable`, part type 3) for `lib_6_9` DXR
/// libraries which omit `PSV0`.
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    if let Some(psv) = c.part(FourCC::PSV0) {
        return psv0_bindings(psv.data);
    }
    if let Some(rdat) = c.part(FourCC(*b"RDAT")) {
        return rdat_bindings(rdat.data);
    }
    Err("no PSV0 or RDAT part: its bindings cannot be checked".to_owned())
}

fn psv0_bindings(psv: &[u8]) -> Result<Vec<Binding>, String> {
    let word = |at: usize| {
        at.checked_add(4)
            .and_then(|end| psv.get(at..end))
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count_at = info.checked_add(4).ok_or_else(|| "a PSV0 part cut short".to_owned())?;
    let count = word(count_at)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride_at = info.checked_add(8).ok_or_else(|| "a PSV0 part cut short".to_owned())?;
    let stride = word(stride_at)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    let table_at = info.checked_add(12).ok_or_else(|| "a PSV0 part cut short".to_owned())?;
    // W11A-24c (`02-larpcity 719b7e4e`): the last record must include even the
    // fields the host does not read, without overflowing `info + 12 + count * stride`.
    if count > psv.len().saturating_sub(table_at) / stride {
        return Err("PSV0 resource table extends past the part".to_owned());
    }
    (0..count)
        .map(|i| {
            let at = table_at + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Extracts resource bindings from a DXIL library's `RDAT` part (`PartType::ResourceTable == 3`),
/// mapping DXIL `(ResourceClass, ResourceKind, Flags)` records onto [`Binding`].
fn rdat_bindings(rdat: &[u8]) -> Result<Vec<Binding>, String> {
    const PART_RESOURCE_TABLE: u32 = 3;
    const KIND_RAW_BUFFER: u32 = 11;
    const KIND_STRUCTURED_BUFFER: u32 = 12;
    const UAV_FLAG_HAS_COUNTER: u32 = 1 << 1;

    let word = |slice: &[u8], at: usize| {
        slice
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "an RDAT part cut short".to_owned())
    };
    let _version = word(rdat, 0)?;
    let part_count = word(rdat, 4)? as usize;
    for i in 0..part_count {
        let part_off = word(rdat, 8 + i * 4)? as usize;
        let part_type = word(rdat, part_off)?;
        let part_size = word(rdat, part_off + 4)? as usize;
        let body = rdat
            .get(part_off + 8..part_off + 8 + part_size)
            .ok_or_else(|| "an RDAT sub-part cut short".to_owned())?;
        if part_type != PART_RESOURCE_TABLE {
            continue;
        }
        let count = word(body, 0)? as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let stride = word(body, 4)? as usize;
        if stride < 24 {
            return Err(format!("RDAT resource records of {stride} bytes"));
        }
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            let at = 8 + k * stride;
            let res_class = word(body, at)?;
            let res_kind = word(body, at + 4)?;
            let space = word(body, at + 12)?;
            let lower = word(body, at + 16)?;
            let upper = word(body, at + 20)?;
            let flags = if stride >= 32 { word(body, at + 28)? } else { 0 };
            let (kind, structure) = match (res_class, res_kind) {
                (3, _) => (1, false),
                (2, _) => (2, false),
                (0, KIND_STRUCTURE) => (4, true),
                (0, KIND_RAW_BUFFER) => (4, false),
                (0, KIND_STRUCTURED_BUFFER) => (5, false),
                (0, _) => (3, false),
                (1, KIND_RAW_BUFFER) => (7, false),
                (1, KIND_STRUCTURED_BUFFER) => (if flags & UAV_FLAG_HAS_COUNTER != 0 { 9 } else { 8 }, false),
                (1, _) => (6, false),
                _ => (0, false),
            };
            out.push(Binding { kind, space, lower, upper, structure });
        }
        return Ok(out);
    }
    Ok(Vec::new())
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn layer_constants_binding(b: &Binding) -> bool {
    b.kind == 2
        && b.space == crate::tonemap::LAYER_CONSTANTS_SPACE
        && b.lower == crate::tonemap::LAYER_CONSTANTS_REGISTER
        && b.upper == crate::tonemap::LAYER_CONSTANTS_REGISTER
}

fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    // Layer HDR tone-mapping constants (`b13 space50`, `crate::tonemap`): a root parameter
    // `pipeline::host` adds for replacements that bind them.
    if layer_constants_binding(b) {
        return register == crate::tonemap::LAYER_CONSTANTS_REGISTER;
    }
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE
                && register == u32::from(host.user_data_reg)
                && host.user_data_dwords() > 0)
                || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => {
            (b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len())
                || (b.space == larp_shader::emit::GLOBAL_SAMPLER_SPACE
                    && register < 32
                    && (host.global_samplers_mask & (1u32 << register)) != 0)
        }
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b{} space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_reg,
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a container actually binds the diagnostics RT-counts UAV (`u<SLOT_RT_COUNTS> space1`).
fn binds_rt_counts(bindings: &[Binding]) -> bool {
    bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(SLOT_RT_COUNTS))
    })
}

/// Whether a container binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(crate::rt::SLOT_POOL))
    })
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View], include_rt_counts: bool) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
            if include_rt_counts && !with.root_uavs.contains(&SLOT_RT_COUNTS) {
                with.root_uavs.push(SLOT_RT_COUNTS);
            }
        }
    }
    Ok(with)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvidiaShadowPolicy {
    UseO3,
    SkipByOverride,
    SkipLegacyBlackwell,
}

/// DXIL byte-size ceiling below which the refactored structured `-O3`
/// replacement for `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`, `larpcity/larp` `#5603`)
/// avoids NVIDIA Blackwell 616-620 `ptxas` OOM (`#249`). Legacy flat `-O3` DXIL is ~168 KB
/// (~5,182 PHIs) and OOMs `ptxas`, whereas the structured `-O3` DXIL is ~41 KB (~269 PHIs)
/// and compiles cleanly in ~244 ms / ~96 MB RAM.
const STRUCTURED_O3_MAX_BYTES: usize = 80_000;

fn nvidia_shadow_policy(
    hash: &str,
    stage: &str,
    env_override: Option<&str>,
    driver_version: Option<u32>,
    is_blackwell: bool,
    o3_bytes: usize,
) -> NvidiaShadowPolicy {
    if stage != "compute" || hash != "191ecaed66eea3b1" {
        return NvidiaShadowPolicy::UseO3;
    }
    match env_override.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "o3" | "on") => return NvidiaShadowPolicy::UseO3,
        Some("0" | "off" | "skip") => return NvidiaShadowPolicy::SkipByOverride,
        _ => {}
    }
    if is_blackwell
        && driver_version.is_some_and(|v| (61600..62100).contains(&v))
        && o3_bytes > STRUCTURED_O3_MAX_BYTES
    {
        return NvidiaShadowPolicy::SkipLegacyBlackwell;
    }
    NvidiaShadowPolicy::UseO3
}

/// Set by [`without_host`] for offline `translate --jobs N` determinism (`17-revive` `0ab3ed7`).
static NO_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ensures [`apply`] never queries host GPU/driver state during offline batch translation.
pub fn without_host() {
    NO_HOST.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Reads NVIDIA driver/Blackwell metadata only if the host D3D12 device is
/// already initialized (avoids mutating `HOST_MAX_WAVE` in offline `translate`, `#3238`).
fn initialized_nvidia_shadow_info<T>(
    cell: &std::sync::OnceLock<Option<T>>,
    inspect: impl FnOnce(&T) -> (Option<u32>, bool),
) -> (Option<u32>, bool) {
    if NO_HOST.load(std::sync::atomic::Ordering::Relaxed) {
        return (None, false);
    }
    match crate::host::initialized(cell) {
        Some(host) => inspect(host),
        None => (None, false),
    }
}

/// Per-hash or named-group bisect filter (`LARP_SHADER_REPLACE_SKIP=g1,g2,...`).
fn skipped_by_filter(hash: &str) -> bool {
    static TOKENS: OnceLock<Vec<String>> = OnceLock::new();
    let list = TOKENS.get_or_init(|| {
        std::env::var("LARP_SHADER_REPLACE_SKIP")
            .unwrap_or_default()
            .split([',', ';', ' '])
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    });
    if list.is_empty() {
        return false;
    }
    const GROUPS: &[(&str, &[&str])] = &[
        ("g1", &["27eda70a9b51b1b7", "fd46520032208bed", "488b12f581b37bfc", "2809db6c31de483d"]),
        ("g2", &["96ccb14ef981fd85"]),
        ("dof", &["456f02b52910aabc", "e732a8b4bea4c0dd"]),
        ("g3_ped", &["5bd95fdec765c0d6", "f841ad74ec6e7367"]),
        ("g3_pbr", &["b7a81f5b96f4ca93"]),
        ("g3_foliage", &["89a622617919c92a", "adc5c689b0552cc2"]),
        ("g3_grass", &["a6a6702e5c2a8ba9"]),
    ];
    for tok in list {
        if hash == tok || (tok.len() >= 8 && hash.starts_with(tok.as_str())) {
            return true;
        }
        if let Some((_, members)) = GROUPS.iter().find(|(g, _)| *g == tok.as_str())
            && members.contains(&hash)
        {
            return true;
        }
    }
    false
}

/// Tier-2 foliage & grass mesh shader gate (default ON after visual & perf verification;
/// `LARP_MESH_FOLIAGE_REPLACE=0` opts out).
fn mesh_foliage_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_MESH_FOLIAGE_REPLACE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

fn skip_gated_mesh_foliage(hash: &str, stage: &str) -> bool {
    stage == "mesh"
        && matches!(hash, "89a622617919c92a" | "adc5c689b0552cc2" | "a6a6702e5c2a8ba9")
        && !mesh_foliage_enabled()
}

/// Whether `hash` of `stage` has an active replacement file (so `Shader::translated`
/// translates with `SLOT_TABLES` lists instead of `DirectConstant` root views).
pub(crate) fn has_file(hash: &str, stage: &str) -> bool {
    if skipped_by_filter(hash)
        || skip_gated_mesh_foliage(hash, stage)
        || skip_shadow_classifier(hash, stage)
        || skip_audited_w10b1(hash, stage)
        || skip_bvh_lift_pilot(hash, stage)
        || skip_quad_fallback(hash, stage)
        || amd_excluded_unless_rt_off_miss(hash, stage)
    {
        return false;
    }
    ReplacementHash::parse(hash)
        .and_then(|h| file(h, stage))
        .is_some()
}

fn binds_space1_slot(bindings: &[Binding], kind: u32, slot: u8) -> bool {
    bindings.iter().any(|b| {
        b.kind == kind && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(slot))
    })
}

/// Drops RTAS (`t248..`), raw BVH memory (`t254`), and RT position/counter UAVs inherited
/// from the original translated shader when a pure-compute clean-miss replacement does not
/// bind them, so `draw.rs` executes the clean-miss epilogue instead of dropping the dispatch.
fn strip_unused_rt_bindings(
    bindings: &[Binding],
    root_srvs: &mut Vec<u8>,
    root_uavs: &mut Vec<u8>,
) {
    root_srvs.retain(|&s| {
        let drop_rt = (is_rtas_slot(s) || s == larp_shader::emit::SLOT_MEMORY)
            && !binds_space1_slot(bindings, 4, s);
        !drop_rt
    });
    root_uavs.retain(|&s| {
        let drop_rt = (crate::rt::is_positions_slot(s) || s == SLOT_RT_COUNTS)
            && !binds_space1_slot(bindings, 7, s);
        !drop_rt
    });
}

/// Ensures `SLOT_SHIFTS` (`t253, space1`) and `SLOT_STRIDES` (`t255, space1`, W11B-3
/// `intel_table_atomics.hlsli`) are present in `root_srvs` when a replacement DXIL
/// binds them on a program that already uses the view heap or descriptor tables.
fn ensure_heap_table_srvs(bindings: &[Binding], has_table_or_heap: bool, root_srvs: &mut Vec<u8>) {
    if !(has_table_or_heap
        || root_srvs.contains(&SLOT_TABLES)
        || root_srvs.contains(&SLOT_STRIDES)
        || root_srvs.contains(&SLOT_SHIFTS))
    {
        return;
    }
    for slot in [SLOT_SHIFTS, SLOT_STRIDES] {
        let wants = bindings.iter().any(|b| {
            b.kind == 4
                && b.space == ROOT_CBV_SPACE
                && !b.structure
                && (b.lower..=b.upper).contains(&u32::from(slot))
        });
        if wants && !root_srvs.contains(&slot) {
            root_srvs.push(slot);
        }
    }
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    if skipped_by_filter(hash)
        || skip_gated_mesh_foliage(hash, stage)
        || skip_shadow_classifier(hash, stage)
        || skip_audited_w10b1(hash, stage)
        || skip_bvh_lift_pilot(hash, stage)
        || skip_quad_fallback(hash, stage)
    {
        return None;
    }
    if amd_excluded_unless_rt_off_miss(hash, stage) {
        if ReplacementHash::parse(hash).and_then(|h| file(h, stage)).is_some() {
            tracing::info!(
                hash,
                stage,
                "shader replacement left out on this AMD card: the translation is used (LARP_AMD_REPLACE_EXCLUDE)"
            );
        }
        return None;
    }
    if stage == "compute"
        && hash == "fd46520032208bed"
        && std::env::var_os("LARP_DARK_EDGES").is_some_and(|v| v == "0")
    {
        return None;
    }
    if stage == "pixel" && hash == "7c649c422f6208e4" && larp_shader::emit::no_vignette() {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, Relaxed) {
            tracing::info!(
                hash,
                stage,
                mode = larp_shader::emit::no_vignette_mode(),
                "LARP_NO_VIGNETTE: skipping replacement PS_Composite so the vignette-free translated shader runs"
            );
        }
        return None;
    }
    let replacement_hash = ReplacementHash::parse(hash)?;
    let file = file(replacement_hash, stage)?;
    if amd_excluded(hash, stage) && !file.views.is_empty() {
        return None;
    }
    if stage == "compute" && hash == "191ecaed66eea3b1" {
        let env = std::env::var("LARP_NVIDIA_SHADOW_REPLACE").ok();
        let (ver, blackwell) = initialized_nvidia_shadow_info(crate::host::host_cell(), |h| {
            (h.nvidia_driver_version(), h.is_nvidia_blackwell())
        });
        match nvidia_shadow_policy(hash, stage, env.as_deref(), ver, blackwell, file.bytes.len()) {
            NvidiaShadowPolicy::SkipByOverride => {
                tracing::warn!(hash, "shader replacement skipped by LARP_NVIDIA_SHADOW_REPLACE override");
                return None;
            }
            NvidiaShadowPolicy::SkipLegacyBlackwell => {
                if let Some(version) = ver {
                    tracing::warn!(
                        hash,
                        bytes = file.bytes.len(),
                        driver = format_args!("{}.{:02}", version / 100, version % 100),
                        "legacy flat 191ecaed66eea3b1 replacement skipped on NVIDIA Blackwell 616-620 driver to avoid ptxas OOM (#249)"
                    );
                }
                return None;
            }
            NvidiaShadowPolicy::UseO3 => {}
        }
    }
    let mut with = match with_views(host, &file.views, binds_rt_counts(&file.bindings)) {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    // Phase 20A/20B compatibility: precompiled HLSL replacements bind `b0, space0`
    // (or `b1, space0` for pixel replacements matching `GlobalGfx`'s `PS_USER_DATA_REG` split),
    // `t252, space1` (unpacked heap slots), and `t253, space1` (`view_shifts`), EXCEPT
    // W8B-5 `keep-translation-views` replacements which unpack packed `t252` shifts
    // directly and keep `with.packed_t252 = true` + translation `slot_views` (no `t253`).
    let binds_b1 = stage == "pixel"
        && file.bindings.iter().any(|b| {
            b.kind == 2
                && b.space == USER_DATA_SPACE
                && b.lower == PS_USER_DATA_REG
        });
    with.user_data_reg = if binds_b1 { PS_USER_DATA_REG as u8 } else { 0 };
    if file.keep_translation_views {
        if !with.packed_t252 {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: keep-translation-views requires packed t252 (LARP_PACKED_T252=1); the translation is used"
            );
            return None;
        }
    } else {
        with.packed_t252 = false;
    }
    let mut had_ps_tables = false;
    for slot in &mut with.root_srvs {
        if *slot == SLOT_TABLES_PS {
            *slot = SLOT_TABLES;
            had_ps_tables = true;
        }
    }
    if had_ps_tables {
        with.root_srvs.sort_unstable();
        with.root_srvs.dedup();
    }
    let has_table_or_heap = file.heap || with.user_data.iter().any(|u| u.root == RootType::Table);
    ensure_heap_table_srvs(&file.bindings, has_table_or_heap, &mut with.root_srvs);
    if file.is_miss {
        strip_unused_rt_bindings(&file.bindings, &mut with.root_srvs, &mut with.root_uavs);
    }
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
             declares: {}); the translation is used",
            interface(&with)
        );
        return None;
    }
    let bound_user_data = with.user_data_dwords();
    if !user_data_fits(file.user_data_dwords, bound_user_data) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            declared_dwords = file.user_data_dwords,
            bound_dwords = bound_user_data,
            "shader replacement refused: its b{} space0 cbuffer declares {} dwords, exceeding the host's {} ({}); \
             the translation is used",
            with.user_data_reg,
            file.user_data_dwords,
            bound_user_data,
            interface(&with)
        );
        return None;
    }
    *host = with;
    host.dxil = file.bytes.clone();
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (`crate::halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // W8A-12 (18-larpcity-neo 4dc12541): Discard translator's constant access ranges
    // since they describe the original translated code, not the replacement shader.
    host.constant_reads.clear();
    // And it takes every entry of its tables as a view's slot alone: none
    // is named by its bytes' place for it (`larp_shader::emit::BYTES_IN_HEAP`),
    // EXCEPT replacements verified to unpack bit-31 `BYTES_IN_HEAP`
    // (`(w >> 31) != 0 ? (HEAP_VIEW_SLOT, w << 4) : (w, shifts[w])`) on every
    // raw `ByteAddressBuffer` SRV read from `t252`.
    if !file.keep_translation_views {
        let bytes_in_heap_safe = bytes_in_heap_replace_enabled()
            && is_bytes_in_heap_safe_replacement(replacement_hash);
        if bytes_in_heap_safe {
            host.slot_views.clear();
        } else {
            host.slot_views = host
                .user_data
                .iter()
                .filter(|u| u.root == RootType::Table)
                .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
        }
    }
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        HEAP.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(replacement_hash);
    }
    if file.bindings.iter().any(layer_constants_binding) {
        LAYER_CONSTANTS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(replacement_hash);
    }
    if replacement_hash == SPRITE_WAVE64_HASH
        && stage == "compute"
        && is_tile64_variant_path(&file.path)
    {
        tracing::info!(
            hash,
            file = %file.path.display(),
            "shader replacement: 2561af9577c47289 selected native Wave64 barrier-free tile64 variant (LARP_SPRITE_WAVE64=0 to disable)"
        );
    } else if replacement_hash == TRAIL_WAVE64_HASH
        && stage == "compute"
        && is_tile64_variant_path(&file.path)
    {
        tracing::info!(
            hash,
            file = %file.path.display(),
            "shader replacement: c06aa62112ffba4c selected native Wave64 barrier-free tile64 variant (LARP_TRAIL_WAVE64=0 to disable)"
        );
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        digest = if file.digest_set { "set (the file's did not match)" } else { "kept" },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// V3-6.1: Validated DXR 1.2 RayGen SER (`lib_6_9`) shader descriptor paired
/// with a replaced RT compute pass. Built into a [`SerStateObject`] using the
/// compute pass's existing global root signature and dispatched via `DispatchRays`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct SerRayGen {
    pub path: &'static Path,
    pub dxil: &'static [u8],
    pub threads_per_group: [u32; 3],
    pub entry_point: &'static str,
}

/// D3D12 raytracing shader identifier length (`D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES`).
pub const SER_SHADER_IDENTIFIER_BYTES: u64 = 32;
/// D3D12 raytracing SBT alignment (`D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT`).
pub const SER_SBT_ALIGNMENT: u64 = 64;
/// Payload size in bytes for `LarpSerEmptyPayload` (`shaders/replace/ser_common.hlsli`).
const SER_MAX_PAYLOAD_BYTES: u32 = 4;
/// Attribute size in bytes for `BuiltInTriangleIntersectionAttributes` (`float2 barycentrics`).
const SER_MAX_ATTRIBUTE_BYTES: u32 = 8;

/// Selects the active `lib_6_9` RayGen SER variant for a compute replacement `file`,
/// matching the requested descriptor-heap width (`wide`: `2M` vs `1M`) and `IndirectionTable`
/// mode. If any `indirection/6_9/` variant exists while `indirection_on` is true, it is used
/// without silently downgrading to a non-indirection variant or mismatched heap width; when
/// absent, selection falls back to the non-indirection `raygen_6_9` for that heap width.
fn select_ser_raygen_for(file: &File, indirection_on: bool, wide: bool) -> Option<&File> {
    if indirection_on && (file.raygen_6_9_indirection.is_some() || file.raygen_6_9_indirection_wide.is_some()) {
        return if wide {
            file.raygen_6_9_indirection_wide.as_deref()
        } else {
            file.raygen_6_9_indirection.as_deref()
        };
    }
    let base = if wide {
        return file
            .wide
            .as_deref()
            .and_then(|w| w.raygen_6_9.as_deref())
            .or(file.raygen_6_9_wide.as_deref());
    } else {
        file
    };
    base.raygen_6_9.as_deref()
}

/// Selects the active `lib_6_9` RayGen SER variant for a compute replacement `file`,
/// matching the active descriptor-heap width (`1M` vs `2M`) and `IndirectionTable` mode.
fn select_ser_raygen(file: &'static File) -> Option<&'static File> {
    if !rt_ser_enabled() {
        return None;
    }
    select_ser_raygen_for(
        file,
        larp_shader::emit::indirection_table_enabled(),
        larp_shader::emit::view_heap_limit() == (1 << 21) - 1,
    )
}

/// V3-6.1: Returns the validated DXR 1.2 RayGen SER (`lib_6_9`) shader for compute
/// program `hash` if `hostcaps::ser_actually_reorders()` + `LARP_RT_SER` are active
/// and every `RDAT` resource binding is declared by `host`'s root signature.
#[allow(dead_code)]
pub fn ser_raygen(hash: &str, host: &HostShader) -> Option<SerRayGen> {
    if !rt_ser_enabled()
        || switched_off()
        || FOLDER.get().and_then(|f| f.as_ref().ok()).is_none()
        || skipped_by_filter(hash)
        || skip_audited_w10b1(hash, "compute")
        || skip_bvh_lift_pilot(hash, "compute")
        || amd_excluded(hash, "compute")
    {
        return None;
    }
    let replacement_hash = ReplacementHash::parse(hash)?;
    let parent = files().get(&(replacement_hash, "compute"))?;
    let rg = select_ser_raygen(parent)?;
    let undeclared = rg.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(host, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            file = %rg.path.display(),
            "DXR 1.2 RayGen SER shader refused: it binds {b}, which the host does not declare ({})",
            interface(host)
        );
        return None;
    }
    if !user_data_fits(rg.user_data_dwords, host.user_data_dwords()) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            file = %rg.path.display(),
            declared_dwords = rg.user_data_dwords,
            bound_dwords = host.user_data_dwords(),
            "DXR 1.2 RayGen SER shader refused: its b0 space0 cbuffer declares {} dwords, exceeding the host's {} ({})",
            rg.user_data_dwords,
            host.user_data_dwords(),
            interface(host)
        );
        return None;
    }
    Some(SerRayGen {
        path: &rg.path,
        dxil: &rg.bytes,
        threads_per_group: [32, 1, 1],
        entry_point: "main",
    })
}

/// Builds a 1-entry RayGen-only `D3D12_DISPATCH_RAYS_DESC` mapping compute dispatch
/// `(groups_x, groups_y, groups_z)` onto `DispatchRays(groups * threads_per_group)`.
/// Miss/HitGroup/Callable tables are intentionally zeroed because `dx::HitObject::TraceRay`
/// resolves intersections inline without invoking hit/miss shaders.
#[allow(dead_code)]
pub fn build_dispatch_rays_desc(
    sbt_gpu_va: u64,
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    threads_per_group: [u32; 3],
) -> windows::Win32::Graphics::Direct3D12::D3D12_DISPATCH_RAYS_DESC {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_DISPATCH_RAYS_DESC, D3D12_GPU_VIRTUAL_ADDRESS_RANGE, D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE,
    };
    D3D12_DISPATCH_RAYS_DESC {
        RayGenerationShaderRecord: D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
            StartAddress: sbt_gpu_va,
            SizeInBytes: SER_SHADER_IDENTIFIER_BYTES,
        },
        MissShaderTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(),
        HitGroupTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(),
        CallableShaderTable: D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(),
        Width: groups_x.saturating_mul(threads_per_group[0]),
        Height: groups_y.saturating_mul(threads_per_group[1]),
        Depth: groups_z.saturating_mul(threads_per_group[2]),
    }
}

/// Byte size of `D3D12_DISPATCH_RAYS_DESC` required by
/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS` (`104` bytes on x64, vs the
/// guest's 12-byte `[ThreadGroupCountX, Y, Z]` `ExecuteIndirect` dispatch args).
#[allow(dead_code)]
pub const DISPATCH_RAYS_DESC_BYTES: u32 =
    std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_DISPATCH_RAYS_DESC>() as u32;

/// Reason an indirect compute dispatch (`ExecuteIndirect` with `[gx, gy, gz]`)
/// declines the DXR 1.2 SER `DispatchRays` path and fails closed to the paired
/// SM 6.6/6.9 compute PSO (`V4-D4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum IndirectSerSkipReason {
    /// Pipeline has no compiled [`SerStateObject`].
    NoSerStateObject,
    /// A native compute override is already replacing this indirect dispatch.
    NativeOverride,
    /// Guest count is split into multiple `USER_GROUP_BASE` parts.
    SplitInParts,
    /// Guest `ExecuteIndirect` has `MaxCommandCount != 1`.
    MultipleRecords,
    /// Guest `ExecuteIndirect` supplies a GPU-side count buffer.
    GpuCountBuffer,
    /// No precompiled GPU-side compute shader is shipped to rewrite 12-byte
    /// `[ThreadGroupCountX, Y, Z]` args into 104-byte `D3D12_DISPATCH_RAYS_DESC`
    /// records (`Width = gx * threads_per_group[0]`), and runtime `dxc.exe`
    /// compilation is forbidden.
    NoArgConverter,
}

/// Fail-closed routing decision for indirect SER `DispatchRays` (`V4-D4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum IndirectSerDecision {
    DispatchRays,
    FallbackToCompute(IndirectSerSkipReason),
}

/// Pure fail-closed gate deciding whether a guest indirect `DISPATCH` can run
/// as `ExecuteIndirect(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS)` or must
/// fall back cleanly to the paired compute PSO without altering indirect counts.
#[inline]
#[allow(dead_code)]
pub const fn plan_indirect_ser(
    has_ser: bool,
    max_commands: u32,
    has_count_buffer: bool,
    split_in_parts: bool,
    native_override: bool,
    has_gpu_arg_converter: bool,
) -> IndirectSerDecision {
    if !has_ser {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NoSerStateObject);
    }
    if native_override {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NativeOverride);
    }
    if split_in_parts {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::SplitInParts);
    }
    if max_commands != 1 {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::MultipleRecords);
    }
    if has_count_buffer {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::GpuCountBuffer);
    }
    if !has_gpu_arg_converter {
        return IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NoArgConverter);
    }
    IndirectSerDecision::DispatchRays
}

/// V4-D1: Returns `D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS` (`0x400`)
/// strictly when OMM capture/linkage is active AND `rt_tier >= D3D12_RAYTRACING_TIER_1_2`
/// (`12`), else `0` (`D3D12_RAYTRACING_PIPELINE_FLAG_NONE`). Never set `0x400` on
/// DXR 1.0/1.1 or pre-Ada devices where `CreateStateObject` refuses it.
#[inline]
pub(crate) const fn ser_pipeline_flags(omm_active: bool, rt_tier: i32) -> i32 {
    if omm_active && rt_tier >= crate::rt::omm::d3d12::RAYTRACING_TIER_1_2 {
        crate::rt::omm::d3d12::RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS
    } else {
        0
    }
}

/// V3-6.1: Compiled DXR 1.2 RayGen-only `ID3D12StateObject` + 64-byte 1-entry upload SBT.
/// Shares the compute pipeline's existing global `ID3D12RootSignature` and dispatches
/// directly via `ID3D12GraphicsCommandList4::SetPipelineState1` + `DispatchRays`.
#[allow(dead_code)]
pub struct SerStateObject {
    state_object: windows::Win32::Graphics::Direct3D12::ID3D12StateObject,
    _sbt_buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    sbt_gpu_va: u64,
    threads_per_group: [u32; 3],
}

#[allow(dead_code)]
impl SerStateObject {
    /// Creates a DXR 1.2 RayGen-only `ID3D12StateObject` and populates its 1-entry 64-byte SBT
    /// from `ID3D12StateObjectProperties::GetShaderIdentifier(L"main")`.
    pub fn create(
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        root_signature: &windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
        raygen: &SerRayGen,
    ) -> Result<Self, String> {
        use std::ffi::c_void;
        use std::mem::ManuallyDrop;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
        use windows::core::{Interface, PCWSTR};

        let device5: ID3D12Device5 =
            device.cast().map_err(|e| format!("ID3D12Device5 unavailable for DXR 1.2 SER: {e}"))?;
        let mut wide_name: Vec<u16> = raygen.entry_point.encode_utf16().collect();
        wide_name.push(0);
        let export = D3D12_EXPORT_DESC {
            Name: PCWSTR::from_raw(wide_name.as_ptr()),
            ExportToRename: PCWSTR::null(),
            Flags: D3D12_EXPORT_FLAG_NONE,
        };
        let dxil_lib = D3D12_DXIL_LIBRARY_DESC {
            DXILLibrary: D3D12_SHADER_BYTECODE {
                pShaderBytecode: raygen.dxil.as_ptr().cast::<c_void>(),
                BytecodeLength: raygen.dxil.len(),
            },
            NumExports: 1,
            pExports: &export,
        };
        let shader_cfg = D3D12_RAYTRACING_SHADER_CONFIG {
            MaxPayloadSizeInBytes: SER_MAX_PAYLOAD_BYTES,
            MaxAttributeSizeInBytes: SER_MAX_ATTRIBUTE_BYTES,
        };
        let allow_omm = crate::rt::omm::is_capture_active() && crate::rt::omm::tier_1_2_supported(device);
        let pipeline_flags = ser_pipeline_flags(allow_omm, crate::hostcaps::of(device).rt_tier);
        let pipeline_cfg = D3D12_RAYTRACING_PIPELINE_CONFIG1 {
            MaxTraceRecursionDepth: 1,
            Flags: D3D12_RAYTRACING_PIPELINE_FLAGS(pipeline_flags),
        };
        let mut global_rs = D3D12_GLOBAL_ROOT_SIGNATURE {
            pGlobalRootSignature: ManuallyDrop::new(Some(root_signature.clone())),
        };
        let subobjects = [
            D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
                pDesc: (&raw const dxil_lib).cast::<c_void>(),
            },
            D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG,
                pDesc: (&raw const shader_cfg).cast::<c_void>(),
            },
            D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1,
                pDesc: (&raw const pipeline_cfg).cast::<c_void>(),
            },
            D3D12_STATE_SUBOBJECT {
                Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
                pDesc: (&raw const global_rs).cast::<c_void>(),
            },
        ];
        let desc = D3D12_STATE_OBJECT_DESC {
            Type: D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
            NumSubobjects: subobjects.len() as u32,
            pSubobjects: subobjects.as_ptr(),
        };
        // SAFETY: all subobject descriptors and wide_name remain alive for the duration of `CreateStateObject`.
        let state_res: windows::core::Result<ID3D12StateObject> = unsafe { device5.CreateStateObject(&desc) };
        // SAFETY: release our cloned `ID3D12RootSignature` reference after `CreateStateObject` finishes.
        unsafe { ManuallyDrop::drop(&mut global_rs.pGlobalRootSignature) };
        let state_object =
            state_res.map_err(|e| format!("CreateStateObject failed for {}: {e}", raygen.path.display()))?;

        let props: ID3D12StateObjectProperties = state_object
            .cast()
            .map_err(|e| format!("ID3D12StateObjectProperties query failed: {e}"))?;
        // SAFETY: `wide_name` is a valid NUL-terminated UTF-16 export name present in `state_object`.
        let ident_ptr = unsafe { props.GetShaderIdentifier(PCWSTR::from_raw(wide_name.as_ptr())) };
        if ident_ptr.is_null() {
            return Err(format!("GetShaderIdentifier({:?}) returned null", raygen.entry_point));
        }

        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: SER_SBT_ALIGNMENT,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut sbt_buffer: Option<ID3D12Resource> = None;
        // SAFETY: standard 64-byte upload buffer creation for the 1-entry RayGen SBT.
        unsafe {
            device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut sbt_buffer,
            )
        }
        .map_err(|e| format!("CreateCommittedResource (SER 1-entry SBT) failed: {e}"))?;
        let sbt_buffer = sbt_buffer.ok_or_else(|| "SER SBT resource was null".to_owned())?;

        let mut mapped: *mut c_void = std::ptr::null_mut();
        let read_range = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: upload heap buffer is CPU-mappable for 64 bytes; copy 32-byte identifier and zero-pad.
        unsafe {
            sbt_buffer
                .Map(0, Some(&read_range), Some(&mut mapped))
                .map_err(|e| format!("Map SER SBT failed: {e}"))?;
            std::ptr::write_bytes(mapped.cast::<u8>(), 0, SER_SBT_ALIGNMENT as usize);
            std::ptr::copy_nonoverlapping(
                ident_ptr.cast::<u8>(),
                mapped.cast::<u8>(),
                SER_SHADER_IDENTIFIER_BYTES as usize,
            );
            sbt_buffer.Unmap(0, None);
        }
        // SAFETY: buffer is valid and GPU-mapped.
        let sbt_gpu_va = unsafe { sbt_buffer.GetGPUVirtualAddress() };
        Ok(Self {
            state_object,
            _sbt_buffer: sbt_buffer,
            sbt_gpu_va,
            threads_per_group: raygen.threads_per_group,
        })
    }

    /// Underlying DXR state object (`SetPipelineState1`).
    pub fn state_object(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12StateObject {
        &self.state_object
    }

    /// Underlying RayGen SBT resource for command-list lifetime retention.
    pub fn sbt_resource(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        &self._sbt_buffer
    }

    /// GPU virtual address of the 64-byte aligned 1-entry RayGen SBT.
    pub fn sbt_gpu_va(&self) -> u64 {
        self.sbt_gpu_va
    }

    /// Compute threadgroup dimensions `[x, y, z]` mapped into `DispatchRays` `(Width, Height, Depth)`.
    pub fn threads_per_group(&self) -> [u32; 3] {
        self.threads_per_group
    }

    /// Builds the `D3D12_DISPATCH_RAYS_DESC` for compute group dimensions `(groups_x, groups_y, groups_z)`.
    pub fn dispatch_rays_desc(
        &self,
        groups_x: u32,
        groups_y: u32,
        groups_z: u32,
    ) -> windows::Win32::Graphics::Direct3D12::D3D12_DISPATCH_RAYS_DESC {
        build_dispatch_rays_desc(self.sbt_gpu_va, groups_x, groups_y, groups_z, self.threads_per_group)
    }

    /// Binds this DXR 1.2 state object via `SetPipelineState1` and dispatches rays matching
    /// compute group counts `(groups_x, groups_y, groups_z)` (compute root signature and root
    /// bindings must already be set on `list`).
    pub fn dispatch_rays(
        &self,
        list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
        groups_x: u32,
        groups_y: u32,
        groups_z: u32,
    ) -> Result<(), String> {
        use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList4;
        use windows::core::Interface;

        let list4: ID3D12GraphicsCommandList4 =
            list.cast().map_err(|e| format!("ID3D12GraphicsCommandList4 unavailable for DispatchRays: {e}"))?;
        let desc = self.dispatch_rays_desc(groups_x, groups_y, groups_z);
        // SAFETY: `state_object` and `_sbt_buffer` remain alive while `self` is retained by the pipeline cache.
        unsafe {
            list4.SetPipelineState1(&self.state_object);
            list4.DispatchRays(&desc);
        }
        Ok(())
    }
}

// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
/// W9B-6: The quad mask variant of replaced pixel program `hash` (`host`: its interface as
/// [`apply`] made it): the variant's code (`apps/larp/build.rs` `quad_variant`, killing pixels
/// whose bit of `USER_QUAD_MASK` is clear, with no early depth test) in that interface with
/// `USER_QUAD_MASK` added. Returns `Err(reason)` if `LARP_NATIVE_QUAD=0`, no replacement or
/// `.quad.dxil` variant exists, or the variant does not fit `host`'s interface.
pub fn quad_variant(hash: &str, stage: &str, host: &HostShader) -> Result<HostShader, String> {
    if !native_quad() {
        return Err("LARP_NATIVE_QUAD=0".to_owned());
    }
    if stage != "pixel" {
        return Err(format!("stage {stage} has no quad mask variant"));
    }
    let replacement_hash = ReplacementHash::parse(hash).ok_or_else(|| "invalid program hash".to_owned())?;
    let file = file(replacement_hash, stage).ok_or_else(|| "no replacement in use".to_owned())?;
    let Some((bytes, bindings, dword, quad_ud_dwords)) = file.quad.as_deref() else {
        return Err(format!("{} has no quad mask variant", file.path.display()));
    };
    if let Some(u) = host
        .user_data
        .iter()
        .find(|u| u.index == *dword || u.root == RootType::Other(USER_QUAD_MASK))
    {
        return Err(format!(
            "user-data dword {} is the interface's already ({:?})",
            u.index, u.root
        ));
    }
    let mut with = host.clone();
    with.user_data
        .push(UserData { index: *dword, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 });
    if let Some(b) = bindings.iter().find(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))
    }) {
        return Err(format!(
            "it binds {b}, which the host does not declare for it (it declares: {})",
            interface(&with)
        ));
    }
    if !user_data_fits(*quad_ud_dwords, with.user_data_dwords()) {
        return Err(format!(
            "its b{} space0 cbuffer declares {} dwords, exceeding the host's {} ({})",
            with.user_data_reg,
            quad_ud_dwords,
            with.user_data_dwords(),
            interface(&with)
        ));
    }
    with.dxil = bytes.clone();
    Ok(with)
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = ReplacementHash::parse(hash).and_then(|hash| file(hash, stage)) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
/// W11B-6c (`47-clancy-larp f5989a2`, paired with `W11D-7b`): replaces a static sampler's
/// `D3D12_FILTER` reduction mode bits (`0x180`: min `0x100`, max `0x180`) with the comparison
/// reduction (`0x80`) rather than ORing `0x80` (which turned min `0x100` into max `0x180`).
const fn comparison_filter(filter: u32) -> u32 {
    (filter & !0x180) | 0x80
}

pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(ReplacementHash::parse(hash)?, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        user_data_reg: 0,
        packed_t252: false,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter = comparison_filter(s.filter);
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Runtime opt-out (`LARP_REPLACE_BYTES_IN_HEAP=0`) for allowing verified
/// bit-31-aware HLSL replacement shaders to consume `BYTES_IN_HEAP` directly
/// from `t252` without forcing `EVERY_ENTRY` single-slot raw SRV creation.
fn bytes_in_heap_replace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("LARP_REPLACE_BYTES_IN_HEAP")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
    })
}

/// Verified HLSL replacement shaders that unpack bit-31 `BYTES_IN_HEAP`
/// (`(w >> 31) != 0 ? (HEAP_VIEW_SLOT, w << 4) : (w, shifts[w])`) on every raw
/// `ByteAddressBuffer` SRV loaded from `t252`.
const BYTES_IN_HEAP_SAFE_REPLACEMENTS: &[u64] = &[
    // Hand-written high-draw-count pixel / mesh / vertex replacements:
    0x2d0c_ace6_5bc0_5bb2, // hair pixel
    0x456f_02b5_2910_aabc, // DoF bokeh pixel
    0x64ea_0f34_28db_6a24, // prop/foliage g-buffer pixel (prop_foliage_gbuffer.hlsli)
    0x6539_386a_badf_88c7, // prop/foliage g-buffer pixel (prop_foliage_gbuffer.hlsli)
    0x89a6_2261_7919_c92a, // foliage mesh (foliage_mesh_common.hlsli)
    0xadc5_c689_b055_2cc2, // foliage mesh (foliage_mesh_common.hlsli)
    0xe732_a8b4_bea4_c0dd, // DoF vertex
    // Verified compute replacements (`bc_table_abi.hlsli` + hand-written `open_raw`):
    0x2620_6188_6907_2a85, // extended local-shadow tile classifier (W9B-5)
    0x2809_db6c_31de_483d, // wave-coalesced atomic compute
    0x4e0a_71f8_c27a_9b74, // CS_WavePerSplineConstraint_32 (groupshared H2 hair fix, pinned variant)
    0x5772_4872_8544_d74b, // volumetric fog upsample A (volumetric_fog_upsample.hlsli, W9B-4)
    0x5da8_3868_971a_cee9, // CS_WavePerSplineConstraint_32 (groupshared H2 hair fix)
    0x7188_3e40_620a_567a, // RT reflections temporal reprojection (W9B-4)
    // 0x8dd8_d739_047f_e557 retired: corrupted RT shader bins (water glints & dim reflections); native Rule::ConsoleBranches is clean
    0xb8f3_f797_9d6b_bc50, // CS_WriteRasterClassificationResults (W9B-3)
    0xc06a_a621_12ff_ba4c, // ptfx_CS_lightAtlas_Trail (bc_table_abi.hlsli, native Wave64 tile64)
    // 0xc9da_71da_40af_2e28 retired: hand-written ptfx_CS_PreRenderSprite (e5c8b945) inverted (s52 & 0x80000)==0 direct/indirect count branch, reused int s7_hdr as float cull distance, and reused camera ray v48..v50 as quad span (causing blinking/vanishing explosion plumes & fire); native Rule::WaveWideMade in whole.rs is clean
    0xdf11_dcd0_12cd_7382, // TAA resolve (W9B-4)
    0xe9f0_44cc_2135_ac16, // volumetric fog upsample B (volumetric_fog_upsample.hlsli, W9B-4)
    0xeae3_498e_6553_afa8, // CS_CalcRasterClassificationListCounts
    0xfd46_5200_3220_8bed, // auto-exposure histogram
];

fn is_bytes_in_heap_safe_replacement(hash: ReplacementHash) -> bool {
    BYTES_IN_HEAP_SAFE_REPLACEMENTS.contains(&hash.0)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    let heap = HEAP.read().unwrap_or_else(|e| e.into_inner());
    let Some(heap) = heap.as_ref() else { return false };
    ReplacementHash::parse(hash).is_some_and(|hash| heap.contains(&hash))
}

/// Whether the replacement in use for program `hash` binds the layer's HDR
/// tone-mapping constants (`b13 space50`, `crate::tonemap`).
pub fn layer_constants(hash: &str) -> bool {
    let set = LAYER_CONSTANTS.read().unwrap_or_else(|e| e.into_inner());
    let Some(set) = set.as_ref() else { return false };
    ReplacementHash::parse(hash).is_some_and(|hash| set.contains(&hash))
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_bundled_shader_is_rejected_without_rewriting_its_digest() {
        let mut short = [0u8; 19];
        assert!(check_digest(&mut short, true).is_err());
        assert!(check_digest(&mut short, false).is_err());

        let mut bytes = [0u8; 32];
        let digest = larp_shader::emit::container_digest(&bytes);
        bytes[4..20].copy_from_slice(&digest);
        assert_eq!(check_digest(&mut bytes, true), Ok(false));

        // Corrupt payload: bundled rejects without rewriting bytes[4..20].
        bytes[31] ^= 1;
        assert!(check_digest(&mut bytes, true).is_err());
        assert_eq!(&bytes[4..20], &digest);

        // User-supplied folder repairs the digest in memory and then passes strict check.
        assert_eq!(check_digest(&mut bytes, false), Ok(true));
        assert_eq!(check_digest(&mut bytes, true), Ok(false));

        // Bundled folder classification: unset env or `<exe_dir>/shader-replace` is bundled;
        // a distinct user-supplied directory is not.
        let exe = Path::new(r"C:\game\larp.exe");
        assert!(is_bundled_folder(None, Some(exe)));
        assert!(is_bundled_folder(None, None));
        assert!(is_bundled_folder(Some(Path::new(r"C:\game\shader-replace")), Some(exe)));
        assert!(!is_bundled_folder(Some(Path::new(r"C:\custom\shader-replace")), Some(exe)));
        assert!(!is_bundled_folder(Some(Path::new(r"C:\custom\shader-replace")), None));
    }

    #[test]
    fn psv0_requires_full_declared_records_without_overflow() {
        let mut bytes = [0u8; 36];
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&24u32.to_le_bytes());
        assert_eq!(psv0_bindings(&bytes).unwrap().len(), 1);
        // Missing final byte of the 24-byte record's unread flags field.
        assert!(psv0_bindings(&bytes[..35]).is_err());
        // Huge count must be rejected cleanly without overflow or allocation.
        bytes[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(psv0_bindings(&bytes).is_err());
        // Huge info offset must not overflow.
        let mut bad_info = [0u8; 16];
        bad_info[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(psv0_bindings(&bad_info).is_err());
        // Stride < 16 is rejected.
        let mut bad_stride = [0u8; 36];
        bad_stride[4..8].copy_from_slice(&1u32.to_le_bytes());
        bad_stride[8..12].copy_from_slice(&12u32.to_le_bytes());
        assert!(psv0_bindings(&bad_stride).is_err());
    }

    #[test]
    fn replacement_lookup_keeps_the_same_filename_rules() {
        let (hash, stage, kind) = key("0000023456789abc.compute.dxil", ".dxil").unwrap();
        assert_eq!(hash.0, 0x0000_0234_5678_9abc);
        assert_eq!(hash.to_string(), "0000023456789abc");
        assert_eq!(stage, "compute");
        assert_eq!(kind, ShaderKind::Compute);
        assert!(key("0000023456789abc.compute.views", ".views").is_some());
        assert!(key("0000023456789abC.compute.dxil", ".dxil").is_none());
        assert!(key("23456789abc.compute.dxil", ".dxil").is_none());
        assert!(key("0000023456789abc.Compute.dxil", ".dxil").is_none());
    }

    #[test]
    fn views_parses_keep_translation_views() {
        let (v, heap, keep) = parse_views("# packed t252\nkeep-translation-views\n").unwrap();
        assert!(v.is_empty());
        assert!(!heap);
        assert!(keep);
        assert!(parse_views("# empty\n").is_err());
    }

    #[test]
    fn w8b4_w8b6_variant_switches_parse_correctly() {
        assert!(!committed_guard_for(None, false));
        assert!(committed_guard_for(None, true));
        assert!(committed_guard_for(Some("1"), false));
        assert!(!committed_guard_for(Some("0"), true));

        assert_eq!(shadow_history_folder_of(None), None);
        assert_eq!(shadow_history_folder_of(Some("0")), None);
        assert_eq!(shadow_history_folder_of(Some("careful")), Some("shadow-history"));
        assert_eq!(shadow_history_folder_of(Some("1")), Some("shadow-history"));
        assert_eq!(shadow_history_folder_of(Some("strong")), Some("shadow-history-strong"));
        assert_eq!(shadow_history_folder_of(Some("2")), Some("shadow-history-strong"));

        assert!(!noise_shuffle_enabled_for(None));
        assert!(noise_shuffle_enabled_for(Some("1")));
        assert!(!tile64_enabled_for(None));
        assert!(tile64_enabled_for(Some("1")));
    }

    #[test]
    fn opt_in_overlays_compose_with_indirection_without_shadowing() {
        let mk = |name: &str| File {
            path: PathBuf::from(name),
            bytes: Vec::new(),
            digest_set: false,
            bindings: Vec::new(),
            user_data_dwords: 0,
            views: Vec::new(),
            heap: false,
            keep_translation_views: false,
            interface: None,
            wide: None,
            at_6_9: None,
            raygen_6_9: None,
            raygen_6_9_wide: None,
            raygen_6_9_indirection: None,
            raygen_6_9_indirection_wide: None,
            at_6_10: None,
            intel: None,
            intel_only: false,
            battlemage: None,
            indirection: None,
            quad: None,
            shadow_history: None,
            noise_shuffle: None,
            tile64: None,
            miss: None,
            is_miss: false,
            miss_only: false,
        };
        fn path_of(f: &File) -> &str {
            f.path.to_str().unwrap()
        }

        let mut base = mk("base.dxil");
        base.indirection = Some(Box::new(mk("ind/base.dxil")));
        let mut sh = mk("sh/base.dxil");
        sh.indirection = Some(Box::new(mk("sh/ind/base.dxil")));
        base.shadow_history = Some(Box::new(sh));
        let mut ns = mk("ns/base.dxil");
        ns.indirection = Some(Box::new(mk("ns/ind/base.dxil")));
        base.noise_shuffle = Some(Box::new(ns));
        base.tile64 = Some(Box::new(mk("t64/base.dxil"))); // intentionally no indirection sub-variant

        assert_eq!(path_of(pick_overlay_for(&base, true, false, false, false)), "ind/base.dxil");
        assert_eq!(path_of(pick_overlay_for(&base, true, true, false, false)), "sh/ind/base.dxil");
        assert_eq!(path_of(pick_overlay_for(&base, false, true, false, false)), "sh/base.dxil");
        assert_eq!(path_of(pick_overlay_for(&base, true, false, true, false)), "ns/ind/base.dxil");
        // Missing combined variant must safely fall back to indirection rather than non-indirection.
        assert_eq!(path_of(pick_overlay_for(&base, true, false, false, true)), "ind/base.dxil");
        assert_eq!(path_of(pick_overlay_for(&base, false, false, false, true)), "t64/base.dxil");

        // Shaders that do not use resolve_virt_slot (base.indirection == None) keep working with indirection_on.
        let mut non_ind = mk("plain.dxil");
        non_ind.noise_shuffle = Some(Box::new(mk("ns/plain.dxil")));
        assert_eq!(path_of(pick_overlay_for(&non_ind, true, false, true, false)), "ns/plain.dxil");
    }

    #[test]
    fn sprite_wave64_variant_gate_and_selection() {
        // Default-ON on AMD Wave64 hardware (RDNA 32..64, GCN 64..64); OFF on Wave32-only, unknown, or non-AMD.
        assert!(sprite_wave64_enabled_for(None, true, Some((32, 64))));
        assert!(sprite_wave64_enabled_for(None, true, Some((64, 64))));
        assert!(!sprite_wave64_enabled_for(None, true, Some((32, 32))));
        assert!(!sprite_wave64_enabled_for(None, true, None));
        assert!(!sprite_wave64_enabled_for(None, false, Some((32, 32))));
        assert!(!sprite_wave64_enabled_for(None, false, Some((32, 64))));

        // Kill-switch (=0/off/false/no) disables Wave64 even on AMD Wave64 hardware.
        for off in ["0", "off", "false", "no", " OFF "] {
            assert!(!sprite_wave64_enabled_for(Some(off), true, Some((32, 64))), "{off}");
        }
        // Explicit opt-in (=1) requires hardware Wave64 support.
        assert!(sprite_wave64_enabled_for(Some("1"), false, Some((32, 64))));
        assert!(!sprite_wave64_enabled_for(Some("1"), false, Some((32, 32))));

        // Tile64 path detection matches all four compiled layouts without false positives.
        for yes in [
            "out/tile64/2561af9577c47289.compute.dxil",
            "out/tile64/heap-2097152/2561af9577c47289.compute.dxil",
            "out/tile64/indirection/2561af9577c47289.compute.dxil",
            "out/tile64/indirection/heap-2097152/2561af9577c47289.compute.dxil",
        ] {
            assert!(is_tile64_variant_path(Path::new(yes)), "{yes}");
        }
        for no in [
            "out/2561af9577c47289.compute.dxil",
            "C:/tile64/sr/2561af9577c47289.compute.dxil",
            "out/indirection/2561af9577c47289.compute.dxil",
        ] {
            assert!(!is_tile64_variant_path(Path::new(no)), "{no}");
        }

        // End-to-end variant selection for `2561af9577c47289` vs kill-switch.
        let mk = |name: &str| File {
            path: PathBuf::from(name),
            bytes: name.as_bytes().to_vec(),
            digest_set: false,
            bindings: Vec::new(),
            user_data_dwords: 0,
            views: Vec::new(),
            heap: false,
            keep_translation_views: false,
            interface: None,
            wide: None,
            at_6_9: None,
            raygen_6_9: None,
            raygen_6_9_wide: None,
            raygen_6_9_indirection: None,
            raygen_6_9_indirection_wide: None,
            at_6_10: None,
            intel: None,
            intel_only: false,
            battlemage: None,
            indirection: None,
            quad: None,
            shadow_history: None,
            noise_shuffle: None,
            tile64: None,
            miss: None,
            is_miss: false,
            miss_only: false,
        };
        let mut sprite = mk("2561af9577c47289.compute.dxil");
        sprite.tile64 = Some(Box::new(mk("tile64/2561af9577c47289.compute.dxil")));

        let amd_on = sprite_wave64_enabled_for(None, true, Some((32, 64)));
        assert_eq!(
            select_variant_for_tile64(SPRITE_WAVE64_HASH, &sprite, true, amd_on).unwrap().path,
            Path::new("tile64/2561af9577c47289.compute.dxil")
        );
        let killed = sprite_wave64_enabled_for(Some("0"), true, Some((32, 64)));
        assert_eq!(
            select_variant_for_tile64(SPRITE_WAVE64_HASH, &sprite, true, killed).unwrap().path,
            Path::new("2561af9577c47289.compute.dxil")
        );
        let nvidia = sprite_wave64_enabled_for(None, false, Some((32, 32)));
        assert_eq!(
            select_variant_for_tile64(SPRITE_WAVE64_HASH, &sprite, true, nvidia).unwrap().path,
            Path::new("2561af9577c47289.compute.dxil")
        );
        // Without a loaded tile64 child, gracefully falls back to the Wave32 base.
        sprite.tile64 = None;
        assert_eq!(
            select_variant_for_tile64(SPRITE_WAVE64_HASH, &sprite, true, amd_on).unwrap().path,
            Path::new("2561af9577c47289.compute.dxil")
        );

        // End-to-end variant selection for `c06aa62112ffba4c` (`ptfx_CS_lightAtlas_Trail`).
        for yes in [
            "out/tile64/c06aa62112ffba4c.compute.dxil",
            "out/tile64/heap-2097152/c06aa62112ffba4c.compute.dxil",
            "out/tile64/indirection/c06aa62112ffba4c.compute.dxil",
            "out/tile64/indirection/heap-2097152/c06aa62112ffba4c.compute.dxil",
        ] {
            assert!(is_tile64_variant_path(Path::new(yes)), "{yes}");
        }
        let mut trail = mk("c06aa62112ffba4c.compute.dxil");
        trail.tile64 = Some(Box::new(mk("tile64/c06aa62112ffba4c.compute.dxil")));
        assert_eq!(
            select_variant_for_tile64(TRAIL_WAVE64_HASH, &trail, true, amd_on).unwrap().path,
            Path::new("tile64/c06aa62112ffba4c.compute.dxil")
        );
        assert_eq!(
            select_variant_for_tile64(TRAIL_WAVE64_HASH, &trail, true, killed).unwrap().path,
            Path::new("c06aa62112ffba4c.compute.dxil")
        );
        assert_eq!(
            select_variant_for_tile64(TRAIL_WAVE64_HASH, &trail, true, nvidia).unwrap().path,
            Path::new("c06aa62112ffba4c.compute.dxil")
        );
        trail.tile64 = None;
        assert_eq!(
            select_variant_for_tile64(TRAIL_WAVE64_HASH, &trail, true, amd_on).unwrap().path,
            Path::new("c06aa62112ffba4c.compute.dxil")
        );
        assert!(!AMD_COMMITTED_GUARD_HASHES.contains(&TRAIL_WAVE64_HASH.0));
    }

    #[test]
    fn bytes_in_heap_allowlisted_shaders_unpack_bit31() {
        // Guards against overwriting an allowlisted BYTES_IN_HEAP-safe HLSL replacement
        // (such as eae3498e6553afa8, CS_CalcRasterClassificationListCounts) with a version
        // that feeds raw t252 SRV slots straight into `ResourceDescriptorHeap[min(se, NULL_SLOT)]`
        // without unpacking bit 31 (`HEAP_VIEW_SLOT` + `se << 4u`).
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("replace");
        let entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("shaders/replace readable")
            .flatten()
            .map(|e| e.path())
            .collect();
        for &raw in BYTES_IN_HEAP_SAFE_REPLACEMENTS {
            let prefix = format!("{raw:016x}.");
            let path = entries
                .iter()
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".hlsl"))
                })
                .unwrap_or_else(|| panic!("missing HLSL source for allowlisted {raw:016x}"));
            let mut to_check = vec![path.clone()];
            let root_src = std::fs::read_to_string(path).expect("read HLSL");
            for line in root_src.lines() {
                if let Some(rest) = line.trim().strip_prefix("#include")
                    && let Some(inc) = rest.trim().strip_prefix('"').and_then(|r| r.split('"').next())
                    && inc != "view_heap_layout.hlsli"
                {
                    let inc_path = dir.join(inc);
                    if inc_path.is_file() {
                        to_check.push(inc_path);
                    }
                }
            }
            for check_path in to_check {
                let src = std::fs::read_to_string(&check_path).expect("read HLSL");
                let lines: Vec<&str> = src.lines().collect();
                for (idx, line) in lines.iter().enumerate() {
                    if line.contains("ByteAddressBuffer")
                        && !line.contains("RWByteAddressBuffer")
                        && line.contains("ResourceDescriptorHeap[")
                        && !line.contains("heap_bab(")
                    {
                        let start = idx.saturating_sub(12);
                        let window = lines[start..=idx].join("\n");
                        let unpacks_bit31 = window.contains("HEAP_VIEW_SLOT")
                            && (window.contains(">> 31")
                                || window.contains("0x80000000")
                                || window.contains("asint(")
                                || window.contains("< 0"));
                        assert!(
                            unpacks_bit31,
                            "{}:{} binds ByteAddressBuffer from ResourceDescriptorHeap without unpacking bit-31 BYTES_IN_HEAP:\n{window}",
                            check_path.display(),
                            idx + 1,
                        );
                    }
                    if (line.contains("t_shifts.Load")
                        || line.contains("view_shifts.Load")
                        || line.contains("view_shift(")
                        || line.contains("viewShift(")
                        || line.contains("open_raw")
                        || line.contains("v.base =")
                        || line.contains("r.shift ="))
                        && line.contains("<< 4")
                    {
                        let true_arm = line
                            .split_once('?')
                            .map(|(_, rest)| rest.split_once(':').map_or(rest, |(t, _)| t))
                            .unwrap_or(line);
                        assert!(
                            true_arm.contains(">> 26"),
                            "{}:{} unpacks BYTES_IN_HEAP raw SRV without W8D-3 bits 28..29 (`>> 26`) in true arm:\n{line}",
                            check_path.display(),
                            idx + 1,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn w9b_switches_and_intel_gating_work() {
        // W9B-5: LARP_SHADOW_CLASSIFIER_EXT defaults ON and only bypasses 2620618869072a85 compute.
        assert!(extended_classifier_for(None));
        assert!(extended_classifier_for(Some("1")));
        assert!(!extended_classifier_for(Some("0")));
        assert!(skip_shadow_classifier_for(LOCAL_CLASSIFIER, "compute", false));
        assert!(!skip_shadow_classifier_for(LOCAL_CLASSIFIER, "compute", true));
        assert!(!skip_shadow_classifier_for(LOCAL_CLASSIFIER, "pixel", false));
        assert!(!skip_shadow_classifier_for("96ccb14ef981fd85", "compute", false));

        // W9B-6: LARP_NATIVE_QUAD defaults ON.
        assert!(native_quad_for(None));
        assert!(native_quad_for(Some("1")));
        assert!(!native_quad_for(Some("0")));

        // W9B-7: Intel low-scratch and Battlemage RT copies are strictly Intel-gated (0 NVIDIA/AMD impact).
        assert_eq!(intel_family_for(None, false, Some(true), 0xE20B), None);
        assert_eq!(intel_family_for(Some("battlemage"), false, Some(true), 0xE20B), None);
        assert_eq!(intel_family_for(None, true, Some(true), 0x56A0), Some(IntelFamily::Battlemage));
        assert_eq!(intel_family_for(None, true, Some(false), 0x56A0), Some(IntelFamily::Alchemist));
        assert_eq!(intel_family_for(Some("alchemist"), true, Some(true), 0xE20B), Some(IntelFamily::Alchemist));
        assert_eq!(intel_family_for(None, true, None, 0xE20B), Some(IntelFamily::Battlemage));
        assert!(!intel_low_scratch_for(None, false));
        assert!(intel_low_scratch_for(None, true));
        assert!(!intel_low_scratch_for(Some("0"), true));
        assert!(!battlemage_copies_for(None, None));
        assert!(!battlemage_copies_for(None, Some(IntelFamily::Alchemist)));
        assert!(battlemage_copies_for(None, Some(IntelFamily::Battlemage)));
        assert!(!battlemage_copies_for(Some("0"), Some(IntelFamily::Battlemage)));
    }

    #[test]
    fn v351_replacements_use_resolve_virt_slot_not_raw_title_limit() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("replace");
        let mut stack = vec![dir];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("read shaders/replace").flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                let ext = p.extension().and_then(|e| e.to_str());
                if !matches!(ext, Some("hlsl" | "hlsli")) {
                    continue;
                }
                if p.file_name().and_then(|n| n.to_str()) == Some("view_heap_layout.hlsli") {
                    continue;
                }
                let src = std::fs::read_to_string(&p).expect("read HLSL");
                for (idx, line) in src.lines().enumerate() {
                    let code = line.split("//").next().unwrap_or("");
                    if code.contains("static const uint") && code.contains("= TITLE_LIMIT") {
                        continue;
                    }
                    if p.file_name().and_then(|n| n.to_str()) == Some("trace_shadow_rays.hlsli")
                        && code.contains("slot < TITLE_LIMIT")
                    {
                        continue;
                    }
                    for forbidden in ["TITLE_LIMIT", "TITLE_SLOTS_END", "VIEW_TITLE_LIMIT", "TITLE_VIEW_LIMIT"] {
                        assert!(
                            !code.contains(forbidden),
                            "{}:{} still clamps virtual slot directly against {forbidden} instead of calling resolve_virt_slot():\n{line}",
                            p.display(),
                            idx + 1,
                        );
                    }
                }
            }
        }
    }

    static REFUSED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Verifies `NM-0c`: `<hash>.compute.miss.dxil` is selected strictly when `!rt_active`.
    #[test]
    fn miss_variant_selected_only_when_rt_inactive() {
        let mk = |tag: &str| File {
            path: PathBuf::from(tag),
            bytes: tag.as_bytes().to_vec(),
            digest_set: false,
            bindings: Vec::new(),
            user_data_dwords: 0,
            views: Vec::new(),
            heap: false,
            keep_translation_views: false,
            interface: None,
            wide: None,
            at_6_9: None,
            raygen_6_9: None,
            raygen_6_9_wide: None,
            raygen_6_9_indirection: None,
            raygen_6_9_indirection_wide: None,
            at_6_10: None,
            intel: None,
            intel_only: false,
            battlemage: None,
            indirection: None,
            quad: None,
            shadow_history: None,
            noise_shuffle: None,
            tile64: None,
            miss: None,
            is_miss: false,
            miss_only: false,
        };
        let mut parent = mk("base");
        parent.miss = Some(Box::new(mk("miss")));
        let h = ReplacementHash::parse("0000000000000001").unwrap();
        assert_eq!(select_variant_for(h, &parent, true).unwrap().bytes, b"base");
        assert_eq!(select_variant_for(h, &parent, false).unwrap().bytes, b"miss");
        // RT-requiring replacement without `.miss` is skipped cleanly when RT is off (GH #62/#65).
        let mut rt_no_miss = mk("rt-base");
        rt_no_miss.views.push(View { k: 0, slot: 1, dword: 0, positions: false });
        assert_eq!(select_variant_for(h, &rt_no_miss, true).unwrap().bytes, b"rt-base");
        assert!(select_variant_for(h, &rt_no_miss, false).is_none());
        let mut rt_binding_only = mk("rt-binding");
        rt_binding_only.bindings.push(Binding { kind: 4, space: ROOT_CBV_SPACE, lower: 248, upper: 248, structure: true });
        assert!(select_variant_for(h, &rt_binding_only, false).is_none());
        // Non-RT replacement without `.miss` remains selected when RT is off.
        let non_rt = mk("non-rt");
        assert_eq!(select_variant_for(h, &non_rt, false).unwrap().bytes, b"non-rt");
        let mut standalone = mk("miss-only-parent");
        standalone.miss_only = true;
        standalone.miss = Some(Box::new(mk("miss-only")));
        assert!(select_variant_for(h, &standalone, true).is_none());
        assert_eq!(select_variant_for(h, &standalone, false).unwrap().bytes, b"miss-only");
        let mut root_srvs = vec![248, 249, 250, 252, 253, 254, 255];
        let mut root_uavs = vec![248, 252, 253, 254];
        let miss_bindings = [
            Binding { kind: 4, space: ROOT_CBV_SPACE, lower: 252, upper: 252, structure: false },
            Binding { kind: 4, space: ROOT_CBV_SPACE, lower: 253, upper: 253, structure: false },
            Binding { kind: 7, space: ROOT_CBV_SPACE, lower: 253, upper: 253, structure: false },
        ];
        strip_unused_rt_bindings(&miss_bindings, &mut root_srvs, &mut root_uavs);
        assert_eq!(root_srvs, vec![252, 253, 255]);
        assert_eq!(root_uavs, vec![253]);
        assert_eq!(key("0000000000000001.compute.miss.dxil", ".miss.dxil").unwrap().1, "compute");
    }

    /// A raw view starts up to 12 bytes before the console's (`t253`), so every
    /// access through one adds its own slot's shift (`37-legend a5b916a`, GPL-3.0-or-later).
    #[test]
    fn every_heap_raw_access_applies_its_own_slot_shift() {
        fn argument(text: &str) -> Option<(&str, &str)> {
            let mut depth = 1;
            for (i, c) in text.char_indices() {
                depth += i32::from(c == '(') - i32::from(c == ')');
                if depth == 0 {
                    return Some((&text[..i], &text[i + 1..]));
                }
            }
            None
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        let (mut calls, mut unshifted) = (0usize, Vec::new());
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if !path.extension().is_some_and(|e| e == "hlsl" || e == "hlsli") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let source = std::fs::read_to_string(&path).unwrap();
            let source: String = source
                .lines()
                .flat_map(|l| [l.split("//").next().unwrap(), "\n"])
                .collect();
            let line = |rest: &str| source[..source.len() - rest.len()].matches('\n').count() + 1;
            for helper in ["heap_srv_raw", "heap_uav_raw"] {
                for (at, _) in source.match_indices(helper) {
                    let after = &source[at + helper.len()..];
                    let Some(after) = after
                        .strip_prefix('(')
                        .or_else(|| after.strip_prefix("_nu("))
                    else {
                        continue;
                    };
                    let Some((slot, rest)) = argument(after) else {
                        continue;
                    };
                    if slot.starts_with("uint ") {
                        continue;
                    }
                    let slot = slot
                        .strip_prefix("NonUniformResourceIndex(")
                        .and_then(|s| argument(s).map(|(inner, _)| inner))
                        .unwrap_or(slot);
                    if let Some(call) = rest.strip_prefix('.') {
                        calls += 1;
                        let args = call.split_once('(').unwrap().1;
                        if !args.starts_with(&format!("shifted({slot}, ")) {
                            unshifted.push(format!("{name}:{} {slot}", line(after)));
                        }
                        continue;
                    }
                    let view = source[..at].trim_end();
                    let Some(view) = view.strip_suffix('=').map(str::trim_end) else {
                        continue;
                    };
                    let view = view.rsplit(char::is_whitespace).next().unwrap();
                    let shift_var = slot
                        .strip_prefix("p.")
                        .map(|field| format!("shadow_rays_shift_off({field}_shift, "));
                    let shift_by = format!("shifted_by({}, ", slot.replacen("s_", "sh_", 1));
                    let local_shift = "shifted_by(shift, ";
                    for (at, dotted) in source.match_indices(&format!("{view}.")) {
                        calls += 1;
                        let args = source[at + dotted.len()..].split_once('(').unwrap().1;
                        let ok = args.starts_with(&shift_by)
                            || (slot == "slot" && args.starts_with(local_shift))
                            || shift_var.as_deref().is_some_and(|p| args.starts_with(p));
                        if !ok {
                            unshifted.push(format!("{name}:{} {slot}", line(args)));
                        }
                    }
                }
            }
        }
        assert!(calls > 0, "no raw accesses found in kept replacement shaders");
        assert!(
            unshifted.is_empty(),
            "{} raw accesses without their slot's shift:\n{}",
            unshifted.len(),
            unshifted.join("\n")
        );
    }

    #[test]
    fn compiled_shader_replace_folder_loads_with_zero_refusals() {
        let _guard = REFUSED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("shader-replace");
        if !dir.is_dir() {
            return;
        }
        let before = REFUSED.load(Relaxed);
        let loaded = read(&dir, true).expect("read compiled target/shader-replace");
        let after = REFUSED.load(Relaxed);
        assert_eq!(after - before, 0, "compiled target/shader-replace had refused files");
        let pixel_count = loaded.keys().filter(|(_, stage)| *stage == "pixel").count();
        let quad_count = loaded.values().filter(|f| f.quad.is_some()).count();
        assert!(pixel_count >= 4, "expected >= 4 remaining pixel replacements, got {pixel_count}");
        assert_eq!(quad_count, pixel_count, "expected all {pixel_count} pixel replacements to attach .quad.dxil");
        let ind_count = loaded.values().filter(|f| f.indirection.is_some()).count();
        assert!(ind_count >= 45, "expected >= 45 indirection variants, got {ind_count}");
        let intel_only_count = loaded.values().filter(|f| f.intel_only).count();
        assert_eq!(intel_only_count, 11, "expected 11 Intel Arc-only low-scratch compute shaders");
        let bmg_count = loaded.values().filter(|f| f.battlemage.is_some()).count();
        assert_eq!(bmg_count, 16, "expected 16 Battlemage guarded RT shader copies");
        for ps in ["64ea0f3428db6a24", "6539386abadf88c7"] {
            let h = ReplacementHash::parse(ps).unwrap();
            let f = loaded.get(&(h, "pixel")).unwrap_or_else(|| panic!("missing pixel shader {ps}"));
            assert!(f.quad.is_some(), "pixel shader {ps} missing .quad.dxil");
            assert!(f.indirection.is_some(), "pixel shader {ps} missing indirection variant");
            assert!(
                f.indirection.as_deref().and_then(|i| i.quad.as_ref()).is_some(),
                "pixel shader {ps} missing indirection .quad.dxil"
            );
        }
        let cls_h = ReplacementHash::parse("2620618869072a85").unwrap();
        let cls = loaded.get(&(cls_h, "compute")).expect("missing W9B-5 2620618869072a85");
        assert!(cls.indirection.is_some(), "2620618869072a85 missing indirection variant");
        if dir.join(AT_6_9).is_dir() {
            for ser in [
                "645f920002a6a43f",
                "47c46db387f30d7e",
                "51ada146938b49a2",
                "02737aba304c298a",
                "32ed072b9f845048",
            ] {
                let h = ReplacementHash::parse(ser).unwrap();
                let f = loaded.get(&(h, "compute")).unwrap_or_else(|| panic!("missing compute parent {ser}"));
                assert!(f.raygen_6_9.is_some(), "SER shader {ser} missing 6_9/{ser}.raygen.dxil");
                assert!(
                    f.wide
                        .as_deref()
                        .and_then(|w| w.raygen_6_9.as_deref())
                        .or(f.raygen_6_9_wide.as_deref())
                        .is_some(),
                    "SER shader {ser} missing heap-2097152/6_9/{ser}.raygen.dxil"
                );
            }
        }
    }

    #[test]
    fn dxr12_ser_policy_rdat_bindings_and_dispatch_rays_desc() {
        // Strict hardware + env gating: opt-in OFF when unset (`None`), and never active unless
        // BOTH DXR 1.2 SER AND ser_actually_reorders().
        assert!(!rt_ser_policy_for(None, false, false));
        assert!(!rt_ser_policy_for(None, true, false));
        assert!(!rt_ser_policy_for(None, true, true));
        assert!(!rt_ser_policy_for(Some(""), true, true));
        assert!(!rt_ser_policy_for(Some("auto"), true, false));
        assert!(rt_ser_policy_for(Some("auto"), true, true));
        assert!(!rt_ser_policy_for(Some("1"), true, false));
        assert!(!rt_ser_policy_for(Some("on"), false, true));
        assert!(rt_ser_policy_for(Some("1"), true, true));
        assert!(rt_ser_policy_for(Some("true"), true, true));
        assert!(!rt_ser_policy_for(Some("0"), true, true));
        assert!(!rt_ser_policy_for(Some("off"), true, true));

        // V4-D1: ALLOW_OPACITY_MICROMAPS (0x400) strictly gated on OMM active AND DXR 1.2 (tier >= 12).
        const ALLOW_OMM: i32 = crate::rt::omm::d3d12::RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS;
        assert_eq!(ALLOW_OMM, 0x400);
        assert_eq!(ser_pipeline_flags(false, 0), 0);
        assert_eq!(ser_pipeline_flags(false, 11), 0);
        assert_eq!(ser_pipeline_flags(true, 10), 0);
        assert_eq!(ser_pipeline_flags(true, 11), 0);
        assert_eq!(ser_pipeline_flags(false, 12), 0);
        assert_eq!(ser_pipeline_flags(true, 12), ALLOW_OMM);
        assert_eq!(ser_pipeline_flags(true, 13), ALLOW_OMM);

        // V4-D4: OnceLock caching does not latch before `set_dxr12_ser` and reads env at most once.
        let cell: OnceLock<bool> = OnceLock::new();
        let mut env_reads = 0u32;
        assert!(!rt_ser_cached_with(&cell, None, true, || {
            env_reads += 1;
            Some("1".to_owned())
        }));
        assert_eq!(env_reads, 0, "must not read env or latch before DXR12_SER is initialized");
        assert!(rt_ser_cached_with(&cell, Some(true), true, || {
            env_reads += 1;
            Some("1".to_owned())
        }));
        assert_eq!(env_reads, 1);
        assert!(rt_ser_cached_with(&cell, Some(false), false, || {
            env_reads += 1;
            Some("0".to_owned())
        }));
        assert_eq!(env_reads, 1, "subsequent calls must reuse OnceLock without re-reading env");

        let off_cell: OnceLock<bool> = OnceLock::new();
        let mut off_reads = 0u32;
        assert!(!rt_ser_cached_with(&off_cell, Some(true), true, || {
            off_reads += 1;
            Some(" OFF ".to_owned())
        }));
        assert!(!rt_ser_cached_with(&off_cell, Some(true), true, || {
            off_reads += 1;
            Some("1".to_owned())
        }));
        assert_eq!(off_reads, 1);

        // V4-D4: indirect DispatchRays descriptor size and fail-closed routing.
        use windows::Win32::Graphics::Direct3D12::D3D12_DISPATCH_RAYS_DESC;
        assert_eq!(DISPATCH_RAYS_DESC_BYTES, 104);
        assert_eq!(std::mem::size_of::<D3D12_DISPATCH_RAYS_DESC>(), 104);
        assert_eq!(std::mem::offset_of!(D3D12_DISPATCH_RAYS_DESC, Width), 88);
        assert_eq!(std::mem::offset_of!(D3D12_DISPATCH_RAYS_DESC, Height), 92);
        assert_eq!(std::mem::offset_of!(D3D12_DISPATCH_RAYS_DESC, Depth), 96);
        assert_eq!(
            plan_indirect_ser(false, 1, false, false, false, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NoSerStateObject)
        );
        assert_eq!(
            plan_indirect_ser(true, 1, false, false, true, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NativeOverride)
        );
        assert_eq!(
            plan_indirect_ser(true, 1, false, true, false, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::SplitInParts)
        );
        assert_eq!(
            plan_indirect_ser(true, 2, false, false, false, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::MultipleRecords)
        );
        assert_eq!(
            plan_indirect_ser(true, 0, false, false, false, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::MultipleRecords)
        );
        assert_eq!(
            plan_indirect_ser(true, 1, true, false, false, true),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::GpuCountBuffer)
        );
        assert_eq!(
            plan_indirect_ser(true, 1, false, false, false, false),
            IndirectSerDecision::FallbackToCompute(IndirectSerSkipReason::NoArgConverter)
        );
        assert_eq!(
            plan_indirect_ser(true, 1, false, false, false, true),
            IndirectSerDecision::DispatchRays
        );

        // RayGen filename key parsing.
        let (h, stage, kind) = key("645f920002a6a43f.raygen.dxil", ".dxil").expect("raygen key");
        assert_eq!(h.to_string(), "645f920002a6a43f");
        assert_eq!(stage, "raygen");
        assert_eq!(kind, ShaderKind::Library);

        // 1-entry SBT DispatchRays mapping from compute groups -> (gx * 32, gy, gz).
        let desc = build_dispatch_rays_desc(0x1000_0040, 120, 68, 1, [32, 1, 1]);
        assert_eq!(desc.RayGenerationShaderRecord.StartAddress, 0x1000_0040);
        assert_eq!(desc.RayGenerationShaderRecord.SizeInBytes, SER_SHADER_IDENTIFIER_BYTES);
        assert_eq!(desc.MissShaderTable.StartAddress, 0);
        assert_eq!(desc.HitGroupTable.StartAddress, 0);
        assert_eq!(desc.CallableShaderTable.StartAddress, 0);
        assert_eq!((desc.Width, desc.Height, desc.Depth), (3840, 68, 1));

        // Synthetic RDAT ResourceTable (part type 3, 3 records: CBV b0 s0, Raw SRV t252 s1, RTAS t248 s1).
        let mut body = Vec::<u8>::new();
        body.extend_from_slice(&3u32.to_le_bytes()); // count
        body.extend_from_slice(&32u32.to_le_bytes()); // stride
        for words in [
            [2u32, 13, 0, 0, 0, 0, 1, 0],     // b0 space0 CBV
            [0u32, 11, 0, 1, 252, 252, 5, 0], // t252 space1 RawBuffer SRV
            [0u32, 16, 1, 1, 248, 248, 9, 0], // t248 space1 RTAccelerationStructure
        ] {
            for w in words {
                body.extend_from_slice(&w.to_le_bytes());
            }
        }
        let mut rdat = Vec::<u8>::new();
        rdat.extend_from_slice(&0x10u32.to_le_bytes()); // version
        rdat.extend_from_slice(&1u32.to_le_bytes()); // part_count
        rdat.extend_from_slice(&12u32.to_le_bytes()); // part_offsets[0]
        rdat.extend_from_slice(&3u32.to_le_bytes()); // ResourceTable
        rdat.extend_from_slice(&(body.len() as u32).to_le_bytes());
        rdat.extend_from_slice(&body);

        let parsed = rdat_bindings(&rdat).expect("parse synthetic RDAT");
        assert_eq!(parsed.len(), 3);
        assert_eq!((parsed[0].kind, parsed[0].space, parsed[0].lower, parsed[0].structure), (2, 0, 0, false));
        assert_eq!((parsed[1].kind, parsed[1].space, parsed[1].lower, parsed[1].structure), (4, 1, 252, false));
        assert_eq!((parsed[2].kind, parsed[2].space, parsed[2].lower, parsed[2].structure), (4, 1, 248, true));
        assert!(rdat_bindings(&[0u8; 4]).is_err());

        // W10B-1: audited replacement skip gates.
        assert!(skip_froxel_16_for(None));
        assert!(skip_froxel_16_for(Some("1")));
        assert!(!skip_froxel_16_for(Some("0")));
        assert!(!skip_froxel_16_for(Some("off")));
        assert!(skip_deferred_textured_for(None, true));
        assert!(!skip_deferred_textured_for(None, false));
        assert!(!skip_deferred_textured_for(Some("0"), true));
        assert!(skip_deferred_textured_for(Some("1"), false));

        // W10B-2: only bind SLOT_RT_COUNTS (u252) when the DXIL actually references it.
        let base = HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            user_data_reg: 0,
            packed_t252: false,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            global_samplers_mask: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            direct_constants: Vec::new(),
        };
        let views = [View { k: 0, slot: 1, dword: 32, positions: true }];
        let without = with_views(&base, &views, false).expect("with_views without rt_counts");
        assert!(!without.root_uavs.contains(&SLOT_RT_COUNTS));
        assert!(without.root_uavs.contains(&crate::rt::SLOT_POOL));
        assert!(without.root_uavs.contains(&crate::rt::SLOT_INSTANCES));
        let with_counts = with_views(&base, &views, true).expect("with_views with rt_counts");
        assert!(with_counts.root_uavs.contains(&SLOT_RT_COUNTS));
        assert!(!binds_rt_counts(&parsed));
        let u252 = [Binding { kind: 7, space: ROOT_CBV_SPACE, lower: 252, upper: 252, structure: false }];
        assert!(binds_rt_counts(&u252));
    }

    fn dummy_file(name: &str) -> File {
        File {
            path: PathBuf::from(name),
            bytes: Vec::new(),
            digest_set: false,
            bindings: Vec::new(),
            user_data_dwords: 0,
            views: Vec::new(),
            heap: false,
            keep_translation_views: false,
            interface: None,
            wide: None,
            at_6_9: None,
            raygen_6_9: None,
            raygen_6_9_wide: None,
            raygen_6_9_indirection: None,
            raygen_6_9_indirection_wide: None,
            at_6_10: None,
            intel: None,
            intel_only: false,
            battlemage: None,
            indirection: None,
            quad: None,
            shadow_history: None,
            noise_shuffle: None,
            tile64: None,
            miss: None,
            is_miss: false,
            miss_only: false,
        }
    }

    #[test]
    fn select_ser_raygen_handles_standalone_indirection_variants() {
        let pick = |f: &File, ind: bool, wide: bool| {
            select_ser_raygen_for(f, ind, wide).map(|r| r.path.to_string_lossy().into_owned())
        };

        // Base compute with no `indirection/` compute overlay and no `indirection/6_9/`:
        // falls back to non-indirection `raygen_6_9` for matching heap width.
        let mut parent = dummy_file("base.compute.dxil");
        parent.raygen_6_9 = Some(Box::new(dummy_file("6_9/base.raygen.dxil")));
        let mut wide = dummy_file("heap-2097152/base.compute.dxil");
        wide.raygen_6_9 = Some(Box::new(dummy_file("heap-2097152/6_9/base.raygen.dxil")));
        parent.wide = Some(Box::new(wide));
        assert_eq!(pick(&parent, false, false).as_deref(), Some("6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, false).as_deref(), Some("6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, false, true).as_deref(), Some("heap-2097152/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, true).as_deref(), Some("heap-2097152/6_9/base.raygen.dxil"));

        // Standalone 1M `indirection/6_9/` with `parent.indirection == None`:
        // selected when ON (1M), bypassed when OFF, and refuses to downgrade on 2M without wide copy.
        parent.raygen_6_9_indirection = Some(Box::new(dummy_file("indirection/6_9/base.raygen.dxil")));
        assert_eq!(pick(&parent, false, false).as_deref(), Some("6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, false).as_deref(), Some("indirection/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, false, true).as_deref(), Some("heap-2097152/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, true), None);

        // Standalone 1M + 2M `indirection/6_9/` with `parent.indirection == None`.
        parent.raygen_6_9_indirection_wide =
            Some(Box::new(dummy_file("indirection/heap-2097152/6_9/base.raygen.dxil")));
        assert_eq!(pick(&parent, true, false).as_deref(), Some("indirection/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, true).as_deref(), Some("indirection/heap-2097152/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, false, true).as_deref(), Some("heap-2097152/6_9/base.raygen.dxil"));

        // Also works when `parent.indirection` IS present (compute also has an indirection variant).
        parent.indirection = Some(Box::new(dummy_file("indirection/base.compute.dxil")));
        assert_eq!(pick(&parent, true, false).as_deref(), Some("indirection/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, true, true).as_deref(), Some("indirection/heap-2097152/6_9/base.raygen.dxil"));
        assert_eq!(pick(&parent, false, false).as_deref(), Some("6_9/base.raygen.dxil"));

        // Wide-only indirection raygen refuses to downgrade on 1M.
        parent.raygen_6_9_indirection = None;
        assert_eq!(pick(&parent, true, false), None);
        assert_eq!(pick(&parent, true, true).as_deref(), Some("indirection/heap-2097152/6_9/base.raygen.dxil"));

        // Missing wide parent without any indirection raygen returns None on 2M (never mixes 1M).
        parent.raygen_6_9_indirection_wide = None;
        parent.wide = None;
        assert_eq!(pick(&parent, false, true), None);
        assert_eq!(pick(&parent, true, true), None);
        assert_eq!(pick(&parent, true, false).as_deref(), Some("6_9/base.raygen.dxil"));

        // End-to-end `read()` test when compiled DXIL fixtures exist in target/shader-replace.
        let sr = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target"))
            .join("shader-replace");
        let hash = "02737aba304c298a";
        let src_cs = sr.join(format!("{hash}.compute.dxil"));
        let src_rg = sr.join(AT_6_9).join(format!("{hash}.raygen.dxil"));
        if src_cs.is_file() && src_rg.is_file() {
            struct TempDir(PathBuf);
            impl Drop for TempDir {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let tmp = TempDir(std::env::temp_dir().join(format!("larp-sr-ind69-{}", std::process::id())));
            let _ = std::fs::remove_dir_all(&tmp.0);
            std::fs::create_dir_all(tmp.0.join(AT_6_9)).unwrap();
            std::fs::create_dir_all(tmp.0.join(INDIRECTION_DIR).join(AT_6_9)).unwrap();
            std::fs::create_dir_all(tmp.0.join(INDIRECTION_DIR).join("heap-2097152").join(AT_6_9)).unwrap();
            std::fs::copy(&src_cs, tmp.0.join(format!("{hash}.compute.dxil"))).unwrap();
            std::fs::copy(&src_rg, tmp.0.join(AT_6_9).join(format!("{hash}.raygen.dxil"))).unwrap();
            std::fs::copy(&src_rg, tmp.0.join(INDIRECTION_DIR).join(AT_6_9).join(format!("{hash}.raygen.dxil")))
                .unwrap();
            std::fs::copy(
                &src_rg,
                tmp.0.join(INDIRECTION_DIR).join("heap-2097152").join(AT_6_9).join(format!("{hash}.raygen.dxil")),
            )
            .unwrap();
            // Note: intentionally NO `indirection/<hash>.compute.dxil`.
            let loaded = read(&tmp.0, false).expect("read temp shader-replace");
            let key = (ReplacementHash::parse(hash).unwrap(), "compute");
            let f = loaded.get(&key).expect("compute parent loaded");
            assert!(f.indirection.is_none());
            assert!(f.raygen_6_9.is_some());
            assert!(f.raygen_6_9_indirection.is_some());
            assert!(f.raygen_6_9_indirection_wide.is_some());
            let sel_ind = select_ser_raygen_for(f, true, false).unwrap();
            assert!(sel_ind.path.ends_with(Path::new(INDIRECTION_DIR).join(AT_6_9).join(format!("{hash}.raygen.dxil"))));
            let sel_ind_w = select_ser_raygen_for(f, true, true).unwrap();
            assert!(sel_ind_w.path.ends_with(
                Path::new(INDIRECTION_DIR).join("heap-2097152").join(AT_6_9).join(format!("{hash}.raygen.dxil"))
            ));
            let sel_off = select_ser_raygen_for(f, false, false).unwrap();
            assert_eq!(sel_off.path, tmp.0.join(AT_6_9).join(format!("{hash}.raygen.dxil")));
        }
    }

    #[test]
    fn ensure_heap_table_srvs_adds_shifts_and_strides_when_bound() {
        let raw_srv = |reg: u8| Binding {
            kind: 4,
            space: ROOT_CBV_SPACE,
            lower: u32::from(reg),
            upper: u32::from(reg),
            structure: false,
        };
        let wants_both = [raw_srv(SLOT_SHIFTS), raw_srv(SLOT_STRIDES)];
        let wants_shifts_only = [raw_srv(SLOT_SHIFTS)];

        // Program with neither view heap nor table SRVs stays untouched.
        let mut none = Vec::new();
        ensure_heap_table_srvs(&wants_both, false, &mut none);
        assert!(none.is_empty());

        // Base DXIL without `t255` does not receive `SLOT_STRIDES`.
        let mut base = vec![SLOT_TABLES];
        ensure_heap_table_srvs(&wants_shifts_only, false, &mut base);
        assert_eq!(base, vec![SLOT_TABLES, SLOT_SHIFTS]);

        // Intel/guarded DXIL binding `t255` receives `SLOT_STRIDES` once without duplicates.
        let mut guarded = vec![SLOT_TABLES, SLOT_SHIFTS];
        ensure_heap_table_srvs(&wants_both, false, &mut guarded);
        assert_eq!(guarded, vec![SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES]);

        // Structure/RTAS binding at the same register is not treated as a raw table SRV.
        let struct_srv = [Binding {
            kind: 4,
            space: ROOT_CBV_SPACE,
            lower: u32::from(SLOT_STRIDES),
            upper: u32::from(SLOT_STRIDES),
            structure: true,
        }];
        let mut heap_only = Vec::new();
        ensure_heap_table_srvs(&struct_srv, true, &mut heap_only);
        assert!(heap_only.is_empty());
    }

    /// W11B-3 (`51-larp-battlemage bf77580`, GPL-3.0-or-later): ensures every raw heap
    /// `.Interlocked*` site in `shaders/replace/` and `shaders/replace/battlemage/` is
    /// routed through `intel_table_atomics.hlsli` under `LARP_COMMITTED_GUARD`, and that
    /// `intel_table_atomics.hlsli` masks `SLOT_STRIDES` with ButterCream's 26-bit
    /// `VIEW_STRIDE_BITS` (`0x03ffffffu`), never upstream's 30-bit mask.
    #[test]
    fn intel_table_atomics_guard_covers_heap_raw_interlocked_sites() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PpBranch {
            GuardThen,
            GuardElse,
            Other,
        }

        fn strip_comments(raw_line: &str, in_block_comment: &mut bool) -> String {
            let mut out = String::with_capacity(raw_line.len());
            let mut rest = raw_line;
            while !rest.is_empty() {
                if *in_block_comment {
                    if let Some(end) = rest.find("*/") {
                        rest = &rest[end + 2..];
                        *in_block_comment = false;
                    } else {
                        break;
                    }
                } else {
                    let block = rest.find("/*");
                    let line = rest.find("//");
                    match (block, line) {
                        (Some(b), Some(l)) if b < l => {
                            out.push_str(&rest[..b]);
                            rest = &rest[b + 2..];
                            *in_block_comment = true;
                        }
                        (_, Some(l)) => {
                            out.push_str(&rest[..l]);
                            break;
                        }
                        (Some(b), None) => {
                            out.push_str(&rest[..b]);
                            rest = &rest[b + 2..];
                            *in_block_comment = true;
                        }
                        (None, None) => {
                            out.push_str(rest);
                            break;
                        }
                    }
                }
            }
            out
        }

        let replace_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("shaders")
            .join("replace");
        assert!(replace_dir.is_dir(), "missing {}", replace_dir.display());

        // Verify `intel_table_atomics.hlsli` code uses `0x03ffffffu` (VIEW_STRIDE_BITS), not 30-bit.
        assert_eq!(larp_shader::emit::VIEW_STRIDE_BITS, 0x03ff_ffffu32);
        let helper_src =
            std::fs::read_to_string(replace_dir.join("intel_table_atomics.hlsli")).expect("read intel_table_atomics.hlsli");
        let mut helper_in_block = false;
        let helper_code: String = helper_src
            .lines()
            .map(|l| strip_comments(l, &mut helper_in_block))
            .collect::<Vec<_>>()
            .join("\n");
        let helper_lower = helper_code.to_ascii_lowercase();
        assert!(
            helper_lower.contains("0x03ffffffu"),
            "intel_table_atomics.hlsli must mask VIEW_STRIDE_BITS with 0x03ffffffu"
        );
        assert!(
            !helper_lower.contains("0x3fffffff"),
            "intel_table_atomics.hlsli must not mask VIEW_STRIDE_BITS with 0x3fffffff"
        );

        // Upstream-exempt water-tile raw counters (`51-larp-battlemage bf77580`) plus 4
        // ButterCream-specific single-dword/structured raw UAV counters (not >=64-bin typed R32_UINT).
        let exempt = [
            "1aa247ed3653b616.compute.hlsl",
            "d3c330847c597f3c.compute.hlsl",
            "ecbdc68c0c21db6f.compute.hlsl",
            "2620618869072a85.compute.hlsl",
            "2809db6c31de483d.compute.hlsl",
            "71883e40620a567a.compute.hlsl",
        ];

        let mut offenders = Vec::new();
        for (prefix, dir) in [("", replace_dir.clone()), ("battlemage/", replace_dir.join("battlemage"))] {
            if !dir.is_dir() {
                continue;
            }
            for entry in std::fs::read_dir(&dir).expect("read shader dir") {
                let path = entry.expect("dir entry").path();
                if path.extension().and_then(|e| e.to_str()) != Some("hlsl") {
                    continue;
                }
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if exempt.contains(&name) {
                    continue;
                }

                let src = std::fs::read_to_string(&path).expect("read hlsl");
                let mut stack: Vec<PpBranch> = Vec::new();
                let mut in_block_comment = false;
                let mut in_intel_helper = false;
                let mut helper_brace_depth: i32 = 0;

                for (idx, raw_line) in src.lines().enumerate() {
                    let stripped = strip_comments(raw_line, &mut in_block_comment);
                    let code = stripped.trim();
                    if let Some(dir_line) = code.strip_prefix('#') {
                        let dir_line = dir_line.trim_start();
                        if let Some(rest) = dir_line.strip_prefix("ifdef") {
                            let ident = rest.split_whitespace().next().unwrap_or("");
                            stack.push(if ident == "LARP_COMMITTED_GUARD" {
                                PpBranch::GuardThen
                            } else {
                                PpBranch::Other
                            });
                        } else if let Some(rest) = dir_line.strip_prefix("ifndef") {
                            let ident = rest.split_whitespace().next().unwrap_or("");
                            stack.push(if ident == "LARP_COMMITTED_GUARD" {
                                PpBranch::GuardElse
                            } else {
                                PpBranch::Other
                            });
                        } else if dir_line.starts_with("if") {
                            stack.push(PpBranch::Other);
                        } else if dir_line.starts_with("else") {
                            if let Some(top) = stack.last_mut() {
                                *top = match *top {
                                    PpBranch::GuardThen => PpBranch::GuardElse,
                                    PpBranch::GuardElse => PpBranch::GuardThen,
                                    PpBranch::Other => PpBranch::Other,
                                };
                            }
                        } else if dir_line.starts_with("endif") {
                            stack.pop();
                            if !stack.contains(&PpBranch::GuardThen) {
                                in_intel_helper = false;
                                helper_brace_depth = 0;
                            }
                        }
                        continue;
                    }

                    if stack.contains(&PpBranch::GuardThen) && code.starts_with("void intel_table_atomic_") {
                        in_intel_helper = true;
                        helper_brace_depth = 0;
                    }
                    if in_intel_helper {
                        helper_brace_depth += code.matches('{').count() as i32;
                        helper_brace_depth -= code.matches('}').count() as i32;
                        if helper_brace_depth <= 0 && code.contains('}') {
                            in_intel_helper = false;
                        }
                        continue;
                    }

                    if stack.contains(&PpBranch::GuardElse) {
                        continue;
                    }
                    if code.contains(".Interlocked") && !code.contains("rt_counts.Interlocked") {
                        offenders.push(format!("{prefix}{name}:{}: {code}", idx + 1));
                    }
                }
            }
        }

        assert!(
            offenders.is_empty(),
            "Unguarded raw heap .Interlocked* calls found outside #else of LARP_COMMITTED_GUARD:\n{}",
            offenders.join("\n")
        );
    }

    #[test]
    fn committed_guard_for_hash_enables_amd_rtgi_gathers_only() {
        let g0 = ReplacementHash::parse("3592426e3e9142d8").unwrap();
        let g1 = ReplacementHash::parse("a74a0746279f960d").unwrap();
        let retired = ReplacementHash::parse("b58eb3ca6ee46427").unwrap();
        let other = ReplacementHash::parse("0123456789abcdef").unwrap();

        assert_eq!(AMD_COMMITTED_GUARD_HASHES.len(), 24);
        assert!(!AMD_COMMITTED_GUARD_HASHES.contains(&retired.0));
        assert!(!AMD_COMMITTED_GUARD_HASHES.contains(&SPRITE_WAVE64_HASH.0));
        assert!(!committed_guard_for_hash(SPRITE_WAVE64_HASH, None, false, true));
        assert!(!committed_guard_for_hash(SPRITE_WAVE64_HASH, None, false, false));
        // Default: Intel Windows gets all; AMD gets all 24 guarded intel/ builds (b58eb3ca retired, 2561af95 RayQuery-free); NVIDIA gets none.
        for &raw in AMD_COMMITTED_GUARD_HASHES {
            let h = ReplacementHash(raw);
            assert!(committed_guard_for_hash(h, None, true, false), "{raw:016x}");
            assert!(committed_guard_for_hash(h, None, false, true), "{raw:016x}");
            assert!(!committed_guard_for_hash(h, None, false, false), "{raw:016x}");
        }
        assert!(committed_guard_for_hash(other, None, true, false));
        assert!(!committed_guard_for_hash(other, None, false, false));
        assert!(!committed_guard_for_hash(other, None, false, true));

        // Explicit LARP_COMMITTED_GUARD=0/1 overrides every vendor and hash.
        assert!(!committed_guard_for_hash(g0, Some("0"), false, true));
        assert!(!committed_guard_for_hash(g1, Some("off"), true, false));
        assert!(committed_guard_for_hash(other, Some("1"), false, true));
        assert!(committed_guard_for_hash(other, Some("true"), false, false));
    }

    #[test]
    fn deferred_quad_fallback_and_legacy_tile_guard() {
        for device in [0x73df, 0x7550, 0x7590] {
            assert!(quad_fallback_adapter(true, device));
            assert!(!quad_fallback_adapter(false, device));
        }
        assert!(!quad_fallback_adapter(true, 0x73bf));
        assert!(needs_quad_translation("43e24028d4a1faef", "pixel", || true));
        assert!(!needs_quad_translation("43e24028d4a1faef", "pixel", || false));
        assert!(!needs_quad_translation("43e24028d4a1faef", "compute", || true));
        for &(size, digest) in LEGACY_TILE_DXIL {
            assert!(blake3::Hash::from_hex(digest).is_ok());
            assert!(!legacy_tile_dxil(&vec![0; size]));
        }
    }

    #[test]
    fn amd_excluded_for_handles_default_overrides_and_delimiters() {
        const SORT: &str = "a1bf269d5b19f025";
        const OTHER: &str = "191ecaed66eea3b1";

        assert_eq!(AMD_EXCLUDED.len(), 7);
        // Default unset: excludes CS_SortRayTiles + 6 ray-walk hashes on AMD compute only.
        for &hash in AMD_EXCLUDED {
            assert!(amd_excluded_for(hash, "compute", true, None), "{hash}");
            assert!(
                amd_excluded_for(&hash.to_ascii_uppercase(), "compute", true, None),
                "{hash} upper"
            );
            assert!(!amd_excluded_for(hash, "compute", false, None), "{hash} non-AMD");
            assert!(!amd_excluded_for(hash, "pixel", true, None), "{hash} pixel");
        }
        assert!(!amd_excluded_for(OTHER, "compute", true, None));

        // Set but empty or delimiter-only: keeps every replacement.
        for &hash in AMD_EXCLUDED {
            assert!(!amd_excluded_for(hash, "compute", true, Some("")), "{hash}");
        }
        assert!(!amd_excluded_for(SORT, "compute", true, Some(" , ;\t ")));
        assert!(!amd_excluded_for("", "compute", true, Some(" , ")));

        // Custom list overrides default, ignores empty tokens, and is ASCII case-insensitive.
        let list = Some(" 191ECAED66EEA3B1,, ; 3592426e3e9142d8\t");
        assert!(amd_excluded_for(OTHER, "compute", true, list));
        assert!(amd_excluded_for("3592426e3e9142d8", "compute", true, list));
        assert!(!amd_excluded_for(SORT, "compute", true, list));
        assert!(!amd_excluded_for("f607780aa8e502d0", "compute", true, list));
        assert!(!amd_excluded_for(OTHER, "compute", false, list));
        assert!(!amd_excluded_for(OTHER, "pixel", true, list));
        // GH #47: allow pure-compute clean-miss variants when RT is off on AMD, never RT variants.
        assert!(super::amd_excluded_unless_rt_off_miss_for(true, false, true));
        assert!(super::amd_excluded_unless_rt_off_miss_for(true, true, false));
        assert!(!super::amd_excluded_unless_rt_off_miss_for(true, true, true));
        assert!(!super::amd_excluded_unless_rt_off_miss_for(false, false, false));
    }

    #[test]
    fn comparison_filter_replaces_reduction_bits() {
        assert_eq!(comparison_filter(0x15), 0x95);
        assert_eq!(comparison_filter(0x95), 0x95);
        assert_eq!(comparison_filter(0x115), 0x95);
        assert_eq!(comparison_filter(0x195), 0x95);
        assert_eq!(comparison_filter(0x155), 0xd5);
    }

    #[test]
    fn nvidia_b0_mesh_ps_skip_list_and_override() {
        assert!(NVIDIA_B0_MESH_PS.is_empty());
        // Fullscreen PBR, post-process, VS light-cluster, 2D tile/grid overlay, and all 19
        // pixel replacements now ported to `b1, space0` stay enabled.
        for keep in [
            "b0e293b1b8fa5a77",
            "2d0cace65bc05bb2",
            "456f02b52910aabc",
            "48e74d16cbfa45e3",
            "1cd9bc634417a981",
            "21e71a8255a23fba",
            "78a7a69c077ecfdc",
            "6318f669e4f17d65",
            "7c649c422f6208e4",
            "c3f65a5eb6b8cbb3",
            "1d4d2029c33ad76f",
            "64ea0f3428db6a24",
            "6539386abadf88c7",
            "43fc2af1f70920f1",
            "43e24028d4a1faef",
            "59b1ba494f18c894",
            "3084ebdc38f9b9ec",
            "41a3abc010f0e04d",
            "47ec43235084505f",
            "d9fcb8a4425fc59b",
        ] {
            assert!(!skip_nvidia_b0_mesh_ps_for(keep, "pixel", None, true), "{keep} must stay enabled");
        }
    }

    #[test]
    fn user_data_bounds_and_dxil_metadata_cbuffer_size() {
        assert!(user_data_fits(0, 0));
        assert!(user_data_fits(12, 12)); // 6318f669e4f17d65 (uint4 ud[3]) fits 12-dword root constants
        assert!(user_data_fits(12, 16));
        assert!(user_data_fits(16, 16));
        assert!(!user_data_fits(20, 16)); // b0e293b1 (uint4 ud[5]) rejected on 16-dword host
        assert!(user_data_fits(20, 20));
        assert_eq!(dxil_user_data_dwords(b"nope"), None);
        assert_eq!(dxil_user_data_dwords(&[0x42, 0x43, 0xC0, 0xDE]), None);

        // Minimal valid LLVM 3.7 bitcode encoding `!dx.resources = !{!5}` with a single `b0, space0`
        // CBV of 80 bytes (20 dwords), using unabbreviated records only.
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u8,
            used: u8,
        }
        impl BitWriter {
            fn write(&mut self, val: u64, width: usize) {
                for i in 0..width {
                    if ((val >> i) & 1) != 0 {
                        self.cur |= 1 << self.used;
                    }
                    self.used += 1;
                    if self.used == 8 {
                        self.bytes.push(self.cur);
                        self.cur = 0;
                        self.used = 0;
                    }
                }
            }
            fn vbr(&mut self, mut val: u64, width: usize) {
                let low = width - 1;
                let mask = (1u64 << low) - 1;
                loop {
                    let mut chunk = val & mask;
                    val >>= low;
                    if val != 0 {
                        chunk |= 1 << low;
                    }
                    self.write(chunk, width);
                    if val == 0 {
                        break;
                    }
                }
            }
            fn align32(&mut self) {
                while self.used != 0 || self.bytes.len() % 4 != 0 {
                    self.write(0, 1);
                }
            }
            fn enter(&mut self, id: u64, outer_w: usize, inner_w: usize) -> usize {
                self.write(1, outer_w);
                self.vbr(id, 8);
                self.vbr(inner_w as u64, 4);
                self.align32();
                let patch = self.bytes.len();
                self.bytes.extend_from_slice(&0u32.to_le_bytes());
                patch
            }
            fn exit(&mut self, patch: usize, inner_w: usize) {
                self.write(0, inner_w);
                self.align32();
                let words = ((self.bytes.len() - (patch + 4)) / 4) as u32;
                self.bytes[patch..patch + 4].copy_from_slice(&words.to_le_bytes());
            }
            fn rec(&mut self, abbrev_w: usize, code: u64, ops: &[u64]) {
                self.write(3, abbrev_w);
                self.vbr(code, 6);
                self.vbr(ops.len() as u64, 6);
                for &o in ops {
                    self.vbr(o, 6);
                }
            }
        }
        let mut w = BitWriter { bytes: vec![0x42, 0x43, 0xC0, 0xDE], cur: 0, used: 0 };
        let mp = w.enter(8, 2, 3);
        w.rec(3, 8, &[0]); // MODULE_CODE_FUNCTION -> value id 0
        let cp = w.enter(11, 3, 3);
        w.rec(3, 1, &[0]); // SETTYPE
        w.rec(3, 2, &[]); // val 1 = 0
        w.rec(3, 4, &[1 << 1]); // val 2 = 1
        w.rec(3, 4, &[80 << 1]); // val 3 = 80 bytes
        w.exit(cp, 3);
        let mdp = w.enter(15, 3, 3);
        w.rec(3, 2, &[0, 1]); // !0 = i32 0
        w.rec(3, 2, &[0, 2]); // !1 = i32 1
        w.rec(3, 2, &[0, 3]); // !2 = i32 80
        // !3 = CBV [id=0, ptr=null, name=null, space=0, lower=0, range=1, size=80, ext=null]
        w.rec(3, 3, &[1, 0, 0, 1, 1, 2, 3, 0]);
        w.rec(3, 3, &[4]); // !4 = !{!3}
        w.rec(3, 3, &[0, 0, 5, 0]); // !5 = !{null, null, !4, null}
        let name_ops: Vec<u64> = b"dx.resources".iter().map(|&b| u64::from(b)).collect();
        w.rec(3, 4, &name_ops);
        w.rec(3, 10, &[5]);
        w.exit(mdp, 3);
        w.exit(mp, 3);
        assert_eq!(dxil_user_data_dwords(&w.bytes), Some(20));

        // Verify real compiled stripped DXILs when available in target/shader-replace.
        let sr = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("shader-replace");
        let sr = if sr.is_dir() {
            sr
        } else {
            std::env::var_os("CARGO_TARGET_DIR")
                .map(PathBuf::from)
                .unwrap_or_default()
                .join("shader-replace")
        };
        if sr.is_dir() {
            for (name, expected) in [
                ("b0e293b1b8fa5a77.pixel.dxil", 16),
                ("d9fcb8a4425fc59b.pixel.dxil", 16),
                ("6318f669e4f17d65.pixel.dxil", 12),
                ("43e24028d4a1faef.pixel.dxil", 16),
                ("48e74d16cbfa45e3.pixel.dxil", 12),
                ("1d4d2029c33ad76f.pixel.dxil", 12),
                ("47ec43235084505f.pixel.dxil", 16),
                ("59b1ba494f18c894.pixel.dxil", 12),
            ] {
                let p = sr.join(name);
                if p.is_file() {
                    let bytes = std::fs::read(&p).unwrap();
                    let c = Container::parse(&bytes).unwrap();
                    let prog = DxilProgram::parse(c.part(FourCC::DXIL).unwrap().data).unwrap();
                    assert_eq!(dxil_user_data_dwords(prog.bitcode), Some(expected), "{name}");
                }
            }
            // Every top-level compiled DXIL that binds `b0/b1, space0` must decode a positive size.
            for entry in std::fs::read_dir(&sr).unwrap().flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) != Some("dxil") {
                    continue;
                }
                let bytes = std::fs::read(&p).unwrap();
                let c = Container::parse(&bytes).unwrap();
                let bs = bindings(&c).unwrap();
                let binds_ud = bs
                    .iter()
                    .any(|b| b.kind == 2 && b.space == USER_DATA_SPACE && matches!(b.lower, 0 | 1));
                let prog = DxilProgram::parse(c.part(FourCC::DXIL).unwrap().data).unwrap();
                let dw = dxil_user_data_dwords(prog.bitcode);
                if binds_ud {
                    assert!(dw.is_some_and(|n| n > 0), "{} binds b0/b1 space0 but decoded {dw:?}", p.display());
                } else {
                    assert_eq!(dw, None, "{} does not bind b0/b1 space0 but decoded {dw:?}", p.display());
                }
            }
        }
    }

    #[test]
    fn read_ignores_shipped_metadata_without_hiding_misnamed_shaders() {
        assert!(is_ignored_metadata_file("shipped-shaders.txt"));
        assert!(is_ignored_metadata_file("SHIPPED-SHADERS.TXT"));
        assert!(is_ignored_metadata_file("README.md"));
        assert!(!is_ignored_metadata_file("bad.dxil"));
        assert!(!is_ignored_metadata_file("bad.views"));
        assert!(!is_ignored_metadata_file("bad.interface"));
        assert!(!is_ignored_metadata_file("random.txt"));

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let tmp = TempDir(std::env::temp_dir().join(format!("larp-sr-meta-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&tmp.0);
        std::fs::create_dir_all(&tmp.0).unwrap();
        std::fs::write(tmp.0.join("shipped-shaders.txt"), "02737aba304c298a.compute.dxil\n").unwrap();
        std::fs::write(tmp.0.join("README.md"), "shader replacement metadata\n").unwrap();

        let _guard = REFUSED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = REFUSED.load(Relaxed);
        let loaded = read(&tmp.0, true).expect("read metadata-only folder");
        assert!(loaded.is_empty());
        assert_eq!(REFUSED.load(Relaxed), before, "metadata files must not increment refused");

        std::fs::write(tmp.0.join("not-a-hash.dxil"), b"bad").unwrap();
        let loaded = read(&tmp.0, true).expect("read folder with misnamed dxil");
        assert!(loaded.is_empty());
        assert_eq!(REFUSED.load(Relaxed), before + 1, "misnamed .dxil must still be refused");
    }

    #[test]
    fn amd_underwater_compute_interfaces_parse_cleanly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let mut dirs = vec![root.join("shaders").join("replace"), root.join("target").join("shader-replace")];
        if let Some(target_dir) = std::env::var_os("CARGO_TARGET_DIR") {
            dirs.push(PathBuf::from(target_dir).join("shader-replace"));
        }
        let mut checked = 0usize;
        for dir in dirs {
            if !dir.is_dir() {
                continue;
            }
            for name in [
                "6871d6e4b3ac9a10.compute.interface",
                "926c46bab3b86bd6.compute.interface",
                "a10179ab7eda0dc3.compute.interface",
            ] {
                let p = dir.join(name);
                if p.is_file() {
                    let iface = read_interface(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                    assert_eq!(iface.samplers.len(), 6, "{}", p.display());
                    assert!(iface.samplers[4].1, "{} s4 must be compare sampler", p.display());
                    assert!(iface.group_base.is_none(), "{}", p.display());
                    assert!(!iface.strides, "{}", p.display());
                    checked += 1;
                }
            }
        }
        assert!(checked >= 3, "expected source AMD underwater .compute.interface sidecars");
    }

    #[test]
    fn bvh_lift_pilot_off_by_default_and_releases_verified_cohort() {
        assert!(!bvh_lift_pilot_enabled_for(None));
        assert!(!bvh_lift_pilot_enabled_for(Some("")));
        assert!(!bvh_lift_pilot_enabled_for(Some("0")));
        assert!(!bvh_lift_pilot_enabled_for(Some("off")));
        assert!(!bvh_lift_pilot_enabled_for(Some("false")));
        assert!(!bvh_lift_pilot_enabled_for(Some("no")));
        assert!(bvh_lift_pilot_enabled_for(Some("1")));
        assert!(bvh_lift_pilot_enabled_for(Some("ON")));
        assert!(bvh_lift_pilot_enabled_for(Some("true")));
        assert!(bvh_lift_pilot_enabled_for(Some("yes")));

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        for &h in BVH_LIFT_PILOT_HASHES {
            assert!(!skip_bvh_lift_pilot_for(h, "compute", false), "{h} must stay replaced when OFF");
            assert!(skip_bvh_lift_pilot_for(h, "compute", true), "{h} must defer when ON");
            assert!(
                skip_bvh_lift_pilot_for(&h.to_ascii_uppercase(), "compute", true),
                "{h} uppercase"
            );
            assert!(!skip_bvh_lift_pilot_for(h, "pixel", true), "{h} pixel must stay untouched");

            let views_path = root.join("shaders").join("replace").join(format!("{h}.compute.views"));
            if views_path.is_file() {
                let txt = std::fs::read_to_string(&views_path)
                    .unwrap_or_else(|e| panic!("reading {}: {e}", views_path.display()));
                for line in txt.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
                    assert!(
                        !line.contains("positions") && !line.contains("heap"),
                        "pilot hash {h} .views must not require positions/heap: {line}"
                    );
                }
            }
        }
        // Positions-reading and non-RT hashes must never be deferred by the pilot cohort.
        assert!(!skip_bvh_lift_pilot_for("08e50a381bf0a55d", "compute", true));
        assert!(!skip_bvh_lift_pilot_for("a1bf269d5b19f025", "compute", true));
    }

    #[test]
    fn packaged_road_needs_known_heap_layout_and_whole_bias() {
        assert!(road_supported(999_999, 606_783, true));
        assert!(road_supported(2_097_151, 1_703_935, true));
        for (null, heap_view, whole) in [
            (999_999, 606_783, false),
            (2_097_151, 1_703_935, false),
            (999_999, 606_782, true),
            (2_097_151, 606_783, true),
            // Half published, and not told at all.
            (999_999, 1, true),
            (0, 1, true),
        ] {
            assert!(!road_supported(null, heap_view, whole), "{null}/{heap_view}/{whole}");
        }
        let road = ReplacementHash(0xd4f7_cbbb_f181_e452);
        assert!(is_packaged_road(road, "pixel"));
        assert!(!is_packaged_road(road, "compute"));
        assert!(!is_packaged_road(ReplacementHash(0x1234), "pixel"));
    }

    /// Ported from `01-vodka 31f7b409`: agrees across env parsing and process-global
    /// `upscaler_bias_is_whole()` using ButterCream's `LARP_SAMPLER_SECONDARY_BIAS`
    /// and `LARP_MIP_BIAS` levers.
    #[test]
    fn preparation_and_the_game_agree_on_the_upscaler_bias() {
        for secondary in [false, true] {
            for (mip_bias, expected) in [
                (None, secondary),
                (Some(""), secondary),
                (Some("auto"), secondary),
                (Some("auto-soft"), secondary),
                (Some("0"), secondary),
                (Some("-0.5"), false),
                (Some("0.5"), false),
            ] {
                assert_eq!(
                    upscaler_bias_is_whole_for(secondary, mip_bias),
                    expected,
                    "secondary={secondary} mip_bias={mip_bias:?}"
                );
            }
        }
        const CHILD: &str = "LARP_TEST_WHOLE_BIAS";
        let cases: [(Option<&str>, Option<&str>, bool); 6] = [
            (None, None, false),
            (Some("0"), None, false),
            (Some("1"), None, true),
            (Some("1"), Some("auto"), true),
            (Some("1"), Some("-0.5"), false),
            (Some("1"), Some("0"), true),
        ];
        let Ok(case) = std::env::var(CHILD) else {
            for (n, &(sec, mip, _)) in cases.iter().enumerate() {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CHILD, n.to_string());
                match sec {
                    Some(v) => child.env("LARP_SAMPLER_SECONDARY_BIAS", v),
                    None => child.env_remove("LARP_SAMPLER_SECONDARY_BIAS"),
                };
                match mip {
                    Some(v) => child.env(crate::mip_bias::SWITCH, v),
                    None => child.env_remove(crate::mip_bias::SWITCH),
                };
                let output = child.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed;"),
                    "case {n}: {stdout}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };
        let n = case.parse::<usize>().unwrap();
        assert_eq!(upscaler_bias_is_whole(), cases[n].2);
    }

    #[test]
    fn raw_material_skip_follows_rrraw_requested() {
        const CHILD: &str = "LARP_TEST_RAW_MATERIAL_SKIP";
        let Ok(case) = std::env::var(CHILD) else {
            for case in ["0", "1"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CHILD, case)
                    .env("LARP_RR_RAW", case)
                    .env("LARP_RR", "1")
                    .env_remove("LARP_UPSCALER")
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed;"),
                    "case {case}: {stdout}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };
        let expect_skip = case == "1";
        assert_eq!(crate::rrraw::requested(), expect_skip);
        assert_eq!(skip_raw_material(RAW_MATERIAL.0, RAW_MATERIAL.1), expect_skip);
        assert_eq!(skip_raw_material_str("f0c91b4d2578f5bf", "compute"), expect_skip);
        assert!(!skip_raw_material_str("f0c91b4d2578f5bf", "pixel"));
        assert!(!skip_raw_material_str("0000000000000042", "compute"));
    }

    #[test]
    fn declared_accepts_global_static_samplers_only_when_masked() {
        let mut host = HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            user_data_reg: 0,
            packed_t252: false,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            global_samplers_mask: 1u32 << 3,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            direct_constants: Vec::new(),
        };
        let b_s3 = Binding {
            kind: 1,
            space: larp_shader::emit::GLOBAL_SAMPLER_SPACE,
            lower: 3,
            upper: 3,
            structure: false,
        };
        let b_s4 = Binding { lower: 4, upper: 4, ..b_s3 };
        let b_s3_sp0 = Binding { space: SAMPLER_SPACE, ..b_s3 };
        assert!(declared(&host, &b_s3, 3));
        assert!(!declared(&host, &b_s4, 4));
        assert!(!declared(&host, &b_s3_sp0, 3));
        host.global_samplers_mask = 0;
        assert!(!declared(&host, &b_s3, 3));
    }

    #[test]
    fn standalone_battlemage_raygen_and_miss_decouple_from_base_compute() {
        let h_bmg = ReplacementHash::parse("3592426e3e9142d8").unwrap();
        let h_rg = ReplacementHash::parse("645f920002a6a43f").unwrap();
        let h_all = ReplacementHash::parse("32ed072b9f845048").unwrap();

        // 1. Pure selection matrix: standalone battlemage only (Some on Battlemage, None on RTX/RDNA/RT-off).
        let mut bmg_only = dummy_file("battlemage/3592426e3e9142d8.compute.dxil");
        bmg_only.miss_only = true;
        let mut bmg_child = dummy_file("battlemage/3592426e3e9142d8.compute.dxil");
        bmg_child.views = vec![View { k: 0, slot: 1, dword: 32, positions: false }];
        let mut bmg_wide = dummy_file("battlemage/heap-2097152/3592426e3e9142d8.compute.dxil");
        bmg_wide.views.clone_from(&bmg_child.views);
        let mut bmg_ind = dummy_file("battlemage/indirection/3592426e3e9142d8.compute.dxil");
        bmg_ind.views.clone_from(&bmg_child.views);
        bmg_child.wide = Some(Box::new(bmg_wide));
        bmg_child.indirection = Some(Box::new(bmg_ind));
        bmg_only.battlemage = Some(Box::new(bmg_child));
        assert!(select_variant_for_env(h_bmg, &bmg_only, true, false, false, false, false).is_none());
        assert!(select_variant_for_env(h_bmg, &bmg_only, true, false, false, false, true).is_none());
        assert!(select_variant_for_env(h_bmg, &bmg_only, false, false, false, true, false).is_none());
        let sel = select_variant_for_env(h_bmg, &bmg_only, true, false, false, true, false).unwrap();
        assert_eq!(sel.path, Path::new("battlemage/3592426e3e9142d8.compute.dxil"));
        assert_eq!(sel.views.len(), 1);
        let sel_w = select_variant_for_env(h_bmg, &bmg_only, true, false, false, true, true).unwrap();
        assert_eq!(sel_w.path, Path::new("battlemage/heap-2097152/3592426e3e9142d8.compute.dxil"));
        let sel_i = select_variant_for_env(h_bmg, &bmg_only, true, false, true, true, false).unwrap();
        assert_eq!(sel_i.path, Path::new("battlemage/indirection/3592426e3e9142d8.compute.dxil"));

        // 2. Pure selection matrix: standalone 6_9/*.raygen.dxil only (None for compute PSO, Some for SER lookup).
        let mut rg_only = dummy_file("6_9/645f920002a6a43f.raygen.dxil");
        rg_only.miss_only = true;
        let mut rg_1m = dummy_file("6_9/645f920002a6a43f.raygen.dxil");
        rg_1m.views = vec![View { k: 0, slot: 1, dword: 8, positions: false }];
        let mut rg_2m = dummy_file("heap-2097152/6_9/645f920002a6a43f.raygen.dxil");
        rg_2m.views.clone_from(&rg_1m.views);
        rg_only.raygen_6_9 = Some(Box::new(rg_1m));
        rg_only.raygen_6_9_wide = Some(Box::new(rg_2m));
        assert!(select_variant_for_env(h_rg, &rg_only, true, false, false, false, false).is_none());
        assert!(select_variant_for_env(h_rg, &rg_only, true, false, false, true, false).is_none());
        assert!(select_variant_for_env(h_rg, &rg_only, false, false, false, false, false).is_none());
        assert_eq!(
            select_ser_raygen_for(&rg_only, false, false).unwrap().path,
            Path::new("6_9/645f920002a6a43f.raygen.dxil")
        );
        assert_eq!(
            select_ser_raygen_for(&rg_only, false, true).unwrap().path,
            Path::new("heap-2097152/6_9/645f920002a6a43f.raygen.dxil")
        );

        // 3. End-to-end `read()` test with real compiled DXILs (NO top-level `<hash>.compute.dxil`).
        let sr = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("shader-replace");
        let bmg_src = sr.join(BATTLEMAGE_DIR).join("32ed072b9f845048.compute.dxil");
        let bmg_wide_src = sr.join(BATTLEMAGE_DIR).join("heap-2097152").join("32ed072b9f845048.compute.dxil");
        let rg_src = sr.join(AT_6_9).join("32ed072b9f845048.raygen.dxil");
        let rg_wide_src = sr.join("heap-2097152").join(AT_6_9).join("32ed072b9f845048.raygen.dxil");
        let miss_src = sr.join("32ed072b9f845048.compute.miss.dxil");
        if sr.is_dir() && bmg_src.is_file() && miss_src.is_file() {
            struct TempDir(PathBuf);
            impl Drop for TempDir {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let tmp = TempDir(std::env::temp_dir().join(format!("larp-sr-standalone-rt-{}", std::process::id())));
            let _ = std::fs::remove_dir_all(&tmp.0);
            std::fs::create_dir_all(tmp.0.join(BATTLEMAGE_DIR).join("heap-2097152")).unwrap();
            std::fs::create_dir_all(tmp.0.join(AT_6_9)).unwrap();
            std::fs::create_dir_all(tmp.0.join("heap-2097152").join(AT_6_9)).unwrap();

            // Coexisting standalone battlemage + (optional 6_9) + miss_only with NO top-level
            // 32ed072b.compute.dxil, plus sidecar `.views` directly inside `battlemage/` and `6_9/`.
            std::fs::copy(&miss_src, tmp.0.join("32ed072b9f845048.compute.miss.dxil")).unwrap();
            std::fs::copy(&bmg_src, tmp.0.join(BATTLEMAGE_DIR).join("32ed072b9f845048.compute.dxil")).unwrap();
            if bmg_wide_src.is_file() {
                std::fs::copy(
                    &bmg_wide_src,
                    tmp.0.join(BATTLEMAGE_DIR).join("heap-2097152").join("32ed072b9f845048.compute.dxil"),
                )
                .unwrap();
            }
            std::fs::write(
                tmp.0.join(BATTLEMAGE_DIR).join("32ed072b9f845048.compute.views"),
                "0 1 8\n",
            )
            .unwrap();
            let has_rg = rg_src.is_file();
            if has_rg {
                std::fs::copy(&rg_src, tmp.0.join(AT_6_9).join("32ed072b9f845048.raygen.dxil")).unwrap();
                if rg_wide_src.is_file() {
                    std::fs::copy(
                        &rg_wide_src,
                        tmp.0.join("heap-2097152").join(AT_6_9).join("32ed072b9f845048.raygen.dxil"),
                    )
                    .unwrap();
                }
                std::fs::write(tmp.0.join(AT_6_9).join("32ed072b9f845048.raygen.views"), "0 1 8\n").unwrap();
            }

            // Standalone battlemage-only with fallback top-level `.views` (no sidecar inside battlemage/).
            std::fs::copy(&bmg_src, tmp.0.join(BATTLEMAGE_DIR).join("3592426e3e9142d8.compute.dxil")).unwrap();
            std::fs::write(tmp.0.join("3592426e3e9142d8.compute.views"), "0 1 32\n").unwrap();

            // Standalone 6_9-only with sidecar `.views` inside `6_9/`.
            if has_rg {
                std::fs::copy(&rg_src, tmp.0.join(AT_6_9).join("645f920002a6a43f.raygen.dxil")).unwrap();
                std::fs::write(tmp.0.join(AT_6_9).join("645f920002a6a43f.raygen.views"), "0 1 8\n").unwrap();
            }

            // Orphan top-level `.views` with NO base, NO battlemage, NO 6_9 must still be refused.
            std::fs::write(tmp.0.join("000000000000beef.compute.views"), "0 1 8\n").unwrap();

            let _guard = REFUSED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let before = REFUSED.load(Relaxed);
            let loaded = read(&tmp.0, false).expect("read standalone RT variants");
            assert_eq!(REFUSED.load(Relaxed), before + 1, "only the orphan .views must be refused");

            // Check 32ed072b (battlemage + 6_9 + miss_only all coexisting).
            let f_all = loaded.get(&(h_all, "compute")).expect("32ed072b parent");
            assert!(f_all.miss_only);
            assert!(select_variant_for_env(h_all, f_all, true, false, false, false, false).is_none());
            let bmg = select_variant_for_env(h_all, f_all, true, false, false, true, false).unwrap();
            assert_eq!(bmg.views, vec![View { k: 0, slot: 1, dword: 8, positions: false }]);
            let miss = select_variant_for_env(h_all, f_all, false, false, false, false, false).unwrap();
            assert!(miss.is_miss);
            if has_rg {
                let rg = select_ser_raygen_for(f_all, false, false).unwrap();
                assert_eq!(rg.views, vec![View { k: 0, slot: 1, dword: 8, positions: false }]);
                if rg_wide_src.is_file() {
                    let rg_w = select_ser_raygen_for(f_all, false, true).unwrap();
                    assert_eq!(rg_w.views, vec![View { k: 0, slot: 1, dword: 8, positions: false }]);
                }
            }

            // Check 3592426e (standalone battlemage + fallback top-level `.views`).
            let f_bmg = loaded.get(&(h_bmg, "compute")).expect("3592426e parent");
            assert!(f_bmg.miss_only);
            assert!(select_variant_for_env(h_bmg, f_bmg, true, false, false, false, false).is_none());
            let bmg2 = select_variant_for_env(h_bmg, f_bmg, true, false, false, true, false).unwrap();
            assert_eq!(bmg2.views, vec![View { k: 0, slot: 1, dword: 32, positions: false }]);

            // Check 645f9200 (standalone 6_9 + sidecar `.views`).
            if has_rg {
                let f_rg = loaded.get(&(h_rg, "compute")).expect("645f9200 parent");
                assert!(f_rg.miss_only);
                assert!(select_variant_for_env(h_rg, f_rg, true, false, false, false, false).is_none());
                let rg2 = select_ser_raygen_for(f_rg, false, false).unwrap();
                assert_eq!(rg2.views, vec![View { k: 0, slot: 1, dword: 8, positions: false }]);
            }
        }
    }
}
